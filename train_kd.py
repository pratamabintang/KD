"""Train or fine-tune a student model via online multi-level KD (encoder FitNets + output DIST)."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from uag.config import (
    IGNORED_KEYS,
    add_common_args,
    add_config_arg,
    parse_args_with_config,
)
from uag.data.landslide4sense import (
    Landslide4SenseDataset,
    get_normalizer,
    make_tf_dataset,
)
from uag.losses import get_loss
from uag.metrics import get_metrics
from uag.models import build_model
from uag.utils import (
    collect_environment,
    ensure_dir,
    load_json,
    parse_bands,
    plot_history,
    save_json,
    set_seed,
)


def _resolve_teacher_spec(cfg: dict[str, Any]) -> tuple[str, int, str]:
    """Resolve teacher architecture name, base filters, and weights path."""
    t_run_dir = cfg.get("teacher_run_dir")
    t_cfg: dict[str, Any] = {}
    if t_run_dir:
        cfg_file = Path(t_run_dir) / "config.json"
        if cfg_file.is_file():
            t_cfg = load_json(cfg_file)

    teacher_model = cfg.get("teacher_model") or t_cfg.get("model", "unet_teacher")
    teacher_filters = int(
        cfg.get("teacher_filters")
        if cfg.get("teacher_filters") is not None
        else t_cfg.get("filters", 64)
    )
    teacher_weights = cfg.get("teacher_weights")
    if teacher_weights is None and t_run_dir:
        teacher_weights = str(Path(t_run_dir) / "best.weights.h5")
    if not teacher_weights or not Path(teacher_weights).is_file():
        raise FileNotFoundError(
            f"Teacher weights file not found: {teacher_weights!r}. "
            "Provide --teacher-weights or --teacher-run-dir."
        )
    return str(teacher_model), teacher_filters, str(teacher_weights)


def _resolve_channel_cfg(raw_channel_cfg: Any) -> dict[str, int] | None:
    """Resolve channel_cfg from a dict or a JSON file path."""
    if raw_channel_cfg is None:
        return None
    if isinstance(raw_channel_cfg, (str, Path)):
        loaded = load_json(raw_channel_cfg)
        return {k: int(v) for k, v in loaded.items()}
    if isinstance(raw_channel_cfg, dict):
        return {k: int(v) for k, v in raw_channel_cfg.items()}
    raise TypeError(f"Unsupported channel_cfg type: {type(raw_channel_cfg).__name__}")


def train_kd(cfg: dict[str, Any]) -> dict[str, Any]:
    """Run one online multi-level KD training (or pruned recovery) job."""
    import numpy as np
    import tensorflow as tf
    from tensorflow import keras

    from uag.kd import StudentCheckpointCallback, build_kd_wrapper
    from uag.region_metrics import estimate_model_stats, evaluate_region_metrics

    keras.backend.clear_session()
    seed = int(cfg.get("seed", 42))
    set_seed(seed)

    if cfg.get("deterministic", False):
        try:
            tf.config.experimental.enable_op_determinism()
        except AttributeError:
            print("Warning: tf.config.experimental.enable_op_determinism() is unavailable.")

    if cfg.get("mixed_precision", False):
        keras.mixed_precision.set_global_policy("mixed_float16")

    bands = cfg.get("bands")
    if isinstance(bands, str):
        bands = parse_bands(bands)

    normalizer = get_normalizer(
        mode=cfg.get("norm", "l4s"),
        stats_file=cfg.get("stats_file"),
        bands=bands,
    )

    train_ds_raw = Landslide4SenseDataset(
        root=cfg["data_root"],
        split="train",
        bands=bands,
        normalizer=normalizer,
        id_list=cfg.get("train_list"),
        exclude_list=cfg.get("blacklist"),
        require_masks=True,
    )
    val_ds_raw = Landslide4SenseDataset(
        root=cfg["data_root"],
        split="val",
        bands=bands,
        normalizer=normalizer,
        exclude_list=cfg.get("blacklist"),
        require_masks=True,
    )

    input_shape = train_ds_raw.image_shape
    model_name = cfg.get("model", "unet")
    filters = int(cfg.get("filters", 32))
    channel_cfg = _resolve_channel_cfg(cfg.get("channel_cfg"))
    student_weights = cfg.get("student_weights")

    batch_size = int(cfg.get("batch_size", 8))
    lr = float(cfg.get("lr", 1e-3))
    epochs = int(cfg.get("epochs", 200))
    patience = int(cfg.get("patience", 30))
    loss_name = cfg.get("loss", "dice")
    threshold = float(cfg.get("threshold", 0.5))
    fit_verbose = int(cfg.get("verbose", 2))

    lambda_feat = float(cfg.get("lambda_feat", 1.0))
    lambda_out = float(cfg.get("lambda_out", 1.0))
    feat_metric = str(cfg.get("feat_metric", "mse"))
    kd_tau = float(cfg.get("kd_tau", 1.0))
    kd_beta = float(cfg.get("kd_beta", 1.0))
    kd_gamma = float(cfg.get("kd_gamma", 1.0))

    color_jitter = bool(cfg.get("color_jitter", True))
    color_brightness = float(cfg.get("color_brightness", 0.15))
    color_contrast = float(cfg.get("color_contrast", 0.15))
    color_prob = float(cfg.get("color_prob", 0.5))

    cache_opt: bool | str = (
        cfg["cache_file"] if cfg.get("cache_file") else bool(cfg.get("cache", False))
    )
    train_tf_ds = make_tf_dataset(
        train_ds_raw,
        batch_size=batch_size,
        shuffle=True,
        augment=bool(cfg.get("augment", False)),
        cache=cache_opt,
        seed=seed,
        color_jitter=color_jitter,
        color_brightness=color_brightness,
        color_contrast=color_contrast,
        color_prob=color_prob,
    )
    val_tf_ds = make_tf_dataset(
        val_ds_raw,
        batch_size=batch_size,
        shuffle=False,
        augment=False,
        cache=cache_opt,
    )

    teacher_model_name, teacher_filters, teacher_weights = _resolve_teacher_spec(cfg)

    name = cfg.get("run_name") or f"{model_name}_kd_f{filters}_bs{batch_size}_lr{lr}"
    run_dir = ensure_dir(Path(cfg.get("output_dir", "runs")) / name)
    plots_dir = ensure_dir(run_dir / "plots")
    weights_path = run_dir / "best.weights.h5"

    if channel_cfg is not None:
        save_json(channel_cfg, run_dir / "channel_cfg.json")

    resolved_cfg = {
        **cfg,
        "model": model_name,
        "bands": bands,
        "input_shape": list(input_shape),
        "filters": filters,
        "channel_cfg": channel_cfg,
        "teacher_model": teacher_model_name,
        "teacher_filters": teacher_filters,
        "teacher_weights": teacher_weights,
        "lambda_feat": lambda_feat,
        "lambda_out": lambda_out,
        "feat_metric": feat_metric,
        "kd_tau": kd_tau,
        "kd_beta": kd_beta,
        "kd_gamma": kd_gamma,
        "batch_size": batch_size,
        "lr": lr,
        "epochs": epochs,
        "patience": patience,
        "loss": loss_name,
        "threshold": threshold,
        "run_name": name,
        "run_dir": str(run_dir),
        "weights_path": str(weights_path),
    }
    save_json(resolved_cfg, run_dir / "config.json")
    save_json(collect_environment(), run_dir / "environment.json")
    try:
        import yaml

        reusable_cfg = {k: v for k, v in resolved_cfg.items() if k not in IGNORED_KEYS}
        with (run_dir / "config.yaml").open("w", encoding="utf-8") as f:
            yaml.safe_dump(reusable_cfg, f, sort_keys=False)
    except ImportError:
        pass

    teacher = build_model(
        teacher_model_name,
        input_shape=input_shape,
        filters=teacher_filters,
        pretrained_weights=teacher_weights,
        bands=bands,
    )
    student = build_model(
        model_name,
        input_shape=input_shape,
        filters=filters,
        pretrained_weights=student_weights,
        bands=bands,
        channel_cfg=channel_cfg,
    )

    kd_model = build_kd_wrapper(
        student=student,
        teacher=teacher,
        task_loss_name=loss_name,
        lambda_feat=lambda_feat,
        lambda_out=lambda_out,
        feat_metric=feat_metric,
        kd_tau=kd_tau,
        kd_beta=kd_beta,
        kd_gamma=kd_gamma,
        threshold=threshold,
        lr=lr,
    )

    callbacks = [
        StudentCheckpointCallback(
            student=student,
            weights_path=weights_path,
            monitor="val_task_loss",
            restore_best_weights=True,
        ),
        keras.callbacks.EarlyStopping(
            monitor="val_task_loss",
            mode="min",
            patience=patience,
            restore_best_weights=False,
            verbose=1,
        ),
        keras.callbacks.CSVLogger(str(run_dir / "history.csv")),
    ]

    history = kd_model.fit(
        train_tf_ds,
        validation_data=val_tf_ds,
        epochs=epochs,
        callbacks=callbacks,
        verbose=fit_verbose,
    )

    history_dict = {k: [float(v) for v in vals] for k, vals in history.history.items()}
    plot_history(history_dict, "f1_score", plots_dir / "f1_score.png")
    plot_history(history_dict, "task_loss", plots_dir / "task_loss.png")

    test_metrics: dict[str, float] | None = None
    region_metrics: dict[str, Any] | None = None
    if cfg.get("eval_test", False):
        test_ds_raw = Landslide4SenseDataset(
            root=cfg["data_root"],
            split="test",
            bands=bands,
            normalizer=normalizer,
            exclude_list=cfg.get("blacklist"),
            require_masks=True,
        )
        test_tf_ds = make_tf_dataset(
            test_ds_raw,
            batch_size=batch_size,
            shuffle=False,
            augment=False,
            cache=False,
        )
        eval_student = build_model(
            model_name,
            input_shape=input_shape,
            filters=filters,
            pretrained_weights=str(weights_path),
            bands=bands,
            channel_cfg=channel_cfg,
        )
        eval_student.compile(
            optimizer=keras.optimizers.Adam(learning_rate=lr),
            loss=get_loss(loss_name),
            metrics=get_metrics(threshold=threshold),
        )
        raw_metrics = eval_student.evaluate(test_tf_ds, return_dict=True, verbose=0)
        test_metrics = {k: float(v) for k, v in raw_metrics.items()}
        save_json(test_metrics, run_dir / "test_metrics.json")

        preds = eval_student.predict(test_tf_ds, verbose=0)
        gt_masks = [test_ds_raw[i][1] for i in range(len(test_ds_raw))]
        pred_masks = [np.asarray(preds[i]) for i in range(len(test_ds_raw))]
        region_metrics = evaluate_region_metrics(
            gt_masks,
            pred_masks,
            threshold=threshold,
            tau=float(cfg.get("tau", 0.5)),
            alpha=float(cfg.get("alpha", 0.1)),
            small_max=int(cfg.get("small_max", 64)),
            medium_max=int(cfg.get("medium_max", 512)),
        )
        region_metrics["model_stats"] = estimate_model_stats(eval_student, weights_path=weights_path)
        save_json(region_metrics, run_dir / "region_metrics.json")

    return {
        "run_dir": str(run_dir),
        "weights": str(weights_path),
        "history": history_dict,
        "test_metrics": test_metrics,
        "region_metrics": region_metrics,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Online multi-level KD training for Plain U-Net on Landslide4Sense."
    )
    add_config_arg(parser)
    add_common_args(parser)
    parser.set_defaults(model="unet")
    parser.add_argument("--train-list", default=None, help="Optional txt file filtering training sample IDs.")
    parser.add_argument("--filters", type=int, default=32, help="Base student filter count.")
    parser.add_argument("--channel-cfg", default=None, help="Optional JSON file with pruned student channel_cfg.")
    parser.add_argument("--student-weights", default=None, help="Optional initial weights for student recovery.")
    parser.add_argument("--teacher-run-dir", default=None, help="Teacher run directory containing config.json and best.weights.h5.")
    parser.add_argument("--teacher-model", default=None, help="Teacher model name (default: unet_teacher or from teacher config).")
    parser.add_argument("--teacher-filters", type=int, default=None, help="Teacher base filters (default: 64).")
    parser.add_argument("--teacher-weights", default=None, help="Path to teacher .weights.h5 checkpoint.")
    parser.add_argument("--lambda-feat", type=float, default=1.0, help="Weight for FitNets encoder feature loss.")
    parser.add_argument("--lambda-out", type=float, default=1.0, help="Weight for binary DIST output loss.")
    parser.add_argument("--feat-metric", choices=["mse", "cosine"], default="mse", help="Feature KD alignment metric.")
    parser.add_argument("--kd-tau", type=float, default=1.0, help="Temperature for binary DIST.")
    parser.add_argument("--kd-beta", type=float, default=1.0, help="Inter-class DIST weight.")
    parser.add_argument("--kd-gamma", type=float, default=1.0, help="Intra-class DIST weight.")
    parser.add_argument("--lr", type=float, default=1e-3, help="Adam learning rate.")
    parser.add_argument("--batch-size", type=int, default=8, help="Training batch size.")
    parser.add_argument("--epochs", type=int, default=200, help="Maximum training epochs.")
    parser.add_argument("--patience", type=int, default=30, help="Early stopping patience on val_task_loss.")
    parser.add_argument("--augment", action="store_true", help="Enable random flips/rot90 and color perturbation.")
    parser.add_argument("--color-jitter", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--color-brightness", type=float, default=0.15)
    parser.add_argument("--color-contrast", type=float, default=0.15)
    parser.add_argument("--color-prob", type=float, default=0.5)
    parser.add_argument("--cache", action="store_true", help="Cache decoded samples in memory.")
    parser.add_argument("--cache-file", default=None, help="Optional tf.data cache file path.")
    parser.add_argument("--output-dir", default="runs", help="Base directory for training runs.")
    parser.add_argument("--run-name", default=None, help="Optional custom run directory name.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--mixed-precision", action="store_true", help="Use mixed_float16 policy.")
    parser.add_argument("--deterministic", action="store_true", help="Enable TF op determinism.")
    parser.add_argument("--eval-test", action="store_true", help="Evaluate best student weights on test split.")
    parser.add_argument("--tau", type=float, default=0.5, help="Tolerant IoU threshold.")
    parser.add_argument("--alpha", type=float, default=0.1, help="Dilated recall proportional radius factor.")
    parser.add_argument("--small-max", type=int, default=64, help="Upper bound (px) for small scar regime.")
    parser.add_argument("--medium-max", type=int, default=512, help="Upper bound (px) for medium scar regime.")
    parser.add_argument("--verbose", type=int, choices=[0, 1, 2], default=2, help="Keras verbosity.")
    return parser


def main() -> None:
    args = parse_args_with_config(build_parser())
    cfg = vars(args)
    cfg["bands"] = parse_bands(args.bands)
    result = train_kd(cfg)
    print(f"KD training complete. Run directory: {result['run_dir']}")
    if result["test_metrics"] is not None:
        print("Test metrics:", result["test_metrics"])


if __name__ == "__main__":
    main()
