"""HRank structured pruning and recovery fine-tuning for Plain U-Net students."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from uag.config import add_common_args, add_config_arg, parse_args_with_config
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


def _resolve_student_source(cfg: dict[str, Any]) -> tuple[dict[str, Any], str]:
    """Load source student config (if run-dir given) and weights path."""
    merged: dict[str, Any] = {}
    s_run_dir = cfg.get("student_run_dir")
    if s_run_dir:
        cfg_file = Path(s_run_dir) / "config.json"
        if cfg_file.is_file():
            merged.update(load_json(cfg_file))
    weights = cfg.get("student_weights")
    if weights is None and s_run_dir:
        weights = str(Path(s_run_dir) / "best.weights.h5")
    if not weights or not Path(weights).is_file():
        raise FileNotFoundError(
            f"Student weights not found: {weights!r}. Provide --student-run-dir or --student-weights."
        )
    return merged, str(weights)


def _finetune_task_only(cfg: dict[str, Any], channel_cfg: dict[str, int], init_weights: Path, run_dir: Path) -> dict[str, Any]:
    """Fine-tune a pruned student using soft Dice task loss only."""
    import numpy as np
    from tensorflow import keras

    from uag.region_metrics import estimate_model_stats, evaluate_region_metrics

    bands = cfg.get("bands")
    normalizer = get_normalizer(mode=cfg.get("norm", "l4s"), stats_file=cfg.get("stats_file"), bands=bands)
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

    batch_size = int(cfg.get("batch_size", 8))
    seed = int(cfg.get("seed", 42))
    cache_opt: bool | str = cfg["cache_file"] if cfg.get("cache_file") else bool(cfg.get("cache", False))
    train_tf_ds = make_tf_dataset(
        train_ds_raw,
        batch_size=batch_size,
        shuffle=True,
        augment=bool(cfg.get("augment", True)),
        cache=cache_opt,
        seed=seed,
        color_jitter=bool(cfg.get("color_jitter", True)),
        color_brightness=float(cfg.get("color_brightness", 0.15)),
        color_contrast=float(cfg.get("color_contrast", 0.15)),
        color_prob=float(cfg.get("color_prob", 0.5)),
    )
    val_tf_ds = make_tf_dataset(val_ds_raw, batch_size=batch_size, shuffle=False, augment=False, cache=cache_opt)

    input_shape = train_ds_raw.image_shape
    model_name = cfg.get("model", "unet")
    filters = int(cfg.get("filters", 32))
    lr = float(cfg.get("lr", 2e-4))
    epochs = int(cfg.get("epochs", 100))
    patience = int(cfg.get("patience", 20))
    loss_name = cfg.get("loss", "dice")
    threshold = float(cfg.get("threshold", 0.5))
    fit_verbose = int(cfg.get("verbose", 2))

    weights_path = run_dir / "best.weights.h5"
    plots_dir = ensure_dir(run_dir / "plots")

    model = build_model(
        model_name,
        input_shape=input_shape,
        filters=filters,
        pretrained_weights=str(init_weights),
        bands=bands,
        channel_cfg=channel_cfg,
    )
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=lr),
        loss=get_loss(loss_name),
        metrics=get_metrics(threshold=threshold),
    )

    callbacks = [
        keras.callbacks.ModelCheckpoint(
            filepath=str(weights_path),
            monitor="val_loss",
            mode="min",
            save_best_only=True,
            save_weights_only=True,
            verbose=0,
        ),
        keras.callbacks.EarlyStopping(
            monitor="val_loss",
            mode="min",
            patience=patience,
            restore_best_weights=True,
            verbose=1,
        ),
        keras.callbacks.CSVLogger(str(run_dir / "history.csv")),
    ]

    history = model.fit(
        train_tf_ds,
        validation_data=val_tf_ds,
        epochs=epochs,
        callbacks=callbacks,
        verbose=fit_verbose,
    )
    history_dict = {k: [float(v) for v in vals] for k, vals in history.history.items()}
    plot_history(history_dict, "f1_score", plots_dir / "f1_score.png")
    plot_history(history_dict, "loss", plots_dir / "loss.png")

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
        test_tf_ds = make_tf_dataset(test_ds_raw, batch_size=batch_size, shuffle=False, augment=False, cache=False)
        eval_model = build_model(
            model_name,
            input_shape=input_shape,
            filters=filters,
            pretrained_weights=str(weights_path),
            bands=bands,
            channel_cfg=channel_cfg,
        )
        eval_model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=lr),
            loss=get_loss(loss_name),
            metrics=get_metrics(threshold=threshold),
        )
        raw_metrics = eval_model.evaluate(test_tf_ds, return_dict=True, verbose=0)
        test_metrics = {k: float(v) for k, v in raw_metrics.items()}
        save_json(test_metrics, run_dir / "test_metrics.json")

        preds = eval_model.predict(test_tf_ds, verbose=0)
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
        region_metrics["model_stats"] = estimate_model_stats(eval_model, weights_path=weights_path)
        save_json(region_metrics, run_dir / "region_metrics.json")

    return {
        "run_dir": str(run_dir),
        "weights": str(weights_path),
        "test_metrics": test_metrics,
        "region_metrics": region_metrics,
    }


def prune_student(cfg: dict[str, Any]) -> dict[str, Any]:
    """Score filters via HRank, build thinner U-Net, slice weights, and fine-tune."""
    from tensorflow import keras

    from uag.pruning import compute_hrank_scores, select_keep_indices, slice_unet_weights
    from uag.region_metrics import estimate_model_stats

    keras.backend.clear_session()
    seed = int(cfg.get("seed", 42))
    set_seed(seed)

    src_cfg, student_weights = _resolve_student_source(cfg)
    defaults = {
        "data_root": "datasets/landslide4senses",
        "norm": "l4s",
        "loss": "dice",
        "threshold": 0.5,
        "model": "unet",
    }
    merged = {**defaults, **src_cfg, **{k: v for k, v in cfg.items() if v is not None}}
    # Explicit null/empty teacher_run_dir or task_only_recovery overrides stale teacher settings in src_cfg.
    raw_trd = cfg.get("teacher_run_dir", "__UNSET__")
    raw_tw = cfg.get("teacher_weights", "__UNSET__")
    if cfg.get("task_only_recovery") or (
        raw_trd != "__UNSET__" and (raw_trd is None or str(raw_trd).strip().lower() in {"", "none", "null"})
    ):
        merged["teacher_run_dir"] = None
        if raw_tw in {"__UNSET__", None, "", "none", "null"}:
            merged["teacher_weights"] = None
    if raw_tw != "__UNSET__" and (raw_tw is None or str(raw_tw).strip().lower() in {"", "none", "null"}):
        merged["teacher_weights"] = None

    bands = merged.get("bands")
    if isinstance(bands, str):
        bands = parse_bands(bands)
    merged["bands"] = bands

    model_name = merged.get("model", "unet")
    if model_name not in {"unet", "unet_teacher"}:
        raise ValueError(f"prune_student.py currently targets plain U-Net ('unet'), got {model_name!r}.")

    filters = int(merged.get("filters", 32))
    batch_size = int(merged.get("batch_size", 8))

    normalizer = get_normalizer(mode=merged.get("norm", "l4s"), stats_file=merged.get("stats_file"), bands=bands)
    hrank_ds_raw = Landslide4SenseDataset(
        root=merged["data_root"],
        split="train",
        bands=bands,
        normalizer=normalizer,
        id_list=merged.get("train_list"),
        exclude_list=merged.get("blacklist"),
        require_masks=True,
    )
    hrank_tf_ds = make_tf_dataset(hrank_ds_raw, batch_size=batch_size, shuffle=False, augment=False, cache=False)
    input_shape = hrank_ds_raw.image_shape

    src_model = build_model(
        model_name,
        input_shape=input_shape,
        filters=filters,
        pretrained_weights=student_weights,
        bands=bands,
    )

    scores = compute_hrank_scores(src_model, hrank_tf_ds, num_batches=int(merged.get("hrank_batches", 10)))
    keep_indices, channel_cfg = select_keep_indices(
        scores,
        prune_rate=float(merged.get("prune_rate", 0.5)),
        center_rate=float(merged.get("center_rate", 0.25)),
        min_channels=int(merged.get("min_channels", 2)),
    )

    dst_model = build_model(
        model_name,
        input_shape=input_shape,
        filters=filters,
        bands=bands,
        channel_cfg=channel_cfg,
    )
    slice_unet_weights(src_model, dst_model, keep_indices)

    name = merged.get("run_name") or f"{model_name}_pruned_r{merged.get('prune_rate', 0.5)}"
    run_dir = ensure_dir(Path(merged.get("output_dir", "runs")) / name)
    pruned_init_path = run_dir / "pruned_init.weights.h5"
    dst_model.save_weights(str(pruned_init_path))

    channel_cfg_path = run_dir / "channel_cfg.json"
    save_json(channel_cfg, channel_cfg_path)

    stats_before = estimate_model_stats(src_model, weights_path=student_weights)
    stats_after = estimate_model_stats(dst_model, weights_path=pruned_init_path)
    hrank_report = {
        "prune_rate": float(merged.get("prune_rate", 0.5)),
        "center_rate": float(merged.get("center_rate", 0.25)),
        "min_channels": int(merged.get("min_channels", 2)),
        "hrank_batches": int(merged.get("hrank_batches", 10)),
        "channel_cfg": channel_cfg,
        "keep_indices": keep_indices,
        "mean_ranks": {k: [float(v) for v in vals] for k, vals in scores.items()},
        "stats_before": stats_before,
        "stats_after": stats_after,
    }
    save_json(hrank_report, run_dir / "hrank_report.json")
    save_json(collect_environment(), run_dir / "environment.json")

    if merged.get("skip_finetune", False):
        return {
            "run_dir": str(run_dir),
            "pruned_init_weights": str(pruned_init_path),
            "channel_cfg": channel_cfg,
            "stats_before": stats_before,
            "stats_after": stats_after,
        }

    # Recovery fine-tuning: KD if teacher weights/run_dir supplied, else task-only.
    ft_cfg = {
        **merged,
        "channel_cfg": channel_cfg,
        "student_weights": str(pruned_init_path),
        "run_name": name,
        "lr": float(cfg.get("lr") if cfg.get("lr") is not None else 2e-4),
        "epochs": int(cfg.get("epochs") if cfg.get("epochs") is not None else 100),
        "patience": int(cfg.get("patience") if cfg.get("patience") is not None else 20),
        "augment": True if cfg.get("augment") is None else bool(cfg.get("augment")),
        "eval_test": True if cfg.get("eval_test") is None else bool(cfg.get("eval_test")),
    }
    save_json(ft_cfg, run_dir / "config.json")

    if ft_cfg.get("teacher_weights") or ft_cfg.get("teacher_run_dir"):
        from train_kd import train_kd

        result = train_kd(ft_cfg)
    else:
        result = _finetune_task_only(ft_cfg, channel_cfg, pruned_init_path, run_dir)

    result["pruned_init_weights"] = str(pruned_init_path)
    result["stats_before"] = stats_before
    result["stats_after"] = stats_after
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="HRank structured pruning for Plain U-Net.")
    add_config_arg(parser)
    add_common_args(parser)
    parser.set_defaults(
        data_root=None,
        norm=None,
        loss=None,
        threshold=None,
        model=None,
    )
    parser.add_argument("--student-run-dir", default=None, help="Source student run directory.")
    parser.add_argument("--student-weights", default=None, help="Source student .weights.h5 path.")
    parser.add_argument("--train-list", default=None)
    parser.add_argument("--filters", type=int, default=None, help="Base filters if --student-run-dir omitted.")
    parser.add_argument("--prune-rate", type=float, default=0.5, help="Target compression rate for non-bottleneck units.")
    parser.add_argument("--center-rate", type=float, default=0.25, help="Target compression rate for center_1/center_2.")
    parser.add_argument("--min-channels", type=int, default=2, help="Minimum channels retained per unit.")
    parser.add_argument("--hrank-batches", type=int, default=10, help="Number of un-augmented training batches for rank estimation.")
    parser.add_argument("--skip-finetune", action="store_true", help="Slice weights only without recovery fine-tuning.")
    parser.add_argument("--teacher-run-dir", default=None, help="Optional teacher run dir for KD recovery fine-tuning.")
    parser.add_argument("--teacher-model", default=None)
    parser.add_argument("--teacher-filters", type=int, default=None)
    parser.add_argument("--teacher-weights", default=None, help="Optional teacher weights for KD recovery fine-tuning.")
    parser.add_argument("--lambda-feat", type=float, default=1.0)
    parser.add_argument("--lambda-out", type=float, default=1.0)
    parser.add_argument("--feat-metric", choices=["mse", "cosine"], default="mse")
    parser.add_argument("--kd-tau", type=float, default=1.0)
    parser.add_argument("--kd-beta", type=float, default=1.0)
    parser.add_argument("--kd-gamma", type=float, default=1.0)
    parser.add_argument("--lr", type=float, default=None, help="Recovery learning rate (default: 2e-4).")
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None, help="Recovery epochs (default: 100).")
    parser.add_argument("--patience", type=int, default=None, help="Recovery patience (default: 20).")
    parser.add_argument("--augment", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--color-jitter", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--color-brightness", type=float, default=0.15)
    parser.add_argument("--color-contrast", type=float, default=0.15)
    parser.add_argument("--color-prob", type=float, default=0.5)
    parser.add_argument("--cache", action="store_true")
    parser.add_argument("--cache-file", default=None)
    parser.add_argument("--output-dir", default="runs")
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--eval-test", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--tau", type=float, default=0.5)
    parser.add_argument("--alpha", type=float, default=0.1)
    parser.add_argument("--small-max", type=int, default=64)
    parser.add_argument("--medium-max", type=int, default=512)
    parser.add_argument("--verbose", type=int, choices=[0, 1, 2], default=2)
    return parser


def main() -> None:
    args = parse_args_with_config(build_parser())
    cfg = vars(args)
    if args.bands is not None:
        cfg["bands"] = parse_bands(args.bands)
    result = prune_student(cfg)
    print(f"Pruning complete. Run directory: {result['run_dir']}")
    print("Stats before:", result["stats_before"])
    print("Stats after:", result["stats_after"])
    if result.get("test_metrics") is not None:
        print("Test metrics:", result["test_metrics"])


if __name__ == "__main__":
    main()
