"""Kaggle runner script to train and evaluate baseline plain U-Net Teacher and Student models on optical RGB Landslide4Sense."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path
from typing import Optional

import yaml

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["ABSL_MIN_LOG_LEVEL"] = "3"

GDRIVE_URL = "https://drive.google.com/file/d/1NoEna8RcN3fpmA-OoDfj1saUvWS7Udzk/view?usp=drive_link"
WORK_DIR = Path("/kaggle/working")
UAG_DIR = Path("/tmp/UAG")
RUNS_DIR = WORK_DIR / "runs"
DATASET_ZIP = Path("/tmp/dataset.zip")
DATASET_EXTRACT_DIR = Path("/tmp/dataset_extracted")


def locate_code_root(input_root: Path = Path("/kaggle/input")) -> Path:
    """Locate the mounted uag-code dataset directory containing train.py."""
    for p in sorted(input_root.rglob("train.py")):
        return p.parent
    raise FileNotFoundError(f"Could not find train.py anywhere under {input_root}.")


def prepare_uag_workspace(code_root: Path, dst_dir: Path) -> None:
    """Copy UAG code into dst_dir, unpacking any nested zip archives if needed."""
    if dst_dir.exists():
        shutil.rmtree(dst_dir)
    dst_dir.mkdir(parents=True, exist_ok=True)

    for item in code_root.iterdir():
        target = dst_dir / item.name
        if item.is_dir():
            shutil.copytree(item, target)
        elif item.suffix.lower() == ".zip":
            sub_dir = dst_dir / item.stem
            sub_dir.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(item, "r") as zf:
                zf.extractall(sub_dir)
            nested = sub_dir / item.stem
            if nested.is_dir() and len(list(sub_dir.iterdir())) == 1:
                tmp_dir = dst_dir / f"__tmp_{item.stem}"
                shutil.move(str(nested), str(tmp_dir))
                shutil.rmtree(sub_dir)
                shutil.move(str(tmp_dir), str(sub_dir))
        else:
            shutil.copy2(item, target)

    if not (dst_dir / "train.py").is_file() or not (dst_dir / "uag" / "models" / "unet.py").is_file():
        raise RuntimeError(f"Prepared UAG workspace at {dst_dir} is missing expected files.")


def ensure_gdown() -> None:
    """Install gdown if unavailable in the Kaggle environment."""
    try:
        import gdown  # noqa: F401
    except ImportError:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "gdown"], check=True)


def download_and_extract_dataset() -> tuple[Path, Optional[Path]]:
    """Download dataset zip from Google Drive, extract it, and locate data_root + optional blacklist."""
    ensure_gdown()
    if not DATASET_ZIP.is_file():
        subprocess.run(
            ["gdown", "-q", "--fuzzy", GDRIVE_URL, "-O", str(DATASET_ZIP)],
            check=True,
        )

    if DATASET_EXTRACT_DIR.exists():
        shutil.rmtree(DATASET_EXTRACT_DIR)
    DATASET_EXTRACT_DIR.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(DATASET_ZIP, "r") as zf:
        zf.extractall(DATASET_EXTRACT_DIR)

    data_root: Optional[Path] = None
    for candidate in [DATASET_EXTRACT_DIR, *sorted(DATASET_EXTRACT_DIR.rglob("*"))]:
        if (
            candidate.is_dir()
            and (candidate / "images" / "train").is_dir()
            and (candidate / "annotations" / "train").is_dir()
        ):
            data_root = candidate
            break

    if data_root is None:
        sample_paths = [str(p) for p in sorted(DATASET_EXTRACT_DIR.rglob("*"))[:30]]
        raise FileNotFoundError(
            f"Could not find Landslide4Sense images/train & annotations/train under {DATASET_EXTRACT_DIR}. Sample paths: {sample_paths}"
        )

    blacklist_path: Optional[Path] = None
    for bl in sorted(DATASET_EXTRACT_DIR.rglob("blacklist.txt")):
        blacklist_path = bl
        break

    return data_root, blacklist_path


def run_training(config_name: str, data_root: Path, blacklist_path: Optional[Path]) -> dict:
    """Resolve config paths and execute train.py for one baseline configuration."""
    src_cfg = UAG_DIR / "configs" / config_name
    with src_cfg.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    cfg["data_root"] = str(data_root)
    cfg["blacklist"] = str(blacklist_path) if blacklist_path is not None else None
    cfg["output_dir"] = str(RUNS_DIR)

    resolved_cfg_path = UAG_DIR / "configs" / f"resolved_{config_name}"
    with resolved_cfg_path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)

    print(f"=== Running {config_name} (model={cfg['model']}, filters={cfg['filters']}, bands={cfg['bands']}) ===")
    subprocess.run(
        [sys.executable, "train.py", "--config", str(resolved_cfg_path)],
        cwd=str(UAG_DIR),
        env=os.environ.copy(),
        check=True,
    )
    return cfg


def summarize_baselines(configs: list[dict]) -> None:
    """Load test_metrics.json, model params, and checkpoint sizes; print percentage table and save JSON."""
    sys.path.insert(0, str(UAG_DIR))
    from tensorflow import keras
    from uag.models import build_model

    rows: list[dict] = []
    for cfg in configs:
        run_dir = RUNS_DIR / cfg["run_name"]
        metrics_path = run_dir / "test_metrics.json"
        weights_path = run_dir / "best.weights.h5"

        with metrics_path.open("r", encoding="utf-8") as f:
            metrics = json.load(f)

        keras.backend.clear_session()
        bands = cfg.get("bands") or []
        n_channels = len(bands) if bands else 14
        model = build_model(
            cfg["model"],
            input_shape=(128, 128, n_channels),
            filters=int(cfg["filters"]),
            bands=bands or None,
        )
        params = int(model.count_params())
        size_mb = weights_path.stat().st_size / (1024 * 1024)

        rows.append(
            {
                "run_name": cfg["run_name"],
                "model": cfg["model"],
                "filters": int(cfg["filters"]),
                "precision_pct": metrics["precision"] * 100.0,
                "recall_pct": metrics["recall"] * 100.0,
                "f1_pct": metrics["f1_score"] * 100.0,
                "iou_pct": metrics["iou"] * 100.0,
                "loss": metrics["loss"],
                "params": params,
                "checkpoint_mb": round(size_mb, 3),
            }
        )

    summary_path = WORK_DIR / "unet_baseline_summary.json"
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2)

    print("\n============= PLAIN UNET BASELINE TEST PERCENTAGES (OPTICAL RGB) =============")
    header = (
        f"{'Run Name':<30} {'Precision%':>10} {'Recall%':>10} "
        f"{'F1/Dice%':>10} {'IoU%':>10} {'Params':>12} {'Size(MB)':>10}"
    )
    print(header)
    print("-" * len(header))
    for r in rows:
        print(
            f"{r['run_name']:<30} {r['precision_pct']:>10.2f} {r['recall_pct']:>10.2f} "
            f"{r['f1_pct']:>10.2f} {r['iou_pct']:>10.2f} {r['params']:>12,d} {r['checkpoint_mb']:>10.2f}"
        )
    print("==============================================================================\n")


def main() -> None:
    code_root = locate_code_root()
    prepare_uag_workspace(code_root, UAG_DIR)

    data_root, blacklist_path = download_and_extract_dataset()

    teacher_cfg = run_training("train_unet_teacher.yaml", data_root, blacklist_path)
    student_cfg = run_training("train_unet_student.yaml", data_root, blacklist_path)

    summarize_baselines([teacher_cfg, student_cfg])


if __name__ == "__main__":
    main()
