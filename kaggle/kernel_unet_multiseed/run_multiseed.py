"""Kaggle runner for multi-seed repeats (seeds 43 and 44) of the Plain U-Net 2x2 matrix."""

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
SEEDS = [43, 44]


def locate_code_root(input_root: Path = Path("/kaggle/input")) -> Path:
    for p in sorted(input_root.rglob("train_kd.py")):
        return p.parent
    raise FileNotFoundError(f"Could not find train_kd.py under {input_root}.")


def prepare_uag_workspace(code_root: Path, dst_dir: Path) -> None:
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


def locate_teacher_run(input_root: Path = Path("/kaggle/input")) -> Path:
    for p in sorted(input_root.rglob("unet_teacher_rgb_64_1024")):
        if p.is_dir() and (p / "best.weights.h5").is_file():
            return p
    raise FileNotFoundError(f"unet_teacher_rgb_64_1024 not found under {input_root}.")


def ensure_gdown() -> None:
    try:
        import gdown  # noqa: F401
    except ImportError:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "gdown"], check=True)


def download_and_extract_dataset() -> tuple[Path, Optional[Path]]:
    ensure_gdown()
    if not DATASET_ZIP.is_file():
        subprocess.run(["gdown", "-q", "--fuzzy", GDRIVE_URL, "-O", str(DATASET_ZIP)], check=True)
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
        raise FileNotFoundError(f"Landslide4Sense dataset not found under {DATASET_EXTRACT_DIR}.")

    blacklist_path = next(iter(sorted(DATASET_EXTRACT_DIR.rglob("blacklist.txt"))), None)
    return data_root, blacklist_path


def run_cmd(cmd: list[str], label: str) -> None:
    print(f"=== {label} ===")
    subprocess.run(cmd, cwd=str(UAG_DIR), env=os.environ.copy(), check=True)


def run_direct_student(seed: int, data_root: Path, blacklist_path: Optional[Path]) -> Path:
    with (UAG_DIR / "configs" / "train_unet_student.yaml").open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    run_name = f"unet_student_direct_rgb_f32_s{seed}"
    cfg["data_root"] = str(data_root)
    cfg["blacklist"] = str(blacklist_path) if blacklist_path is not None else None
    cfg["output_dir"] = str(RUNS_DIR)
    cfg["run_name"] = run_name
    cfg["seed"] = seed

    resolved = UAG_DIR / "configs" / f"resolved_{run_name}.yaml"
    with resolved.open("w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)

    run_cmd([sys.executable, "train.py", "--config", str(resolved)], f"Seed {seed}: Student (Direct)")
    eval_cmd = [
        sys.executable,
        "test.py",
        "--run-dir",
        str(RUNS_DIR / run_name),
        "--data-root",
        str(data_root),
        "--region-metrics",
    ]
    if blacklist_path is not None:
        eval_cmd.extend(["--blacklist", str(blacklist_path)])
    run_cmd(eval_cmd, f"Seed {seed}: Eval Student (Direct)")
    return RUNS_DIR / run_name


def run_kd_student(seed: int, teacher_dir: Path, data_root: Path, blacklist_path: Optional[Path]) -> Path:
    with (UAG_DIR / "configs" / "train_unet_kd.yaml").open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    run_name = f"unet_student_kd_rgb_f32_s{seed}"
    cfg["data_root"] = str(data_root)
    cfg["blacklist"] = str(blacklist_path) if blacklist_path is not None else None
    cfg["teacher_run_dir"] = str(teacher_dir)
    cfg["output_dir"] = str(RUNS_DIR)
    cfg["run_name"] = run_name
    cfg["seed"] = seed

    resolved = UAG_DIR / "configs" / f"resolved_{run_name}.yaml"
    with resolved.open("w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)

    run_cmd([sys.executable, "train_kd.py", "--config", str(resolved)], f"Seed {seed}: Student (KD)")
    return RUNS_DIR / run_name


def run_prune(
    seed: int,
    student_dir: Path,
    teacher_dir: Optional[Path],
    run_name: str,
    data_root: Path,
    blacklist_path: Optional[Path],
    label: str,
) -> Path:
    with (UAG_DIR / "configs" / "prune_unet.yaml").open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg["student_run_dir"] = str(student_dir)
    cfg["teacher_run_dir"] = str(teacher_dir) if teacher_dir is not None else None
    cfg["data_root"] = str(data_root)
    cfg["blacklist"] = str(blacklist_path) if blacklist_path is not None else None
    cfg["output_dir"] = str(RUNS_DIR)
    cfg["run_name"] = run_name
    cfg["seed"] = seed

    resolved = UAG_DIR / "configs" / f"resolved_{run_name}.yaml"
    with resolved.open("w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)

    run_cmd([sys.executable, "prune_student.py", "--config", str(resolved)], label)
    return RUNS_DIR / run_name


def collect_row(seed: int, cell: str, run_dir: Path) -> dict:
    reg_path = run_dir / "region_metrics_test.json"
    if not reg_path.is_file():
        reg_path = run_dir / "region_metrics.json"
    with reg_path.open("r", encoding="utf-8") as f:
        reg = json.load(f)
    stats = reg["model_stats"]
    return {
        "seed": seed,
        "cell": cell,
        "run_name": run_dir.name,
        "tolerant_iou_pct": round(reg["tolerant_iou_rate"] * 100.0, 2),
        "centroid_hit_pct": round(reg["centroid_hit_rate"] * 100.0, 2),
        "dilated_recall_pct": round(reg["dilated_recall"] * 100.0, 2),
        "empty_fp_pct": round(reg["empty_patch_fp_rate"] * 100.0, 2),
        "micro_iou_pct": round(reg["micro_iou"] * 100.0, 2),
        "micro_dice_pct": round(reg["micro_dice"] * 100.0, 2),
        "micro_prec_pct": round(reg["micro_precision"] * 100.0, 2),
        "micro_rec_pct": round(reg["micro_recall"] * 100.0, 2),
        "params": stats["params"],
        "gflops": round(stats["gflops"], 4),
        "fp32_weights_mb": stats.get("fp32_weights_mb"),
        "regimes": reg["regimes"],
    }


def main() -> None:
    code_root = locate_code_root()
    prepare_uag_workspace(code_root, UAG_DIR)
    teacher_dir = locate_teacher_run()
    data_root, blacklist_path = download_and_extract_dataset()

    rows: list[dict] = []
    for seed in SEEDS:
        direct_dir = run_direct_student(seed, data_root, blacklist_path)
        kd_dir = run_kd_student(seed, teacher_dir, data_root, blacklist_path)
        direct_pruned_dir = run_prune(
            seed,
            direct_dir,
            None,
            f"unet_student_direct_pruned_rgb_f32_s{seed}",
            data_root,
            blacklist_path,
            f"Seed {seed}: Student (Direct + Pruned)",
        )
        kd_pruned_dir = run_prune(
            seed,
            kd_dir,
            teacher_dir,
            f"unet_student_kd_pruned_rgb_f32_s{seed}",
            data_root,
            blacklist_path,
            f"Seed {seed}: Student (KD + Pruned)",
        )
        rows.extend(
            [
                collect_row(seed, "Student (Direct)", direct_dir),
                collect_row(seed, "Student (KD)", kd_dir),
                collect_row(seed, "Student (Direct+Pruned)", direct_pruned_dir),
                collect_row(seed, "Student (KD+Pruned)", kd_pruned_dir),
            ]
        )

    out_path = WORK_DIR / "multiseed_summary.json"
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2)

    print("\n================ MULTISEED SUMMARY (SEEDS 43 & 44) ================")
    for r in rows:
        print(
            f"s{r['seed']} {r['cell']:<22} TolIoU={r['tolerant_iou_pct']:>5.2f}% "
            f"CentHit={r['centroid_hit_pct']:>5.2f}% DilRec={r['dilated_recall_pct']:>5.2f}% "
            f"mIoU={r['micro_iou_pct']:>5.2f}% F1={r['micro_dice_pct']:>5.2f}% Params={r['params']:,}"
        )
    print("===================================================================\n")


if __name__ == "__main__":
    main()
