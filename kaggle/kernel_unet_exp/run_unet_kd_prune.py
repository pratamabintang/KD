"""Kaggle runner for the Plain U-Net 2x2+1 KD x HRank pruning experiment."""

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
    """Locate the mounted uag-code directory containing train_kd.py."""
    for p in sorted(input_root.rglob("train_kd.py")):
        return p.parent
    raise FileNotFoundError(f"Could not find train_kd.py under {input_root}.")


def prepare_uag_workspace(code_root: Path, dst_dir: Path) -> None:
    """Copy UAG code into dst_dir, unpacking nested zip archives if needed."""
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

    required = [
        dst_dir / "train_kd.py",
        dst_dir / "prune_student.py",
        dst_dir / "test.py",
        dst_dir / "uag" / "kd.py",
        dst_dir / "uag" / "region_metrics.py",
        dst_dir / "uag" / "pruning" / "hrank.py",
    ]
    missing = [str(p) for p in required if not p.is_file()]
    if missing:
        raise RuntimeError(f"Prepared UAG workspace missing files: {missing}")


def copy_baseline_runs(input_root: Path = Path("/kaggle/input")) -> tuple[Path, Path]:
    """Copy mounted baseline Teacher and Student runs into /kaggle/working/runs."""
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    targets = {}
    for run_name in ["unet_teacher_rgb_64_1024", "unet_student_direct_rgb_f32"]:
        found = None
        for p in sorted(input_root.rglob(run_name)):
            if p.is_dir() and (p / "best.weights.h5").is_file():
                found = p
                break
        if found is None:
            raise FileNotFoundError(
                f"Baseline run '{run_name}' with best.weights.h5 not found under {input_root}."
            )
        dst = RUNS_DIR / run_name
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(found, dst)
        targets[run_name] = dst
    return targets["unet_teacher_rgb_64_1024"], targets["unet_student_direct_rgb_f32"]


def ensure_gdown() -> None:
    """Install gdown if unavailable."""
    try:
        import gdown  # noqa: F401
    except ImportError:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "gdown"], check=True)


def download_and_extract_dataset() -> tuple[Path, Optional[Path]]:
    """Download dataset zip from Google Drive, extract to /tmp, and locate data_root."""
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
        raise FileNotFoundError(f"Landslide4Sense images/train & annotations/train not found under {DATASET_EXTRACT_DIR}.")

    blacklist_path: Optional[Path] = None
    for bl in sorted(DATASET_EXTRACT_DIR.rglob("blacklist.txt")):
        blacklist_path = bl
        break

    return data_root, blacklist_path


def run_cmd(cmd: list[str], label: str) -> None:
    """Run a subprocess in UAG_DIR with clean env."""
    print(f"=== {label} ===")
    subprocess.run(cmd, cwd=str(UAG_DIR), env=os.environ.copy(), check=True)


def eval_region(run_dir: Path, data_root: Path, blacklist_path: Optional[Path], label: str) -> None:
    """Run test.py --region-metrics on a baseline run directory."""
    cmd = [
        sys.executable,
        "test.py",
        "--run-dir",
        str(run_dir),
        "--data-root",
        str(data_root),
        "--region-metrics",
    ]
    if blacklist_path is not None:
        cmd.extend(["--blacklist", str(blacklist_path)])
    run_cmd(cmd, label)


def run_kd_student(teacher_dir: Path, data_root: Path, blacklist_path: Optional[Path]) -> Path:
    """Train and evaluate the unpruned distilled student via train_kd.py."""
    with (UAG_DIR / "configs" / "train_unet_kd.yaml").open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    cfg["data_root"] = str(data_root)
    cfg["blacklist"] = str(blacklist_path) if blacklist_path is not None else None
    cfg["teacher_run_dir"] = str(teacher_dir)
    cfg["output_dir"] = str(RUNS_DIR)

    resolved_path = UAG_DIR / "configs" / "resolved_train_unet_kd.yaml"
    with resolved_path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)

    run_cmd(
        [sys.executable, "train_kd.py", "--config", str(resolved_path)],
        "Stage 3/5: Train + Eval Student (KD)",
    )
    return RUNS_DIR / cfg["run_name"]


def run_prune(
    student_dir: Path,
    teacher_dir: Optional[Path],
    run_name: str,
    data_root: Path,
    blacklist_path: Optional[Path],
    label: str,
) -> Path:
    """Run HRank pruning + recovery fine-tuning (KD or task-only) via prune_student.py."""
    with (UAG_DIR / "configs" / "prune_unet.yaml").open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    cfg["student_run_dir"] = str(student_dir)
    cfg["teacher_run_dir"] = str(teacher_dir) if teacher_dir is not None else None
    cfg["data_root"] = str(data_root)
    cfg["blacklist"] = str(blacklist_path) if blacklist_path is not None else None
    cfg["output_dir"] = str(RUNS_DIR)
    cfg["run_name"] = run_name

    resolved_path = UAG_DIR / "configs" / f"resolved_{run_name}.yaml"
    with resolved_path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)

    run_cmd([sys.executable, "prune_student.py", "--config", str(resolved_path)], label)
    return RUNS_DIR / run_name


def summarize_matrix(cells: list[tuple[str, Path]]) -> None:
    """Collect Family 1 + Family 2 + efficiency stats across all 5 cells and save JSON."""
    rows: list[dict] = []
    for label, run_dir in cells:
        reg_path = run_dir / "region_metrics_test.json"
        if not reg_path.is_file():
            reg_path = run_dir / "region_metrics.json"
        with reg_path.open("r", encoding="utf-8") as f:
            reg = json.load(f)

        stats = reg["model_stats"]
        rows.append(
            {
                "cell": label,
                "run_name": run_dir.name,
                "tolerant_iou_pct": round(reg["tolerant_iou_rate"] * 100.0, 2),
                "centroid_hit_pct": round(reg["centroid_hit_rate"] * 100.0, 2),
                "dilated_recall_pct": round(reg["dilated_recall"] * 100.0, 2),
                "empty_fp_pct": round(reg["empty_patch_fp_rate"] * 100.0, 2),
                "micro_iou_pct": round(reg["micro_iou"] * 100.0, 2),
                "micro_dice_pct": round(reg["micro_dice"] * 100.0, 2),
                "micro_prec_pct": round(reg["micro_precision"] * 100.0, 2),
                "micro_rec_pct": round(reg["micro_recall"] * 100.0, 2),
                "params_m": round(stats["params"] / 1e6, 3),
                "gflops": round(stats["gflops"], 3),
                "checkpoint_mb": stats["checkpoint_mb"],
                "regimes": reg["regimes"],
            }
        )

    out_path = WORK_DIR / "matrix_2x2_summary.json"
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2)

    print("\n======================== PLAIN UNET 2x2+1 MATRIX SUMMARY (OPTICAL RGB) ========================")
    header = (
        f"{'Cell':<22} {'TolIoU%':>8} {'CentHit%':>9} {'DilRec%':>8} {'EmpFP%':>7} "
        f"{'mIoU%':>7} {'F1%':>7} {'Prec%':>7} {'Rec%':>7} {'ParamsM':>8} {'GFLOPs':>8} {'MB':>7}"
    )
    print(header)
    print("-" * len(header))
    for r in rows:
        print(
            f"{r['cell']:<22} {r['tolerant_iou_pct']:>8.2f} {r['centroid_hit_pct']:>9.2f} "
            f"{r['dilated_recall_pct']:>8.2f} {r['empty_fp_pct']:>7.2f} {r['micro_iou_pct']:>7.2f} "
            f"{r['micro_dice_pct']:>7.2f} {r['micro_prec_pct']:>7.2f} {r['micro_rec_pct']:>7.2f} "
            f"{r['params_m']:>8.3f} {r['gflops']:>8.3f} {r['checkpoint_mb']:>7.2f}"
        )
    print("===============================================================================================\n")


def main() -> None:
    code_root = locate_code_root()
    prepare_uag_workspace(code_root, UAG_DIR)

    teacher_dir, direct_dir = copy_baseline_runs()
    data_root, blacklist_path = download_and_extract_dataset()

    eval_region(teacher_dir, data_root, blacklist_path, "Stage 1/5: Eval Teacher (Region + Micro)")
    eval_region(direct_dir, data_root, blacklist_path, "Stage 2/5: Eval Student (Direct)")

    kd_dir = run_kd_student(teacher_dir, data_root, blacklist_path)

    direct_pruned_dir = run_prune(
        student_dir=direct_dir,
        teacher_dir=None,
        run_name="unet_student_direct_pruned_rgb_f32",
        data_root=data_root,
        blacklist_path=blacklist_path,
        label="Stage 4/5: Prune + Task Recovery Student (Direct + Pruned)",
    )
    kd_pruned_dir = run_prune(
        student_dir=kd_dir,
        teacher_dir=teacher_dir,
        run_name="unet_student_kd_pruned_rgb_f32",
        data_root=data_root,
        blacklist_path=blacklist_path,
        label="Stage 5/5: Prune + KD Recovery Student (KD + Pruned)",
    )

    summarize_matrix(
        [
            ("Teacher", teacher_dir),
            ("Student (Direct)", direct_dir),
            ("Student (KD)", kd_dir),
            ("Student (Direct+Pruned)", direct_pruned_dir),
            ("Student (KD+Pruned)", kd_pruned_dir),
        ]
    )


if __name__ == "__main__":
    main()
