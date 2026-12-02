"""Kaggle runner for Table 4.4 (KD component ablation) and Table 4.5 (HRank bottleneck & recovery ablation)."""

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


def locate_run_dir(run_name: str, input_root: Path = Path("/kaggle/input")) -> Path:
    for p in sorted(input_root.rglob(run_name)):
        if p.is_dir() and (p / "best.weights.h5").is_file():
            return p
    raise FileNotFoundError(f"Run directory '{run_name}' with best.weights.h5 not found under {input_root}.")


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


def read_region(run_dir: Path) -> dict:
    reg_path = run_dir / "region_metrics_test.json"
    if not reg_path.is_file():
        reg_path = run_dir / "region_metrics.json"
    with reg_path.open("r", encoding="utf-8") as f:
        return json.load(f)


def run_kd_variant(
    tag: str,
    lambda_feat: float,
    lambda_out: float,
    feat_metric: str,
    kd_beta: float,
    teacher_dir: Path,
    data_root: Path,
    blacklist_path: Optional[Path],
) -> tuple[Path, Path]:
    """Train one unpruned KD variant and then prune+recover it with the same KD settings."""
    with (UAG_DIR / "configs" / "train_unet_kd.yaml").open("r", encoding="utf-8") as f:
        kd_cfg = yaml.safe_load(f)
    unpruned_name = f"abl_kd_{tag}"
    kd_cfg.update(
        {
            "data_root": str(data_root),
            "blacklist": str(blacklist_path) if blacklist_path is not None else None,
            "teacher_run_dir": str(teacher_dir),
            "output_dir": str(RUNS_DIR),
            "run_name": unpruned_name,
            "lambda_feat": lambda_feat,
            "lambda_out": lambda_out,
            "feat_metric": feat_metric,
            "kd_beta": kd_beta,
        }
    )
    kd_yaml = UAG_DIR / "configs" / f"resolved_{unpruned_name}.yaml"
    with kd_yaml.open("w", encoding="utf-8") as f:
        yaml.safe_dump(kd_cfg, f, sort_keys=False)
    run_cmd([sys.executable, "train_kd.py", "--config", str(kd_yaml)], f"Table 4.4 Train: {tag}")

    with (UAG_DIR / "configs" / "prune_unet.yaml").open("r", encoding="utf-8") as f:
        pr_cfg = yaml.safe_load(f)
    pruned_name = f"abl_kd_{tag}_pruned"
    pr_cfg.update(
        {
            "student_run_dir": str(RUNS_DIR / unpruned_name),
            "teacher_run_dir": str(teacher_dir),
            "data_root": str(data_root),
            "blacklist": str(blacklist_path) if blacklist_path is not None else None,
            "output_dir": str(RUNS_DIR),
            "run_name": pruned_name,
            "lambda_feat": lambda_feat,
            "lambda_out": lambda_out,
            "feat_metric": feat_metric,
            "kd_beta": kd_beta,
        }
    )
    pr_yaml = UAG_DIR / "configs" / f"resolved_{pruned_name}.yaml"
    with pr_yaml.open("w", encoding="utf-8") as f:
        yaml.safe_dump(pr_cfg, f, sort_keys=False)
    run_cmd([sys.executable, "prune_student.py", "--config", str(pr_yaml)], f"Table 4.4 Prune: {tag}")
    return RUNS_DIR / unpruned_name, RUNS_DIR / pruned_name


def patch_prune_student(uag_dir: Path) -> None:
    """Ensure explicit empty/null teacher_run_dir clears stale teacher paths from src_cfg."""
    ps_path = uag_dir / "prune_student.py"
    src = ps_path.read_text(encoding="utf-8")
    target = "    merged = {**defaults, **src_cfg, **{k: v for k, v in cfg.items() if v is not None}}"
    patch = (
        "    merged = {**defaults, **src_cfg, **{k: v for k, v in cfg.items() if v is not None}}\n"
        "    raw_trd = cfg.get('teacher_run_dir', '__UNSET__')\n"
        "    if raw_trd != '__UNSET__' and (raw_trd is None or str(raw_trd).strip().lower() in {'', 'none', 'null'}):\n"
        "        merged['teacher_run_dir'] = None\n"
        "        merged['teacher_weights'] = None\n"
    )
    if target in src and "raw_trd" not in src:
        ps_path.write_text(src.replace(target, patch, 1), encoding="utf-8")


def run_hrank_variant(
    tag: str,
    center_rate: float,
    use_kd_recovery: bool,
    student_dir: Path,
    teacher_dir: Path,
    data_root: Path,
    blacklist_path: Optional[Path],
) -> Path:
    with (UAG_DIR / "configs" / "prune_unet.yaml").open("r", encoding="utf-8") as f:
        pr_cfg = yaml.safe_load(f)
    run_name = f"abl_hrank_{tag}"
    pr_cfg.update(
        {
            "student_run_dir": str(student_dir),
            "teacher_run_dir": str(teacher_dir) if use_kd_recovery else "",
            "teacher_weights": str(teacher_dir / "best.weights.h5") if use_kd_recovery else None,
            "data_root": str(data_root),
            "blacklist": str(blacklist_path) if blacklist_path is not None else None,
            "output_dir": str(RUNS_DIR),
            "run_name": run_name,
            "center_rate": center_rate,
        }
    )
    pr_yaml = UAG_DIR / "configs" / f"resolved_{run_name}.yaml"
    with pr_yaml.open("w", encoding="utf-8") as f:
        yaml.safe_dump(pr_cfg, f, sort_keys=False)
    run_cmd([sys.executable, "prune_student.py", "--config", str(pr_yaml)], f"Table 4.5 Prune: {tag}")
    return RUNS_DIR / run_name


def main() -> None:
    code_root = locate_code_root()
    prepare_uag_workspace(code_root, UAG_DIR)
    patch_prune_student(UAG_DIR)

    teacher_dir = locate_run_dir("unet_teacher_rgb_64_1024")
    full_kd_unpruned_dir = locate_run_dir("unet_student_kd_rgb_f32")
    full_kd_pruned_dir = locate_run_dir("unet_student_kd_pruned_rgb_f32")

    data_root, blacklist_path = download_and_extract_dataset()

    # Run ONLY remaining Table 4.5 HRank bottleneck & recovery objective ablations (Table 4.4 already completed)
    u50_task = run_hrank_variant("uniform50_task", 0.50, False, full_kd_unpruned_dir, teacher_dir, data_root, blacklist_path)
    u50_kd = run_hrank_variant("uniform50_kd", 0.50, True, full_kd_unpruned_dir, teacher_dir, data_root, blacklist_path)
    m25_task = run_hrank_variant("mitigated25_task", 0.25, False, full_kd_unpruned_dir, teacher_dir, data_root, blacklist_path)

    t45_dirs = [
        ("Uniform (0.50) + Task-only", u50_task),
        ("Uniform (0.50) + Multi-level KD", u50_kd),
        ("Mitigated (0.25) + Task-only", m25_task),
        ("Mitigated (0.25) + Multi-level KD", full_kd_pruned_dir),
    ]
    t45_rows: list[dict] = []
    for label, r_dir in t45_dirs:
        reg = read_region(r_dir)
        stats = reg["model_stats"]
        t45_rows.append(
            {
                "variant": label,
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
            }
        )

    summary = {"table_4_5_hrank_ablation": t45_rows}
    with (WORK_DIR / "table_4_5_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n=== TABLE 4.5: HRANK BOTTLENECK & RECOVERY ABLATION ===")
    for r in t45_rows:
        print(
            f"{r['variant']:<34} TolIoU={r['tolerant_iou_pct']:>5.2f}% CentHit={r['centroid_hit_pct']:>5.2f}% "
            f"DilRec={r['dilated_recall_pct']:>5.2f}% mIoU={r['micro_iou_pct']:>5.2f}% ParamsM={r['params_m']:.3f} GFLOPs={r['gflops']:.3f}"
        )


if __name__ == "__main__":
    main()
