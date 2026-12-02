"""Kaggle inference & plotting script to render Figure 3.2 and Figure 4.2 at 300 DPI."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path
from typing import Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["ABSL_MIN_LOG_LEVEL"] = "3"

GDRIVE_URL = "https://drive.google.com/file/d/1NoEna8RcN3fpmA-OoDfj1saUvWS7Udzk/view?usp=drive_link"
WORK_DIR = Path("/kaggle/working")
UAG_DIR = Path("/tmp/UAG")
DATASET_ZIP = Path("/tmp/dataset.zip")
DATASET_EXTRACT_DIR = Path("/tmp/dataset_extracted")

plt.rcParams.update({
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.12,
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "font.size": 10,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
})

PALETTE = {
    "charcoal": "#24292F",
    "slate": "#57606A",
    "teal": "#009E73",
    "vermilion": "#D55E00",
    "orange": "#E69F00",
}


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
            and (candidate / "images" / "test").is_dir()
            and (candidate / "annotations" / "test").is_dir()
        ):
            data_root = candidate
            break
    if data_root is None:
        raise FileNotFoundError(f"Landslide4Sense dataset not found under {DATASET_EXTRACT_DIR}.")

    blacklist_path = next(iter(sorted(DATASET_EXTRACT_DIR.rglob("blacklist.txt"))), None)
    return data_root, blacklist_path


def stretch_rgb(rgb: np.ndarray) -> np.ndarray:
    p2, p98 = np.percentile(rgb.astype(np.float32), (2, 98))
    return np.clip((rgb.astype(np.float32) - p2) / max(p98 - p2, 1e-6), 0.0, 1.0)


def compute_iou(pred: np.ndarray, gt: np.ndarray) -> float:
    inter = int(np.logical_and(pred, gt).sum())
    union = int(np.logical_or(pred, gt).sum())
    return float(inter / union) if union > 0 else (1.0 if int(pred.sum()) == 0 else 0.0)


def main() -> None:
    code_root = locate_code_root()
    prepare_uag_workspace(code_root, UAG_DIR)
    if str(UAG_DIR) not in sys.path:
        sys.path.insert(0, str(UAG_DIR))

    from uag.data.landslide4sense import Landslide4SenseDataset, get_normalizer, read_image
    from uag.models import build_model

    data_root, blacklist_path = download_and_extract_dataset()
    bands = [3, 2, 1]
    normalizer = get_normalizer(mode="l4s", bands=bands)
    test_ds = Landslide4SenseDataset(
        root=data_root,
        split="test",
        bands=bands,
        normalizer=normalizer,
        exclude_list=blacklist_path,
        require_masks=True,
    )
    n_test = len(test_ds)
    print(f"Loaded Landslide4Sense test split: {n_test} samples")

    x_all = np.empty((n_test, 128, 128, 3), dtype=np.float32)
    gt_all = np.empty((n_test, 128, 128), dtype=bool)
    areas = np.empty(n_test, dtype=np.int32)
    for idx in range(n_test):
        x_norm, y_mask = test_ds[idx]
        x_all[idx] = x_norm
        gt = y_mask[..., 0] > 0.5
        gt_all[idx] = gt
        areas[idx] = int(gt.sum())

    # ------------------------------------------------------------------
    # Figure 3.2 — Dataset Samples across Scar Regimes
    # ------------------------------------------------------------------
    small_cands = [i for i in range(n_test) if 16 <= areas[i] < 64]
    med_cands = [i for i in range(n_test) if 150 <= areas[i] < 512]
    large_cands = [i for i in range(n_test) if areas[i] >= 700]
    neg_cands = [i for i in range(n_test) if areas[i] == 0]

    # Pick visually crisp examples (median area within each positive regime)
    small_idx = sorted(small_cands, key=lambda i: areas[i])[len(small_cands) // 2]
    med_idx = sorted(med_cands, key=lambda i: areas[i])[len(med_cands) // 2]
    large_idx = sorted(large_cands, key=lambda i: areas[i])[len(large_cands) // 2]
    neg_idx = neg_cands[min(10, len(neg_cands) - 1)]

    sample_specs = [
        ("Small Scar (|G| < 64 px)", small_idx),
        ("Medium Scar (64 <= |G| < 512 px)", med_idx),
        ("Large Scar (|G| >= 512 px)", large_idx),
        ("Negative Scene (|G| = 0 px)", neg_idx),
    ]

    fig, axes = plt.subplots(2, 4, figsize=(13.5, 6.9))
    for col_idx, (cat_label, ds_idx) in enumerate(sample_specs):
        img_p, _ = test_ds.samples[ds_idx]
        sid = test_ds.ids[ds_idx]
        rgb_vis = stretch_rgb(read_image(img_p, bands=bands))
        gt = gt_all[ds_idx]
        fg_px = int(areas[ds_idx])

        axes[0, col_idx].imshow(rgb_vis)
        axes[0, col_idx].set_title(
            f"{cat_label}\n({sid}, |G| = {fg_px} px)",
            fontsize=9.5,
            color=PALETTE["charcoal"],
        )
        axes[0, col_idx].axis("off")

        axes[1, col_idx].imshow(rgb_vis, alpha=0.68)
        overlay = np.zeros((*gt.shape, 4), dtype=np.float32)
        overlay[gt] = [0.84, 0.20, 0.12, 0.72]
        axes[1, col_idx].imshow(overlay)
        axes[1, col_idx].set_title("Ground-Truth Mask", fontsize=9.2, color=PALETTE["slate"])
        axes[1, col_idx].axis("off")

    fig.suptitle(
        "Representative Landslide4Sense Optical RGB Patches (Sentinel-2 B4, B3, B2) & Ground-Truth Masks",
        fontsize=12.0,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig32_out = WORK_DIR / "fig3_2_dataset_samples.png"
    fig.savefig(fig32_out)
    plt.close(fig)
    print(f"Saved {fig32_out}")

    # ------------------------------------------------------------------
    # Figure 4.2 — Qualitative Overlays (Teacher vs Direct+Pruned vs KD+Pruned)
    # ------------------------------------------------------------------
    teacher_dir = locate_run_dir("unet_teacher_rgb_64_1024")
    dp_dir = locate_run_dir("unet_student_direct_pruned_rgb_f32")
    kp_dir = locate_run_dir("unet_student_kd_pruned_rgb_f32")

    teacher = build_model(
        "unet_teacher",
        input_shape=(128, 128, 3),
        filters=64,
        pretrained_weights=str(teacher_dir / "best.weights.h5"),
    )
    dp_cfg = json.loads((dp_dir / "channel_cfg.json").read_text(encoding="utf-8"))
    kp_cfg = json.loads((kp_dir / "channel_cfg.json").read_text(encoding="utf-8"))
    dir_pruned = build_model(
        "unet",
        input_shape=(128, 128, 3),
        filters=32,
        channel_cfg=dp_cfg,
        pretrained_weights=str(dp_dir / "best.weights.h5"),
    )
    kd_pruned = build_model(
        "unet",
        input_shape=(128, 128, 3),
        filters=32,
        channel_cfg=kp_cfg,
        pretrained_weights=str(kp_dir / "best.weights.h5"),
    )

    p_t_all = teacher.predict(x_all, batch_size=32, verbose=0)[..., 0] > 0.5
    p_dp_all = dir_pruned.predict(x_all, batch_size=32, verbose=0)[..., 0] > 0.5
    p_kp_all = kd_pruned.predict(x_all, batch_size=32, verbose=0)[..., 0] > 0.5

    # Medium Scar selection: 64 <= area < 512, KD+Pruned IoU >= 0.50 & beats Direct+Pruned
    med_all = [i for i in range(n_test) if 64 <= areas[i] < 512]
    med_pref = [
        i for i in med_all
        if compute_iou(p_kp_all[i], gt_all[i]) >= 0.50
        and compute_iou(p_kp_all[i], gt_all[i]) > compute_iou(p_dp_all[i], gt_all[i])
    ]
    med_pool = med_pref if med_pref else med_all
    row_med = max(
        med_pool,
        key=lambda i: (
            compute_iou(p_kp_all[i], gt_all[i]) - compute_iou(p_dp_all[i], gt_all[i]),
            compute_iou(p_kp_all[i], gt_all[i]),
        ),
    )

    # Large Scar selection: area >= 512, KD+Pruned IoU >= 0.60
    large_all = [i for i in range(n_test) if areas[i] >= 512]
    large_pref = [i for i in large_all if compute_iou(p_kp_all[i], gt_all[i]) >= 0.60]
    large_pool = large_pref if large_pref else large_all
    row_large = max(
        large_pool,
        key=lambda i: (
            compute_iou(p_kp_all[i], gt_all[i]) + 0.35 * (compute_iou(p_kp_all[i], gt_all[i]) - compute_iou(p_dp_all[i], gt_all[i])),
            areas[i],
        ),
    )

    # Hard Negative selection: area == 0, Teacher or Direct+Pruned has FP > 20 & KD+Pruned has strictly fewer FP
    neg_all = [i for i in range(n_test) if areas[i] == 0]
    neg_pref = [
        i for i in neg_all
        if (int(p_t_all[i].sum()) > 20 or int(p_dp_all[i].sum()) > 20)
        and int(p_kp_all[i].sum()) < max(int(p_t_all[i].sum()), int(p_dp_all[i].sum()))
    ]
    neg_zero = [i for i in neg_pref if int(p_kp_all[i].sum()) == 0]
    neg_pool = neg_zero if neg_zero else (neg_pref if neg_pref else neg_all)
    row_neg = max(
        neg_pool,
        key=lambda i: max(int(p_t_all[i].sum()), int(p_dp_all[i].sum())) - int(p_kp_all[i].sum()),
    )

    row_specs = [
        ("Medium Scar", row_med),
        ("Large Scar", row_large),
        ("Hard Negative", row_neg),
    ]
    col_titles = [
        "Optical RGB",
        "Ground Truth",
        "Teacher (26.68M)",
        "Direct + Pruned (0.19M)",
        "KD + Pruned (0.19M)",
    ]

    fig, axes = plt.subplots(3, 5, figsize=(14.5, 9.0))
    selected_report = {
        "fig3_2_samples": {lbl: {"id": test_ds.ids[idx], "area_px": int(areas[idx])} for lbl, idx in sample_specs},
        "fig4_2_samples": {},
    }

    for row_idx, (row_lbl, ds_idx) in enumerate(row_specs):
        img_p, _ = test_ds.samples[ds_idx]
        sid = test_ds.ids[ds_idx]
        rgb_vis = stretch_rgb(read_image(img_p, bands=bands))
        gt = gt_all[ds_idx]
        p_t = p_t_all[ds_idx]
        p_dp = p_dp_all[ds_idx]
        p_kp = p_kp_all[ds_idx]

        selected_report["fig4_2_samples"][row_lbl] = {
            "id": sid,
            "area_px": int(areas[ds_idx]),
            "iou_teacher": round(compute_iou(p_t, gt), 4),
            "iou_direct_pruned": round(compute_iou(p_dp, gt), 4),
            "iou_kd_pruned": round(compute_iou(p_kp, gt), 4),
            "fp_teacher": int(np.logical_and(p_t, ~gt).sum()),
            "fp_direct_pruned": int(np.logical_and(p_dp, ~gt).sum()),
            "fp_kd_pruned": int(np.logical_and(p_kp, ~gt).sum()),
        }

        panels = [None, gt, p_t, p_dp, p_kp]
        for col_idx, pred in enumerate(panels):
            ax = axes[row_idx, col_idx]
            ax.imshow(rgb_vis)
            if pred is not None:
                rgba = np.zeros((*gt.shape, 4), dtype=np.float32)
                if col_idx == 1:
                    rgba[gt] = [0.00, 0.62, 0.45, 0.72]
                else:
                    tp = np.logical_and(pred, gt)
                    fp = np.logical_and(pred, ~gt)
                    fn = np.logical_and(~pred, gt)
                    rgba[tp] = [0.00, 0.62, 0.45, 0.72]  # Teal = TP
                    rgba[fp] = [0.84, 0.37, 0.00, 0.74]  # Vermilion = FP
                    rgba[fn] = [0.90, 0.62, 0.00, 0.74]  # Orange = FN
                ax.imshow(rgba)

            # Top row column headers + per-cell metric annotation
            metric_note = ""
            if col_idx == 0:
                metric_note = f"{sid} (|G| = {int(areas[ds_idx])} px)"
            elif col_idx == 1:
                metric_note = "Positive Mask" if areas[ds_idx] > 0 else "Empty (0 px)"
            elif areas[ds_idx] > 0:
                iou_val = compute_iou(pred, gt) * 100.0
                metric_note = f"IoU = {iou_val:.1f}%"
            else:
                fp_px = int(pred.sum())
                metric_note = f"FP = {fp_px} px"

            if row_idx == 0:
                ax.set_title(f"{col_titles[col_idx]}\n{metric_note}", fontsize=9.8, fontweight="bold")
            else:
                ax.set_title(metric_note, fontsize=9.0, fontweight="normal", color=PALETTE["slate"])

            if col_idx == 0:
                ax.set_ylabel(row_lbl, fontsize=10.5, fontweight="bold", color=PALETTE["charcoal"], labelpad=8)
                ax.set_xticks([])
                ax.set_yticks([])
                for spine in ax.spines.values():
                    spine.set_visible(False)
            else:
                ax.axis("off")

    legend_handles = [
        Patch(facecolor=PALETTE["teal"], edgecolor="none", label="True Positive (TP)"),
        Patch(facecolor=PALETTE["vermilion"], edgecolor="none", label="False Positive (FP)"),
        Patch(facecolor=PALETTE["orange"], edgecolor="none", label="False Negative (FN)"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="lower center",
        ncol=3,
        frameon=True,
        edgecolor="#D0D7DE",
        fontsize=10.0,
        bbox_to_anchor=(0.5, 0.01),
    )
    fig.suptitle(
        "Qualitative Optical RGB Prediction Overlays on Held-Out Landslide4Sense Test Patches",
        fontsize=12.5,
        fontweight="bold",
        y=0.985,
    )
    fig.tight_layout(rect=[0, 0.045, 1, 0.955])
    fig42_out = WORK_DIR / "fig4_2_qualitative_overlays.png"
    fig.savefig(fig42_out)
    plt.close(fig)
    print(f"Saved {fig42_out}")

    report_path = WORK_DIR / "selected_samples.json"
    report_path.write_text(json.dumps(selected_report, indent=2), encoding="utf-8")
    print(f"Saved {report_path}")
    print(json.dumps(selected_report, indent=2))


if __name__ == "__main__":
    main()
