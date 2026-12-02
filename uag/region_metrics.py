"""Region-level sufficiency metrics (Family 1), overlap metrics (Family 2), and model stats."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Iterable, Optional

import numpy as np

try:
    from scipy.ndimage import distance_transform_edt as _scipy_edt
except ImportError:  # pragma: no cover
    _scipy_edt = None


def _exact_euclidean_dilate(mask: np.ndarray, radius: int) -> np.ndarray:
    """Dilate a binary 2D boolean mask by an exact Euclidean disk of integer radius."""
    if radius <= 0 or not np.any(mask):
        return mask
    if _scipy_edt is not None:
        return _scipy_edt(~mask) <= float(radius)

    # Pure-NumPy fallback when SciPy is unavailable.
    h, w = mask.shape
    ys, xs = np.nonzero(mask)
    grid_y, grid_x = np.ogrid[:h, :w]
    r2 = float(radius * radius)
    out = np.zeros_like(mask, dtype=bool)
    for py, px in zip(ys, xs):
        out |= ((grid_y - py) ** 2 + (grid_x - px) ** 2) <= r2
    return out


def _summarize_positive_patches(records: list[dict[str, float | bool]]) -> dict[str, Any]:
    """Aggregate Family 1 and per-subset micro Family 2 metrics over positive records."""
    count = len(records)
    if count == 0:
        return {
            "count": 0,
            "tolerant_iou_rate": None,
            "centroid_hit_rate": None,
            "dilated_recall": None,
            "micro_iou": None,
            "micro_dice": None,
            "micro_precision": None,
            "micro_recall": None,
        }

    tp = sum(float(r["tp"]) for r in records)
    fp = sum(float(r["fp"]) for r in records)
    fn = sum(float(r["fn"]) for r in records)
    return {
        "count": count,
        "tolerant_iou_rate": float(np.mean([bool(r["tolerant_iou"]) for r in records])),
        "centroid_hit_rate": float(np.mean([bool(r["centroid_hit"]) for r in records])),
        "dilated_recall": float(np.mean([float(r["dilated_recall"]) for r in records])),
        "micro_iou": float(tp / (tp + fp + fn)) if (tp + fp + fn) > 0 else 0.0,
        "micro_dice": float((2.0 * tp) / (2.0 * tp + fp + fn)) if (2.0 * tp + fp + fn) > 0 else 0.0,
        "micro_precision": float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0,
        "micro_recall": float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0,
    }


def evaluate_region_metrics(
    y_true_patches: Iterable[np.ndarray],
    y_pred_patches: Iterable[np.ndarray],
    threshold: float = 0.5,
    tau: float = 0.5,
    alpha: float = 0.1,
    small_max: int = 64,
    medium_max: int = 512,
) -> dict[str, Any]:
    """Compute Family 1 region sufficiency, Family 2 micro overlap, and regime breakdowns.

    Parameters
    ----------
    y_true_patches:
        Iterable of ground-truth masks `(H, W)` or `(H, W, 1)`.
    y_pred_patches:
        Iterable of predicted probability maps or masks `(H, W)` or `(H, W, 1)`.
    threshold:
        Binarization threshold applied to `y_pred` (default `0.5`).
    tau:
        Tolerant IoU match threshold (default `0.5`).
    alpha:
        Proportional dilation factor relative to equivalent circular diameter (default `0.1`).
    small_max:
        Upper exclusive pixel-area bound for the `small` scar regime (`|G| < small_max`).
    medium_max:
        Upper exclusive pixel-area bound for the `medium` scar regime (`small_max <= |G| < medium_max`).
    """
    pos_records: list[dict[str, float | bool]] = []
    regime_records: dict[str, list[dict[str, float | bool]]] = {
        "small": [],
        "medium": [],
        "large": [],
    }

    total_tp = 0.0
    total_fp = 0.0
    total_fn = 0.0
    empty_count = 0
    empty_fp_count = 0

    for raw_gt, raw_pred in zip(y_true_patches, y_pred_patches):
        gt = np.squeeze(np.asarray(raw_gt)) >= 0.5
        pred = np.squeeze(np.asarray(raw_pred)) >= float(threshold)

        tp = float(np.sum(gt & pred))
        fp = float(np.sum((~gt) & pred))
        fn = float(np.sum(gt & (~pred)))
        total_tp += tp
        total_fp += fp
        total_fn += fn

        gt_area = int(np.sum(gt))
        pred_area = int(np.sum(pred))

        if gt_area == 0:
            empty_count += 1
            if pred_area > 0:
                empty_fp_count += 1
            continue

        union = float(np.sum(gt | pred))
        patch_iou = (tp / union) if union > 0 else 0.0
        tolerant_hit = patch_iou >= float(tau)

        if pred_area > 0:
            py, px = np.nonzero(pred)
            cy = int(round(float(np.mean(py))))
            cx = int(round(float(np.mean(px))))
            cy = min(max(cy, 0), gt.shape[0] - 1)
            cx = min(max(cx, 0), gt.shape[1] - 1)
            centroid_hit = bool(gt[cy, cx])
        else:
            centroid_hit = False

        radius = int(math.ceil(float(alpha) * 2.0 * math.sqrt(gt_area / math.pi)))
        dilated_pred = _exact_euclidean_dilate(pred, radius)
        dilated_recall = float(np.sum(gt & dilated_pred) / gt_area)

        rec: dict[str, float | bool] = {
            "tolerant_iou": tolerant_hit,
            "centroid_hit": centroid_hit,
            "dilated_recall": dilated_recall,
            "tp": tp,
            "fp": fp,
            "fn": fn,
        }
        pos_records.append(rec)

        if gt_area < small_max:
            regime_records["small"].append(rec)
        elif gt_area < medium_max:
            regime_records["medium"].append(rec)
        else:
            regime_records["large"].append(rec)

    pos_summary = _summarize_positive_patches(pos_records)
    med_large_records = regime_records["medium"] + regime_records["large"]

    micro_denom_iou = total_tp + total_fp + total_fn
    micro_denom_dice = 2.0 * total_tp + total_fp + total_fn
    micro_denom_prec = total_tp + total_fp
    micro_denom_rec = total_tp + total_fn

    return {
        "threshold": float(threshold),
        "tau": float(tau),
        "alpha": float(alpha),
        "small_max": int(small_max),
        "medium_max": int(medium_max),
        "positive_patch_count": pos_summary["count"],
        "tolerant_iou_rate": pos_summary["tolerant_iou_rate"],
        "centroid_hit_rate": pos_summary["centroid_hit_rate"],
        "dilated_recall": pos_summary["dilated_recall"],
        "empty_patch_count": empty_count,
        "empty_patch_fp_count": empty_fp_count,
        "empty_patch_fp_rate": float(empty_fp_count / empty_count) if empty_count > 0 else 0.0,
        "micro_iou": float(total_tp / micro_denom_iou) if micro_denom_iou > 0 else 0.0,
        "micro_dice": float((2.0 * total_tp) / micro_denom_dice) if micro_denom_dice > 0 else 0.0,
        "micro_precision": float(total_tp / micro_denom_prec) if micro_denom_prec > 0 else 0.0,
        "micro_recall": float(total_tp / micro_denom_rec) if micro_denom_rec > 0 else 0.0,
        "regimes": {
            "small": _summarize_positive_patches(regime_records["small"]),
            "medium": _summarize_positive_patches(regime_records["medium"]),
            "large": _summarize_positive_patches(regime_records["large"]),
            "medium_large": _summarize_positive_patches(med_large_records),
        },
    }


def estimate_model_stats(
    model,
    weights_path: Optional[str | Path] = None,
) -> dict[str, Any]:
    """Compute parameter count, analytical Conv2D/Conv2DTranspose FLOPs, and checkpoint MB."""
    from tensorflow.keras import layers

    total_flops = 0
    for layer in model.layers:
        if isinstance(layer, (layers.Conv2D, layers.Conv2DTranspose)):
            out_shape = layer.output.shape if hasattr(layer, "output") else layer.output_shape
            in_shape = layer.input.shape if hasattr(layer, "input") else layer.input_shape
            h_out = int(out_shape[1])
            w_out = int(out_shape[2])
            c_out = int(out_shape[3])
            c_in = int(in_shape[3])
            kh, kw = (int(layer.kernel_size[0]), int(layer.kernel_size[1]))
            total_flops += 2 * h_out * w_out * kh * kw * c_in * c_out

    params = int(model.count_params())
    ckpt_mb: Optional[float] = None
    if weights_path is not None and Path(weights_path).is_file():
        ckpt_mb = round(Path(weights_path).stat().st_size / (1024 * 1024), 4)

    return {
        "params": params,
        "flops": int(total_flops),
        "gflops": round(total_flops / 1e9, 6),
        "checkpoint_mb": ckpt_mb,
        "fp32_weights_mb": round((params * 4) / (1024 * 1024), 4),
    }
