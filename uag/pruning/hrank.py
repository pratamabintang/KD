"""HRank structured filter pruning and coupled weight slicing for Plain U-Net."""

from __future__ import annotations

from typing import Optional

import numpy as np

from uag.models.unet import UNET_PRUNABLE_UNITS


def _unit_probe_layer_name(unit: str) -> str:
    """Return the post-activation layer name whose feature map represents `unit`."""
    if unit.endswith("_deconv"):
        return unit
    return f"{unit}_act"


def compute_hrank_scores(
    model,
    tf_ds,
    num_batches: int = 10,
) -> dict[str, np.ndarray]:
    """Estimate HRank importance scores (mean matrix rank per filter) for all 14 U-Net units."""
    from tensorflow import keras

    probe_outputs = [model.get_layer(_unit_probe_layer_name(u)).output for u in UNET_PRUNABLE_UNITS]
    probe = keras.Model(inputs=model.input, outputs=probe_outputs, name=f"{model.name}_hrank_probe")

    rank_sums: dict[str, np.ndarray] = {}
    sample_count = 0

    for batch_idx, batch in enumerate(tf_ds):
        if batch_idx >= num_batches:
            break
        x = batch[0] if isinstance(batch, (tuple, list)) else batch
        feats = probe(x, training=False)
        batch_n = int(x.shape[0])
        sample_count += batch_n

        for unit, f_map in zip(UNET_PRUNABLE_UNITS, feats):
            arr = np.asarray(f_map, dtype=np.float32)  # (B, H, W, C)
            c_dim = arr.shape[-1]
            if unit not in rank_sums:
                rank_sums[unit] = np.zeros(c_dim, dtype=np.float64)
            for b in range(arr.shape[0]):
                for c in range(c_dim):
                    rank_sums[unit][c] += float(np.linalg.matrix_rank(arr[b, :, :, c]))

    if sample_count == 0:
        raise ValueError("HRank scoring received zero samples from dataset.")
    return {unit: scores / float(sample_count) for unit, scores in rank_sums.items()}


def select_keep_indices(
    scores: dict[str, np.ndarray],
    prune_rate: float = 0.5,
    center_rate: float = 0.25,
    min_channels: int = 2,
    per_unit_rates: Optional[dict[str, float]] = None,
) -> tuple[dict[str, list[int]], dict[str, int]]:
    """Select sorted surviving channel indices and widths for every prunable unit."""
    keep_indices: dict[str, list[int]] = {}
    channel_cfg: dict[str, int] = {}

    for unit in UNET_PRUNABLE_UNITS:
        unit_scores = np.asarray(scores[unit], dtype=np.float64)
        total_c = int(unit_scores.shape[0])
        if per_unit_rates is not None and unit in per_unit_rates:
            rate = float(per_unit_rates[unit])
        elif unit in {"center_1", "center_2"}:
            rate = float(center_rate)
        else:
            rate = float(prune_rate)

        if not (0.0 <= rate < 1.0):
            raise ValueError(f"Compression rate for {unit!r} must be in [0, 1), got {rate}.")

        keep_k = max(min(int(min_channels), total_c), int(round(total_c * (1.0 - rate))))
        keep_k = min(keep_k, total_c)

        # Deterministic tie-breaking: preserve original channel order on equal ranks.
        ranked = np.argsort(-unit_scores, kind="mergesort")
        kept = sorted(int(i) for i in ranked[:keep_k])
        keep_indices[unit] = kept
        channel_cfg[unit] = len(kept)

    return keep_indices, channel_cfg


def concat_keep_indices(keep_a: list[int], orig_a: int, keep_b: list[int]) -> list[int]:
    """Map kept channels of two concatenated branches [A, B] into merged channel indices."""
    return [int(i) for i in keep_a] + [int(orig_a) + int(j) for j in keep_b]


def _copy_conv2d(src_layer, dst_layer, in_idx: list[int], out_idx: list[int]) -> None:
    """Slice Conv2D weights `(kH, kW, C_in, C_out)` and bias `(C_out,)`."""
    weights = src_layer.get_weights()
    kernel = weights[0][:, :, in_idx, :][:, :, :, out_idx]
    if len(weights) > 1:
        bias = weights[1][out_idx]
        dst_layer.set_weights([kernel, bias])
    else:
        dst_layer.set_weights([kernel])


def _copy_conv2d_transpose(src_layer, dst_layer, in_idx: list[int], out_idx: list[int]) -> None:
    """Slice Conv2DTranspose weights `(kH, kW, C_out, C_in)` and bias `(C_out,)`."""
    weights = src_layer.get_weights()
    kernel = weights[0][:, :, out_idx, :][:, :, :, in_idx]
    if len(weights) > 1:
        bias = weights[1][out_idx]
        dst_layer.set_weights([kernel, bias])
    else:
        dst_layer.set_weights([kernel])


def _copy_bn(src_layer, dst_layer, idx: list[int]) -> None:
    """Slice BatchNormalization parameters `[gamma, beta, moving_mean, moving_variance]`."""
    dst_layer.set_weights([w[idx] for w in src_layer.get_weights()])


def slice_unet_weights(
    src_model,
    dst_model,
    keep_indices: dict[str, list[int]],
) -> None:
    """Transfer exact surviving weight slices from `src_model` into thinner `dst_model`."""
    orig_channels = {
        unit: int(src_model.get_layer(unit).filters)
        for unit in UNET_PRUNABLE_UNITS
    }
    in_c = int(src_model.input.shape[-1])
    input_idx = list(range(in_c))

    conv_pairs = [
        ("conv1_1", input_idx),
        ("conv1_2", keep_indices["conv1_1"]),
        ("conv2_1", keep_indices["conv1_2"]),
        ("conv2_2", keep_indices["conv2_1"]),
        ("conv3_1", keep_indices["conv2_2"]),
        ("conv3_2", keep_indices["conv3_1"]),
        ("conv4_1", keep_indices["conv3_2"]),
        ("conv4_2", keep_indices["conv4_1"]),
        ("center_1", keep_indices["conv4_2"]),
        ("center_2", keep_indices["center_1"]),
    ]
    for unit, in_idx in conv_pairs:
        out_idx = keep_indices[unit]
        _copy_conv2d(src_model.get_layer(unit), dst_model.get_layer(unit), in_idx, out_idx)
        bn_name = f"{unit}_bn"
        _copy_bn(src_model.get_layer(bn_name), dst_model.get_layer(bn_name), out_idx)

    # Decoder transposed convolutions and skip concatenations.
    _copy_conv2d_transpose(
        src_model.get_layer("up1_deconv"),
        dst_model.get_layer("up1_deconv"),
        keep_indices["center_2"],
        keep_indices["up1_deconv"],
    )
    up1_keep = concat_keep_indices(
        keep_indices["up1_deconv"], orig_channels["up1_deconv"], keep_indices["conv4_2"]
    )

    _copy_conv2d_transpose(
        src_model.get_layer("up2_deconv"),
        dst_model.get_layer("up2_deconv"),
        up1_keep,
        keep_indices["up2_deconv"],
    )
    up2_keep = concat_keep_indices(
        keep_indices["up2_deconv"], orig_channels["up2_deconv"], keep_indices["conv3_2"]
    )

    _copy_conv2d_transpose(
        src_model.get_layer("up3_deconv"),
        dst_model.get_layer("up3_deconv"),
        up2_keep,
        keep_indices["up3_deconv"],
    )
    up3_keep = concat_keep_indices(
        keep_indices["up3_deconv"], orig_channels["up3_deconv"], keep_indices["conv2_2"]
    )

    _copy_conv2d_transpose(
        src_model.get_layer("up4_deconv"),
        dst_model.get_layer("up4_deconv"),
        up3_keep,
        keep_indices["up4_deconv"],
    )
    up4_keep = concat_keep_indices(
        keep_indices["up4_deconv"], orig_channels["up4_deconv"], keep_indices["conv1_2"]
    )

    _copy_conv2d(src_model.get_layer("final"), dst_model.get_layer("final"), up4_keep, [0])
