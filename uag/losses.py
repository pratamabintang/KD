"""Segmentation loss functions implemented with pure TensorFlow ops."""

from __future__ import annotations

import tensorflow as tf
from tensorflow import keras


def dice_coefficient(y_true, y_pred, smooth: float = 1.0):
    """Global soft Dice coefficient over all pixels in the batch."""
    y_pred = tf.cast(y_pred, tf.float32)
    y_true = tf.cast(y_true, y_pred.dtype)
    y_true_f = tf.reshape(y_true, [-1])
    y_pred_f = tf.reshape(y_pred, [-1])
    intersection = tf.reduce_sum(y_true_f * y_pred_f)
    return (2.0 * intersection + smooth) / (
        tf.reduce_sum(y_true_f) + tf.reduce_sum(y_pred_f) + smooth
    )


def dice_loss(y_true, y_pred, smooth: float = 1.0):
    """Soft Dice loss (1 - dice_coefficient)."""
    return 1.0 - dice_coefficient(y_true, y_pred, smooth=smooth)


def bce_dice_loss(y_true, y_pred):
    """Combined binary cross-entropy and soft Dice loss."""
    y_pred = tf.cast(y_pred, tf.float32)
    y_true = tf.cast(y_true, y_pred.dtype)
    bce = keras.losses.binary_crossentropy(y_true, y_pred)
    return tf.reduce_mean(bce) + dice_loss(y_true, y_pred)


def tversky_index(y_true, y_pred, alpha: float = 0.7, smooth: float = 1.0):
    """Global Tversky index (default alpha=0.7).

    `alpha` weights false negatives and `(1 - alpha)` weights false positives;
    with `alpha > 0.5`, false negatives are penalized more heavily, favoring recall
    on the rare landslide class.
    """
    y_pred = tf.cast(y_pred, tf.float32)
    y_true = tf.cast(y_true, y_pred.dtype)
    y_true_f = tf.reshape(y_true, [-1])
    y_pred_f = tf.reshape(y_pred, [-1])
    true_pos = tf.reduce_sum(y_true_f * y_pred_f)
    false_neg = tf.reduce_sum(y_true_f * (1.0 - y_pred_f))
    false_pos = tf.reduce_sum((1.0 - y_true_f) * y_pred_f)
    return (true_pos + smooth) / (
        true_pos + alpha * false_neg + (1.0 - alpha) * false_pos + smooth
    )


def tversky_loss(y_true, y_pred, alpha: float = 0.7, smooth: float = 1.0):
    """Tversky loss `1 - tversky_index` (default alpha=0.7)."""
    return 1.0 - tversky_index(y_true, y_pred, alpha=alpha, smooth=smooth)


def focal_tversky_loss(
    y_true,
    y_pred,
    alpha: float = 0.7,
    gamma: float = 0.75,
    smooth: float = 1.0,
):
    """Focal Tversky loss `(1 - tversky_index)^gamma` (defaults alpha=0.7, gamma=0.75)."""
    # Clamp base to >= 0 to prevent NaN gradients from tiny negative float rounding.
    base = tf.maximum(1.0 - tversky_index(y_true, y_pred, alpha=alpha, smooth=smooth), 0.0)
    return tf.pow(base, gamma)


def structure_loss(y_true, y_pred, kernel_size: int = 31, edge_weight: float = 5.0):
    """PraNet-style structure loss (weighted BCE + weighted IoU) for NHWC probabilities.

    Port notes relative to the PyTorch reference:
    - Models end with a sigmoid activation, so `y_pred` contains probabilities rather
      than logits; BCE is computed directly from clipped probabilities.
    - Inputs are NHWC, so spatial reductions sum over axes `[1, 2]`.
    - Explicit zero-padding + VALID `avg_pool2d` matches PyTorch `count_include_pad=True`.
    - Uses per-pixel weighted BCE (`reduction='none'` semantics) rather than PyTorch's
      deprecated `reduce='none'` truthiness quirk that collapsed BCE before weighting.
    """
    y_pred = tf.cast(y_pred, tf.float32)
    y_true = tf.cast(y_true, tf.float32)

    pad = kernel_size // 2
    padded = tf.pad(y_true, [[0, 0], [pad, pad], [pad, pad], [0, 0]])
    local_mean = tf.nn.avg_pool2d(padded, ksize=kernel_size, strides=1, padding="VALID")
    weit = 1.0 + edge_weight * tf.abs(local_mean - y_true)

    eps = 1e-7
    p = tf.clip_by_value(y_pred, eps, 1.0 - eps)
    bce = -(y_true * tf.math.log(p) + (1.0 - y_true) * tf.math.log(1.0 - p))
    wbce = tf.reduce_sum(weit * bce, axis=[1, 2]) / tf.reduce_sum(weit, axis=[1, 2])

    inter = tf.reduce_sum(p * y_true * weit, axis=[1, 2])
    union = tf.reduce_sum((p + y_true) * weit, axis=[1, 2])
    wiou = 1.0 - (inter + 1.0) / (union - inter + 1.0)
    return tf.reduce_mean(wbce + wiou)


def _pearson_cosine(a, b, axis: int = -1, eps: float = 1e-6):
    """Row- or column-wise centered cosine similarity (Pearson correlation)."""
    a_centered = a - tf.reduce_mean(a, axis=axis, keepdims=True)
    b_centered = b - tf.reduce_mean(b, axis=axis, keepdims=True)
    num = tf.reduce_sum(a_centered * b_centered, axis=axis)
    denom = tf.sqrt(
        tf.maximum(tf.reduce_sum(tf.square(a_centered), axis=axis), eps)
        * tf.maximum(tf.reduce_sum(tf.square(b_centered), axis=axis), eps)
    )
    return num / tf.maximum(denom, eps)


def dist_loss_binary(
    y_teacher,
    y_student,
    tau: float = 1.0,
    beta: float = 1.0,
    gamma: float = 1.0,
    teacher_is_prob: bool = True,
    eps: float = 1e-6,
):
    """Binary Decoupled and Relational Knowledge Distillation (DIST) loss.

    Embeds scalar binary logits z into two-class logits [0, z] / tau and combines
    inter-class and intra-class Pearson correlation distances scaled by tau^2.
    """
    p_s = tf.clip_by_value(tf.cast(y_student, tf.float32), eps, 1.0 - eps)
    z_s = tf.math.log(p_s) - tf.math.log(1.0 - p_s)

    t_val = tf.cast(y_teacher, tf.float32)
    if teacher_is_prob:
        p_t = tf.clip_by_value(t_val, eps, 1.0 - eps)
        z_t = tf.math.log(p_t) - tf.math.log(1.0 - p_t)
    else:
        z_t = t_val

    z_s_flat = tf.reshape(z_s, [-1, 1])
    z_t_flat = tf.reshape(z_t, [-1, 1])
    logits_s = tf.concat([tf.zeros_like(z_s_flat), z_s_flat], axis=-1)
    logits_t = tf.concat([tf.zeros_like(z_t_flat), z_t_flat], axis=-1)

    tau_f = tf.cast(tau, tf.float32)
    y_s = tf.nn.softmax(logits_s / tau_f, axis=-1)
    y_t = tf.nn.softmax(logits_t / tau_f, axis=-1)

    inter_loss = 1.0 - tf.reduce_mean(_pearson_cosine(y_s, y_t, axis=-1, eps=eps))
    intra_loss = 1.0 - tf.reduce_mean(
        _pearson_cosine(tf.transpose(y_s), tf.transpose(y_t), axis=-1, eps=eps)
    )
    return tf.square(tau_f) * (
        tf.cast(beta, tf.float32) * inter_loss + tf.cast(gamma, tf.float32) * intra_loss
    )


def feature_kd_loss(
    projected_student_feats,
    teacher_feats,
    metric: str = "mse",
    eps: float = 1e-6,
):
    """Stage-averaged FitNets-style feature alignment loss across encoder stages."""
    metric_key = metric.lower()
    if metric_key not in {"mse", "cosine"}:
        raise ValueError(f"Unknown feature KD metric {metric!r}. Choose from ['cosine', 'mse'].")

    stage_losses = []
    for f_s, f_t in zip(projected_student_feats, teacher_feats):
        f_s_f = tf.cast(f_s, tf.float32)
        f_t_f = tf.cast(f_t, tf.float32)
        if metric_key == "mse":
            stage_losses.append(tf.reduce_mean(tf.math.squared_difference(f_s_f, f_t_f)))
        else:
            s_norm = tf.math.l2_normalize(f_s_f, axis=-1, epsilon=eps)
            t_norm = tf.math.l2_normalize(f_t_f, axis=-1, epsilon=eps)
            cos_sim = tf.reduce_sum(s_norm * t_norm, axis=-1)
            stage_losses.append(tf.reduce_mean(1.0 - cos_sim))
    return tf.add_n(stage_losses) / float(len(stage_losses))


def get_loss(name: str):
    """Resolve a loss function by name."""
    losses = {
        "dice": dice_loss,
        "bce_dice": bce_dice_loss,
        "bce": keras.losses.BinaryCrossentropy(),
        "structure": structure_loss,
        "tversky": tversky_loss,
        "focal_tversky": focal_tversky_loss,
    }
    key = name.lower()
    if key not in losses:
        raise ValueError(f"Unknown loss {name!r}. Choose from {sorted(losses)}.")
    return losses[key]
