"""Standard U-Net model definition without attention gates."""

from __future__ import annotations

from typing import Optional, Sequence

from tensorflow import keras
from tensorflow.keras import layers

from uag.models.attention_unet import KINIT, _resolve_filter_schedule

UNET_PRUNABLE_UNITS: tuple[str, ...] = (
    "conv1_1",
    "conv1_2",
    "conv2_1",
    "conv2_2",
    "conv3_1",
    "conv3_2",
    "conv4_1",
    "conv4_2",
    "center_1",
    "center_2",
    "up1_deconv",
    "up2_deconv",
    "up3_deconv",
    "up4_deconv",
)


def default_unet_channel_cfg(
    filters: int = 32,
    filter_schedule: Optional[Sequence[int]] = None,
) -> dict[str, int]:
    """Return the default per-unit channel dictionary for all 14 prunable U-Net units."""
    enc_filters, _, dec_filters = _resolve_filter_schedule(filters, filter_schedule)
    f1, f2, f3, f4, f5 = enc_filters
    u1, u2, u3, u4 = dec_filters
    return {
        "conv1_1": f1,
        "conv1_2": f1,
        "conv2_1": f2,
        "conv2_2": f2,
        "conv3_1": f3,
        "conv3_2": f3,
        "conv4_1": f4,
        "conv4_2": f4,
        "center_1": f5,
        "center_2": f5,
        "up1_deconv": u1,
        "up2_deconv": u2,
        "up3_deconv": u3,
        "up4_deconv": u4,
    }


def _unet_conv2d_pair(x, out1: int, out2: int, is_batchnorm: bool, name: str):
    """Two-layer 3x3 Conv2D block with independent output widths and preserved layer names."""
    x = layers.Conv2D(
        out1,
        (3, 3),
        strides=(1, 1),
        kernel_initializer=KINIT,
        padding="same",
        name=f"{name}_1",
    )(x)
    if is_batchnorm:
        x = layers.BatchNormalization(name=f"{name}_1_bn")(x)
    x = layers.Activation("relu", name=f"{name}_1_act")(x)

    x = layers.Conv2D(
        out2,
        (3, 3),
        strides=(1, 1),
        kernel_initializer=KINIT,
        padding="same",
        name=f"{name}_2",
    )(x)
    if is_batchnorm:
        x = layers.BatchNormalization(name=f"{name}_2_bn")(x)
    x = layers.Activation("relu", name=f"{name}_2_act")(x)
    return x


def build_unet(
    input_shape: tuple[int, int, int] = (128, 128, 14),
    filters: int = 4,
    pretrained_weights: Optional[str] = None,
    name: str = "unet",
    filter_schedule: Optional[Sequence[int]] = None,
    channel_cfg: Optional[dict[str, int]] = None,
) -> keras.Model:
    """Build an uncompiled standard U-Net without attention gates.

    Mirrors `build_attention_unet` identically in encoder depth, filter counts,
    batch normalization, and decoder transposed-convolution widths, omitting only
    the attention gates and gating signals so the two form a fair ablation pair.
    """
    height, width, _ = input_shape
    if height % 16 != 0 or width % 16 != 0:
        raise ValueError(
            f"Input height and width must be divisible by 16, got {input_shape[:2]}."
        )

    if channel_cfg is not None:
        missing = [k for k in UNET_PRUNABLE_UNITS if k not in channel_cfg]
        if missing:
            raise ValueError(f"channel_cfg missing required units: {missing}")
        cfg = {k: int(channel_cfg[k]) for k in UNET_PRUNABLE_UNITS}
        if any(v <= 0 for v in cfg.values()):
            raise ValueError(f"All channel_cfg widths must be positive, got {cfg!r}.")
    else:
        cfg = default_unet_channel_cfg(filters=filters, filter_schedule=filter_schedule)

    inputs = keras.Input(shape=input_shape)

    conv1 = _unet_conv2d_pair(inputs, cfg["conv1_1"], cfg["conv1_2"], is_batchnorm=True, name="conv1")
    pool1 = layers.MaxPooling2D(pool_size=(2, 2))(conv1)

    conv2 = _unet_conv2d_pair(pool1, cfg["conv2_1"], cfg["conv2_2"], is_batchnorm=True, name="conv2")
    pool2 = layers.MaxPooling2D(pool_size=(2, 2))(conv2)

    conv3 = _unet_conv2d_pair(pool2, cfg["conv3_1"], cfg["conv3_2"], is_batchnorm=True, name="conv3")
    pool3 = layers.MaxPooling2D(pool_size=(2, 2))(conv3)

    conv4 = _unet_conv2d_pair(pool3, cfg["conv4_1"], cfg["conv4_2"], is_batchnorm=True, name="conv4")
    pool4 = layers.MaxPooling2D(pool_size=(2, 2))(conv4)

    center = _unet_conv2d_pair(pool4, cfg["center_1"], cfg["center_2"], is_batchnorm=True, name="center")

    up1 = layers.concatenate(
        [
            layers.Conv2DTranspose(
                cfg["up1_deconv"],
                (3, 3),
                strides=(2, 2),
                padding="same",
                activation="relu",
                kernel_initializer=KINIT,
                name="up1_deconv",
            )(center),
            conv4,
        ],
        name="up1",
    )

    up2 = layers.concatenate(
        [
            layers.Conv2DTranspose(
                cfg["up2_deconv"],
                (3, 3),
                strides=(2, 2),
                padding="same",
                activation="relu",
                kernel_initializer=KINIT,
                name="up2_deconv",
            )(up1),
            conv3,
        ],
        name="up2",
    )

    up3 = layers.concatenate(
        [
            layers.Conv2DTranspose(
                cfg["up3_deconv"],
                (3, 3),
                strides=(2, 2),
                padding="same",
                activation="relu",
                kernel_initializer=KINIT,
                name="up3_deconv",
            )(up2),
            conv2,
        ],
        name="up3",
    )

    up4 = layers.concatenate(
        [
            layers.Conv2DTranspose(
                cfg["up4_deconv"],
                (3, 3),
                strides=(2, 2),
                padding="same",
                activation="relu",
                kernel_initializer=KINIT,
                name="up4_deconv",
            )(up3),
            conv1,
        ],
        name="up4",
    )

    # Keep final activation in float32 for numerical stability under mixed precision.
    outputs = layers.Conv2D(
        1,
        (1, 1),
        activation="sigmoid",
        kernel_initializer=KINIT,
        dtype="float32",
        name="final",
    )(up4)

    model = keras.Model(inputs=inputs, outputs=outputs, name=name)
    if pretrained_weights is not None:
        model.load_weights(pretrained_weights)
    return model


def build_unet_teacher(
    input_shape: tuple[int, int, int] = (128, 128, 14),
    filters: int = 64,
    pretrained_weights: Optional[str] = None,
    name: str = "unet_teacher",
    filter_schedule: Optional[Sequence[int]] = None,
    channel_cfg: Optional[dict[str, int]] = None,
) -> keras.Model:
    """Build a standard progressive U-Net teacher ([64, 128, 256, 512, 1024]) without attention."""
    schedule = (
        tuple(int(f) for f in filter_schedule)
        if filter_schedule is not None
        else (filters, filters * 2, filters * 4, filters * 8, filters * 16)
    )
    return build_unet(
        input_shape=input_shape,
        filters=filters,
        pretrained_weights=pretrained_weights,
        name=name,
        filter_schedule=schedule,
        channel_cfg=channel_cfg,
    )
