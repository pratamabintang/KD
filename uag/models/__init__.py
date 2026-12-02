"""Model architectures and factory helpers for landslide segmentation."""

from __future__ import annotations

from typing import Optional, Sequence

from uag.models.attention_unet import (
    ENCODER_FEATURE_LAYERS,
    TEACHER_FILTER_SCHEDULE,
    RepeatChannels,
    attn_gating_block,
    build_attention_unet,
    build_attention_unet_teacher,
    unet_conv2d,
    unet_gating_signal,
)
from uag.models.dual_branch import (
    ChannelSelect,
    build_dual_branch_attention_unet,
)
from uag.models.unet import (
    UNET_PRUNABLE_UNITS,
    build_unet,
    build_unet_teacher,
    default_unet_channel_cfg,
)

MODEL_BUILDERS = {
    "attention_unet": build_attention_unet,
    "attention_unet_teacher": build_attention_unet_teacher,
    "unet": build_unet,
    "unet_teacher": build_unet_teacher,
    "dual_branch": build_dual_branch_attention_unet,
}
MODEL_CHOICES = list(MODEL_BUILDERS)
MODEL_DISPLAY_NAMES = {
    "attention_unet": "Attention_Unet",
    "attention_unet_teacher": "Attention_Unet_Teacher",
    "unet": "Unet",
    "unet_teacher": "Unet_Teacher",
    "dual_branch": "DualBranch_Attention_Unet",
}


def build_model(
    model_name: str,
    input_shape: tuple[int, int, int] = (128, 128, 14),
    filters: int = 4,
    pretrained_weights: Optional[str] = None,
    bands: Optional[Sequence[int]] = None,
    filter_schedule: Optional[Sequence[int]] = None,
    channel_cfg: Optional[dict[str, int]] = None,
):
    """Build an uncompiled segmentation model by architecture name."""
    if model_name not in MODEL_BUILDERS:
        raise ValueError(
            f"Unknown model {model_name!r}. Choose from {MODEL_CHOICES}."
        )
    kwargs: dict[str, object] = {
        "input_shape": input_shape,
        "filters": filters,
        "pretrained_weights": pretrained_weights,
    }
    if model_name == "dual_branch":
        kwargs["bands"] = bands
    elif model_name in {"attention_unet", "attention_unet_teacher", "unet", "unet_teacher"}:
        if filter_schedule is not None:
            kwargs["filter_schedule"] = filter_schedule
        if channel_cfg is not None and model_name in {"unet", "unet_teacher"}:
            kwargs["channel_cfg"] = channel_cfg
    return MODEL_BUILDERS[model_name](**kwargs)


__all__ = [
    "ChannelSelect",
    "ENCODER_FEATURE_LAYERS",
    "MODEL_BUILDERS",
    "MODEL_CHOICES",
    "MODEL_DISPLAY_NAMES",
    "RepeatChannels",
    "TEACHER_FILTER_SCHEDULE",
    "UNET_PRUNABLE_UNITS",
    "attn_gating_block",
    "build_attention_unet",
    "build_attention_unet_teacher",
    "build_dual_branch_attention_unet",
    "build_model",
    "build_unet",
    "build_unet_teacher",
    "default_unet_channel_cfg",
    "unet_conv2d",
    "unet_gating_signal",
]
