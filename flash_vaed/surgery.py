"""Structural surgery on a Wan VAE decoder: operator replacement and slicing.

Two independent transformations live here:

* :func:`replace_operators` -- stage-wise dominant operator optimisation
  (Sec. 3.2). Purely local module swaps, weights carried over.
* the ``slice_*`` helpers + :func:`inject_shortcut` -- the mechanics used by
  :mod:`flash_vaed.prune` to physically shrink channels and to restore residual
  topology with ``W``-initialised ``1x1`` shortcuts (Sec. 3.1, App. A.2).
"""

from __future__ import annotations

import torch
import torch.nn as nn

from .config import FlashVAEDConfig
from .fused import fuse_rmsnorm_silu
from .ops import CausalConv3d, DepthwiseSeparableCausalConv3d, SpatialCausalConv3d, convert_conv
from .wan_topology import stage_conv_targets, stage_modules

__all__ = [
    "replace_operators",
    "slice_conv",
    "slice_norm",
    "slice_module_out",
    "slice_module_in",
    "slice_time_conv_dup",
    "inject_shortcut",
    "count_parameters",
]


def replace_operators(decoder: nn.Module, config: FlashVAEDConfig) -> dict[str, int]:
    """Swap the dominant operator in every configured stage.

    Returns the number of convolutions replaced per stage.
    """
    replaced: dict[str, int] = {}
    for name, stage in stage_modules(decoder).items():
        stage_cfg = config.stage(name)
        operator = stage_cfg.operator if stage_cfg else "keep"
        if operator == "keep":
            continue
        # The temporal upsampler is the only op that creates frames; a 2D
        # replacement would silently drop temporal upsampling.
        include_time_conv = config.replace_time_conv and operator == "dwsep"
        targets = stage_conv_targets(stage, include_time_conv=include_time_conv)
        for parent, attr in targets:
            new = convert_conv(
                getattr(parent, attr),
                operator,
                dwsep_init=config.dwsep_init,
                spatial_init=config.spatial_init,
            )
            setattr(parent, attr, new)
        replaced[name] = len(targets)

    if config.replace_conv_out:
        last = config.stages[-1].operator if config.stages else "keep"
        decoder.conv_out = convert_conv(
            decoder.conv_out,
            last,
            dwsep_init=config.dwsep_init,
            spatial_init=config.spatial_init,
        )
        replaced["conv_out"] = 1
    if config.fuse_rmsnorm_silu:
        replaced["rmsnorm_silu"] = fuse_rmsnorm_silu(decoder)
    return replaced


# --- slicing primitives -----------------------------------------------------


def _replace_param(module: nn.Module, name: str, data: torch.Tensor) -> None:
    param = getattr(module, name)
    new = nn.Parameter(data.clone(), requires_grad=param.requires_grad)
    setattr(module, name, new)


def slice_conv(conv: nn.Module, out_idx: torch.Tensor | None = None, in_idx: torch.Tensor | None = None) -> None:
    """Slice a (2D/3D, optionally depthwise) conv in place."""
    weight = conv.weight.data
    if getattr(conv, "groups", 1) > 1:
        # depthwise: channel count is shared between input and output
        idx = out_idx if out_idx is not None else in_idx
        if idx is None:
            return
        if out_idx is not None and in_idx is not None and not torch.equal(out_idx, in_idx):
            raise ValueError("depthwise conv requires identical input/output index sets")
        _replace_param(conv, "weight", weight[idx])
        if conv.bias is not None:
            _replace_param(conv, "bias", conv.bias.data[idx])
        conv.groups = len(idx)
        conv.in_channels = len(idx)
        conv.out_channels = len(idx)
        return

    if in_idx is not None:
        weight = weight[:, in_idx]
        conv.in_channels = len(in_idx)
    if out_idx is not None:
        weight = weight[out_idx]
        conv.out_channels = len(out_idx)
        if conv.bias is not None:
            _replace_param(conv, "bias", conv.bias.data[out_idx])
    _replace_param(conv, "weight", weight)


def slice_norm(norm: nn.Module, idx: torch.Tensor) -> None:
    """Slice a ``WanRMS_norm`` in place.

    ``scale = dim ** 0.5`` is recomputed for the new width: since
    ``F.normalize`` divides by the norm over the retained channels only,
    rescaling by ``sqrt(k)`` keeps the output magnitude of the original op.
    """
    _replace_param(norm, "gamma", norm.gamma.data[idx])
    if isinstance(getattr(norm, "bias", None), nn.Parameter):
        _replace_param(norm, "bias", norm.bias.data[idx])
    norm.scale = float(len(idx)) ** 0.5


def slice_module_out(module: nn.Module, idx: torch.Tensor) -> None:
    """Reduce the output channels of any op produced by this codebase."""
    if isinstance(module, DepthwiseSeparableCausalConv3d):
        slice_conv(module.pointwise, out_idx=idx)
        module.out_channels = len(idx)
    elif isinstance(module, SpatialCausalConv3d):
        slice_conv(module.conv, out_idx=idx)
        module.out_channels = len(idx)
    elif isinstance(module, (nn.Conv2d, nn.Conv3d)):
        slice_conv(module, out_idx=idx)
    else:
        raise TypeError(f"cannot slice output channels of {type(module).__name__}")


def slice_module_in(module: nn.Module, idx: torch.Tensor) -> None:
    """Reduce the input channels of any op produced by this codebase."""
    if isinstance(module, DepthwiseSeparableCausalConv3d):
        slice_conv(module.depthwise, out_idx=idx, in_idx=idx)
        slice_conv(module.pointwise, in_idx=idx)
        module.in_channels = len(idx)
    elif isinstance(module, SpatialCausalConv3d):
        slice_conv(module.conv, in_idx=idx)
        module.in_channels = len(idx)
    elif isinstance(module, (nn.Conv2d, nn.Conv3d)):
        slice_conv(module, in_idx=idx)
    else:
        raise TypeError(f"cannot slice input channels of {type(module).__name__}")


def slice_time_conv_dup(time_conv: nn.Module, idx: torch.Tensor) -> None:
    """Slice a temporal-upsampling conv whose output holds two frame halves.

    ``WanResample`` reshapes the output to ``(b, 2, c, t, h, w)``, so the kept
    output rows are ``[S, S + C]`` where ``C`` is the input width.
    """
    channels = time_conv.out_channels // 2
    out_idx = torch.cat([idx, idx + channels])
    slice_conv(time_conv, out_idx=out_idx, in_idx=idx)


def inject_shortcut(
    block: nn.Module,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    in_idx: torch.Tensor,
    out_idx: torch.Tensor,
) -> nn.Module:
    """Topology-preserving shortcut injection (App. A.2).

    An identity shortcut becomes a ``1x1`` conv initialised with the
    least-squares map ``W`` from the block's retained input channels to the
    channels the block's output retains. When the block already owns a
    projection shortcut (``in_dim != out_dim``) it is sliced instead.
    """
    existing = block.conv_shortcut
    if isinstance(existing, nn.Identity):
        reference = next(block.parameters())
        conv = CausalConv3d(len(in_idx), len(out_idx), kernel_size=1, bias=True)
        conv.to(device=reference.device, dtype=reference.dtype)
        conv.weight.data.copy_(weight.reshape(len(out_idx), len(in_idx), 1, 1, 1))
        if bias is not None:
            conv.bias.data.copy_(bias)
        else:
            conv.bias.data.zero_()
        block.conv_shortcut = conv
    else:
        slice_module_out(existing, out_idx)
        slice_module_in(existing, in_idx)
        conv = existing
    block.in_dim = len(in_idx)
    block.out_dim = len(out_idx)
    return conv


def count_parameters(module: nn.Module, trainable_only: bool = False) -> int:
    return sum(p.numel() for p in module.parameters() if p.requires_grad or not trainable_only)
