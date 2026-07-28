"""Topology of the diffusers Wan VAE decoder (``WanDecoder3d``).

Everything that depends on the *layout* of the target decoder lives here:
which stage is which, which convolutions are the dominant operator, how many
streaming-cache slots the forward pass consumes, and -- the fiddly part -- the
chain of channel-carrying tensors that channel pruning has to keep consistent.

Wan 2.1 decoder (``base_dim=96``, ``dim_mult=[1,2,4,4]``,
``temperal_upsample=[True, True, False]``)::

    conv_in  16 -> 384
    mid      384            2x ResBlock + 1x Attention
    up0      384 -> 384     3x ResBlock, upsample3d -> 192
    up1      192 -> 384     3x ResBlock, upsample3d -> 192
    up2      192 -> 192     3x ResBlock, upsample2d -> 96
    up3       96 ->  96     3x ResBlock
    conv_out  96 -> 3

Temporal upsampling therefore finishes in ``up1``, which is exactly the
justification for 2D convs in ``up2``/``up3`` (Sec. 3.2).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch.nn as nn

from .config import STAGE_ORDER, FlashVAEDConfig

__all__ = [
    "TensorPoint",
    "ShortcutJob",
    "PruneChain",
    "stage_modules",
    "stage_conv_targets",
    "feature_taps",
    "count_cache_slots",
    "build_prune_chain",
]


def _is_dense_causal_conv(module: nn.Module) -> bool:
    """True for the 3x3x3 causal convs that dominate latency."""
    if not isinstance(module, nn.Conv3d):
        return False
    return tuple(module.kernel_size)[1:] != (1, 1)


def stage_modules(decoder: nn.Module) -> dict[str, nn.Module]:
    """Map paper stage names to decoder submodules."""
    stages: dict[str, nn.Module] = {"mid": decoder.mid_block}
    for i, block in enumerate(decoder.up_blocks):
        stages[f"up{i}"] = block
    unknown = set(stages) - set(STAGE_ORDER)
    if unknown:
        raise ValueError(f"decoder has stages outside the known naming: {sorted(unknown)}")
    return stages


def feature_taps(decoder: nn.Module) -> dict[str, nn.Module]:
    """Modules whose outputs are used as distillation features (one per stage)."""
    return stage_modules(decoder)


def stage_conv_targets(
    stage: nn.Module,
    include_time_conv: bool = False,
) -> list[tuple[nn.Module, str]]:
    """``(parent, attribute)`` of every dominant-operator conv inside a stage."""
    targets: list[tuple[nn.Module, str]] = []
    for block in stage.resnets:
        for attr in ("conv1", "conv2"):
            if _is_dense_causal_conv(getattr(block, attr)):
                targets.append((block, attr))
    upsamplers = getattr(stage, "upsamplers", None)
    if include_time_conv and upsamplers is not None:
        for up in upsamplers:
            if hasattr(up, "time_conv"):
                targets.append((up, "time_conv"))
    return targets


def count_cache_slots(decoder: nn.Module) -> int:
    """Number of ``feat_idx`` slots the decoder forward pass consumes.

    Derived from the topology rather than by counting ``WanCausalConv3d``
    instances, so it stays correct after operator surgery (replacements are not
    ``WanCausalConv3d`` subclasses) and after shortcut injection (injected 1x1
    convs never touch the cache).
    """
    slots = 2  # conv_in + conv_out
    for stage in stage_modules(decoder).values():
        slots += 2 * len(stage.resnets)
        upsamplers = getattr(stage, "upsamplers", None)
        if upsamplers is not None:
            for up in upsamplers:
                if hasattr(up, "time_conv"):
                    slots += 1
    return slots


# --- pruning topology -------------------------------------------------------


@dataclass
class TensorPoint:
    """A channel-carrying activation whose width channel pruning reduces.

    Args:
        name: stable identifier, also the key of the calibration features.
        tap: module whose *output* is this tensor (used for hooks).
        width: original channel count.
        num_keep: number of channels retained.
        producers: ``(module, kind)`` whose output channels must be sliced.
        consumers: ``(module, kind)`` whose input channels must be sliced.
    """

    name: str
    tap: nn.Module
    width: int
    num_keep: int
    producers: list[tuple[nn.Module, str]] = field(default_factory=list)
    consumers: list[tuple[nn.Module, str]] = field(default_factory=list)


@dataclass
class ShortcutJob:
    """Residual block whose identity shortcut must become a ``1x1`` conv.

    ``W`` is fitted from the features of ``in_point`` to the ``out_point``
    channels of the *same* tensor, which is what restores the block's topology
    when two consecutive blocks retain different indices (App. A.2).
    """

    block: nn.Module
    in_point: str
    out_point: str


@dataclass
class PruneChain:
    points: list[TensorPoint]
    shortcuts: list[ShortcutJob]

    def by_name(self, name: str) -> TensorPoint:
        for point in self.points:
            if point.name == name:
                return point
        raise KeyError(name)

    @property
    def names(self) -> list[str]:
        return [p.name for p in self.points]


def _num_keep(width: int, ratio: float) -> int:
    return max(1, int(round(width * ratio)))


def _entry(decoder: nn.Module, stages: dict[str, nn.Module], first: str) -> tuple[nn.Module, list[tuple[nn.Module, str]], int]:
    """Tap / producers / width of the tensor entering the first pruned stage."""
    index = STAGE_ORDER.index(first)
    if index == 0:  # "mid" -- fed directly by conv_in
        return decoder.conv_in, [(decoder.conv_in, "conv_out")], decoder.conv_in.out_channels
    previous = stages[STAGE_ORDER[index - 1]]
    upsamplers = getattr(previous, "upsamplers", None)
    if upsamplers is None:
        raise ValueError(
            f"stage {STAGE_ORDER[index - 1]!r} has no upsampler, cannot prune the boundary into {first!r}"
        )
    up = upsamplers[0]
    conv = up.resample[1]
    return up, [(conv, "conv_out")], conv.out_channels


def build_prune_chain(decoder: nn.Module, config: FlashVAEDConfig) -> PruneChain:
    """Enumerate every tensor whose channels get pruned, in execution order.

    Pruned stages must form a contiguous suffix of the decoder: pruning ends at
    the head, so an unpruned stage after a pruned one would need a width
    restoration that the paper does not describe.
    """
    pruned = config.pruned_stages
    if not pruned:
        return PruneChain([], [])
    stages = stage_modules(decoder)
    present = [s for s in STAGE_ORDER if s in stages]
    if pruned != present[-len(pruned) :]:
        raise NotImplementedError(
            f"pruned stages must be a contiguous suffix of {present}, got {pruned}"
        )
    if "mid" in pruned:
        raise NotImplementedError("pruning the mid block would also require slicing its attention block")

    points: list[TensorPoint] = []
    shortcuts: list[ShortcutJob] = []

    first = pruned[0]
    tap, producers, width = _entry(decoder, stages, first)
    ratio = config.prune_ratio(first)
    previous = TensorPoint(
        name=f"entry:{first}",
        tap=tap,
        width=width,
        num_keep=_num_keep(width, ratio),
        producers=producers,
    )
    points.append(previous)

    for position, name in enumerate(pruned):
        stage = stages[name]
        ratio = config.prune_ratio(name)
        for i, block in enumerate(stage.resnets):
            previous.consumers.append((block.norm1, "norm"))
            previous.consumers.append((block.conv1, "conv_in"))
            mid = TensorPoint(
                name=f"{name}.resnets.{i}.mid",
                tap=block.conv1,
                width=block.out_dim,
                num_keep=_num_keep(block.out_dim, ratio),
                producers=[(block.conv1, "conv_out")],
                consumers=[(block.norm2, "norm"), (block.conv2, "conv_in")],
            )
            out = TensorPoint(
                name=f"{name}.resnets.{i}.out",
                tap=block,
                width=block.out_dim,
                num_keep=_num_keep(block.out_dim, ratio),
                producers=[(block.conv2, "conv_out")],
            )
            points.extend([mid, out])
            shortcuts.append(ShortcutJob(block=block, in_point=previous.name, out_point=out.name))
            previous = out

        upsamplers = getattr(stage, "upsamplers", None)
        is_last_pruned = position == len(pruned) - 1
        if upsamplers is not None:
            up = upsamplers[0]
            if hasattr(up, "time_conv"):
                # Output is reshaped to (b, 2, c, ...): rows must be sliced as
                # [S, S + C] so both temporal halves keep the same channels.
                previous.consumers.append((up.time_conv, "time_conv_dup"))
            conv = up.resample[1]
            previous.consumers.append((conv, "conv_in"))
            if not is_last_pruned:
                out = TensorPoint(
                    name=f"{name}.upsamplers.0.out",
                    tap=up,
                    width=conv.out_channels,
                    num_keep=_num_keep(conv.out_channels, config.prune_ratio(pruned[position + 1])),
                    producers=[(conv, "conv_out")],
                )
                points.append(out)
                previous = out
        elif is_last_pruned:
            # terminal stage: the head consumes the final pruned tensor
            previous.consumers.append((decoder.norm_out, "norm"))
            previous.consumers.append((decoder.conv_out, "conv_in"))

    return PruneChain(points=points, shortcuts=shortcuts)
