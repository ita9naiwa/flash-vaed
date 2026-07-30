"""Flash-VAED configuration: per-stage operator choice, pruning ratio, losses.

Stage names follow the paper (Sec. 3): from input to output, i.e. low to high
resolution, the decoder blocks are ``mid``, ``up0``, ``up1``, ``up2``, ``up3``.
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Literal

Operator = Literal["keep", "dwsep", "spatial2d"]

STAGE_ORDER = ("mid", "up0", "up1", "up2", "up3")


@dataclass
class StageConfig:
    """Optimisation applied to one decoder stage.

    Args:
        name: stage name, one of :data:`STAGE_ORDER`.
        operator: replacement for the 3x3x3 causal convs in this stage.
        prune_ratio: fraction of channels to retain (``None`` = no pruning).
    """

    name: str
    operator: Operator = "keep"
    prune_ratio: float | None = None

    def __post_init__(self) -> None:
        if self.name not in STAGE_ORDER:
            raise ValueError(f"unknown stage {self.name!r}, expected one of {STAGE_ORDER}")
        if self.operator not in ("keep", "dwsep", "spatial2d"):
            raise ValueError(
                f"unknown operator {self.operator!r}, expected one of "
                "('keep', 'dwsep', 'spatial2d')"
            )
        if self.prune_ratio is not None and not 0 < self.prune_ratio <= 1:
            raise ValueError(f"prune_ratio must be in (0, 1], got {self.prune_ratio}")


@dataclass
class LossConfig:
    """Loss weights of Eq. 5 / Eq. 6 (paper values by default)."""

    l1: float = 10.0  # alpha_1
    lpips: float = 2.0  # alpha_2
    distill: float = 1.0  # alpha_3
    ssim: float = 5.0  # alpha_4
    expressivity: float = 1.0  # alpha_5, phase 2 only
    lpips_net: str = "vgg"


@dataclass
class FlashVAEDConfig:
    """Architecture-level configuration of a Flash-VAED decoder."""

    stages: list[StageConfig]
    dwsep_init: str = "svd"
    spatial_init: str = "temporal_sum"
    # The temporal upsampler (`WanResample.time_conv`) is the only op that
    # creates frames; replacing it is possible but off by default.
    replace_time_conv: bool = False
    # Head conv (`conv_out`) is left in 3D by default: it is cheap after pruning
    # and keeps the RGB output temporally smooth.
    replace_conv_out: bool = False
    # Fuse the RMSNorm -> SiLU pairs in residual blocks into one Triton kernel
    # on CUDA. CPU and unsupported layouts transparently use PyTorch.
    fuse_rmsnorm_silu: bool = True
    losses: LossConfig = field(default_factory=LossConfig)

    def __post_init__(self) -> None:
        names = [stage.name for stage in self.stages]
        duplicates = sorted({name for name in names if names.count(name) > 1})
        if duplicates:
            raise ValueError(f"duplicate stage configurations: {duplicates}")

    def stage(self, name: str) -> StageConfig | None:
        for stage in self.stages:
            if stage.name == name:
                return stage
        return None

    @property
    def operator_stages(self) -> dict[str, str]:
        return {s.name: s.operator for s in self.stages if s.operator != "keep"}

    @property
    def pruned_stages(self) -> list[str]:
        """Pruned stages in execution order."""
        names = {s.name for s in self.stages if s.prune_ratio}
        return [n for n in STAGE_ORDER if n in names]

    def prune_ratio(self, name: str) -> float | None:
        stage = self.stage(name)
        return stage.prune_ratio if stage else None

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "FlashVAEDConfig":
        data = dict(data)
        stages = [StageConfig(**s) for s in data.pop("stages")]
        losses = LossConfig(**data.pop("losses")) if "losses" in data else LossConfig()
        return cls(stages=stages, losses=losses, **data)


def wan21_config() -> FlashVAEDConfig:
    """Flash-VAED-Wan2.1 (Sec. 4.1).

    ``mid``/``up0``/``up1`` -> 3D depthwise separable convs; ``up2``/``up3`` ->
    2D convs with 1/8 channel pruning.
    """
    return FlashVAEDConfig(
        stages=[
            StageConfig("mid", "dwsep"),
            StageConfig("up0", "dwsep"),
            StageConfig("up1", "dwsep"),
            StageConfig("up2", "spatial2d", prune_ratio=1 / 8),
            StageConfig("up3", "spatial2d", prune_ratio=1 / 8),
        ]
    )


def ltx_config() -> FlashVAEDConfig:
    """Flash-VAED-LTX (Sec. 4.1).

    ``mid``/``up0``/``up1`` -> depthwise separable, ``up2`` untouched, ``up3``
    -> 2D convs, with 1/4 channel pruning on ``up2``/``up3``.

    Provided for reference: the pruning *topology* implemented in this repo
    targets the Wan decoder (see :mod:`flash_vaed.wan_topology`).
    """
    return FlashVAEDConfig(
        stages=[
            StageConfig("mid", "dwsep"),
            StageConfig("up0", "dwsep"),
            StageConfig("up1", "dwsep"),
            StageConfig("up2", "keep", prune_ratio=1 / 4),
            StageConfig("up3", "spatial2d", prune_ratio=1 / 4),
        ]
    )


PRESETS = {"wan2.1": wan21_config, "ltx": ltx_config}


def get_preset(name: str) -> FlashVAEDConfig:
    if name not in PRESETS:
        raise KeyError(f"unknown preset {name!r}; available: {sorted(PRESETS)}")
    return PRESETS[name]()


# --- training schedule ------------------------------------------------------


@dataclass
class PhaseConfig:
    """One phase of the three-phase dynamic distillation schedule (Sec. 3.3)."""

    index: int
    steps: int
    distill_stages: list[str]
    use_expressivity: bool = False
    use_gradient_mask: bool = False
    pruned: bool = False
    projection_sigma: bool = False
    lr: float = 1e-4
    weight_decay: float = 1e-4


def default_phases(
    deep_stages: list[str] | None = None,
    shallow_stages: list[str] | None = None,
    steps: tuple[int, int, int] = (10_000, 5_000, 15_000),
) -> list[PhaseConfig]:
    """Phase 1 aligns deep features, phase 2 adds ``L_ce`` on the retained
    channels (with the phase-2 gradient mask of App. A.3), phase 3 prunes and
    recovers the shallow stages through a ``W``-initialised ``1x1`` projection.
    """
    if len(steps) != 3:
        raise ValueError(f"steps must contain exactly three values, got {len(steps)}")
    if any(step < 0 for step in steps):
        raise ValueError(f"steps must be non-negative, got {steps}")
    deep = ["mid", "up0", "up1"] if deep_stages is None else deep_stages
    shallow = ["up2", "up3"] if shallow_stages is None else shallow_stages
    return [
        PhaseConfig(1, steps[0], distill_stages=deep),
        PhaseConfig(2, steps[1], distill_stages=deep, use_expressivity=True, use_gradient_mask=True),
        PhaseConfig(3, steps[2], distill_stages=shallow, pruned=True, projection_sigma=True),
    ]
