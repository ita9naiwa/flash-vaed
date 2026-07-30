"""Flash-VAED: plug-and-play VAE decoders for efficient video generation.

Implementation of arXiv:2602.19161 for the diffusers Wan VAE:

* independence-aware channel pruning (Sec. 3.1) -- :mod:`flash_vaed.linalg`,
  :mod:`flash_vaed.calibrate`, :mod:`flash_vaed.prune`
* stage-wise dominant operator optimisation (Sec. 3.2) -- :mod:`flash_vaed.ops`,
  :mod:`flash_vaed.surgery`
* three-phase dynamic distillation (Sec. 3.3) -- :mod:`flash_vaed.distill`

Quick start::

    from diffusers import AutoencoderKLWan
    from flash_vaed import build_flash_vaed, wan21_config

    vae = AutoencoderKLWan.from_pretrained("Wan-AI/Wan2.1-T2V-1.3B-Diffusers", subfolder="vae")
    student = build_flash_vaed(vae, wan21_config())   # operators replaced, unpruned
    video = student.decode(latents)
"""

from .bench import benchmark_decoder, profile_summary, stage_latency
from .build import (
    FlashVAED,
    build_flash_vaed,
    load_flash_vaed,
    prune_flash_vaed,
    save_flash_vaed,
    save_pretrained_flash_vaed,
)
from .calibrate import calibrate, collect_point_features, solve_pruning, svd_report
from .config import (
    FlashVAEDConfig,
    LossConfig,
    PhaseConfig,
    StageConfig,
    default_phases,
    get_preset,
    ltx_config,
    wan21_config,
)
from .data import LatentVideoPairDataset, SyntheticLatentDataset, build_dataloader
from .distill import TrainConfig, run_phase, run_pipeline
from .diffusers_model import FlashAutoencoderKLWan, as_diffusers_model
from .fused import FusedRMSNormSiLU, fuse_rmsnorm_silu
from .linalg import expressivity_loss, greedy_channel_selection, least_squares, r2_score
from .metrics import compare_decoders, evaluate_decoder, psnr
from .ops import CausalConv3d, DepthwiseSeparableCausalConv3d, SpatialCausalConv3d
from .prune import GradientMask, PruneSolution, apply_pruning
from .runtime import FeatureTaps, decode_chunked, decode_latents, patch_cache_counts
from .surgery import replace_operators
from .wan_topology import build_prune_chain, count_cache_slots, feature_taps, stage_modules

__version__ = "0.1.0"

__all__ = [
    "FlashVAED",
    "FlashAutoencoderKLWan",
    "FlashVAEDConfig",
    "LossConfig",
    "PhaseConfig",
    "StageConfig",
    "PruneSolution",
    "GradientMask",
    "TrainConfig",
    "CausalConv3d",
    "DepthwiseSeparableCausalConv3d",
    "SpatialCausalConv3d",
    "FeatureTaps",
    "FusedRMSNormSiLU",
    "LatentVideoPairDataset",
    "SyntheticLatentDataset",
    "apply_pruning",
    "as_diffusers_model",
    "benchmark_decoder",
    "build_dataloader",
    "build_flash_vaed",
    "build_prune_chain",
    "calibrate",
    "collect_point_features",
    "compare_decoders",
    "count_cache_slots",
    "decode_chunked",
    "decode_latents",
    "default_phases",
    "evaluate_decoder",
    "expressivity_loss",
    "feature_taps",
    "fuse_rmsnorm_silu",
    "get_preset",
    "greedy_channel_selection",
    "least_squares",
    "load_flash_vaed",
    "ltx_config",
    "patch_cache_counts",
    "profile_summary",
    "prune_flash_vaed",
    "psnr",
    "r2_score",
    "replace_operators",
    "run_phase",
    "run_pipeline",
    "save_flash_vaed",
    "save_pretrained_flash_vaed",
    "solve_pruning",
    "stage_latency",
    "stage_modules",
    "svd_report",
    "wan21_config",
    "__version__",
]
