"""A native diffusers ``AutoencoderKLWan`` carrying a Flash-VAED decoder.

Unlike :class:`flash_vaed.build.FlashVAED`, which is a training-time container,
this class is a real diffusers model. It preserves ``decode(...).sample``,
``save_pretrained`` / ``from_pretrained``, tiling controls, and pipeline
component replacement.
"""

from __future__ import annotations

from collections.abc import Mapping

import torch
import torch.nn as nn
from diffusers import AutoencoderKLWan
from diffusers.configuration_utils import register_to_config

from .config import FlashVAEDConfig
from .prune import PruneSolution, apply_pruning
from .runtime import patch_cache_counts
from .surgery import replace_operators
from .wan_topology import PruneChain, build_prune_chain

__all__ = ["FlashAutoencoderKLWan", "as_diffusers_model"]


def _architecture_solution(chain: PruneChain, raw_indices: Mapping[str, list[int]]) -> PruneSolution:
    """Build the shape-only solution needed before pretrained weights load."""
    indices = {name: torch.tensor(value, dtype=torch.long) for name, value in raw_indices.items()}
    solution = PruneSolution(
        indices=indices,
        widths={point.name: point.width for point in chain.points},
    )
    for job in chain.shortcuts:
        if not isinstance(job.block.conv_shortcut, nn.Identity):
            continue
        in_channels = len(indices[job.in_point])
        out_channels = len(indices[job.out_point])
        solution.shortcuts[job.out_point] = (
            torch.zeros(out_channels, in_channels),
            torch.zeros(out_channels),
        )
    return solution


class FlashAutoencoderKLWan(AutoencoderKLWan):
    """Diffusers-compatible Wan VAE with a reconstructed Flash-VAED graph."""

    @register_to_config
    def __init__(
        self,
        base_dim: int = 96,
        decoder_base_dim: int | None = None,
        z_dim: int = 16,
        dim_mult: list[int] = [1, 2, 4, 4],
        num_res_blocks: int = 2,
        attn_scales: list[float] = [],
        temperal_downsample: list[bool] = [False, True, True],
        dropout: float = 0.0,
        latents_mean: list[float] = [
            -0.7571,
            -0.7089,
            -0.9113,
            0.1075,
            -0.1745,
            0.9653,
            -0.1517,
            1.5508,
            0.4134,
            -0.0715,
            0.5517,
            -0.3632,
            -0.1922,
            -0.9497,
            0.2503,
            -0.2921,
        ],
        latents_std: list[float] = [
            2.8184,
            1.4541,
            2.3275,
            2.6558,
            1.2196,
            1.7708,
            2.6052,
            2.0743,
            3.2687,
            2.1526,
            2.8652,
            1.5579,
            1.6382,
            1.1253,
            2.8251,
            1.916,
        ],
        is_residual: bool = False,
        in_channels: int = 3,
        out_channels: int = 3,
        patch_size: int | None = None,
        scale_factor_temporal: int | None = 4,
        scale_factor_spatial: int | None = 8,
        flash_vaed_config: dict | None = None,
        flash_vaed_indices: dict[str, list[int]] | None = None,
    ) -> None:
        if flash_vaed_config is None:
            raise ValueError("FlashAutoencoderKLWan requires `flash_vaed_config`")
        super().__init__(
            base_dim=base_dim,
            decoder_base_dim=decoder_base_dim,
            z_dim=z_dim,
            dim_mult=dim_mult,
            num_res_blocks=num_res_blocks,
            attn_scales=attn_scales,
            temperal_downsample=temperal_downsample,
            dropout=dropout,
            latents_mean=latents_mean,
            latents_std=latents_std,
            is_residual=is_residual,
            in_channels=in_channels,
            out_channels=out_channels,
            patch_size=patch_size,
            scale_factor_temporal=scale_factor_temporal,
            scale_factor_spatial=scale_factor_spatial,
        )
        self.flash_vaed_config = FlashVAEDConfig.from_dict(flash_vaed_config)
        replace_operators(self.decoder, self.flash_vaed_config)
        self.flash_vaed_chain = build_prune_chain(self.decoder, self.flash_vaed_config)
        if flash_vaed_indices:
            solution = _architecture_solution(self.flash_vaed_chain, flash_vaed_indices)
            apply_pruning(self.decoder, self.flash_vaed_chain, solution)
        patch_cache_counts(self)


def as_diffusers_model(model) -> FlashAutoencoderKLWan:
    """Convert a trained ``FlashVAED`` container to a native diffusers model."""
    base_config = dict(model.vae.config)
    for key in (
        "_class_name",
        "_diffusers_version",
        "flash_vaed_config",
        "flash_vaed_indices",
    ):
        base_config.pop(key, None)
    indices = (
        {name: value.tolist() for name, value in model.solution.indices.items()} if model.solution is not None else {}
    )
    native = FlashAutoencoderKLWan(
        **base_config,
        flash_vaed_config=model.config.to_dict(),
        flash_vaed_indices=indices,
    )
    reference = next(model.vae.parameters())
    native.to(device=reference.device, dtype=reference.dtype)
    native.load_state_dict(model.vae.state_dict(), strict=True)
    native.eval()
    return native
