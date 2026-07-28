"""Reconstruction metrics: PSNR, SSIM, LPIPS (Sec. 4.1).

Videos are in ``[-1, 1]``; PSNR is computed on the ``[0, 1]`` range so numbers
are comparable with the paper's tables.
"""

from __future__ import annotations

from collections.abc import Iterable

import torch
import torch.nn as nn

from .losses import LPIPSLoss, ssim
from .runtime import decode_latents
from .wan_topology import count_cache_slots

__all__ = ["psnr", "evaluate_decoder", "compare_decoders"]


def psnr(x: torch.Tensor, y: torch.Tensor, data_range: float = 2.0) -> torch.Tensor:
    """PSNR in dB between two videos in ``[-1, 1]``."""
    mse = (x.float() - y.float()).pow(2).mean()
    return 10.0 * torch.log10((data_range**2) / mse.clamp_min(1e-12))


@torch.no_grad()
def evaluate_decoder(
    vae: nn.Module,
    loader: Iterable,
    decoder: nn.Module | None = None,
    reference: nn.Module | None = None,
    device: torch.device | str = "cuda",
    lpips: LPIPSLoss | None = None,
    max_batches: int | None = None,
) -> dict[str, float]:
    """Metrics of ``decoder`` against the paired video (or a reference decoder).

    Args:
        vae: VAE providing ``post_quant_conv``.
        loader: yields ``{"latent": ..., "video": ...}``; ``video`` may be absent
            when ``reference`` is given.
        decoder: decoder under test (defaults to ``vae.decoder``).
        reference: decode with this instead of using the dataset video as ground
            truth -- the setting used to measure fidelity to the original VAE.
    """
    device = torch.device(device)
    decoder = decoder if decoder is not None else vae.decoder
    vae.to(device).eval()
    slots = count_cache_slots(decoder)
    reference_slots = count_cache_slots(reference) if reference is not None else None
    if lpips is None:
        lpips = LPIPSLoss().to(device)

    sums = {"psnr": 0.0, "ssim": 0.0, "lpips": 0.0}
    count = 0
    for i, batch in enumerate(loader):
        if max_batches is not None and i >= max_batches:
            break
        latent = batch["latent"].to(device)
        prediction = decode_latents(vae, latent, decoder, clamp=True, cache_slots=slots)
        if reference is not None:
            target = decode_latents(vae, latent, reference, clamp=True, cache_slots=reference_slots)
        elif "video" in batch:
            target = batch["video"].to(device=device, dtype=prediction.dtype)
        else:
            raise ValueError("evaluate_decoder needs either paired videos or a reference decoder")
        frames = min(prediction.shape[2], target.shape[2])
        prediction, target = prediction[:, :, :frames], target[:, :, :frames]

        sums["psnr"] += float(psnr(prediction, target))
        sums["ssim"] += float(ssim(prediction, target))
        sums["lpips"] += float(lpips(prediction, target))
        count += 1

    if count == 0:
        raise ValueError("empty loader")
    return {k: v / count for k, v in sums.items()}


@torch.no_grad()
def compare_decoders(
    vae: nn.Module,
    flash_decoder: nn.Module,
    loader: Iterable,
    device: torch.device | str = "cuda",
    max_batches: int | None = None,
) -> dict[str, dict[str, float]]:
    """Original vs Flash-VAED on the same batches, plus the quality-retention ratio."""
    lpips = LPIPSLoss().to(torch.device(device))
    original = evaluate_decoder(vae, loader, device=device, lpips=lpips, max_batches=max_batches)
    flash = evaluate_decoder(
        vae,
        loader,
        decoder=flash_decoder,
        device=device,
        lpips=lpips,
        max_batches=max_batches,
    )
    retention = {k: flash[k] / original[k] for k in ("psnr", "ssim") if original[k] != 0}
    return {"original": original, "flash": flash, "retention": retention}
