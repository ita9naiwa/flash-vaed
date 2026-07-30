"""Assembling a Flash-VAED decoder from an original Wan VAE."""

from __future__ import annotations

import copy
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn

from .config import FlashVAEDConfig
from .prune import PruneSolution, apply_pruning
from .runtime import decode_latents, patch_cache_counts
from .surgery import count_parameters, replace_operators
from .wan_topology import PruneChain, build_prune_chain, feature_taps

__all__ = [
    "FlashVAED",
    "build_flash_vaed",
    "prune_flash_vaed",
    "save_flash_vaed",
    "load_flash_vaed",
    "save_pretrained_flash_vaed",
]


@dataclass
class FlashVAED:
    """A VAE whose decoder has been through Flash-VAED surgery.

    The encoder, ``post_quant_conv`` and latent statistics are untouched, which
    is what keeps the decoder plug-compatible with the original latent
    distribution (Sec. 4.2).
    """

    vae: nn.Module
    config: FlashVAEDConfig
    chain: PruneChain
    cache_slots: int
    solution: PruneSolution | None = None
    replaced: dict[str, int] | None = None

    @property
    def decoder(self) -> nn.Module:
        return self.vae.decoder

    @property
    def taps(self) -> dict[str, nn.Module]:
        return feature_taps(self.decoder)

    def decode(self, z: torch.Tensor, clamp: bool = True) -> torch.Tensor:
        return decode_latents(self.vae, z, self.decoder, clamp=clamp, cache_slots=self.cache_slots)

    def num_parameters(self) -> int:
        return count_parameters(self.decoder)


def build_flash_vaed(
    vae: nn.Module,
    config: FlashVAEDConfig,
    solution: PruneSolution | None = None,
    clone: bool = True,
) -> FlashVAED:
    """Apply operator replacement (and optionally pruning) to ``vae``'s decoder.

    Args:
        vae: an ``AutoencoderKLWan``. Deep-copied by default so the original
            stays available as the distillation teacher.
        config: stage-wise operator / pruning configuration.
        solution: calibration result. Omit to build the unpruned phase-1/2
            student; pass it to build the phase-3 (pruned) architecture.
        clone: operate on a copy rather than in place.
    """
    student = copy.deepcopy(vae) if clone else vae
    replaced = replace_operators(student.decoder, config)
    chain = build_prune_chain(student.decoder, config)
    if solution is not None:
        apply_pruning(student.decoder, chain, solution)
    slots = patch_cache_counts(student)
    return FlashVAED(vae=student, config=config, chain=chain, cache_slots=slots, solution=solution, replaced=replaced)


def prune_flash_vaed(model: FlashVAED, solution: PruneSolution) -> FlashVAED:
    """Prune an already-built (operator-replaced) student in place.

    This is the phase-2 -> phase-3 transition: channels are sliced and identity
    shortcuts become ``W``-initialised ``1x1`` convs, keeping the weights that
    phases 1-2 trained.
    """
    apply_pruning(model.decoder, model.chain, solution)
    slots = patch_cache_counts(model.vae)
    return FlashVAED(
        vae=model.vae,
        config=model.config,
        chain=model.chain,
        cache_slots=slots,
        solution=solution,
        replaced=model.replaced,
    )


def save_flash_vaed(model: FlashVAED, path: str | Path) -> None:
    """Save the decoder weights together with everything needed to rebuild it."""
    blob = {
        "config": model.config.to_dict(),
        "decoder": {k: v.cpu() for k, v in model.decoder.state_dict().items()},
        "solution": None,
    }
    if model.solution is not None:
        solution = model.solution
        blob["solution"] = {
            "indices": {k: v.cpu() for k, v in solution.indices.items()},
            "widths": solution.widths,
            "r2": solution.r2,
            "shortcuts": {k: (w.cpu(), b.cpu()) for k, (w, b) in solution.shortcuts.items()},
            "reconstruction": {k: (w.cpu(), b.cpu()) for k, (w, b) in solution.reconstruction.items()},
            "stage_outputs": solution.stage_outputs,
        }
    torch.save(blob, path)


def load_flash_vaed(vae: nn.Module, path: str | Path, clone: bool = True, strict: bool = True) -> FlashVAED:
    """Rebuild a Flash-VAED decoder from a checkpoint and load its weights.

    The architecture is reconstructed from the stored config and retained
    indices, then the state dict is applied -- so a pruned checkpoint round-trips
    exactly.
    """
    blob = torch.load(path, map_location="cpu", weights_only=True)
    config = FlashVAEDConfig.from_dict(blob["config"])
    solution = PruneSolution(**blob["solution"]) if blob.get("solution") else None
    model = build_flash_vaed(vae, config, solution=solution, clone=clone)
    reference = next(model.decoder.parameters())
    state = {k: v.to(device=reference.device, dtype=reference.dtype) for k, v in blob["decoder"].items()}
    model.decoder.load_state_dict(state, strict=strict)
    return model


def save_pretrained_flash_vaed(model: FlashVAED, path: str | Path, **kwargs) -> None:
    """Save as a native diffusers component loadable without a base VAE."""
    from .diffusers_model import as_diffusers_model

    as_diffusers_model(model).save_pretrained(path, **kwargs)
