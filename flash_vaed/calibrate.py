"""Calibration: pick the retained channels and fit the projection matrices.

Runs the decoder over a handful of latents, taps every channel-carrying tensor
of the prune chain, then for each of them

1. greedily selects the channels that maximise the marginal gain of ``R^2``
   (Sec. 3.1, step 1), and
2. fits the least-squares maps ``W`` used to initialise the injected ``1x1``
   shortcuts (App. A.2) and the phase-3 adaptation layer ``sigma`` (Sec. 3.3).
"""

from __future__ import annotations

from collections.abc import Iterable

import torch
import torch.nn as nn

from .linalg import explained_variance_curve, greedy_channel_selection, least_squares, r2_score
from .prune import PruneSolution
from .runtime import FeatureTaps, decode_latents, row_sampler
from .wan_topology import PruneChain

__all__ = ["collect_point_features", "solve_pruning", "calibrate", "svd_report"]


def _flatten(feat: torch.Tensor, max_samples: int, generator: torch.Generator) -> torch.Tensor:
    """``(B, C, T, H, W)`` -> ``(N, C)``, subsampling spatio-temporal positions."""
    flat = feat.permute(0, 2, 3, 4, 1).reshape(-1, feat.shape[1]).float()
    if flat.shape[0] > max_samples:
        keep = torch.randint(0, flat.shape[0], (max_samples,), generator=generator).to(flat.device)
        flat = flat[keep]
    return flat


@torch.no_grad()
def collect_point_features(
    vae: nn.Module,
    decoder: nn.Module,
    chain: PruneChain,
    latents: Iterable[torch.Tensor],
    samples_per_batch: int = 2048,
    device: torch.device | str | None = None,
    seed: int = 0,
) -> dict[str, torch.Tensor]:
    """Sample ``(N, C)`` feature matrices for every point of the chain."""
    if not chain.points:
        return {}
    device = device or next(decoder.parameters()).device
    collected: dict[str, list[torch.Tensor]] = {p.name: [] for p in chain.points}
    taps = {p.name: p.tap for p in chain.points}

    for z in latents:
        z = z.to(device)
        hooks = FeatureTaps(
            taps,
            detach=True,
            sampler=row_sampler(max(1, samples_per_batch // z.shape[2]), seed=seed),
        )
        decode_latents(vae, z, decoder=decoder, taps=hooks)
        features = hooks.features()
        for name, feat in features.items():
            collected[name].append(feat.float().cpu())

    return {name: torch.cat(parts, dim=0) for name, parts in collected.items() if parts}


def solve_pruning(
    chain: PruneChain,
    features: dict[str, torch.Tensor],
    indices: dict[str, torch.Tensor] | None = None,
    ridge: float = 1e-6,
    device: torch.device | str = "cpu",
) -> PruneSolution:
    """Select channels (or reuse a previous selection) and fit all ``W``.

    Passing ``indices`` refits the projections without changing the retained
    channels -- what phase 3 needs after phase 2 has reshaped the features.
    """
    solution = PruneSolution()
    for point in chain.points:
        feat = features[point.name].to(device)
        solution.widths[point.name] = point.width
        if feat.shape[1] != point.width:
            raise ValueError(f"{point.name}: features have {feat.shape[1]} channels, expected {point.width}")
        if indices is not None and point.name in indices:
            idx = indices[point.name].to(feat.device)
        else:
            idx, _ = greedy_channel_selection(feat, point.num_keep)
        solution.indices[point.name] = idx.cpu()

        weight, bias = least_squares(feat[:, idx], feat, ridge=ridge)
        solution.reconstruction[point.name] = (weight.cpu(), bias.cpu())
        solution.r2[point.name] = float(r2_score(feat, feat[:, idx] @ weight.t() + bias))

    for job in chain.shortcuts:
        in_point = chain.by_name(job.in_point)
        out_point = chain.by_name(job.out_point)
        if not isinstance(job.block.conv_shortcut, nn.Identity):
            continue  # block owns a projection shortcut: it is sliced, not re-fitted
        if in_point.width != out_point.width:
            raise ValueError(
                f"identity shortcut across different widths ({in_point.name}: {in_point.width} -> "
                f"{out_point.name}: {out_point.width})"
            )
        feat = features[in_point.name].to(device)
        source = feat[:, solution.indices[in_point.name].to(feat.device)]
        target = feat[:, solution.indices[out_point.name].to(feat.device)]
        weight, bias = least_squares(source, target, ridge=ridge)
        solution.shortcuts[job.out_point] = (weight.cpu(), bias.cpu())

    # stage output = last point belonging to that stage (post-upsampler if any)
    for point in chain.points:
        stage = point.name.split(".")[0]
        if stage.startswith("entry:"):
            continue
        solution.stage_outputs[stage] = point.name
    return solution


def calibrate(
    vae: nn.Module,
    decoder: nn.Module,
    chain: PruneChain,
    latents: Iterable[torch.Tensor],
    samples_per_batch: int = 2048,
    indices: dict[str, torch.Tensor] | None = None,
    device: torch.device | str | None = None,
    solve_device: torch.device | str = "cpu",
) -> tuple[PruneSolution, dict[str, torch.Tensor]]:
    """Collect features and solve, returning ``(solution, features)``."""
    features = collect_point_features(vae, decoder, chain, latents, samples_per_batch, device)
    solution = solve_pruning(chain, features, indices=indices, device=solve_device)
    return solution, features


def svd_report(features: dict[str, torch.Tensor], threshold: float = 0.99) -> dict[str, float]:
    """Fraction of channel components needed to explain ``threshold`` variance.

    Reproduces the redundancy analysis of Fig. 4 (the paper reports ~22%).
    """
    report = {}
    for name, feat in features.items():
        curve = explained_variance_curve(feat)
        needed = int(torch.searchsorted(curve, torch.tensor(threshold, dtype=curve.dtype)).item()) + 1
        report[name] = needed / curve.numel()
    return report
