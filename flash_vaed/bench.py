"""Latency / FPS benchmarking and per-stage cost breakdown.

Two things the paper measures and this reproduces:

* end-to-end decoding FPS (Table 1) -- decoded pixel frames per second;
* the block-wise latency breakdown that identifies CausalConv3d as the dominant
  operator (Fig. 6).
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn

from .runtime import decode_latents
from .surgery import count_parameters
from .wan_topology import count_cache_slots, stage_modules

__all__ = ["BenchResult", "benchmark_decoder", "stage_latency", "profile_summary"]


@dataclass
class BenchResult:
    fps: float
    latency_s: float
    frames: int
    parameters: int
    peak_memory_mb: float

    def __str__(self) -> str:
        return (
            f"{self.fps:.2f} FPS ({self.latency_s * 1e3:.1f} ms for {self.frames} frames, "
            f"{self.parameters / 1e6:.2f}M params, peak {self.peak_memory_mb:.0f} MB)"
        )


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()


@torch.no_grad()
def benchmark_decoder(
    vae: nn.Module,
    decoder: nn.Module | None = None,
    latent_shape: tuple[int, int, int, int, int] = (1, 16, 21, 60, 104),
    warmup: int = 2,
    iterations: int = 5,
    device: torch.device | str = "cuda",
    dtype: torch.dtype = torch.float32,
) -> BenchResult:
    """Time streaming decode of a latent of ``latent_shape``.

    The default shape is Wan 2.1 at 480x832 / 81 frames (the paper's setting).
    """
    device = torch.device(device)
    decoder = decoder if decoder is not None else vae.decoder
    vae.to(device=device, dtype=dtype).eval()
    slots = count_cache_slots(decoder)
    latent = torch.randn(latent_shape, device=device, dtype=dtype)

    for _ in range(warmup):
        decode_latents(vae, latent, decoder, clamp=True, cache_slots=slots)
    _sync(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    start = torch.cuda.Event(enable_timing=True) if device.type == "cuda" else None
    end = torch.cuda.Event(enable_timing=True) if device.type == "cuda" else None
    if start is not None:
        start.record()
    else:
        import time

        t0 = time.perf_counter()

    frames = 0
    for _ in range(iterations):
        out = decode_latents(vae, latent, decoder, clamp=True, cache_slots=slots)
        frames += out.shape[2]

    if start is not None:
        end.record()
        _sync(device)
        elapsed = start.elapsed_time(end) / 1e3
        peak = torch.cuda.max_memory_allocated(device) / 1e6
    else:
        import time

        elapsed = time.perf_counter() - t0
        peak = 0.0

    return BenchResult(
        fps=frames / elapsed,
        latency_s=elapsed / iterations,
        frames=frames // iterations,
        parameters=count_parameters(decoder),
        peak_memory_mb=peak,
    )


@torch.no_grad()
def stage_latency(
    vae: nn.Module,
    decoder: nn.Module | None = None,
    latent_shape: tuple[int, int, int, int, int] = (1, 16, 21, 60, 104),
    iterations: int = 3,
    device: torch.device | str = "cuda",
) -> dict[str, float]:
    """Per-stage latency share (Fig. 6), measured with CUDA-synchronised hooks."""
    device = torch.device(device)
    decoder = decoder if decoder is not None else vae.decoder
    vae.to(device).eval()
    stages = stage_modules(decoder)
    totals = {name: 0.0 for name in stages}
    starts: dict[str, torch.cuda.Event | float] = {}

    def make_pre(name: str):
        def pre_hook(_module, _inputs):
            _sync(device)
            import time

            starts[name] = time.perf_counter()

        return pre_hook

    def make_post(name: str):
        def hook(_module, _inputs, output):
            _sync(device)
            import time

            totals[name] += time.perf_counter() - starts[name]
            return output

        return hook

    handles = []
    for name, module in stages.items():
        handles.append(module.register_forward_pre_hook(make_pre(name)))
        handles.append(module.register_forward_hook(make_post(name)))

    latent = torch.randn(latent_shape, device=device)
    slots = count_cache_slots(decoder)
    try:
        decode_latents(vae, latent, decoder, clamp=True, cache_slots=slots)  # warmup
        totals = {name: 0.0 for name in stages}
        for _ in range(iterations):
            decode_latents(vae, latent, decoder, clamp=True, cache_slots=slots)
    finally:
        for handle in handles:
            handle.remove()

    total = sum(totals.values()) or 1.0
    return {name: value / iterations for name, value in totals.items()} | {
        f"{name}_share": value / total for name, value in totals.items()
    }


def profile_summary(decoder: nn.Module) -> dict[str, int]:
    """Parameter count per stage plus the decoder total."""
    summary = {name: count_parameters(stage) for name, stage in stage_modules(decoder).items()}
    summary["total"] = count_parameters(decoder)
    return summary
