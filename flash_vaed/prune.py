"""Applying independence-aware channel pruning to a Wan decoder (Sec. 3.1).

:class:`PruneSolution` is the artefact produced by calibration: which channels
survive at every point of the prune chain, plus the least-squares maps ``W``
used to initialise injected shortcuts and the phase-3 projection ``sigma``.
Applying it physically slices the decoder weights.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import torch
import torch.nn as nn

from .surgery import inject_shortcut, slice_module_in, slice_module_out, slice_norm, slice_time_conv_dup
from .wan_topology import PruneChain

__all__ = ["PruneSolution", "apply_pruning", "GradientMask"]


@dataclass
class PruneSolution:
    """Calibration result for one decoder.

    Attributes:
        indices: point name -> retained channel indices (ascending).
        widths: point name -> original channel count.
        r2: point name -> ``R^2`` of reconstructing all channels from the kept
            ones (the pruning criterion of Eq. 2).
        shortcuts: output-point name -> ``(W, b)`` for the injected ``1x1``
            shortcut of the corresponding residual block.
        reconstruction: point name -> ``(W, b)`` mapping retained channels back
            to the full channel set; used to initialise the phase-3 ``sigma``.
        stage_outputs: stage name -> point name that carries the stage output.
    """

    indices: dict[str, torch.Tensor] = field(default_factory=dict)
    widths: dict[str, int] = field(default_factory=dict)
    r2: dict[str, float] = field(default_factory=dict)
    shortcuts: dict[str, tuple[torch.Tensor, torch.Tensor]] = field(default_factory=dict)
    reconstruction: dict[str, tuple[torch.Tensor, torch.Tensor]] = field(default_factory=dict)
    stage_outputs: dict[str, str] = field(default_factory=dict)

    def to(self, device) -> "PruneSolution":
        move = lambda t: t.to(device)  # noqa: E731
        return PruneSolution(
            indices={k: move(v) for k, v in self.indices.items()},
            widths=dict(self.widths),
            r2=dict(self.r2),
            shortcuts={k: (move(w), move(b)) for k, (w, b) in self.shortcuts.items()},
            reconstruction={k: (move(w), move(b)) for k, (w, b) in self.reconstruction.items()},
            stage_outputs=dict(self.stage_outputs),
        )

    def save(self, path: str | Path) -> None:
        torch.save(
            {
                "indices": {k: v.cpu() for k, v in self.indices.items()},
                "widths": self.widths,
                "r2": self.r2,
                "shortcuts": {k: (w.cpu(), b.cpu()) for k, (w, b) in self.shortcuts.items()},
                "reconstruction": {k: (w.cpu(), b.cpu()) for k, (w, b) in self.reconstruction.items()},
                "stage_outputs": self.stage_outputs,
            },
            path,
        )

    @classmethod
    def load(cls, path: str | Path, map_location="cpu") -> "PruneSolution":
        blob = torch.load(path, map_location=map_location, weights_only=True)
        return cls(**blob)

    def summary(self) -> str:
        lines = ["point                                    kept/total     R^2"]
        for name, idx in self.indices.items():
            width = self.widths.get(name, -1)
            lines.append(f"{name:<40} {len(idx):>4}/{width:<6}  {self.r2.get(name, float('nan')):.4f}")
        return "\n".join(lines)


def apply_pruning(decoder: nn.Module, chain: PruneChain, solution: PruneSolution) -> None:
    """Slice every producer/consumer in the chain and inject the shortcuts.

    Must run on a decoder whose operators have already been replaced, using the
    chain built from that same decoder.
    """
    for point in chain.points:
        if point.name not in solution.indices:
            raise KeyError(f"no retained indices for point {point.name!r}")
        idx = solution.indices[point.name].cpu()
        if solution.widths.get(point.name, point.width) != point.width:
            raise ValueError(
                f"width mismatch at {point.name!r}: solution has "
                f"{solution.widths[point.name]}, decoder has {point.width}"
            )
        for module, kind in point.producers:
            if kind == "conv_out":
                slice_module_out(module, idx)
            elif kind == "norm":
                slice_norm(module, idx)
            else:
                raise ValueError(f"unknown producer kind {kind!r}")
        for module, kind in point.consumers:
            if kind == "conv_in":
                slice_module_in(module, idx)
            elif kind == "norm":
                slice_norm(module, idx)
            elif kind == "time_conv_dup":
                slice_time_conv_dup(module, idx)
            else:
                raise ValueError(f"unknown consumer kind {kind!r}")

    for job in chain.shortcuts:
        in_idx = solution.indices[job.in_point].cpu()
        out_idx = solution.indices[job.out_point].cpu()
        weight, bias = solution.shortcuts.get(job.out_point, (None, None))
        if weight is None and isinstance(job.block.conv_shortcut, nn.Identity):
            raise KeyError(f"missing shortcut projection for {job.out_point!r}")
        if weight is not None:
            reference = next(job.block.parameters())
            weight = weight.to(device=reference.device, dtype=reference.dtype)
            bias = bias.to(device=reference.device, dtype=reference.dtype) if bias is not None else None
        inject_shortcut(job.block, weight, bias, in_idx, out_idx)


class GradientMask:
    """Phase-2 gradient mask (App. A.3).

    During pre-pruning retained-channel enhancement, the weights that produce
    to-be-pruned channels are frozen: only the retained channels are pushed to
    fit the full-channel representation, so the pruned channels keep their
    original information instead of everything collapsing onto the kept subset.
    """

    def __init__(self, chain: PruneChain, indices: dict[str, torch.Tensor]):
        self._handles: list[torch.utils.hooks.RemovableHandle] = []
        self.masked_params = 0
        for point in chain.points:
            if point.name not in indices:
                continue
            keep = indices[point.name]
            for module, kind in point.producers:
                if kind != "conv_out":
                    continue
                for param in self._out_channel_params(module):
                    mask = torch.zeros(param.shape[0], dtype=torch.bool)
                    mask[keep.cpu()] = True
                    self._register(param, mask)
                    self.masked_params += 1

    @staticmethod
    def _out_channel_params(module: nn.Module):
        target = module
        if hasattr(module, "pointwise"):
            target = module.pointwise
        elif hasattr(module, "conv"):
            target = module.conv
        params = [target.weight]
        if getattr(target, "bias", None) is not None:
            params.append(target.bias)
        return params

    def _register(self, param: torch.Tensor, keep_mask: torch.Tensor) -> None:
        def hook(grad: torch.Tensor, keep_mask=keep_mask) -> torch.Tensor:
            mask = keep_mask.to(grad.device).view(-1, *([1] * (grad.dim() - 1)))
            return grad * mask

        self._handles.append(param.register_hook(hook))

    def remove(self) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles.clear()

    def __enter__(self) -> "GradientMask":
        return self

    def __exit__(self, *exc) -> None:
        self.remove()
