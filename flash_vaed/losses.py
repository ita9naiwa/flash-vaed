"""Objectives of the three-phase dynamic distillation framework (Sec. 3.3).

    phase 1 / 3:  L = a1*L1 + a2*LPIPS + a3*L_distill + a4*L_ssim        (Eq. 5)
    phase 2    :  L = ... + a5*L_ce                                      (Eq. 6)

``L_distill`` is the feature loss of Eq. 4, with the phase-dependent adaptation
layer ``sigma`` (identity while widths match, a ``W``-initialised ``1x1``
convolution once the shallow stages are pruned).
"""

from __future__ import annotations

import warnings

import torch
import torch.nn as nn
import torch.nn.functional as F

from .linalg import expressivity_loss

__all__ = ["ssim", "ssim_loss", "LPIPSLoss", "ProjectionSigma", "distill_loss", "expressivity_term"]


def _gaussian_window(window_size: int, sigma: float, channels: int, device, dtype) -> torch.Tensor:
    coords = torch.arange(window_size, device=device, dtype=torch.float32) - (window_size - 1) / 2
    g = torch.exp(-(coords**2) / (2 * sigma**2))
    g = g / g.sum()
    window = torch.outer(g, g)
    return window.expand(channels, 1, window_size, window_size).to(dtype)


def _flatten_time(x: torch.Tensor) -> torch.Tensor:
    if x.dim() == 5:
        b, c, t, h, w = x.shape
        return x.permute(0, 2, 1, 3, 4).reshape(b * t, c, h, w)
    return x


def ssim(
    x: torch.Tensor,
    y: torch.Tensor,
    data_range: float = 2.0,
    window_size: int = 11,
    sigma: float = 1.5,
) -> torch.Tensor:
    """Mean SSIM over frames. Inputs are ``(B, C, T, H, W)`` in ``[-1, 1]``."""
    x = _flatten_time(x).float()
    y = _flatten_time(y).float()
    window_size = min(window_size, x.shape[-1], x.shape[-2])
    if window_size % 2 == 0:
        window_size -= 1
    channels = x.shape[1]
    window = _gaussian_window(window_size, sigma, channels, x.device, x.dtype)
    pad = window_size // 2

    def blur(t: torch.Tensor) -> torch.Tensor:
        return F.conv2d(t, window, padding=pad, groups=channels)

    mu_x, mu_y = blur(x), blur(y)
    mu_x2, mu_y2, mu_xy = mu_x * mu_x, mu_y * mu_y, mu_x * mu_y
    sigma_x = blur(x * x) - mu_x2
    sigma_y = blur(y * y) - mu_y2
    sigma_xy = blur(x * y) - mu_xy

    c1 = (0.01 * data_range) ** 2
    c2 = (0.03 * data_range) ** 2
    numerator = (2 * mu_xy + c1) * (2 * sigma_xy + c2)
    denominator = (mu_x2 + mu_y2 + c1) * (sigma_x + sigma_y + c2)
    return (numerator / denominator).mean()


def ssim_loss(x: torch.Tensor, y: torch.Tensor, data_range: float = 2.0) -> torch.Tensor:
    return 1.0 - ssim(x, y, data_range=data_range)


class LPIPSLoss(nn.Module):
    """Perceptual loss, evaluated on a random subset of frames.

    ``lpips`` is an optional dependency: when it is missing the term is dropped
    (and reported as zero) instead of failing the run.
    """

    def __init__(self, net: str = "vgg", max_frames: int = 8):
        super().__init__()
        self.max_frames = max_frames
        self.available = False
        try:
            import lpips  # type: ignore

            self.model = lpips.LPIPS(net=net)
            self.model.eval()
            for param in self.model.parameters():
                param.requires_grad_(False)
            self.available = True
        except Exception as exc:  # pragma: no cover - depends on the environment
            warnings.warn(f"LPIPS unavailable ({exc}); the alpha_2 term is disabled.", stacklevel=2)
            self.model = None

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        if not self.available:
            return x.new_zeros(())
        xf = _flatten_time(x)
        yf = _flatten_time(y)
        if xf.shape[0] > self.max_frames:
            keep = torch.randperm(xf.shape[0], device=xf.device)[: self.max_frames]
            xf, yf = xf[keep], yf[keep]
        return self.model(xf.float(), yf.float()).mean()


class ProjectionSigma(nn.Module):
    """Phase-dependent adaptation layer ``sigma`` of Eq. 4.

    Identity while the student and teacher feature widths agree; a ``1x1``
    convolution from the retained channels to the teacher's full channel set
    once pruning has happened. Initialising it with the least-squares ``W``
    from phase 2 is worth ~2 dB PSNR over random init (Table 3).
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        weight: torch.Tensor | None = None,
        bias: torch.Tensor | None = None,
    ):
        super().__init__()
        self.identity = in_channels == out_channels and weight is None
        if self.identity:
            self.proj = nn.Identity()
        else:
            self.proj = nn.Conv3d(in_channels, out_channels, kernel_size=1, bias=True)
            if weight is not None:
                self.proj.weight.data.copy_(weight.reshape(out_channels, in_channels, 1, 1, 1))
                self.proj.bias.data.copy_(bias if bias is not None else torch.zeros(out_channels))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.identity:
            return x
        # features may arrive in the autocast dtype while sigma stays fp32
        return self.proj(x.to(self.proj.weight.dtype))


def distill_loss(
    student: dict[str, torch.Tensor],
    teacher: dict[str, torch.Tensor],
    sigmas: nn.ModuleDict | None = None,
) -> torch.Tensor:
    """Feature distillation loss of Eq. 4, summed over the tapped stages."""
    total: torch.Tensor | None = None
    for name, feat in student.items():
        if name not in teacher:
            continue
        target = teacher[name]
        if sigmas is not None and name in sigmas:
            feat = sigmas[name](feat)
        if feat.shape != target.shape:
            raise ValueError(
                f"feature mismatch at {name!r}: student {tuple(feat.shape)} vs teacher {tuple(target.shape)}; "
                "a projection sigma is required for pruned stages"
            )
        term = (feat.float() - target.float()).abs().mean()
        total = term if total is None else total + term
    if total is None:
        device = next(iter(student.values())).device if student else torch.device("cpu")
        return torch.zeros((), device=device)
    return total


def expressivity_term(
    features: dict[str, torch.Tensor],
    retained: dict[str, torch.Tensor],
    max_samples: int = 4096,
) -> torch.Tensor:
    """Mean ``L_ce`` (Eq. 3) over every tensor that pruning will shrink."""
    terms = []
    for name, idx in retained.items():
        feat = features.get(name)
        if feat is None:
            continue
        # ``FeatureTaps`` may already have reduced checkpointed chunks to
        # sampled ``(N, C)`` rows to avoid retaining full-resolution maps.
        flat = feat if feat.dim() == 2 else feat.permute(0, 2, 3, 4, 1).reshape(-1, feat.shape[1])
        if flat.shape[0] > max_samples:
            keep = torch.randperm(flat.shape[0], device=flat.device)[:max_samples]
            flat = flat[keep]
        terms.append(expressivity_loss(flat, idx.to(flat.device)))
    if not terms:
        return torch.zeros(())
    return torch.stack(terms).mean()
