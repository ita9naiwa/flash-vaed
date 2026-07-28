"""Linear-dependence machinery behind independence-aware channel pruning.

A channel is treated as redundant when it can be linearly reconstructed from the
retained channels (Sec. 3.1):

    Y_hat = W X                                              (Eq. 1)
    R^2   = 1 - ||Y - W X||_F^2 / ||Y - mean(Y)||_F^2         (Eq. 2)
    L_ce  = 1 - R^2                                           (Eq. 3)

Feature matrices are ``(N, C)``: ``N`` sampled spatio-temporal positions,
``C`` channels.
"""

from __future__ import annotations

import torch

__all__ = [
    "least_squares",
    "r2_score",
    "expressivity_loss",
    "greedy_channel_selection",
    "explained_variance_curve",
]


def _ridge_solve(x: torch.Tensor, y: torch.Tensor, ridge: float) -> torch.Tensor:
    """Solve ``min_A ||x A - y||_F`` via regularised normal equations.

    Normal equations (rather than ``torch.linalg.lstsq``) keep this both
    differentiable and numerically robust when the retained channels are nearly
    collinear.
    """
    xtx = x.t() @ x
    if ridge > 0:
        eps = ridge * torch.diagonal(xtx).mean().clamp_min(torch.finfo(xtx.dtype).tiny)
        xtx = xtx + eps * torch.eye(xtx.shape[0], device=x.device, dtype=x.dtype)
    return torch.linalg.solve(xtx, x.t() @ y)


def least_squares(
    x: torch.Tensor,
    y: torch.Tensor,
    ridge: float = 1e-6,
    intercept: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Least-squares map from retained channels to targets.

    Returns ``(W, b)`` with ``y_hat = x @ W.T + b``, i.e. ``W`` has shape
    ``(C_y, C_x)`` so it can be dropped straight into a ``1x1`` conv weight.
    """
    x = x.to(torch.float32)
    y = y.to(torch.float32)
    if intercept:
        x_mean = x.mean(dim=0, keepdim=True)
        y_mean = y.mean(dim=0, keepdim=True)
        a = _ridge_solve(x - x_mean, y - y_mean, ridge)
        bias = (y_mean - x_mean @ a).squeeze(0)
    else:
        a = _ridge_solve(x, y, ridge)
        bias = torch.zeros(y.shape[1], device=y.device, dtype=y.dtype)
    return a.t().contiguous(), bias.contiguous()


def r2_score(y: torch.Tensor, y_hat: torch.Tensor) -> torch.Tensor:
    """Coefficient of determination over all channels jointly (Eq. 2)."""
    y = y.to(torch.float32)
    y_hat = y_hat.to(torch.float32)
    ss_res = (y - y_hat).pow(2).sum()
    ss_tot = (y - y.mean(dim=0, keepdim=True)).pow(2).sum()
    return 1.0 - ss_res / ss_tot.clamp_min(torch.finfo(y.dtype).eps)


def expressivity_loss(feats: torch.Tensor, retained: torch.Tensor, ridge: float = 1e-6) -> torch.Tensor:
    """``L_ce = 1 - R^2`` of reconstructing all channels from the retained ones.

    Differentiable in ``feats``: minimising it during phase 2 pushes information
    into the channels that pruning will keep.
    """
    y = feats.to(torch.float32)
    y = y - y.mean(dim=0, keepdim=True)
    x = y[:, retained]
    a = _ridge_solve(x, y, ridge)
    ss_res = (y - x @ a).pow(2).sum()
    ss_tot = y.pow(2).sum()
    return ss_res / ss_tot.clamp_min(torch.finfo(y.dtype).eps)


@torch.no_grad()
def greedy_channel_selection(
    feats: torch.Tensor,
    num_keep: int,
    return_curve: bool = False,
) -> tuple[torch.Tensor, list[float]]:
    """Greedily pick channels that maximise the marginal gain of ``R^2``.

    Each step adds the channel whose residual direction explains the most
    remaining variance across *all* channels, then deflates the residual
    matrix. Deflation makes this exact greedy forward selection under the
    least-squares objective of Eq. 2 while costing one ``C x C`` Gram matrix per
    step instead of one least-squares solve per candidate.

    Args:
        feats: ``(N, C)`` calibration features.
        num_keep: number of channels to retain.
        return_curve: also return the ``R^2`` after every selection step.

    Returns:
        ``(indices, curve)`` with ``indices`` sorted ascending.
    """
    y = feats.to(torch.float32)
    n, c = y.shape
    if not 0 < num_keep <= c:
        raise ValueError(f"num_keep must be in (0, {c}], got {num_keep}")

    residual = y - y.mean(dim=0, keepdim=True)
    ss_tot = residual.pow(2).sum().clamp_min(torch.finfo(y.dtype).eps)
    selected: list[int] = []
    curve: list[float] = []
    eps = torch.finfo(y.dtype).eps

    for _ in range(num_keep):
        norms = residual.pow(2).sum(dim=0)  # (C,)
        gram = residual.t() @ residual  # (C, C)
        # variance of every channel explained by candidate j, summed over channels
        gain = gram.pow(2).sum(dim=1) / norms.clamp_min(eps)
        gain[norms <= eps * float(n)] = -float("inf")
        if selected:
            gain[torch.tensor(selected, device=y.device)] = -float("inf")
        pick = int(torch.argmax(gain).item())
        selected.append(pick)

        direction = residual[:, pick : pick + 1]
        denom = direction.pow(2).sum().clamp_min(eps)
        residual = residual - direction @ (direction.t() @ residual) / denom
        if return_curve:
            curve.append(float(1.0 - residual.pow(2).sum() / ss_tot))

    indices = torch.tensor(sorted(selected), dtype=torch.long, device=feats.device)
    return indices, curve


@torch.no_grad()
def explained_variance_curve(feats: torch.Tensor) -> torch.Tensor:
    """Cumulative explained-variance ratio of the channel SVD (Fig. 4)."""
    y = feats.to(torch.float32)
    y = y - y.mean(dim=0, keepdim=True)
    sv = torch.linalg.svdvals(y)
    energy = sv.pow(2)
    return torch.cumsum(energy, dim=0) / energy.sum().clamp_min(torch.finfo(y.dtype).eps)
