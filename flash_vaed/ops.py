"""Efficient drop-in replacements for the dominant operator (CausalConv3d).

Flash-VAED (Sec. 3.2) replaces ``CausalConv3d`` -- which accounts for >60% of the
decoder latency -- with cheaper operators chosen per decoding stage:

* deep / low-resolution stages -> ``DepthwiseSeparableCausalConv3d``
  (spatio-temporal filtering + channel mixing, cost ratio ``1/C_out + 1/N**3``)
* shallow / high-resolution stages -> ``SpatialCausalConv3d``
  (frame-wise 2D convolution; valid once temporal upsampling is done)

Every module here keeps the ``forward(x, cache_x=None)`` signature used by the
diffusers Wan decoder so surgery is a pure module swap: the surrounding
``feat_cache`` / ``feat_idx`` bookkeeping is untouched.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = [
    "CausalConv3d",
    "DepthwiseSeparableCausalConv3d",
    "SpatialCausalConv3d",
    "conv_padding",
    "convert_conv",
]


def _triple(value) -> tuple[int, int, int]:
    if isinstance(value, (tuple, list)):
        assert len(value) == 3, f"expected a 3-tuple, got {value}"
        return tuple(int(v) for v in value)
    return (int(value),) * 3


def conv_padding(conv: nn.Conv3d) -> tuple[int, int, int]:
    """Recover the logical ``(pad_t, pad_h, pad_w)`` of a causal conv.

    Causal convs move their padding into ``_padding`` (front-only in time) and
    set ``self.padding`` to zero, so the constructor argument has to be
    reconstructed from ``_padding``.
    """
    pad = getattr(conv, "_padding", None)
    if pad is None:
        return _triple(conv.padding)
    # _padding layout: (w, w, h, h, 2 * t, 0)
    return (pad[4] // 2, pad[2], pad[0])


class CausalConv3d(nn.Conv3d):
    """``WanCausalConv3d`` with ``groups`` support (needed for depthwise convs).

    Temporal padding is applied only at the front of the clip, and may be
    supplied by the streaming cache instead of zeros.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int | tuple[int, int, int],
        stride: int | tuple[int, int, int] = 1,
        padding: int | tuple[int, int, int] = 0,
        groups: int = 1,
        bias: bool = True,
    ) -> None:
        super().__init__(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            groups=groups,
            bias=bias,
        )
        self._padding = (self.padding[2], self.padding[2], self.padding[1], self.padding[1], 2 * self.padding[0], 0)
        self.padding = (0, 0, 0)

    def forward(self, x: torch.Tensor, cache_x: torch.Tensor | None = None) -> torch.Tensor:
        padding = list(self._padding)
        if cache_x is not None and self._padding[4] > 0:
            cache_x = cache_x.to(x.device)
            x = torch.cat([cache_x, x], dim=2)
            padding[4] -= cache_x.shape[2]
        x = F.pad(x, padding)
        return super().forward(x)


class DepthwiseSeparableCausalConv3d(nn.Module):
    """Causal 3D depthwise separable convolution.

    ``depthwise`` filters each channel independently with the original
    ``N x N x N`` kernel (causal in time); ``pointwise`` mixes channels with a
    ``1 x 1 x 1`` convolution. FLOPs shrink by ``1/C_out + 1/N**3`` (Eq. 10).
    """

    consumes_cache = True

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int | tuple[int, int, int] = 3,
        stride: int | tuple[int, int, int] = 1,
        padding: int | tuple[int, int, int] = 1,
        bias: bool = True,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.depthwise = CausalConv3d(
            in_channels,
            in_channels,
            kernel_size,
            stride=stride,
            padding=padding,
            groups=in_channels,
            bias=False,
        )
        self.pointwise = nn.Conv3d(in_channels, out_channels, kernel_size=1, bias=bias)

    def forward(self, x: torch.Tensor, cache_x: torch.Tensor | None = None) -> torch.Tensor:
        return self.pointwise(self.depthwise(x, cache_x))

    @classmethod
    def from_conv(cls, conv: nn.Conv3d, init: str = "svd") -> "DepthwiseSeparableCausalConv3d":
        """Build a separable conv initialised from a dense causal conv.

        ``init="svd"`` takes, for every input channel ``c``, the best rank-1
        approximation of ``W[:, c]`` viewed as a ``(C_out, N**3)`` matrix. That
        is the Frobenius-optimal separable factorisation of the original kernel,
        which gives the student a far better starting point than random init.
        """
        weight = conv.weight.detach()
        c_out, c_in = weight.shape[:2]
        module = cls(
            c_in,
            c_out,
            kernel_size=conv.kernel_size,
            stride=conv.stride,
            padding=conv_padding(conv),
            bias=conv.bias is not None,
        )
        module.to(device=weight.device, dtype=weight.dtype)
        if init == "svd":
            # (C_in, C_out, K) -> per-input-channel rank-1 factorisation
            mats = weight.permute(1, 0, 2, 3, 4).reshape(c_in, c_out, -1).float()
            u, s, vh = torch.linalg.svd(mats, full_matrices=False)
            dw = vh[:, 0, :]  # (C_in, K)
            pw = u[:, :, 0] * s[:, :1]  # (C_in, C_out)
            module.depthwise.weight.data.copy_(dw.reshape(c_in, 1, *conv.kernel_size).to(weight.dtype))
            module.pointwise.weight.data.copy_(pw.t().reshape(c_out, c_in, 1, 1, 1).to(weight.dtype))
        elif init == "mean":
            dw = weight.mean(dim=0, keepdim=False).unsqueeze(1)  # (C_in, 1, kt, kh, kw)
            module.depthwise.weight.data.copy_(dw)
            module.pointwise.weight.data.copy_(weight.sum(dim=(2, 3, 4)).unsqueeze(-1)[..., None, None])
        elif init == "random":
            pass
        else:
            raise ValueError(f"unknown dwsep init: {init!r}")
        if conv.bias is not None:
            module.pointwise.bias.data.copy_(conv.bias.detach())
        return module


class SpatialCausalConv3d(nn.Module):
    """Frame-wise 2D convolution with the ``CausalConv3d`` call signature.

    Used in the shallow (high-resolution) stages where temporal upsampling has
    already completed, so no temporal receptive field is needed. ``cache_x`` is
    accepted and ignored -- the operator is stateless in time, but it still
    occupies its ``feat_idx`` slot so the caller's cache bookkeeping is
    unchanged.
    """

    consumes_cache = True

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int | tuple[int, int, int] = 3,
        stride: int | tuple[int, int, int] = 1,
        padding: int | tuple[int, int, int] = 1,
        bias: bool = True,
    ) -> None:
        super().__init__()
        kt, kh, kw = _triple(kernel_size)
        st, sh, sw = _triple(stride)
        pt, ph, pw = _triple(padding)
        del kt, st, pt  # temporal extent is dropped on purpose
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.conv = nn.Conv2d(
            in_channels, out_channels, kernel_size=(kh, kw), stride=(sh, sw), padding=(ph, pw), bias=bias
        )

    def forward(self, x: torch.Tensor, cache_x: torch.Tensor | None = None) -> torch.Tensor:
        b, c, t, h, w = x.shape
        y = self.conv(x.permute(0, 2, 1, 3, 4).reshape(b * t, c, h, w))
        return y.view(b, t, y.shape[1], y.shape[2], y.shape[3]).permute(0, 2, 1, 3, 4)

    @classmethod
    def from_conv(cls, conv: nn.Conv3d, init: str = "temporal_sum") -> "SpatialCausalConv3d":
        """Collapse a dense causal conv into a 2D conv.

        ``temporal_sum`` sums the kernel over time, which reproduces the
        original op exactly for temporally constant input and is the natural
        initialisation for near-static high-resolution features.  ``center``
        keeps only the last (causal) temporal tap.
        """
        weight = conv.weight.detach()
        module = cls(
            conv.in_channels,
            conv.out_channels,
            kernel_size=conv.kernel_size,
            stride=conv.stride,
            padding=conv_padding(conv),
            bias=conv.bias is not None,
        )
        module.to(device=weight.device, dtype=weight.dtype)
        if init == "temporal_sum":
            module.conv.weight.data.copy_(weight.sum(dim=2))
        elif init == "center":
            module.conv.weight.data.copy_(weight[:, :, weight.shape[2] // 2])
        elif init == "random":
            pass
        else:
            raise ValueError(f"unknown spatial init: {init!r}")
        if conv.bias is not None:
            module.conv.bias.data.copy_(conv.bias.detach())
        return module


def convert_conv(conv: nn.Conv3d, operator: str, dwsep_init: str = "svd", spatial_init: str = "temporal_sum"):
    """Return the replacement for ``conv`` under the requested operator."""
    if operator in ("keep", None):
        return conv
    if operator == "dwsep":
        return DepthwiseSeparableCausalConv3d.from_conv(conv, init=dwsep_init)
    if operator == "spatial2d":
        return SpatialCausalConv3d.from_conv(conv, init=spatial_init)
    raise ValueError(f"unknown operator: {operator!r}")
