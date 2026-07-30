"""Small fused kernels used by the optimized decoder.

The Wan residual block evaluates ``RMSNorm -> SiLU`` twice.  In eager mode that
sequence launches several pointwise kernels around a channel reduction.  The
CUDA path below keeps the reduction and all pointwise work in one Triton
program; unsupported layouts use the equivalent PyTorch expression.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover - torch CUDA installations include Triton
    triton = None
    tl = None

__all__ = ["FusedRMSNormSiLU", "fuse_rmsnorm_silu"]


def _reference(
    x: torch.Tensor,
    gamma: torch.Tensor,
    bias: torch.Tensor,
    scale: float,
    has_bias: bool,
) -> torch.Tensor:
    needs_fp32 = x.dtype in (torch.float16, torch.bfloat16) or any(
        token in str(x.dtype) for token in ("float4_", "float8_")
    )
    normalized = F.normalize(x.float() if needs_fp32 else x, dim=1).to(x.dtype)
    value = normalized * scale * gamma
    if has_bias:
        value = value + bias
    return F.silu(value)


if triton is not None:
    @triton.jit
    def _rmsnorm_silu_kernel(
        x_ptr,
        gamma_ptr,
        bias_ptr,
        out_ptr,
        spatial: tl.constexpr,
        rows: tl.constexpr,
        channels: tl.constexpr,
        scale_value: tl.constexpr,
        has_bias_value: tl.constexpr,
        rows_per_program: tl.constexpr,
        channel_block: tl.constexpr,
    ):
        row = tl.program_id(0) * rows_per_program + tl.arange(0, rows_per_program)
        batch = row // spatial
        position = row - batch * spatial
        channel = tl.arange(0, channel_block)
        mask = (row[:, None] < rows) & (channel[None, :] < channels)
        offsets = (
            batch[:, None] * channels * spatial
            + channel[None, :] * spatial
            + position[:, None]
        )

        input_values = tl.load(x_ptr + offsets, mask=mask, other=0.0)
        values = input_values.to(tl.float32)
        sum_squares = tl.sum(values * values, axis=1)
        # torch.nn.functional.normalize uses max(||x||, eps), eps=1e-12.
        denominator = tl.maximum(tl.sqrt(sum_squares), 1.0e-12)
        normalized = (values / denominator[:, None]).to(input_values.dtype)
        normalized = (normalized * scale_value).to(input_values.dtype)
        gamma_values = tl.load(
            gamma_ptr + channel[None, :],
            mask=channel[None, :] < channels,
            other=0.0,
        )
        normalized = (normalized * gamma_values).to(input_values.dtype)
        if has_bias_value:
            bias_values = tl.load(
                bias_ptr + channel[None, :],
                mask=channel[None, :] < channels,
                other=0.0,
            )
            normalized = (normalized + bias_values).to(input_values.dtype)
        activated = normalized.to(tl.float32) * tl.sigmoid(normalized.to(tl.float32))
        tl.store(out_ptr + offsets, activated, mask=mask)


def _triton_forward(
    x: torch.Tensor,
    gamma: torch.Tensor,
    bias: torch.Tensor,
    scale: float,
    has_bias: bool,
) -> torch.Tensor:
    channels = x.shape[1]
    spatial = x.numel() // (x.shape[0] * channels)
    output = torch.empty_like(x)
    channel_block = triton.next_power_of_2(channels)
    rows_per_program = 8 if channels >= 256 else 16 if channels >= 64 else 32
    rows = x.shape[0] * spatial
    _rmsnorm_silu_kernel[(triton.cdiv(rows, rows_per_program),)](
        x,
        gamma,
        bias,
        output,
        spatial=spatial,
        rows=rows,
        channels=channels,
        scale_value=float(scale),
        has_bias_value=has_bias,
        rows_per_program=rows_per_program,
        channel_block=channel_block,
        num_warps=8 if channels >= 256 else 4,
    )
    return output


class _FusedRMSNormSiLUFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, gamma, bias, scale: float, has_bias: bool):
        ctx.scale = scale
        ctx.has_bias = has_bias
        ctx.save_for_backward(x, gamma, bias)
        return _triton_forward(x, gamma, bias, scale, has_bias)

    @staticmethod
    def backward(ctx, grad_output):
        # Training is not the latency-critical path. Recompute the compact
        # expression with PyTorch so autograd supplies a maintainable and exact
        # backward while inference keeps the one-kernel fast path.
        x, gamma, bias = ctx.saved_tensors
        need_x, need_gamma, need_bias = ctx.needs_input_grad[:3]
        with torch.enable_grad():
            x_ref = x.detach().requires_grad_(need_x)
            gamma_ref = gamma.detach().requires_grad_(need_gamma)
            bias_ref = bias.detach().requires_grad_(need_bias and ctx.has_bias)
            output = _reference(x_ref, gamma_ref, bias_ref, ctx.scale, ctx.has_bias)
            inputs = [value for value, needed in ((x_ref, need_x), (gamma_ref, need_gamma), (bias_ref, need_bias and ctx.has_bias)) if needed]
            grads = torch.autograd.grad(output, inputs, grad_output, allow_unused=True)
        iterator = iter(grads)
        grad_x = next(iterator) if need_x else None
        grad_gamma = next(iterator) if need_gamma else None
        grad_bias = next(iterator) if need_bias and ctx.has_bias else None
        return grad_x, grad_gamma, grad_bias, None, None


class FusedRMSNormSiLU(nn.Module):
    """State-dict-compatible replacement for a Wan RMS norm plus SiLU."""

    def __init__(self, norm: nn.Module):
        super().__init__()
        if not getattr(norm, "channel_first", False):
            raise ValueError("fused RMSNorm-SiLU requires channel-first normalization")
        self.channel_first = True
        self.scale = float(norm.scale)
        self.gamma = norm.gamma
        self.bias = norm.bias

    @property
    def has_bias(self) -> bool:
        return isinstance(self.bias, torch.Tensor)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bias = self.bias if self.has_bias else x.new_empty(0)
        can_fuse = (
            x.is_cuda
            and x.is_contiguous()
            and x.ndim in (4, 5)
            and x.dtype in (torch.float16, torch.bfloat16, torch.float32)
            and self.gamma.is_contiguous()
            and triton is not None
        )
        if can_fuse:
            return _FusedRMSNormSiLUFunction.apply(x, self.gamma, bias, self.scale, self.has_bias)
        return _reference(x, self.gamma, bias, self.scale, self.has_bias)


def fuse_rmsnorm_silu(decoder: nn.Module) -> int:
    """Fuse both normalization/activation pairs in every residual block."""
    from .wan_topology import stage_modules

    fused = 0
    for stage in stage_modules(decoder).values():
        for block in stage.resnets:
            if not isinstance(block.nonlinearity, nn.SiLU):
                continue
            block.norm1 = FusedRMSNormSiLU(block.norm1)
            block.norm2 = FusedRMSNormSiLU(block.norm2)
            block.nonlinearity = nn.Identity()
            fused += 2
    return fused
