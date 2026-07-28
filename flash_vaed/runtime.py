"""Running the decoder: streaming decode plus feature taps.

The diffusers Wan decoder only performs temporal upsampling on its cached
(streaming) path -- ``WanResample`` skips ``time_conv`` entirely when
``feat_cache is None``. Training and evaluation therefore have to use the same
chunk-by-chunk loop as ``AutoencoderKLWan._decode``; :func:`decode_chunked`
does that while staying differentiable.

Because that loop is one autograd graph spanning every latent frame, activation
memory grows linearly in clip length: an 81-frame 480x832 clip needs ~15 GiB per
latent frame in the unpruned student, i.e. far past an 80 GB card. Passing
``checkpoint_chunks=True`` recomputes each chunk during the backward pass
instead, which makes peak memory flat in clip length. diffusers does not help
here -- ``AutoencoderKLWan._supports_gradient_checkpointing`` is ``False`` and
the ``gradient_checkpointing`` attributes on its blocks are never read.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from contextlib import contextmanager

import torch
import torch.nn as nn
import torch.utils.checkpoint

from .wan_topology import count_cache_slots

__all__ = ["FeatureTaps", "row_sampler", "decode_chunked", "decode_latents", "patch_cache_counts"]


def row_sampler(max_rows: int, seed: int | None = None) -> Callable[[torch.Tensor], torch.Tensor]:
    """Reduce a ``(B, C, T, H, W)`` chunk to ``(n, C)`` sampled positions.

    Both consumers of channel-wise feature statistics -- calibration and the
    phase-2 ``L_ce`` -- subsample positions anyway, so sampling *per chunk*
    instead of buffering the whole clip and sampling at the end costs nothing
    statistically (it stratifies over time, if anything) and removes the
    dominant memory term: 14 tapped points over an 81-frame 480x832 clip is
    ~50 GiB of retained features.
    """
    generator = torch.Generator().manual_seed(seed) if seed is not None else None

    def sample(feat: torch.Tensor) -> torch.Tensor:
        flat = feat.permute(0, 2, 3, 4, 1).reshape(-1, feat.shape[1])
        if flat.shape[0] > max_rows:
            keep = torch.randint(0, flat.shape[0], (max_rows,), generator=generator).to(flat.device)
            flat = flat[keep]
        return flat

    return sample


class FeatureTaps:
    """Collect the outputs of selected modules across streaming chunks.

    Features are concatenated across chunks so a tap yields one tensor for the
    whole clip, matching what the distillation / calibration code expects: along
    time for raw feature maps, along the sample axis when ``sampler`` reduces
    each chunk to ``(n, C)`` rows.

    Two ways to drive it:

    * as a context manager, which registers forward hooks for the duration of
      the block -- simple, but incompatible with ``checkpoint_chunks`` because
      the hooks would fire a second time during recomputation and buffer every
      chunk twice;
    * by handing it to :func:`decode_chunked` as ``taps=``, which captures the
      values *inside* the checkpointed region and returns them as explicit
      outputs of it. This is correct either way, so it is what the library uses.
    """

    def __init__(
        self,
        taps: dict[str, nn.Module],
        detach: bool = False,
        sampler: Callable[[torch.Tensor], torch.Tensor] | None = None,
    ):
        self.taps = taps
        self.detach = detach
        self.sampler = sampler
        self._cat_dim = 0 if sampler is not None else 2
        self._buffers: dict[str, list[torch.Tensor]] = {name: [] for name in taps}
        self._handles: list[torch.utils.hooks.RemovableHandle] = []

    @property
    def names(self) -> list[str]:
        return list(self.taps)

    def transform(self, tensor: torch.Tensor) -> torch.Tensor:
        """Detach / subsample a captured value. Runs inside the checkpointed
        region, so only the reduced tensor is kept alive."""
        if self.detach:
            tensor = tensor.detach()
        if self.sampler is not None:
            tensor = self.sampler(tensor)
        return tensor

    def append(self, name: str, tensor: torch.Tensor) -> None:
        """Buffer an already-transformed value."""
        self._buffers[name].append(tensor)

    def _make_hook(self, name: str):
        def hook(_module, _inputs, output):
            self.append(name, self.transform(_first_tensor(output)))

        return hook

    def __enter__(self) -> "FeatureTaps":
        for name, module in self.taps.items():
            self._handles.append(module.register_forward_hook(self._make_hook(name)))
        return self

    def __exit__(self, *exc) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles.clear()

    def reset(self) -> None:
        self._buffers = {name: [] for name in self.taps}

    def features(self, dim: int | None = None) -> dict[str, torch.Tensor]:
        cat_dim = self._cat_dim if dim is None else dim
        out = {}
        for name, chunks in self._buffers.items():
            if not chunks:
                continue
            out[name] = chunks[0] if len(chunks) == 1 else torch.cat(chunks, dim=cat_dim)
        return out


def _first_tensor(output):
    return output[0] if isinstance(output, tuple) else output


def _capture_hook(captured: list, slot: int, owner: FeatureTaps):
    def hook(_module, _inputs, output):
        captured[slot] = owner.transform(_first_tensor(output))

    return hook


def _tap_specs(taps) -> list[tuple[FeatureTaps, str, nn.Module]]:
    """Flatten one or more :class:`FeatureTaps` into ``(owner, name, module)``."""
    if taps is None:
        return []
    objs: Sequence[FeatureTaps] = [taps] if isinstance(taps, FeatureTaps) else list(taps)
    return [(obj, name, obj.taps[name]) for obj in objs for name in obj.names]


def _chunk_fn(decoder: nn.Module, first_chunk: bool, specs: list):
    """One streaming step as a pure function of ``(chunk, *cache)``.

    ``feat_cache`` is threaded through explicitly rather than mutated in place so
    that recomputation under :func:`torch.utils.checkpoint.checkpoint` sees the
    same cache state the original forward did.
    """

    def run(x_chunk: torch.Tensor, *cache_in):
        cache = list(cache_in)
        captured: list = [None] * len(specs)
        handles = [
            module.register_forward_hook(_capture_hook(captured, slot, owner))
            for slot, (owner, _name, module) in enumerate(specs)
        ]
        try:
            out = decoder(x_chunk, feat_cache=cache, feat_idx=[0], first_chunk=first_chunk)
        finally:
            for handle in handles:
                handle.remove()
        return (out, *captured, *cache)

    return run


def decode_chunked(
    decoder: nn.Module,
    x: torch.Tensor,
    cache_slots: int | None = None,
    clamp: bool = False,
    taps: FeatureTaps | Iterable[FeatureTaps] | None = None,
    checkpoint_chunks: bool = False,
) -> torch.Tensor:
    """Decode ``x`` (already through ``post_quant_conv``) one latent frame at a time.

    Args:
        decoder: a ``WanDecoder3d``, optionally after Flash-VAED surgery.
        x: ``(B, z_dim, T, H, W)``.
        cache_slots: size of the streaming cache; derived from the topology when
            omitted.
        clamp: clamp the output to ``[-1, 1]`` (inference behaviour).
        taps: :class:`FeatureTaps` (or several) to fill from inside the loop.
        checkpoint_chunks: recompute each chunk in the backward pass. Makes peak
            activation memory flat in clip length at roughly +30% step time. Only
            applies while grad is enabled, so inference paths are unaffected.
    """
    slots = cache_slots if cache_slots is not None else count_cache_slots(decoder)
    specs = _tap_specs(taps)
    use_checkpoint = checkpoint_chunks and torch.is_grad_enabled()

    feat_cache: list = [None] * slots
    chunks = []
    for i in range(x.shape[2]):
        run = _chunk_fn(decoder, i == 0, specs)
        frame = x[:, :, i : i + 1]
        if use_checkpoint:
            # preserve_rng_state matters: `row_sampler` draws indices, and a
            # different draw on recompute would attribute gradients to the wrong
            # rows rather than fail loudly.
            result = torch.utils.checkpoint.checkpoint(
                run, frame, *feat_cache, use_reentrant=False, preserve_rng_state=True
            )
        else:
            result = run(frame, *feat_cache)
        chunks.append(result[0])
        for slot, (owner, name, _module) in enumerate(specs):
            value = result[1 + slot]
            if value is not None:
                owner.append(name, value)
        feat_cache = list(result[1 + len(specs) :])

    video = torch.cat(chunks, dim=2)
    return video.clamp(-1.0, 1.0) if clamp else video


def decode_latents(
    vae: nn.Module,
    z: torch.Tensor,
    decoder: nn.Module | None = None,
    clamp: bool = False,
    cache_slots: int | None = None,
    taps: FeatureTaps | Iterable[FeatureTaps] | None = None,
    checkpoint_chunks: bool = False,
) -> torch.Tensor:
    """``post_quant_conv`` + streaming decode, with a swappable decoder.

    ``z`` is cast to the model's dtype, so a bf16 decoder can be fed fp32
    latents (dataset tensors) without an explicit conversion at every call site.
    """
    x = vae.post_quant_conv(z.to(dtype=vae.post_quant_conv.weight.dtype))
    return decode_chunked(
        decoder if decoder is not None else vae.decoder,
        x,
        cache_slots,
        clamp,
        taps=taps,
        checkpoint_chunks=checkpoint_chunks,
    )


def patch_cache_counts(vae: nn.Module) -> int:
    """Refresh ``AutoencoderKLWan._cached_conv_counts`` after surgery.

    diffusers caches the number of ``WanCausalConv3d`` modules at construction
    time; Flash-VAED replacements are not that class, so the cached count would
    under-size the streaming cache list.
    """
    slots = count_cache_slots(vae.decoder)
    if hasattr(vae, "_cached_conv_counts"):
        vae._cached_conv_counts["decoder"] = slots
    return slots


@contextmanager
def eval_mode(module: nn.Module):
    was_training = module.training
    module.eval()
    try:
        yield module
    finally:
        module.train(was_training)
