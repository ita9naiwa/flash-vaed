# Flash-VAED

Work-in-progress independent reproduction of **Flash-VAED: Plug-and-Play VAE
Decoders for Efficient Video Generation** for the diffusers Wan 2.1 video VAE.
The implementation in this repository is developed by checking each component
against the method, equations, and experimental settings described in the paper.

- **Paper:** [arXiv:2602.19161](https://arxiv.org/abs/2602.19161)
- **Official repository:** [Aoko955/Flash-VAED](https://github.com/Aoko955/Flash-VAED)
  (currently under construction)

> **Authorship:** This repository's code and documentation were created by
> [OpenAI Codex](https://openai.com/codex/) in collaboration with the repository
> owner. It is an independent, ongoing reproduction and comparison effort—not an
> official release from the paper's authors or a copy of their code.

## Paper-to-implementation comparison

The table below is the working cross-check between the paper and this repository.
It shows where each reported method is implemented so that behavior, equations,
and experimental results can be compared directly. Details that the paper leaves
unspecified are called out separately in [Implementation notes](#implementation-notes).

| Paper method | Implementation in this repository | Comparison target |
| --- | --- | --- |
| §3.1 Independence-aware channel pruning (Eq. 1–3, App. A.2) | `flash_vaed/linalg.py`, `calibrate.py`, `prune.py`, `wan_topology.py` | channel selection, reconstruction R², pruning ratio |
| §3.2 Stage-wise dominant operator optimisation (Eq. 7–10) | `flash_vaed/ops.py`, `surgery.py` | operator substitution, parameter ratio, decoder latency |
| §3.3 Three-phase dynamic distillation (Eq. 4–6, App. A.3) | `flash_vaed/distill.py`, `losses.py` | phase schedule, loss terms, gradient masking |
| §4 Experiments (Table 1, Fig. 6) | `flash_vaed/metrics.py`, `bench.py` | PSNR/SSIM/LPIPS, FPS, memory, stage breakdown |

This comparison is limited by the information and compute available: matching an
equation or architecture does not by itself establish reproduction of the paper's
trained quality numbers. Results measured in this repository are labeled as such,
while values quoted from the paper are identified explicitly.

## Measured results

Real `Wan-AI/Wan2.1-T2V-1.3B-Diffusers` VAE, 81 frames at 480×832 (latent `1×16×21×60×104`),
single H100 80GB, streaming decode. bf16 is the default; fp32 is shown because the relative
speedup depends on it.

| decoder | bf16 FPS | bf16 peak mem | fp32 FPS | decoder params | bf16 / fp32 speedup |
| --- | --- | --- | --- | --- | --- |
| original Wan 2.1 | 39.3 | 5.2 GB | 25.2 | 73.30 M | 1.00× / 1.00× |
| operator replacement only | 63.2 | 4.6 GB | 49.6 | 9.05 M | 1.61× / 1.97× |
| channel pruning only (1/8) | 136.8 | 2.4 GB | 96.1 | 65.20 M | 3.48× / 3.82× |
| **Flash-VAED (both)** | **181.4** | **2.4 GB** | **149.6** | **5.85 M** | **4.61× / 5.94×** |

Latency drops from 2060 ms to 447 ms per 81-frame clip in bf16 (3218 ms → 542 ms in fp32).
The paper reports 6.16× on an RTX 5090D, close to the fp32 measurement here; in bf16 the
*ratio* shrinks because tensor cores speed up the original dense convs more than they speed
up the already-cheap depthwise/2D replacements, even though Flash-VAED's absolute throughput
still improves. Per-stage latency shares of the original decoder — `mid` 2%, `up0` 2%,
`up1` 12%, `up2` 30%, `up3` 54% — confirm the paper's premise that cost concentrates in the
shallow high-resolution stages, which is where the 2D substitution plus pruning is applied.

Quality numbers require training: the tables in the paper come after ~300 GPU-hours of
three-phase distillation on 10K latent/video pairs. This repo ships the training pipeline,
not trained weights. A pruned-but-untrained decoder starts at ~16 dB PSNR against the
teacher; recovering the paper's 37.6 dB is what phases 1–3 are for.

## Install

```bash
pip install -e .              # torch + diffusers + safetensors
pip install -e '.[perceptual]'  # optional: LPIPS (the alpha_2 term); needs torchvision
pip install -e '.[video]'       # optional: read mp4 in prepare_pairs.py
```

The scripts also run straight from the repo root without installing.

## Pipeline

```bash
# 1. training pairs: half reconstruction (video -> encoder -> latent), half generation
#    (denoised latents -> original decoder -> video), as in §4.1
python scripts/prepare_pairs.py --mode reconstruct --videos data/videos --out data/pairs
python scripts/prepare_pairs.py --mode generate   --latents data/gen_latents --out data/pairs

# 2. redundancy analysis + greedy channel selection (writes a PruneSolution)
python scripts/calibrate.py --data data/pairs --out runs/wan21/prune_selection.pt

# 3. three-phase dynamic distillation (calibration steps are run at the phase boundaries)
#    runs in bf16 by default; `--dtype fp32` or `--amp bf16` (fp32 master weights) also work
python scripts/train.py --data data/pairs --out runs/wan21 --steps 10000 5000 15000

# 4. evaluate and benchmark
python scripts/evaluate.py --flash-ckpt runs/wan21/phase3_final.pt --data data/pairs
python scripts/benchmark.py --flash-ckpt runs/wan21/phase3_final.pt --stages
```

Add `--synthetic` to `train.py` / `calibrate.py` to exercise everything on random latents
without a dataset.

Training uses streaming-chunk activation checkpointing by default. This is
required for full-resolution clips: without it even a 17-frame 480×832 sample
can exceed 80 GB during backward. Pass `--no-checkpoint-chunks` only for small
clips when lower step latency matters more than memory. Synthetic scale tests
can set `--latent-frames`, `--latent-height`, and `--latent-width` explicitly.

### As a library

```python
from diffusers import AutoencoderKLWan
from flash_vaed import build_flash_vaed, calibrate, prune_flash_vaed, wan21_config

vae = AutoencoderKLWan.from_pretrained("Wan-AI/Wan2.1-T2V-1.3B-Diffusers", subfolder="vae")
student = build_flash_vaed(vae, wan21_config())          # operators replaced, full width
solution, _ = calibrate(student.vae, student.decoder, student.chain, latent_batches)
student = prune_flash_vaed(student, solution)            # channels sliced, shortcuts injected
video = student.decode(latents)                          # streaming decode, [-1, 1]
```

`student.vae` is a full `AutoencoderKLWan`, so `student.vae.decode(z)` works inside any
diffusers pipeline (`pipe.vae = student.vae`).

For a standalone native diffusers component:

```python
from flash_vaed import (
    FlashAutoencoderKLWan,
    load_flash_vaed,
    save_pretrained_flash_vaed,
)

flash = load_flash_vaed(vae, "runs/wan21/phase3_final.pt")
save_pretrained_flash_vaed(flash, "runs/wan21/diffusers_vae")

vae = FlashAutoencoderKLWan.from_pretrained(
    "runs/wan21/diffusers_vae", torch_dtype=torch.bfloat16
)
video = vae.decode(latents).sample
pipe.vae = vae
```

The saved directory uses the standard diffusers `config.json` plus
`diffusion_pytorch_model.safetensors` layout. It does not need the original
Wan VAE checkpoint at load time.

## What the configuration does

`wan21_config()` is the paper's Wan 2.1 setting (§4.1): depthwise separable 3D convs in
`mid`/`up0`/`up1`, 2D convs in `up2`/`up3`, and 1/8 channel pruning in `up2`/`up3`.
`ltx_config()` records the paper's LTX-Video setting (1/4 pruning) for reference.

Decoder layout after `from_pretrained` (`base_dim=96`, `temperal_upsample=[True, True, False]`):

```
conv_in  16 -> 384
mid      384          2 ResBlocks + 1 Attention
up0      384 -> 384   3 ResBlocks, upsample3d -> 192   (temporal x2)
up1      192 -> 384   3 ResBlocks, upsample3d -> 192   (temporal x2)
up2      192 -> 192   3 ResBlocks, upsample2d ->  96   (spatial only)
up3       96 ->  96   3 ResBlocks
conv_out  96 -> 3
```

Temporal upsampling finishes in `up1`, which is exactly the paper's justification for
spatial-only operators in `up2`/`up3`.

## Implementation notes

Choices the paper leaves open, and details specific to the diffusers implementation:

- **Streaming path is mandatory.** `WanResample` only applies `time_conv` when a feature
  cache is present, so calling `decoder(x)` without one silently skips temporal upsampling.
  Training, calibration and evaluation all go through `decode_chunked`, which mirrors
  `AutoencoderKLWan._decode` but stays differentiable and does not clamp.
- **Chunk checkpointing is mandatory for full-resolution training.** The streaming cache
  is threaded through checkpointed chunks as explicit tensor outputs, so backward
  recomputation sees the exact same causal state. Phase-2 calibration features are sampled
  inside each chunk rather than retaining tens of GiB of full-resolution feature maps.
- **Cache bookkeeping.** Replacement operators are not `WanCausalConv3d` subclasses, so the
  count diffusers caches at construction time would under-size the cache list.
  `count_cache_slots` derives the number of `feat_idx` slots from the topology and
  `patch_cache_counts` writes it back, keeping `vae.decode()` usable. Each replacement
  consumes exactly one slot (the 2D operator accepts and ignores its cache entry, which is
  correct: it has no temporal receptive field).
- **`time_conv` is never replaced** by default (`replace_time_conv`): it is the only op that
  creates frames, and a 2D substitution there would drop temporal upsampling outright.
- **Operator initialisation** (paper does not specify): the depthwise separable conv is
  initialised with the Frobenius-optimal separable factorisation — a per-input-channel rank-1
  SVD of the original kernel — and the 2D conv with the temporal sum of the original kernel,
  which is exact for temporally constant input. Both are verified in the tests; SVD init beats
  the mean-kernel and random alternatives.
- **Greedy selection** is implemented by residual deflation: each step picks the channel whose
  residual direction explains the most remaining variance across all channels, then deflates.
  That is exact greedy forward selection under Eq. 2 at one `C×C` Gram matrix per step instead
  of one least-squares solve per candidate.
- **Per-tensor selection.** Channels are selected independently for every channel-carrying
  tensor in the pruned stages, including the intermediate tensor between `conv1` and `conv2`
  of each residual block, so each `W` is fitted on the features it actually maps.
- **RMS-norm rescaling.** `WanRMS_norm` multiplies by `dim ** 0.5` after channel-wise
  `F.normalize`; the scale is recomputed for the retained width so activation magnitudes are
  preserved after slicing.
- **Least squares** uses ridge-regularised normal equations (with intercept) rather than
  `torch.linalg.lstsq`: differentiable for the phase-2 `L_ce` term and stable when retained
  channels are nearly collinear.
- **Pruned stages must form a contiguous suffix** of the decoder, and `mid` cannot be pruned
  (its attention block would need slicing too). Both raise `NotImplementedError`. The paper's
  Wan and LTX settings satisfy this.
- **bf16 weights by default, not autocast.** `TrainConfig.dtype="bf16"` casts the teacher,
  student and batches; every term that actually needs fp32 upcasts on its own (`linalg.py`
  solves in fp32, `ssim`/`distill_loss` call `.float()`, `WanRMS_norm` normalises in fp32 for
  bf16 input, LPIPS stays an fp32 frozen scorer). `decode_latents` casts incoming latents to
  the model dtype, so fp32 dataset tensors work unchanged. `amp_dtype` is still available as
  an alternative — it keeps fp32 AdamW master weights, which is the one real advantage of
  autocast over bf16 weights if late-training updates start rounding away at `lr=1e-4`;
  setting both is rejected.
- **LPIPS is optional.** Without the `lpips` package the `alpha_2` term is dropped with a
  warning; every other term (α₁=10, α₂=2, α₃=1, α₄=5, α₅=1) matches the paper.
- **LTX-Video** ships as a config preset only — the prune-chain topology in
  `wan_topology.py` is written against `WanDecoder3d`. Porting means adding an equivalent
  topology module for the LTX decoder; nothing else in the pipeline is Wan-specific.
- **The 22% redundancy figure** (Fig. 4) needs real video latents. `svd_report` reproduces the
  analysis; with random latents the same decoder looks much less redundant (≈50–75% of
  components for 99% variance), so calibrate on real pairs before trusting a ratio choice.

## Tests

```bash
pip install -e '.[dev]'
python -m pytest tests -q     # runs on CPU, no weight download
```

They run the whole pipeline on a tiny randomly-initialised Wan VAE and check the parts that
are easy to get silently wrong: operator equivalences and the Eq. 10 parameter ratio, greedy
selection on rank-deficient data, `L_ce = 1 - R²`, the prune chain covering the suffix,
consistency of every sliced stage, the injected shortcut matching the fitted `W`, the phase-2
gradient mask zeroing exactly the discarded rows, `sigma` initialisation from `W`, checkpoint
round-trips, bf16/fp32 dtype plumbing, and a full three-phase run.

## Layout

```
flash_vaed/
  ops.py           CausalConv3d, depthwise separable and spatial-2D replacements
  surgery.py       operator replacement, channel slicing, shortcut injection
  wan_topology.py  stage naming, cache-slot count, prune chain construction
  linalg.py        least squares, R^2, L_ce, greedy channel selection
  calibrate.py     feature collection + solving for indices and W
  prune.py         PruneSolution, apply_pruning, phase-2 gradient mask
  losses.py        L1/SSIM/LPIPS/distill/L_ce, projection sigma
  distill.py       three-phase trainer and pipeline orchestration
  runtime.py       streaming decode and feature taps
  data.py          latent/video pair datasets
  metrics.py       PSNR / SSIM / LPIPS evaluation
  bench.py         FPS, per-stage latency, parameter counts
  build.py         build / prune / save / load a Flash-VAED decoder
scripts/           prepare_pairs, calibrate, train, evaluate, benchmark
tests/             pytest suite
```

## License

Released under the [MIT License](LICENSE). The paper, model weights, datasets, and
third-party dependencies remain subject to their respective licenses.
