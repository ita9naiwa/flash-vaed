# OpenVidHD 480p Flash-VAED experiment

Date: 2026-07-29

Status: completed

Model: `Wan-AI/Wan2.1-T2V-1.3B-Diffusers` VAE

Pruning setting: one quarter of channels retained in `up2` and `up3`

## Objective

Measure whether a trained Flash-VAED decoder can provide a useful
speed/quality tradeoff at Wan's 480p operating resolution. The earlier
`256×448` experiment showed that operator replacement was visually strong but
one-eighth channel retention was too aggressive. This run increases both
source quality and training scale and evaluates a less aggressive one-quarter
retention setting.

## Dataset

FineVideo was evaluated first but rejected for this experiment because most of
its early samples are 360p or lower. Upscaling those clips would not add the
high-frequency supervision needed for a 480p decoder.

The final dataset uses OpenVidHD:

- 10,000 unique video clips
- 9,800 training pairs
- 200 held-out validation pairs
- 17 frames per clip at 8 FPS
- video tensor: `(3, 17, 480, 832)`, float16, range `[-1, 1]`
- Wan latent: `(16, 5, 60, 104)`, float16
- clips smaller than the requested center crop were rejected rather than
  upscaled
- low-motion and low-contrast clips were rejected
- 1,069 candidate clips were rejected during construction

Every pair stores its OpenVidHD archive/member provenance. OpenVid-1M is
released under CC-BY-4.0, while users must also follow the licenses of its
constituent source datasets.

Dataset path in the measurement environment:

```text
data/openvidhd_480p_10k/
```

## Training

Training used four H100 80GB GPUs with manual distributed gradient averaging
and a distributed data sampler.

| setting | value |
| --- | --- |
| GPUs | 4 |
| per-GPU batch | 1 |
| global batch | 4 |
| weights/compute | bf16 |
| optimizer | AdamW |
| learning rate | `1e-4` |
| weight decay | `1e-4` |
| gradient clipping | `1.0` |
| checkpoint interval | 500 steps |
| preview interval | 500 steps |

Schedule:

1. Phase 1: 10,000 steps, operator-replaced full-width decoder.
2. Phase 2: 5,000 steps, retained-channel selection and expressivity
   enhancement.
3. Phase 3: 15,000 steps, physical one-quarter channel retention and recovery.

Loss weights follow the paper-facing configuration:

```text
10 × L1 + 5 × SSIM + 2 × LPIPS + 1 × feature distillation
```

Phase 2 additionally uses the channel expressivity loss and gradient mask.

Final training losses:

| phase | total | L1 | SSIM | distill | LPIPS |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 1.0000 | 0.0144 | 0.0291 | 0.6061 | 0.0522 |
| 2 | 0.9803 | 0.0116 | 0.0288 | 0.5612 | 0.0655 |
| 3 | 2.4637 | 0.0227 | 0.0575 | 1.7392 | 0.1052 |

Phase 2's final expressivity term was `0.0285`. The fitted reconstruction R²
after enhancement was approximately 0.91–0.99 for most pruned-stage tensors.

## Validation quality

Metrics were averaged over all 200 held-out clips. “Source” is the original
video paired with its encoder latent. “Wan” is the output of the original Wan
decoder for the same latent.

### Against the source video

| decoder | PSNR ↑ | SSIM ↑ | LPIPS ↓ |
| --- | ---: | ---: | ---: |
| original Wan | 39.0128 | 0.9716 | 0.0329 |
| phase 2, full width | 36.6895 | 0.9612 | 0.0554 |
| phase 3, 1/4 retained | 34.0752 | 0.9464 | 0.1041 |

### Fidelity to the original Wan decoder

| decoder | PSNR ↑ | SSIM ↑ | LPIPS ↓ |
| --- | ---: | ---: | ---: |
| phase 2, full width | 37.7929 | 0.9704 | 0.0406 |
| phase 3, 1/4 retained | 34.4037 | 0.9523 | 0.0942 |

The phase-3 model is not pixel-equivalent to Wan. Visual inspection of the
fixed validation preview shows strong preservation of composition, colour and
object geometry, with visible smoothing concentrated in hair and small
textures.

## Decoder benchmark

Benchmark environment:

- one H100 80GB
- bf16
- batch size 1
- latent `(1, 16, 21, 60, 104)`
- output: 81 frames at 480×832
- two warm-up iterations and five measured iterations
- streaming Wan decode path

| decoder | latency | FPS | peak VRAM | parameters | speedup |
| --- | ---: | ---: | ---: | ---: | ---: |
| original Wan | 2.0612 s | 39.30 | 6.733 GB | 73.30 M | 1.00× |
| phase 2, full width | 1.2051 s | 67.21 | 6.397 GB | 9.05 M | 1.71× |
| phase 3, 1/4 retained | 0.5299 s | 152.87 | 2.913 GB | 6.07 M | 3.89× |

The 3.89× figure is decoder-only. End-to-end Wan generation speedup will be
smaller because diffusion-transformer denoising usually dominates total
latency.

## Reproduction commands

Dataset construction:

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/build_openvid_pairs.py \
  --out data/openvidhd_480p_10k \
  --archive-dir data/openvidhd_archives \
  --count 10000 --val-count 200 \
  --frames 17 --fps 8 --height 480 --width 832 \
  --dtype bf16
```

Training:

```bash
CUDA_VISIBLE_DEVICES=0,1,4,5 torchrun --standalone --nproc_per_node=4 \
  scripts/train.py \
  --data data/openvidhd_480p_10k/train \
  --preview-pair data/openvidhd_480p_10k/val/<fixed-pair>.pt \
  --out runs/openvidhd_480p_10k_ddp4_keep1of4_preview500 \
  --prune-ratio 0.25 \
  --steps 10000 5000 15000 \
  --batch-size 1 --latent-frames 5 --dtype bf16 \
  --log-every 20 --ckpt-every 500 \
  --calib-batches 8 --calib-samples 4096
```

Validation and benchmark:

```bash
python scripts/evaluate.py \
  --flash-ckpt runs/openvidhd_480p_10k_ddp4_keep1of4_preview500/phase3_final.pt \
  --data data/openvidhd_480p_10k/val --latent-frames 5

python scripts/benchmark.py \
  --flash-ckpt runs/openvidhd_480p_10k_ddp4_keep1of4_preview500/phase3_final.pt \
  --resolution 480 832 --frames 81 --dtype bfloat16
```

## Artifacts

Local run directory:

```text
runs/openvidhd_480p_10k_ddp4_keep1of4_preview500/
```

Important artifacts:

- `phase2_final.pt`: operator-replaced, full-width quality-oriented model
- `phase3_final.pt`: one-quarter-retained fast model
- `prune_solution.pt`: retained indices and fitted reconstruction maps
- `eval_phase{2,3}_ground_truth.json`
- `eval_phase{2,3}_wan_reference.json`
- `benchmark_phase{2,3}_480x832x81.json`
- `previews/phase3_step_015000_target_original_flash.mp4`

## Interpretation and remaining work

The one-quarter-retained model is the best production candidate from the
completed experiments:

- 3.89× faster decoder
- 56.7% lower peak decoder memory
- approximately 12× fewer decoder parameters
- visually strong structure and colour retention
- measurable smoothing of fine detail

This report does not yet establish end-to-end production readiness:

1. The dataset contains encoder/reconstruction latents. Actual Wan denoised
   latents may have a different distribution.
2. Only one fixed sample was previewed throughout training, although aggregate
   metrics cover all 200 validation clips.
3. Temporal metrics beyond frame-wise SSIM/LPIPS should be added.
4. End-to-end WanPipeline generation latency and prompt-diverse visual
   evaluation remain required.
5. The completed matched one-eighth-retention run reaches 5.11× decoder
   speedup, but drops to 29.05 dB PSNR and 0.1733 LPIPS against the source.
   One-quarter retention is therefore the stronger production tradeoff.
