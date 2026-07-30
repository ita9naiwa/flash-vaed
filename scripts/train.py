#!/usr/bin/env python3
"""Three-phase dynamic distillation training for Flash-VAED (Sec. 3.3).

    python scripts/train.py --data data/pairs --out runs/wan21 \
        --steps 10000 5000 15000 --batch-size 1 --latent-frames 21

Phase boundaries also run the calibration steps the schedule needs: channel
selection before phase 2, and a refit of ``W`` (used for the injected shortcuts
and the phase-3 ``sigma``) before pruning.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # run without installing

import argparse
import os

import imageio.v3 as iio
import torch
import torch.distributed as dist
from diffusers import AutoencoderKLWan

import flash_vaed as fv
from flash_vaed.config import default_phases


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--vae", default="Wan-AI/Wan2.1-T2V-1.3B-Diffusers")
    parser.add_argument("--subfolder", default="vae")
    parser.add_argument("--preset", default="wan2.1", choices=sorted(fv.config.PRESETS))
    parser.add_argument("--prune-ratio", type=float, default=None)
    parser.add_argument("--data", default=None, help="directory of latent/video pair shards")
    parser.add_argument("--synthetic", action="store_true", help="train on random latents (smoke test)")
    parser.add_argument("--out", default="runs/wan21")
    parser.add_argument("--steps", type=int, nargs=3, default=[10_000, 5_000, 15_000], metavar=("P1", "P2", "P3"))
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--latent-frames", type=int, default=21, help="21 latent frames = 81 video frames")
    parser.add_argument("--latent-height", type=int, default=32, help="synthetic latent height (smoke/scale tests)")
    parser.add_argument("--latent-width", type=int, default=32, help="synthetic latent width (smoke/scale tests)")
    parser.add_argument("--synthetic-length", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--dtype", default="bf16", choices=["bf16", "fp32", "fp16"], help="weight/compute dtype")
    parser.add_argument(
        "--amp",
        default="none",
        choices=["none", "bf16", "fp16"],
        help="autocast fp32 weights instead of casting them (fp32 AdamW master weights)",
    )
    parser.add_argument("--target", default="dataset", choices=["dataset", "teacher"])
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--log-every", type=int, default=20)
    parser.add_argument("--ckpt-every", type=int, default=1000)
    parser.add_argument("--calib-batches", type=int, default=8)
    parser.add_argument("--calib-samples", type=int, default=4096)
    parser.add_argument("--preview-pair", default=None, help="fixed validation .pt pair for checkpoint previews")
    parser.add_argument(
        "--no-checkpoint-chunks",
        action="store_true",
        help="disable streaming activation checkpointing (faster, much more VRAM)",
    )
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def _uint8_video(video: torch.Tensor) -> torch.Tensor:
    return video.detach().float().clamp(-1, 1).add(1).mul(127.5).round().to(torch.uint8).permute(1, 2, 3, 0).cpu()


class PreviewWriter:
    """Write target | original Wan | Flash-VAED comparisons on rank zero."""

    def __init__(self, teacher: AutoencoderKLWan, pair_path: str, out_dir: Path, device: torch.device):
        blob = torch.load(pair_path, map_location="cpu", weights_only=True)
        self.latent = blob["latent"].unsqueeze(0)
        self.target = blob["video"].unsqueeze(0)
        self.teacher = teacher
        self.out_dir = out_dir / "previews"
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.device = device
        with torch.no_grad():
            self.original = fv.decode_latents(
                teacher,
                self.latent.to(device=device, dtype=next(teacher.parameters()).dtype),
                clamp=True,
                cache_slots=fv.count_cache_slots(teacher.decoder),
            ).cpu()

    @torch.no_grad()
    def __call__(self, phase: int, step: int, model: fv.FlashVAED) -> None:
        was_training = model.decoder.training
        model.decoder.eval()
        latent = self.latent.to(device=self.device, dtype=next(model.decoder.parameters()).dtype)
        prediction = model.decode(latent).cpu()
        model.decoder.train(was_training)
        frames = _uint8_video(
            torch.cat(
                (
                    self.target[:, :, : prediction.shape[2]],
                    self.original[:, :, : prediction.shape[2]],
                    prediction,
                ),
                dim=-1,
            )[0]
        ).numpy()
        stem = f"phase{phase}_step_{step:06d}_target_original_flash"
        iio.imwrite(self.out_dir / f"{stem}.mp4", frames, fps=8, codec="libx264")
        iio.imwrite(self.out_dir / f"{stem}_middle.png", frames[len(frames) // 2])
        print(f"[preview] phase={phase} step={step} wrote target|original|flash", flush=True)


def main() -> None:
    args = parse_args()
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if world_size > 1:
        dist.init_process_group("nccl")
        torch.cuda.set_device(local_rank)
        args.device = f"cuda:{local_rank}"
    config = fv.get_preset(args.preset)
    if args.prune_ratio is not None:
        for stage in config.stages:
            if stage.prune_ratio:
                stage.prune_ratio = args.prune_ratio

    vae = AutoencoderKLWan.from_pretrained(args.vae, subfolder=args.subfolder)
    vae.eval()

    if args.synthetic or not args.data:
        dataset = fv.SyntheticLatentDataset(
            length=args.synthetic_length,
            channels=vae.config.z_dim,
            latent_frames=args.latent_frames,
            height=args.latent_height,
            width=args.latent_width,
        )
        target = "teacher"
    else:
        dataset = fv.LatentVideoPairDataset(args.data, latent_frames=args.latent_frames)
        target = args.target
    loader = fv.build_dataloader(
        dataset,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        distributed=world_size > 1,
    )

    train_cfg = fv.TrainConfig(
        lr=args.lr,
        weight_decay=args.weight_decay,
        dtype="fp32" if args.amp != "none" else args.dtype,
        amp_dtype=None if args.amp == "none" else args.amp,
        grad_accum=args.grad_accum,
        log_every=args.log_every,
        ckpt_every=args.ckpt_every,
        target=target,
        device=args.device,
        seed=args.seed,
        out_dir=args.out,
        calib_batches=args.calib_batches,
        calib_samples=args.calib_samples,
        checkpoint_chunks=not args.no_checkpoint_chunks,
        losses=config.losses,
        rank=rank,
        world_size=world_size,
    )
    phases = default_phases(shallow_stages=config.pruned_stages or None, steps=tuple(args.steps))

    preview = None
    if rank == 0 and args.preview_pair:
        preview_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[args.dtype]
        vae.to(device=args.device, dtype=preview_dtype)
        preview = PreviewWriter(vae, args.preview_pair, Path(args.out), torch.device(args.device))
    student, report = fv.run_pipeline(
        vae,
        config,
        loader,
        train_cfg,
        phases=phases,
        checkpoint_callback=preview,
    )
    if rank == 0:
        print("\nparameters:", report["params"])
        print(f"checkpoints in {Path(args.out).resolve()}")
    if world_size > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
