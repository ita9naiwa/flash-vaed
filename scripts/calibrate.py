#!/usr/bin/env python3
"""Independence-aware channel selection for a Wan VAE decoder.

Runs the redundancy analysis (Fig. 4) and the greedy channel selection of
Sec. 3.1 on real latents, then writes a ``PruneSolution`` that ``train.py``
(phase 2/3) and ``build_flash_vaed`` can consume.

    python scripts/calibrate.py --vae Wan-AI/Wan2.1-T2V-1.3B-Diffusers \
        --data data/pairs --out runs/wan21/prune_selection.pt
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # run without installing

import argparse
import json

import torch
from diffusers import AutoencoderKLWan

import flash_vaed as fv


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--vae", default="Wan-AI/Wan2.1-T2V-1.3B-Diffusers", help="model id or local path")
    parser.add_argument("--subfolder", default="vae")
    parser.add_argument("--preset", default="wan2.1", choices=sorted(fv.config.PRESETS))
    parser.add_argument("--prune-ratio", type=float, default=None, help="override the preset ratio, e.g. 0.125")
    parser.add_argument("--data", default=None, help="directory of latent/video pair shards")
    parser.add_argument("--batches", type=int, default=8)
    parser.add_argument("--samples-per-batch", type=int, default=4096)
    parser.add_argument("--latent-frames", type=int, default=None)
    parser.add_argument("--flash-ckpt", default=None, help="calibrate this trained student instead of a fresh one")
    parser.add_argument("--out", default="runs/wan21/prune_selection.pt")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float32", "float16"])
    parser.add_argument("--synthetic", action="store_true", help="calibrate on random latents (debugging only)")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    dtype = getattr(torch, args.dtype)

    vae = AutoencoderKLWan.from_pretrained(args.vae, subfolder=args.subfolder, torch_dtype=dtype)
    vae.to(device).eval()

    config = fv.get_preset(args.preset)
    if args.prune_ratio is not None:
        for stage in config.stages:
            if stage.prune_ratio:
                stage.prune_ratio = args.prune_ratio

    if args.flash_ckpt:
        student = fv.load_flash_vaed(vae, args.flash_ckpt)
    else:
        student = fv.build_flash_vaed(vae, config)
    student.vae.to(device)

    if args.synthetic or not args.data:
        latent_frames = args.latent_frames or 6
        dataset = fv.SyntheticLatentDataset(
            length=args.batches, channels=vae.config.z_dim, latent_frames=latent_frames, height=60, width=104
        )
    else:
        dataset = fv.LatentVideoPairDataset(args.data, latent_frames=args.latent_frames)
    loader = fv.build_dataloader(dataset, batch_size=1, shuffle=False, num_workers=0, drop_last=False)
    latents = []
    for batch in loader:
        latents.append(batch["latent"].to(device=device, dtype=dtype))
        if len(latents) >= args.batches:
            break

    solution, features = fv.calibrate(
        student.vae, student.decoder, student.chain, latents, args.samples_per_batch, device=device
    )
    print(solution.summary())

    report = fv.svd_report(features)
    print("\ncomponents needed for 99% of the channel variance:")
    for name, fraction in report.items():
        print(f"  {name:<40} {fraction * 100:5.1f}%")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    solution.save(out)
    with out.with_suffix(".json").open("w") as handle:
        json.dump(
            {
                "r2": solution.r2,
                "widths": solution.widths,
                "kept": {k: len(v) for k, v in solution.indices.items()},
                "svd_99pct_fraction": report,
                "config": config.to_dict(),
            },
            handle,
            indent=2,
        )
    print(f"\nwrote {out} and {out.with_suffix('.json')}")


if __name__ == "__main__":
    main()
