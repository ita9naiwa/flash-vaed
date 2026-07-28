#!/usr/bin/env python3
"""Reconstruction evaluation: original vs Flash-VAED decoder (Table 1).

    python scripts/evaluate.py --flash-ckpt runs/wan21/phase3_final.pt --data data/pairs

With ``--reference`` the metrics are computed against the original decoder's
output instead of the ground-truth video, which is the "fidelity to the original
VAE" view the paper's quality-retention percentages use.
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
    parser.add_argument("--vae", default="Wan-AI/Wan2.1-T2V-1.3B-Diffusers")
    parser.add_argument("--subfolder", default="vae")
    parser.add_argument("--flash-ckpt", required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--latent-frames", type=int, default=21)
    parser.add_argument("--batches", type=int, default=None)
    parser.add_argument("--reference", action="store_true", help="score against the original decoder, not the video")
    parser.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float32", "float16"])
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out", default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    vae = AutoencoderKLWan.from_pretrained(
        args.vae, subfolder=args.subfolder, torch_dtype=getattr(torch, args.dtype)
    ).eval()
    flash = fv.load_flash_vaed(vae, args.flash_ckpt)
    vae.to(args.device)
    flash.vae.to(args.device)

    dataset = fv.LatentVideoPairDataset(args.data, latent_frames=args.latent_frames)
    loader = fv.build_dataloader(dataset, batch_size=1, shuffle=False, num_workers=2, drop_last=False)
    lpips = fv.losses.LPIPSLoss().to(args.device)
    reference = vae.decoder if args.reference else None
    original = fv.evaluate_decoder(vae, loader, device=args.device, lpips=lpips, max_batches=args.batches)
    student = fv.evaluate_decoder(
        vae,
        loader,
        decoder=flash.decoder,
        reference=reference,
        device=args.device,
        lpips=lpips,
        max_batches=args.batches,
    )
    results = {
        "original": original,
        "flash": student,
        "psnr_retention": student["psnr"] / original["psnr"],
        "ssim_retention": student["ssim"] / original["ssim"],
        "params": {
            "original_decoder": sum(p.numel() for p in vae.decoder.parameters()),
            "flash_decoder": flash.num_parameters(),
        },
    }
    print(json.dumps(results, indent=2))
    if args.out:
        with open(args.out, "w") as handle:
            json.dump(results, handle, indent=2)


if __name__ == "__main__":
    main()
