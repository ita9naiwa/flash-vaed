#!/usr/bin/env python3
"""Decoding speed: original vs Flash-VAED, plus the per-stage breakdown.

    python scripts/benchmark.py --resolution 480 832 --frames 81

Reports FPS (decoded pixel frames / second), the speedup over the original
decoder, parameter counts, and the stage-wise latency shares that motivate
calling CausalConv3d the dominant operator (Fig. 6).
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
    parser.add_argument("--preset", default="wan2.1", choices=sorted(fv.config.PRESETS))
    parser.add_argument("--prune-ratio", type=float, default=None)
    parser.add_argument("--flash-ckpt", default=None, help="benchmark a trained checkpoint instead of a fresh build")
    parser.add_argument("--prune-solution", default=None, help="build the pruned architecture from this solution")
    parser.add_argument("--resolution", type=int, nargs=2, default=[480, 832], metavar=("H", "W"))
    parser.add_argument("--frames", type=int, default=81)
    parser.add_argument("--iterations", type=int, default=5)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float32", "float16"])
    parser.add_argument("--stages", action="store_true", help="also report the per-stage latency breakdown")
    parser.add_argument(
        "--no-fused-rmsnorm-silu",
        action="store_true",
        help="disable the Triton RMSNorm-SiLU fusion for an A/B comparison",
    )
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out", default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    dtype = getattr(torch, args.dtype)
    vae = AutoencoderKLWan.from_pretrained(args.vae, subfolder=args.subfolder, torch_dtype=dtype).eval()

    config = fv.get_preset(args.preset)
    config.fuse_rmsnorm_silu = not args.no_fused_rmsnorm_silu
    if args.prune_ratio is not None:
        for stage in config.stages:
            if stage.prune_ratio:
                stage.prune_ratio = args.prune_ratio

    if args.flash_ckpt:
        flash = fv.load_flash_vaed(vae, args.flash_ckpt)
    else:
        solution = fv.PruneSolution.load(args.prune_solution) if args.prune_solution else None
        if solution is None:
            # Architecture-only benchmark: retained indices do not affect speed,
            # so a deterministic "first k channels" selection is enough.
            student = fv.build_flash_vaed(vae, config)
            solution = fv.PruneSolution(
                indices={p.name: torch.arange(p.num_keep) for p in student.chain.points},
                widths={p.name: p.width for p in student.chain.points},
                shortcuts={
                    job.out_point: (
                        torch.zeros(
                            student.chain.by_name(job.out_point).num_keep,
                            student.chain.by_name(job.in_point).num_keep,
                        ),
                        torch.zeros(student.chain.by_name(job.out_point).num_keep),
                    )
                    for job in student.chain.shortcuts
                },
            )
            flash = fv.prune_flash_vaed(student, solution)
        else:
            flash = fv.build_flash_vaed(vae, config, solution=solution)

    height, width = args.resolution
    latent_shape = (
        1,
        vae.config.z_dim,
        1 + (args.frames - 1) // 4,
        height // 8,
        width // 8,
    )
    print(f"latent shape {latent_shape} -> {args.frames} frames at {height}x{width}\n")

    original = fv.benchmark_decoder(
        vae, vae.decoder, latent_shape, args.warmup, args.iterations, args.device, dtype
    )
    flash_result = fv.benchmark_decoder(
        flash.vae, flash.decoder, latent_shape, args.warmup, args.iterations, args.device, dtype
    )
    print(f"original   : {original}")
    print(f"flash-vaed : {flash_result}")
    print(f"speedup    : {flash_result.fps / original.fps:.2f}x")
    print(f"params     : {original.parameters / 1e6:.2f}M -> {flash_result.parameters / 1e6:.2f}M")

    results = {
        "latent_shape": list(latent_shape),
        "original": vars(original),
        "flash": vars(flash_result),
        "speedup": flash_result.fps / original.fps,
        "param_ratio": flash_result.parameters / original.parameters,
        "fused_rmsnorm_silu": config.fuse_rmsnorm_silu,
    }

    if args.stages:
        print("\nper-stage latency (s) and share:")
        for label, decoder in (("original", vae.decoder), ("flash", flash.decoder)):
            model = vae if label == "original" else flash.vae
            breakdown = fv.stage_latency(model, decoder, latent_shape, max(1, args.iterations // 2), args.device)
            results[f"stages_{label}"] = breakdown
            shares = {k: v for k, v in breakdown.items() if k.endswith("_share")}
            print(f"  {label}: " + " ".join(f"{k[:-6]}={v * 100:.0f}%" for k, v in shares.items()))

    if args.out:
        with open(args.out, "w") as handle:
            json.dump(results, handle, indent=2)


if __name__ == "__main__":
    main()
