#!/usr/bin/env python3
"""Generate Wan denoised latents ready for ``prepare_pairs.py --mode generate``.

Diffusers returns *normalised* scheduler latents for ``output_type="latent"``.
This script reverses Wan's latent normalisation before saving, so the resulting
files can be passed directly to ``AutoencoderKLWan.decode``.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import argparse

import torch
from diffusers import WanPipeline

DEFAULT_PROMPTS = [
    "A cinematic close-up of a woman turning her head, detailed skin and hair moving in a soft breeze",
    "A golden retriever running through shallow ocean water, splashes and handheld camera motion",
    "A red sports car driving quickly through a rainy neon-lit city at night, tracking shot",
    "Dense green leaves moving in strong wind with sunlight flickering through them",
    "A dancer performing a fast contemporary routine in a bright studio, full body shot",
    "Ocean waves crashing against dark rocks, sea spray and foam in slow motion",
    "A steaming cup of coffee beside a window while rain runs down the glass",
    "An astronaut walking across a dusty alien landscape, cinematic dolly shot",
    "Colorful 2D animation of a small dragon flying through clouds, clean outlines",
    "A detailed 3D-rendered robot assembling a mechanical device with moving hands",
    "A busy outdoor market with people walking in different directions, documentary camera",
    "A macro shot of fire and glowing embers moving against a dark background",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="Wan-AI/Wan2.1-T2V-1.3B-Diffusers")
    parser.add_argument("--prompts", default=None, help="text file with one prompt per line")
    parser.add_argument("--out", required=True)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--width", type=int, default=832)
    parser.add_argument("--frames", type=int, default=81)
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--guidance-scale", type=float, default=5.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--dtype", choices=["bfloat16", "float16"], default="bfloat16")
    parser.add_argument(
        "--cpu-offload",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="sequentially offload text encoder/DiT/VAE so one GPU is sufficient",
    )
    return parser.parse_args()


def _prompts(path: str | None) -> list[str]:
    if path is None:
        return DEFAULT_PROMPTS
    prompts = [
        line.strip()
        for line in Path(path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not prompts:
        raise ValueError(f"no prompts found in {path}")
    return prompts


@torch.inference_mode()
def main() -> None:
    args = parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("Wan latent generation requires CUDA")
    dtype = getattr(torch, args.dtype)
    pipe = WanPipeline.from_pretrained(args.model, torch_dtype=dtype)
    if args.cpu_offload:
        pipe.enable_model_cpu_offload()
    else:
        pipe.to("cuda")

    prompts = _prompts(args.prompts)
    if args.limit is not None:
        prompts = prompts[: args.limit]
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    mean = torch.tensor(pipe.vae.config.latents_mean).view(1, pipe.vae.config.z_dim, 1, 1, 1)
    std = torch.tensor(pipe.vae.config.latents_std).view(1, pipe.vae.config.z_dim, 1, 1, 1)
    for index, prompt in enumerate(prompts):
        generator = torch.Generator(device="cuda").manual_seed(args.seed + index)
        normalised = pipe(
            prompt=prompt,
            height=args.height,
            width=args.width,
            num_frames=args.frames,
            num_inference_steps=args.steps,
            guidance_scale=args.guidance_scale,
            generator=generator,
            output_type="latent",
        ).frames
        latent = normalised.float().cpu() * std + mean
        path = out_dir / f"{index:05d}.pt"
        torch.save(latent[0], path)
        (out_dir / f"{index:05d}.txt").write_text(prompt + "\n", encoding="utf-8")
        print(f"[{index + 1}/{len(prompts)}] {path.name} {tuple(latent.shape[1:])}", flush=True)


if __name__ == "__main__":
    main()
