#!/usr/bin/env python3
"""Build the ``(latent, video)`` training pairs of Sec. 4.1.

Two sources, both written as ``.pt`` shards holding
``{"latent": (C,T,H,W), "video": (3,T',H',W')}`` with video in ``[-1, 1]``:

* ``--mode reconstruct``: real videos -> original encoder -> latent. Reads
  ``.mp4``/``.webm`` through ``imageio`` (optional dependency) or pre-extracted
  ``.npy``/``.pt`` tensors of shape ``(T, H, W, 3)`` / ``(3, T, H, W)``.
* ``--mode generate``: latents produced by a video generation pipeline. Because
  that needs the DiT and a prompt list, this mode expects a directory of saved
  denoised latents (``.pt``) and decodes them with the *original* decoder to
  create the paired video -- which is exactly the supervision Flash-VAED needs to
  stay aligned with the generation latent distribution.

    python scripts/prepare_pairs.py --mode reconstruct --videos data/videos --out data/pairs
    python scripts/prepare_pairs.py --mode generate --latents data/gen_latents --out data/pairs
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # run without installing

import argparse

import torch
from diffusers import AutoencoderKLWan

import flash_vaed as fv

VIDEO_SUFFIXES = {".mp4", ".webm", ".mov", ".avi", ".gif"}
TENSOR_SUFFIXES = {".npy", ".pt"}


def load_video(path: Path, frames: int, height: int, width: int) -> torch.Tensor:
    """Load a clip as ``(3, T, H, W)`` in ``[-1, 1]``."""
    if path.suffix in TENSOR_SUFFIXES:
        if path.suffix == ".npy":
            import numpy as np

            array = torch.from_numpy(np.load(path))
        else:
            array = torch.load(path, map_location="cpu", weights_only=True)
        if array.dim() != 4:
            raise ValueError(f"{path}: expected a 4D video tensor, got {tuple(array.shape)}")
        if array.shape[-1] == 3:  # (T, H, W, 3)
            array = array.permute(3, 0, 1, 2)
        video = array.float()
        if video.max() > 1.5:  # uint8-style range
            video = video / 127.5 - 1.0
    elif path.suffix in VIDEO_SUFFIXES:
        try:
            import imageio.v3 as iio
        except ImportError as exc:  # pragma: no cover
            raise ImportError(f"reading {path.suffix} needs `pip install imageio[ffmpeg]`") from exc
        clip = torch.from_numpy(iio.imread(path, plugin="pyav"))  # (T, H, W, 3)
        video = clip.permute(3, 0, 1, 2).float() / 127.5 - 1.0
    else:
        raise ValueError(f"unsupported input {path}")

    video = video[:, :frames]
    if video.shape[2] != height or video.shape[3] != width:
        video = torch.nn.functional.interpolate(
            video.permute(1, 0, 2, 3), size=(height, width), mode="bilinear", align_corners=False
        ).permute(1, 0, 2, 3)
    return video


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mode", choices=["reconstruct", "generate"], default="reconstruct")
    parser.add_argument("--vae", default="Wan-AI/Wan2.1-T2V-1.3B-Diffusers")
    parser.add_argument("--subfolder", default="vae")
    parser.add_argument("--videos", default=None, help="directory of videos (reconstruct mode)")
    parser.add_argument("--latents", default=None, help="directory of saved latents (generate mode)")
    parser.add_argument("--out", required=True)
    parser.add_argument("--frames", type=int, default=81)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--width", type=int, default=832)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


@torch.no_grad()
def main() -> None:
    args = parse_args()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    vae = AutoencoderKLWan.from_pretrained(args.vae, subfolder=args.subfolder).to(args.device).eval()

    if args.mode == "reconstruct":
        if not args.videos:
            raise SystemExit("--videos is required in reconstruct mode")
        paths = sorted(p for p in Path(args.videos).iterdir() if p.suffix in VIDEO_SUFFIXES | TENSOR_SUFFIXES)
    else:
        if not args.latents:
            raise SystemExit("--latents is required in generate mode")
        paths = sorted(Path(args.latents).glob("*.pt"))
    if args.limit:
        paths = paths[: args.limit]
    if not paths:
        raise SystemExit("no inputs found")

    slots = fv.count_cache_slots(vae.decoder)
    for index, path in enumerate(paths):
        if args.mode == "reconstruct":
            video = load_video(path, args.frames, args.height, args.width).unsqueeze(0).to(args.device)
            latent = vae.encode(video).latent_dist.mode()
        else:
            latent = torch.load(path, map_location=args.device, weights_only=True)
            if latent.dim() == 4:
                latent = latent.unsqueeze(0)
            video = fv.decode_latents(vae, latent, clamp=True, cache_slots=slots)

        torch.save(
            {"latent": latent[0].cpu(), "video": video[0].clamp(-1, 1).cpu(), "source": str(path)},
            out_dir / f"{path.stem}.pt",
        )
        print(f"[{index + 1}/{len(paths)}] {path.name}: latent {tuple(latent.shape[1:])} video {tuple(video.shape[1:])}")

    print(f"wrote {len(paths)} pairs to {out_dir}")


if __name__ == "__main__":
    main()
