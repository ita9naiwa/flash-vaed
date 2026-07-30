#!/usr/bin/env python3
"""Render labeled Source/Wan/Flash-VAED comparison frames for documentation."""

from __future__ import annotations

import argparse
import gc
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
from diffusers import AutoencoderKLWan
from PIL import Image, ImageDraw, ImageFont

import flash_vaed as fv


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pair", action="append", required=True)
    parser.add_argument("--checkpoint", action="append", required=True, metavar="LABEL=PATH")
    parser.add_argument("--out", required=True)
    parser.add_argument("--vae", default="Wan-AI/Wan2.1-T2V-1.3B-Diffusers")
    parser.add_argument("--subfolder", default="vae")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", choices=("bfloat16", "float16", "float32"), default="bfloat16")
    return parser.parse_args()


def uint8_frame(video: torch.Tensor) -> Image.Image:
    frame = video[:, video.shape[1] // 2].float().clamp(-1, 1).add(1).mul(127.5)
    array = frame.round().byte().permute(1, 2, 0).cpu().numpy()
    return Image.fromarray(array, mode="RGB")


def labeled_grid(images: list[Image.Image], labels: list[str], footer: str) -> Image.Image:
    width, height = images[0].size
    header_height, footer_height = 42, 28
    grid = Image.new("RGB", (width * len(images), height + header_height + footer_height), "white")
    draw = ImageDraw.Draw(grid)
    font = ImageFont.load_default(size=22)
    small = ImageFont.load_default(size=16)
    for index, (image, label) in enumerate(zip(images, labels, strict=True)):
        left = index * width
        grid.paste(image, (left, header_height))
        box = draw.textbbox((0, 0), label, font=font)
        draw.text((left + (width - (box[2] - box[0])) // 2, 9), label, fill="black", font=font)
    draw.text((12, height + header_height + 5), footer, fill="#333333", font=small)
    return grid


@torch.inference_mode()
def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    dtype = getattr(torch, args.dtype)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    pairs = []
    for path in args.pair:
        blob = torch.load(path, map_location="cpu", weights_only=True)
        pairs.append((Path(path), blob["latent"], blob["video"]))

    vae = AutoencoderKLWan.from_pretrained(
        args.vae,
        subfolder=args.subfolder,
        torch_dtype=dtype,
    ).eval()
    outputs: dict[str, list[torch.Tensor]] = {"Source": [pair[2] for pair in pairs]}

    vae.to(device)
    outputs["Wan"] = [
        fv.decode_latents(
            vae,
            latent.unsqueeze(0).to(device=device, dtype=dtype),
            clamp=True,
            cache_slots=fv.count_cache_slots(vae.decoder),
        )[0].cpu()
        for _, latent, _ in pairs
    ]
    vae.to("cpu")
    torch.cuda.empty_cache()

    for specification in args.checkpoint:
        label, checkpoint = specification.split("=", 1)
        model = fv.load_flash_vaed(vae, checkpoint)
        model.vae.to(device=device, dtype=dtype).eval()
        outputs[label] = [
            model.decode(latent.unsqueeze(0).to(device=device, dtype=dtype))[0].cpu()
            for _, latent, _ in pairs
        ]
        model.vae.to("cpu")
        del model
        gc.collect()
        torch.cuda.empty_cache()

    labels = list(outputs)
    for index, (path, _, _) in enumerate(pairs, start=1):
        images = [uint8_frame(outputs[label][index - 1]) for label in labels]
        grid = labeled_grid(images, labels, f"Held-out OpenVidHD sample: {path.stem}")
        grid.save(out / f"decode_comparison_{index}.jpg", quality=90, optimize=True, progressive=True)
        print(out / f"decode_comparison_{index}.jpg")


if __name__ == "__main__":
    main()
