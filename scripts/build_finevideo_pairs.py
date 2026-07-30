#!/usr/bin/env python3
"""Stream FineVideo and build Wan reconstruction pairs.

The output matches ``LatentVideoPairDataset`` and keeps CC-BY provenance in
both every pair and an append-only manifest.  The job is resumable: existing
source/clip keys in the manifest are skipped.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import av
import torch
import torch.nn.functional as F
from datasets import load_dataset
from diffusers import AutoencoderKLWan


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="HuggingFaceFV/finevideo")
    parser.add_argument("--out", required=True)
    parser.add_argument("--count", type=int, default=10_000)
    parser.add_argument("--val-count", type=int, default=200)
    parser.add_argument("--clips-per-video", type=int, default=4)
    parser.add_argument("--frames", type=int, default=17)
    parser.add_argument("--fps", type=float, default=8.0)
    parser.add_argument("--height", type=int, default=256)
    parser.add_argument("--width", type=int, default=448)
    parser.add_argument("--seed", type=int, default=20260728)
    parser.add_argument("--vae", default="Wan-AI/Wan2.1-T2V-1.3B-Diffusers")
    parser.add_argument("--subfolder", default="vae")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", choices=("bf16", "fp16", "fp32"), default="bf16")
    parser.add_argument("--min-motion", type=float, default=0.008)
    parser.add_argument("--min-std", type=float, default=0.06)
    parser.add_argument(
        "--no-upscale",
        action="store_true",
        help="reject clips whose center crop is smaller than the requested output",
    )
    parser.add_argument(
        "--exclude-manifest",
        default=None,
        help="skip source videos listed in another build's manifest",
    )
    return parser.parse_args()


def timestamp_seconds(value: str) -> float:
    hours, minutes, seconds = value.split(":")
    return int(hours) * 3600 + int(minutes) * 60 + float(seconds)


def candidate_starts(metadata: dict, clip_seconds: float, limit: int, rng: random.Random) -> list[float]:
    duration = float(metadata.get("duration_seconds") or 0)
    candidates: list[tuple[float, float]] = []
    content = metadata.get("content_metadata") or {}
    for scene in content.get("scenes") or []:
        timestamps = scene.get("timestamps") or {}
        try:
            start = timestamp_seconds(timestamps["start_timestamp"])
            end = timestamp_seconds(timestamps["end_timestamp"])
        except (KeyError, TypeError, ValueError):
            continue
        room = end - start - clip_seconds
        if room >= 0:
            position = start + (rng.random() * room if room else 0)
            candidates.append((float(scene.get("dynamismScore") or 0), position))
    if not candidates and duration >= clip_seconds:
        candidates = [(0, rng.random() * (duration - clip_seconds)) for _ in range(limit)]
    rng.shuffle(candidates)
    candidates.sort(key=lambda item: item[0], reverse=True)
    return [position for _, position in candidates[:limit]]


def decode_clip(payload: bytes, start: float, frames: int, fps: float) -> torch.Tensor:
    """Decode nearest frames at a fixed cadence into uint8 ``(T,H,W,3)``."""
    container = av.open(io.BytesIO(payload))
    stream = container.streams.video[0]
    stream.thread_type = "AUTO"
    seek_ts = int(max(0, start - 0.5) / float(stream.time_base))
    container.seek(seek_ts, stream=stream, backward=True)
    targets = [start + index / fps for index in range(frames)]
    selected = []
    target_index = 0
    for frame in container.decode(stream):
        when = float(frame.time or 0)
        while target_index < frames and when >= targets[target_index]:
            selected.append(torch.from_numpy(frame.to_ndarray(format="rgb24")))
            target_index += 1
        if target_index == frames:
            break
    container.close()
    if len(selected) != frames:
        raise ValueError(f"short decode: got {len(selected)}/{frames} frames")
    return torch.stack(selected)


def crop_resize(frames: torch.Tensor, height: int, width: int, no_upscale: bool = False) -> torch.Tensor:
    """Center-crop without distortion and return ``(3,T,H,W)`` in [-1,1]."""
    video = frames.permute(0, 3, 1, 2).float()
    source_h, source_w = video.shape[-2:]
    target_ratio = width / height
    if source_w / source_h > target_ratio:
        cropped_w = round(source_h * target_ratio)
        left = (source_w - cropped_w) // 2
        video = video[:, :, :, left : left + cropped_w]
    else:
        cropped_h = round(source_w / target_ratio)
        top = (source_h - cropped_h) // 2
        video = video[:, :, top : top + cropped_h, :]
    if no_upscale and (video.shape[-2] < height or video.shape[-1] < width):
        raise ValueError(
            f"source crop {video.shape[-2]}x{video.shape[-1]} is smaller than target {height}x{width}"
        )
    video = F.interpolate(video, size=(height, width), mode="bilinear", align_corners=False)
    return (video / 127.5 - 1).permute(1, 0, 2, 3).contiguous()


def quality(video: torch.Tensor) -> tuple[float, float]:
    sample = video[:, :, ::8, ::8].float()
    std = float(sample.std())
    motion = float((sample[:, 1:] - sample[:, :-1]).abs().mean())
    return std, motion


def existing_keys(manifest: Path) -> tuple[set[str], int]:
    keys: set[str] = set()
    if manifest.exists():
        for line in manifest.read_text(encoding="utf-8").splitlines():
            if line:
                row = json.loads(line)
                keys.add(row["key"])
    return keys, len(keys)


def excluded_sources(path: str | None) -> set[str]:
    if path is None:
        return set()
    sources = set()
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line:
            source = json.loads(line).get("original_video_filename")
            if source:
                sources.add(source)
    return sources


def provenance(metadata: dict, start: float, args: argparse.Namespace) -> dict:
    return {
        "dataset": args.dataset,
        "license": "CC-BY (see original video attribution)",
        "original_video_filename": metadata.get("original_video_filename"),
        "youtube_channel": metadata.get("youtube_channel"),
        "youtube_title": metadata.get("youtube_title"),
        "youtube_upload_date": metadata.get("youtube_upload_date"),
        "clip_start_seconds": start,
        "clip_frames": args.frames,
        "clip_fps": args.fps,
        "category": metadata.get("content_parent_category"),
    }


@torch.inference_mode()
def main() -> None:
    args = parse_args()
    if args.val_count >= args.count:
        raise ValueError("--val-count must be smaller than --count")
    if "HF_TOKEN" not in os.environ and not Path.home().joinpath(".cache/huggingface/token").exists():
        raise SystemExit("FineVideo is gated; authenticate with `hf auth login` first")

    out = Path(args.out)
    train_dir, val_dir = out / "train", out / "val"
    train_dir.mkdir(parents=True, exist_ok=True)
    val_dir.mkdir(parents=True, exist_ok=True)
    manifest = out / "manifest.jsonl"
    keys, written = existing_keys(manifest)
    excluded = excluded_sources(args.exclude_manifest)
    if written >= args.count:
        print(f"already complete: {written}/{args.count}", flush=True)
        return

    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[args.dtype]
    vae = AutoencoderKLWan.from_pretrained(
        args.vae, subfolder=args.subfolder, torch_dtype=dtype
    ).to(args.device).eval()
    dataset = load_dataset(args.dataset, split="train", streaming=True, token=True)
    clip_seconds = (args.frames - 1) / args.fps
    rejected = 0

    for source_index, sample in enumerate(dataset):
        if written >= args.count:
            break
        metadata = sample["json"]
        if int(metadata.get("youtube_age_limit") or 0) != 0:
            continue
        source = metadata.get("original_video_filename") or f"source_{source_index:08d}.mp4"
        if source in excluded:
            continue
        rng = random.Random(f"{args.seed}:{source}")
        starts = candidate_starts(metadata, clip_seconds, args.clips_per_video, rng)
        for clip_index, start in enumerate(starts):
            if written >= args.count:
                break
            key = f"{Path(source).stem}_{clip_index:02d}_{round(start * 1000):09d}"
            if key in keys:
                continue
            try:
                video = crop_resize(
                    decode_clip(sample["mp4"], start, args.frames, args.fps),
                    args.height,
                    args.width,
                    no_upscale=args.no_upscale,
                )
                std, motion = quality(video)
                if std < args.min_std or motion < args.min_motion:
                    rejected += 1
                    continue
                latent = vae.encode(video.unsqueeze(0).to(args.device, dtype=dtype)).latent_dist.mode()[0]
            except Exception as error:
                rejected += 1
                print(f"[reject] {key}: {type(error).__name__}: {error}", flush=True)
                continue

            split = "val" if written >= args.count - args.val_count else "train"
            destination = (val_dir if split == "val" else train_dir) / f"{written:05d}_{key}.pt"
            source_info = provenance(metadata, start, args)
            torch.save(
                {
                    "latent": latent.to(torch.float16).cpu(),
                    "video": video.to(torch.float16).cpu(),
                    "source": source_info,
                },
                destination,
            )
            row = {
                "index": written,
                "key": key,
                "split": split,
                "path": str(destination.relative_to(out)),
                "std": std,
                "motion": motion,
                **source_info,
            }
            with manifest.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
                handle.flush()
            keys.add(key)
            written += 1
            print(
                f"[{written}/{args.count}] {split} {key} "
                f"std={std:.3f} motion={motion:.3f} rejected={rejected}",
                flush=True,
            )

    summary = {"written": written, "target": args.count, "rejected": rejected}
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    if written != args.count:
        raise SystemExit(f"stream exhausted at {written}/{args.count}")


if __name__ == "__main__":
    main()
