#!/usr/bin/env python3
"""Build high-resolution Wan reconstruction pairs from OpenVidHD archives."""

from __future__ import annotations

import argparse
import io
import json
import random
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import av
import torch
from diffusers import AutoencoderKLWan
from huggingface_hub import hf_hub_download

from build_finevideo_pairs import crop_resize, decode_clip, quality

VIDEO_SUFFIXES = {".mp4", ".webm", ".mov", ".avi"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", default="nkp37/OpenVid-1M")
    parser.add_argument("--out", required=True)
    parser.add_argument("--archive-dir", required=True)
    parser.add_argument("--count", type=int, default=10_000)
    parser.add_argument("--val-count", type=int, default=200)
    parser.add_argument("--frames", type=int, default=17)
    parser.add_argument("--fps", type=float, default=8.0)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--width", type=int, default=832)
    parser.add_argument("--seed", type=int, default=20260729)
    parser.add_argument("--vae", default="Wan-AI/Wan2.1-T2V-1.3B-Diffusers")
    parser.add_argument("--subfolder", default="vae")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", choices=("bf16", "fp16", "fp32"), default="bf16")
    parser.add_argument("--min-motion", type=float, default=0.008)
    parser.add_argument("--min-std", type=float, default=0.06)
    parser.add_argument("--max-archives", type=int, default=14)
    return parser.parse_args()


def duration_seconds(payload: bytes) -> float:
    container = av.open(io.BytesIO(payload))
    if container.duration is not None:
        duration = float(container.duration / av.time_base)
    else:
        stream = container.streams.video[0]
        duration = float(stream.duration * stream.time_base) if stream.duration is not None else 0
    container.close()
    return duration


def existing(manifest: Path) -> tuple[set[str], int]:
    keys = set()
    if manifest.exists():
        for line in manifest.read_text(encoding="utf-8").splitlines():
            if line:
                keys.add(json.loads(line)["key"])
    return keys, len(keys)


@torch.inference_mode()
def main() -> None:
    args = parse_args()
    if args.val_count >= args.count:
        raise ValueError("--val-count must be smaller than --count")
    out = Path(args.out)
    train_dir, val_dir = out / "train", out / "val"
    train_dir.mkdir(parents=True, exist_ok=True)
    val_dir.mkdir(parents=True, exist_ok=True)
    archive_dir = Path(args.archive_dir)
    archive_dir.mkdir(parents=True, exist_ok=True)
    manifest = out / "manifest.jsonl"
    keys, written = existing(manifest)
    if written >= args.count:
        print(f"already complete: {written}/{args.count}", flush=True)
        return

    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[args.dtype]
    vae = AutoencoderKLWan.from_pretrained(
        args.vae, subfolder=args.subfolder, torch_dtype=dtype
    ).to(args.device).eval()
    clip_seconds = (args.frames - 1) / args.fps
    rejected = 0

    for archive_index in range(1, args.max_archives + 1):
        if written >= args.count:
            break
        remote_name = f"OpenVidHD/OpenVidHD_part_{archive_index}.zip"
        print(f"[download] {remote_name}", flush=True)
        archive_path = Path(
            hf_hub_download(
                args.repo,
                remote_name,
                repo_type="dataset",
                local_dir=archive_dir,
            )
        )
        with zipfile.ZipFile(archive_path) as archive:
            members = [
                member
                for member in archive.infolist()
                if not member.is_dir() and Path(member.filename).suffix.lower() in VIDEO_SUFFIXES
            ]
            print(f"[archive] {archive_path.name}: {len(members)} videos", flush=True)
            for member in members:
                if written >= args.count:
                    break
                key = f"a{archive_index:03d}_{Path(member.filename).stem}"
                if key in keys:
                    continue
                try:
                    payload = archive.read(member)
                    duration = duration_seconds(payload)
                    if duration < clip_seconds:
                        raise ValueError(f"video is only {duration:.2f}s")
                    rng = random.Random(f"{args.seed}:{key}")
                    start = rng.random() * max(0, duration - clip_seconds)
                    video = crop_resize(
                        decode_clip(payload, start, args.frames, args.fps),
                        args.height,
                        args.width,
                        no_upscale=True,
                    )
                    std, motion = quality(video)
                    if std < args.min_std or motion < args.min_motion:
                        raise ValueError(f"quality std={std:.3f} motion={motion:.3f}")
                    latent = vae.encode(video.unsqueeze(0).to(args.device, dtype=dtype)).latent_dist.mode()[0]
                except Exception as error:
                    rejected += 1
                    print(f"[reject] {key}: {type(error).__name__}: {error}", flush=True)
                    continue

                split = "val" if written >= args.count - args.val_count else "train"
                destination = (val_dir if split == "val" else train_dir) / f"{written:05d}_{key}.pt"
                provenance = {
                    "dataset": "OpenVid-1M/OpenVidHD",
                    "dataset_license": "CC-BY-4.0; users must also follow source dataset licenses",
                    "archive": remote_name,
                    "member": member.filename,
                    "clip_start_seconds": start,
                    "clip_frames": args.frames,
                    "clip_fps": args.fps,
                }
                torch.save(
                    {
                        "latent": latent.to(torch.float16).cpu(),
                        "video": video.to(torch.float16).cpu(),
                        "source": provenance,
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
                    **provenance,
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
        raise SystemExit(f"archives exhausted at {written}/{args.count}")


if __name__ == "__main__":
    main()
