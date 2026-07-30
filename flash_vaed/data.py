"""Datasets of latent/video pairs.

The paper trains on 10K pairs, half from reconstruction (video -> encoder ->
latent) and half from generation (prompt -> DiT -> final denoised latent ->
original decoder -> video). Both halves are just ``(latent, video)`` pairs, so a
single dataset class covers them; ``scripts/prepare_pairs.py`` writes the shards.
"""

from __future__ import annotations

from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset
from torch.utils.data.distributed import DistributedSampler

__all__ = ["LatentVideoPairDataset", "SyntheticLatentDataset", "build_dataloader"]


class LatentVideoPairDataset(Dataset):
    """Directory of ``.pt`` shards, each ``{"latent": (C,T,H,W), "video": (3,T',H',W')}``.

    ``video`` is optional: without it, training targets the teacher's own output
    (``TrainConfig.target="teacher"``), which is also the setting that keeps the
    student aligned with the original latent distribution.

    Videos are expected in ``[-1, 1]``, matching the Wan VAE convention.
    """

    def __init__(
        self,
        root: str | Path,
        frames: int | None = None,
        latent_frames: int | None = None,
        pattern: str = "*.pt",
    ):
        self.root = Path(root)
        self.files = sorted(self.root.glob(pattern))
        if not self.files:
            raise FileNotFoundError(f"no {pattern} files under {self.root}")
        self.latent_frames = latent_frames
        self.frames = frames

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, index: int) -> dict:
        blob = torch.load(self.files[index], map_location="cpu", weights_only=True)
        latent = blob["latent"].float()
        item: dict = {}
        if self.latent_frames is not None and latent.shape[1] > self.latent_frames:
            latent = latent[:, : self.latent_frames]
        item["latent"] = latent
        video = blob.get("video")
        if video is not None:
            video = video.float()
            # temporal layout: 1 + 4 * (latent_frames - 1) pixel frames
            limit = self.frames
            if limit is None and self.latent_frames is not None:
                limit = 1 + 4 * (latent.shape[1] - 1)
            if limit is not None and video.shape[1] > limit:
                video = video[:, :limit]
            item["video"] = video
        return item


class SyntheticLatentDataset(Dataset):
    """Random latents -- for smoke tests and shape/speed checks."""

    def __init__(
        self,
        length: int = 8,
        channels: int = 16,
        latent_frames: int = 3,
        height: int = 16,
        width: int = 16,
        seed: int = 0,
    ):
        self.length = length
        self.shape = (channels, latent_frames, height, width)
        self.seed = seed

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, index: int) -> dict:
        generator = torch.Generator().manual_seed(self.seed + index)
        return {"latent": torch.randn(self.shape, generator=generator)}


def _collate(batch: list[dict]) -> dict:
    out = {"latent": torch.stack([b["latent"] for b in batch])}
    if all("video" in b for b in batch):
        out["video"] = torch.stack([b["video"] for b in batch])
    return out


def build_dataloader(
    dataset: Dataset,
    batch_size: int = 1,
    shuffle: bool = True,
    num_workers: int = 2,
    drop_last: bool = True,
    distributed: bool = False,
) -> DataLoader:
    sampler = DistributedSampler(dataset, shuffle=shuffle, drop_last=drop_last) if distributed else None
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle if sampler is None else False,
        sampler=sampler,
        num_workers=num_workers,
        drop_last=drop_last,
        collate_fn=_collate,
        pin_memory=torch.cuda.is_available(),
    )
