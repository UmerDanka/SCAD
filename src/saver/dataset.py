"""Manifest-driven PyTorch Datasets for SCAD, ACCIDENT, DAD, and CCD."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import pathlib
import time
from typing import Any

import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

from saver.video_io import DecodeStats, decode_video_nvdec, preprocess_clip


def preload_clips_to_ram(
    manifest_df: pd.DataFrame,
    video_root: str | pathlib.Path,
    path_col: str,
    id_col: str,
    num_frames: int,
    resolution: tuple[int, int],
    static_middle: bool = False,
    max_workers: int = 8,
    stats: DecodeStats | None = None,
) -> dict[str, torch.Tensor]:
    """Decode & resize all unique manifest clips once into CPU RAM as uint8 (T, 3, H, W)."""
    root = pathlib.Path(video_root)
    h, w = int(resolution[0]), int(resolution[1])
    unique_rows = manifest_df[[id_col, path_col]].drop_duplicates(subset=[id_col])
    items = [(str(r[0]), root / str(r[1])) for r in unique_rows.itertuples(index=False, name=None)]

    def _load_one(item: tuple[str, pathlib.Path]) -> tuple[str, torch.Tensor]:
        cid, vp = item
        frames = decode_video_nvdec(
            vp,
            num_frames=num_frames,
            device="cpu",
            strict_nvdec=False,
            static_middle=static_middle,
            stats=stats,
            decoder="pyav",
        )
        if frames.shape[-2] != h or frames.shape[-1] != w:
            frames = (
                F.interpolate(frames.float(), size=(h, w), mode="bilinear", align_corners=False)
                .round_()
                .clamp_(0.0, 255.0)
                .to(torch.uint8)
                .contiguous()
            )
        else:
            frames = frames.contiguous()
        return cid, frames

    t0 = time.time()
    cache: dict[str, torch.Tensor] = {}
    with ThreadPoolExecutor(max_workers=max(1, max_workers)) as ex:
        futs = [ex.submit(_load_one, it) for it in items]
        for fut in as_completed(futs):
            cid, tensor = fut.result()
            cache[cid] = tensor

    nbytes = sum(t.numel() * t.element_size() for t in cache.values())
    print(
        f"[RAM cache] Preloaded {len(cache)} clips ({num_frames}f @ {h}x{w}) = "
        f"{nbytes / (1024**3):.2f} GB in {time.time() - t0:.1f}s ({max_workers} threads)",
        flush=True,
    )
    return cache


class VideoManifestDataset(Dataset):
    """Loads clips listed in SAVER v2 CSV manifests (from RAM cache or video decoder)."""

    def __init__(
        self,
        manifest_csv: str | pathlib.Path,
        video_root: str | pathlib.Path,
        path_col: str,
        label_col: str,
        id_col: str,
        group_col: str | None,
        num_frames: int,
        resolution: tuple[int, int],
        mean: list[float],
        std: list[float],
        split_col: str | None = None,
        split_value: str | None = None,
        train: bool = False,
        aug_cfg: dict[str, Any] | None = None,
        decode_device: str = "cuda",
        strict_nvdec: bool = True,
        decoder: str = "auto",
        static_middle: bool = False,
        stats: DecodeStats | None = None,
        ram_cache: dict[str, torch.Tensor] | None = None,
    ) -> None:
        df = pd.read_csv(manifest_csv)
        if split_col is not None and split_value is not None:
            df = df[df[split_col] == split_value].reset_index(drop=True)
        if len(df) == 0:
            raise ValueError(f"Empty dataset after filtering {manifest_csv} ({split_col}={split_value})")

        self.df = df
        self.video_root = pathlib.Path(video_root)
        self.path_col = path_col
        self.label_col = label_col
        self.id_col = id_col
        self.group_col = group_col
        self.num_frames = num_frames
        self.resolution = resolution
        self.mean = mean
        self.std = std
        self.train = train
        self.aug_cfg = aug_cfg
        self.decode_device = decode_device
        self.strict_nvdec = strict_nvdec
        self.decoder = decoder
        self.static_middle = static_middle
        self.stats = stats
        self.ram_cache = ram_cache

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        row = self.df.iloc[idx]
        cid = str(row[self.id_col])
        gid = str(row[self.group_col]) if self.group_col else cid
        label = int(row[self.label_col])

        if self.ram_cache is not None:
            # Return pre-resized uint8 (T, C, H, W) for fast GPU batch augmentation/normalization
            return {
                "pixel_values_u8": self.ram_cache[cid],
                "label": label,
                "clip_id": cid,
                "group_id": gid,
            }

        vpath = self.video_root / str(row[self.path_col])
        frames = decode_video_nvdec(
            vpath,
            num_frames=self.num_frames,
            device=self.decode_device,
            strict_nvdec=self.strict_nvdec,
            static_middle=self.static_middle,
            stats=self.stats,
            decoder=self.decoder,
        )
        tensor = preprocess_clip(
            frames,
            resolution=self.resolution,
            mean=self.mean,
            std=self.std,
            train=self.train,
            aug_cfg=self.aug_cfg,
        )
        return {
            "pixel_values": tensor,  # (T, C, H, W) float32
            "label": label,
            "clip_id": cid,
            "group_id": gid,
        }


def build_scad_dataset(
    manifest_csv: str | pathlib.Path,
    video_root: str | pathlib.Path,
    fold: int,
    split: str,
    cfg: dict[str, Any],
    decode_device: str = "cuda",
    static_middle: bool = False,
    stats: DecodeStats | None = None,
    ram_cache: dict[str, torch.Tensor] | None = None,
) -> VideoManifestDataset:
    m = cfg["model"]
    d = cfg["data"]
    return VideoManifestDataset(
        manifest_csv=manifest_csv,
        video_root=video_root,
        path_col="std_rel_path",
        label_col="label_int",
        id_col="clip_id",
        group_col="cv_group_id",
        num_frames=int(m["num_frames"]),
        resolution=(int(m["resolution"][0]), int(m["resolution"][1])),
        mean=list(m["mean"]),
        std=list(m["std"]),
        split_col=f"split_f{fold}",
        split_value=split,
        train=(split == "train"),
        aug_cfg=d.get("augmentations") if split == "train" else None,
        decode_device=decode_device,
        strict_nvdec=bool(d.get("strict_nvdec", False)),
        decoder=str(d.get("decoder", "auto")),
        static_middle=static_middle,
        stats=stats,
        ram_cache=ram_cache,
    )
