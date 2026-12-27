"""Unified video decoding (PyNvVideoCodec NVDEC + PyAV auto) & full-scene augmentations."""

from __future__ import annotations

import pathlib
import random
import threading
from typing import Sequence

import numpy as np
import torch
import torch.nn.functional as F

try:
    import PyNvVideoCodec as nvc
    HAS_NVDEC = True
    NVDEC_VERSION = str(getattr(nvc, "__version__", "installed"))
    NVDEC_IMPORT_ERROR = ""
except Exception as _nv_exc:
    nvc = None
    HAS_NVDEC = False
    NVDEC_VERSION = "unavailable"
    NVDEC_IMPORT_ERROR = f"{type(_nv_exc).__name__}: {_nv_exc}".splitlines()[0]

HAS_TORCHCODEC = HAS_NVDEC


class DecodeStats:
    """Thread-safe decode backend counter."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.nvdec_ok = 0
        self.pyav_ok = 0
        self.fallback_used = 0
        self.errors: list[tuple[str, str]] = []

    def record_nvdec_ok(self) -> None:
        with self._lock:
            self.nvdec_ok += 1

    def record_pyav_ok(self) -> None:
        with self._lock:
            self.pyav_ok += 1

    def record_fallback(self, path: str, reason: str) -> None:
        with self._lock:
            self.fallback_used += 1
            if len(self.errors) < 50:
                self.errors.append((path, reason))

    def snapshot(self) -> dict:
        with self._lock:
            return {
                "nvdec_available": HAS_NVDEC,
                "nvdec_version": NVDEC_VERSION,
                "nvdec_ok": self.nvdec_ok,
                "pyav_ok": self.pyav_ok,
                "fallback_used": self.fallback_used,
                "sample_errors": list(self.errors[:10]),
            }


def sample_frame_indices(num_total_frames: int, num_samples: int, static_middle: bool = False) -> list[int]:
    if num_total_frames <= 0:
        raise ValueError(f"Invalid frame count: {num_total_frames}")
    if static_middle:
        mid = num_total_frames // 2
        return [mid] * num_samples
    if num_samples == 1:
        return [num_total_frames // 2]
    idx = np.linspace(0, num_total_frames - 1, num_samples)
    return [int(round(i)) for i in idx]


def _frame_to_chw_u8_cuda(frame) -> torch.Tensor:
    t = torch.from_dlpack(frame).clone()
    if t.ndim != 3:
        raise RuntimeError(f"Unexpected decoded frame ndim={t.ndim}, shape={tuple(t.shape)}")
    if t.shape[0] == 3:
        return t.contiguous()
    if t.shape[-1] == 3:
        return t.permute(2, 0, 1).contiguous()
    raise RuntimeError(f"Unexpected decoded RGB frame shape: {tuple(t.shape)}")


def _decode_pyav(
    p: str,
    num_frames: int,
    device: str,
    static_middle: bool,
    stats: DecodeStats | None,
) -> torch.Tensor:
    import av

    with av.open(p) as container:
        vs = container.streams.video[0]
        if hasattr(vs, "cctx"):
            vs.cctx.thread_type = "AUTO"
        n_est = int(vs.frames or 0)
        if n_est >= num_frames and not static_middle:
            targets = sample_frame_indices(n_est, num_frames, static_middle=False)
            target_set = set(targets)
            max_t = max(target_set)
            got: dict[int, torch.Tensor] = {}
            for idx, f in enumerate(container.decode(video=0)):
                if idx in target_set:
                    got[idx] = torch.from_numpy(f.to_ndarray(format="rgb24")).permute(2, 0, 1)
                if idx >= max_t and len(got) == len(target_set):
                    out = torch.stack([got[i] for i in targets], dim=0)
                    if stats is not None:
                        stats.record_pyav_ok()
                    return out.to(device, non_blocking=True) if device.startswith("cuda") else out

    # Fallback: decode all frames & pick exact indices
    with av.open(p) as container:
        vs = container.streams.video[0]
        if hasattr(vs, "cctx"):
            vs.cctx.thread_type = "AUTO"
        decoded = [torch.from_numpy(f.to_ndarray(format="rgb24")).permute(2, 0, 1) for f in container.decode(video=0)]
    if not decoded:
        raise RuntimeError(f"Decoded 0 frames from {p}")
    indices = sample_frame_indices(len(decoded), num_frames, static_middle=static_middle)
    out = torch.stack([decoded[i] for i in indices], dim=0)
    if stats is not None:
        stats.record_pyav_ok()
    return out.to(device, non_blocking=True) if device.startswith("cuda") else out


def decode_video_nvdec(
    path: str | pathlib.Path,
    num_frames: int,
    device: str = "cuda",
    strict_nvdec: bool = False,
    static_middle: bool = False,
    stats: DecodeStats | None = None,
    decoder: str = "auto",
) -> torch.Tensor:
    """Decode `num_frames` RGB frames as uint8 tensor (T, C, H, W) on `device`.

    decoder="nvdec": strictly require PyNvVideoCodec NVDEC (used in Phase 4 latency profiling).
    decoder="pyav":  use multi-threaded PyAV directly (bit-exact H.264 pixels).
    decoder="auto":  use PyNvVideoCodec NVDEC when available on CUDA, else PyAV cleanly.
    """
    p = str(path)
    want_nvdec = (decoder == "nvdec") or (decoder == "auto" and HAS_NVDEC and device.startswith("cuda"))

    if want_nvdec:
        if not HAS_NVDEC:
            raise RuntimeError(f"PyNvVideoCodec requested but unavailable ({NVDEC_IMPORT_ERROR})")
        dmx = None
        dec = None
        frames_raw = None
        try:
            gpu_id = int(device.split(":")[1]) if ":" in device else 0
            dmx = nvc.CreateDemuxer(filename=p)
            dec = nvc.CreateDecoder(
                gpuid=gpu_id,
                codec=dmx.GetNvCodecId(),
                cudacontext=0,
                cudastream=0,
                usedevicememory=True,
                outputColorType=nvc.OutputColorType.RGBP,
            )
            frames_raw = []
            for pkt in dmx:
                for fr in dec.Decode(pkt):
                    frames_raw.append(_frame_to_chw_u8_cuda(fr))
            for fr in dec.Decode(nvc.PacketData()):
                frames_raw.append(_frame_to_chw_u8_cuda(fr))
            total = len(frames_raw)
            if total <= 0:
                raise RuntimeError("CreateDecoder returned 0 frames")
            indices = sample_frame_indices(total, num_frames, static_middle=static_middle)
            frames = torch.stack([frames_raw[i] for i in indices], dim=0)
            if stats is not None:
                stats.record_nvdec_ok()
            return frames
        except Exception as exc:
            if stats is not None:
                stats.record_fallback(p, str(exc))
            if strict_nvdec or decoder == "nvdec":
                raise RuntimeError(f"Strict NVDEC (PyNvVideoCodec) decode failed on {p}: {exc}") from exc
        finally:
            if frames_raw is not None:
                del frames_raw
            if dec is not None:
                del dec
            if dmx is not None:
                del dmx

    return _decode_pyav(p, num_frames=num_frames, device=device, static_middle=static_middle, stats=stats)


def preprocess_clip(
    frames_tchw_u8: torch.Tensor,
    resolution: Sequence[int],
    mean: Sequence[float],
    std: Sequence[float],
    train: bool = False,
    aug_cfg: dict | None = None,
) -> torch.Tensor:
    """Resize, apply consistent full-scene augmentations, and normalize to float32 (T, C, H, W)."""
    h, w = int(resolution[0]), int(resolution[1])
    x = frames_tchw_u8.float() / 255.0

    if x.shape[-2] != h or x.shape[-1] != w:
        x = F.interpolate(x, size=(h, w), mode="bilinear", align_corners=False)

    if train and aug_cfg:
        if random.random() < float(aug_cfg.get("hflip_prob", 0.5)):
            x = torch.flip(x, dims=[-1])

        b_amt = float(aug_cfg.get("brightness", 0.0))
        c_amt = float(aug_cfg.get("contrast", 0.0))
        s_amt = float(aug_cfg.get("saturation", 0.0))
        if b_amt > 0:
            x = x * random.uniform(1.0 - b_amt, 1.0 + b_amt)
        if c_amt > 0:
            factor = random.uniform(1.0 - c_amt, 1.0 + c_amt)
            mean_val = x.mean(dim=(-2, -1), keepdim=True)
            x = (x - mean_val) * factor + mean_val
        if s_amt > 0:
            factor = random.uniform(1.0 - s_amt, 1.0 + s_amt)
            gray = 0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]
            x = (x - gray) * factor + gray
        x = x.clamp(0.0, 1.0)

    m = torch.tensor(mean, dtype=x.dtype, device=x.device).view(1, 3, 1, 1)
    s = torch.tensor(std, dtype=x.dtype, device=x.device).view(1, 3, 1, 1)
    return (x - m) / s


def preprocess_batch_gpu(
    frames_btchw_u8: torch.Tensor,
    mean: Sequence[float],
    std: Sequence[float],
    train: bool = False,
    aug_cfg: dict | None = None,
) -> torch.Tensor:
    """Vectorized GPU augmentation & normalization for pre-resized uint8 (B, T, C, H, W) batches."""
    x = frames_btchw_u8.to(dtype=torch.float32) * (1.0 / 255.0)
    B = x.shape[0]
    dev = x.device

    if train and aug_cfg:
        hflip_p = float(aug_cfg.get("hflip_prob", 0.5))
        if hflip_p > 0.0:
            flip_mask = (torch.rand(B, device=dev) < hflip_p).view(B, 1, 1, 1, 1)
            x = torch.where(flip_mask, torch.flip(x, dims=[-1]), x)

        b_amt = float(aug_cfg.get("brightness", 0.0))
        if b_amt > 0.0:
            b_fac = (1.0 - b_amt) + (2.0 * b_amt) * torch.rand((B, 1, 1, 1, 1), device=dev, dtype=x.dtype)
            x = x * b_fac

        c_amt = float(aug_cfg.get("contrast", 0.0))
        if c_amt > 0.0:
            c_fac = (1.0 - c_amt) + (2.0 * c_amt) * torch.rand((B, 1, 1, 1, 1), device=dev, dtype=x.dtype)
            mean_val = x.mean(dim=(-2, -1), keepdim=True)
            x = (x - mean_val) * c_fac + mean_val

        s_amt = float(aug_cfg.get("saturation", 0.0))
        if s_amt > 0.0:
            s_fac = (1.0 - s_amt) + (2.0 * s_amt) * torch.rand((B, 1, 1, 1, 1), device=dev, dtype=x.dtype)
            gray = 0.299 * x[:, :, 0:1] + 0.587 * x[:, :, 1:2] + 0.114 * x[:, :, 2:3]
            x = (x - gray) * s_fac + gray

        x = x.clamp_(0.0, 1.0)

    m = torch.tensor(mean, dtype=x.dtype, device=dev).view(1, 1, 3, 1, 1)
    s = torch.tensor(std, dtype=x.dtype, device=dev).view(1, 1, 3, 1, 1)
    return (x - m) / s
