#!/usr/bin/env python3
"""Micro-benchmark true GPU NVDEC backends on diverse standardized SCAD clips.

Compares (zero CPU fallbacks allowed):
  A. simple            - Cold PyNvVideoCodec SimpleDecoder (recreate/destroy per clip)
  B. persistent_single - Single reused PyNvVideoCodec CreateDecoder across all clips
  C. persistent_pool   - Resolution-keyed persistent PyNvVideoCodec decoder pool
  D. torchcodec        - torchcodec VideoDecoder(device="cuda") with get_frames_at()
                         (only tested if already installed; never alters torch)

Verifies frame count, CUDA tensor shape (num_frames, 3, H, W), and pixel agreement
against PyAV reference on the first 5 clips. Saves JSON report to
`artifacts_v2/latency/nvdec_microbench.json`.
"""

from __future__ import annotations

import argparse
import inspect
import json
import pathlib
import sys
import time
from typing import Any

import numpy as np
import pandas as pd
import torch

ROOT = pathlib.Path(__file__).resolve().parent.parent
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from saver.video_io import sample_frame_indices  # noqa: E402

try:
    import PyNvVideoCodec as nvc
    HAS_NVDEC = True
    NVDEC_VERSION = str(getattr(nvc, "__version__", "installed"))
except Exception as _exc:
    nvc = None
    HAS_NVDEC = False
    NVDEC_VERSION = f"unavailable ({type(_exc).__name__}: {_exc})"

try:
    from torchcodec.decoders import VideoDecoder as TorchCodecDecoder
    HAS_TORCHCODEC = True
except Exception:
    TorchCodecDecoder = None
    HAS_TORCHCODEC = False


def _frame_to_chw_u8_cuda(frame: Any) -> torch.Tensor:
    t = torch.from_dlpack(frame).clone()
    if t.ndim != 3:
        raise RuntimeError(f"Unexpected decoded frame ndim={t.ndim}, shape={tuple(t.shape)}")
    if t.shape[0] == 3:
        return t.contiguous()
    if t.shape[-1] == 3:
        return t.permute(2, 0, 1).contiguous()
    raise RuntimeError(f"Unexpected decoded RGB frame shape: {tuple(t.shape)}")


def _probe_pyav_ref(path: str, num_frames: int) -> torch.Tensor:
    import av

    with av.open(path) as container:
        decoded = [torch.from_numpy(f.to_ndarray(format="rgb24")).permute(2, 0, 1) for f in container.decode(video=0)]
    if not decoded:
        raise RuntimeError(f"PyAV decoded 0 frames from {path}")
    idx = sample_frame_indices(len(decoded), num_frames, static_middle=False)
    return torch.stack([decoded[i] for i in idx], dim=0)


def _select_diverse_clips(manifest: pathlib.Path, video_root: pathlib.Path, num_clips: int) -> list[dict[str, Any]]:
    df = pd.read_csv(manifest)
    # Sort/spread across sources, folds, and resolutions if metadata columns exist
    sort_cols = [c for c in ["fold", "source_dataset", "width", "height", "clip_id"] if c in df.columns]
    if sort_cols:
        df = df.sort_values(sort_cols).reset_index(drop=True)
    # Interleave evenly across the whole dataset so resolutions & sources are mixed
    idxs = np.linspace(0, len(df) - 1, min(num_clips, len(df))).round().astype(int)
    seen: set[int] = set()
    rows: list[dict[str, Any]] = []
    for i in idxs:
        ii = int(i)
        if ii in seen:
            continue
        seen.add(ii)
        r = df.iloc[ii]
        rows.append({
            "clip_id": str(r["clip_id"]),
            "path": str(video_root / r["std_rel_path"]),
            "fold": int(r["fold"]) if "fold" in r else -1,
            "source_dataset": str(r.get("source_dataset", "unknown")),
        })
    return rows


def _create_decoder(dmx: Any, gpu_id: int = 0, extra_kwargs: dict[str, Any] | None = None) -> Any:
    kwargs: dict[str, Any] = {
        "gpuid": gpu_id,
        "codec": dmx.GetNvCodecId(),
        "cudacontext": 0,
        "cudastream": 0,
        "usedevicememory": True,
        "outputColorType": nvc.OutputColorType.RGBP,
    }
    if extra_kwargs:
        kwargs.update(extra_kwargs)
    return nvc.CreateDecoder(**kwargs)


def _decode_packets(dmx: Any, dec: Any, num_frames: int) -> torch.Tensor:
    frames_raw: list[torch.Tensor] = []
    for pkt in dmx:
        for fr in dec.Decode(pkt):
            frames_raw.append(_frame_to_chw_u8_cuda(fr))
    # Flush buffered frames inside persistent or cold decoder
    for fr in dec.Decode(nvc.PacketData()):
        frames_raw.append(_frame_to_chw_u8_cuda(fr))
    total = len(frames_raw)
    if total <= 0:
        raise RuntimeError("CreateDecoder returned 0 frames")
    idx = sample_frame_indices(total, num_frames, static_middle=False)
    return torch.stack([frames_raw[i] for i in idx], dim=0)


def _stats_summary(times_ms: list[float]) -> dict[str, float]:
    arr = np.asarray(times_ms, dtype=np.float64)
    return {
        "mean_ms": round(float(arr.mean()), 3),
        "sd_ms": round(float(arr.std(ddof=1)) if len(arr) > 1 else 0.0, 3),
        "median_ms": round(float(np.median(arr)), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
        "min_ms": round(float(arr.min()), 3),
        "max_ms": round(float(arr.max()), 3),
    }


def _pixel_diff(a_cuda: torch.Tensor, b_cpu: torch.Tensor) -> tuple[float, float]:
    a = a_cuda.detach().cpu().float()
    b = b_cpu.float()
    if a.shape != b.shape:
        return -1.0, -1.0
    diff = (a - b).abs()
    return round(float(diff.mean().item()), 3), round(float(diff.max().item()), 3)


def bench_simple(clips: list[dict[str, Any]], refs: dict[str, torch.Tensor], num_frames: int, warmup: int) -> dict[str, Any]:
    if not HAS_NVDEC:
        return {"backend": "simple", "status": "UNAVAILABLE", "error": NVDEC_VERSION}
    print("\n--- [A] Cold SimpleDecoder (recreate/destroy per clip) ---", flush=True)
    for c in clips[:warmup]:
        dec = nvc.SimpleDecoder(c["path"], gpu_id=0, output_color_type=nvc.OutputColorType.RGB, use_device_memory=True)
        n = len(dec)
        idx = sample_frame_indices(n, num_frames, static_middle=False)
        batch = dec.get_batch_frames_by_index(idx)
        _ = torch.stack([_frame_to_chw_u8_cuda(f) for f in batch], dim=0)
        del batch, dec
    torch.cuda.synchronize()

    times_ms: list[float] = []
    fallbacks = 0
    mean_diffs: list[float] = []
    max_diffs: list[float] = []
    shapes: set[tuple[int, ...]] = set()
    first_err = ""
    for c in clips:
        try:
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            dec = nvc.SimpleDecoder(c["path"], gpu_id=0, output_color_type=nvc.OutputColorType.RGB, use_device_memory=True)
            n = len(dec)
            idx = sample_frame_indices(n, num_frames, static_middle=False)
            batch = dec.get_batch_frames_by_index(idx)
            t = torch.stack([_frame_to_chw_u8_cuda(f) for f in batch], dim=0)
            del batch, dec
            torch.cuda.synchronize()
            dt_ms = (time.perf_counter() - t0) * 1000.0
            times_ms.append(dt_ms)
            shapes.add(tuple(t.shape))
            if c["clip_id"] in refs:
                md, xd = _pixel_diff(t, refs[c["clip_id"]])
                mean_diffs.append(md)
                max_diffs.append(xd)
        except Exception as exc:
            fallbacks += 1
            if not first_err:
                first_err = f"{type(exc).__name__}: {exc}"

    out: dict[str, Any] = {
        "backend": "simple",
        "status": "OK" if fallbacks == 0 and times_ms else "PARTIAL/FAILED",
        "clips_ok": len(times_ms),
        "fallbacks": fallbacks,
        "unique_shapes": len(shapes),
        "mean_pixel_diff_vs_pyav": round(float(np.mean(mean_diffs)), 3) if mean_diffs else None,
        "max_pixel_diff_vs_pyav": round(float(np.max(max_diffs)), 3) if max_diffs else None,
        "first_error": first_err,
    }
    if times_ms:
        out.update(_stats_summary(times_ms))
    print(json.dumps(out), flush=True)
    return out


def bench_persistent_single(clips: list[dict[str, Any]], refs: dict[str, torch.Tensor], num_frames: int, warmup: int) -> dict[str, Any]:
    if not HAS_NVDEC:
        return {"backend": "persistent_single", "status": "UNAVAILABLE", "error": NVDEC_VERSION}
    print("\n--- [B] Persistent Single CreateDecoder (reused across all clips) ---", flush=True)
    # Inspect CreateDecoder signature for optional maxwidth/maxheight support
    sig_str = ""
    try:
        sig_str = str(inspect.signature(nvc.CreateDecoder))
    except Exception:
        sig_str = (getattr(nvc.CreateDecoder, "__doc__", "") or "")[:300]
    print(f"  CreateDecoder info: {sig_str[:220]}", flush=True)

    # Probe first clip to create single persistent decoder
    dmx0 = nvc.CreateDemuxer(filename=clips[0]["path"])
    extra_kw: dict[str, Any] = {}
    if "maxwidth" in sig_str.lower() or "maxWidth" in sig_str:
        extra_kw = {"maxwidth": 1920, "maxheight": 1088}
    try:
        dec = _create_decoder(dmx0, gpu_id=0, extra_kwargs=extra_kw)
    except Exception:
        dec = _create_decoder(dmx0, gpu_id=0, extra_kwargs=None)
    del dmx0

    for c in clips[:warmup]:
        dmx = nvc.CreateDemuxer(filename=c["path"])
        try:
            _ = _decode_packets(dmx, dec, num_frames)
        finally:
            del dmx
    torch.cuda.synchronize()

    times_ms: list[float] = []
    fallbacks = 0
    recreates = 0
    mean_diffs: list[float] = []
    max_diffs: list[float] = []
    shapes: set[tuple[int, ...]] = set()
    first_err = ""
    for c in clips:
        try:
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            dmx = nvc.CreateDemuxer(filename=c["path"])
            try:
                t = _decode_packets(dmx, dec, num_frames)
            except Exception:
                # Re-test if decoder failed to reconfigure on resolution/profile change
                raise
            finally:
                del dmx
            torch.cuda.synchronize()
            dt_ms = (time.perf_counter() - t0) * 1000.0
            times_ms.append(dt_ms)
            shapes.add(tuple(t.shape))
            if c["clip_id"] in refs:
                md, xd = _pixel_diff(t, refs[c["clip_id"]])
                mean_diffs.append(md)
                max_diffs.append(xd)
        except Exception as exc:
            fallbacks += 1
            if not first_err:
                first_err = f"{type(exc).__name__}: {exc}"

    t_close0 = time.perf_counter()
    del dec
    torch.cuda.synchronize()
    teardown_ms = round((time.perf_counter() - t_close0) * 1000.0, 2)

    out: dict[str, Any] = {
        "backend": "persistent_single",
        "status": "OK" if fallbacks == 0 and times_ms else "PARTIAL/FAILED",
        "clips_ok": len(times_ms),
        "fallbacks": fallbacks,
        "recreates": recreates,
        "unique_shapes": len(shapes),
        "one_time_teardown_ms": teardown_ms,
        "mean_pixel_diff_vs_pyav": round(float(np.mean(mean_diffs)), 3) if mean_diffs else None,
        "max_pixel_diff_vs_pyav": round(float(np.max(max_diffs)), 3) if max_diffs else None,
        "first_error": first_err,
    }
    if times_ms:
        out.update(_stats_summary(times_ms))
    print(json.dumps(out), flush=True)
    return out


def bench_persistent_pool(clips: list[dict[str, Any]], refs: dict[str, torch.Tensor], num_frames: int, warmup: int) -> dict[str, Any]:
    if not HAS_NVDEC:
        return {"backend": "persistent_pool", "status": "UNAVAILABLE", "error": NVDEC_VERSION}
    print("\n--- [C] Resolution-Keyed Persistent Decoder Pool (steady-state CCTV pool) ---", flush=True)
    pool: dict[tuple[int, int, int], Any] = {}

    def _decode_pooled(path: str) -> tuple[torch.Tensor, bool]:
        dmx = nvc.CreateDemuxer(filename=path)
        key = (int(dmx.Width()), int(dmx.Height()), int(dmx.GetNvCodecId()))
        created = False
        if key not in pool:
            pool[key] = _create_decoder(dmx, gpu_id=0)
            created = True
        try:
            t = _decode_packets(dmx, pool[key], num_frames)
        finally:
            del dmx
        return t, created

    # Pre-warm pool across ALL unique resolutions present in the clip list by decoding 1 clip per resolution
    # so NVIDIA NVDEC finishes lazy CUvideodecoder surface allocation before timing starts.
    warmed_keys: set[tuple[int, int, int]] = set()
    for c in clips:
        dmx = nvc.CreateDemuxer(filename=c["path"])
        key = (int(dmx.Width()), int(dmx.Height()), int(dmx.GetNvCodecId()))
        if key not in pool:
            pool[key] = _create_decoder(dmx, gpu_id=0)
        if key not in warmed_keys:
            try:
                _ = _decode_packets(dmx, pool[key], num_frames)
            finally:
                del dmx
            warmed_keys.add(key)
        else:
            del dmx
    for c in clips[:warmup]:
        _decode_pooled(c["path"])
    torch.cuda.synchronize()
    pool_size_pre = len(pool)

    times_ms: list[float] = []
    fallbacks = 0
    mean_diffs: list[float] = []
    max_diffs: list[float] = []
    shapes: set[tuple[int, ...]] = set()
    first_err = ""
    for c in clips:
        try:
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            t, _ = _decode_pooled(c["path"])
            torch.cuda.synchronize()
            dt_ms = (time.perf_counter() - t0) * 1000.0
            times_ms.append(dt_ms)
            shapes.add(tuple(t.shape))
            if c["clip_id"] in refs:
                md, xd = _pixel_diff(t, refs[c["clip_id"]])
                mean_diffs.append(md)
                max_diffs.append(xd)
        except Exception as exc:
            fallbacks += 1
            if not first_err:
                first_err = f"{type(exc).__name__}: {exc}"

    t_close0 = time.perf_counter()
    pool.clear()
    torch.cuda.synchronize()
    teardown_ms = round((time.perf_counter() - t_close0) * 1000.0, 2)

    out: dict[str, Any] = {
        "backend": "persistent_pool",
        "status": "OK" if fallbacks == 0 and times_ms else "PARTIAL/FAILED",
        "clips_ok": len(times_ms),
        "fallbacks": fallbacks,
        "pool_size": pool_size_pre,
        "unique_shapes": len(shapes),
        "one_time_teardown_ms": teardown_ms,
        "mean_pixel_diff_vs_pyav": round(float(np.mean(mean_diffs)), 3) if mean_diffs else None,
        "max_pixel_diff_vs_pyav": round(float(np.max(max_diffs)), 3) if max_diffs else None,
        "first_error": first_err,
    }
    if times_ms:
        out.update(_stats_summary(times_ms))
    print(json.dumps(out), flush=True)
    return out


def bench_torchcodec(clips: list[dict[str, Any]], refs: dict[str, torch.Tensor], num_frames: int, warmup: int) -> dict[str, Any]:
    if not HAS_TORCHCODEC:
        return {"backend": "torchcodec", "status": "UNAVAILABLE", "error": "torchcodec not installed"}
    print("\n--- [D] torchcodec VideoDecoder(device='cuda') ---", flush=True)
    try:
        for c in clips[:warmup]:
            dec = TorchCodecDecoder(c["path"], device="cuda")
            n = dec.metadata.num_frames
            idx = sample_frame_indices(n, num_frames, static_middle=False)
            _ = dec.get_frames_at(indices=idx).data.clone()
            del dec
        torch.cuda.synchronize()
    except Exception as exc:
        out = {"backend": "torchcodec", "status": "UNAVAILABLE", "error": f"{type(exc).__name__}: {exc}"}
        print(json.dumps(out), flush=True)
        return out

    times_ms: list[float] = []
    fallbacks = 0
    mean_diffs: list[float] = []
    max_diffs: list[float] = []
    shapes: set[tuple[int, ...]] = set()
    first_err = ""
    for c in clips:
        try:
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            dec = TorchCodecDecoder(c["path"], device="cuda")
            n = dec.metadata.num_frames
            idx = sample_frame_indices(n, num_frames, static_middle=False)
            t = dec.get_frames_at(indices=idx).data.clone()
            del dec
            torch.cuda.synchronize()
            dt_ms = (time.perf_counter() - t0) * 1000.0
            times_ms.append(dt_ms)
            shapes.add(tuple(t.shape))
            if c["clip_id"] in refs:
                md, xd = _pixel_diff(t, refs[c["clip_id"]])
                mean_diffs.append(md)
                max_diffs.append(xd)
        except Exception as exc:
            fallbacks += 1
            if not first_err:
                first_err = f"{type(exc).__name__}: {exc}"

    out: dict[str, Any] = {
        "backend": "torchcodec",
        "status": "OK" if fallbacks == 0 and times_ms else "PARTIAL/FAILED",
        "clips_ok": len(times_ms),
        "fallbacks": fallbacks,
        "unique_shapes": len(shapes),
        "mean_pixel_diff_vs_pyav": round(float(np.mean(mean_diffs)), 3) if mean_diffs else None,
        "max_pixel_diff_vs_pyav": round(float(np.max(max_diffs)), 3) if max_diffs else None,
        "first_error": first_err,
    }
    if times_ms:
        out.update(_stats_summary(times_ms))
    print(json.dumps(out), flush=True)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=pathlib.Path, default=ROOT / "data_v2" / "manifests" / "scad_5fold.csv")
    ap.add_argument("--video-root", type=pathlib.Path, default=ROOT / "data_v2" / "scad_h264")
    ap.add_argument("--out-json", type=pathlib.Path, default=ROOT / "artifacts_v2" / "latency" / "nvdec_microbench.json")
    ap.add_argument("--num-clips", type=int, default=50)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--num-frames", type=int, default=16)
    ap.add_argument("--backends", default="simple,persistent_single,persistent_pool,torchcodec")
    args = ap.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for NVDEC micro-benchmark.")

    clips = _select_diverse_clips(args.manifest, args.video_root, args.num_clips)
    print(f"Selected {len(clips)} diverse SCAD clips (warmup={args.warmup}, frames={args.num_frames})", flush=True)
    print(f"GPU: {torch.cuda.get_device_name(0)} | torch={torch.__version__} | PyNvVideoCodec={NVDEC_VERSION} | torchcodec={HAS_TORCHCODEC}", flush=True)

    refs: dict[str, torch.Tensor] = {}
    for c in clips[:5]:
        refs[c["clip_id"]] = _probe_pyav_ref(c["path"], args.num_frames)
    print(f"Loaded {len(refs)} PyAV reference tensors for pixel verification.", flush=True)

    wanted = [b.strip() for b in args.backends.split(",") if b.strip()]
    results: list[dict[str, Any]] = []
    runners = {
        "simple": bench_simple,
        "persistent_single": bench_persistent_single,
        "persistent_pool": bench_persistent_pool,
        "torchcodec": bench_torchcodec,
    }
    for name in wanted:
        if name not in runners:
            print(f"[SKIP] unknown backend: {name}", flush=True)
            continue
        results.append(runners[name](clips, refs, args.num_frames, args.warmup))

    ok_results = [r for r in results if r.get("status") == "OK" and "mean_ms" in r]
    recommended = min(ok_results, key=lambda r: r["mean_ms"])["backend"] if ok_results else None

    print("\n=== NVDEC MICRO-BENCHMARK SUMMARY ===", flush=True)
    print(f"{'Backend':<20} {'Status':<15} {'Mean ms':>9} {'Med ms':>9} {'P95 ms':>9} {'FB':>4} {'Diff':>7}", flush=True)
    for r in results:
        print(
            f"{r['backend']:<20} {r['status']:<15} "
            f"{str(r.get('mean_ms', '-')):>9} {str(r.get('median_ms', '-')):>9} "
            f"{str(r.get('p95_ms', '-')):>9} {str(r.get('fallbacks', '-')):>4} "
            f"{str(r.get('mean_pixel_diff_vs_pyav', '-')):>7}",
            flush=True,
        )
    print(f"RECOMMENDED: {recommended}", flush=True)

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "gpu": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "pynvvideocodec": NVDEC_VERSION,
        "torchcodec_available": HAS_TORCHCODEC,
        "num_clips": len(clips),
        "warmup": args.warmup,
        "num_frames": args.num_frames,
        "recommended": recommended,
        "results": results,
    }
    args.out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved -> {args.out_json}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
