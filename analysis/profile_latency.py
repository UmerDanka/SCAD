#!/usr/bin/env python3
"""Phase 4 — Reproducible L4 NVDEC Latency, Decomposition, FLOPs & Multi-Stream Profiler.

Supports zero-teardown steady-state NVDEC modes (`persistent_pool`, `persistent_single`,
`torchcodec`, and legacy `simple`) so hardware decoder teardown (~200 ms on L4) does NOT
corrupt steady-state surveillance latency or multi-stream throughput measurements.

Default protocol (user-approved):
  - Explicit NVDEC + GPU warm-up (`--warmup 16`)
  - 1x full-dataset OOF evaluation across all 5 SCAD test folds (F0..F4 = 1,084 unique clips)
  - Optional multi-pass repeat (`--passes N`, default 1)
  - Component decomposition with explicit CUDA synchronization:
      Decode/Open vs GPU Preprocess vs Model Inference
  - Logs per-fold timing and writes timestamped logs to `--log-file` when provided
  - Peak VRAM (GB), Params (M), MACs (G), FLOPs (G = 2 * MACs via fvcore)
  - Sustained multi-stream throughput (batch 1, 4, 8, 16) using the SAME NVDEC mode
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import pathlib
import platform
import sys
import time
import warnings
from typing import Any

import numpy as np
import pandas as pd
import psutil
import torch
import torch.nn.functional as F

ROOT = pathlib.Path(__file__).resolve().parent.parent
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from saver.config import load_model_config  # noqa: E402
from saver.models import build_model  # noqa: E402
from saver.video_io import (  # noqa: E402
    DecodeStats,
    HAS_NVDEC,
    NVDEC_VERSION,
    preprocess_batch_gpu,
    sample_frame_indices,
)

try:
    import PyNvVideoCodec as nvc
except Exception:
    nvc = None

try:
    from torchcodec.decoders import VideoDecoder as TorchCodecDecoder
    HAS_TORCHCODEC = True
except Exception:
    TorchCodecDecoder = None
    HAS_TORCHCODEC = False

DEFAULT_MODELS = [
    "vjepa2_1_l",
    "vjepa2_1_l:224",
    "internvideo_next_l",
    "internvideo_next_b",
    "vjepa2_l",
    "videomae_v1_l",
    "videomae_v2_b",
    "videomae_v2_s",
    "vjepa2_1_b",
    "mvitv2_s",
    "internvideo2_s",
    "slowfast_r50",
    "x3d_s",
    "videomamba_s",
]


class _TeeLogger:
    def __init__(self, log_path: pathlib.Path | None) -> None:
        self._fp = None
        if log_path is not None:
            log_path.parent.mkdir(parents=True, exist_ok=True)
            self._fp = open(log_path, "a", encoding="utf-8")

    def log(self, msg: str) -> None:
        ts = dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        line = f"[{ts}] {msg}"
        print(line, flush=True)
        if self._fp is not None:
            self._fp.write(line + "\n")
            self._fp.flush()

    def close(self) -> None:
        if self._fp is not None:
            self._fp.close()
            self._fp = None


def _frame_to_chw_u8_cuda(frame: Any) -> torch.Tensor:
    t = torch.from_dlpack(frame).clone()
    if t.ndim != 3:
        raise RuntimeError(f"Unexpected decoded frame ndim={t.ndim}, shape={tuple(t.shape)}")
    if t.shape[0] == 3:
        return t.contiguous()
    if t.shape[-1] == 3:
        return t.permute(2, 0, 1).contiguous()
    raise RuntimeError(f"Unexpected decoded RGB frame shape: {tuple(t.shape)}")


class SteadyStateNVDECSession:
    """Keeps hardware NVDEC decoder(s) alive across clips to mirror persistent CCTV streams."""

    def __init__(self, mode: str, gpu_id: int = 0) -> None:
        self.mode = mode
        self.gpu_id = gpu_id
        self.pool: dict[tuple[int, int, int], Any] = {}
        self.single_dec: Any = None
        self.stats = DecodeStats()

    def prewarm_pool(self, clip_paths: list[str], num_frames: int = 16, log: _TeeLogger | None = None) -> None:
        if self.mode != "persistent_pool":
            return
        if not HAS_NVDEC or nvc is None:
            raise RuntimeError("PyNvVideoCodec NVDEC required for persistent_pool mode.")
        t0 = time.perf_counter()
        warmed: set[tuple[int, int, int]] = set()
        for p in clip_paths:
            dmx = nvc.CreateDemuxer(filename=p)
            codec_enum = dmx.GetNvCodecId()
            key = (int(dmx.Width()), int(dmx.Height()), int(codec_enum))
            if key not in self.pool:
                self.pool[key] = nvc.CreateDecoder(
                    gpuid=self.gpu_id,
                    codec=codec_enum,
                    cudacontext=0,
                    cudastream=0,
                    usedevicememory=True,
                    outputColorType=nvc.OutputColorType.RGBP,
                )
            if key not in warmed:
                try:
                    _ = self._decode_with_create_decoder(dmx, self.pool[key], num_frames)
                finally:
                    del dmx
                warmed.add(key)
            else:
                del dmx
        torch.cuda.synchronize()
        if log is not None:
            log.log(
                f"Pre-warmed persistent_pool ({len(self.pool)} resolution/codec profiles, "
                f"surface-initialized) in {time.perf_counter()-t0:.1f}s"
            )

    def reset_stats(self) -> None:
        self.stats = DecodeStats()

    def _decode_with_create_decoder(self, dmx: Any, dec: Any, num_frames: int) -> torch.Tensor:
        frames_raw: list[torch.Tensor] = []
        for pkt in dmx:
            for fr in dec.Decode(pkt):
                frames_raw.append(_frame_to_chw_u8_cuda(fr))
        for fr in dec.Decode(nvc.PacketData()):
            frames_raw.append(_frame_to_chw_u8_cuda(fr))
        total = len(frames_raw)
        if total <= 0:
            raise RuntimeError("CreateDecoder returned 0 frames")
        idx = sample_frame_indices(total, num_frames, static_middle=False)
        return torch.stack([frames_raw[i] for i in idx], dim=0)

    def decode(self, path: str, num_frames: int) -> torch.Tensor:
        try:
            if self.mode == "persistent_pool":
                dmx = nvc.CreateDemuxer(filename=path)
                codec_enum = dmx.GetNvCodecId()
                key = (int(dmx.Width()), int(dmx.Height()), int(codec_enum))
                if key not in self.pool:
                    self.pool[key] = nvc.CreateDecoder(
                        gpuid=self.gpu_id,
                        codec=codec_enum,
                        cudacontext=0,
                        cudastream=0,
                        usedevicememory=True,
                        outputColorType=nvc.OutputColorType.RGBP,
                    )
                try:
                    t = self._decode_with_create_decoder(dmx, self.pool[key], num_frames)
                finally:
                    del dmx
                self.stats.record_nvdec_ok()
                return t

            if self.mode == "persistent_single":
                dmx = nvc.CreateDemuxer(filename=path)
                if self.single_dec is None:
                    self.single_dec = nvc.CreateDecoder(
                        gpuid=self.gpu_id,
                        codec=dmx.GetNvCodecId(),
                        cudacontext=0,
                        cudastream=0,
                        usedevicememory=True,
                        outputColorType=nvc.OutputColorType.RGBP,
                    )
                try:
                    t = self._decode_with_create_decoder(dmx, self.single_dec, num_frames)
                finally:
                    del dmx
                self.stats.record_nvdec_ok()
                return t

            if self.mode == "torchcodec":
                if not HAS_TORCHCODEC or TorchCodecDecoder is None:
                    raise RuntimeError("torchcodec is not installed")
                dec = TorchCodecDecoder(path, device=f"cuda:{self.gpu_id}")
                n = dec.metadata.num_frames
                idx = sample_frame_indices(n, num_frames, static_middle=False)
                t = dec.get_frames_at(indices=idx).data.clone()
                del dec
                self.stats.record_nvdec_ok()
                return t

            if self.mode == "simple":
                dec = nvc.SimpleDecoder(
                    path,
                    gpu_id=self.gpu_id,
                    output_color_type=nvc.OutputColorType.RGB,
                    use_device_memory=True,
                )
                n = len(dec)
                idx = sample_frame_indices(n, num_frames, static_middle=False)
                batch = dec.get_batch_frames_by_index(idx)
                t = torch.stack([_frame_to_chw_u8_cuda(f) for f in batch], dim=0)
                del batch, dec
                self.stats.record_nvdec_ok()
                return t

            raise ValueError(f"Unknown nvdec_mode: {self.mode}")
        except Exception as exc:
            self.stats.record_fallback(path, str(exc))
            raise RuntimeError(f"Strict NVDEC ({self.mode}) failed on {path}: {exc}") from exc

    def close(self) -> None:
        self.pool.clear()
        if self.single_dec is not None:
            del self.single_dec
            self.single_dec = None
        if torch.cuda.is_available():
            torch.cuda.synchronize()


def _parse_model_spec(spec: str) -> tuple[str, int, str]:
    if ":" in spec:
        name, res_s = spec.split(":", 1)
        res = int(res_s)
        return name.strip(), res, f"{name.strip()}_r{res}"
    name = spec.strip()
    return name, 0, name


def _collect_env(precision: str, stride_sec: float, nvdec_mode: str, passes: int, warmup: int) -> dict[str, Any]:
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    vram_gb = round(torch.cuda.get_device_properties(0).total_memory / 1e9, 2) if torch.cuda.is_available() else 0.0
    cpu_model = platform.processor() or "unknown"
    try:
        if pathlib.Path("/proc/cpuinfo").exists():
            for ln in pathlib.Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="ignore").splitlines():
                if ln.startswith("model name"):
                    cpu_model = ln.split(":", 1)[1].strip()
                    break
    except Exception:
        pass
    fv_ver = "unavailable"
    try:
        import fvcore
        fv_ver = getattr(fvcore, "__version__", "installed")
    except Exception:
        pass
    return {
        "gpu": gpu_name,
        "vram_gb": vram_gb,
        "cpu_model": cpu_model,
        "cpu_count": os.cpu_count(),
        "ram_gb": round(psutil.virtual_memory().total / 1e9, 1),
        "os": platform.platform(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None,
        "nvdec_available": HAS_NVDEC,
        "nvdec_version": NVDEC_VERSION,
        "nvdec_mode": nvdec_mode,
        "torchcodec_available": HAS_TORCHCODEC,
        "passes": passes,
        "warmup": warmup,
        "precision": precision,
        "sdpa_flash_enabled": torch.backends.cuda.flash_sdp_enabled() if torch.cuda.is_available() else False,
        "sdpa_mem_efficient_enabled": torch.backends.cuda.mem_efficient_sdp_enabled() if torch.cuda.is_available() else False,
        "flops_library": f"fvcore ({fv_ver})",
        "flops_definition": "FLOPs = 2 * MACs (fvcore FlopCountAnalysis returns MACs)",
        "stride_sec": stride_sec,
    }


def _compute_macs_g(model: torch.nn.Module, t: int, h: int, w: int, device: torch.device, log: _TeeLogger) -> tuple[float | None, float | None]:
    try:
        from fvcore.nn import FlopCountAnalysis
        dummy = torch.randn(1, t, 3, h, w, device=device)
        with torch.no_grad():
            macs = FlopCountAnalysis(model, dummy).total()
        macs_g = float(macs) / 1e9
        return round(macs_g, 2), round(macs_g * 2.0, 2)
    except Exception as exc:
        log.log(f"  [WARN] fvcore MACs profiling failed: {type(exc).__name__}: {exc}")
        return None, None


def _resize_frames_gpu(frames_tchw_u8: torch.Tensor, h: int, w: int) -> torch.Tensor:
    if frames_tchw_u8.shape[-2] == h and frames_tchw_u8.shape[-1] == w:
        return frames_tchw_u8
    return F.interpolate(
        frames_tchw_u8.float(),
        size=(h, w),
        mode="bilinear",
        align_corners=False,
    )


@torch.inference_mode()
def profile_one_model(
    spec: str,
    df: pd.DataFrame,
    video_root: pathlib.Path,
    out_dir: pathlib.Path,
    nvdec_sess: SteadyStateNVDECSession,
    passes: int,
    warmup: int,
    batch_sizes: list[int],
    throughput_clips: int,
    stride_sec: float,
    use_bf16: bool,
    log: _TeeLogger,
    model_idx: int,
    total_models: int,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    m_name, res_override, tag = _parse_model_spec(spec)
    overrides: dict[str, Any] = {"model": {"grad_checkpointing": False}}
    if res_override > 0:
        overrides["model"]["resolution"] = [res_override, res_override]
    cfg = load_model_config(m_name, overrides=overrides)
    mc = cfg["model"]
    nf = int(mc["num_frames"])
    rh, rw = int(mc["resolution"][0]), int(mc["resolution"][1])
    mean = list(mc["mean"])
    std = list(mc["std"])

    clip_paths = [str(video_root / rel) for rel in df["std_rel_path"]]
    clip_ids = [str(cid) for cid in df["clip_id"]]
    folds = [int(f) for f in df["fold"]] if "fold" in df.columns else [0] * len(clip_paths)
    unique_folds = sorted(set(folds))

    log.log(
        f"=== [{model_idx}/{total_models}] PROFILING {tag} "
        f"({nf}f @ {rh}x{rw}, bf16={use_bf16}, nvdec={nvdec_sess.mode}, passes={passes}, warmup={warmup}) ==="
    )
    device = torch.device("cuda")
    wrapper = build_model(cfg).to(device).eval()
    params_m = wrapper.param_summary()["total_m"]
    macs_g, flops_g = _compute_macs_g(wrapper, nf, rh, rw, device, log)

    # Explicit GPU + NVDEC warm-up passes (untimed)
    t_w = time.perf_counter()
    for p in clip_paths[: min(warmup, len(clip_paths))]:
        raw = nvdec_sess.decode(p, nf)
        x = _resize_frames_gpu(raw, rh, rw).unsqueeze(0)
        x = preprocess_batch_gpu(x, mean, std, train=False, aug_cfg=None)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            _ = wrapper(x)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    log.log(f"  warm-up complete ({min(warmup, len(clip_paths))} clips in {time.perf_counter() - t_w:.1f}s)")

    # Reset stats after warmup so counts reflect timed evaluation only
    nvdec_sess.reset_stats()
    n_clips = len(clip_paths)
    dec_ms = np.zeros((passes, n_clips), dtype=np.float64)
    prep_ms = np.zeros((passes, n_clips), dtype=np.float64)
    inf_ms = np.zeros((passes, n_clips), dtype=np.float64)

    for pi in range(passes):
        t_pass = time.perf_counter()
        for f_id in unique_folds:
            f_idxs = [i for i, ff in enumerate(folds) if ff == f_id]
            t_f = time.perf_counter()
            for ci in f_idxs:
                cp = clip_paths[ci]
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                raw = nvdec_sess.decode(cp, nf)
                torch.cuda.synchronize()
                t1 = time.perf_counter()

                x_res = _resize_frames_gpu(raw, rh, rw).unsqueeze(0)
                x = preprocess_batch_gpu(x_res, mean, std, train=False, aug_cfg=None)
                torch.cuda.synchronize()
                t2 = time.perf_counter()

                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    _ = wrapper(x)
                torch.cuda.synchronize()
                t3 = time.perf_counter()

                dec_ms[pi, ci] = (t1 - t0) * 1000.0
                prep_ms[pi, ci] = (t2 - t1) * 1000.0
                inf_ms[pi, ci] = (t3 - t2) * 1000.0
            f_tot = dec_ms[pi, f_idxs] + prep_ms[pi, f_idxs] + inf_ms[pi, f_idxs]
            log.log(
                f"  pass {pi+1}/{passes} fold F{f_id} ({len(f_idxs)} clips, {time.perf_counter()-t_f:.1f}s): "
                f"total={f_tot.mean():.2f} ms (dec={dec_ms[pi, f_idxs].mean():.2f}, "
                f"prep={prep_ms[pi, f_idxs].mean():.2f}, inf={inf_ms[pi, f_idxs].mean():.2f})"
            )
        p_tot = dec_ms[pi] + prep_ms[pi] + inf_ms[pi]
        log.log(
            f"  pass {pi+1}/{passes} ALL ({n_clips} clips, {time.perf_counter()-t_pass:.1f}s): "
            f"mean={p_tot.mean():.2f} ms | med={np.median(p_tot):.2f} | p95={np.percentile(p_tot, 95):.2f}"
        )

    snap = nvdec_sess.stats.snapshot()
    assert snap["fallback_used"] == 0, f"{tag}: NVDEC fallbacks detected: {snap}"
    peak_vram_gb = round(torch.cuda.max_memory_allocated() / 1e9, 2)

    tot_ms = dec_ms + prep_ms + inf_ms
    clip_mean_dec = dec_ms.mean(axis=0)
    clip_mean_prep = prep_ms.mean(axis=0)
    clip_mean_inf = inf_ms.mean(axis=0)
    clip_mean_tot = tot_ms.mean(axis=0)

    per_clip_df = pd.DataFrame({
        "clip_id": clip_ids,
        "fold": folds,
        "decode_ms": clip_mean_dec,
        "prep_ms": clip_mean_prep,
        "infer_ms": clip_mean_inf,
        "total_ms": clip_mean_tot,
    })
    per_clip_df.to_csv(out_dir / f"latency_per_clip_{tag}.csv", index=False)

    summary_row = {
        "model_tag": tag,
        "model": m_name,
        "num_frames": nf,
        "resolution": f"{rh}x{rw}",
        "params_m": params_m,
        "macs_g": macs_g,
        "flops_g": flops_g,
        "peak_vram_gb": peak_vram_gb,
        "nvdec_mode": nvdec_sess.mode,
        "passes": passes,
        "num_clips": n_clips,
        "nvdec_ok": snap["nvdec_ok"],
        "nvdec_fallbacks": snap["fallback_used"],
        "mean_decode_ms": round(float(dec_ms.mean()), 3),
        "sd_decode_ms_all": round(float(dec_ms.std(ddof=1)), 3),
        "mean_prep_ms": round(float(prep_ms.mean()), 3),
        "sd_prep_ms_all": round(float(prep_ms.std(ddof=1)), 3),
        "mean_infer_ms": round(float(inf_ms.mean()), 3),
        "sd_infer_ms_all": round(float(inf_ms.std(ddof=1)), 3),
        "mean_total_ms": round(float(tot_ms.mean()), 3),
        "sd_total_ms_all": round(float(tot_ms.std(ddof=1)), 3),
        "sd_total_ms_clip_means": round(float(clip_mean_tot.std(ddof=1)), 3),
        "median_total_ms": round(float(np.median(tot_ms)), 3),
        "p95_total_ms": round(float(np.percentile(tot_ms, 95)), 3),
        "decode_share_pct": round(float(dec_ms.mean() / tot_ms.mean() * 100.0), 1),
        "prep_share_pct": round(float(prep_ms.mean() / tot_ms.mean() * 100.0), 1),
        "infer_share_pct": round(float(inf_ms.mean() / tot_ms.mean() * 100.0), 1),
    }

    # Multi-stream throughput sweep using the SAME steady-state NVDEC session
    sub_paths = clip_paths[: min(throughput_clips, len(clip_paths))]
    tp_rows: list[dict[str, Any]] = []
    for bs in batch_sizes:
        torch.cuda.empty_cache()
        try:
            w_batch = sub_paths[: min(bs, len(sub_paths))]
            xs = [_resize_frames_gpu(nvdec_sess.decode(cp, nf), rh, rw) for cp in w_batch]
            xb = preprocess_batch_gpu(torch.stack(xs, dim=0), mean, std, train=False, aug_cfg=None)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                _ = wrapper(xb)
            torch.cuda.synchronize()

            t0 = time.perf_counter()
            done = 0
            for start in range(0, len(sub_paths), bs):
                chunk = sub_paths[start : start + bs]
                xs = [_resize_frames_gpu(nvdec_sess.decode(cp, nf), rh, rw) for cp in chunk]
                xb = preprocess_batch_gpu(torch.stack(xs, dim=0), mean, std, train=False, aug_cfg=None)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    _ = wrapper(xb)
                done += len(chunk)
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - t0
            cps = done / elapsed
            tp_rows.append({
                "model_tag": tag,
                "nvdec_mode": nvdec_sess.mode,
                "batch_size": bs,
                "num_clips": done,
                "elapsed_sec": round(elapsed, 3),
                "clips_per_sec": round(cps, 3),
                "concurrent_streams_3s": round(cps * stride_sec, 2),
                "status": "OK",
            })
            log.log(f"  throughput bs={bs:2d}: {cps:.2f} clips/s | {cps * stride_sec:.1f} streams (@ {stride_sec}s stride)")
        except torch.cuda.OutOfMemoryError:
            tp_rows.append({
                "model_tag": tag,
                "nvdec_mode": nvdec_sess.mode,
                "batch_size": bs,
                "num_clips": 0,
                "elapsed_sec": None,
                "clips_per_sec": None,
                "concurrent_streams_3s": None,
                "status": "OOM",
            })
            log.log(f"  throughput bs={bs:2d}: OOM")
        finally:
            torch.cuda.empty_cache()

    del wrapper
    torch.cuda.empty_cache()
    return summary_row, tp_rows


def main() -> int:
    warnings.filterwarnings("ignore", category=FutureWarning)
    warnings.filterwarnings("ignore", category=UserWarning)

    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default=",".join(DEFAULT_MODELS))
    ap.add_argument("--manifest", type=pathlib.Path, default=ROOT / "data_v2" / "manifests" / "scad_5fold.csv")
    ap.add_argument("--video-root", type=pathlib.Path, default=ROOT / "data_v2" / "scad_h264")
    ap.add_argument("--out-dir", type=pathlib.Path, default=ROOT / "artifacts_v2" / "latency")
    ap.add_argument(
        "--nvdec-mode",
        choices=["persistent_pool", "persistent_single", "torchcodec", "simple"],
        default="persistent_pool",
    )
    ap.add_argument("--passes", type=int, default=1)
    ap.add_argument("--warmup", type=int, default=16)
    ap.add_argument("--batch-sizes", default="1,4,8,16")
    ap.add_argument("--throughput-clips", type=int, default=128)
    ap.add_argument("--stride-sec", type=float, default=3.0)
    ap.add_argument("--limit-clips", type=int, default=0, help="Debug only: cap clip count (0 = all)")
    ap.add_argument("--log-file", type=pathlib.Path, default=None)
    ap.add_argument("--fp16", action="store_true")
    args = ap.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for Phase 4 NVDEC latency profiling.")
    if args.nvdec_mode != "torchcodec" and not HAS_NVDEC:
        raise RuntimeError(f"PyNvVideoCodec NVDEC required for nvdec_mode={args.nvdec_mode}.")
    if args.nvdec_mode == "torchcodec" and not HAS_TORCHCODEC:
        raise RuntimeError("torchcodec is not installed for nvdec_mode=torchcodec.")

    log = _TeeLogger(args.log_file)
    try:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        use_bf16 = not args.fp16
        env = _collect_env("fp16" if args.fp16 else "bf16", args.stride_sec, args.nvdec_mode, args.passes, args.warmup)
        (args.out_dir / "latency_env.json").write_text(json.dumps(env, indent=2), encoding="utf-8")
        log.log(f"ENV: {json.dumps(env)}")

        df = pd.read_csv(args.manifest).sort_values(["fold", "clip_id"] if "fold" in pd.read_csv(args.manifest, nrows=0).columns else ["clip_id"]).reset_index(drop=True)
        if args.limit_clips > 0:
            df = df.head(args.limit_clips).copy()
        batch_sizes = [int(x.strip()) for x in args.batch_sizes.split(",") if x.strip()]
        specs = [s.strip() for s in args.models.split(",") if s.strip()]

        nvdec_sess = SteadyStateNVDECSession(mode=args.nvdec_mode, gpu_id=0)
        try:
            all_paths = [str(args.video_root / rel) for rel in df["std_rel_path"]]
            nvdec_sess.prewarm_pool(all_paths, log=log)

            summary_rows: list[dict[str, Any]] = []
            tp_all: list[dict[str, Any]] = []
            for idx, spec in enumerate(specs, start=1):
                srow, trows = profile_one_model(
                    spec=spec,
                    df=df,
                    video_root=args.video_root,
                    out_dir=args.out_dir,
                    nvdec_sess=nvdec_sess,
                    passes=args.passes,
                    warmup=args.warmup,
                    batch_sizes=batch_sizes,
                    throughput_clips=args.throughput_clips,
                    stride_sec=args.stride_sec,
                    use_bf16=use_bf16,
                    log=log,
                    model_idx=idx,
                    total_models=len(specs),
                )
                summary_rows.append(srow)
                tp_all.extend(trows)
                pd.DataFrame(summary_rows).to_csv(args.out_dir / "latency_summary.csv", index=False)
                pd.DataFrame(tp_all).to_csv(args.out_dir / "throughput_multistream.csv", index=False)
        finally:
            nvdec_sess.close()

        log.log(f"DONE: Profiled {len(specs)} models ({args.nvdec_mode}, passes={args.passes}) -> {args.out_dir}")
    finally:
        log.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
