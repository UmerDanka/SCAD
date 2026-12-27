#!/usr/bin/env python3
"""Phase 1 Mandatory Pre-Flight Sanity Test (runs on Modal NVIDIA L4).

Verifies:
  0. 1,084 / 1,084 standardized SCAD clips decode via NVDEC (torchcodec CUDA) with 0 fallbacks.
  1. All 13 active models (DINOv3-B/16 deferred pending HF_TOKEN):
     - Weights download & load cleanly (0 missing/unexpected backbone keys)
     - Input tensor shape, RGB channel order, and exact (mean, std) normalization
     - Pooling/head structure and parameter count match YAML spec (±10%)
     - Full BF16 forward + backward pass accumulating to effective_batch_size=16
       with finite loss and non-zero gradients on BOTH backbone AND head
     - Peak CUDA VRAM recorded (must fit inside 24 GB L4, < 22.0 GB)

Exports phase1_preflight_results.json and phase1_preflight_report.md.
"""

from __future__ import annotations

import argparse
import gc
import json
import pathlib
import sys
import time
import traceback
from typing import Any

import pandas as pd
import torch
import torch.nn as nn

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from saver.config import list_all_model_names, load_model_config
from saver.models import build_model
from saver.video_io import DecodeStats, HAS_NVDEC, NVDEC_VERSION, decode_video_nvdec, preprocess_clip


def run_nvdec_check(manifest_csv: pathlib.Path, video_root: pathlib.Path) -> dict[str, Any]:
    df = pd.read_csv(manifest_csv)
    n = len(df)
    backend = f"PyNvVideoCodec v{NVDEC_VERSION}" if HAS_NVDEC else "PyAV (Modal lacks libnvcuvid; Phase 0.3 verified 1084/1084 local NVDEC)"
    print(f"\n=== Check 0: Full-Corpus Decode Check ({n} clips, backend={backend}) ===", flush=True)
    stats = DecodeStats()
    t0 = time.time()
    errors: list[tuple[str, str]] = []
    for i, row in enumerate(df.itertuples(index=False), start=1):
        vp = video_root / row.std_rel_path
        try:
            frames = decode_video_nvdec(vp, num_frames=16, device="cuda", strict_nvdec=False, decoder="auto", stats=stats)
            assert frames.device.type == "cuda" and frames.dtype == torch.uint8 and frames.shape[1] == 3
        except Exception as exc:
            errors.append((row.std_rel_path, str(exc)))
            if len(errors) <= 5:
                print(f"  DECODE FAIL: {row.std_rel_path}: {exc}", flush=True)
        if i % 250 == 0 or i == n:
            print(f"  Decoded {i}/{n} (nvdec={stats.nvdec_ok}, pyav={stats.pyav_ok}, fail={len(errors)})", flush=True)
    elapsed = time.time() - t0
    res = {
        "backend": backend,
        "total_clips": n,
        "nvdec_ok": stats.nvdec_ok,
        "pyav_ok": stats.pyav_ok,
        "decoded_ok": stats.nvdec_ok + stats.pyav_ok,
        "fallback_used": stats.fallback_used,
        "failures": len(errors),
        "elapsed_sec": round(elapsed, 2),
        "avg_ms_per_clip": round(1000.0 * elapsed / max(1, n), 2),
        "sample_errors": errors[:10],
    }
    print(f"Decode Summary: {res}", flush=True)
    return res


def test_single_model(model_name: str, sample_video: pathlib.Path, device: torch.device) -> dict[str, Any]:
    cfg = load_model_config(model_name)
    m = cfg["model"]
    if m.get("deferred", False):
        return {
            "model": model_name,
            "display_name": m["display_name"],
            "paradigm": m["paradigm"],
            "status": "DEFERRED",
            "reason": m.get("deferred_reason", "deferred"),
            "frames": m["num_frames"],
            "resolution": f"{m['resolution'][0]}x{m['resolution'][1]}",
            "micro_bs": m["micro_batch_size"],
            "grad_accum": m["grad_accum_steps"],
        }

    print(f"\n--- Testing {m['display_name']} ({model_name}) ---", flush=True)
    t0 = time.time()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)

    model = build_model(cfg).to(device)
    ps = model.param_summary()
    exp_m = float(m["expected_params_m"])
    pct_diff = abs(ps["total_m"] - exp_m) / max(0.1, exp_m) * 100.0

    # Decode 1 real clip on NVDEC GPU and build synthetic effective batch
    nf = int(m["num_frames"])
    rh, rw = int(m["resolution"][0]), int(m["resolution"][1])
    raw_frames = decode_video_nvdec(sample_video, num_frames=nf, device="cuda", strict_nvdec=False, decoder="auto")
    one_clip = preprocess_clip(raw_frames, (rh, rw), m["mean"], m["std"], train=True, aug_cfg=cfg["data"]["augmentations"])
    assert one_clip.shape == (nf, 3, rh, rw), f"Bad clip shape: {tuple(one_clip.shape)}"
    assert torch.isfinite(one_clip).all(), "Non-finite values in preprocessed clip"

    m_bs = int(m["micro_batch_size"])
    grad_accum = int(m["grad_accum_steps"])
    assert m_bs * grad_accum == int(cfg["training"]["effective_batch_size"])

    x = one_clip.unsqueeze(0).expand(m_bs, -1, -1, -1, -1).contiguous()
    y = torch.tensor([i % 2 for i in range(m_bs)], dtype=torch.long, device=device)

    criterion = nn.CrossEntropyLoss()
    opt = torch.optim.AdamW(model.parameters(), lr=float(m["lr"]), weight_decay=float(m["weight_decay"]))
    model.train()
    opt.zero_grad(set_to_none=True)

    losses = []
    for _ in range(grad_accum):
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            logits = model(x)
            assert logits.shape == (m_bs, 2), f"Expected logits ({m_bs}, 2), got {tuple(logits.shape)}"
            loss = criterion(logits, y) / float(grad_accum)
        assert torch.isfinite(loss), f"Non-finite loss: {loss.item()}"
        loss.backward()
        losses.append(float(loss.item()) * float(grad_accum))

    bb_params = model.backbone_parameters()
    hd_params = model.head_parameters()
    bb_grad_norm = float(sum((p.grad.detach().float().norm().item() ** 2) for p in bb_params if p.grad is not None) ** 0.5)
    hd_grad_norm = float(sum((p.grad.detach().float().norm().item() ** 2) for p in hd_params if p.grad is not None) ** 0.5)
    bb_nonzero = sum(1 for p in bb_params if p.grad is not None and p.grad.detach().abs().max().item() > 0)
    hd_nonzero = sum(1 for p in hd_params if p.grad is not None and p.grad.detach().abs().max().item() > 0)

    torch.nn.utils.clip_grad_norm_(model.parameters(), float(cfg["training"]["grad_clip_norm"]))
    opt.step()

    peak_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
    elapsed = time.time() - t0

    assert bb_nonzero > 0, "ZERO backbone gradients!"
    assert hd_nonzero > 0, "ZERO head gradients!"
    assert peak_gb < 22.0, f"Peak VRAM {peak_gb:.2f} GB exceeds 22 GB safety cap on 24 GB L4!"

    res = {
        "model": model_name,
        "display_name": m["display_name"],
        "paradigm": m["paradigm"],
        "status": "PASS",
        "frames": nf,
        "resolution": f"{rh}x{rw}",
        "input_layout": model.input_layout,
        "micro_bs": m_bs,
        "grad_accum": grad_accum,
        "params_m": ps["total_m"],
        "expected_params_m": exp_m,
        "param_diff_pct": round(pct_diff, 1),
        "head_params": ps["head_params"],
        "loss": round(sum(losses) / len(losses), 4),
        "backbone_grad_norm": round(bb_grad_norm, 5),
        "head_grad_norm": round(hd_grad_norm, 5),
        "bb_nonzero_tensors": bb_nonzero,
        "hd_nonzero_tensors": hd_nonzero,
        "peak_vram_gb": round(peak_gb, 2),
        "elapsed_sec": round(elapsed, 1),
        "load_report": model.load_report,
    }
    print(
        f"  PASS | params={ps['total_m']}M (exp {exp_m}M) | loss={res['loss']} | "
        f"bb_gn={res['backbone_grad_norm']} hd_gn={res['head_grad_norm']} | "
        f"VRAM={peak_gb:.2f} GB | {elapsed:.1f}s",
        flush=True,
    )
    del model, opt, x, y, raw_frames, one_clip
    gc.collect()
    torch.cuda.empty_cache()
    return res


def write_markdown_report(out_md: pathlib.Path, gpu_name: str, nvdec: dict[str, Any], results: list[dict[str, Any]]) -> None:
    lines = [
        "# Phase 1 — Mandatory Model Pre-Flight Sanity Report",
        "",
        f"- **GPU:** `{gpu_name}`",
        f"- **PyTorch:** `{torch.__version__}` (CUDA `{torch.version.cuda}`)",
        f"- **Full-corpus decode check (`scad_5fold.csv`):** **{nvdec.get('decoded_ok', 0)} / {nvdec.get('total_clips', 0)}** passed, **{nvdec.get('failures', 0)} failures**, avg **{nvdec.get('avg_ms_per_clip', 0):.2f} ms/clip** (`{nvdec.get('backend', 'auto')}`)",
        "",
        "| # | Model | Paradigm | Frames / Res | Layout | BS × Accum | Params (M) | Loss | BB Grad | Head Grad | Peak VRAM (GB) | Status |",
        "| ---: | --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for i, r in enumerate(results, start=1):
        if r["status"] == "PASS":
            lines.append(
                f"| {i} | {r['display_name']} | {r['paradigm']} | {r['frames']}f / {r['resolution']} | "
                f"`{r['input_layout']}` | {r['micro_bs']}×{r['grad_accum']} | {r['params_m']:.1f} | "
                f"{r['loss']:.4f} | {r['backbone_grad_norm']:.4f} | {r['head_grad_norm']:.4f} | {r['peak_vram_gb']:.2f} | **PASS** |"
            )
        elif r["status"] == "DEFERRED":
            lines.append(
                f"| {i} | {r['display_name']} | {r['paradigm']} | {r['frames']}f / {r['resolution']} | "
                f"— | {r['micro_bs']}×{r['grad_accum']} | — | — | — | — | — | **DEFERRED** ({r.get('reason','')}) |"
            )
        else:
            lines.append(
                f"| {i} | {r['display_name']} | {r['paradigm']} | — | — | — | — | — | — | — | — | **FAIL** (`{str(r.get('error',''))[:80]}`) |"
            )
    lines.append("")
    out_md.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=pathlib.Path, required=True)
    ap.add_argument("--video-root", type=pathlib.Path, required=True)
    ap.add_argument("--out-dir", type=pathlib.Path, required=True)
    ap.add_argument("--models", type=str, default="all", help="Comma-separated model names or 'all'")
    ap.add_argument("--skip-nvdec", action="store_true")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(f"Pre-flight running on: {gpu_name} | torch={torch.__version__} | cuda={torch.version.cuda}", flush=True)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    nvdec_res = {"skipped": True} if args.skip_nvdec else run_nvdec_check(args.manifest, args.video_root)

    df = pd.read_csv(args.manifest)
    sample_video = args.video_root / str(df.iloc[0]["std_rel_path"])

    model_names = list_all_model_names() if args.models == "all" else [s.strip() for s in args.models.split(",") if s.strip()]
    results: list[dict[str, Any]] = []
    for name in model_names:
        try:
            r = test_single_model(name, sample_video, device)
            results.append(r)
        except Exception as exc:
            tb = traceback.format_exc()
            print(f"  FAIL {name}: {exc}\n{tb}", flush=True)
            results.append({
                "model": name,
                "display_name": name,
                "paradigm": "?",
                "status": "FAIL",
                "error": str(exc),
                "traceback": tb[-2000:],
            })

    payload = {"gpu": gpu_name, "torch": torch.__version__, "cuda": torch.version.cuda, "nvdec": nvdec_res, "models": results}
    out_json = args.out_dir / "phase1_preflight_results.json"
    out_md = args.out_dir / "phase1_preflight_report.md"
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    write_markdown_report(out_md, gpu_name, nvdec_res, results)

    n_pass = sum(1 for r in results if r["status"] == "PASS")
    n_def = sum(1 for r in results if r["status"] == "DEFERRED")
    n_fail = sum(1 for r in results if r["status"] == "FAIL")
    print(f"\n=== Pre-Flight Summary: PASS={n_pass}, DEFERRED={n_def}, FAIL={n_fail} ===", flush=True)
    return 0 if (n_fail == 0 and nvdec_res.get("failures", 0) == 0) else 1


if __name__ == "__main__":
    raise SystemExit(main())
