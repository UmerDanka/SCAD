#!/usr/bin/env python3
"""Evaluate a saved SAVER v2 checkpoint (best.pt) on SCAD val & test folds."""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time
import warnings

import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from saver.config import load_model_config
from saver.dataset import build_scad_dataset, preload_clips_to_ram
from saver.models import build_model
from saver.trainer import evaluate_loader, save_preds_csv
from saver.video_io import DecodeStats


def main() -> int:
    warnings.filterwarnings("ignore", category=FutureWarning)
    warnings.filterwarnings("ignore", category=UserWarning)

    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--ckpt", type=pathlib.Path, required=True)
    ap.add_argument("--manifest", type=pathlib.Path, required=True)
    ap.add_argument("--video-root", type=pathlib.Path, required=True)
    ap.add_argument("--out-dir", type=pathlib.Path, required=True)
    ap.add_argument("--resolution", type=int, default=0)
    ap.add_argument("--static-middle", action="store_true")
    ap.add_argument("--preload-workers", type=int, default=4)
    args = ap.parse_args()

    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    if (out / "preds_test.csv").exists() and (out / "summary.json").exists():
        print(f"[SKIP] Already evaluated: {out}", flush=True)
        return 0

    if not args.ckpt.exists():
        raise FileNotFoundError(f"Checkpoint not found: {args.ckpt}")

    overrides = None
    if args.resolution > 0:
        overrides = {"model": {"resolution": [args.resolution, args.resolution]}}
    cfg = load_model_config(args.model, overrides=overrides)
    m_cfg = cfg["model"]
    t_cfg = cfg["training"]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = (t_cfg["precision"] == "bf16" and device.type == "cuda")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True

    t0 = time.time()
    stats = DecodeStats()
    mf_df = pd.read_csv(args.manifest)
    t_rc = time.time()
    clip_cache = preload_clips_to_ram(
        manifest_df=mf_df,
        video_root=args.video_root,
        path_col="std_rel_path",
        id_col="clip_id",
        num_frames=int(m_cfg["num_frames"]),
        resolution=(int(m_cfg["resolution"][0]), int(m_cfg["resolution"][1])),
        static_middle=args.static_middle,
        max_workers=args.preload_workers,
        stats=stats,
    )
    ram_cache_sec = round(time.time() - t_rc, 2)

    val_ds = build_scad_dataset(
        args.manifest, args.video_root, args.fold, "val", cfg,
        decode_device=str(device), static_middle=args.static_middle, stats=stats, ram_cache=clip_cache,
    )
    test_ds = build_scad_dataset(
        args.manifest, args.video_root, args.fold, "test", cfg,
        decode_device=str(device), static_middle=args.static_middle, stats=stats, ram_cache=clip_cache,
    )
    m_bs = int(m_cfg["micro_batch_size"])
    pin = (device.type == "cuda")
    val_loader = DataLoader(val_ds, batch_size=m_bs, shuffle=False, num_workers=0, pin_memory=pin)
    test_loader = DataLoader(test_ds, batch_size=m_bs, shuffle=False, num_workers=0, pin_memory=pin)

    model = build_model(cfg).to(device)
    model.load_state_dict(torch.load(args.ckpt, map_location=device, weights_only=True))
    criterion = nn.CrossEntropyLoss()
    mean = list(m_cfg["mean"])
    std = list(m_cfg["std"])

    val_loss, val_m, val_rows = evaluate_loader(model, val_loader, criterion, device, use_bf16, mean=mean, std=std)
    test_loss, test_m, test_rows = evaluate_loader(model, test_loader, criterion, device, use_bf16, mean=mean, std=std)
    save_preds_csv(out / "preds_val.csv", val_rows)
    save_preds_csv(out / "preds_test.csv", test_rows)

    summary = {
        "model": m_cfg["name"],
        "fold": args.fold,
        "seed": args.seed,
        "static_middle": args.static_middle,
        "ram_cache": True,
        "ram_cache_sec": ram_cache_sec,
        "fused_adamw": False,
        "recovered_from_checkpoint": True,
        "checkpoint_path": str(args.ckpt),
        "best_epoch": -1,
        "epochs_run": -1,
        "elapsed_sec": round(time.time() - t0, 2),
        "params": model.param_summary(),
        "val_loss": round(val_loss, 6),
        "val_metrics": val_m,
        "test_loss": round(test_loss, 6),
        "test_metrics": test_m,
        "decode_stats": stats.snapshot(),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        f"[EVAL OK] {m_cfg['name']} F{args.fold} s{args.seed}: "
        f"val_f1={val_m['macro_f1']:.4f} | test_acc={test_m['accuracy']:.4f} "
        f"test_f1={test_m['macro_f1']:.4f} auc={test_m['roc_auc']:.4f} ({summary['elapsed_sec']:.1f}s)",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
