#!/usr/bin/env python3
"""Platform-agnostic CLI for 5-fold SCAD video encoder training.

Wraps `saver.config.load_model_config` and `saver.trainer.train_scad_fold` so
any configured encoder in `configs/models/` can be trained locally or on a
single GPU node without cloud-specific orchestration scripts.
"""

from __future__ import annotations

import argparse
import pathlib
import sys

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from saver.config import list_all_model_names, load_model_config  # noqa: E402
from saver.trainer import train_scad_fold  # noqa: E402


def _run_tag(model_name: str, fold: int, seed: int, resolution: int, static_middle: bool) -> str:
    tag = f"{model_name}_f{fold}_s{seed}"
    if resolution > 0:
        tag += f"_r{resolution}"
    if static_middle:
        tag += "_static"
    return tag


def main() -> int:
    available = list_all_model_names()
    ap = argparse.ArgumentParser(description="Train a configured video encoder on SCAD folds.")
    ap.add_argument("--model", required=True, choices=available, help="Model config stem in configs/models/.")
    ap.add_argument("--folds", default="0,1,2,3,4", help="Comma-separated fold indices (default: 0,1,2,3,4).")
    ap.add_argument("--seed", type=int, default=42, help="Random seed (default: 42).")
    ap.add_argument("--resolution", type=int, default=0, help="Optional spatial resolution override (0 = config default).")
    ap.add_argument("--static-middle", action="store_true", help="Repeat the middle frame across all temporal slots.")
    ap.add_argument("--manifest", default="data_v2/manifests/scad_5fold.csv", help="Path to SCAD CV manifest CSV.")
    ap.add_argument("--video-root", default="data_v2/scad_h264", help="Directory containing standardized SCAD clips.")
    ap.add_argument("--out-root", default="runs_v2", help="Root directory for per-run outputs.")
    ap.add_argument("--no-ram-cache", action="store_true", help="Disable in-RAM clip preloading.")
    ap.add_argument("--preload-workers", type=int, default=8, help="Worker threads for RAM preloading (default: 8).")
    args = ap.parse_args()

    overrides = {"model": {"img_size": int(args.resolution)}} if args.resolution > 0 else None
    cfg = load_model_config(args.model, overrides=overrides)
    folds = [int(x.strip()) for x in args.folds.split(",") if x.strip()]

    for fold in folds:
        tag = _run_tag(args.model, fold, args.seed, args.resolution, args.static_middle)
        out_dir = pathlib.Path(args.out_root) / tag
        print(f"=== Training {tag} -> {out_dir} ===", flush=True)
        summary = train_scad_fold(
            cfg=cfg,
            manifest_csv=args.manifest,
            video_root=args.video_root,
            fold=fold,
            seed=args.seed,
            out_dir=out_dir,
            static_middle=args.static_middle,
            ram_cache=not args.no_ram_cache,
            preload_workers=args.preload_workers,
        )
        tm = summary.get("test_metrics", {})
        print(
            f"[DONE] {tag} | acc={tm.get('acc', 0.0) * 100:.2f}% "
            f"| macro_f1={tm.get('macro_f1', 0.0) * 100:.2f}% "
            f"| roc_auc={tm.get('roc_auc', 0.0):.4f}",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
