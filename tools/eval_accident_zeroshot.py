#!/usr/bin/env python3
"""Phase 3.1 — Zero-Shot Deduplicated ACCIDENT Benchmark (2,551 clean 4.0s windows).

Evaluates 5-fold checkpoints of selected SCAD models strictly zero-shot (zero
training on ACCIDENT). Groups models by (num_frames, H, W) and decodes clips
once per chunk (ThreadPoolExecutor PyAV -> uint8 CPU RAM < 1.8 GB) so multiple
models & folds reuse identical decoded tensors.

Resumable per (model, fold) checkpoint: writes raw clip-level CSV immediately.
Outputs:
  - artifacts_v2/accident_zeroshot/preds_<model>_f<k>.csv
  - artifacts_v2/accident_zeroshot/accident_overall.{csv,md}
  - artifacts_v2/accident_zeroshot/accident_by_collision_type.{csv,md}
  - artifacts_v2/accident_zeroshot/accident_threshold_sweep.{csv,md}
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import gc
import json
import pathlib
import sys
import time
import warnings
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    matthews_corrcoef,
    roc_auc_score,
    roc_curve,
)

ROOT = pathlib.Path(__file__).resolve().parent.parent
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from saver.config import load_model_config  # noqa: E402
from saver.models import build_model  # noqa: E402
from saver.video_io import decode_video_nvdec, preprocess_batch_gpu  # noqa: E402

DEFAULT_MODELS = ["videomae_v2_s", "videomae_v2_b", "internvideo_next_l", "vjepa2_1_l"]
DEFAULT_BS = {
    "videomae_v2_s": 8,
    "videomae_v2_b": 8,
    "internvideo_next_l": 2,
    "internvideo_next_b": 4,
    "vjepa2_1_l": 1,
    "vjepa2_1_b": 2,
    "vjepa2_l": 2,
    "videomae_v1_l": 2,
    "mvitv2_s": 4,
    "internvideo2_s": 8,
    "slowfast_r50": 4,
    "x3d_s": 8,
}


def _decode_one_u8(path: str, nf: int, rh: int, rw: int) -> torch.Tensor:
    raw = decode_video_nvdec(path, num_frames=nf, device="cpu", static_middle=False, decoder="pyav")
    if raw.shape[-2] != rh or raw.shape[-1] != rw:
        res = F.interpolate(raw.float(), size=(rh, rw), mode="bilinear", align_corners=False)
        raw = res.clamp(0.0, 255.0).to(torch.uint8)
    return raw


def _decode_chunk(paths: list[str], nf: int, rh: int, rw: int, workers: int) -> torch.Tensor:
    out: list[torch.Tensor | None] = [None] * len(paths)
    with cf.ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(_decode_one_u8, p, nf, rh, rw): i for i, p in enumerate(paths)}
        for fut in cf.as_completed(futs):
            out[futs[fut]] = fut.result()
    return torch.stack([t for t in out if t is not None], dim=0)


def _compute_binary_metrics(y: np.ndarray, p: np.ndarray, thr: float = 0.5) -> dict[str, float]:
    pred = (p >= thr).astype(int)
    acc = float(accuracy_score(y, pred)) * 100.0
    macro_f1 = float(f1_score(y, pred, average="macro", zero_division=0)) * 100.0
    imp_f1 = float(f1_score(y, pred, pos_label=1, zero_division=0)) * 100.0
    tp = int(((pred == 1) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    rec = tp / (tp + fn) * 100.0 if (tp + fn) > 0 else 0.0
    prec = tp / (tp + fp) * 100.0 if (tp + fp) > 0 else 0.0
    spec = tn / (tn + fp) * 100.0 if (tn + fp) > 0 else 0.0
    mcc = float(matthews_corrcoef(y, pred)) if len(np.unique(y)) > 1 else 0.0
    auc = float(roc_auc_score(y, p)) if len(np.unique(y)) > 1 else 0.0
    ap = float(average_precision_score(y, p)) if len(np.unique(y)) > 1 else 0.0
    return {
        "accuracy": acc,
        "macro_f1": macro_f1,
        "impact_f1": imp_f1,
        "impact_recall": rec,
        "impact_precision": prec,
        "specificity": spec,
        "mcc": mcc,
        "roc_auc": auc,
        "pr_auc": ap,
    }


def _threshold_sweep_fold(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    fpr, tpr, thrs = roc_curve(y, p)
    spec = 1.0 - fpr
    def _rec_at_spec(target_spec: float) -> tuple[float, float]:
        idx = np.where(spec >= target_spec)[0]
        if len(idx) == 0:
            return 0.0, 1.0
        best_i = idx[np.argmax(tpr[idx])]
        return float(tpr[best_i] * 100.0), float(thrs[best_i])
    r85, t85 = _rec_at_spec(0.85)
    r90, t90 = _rec_at_spec(0.90)
    j_idx = int(np.argmax(tpr - fpr))
    youden_thr = float(thrs[j_idx])
    youden_rec = float(tpr[j_idx] * 100.0)
    youden_spec = float(spec[j_idx] * 100.0)
    youden_acc = float(accuracy_score(y, (p >= youden_thr).astype(int)) * 100.0)

    cand_t = np.linspace(0.01, 0.99, 197)
    best_f1, best_ft = -1.0, 0.5
    for t in cand_t:
        f1 = float(f1_score(y, (p >= t).astype(int), average="macro", zero_division=0))
        if f1 > best_f1:
            best_f1, best_ft = f1, float(t)
    return {
        "rec_at_spec85": r85, "thr_spec85": t85,
        "rec_at_spec90": r90, "thr_spec90": t90,
        "youden_thr": youden_thr, "youden_rec": youden_rec, "youden_spec": youden_spec, "youden_acc": youden_acc,
        "oracle_f1_thr": best_ft, "oracle_macro_f1": best_f1 * 100.0,
    }


def _agg_mean_sd(rows: list[dict[str, Any]], keys: list[str]) -> dict[str, float]:
    out: dict[str, float] = {}
    ddof = 1 if len(rows) > 1 else 0
    for k in keys:
        vals = np.array([float(r[k]) for r in rows], dtype=np.float64)
        out[f"{k}_mean"] = round(float(vals.mean()), 4 if ("auc" in k or k == "mcc" or "thr" in k) else 2)
        out[f"{k}_sd"] = round(float(vals.std(ddof=ddof)), 4 if ("auc" in k or k == "mcc" or "thr" in k) else 2)
    return out


def _aggregate_reports(out_dir: pathlib.Path, models: list[str], n_expected: int) -> None:
    overall_rows: list[dict[str, Any]] = []
    ctype_rows: list[dict[str, Any]] = []
    thr_rows: list[dict[str, Any]] = []

    m_keys = ["accuracy", "impact_recall", "impact_precision", "impact_f1", "specificity", "macro_f1", "roc_auc", "pr_auc", "mcc"]
    t_keys = ["rec_at_spec85", "thr_spec85", "rec_at_spec90", "thr_spec90", "youden_rec", "youden_spec", "youden_acc", "youden_thr", "oracle_macro_f1", "oracle_f1_thr"]

    for m in models:
        fold_dfs = []
        for f in range(5):
            p = out_dir / f"preds_{m}_f{f}.csv"
            if p.exists():
                df = pd.read_csv(p)
                if len(df) == n_expected:
                    fold_dfs.append((f, df))
        if not fold_dfs:
            continue

        # 1. Overall, IID test, Geo-OOD test
        for subset_name, fn in [
            ("all", lambda d: d),
            ("iid_test", lambda d: d[d["split_in_distribution"] == "test"]),
            ("geo_ood_test", lambda d: d[d["split_geo_aware"] == "test"]),
        ]:
            per_f = [_compute_binary_metrics(fn(d)["label_int"].values, fn(d)["prob_accident"].values) for _, d in fold_dfs]
            row = {"model": m, "subset": subset_name, "folds": len(fold_dfs), "n_clips": len(fn(fold_dfs[0][1]))}
            row.update(_agg_mean_sd(per_f, m_keys))
            overall_rows.append(row)

        # 2. Collision types
        ctypes = sorted(fold_dfs[0][1]["collision_type"].dropna().unique())
        for ct in ctypes:
            per_f = []
            n_ct = 0
            for _, d in fold_dfs:
                sub = d[d["collision_type"] == ct]
                n_ct = len(sub)
                per_f.append(_compute_binary_metrics(sub["label_int"].values, sub["prob_accident"].values))
            row = {"model": m, "collision_type": ct, "folds": len(fold_dfs), "n_clips": n_ct}
            row.update(_agg_mean_sd(per_f, ["accuracy", "impact_recall", "specificity", "roc_auc", "pr_auc"]))
            ctype_rows.append(row)

        # 3. Threshold sweep (on all 2,551 windows)
        per_t = [_threshold_sweep_fold(d["label_int"].values, d["prob_accident"].values) for _, d in fold_dfs]
        trow = {"model": m, "folds": len(fold_dfs), "n_clips": n_expected}
        trow.update(_agg_mean_sd(per_t, t_keys))
        thr_rows.append(trow)

    if overall_rows:
        pd.DataFrame(overall_rows).to_csv(out_dir / "accident_overall.csv", index=False)
        md = [
            "# Phase 3.1 — Zero-Shot Deduplicated ACCIDENT Transfer (5-Fold Mean ± SD)",
            "",
            "| Model | Subset | Folds | N | Acc (%) | Impact Recall | Spec | Impact F1 | Macro-F1 | ROC-AUC | PR-AUC | MCC |",
            "| --- | --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
        for r in overall_rows:
            md.append(
                f"| `{r['model']}` | {r['subset']} | {r['folds']}/5 | {r['n_clips']} | "
                f"{r['accuracy_mean']:.2f}±{r['accuracy_sd']:.2f} | "
                f"{r['impact_recall_mean']:.2f}±{r['impact_recall_sd']:.2f} | "
                f"{r['specificity_mean']:.2f}±{r['specificity_sd']:.2f} | "
                f"{r['impact_f1_mean']:.2f}±{r['impact_f1_sd']:.2f} | "
                f"{r['macro_f1_mean']:.2f}±{r['macro_f1_sd']:.2f} | "
                f"{r['roc_auc_mean']:.4f}±{r['roc_auc_sd']:.4f} | "
                f"{r['pr_auc_mean']:.4f}±{r['pr_auc_sd']:.4f} | "
                f"{r['mcc_mean']:.4f}±{r['mcc_sd']:.4f} |"
            )
        (out_dir / "accident_overall.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    if ctype_rows:
        pd.DataFrame(ctype_rows).to_csv(out_dir / "accident_by_collision_type.csv", index=False)
        md = [
            "# Phase 3.1 — Zero-Shot ACCIDENT by Collision Category (5-Fold Mean ± SD)",
            "",
            "| Model | Category | N | Acc (%) | Impact Recall | Spec | ROC-AUC | PR-AUC |",
            "| --- | --- | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
        for r in ctype_rows:
            md.append(
                f"| `{r['model']}` | {r['collision_type']} | {r['n_clips']} | "
                f"{r['accuracy_mean']:.2f}±{r['accuracy_sd']:.2f} | "
                f"{r['impact_recall_mean']:.2f}±{r['impact_recall_sd']:.2f} | "
                f"{r['specificity_mean']:.2f}±{r['specificity_sd']:.2f} | "
                f"{r['roc_auc_mean']:.4f}±{r['roc_auc_sd']:.4f} | "
                f"{r['pr_auc_mean']:.4f}±{r['pr_auc_sd']:.4f} |"
            )
        (out_dir / "accident_by_collision_type.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    if thr_rows:
        pd.DataFrame(thr_rows).to_csv(out_dir / "accident_threshold_sweep.csv", index=False)
        md = [
            "# Phase 3.1 — Zero-Shot ACCIDENT Threshold-Sensitivity Sweep (5-Fold Mean ± SD)",
            "",
            "| Model | Recall @ 85% Spec | Recall @ 90% Spec | Youden Acc (Rec / Spec @ τ) | Oracle Macro-F1 @ τ |",
            "| --- | :---: | :---: | :---: | :---: |",
        ]
        for r in thr_rows:
            md.append(
                f"| `{r['model']}` | {r['rec_at_spec85_mean']:.2f}±{r['rec_at_spec85_sd']:.2f}% | "
                f"{r['rec_at_spec90_mean']:.2f}±{r['rec_at_spec90_sd']:.2f}% | "
                f"{r['youden_acc_mean']:.2f}% ({r['youden_rec_mean']:.1f}/{r['youden_spec_mean']:.1f} @ {r['youden_thr_mean']:.2f}) | "
                f"{r['oracle_macro_f1_mean']:.2f}±{r['oracle_macro_f1_sd']:.2f}% (@ {r['oracle_f1_thr_mean']:.2f}) |"
            )
        (out_dir / "accident_threshold_sweep.md").write_text("\n".join(md) + "\n", encoding="utf-8")


@torch.inference_mode()
def main() -> int:
    warnings.filterwarnings("ignore", category=FutureWarning)
    warnings.filterwarnings("ignore", category=UserWarning)

    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default=",".join(DEFAULT_MODELS))
    ap.add_argument("--folds", default="0,1,2,3,4")
    ap.add_argument("--manifest", type=pathlib.Path, default=ROOT / "data_v2" / "manifests" / "accident_zeroshot.csv")
    ap.add_argument("--video-root", type=pathlib.Path, default=ROOT / "data_v2" / "accident_clips")
    ap.add_argument("--runs-dir", type=pathlib.Path, default=ROOT / "runs_v2")
    ap.add_argument("--out-dir", type=pathlib.Path, default=ROOT / "artifacts_v2" / "accident_zeroshot")
    ap.add_argument("--chunk-size", type=int, default=256)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--fp16", action="store_true")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.float16 if args.fp16 else torch.bfloat16

    mf = pd.read_csv(args.manifest).reset_index(drop=True)
    n_clips = len(mf)
    paths = [str(args.video_root / r) for r in mf["rel_path"]]
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    folds = [int(x.strip()) for x in args.folds.split(",") if x.strip()]

    # Group pending (model, fold) jobs by (num_frames, H, W) for single-decode chunk reuse
    groups: dict[tuple[int, int, int], list[tuple[str, int, dict[str, Any]]]] = {}
    for m in models:
        cfg = load_model_config(m, overrides={"model": {"grad_checkpointing": False}})
        mc = cfg["model"]
        key = (int(mc["num_frames"]), int(mc["resolution"][0]), int(mc["resolution"][1]))
        for f in folds:
            out_csv = args.out_dir / f"preds_{m}_f{f}.csv"
            if out_csv.exists() and len(pd.read_csv(out_csv)) == n_clips:
                print(f"[SKIP] {out_csv.name} already complete ({n_clips} rows)", flush=True)
                continue
            ckpt = args.runs_dir / f"{m}_f{f}_s42" / "best.pt"
            if not ckpt.exists():
                print(f"[WARN] Missing checkpoint {ckpt}, skipping.", flush=True)
                continue
            groups.setdefault(key, []).append((m, f, cfg))

    if not groups:
        print("All requested checkpoints already evaluated! Rebuilding summaries...", flush=True)
        _aggregate_reports(args.out_dir, models, n_clips)
        return 0

    for (nf, rh, rw), jobs in groups.items():
        print(f"\n=== GROUP {nf}f @ {rh}x{rw} ({len(jobs)} checkpoints, {n_clips} clips) ===", flush=True)
        # Pre-allocate per-job result arrays
        probs_map: dict[tuple[str, int], np.ndarray] = {(m, f): np.zeros(n_clips, dtype=np.float32) for m, f, _ in jobs}
        l0_map: dict[tuple[str, int], np.ndarray] = {(m, f): np.zeros(n_clips, dtype=np.float32) for m, f, _ in jobs}
        l1_map: dict[tuple[str, int], np.ndarray] = {(m, f): np.zeros(n_clips, dtype=np.float32) for m, f, _ in jobs}

        # Build one wrapper per unique model name in group and swap fold state_dicts
        by_model: dict[str, list[tuple[int, dict[str, Any]]]] = {}
        for m, f, cfg in jobs:
            by_model.setdefault(m, []).append((f, cfg))

        wrappers: dict[str, torch.nn.Module] = {}
        for m, f_list in by_model.items():
            cfg = f_list[0][1]
            wrappers[m] = build_model(cfg).to(device).eval()

        t_all = time.perf_counter()
        for start in range(0, n_clips, args.chunk_size):
            end = min(start + args.chunk_size, n_clips)
            tc = time.perf_counter()
            chunk_u8 = _decode_chunk(paths[start:end], nf, rh, rw, args.workers)
            dec_s = time.perf_counter() - tc

            ti = time.perf_counter()
            for m, f_list in by_model.items():
                w = wrappers[m]
                mc = f_list[0][1]["model"]
                mean, std = list(mc["mean"]), list(mc["std"])
                bs = DEFAULT_BS.get(m, 2)
                for f, _ in f_list:
                    ckpt_path = args.runs_dir / f"{m}_f{f}_s42" / "best.pt"
                    sd = torch.load(ckpt_path, map_location="cpu", weights_only=False)
                    if isinstance(sd, dict) and "model_state_dict" in sd:
                        sd = sd["model_state_dict"]
                    elif isinstance(sd, dict) and "state_dict" in sd:
                        sd = sd["state_dict"]
                    w.load_state_dict(sd, strict=True)
                    w.eval()

                    for b0 in range(0, end - start, bs):
                        b1 = min(b0 + bs, end - start)
                        xb = chunk_u8[b0:b1].to(device, non_blocking=True)
                        xb = preprocess_batch_gpu(xb, mean, std, train=False, aug_cfg=None)
                        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                            logits = w(xb)
                        lf = logits.float()
                        pr = torch.softmax(lf, dim=-1)[:, 1].cpu().numpy()
                        lnp = lf.cpu().numpy()
                        probs_map[(m, f)][start + b0 : start + b1] = pr
                        l0_map[(m, f)][start + b0 : start + b1] = lnp[:, 0]
                        l1_map[(m, f)][start + b0 : start + b1] = lnp[:, 1]
            inf_s = time.perf_counter() - ti
            print(f"  chunk {start:4d}-{end:4d}/{n_clips} | decode={dec_s:.1f}s | infer({len(jobs)} ckpts)={inf_s:.1f}s", flush=True)
            del chunk_u8

        for m, f, _ in jobs:
            df_out = mf[[
                "window_id", "source_video", "label_int", "window_type",
                "collision_type", "split_in_distribution", "split_geo_aware",
            ]].copy()
            df_out["prob_accident"] = probs_map[(m, f)]
            df_out["logit_0"] = l0_map[(m, f)]
            df_out["logit_1"] = l1_map[(m, f)]
            df_out.to_csv(args.out_dir / f"preds_{m}_f{f}.csv", index=False)
            cm = _compute_binary_metrics(df_out["label_int"].values, df_out["prob_accident"].values)
            print(
                f"  [SAVED] preds_{m}_f{f}.csv | acc={cm['accuracy']:.2f}% | rec={cm['impact_recall']:.2f}% | "
                f"spec={cm['specificity']:.2f}% | auc={cm['roc_auc']:.4f} | ap={cm['pr_auc']:.4f}",
                flush=True,
            )

        for w in wrappers.values():
            del w
        wrappers.clear()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        print(f"=== GROUP {nf}f @ {rh}x{rw} finished in {(time.perf_counter()-t_all)/60:.1f} min ===", flush=True)

    _aggregate_reports(args.out_dir, models, n_clips)
    print(f"DONE: Zero-shot ACCIDENT reports written to {args.out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
