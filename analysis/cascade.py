#!/usr/bin/env python3
"""Phase 4 — Shared-Decode Two-Stage Confidence-Gated Cascade Analysis.

Tunes (tau_low, tau_high) STRICTLY on validation folds (`preds_val.csv`) and
evaluates out-of-fold on test folds (`preds_test.csv`) — zero test leakage.
If `artifacts_v2/latency/latency_summary.csv` exists, computes exact expected
shared-decode end-to-end latency:
    E[T] = decode_fast + prep_fast + infer_fast + esc_rate * (prep_heavy + infer_heavy)
"""

from __future__ import annotations

import argparse
import pathlib
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

ROOT = pathlib.Path(__file__).resolve().parent.parent
RUNS_DIR = ROOT / "runs_v2"
ART_DIR = ROOT / "artifacts_v2"

DEFAULT_FAST = ["x3d_s", "videomae_v2_s", "videomae_v2_b", "mvitv2_s", "internvideo2_s", "slowfast_r50"]


def _load_fold_df(model: str, fold: int, split: str) -> pd.DataFrame | None:
    p = RUNS_DIR / f"{model}_f{fold}_s42" / f"preds_{split}.csv"
    if not p.exists():
        return None
    df = pd.read_csv(p)[["clip_id", "label_int", "prob_accident"]].rename(columns={"prob_accident": "prob"})
    return df.sort_values("clip_id").reset_index(drop=True)


def _eval_thresholds(p_fast: np.ndarray, p_heavy: np.ndarray, tau_lo: float, tau_hi: float) -> tuple[np.ndarray, np.ndarray]:
    esc = (p_fast >= tau_lo) & (p_fast <= tau_hi)
    prob = np.where(esc, p_heavy, p_fast)
    return (prob >= 0.5).astype(int), esc


def _select_best_thresholds(
    y_val: np.ndarray,
    pf_val: np.ndarray,
    ph_val: np.ndarray,
    max_esc: float | None,
) -> tuple[float, float, float]:
    grid_lo = np.linspace(0.05, 0.50, 19)
    grid_hi = np.linspace(0.50, 0.95, 19)
    best = (0.50, 0.50, -1.0)
    best_esc = 1.0
    for lo in grid_lo:
        for hi in grid_hi:
            if hi < lo:
                continue
            pred, esc = _eval_thresholds(pf_val, ph_val, float(lo), float(hi))
            esc_r = float(esc.mean())
            if max_esc is not None and esc_r > max_esc:
                continue
            f1 = float(f1_score(y_val, pred, average="macro", zero_division=0))
            if f1 > best[2] + 1e-9 or (abs(f1 - best[2]) <= 1e-9 and esc_r < best_esc):
                best = (float(lo), float(hi), f1)
                best_esc = esc_r
    return best


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--heavy-model", default="vjepa2_1_l")
    ap.add_argument("--fast-models", default=",".join(DEFAULT_FAST))
    ap.add_argument("--latency-csv", type=pathlib.Path, default=ART_DIR / "latency" / "latency_summary.csv")
    ap.add_argument("--out-dir", type=pathlib.Path, default=ART_DIR)
    args = ap.parse_args()

    lat_map: dict[str, dict[str, float]] = {}
    if args.latency_csv.exists():
        ldf = pd.read_csv(args.latency_csv)
        for _, r in ldf.iterrows():
            lat_map[str(r["model_tag"])] = {
                "decode_ms": float(r["mean_decode_ms"]),
                "prep_ms": float(r["mean_prep_ms"]),
                "infer_ms": float(r["mean_infer_ms"]),
                "total_ms": float(r["mean_total_ms"]),
            }

    heavy = args.heavy_model
    fast_list = [m.strip() for m in args.fast_models.split(",") if m.strip()]
    budgets: list[tuple[str, float | None]] = [
        ("esc<=15%", 0.15),
        ("esc<=25%", 0.25),
        ("esc<=35%", 0.35),
        ("unconstrained", None),
    ]

    rows: list[dict[str, Any]] = []
    for fast in fast_list:
        for b_name, max_esc in budgets:
            oof_y, oof_pred, oof_esc = [], [], []
            taus = []
            ok = True
            for fold in range(5):
                fv = _load_fold_df(fast, fold, "val")
                hv = _load_fold_df(heavy, fold, "val")
                ft = _load_fold_df(fast, fold, "test")
                ht = _load_fold_df(heavy, fold, "test")
                if any(x is None for x in (fv, hv, ft, ht)):
                    ok = False
                    break
                assert np.array_equal(fv["clip_id"].values, hv["clip_id"].values)
                assert np.array_equal(ft["clip_id"].values, ht["clip_id"].values)
                lo, hi, _ = _select_best_thresholds(
                    fv["label_int"].values,
                    fv["prob"].values,
                    hv["prob"].values,
                    max_esc=max_esc,
                )
                taus.append((lo, hi))
                pred, esc = _eval_thresholds(ft["prob"].values, ht["prob"].values, lo, hi)
                oof_y.append(ft["label_int"].values)
                oof_pred.append(pred)
                oof_esc.append(esc)
            if not ok:
                continue
            y_all = np.concatenate(oof_y)
            p_all = np.concatenate(oof_pred)
            e_all = np.concatenate(oof_esc)
            esc_rate = float(e_all.mean())
            acc = float(accuracy_score(y_all, p_all) * 100.0)
            f1 = float(f1_score(y_all, p_all, average="macro", zero_division=0) * 100.0)
            exp_ms = None
            heavy_ms = None
            if fast in lat_map and heavy in lat_map:
                lf, lh = lat_map[fast], lat_map[heavy]
                exp_ms = round(lf["decode_ms"] + lf["prep_ms"] + lf["infer_ms"] + esc_rate * (lh["prep_ms"] + lh["infer_ms"]), 2)
                heavy_ms = round(lh["total_ms"], 2)
            rows.append({
                "fast_model": fast,
                "heavy_model": heavy,
                "budget": b_name,
                "oof_acc_pct": round(acc, 2),
                "oof_macro_f1_pct": round(f1, 2),
                "escalation_pct": round(esc_rate * 100.0, 2),
                "mean_tau_lo": round(float(np.mean([t[0] for t in taus])), 3),
                "mean_tau_hi": round(float(np.mean([t[1] for t in taus])), 3),
                "expected_latency_ms": exp_ms,
                "heavy_latency_ms": heavy_ms,
            })

    out_df = pd.DataFrame(rows)
    out_df.to_csv(args.out_dir / "cascade_results.csv", index=False)

    md = [
        f"# Phase 4 — Shared-Decode Two-Stage Cascade (`fast -> {heavy}`)",
        "",
        "Thresholds `(\\tau_{\\text{low}}, \\tau_{\\text{high}})` tuned strictly on validation folds; evaluated out-of-fold on test folds (zero leakage).",
        "",
        "| Fast Model | Budget | OOF Acc | Macro-F1 | Escalation % | Mean [τ_lo, τ_hi] | Expected Lat (ms) |",
        "| --- | --- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in rows:
        lat_s = f"{r['expected_latency_ms']:.2f}" if r["expected_latency_ms"] is not None else "pending L4 profile"
        md.append(
            f"| `{r['fast_model']}` | {r['budget']} | {r['oof_acc_pct']:.2f}% | {r['oof_macro_f1_pct']:.2f}% | "
            f"{r['escalation_pct']:.1f}% | [{r['mean_tau_lo']:.2f}, {r['mean_tau_hi']:.2f}] | {lat_s} |"
        )
    (args.out_dir / "cascade_results.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"DONE: {len(rows)} cascade configs -> {args.out_dir / 'cascade_results.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
