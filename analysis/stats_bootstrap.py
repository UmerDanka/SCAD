#!/usr/bin/env python3
"""Phase 4 — Source-Group Cluster Bootstrap CIs, McNemar Tests & OOF Error Analysis.

Consumes saved `runs_v2/*/preds_test.csv` directly (zero retraining, zero hardcoded numbers).
Outputs:
  - artifacts_v2/stats_bootstrap_ci.{csv,md}
  - artifacts_v2/stats_pairwise_tests.{csv,md}
  - artifacts_v2/error_analysis_oof.csv
  - artifacts_v2/error_analysis_summary.md
"""

from __future__ import annotations

import argparse
import json
import pathlib
import re
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import roc_auc_score

ROOT = pathlib.Path(__file__).resolve().parent.parent
RUNS_DIR = ROOT / "runs_v2"
ART_DIR = ROOT / "artifacts_v2"
DEFAULT_MANIFEST = ROOT / "data_v2" / "manifests" / "scad_5fold.csv"


def _discover_complete_5fold_oof(runs_dir: pathlib.Path, manifest_df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Return {model_tag: OOF DataFrame aligned to manifest clip_id order} for all 5/5 seed-42 runs."""
    grouped: dict[str, list[pathlib.Path]] = {}
    for p in sorted(runs_dir.glob("*/summary.json")):
        try:
            s = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        if s.get("static_middle", False) or int(s.get("seed", 42)) != 42:
            continue
        run_name = p.parent.name
        m_res = re.search(r"_r(\d+)$", run_name)
        tag = f"{s['model']}_r{m_res.group(1)}" if m_res else str(s["model"])
        if (p.parent / "preds_test.csv").exists():
            grouped.setdefault(tag, []).append(p.parent)

    meta_cols = manifest_df[["clip_id", "source_dataset", "cv_group_id", "label_int"]].copy()
    oof_map: dict[str, pd.DataFrame] = {}
    for tag, dirs in sorted(grouped.items()):
        if len(dirs) != 5:
            continue
        df = pd.concat([pd.read_csv(d / "preds_test.csv") for d in dirs], ignore_index=True)
        # Drop duplicate columns before merge so manifest metadata is canonical
        df = df[["clip_id", "prob_accident", "logit_0", "logit_1", "pred_int"]].drop_duplicates("clip_id")
        merged = meta_cols.merge(df, on="clip_id", how="inner")
        if len(merged) == len(meta_cols):
            oof_map[tag] = merged.sort_values("clip_id").reset_index(drop=True)
    return oof_map


def _metrics_from_counts(tp: np.ndarray, tn: np.ndarray, fp: np.ndarray, fn: np.ndarray) -> dict[str, np.ndarray]:
    n = np.maximum(tp + tn + fp + fn, 1.0)
    acc = (tp + tn) / n
    rec = tp / np.maximum(tp + fn, 1e-12)
    spec = tn / np.maximum(tn + fp, 1e-12)
    prec_pos = tp / np.maximum(tp + fp, 1e-12)
    prec_neg = tn / np.maximum(tn + fn, 1e-12)
    f1_pos = 2.0 * prec_pos * rec / np.maximum(prec_pos + rec, 1e-12)
    f1_neg = 2.0 * prec_neg * spec / np.maximum(prec_neg + spec, 1e-12)
    macro_f1 = 0.5 * (f1_pos + f1_neg)
    denom = np.sqrt(np.maximum((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn), 1e-12))
    mcc = ((tp * tn) - (fp * fn)) / denom
    return {
        "accuracy": acc,
        "accident_recall": rec,
        "specificity": spec,
        "macro_f1": macro_f1,
        "mcc": mcc,
    }


def _fast_cluster_auc_boot(y: np.ndarray, scores: np.ndarray, group_ids: np.ndarray, idx_mat: np.ndarray) -> tuple[float, float, float]:
    """Compute point ROC-AUC and 95% cluster bootstrap CI using `idx_mat` (B_auc, G)."""
    pt = float(roc_auc_score(y, scores))
    uniq_g, inv = np.unique(group_ids, return_inverse=True)
    g_members = [np.where(inv == g)[0] for g in range(len(uniq_g))]
    aucs = np.empty(idx_mat.shape[0], dtype=np.float64)
    for b in range(idx_mat.shape[0]):
        sel = np.concatenate([g_members[g] for g in idx_mat[b]])
        yb = y[sel]
        if yb.min() == yb.max():
            aucs[b] = pt
        else:
            aucs[b] = roc_auc_score(yb, scores[sel])
    return pt, float(np.percentile(aucs, 2.5)), float(np.percentile(aucs, 97.5))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-dir", type=pathlib.Path, default=RUNS_DIR)
    ap.add_argument("--manifest", type=pathlib.Path, default=DEFAULT_MANIFEST)
    ap.add_argument("--out-dir", type=pathlib.Path, default=ART_DIR)
    ap.add_argument("--resamples", type=int, default=10000)
    ap.add_argument("--auc-resamples", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    manifest_df = pd.read_csv(args.manifest).sort_values("clip_id").reset_index(drop=True)
    oof_map = _discover_complete_5fold_oof(args.runs_dir, manifest_df)
    if not oof_map:
        raise RuntimeError("No complete 5-fold seed-42 models found in runs_v2/.")

    groups = manifest_df["cv_group_id"].values
    y_true = manifest_df["label_int"].values.astype(int)
    uniq_groups, g_inv = np.unique(groups, return_inverse=True)
    n_groups = len(uniq_groups)
    n_clips = len(manifest_df)

    rng = np.random.default_rng(args.seed)
    boot_weights = np.zeros((args.resamples, n_groups), dtype=np.float64)
    for b in range(args.resamples):
        boot_weights[b] = np.bincount(rng.integers(0, n_groups, size=n_groups), minlength=n_groups)
    auc_idx_mat = rng.integers(0, n_groups, size=(args.auc_resamples, n_groups))

    # 1. Per-model OOF point estimates + 10,000-resample cluster bootstrap 95% CIs
    ci_rows: list[dict[str, Any]] = []
    acc_boot_by_model: dict[str, np.ndarray] = {}
    correct_by_model: dict[str, np.ndarray] = {}

    for tag, df in oof_map.items():
        y = df["label_int"].values.astype(int)
        p = df["prob_accident"].values.astype(np.float64)
        pred = (p >= 0.5).astype(int)
        assert np.array_equal(y, y_true), f"Label mismatch for {tag}"

        tp_g = np.bincount(g_inv, weights=((pred == 1) & (y == 1)).astype(float), minlength=n_groups)
        tn_g = np.bincount(g_inv, weights=((pred == 0) & (y == 0)).astype(float), minlength=n_groups)
        fp_g = np.bincount(g_inv, weights=((pred == 1) & (y == 0)).astype(float), minlength=n_groups)
        fn_g = np.bincount(g_inv, weights=((pred == 0) & (y == 1)).astype(float), minlength=n_groups)

        pt_m = _metrics_from_counts(tp_g.sum(), tn_g.sum(), fp_g.sum(), fn_g.sum())
        bt_m = _metrics_from_counts(
            boot_weights @ tp_g,
            boot_weights @ tn_g,
            boot_weights @ fp_g,
            boot_weights @ fn_g,
        )
        auc_pt, auc_lo, auc_hi = _fast_cluster_auc_boot(y, p, groups, auc_idx_mat)

        acc_boot_by_model[tag] = bt_m["accuracy"]
        correct_by_model[tag] = (pred == y).astype(int)

        row: dict[str, Any] = {"model": tag, "n_clips": n_clips, "n_groups": n_groups}
        for k in ("accuracy", "accident_recall", "specificity", "macro_f1", "mcc"):
            scale = 1.0 if k == "mcc" else 100.0
            row[f"{k}"] = round(float(pt_m[k]) * scale, 4 if k == "mcc" else 2)
            row[f"{k}_ci_lo"] = round(float(np.percentile(bt_m[k], 2.5)) * scale, 4 if k == "mcc" else 2)
            row[f"{k}_ci_hi"] = round(float(np.percentile(bt_m[k], 97.5)) * scale, 4 if k == "mcc" else 2)
        row["roc_auc"] = round(auc_pt, 4)
        row["roc_auc_ci_lo"] = round(auc_lo, 4)
        row["roc_auc_ci_hi"] = round(auc_hi, 4)
        ci_rows.append(row)

    ci_rows.sort(key=lambda r: (r["accuracy"], r["roc_auc"]), reverse=True)
    ci_df = pd.DataFrame(ci_rows)
    ci_df.to_csv(args.out_dir / "stats_bootstrap_ci.csv", index=False)

    md_ci = [
        "# Phase 4 — Paired Source-Group Cluster Bootstrap 95% CIs (Pooled OOF)",
        "",
        f"_Resamples: {args.resamples:,} over {n_groups} unique `cv_group_id`s ({n_clips} clips); ROC-AUC: {args.auc_resamples:,} resamples._",
        "",
        "| Model | Accuracy (95% CI) | Macro-F1 (95% CI) | Recall (95% CI) | Specificity (95% CI) | MCC (95% CI) | ROC-AUC (95% CI) |",
        "| --- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in ci_rows:
        md_ci.append(
            f"| `{r['model']}` | {r['accuracy']:.2f}% [{r['accuracy_ci_lo']:.2f}, {r['accuracy_ci_hi']:.2f}] | "
            f"{r['macro_f1']:.2f}% [{r['macro_f1_ci_lo']:.2f}, {r['macro_f1_ci_hi']:.2f}] | "
            f"{r['accident_recall']:.2f}% [{r['accident_recall_ci_lo']:.2f}, {r['accident_recall_ci_hi']:.2f}] | "
            f"{r['specificity']:.2f}% [{r['specificity_ci_lo']:.2f}, {r['specificity_ci_hi']:.2f}] | "
            f"{r['mcc']:.4f} [{r['mcc_ci_lo']:.4f}, {r['mcc_ci_hi']:.4f}] | "
            f"{r['roc_auc']:.4f} [{r['roc_auc_ci_lo']:.4f}, {r['roc_auc_ci_hi']:.4f}] |"
        )
    (args.out_dir / "stats_bootstrap_ci.md").write_text("\n".join(md_ci) + "\n", encoding="utf-8")

    # 2. Pairwise tests: adjacent ranks + every model vs #1
    ranked = [r["model"] for r in ci_rows]
    top_model = ranked[0]
    pairs: list[tuple[str, str, str]] = []
    seen = set()
    for i in range(len(ranked) - 1):
        a, b = ranked[i], ranked[i + 1]
        pairs.append((a, b, "adjacent"))
        seen.add((a, b))
    for m in ranked[1:]:
        if (top_model, m) not in seen:
            pairs.append((top_model, m, "vs_top1"))

    pair_rows: list[dict[str, Any]] = []
    for a, b, kind in pairs:
        ca, cb = correct_by_model[a], correct_by_model[b]
        diff_pp = (acc_boot_by_model[a] - acc_boot_by_model[b]) * 100.0
        b_cnt = int(((ca == 1) & (cb == 0)).sum())
        c_cnt = int(((ca == 0) & (cb == 1)).sum())
        pval = float(binomtest(min(b_cnt, c_cnt), b_cnt + c_cnt, 0.5).pvalue) if (b_cnt + c_cnt) > 0 else 1.0
        pair_rows.append({
            "comparison_type": kind,
            "model_a": a,
            "model_b": b,
            "delta_acc_pp": round(float((ca.mean() - cb.mean()) * 100.0), 2),
            "ci_lo_pp": round(float(np.percentile(diff_pp, 2.5)), 2),
            "ci_hi_pp": round(float(np.percentile(diff_pp, 97.5)), 2),
            "a_only_correct": b_cnt,
            "b_only_correct": c_cnt,
            "mcnemar_exact_p": round(pval, 6),
            "sig_005": bool(pval < 0.05),
        })

    pd.DataFrame(pair_rows).to_csv(args.out_dir / "stats_pairwise_tests.csv", index=False)
    md_pw = [
        "# Phase 4 — Pairwise Paired Cluster Bootstrap & Exact McNemar Tests",
        "",
        "| Type | Model A | Model B | ΔAcc (pp) [95% CI] | A-only / B-only | McNemar p | p < 0.05 |",
        "| --- | --- | --- | :---: | :---: | :---: | :---: |",
    ]
    for r in pair_rows:
        md_pw.append(
            f"| {r['comparison_type']} | `{r['model_a']}` | `{r['model_b']}` | "
            f"{r['delta_acc_pp']:+.2f} [{r['ci_lo_pp']:+.2f}, {r['ci_hi_pp']:+.2f}] | "
            f"{r['a_only_correct']} / {r['b_only_correct']} | {r['mcnemar_exact_p']:.4g} | "
            f"{'YES' if r['sig_005'] else 'no'} |"
        )
    (args.out_dir / "stats_pairwise_tests.md").write_text("\n".join(md_pw) + "\n", encoding="utf-8")

    # 3. OOF Error Analysis: per-source-dataset accuracy + hardest shared failures + multi-clip consistency
    ds_rows: list[dict[str, Any]] = []
    sources = sorted(manifest_df["source_dataset"].unique())
    for tag in ranked:
        df = oof_map[tag]
        row: dict[str, Any] = {"model": tag}
        for src in sources:
            sub = df[df["source_dataset"] == src]
            row[src] = round(float((sub["pred_int"] == sub["label_int"]).mean() * 100.0), 2)
        ds_rows.append(row)

    top_k = ranked[: min(5, len(ranked))]
    err_mat = np.column_stack([1 - correct_by_model[m] for m in top_k])
    err_df = manifest_df[["clip_id", "source_dataset", "cv_group_id", "label_int"]].copy()
    err_df["n_top5_errors"] = err_mat.sum(axis=1)
    for m in top_k:
        err_df[f"prob_{m}"] = np.round(oof_map[m]["prob_accident"].values, 4)
        err_df[f"err_{m}"] = 1 - correct_by_model[m]
    err_df = err_df.sort_values(["n_top5_errors", "source_dataset", "clip_id"], ascending=[False, True, True])
    err_df.to_csv(args.out_dir / "error_analysis_oof.csv", index=False)

    # Multi-clip group consistency for top-1 model
    top_df = oof_map[top_model].copy()
    top_df["correct"] = (top_df["pred_int"] == top_df["label_int"]).astype(int)
    grp_stats = top_df.groupby("cv_group_id").agg(n=("clip_id", "count"), n_err=("correct", lambda s: int((s == 0).sum())))
    multi_grp = grp_stats[grp_stats["n"] >= 2]
    mixed_grp = multi_grp[(multi_grp["n_err"] > 0) & (multi_grp["n_err"] < multi_grp["n"])]
    all_err_grp = multi_grp[multi_grp["n_err"] == multi_grp["n"]]

    md_err = [
        "# Phase 4 — Out-of-Fold Error Analysis Summary",
        "",
        f"_Top-5 models checked for shared errors: {', '.join(f'`{m}`' for m in top_k)}_",
        "",
        "## Per-Source-Dataset OOF Accuracy (%)",
        "",
        "| Model | " + " | ".join(sources) + " |",
        "| --- | " + " | ".join([":---:"] * len(sources)) + " |",
    ]
    for r in ds_rows:
        md_err.append(f"| `{r['model']}` | " + " | ".join(f"{r[s]:.2f}%" for s in sources) + " |")

    shared_all = int((err_df["n_top5_errors"] == len(top_k)).sum())
    shared_ge3 = int((err_df["n_top5_errors"] >= min(3, len(top_k))).sum())
    md_err += [
        "",
        "## Shared Failure Cases Across Top-5 Models",
        f"- Clips missed by **all {len(top_k)}/{len(top_k)}** top models: **{shared_all}**",
        f"- Clips missed by **≥3/{len(top_k)}** top models: **{shared_ge3}**",
        "",
        f"## Temporal-Window Boundary / Multi-Clip Group Consistency (`{top_model}`)",
        f"- Source groups with ≥2 clips: **{len(multi_grp)}**",
        f"- Groups with **mixed** clip outcomes (some clips correct, some wrong — boundary sensitivity): **{len(mixed_grp)}**",
        f"- Groups where **all** clips failed: **{len(all_err_grp)}**",
    ]
    (args.out_dir / "error_analysis_summary.md").write_text("\n".join(md_err) + "\n", encoding="utf-8")

    print(f"DONE: {len(ci_rows)} models | {len(pair_rows)} pairwise tests -> {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
