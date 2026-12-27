#!/usr/bin/env python3
"""Phase 3.2 & 3.3 — Aggregate DAD/CCD Symmetric Generalization & Static 1-Frame Shortcut Results."""

from __future__ import annotations

import json
import pathlib
import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parent.parent
RUNS_DIR = ROOT / "runs_v2"
ART_DIR = ROOT / "artifacts_v2"


def _fmt(vals: list[float], pct: bool = True) -> str:
    arr = np.asarray(vals, dtype=np.float64) * (100.0 if pct else 1.0)
    if len(arr) == 1:
        return f"{arr[0]:.2f}" if pct else f"{arr[0]:.4f}"
    m, s = arr.mean(), arr.std(ddof=1)
    return f"{m:.2f}±{s:.2f}" if pct else f"{m:.4f}±{s:.4f}"


def main() -> int:
    rows = []
    for p in sorted(RUNS_DIR.glob("dashcam_*/summary.json")):
        s = json.loads(p.read_text(encoding="utf-8"))
        tm = s["test_metrics"]
        cm = s.get("cross_test_metrics") or {}
        rows.append({
            "tag": p.parent.name,
            "dataset": s["dataset"],
            "cross_dataset": s.get("cross_dataset"),
            "model": s["model"],
            "seed": int(s["seed"]),
            "static_middle": bool(s.get("static_middle", False)),
            "best_epoch": int(s["best_epoch"]),
            "test_acc": tm["accuracy"],
            "test_macro_f1": tm["macro_f1"],
            "test_recall": tm["accident_recall"],
            "test_spec": tm["specificity"],
            "test_auc": tm["roc_auc"],
            "test_mcc": tm["mcc"],
            "cross_acc": cm.get("accuracy"),
            "cross_macro_f1": cm.get("macro_f1"),
            "cross_recall": cm.get("accident_recall"),
            "cross_spec": cm.get("specificity"),
            "cross_auc": cm.get("roc_auc"),
            "cross_mcc": cm.get("mcc"),
        })

    if not rows:
        print("No dashcam runs found yet under runs_v2/dashcam_*")
        return 0

    df = pd.DataFrame(rows)
    ART_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(ART_DIR / "dashcam_per_seed.csv", index=False)

    summary_rows = []
    md_lines = [
        "# Phase 3.2 & 3.3 — Symmetric Dashcam Generalization (DAD ↔ CCD) & Static Shortcut\n",
        "| Train Dataset | Model | Mode | Seeds | In-Domain Acc (%) | In-Domain Macro-F1 | In-Domain AUC | Cross-Dataset Zero-Shot Acc (%) | Cross-Dataset AUC |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for (ds, model, sm), g in df.groupby(["dataset", "model", "static_middle"], sort=True):
        mode = "static-1f" if sm else "full-video"
        c_acc = _fmt(g["cross_acc"].dropna().tolist(), pct=True) if g["cross_acc"].notna().any() else "—"
        c_auc = _fmt(g["cross_auc"].dropna().tolist(), pct=False) if g["cross_auc"].notna().any() else "—"
        summary_rows.append({
            "dataset": ds,
            "model": model,
            "mode": mode,
            "n_seeds": len(g),
            "test_acc_mean": g["test_acc"].mean() * 100.0,
            "test_acc_sd": g["test_acc"].std(ddof=1) * 100.0 if len(g) > 1 else 0.0,
            "test_auc_mean": g["test_auc"].mean(),
            "cross_acc_mean": g["cross_acc"].mean() * 100.0 if g["cross_acc"].notna().any() else None,
            "cross_acc_sd": g["cross_acc"].std(ddof=1) * 100.0 if g["cross_acc"].notna().sum() > 1 else 0.0,
            "cross_auc_mean": g["cross_auc"].mean() if g["cross_auc"].notna().any() else None,
        })
        md_lines.append(
            f"| `{ds.upper()}` | `{model}` | {mode} | {len(g)} | "
            f"{_fmt(g['test_acc'].tolist(), True)} | {_fmt(g['test_macro_f1'].tolist(), True)} | "
            f"{_fmt(g['test_auc'].tolist(), False)} | {c_acc} | {c_auc} |"
        )

    pd.DataFrame(summary_rows).to_csv(ART_DIR / "dashcam_results.csv", index=False)
    (ART_DIR / "dashcam_results.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print("\n".join(md_lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
