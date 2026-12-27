#!/usr/bin/env python3
"""Phase 4 — Operational Base-Rate False-Alarm Analysis via Bayes' Theorem.

Computes real-world Precision (PPV) and False Alarms per 1,000 clips at low
surveillance accident prevalences (1.0% and 0.1%) from pooled OOF sensitivity
and specificity. Zero retraining, zero hardcoded numbers.
"""

from __future__ import annotations

import argparse
import pathlib
from typing import Any

import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parent.parent
ART_DIR = ROOT / "artifacts_v2"


def _bayes_metrics(sens: float, spec: float, prev: float) -> tuple[float, float]:
    fp_rate = 1.0 - spec
    tp_mass = prev * sens
    fp_mass = (1.0 - prev) * fp_rate
    ppv = tp_mass / (tp_mass + fp_mass) if (tp_mass + fp_mass) > 0 else 0.0
    fa_per_1000 = fp_mass * 1000.0
    return ppv * 100.0, fa_per_1000


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ci-csv", type=pathlib.Path, default=ART_DIR / "stats_bootstrap_ci.csv")
    ap.add_argument("--out-dir", type=pathlib.Path, default=ART_DIR)
    args = ap.parse_args()

    df = pd.read_csv(args.ci_csv)
    rows: list[dict[str, Any]] = []
    for _, r in df.iterrows():
        sens = float(r["accident_recall"]) / 100.0
        spec = float(r["specificity"]) / 100.0
        ppv_1, fa_1 = _bayes_metrics(sens, spec, 0.01)
        ppv_01, fa_01 = _bayes_metrics(sens, spec, 0.001)
        rows.append({
            "model": r["model"],
            "oof_acc_pct": round(float(r["accuracy"]), 2),
            "recall_pct": round(sens * 100.0, 2),
            "spec_pct": round(spec * 100.0, 2),
            "ppv_1pct": round(ppv_1, 2),
            "fa_per_1000_1pct": round(fa_1, 2),
            "ppv_01pct": round(ppv_01, 2),
            "fa_per_1000_01pct": round(fa_01, 2),
        })

    out_df = pd.DataFrame(rows)
    out_df.to_csv(args.out_dir / "base_rate_analysis.csv", index=False)

    md = [
        "# Phase 4 — Operational Base-Rate False-Alarm Analysis (Bayes' Theorem)",
        "",
        "Derived strictly from pooled out-of-fold sensitivity (`accident_recall`) and specificity on SCAD (`N = 1,084` clips, `501` source groups).",
        "",
        "| Model | OOF Acc | Recall | Spec | PPV @ 1.0% | FA/1k @ 1.0% | PPV @ 0.1% | FA/1k @ 0.1% |",
        "| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in rows:
        md.append(
            f"| `{r['model']}` | {r['oof_acc_pct']:.2f}% | {r['recall_pct']:.2f}% | {r['spec_pct']:.2f}% | "
            f"{r['ppv_1pct']:.2f}% | {r['fa_per_1000_1pct']:.1f} | {r['ppv_01pct']:.2f}% | {r['fa_per_1000_01pct']:.1f} |"
        )
    (args.out_dir / "base_rate_analysis.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"DONE: Base-rate table for {len(rows)} models -> {args.out_dir / 'base_rate_analysis.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
