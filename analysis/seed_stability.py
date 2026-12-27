#!/usr/bin/env python3
"""Phase 2.2 & 3.3 (SCAD) — Fold-0 Seed Stability & Static 1-Frame Shortcut Summary."""

from __future__ import annotations

import json
import pathlib
import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parent.parent
RUNS_DIR = ROOT / "runs_v2"
ART_DIR = ROOT / "artifacts_v2"


def _summarize_group(rows: list[dict]) -> dict:
    accs = np.array([r["test_acc"] for r in rows], dtype=np.float64) * 100.0
    f1s = np.array([r["test_macro_f1"] for r in rows], dtype=np.float64) * 100.0
    aucs = np.array([r["test_auc"] for r in rows], dtype=np.float64)
    ddof = 1 if len(rows) > 1 else 0
    return {
        "n_seeds": len(rows),
        "seeds": ",".join(str(r["seed"]) for r in sorted(rows, key=lambda x: x["seed"])),
        "acc_mean": round(float(accs.mean()), 2),
        "acc_sd": round(float(accs.std(ddof=ddof)), 2),
        "acc_min": round(float(accs.min()), 2),
        "acc_max": round(float(accs.max()), 2),
        "f1_mean": round(float(f1s.mean()), 2),
        "f1_sd": round(float(f1s.std(ddof=ddof)), 2),
        "auc_mean": round(float(aucs.mean()), 4),
        "auc_sd": round(float(aucs.std(ddof=ddof)), 4),
    }


def main() -> int:
    targets = [
        ("videomae_v2_s", [42, 43, 44], False),
        ("videomae_v2_b", [42, 43, 44], False),
        ("vjepa2_1_l", [42, 43, 44], False),
        ("videomae_v2_s", [42, 43, 44], True),
        ("vjepa2_1_l", [42], True),
    ]

    per_run = []
    summary_rows = []
    md_lines = [
        "# Phase 2.2 & 3.3 (SCAD) — Fold-0 Seed Stability & Static 1-Frame Shortcut\n",
        "| Model | Mode | Seeds | Acc Mean ± SD (%) | Range (%) | Macro-F1 Mean ± SD (%) | ROC-AUC Mean ± SD |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    missing = []

    for model, seeds, sm in targets:
        grp = []
        for s in seeds:
            tag = f"{model}_f0_s{s}" + ("_static" if sm else "")
            sp = RUNS_DIR / tag / "summary.json"
            if not sp.exists():
                missing.append(tag)
                continue
            data = json.loads(sp.read_text(encoding="utf-8"))
            tm = data["test_metrics"]
            row = {
                "tag": tag,
                "model": model,
                "mode": "static-1f" if sm else "full-video",
                "seed": s,
                "best_epoch": int(data["best_epoch"]),
                "test_acc": tm["accuracy"],
                "test_macro_f1": tm["macro_f1"],
                "test_recall": tm["accident_recall"],
                "test_spec": tm["specificity"],
                "test_auc": tm["roc_auc"],
                "test_mcc": tm["mcc"],
            }
            grp.append(row)
            per_run.append(row)
        if grp:
            st = _summarize_group(grp)
            mode = "static-1f" if sm else "full-video"
            summary_rows.append({"model": model, "mode": mode, **st})
            if st["n_seeds"] > 1:
                md_lines.append(
                    f"| `{model}` | {mode} | {st['seeds']} | {st['acc_mean']:.2f} ± {st['acc_sd']:.2f} | "
                    f"[{st['acc_min']:.2f}, {st['acc_max']:.2f}] | {st['f1_mean']:.2f} ± {st['f1_sd']:.2f} | "
                    f"{st['auc_mean']:.4f} ± {st['auc_sd']:.4f} |"
                )
            else:
                md_lines.append(
                    f"| `{model}` | {mode} | {st['seeds']} | {st['acc_mean']:.2f} | "
                    f"— | {st['f1_mean']:.2f} | {st['auc_mean']:.4f} |"
                )

    ART_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(per_run).to_csv(ART_DIR / "seed_stability_f0_per_run.csv", index=False)
    pd.DataFrame(summary_rows).to_csv(ART_DIR / "seed_stability_f0.csv", index=False)
    (ART_DIR / "seed_stability_f0.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print("\n".join(md_lines))
    if missing:
        print(f"\n[PENDING LOCAL SYNC]: {missing}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
