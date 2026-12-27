#!/usr/bin/env python3
"""Phase 0.5a: Prepare Deduplicated ACCIDENT Zero-Shot 4-Second Windows.

Excludes every ACCIDENT video whose source_prefix (stem before _XX) matches any
manual `overlap_exclude` decision from artifacts_v2/scad_vs_accident_decisions.csv,
extracts clean 4.0-second H.264 High@L5.1 binary windows (ZERO post-impact windows):
  - Impact (label=accident, 1): [t_acc - 1.5, t_acc + 2.5] clamped to [0, dur - 4.0],
    verifying start <= t_acc <= end - 0.20
  - Pre-impact proxy-normal (label=normal, 0): [t_acc - 6.0, t_acc - 2.0] for t_acc >= 6.0s

Writes:
  - data_v2/accident_clips/{impact,pre_impact}/<window_id>.mp4
  - data_v2/manifests/accident_zeroshot.csv
  - artifacts_v2/accident_audit_mapping.csv (stratified 120-window blind audit sample)
  - appends Phase 0.5a summary to artifacts_v2/phase0_audit_report.md
"""

from __future__ import annotations

import argparse
import collections
import concurrent.futures
import csv
import datetime as dt
import os
import pathlib
import random
import subprocess
import sys
from typing import Any

ROOT = pathlib.Path(__file__).resolve().parent.parent
ACC_DIR = ROOT / "datasets" / "real_videos"
ACC_LABELS_CSV = ACC_DIR / "labels.csv"
ACC_DECISIONS_CSV = ROOT / "artifacts_v2" / "scad_vs_accident_decisions.csv"
ACC_CAND_CSV = ROOT / "artifacts_v2" / "scad_vs_accident_candidates.csv"
OUT_CLIPS_DIR = ROOT / "data_v2" / "accident_clips"
OUT_MANIFEST_CSV = ROOT / "data_v2" / "manifests" / "accident_zeroshot.csv"
OUT_AUDIT_CSV = ROOT / "artifacts_v2" / "accident_audit_mapping.csv"
REPORT_MD = ROOT / "artifacts_v2" / "phase0_audit_report.md"

MANIFEST_COLS = [
    "window_id", "rel_path", "source_video", "source_prefix", "label", "label_int",
    "window_type", "start_sec", "end_sec", "accident_time", "duration_sec",
    "collision_type", "rollover", "region", "scene_layout", "weather",
    "day_time", "quality", "split_in_distribution", "split_geo_aware",
]


def encode_window(w: dict[str, Any], skip_existing: bool) -> tuple[str, bool, str]:
    src = ACC_DIR / w["source_video"]
    dst = OUT_CLIPS_DIR / w["rel_path"]
    dst.parent.mkdir(parents=True, exist_ok=True)
    if skip_existing and dst.exists() and dst.stat().st_size > 0:
        return w["window_id"], True, ""

    tmp = dst.with_name(dst.stem + ".tmp.mp4")
    cmd = [
        "ffmpeg", "-v", "error", "-y",
        "-ss", f"{w['start_sec']:.3f}",
        "-t", "4.000",
        "-i", str(src),
        "-vf", "scale='min(1280,iw)':-2,scale=trunc(iw/2)*2:trunc(ih/2)*2",
        "-c:v", "libx264", "-profile:v", "high", "-level", "5.1",
        "-pix_fmt", "yuv420p", "-crf", "18", "-preset", "fast",
        "-movflags", "+faststart", "-an",
        str(tmp),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=90)
    if proc.returncode != 0 or not tmp.exists() or tmp.stat().st_size == 0:
        tmp.unlink(missing_ok=True)
        return w["window_id"], False, proc.stderr.strip()
    os.replace(tmp, dst)
    return w["window_id"], True, ""


def stratified_sample(pool: list[dict[str, Any]], k: int, rng: random.Random) -> list[dict[str, Any]]:
    by_type: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for r in pool:
        by_type[r["collision_type"]].append(r)
    for t in by_type:
        by_type[t].sort(key=lambda x: x["window_id"])
        rng.shuffle(by_type[t])

    total = len(pool)
    raw = {t: k * len(v) / total for t, v in by_type.items()}
    alloc = {t: min(len(by_type[t]), int(raw[t])) for t in by_type}
    rem = k - sum(alloc.values())
    for t in sorted(by_type.keys(), key=lambda x: -(raw[x] - int(raw[x]))):
        if rem <= 0:
            break
        if alloc[t] < len(by_type[t]):
            alloc[t] += 1
            rem -= 1

    picks: list[dict[str, Any]] = []
    for t in sorted(by_type.keys()):
        picks.extend(by_type[t][: alloc[t]])
    assert len(picks) == k, f"Expected {k} picks, got {len(picks)}"
    return picks


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--skip-existing", action="store_true")
    args = parser.parse_args()

    with ACC_DECISIONS_CSV.open("r", encoding="utf-8", newline="") as f:
        decs = list(csv.DictReader(f))
    n_flagged = len(decs)
    n_excl_pairs = sum(1 for d in decs if d["decision"] == "overlap_exclude")
    n_keep_pairs = sum(1 for d in decs if d["decision"] == "distinct_keep")
    excl_prefixes = {d["acc_source_prefix"] for d in decs if d["decision"] == "overlap_exclude"}

    with ACC_LABELS_CSV.open("r", encoding="utf-8", newline="") as f:
        acc_rows = list(csv.DictReader(f))

    clean_rows = []
    excluded_videos = 0
    for r in acc_rows:
        prefix = pathlib.Path(r["path"]).stem.rsplit("_", 1)[0]
        if prefix in excl_prefixes:
            excluded_videos += 1
        else:
            clean_rows.append((r, prefix))

    print(f"ACCIDENT total: {len(acc_rows)} | Excluded videos (by prefix): {excluded_videos} | Clean source videos: {len(clean_rows)}")

    windows: list[dict[str, Any]] = []
    skipped_imp_edge = 0
    for r, prefix in clean_rows:
        stem = pathlib.Path(r["path"]).stem
        t_acc = float(r["accident_time"])
        dur = float(r["duration"])
        base = {
            "source_video": r["path"],
            "source_prefix": prefix,
            "accident_time": round(t_acc, 4),
            "duration_sec": round(dur, 4),
            "collision_type": r["type"],
            "rollover": r["rollover"],
            "region": r["region"],
            "scene_layout": r["scene_layout"],
            "weather": r["weather"],
            "day_time": r["day_time"],
            "quality": r["quality"],
            "split_in_distribution": r["split_in_distribution"],
            "split_geo_aware": r["split_geo_aware"],
        }

        # Impact window (duration >= 4.0s and start <= t_acc <= end - 0.20)
        if dur >= 4.0:
            start = max(0.0, min(t_acc - 1.5, dur - 4.0))
            end = start + 4.0
            if start <= t_acc <= end - 0.20:
                wid = f"{stem}_impact"
                windows.append(
                    {
                        **base,
                        "window_id": wid,
                        "rel_path": f"impact/{wid}.mp4",
                        "label": "accident",
                        "label_int": 1,
                        "window_type": "impact",
                        "start_sec": round(start, 4),
                        "end_sec": round(end, 4),
                    }
                )
            else:
                skipped_imp_edge += 1

        # Pre-impact proxy-normal window (ending strictly >= 2.0s before t_acc)
        if t_acc >= 6.0:
            start = t_acc - 6.0
            end = t_acc - 2.0
            wid = f"{stem}_pre"
            windows.append(
                {
                    **base,
                    "window_id": wid,
                    "rel_path": f"pre_impact/{wid}.mp4",
                    "label": "normal",
                    "label_int": 0,
                    "window_type": "pre_impact",
                    "start_sec": round(start, 4),
                    "end_sec": round(end, 4),
                }
            )

    n_imp = sum(1 for w in windows if w["window_type"] == "impact")
    n_pre = sum(1 for w in windows if w["window_type"] == "pre_impact")
    print(f"Windows planned: {len(windows)} total ({n_imp} impact, {n_pre} pre-impact; {skipped_imp_edge} edge-skipped impact)")

    print(f"Encoding {len(windows)} 4s H.264 windows ({args.workers} workers)...")
    errors: list[tuple[str, str]] = []
    ok_ids: set[str] = set()
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(encode_window, w, args.skip_existing) for w in windows]
        done = 0
        for fut in concurrent.futures.as_completed(futs):
            wid, ok, err = fut.result()
            done += 1
            if ok:
                ok_ids.add(wid)
            else:
                errors.append((wid, err))
            if done % 300 == 0 or done == len(windows):
                print(f"  Encoded {done}/{len(windows)} (errors={len(errors)})")

    if errors:
        print(f"WARNING: {len(errors)} encode errors:", errors[:10], file=sys.stderr)

    good_windows = [w for w in windows if w["window_id"] in ok_ids]
    good_windows.sort(key=lambda w: (w["window_type"], w["window_id"]))

    OUT_MANIFEST_CSV.parent.mkdir(parents=True, exist_ok=True)
    with OUT_MANIFEST_CSV.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=MANIFEST_COLS)
        w.writeheader()
        for row in good_windows:
            w.writerow(row)
    print(f"Saved frozen manifest: {OUT_MANIFEST_CSV} ({len(good_windows)} windows)")

    # Stratified 120-window blind audit sample (60 impact / 60 pre-impact)
    rng = random.Random(202605)
    imp_pool = [w for w in good_windows if w["window_type"] == "impact"]
    pre_pool = [w for w in good_windows if w["window_type"] == "pre_impact"]
    sample_120 = stratified_sample(imp_pool, 60, rng) + stratified_sample(pre_pool, 60, rng)
    rng.shuffle(sample_120)

    audit_cols = ["opaque_id", "window_id", "rel_path", "window_type", "label", "collision_type", "source_video", "start_sec", "end_sec", "accident_time"]
    with OUT_AUDIT_CSV.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=audit_cols)
        w.writeheader()
        for idx, row in enumerate(sample_120, start=1):
            w.writerow({
                "opaque_id": f"acc_{idx:04d}",
                "window_id": row["window_id"],
                "rel_path": row["rel_path"],
                "window_type": row["window_type"],
                "label": row["label"],
                "collision_type": row["collision_type"],
                "source_video": row["source_video"],
                "start_sec": row["start_sec"],
                "end_sec": row["end_sec"],
                "accident_time": row["accident_time"],
            })
    print(f"Saved stratified 120-window blind audit mapping: {OUT_AUDIT_CSV}")

    # Summary stats & append to phase0_audit_report.md
    imp_good = [w for w in good_windows if w["window_type"] == "impact"]
    pre_good = [w for w in good_windows if w["window_type"] == "pre_impact"]
    uniq_src = len({w["source_prefix"] for w in good_windows})
    type_imp = collections.Counter(w["collision_type"] for w in imp_good)
    type_pre = collections.Counter(w["collision_type"] for w in pre_good)
    geo_imp = collections.Counter(w["split_geo_aware"] for w in imp_good)
    geo_pre = collections.Counter(w["split_geo_aware"] for w in pre_good)
    iid_imp = collections.Counter(w["split_in_distribution"] for w in imp_good)
    iid_pre = collections.Counter(w["split_in_distribution"] for w in pre_good)

    marker = "## 10. Phase 0.5a — ACCIDENT Zero-Shot Deduplication & 4s Window Extraction"
    existing = REPORT_MD.read_text(encoding="utf-8") if REPORT_MD.exists() else ""
    if marker in existing:
        existing = existing[: existing.index(marker)].rstrip() + "\n"
    now = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    lines = [
        "",
        marker,
        "",
        f"- **Timestamp:** {now}",
        "- **Overlap scan thresholds:** `pHash <= 8` OR `max_frame_cosine >= 0.86` OR `mean_emb_cosine >= 0.85` (DINOv2 ViT-B/14, 5 frames/ACCIDENT × 3 frames/SCAD)",
        f"- **Flagged & manually reviewed:** **{n_flagged}** pairs (`{n_excl_pairs}` confirmed overlaps, `{n_keep_pairs}` distinct)",
        f"- **Excluded ACCIDENT source videos (incl. same-prefix siblings):** **{excluded_videos}** → **{len(clean_rows)}** clean source videos (**{uniq_src}** unique source prefixes in extracted manifest)",
        f"- **Frozen manifest:** `data_v2/manifests/accident_zeroshot.csv` (**{len(good_windows)}** windows: **{len(imp_good)}** impact / **{len(pre_good)}** pre-impact; **{len(errors)}** encode errors; ZERO post-impact windows)",
        f"- **Official IID split (test / train):** Impact {iid_imp['test']}/{iid_imp['train']}, Pre-impact {iid_pre['test']}/{iid_pre['train']}",
        f"- **Official Geo-OOD split (test / train):** Impact {geo_imp['test']}/{geo_imp['train']}, Pre-impact {geo_pre['test']}/{geo_pre['train']}",
        "",
        "| Collision Type | Impact Windows | Pre-Impact Windows | Total |",
        "| --- | ---: | ---: | ---: |",
    ]
    for t in ("single", "t-bone", "rear-end", "sideswipe", "head-on"):
        lines.append(f"| {t} | {type_imp[t]} | {type_pre[t]} | {type_imp[t] + type_pre[t]} |")
    lines.append(f"| **Total** | **{len(imp_good)}** | **{len(pre_good)}** | **{len(good_windows)}** |")
    lines.append("")
    REPORT_MD.write_text(existing.rstrip() + "\n" + "\n".join(lines), encoding="utf-8")

    print("\n=== Phase 0.5a Complete ===")
    print(f"Clean windows: {len(good_windows)} ({len(imp_good)} impact, {len(pre_good)} pre-impact, {len(errors)} errors)")
    return 0 if len(errors) <= 5 else 1


if __name__ == "__main__":
    raise SystemExit(main())
