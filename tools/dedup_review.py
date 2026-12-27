#!/usr/bin/env python3
"""Interactive Side-by-Side Video Deduplication Review Dashboard.

Supports two modes:
  --mode intra_scad        Review 12 flagged intra-SCAD source-group pairs
                           (streams data_v2/scad_h264/ directly)
  --mode accident_vs_scad  Review flagged SCAD <-> ACCIDENT overlap candidates
                           (on-demand 6s H.264 preview centered on accident_time
                            vs standardized SCAD clip)

Usage:
    python tools/dedup_review.py --mode accident_vs_scad --port 8766
    python tools/dedup_review.py --mode accident_vs_scad --self-test
"""

from __future__ import annotations

import argparse
import collections
import csv
import datetime as dt
import http.server
import json
import os
import pathlib
import re
import socketserver
import subprocess
import tempfile
import threading
import urllib.parse
import urllib.request
from typing import Any

ROOT = pathlib.Path(__file__).resolve().parent.parent
SCAD_H264_DIR = ROOT / "data_v2" / "scad_h264"
ACCIDENT_DIR = ROOT / "datasets" / "real_videos"
ACC_PREVIEW_CACHE = ROOT / "artifacts_v2" / "dashboard_cache" / "accident_preview"

SCAD_META_CSV = ROOT / "artifacts_v2" / "scad_h264_metadata.csv"
INTRA_CAND_CSV = ROOT / "artifacts_v2" / "scad_intra_dedup_candidates.csv"
INTRA_DECISIONS_CSV = ROOT / "artifacts_v2" / "scad_intra_dedup_decisions.csv"

ACC_CAND_CSV = ROOT / "artifacts_v2" / "scad_vs_accident_candidates.csv"
ACC_DECISIONS_CSV = ROOT / "artifacts_v2" / "scad_vs_accident_decisions.csv"

INTRA_VALID = {"drop_a", "drop_b", "merge_same_camera", "distinct"}
INTRA_COLS = ["pair_id", "dataset_a", "group_a", "dataset_b", "group_b", "decision", "note", "updated_utc"]

ACC_VALID = {"overlap_exclude", "distinct_keep"}
ACC_COLS = ["pair_id", "acc_rel_path", "acc_source_prefix", "best_scad_clip", "decision", "note", "updated_utc"]


def utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def clip_sort_key(std_rel_path: str) -> tuple[int, str]:
    stem = pathlib.Path(std_rel_path).stem
    m = re.search(r"_(\d+)$", stem)
    return (int(m.group(1)) if m else 999999, std_rel_path)


def load_intra_scad_pairs() -> tuple[list[dict[str, Any]], dict[str, pathlib.Path]]:
    with SCAD_META_CSV.open("r", encoding="utf-8", newline="") as f:
        meta_rows = list(csv.DictReader(f))

    clips_by_group: dict[tuple[str, str], list[dict[str, str]]] = collections.defaultdict(list)
    video_map: dict[str, pathlib.Path] = {}
    for r in meta_rows:
        rel = r["std_rel_path"].replace("\\", "/")
        clips_by_group[(r["source_dataset"], r["source_group_id"])].append(
            {
                "rel_path": rel,
                "filename": pathlib.Path(rel).name,
                "label": r["verified_label"],
                "width": r["width"],
                "height": r["height"],
            }
        )
        video_map[rel] = SCAD_H264_DIR / rel

    for gk in clips_by_group:
        clips_by_group[gk].sort(key=lambda c: clip_sort_key(c["rel_path"]))

    with INTRA_CAND_CSV.open("r", encoding="utf-8", newline="") as f:
        flagged = [r for r in csv.DictReader(f) if str(r.get("flagged", "")).lower() == "true"]

    grouped: dict[tuple[tuple[str, str], tuple[str, str]], list[dict[str, str]]] = collections.defaultdict(list)
    for r in flagged:
        ga = (r["dataset_a"], r["group_a"])
        gb = (r["dataset_b"], r["group_b"])
        if ga <= gb:
            key = (ga, gb)
            norm = dict(r)
        else:
            key = (gb, ga)
            norm = {
                **r,
                "clip_a": r["clip_b"],
                "dataset_a": r["dataset_b"],
                "group_a": r["group_b"],
                "label_a": r["label_b"],
                "clip_b": r["clip_a"],
                "dataset_b": r["dataset_a"],
                "group_b": r["group_a"],
                "label_b": r["label_a"],
            }
        grouped[key].append(norm)

    pairs: list[dict[str, Any]] = []
    for (ga, gb), items in grouped.items():
        items.sort(
            key=lambda x: (-float(x["mean_emb_cosine"]), -float(x["max_frame_cosine"]), int(x["min_phash_hamming"]))
        )
        best = items[0]
        reasons_set: set[str] = set()
        for it in items:
            for tok in it["reasons"].split(";"):
                if tok:
                    reasons_set.add(tok)
        pairs.append(
            {
                "dataset_a": ga[0],
                "group_a": ga[1],
                "dataset_b": gb[0],
                "group_b": gb[1],
                "max_mean_cos": max(float(x["mean_emb_cosine"]) for x in items),
                "max_frame_cos": max(float(x["max_frame_cosine"]) for x in items),
                "min_phash": min(int(x["min_phash_hamming"]) for x in items),
                "flagged_clip_pairs": len(items),
                "reasons": sorted(reasons_set),
                "default_clip_a": best["clip_a"].replace("\\", "/"),
                "default_clip_b": best["clip_b"].replace("\\", "/"),
                "clips_a": clips_by_group[ga],
                "clips_b": clips_by_group[gb],
                "pair_metrics": {
                    f"{x['clip_a'].replace(chr(92), '/')}|{x['clip_b'].replace(chr(92), '/')}": {
                        "mean_cos": float(x["mean_emb_cosine"]),
                        "max_frame_cos": float(x["max_frame_cosine"]),
                        "min_phash": int(x["min_phash_hamming"]),
                        "reasons": x["reasons"],
                    }
                    for x in items
                },
            }
        )
    pairs.sort(key=lambda p: (-p["max_mean_cos"], -p["max_frame_cos"], p["min_phash"]))
    for i, p in enumerate(pairs, start=1):
        p["pair_id"] = i
    return pairs, video_map


def load_accident_vs_scad_pairs() -> tuple[list[dict[str, Any]], dict[str, pathlib.Path]]:
    with ACC_CAND_CSV.open("r", encoding="utf-8", newline="") as f:
        rows = [r for r in csv.DictReader(f) if str(r.get("flagged", "")).lower() == "true"]

    rows.sort(key=lambda r: (-float(r["max_frame_cosine"]), -float(r["mean_emb_cosine"]), int(r["min_phash_hamming"])))
    pairs: list[dict[str, Any]] = []
    video_map: dict[str, pathlib.Path] = {}

    for i, r in enumerate(rows, start=1):
        acc_rel = r["acc_rel_path"].replace("\\", "/")
        scad_rel = r["best_scad_clip"].replace("\\", "/")
        acc_key = f"acc_preview/{pathlib.Path(acc_rel).stem}.mp4"
        video_map[scad_rel] = SCAD_H264_DIR / scad_rel
        # Accident preview is built lazily on request
        pairs.append(
            {
                "pair_id": i,
                "acc_rel_path": acc_rel,
                "acc_source_prefix": r["acc_source_prefix"],
                "acc_type": r["acc_type"],
                "acc_time": float(r["acc_time"]),
                "acc_duration": float(r["acc_duration"]),
                "acc_split_iid": r["acc_split_iid"],
                "acc_split_geo": r["acc_split_geo"],
                "best_scad_clip": scad_rel,
                "scad_dataset": r["scad_dataset"],
                "scad_group": r["scad_group"],
                "scad_label": r["scad_label"],
                "max_mean_cos": float(r["mean_emb_cosine"]),
                "max_frame_cos": float(r["max_frame_cosine"]),
                "min_phash": int(r["min_phash_hamming"]),
                "reasons": [tok for tok in r["reasons"].split(";") if tok],
                "default_clip_a": acc_key,
                "default_clip_b": scad_rel,
                "clips_a": [
                    {
                        "rel_path": acc_key,
                        "filename": f"{pathlib.Path(acc_rel).name} (6s @ {float(r['acc_time']):.1f}s)",
                        "label": r["acc_type"],
                    }
                ],
                "clips_b": [
                    {
                        "rel_path": scad_rel,
                        "filename": pathlib.Path(scad_rel).name,
                        "label": r["scad_label"],
                    }
                ],
                "dataset_a": "ACCIDENT",
                "group_a": f"{r['acc_source_prefix']} ({r['acc_type']}, {r['acc_split_iid']}/{r['acc_split_geo']})",
                "dataset_b": r["scad_dataset"],
                "group_b": r["scad_group"],
                "flagged_clip_pairs": 1,
                "pair_metrics": {
                    f"{acc_key}|{scad_rel}": {
                        "mean_cos": float(r["mean_emb_cosine"]),
                        "max_frame_cos": float(r["max_frame_cosine"]),
                        "min_phash": int(r["min_phash_hamming"]),
                        "reasons": r["reasons"],
                    }
                },
            }
        )
    return pairs, video_map


class DedupStore:
    def __init__(
        self,
        mode: str,
        pairs: list[dict[str, Any]],
        video_map: dict[str, pathlib.Path],
        decisions_path: pathlib.Path,
    ) -> None:
        self.mode = mode
        self.pairs = pairs
        self.by_id = {p["pair_id"]: p for p in pairs}
        self.video_map = video_map
        self.decisions_path = decisions_path
        self.valid_decisions = ACC_VALID if mode == "accident_vs_scad" else INTRA_VALID
        self.cols = ACC_COLS if mode == "accident_vs_scad" else INTRA_COLS
        self.lock = threading.RLock()
        self._preview_locks: dict[str, threading.Lock] = {}
        self.acc_lookup: dict[str, dict[str, Any]] = {
            p["default_clip_a"]: p for p in pairs if mode == "accident_vs_scad"
        }
        self.decisions: dict[int, dict[str, str]] = {}
        self.undo_stack: list[dict[str, Any]] = []
        if mode == "accident_vs_scad":
            ACC_PREVIEW_CACHE.mkdir(parents=True, exist_ok=True)
        self._load()

    def _load(self) -> None:
        if not self.decisions_path.exists():
            return
        with self.decisions_path.open("r", encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                try:
                    pid = int(row["pair_id"])
                except (KeyError, ValueError):
                    continue
                dec = str(row.get("decision", "")).strip().lower()
                if pid in self.by_id and dec in self.valid_decisions:
                    self.decisions[pid] = {c: str(row.get(c, "")) for c in self.cols}
                    self.decisions[pid]["pair_id"] = str(pid)
                    self.decisions[pid]["decision"] = dec

    def _persist_locked(self) -> None:
        self.decisions_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.decisions_path.with_suffix(".csv.tmp")
        with tmp.open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=self.cols)
            w.writeheader()
            for p in self.pairs:
                pid = p["pair_id"]
                if pid in self.decisions:
                    w.writerow(self.decisions[pid])
        os.replace(tmp, self.decisions_path)

    def ensure_video(self, rel: str) -> pathlib.Path | None:
        if rel in self.video_map and self.video_map[rel].exists():
            return self.video_map[rel]
        if self.mode == "accident_vs_scad" and rel in self.acc_lookup:
            p = self.acc_lookup[rel]
            out = ACC_PREVIEW_CACHE / pathlib.Path(rel).name
            if out.exists() and out.stat().st_size > 0:
                return out
            with self.lock:
                lk = self._preview_locks.setdefault(rel, threading.Lock())
            with lk:
                if out.exists() and out.stat().st_size > 0:
                    return out
                src = ACCIDENT_DIR / p["acc_rel_path"]
                start = max(0.0, float(p["acc_time"]) - 3.0)
                tmp = out.with_suffix(".mp4.tmp")
                proc = subprocess.run(
                    [
                        "ffmpeg", "-v", "error", "-y",
                        "-ss", f"{start:.3f}",
                        "-t", "6.0",
                        "-i", str(src),
                        "-vf", "scale='min(1280,iw)':-2,scale=trunc(iw/2)*2:trunc(ih/2)*2",
                        "-c:v", "libx264", "-preset", "ultrafast", "-crf", "23",
                        "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-an",
                        "-f", "mp4",
                        str(tmp),
                    ],
                    capture_output=True,
                    text=True,
                    timeout=60,
                )
                if proc.returncode != 0 or not tmp.exists() or tmp.stat().st_size == 0:
                    tmp.unlink(missing_ok=True)
                    raise RuntimeError(f"Preview transcode failed: {proc.stderr.strip()}")
                os.replace(tmp, out)
                return out
        return None

    def get_counts(self) -> dict[str, int]:
        with self.lock:
            cnt = collections.Counter(v["decision"] for v in self.decisions.values())
            total = len(self.pairs)
            reviewed = len(self.decisions)
            base = {
                "total": total,
                "reviewed": reviewed,
                "remaining": total - reviewed,
                "undo_depth": len(self.undo_stack),
            }
            for k in sorted(self.valid_decisions):
                base[k] = cnt[k]
            return base

    def first_unreviewed_pair_id(self) -> int:
        with self.lock:
            for p in self.pairs:
                if p["pair_id"] not in self.decisions:
                    return p["pair_id"]
            return self.pairs[0]["pair_id"] if self.pairs else 1

    def get_state(self) -> dict[str, Any]:
        with self.lock:
            items = [
                {
                    "pair_id": p["pair_id"],
                    "label": f"{p['dataset_a']}/{p['group_a']} ↔ {p['dataset_b']}/{p['group_b']}",
                    "max_frame_cos": round(p["max_frame_cos"], 4),
                    "max_mean_cos": round(p["max_mean_cos"], 4),
                    "min_phash": p["min_phash"],
                    "decision": self.decisions[p["pair_id"]]["decision"] if p["pair_id"] in self.decisions else "",
                }
                for p in self.pairs
            ]
        return {
            "mode": self.mode,
            "total": len(self.pairs),
            "counts": self.get_counts(),
            "first_unreviewed_pair_id": self.first_unreviewed_pair_id(),
            "pairs": items,
        }

    def get_pair(self, pid: int) -> dict[str, Any] | None:
        p = self.by_id.get(pid)
        if not p:
            return None
        with self.lock:
            d = self.decisions.get(pid)
            decision = d["decision"] if d else ""
            note = d["note"] if d else ""
            updated_utc = d["updated_utc"] if d else ""
        return {**p, "mode": self.mode, "decision": decision, "note": note, "updated_utc": updated_utc, "counts": self.get_counts()}

    def save(self, pid: int, decision: str, note: str = "") -> dict[str, Any]:
        p = self.by_id.get(pid)
        if not p:
            raise KeyError(f"Unknown pair_id: {pid}")
        dec = decision.strip().lower()
        if dec not in self.valid_decisions:
            raise ValueError(f"Invalid decision: {decision}")
        with self.lock:
            prev = dict(self.decisions[pid]) if pid in self.decisions else None
            self.undo_stack.append({"pair_id": pid, "previous": prev})
            if self.mode == "accident_vs_scad":
                self.decisions[pid] = {
                    "pair_id": str(pid),
                    "acc_rel_path": p["acc_rel_path"],
                    "acc_source_prefix": p["acc_source_prefix"],
                    "best_scad_clip": p["best_scad_clip"],
                    "decision": dec,
                    "note": note.strip()[:500],
                    "updated_utc": utc_now(),
                }
            else:
                self.decisions[pid] = {
                    "pair_id": str(pid),
                    "dataset_a": p["dataset_a"],
                    "group_a": p["group_a"],
                    "dataset_b": p["dataset_b"],
                    "group_b": p["group_b"],
                    "decision": dec,
                    "note": note.strip()[:500],
                    "updated_utc": utc_now(),
                }
            self._persist_locked()
        return {"ok": True, "pair_id": pid, "decision": dec, "counts": self.get_counts()}

    def undo(self) -> dict[str, Any]:
        with self.lock:
            if not self.undo_stack:
                return {"ok": False, "counts": self.get_counts()}
            act = self.undo_stack.pop()
            pid = act["pair_id"]
            prev = act["previous"]
            if prev is None:
                self.decisions.pop(pid, None)
            else:
                self.decisions[pid] = prev
            self._persist_locked()
            return {"ok": True, "pair_id": pid, "restored_decision": prev["decision"] if prev else "", "counts": self.get_counts()}


def build_html(mode: str) -> str:
    if mode == "accident_vs_scad":
        title = "SCAD vs. ACCIDENT Overlap Review"
        stats_html = """
          <span>Reviewed: <b id="s-rev">0</b> / <b id="s-tot">0</b></span>
          <span>Overlap (Exclude): <b id="s-ov" style="color:#ffaba8">0</b></span>
          <span>Distinct (Keep): <b id="s-dk" style="color:#b4f1be">0</b></span>
        """
        btns_html = """
          <button class="b-drop" id="btn-ov"><span class="kbd">1 / X</span>Overlap — Exclude ACCIDENT Source</button>
          <button class="b-dist" id="btn-dk"><span class="kbd">2 / K</span>Distinct — Keep in ACCIDENT</button>
          <button class="b-play" id="btn-play"><span class="kbd">V</span>Play / Pause Both</button>
        """
        csv_hint = "artifacts_v2/scad_vs_accident_decisions.csv"
    else:
        title = "SCAD Intra-Dataset Duplicate Review"
        stats_html = """
          <span>Reviewed: <b id="s-rev">0</b> / <b id="s-tot">0</b></span>
          <span>Drop A: <b id="s-da">0</b></span>
          <span>Drop B: <b id="s-db">0</b></span>
          <span>Same Camera: <b id="s-m">0</b></span>
          <span>Distinct: <b id="s-k">0</b></span>
        """
        btns_html = """
          <button class="b-drop" id="btn-da"><span class="kbd">1</span>Drop Group A (Keep B)</button>
          <button class="b-drop" id="btn-db"><span class="kbd">2</span>Drop Group B (Keep A)</button>
          <button class="b-merge" id="btn-m"><span class="kbd">M</span>Same Camera (Merge)</button>
          <button class="b-dist" id="btn-k"><span class="kbd">K</span>Distinct (Keep Separate)</button>
          <button class="b-play" id="btn-play"><span class="kbd">V</span>Play / Pause Both</button>
        """
        csv_hint = "artifacts_v2/scad_intra_dedup_decisions.csv"

    return HTML_TEMPLATE.replace("__TITLE__", title).replace("__MODE__", mode).replace("__STATS__", stats_html).replace("__BTNS__", btns_html).replace("__CSV_HINT__", csv_hint)


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>__TITLE__</title>
<style>
  :root {
    --bg:#0d1117; --panel:#161b22; --panel-2:#1f2630; --border:#30363d;
    --text:#e6edf3; --muted:#8b949e;
    --red:#f85149; --red-bg:rgba(248,81,73,0.16);
    --amber:#d29922; --amber-bg:rgba(210,153,34,0.16);
    --green:#3fb950; --green-bg:rgba(63,185,80,0.16);
    --blue:#58a6ff; --blue-bg:rgba(88,166,255,0.16);
  }
  * { box-sizing:border-box; }
  html, body { margin:0; padding:0; background:var(--bg); color:var(--text); font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif; }
  .topbar { display:flex; flex-wrap:wrap; align-items:center; justify-content:space-between; gap:12px; padding:12px 20px; background:var(--panel); border-bottom:1px solid var(--border); }
  .topbar h1 { font-size:16px; margin:0; }
  .stats { display:flex; flex-wrap:wrap; gap:14px; font-size:13px; color:var(--muted); }
  .stats b { color:var(--text); }
  .progress { height:4px; background:#21262d; }
  .progress-bar { height:100%; background:linear-gradient(90deg,var(--blue),var(--green)); width:0%; transition:width .2s; }
  .wrap { max-width:1560px; margin:0 auto; padding:14px 20px 28px; }
  .pair-nav { display:flex; flex-wrap:wrap; align-items:center; justify-content:space-between; gap:10px; margin-bottom:12px; }
  .pair-title { display:flex; align-items:center; gap:10px; flex-wrap:wrap; }
  .pair-id { font-size:20px; font-weight:700; font-family:ui-monospace,Menlo,monospace; }
  .badge { font-size:11px; font-weight:700; padding:3px 9px; border-radius:6px; text-transform:uppercase; border:1px solid var(--border); color:var(--muted); }
  .badge.drop_a, .badge.drop_b, .badge.overlap_exclude { color:#ffb3ae; background:var(--red-bg); border-color:var(--red); }
  .badge.merge_same_camera { color:#f6dc8d; background:var(--amber-bg); border-color:var(--amber); }
  .badge.distinct, .badge.distinct_keep { color:#b4f1be; background:var(--green-bg); border-color:var(--green); }
  .metrics-bar { display:flex; flex-wrap:wrap; align-items:center; gap:12px; padding:9px 14px; background:var(--panel); border:1px solid var(--border); border-radius:8px; margin-bottom:12px; font-size:13px; }
  .metric-pill { background:var(--panel-2); border:1px solid var(--border); border-radius:6px; padding:3px 9px; }
  .metric-pill b { color:var(--blue); }
  .reason-tag { background:var(--red-bg); color:#ffb3ae; border:1px solid rgba(248,81,73,0.45); border-radius:999px; padding:2px 8px; font-size:11px; font-weight:600; }
  .grid { display:grid; grid-template-columns:1fr 1fr; gap:14px; margin-bottom:12px; }
  @media (max-width:1000px) { .grid { grid-template-columns:1fr; } }
  .side { background:var(--panel); border:1px solid var(--border); border-radius:10px; overflow:hidden; display:flex; flex-direction:column; }
  .side-hdr { display:flex; justify-content:space-between; align-items:center; gap:8px; padding:10px 14px; background:var(--panel-2); border-bottom:1px solid var(--border); }
  .side-hdr h2 { font-size:13px; margin:0; font-family:ui-monospace,Menlo,monospace; }
  .side-hdr .cnt { font-size:12px; color:var(--muted); }
  .vid-wrap { background:#000; display:flex; justify-content:center; align-items:center; aspect-ratio:16/9; }
  .vid-wrap video { width:100%; height:100%; object-fit:contain; outline:none; }
  .pills { display:flex; flex-wrap:wrap; gap:6px; padding:10px 12px; border-top:1px solid var(--border); }
  .pill { font-size:11px; font-family:ui-monospace,Menlo,monospace; padding:4px 8px; border-radius:6px; border:1px solid var(--border); background:var(--bg); color:var(--muted); cursor:pointer; }
  .pill.active { background:var(--blue-bg); border-color:var(--blue); color:#d2e7ff; font-weight:700; }
  .actions { background:var(--panel); border:1px solid var(--border); border-radius:10px; padding:12px 14px; display:flex; flex-wrap:wrap; gap:10px; align-items:center; justify-content:space-between; }
  .btns { display:flex; flex-wrap:wrap; gap:8px; }
  button, select, input { font-family:inherit; font-size:13px; color:var(--text); background:var(--panel-2); border:1px solid var(--border); border-radius:7px; padding:8px 12px; }
  button { cursor:pointer; font-weight:600; }
  button:hover { border-color:#6e7681; background:#29323f; }
  .kbd { font-family:ui-monospace,Menlo,monospace; font-size:11px; background:rgba(255,255,255,0.09); border:1px solid rgba(255,255,255,0.2); border-radius:4px; padding:1px 6px; margin-right:4px; }
  .b-drop { background:var(--red-bg); border-color:var(--red); color:#ffb3ae; }
  .b-merge { background:var(--amber-bg); border-color:var(--amber); color:#f6dc8d; }
  .b-dist { background:var(--green-bg); border-color:var(--green); color:#b4f1be; }
  .b-play { background:var(--blue-bg); border-color:var(--blue); color:#cfe6ff; }
  .note-box { flex:1 1 240px; max-width:360px; }
  .note-box input { width:100%; }
  .hint { margin-top:8px; font-size:12px; color:var(--muted); display:flex; justify-content:space-between; flex-wrap:wrap; gap:8px; }
  .toast { position:fixed; bottom:18px; right:18px; padding:10px 14px; border-radius:8px; background:#21262d; border:1px solid var(--border); font-size:13px; opacity:0; pointer-events:none; transition:opacity .16s; }
  .toast.show { opacity:1; }
</style>
</head>
<body>
<div class="topbar">
  <h1>__TITLE__</h1>
  <div class="stats">__STATS__</div>
</div>
<div class="progress"><div class="progress-bar" id="prog"></div></div>
<div class="wrap">
  <div class="pair-nav">
    <div class="pair-title">
      <span class="pair-id" id="pid-label">Pair #—</span>
      <span class="badge" id="status-badge">Unreviewed</span>
    </div>
    <div style="display:flex;gap:8px;flex-wrap:wrap;align-items:center;">
      <select id="pair-sel"></select>
      <button id="btn-prev">← Prev</button>
      <button id="btn-next">Next →</button>
      <button id="btn-undo">↩ Undo</button>
    </div>
  </div>
  <div class="metrics-bar" id="metrics-bar"></div>
  <div class="grid">
    <div class="side">
      <div class="side-hdr"><h2 id="hdr-a">A</h2><span class="cnt" id="cnt-a"></span></div>
      <div class="vid-wrap"><video id="vid-a" controls loop playsinline muted></video></div>
      <div class="pills" id="pills-a"></div>
    </div>
    <div class="side">
      <div class="side-hdr"><h2 id="hdr-b">B</h2><span class="cnt" id="cnt-b"></span></div>
      <div class="vid-wrap"><video id="vid-b" controls loop playsinline muted></video></div>
      <div class="pills" id="pills-b"></div>
    </div>
  </div>
  <div class="actions">
    <div class="btns">__BTNS__</div>
    <div class="note-box"><input type="text" id="note-in" placeholder="Optional note..." /></div>
  </div>
  <div class="hint">
    <span>Press <b>V</b> to play/pause both videos in sync.</span>
    <span>Auto-saves to <code>__CSV_HINT__</code></span>
  </div>
</div>
<div class="toast" id="toast"></div>
<script>
const MODE = '__MODE__';
const S = { pairs: [], curPid: 1, pair: null, selA: '', selB: '' };

function toast(msg) {
  const el = document.getElementById('toast');
  el.textContent = msg; el.classList.add('show');
  clearTimeout(toast._t);
  toast._t = setTimeout(() => el.classList.remove('show'), 1800);
}
function updateCounts(c) {
  document.getElementById('s-rev').textContent = c.reviewed;
  document.getElementById('s-tot').textContent = c.total;
  if (MODE === 'accident_vs_scad') {
    document.getElementById('s-ov').textContent = c.overlap_exclude || 0;
    document.getElementById('s-dk').textContent = c.distinct_keep || 0;
  } else {
    document.getElementById('s-da').textContent = c.drop_a || 0;
    document.getElementById('s-db').textContent = c.drop_b || 0;
    document.getElementById('s-m').textContent = c.merge_same_camera || 0;
    document.getElementById('s-k').textContent = c.distinct || 0;
  }
  document.getElementById('prog').style.width = (c.total ? (100*c.reviewed/c.total) : 0).toFixed(1) + '%';
  document.getElementById('btn-undo').disabled = c.undo_depth === 0;
}
async function refreshState() {
  const data = await (await fetch('/api/state')).json();
  S.pairs = data.pairs;
  updateCounts(data.counts);
  const sel = document.getElementById('pair-sel');
  sel.innerHTML = '';
  for (const it of S.pairs) {
    const opt = document.createElement('option');
    opt.value = it.pair_id;
    const mark = it.decision ? `[${it.decision}] ` : '';
    const score = MODE === 'accident_vs_scad' ? `fcos ${it.max_frame_cos}` : `cos ${it.max_mean_cos}`;
    opt.textContent = `#${it.pair_id} ${mark}${it.label} (${score})`;
    sel.appendChild(opt);
  }
  sel.value = S.curPid;
  return data;
}
function renderMetrics() {
  const p = S.pair; if (!p) return;
  const tags = p.reasons.map(r => `<span class="reason-tag">${r}</span>`).join(' ');
  document.getElementById('metrics-bar').innerHTML = `
    <span class="metric-pill">Max frame cos: <b>${p.max_frame_cos.toFixed(4)}</b></span>
    <span class="metric-pill">Mean cos: <b>${p.max_mean_cos.toFixed(4)}</b></span>
    <span class="metric-pill">Min pHash: <b>${p.min_phash}</b></span>
    ${tags}
  `;
}
function setVideo(side, relPath) {
  if (side === 'a') S.selA = relPath; else S.selB = relPath;
  const vid = document.getElementById(side === 'a' ? 'vid-a' : 'vid-b');
  vid.src = '/video/' + relPath.split('/').map(encodeURIComponent).join('/');
  vid.load();
  const pills = document.getElementById(side === 'a' ? 'pills-a' : 'pills-b').children;
  for (const el of pills) el.classList.toggle('active', el.dataset.rel === relPath);
  renderMetrics();
}
function renderPills(side, clips, activeRel) {
  const host = document.getElementById(side === 'a' ? 'pills-a' : 'pills-b');
  host.innerHTML = '';
  for (const c of clips) {
    const btn = document.createElement('button');
    btn.className = 'pill' + (c.rel_path === activeRel ? ' active' : '');
    btn.dataset.rel = c.rel_path;
    btn.textContent = `${c.filename} (${c.label})`;
    btn.addEventListener('click', () => setVideo(side, c.rel_path));
    host.appendChild(btn);
  }
}
async function loadPair(pid) {
  S.curPid = pid;
  document.getElementById('pair-sel').value = pid;
  const p = await (await fetch('/api/pair/' + pid)).json();
  S.pair = p;
  document.getElementById('pid-label').textContent = `Pair #${p.pair_id} / ${p.counts.total}`;
  const badge = document.getElementById('status-badge');
  badge.className = 'badge ' + (p.decision || '');
  badge.textContent = p.decision ? p.decision.replaceAll('_', ' ') : 'Unreviewed';
  document.getElementById('note-in').value = p.note || '';
  document.getElementById('hdr-a').textContent = `A: ${p.dataset_a} / ${p.group_a}`;
  document.getElementById('cnt-a').textContent = `${p.clips_a.length} clip(s)`;
  document.getElementById('hdr-b').textContent = `B: ${p.dataset_b} / ${p.group_b}`;
  document.getElementById('cnt-b').textContent = `${p.clips_b.length} clip(s)`;
  renderPills('a', p.clips_a, p.default_clip_a);
  renderPills('b', p.clips_b, p.default_clip_b);
  setVideo('a', p.default_clip_a);
  setVideo('b', p.default_clip_b);
  updateCounts(p.counts);
}
function togglePlayBoth() {
  const va = document.getElementById('vid-a');
  const vb = document.getElementById('vid-b');
  if (va.paused || vb.paused) { va.currentTime = 0; vb.currentTime = 0; va.play().catch(()=>{}); vb.play().catch(()=>{}); }
  else { va.pause(); vb.pause(); }
}
async function decide(dec) {
  const note = document.getElementById('note-in').value;
  const res = await (await fetch('/api/decision', { method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({pair_id:S.curPid, decision:dec, note}) })).json();
  if (!res.ok) { toast('Save failed'); return; }
  toast(`Pair #${S.curPid} → ${dec}`);
  await refreshState();
  if (S.curPid < S.pairs.length) await loadPair(S.curPid + 1);
  else await loadPair(S.curPid);
}
async function undo() {
  const res = await (await fetch('/api/undo', { method:'POST' })).json();
  if (!res.ok) { toast('Nothing to undo'); return; }
  await refreshState(); await loadPair(res.pair_id);
  toast(`Undid pair #${res.pair_id}`);
}
if (MODE === 'accident_vs_scad') {
  document.getElementById('btn-ov').addEventListener('click', () => decide('overlap_exclude'));
  document.getElementById('btn-dk').addEventListener('click', () => decide('distinct_keep'));
} else {
  document.getElementById('btn-da').addEventListener('click', () => decide('drop_a'));
  document.getElementById('btn-db').addEventListener('click', () => decide('drop_b'));
  document.getElementById('btn-m').addEventListener('click', () => decide('merge_same_camera'));
  document.getElementById('btn-k').addEventListener('click', () => decide('distinct'));
}
document.getElementById('btn-play').addEventListener('click', togglePlayBoth);
document.getElementById('btn-undo').addEventListener('click', undo);
document.getElementById('btn-prev').addEventListener('click', () => { if (S.curPid > 1) loadPair(S.curPid - 1); });
document.getElementById('btn-next').addEventListener('click', () => { if (S.curPid < S.pairs.length) loadPair(S.curPid + 1); });
document.getElementById('pair-sel').addEventListener('change', e => loadPair(parseInt(e.target.value, 10)));
document.addEventListener('keydown', e => {
  const tag = (e.target && e.target.tagName || '').toLowerCase();
  if (tag === 'input' || tag === 'textarea' || tag === 'select') return;
  const k = e.key.toLowerCase();
  if (MODE === 'accident_vs_scad') {
    if (k === '1' || k === 'x') { e.preventDefault(); decide('overlap_exclude'); }
    else if (k === '2' || k === 'k') { e.preventDefault(); decide('distinct_keep'); }
  } else {
    if (k === '1') { e.preventDefault(); decide('drop_a'); }
    else if (k === '2') { e.preventDefault(); decide('drop_b'); }
    else if (k === 'm') { e.preventDefault(); decide('merge_same_camera'); }
    else if (k === 'k') { e.preventDefault(); decide('distinct'); }
  }
  if (k === 'v') { e.preventDefault(); togglePlayBoth(); }
  else if (k === 'z') { e.preventDefault(); undo(); }
  else if (e.key === 'ArrowLeft' && S.curPid > 1) { e.preventDefault(); loadPair(S.curPid - 1); }
  else if (e.key === 'ArrowRight' && S.curPid < S.pairs.length) { e.preventDefault(); loadPair(S.curPid + 1); }
});
(async function init() {
  const st = await refreshState();
  if (st.total > 0) await loadPair(st.first_unreviewed_pair_id || 1);
})();
</script>
</body>
</html>
"""


class ThreadingHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def make_handler(store: DedupStore):
    page_html = build_html(store.mode).encode("utf-8")

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def _send_json(self, code: int, obj: Any) -> None:
            raw = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(raw)

        def _send_video(self, path: pathlib.Path) -> None:
            size = path.stat().st_size
            rng = self.headers.get("Range")
            if rng:
                m = re.match(r"bytes=(\d*)-(\d*)", rng.strip())
                if m:
                    s_str, e_str = m.group(1), m.group(2)
                    if s_str == "" and e_str != "":
                        start = max(0, size - int(e_str))
                        end = size - 1
                    else:
                        start = int(s_str) if s_str else 0
                        end = int(e_str) if e_str else size - 1
                    if start >= size or end < start:
                        self.send_response(416)
                        self.send_header("Content-Range", f"bytes */{size}")
                        self.end_headers()
                        return
                    end = min(end, size - 1)
                    chunk_len = end - start + 1
                    self.send_response(206)
                    self.send_header("Content-Type", "video/mp4")
                    self.send_header("Accept-Ranges", "bytes")
                    self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
                    self.send_header("Content-Length", str(chunk_len))
                    self.send_header("Cache-Control", "no-store")
                    self.end_headers()
                    with path.open("rb") as f:
                        f.seek(start)
                        rem = chunk_len
                        while rem > 0:
                            buf = f.read(min(65536, rem))
                            if not buf:
                                break
                            self.wfile.write(buf)
                            rem -= len(buf)
                    return

            self.send_response(200)
            self.send_header("Content-Type", "video/mp4")
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(size))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            with path.open("rb") as f:
                while True:
                    buf = f.read(65536)
                    if not buf:
                        break
                    self.wfile.write(buf)

        def do_GET(self) -> None:
            path = urllib.parse.urlparse(self.path).path
            if path in ("/", "/index.html"):
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(page_html)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(page_html)
                return
            if path == "/api/state":
                self._send_json(200, store.get_state())
                return
            m = re.fullmatch(r"/api/pair/(\d+)", path)
            if m:
                data = store.get_pair(int(m.group(1)))
                self._send_json(200 if data else 404, data or {"error": "not_found"})
                return
            if path.startswith("/video/"):
                rel = urllib.parse.unquote(path[len("/video/"):]).replace("\\", "/")
                try:
                    vp = store.ensure_video(rel)
                except Exception as exc:
                    self._send_json(500, {"error": str(exc)})
                    return
                if vp and vp.exists():
                    self._send_video(vp)
                else:
                    self._send_json(404, {"error": "video_not_found"})
                return
            self._send_json(404, {"error": "not_found"})

        def do_POST(self) -> None:
            path = urllib.parse.urlparse(self.path).path
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8")) if length > 0 else {}
            if path == "/api/decision":
                try:
                    res = store.save(int(body["pair_id"]), str(body["decision"]), str(body.get("note", "")))
                    self._send_json(200, res)
                except Exception as exc:
                    self._send_json(400, {"ok": False, "error": str(exc)})
                return
            if path == "/api/undo":
                self._send_json(200, store.undo())
                return
            self._send_json(404, {"ok": False, "error": "not_found"})

    return Handler


def run_self_test(mode: str) -> int:
    print(f"Running dedup_review.py ({mode}) self-test...")
    if mode == "accident_vs_scad":
        pairs, video_map = load_accident_vs_scad_pairs()
        sample_dec = "overlap_exclude"
    else:
        pairs, video_map = load_intra_scad_pairs()
        sample_dec = "drop_b"
    assert len(pairs) > 0, f"No pairs found for mode={mode}"
    with tempfile.TemporaryDirectory(prefix="dedup_test_") as td:
        store = DedupStore(mode, pairs, video_map, pathlib.Path(td) / "decisions.csv")
        srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(store))
        port = srv.server_address[1]
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        base = f"http://127.0.0.1:{port}"
        try:
            st = json.loads(urllib.request.urlopen(base + "/api/state").read().decode("utf-8"))
            assert st["total"] == len(pairs)
            p1 = json.loads(urllib.request.urlopen(base + "/api/pair/1").read().decode("utf-8"))
            for side_key in ("default_clip_a", "default_clip_b"):
                vid_rel = urllib.parse.quote(p1[side_key], safe="/")
                req = urllib.request.Request(base + f"/video/{vid_rel}", headers={"Range": "bytes=0-1023"})
                resp = urllib.request.urlopen(req)
                chunk = resp.read()
                assert resp.status == 206 and len(chunk) == 1024
            s_req = urllib.request.Request(
                base + "/api/decision",
                data=json.dumps({"pair_id": 1, "decision": sample_dec, "note": "test"}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            assert json.loads(urllib.request.urlopen(s_req).read().decode("utf-8"))["counts"][sample_dec] == 1
            u_req = urllib.request.Request(base + "/api/undo", data=b"{}", method="POST")
            assert json.loads(urllib.request.urlopen(u_req).read().decode("utf-8"))["counts"]["reviewed"] == 0
        finally:
            srv.shutdown()
            srv.server_close()
    print(f"SELF-TEST PASSED! ({mode}, {len(pairs)} pairs, HTTP 206 preview streaming, save & undo verified)")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Side-by-side deduplication review dashboard")
    parser.add_argument("--mode", choices=["intra_scad", "accident_vs_scad"], default="intra_scad")
    parser.add_argument("--port", type=int, default=8766)
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()

    if args.self_test:
        return run_self_test(args.mode)

    if args.mode == "accident_vs_scad":
        pairs, video_map = load_accident_vs_scad_pairs()
        dec_csv = ACC_DECISIONS_CSV
    else:
        pairs, video_map = load_intra_scad_pairs()
        dec_csv = INTRA_DECISIONS_CSV

    store = DedupStore(args.mode, pairs, video_map, dec_csv)
    srv = ThreadingHTTPServer((args.host, args.port), make_handler(store))
    print(f"Dedup Review ({args.mode}) running at http://{args.host}:{args.port}/ ({len(pairs)} pairs)")
    print(f"Decisions saved to: {dec_csv}")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down...")
    finally:
        srv.shutdown()
        srv.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
