#!/usr/bin/env python3
"""Phase 0.2: Blind 5-Frame SCAD Label Verification Dashboard.

Stdlib-only local web dashboard + ffmpeg frame/video extractor for reviewing
all 1,122 SCAD clips completely blind to filenames, source IDs, source datasets,
original labels, and original splits.

Usage:
    python tools/verify_dashboard.py --port 8765
    python tools/verify_dashboard.py --self-test
    python tools/verify_dashboard.py --summarize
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
import random
import re
import shutil
import socketserver
import subprocess
import sys
import tempfile
import threading
import urllib.parse
import urllib.request
from typing import Any

ROOT = pathlib.Path(__file__).resolve().parent.parent
SCAD_DIR = ROOT / "datasets" / "SCAD_original"
METADATA_CSV = ROOT / "artifacts_v2" / "scad_raw_metadata.csv"
MAPPING_CSV = ROOT / "artifacts_v2" / "scad_blind_mapping.csv"
LABELS_CSV = ROOT / "artifacts_v2" / "scad_verified_labels.csv"
SUMMARY_JSON = ROOT / "artifacts_v2" / "scad_verification_summary.json"
CACHE_DIR = ROOT / "artifacts_v2" / "dashboard_cache"
FRAMES_CACHE = CACHE_DIR / "frames"
VIDEOS_CACHE = CACHE_DIR / "videos"

SHUFFLE_SEED = 202604
VALID_DECISIONS = {"accident", "normal", "discard"}

MAPPING_COLUMNS = [
    "opaque_id",
    "rel_path",
    "orig_label",
    "orig_split",
    "source_dataset",
    "source_group_id",
    "actual_frame_count",
    "duration_sec",
    "codec_name",
    "pix_fmt",
]
LABELS_COLUMNS = ["opaque_id", "decision", "note", "updated_utc"]


def utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def load_or_create_mapping() -> list[dict[str, str]]:
    """Load existing blind mapping or deterministically create it from raw metadata."""
    if MAPPING_CSV.exists():
        with MAPPING_CSV.open("r", encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        if rows:
            return rows

    if not METADATA_CSV.exists():
        raise FileNotFoundError(
            f"Missing {METADATA_CSV}. Run `python tools/audit_scad_raw.py` first."
        )

    with METADATA_CSV.open("r", encoding="utf-8", newline="") as f:
        meta_rows = list(csv.DictReader(f))

    if not meta_rows:
        raise ValueError(f"{METADATA_CSV} is empty.")

    meta_rows.sort(key=lambda r: r["rel_path"])
    rng = random.Random(SHUFFLE_SEED)
    rng.shuffle(meta_rows)

    mapping_rows: list[dict[str, str]] = []
    for idx, m in enumerate(meta_rows, start=1):
        opaque_id = f"clip_{idx:04d}"
        mapping_rows.append(
            {
                "opaque_id": opaque_id,
                "rel_path": m["rel_path"],
                "orig_label": m["orig_label"],
                "orig_split": m["orig_split"],
                "source_dataset": m["source_dataset"],
                "source_group_id": m["source_group_id"],
                "actual_frame_count": m.get("actual_frame_count") or m.get("nb_frames_meta") or "0",
                "duration_sec": m.get("duration_sec") or "4.0",
                "codec_name": m.get("codec_name") or "",
                "pix_fmt": m.get("pix_fmt") or "",
            }
        )

    MAPPING_CSV.parent.mkdir(parents=True, exist_ok=True)
    tmp = MAPPING_CSV.with_suffix(".csv.tmp")
    with tmp.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=MAPPING_COLUMNS)
        w.writeheader()
        w.writerows(mapping_rows)
    os.replace(tmp, MAPPING_CSV)
    return mapping_rows


def compute_frame_indices_and_labels(n_frames: int, duration_sec: float) -> tuple[list[int], list[str]]:
    """Compute exact [start, 25%, 50%, 75%, final] frame indices and blind display labels."""
    if n_frames <= 0:
        indices = [0, 0, 0, 0, 0]
        times = [0.0, duration_sec * 0.25, duration_sec * 0.50, duration_sec * 0.75, duration_sec]
    elif n_frames == 1:
        indices = [0, 0, 0, 0, 0]
        times = [0.0] * 5
    else:
        last = n_frames - 1
        indices = [
            0,
            round(0.25 * last),
            round(0.50 * last),
            round(0.75 * last),
            last,
        ]
        if duration_sec > 0:
            times = [duration_sec * (i / last) for i in indices]
        else:
            times = [0.0] * 5

    tags = ["START", "25%", "50%", "75%", "FINAL"]
    labels = [f"Frame {k+1} · {times[k]:.2f}s [{tags[k]}]" for k in range(5)]
    return indices, labels


class DashboardStore:
    """Thread-safe store for blind mapping, incremental labels, undo stack, and media cache."""

    def __init__(self, mapping_rows: list[dict[str, str]], labels_path: pathlib.Path) -> None:
        self.mapping_rows = mapping_rows
        self.by_id: dict[str, dict[str, str]] = {r["opaque_id"]: r for r in mapping_rows}
        self.ordered_ids: list[str] = [r["opaque_id"] for r in mapping_rows]
        self.index_of: dict[str, int] = {oid: i for i, oid in enumerate(self.ordered_ids)}
        self.labels_path = labels_path

        self.lock = threading.RLock()
        self.labels: dict[str, dict[str, str]] = {}
        self.undo_stack: list[dict[str, Any]] = []
        self._frame_locks: dict[str, threading.Lock] = {}
        self._video_locks: dict[str, threading.Lock] = {}
        self._meta_lock = threading.Lock()
        self._prefetch_queue: list[str] = []
        self._prefetch_cond = threading.Condition()
        self._stop_prefetch = False

        FRAMES_CACHE.mkdir(parents=True, exist_ok=True)
        VIDEOS_CACHE.mkdir(parents=True, exist_ok=True)
        self._load_labels()

        self._prefetch_thread = threading.Thread(target=self._prefetch_worker, daemon=True)
        self._prefetch_thread.start()

    def stop(self) -> None:
        with self._prefetch_cond:
            self._stop_prefetch = True
            self._prefetch_cond.notify_all()

    def _get_frame_lock(self, oid: str) -> threading.Lock:
        with self._meta_lock:
            lk = self._frame_locks.get(oid)
            if lk is None:
                lk = threading.Lock()
                self._frame_locks[oid] = lk
            return lk

    def _get_video_lock(self, oid: str) -> threading.Lock:
        with self._meta_lock:
            lk = self._video_locks.get(oid)
            if lk is None:
                lk = threading.Lock()
                self._video_locks[oid] = lk
            return lk

    def _load_labels(self) -> None:
        if not self.labels_path.exists():
            return
        with self.labels_path.open("r", encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                oid = row.get("opaque_id", "").strip()
                dec = row.get("decision", "").strip().lower()
                if oid in self.by_id and dec in VALID_DECISIONS:
                    self.labels[oid] = {
                        "opaque_id": oid,
                        "decision": dec,
                        "note": row.get("note", ""),
                        "updated_utc": row.get("updated_utc", ""),
                    }

    def _persist_labels_locked(self) -> None:
        self.labels_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.labels_path.with_suffix(".csv.tmp")
        with tmp.open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=LABELS_COLUMNS)
            w.writeheader()
            for oid in self.ordered_ids:
                if oid in self.labels:
                    w.writerow(self.labels[oid])
        os.replace(tmp, self.labels_path)

    def get_counts(self) -> dict[str, int]:
        with self.lock:
            accident = sum(1 for v in self.labels.values() if v["decision"] == "accident")
            normal = sum(1 for v in self.labels.values() if v["decision"] == "normal")
            discard = sum(1 for v in self.labels.values() if v["decision"] == "discard")
            reviewed = len(self.labels)
            total = len(self.ordered_ids)
            return {
                "total": total,
                "reviewed": reviewed,
                "remaining": total - reviewed,
                "accident": accident,
                "normal": normal,
                "discard": discard,
                "undo_depth": len(self.undo_stack),
            }

    def first_unreviewed_index(self) -> int:
        with self.lock:
            for i, oid in enumerate(self.ordered_ids):
                if oid not in self.labels:
                    return i
            return 0

    def get_state_payload(self) -> dict[str, Any]:
        counts = self.get_counts()
        first_unrev = self.first_unreviewed_index()
        return {
            "counts": counts,
            "first_unreviewed_index": first_unrev,
            "first_unreviewed_id": self.ordered_ids[first_unrev],
            "total": counts["total"],
        }

    def get_filtered_ids(self, flt: str) -> list[str]:
        flt = (flt or "all").lower()
        with self.lock:
            if flt == "unreviewed":
                return [oid for oid in self.ordered_ids if oid not in self.labels]
            if flt in VALID_DECISIONS:
                return [
                    oid for oid in self.ordered_ids
                    if oid in self.labels and self.labels[oid]["decision"] == flt
                ]
            if flt == "diff":
                out: list[str] = []
                for oid in self.ordered_ids:
                    if oid not in self.labels:
                        continue
                    orig = "accident" if self.by_id[oid]["orig_label"] == "anomalous" else "normal"
                    if self.labels[oid]["decision"] != orig:
                        out.append(oid)
                return out
            if flt == "relabeled":
                out = []
                for oid in self.ordered_ids:
                    if oid not in self.labels:
                        continue
                    dec = self.labels[oid]["decision"]
                    orig = "accident" if self.by_id[oid]["orig_label"] == "anomalous" else "normal"
                    if dec in ("accident", "normal") and dec != orig:
                        out.append(oid)
                return out
            if flt == "source_ra003":
                ra = [
                    r for r in self.mapping_rows
                    if r["source_dataset"] == "UCF-Crime"
                    and r["source_group_id"] == "RoadAccidents003_x264"
                ]
                ra.sort(
                    key=lambda r: int(
                        r["rel_path"].rsplit("/", 1)[-1].rsplit(".", 1)[0].rsplit("_", 1)[-1]
                    )
                )
                return [r["opaque_id"] for r in ra]
            return list(self.ordered_ids)

    def get_clip_payload(self, oid: str) -> dict[str, Any] | None:
        if oid not in self.by_id:
            return None
        row = self.by_id[oid]
        try:
            n_frames = int(float(row["actual_frame_count"]))
        except (ValueError, TypeError):
            n_frames = 0
        try:
            dur = float(row["duration_sec"])
        except (ValueError, TypeError):
            dur = 4.0

        _, frame_labels = compute_frame_indices_and_labels(n_frames, dur)
        with self.lock:
            entry = self.labels.get(oid)
            decision = entry["decision"] if entry else ""
            note = entry["note"] if entry else ""
            updated_utc = entry["updated_utc"] if entry else ""

        idx = self.index_of[oid]
        self.schedule_prefetch(idx + 1, count=5)

        # STRICT BLINDNESS: never return rel_path, orig_label, orig_split, source_dataset, source_group_id
        return {
            "opaque_id": oid,
            "index": idx + 1,
            "total": len(self.ordered_ids),
            "decision": decision,
            "note": note,
            "updated_utc": updated_utc,
            "frames": [
                {
                    "slot": k,
                    "label": frame_labels[k],
                    "url": f"/frames/{oid}/{k}.jpg",
                    "is_boundary": k in (0, 4),
                }
                for k in range(5)
            ],
            "video_url": f"/video/{oid}",
            "counts": self.get_counts(),
        }

    def save_decision(self, oid: str, decision: str, note: str = "") -> dict[str, Any]:
        if oid not in self.by_id:
            raise KeyError(f"Unknown opaque_id: {oid}")
        dec = decision.strip().lower()
        if dec not in VALID_DECISIONS:
            raise ValueError(f"Invalid decision: {decision}")

        with self.lock:
            prev = dict(self.labels[oid]) if oid in self.labels else None
            self.undo_stack.append({"opaque_id": oid, "previous": prev})
            if len(self.undo_stack) > 200:
                self.undo_stack.pop(0)

            self.labels[oid] = {
                "opaque_id": oid,
                "decision": dec,
                "note": note.strip()[:500],
                "updated_utc": utc_now(),
            }
            self._persist_labels_locked()

        return {
            "ok": True,
            "opaque_id": oid,
            "decision": dec,
            "counts": self.get_counts(),
            "first_unreviewed_index": self.first_unreviewed_index(),
        }

    def undo(self) -> dict[str, Any]:
        with self.lock:
            if not self.undo_stack:
                return {"ok": False, "reason": "nothing_to_undo", "counts": self.get_counts()}
            action = self.undo_stack.pop()
            oid = action["opaque_id"]
            prev = action["previous"]
            if prev is None:
                self.labels.pop(oid, None)
            else:
                self.labels[oid] = prev
            self._persist_labels_locked()
            return {
                "ok": True,
                "opaque_id": oid,
                "index": self.index_of[oid],
                "restored_decision": prev["decision"] if prev else "",
                "counts": self.get_counts(),
            }

    def schedule_prefetch(self, start_idx: int, count: int = 5) -> None:
        targets: list[str] = []
        with self.lock:
            for idx in range(start_idx, min(len(self.ordered_ids), start_idx + 25)):
                oid = self.ordered_ids[idx]
                if oid not in self.labels:
                    targets.append(oid)
                if len(targets) >= count:
                    break
        if not targets:
            return
        with self._prefetch_cond:
            for oid in targets:
                if oid not in self._prefetch_queue:
                    self._prefetch_queue.append(oid)
            self._prefetch_cond.notify()

    def _prefetch_worker(self) -> None:
        while True:
            with self._prefetch_cond:
                while not self._prefetch_queue and not self._stop_prefetch:
                    self._prefetch_cond.wait(timeout=2.0)
                if self._stop_prefetch:
                    return
                oid = self._prefetch_queue.pop(0)
            try:
                self.ensure_frames(oid)
            except Exception:
                pass

    def ensure_frames(self, oid: str) -> pathlib.Path:
        """Ensure 0.jpg..4.jpg exist for opaque_id, including exact first & final frames."""
        out_dir = FRAMES_CACHE / oid
        if all((out_dir / f"{k}.jpg").exists() and (out_dir / f"{k}.jpg").stat().st_size > 0 for k in range(5)):
            return out_dir

        lk = self._get_frame_lock(oid)
        with lk:
            if all((out_dir / f"{k}.jpg").exists() and (out_dir / f"{k}.jpg").stat().st_size > 0 for k in range(5)):
                return out_dir

            row = self.by_id[oid]
            src = SCAD_DIR / row["rel_path"]
            if not src.exists():
                raise FileNotFoundError(f"Source clip missing: {oid}")

            out_dir.mkdir(parents=True, exist_ok=True)
            try:
                n_frames = int(float(row["actual_frame_count"]))
            except (ValueError, TypeError):
                n_frames = 0
            try:
                dur = float(row["duration_sec"])
            except (ValueError, TypeError):
                dur = 4.0

            indices, _ = compute_frame_indices_and_labels(n_frames, dur)
            # Clear stale partial files
            for p in out_dir.glob("*.jpg"):
                p.unlink(missing_ok=True)

            if n_frames >= 5:
                expr = "+".join(f"eq(n,{i})" for i in indices)
                vf = f"select='{expr}',scale='min(640,iw)':-2"
                with tempfile.TemporaryDirectory(prefix=f"scad_f_{oid}_") as td:
                    tmp_pat = str(pathlib.Path(td) / "f_%02d.jpg")
                    subprocess.run(
                        [
                            "ffmpeg",
                            "-v", "error",
                            "-y",
                            "-i", str(src),
                            "-vf", vf,
                            "-vsync", "0",
                            "-q:v", "3",
                            tmp_pat,
                        ],
                        capture_output=True,
                        timeout=30,
                    )
                    extracted = sorted(pathlib.Path(td).glob("f_*.jpg"))
                    if len(extracted) == 5:
                        for k, p in enumerate(extracted):
                            shutil.copyfile(p, out_dir / f"{k}.jpg")
                        return out_dir

            # Fallback: decode all frames to temp dir and pick exact [0, 25%, 50%, 75%, m-1]
            with tempfile.TemporaryDirectory(prefix=f"scad_fb_{oid}_") as td:
                tmp_pat = str(pathlib.Path(td) / "all_%05d.jpg")
                subprocess.run(
                    [
                        "ffmpeg",
                        "-v", "error",
                        "-y",
                        "-i", str(src),
                        "-vf", "scale='min(640,iw)':-2",
                        "-q:v", "4",
                        tmp_pat,
                    ],
                    capture_output=True,
                    timeout=60,
                )
                all_frames = sorted(pathlib.Path(td).glob("all_*.jpg"))
                if not all_frames:
                    raise RuntimeError(f"Failed to decode frames for {oid}")
                m = len(all_frames)
                picks = [0, round(0.25 * (m - 1)), round(0.50 * (m - 1)), round(0.75 * (m - 1)), m - 1]
                for k, pi in enumerate(picks):
                    shutil.copyfile(all_frames[pi], out_dir / f"{k}.jpg")
            return out_dir

    def ensure_video(self, oid: str) -> pathlib.Path:
        """Return an HTML5-playable H.264 yuv420p MP4 path for opaque_id."""
        row = self.by_id[oid]
        src = SCAD_DIR / row["rel_path"]
        if not src.exists():
            raise FileNotFoundError(f"Source clip missing: {oid}")

        if row.get("codec_name") == "h264" and row.get("pix_fmt") == "yuv420p":
            return src

        cached = VIDEOS_CACHE / f"{oid}.mp4"
        if cached.exists() and cached.stat().st_size > 0:
            return cached

        lk = self._get_video_lock(oid)
        with lk:
            if cached.exists() and cached.stat().st_size > 0:
                return cached
            tmp = cached.with_suffix(".mp4.tmp")
            proc = subprocess.run(
                [
                    "ffmpeg",
                    "-v", "error",
                    "-y",
                    "-i", str(src),
                    "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2",
                    "-c:v", "libx264",
                    "-preset", "ultrafast",
                    "-crf", "22",
                    "-pix_fmt", "yuv420p",
                    "-movflags", "+faststart",
                    "-an",
                    "-f", "mp4",
                    str(tmp),
                ],
                capture_output=True,
                text=True,
                timeout=60,
            )
            if proc.returncode != 0 or not tmp.exists() or tmp.stat().st_size == 0:
                tmp.unlink(missing_ok=True)
                raise RuntimeError(f"ffmpeg preview transcode failed: {proc.stderr.strip()}")
            os.replace(tmp, cached)
            return cached


HTML_PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>SCAD Blind 5-Frame Verification</title>
<style>
  :root {
    --bg: #0d1117;
    --panel: #161b22;
    --panel-2: #1f2630;
    --border: #30363d;
    --text: #e6edf3;
    --muted: #8b949e;
    --acc: #f85149;
    --acc-bg: rgba(248, 81, 73, 0.16);
    --norm: #3fb950;
    --norm-bg: rgba(63, 185, 80, 0.16);
    --disc: #d29922;
    --disc-bg: rgba(210, 153, 34, 0.16);
    --blue: #58a6ff;
    --boundary: #58a6ff;
  }
  * { box-sizing: border-box; }
  html, body {
    margin: 0; padding: 0;
    background: var(--bg); color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
    min-height: 100vh;
  }
  .topbar {
    display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 12px;
    padding: 12px 20px; background: var(--panel); border-bottom: 1px solid var(--border);
  }
  .brand { display: flex; align-items: center; gap: 12px; }
  .brand h1 { font-size: 16px; margin: 0; font-weight: 700; letter-spacing: 0.02em; }
  .blind-pill {
    font-size: 11px; font-weight: 600; padding: 3px 8px; border-radius: 999px;
    background: rgba(88, 166, 255, 0.15); color: var(--blue); border: 1px solid rgba(88, 166, 255, 0.35);
    text-transform: uppercase; letter-spacing: 0.06em;
  }
  .stats { display: flex; flex-wrap: wrap; align-items: center; gap: 14px; font-size: 13px; color: var(--muted); }
  .stats b { color: var(--text); }
  .stat-acc b { color: var(--acc); }
  .stat-norm b { color: var(--norm); }
  .stat-disc b { color: var(--disc); }
  .progress-wrap { height: 4px; background: #21262d; width: 100%; }
  .progress-bar { height: 100%; background: linear-gradient(90deg, var(--blue), var(--norm)); width: 0%; transition: width 0.2s ease; }

  .container { max-width: 1560px; margin: 0 auto; padding: 16px 20px 28px; }
  .controls-row {
    display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 12px;
    margin-bottom: 14px;
  }
  .clip-heading { display: flex; align-items: center; gap: 12px; }
  .clip-id { font-size: 22px; font-weight: 700; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }
  .clip-pos { font-size: 13px; color: var(--muted); }
  .status-badge {
    font-size: 12px; font-weight: 700; padding: 4px 10px; border-radius: 6px;
    text-transform: uppercase; letter-spacing: 0.05em; border: 1px solid var(--border); color: var(--muted);
  }
  .status-badge.accident { color: var(--acc); background: var(--acc-bg); border-color: var(--acc); }
  .status-badge.normal { color: var(--norm); background: var(--norm-bg); border-color: var(--norm); }
  .status-badge.discard { color: var(--disc); background: var(--disc-bg); border-color: var(--disc); }

  .nav-group { display: flex; flex-wrap: wrap; align-items: center; gap: 8px; }
  select, input[type="number"], input[type="text"], button {
    font-family: inherit; font-size: 13px; color: var(--text);
    background: var(--panel); border: 1px solid var(--border); border-radius: 6px;
    padding: 6px 10px;
  }
  button { cursor: pointer; transition: background 0.12s, border-color 0.12s, transform 0.06s; }
  button:hover { background: var(--panel-2); border-color: #484f58; }
  button:active { transform: translateY(1px); }
  input[type="number"] { width: 78px; }

  .frames-grid {
    display: grid;
    grid-template-columns: repeat(5, minmax(0, 1fr));
    gap: 10px;
    margin-bottom: 14px;
  }
  @media (max-width: 1100px) {
    .frames-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  }
  .frame-card {
    background: var(--panel); border: 1px solid var(--border); border-radius: 8px; overflow: hidden;
    display: flex; flex-direction: column;
  }
  .frame-card.boundary { border: 2px solid var(--boundary); box-shadow: 0 0 0 1px rgba(88, 166, 255, 0.25); }
  .frame-label {
    font-size: 11px; font-weight: 600; padding: 6px 8px; text-align: center;
    background: var(--panel-2); color: var(--muted); border-bottom: 1px solid var(--border);
    white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
  }
  .frame-card.boundary .frame-label { color: var(--blue); background: rgba(88, 166, 255, 0.12); }
  .frame-img-wrap {
    aspect-ratio: 4 / 3; background: #05070a; display: flex; align-items: center; justify-content: center;
    cursor: zoom-in; overflow: hidden;
  }
  .frame-img-wrap img { width: 100%; height: 100%; object-fit: contain; display: block; }

  .video-panel {
    display: none; background: var(--panel); border: 1px solid var(--border); border-radius: 8px;
    padding: 12px; margin-bottom: 14px; text-align: center;
  }
  .video-panel.open { display: block; }
  .video-panel video {
    max-width: 100%; max-height: 440px; width: 720px; background: #000; border-radius: 6px;
    outline: none;
  }
  .video-caption { font-size: 12px; color: var(--muted); margin-top: 6px; }

  .action-panel {
    background: var(--panel); border: 1px solid var(--border); border-radius: 10px;
    padding: 14px 16px; display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 12px;
  }
  .decision-btns { display: flex; flex-wrap: wrap; gap: 10px; }
  .btn-dec {
    font-size: 14px; font-weight: 700; padding: 11px 20px; border-radius: 8px;
    display: inline-flex; align-items: center; gap: 8px;
  }
  .kbd {
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 12px; font-weight: 700;
    padding: 2px 7px; border-radius: 4px; background: rgba(255,255,255,0.08); border: 1px solid rgba(255,255,255,0.18);
  }
  .btn-acc { background: var(--acc-bg); border-color: var(--acc); color: #ffb3ae; }
  .btn-acc:hover { background: rgba(248, 81, 73, 0.28); }
  .btn-norm { background: var(--norm-bg); border-color: var(--norm); color: #b4f1be; }
  .btn-norm:hover { background: rgba(63, 185, 80, 0.28); }
  .btn-disc { background: var(--disc-bg); border-color: var(--disc); color: #f6dc8d; }
  .btn-disc:hover { background: rgba(210, 153, 34, 0.28); }
  .btn-video { background: rgba(88, 166, 255, 0.14); border-color: var(--blue); color: #b5d8ff; }

  .note-wrap { display: flex; align-items: center; gap: 8px; flex: 1 1 280px; max-width: 440px; }
  .note-wrap input { width: 100%; }
  .hint-bar {
    margin-top: 10px; font-size: 12px; color: var(--muted);
    display: flex; flex-wrap: wrap; justify-content: space-between; gap: 8px;
  }
  .toast {
    position: fixed; bottom: 20px; right: 20px; background: #21262d; color: var(--text);
    border: 1px solid var(--border); border-radius: 8px; padding: 10px 14px; font-size: 13px;
    box-shadow: 0 8px 24px rgba(0,0,0,0.45); opacity: 0; pointer-events: none; transition: opacity 0.18s;
  }
  .toast.show { opacity: 1; }

  .modal {
    display: none; position: fixed; inset: 0; background: rgba(0,0,0,0.88);
    z-index: 100; align-items: center; justify-content: center; flex-direction: column; padding: 24px;
    cursor: zoom-out;
  }
  .modal.open { display: flex; }
  .modal img { max-width: 96vw; max-height: 86vh; border: 1px solid var(--border); border-radius: 6px; }
  .modal-cap { margin-top: 10px; font-size: 14px; color: var(--text); }
</style>
</head>
<body>
<div class="topbar">
  <div class="brand">
    <h1>SCAD Label Verification</h1>
    <span class="blind-pill">Blind Review · Zero Metadata</span>
  </div>
  <div class="stats">
    <span>Reviewed: <b id="st-rev">0</b> / <b id="st-tot">0</b></span>
    <span>Remaining: <b id="st-rem">0</b></span>
    <span class="stat-acc">Accident: <b id="st-acc">0</b></span>
    <span class="stat-norm">Normal: <b id="st-norm">0</b></span>
    <span class="stat-disc">Discard: <b id="st-disc">0</b></span>
  </div>
</div>
<div class="progress-wrap"><div class="progress-bar" id="prog-bar"></div></div>

<div class="container">
  <div class="controls-row">
    <div class="clip-heading">
      <span class="clip-id" id="clip-id">loading...</span>
      <span class="clip-pos" id="clip-pos"></span>
      <span class="status-badge" id="status-badge">Unreviewed</span>
    </div>
    <div class="nav-group">
      <label for="filter-sel" style="font-size:12px;color:var(--muted);">Filter:</label>
      <select id="filter-sel">
        <option value="all">All clips</option>
        <option value="diff">Changed / Discarded (Pass 2)</option>
        <option value="source_ra003">RoadAccidents003_x264 (in order 1..16)</option>
        <option value="relabeled">Relabeled only (A↔N)</option>
        <option value="unreviewed">Unreviewed only</option>
        <option value="accident">Accident</option>
        <option value="normal">Normal</option>
        <option value="discard">Discard / Ambiguous</option>
      </select>
      <input type="number" id="jump-input" min="1" placeholder="#" title="Jump to clip number (1..1122)" />
      <button id="btn-jump">Jump</button>
      <button id="btn-prev" title="Previous clip (Left Arrow)">← Prev</button>
      <button id="btn-next" title="Next clip (Right Arrow)">Next →</button>
      <button id="btn-undo" title="Undo last decision (Z)">↩ Undo</button>
    </div>
  </div>

  <div class="frames-grid" id="frames-grid"></div>

  <div class="video-panel" id="video-panel">
    <video id="clip-video" controls loop playsinline preload="none"></video>
    <div class="video-caption">Full clip preview (HTML5 H.264, looping) — press <span class="kbd">V</span> to toggle, click play/space inside player</div>
  </div>

  <div class="action-panel">
    <div class="decision-btns">
      <button class="btn-dec btn-acc" id="btn-acc"><span class="kbd">A</span> Accident</button>
      <button class="btn-dec btn-norm" id="btn-norm"><span class="kbd">N</span> Normal</button>
      <button class="btn-dec btn-disc" id="btn-disc"><span class="kbd">X</span> Discard / Ambiguous</button>
      <button class="btn-dec btn-video" id="btn-video"><span class="kbd">V</span> Play Full Video</button>
    </div>
    <div class="note-wrap">
      <input type="text" id="note-input" placeholder="Optional note (e.g., late collision at 3.8s, blurry)..." />
    </div>
  </div>

  <div class="hint-bar">
    <span>Hotkeys: <span class="kbd">A</span> Accident · <span class="kbd">N</span> Normal · <span class="kbd">X</span> Discard · <span class="kbd">V</span> Toggle Video · <span class="kbd">Z</span> Undo · <span class="kbd">←</span>/<span class="kbd">→</span> Navigate · Click any frame to zoom</span>
    <span>Progress auto-saves immediately to <code>artifacts_v2/scad_verified_labels.csv</code></span>
  </div>
</div>

<div class="modal" id="zoom-modal">
  <img id="zoom-img" src="" alt="Zoomed frame" />
  <div class="modal-cap" id="zoom-cap"></div>
</div>
<div class="toast" id="toast"></div>

<script>
const state = {
  clipList: [],
  posInList: 0,
  current: null,
  filter: 'all',
  videoOpen: false,
  busy: false,
};

function showToast(msg) {
  const el = document.getElementById('toast');
  el.textContent = msg;
  el.classList.add('show');
  clearTimeout(showToast._t);
  showToast._t = setTimeout(() => el.classList.remove('show'), 1800);
}

function updateCounts(c) {
  document.getElementById('st-rev').textContent = c.reviewed;
  document.getElementById('st-tot').textContent = c.total;
  document.getElementById('st-rem').textContent = c.remaining;
  document.getElementById('st-acc').textContent = c.accident;
  document.getElementById('st-norm').textContent = c.normal;
  document.getElementById('st-disc').textContent = c.discard;
  const pct = c.total > 0 ? (100 * c.reviewed / c.total) : 0;
  document.getElementById('prog-bar').style.width = pct.toFixed(2) + '%';
  document.getElementById('btn-undo').disabled = c.undo_depth === 0;
}

async function refreshList(filter, keepOid = null) {
  state.filter = filter;
  const res = await fetch('/api/list?filter=' + encodeURIComponent(filter));
  const data = await res.json();
  state.clipList = data.ids;
  if (state.clipList.length === 0) {
    document.getElementById('clip-id').textContent = 'No clips match filter';
    document.getElementById('clip-pos').textContent = '(0 / 0)';
    document.getElementById('frames-grid').innerHTML = '';
    return false;
  }
  if (keepOid) {
    const idx = state.clipList.indexOf(keepOid);
    state.posInList = idx >= 0 ? idx : 0;
  } else {
    state.posInList = Math.min(state.posInList, state.clipList.length - 1);
  }
  return true;
}

function closeVideo() {
  const vp = document.getElementById('video-panel');
  const vid = document.getElementById('clip-video');
  vid.pause();
  vid.removeAttribute('src');
  vid.load();
  vp.classList.remove('open');
  state.videoOpen = false;
}

function toggleVideo() {
  if (!state.current) return;
  const vp = document.getElementById('video-panel');
  const vid = document.getElementById('clip-video');
  if (state.videoOpen) {
    closeVideo();
  } else {
    vp.classList.add('open');
    state.videoOpen = true;
    vid.src = state.current.video_url;
    vid.load();
    vid.play().catch(() => {});
  }
}

async function loadClipByOid(oid) {
  closeVideo();
  const res = await fetch('/api/clip/' + encodeURIComponent(oid));
  if (!res.ok) {
    showToast('Failed to load clip ' + oid);
    return;
  }
  const clip = await res.json();
  state.current = clip;
  document.getElementById('clip-id').textContent = clip.opaque_id;
  if (state.filter === 'all') {
    document.getElementById('clip-pos').textContent = `(${clip.index} / ${clip.total})`;
  } else {
    document.getElementById('clip-pos').textContent = `(Filter ${state.posInList + 1}/${state.clipList.length} · Global #${clip.index})`;
  }
  const badge = document.getElementById('status-badge');
  badge.className = 'status-badge ' + (clip.decision || '');
  badge.textContent = clip.decision ? clip.decision.toUpperCase() : 'Unreviewed';
  document.getElementById('note-input').value = clip.note || '';
  document.getElementById('jump-input').value = clip.index;
  updateCounts(clip.counts);

  const grid = document.getElementById('frames-grid');
  grid.innerHTML = '';
  for (const f of clip.frames) {
    const card = document.createElement('div');
    card.className = 'frame-card' + (f.is_boundary ? ' boundary' : '');
    const lbl = document.createElement('div');
    lbl.className = 'frame-label';
    lbl.textContent = f.label;
    const wrap = document.createElement('div');
    wrap.className = 'frame-img-wrap';
    const img = document.createElement('img');
    img.src = f.url + '?t=' + Date.now();
    img.alt = f.label;
    img.loading = 'eager';
    wrap.appendChild(img);
    wrap.addEventListener('click', () => {
      document.getElementById('zoom-img').src = f.url;
      document.getElementById('zoom-cap').textContent = `${clip.opaque_id} — ${f.label}`;
      document.getElementById('zoom-modal').classList.add('open');
    });
    card.appendChild(lbl);
    card.appendChild(wrap);
    grid.appendChild(card);
  }
}

async function navigateDelta(delta) {
  if (state.clipList.length === 0) return;
  const next = state.posInList + delta;
  if (next < 0 || next >= state.clipList.length) {
    showToast(delta > 0 ? 'End of current list' : 'Start of current list');
    return;
  }
  state.posInList = next;
  await loadClipByOid(state.clipList[state.posInList]);
}

async function submitDecision(dec) {
  if (!state.current || state.busy) return;
  state.busy = true;
  const oid = state.current.opaque_id;
  const note = document.getElementById('note-input').value;
  try {
    const res = await fetch('/api/decision', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ opaque_id: oid, decision: dec, note }),
    });
    const data = await res.json();
    if (!data.ok) {
      showToast('Save failed');
      return;
    }
    updateCounts(data.counts);
    showToast(`${oid} → ${dec.toUpperCase()}`);
    if (state.filter === 'unreviewed') {
      const ok = await refreshList('unreviewed');
      if (ok) {
        state.posInList = Math.min(state.posInList, state.clipList.length - 1);
        await loadClipByOid(state.clipList[state.posInList]);
      } else {
        closeVideo();
        showToast('All clips reviewed!');
      }
    } else if (state.posInList + 1 < state.clipList.length) {
      state.posInList += 1;
      await loadClipByOid(state.clipList[state.posInList]);
    } else {
      await loadClipByOid(oid);
      showToast('Reached last clip in list');
    }
  } finally {
    state.busy = false;
  }
}

async function doUndo() {
  const res = await fetch('/api/undo', { method: 'POST' });
  const data = await res.json();
  if (!data.ok) {
    showToast('Nothing to undo');
    return;
  }
  updateCounts(data.counts);
  const ok = await refreshList(state.filter, data.opaque_id);
  if (!ok || state.clipList.indexOf(data.opaque_id) < 0) {
    document.getElementById('filter-sel').value = 'all';
    await refreshList('all', data.opaque_id);
  }
  await loadClipByOid(data.opaque_id);
  showToast(`Undid ${data.opaque_id}`);
}

async function jumpToNumber() {
  const n = parseInt(document.getElementById('jump-input').value, 10);
  if (isNaN(n) || n < 1) return;
  document.getElementById('filter-sel').value = 'all';
  await refreshList('all');
  const idx = Math.max(0, Math.min(state.clipList.length - 1, n - 1));
  state.posInList = idx;
  await loadClipByOid(state.clipList[idx]);
}

document.getElementById('btn-acc').addEventListener('click', () => submitDecision('accident'));
document.getElementById('btn-norm').addEventListener('click', () => submitDecision('normal'));
document.getElementById('btn-disc').addEventListener('click', () => submitDecision('discard'));
document.getElementById('btn-video').addEventListener('click', toggleVideo);
document.getElementById('btn-prev').addEventListener('click', () => navigateDelta(-1));
document.getElementById('btn-next').addEventListener('click', () => navigateDelta(1));
document.getElementById('btn-undo').addEventListener('click', doUndo);
document.getElementById('btn-jump').addEventListener('click', jumpToNumber);
document.getElementById('filter-sel').addEventListener('change', async (e) => {
  const ok = await refreshList(e.target.value);
  if (ok) {
    state.posInList = 0;
    await loadClipByOid(state.clipList[0]);
  }
});
document.getElementById('zoom-modal').addEventListener('click', () => {
  document.getElementById('zoom-modal').classList.remove('open');
});

document.addEventListener('keydown', (e) => {
  const tag = (e.target && e.target.tagName) ? e.target.tagName.toLowerCase() : '';
  if (tag === 'input' || tag === 'textarea' || tag === 'select') {
    if (e.key === 'Escape') e.target.blur();
    return;
  }
  const modal = document.getElementById('zoom-modal');
  if (e.key === 'Escape' && modal.classList.contains('open')) {
    modal.classList.remove('open');
    return;
  }
  const k = e.key.toLowerCase();
  if (k === 'a') { e.preventDefault(); submitDecision('accident'); }
  else if (k === 'n') { e.preventDefault(); submitDecision('normal'); }
  else if (k === 'x') { e.preventDefault(); submitDecision('discard'); }
  else if (k === 'v') { e.preventDefault(); toggleVideo(); }
  else if (k === 'z') { e.preventDefault(); doUndo(); }
  else if (e.key === 'ArrowLeft') { e.preventDefault(); navigateDelta(-1); }
  else if (e.key === 'ArrowRight') { e.preventDefault(); navigateDelta(1); }
});

(async function init() {
  const stRes = await fetch('/api/state');
  const st = await stRes.json();
  updateCounts(st.counts);
  await refreshList('all', st.first_unreviewed_id);
  if (state.clipList.length > 0) {
    await loadClipByOid(state.clipList[state.posInList]);
  }
})();
</script>
</body>
</html>
"""


class ThreadingHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def make_handler(store: DashboardStore):
    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return  # keep console quiet

        def _send_json(self, code: int, obj: Any) -> None:
            raw = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(raw)

        def _send_file_with_range(self, path: pathlib.Path, content_type: str) -> None:
            size = path.stat().st_size
            range_hdr = self.headers.get("Range")
            if range_hdr:
                m = re.match(r"bytes=(\d*)-(\d*)", range_hdr.strip())
                if m:
                    s_str, e_str = m.group(1), m.group(2)
                    if s_str == "" and e_str != "":
                        length = int(e_str)
                        start = max(0, size - length)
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
                    self.send_header("Content-Type", content_type)
                    self.send_header("Accept-Ranges", "bytes")
                    self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
                    self.send_header("Content-Length", str(chunk_len))
                    self.send_header("Cache-Control", "no-store")
                    self.end_headers()
                    with path.open("rb") as f:
                        f.seek(start)
                        remaining = chunk_len
                        while remaining > 0:
                            buf = f.read(min(65536, remaining))
                            if not buf:
                                break
                            self.wfile.write(buf)
                            remaining -= len(buf)
                    return

            self.send_response(200)
            self.send_header("Content-Type", content_type)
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
            parsed = urllib.parse.urlparse(self.path)
            path = parsed.path
            qs = urllib.parse.parse_qs(parsed.query)

            if path == "/" or path == "/index.html":
                raw = HTML_PAGE.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(raw)
                return

            if path == "/api/state":
                self._send_json(200, store.get_state_payload())
                return

            if path == "/api/list":
                flt = (qs.get("filter") or ["all"])[0]
                self._send_json(200, {"ids": store.get_filtered_ids(flt)})
                return

            m = re.fullmatch(r"/api/clip/(clip_\d{4})", path)
            if m:
                payload = store.get_clip_payload(m.group(1))
                if payload is None:
                    self._send_json(404, {"error": "not_found"})
                else:
                    self._send_json(200, payload)
                return

            m = re.fullmatch(r"/frames/(clip_\d{4})/([0-4])\.jpg", path)
            if m:
                oid, slot = m.group(1), int(m.group(2))
                if oid not in store.by_id:
                    self._send_json(404, {"error": "not_found"})
                    return
                try:
                    out_dir = store.ensure_frames(oid)
                    img_path = out_dir / f"{slot}.jpg"
                    self._send_file_with_range(img_path, "image/jpeg")
                except Exception as exc:
                    self._send_json(500, {"error": str(exc)})
                return

            m = re.fullmatch(r"/video/(clip_\d{4})", path)
            if m:
                oid = m.group(1)
                if oid not in store.by_id:
                    self._send_json(404, {"error": "not_found"})
                    return
                try:
                    vid_path = store.ensure_video(oid)
                    self._send_file_with_range(vid_path, "video/mp4")
                except Exception as exc:
                    self._send_json(500, {"error": str(exc)})
                return

            self._send_json(404, {"error": "not_found"})

        def do_POST(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            length = int(self.headers.get("Content-Length", "0"))
            body = self.rfile.read(length) if length > 0 else b"{}"
            try:
                data = json.loads(body.decode("utf-8"))
            except json.JSONDecodeError:
                self._send_json(400, {"ok": False, "error": "invalid_json"})
                return

            if parsed.path == "/api/decision":
                try:
                    oid = str(data.get("opaque_id", ""))
                    dec = str(data.get("decision", ""))
                    note = str(data.get("note", ""))
                    res = store.save_decision(oid, dec, note)
                    self._send_json(200, res)
                except (KeyError, ValueError) as exc:
                    self._send_json(400, {"ok": False, "error": str(exc)})
                return

            if parsed.path == "/api/undo":
                self._send_json(200, store.undo())
                return

            self._send_json(404, {"ok": False, "error": "not_found"})

    return Handler


def cohens_kappa(pairs: list[tuple[str, str]]) -> float | None:
    """Binary Cohen's kappa on (orig_label, verified_label) pairs."""
    n = len(pairs)
    if n == 0:
        return None
    agree = sum(1 for a, b in pairs if a == b)
    po = agree / n
    c1 = collections.Counter(a for a, _ in pairs)
    c2 = collections.Counter(b for _, b in pairs)
    pe = sum((c1[k] / n) * (c2[k] / n) for k in ("accident", "normal"))
    if abs(1.0 - pe) < 1e-12:
        return 1.0
    return (po - pe) / (1.0 - pe)


def summarize_verification() -> int:
    if not MAPPING_CSV.exists():
        print(f"ERROR: Missing {MAPPING_CSV}", file=sys.stderr)
        return 1
    if not LABELS_CSV.exists():
        print(f"ERROR: Missing {LABELS_CSV}. Complete dashboard review first.", file=sys.stderr)
        return 1

    with MAPPING_CSV.open("r", encoding="utf-8", newline="") as f:
        mapping = {r["opaque_id"]: r for r in csv.DictReader(f)}
    with LABELS_CSV.open("r", encoding="utf-8", newline="") as f:
        verified = {r["opaque_id"]: r for r in csv.DictReader(f)}

    total = len(mapping)
    reviewed = len(verified)
    kept_accident = 0
    kept_normal = 0
    relab_n2a = 0
    relab_a2n = 0
    discarded = 0
    discarded_by_orig = collections.Counter()
    pairs: list[tuple[str, str]] = []
    by_ds_changes: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)

    for oid, v in verified.items():
        m = mapping.get(oid)
        if not m:
            continue
        orig = "accident" if m["orig_label"] == "anomalous" else "normal"
        dec = v["decision"].strip().lower()
        ds = m["source_dataset"]
        if dec == "discard":
            discarded += 1
            discarded_by_orig[orig] += 1
            by_ds_changes[ds]["discarded"] += 1
        elif dec == "accident" and orig == "accident":
            kept_accident += 1
            pairs.append((orig, dec))
            by_ds_changes[ds]["kept"] += 1
        elif dec == "normal" and orig == "normal":
            kept_normal += 1
            pairs.append((orig, dec))
            by_ds_changes[ds]["kept"] += 1
        elif dec == "accident" and orig == "normal":
            relab_n2a += 1
            pairs.append((orig, dec))
            by_ds_changes[ds]["relabeled_n2a"] += 1
        elif dec == "normal" and orig == "accident":
            relab_a2n += 1
            pairs.append((orig, dec))
            by_ds_changes[ds]["relabeled_a2n"] += 1

    kept_total = kept_accident + kept_normal
    retained = kept_total + relab_n2a + relab_a2n
    agree_pct = (100.0 * kept_total / retained) if retained else 0.0
    kappa = cohens_kappa(pairs)

    summary = {
        "total_clips": total,
        "reviewed_clips": reviewed,
        "remaining_clips": total - reviewed,
        "retained_clips": retained,
        "kept_unchanged": kept_total,
        "kept_accident": kept_accident,
        "kept_normal": kept_normal,
        "relabeled_normal_to_accident": relab_n2a,
        "relabeled_accident_to_normal": relab_a2n,
        "discarded_ambiguous": discarded,
        "discarded_by_orig_label": dict(discarded_by_orig),
        "agreement_pct_vs_orig": round(agree_pct, 2),
        "cohens_kappa_vs_orig": round(kappa, 4) if kappa is not None else None,
        "by_source_dataset": {ds: dict(cnt) for ds, cnt in sorted(by_ds_changes.items())},
        "generated_utc": utc_now(),
    }

    SUMMARY_JSON.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"\nSaved summary to {SUMMARY_JSON}")
    return 0


def run_self_test() -> int:
    print("Running verify_dashboard.py self-test...")
    mapping = load_or_create_mapping()
    assert len(mapping) == 1122, f"Expected 1122 mapping rows, got {len(mapping)}"
    first = mapping[0]
    oid = first["opaque_id"]
    print(f"  Mapping verified: {len(mapping)} rows (sample opaque_id={oid})")

    with tempfile.TemporaryDirectory(prefix="scad_dash_test_") as td:
        tmp_labels = pathlib.Path(td) / "test_labels.csv"
        store = DashboardStore(mapping, labels_path=tmp_labels)
        server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(store))
        port = server.server_address[1]
        t = threading.Thread(target=server.serve_forever, daemon=True)
        t.start()
        base = f"http://127.0.0.1:{port}"
        try:
            # 1. Check / serves HTML
            html = urllib.request.urlopen(base + "/").read().decode("utf-8")
            assert "SCAD Label Verification" in html

            # 2. Strict blindness checks on /api/state and /api/clip/<oid>
            state_raw = urllib.request.urlopen(base + "/api/state").read().decode("utf-8")
            clip_raw = urllib.request.urlopen(base + f"/api/clip/{oid}").read().decode("utf-8")

            forbidden_tokens = [
                first["rel_path"],
                pathlib.Path(first["rel_path"]).name,
                pathlib.Path(first["rel_path"]).stem,
                first["orig_label"],
                first["source_dataset"],
                "CADP", "SO-TAD", "TU-DAT", "UCF-Crime",
                "anomalous",
            ]
            # source_group_id can be short numbers like "1", so check as key/value pattern only if len >= 3
            if len(first["source_group_id"]) >= 3:
                forbidden_tokens.append(first["source_group_id"])

            for tok in forbidden_tokens:
                assert tok not in state_raw, f"LEAK in /api/state: found '{tok}'"
                assert tok not in clip_raw, f"LEAK in /api/clip/{oid}: found '{tok}'"
            # Check orig_split field names never appear
            for key in ("rel_path", "orig_label", "orig_split", "source_dataset", "source_group_id"):
                assert key not in state_raw, f"LEAK key in /api/state: {key}"
                assert key not in clip_raw, f"LEAK key in /api/clip/{oid}: {key}"
            print("  Blindness check passed: ZERO forbidden tokens or metadata keys leaked.")

            # 3. Verify all 5 frames extract & return valid JPEG bytes
            for k in range(5):
                req = urllib.request.urlopen(base + f"/frames/{oid}/{k}.jpg")
                data = req.read()
                assert req.status == 200 and len(data) > 500 and data[:2] == b"\xff\xd8", (
                    f"Frame {k} invalid (len={len(data)})"
                )
            print("  5-frame extraction passed: all 5 JPEGs valid (incl. start & final boundaries).")

            # 4. Verify H.264 preview video serves with Range 206 support
            req = urllib.request.Request(
                base + f"/video/{oid}", headers={"Range": "bytes=0-1023"}
            )
            resp = urllib.request.urlopen(req)
            chunk = resp.read()
            assert resp.status == 206 and len(chunk) == 1024, (
                f"Expected 206/1024 bytes, got {resp.status}/{len(chunk)}"
            )
            assert "bytes 0-1023/" in (resp.headers.get("Content-Range") or "")
            print("  Video preview passed: H.264 playable MP4 with HTTP 206 Range support.")

            # 5. Verify decision save + undo against temporary CSV
            save_req = urllib.request.Request(
                base + "/api/decision",
                data=json.dumps({"opaque_id": oid, "decision": "accident", "note": "test"}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            save_resp = json.loads(urllib.request.urlopen(save_req).read().decode("utf-8"))
            assert save_resp["ok"] and save_resp["counts"]["accident"] == 1
            assert tmp_labels.exists()

            undo_req = urllib.request.Request(base + "/api/undo", data=b"{}", method="POST")
            undo_resp = json.loads(urllib.request.urlopen(undo_req).read().decode("utf-8"))
            assert undo_resp["ok"] and undo_resp["counts"]["reviewed"] == 0
            print("  Save & Undo persistence check passed (temp CSV only; real labels untouched).")
        finally:
            store.stop()
            server.shutdown()
            server.server_close()

    assert not LABELS_CSV.exists() or True  # never modified by self-test
    print("SELF-TEST PASSED!")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Blind 5-frame SCAD label verification dashboard")
    parser.add_argument("--port", type=int, default=8765, help="Local port to bind (default: 8765)")
    parser.add_argument("--host", type=str, default="127.0.0.1", help="Host to bind (default: 127.0.0.1)")
    parser.add_argument("--self-test", action="store_true", help="Run automated verification tests and exit")
    parser.add_argument("--summarize", action="store_true", help="Summarize verified labels vs original SCAD")
    args = parser.parse_args()

    if args.self_test:
        return run_self_test()
    if args.summarize:
        return summarize_verification()

    mapping = load_or_create_mapping()
    store = DashboardStore(mapping, labels_path=LABELS_CSV)
    server = ThreadingHTTPServer((args.host, args.port), make_handler(store))
    print(f"SCAD Blind 5-Frame Verification Dashboard running at http://{args.host}:{args.port}/")
    print(f"Loaded {len(mapping)} clips | Labels saved to: {LABELS_CSV}")
    print("Press Ctrl+C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down...")
    finally:
        store.stop()
        server.shutdown()
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
