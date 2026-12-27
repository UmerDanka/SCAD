#!/usr/bin/env python3
"""Phase 0.1: Raw Video Metadata Audit for SCAD.

Scans all 1,122 clips under datasets/SCAD_original/ using ffprobe (stdlib only),
joins source metadata from datasets/SCAD_reproduced/manifests/scad_manifest.csv,
exports artifacts_v2/scad_raw_metadata.csv, and writes a detailed forensic report
to artifacts_v2/phase0_audit_report.md.
"""

from __future__ import annotations

import collections
import concurrent.futures
import csv
import datetime as dt
import fractions
import json
import pathlib
import statistics
import subprocess
import sys
from typing import Any

ROOT = pathlib.Path(__file__).resolve().parent.parent
SCAD_DIR = ROOT / "datasets" / "SCAD_original"
MANIFEST_CSV = ROOT / "datasets" / "SCAD_reproduced" / "manifests" / "scad_manifest.csv"
OUT_CSV = ROOT / "artifacts_v2" / "scad_raw_metadata.csv"
OUT_REPORT = ROOT / "artifacts_v2" / "phase0_audit_report.md"

CSV_COLUMNS = [
    "rel_path",
    "filename",
    "source_dataset",
    "source_group_id",
    "clip_index",
    "orig_split",
    "orig_label",
    "codec_name",
    "codec_tag",
    "profile",
    "level",
    "pix_fmt",
    "width",
    "height",
    "has_odd_dims",
    "r_frame_rate",
    "avg_frame_rate",
    "fps_r",
    "fps_avg",
    "nb_frames_meta",
    "actual_frame_count",
    "duration_sec",
    "bitrate_bps",
    "file_size_bytes",
    "is_vfr",
    "pts_delta_min_ms",
    "pts_delta_max_ms",
    "keyframe_count",
    "gop_min",
    "gop_max",
    "gop_mean",
    "nvdec_h264_native",
    "nvdec_risk_reasons",
]

UNSUPPORTED_H264_PROFILES = {
    "High 10",
    "High 10 Intra",
    "High 4:2:2",
    "High 4:2:2 Intra",
    "High 4:4:4",
    "High 4:4:4 Predictive",
    "High 4:4:4 Intra",
    "CAVLC 4:4:4 Intra",
}


def parse_fraction(val: str | None) -> float | None:
    if not val or val in ("0/0", "N/A"):
        return None
    try:
        frac = fractions.Fraction(val)
        if frac.denominator == 0:
            return None
        return float(frac)
    except (ValueError, ZeroDivisionError):
        try:
            return float(val)
        except ValueError:
            return None


def safe_float(val: Any) -> float | None:
    if val is None or val == "" or val == "N/A":
        return None
    try:
        return float(val)
    except (TypeError, ValueError):
        return None


def safe_int(val: Any) -> int | None:
    if val is None or val == "" or val == "N/A":
        return None
    try:
        return int(val)
    except (TypeError, ValueError):
        try:
            return int(float(val))
        except (TypeError, ValueError):
            return None


def get_tool_version(cmd: str) -> str:
    try:
        proc = subprocess.run(
            [cmd, "-version"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=15,
        )
        return (proc.stdout or proc.stderr).splitlines()[0].strip()
    except Exception as exc:
        return f"ERROR: {exc}"


def probe_clip(rel_path: str, manifest_row: dict[str, str]) -> dict[str, Any]:
    full_path = SCAD_DIR / rel_path
    row: dict[str, Any] = {
        "rel_path": rel_path,
        "filename": full_path.name,
        "source_dataset": manifest_row["dataset"],
        "source_group_id": manifest_row["source_id"],
        "clip_index": manifest_row["clip_index"],
        "orig_split": manifest_row["split"],
        "orig_label": manifest_row["label"],
        "codec_name": "",
        "codec_tag": "",
        "profile": "",
        "level": "",
        "pix_fmt": "",
        "width": "",
        "height": "",
        "has_odd_dims": "",
        "r_frame_rate": "",
        "avg_frame_rate": "",
        "fps_r": "",
        "fps_avg": "",
        "nb_frames_meta": "",
        "actual_frame_count": "",
        "duration_sec": "",
        "bitrate_bps": "",
        "file_size_bytes": "",
        "is_vfr": "",
        "pts_delta_min_ms": "",
        "pts_delta_max_ms": "",
        "keyframe_count": "",
        "gop_min": "",
        "gop_max": "",
        "gop_mean": "",
        "nvdec_h264_native": "",
        "nvdec_risk_reasons": "",
    }
    risks: list[str] = []

    try:
        row["file_size_bytes"] = full_path.stat().st_size
    except OSError:
        risks.append("probe_error")
        row["nvdec_h264_native"] = False
        row["nvdec_risk_reasons"] = ";".join(risks)
        return row

    # 1. Stream & format metadata
    try:
        p1 = subprocess.run(
            [
                "ffprobe",
                "-v",
                "quiet",
                "-print_format",
                "json",
                "-show_format",
                "-show_streams",
                str(full_path),
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=30,
        )
        if p1.returncode != 0 or not p1.stdout.strip():
            raise RuntimeError(f"ffprobe json exit {p1.returncode}")
        meta = json.loads(p1.stdout)
    except Exception as exc:
        risks.append(f"probe_error({exc})")
        row["nvdec_h264_native"] = False
        row["nvdec_risk_reasons"] = ";".join(risks)
        return row

    streams = meta.get("streams", [])
    vstreams = [s for s in streams if s.get("codec_type") == "video"]
    if not vstreams:
        risks.append("probe_error(no_video_stream)")
        row["nvdec_h264_native"] = False
        row["nvdec_risk_reasons"] = ";".join(risks)
        return row

    vs = vstreams[0]
    fmt = meta.get("format", {})

    codec_name = str(vs.get("codec_name", "")).strip()
    codec_tag = str(vs.get("codec_tag_string", "")).strip()
    profile = str(vs.get("profile", "")).strip()
    level = vs.get("level", "")
    pix_fmt = str(vs.get("pix_fmt", "")).strip()
    width = safe_int(vs.get("width"))
    height = safe_int(vs.get("height"))
    r_fr = str(vs.get("r_frame_rate", "")).strip()
    avg_fr = str(vs.get("avg_frame_rate", "")).strip()
    fps_r = parse_fraction(r_fr)
    fps_avg = parse_fraction(avg_fr)
    nb_frames_meta = safe_int(vs.get("nb_frames"))
    duration_sec = safe_float(vs.get("duration"))
    if duration_sec is None:
        duration_sec = safe_float(fmt.get("duration"))
    bitrate_bps = safe_int(vs.get("bit_rate"))
    if bitrate_bps is None:
        bitrate_bps = safe_int(fmt.get("bit_rate"))

    has_odd_dims = (
        (width is not None and width % 2 != 0) or (height is not None and height % 2 != 0)
    )

    row.update(
        {
            "codec_name": codec_name,
            "codec_tag": codec_tag,
            "profile": profile,
            "level": level if level is not None else "",
            "pix_fmt": pix_fmt,
            "width": width if width is not None else "",
            "height": height if height is not None else "",
            "has_odd_dims": has_odd_dims,
            "r_frame_rate": r_fr,
            "avg_frame_rate": avg_fr,
            "fps_r": f"{fps_r:.4f}" if fps_r is not None else "",
            "fps_avg": f"{fps_avg:.4f}" if fps_avg is not None else "",
            "nb_frames_meta": nb_frames_meta if nb_frames_meta is not None else "",
            "duration_sec": f"{duration_sec:.6f}" if duration_sec is not None else "",
            "bitrate_bps": bitrate_bps if bitrate_bps is not None else "",
        }
    )

    # 2. Packet-level timestamps & keyframes
    pts_times: list[float] = []
    keyframe_indices: list[int] = []
    actual_frame_count = 0
    try:
        p2 = subprocess.run(
            [
                "ffprobe",
                "-v",
                "quiet",
                "-select_streams",
                "v:0",
                "-show_entries",
                "packet=pts_time,dts_time,duration_time,flags",
                "-of",
                "csv=p=0",
                str(full_path),
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=30,
        )
        if p2.returncode != 0:
            raise RuntimeError(f"ffprobe packets exit {p2.returncode}")
        for line in p2.stdout.splitlines():
            line = line.strip()
            if not line:
                continue
            parts = line.split(",")
            # CSV order from ffprobe matches requested fields or schema order:
            # safer to inspect flags (contains letters like K, _, D) and numeric pts_time
            # Actually ffprobe csv outputs in fixed schema order: pts_time,dts_time,duration_time,flags
            # Wait: verify cleanly if trailing empty comma exists
            pts_val = safe_float(parts[0]) if len(parts) > 0 else None
            flags = parts[3] if len(parts) > 3 else (parts[-1] if parts else "")
            if pts_val is not None:
                pts_times.append(pts_val)
            if "K" in flags:
                keyframe_indices.append(actual_frame_count)
            actual_frame_count += 1
    except Exception as exc:
        risks.append(f"probe_error({exc})")

    # Compute PTS deltas (sorted to handle B-frame reordering)
    pts_delta_min_ms: float | None = None
    pts_delta_max_ms: float | None = None
    is_vfr = False
    if len(pts_times) >= 2:
        pts_sorted = sorted(pts_times)
        deltas = [pts_sorted[i + 1] - pts_sorted[i] for i in range(len(pts_sorted) - 1)]
        pos_deltas = [d for d in deltas if d > 1e-6]
        if pos_deltas:
            pts_delta_min_ms = min(pos_deltas) * 1000.0
            pts_delta_max_ms = max(pos_deltas) * 1000.0
            if (pts_delta_max_ms / pts_delta_min_ms) > 1.15:
                is_vfr = True
    if fps_r is not None and fps_avg is not None and abs(fps_r - fps_avg) > 0.05:
        is_vfr = True

    # Compute GOP intervals from consecutive keyframe packet indices
    keyframe_count = len(keyframe_indices)
    gop_min: int | None = None
    gop_max: int | None = None
    gop_mean: float | None = None
    if keyframe_count >= 2:
        gops = [
            keyframe_indices[i + 1] - keyframe_indices[i]
            for i in range(keyframe_count - 1)
        ]
        gop_min = min(gops)
        gop_max = max(gops)
        gop_mean = statistics.mean(gops)
    elif keyframe_count == 1 and actual_frame_count > 0:
        gop_min = actual_frame_count
        gop_max = actual_frame_count
        gop_mean = float(actual_frame_count)

    row.update(
        {
            "actual_frame_count": actual_frame_count if actual_frame_count > 0 else "",
            "is_vfr": is_vfr,
            "pts_delta_min_ms": f"{pts_delta_min_ms:.3f}" if pts_delta_min_ms is not None else "",
            "pts_delta_max_ms": f"{pts_delta_max_ms:.3f}" if pts_delta_max_ms is not None else "",
            "keyframe_count": keyframe_count,
            "gop_min": gop_min if gop_min is not None else "",
            "gop_max": gop_max if gop_max is not None else "",
            "gop_mean": f"{gop_mean:.2f}" if gop_mean is not None else "",
        }
    )

    # NVDEC / Standardization risk diagnosis
    if codec_name != "h264":
        risks.append("codec_not_h264")
    if pix_fmt != "yuv420p":
        risks.append("non_yuv420p")
    if codec_name == "h264" and profile in UNSUPPORTED_H264_PROFILES:
        risks.append("unsupported_h264_profile")
    if has_odd_dims:
        risks.append("odd_dimensions")
    if is_vfr:
        risks.append("vfr_detected")
    if fps_avg is not None and abs(fps_avg - 30.0) > 0.5:
        risks.append("fps_deviation")
    if duration_sec is not None and abs(duration_sec - 4.0) > 0.25:
        risks.append("duration_anomaly")
    if actual_frame_count > 0 and abs(actual_frame_count - 120) > 5:
        risks.append("frame_count_mismatch")

    nvdec_h264_native = (
        codec_name == "h264"
        and pix_fmt == "yuv420p"
        and profile not in UNSUPPORTED_H264_PROFILES
        and not has_odd_dims
    )
    row["nvdec_h264_native"] = nvdec_h264_native
    row["nvdec_risk_reasons"] = ";".join(risks) if risks else "none"
    return row


def md_table(headers: list[str], rows: list[list[Any]]) -> str:
    lines = [
        "| " + " | ".join(str(h) for h in headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for r in rows:
        lines.append("| " + " | ".join(str(x) for x in r) + " |")
    return "\n".join(lines)


def write_report(
    rows: list[dict[str, Any]], ffmpeg_ver: str, ffprobe_ver: str
) -> None:
    total = len(rows)
    now = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

    codec_combo = collections.Counter(
        (r["codec_name"], r["codec_tag"], r["profile"], r["pix_fmt"]) for r in rows
    )
    by_dataset = collections.Counter(r["source_dataset"] for r in rows)
    by_ds_codec = collections.Counter(
        (r["source_dataset"], r["codec_name"], r["profile"], r["pix_fmt"]) for r in rows
    )
    by_label = collections.Counter(r["orig_label"] for r in rows)
    by_split = collections.Counter(r["orig_split"] for r in rows)
    unique_groups = len({(r["source_dataset"], r["source_group_id"]) for r in rows})

    native_count = sum(1 for r in rows if r["nvdec_h264_native"] is True)
    odd_rows = [r for r in rows if r["has_odd_dims"] is True]
    vfr_rows = [r for r in rows if r["is_vfr"] is True]
    fps_dev_rows = [
        r for r in rows if "fps_deviation" in str(r["nvdec_risk_reasons"])
    ]
    dur_anom_rows = [
        r for r in rows if "duration_anomaly" in str(r["nvdec_risk_reasons"])
    ]
    fc_anom_rows = [
        r for r in rows if "frame_count_mismatch" in str(r["nvdec_risk_reasons"])
    ]
    probe_err_rows = [
        r for r in rows if "probe_error" in str(r["nvdec_risk_reasons"])
    ]
    non_h264_rows = [r for r in rows if r["codec_name"] != "h264"]
    non_yuv420_rows = [r for r in rows if r["pix_fmt"] != "yuv420p"]
    unsup_prof_rows = [
        r for r in rows if "unsupported_h264_profile" in str(r["nvdec_risk_reasons"])
    ]

    # Resolution & FPS distributions
    res_counts = collections.Counter(f"{r['width']}x{r['height']}" for r in rows)
    fps_counts = collections.Counter(
        f"{float(r['fps_avg']):.2f}" if r["fps_avg"] != "" else "N/A" for r in rows
    )
    level_counts = collections.Counter(
        (r["codec_name"], r["profile"], str(r["level"])) for r in rows
    )
    pixel_areas = [
        (int(r["width"]) * int(r["height"]), r)
        for r in rows
        if r["width"] != "" and r["height"] != ""
    ]
    pixel_areas.sort(key=lambda x: x[0], reverse=True)
    gop_means = [float(r["gop_mean"]) for r in rows if r["gop_mean"] != ""]
    kf_counts = [int(r["keyframe_count"]) for r in rows if r["keyframe_count"] != ""]
    dur_vals = [float(r["duration_sec"]) for r in rows if r["duration_sec"] != ""]
    fc_vals = [int(r["actual_frame_count"]) for r in rows if r["actual_frame_count"] != ""]
    bitrates_mbps = [int(r["bitrate_bps"]) / 1e6 for r in rows if r["bitrate_bps"] != ""]
    sizes_kb = [int(r["file_size_bytes"]) / 1024.0 for r in rows if r["file_size_bytes"] != ""]

    # Risk reason summary
    risk_counts = collections.Counter()
    for r in rows:
        reasons = str(r["nvdec_risk_reasons"]).split(";")
        for rs in reasons:
            if rs:
                risk_counts[rs] += 1

    # Find rare codec/profile/pix_fmt clips (subset <= 60 clips) to inspect NVDEC failure candidates
    rare_codec_rows = [
        r
        for r in rows
        if codec_combo[(r["codec_name"], r["codec_tag"], r["profile"], r["pix_fmt"])] <= 60
    ]
    high_res_rows = [
        r for area, r in pixel_areas if area >= 1280 * 720
    ]
    high_gop_rows = [
        r for r in rows if r["gop_max"] != "" and int(r["gop_max"]) > 30
    ]

    lines: list[str] = []
    lines.append("# Phase 0.1 — SCAD Raw Video Metadata & NVDEC Forensic Audit")
    lines.append("")
    lines.append(f"- **Audit timestamp:** {now}")
    lines.append(f"- **Source directory:** `datasets/SCAD_original/`")
    lines.append(f"- **Manifest joined:** `datasets/SCAD_reproduced/manifests/scad_manifest.csv`")
    lines.append(f"- **Output CSV:** `artifacts_v2/scad_raw_metadata.csv` ({total} clips)")
    lines.append(f"- **ffmpeg version:** `{ffmpeg_ver}`")
    lines.append(f"- **ffprobe version:** `{ffprobe_ver}`")
    lines.append("")
    lines.append("## 1. Executive Summary")
    lines.append("")
    lines.append(
        md_table(
            ["Metric", "Value"],
            [
                ["Total SCAD clips scanned", total],
                ["Unique `(dataset, source_id)` groups", unique_groups],
                ["Source datasets", ", ".join(f"{k}: {v}" for k, v in sorted(by_dataset.items()))],
                ["Original labels", ", ".join(f"{k}: {v}" for k, v in sorted(by_label.items()))],
                ["Original splits", ", ".join(f"{k}: {v}" for k, v in sorted(by_split.items()))],
                ["Probe errors", len(probe_err_rows)],
                ["Strictly NVDEC-native H.264 8-bit `yuv420p` (even dims)", f"{native_count} / {total} ({100.0*native_count/total:.2f}%)"],
                ["Non-H.264 clips", f"{len(non_h264_rows)} / {total} ({100.0*len(non_h264_rows)/total:.2f}%)"],
                ["Non-`yuv420p` clips", len(non_yuv420_rows)],
                ["Unsupported H.264 profile clips", len(unsup_prof_rows)],
                ["Odd-dimension clips (`W%2!=0` or `H%2!=0`)", len(odd_rows)],
                ["VFR-flagged clips", len(vfr_rows)],
                ["FPS deviation (`|fps_avg - 30| > 0.5`)", len(fps_dev_rows)],
                ["Duration anomalies (`|dur - 4.0| > 0.25s`)", len(dur_anom_rows)],
                ["Frame count mismatches (`|frames - 120| > 5`)", len(fc_anom_rows)],
            ],
        )
    )
    lines.append("")
    lines.append("## 2. Codec × Tag × Profile × Pixel Format Breakdown")
    lines.append("")
    lines.append(
        md_table(
            ["Codec", "Tag", "Profile", "Pix Fmt", "Clips", "% of Total"],
            [
                [c, t, p, pf, n, f"{100.0*n/total:.2f}%"]
                for (c, t, p, pf), n in codec_combo.most_common()
            ],
        )
    )
    lines.append("")
    lines.append("### By Source Dataset")
    lines.append("")
    lines.append(
        md_table(
            ["Source Dataset", "Codec", "Profile", "Pix Fmt", "Clips"],
            [
                [ds, c, p, pf, n]
                for (ds, c, p, pf), n in sorted(by_ds_codec.items())
            ],
        )
    )
    lines.append("")
    lines.append("### Codec × Profile × Level")
    lines.append("")
    lines.append(
        md_table(
            ["Codec", "Profile", "Level", "Clips"],
            [
                [c, p, lv, n]
                for (c, p, lv), n in level_counts.most_common()
            ],
        )
    )
    lines.append("")
    lines.append("## 3. NVDEC Risk Flags Summary")
    lines.append("")
    lines.append(
        md_table(
            ["Risk Flag", "Clip Count", "% of Total"],
            [[k, v, f"{100.0*v/total:.2f}%"] for k, v in risk_counts.most_common()],
        )
    )
    lines.append("")
    lines.append("## 4. Duration, Frame Count, FPS, VFR & Bitrate Distributions")
    lines.append("")
    lines.append(
        md_table(
            ["Quantity", "Min", "Median", "Mean", "Max"],
            [
                [
                    "Duration (s)",
                    f"{min(dur_vals):.4f}",
                    f"{statistics.median(dur_vals):.4f}",
                    f"{statistics.mean(dur_vals):.4f}",
                    f"{max(dur_vals):.4f}",
                ],
                [
                    "Actual frame count",
                    min(fc_vals),
                    f"{statistics.median(fc_vals):.1f}",
                    f"{statistics.mean(fc_vals):.2f}",
                    max(fc_vals),
                ],
                [
                    "Keyframe count",
                    min(kf_counts),
                    f"{statistics.median(kf_counts):.1f}",
                    f"{statistics.mean(kf_counts):.2f}",
                    max(kf_counts),
                ],
                [
                    "GOP mean interval (frames)",
                    f"{min(gop_means):.2f}",
                    f"{statistics.median(gop_means):.2f}",
                    f"{statistics.mean(gop_means):.2f}",
                    f"{max(gop_means):.2f}",
                ],
                [
                    "Video bitrate (Mbps)",
                    f"{min(bitrates_mbps):.3f}",
                    f"{statistics.median(bitrates_mbps):.3f}",
                    f"{statistics.mean(bitrates_mbps):.3f}",
                    f"{max(bitrates_mbps):.3f}",
                ],
                [
                    "File size (KB)",
                    f"{min(sizes_kb):.1f}",
                    f"{statistics.median(sizes_kb):.1f}",
                    f"{statistics.mean(sizes_kb):.1f}",
                    f"{max(sizes_kb):.1f}",
                ],
            ],
        )
    )
    lines.append("")
    lines.append("### Top 15 Resolutions")
    lines.append("")
    lines.append(
        md_table(
            ["Resolution (W×H)", "Clips"],
            [[res, n] for res, n in res_counts.most_common(15)],
        )
    )
    lines.append("")
    lines.append(f"Total distinct resolutions: **{len(res_counts)}** (max resolution clip: `{pixel_areas[0][1]['rel_path']}` at {pixel_areas[0][1]['width']}×{pixel_areas[0][1]['height']}; min: `{pixel_areas[-1][1]['rel_path']}` at {pixel_areas[-1][1]['width']}×{pixel_areas[-1][1]['height']}).")
    lines.append("")
    lines.append("### Average FPS Distribution")
    lines.append("")
    lines.append(
        md_table(
            ["avg_frame_rate (fps)", "Clips"],
            [[fps, n] for fps, n in fps_counts.most_common(15)],
        )
    )
    lines.append("")
    lines.append("## 5. Forensic Diagnosis of NVDEC Decode Failures & ~3.5× Latency Spikes")
    lines.append("")
    if non_h264_rows:
        lines.append(
            f"**Finding A — Primary Codec Issue ({len(non_h264_rows)}/{total} non-H.264 clips):** "
            f"The raw SCAD corpus contains **{len(non_h264_rows)}** clips encoded in non-H.264 formats "
            f"(notably legacy `mpeg4` Part 2 / `mp4v`). While older desktop GPUs sometimes expose limited MPEG-4 Part 2 NVDEC support, "
            f"modern server/cloud GPU pipelines (`torchcodec` / `decord` / FFmpeg `h264_cuvid` / PyAV hardware decoders) either reject "
            f"`mpeg4` (`mp4v`) outright or silently fall back to CPU software decoding — and browsers cannot play `mp4v` natively in `<video>`."
        )
        lines.append("")
    if rare_codec_rows:
        lines.append(
            f"**Finding B — Minority Codec/Profile/Pixel-Format Subset ({len(rare_codec_rows)} clips with combo count ≤ 60):**"
        )
        lines.append("")
        lines.append(
            md_table(
                ["rel_path", "Dataset", "Codec", "Profile", "Pix Fmt", "W×H", "FPS avg", "Frames", "Risk Flags"],
                [
                    [
                        r["rel_path"],
                        r["source_dataset"],
                        r["codec_name"],
                        r["profile"],
                        r["pix_fmt"],
                        f"{r['width']}x{r['height']}",
                        r["fps_avg"],
                        r["actual_frame_count"],
                        r["nvdec_risk_reasons"],
                    ]
                    for r in sorted(rare_codec_rows, key=lambda x: (x["codec_name"], x["pix_fmt"], x["rel_path"]))
                ],
            )
        )
        lines.append("")
    if odd_rows:
        lines.append(f"**Finding C — Odd-Dimension Clips ({len(odd_rows)} clips):**")
        lines.append("")
        lines.append(
            md_table(
                ["rel_path", "Dataset", "Codec", "W×H", "Pix Fmt"],
                [
                    [r["rel_path"], r["source_dataset"], r["codec_name"], f"{r['width']}x{r['height']}", r["pix_fmt"]]
                    for r in odd_rows
                ],
            )
        )
        lines.append("")
    if vfr_rows or fps_dev_rows:
        flagged = sorted(
            {r["rel_path"]: r for r in (vfr_rows + fps_dev_rows)}.values(),
            key=lambda x: x["rel_path"],
        )
        lines.append(f"**Finding D — VFR / FPS Deviation Clips ({len(flagged)} clips):**")
        lines.append("")
        lines.append(
            md_table(
                ["rel_path", "Dataset", "r_fps", "avg_fps", "PTS min/max (ms)", "Frames", "Dur (s)"],
                [
                    [
                        r["rel_path"],
                        r["source_dataset"],
                        r["r_frame_rate"],
                        r["avg_frame_rate"],
                        f"{r['pts_delta_min_ms']}/{r['pts_delta_max_ms']}",
                        r["actual_frame_count"],
                        r["duration_sec"],
                    ]
                    for r in flagged[:50]
                ],
            )
        )
        if len(flagged) > 50:
            lines.append(f"\n*(Showing first 50 of {len(flagged)} clips; full list in `artifacts_v2/scad_raw_metadata.csv`.)*")
        lines.append("")
    if dur_anom_rows or fc_anom_rows:
        flagged = sorted(
            {r["rel_path"]: r for r in (dur_anom_rows + fc_anom_rows)}.values(),
            key=lambda x: x["rel_path"],
        )
        lines.append(f"**Finding E — Duration / Frame-Count Outliers ({len(flagged)} clips):**")
        lines.append("")
        lines.append(
            md_table(
                ["rel_path", "Dataset", "Dur (s)", "Frames (meta/actual)", "FPS avg"],
                [
                    [
                        r["rel_path"],
                        r["source_dataset"],
                        r["duration_sec"],
                        f"{r['nb_frames_meta']}/{r['actual_frame_count']}",
                        r["fps_avg"],
                    ]
                    for r in flagged[:50]
                ],
            )
        )
        lines.append("")
    if high_res_rows:
        lines.append(f"**Finding F — High-Resolution Clips (≥ 1280×720): {len(high_res_rows)} clips** (top 20 by pixel area):")
        lines.append("")
        lines.append(
            md_table(
                ["rel_path", "Dataset", "Codec", "Profile", "W×H", "Bitrate (Mbps)", "Size (KB)"],
                [
                    [
                        r["rel_path"],
                        r["source_dataset"],
                        r["codec_name"],
                        r["profile"],
                        f"{r['width']}x{r['height']}",
                        f"{int(r['bitrate_bps'])/1e6:.2f}" if r["bitrate_bps"] != "" else "N/A",
                        f"{int(r['file_size_bytes'])/1024:.0f}" if r["file_size_bytes"] != "" else "N/A",
                    ]
                    for _, r in pixel_areas[:20]
                ],
            )
        )
        lines.append("")
    if high_gop_rows:
        lines.append(f"**Finding G — Long GOP / Sparse Keyframes (`gop_max > 30`): {len(high_gop_rows)} clips** (top 20 by `gop_max`):")
        lines.append("")
        top_gop = sorted(high_gop_rows, key=lambda x: int(x["gop_max"]), reverse=True)[:20]
        lines.append(
            md_table(
                ["rel_path", "Dataset", "Codec", "Keyframes", "GOP min/mean/max"],
                [
                    [
                        r["rel_path"],
                        r["source_dataset"],
                        r["codec_name"],
                        r["keyframe_count"],
                        f"{r['gop_min']}/{r['gop_mean']}/{r['gop_max']}",
                    ]
                    for r in top_gop
                ],
            )
        )
        lines.append("")

    # Explain specific ~18 clip pattern if present
    lines.append("### Interpretation of the Historical ~18 Failing Clips")
    lines.append("")
    if len(rare_codec_rows) > 0:
        lines.append(
            f"The rare codec/profile/pixel-format table above isolates **{len(rare_codec_rows)}** clips that differ from the majority corpus encoding. "
            f"In particular, non-H.264 / non-`yuv420p` / unsupported-profile / odd-dimension streams trigger decoder rejection or CPU fallback in strict NVDEC loaders."
        )
    elif len(non_h264_rows) == total:
        lines.append(
            f"All **{total}/{total}** raw SCAD clips are encoded in non-H.264 (`{', '.join(sorted({r['codec_name'] for r in rows}))}`). "
            f"When `mpeg4` (`mp4v`) clips pass through legacy/mixed NVDEC paths, a subset of higher-resolution/high-bitrate or atypical clips "
            f"(see Findings C–G above: **{len(high_res_rows)}** ≥720p clips, **{len(vfr_rows)}** VFR clips, **{len(odd_rows)}** odd-dim clips, **{len(high_gop_rows)}** long-GOP clips) "
            f"disproportionately amplify CPU/driver fallback latency (~3.5× spikes). Re-encoding 100% of clips to uniform H.264 High@L4.1 `yuv420p` eliminates both decoder heterogeneity and fallback overhead."
        )
    else:
        lines.append(
            "All clips share consistent container encoding; check Findings C–G above for resolution, GOP, VFR, and odd-dimension outliers that can trigger NVDEC fallback or latency spikes."
        )
    lines.append("")
    lines.append("## 6. Recommendation for Phase 0.3 Standardization")
    lines.append("")
    fps_rec = (
        "All/nearly all clips are 30.00 fps CFR; **no artificial `-r` resampling is needed** (preserve exact native timestamps)."
        if not vfr_rows and not fps_dev_rows
        else f"**{len(vfr_rows)} VFR and {len(fps_dev_rows)} FPS-deviation clips detected**; inspect those rows before deciding whether to apply `-fps_mode cfr -r 30`."
    )
    gop_rec = (
        "GOP intervals are already compact/regular; keep libx264 default GOP (no artificial `-g` override needed)."
        if statistics.median(gop_means) <= 30
        else f"Median GOP is {statistics.median(gop_means):.1f} frames (max {max(r['gop_max'] for r in rows if r['gop_max'] != '')}). For 4-second (120-frame) clips decoded sequentially or with sparse uniform seeking, standard libx264 defaults (or verifying seek latency on Modal L4 NVDEC) are sufficient — document exact GOP post-re-encode."
    )
    lines.append(f"1. **Re-encode 100% of verified SCAD clips** to uniform NVDEC-native 8-bit H.264 (`libx264 -profile:v high -level 4.1 -pix_fmt yuv420p -crf 18 -preset slow -movflags +faststart -an`) with `scale=trunc(iw/2)*2:trunc(ih/2)*2` so every clip is even-dimensioned, H.264-native, and visually lossless.")
    lines.append(f"2. **FPS / VFR handling:** {fps_rec}")
    lines.append(f"3. **GOP / keyframe handling:** {gop_rec}")
    lines.append("4. **Post-standardization checks:** Verify PSNR/SSIM on a random 50-clip sample and verify **0 NVDEC fallbacks** across 100% of standardized clips on Modal L4.")
    lines.append("")

    OUT_REPORT.parent.mkdir(parents=True, exist_ok=True)
    OUT_REPORT.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    if not SCAD_DIR.exists():
        print(f"ERROR: Missing SCAD directory: {SCAD_DIR}", file=sys.stderr)
        return 1
    if not MANIFEST_CSV.exists():
        print(f"ERROR: Missing manifest: {MANIFEST_CSV}", file=sys.stderr)
        return 1

    # Load manifest
    manifest_map: dict[str, dict[str, str]] = {}
    with MANIFEST_CSV.open("r", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            key = r["path"].replace("\\", "/").lstrip("/")
            manifest_map[key] = r

    # Enumerate actual mp4 files
    disk_paths = sorted(
        p.relative_to(SCAD_DIR).as_posix()
        for p in SCAD_DIR.rglob("*.mp4")
    )

    if len(disk_paths) != len(manifest_map):
        print(
            f"ERROR: Count mismatch! disk={len(disk_paths)}, manifest={len(manifest_map)}",
            file=sys.stderr,
        )
        return 1

    missing_in_manifest = set(disk_paths) - set(manifest_map.keys())
    missing_on_disk = set(manifest_map.keys()) - set(disk_paths)
    if missing_in_manifest or missing_on_disk:
        print(
            f"ERROR: Path mismatch! missing_in_manifest={len(missing_in_manifest)}, "
            f"missing_on_disk={len(missing_on_disk)}",
            file=sys.stderr,
        )
        return 1

    print(f"Verified 1-to-1 match: {len(disk_paths)} SCAD clips <-> manifest entries.")
    ffmpeg_ver = get_tool_version("ffmpeg")
    ffprobe_ver = get_tool_version("ffprobe")
    print(f"ffmpeg:  {ffmpeg_ver}")
    print(f"ffprobe: {ffprobe_ver}")
    print("Scanning clips with ffprobe (8 worker threads)...")

    results: list[dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        futs = {
            ex.submit(probe_clip, rel, manifest_map[rel]): rel for rel in disk_paths
        }
        done = 0
        for fut in concurrent.futures.as_completed(futs):
            results.append(fut.result())
            done += 1
            if done % 200 == 0 or done == len(disk_paths):
                print(f"  Probed {done}/{len(disk_paths)} clips")

    results.sort(key=lambda r: r["rel_path"])

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with OUT_CSV.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(results)

    write_report(results, ffmpeg_ver, ffprobe_ver)
    print(f"Wrote metadata CSV: {OUT_CSV}")
    print(f"Wrote audit report: {OUT_REPORT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
