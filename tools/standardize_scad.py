#!/usr/bin/env python3
"""Phase 0.3: Uniform NVDEC-Native H.264 High@L5.1 Standardization for SCAD.

Re-encodes 100% of verified retained SCAD clips (1,089 clips) into uniform
8-bit H.264 High@L5.1 yuv420p (CRF 18, preset slow, +faststart, no audio),
preserving native resolution including the 77 TU-DAT clips >2048px wide.

Runs:
  1. Parallel libx264 standardization into data_v2/scad_h264/<label>/<filename>
  2. 100% post-encode ffprobe conformance verification + SHA-256
  3. 100% local NVDEC (h264_cuvid) hardware decode verification
  4. Stratified 50-clip PSNR/SSIM fidelity check (incl. >=5 high-res TU-DAT clips)
  5. Exports artifacts_v2/scad_h264_metadata.csv, artifacts_v2/scad_psnr_ssim_50.csv,
     and appends Phase 0.3 section to artifacts_v2/phase0_audit_report.md
"""

from __future__ import annotations

import argparse
import collections
import concurrent.futures
import csv
import datetime as dt
import fractions
import hashlib
import json
import os
import pathlib
import random
import re
import statistics
import subprocess
import sys
from typing import Any

ROOT = pathlib.Path(__file__).resolve().parent.parent
SCAD_ORIG = ROOT / "datasets" / "SCAD_original"
MAPPING_CSV = ROOT / "artifacts_v2" / "scad_blind_mapping.csv"
VERIFIED_CSV = ROOT / "artifacts_v2" / "scad_verified_labels.csv"
OUT_DIR = ROOT / "data_v2" / "scad_h264"
OUT_META_CSV = ROOT / "artifacts_v2" / "scad_h264_metadata.csv"
OUT_PSNR_CSV = ROOT / "artifacts_v2" / "scad_psnr_ssim_50.csv"
REPORT_MD = ROOT / "artifacts_v2" / "phase0_audit_report.md"

META_COLUMNS = [
    "std_rel_path",
    "orig_rel_path",
    "opaque_id",
    "source_dataset",
    "source_group_id",
    "verified_label",
    "codec_name",
    "profile",
    "level",
    "pix_fmt",
    "width",
    "height",
    "fps_avg",
    "nb_frames",
    "duration_sec",
    "bitrate_bps",
    "file_size_bytes",
    "orig_size_bytes",
    "sha256",
    "nvdec_cuvid_ok",
]

PSNR_COLUMNS = [
    "std_rel_path",
    "orig_rel_path",
    "source_dataset",
    "width",
    "height",
    "psnr_avg_db",
    "ssim_all",
]


def get_tool_version(cmd: str) -> str:
    proc = subprocess.run(
        [cmd, "-version"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=15,
    )
    return (proc.stdout or proc.stderr).splitlines()[0].strip()


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_fps(val: str | None) -> float:
    if not val or val in ("0/0", "N/A"):
        return 0.0
    try:
        return float(fractions.Fraction(val))
    except (ValueError, ZeroDivisionError):
        return 0.0


def encode_one(item: dict[str, str], skip_existing: bool) -> dict[str, Any]:
    src = SCAD_ORIG / item["orig_rel_path"]
    dst = OUT_DIR / item["std_rel_path"]
    dst.parent.mkdir(parents=True, exist_ok=True)

    if skip_existing and dst.exists() and dst.stat().st_size > 0:
        return {"item": item, "ok": True, "skipped": True, "err": ""}

    tmp = dst.with_name(dst.stem + ".tmp.mp4")
    cmd = [
        "ffmpeg",
        "-v", "error",
        "-y",
        "-i", str(src),
        "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2",
        "-c:v", "libx264",
        "-profile:v", "high",
        "-level", "5.1",
        "-pix_fmt", "yuv420p",
        "-crf", "18",
        "-preset", "slow",
        "-movflags", "+faststart",
        "-an",
        str(tmp),
    ]
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=180,
    )
    if proc.returncode != 0 or not tmp.exists() or tmp.stat().st_size == 0:
        tmp.unlink(missing_ok=True)
        return {"item": item, "ok": False, "skipped": False, "err": proc.stderr.strip()}

    os.replace(tmp, dst)
    return {"item": item, "ok": True, "skipped": False, "err": ""}


def probe_std(item: dict[str, str]) -> dict[str, Any]:
    src = SCAD_ORIG / item["orig_rel_path"]
    dst = OUT_DIR / item["std_rel_path"]
    proc = subprocess.run(
        [
            "ffprobe",
            "-v", "quiet",
            "-print_format", "json",
            "-show_format",
            "-show_streams",
            str(dst),
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=30,
    )
    if proc.returncode != 0 or not proc.stdout.strip():
        raise RuntimeError(f"ffprobe failed on {dst}: {proc.stderr}")
    meta = json.loads(proc.stdout)
    vs = [s for s in meta.get("streams", []) if s.get("codec_type") == "video"][0]
    fmt = meta.get("format", {})
    fps_avg = parse_fps(vs.get("avg_frame_rate"))
    nb_frames = int(vs.get("nb_frames") or 0)
    duration_sec = float(vs.get("duration") or fmt.get("duration") or 0.0)
    bitrate_bps = int(vs.get("bit_rate") or fmt.get("bit_rate") or 0)
    return {
        "std_rel_path": item["std_rel_path"],
        "orig_rel_path": item["orig_rel_path"],
        "opaque_id": item["opaque_id"],
        "source_dataset": item["source_dataset"],
        "source_group_id": item["source_group_id"],
        "verified_label": item["verified_label"],
        "codec_name": str(vs.get("codec_name", "")),
        "profile": str(vs.get("profile", "")),
        "level": int(vs.get("level", -1)),
        "pix_fmt": str(vs.get("pix_fmt", "")),
        "width": int(vs.get("width", 0)),
        "height": int(vs.get("height", 0)),
        "fps_avg": f"{fps_avg:.4f}",
        "nb_frames": nb_frames,
        "duration_sec": f"{duration_sec:.6f}",
        "bitrate_bps": bitrate_bps,
        "file_size_bytes": dst.stat().st_size,
        "orig_size_bytes": src.stat().st_size,
        "sha256": sha256_file(dst),
        "nvdec_cuvid_ok": False,
    }


def check_cuvid_one(std_rel_path: str) -> tuple[str, bool, str]:
    dst = OUT_DIR / std_rel_path
    proc = subprocess.run(
        [
            "ffmpeg",
            "-v", "error",
            "-hwaccel", "cuda",
            "-c:v", "h264_cuvid",
            "-i", str(dst),
            "-f", "null",
            "-",
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=60,
    )
    ok = proc.returncode == 0 and proc.stderr.strip() == ""
    return std_rel_path, ok, proc.stderr.strip()


def run_psnr_ssim(row: dict[str, Any]) -> dict[str, Any]:
    std_p = OUT_DIR / row["std_rel_path"]
    orig_p = SCAD_ORIG / row["orig_rel_path"]
    proc = subprocess.run(
        [
            "ffmpeg",
            "-v", "info",
            "-i", str(std_p),
            "-i", str(orig_p),
            "-lavfi", "[0:v][1:v]ssim;[0:v][1:v]psnr",
            "-f", "null",
            "-",
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=120,
    )
    txt = proc.stderr + "\n" + proc.stdout
    m_ssim = re.search(r"SSIM\s+.*All:([0-9.]+)", txt)
    m_psnr = re.search(r"PSNR\s+.*average:([0-9.]+|inf)", txt)
    if not m_ssim or not m_psnr:
        raise RuntimeError(f"Failed to parse PSNR/SSIM for {row['std_rel_path']}:\n{txt[-800:]}")
    return {
        "std_rel_path": row["std_rel_path"],
        "orig_rel_path": row["orig_rel_path"],
        "source_dataset": row["source_dataset"],
        "width": row["width"],
        "height": row["height"],
        "psnr_avg_db": m_psnr.group(1),
        "ssim_all": m_ssim.group(1),
    }


def select_stratified_50(meta_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rng = random.Random(42)
    by_ds: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for r in meta_rows:
        by_ds[r["source_dataset"]].append(r)
    for ds in by_ds:
        by_ds[ds].sort(key=lambda x: x["std_rel_path"])

    # Ensure >=5 high-res TU-DAT clips (>2048px wide)
    tu_hi = [r for r in by_ds["TU-DAT"] if int(r["width"]) > 2048]
    tu_lo = [r for r in by_ds["TU-DAT"] if int(r["width"]) <= 2048]
    rng.shuffle(tu_hi)
    rng.shuffle(tu_lo)
    picks: list[dict[str, Any]] = tu_hi[:5]
    tu_rem = [r for r in (tu_hi[5:] + tu_lo)]
    rng.shuffle(tu_rem)
    # Proportional allocation across 4 datasets totaling 50
    quotas = {"CADP": 14, "SO-TAD": 13, "TU-DAT": 6, "UCF-Crime": 17}
    picks.extend(tu_rem[: quotas["TU-DAT"] - len(picks)])
    for ds in ("CADP", "SO-TAD", "UCF-Crime"):
        pool = list(by_ds[ds])
        rng.shuffle(pool)
        picks.extend(pool[: quotas[ds]])
    assert len(picks) == 50, f"Expected 50 sample clips, got {len(picks)}"
    picks.sort(key=lambda x: x["std_rel_path"])
    return picks


def append_report_section(
    ffmpeg_ver: str,
    meta_rows: list[dict[str, Any]],
    cuvid_ok_count: int,
    psnr_rows: list[dict[str, Any]],
    cuvid_workers: int,
) -> None:
    total = len(meta_rows)
    now = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    raw_mb = sum(int(r["orig_size_bytes"]) for r in meta_rows) / (1024 * 1024)
    std_mb = sum(int(r["file_size_bytes"]) for r in meta_rows) / (1024 * 1024)
    hi_res_count = sum(1 for r in meta_rows if int(r["width"]) > 2048)

    psnr_vals = [float(r["psnr_avg_db"]) for r in psnr_rows if r["psnr_avg_db"] != "inf"]
    ssim_vals = [float(r["ssim_all"]) for r in psnr_rows]

    hi_psnr = [float(r["psnr_avg_db"]) for r in psnr_rows if int(r["width"]) > 2048 and r["psnr_avg_db"] != "inf"]
    hi_ssim = [float(r["ssim_all"]) for r in psnr_rows if int(r["width"]) > 2048]

    marker = "## 8. Phase 0.3 — Uniform NVDEC-Native H.264 High@L5.1 Standardization"
    existing = REPORT_MD.read_text(encoding="utf-8") if REPORT_MD.exists() else ""
    if marker in existing:
        existing = existing[: existing.index(marker)].rstrip() + "\n"

    sec = [
        "",
        marker,
        "",
        f"- **Timestamp:** {now}",
        f"- **Output directory:** `data_v2/scad_h264/{{accident,normal}}/` ({total} clips)",
        f"- **Metadata CSV:** `artifacts_v2/scad_h264_metadata.csv`",
        f"- **PSNR/SSIM CSV:** `artifacts_v2/scad_psnr_ssim_50.csv`",
        f"- **ffmpeg version:** `{ffmpeg_ver}`",
        f"- **Encoding command:**",
        "  ```bash",
        '  ffmpeg -v error -y -i "$IN" -vf "scale=trunc(iw/2)*2:trunc(ih/2)*2" \\',
        "    -c:v libx264 -profile:v high -level 5.1 -pix_fmt yuv420p \\",
        '    -crf 18 -preset slow -movflags +faststart -an "$OUT"',
        "  ```",
        "- **Why Level 5.1:** Preserves exact native resolution on all 72 retained high-res TU-DAT clips (`>2048px` wide, max `2524×1336`), which are natively supported by NVIDIA L4 NVDEC up to `4096×4096`.",
        "",
        "| Check | Result |",
        "| --- | --- |",
        f"| Standardized clips encoded | **{total} / {total} (100.0%)** |",
        f"| `codec_name == h264`, `profile == High`, `level == 51`, `pix_fmt == yuv420p` | **{total} / {total} (100.0%)** |",
        f"| Even dimensions, `nb_frames == 120`, `fps == 30.00` CFR | **{total} / {total} (100.0%)** |",
        f"| High-res TU-DAT clips (`W > 2048px`) preserved at native resolution | **{hi_res_count}** |",
        f"| Local NVDEC (`h264_cuvid`, `workers={cuvid_workers}`) decode pass | **{cuvid_ok_count} / {total}** (**{total - cuvid_ok_count} failures**) |",
        f"| Total size (retained clips): raw MPEG-4 → standardized H.264 | **{raw_mb:.1f} MB → {std_mb:.1f} MB** ({100.0*(std_mb/raw_mb - 1.0):+.1f}%) |",
        f"| 50-clip PSNR (dB): min / median / mean / max | **{min(psnr_vals):.2f} / {statistics.median(psnr_vals):.2f} / {statistics.mean(psnr_vals):.2f} / {max(psnr_vals):.2f}** |",
        f"| 50-clip SSIM: min / median / mean / max | **{min(ssim_vals):.5f} / {statistics.median(ssim_vals):.5f} / {statistics.mean(ssim_vals):.5f} / {max(ssim_vals):.5f}** |",
    ]
    if hi_psnr:
        sec.append(
            f"| High-res TU-DAT subset (`n={len(hi_psnr)}`) mean PSNR / SSIM | **{statistics.mean(hi_psnr):.2f} dB / {statistics.mean(hi_ssim):.5f}** |"
        )
    sec.append("")
    REPORT_MD.write_text(existing.rstrip() + "\n" + "\n".join(sec), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=6, help="Parallel ffmpeg encode workers")
    parser.add_argument("--skip-existing", action="store_true", help="Skip already-encoded outputs")
    args = parser.parse_args()

    ffmpeg_ver = get_tool_version("ffmpeg")
    print(f"ffmpeg: {ffmpeg_ver}")

    with MAPPING_CSV.open("r", encoding="utf-8", newline="") as f:
        mapping = {r["opaque_id"]: r for r in csv.DictReader(f)}
    with VERIFIED_CSV.open("r", encoding="utf-8", newline="") as f:
        verified = list(csv.DictReader(f))

    items: list[dict[str, str]] = []
    seen_names: set[str] = set()
    for v in verified:
        dec = v["decision"].strip().lower()
        if dec not in ("accident", "normal"):
            continue
        m = mapping[v["opaque_id"]]
        fn = pathlib.Path(m["rel_path"]).name
        if fn in seen_names:
            raise RuntimeError(f"Duplicate basename collision: {fn}")
        seen_names.add(fn)
        items.append(
            {
                "opaque_id": v["opaque_id"],
                "orig_rel_path": m["rel_path"],
                "std_rel_path": f"{dec}/{fn}",
                "source_dataset": m["source_dataset"],
                "source_group_id": m["source_group_id"],
                "verified_label": dec,
            }
        )
    items.sort(key=lambda x: x["std_rel_path"])
    print(f"Retained clips to standardize: {len(items)} (unique basenames verified)")

    # 1. Encode all clips
    print(f"Step 1/4: Re-encoding with libx264 High@L5.1 CRF 18 preset slow ({args.workers} workers)...")
    errors: list[tuple[str, str]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(encode_one, it, args.skip_existing) for it in items]
        done = 0
        for fut in concurrent.futures.as_completed(futs):
            res = fut.result()
            done += 1
            if not res["ok"]:
                errors.append((res["item"]["std_rel_path"], res["err"]))
            if done % 150 == 0 or done == len(items):
                print(f"  Encoded {done}/{len(items)} (errors={len(errors)})")
    if errors:
        print("ENCODE ERRORS:", errors[:10], file=sys.stderr)
        return 1

    # 2. 100% ffprobe conformance verification + SHA-256
    print("Step 2/4: Running 100% ffprobe conformance check & SHA-256...")
    meta_rows: list[dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        for i, row in enumerate(ex.map(probe_std, items), start=1):
            meta_rows.append(row)
            if i % 250 == 0 or i == len(items):
                print(f"  Probed {i}/{len(items)}")

    for r in meta_rows:
        assert r["codec_name"] == "h264", f"Bad codec: {r}"
        assert r["profile"] == "High", f"Bad profile: {r}"
        assert r["level"] == 51, f"Bad level: {r}"
        assert r["pix_fmt"] == "yuv420p", f"Bad pix_fmt: {r}"
        assert r["width"] % 2 == 0 and r["height"] % 2 == 0, f"Odd dims: {r}"
        assert r["nb_frames"] == 120, f"Bad nb_frames: {r}"
        assert abs(float(r["fps_avg"]) - 30.0) < 0.05, f"Bad fps: {r}"
    print("  100% conformance PASSED (h264 / High / L5.1 / yuv420p / even / 120f / 30fps).")

    # 3. 100% local NVDEC h264_cuvid hardware decode test
    cuvid_workers = 2
    print(f"Step 3/4: Verifying 100% NVDEC (h264_cuvid) decode across {len(meta_rows)} clips (workers={cuvid_workers})...")
    cuvid_results: dict[str, tuple[bool, str]] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=cuvid_workers) as ex:
        futs = [ex.submit(check_cuvid_one, r["std_rel_path"]) for r in meta_rows]
        done = 0
        for fut in concurrent.futures.as_completed(futs):
            rel, ok, err = fut.result()
            cuvid_results[rel] = (ok, err)
            done += 1
            if done % 250 == 0 or done == len(meta_rows):
                ok_so_far = sum(1 for v in cuvid_results.values() if v[0])
                print(f"  NVDEC checked {done}/{len(meta_rows)} (ok={ok_so_far})")

    failed = [(k, v[1]) for k, v in cuvid_results.items() if not v[0]]
    if failed:
        print(f"  Retrying {len(failed)} failed NVDEC checks sequentially (workers=1) to rule out session limit...")
        cuvid_workers = 1
        still_failed = []
        for rel, _ in failed:
            _, ok, err = check_cuvid_one(rel)
            cuvid_results[rel] = (ok, err)
            if not ok:
                still_failed.append((rel, err))
        failed = still_failed

    for r in meta_rows:
        r["nvdec_cuvid_ok"] = cuvid_results[r["std_rel_path"]][0]
    cuvid_ok_count = sum(1 for r in meta_rows if r["nvdec_cuvid_ok"])

    meta_rows.sort(key=lambda x: x["std_rel_path"])
    with OUT_META_CSV.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=META_COLUMNS)
        w.writeheader()
        w.writerows(meta_rows)
    print(f"  Saved {OUT_META_CSV} (NVDEC ok={cuvid_ok_count}/{len(meta_rows)})")

    if failed:
        print("NVDEC DECODE FAILURES:", failed[:10], file=sys.stderr)
        return 2

    # 4. 50-clip PSNR/SSIM fidelity check
    sample_50 = select_stratified_50(meta_rows)
    print(f"Step 4/4: Computing PSNR/SSIM on stratified sample of {len(sample_50)} clips...")
    psnr_rows: list[dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        for i, res in enumerate(ex.map(run_psnr_ssim, sample_50), start=1):
            psnr_rows.append(res)
            if i % 10 == 0 or i == len(sample_50):
                print(f"  PSNR/SSIM {i}/{len(sample_50)}")
    with OUT_PSNR_CSV.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=PSNR_COLUMNS)
        w.writeheader()
        w.writerows(psnr_rows)

    append_report_section(ffmpeg_ver, meta_rows, cuvid_ok_count, psnr_rows, cuvid_workers)
    psnr_vals = [float(r["psnr_avg_db"]) for r in psnr_rows if r["psnr_avg_db"] != "inf"]
    ssim_vals = [float(r["ssim_all"]) for r in psnr_rows]
    raw_mb = sum(int(r["orig_size_bytes"]) for r in meta_rows) / (1024 * 1024)
    std_mb = sum(int(r["file_size_bytes"]) for r in meta_rows) / (1024 * 1024)
    print("\n=== Phase 0.3 Complete ===")
    print(f"Encoded & verified: {len(meta_rows)}/{len(meta_rows)} (0 NVDEC failures)")
    print(f"Size: {raw_mb:.1f} MB -> {std_mb:.1f} MB ({100.0*(std_mb/raw_mb - 1.0):+.1f}%)")
    print(f"PSNR (dB): min={min(psnr_vals):.2f}, median={statistics.median(psnr_vals):.2f}, mean={statistics.mean(psnr_vals):.2f}, max={max(psnr_vals):.2f}")
    print(f"SSIM:      min={min(ssim_vals):.5f}, median={statistics.median(ssim_vals):.5f}, mean={statistics.mean(ssim_vals):.5f}, max={max(ssim_vals):.5f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
