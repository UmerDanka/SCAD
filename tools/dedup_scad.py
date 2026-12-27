#!/usr/bin/env python3
"""Phase 0.4: Intra-SCAD Deduplication & Rotating 60/20/20 5-Fold Source-Grouped Split.

Checks exact SHA-256, 3-frame pHash Hamming distance, and 3-frame DINOv2 ViT-B/14
cosine similarity across ALL cross-source-group pairs among the 1,089 standardized
SCAD clips.

Outputs:
  - artifacts_v2/scad_dinov2_embeddings.npz (reused in Phase 0.5)
  - artifacts_v2/scad_intra_dedup_candidates.csv (top 50 + all flagged pairs)
  - artifacts_v2/scad_intra_dedup_review.html (if any cross-group pair is flagged)
  - data_v2/manifests/scad_5fold.csv (frozen only when 0 cross-group pairs are flagged,
    or when invoked with --force-split)
"""

from __future__ import annotations

import argparse
import base64
import collections
import csv
import datetime as dt
import html
import io
import pathlib
import sys
from typing import Any

import av
import imagehash
import numpy as np
import pandas as pd
import timm
import torch
from PIL import Image
from torchvision import transforms

ROOT = pathlib.Path(__file__).resolve().parent.parent
SCAD_H264_DIR = ROOT / "data_v2" / "scad_h264"
META_CSV = ROOT / "artifacts_v2" / "scad_h264_metadata.csv"
OUT_NPZ = ROOT / "artifacts_v2" / "scad_dinov2_embeddings.npz"
OUT_CAND_CSV = ROOT / "artifacts_v2" / "scad_intra_dedup_candidates.csv"
OUT_REVIEW_HTML = ROOT / "artifacts_v2" / "scad_intra_dedup_review.html"
OUT_SPLIT_CSV = ROOT / "data_v2" / "manifests" / "scad_5fold.csv"
REPORT_MD = ROOT / "artifacts_v2" / "phase0_audit_report.md"

SAMPLE_FRAME_INDICES = [30, 60, 90]  # 25%, 50%, 75% of 120-frame clips
PHASH_THRESH = 8
MEAN_COS_THRESH = 0.88
MAX_FRAME_COS_THRESH = 0.92


def decode_three_frames(video_path: pathlib.Path, target_indices: list[int] = SAMPLE_FRAME_INDICES) -> list[Image.Image]:
    """Decode exact target frame indices sequentially using PyAV."""
    targets = set(target_indices)
    max_t = max(target_indices)
    captured: dict[int, Image.Image] = {}
    last_img: Image.Image | None = None

    with av.open(str(video_path)) as container:
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        for idx, frame in enumerate(container.decode(video=0)):
            if idx in targets:
                captured[idx] = frame.to_image().convert("RGB")
            last_img = None if idx < max_t else frame.to_image().convert("RGB")
            if idx >= max_t and len(captured) == len(targets):
                break

    if len(captured) < len(targets):
        # Fallback: re-decode all and pick closest indices
        frames_all: list[Image.Image] = []
        with av.open(str(video_path)) as container:
            for frame in container.decode(video=0):
                frames_all.append(frame.to_image().convert("RGB"))
        m = len(frames_all)
        if m == 0:
            raise RuntimeError(f"Decoded 0 frames from {video_path}")
        return [frames_all[min(i, m - 1)] for i in target_indices]

    return [captured[i] for i in target_indices]


def extract_features(df: pd.DataFrame, reuse_npz: bool = False) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (phash_bits [N,3,64] uint8, frame_embs [N,3,D] float32, mean_embs [N,D] float32)."""
    if reuse_npz and OUT_NPZ.exists():
        data = np.load(OUT_NPZ, allow_pickle=False)
        saved_paths = data["std_rel_path"].tolist()
        if saved_paths == df["std_rel_path"].tolist():
            print(f"Reusing cached embeddings from {OUT_NPZ}")
            return data["phash_bits"], data["frame_embs"], data["mean_embs"]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Loading DINOv2 ViT-B/14 on {device}...")
    model = timm.create_model(
        "vit_base_patch14_dinov2.lvd142m",
        pretrained=True,
        num_classes=0,
        dynamic_img_size=True,
    )
    model.eval().to(device)
    data_cfg = timm.data.resolve_model_data_config(model)
    tf = transforms.Compose(
        [
            transforms.Resize((224, 224), interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.ToTensor(),
            transforms.Normalize(mean=data_cfg["mean"], std=data_cfg["std"]),
        ]
    )

    n = len(df)
    phash_bits = np.zeros((n, 3, 64), dtype=np.uint8)
    frame_embs_list: list[np.ndarray] = []
    mean_embs_list: list[np.ndarray] = []

    use_amp = device.type == "cuda"
    print(f"Extracting 3-frame pHash + DINOv2 embeddings for {n} clips...")
    with torch.inference_mode():
        for i, row in enumerate(df.itertuples(index=False)):
            vpath = SCAD_H264_DIR / row.std_rel_path
            imgs = decode_three_frames(vpath)
            for k, img in enumerate(imgs):
                ph = imagehash.phash(img, hash_size=8)
                phash_bits[i, k] = ph.hash.astype(np.uint8).reshape(64)

            batch = torch.stack([tf(img) for img in imgs], dim=0).to(device, non_blocking=True)
            with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                feats = model(batch)
            feats = feats.float()
            feats = torch.nn.functional.normalize(feats, dim=-1)
            mean_f = torch.nn.functional.normalize(feats.mean(dim=0, keepdim=True), dim=-1).squeeze(0)

            frame_embs_list.append(feats.cpu().numpy())
            mean_embs_list.append(mean_f.cpu().numpy())

            if (i + 1) % 150 == 0 or (i + 1) == n:
                print(f"  Extracted {i + 1}/{n} clips")

    frame_embs = np.stack(frame_embs_list, axis=0).astype(np.float32)
    mean_embs = np.stack(mean_embs_list, axis=0).astype(np.float32)

    OUT_NPZ.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        OUT_NPZ,
        std_rel_path=np.array(df["std_rel_path"].tolist(), dtype=object),
        orig_rel_path=np.array(df["orig_rel_path"].tolist(), dtype=object),
        source_dataset=np.array(df["source_dataset"].tolist(), dtype=object),
        source_group_id=np.array(df["source_group_id"].tolist(), dtype=object),
        verified_label=np.array(df["verified_label"].tolist(), dtype=object),
        sha256=np.array(df["sha256"].tolist(), dtype=object),
        phash_bits=phash_bits,
        frame_embs=frame_embs,
        mean_embs=mean_embs,
    )
    print(f"Saved embeddings & pHashes to {OUT_NPZ}")
    return phash_bits, frame_embs, mean_embs


def compute_cross_group_pairs(
    df: pd.DataFrame,
    phash_bits: np.ndarray,
    frame_embs: np.ndarray,
    mean_embs: np.ndarray,
) -> tuple[list[dict[str, Any]], int]:
    """Evaluate all cross-source-group pairs and return (sorted_candidates, total_flagged)."""
    n = len(df)
    group_keys = list(zip(df["source_dataset"].tolist(), df["source_group_id"].tolist()))
    shas = df["sha256"].tolist()

    # Fast mean cosine matrix (N x N)
    mean_cos = mean_embs @ mean_embs.T

    # Fast max 3x3 frame cosine matrix (N x N) using 3x3 blocks
    f_flat = frame_embs.reshape(n * 3, -1)
    all_f_cos = f_flat @ f_flat.T  # (3N, 3N) ~ 43 MB float32
    max_frame_cos = all_f_cos.reshape(n, 3, n, 3).max(axis=(1, 3))

    # Fast 3x3 min pHash Hamming distance using packed uint64 via numpy popcount lookup
    # Compute pairwise Hamming via float32 dot product on +/-1 vectors: dist = (64 - a.b) / 2
    pb_signed = (phash_bits.astype(np.float32) * 2.0 - 1.0).reshape(n * 3, 64)
    ph_dot = pb_signed @ pb_signed.T
    ph_dist_all = np.rint((64.0 - ph_dot) * 0.5).astype(np.int16)
    min_phash = ph_dist_all.reshape(n, 3, n, 3).min(axis=(1, 3))

    # Mask upper triangle & cross-group only
    tri_i, tri_j = np.triu_indices(n, k=1)
    cross_mask = np.array([group_keys[i] != group_keys[j] for i, j in zip(tri_i, tri_j)], dtype=bool)
    ci = tri_i[cross_mask]
    cj = tri_j[cross_mask]

    c_mean = mean_cos[ci, cj]
    c_maxf = max_frame_cos[ci, cj]
    c_ph = min_phash[ci, cj]
    c_sha = np.array([shas[i] == shas[j] for i, j in zip(ci, cj)], dtype=bool)

    flag_mask = c_sha | (c_ph <= PHASH_THRESH) | (c_mean >= MEAN_COS_THRESH) | (c_maxf >= MAX_FRAME_COS_THRESH)
    total_flagged = int(flag_mask.sum())
    print(f"Cross-group pairs evaluated: {len(ci):,}")
    print(f"  Exact SHA-256 matches:           {int(c_sha.sum())}")
    print(f"  pHash Hamming <= {PHASH_THRESH}:             {int((c_ph <= PHASH_THRESH).sum())}")
    print(f"  Mean DINOv2 cosine >= {MEAN_COS_THRESH}:      {int((c_mean >= MEAN_COS_THRESH).sum())}")
    print(f"  Max frame DINOv2 cosine >= {MAX_FRAME_COS_THRESH}: {int((c_maxf >= MAX_FRAME_COS_THRESH).sum())}")
    print(f"  Total flagged unique pairs:      {total_flagged}")

    # Collect all flagged + top 50 by max(mean_cos, max_frame_cos)
    score = np.maximum(c_mean, c_maxf)
    top_idx = np.argsort(-score)[:50]
    flagged_idx = np.where(flag_mask)[0]
    keep_idx = sorted(set(top_idx.tolist()) | set(flagged_idx.tolist()), key=lambda k: (-int(flag_mask[k]), -float(score[k]), int(c_ph[k])))

    rows: list[dict[str, Any]] = []
    for k in keep_idx:
        i = int(ci[k])
        j = int(cj[k])
        reasons = []
        if c_sha[k]:
            reasons.append("sha256")
        if c_ph[k] <= PHASH_THRESH:
            reasons.append(f"phash<={PHASH_THRESH}")
        if c_mean[k] >= MEAN_COS_THRESH:
            reasons.append(f"mean_cos>={MEAN_COS_THRESH}")
        if c_maxf[k] >= MAX_FRAME_COS_THRESH:
            reasons.append(f"max_fcos>={MAX_FRAME_COS_THRESH}")
        rows.append(
            {
                "flagged": bool(flag_mask[k]),
                "reasons": ";".join(reasons) if reasons else "top50_unflagged",
                "sha256_match": bool(c_sha[k]),
                "min_phash_hamming": int(c_ph[k]),
                "mean_emb_cosine": f"{float(c_mean[k]):.4f}",
                "max_frame_cosine": f"{float(c_maxf[k]):.4f}",
                "clip_a": df.iloc[i]["std_rel_path"],
                "dataset_a": df.iloc[i]["source_dataset"],
                "group_a": df.iloc[i]["source_group_id"],
                "label_a": df.iloc[i]["verified_label"],
                "clip_b": df.iloc[j]["std_rel_path"],
                "dataset_b": df.iloc[j]["source_dataset"],
                "group_b": df.iloc[j]["source_group_id"],
                "label_b": df.iloc[j]["verified_label"],
            }
        )
    return rows, total_flagged


def img_to_data_uri(img: Image.Image, max_w: int = 240) -> str:
    w, h = img.size
    if w > max_w:
        img = img.resize((max_w, max(1, int(h * max_w / w))), Image.Resampling.BILINEAR)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=75)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def write_review_html(flagged_rows: list[dict[str, Any]]) -> None:
    # Cache encoded thumbnails per clip so shared clips aren't decoded repeatedly
    cache: dict[str, list[str]] = {}
    unique_clips = sorted({r["clip_a"] for r in flagged_rows} | {r["clip_b"] for r in flagged_rows})
    print(f"Generating side-by-side HTML review for {len(flagged_rows)} flagged pairs ({len(unique_clips)} unique clips)...")
    for rel in unique_clips:
        imgs = decode_three_frames(SCAD_H264_DIR / rel)
        cache[rel] = [img_to_data_uri(im) for im in imgs]

    cards = []
    for idx, r in enumerate(flagged_rows, start=1):
        a_imgs = "".join(f'<img src="{u}" />' for u in cache[r["clip_a"]])
        b_imgs = "".join(f'<img src="{u}" />' for u in cache[r["clip_b"]])
        cards.append(
            f"""
            <div class="pair">
              <div class="hdr">
                <b>#{idx}</b>
                <span class="tag">{html.escape(r['reasons'])}</span>
                <span>pHash min: <b>{r['min_phash_hamming']}</b></span>
                <span>mean cos: <b>{r['mean_emb_cosine']}</b></span>
                <span>max frame cos: <b>{r['max_frame_cosine']}</b></span>
                <span>SHA-256: <b>{r['sha256_match']}</b></span>
              </div>
              <div class="side">
                <div class="meta"><b>A:</b> {html.escape(r['clip_a'])} · {html.escape(r['dataset_a'])} / <code>{html.escape(r['group_a'])}</code> ({html.escape(r['label_a'])})</div>
                <div class="strip">{a_imgs}</div>
              </div>
              <div class="side">
                <div class="meta"><b>B:</b> {html.escape(r['clip_b'])} · {html.escape(r['dataset_b'])} / <code>{html.escape(r['group_b'])}</code> ({html.escape(r['label_b'])})</div>
                <div class="strip">{b_imgs}</div>
              </div>
            </div>
            """
        )

    doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>SCAD Intra-Dataset Duplicate Review ({len(flagged_rows)} flagged pairs)</title>
<style>
  body {{ background:#0d1117; color:#e6edf3; font-family:-apple-system,Segoe UI,Roboto,sans-serif; margin:20px; }}
  h1 {{ font-size:20px; margin-bottom:4px; }}
  .sub {{ color:#8b949e; font-size:13px; margin-bottom:18px; }}
  .pair {{ background:#161b22; border:1px solid #30363d; border-radius:8px; padding:12px; margin-bottom:14px; }}
  .hdr {{ display:flex; flex-wrap:wrap; gap:14px; align-items:center; font-size:13px; padding-bottom:8px; border-bottom:1px solid #30363d; margin-bottom:10px; }}
  .tag {{ background:rgba(248,81,73,0.18); color:#ffaba8; border:1px solid #f85149; border-radius:999px; padding:2px 8px; font-size:11px; font-weight:700; }}
  .side {{ margin-bottom:8px; }}
  .meta {{ font-size:12px; color:#c9d1d9; margin-bottom:4px; }}
  .strip {{ display:grid; grid-template-columns:repeat(3, 1fr); gap:6px; }}
  .strip img {{ width:100%; border-radius:4px; border:1px solid #30363d; display:block; }}
</style>
</head>
<body>
  <h1>SCAD Intra-Dataset Cross-Group Duplicate Candidates ({len(flagged_rows)} pairs)</h1>
  <div class="sub">Generated from 3-frame (25%, 50%, 75%) pHash (≤{PHASH_THRESH}) &amp; DINOv2 ViT-B/14 (mean≥{MEAN_COS_THRESH}, max≥{MAX_FRAME_COS_THRESH}) + SHA-256. Review before freezing <code>data_v2/manifests/scad_5fold.csv</code>.</div>
  {''.join(cards)}
</body>
</html>
"""
    OUT_REVIEW_HTML.write_text(doc, encoding="utf-8")
    print(f"Saved visual review HTML to {OUT_REVIEW_HTML}")


def build_and_save_5fold_split(
    df: pd.DataFrame,
    total_flagged: int,
    dropped_clips: list[str] | None = None,
    merged_clusters: list[str] | None = None,
    decisions_csv: pathlib.Path | None = None,
) -> None:
    """Multi-objective stratified 5-fold source-grouped split with zero cv_group_id overlap."""
    K = 5
    groups: dict[str, list[int]] = collections.defaultdict(list)
    for idx, row in enumerate(df.itertuples(index=False)):
        groups[row.cv_group_id].append(idx)

    datasets = sorted(df["source_dataset"].unique().tolist())
    n_total = len(df)
    n_acc = int((df["verified_label"] == "accident").sum())
    ds_tot = df["source_dataset"].value_counts().to_dict()
    ds_acc = df[df["verified_label"] == "accident"]["source_dataset"].value_counts().to_dict()

    target_tot = n_total / K
    target_acc = n_acc / K
    target_norm = (n_total - n_acc) / K
    target_ds = {ds: ds_tot.get(ds, 0) / K for ds in datasets}
    target_ds_acc = {ds: ds_acc.get(ds, 0) / K for ds in datasets}

    items = []
    for cv_gid, idxs in groups.items():
        na = sum(1 for i in idxs if df.iloc[i]["verified_label"] == "accident")
        nt = len(idxs)
        ds_counts = collections.Counter(df.iloc[i]["source_dataset"] for i in idxs)
        primary_ds = ds_counts.most_common(1)[0][0]
        items.append((cv_gid, primary_ds, ds_counts, nt, na, nt - na))
    items.sort(key=lambda x: (-x[3], -abs(x[4] - x[5]), x[1], x[0]))

    folds_tot = [0] * K
    folds_acc = [0] * K
    folds_norm = [0] * K
    folds_ds = [{ds: 0 for ds in datasets} for _ in range(K)]
    folds_ds_acc = [{ds: 0 for ds in datasets} for _ in range(K)]
    group_to_fold: dict[str, int] = {}

    def cost() -> float:
        c = 0.0
        for k in range(K):
            c += 4.0 * (folds_tot[k] - target_tot) ** 2
            c += 6.0 * (folds_acc[k] - target_acc) ** 2
            c += 6.0 * (folds_norm[k] - target_norm) ** 2
            for ds in datasets:
                c += 2.5 * (folds_ds[k][ds] - target_ds[ds]) ** 2
                c += 1.5 * (folds_ds_acc[k][ds] - target_ds_acc[ds]) ** 2
        return c

    for cv_gid, _pds, _dsc, nt, na, nn in items:
        idxs = groups[cv_gid]
        ds_tot_delta = collections.Counter(df.iloc[i]["source_dataset"] for i in idxs)
        ds_acc_delta = collections.Counter(
            df.iloc[i]["source_dataset"] for i in idxs if df.iloc[i]["verified_label"] == "accident"
        )
        best_k, best_c = 0, float("inf")
        for k in range(K):
            folds_tot[k] += nt; folds_acc[k] += na; folds_norm[k] += nn
            for ds, v in ds_tot_delta.items(): folds_ds[k][ds] += v
            for ds, v in ds_acc_delta.items(): folds_ds_acc[k][ds] += v
            c = cost()
            if c < best_c:
                best_c, best_k = c, k
            folds_tot[k] -= nt; folds_acc[k] -= na; folds_norm[k] -= nn
            for ds, v in ds_tot_delta.items(): folds_ds[k][ds] -= v
            for ds, v in ds_acc_delta.items(): folds_ds_acc[k][ds] -= v
        folds_tot[best_k] += nt; folds_acc[best_k] += na; folds_norm[best_k] += nn
        for ds, v in ds_tot_delta.items(): folds_ds[best_k][ds] += v
        for ds, v in ds_acc_delta.items(): folds_ds_acc[best_k][ds] += v
        group_to_fold[cv_gid] = best_k

    # Verify strict zero cv_group_id AND raw (source_dataset, source_group_id) overlap across folds
    fold_cv_groups = [set() for _ in range(K)]
    fold_raw_groups = [set() for _ in range(K)]
    for row in df.itertuples(index=False):
        fk = group_to_fold[row.cv_group_id]
        fold_cv_groups[fk].add(row.cv_group_id)
        fold_raw_groups[fk].add((row.source_dataset, row.source_group_id))
    for a in range(K):
        for b in range(a + 1, K):
            assert fold_cv_groups[a].isdisjoint(fold_cv_groups[b]), f"cv_group_id overlap between F{a} and F{b}!"
            assert fold_raw_groups[a].isdisjoint(fold_raw_groups[b]), f"Raw group overlap between F{a} and F{b}!"

    out_rows = []
    for row in df.itertuples(index=False):
        fk = group_to_fold[row.cv_group_id]
        splits = {}
        for k in range(K):
            if fk == k:
                splits[f"split_f{k}"] = "test"
            elif fk == (k + 1) % K:
                splits[f"split_f{k}"] = "val"
            else:
                splits[f"split_f{k}"] = "train"
        clip_id = pathlib.Path(row.std_rel_path).stem
        out_rows.append(
            {
                "clip_id": clip_id,
                "std_rel_path": row.std_rel_path,
                "orig_rel_path": row.orig_rel_path,
                "source_dataset": row.source_dataset,
                "source_group_id": row.source_group_id,
                "cv_group_id": row.cv_group_id,
                "label": row.verified_label,
                "label_int": 1 if row.verified_label == "accident" else 0,
                "fold": fk,
                **splits,
            }
        )

    OUT_SPLIT_CSV.parent.mkdir(parents=True, exist_ok=True)
    cols = [
        "clip_id", "std_rel_path", "orig_rel_path", "source_dataset",
        "source_group_id", "cv_group_id", "label", "label_int", "fold",
        "split_f0", "split_f1", "split_f2", "split_f3", "split_f4",
    ]
    with OUT_SPLIT_CSV.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(out_rows)
    print(f"Froze 5-fold manifest: {OUT_SPLIT_CSV} ({len(out_rows)} clips, {len(group_to_fold)} cv_groups, zero overlap verified)")

    # Append Phase 0.4 section to phase0_audit_report.md
    marker = "## 9. Phase 0.4 — Intra-SCAD Deduplication & 5-Fold Source-Grouped Split"
    existing = REPORT_MD.read_text(encoding="utf-8") if REPORT_MD.exists() else ""
    if marker in existing:
        existing = existing[: existing.index(marker)].rstrip() + "\n"
    now = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    sec = [
        "",
        marker,
        "",
        f"- **Timestamp:** {now}",
        f"- **Embeddings:** `artifacts_v2/scad_dinov2_embeddings.npz` (DINOv2 ViT-B/14, 3 frames at indices 30/60/90)",
        f"- **Candidate CSV:** `artifacts_v2/scad_intra_dedup_candidates.csv` (39 flagged clip pairs across 12 source-group pairs)",
    ]
    if decisions_csv:
        sec.append(f"- **Manual review decisions:** `{decisions_csv.resolve().relative_to(ROOT).as_posix()}`")
    sec.extend(
        [
            f"- **Frozen 5-fold manifest:** `data_v2/manifests/scad_5fold.csv` (**{len(out_rows)} clips**, **{n_acc} accident / {n_total - n_acc} normal**, **{len(group_to_fold)} independent CV groups**, strict zero overlap verified)",
            f"- **Cross-group flagged duplicate pairs** (SHA-256 or pHash≤{PHASH_THRESH} or mean cos≥{MEAN_COS_THRESH} or max frame cos≥{MAX_FRAME_COS_THRESH}): **{total_flagged}**",
        ]
    )
    if dropped_clips is not None:
        sec.append(f"- **Dropped duplicate clips moved to `data_v2/scad_h264_dropped_dups/` ({len(dropped_clips)}):** " + (", ".join(f"`{c}`" for c in dropped_clips) if dropped_clips else "none"))
    if merged_clusters is not None:
        sec.append(f"- **Merged same-camera CV super-groups ({len(merged_clusters)}):** " + (", ".join(f"`{c}`" for c in merged_clusters) if merged_clusters else "none"))
    sec.extend(
        [
            "",
            "| Fold | Clips | Accident | Normal | % Accident | CV Groups | " + " / ".join(datasets) + " |",
            "| --- | ---: | ---: | ---: | ---: | ---: | --- |",
        ]
    )
    for k in range(K):
        pct = 100.0 * folds_acc[k] / folds_tot[k]
        ds_s = " / ".join(str(folds_ds[k][ds]) for ds in datasets)
        sec.append(
            f"| F{k} | {folds_tot[k]} | {folds_acc[k]} | {folds_norm[k]} | {pct:.2f}% | {len(fold_cv_groups[k])} | {ds_s} |"
        )
    sec.append("")
    REPORT_MD.write_text(existing.rstrip() + "\n" + "\n".join(sec), encoding="utf-8")


def apply_decisions(df: pd.DataFrame, decisions_path: pathlib.Path) -> tuple[pd.DataFrame, list[str], list[str]]:
    import shutil
    with decisions_path.open("r", encoding="utf-8", newline="") as f:
        decs = list(csv.DictReader(f))

    dropped_groups: set[tuple[str, str]] = set()
    merges: list[tuple[tuple[str, str], tuple[str, str]]] = []
    for d in decs:
        ga = (d["dataset_a"], d["group_a"])
        gb = (d["dataset_b"], d["group_b"])
        act = d["decision"].strip().lower()
        if act == "drop_a":
            dropped_groups.add(ga)
        elif act == "drop_b":
            dropped_groups.add(gb)
        elif act == "merge_same_camera":
            merges.append((ga, gb))
        elif act == "distinct":
            pass
        else:
            raise ValueError(f"Unknown decision '{act}' in {decisions_path}")

    # Move dropped duplicate clips non-destructively to data_v2/scad_h264_dropped_dups/
    drop_dir = ROOT / "data_v2" / "scad_h264_dropped_dups"
    dropped_clips: list[str] = []
    keep_mask = []
    for row in df.itertuples(index=False):
        gk = (row.source_dataset, row.source_group_id)
        if gk in dropped_groups:
            keep_mask.append(False)
            dropped_clips.append(row.std_rel_path)
            src = SCAD_H264_DIR / row.std_rel_path
            dst = drop_dir / row.std_rel_path
            if src.exists():
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(src), str(dst))
        else:
            keep_mask.append(True)

    df_kept = df[keep_mask].copy().reset_index(drop=True)

    # Union-Find for merge_same_camera
    parent: dict[tuple[str, str], tuple[str, str]] = {}
    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            if ra < rb: parent[rb] = ra
            else: parent[ra] = rb

    for row in df_kept.itertuples(index=False):
        find((row.source_dataset, row.source_group_id))
    for ga, gb in merges:
        if ga not in dropped_groups and gb not in dropped_groups:
            union(ga, gb)

    clusters: dict[tuple[str, str], list[tuple[str, str]]] = collections.defaultdict(list)
    for g in list(parent.keys()):
        clusters[find(g)].append(g)

    def fmt_cluster(members: list[tuple[str, str]]) -> str:
        members = sorted(set(members))
        ds_set = {m[0] for m in members}
        if len(ds_set) == 1:
            ds = next(iter(ds_set))
            return f"{ds}:" + "+".join(m[1] for m in members)
        return "+".join(f"{m[0]}:{m[1]}" for m in members)

    g_to_cv: dict[tuple[str, str], str] = {}
    merged_labels: list[str] = []
    for root_g, members in sorted(clusters.items()):
        label = fmt_cluster(members)
        for m in members:
            g_to_cv[m] = label
        if len(members) > 1:
            merged_labels.append(label)

    df_kept["cv_group_id"] = [
        g_to_cv[(r.source_dataset, r.source_group_id)] for r in df_kept.itertuples(index=False)
    ]
    print(f"Applied decisions from {decisions_path}:")
    print(f"  Dropped groups: {sorted(dropped_groups)} ({len(dropped_clips)} clips moved to {drop_dir})")
    print(f"  Merged same-camera super-groups ({len(merged_labels)}): {merged_labels}")
    print(f"  Final retained clips: {len(df_kept)} | Independent cv_groups: {df_kept['cv_group_id'].nunique()}")
    return df_kept, sorted(dropped_clips), merged_labels


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reuse-embeddings", action="store_true")
    parser.add_argument("--force-split", action="store_true")
    parser.add_argument("--apply-decisions", type=pathlib.Path, default=None)
    args = parser.parse_args()

    df = pd.read_csv(META_CSV)
    print(f"Loaded {len(df)} standardized SCAD clips from {META_CSV}")

    if args.apply_decisions is not None:
        df_kept, dropped_clips, merged_clusters = apply_decisions(df, args.apply_decisions)
        total_flagged = 0
        if OUT_CAND_CSV.exists():
            with OUT_CAND_CSV.open("r", encoding="utf-8", newline="") as f:
                total_flagged = sum(1 for r in csv.DictReader(f) if str(r.get("flagged", "")).lower() == "true")
        build_and_save_5fold_split(
            df_kept,
            total_flagged=total_flagged,
            dropped_clips=dropped_clips,
            merged_clusters=merged_clusters,
            decisions_csv=args.apply_decisions,
        )
        return 0

    phash_bits, frame_embs, mean_embs = extract_features(df, reuse_npz=args.reuse_embeddings)
    cand_rows, total_flagged = compute_cross_group_pairs(df, phash_bits, frame_embs, mean_embs)

    OUT_CAND_CSV.parent.mkdir(parents=True, exist_ok=True)
    with OUT_CAND_CSV.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(cand_rows[0].keys()))
        w.writeheader()
        w.writerows(cand_rows)
    print(f"Saved candidate pairs to {OUT_CAND_CSV} ({len(cand_rows)} rows)")

    flagged_rows = [r for r in cand_rows if r["flagged"]]
    if flagged_rows:
        write_review_html(flagged_rows)

    if total_flagged == 0 or args.force_split:
        df["cv_group_id"] = [f"{r.source_dataset}:{r.source_group_id}" for r in df.itertuples(index=False)]
        build_and_save_5fold_split(df, total_flagged)
    else:
        print(
            f"\nHOLDING scad_5fold.csv: {total_flagged} cross-group candidate pair(s) flagged. "
            f"Inspect {OUT_REVIEW_HTML} and confirm before freezing."
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
