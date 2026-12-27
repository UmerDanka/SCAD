#!/usr/bin/env python3
"""Phase 0.5a: SCAD vs. ACCIDENT (2,027 videos) pHash + DINOv2 Deduplication Scan.

Reuses frozen SCAD DINOv2 ViT-B/14 embeddings & pHashes from
artifacts_v2/scad_dinov2_embeddings.npz filtered strictly to data_v2/manifests/scad_5fold.csv,
extracts 5 targeted frames per ACCIDENT video (4 around accident_time + 1 midpoint),
computes max_frame_cosine (5x3), mean_emb_cosine, and min_phash_hamming (5x3),
and exports candidates to artifacts_v2/scad_vs_accident_candidates.csv.
"""

from __future__ import annotations

import csv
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
ACCIDENT_DIR = ROOT / "datasets" / "real_videos"
ACCIDENT_LABELS_CSV = ACCIDENT_DIR / "labels.csv"
SCAD_SPLIT_CSV = ROOT / "data_v2" / "manifests" / "scad_5fold.csv"
SCAD_NPZ = ROOT / "artifacts_v2" / "scad_dinov2_embeddings.npz"
OUT_ACC_NPZ = ROOT / "artifacts_v2" / "accident_dinov2_embeddings.npz"
OUT_CAND_CSV = ROOT / "artifacts_v2" / "scad_vs_accident_candidates.csv"

PHASH_THRESH = 8
MAX_FRAME_COS_THRESH = 0.86
MEAN_COS_THRESH = 0.85


def decode_five_frames(video_path: pathlib.Path, t_acc: float, duration: float) -> list[Image.Image]:
    """Decode 5 targeted RGB frames: [t_acc-2.0, t_acc-0.5, t_acc+0.5, t_acc+2.0, 0.5*dur]."""
    max_t = max(0.0, duration - 0.1) if duration > 0 else 0.0
    targets = [
        min(max(0.0, t_acc - 2.0), max_t),
        min(max(0.0, t_acc - 0.5), max_t),
        min(max(0.0, t_acc + 0.5), max_t),
        min(max(0.0, t_acc + 2.0), max_t),
        min(max(0.0, 0.5 * duration), max_t),
    ]

    imgs: list[Image.Image] = []
    with av.open(str(video_path)) as container:
        vs = container.streams.video[0]
        vs.cctx.thread_type = "AUTO" if hasattr(vs, "cctx") else None
        tb = vs.time_base
        for t in targets:
            got: Image.Image | None = None
            try:
                if tb is not None and t > 0:
                    target_ts = int(t / float(tb))
                    container.seek(target_ts, stream=vs, backward=True, any_frame=False)
                for frame in container.decode(video=0):
                    ft = float(frame.time) if frame.time is not None else t
                    got = frame.to_image().convert("RGB")
                    if ft >= t - 0.05:
                        break
            except Exception:
                got = None
            if got is not None:
                imgs.append(got)

    if len(imgs) < 5:
        # Sequential fallback
        all_f: list[tuple[float, Image.Image]] = []
        with av.open(str(video_path)) as container:
            for idx, frame in enumerate(container.decode(video=0)):
                ft = float(frame.time) if frame.time is not None else (idx / 30.0)
                if idx % 3 == 0 or len(all_f) == 0:
                    all_f.append((ft, frame.to_image().convert("RGB")))
        if not all_f:
            raise RuntimeError(f"Decoded 0 frames from {video_path}")
        imgs = []
        for t in targets:
            best = min(all_f, key=lambda x: abs(x[0] - t))[1]
            imgs.append(best)

    return imgs[:5]


def main() -> int:
    scad_df = pd.read_csv(SCAD_SPLIT_CSV)
    frozen_paths = set(scad_df["std_rel_path"].tolist())
    scad_npz = np.load(SCAD_NPZ, allow_pickle=True)
    all_sp = scad_npz["std_rel_path"].tolist()
    keep_idx = [i for i, p in enumerate(all_sp) if p in frozen_paths]
    assert len(keep_idx) == len(frozen_paths), (
        f"SCAD NPZ mismatch: matched {len(keep_idx)} vs frozen {len(frozen_paths)}"
    )

    s_paths = [all_sp[i] for i in keep_idx]
    s_ds = [scad_npz["source_dataset"].tolist()[i] for i in keep_idx]
    s_grp = [scad_npz["source_group_id"].tolist()[i] for i in keep_idx]
    s_lbl = [scad_npz["verified_label"].tolist()[i] for i in keep_idx]
    s_phash = scad_npz["phash_bits"][keep_idx]       # (Ns, 3, 64)
    s_fembs = scad_npz["frame_embs"][keep_idx]       # (Ns, 3, D)
    s_membs = scad_npz["mean_embs"][keep_idx]        # (Ns, D)
    ns = len(s_paths)
    print(f"Loaded {ns} frozen SCAD embeddings from {SCAD_NPZ}")

    acc_df = pd.read_csv(ACCIDENT_LABELS_CSV)
    na = len(acc_df)
    print(f"Loaded {na} ACCIDENT videos from {ACCIDENT_LABELS_CSV}")

    # Load or extract ACCIDENT embeddings
    if OUT_ACC_NPZ.exists():
        anpz = np.load(OUT_ACC_NPZ, allow_pickle=True)
        if anpz["acc_rel_path"].tolist() == acc_df["path"].tolist():
            print(f"Reusing cached ACCIDENT embeddings from {OUT_ACC_NPZ}")
            a_phash = anpz["phash_bits"]
            a_fembs = anpz["frame_embs"]
            a_membs = anpz["mean_embs"]
        else:
            anpz = None
    else:
        anpz = None

    if anpz is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Loading DINOv2 ViT-B/14 on {device}...")
        model = timm.create_model(
            "vit_base_patch14_dinov2.lvd142m",
            pretrained=True,
            num_classes=0,
            dynamic_img_size=True,
        )
        model.eval().to(device)
        cfg = timm.data.resolve_model_data_config(model)
        tf = transforms.Compose(
            [
                transforms.Resize((224, 224), interpolation=transforms.InterpolationMode.BICUBIC),
                transforms.ToTensor(),
                transforms.Normalize(mean=cfg["mean"], std=cfg["std"]),
            ]
        )

        a_phash = np.zeros((na, 5, 64), dtype=np.uint8)
        a_fembs_list: list[np.ndarray] = []
        a_membs_list: list[np.ndarray] = []
        failed_videos: list[tuple[str, str]] = []
        use_amp = device.type == "cuda"

        print(f"Extracting 5-frame pHash + DINOv2 embeddings for {na} ACCIDENT videos...")
        with torch.inference_mode():
            for i, row in enumerate(acc_df.itertuples(index=False)):
                vp = ACCIDENT_DIR / row.path
                try:
                    imgs = decode_five_frames(vp, float(row.accident_time), float(row.duration))
                    for k, im in enumerate(imgs):
                        ph = imagehash.phash(im, hash_size=8)
                        a_phash[i, k] = ph.hash.astype(np.uint8).reshape(64)
                    batch = torch.stack([tf(im) for im in imgs], dim=0).to(device, non_blocking=True)
                    with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                        feats = model(batch)
                    feats = torch.nn.functional.normalize(feats.float(), dim=-1)
                    mean_f = torch.nn.functional.normalize(feats.mean(dim=0, keepdim=True), dim=-1).squeeze(0)
                    a_fembs_list.append(feats.cpu().numpy())
                    a_membs_list.append(mean_f.cpu().numpy())
                except Exception as exc:
                    failed_videos.append((row.path, str(exc)))
                    a_fembs_list.append(np.zeros((5, 768), dtype=np.float32))
                    a_membs_list.append(np.zeros((768,), dtype=np.float32))

                if (i + 1) % 200 == 0 or (i + 1) == na:
                    print(f"  Extracted {i + 1}/{na} (failures={len(failed_videos)})")

        a_fembs = np.stack(a_fembs_list, axis=0).astype(np.float32)
        a_membs = np.stack(a_membs_list, axis=0).astype(np.float32)
        if failed_videos:
            print(f"WARNING: {len(failed_videos)} ACCIDENT decode failures:", failed_videos[:10])
        np.savez_compressed(
            OUT_ACC_NPZ,
            acc_rel_path=np.array(acc_df["path"].tolist(), dtype=object),
            phash_bits=a_phash,
            frame_embs=a_fembs,
            mean_embs=a_membs,
        )
        print(f"Saved ACCIDENT embeddings to {OUT_ACC_NPZ}")

    # Vectorized cross-dataset matching: (na, ns)
    print(f"Comparing {na} ACCIDENT videos × {ns} frozen SCAD clips ({na * ns:,} pairs)...")
    mean_cos = a_membs @ s_membs.T  # (na, ns)

    a_flat = a_fembs.reshape(na * 5, -1)
    s_flat = s_fembs.reshape(ns * 3, -1)
    all_f_cos = a_flat @ s_flat.T  # (5*na, 3*ns)
    max_f_cos = all_f_cos.reshape(na, 5, ns, 3).max(axis=(1, 3))

    a_pb = (a_phash.astype(np.float32) * 2.0 - 1.0).reshape(na * 5, 64)
    s_pb = (s_phash.astype(np.float32) * 2.0 - 1.0).reshape(ns * 3, 64)
    ph_dist = np.rint((64.0 - (a_pb @ s_pb.T)) * 0.5).astype(np.int16)
    min_ph = ph_dist.reshape(na, 5, ns, 3).min(axis=(1, 3))

    # Best SCAD match per ACCIDENT video by max_frame_cos (also check min_phash hits!)
    best_by_cos = np.argmax(max_f_cos, axis=1)
    best_by_ph = np.argmin(min_ph, axis=1)

    rows: list[dict[str, Any]] = []
    for i in range(na):
        j_cos = int(best_by_cos[i])
        j_ph = int(best_by_ph[i])
        mc = float(max_f_cos[i, j_cos])
        mec = float(mean_cos[i, j_cos])
        mp = int(min_ph[i, j_cos])
        # If a different SCAD clip has a tiny pHash <= PHASH_THRESH, pick whichever is more suspicious
        if int(min_ph[i, j_ph]) <= PHASH_THRESH and mp > PHASH_THRESH:
            j = j_ph
            mc = float(max_f_cos[i, j])
            mec = float(mean_cos[i, j])
            mp = int(min_ph[i, j])
        else:
            j = j_cos

        reasons = []
        if mp <= PHASH_THRESH:
            reasons.append(f"phash<={PHASH_THRESH}")
        if mc >= MAX_FRAME_COS_THRESH:
            reasons.append(f"max_fcos>={MAX_FRAME_COS_THRESH}")
        if mec >= MEAN_COS_THRESH:
            reasons.append(f"mean_cos>={MEAN_COS_THRESH}")
        flagged = len(reasons) > 0

        ar = acc_df.iloc[i]
        acc_prefix = pathlib.Path(ar["path"]).stem.rsplit("_", 1)[0]
        rows.append(
            {
                "flagged": flagged,
                "reasons": ";".join(reasons) if reasons else "top80_unflagged",
                "acc_rel_path": ar["path"],
                "acc_source_prefix": acc_prefix,
                "acc_type": ar["type"],
                "acc_time": f"{float(ar['accident_time']):.3f}",
                "acc_duration": f"{float(ar['duration']):.3f}",
                "acc_split_iid": ar["split_in_distribution"],
                "acc_split_geo": ar["split_geo_aware"],
                "best_scad_clip": s_paths[j],
                "scad_dataset": s_ds[j],
                "scad_group": s_grp[j],
                "scad_label": s_lbl[j],
                "max_frame_cosine": mc,
                "mean_emb_cosine": mec,
                "min_phash_hamming": mp,
            }
        )

    rows.sort(key=lambda r: (-int(r["flagged"]), -r["max_frame_cosine"], -r["mean_emb_cosine"], r["min_phash_hamming"]))
    flagged_count = sum(1 for r in rows if r["flagged"])
    n_ph = sum(1 for r in rows if r["min_phash_hamming"] <= PHASH_THRESH)
    n_fc = sum(1 for r in rows if r["max_frame_cosine"] >= MAX_FRAME_COS_THRESH)
    n_mc = sum(1 for r in rows if r["mean_emb_cosine"] >= MEAN_COS_THRESH)

    print(f"Summary across {na} ACCIDENT videos:")
    print(f"  min pHash <= {PHASH_THRESH}:             {n_ph}")
    print(f"  max frame cosine >= {MAX_FRAME_COS_THRESH}: {n_fc}")
    print(f"  mean emb cosine >= {MEAN_COS_THRESH}:  {n_mc}")
    print(f"  TOTAL flagged ACCIDENT videos:  {flagged_count}")
    for thr in [0.95, 0.92, 0.90, 0.88, 0.86, 0.84, 0.82]:
        c = sum(1 for r in rows if r["max_frame_cosine"] >= thr)
        print(f"    max_frame_cosine >= {thr:.2f}: {c}")

    out_rows = rows[: max(flagged_count, 80)]
    cols = [
        "rank", "flagged", "reasons", "acc_rel_path", "acc_source_prefix", "acc_type",
        "acc_time", "acc_duration", "acc_split_iid", "acc_split_geo",
        "best_scad_clip", "scad_dataset", "scad_group", "scad_label",
        "max_frame_cosine", "mean_emb_cosine", "min_phash_hamming",
    ]
    with OUT_CAND_CSV.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for idx, r in enumerate(out_rows, start=1):
            w.writerow(
                {
                    **r,
                    "rank": idx,
                    "max_frame_cosine": f"{r['max_frame_cosine']:.4f}",
                    "mean_emb_cosine": f"{r['mean_emb_cosine']:.4f}",
                }
            )
    print(f"Saved {len(out_rows)} candidate rows to {OUT_CAND_CSV}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
