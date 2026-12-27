#!/usr/bin/env python3
"""Phase 0.5b: Automated DAD & CCD Deduplication + Clean Split Manifests.

Runs 3-frame (25%, 50%, 75%) exact SHA-256, pHash, and DINOv2 ViT-B/14 audits:
  1. Within-DAD (official training vs official testing + within-train)
  2. Within-CCD (all 4,500 clips; groups duplicate clusters before splitting)
  3. Cross-dataset DAD vs CCD (1,750 x 4,500)

Exports:
  - artifacts_v2/dad_dinov2_embeddings.npz
  - artifacts_v2/ccd_dinov2_embeddings.npz
  - artifacts_v2/dashcam_dedup_candidates.csv
  - artifacts_v2/dashcam_dedup_report.md
  - data_v2/manifests/dad_splits.csv (official test preserved; 15% stratified val from train)
  - data_v2/manifests/ccd_splits.csv (stratified 80/20 train-pool/test with dup-clusters kept intact,
                                      then 15% val from train-pool -> ~3060/540/900)
"""

from __future__ import annotations

import collections
import csv
import datetime as dt
import hashlib
import pathlib
import random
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
DAD_DIR = ROOT / "datasets" / "DAD" / "videos"
CCD_DIR = ROOT / "datasets" / "CCD"

DAD_NPZ = ROOT / "artifacts_v2" / "dad_dinov2_embeddings.npz"
CCD_NPZ = ROOT / "artifacts_v2" / "ccd_dinov2_embeddings.npz"
OUT_CAND_CSV = ROOT / "artifacts_v2" / "dashcam_dedup_candidates.csv"
OUT_REPORT_MD = ROOT / "artifacts_v2" / "dashcam_dedup_report.md"
OUT_DAD_CSV = ROOT / "data_v2" / "manifests" / "dad_splits.csv"
OUT_CCD_CSV = ROOT / "data_v2" / "manifests" / "ccd_splits.csv"

PHASH_THRESH = 6
MEAN_COS_THRESH = 0.92
MAX_FRAME_COS_THRESH = 0.95


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def decode_three_uniform(path: pathlib.Path) -> list[Image.Image]:
    imgs: list[Image.Image] = []
    with av.open(str(path)) as c:
        vs = c.streams.video[0]
        if hasattr(vs, "cctx"):
            vs.cctx.thread_type = "AUTO"
        n_est = vs.frames or 0
        if n_est >= 5:
            targets = {round(0.25 * (n_est - 1)), round(0.50 * (n_est - 1)), round(0.75 * (n_est - 1))}
            got = {}
            max_t = max(targets)
            for idx, frame in enumerate(c.decode(video=0)):
                if idx in targets:
                    got[idx] = frame.to_image().convert("RGB")
                if idx >= max_t and len(got) == len(targets):
                    return [got[k] for k in sorted(targets)]
        # Fallback: decode all and pick 25/50/75%
    with av.open(str(path)) as c:
        all_f = [frame.to_image().convert("RGB") for frame in c.decode(video=0)]
    if not all_f:
        raise RuntimeError(f"0 frames in {path}")
    m = len(all_f)
    return [all_f[round(0.25 * (m - 1))], all_f[round(0.50 * (m - 1))], all_f[round(0.75 * (m - 1))]]


def extract_dataset(name: str, entries: list[dict[str, str]], cache_npz: pathlib.Path, model: Any, tf: Any, device: torch.device) -> dict[str, Any]:
    rels = [e["rel_path"] for e in entries]
    if cache_npz.exists():
        z = np.load(cache_npz, allow_pickle=True)
        if z["rel_path"].tolist() == rels:
            print(f"Reusing {cache_npz}")
            return {k: z[k] for k in z.files}

    n = len(entries)
    phash_bits = np.zeros((n, 3, 64), dtype=np.uint8)
    fembs = np.zeros((n, 3, 768), dtype=np.float32)
    membs = np.zeros((n, 768), dtype=np.float32)
    shas: list[str] = []
    fails = 0
    use_amp = device.type == "cuda"

    print(f"[{name}] Extracting 3-frame SHA-256 + pHash + DINOv2 for {n} clips...")
    with torch.inference_mode():
        for i, e in enumerate(entries):
            p = pathlib.Path(e["abs_path"])
            shas.append(sha256_file(p))
            try:
                imgs = decode_three_uniform(p)
                for k, im in enumerate(imgs):
                    phash_bits[i, k] = imagehash.phash(im, hash_size=8).hash.astype(np.uint8).reshape(64)
                batch = torch.stack([tf(im) for im in imgs], dim=0).to(device, non_blocking=True)
                with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                    feats = model(batch)
                feats = torch.nn.functional.normalize(feats.float(), dim=-1)
                mf = torch.nn.functional.normalize(feats.mean(dim=0, keepdim=True), dim=-1).squeeze(0)
                fembs[i] = feats.cpu().numpy()
                membs[i] = mf.cpu().numpy()
            except Exception as exc:
                fails += 1
                if fails <= 5:
                    print(f"  WARN decode fail {p.name}: {exc}")
            if (i + 1) % 500 == 0 or (i + 1) == n:
                print(f"  [{name}] {i + 1}/{n} (fails={fails})")

    out = {
        "rel_path": np.array(rels, dtype=object),
        "label": np.array([e["label"] for e in entries], dtype=object),
        "orig_split": np.array([e["orig_split"] for e in entries], dtype=object),
        "sha256": np.array(shas, dtype=object),
        "phash_bits": phash_bits,
        "frame_embs": fembs,
        "mean_embs": membs,
    }
    np.savez_compressed(cache_npz, **out)
    print(f"[{name}] Saved {cache_npz} (fails={fails})")
    return out


def find_pairs(
    tag: str,
    z1: dict[str, Any],
    z2: dict[str, Any],
    same_set: bool,
    batch_size: int = 500,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Chunked exact pairwise comparison (safe VRAM/RAM even for 4,500 x 4,500)."""
    n1, n2 = len(z1["rel_path"]), len(z2["rel_path"])
    m1, m2 = z1["mean_embs"], z2["mean_embs"]
    f1, f2 = z1["frame_embs"].reshape(n1 * 3, 768), z2["frame_embs"].reshape(n2 * 3, 768)
    p1 = (z1["phash_bits"].astype(np.float32) * 2.0 - 1.0).reshape(n1 * 3, 64)
    p2 = (z2["phash_bits"].astype(np.float32) * 2.0 - 1.0).reshape(n2 * 3, 64)
    s1, s2 = z1["sha256"].tolist(), z2["sha256"].tolist()
    r1, r2 = z1["rel_path"].tolist(), z2["rel_path"].tolist()
    l1, l2 = z1["label"].tolist(), z2["label"].tolist()
    o1, o2 = z1["orig_split"].tolist(), z2["orig_split"].tolist()

    # Build SHA256 exact lookup
    sha_hits = 0
    ph_hits = 0
    mcos_hits = 0
    fcos_hits = 0
    rows: list[dict[str, Any]] = []

    for i0 in range(0, n1, batch_size):
        i1 = min(n1, i0 + batch_size)
        nb = i1 - i0
        mc = m1[i0:i1] @ m2.T  # (nb, n2)
        fc = (f1[i0 * 3 : i1 * 3] @ f2.T).reshape(nb, 3, n2, 3).max(axis=(1, 3))
        ph = np.rint((64.0 - (p1[i0 * 3 : i1 * 3] @ p2.T)) * 0.5).astype(np.int16).reshape(nb, 3, n2, 3).min(axis=(1, 3))

        # Mask self & lower triangle when same_set
        if same_set:
            ii = np.arange(i0, i1)[:, None]
            jj = np.arange(n2)[None, :]
            valid = jj > ii
        else:
            valid = np.ones((nb, n2), dtype=bool)

        cand_mask = valid & ((ph <= PHASH_THRESH) | (mc >= MEAN_COS_THRESH) | (fc >= MAX_FRAME_COS_THRESH))
        bi, bj = np.where(cand_mask)

        # Also catch exact sha256 matches even if decode failed
        for li in range(nb):
            gi = i0 + li
            for gj in range((gi + 1) if same_set else 0, n2):
                if s1[gi] == s2[gj]:
                    if not cand_mask[li, gj]:
                        cand_mask[li, gj] = True
                        bi = np.append(bi, li)
                        bj = np.append(bj, gj)

        for li, gj in zip(bi.tolist(), bj.tolist()):
            gi = i0 + li
            is_sha = s1[gi] == s2[gj]
            is_ph = int(ph[li, gj]) <= PHASH_THRESH
            is_mc = float(mc[li, gj]) >= MEAN_COS_THRESH
            is_fc = float(fc[li, gj]) >= MAX_FRAME_COS_THRESH
            if is_sha: sha_hits += 1
            if is_ph: ph_hits += 1
            if is_mc: mcos_hits += 1
            if is_fc: fcos_hits += 1
            reasons = []
            if is_sha: reasons.append("sha256")
            if is_ph: reasons.append(f"phash<={PHASH_THRESH}")
            if is_mc: reasons.append(f"mean_cos>={MEAN_COS_THRESH}")
            if is_fc: reasons.append(f"max_fcos>={MAX_FRAME_COS_THRESH}")
            rows.append(
                {
                    "comparison": tag,
                    "reasons": ";".join(reasons),
                    "sha256_match": is_sha,
                    "min_phash_hamming": int(ph[li, gj]),
                    "mean_emb_cosine": round(float(mc[li, gj]), 4),
                    "max_frame_cosine": round(float(fc[li, gj]), 4),
                    "clip_a": r1[gi],
                    "split_a": o1[gi],
                    "label_a": l1[gi],
                    "clip_b": r2[gj],
                    "split_b": o2[gj],
                    "label_b": l2[gj],
                }
            )

    rows.sort(key=lambda r: (-int(r["sha256_match"]), -r["mean_emb_cosine"], -r["max_frame_cosine"], r["min_phash_hamming"]))
    stats = {
        "total_flagged": len(rows),
        "sha256": sha_hits,
        "phash": ph_hits,
        "mean_cos": mcos_hits,
        "max_fcos": fcos_hits,
    }
    print(f"  [{tag}] {stats}")
    return rows, stats


def group_union_find(items: list[str], pairs: list[dict[str, Any]]) -> dict[str, str]:
    parent = {x: x for x in items}
    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for p in pairs:
        a, b = p["clip_a"], p["clip_b"]
        if a in parent and b in parent:
            ra, rb = find(a), find(b)
            if ra != rb:
                if ra < rb: parent[rb] = ra
                else: parent[ra] = rb
    return {x: find(x) for x in items}


def stratified_group_split(
    items: list[str],
    labels: dict[str, str],
    group_map: dict[str, str],
    frac_val: float,
    seed: int = 42,
) -> set[str]:
    """Return subset of items assigned to validation/test keeping duplicate clusters intact."""
    groups_pos: dict[str, list[str]] = collections.defaultdict(list)
    groups_neg: dict[str, list[str]] = collections.defaultdict(list)
    by_g: dict[str, list[str]] = collections.defaultdict(list)
    for x in items:
        by_g[group_map[x]].append(x)
    for g, members in by_g.items():
        n_pos = sum(1 for x in members if labels[x] == "accident")
        if n_pos >= len(members) / 2:
            groups_pos[g] = members
        else:
            groups_neg[g] = members

    rng = random.Random(seed)
    chosen: set[str] = set()
    for bucket in (groups_pos, groups_neg):
        keys = sorted(bucket.keys())
        rng.shuffle(keys)
        tot = sum(len(bucket[k]) for k in keys)
        target = round(tot * frac_val)
        cur = 0
        for k in keys:
            if cur >= target:
                break
            chosen.update(bucket[k])
            cur += len(bucket[k])
    return chosen


def main() -> int:
    # 1. Enumerate DAD (1,750)
    dad_entries: list[dict[str, str]] = []
    for sp in ("training", "testing"):
        for cls_dir, lbl in (("positive", "accident"), ("negative", "normal")):
            for p in sorted((DAD_DIR / sp / cls_dir).glob("*.mp4")):
                dad_entries.append({
                    "abs_path": str(p),
                    "rel_path": f"{sp}/{cls_dir}/{p.name}",
                    "orig_split": "train" if sp == "training" else "test",
                    "label": lbl,
                })
    # 2. Enumerate CCD (4,500)
    ccd_entries: list[dict[str, str]] = []
    for cls_dir, lbl in (("Crash-1500", "accident"), ("Normal", "normal")):
        for p in sorted((CCD_DIR / cls_dir).glob("*.mp4")):
            ccd_entries.append({
                "abs_path": str(p),
                "rel_path": f"{cls_dir}/{p.name}",
                "orig_split": "pool",
                "label": lbl,
            })

    print(f"Found DAD={len(dad_entries)} clips, CCD={len(ccd_entries)} clips")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = None
    tf = None
    if not (DAD_NPZ.exists() and CCD_NPZ.exists()):
        print(f"Loading DINOv2 ViT-B/14 on {device}...")
        model = timm.create_model("vit_base_patch14_dinov2.lvd142m", pretrained=True, num_classes=0, dynamic_img_size=True).eval().to(device)
        cfg = timm.data.resolve_model_data_config(model)
        tf = transforms.Compose([
            transforms.Resize((224, 224), interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.ToTensor(),
            transforms.Normalize(mean=cfg["mean"], std=cfg["std"]),
        ])

    z_dad = extract_dataset("DAD", dad_entries, DAD_NPZ, model, tf, device)
    z_ccd = extract_dataset("CCD", ccd_entries, CCD_NPZ, model, tf, device)

    print("Running deduplication comparisons...")
    dad_pairs, dad_stats = find_pairs("within_DAD", z_dad, z_dad, same_set=True)
    ccd_pairs, ccd_stats = find_pairs("within_CCD", z_ccd, z_ccd, same_set=True)
    cross_pairs, cross_stats = find_pairs("DAD_vs_CCD", z_dad, z_ccd, same_set=False)

    dad_train_test_leak = [p for p in dad_pairs if p["split_a"] != p["split_b"]]
    dad_within_train = [p for p in dad_pairs if p["split_a"] == "train" and p["split_b"] == "train"]
    dad_within_test = [p for p in dad_pairs if p["split_a"] == "test" and p["split_b"] == "test"]

    all_cands = dad_pairs + ccd_pairs + cross_pairs
    cand_cols = ["comparison", "reasons", "sha256_match", "min_phash_hamming", "mean_emb_cosine", "max_frame_cosine", "clip_a", "split_a", "label_a", "clip_b", "split_b", "label_b"]
    with OUT_CAND_CSV.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cand_cols)
        w.writeheader()
        w.writerows(all_cands[:1000])
    print(f"Saved {min(len(all_cands), 1000)} candidate rows (of {len(all_cands)} total) to {OUT_CAND_CSV}")

    # Build frozen DAD split (official test preserved; 15% val from training keeping dup clusters together)
    dad_lbl_map = {e["rel_path"]: e["label"] for e in dad_entries}
    dad_train_items = [e["rel_path"] for e in dad_entries if e["orig_split"] == "train"]
    dad_tr_gmap = group_union_find(dad_train_items, dad_within_train)
    dad_val_set = stratified_group_split(dad_train_items, dad_lbl_map, dad_tr_gmap, frac_val=0.15, seed=42)

    dad_rows = []
    for e in dad_entries:
        rel = e["rel_path"]
        if e["orig_split"] == "test":
            sp = "test"; gid = rel
        else:
            sp = "val" if rel in dad_val_set else "train"; gid = dad_tr_gmap[rel]
        dad_rows.append({
            "clip_id": pathlib.Path(rel).stem + "_" + sp[:2],
            "rel_path": rel,
            "orig_split": e["orig_split"],
            "split": sp,
            "label": e["label"],
            "label_int": 1 if e["label"] == "accident" else 0,
            "dup_group_id": gid,
        })
    OUT_DAD_CSV.parent.mkdir(parents=True, exist_ok=True)
    with OUT_DAD_CSV.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(dad_rows[0].keys()))
        w.writeheader(); w.writerows(dad_rows)

    # Build frozen CCD split (stratified 80/20 train_pool/test keeping dup clusters intact, then 15% val from train_pool)
    ccd_lbl_map = {e["rel_path"]: e["label"] for e in ccd_entries}
    ccd_all_items = [e["rel_path"] for e in ccd_entries]
    ccd_gmap = group_union_find(ccd_all_items, ccd_pairs)
    ccd_test_set = stratified_group_split(ccd_all_items, ccd_lbl_map, ccd_gmap, frac_val=0.20, seed=42)
    ccd_train_pool = [x for x in ccd_all_items if x not in ccd_test_set]
    ccd_val_set = stratified_group_split(ccd_train_pool, ccd_lbl_map, ccd_gmap, frac_val=0.15, seed=42)

    ccd_rows = []
    for e in ccd_entries:
        rel = e["rel_path"]
        sp = "test" if rel in ccd_test_set else ("val" if rel in ccd_val_set else "train")
        ccd_rows.append({
            "clip_id": f"{e['label']}_{pathlib.Path(rel).stem}",
            "rel_path": rel,
            "split": sp,
            "label": e["label"],
            "label_int": 1 if e["label"] == "accident" else 0,
            "dup_group_id": ccd_gmap[rel],
        })
    with OUT_CCD_CSV.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(ccd_rows[0].keys()))
        w.writeheader(); w.writerows(ccd_rows)

    def summarize_split(rows):
        out = {}
        for sp in ("train", "val", "test"):
            sub = [r for r in rows if r["split"] == sp]
            na = sum(1 for r in sub if r["label"] == "accident")
            out[sp] = (len(sub), na, len(sub) - na)
        return out

    dsum = summarize_split(dad_rows)
    csum = summarize_split(ccd_rows)
    now = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

    lines = [
        "# Phase 0.5b — Dashcam Deduplication & Split Report (DAD & CCD)",
        "",
        f"- **Timestamp:** {now}",
        f"- **Thresholds:** exact `SHA-256` OR `pHash <= {PHASH_THRESH}` OR `mean_emb_cosine >= {MEAN_COS_THRESH}` OR `max_frame_cosine >= {MAX_FRAME_COS_THRESH}` (DINOv2 ViT-B/14, 3 frames at 25%/50%/75%)",
        f"- **Candidate CSV:** `artifacts_v2/dashcam_dedup_candidates.csv`",
        "",
        "## 1. Deduplication Audit Summary",
        "",
        "| Comparison | Total Flagged Pairs | Exact SHA-256 | pHash ≤ 6 | Mean DINOv2 ≥ 0.92 | Max Frame ≥ 0.95 |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
        f"| Within-DAD (all) | {dad_stats['total_flagged']} | {dad_stats['sha256']} | {dad_stats['phash']} | {dad_stats['mean_cos']} | {dad_stats['max_fcos']} |",
        f"| — DAD train ↔ test leakage | **{len(dad_train_test_leak)}** | {sum(1 for p in dad_train_test_leak if p['sha256_match'])} | {sum(1 for p in dad_train_test_leak if p['min_phash_hamming']<=PHASH_THRESH)} | {sum(1 for p in dad_train_test_leak if p['mean_emb_cosine']>=MEAN_COS_THRESH)} | {sum(1 for p in dad_train_test_leak if p['max_frame_cosine']>=MAX_FRAME_COS_THRESH)} |",
        f"| — DAD within-train / within-test | {len(dad_within_train)} / {len(dad_within_test)} | — | — | — | — |",
        f"| Within-CCD (all 4,500) | {ccd_stats['total_flagged']} | {ccd_stats['sha256']} | {ccd_stats['phash']} | {ccd_stats['mean_cos']} | {ccd_stats['max_fcos']} |",
        f"| Cross-dataset DAD ↔ CCD | **{cross_stats['total_flagged']}** | {cross_stats['sha256']} | {cross_stats['phash']} | {cross_stats['mean_cos']} | {cross_stats['max_fcos']} |",
        "",
        "## 2. Frozen Clean Split Manifests",
        "",
        "### DAD (`data_v2/manifests/dad_splits.csv` — official test preserved 100%)",
        "| Split | Total | Accident | Normal |",
        "| --- | ---: | ---: | ---: |",
        f"| Train | {dsum['train'][0]} | {dsum['train'][1]} | {dsum['train'][2]} |",
        f"| Val | {dsum['val'][0]} | {dsum['val'][1]} | {dsum['val'][2]} |",
        f"| Test (official) | {dsum['test'][0]} | {dsum['test'][1]} | {dsum['test'][2]} |",
        "",
        "### CCD (`data_v2/manifests/ccd_splits.csv` — duplicate clusters kept intact across splits)",
        "| Split | Total | Accident | Normal |",
        "| --- | ---: | ---: | ---: |",
        f"| Train | {csum['train'][0]} | {csum['train'][1]} | {csum['train'][2]} |",
        f"| Val | {csum['val'][0]} | {csum['val'][1]} | {csum['val'][2]} |",
        f"| Test | {csum['test'][0]} | {csum['test'][1]} | {csum['test'][2]} |",
        "",
    ]
    if dad_train_test_leak:
        lines.append("## 3. Top Flagged DAD train ↔ test Pairs")
        lines.append("")
        lines.append("| Clip A | Clip B | SHA-256 | pHash | Mean Cos | Max Frame Cos |")
        lines.append("| --- | --- | --- | ---: | ---: | ---: |")
        for p in dad_train_test_leak[:25]:
            lines.append(f"| `{p['clip_a']}` | `{p['clip_b']}` | {p['sha256_match']} | {p['min_phash_hamming']} | {p['mean_emb_cosine']} | {p['max_frame_cosine']} |")
        lines.append("")
    if cross_pairs:
        lines.append("## 4. Top Flagged DAD ↔ CCD Pairs")
        lines.append("")
        lines.append("| DAD Clip | CCD Clip | SHA-256 | pHash | Mean Cos | Max Frame Cos |")
        lines.append("| --- | --- | --- | ---: | ---: | ---: |")
        for p in cross_pairs[:25]:
            lines.append(f"| `{p['clip_a']}` | `{p['clip_b']}` | {p['sha256_match']} | {p['min_phash_hamming']} | {p['mean_emb_cosine']} | {p['max_frame_cosine']} |")
        lines.append("")
    OUT_REPORT_MD.write_text("\n".join(lines), encoding="utf-8")
    print(f"Saved {OUT_REPORT_MD}, {OUT_DAD_CSV}, and {OUT_CCD_CSV}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
