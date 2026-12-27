"""Shared Phase 2 / Phase 3 training & evaluation engine (Modal & Colab parity)."""

from __future__ import annotations

import csv
import json
import math
import pathlib
import random
import time
import warnings
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import yaml
from sklearn.metrics import accuracy_score, f1_score, matthews_corrcoef, roc_auc_score
from torch.utils.data import DataLoader

from saver.dataset import build_scad_dataset, preload_clips_to_ram
from saver.models import build_model
from saver.video_io import DecodeStats, preprocess_batch_gpu


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def compute_metrics(y_true: np.ndarray, probs: np.ndarray) -> dict[str, float]:
    preds = (probs >= 0.5).astype(int)
    acc = float(accuracy_score(y_true, preds))
    macro_f1 = float(f1_score(y_true, preds, average="macro", zero_division=0))
    acc_f1 = float(f1_score(y_true, preds, pos_label=1, zero_division=0))
    mcc = float(matthews_corrcoef(y_true, preds)) if len(np.unique(y_true)) > 1 else 0.0
    tp = int(((preds == 1) & (y_true == 1)).sum())
    tn = int(((preds == 0) & (y_true == 0)).sum())
    fp = int(((preds == 1) & (y_true == 0)).sum())
    fn = int(((preds == 0) & (y_true == 1)).sum())
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    try:
        auc = float(roc_auc_score(y_true, probs))
    except Exception:
        auc = 0.0
    return {
        "accuracy": round(acc, 6),
        "macro_f1": round(macro_f1, 6),
        "accident_f1": round(acc_f1, 6),
        "accident_recall": round(recall, 6),
        "accident_precision": round(prec, 6),
        "specificity": round(spec, 6),
        "mcc": round(mcc, 6),
        "roc_auc": round(auc, 6),
        "tp": tp, "tn": tn, "fp": fp, "fn": fn,
    }


def lr_at_epoch(epoch: int, total_epochs: int, warmup_epochs: int, base_lr: float, eta_min: float) -> float:
    if epoch < warmup_epochs:
        return base_lr * float(epoch + 1) / float(max(1, warmup_epochs))
    progress = float(epoch - warmup_epochs) / float(max(1, total_epochs - warmup_epochs))
    return eta_min + 0.5 * (base_lr - eta_min) * (1.0 + math.cos(math.pi * progress))


@torch.inference_mode()
def evaluate_loader(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    use_bf16: bool,
    mean: list[float] | None = None,
    std: list[float] | None = None,
) -> tuple[float, dict[str, float], list[dict[str, Any]]]:
    model.eval()
    total_loss = 0.0
    n_total = 0
    rows: list[dict[str, Any]] = []
    for batch in loader:
        if "pixel_values_u8" in batch:
            x_u8 = batch["pixel_values_u8"].to(device, non_blocking=True)
            x = preprocess_batch_gpu(x_u8, mean, std, train=False, aug_cfg=None)
        else:
            x = batch["pixel_values"].to(device, non_blocking=True)
        y = batch["label"].to(device, non_blocking=True)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
            logits = model(x)
            loss = criterion(logits, y)
        bs = y.shape[0]
        total_loss += float(loss.item()) * bs
        n_total += bs
        lf = logits.float()
        probs = torch.softmax(lf, dim=-1)[:, 1].cpu().numpy()
        l_np = lf.cpu().numpy()
        y_np = y.cpu().numpy()
        for i in range(bs):
            rows.append(
                {
                    "clip_id": batch["clip_id"][i],
                    "cv_group_id": batch["group_id"][i],
                    "label_int": int(y_np[i]),
                    "prob_accident": float(probs[i]),
                    "logit_0": float(l_np[i, 0]),
                    "logit_1": float(l_np[i, 1]),
                    "pred_int": int(probs[i] >= 0.5),
                }
            )
    avg_loss = total_loss / max(1, n_total)
    yt = np.array([r["label_int"] for r in rows])
    pr = np.array([r["prob_accident"] for r in rows])
    return avg_loss, compute_metrics(yt, pr), rows


def save_preds_csv(path: pathlib.Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def train_scad_fold(
    cfg: dict[str, Any],
    manifest_csv: str | pathlib.Path,
    video_root: str | pathlib.Path,
    fold: int,
    seed: int,
    out_dir: str | pathlib.Path,
    static_middle: bool = False,
    ram_cache: bool = True,
    preload_workers: int = 8,
    external_ram_cache: dict[str, torch.Tensor] | None = None,
) -> dict[str, Any]:
    out = pathlib.Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "preds_test.csv").exists() and (out / "summary.json").exists():
        print(f"[SKIP] Already completed run at {out}", flush=True)
        return json.loads((out / "summary.json").read_text(encoding="utf-8"))

    warnings.filterwarnings("ignore", category=FutureWarning)
    warnings.filterwarnings("ignore", category=UserWarning)
    seed_everything(seed)

    t_cfg = cfg["training"]
    m_cfg = cfg["model"]
    d_cfg = cfg["data"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = (t_cfg["precision"] == "bf16" and device.type == "cuda")

    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision("high")

    mean = list(m_cfg["mean"])
    std = list(m_cfg["std"])
    aug_cfg = d_cfg.get("augmentations")
    stats = DecodeStats()

    clip_cache: dict[str, torch.Tensor] | None = None
    ram_cache_sec = 0.0
    if external_ram_cache is not None:
        clip_cache = external_ram_cache
        ram_cache = True
    elif ram_cache:
        t_rc = time.time()
        mf_df = pd.read_csv(manifest_csv)
        clip_cache = preload_clips_to_ram(
            manifest_df=mf_df,
            video_root=video_root,
            path_col="std_rel_path",
            id_col="clip_id",
            num_frames=int(m_cfg["num_frames"]),
            resolution=(int(m_cfg["resolution"][0]), int(m_cfg["resolution"][1])),
            static_middle=static_middle,
            max_workers=preload_workers,
            stats=stats,
        )
        ram_cache_sec = round(time.time() - t_rc, 2)

    train_ds = build_scad_dataset(
        manifest_csv, video_root, fold, "train", cfg,
        decode_device=str(device), static_middle=static_middle, stats=stats, ram_cache=clip_cache,
    )
    val_ds = build_scad_dataset(
        manifest_csv, video_root, fold, "val", cfg,
        decode_device=str(device), static_middle=static_middle, stats=stats, ram_cache=clip_cache,
    )
    test_ds = build_scad_dataset(
        manifest_csv, video_root, fold, "test", cfg,
        decode_device=str(device), static_middle=static_middle, stats=stats, ram_cache=clip_cache,
    )

    m_bs = int(m_cfg["micro_batch_size"])
    grad_accum = int(m_cfg["grad_accum_steps"])
    pin = (device.type == "cuda")
    train_loader = DataLoader(train_ds, batch_size=m_bs, shuffle=True, num_workers=0, pin_memory=pin, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=m_bs, shuffle=False, num_workers=0, pin_memory=pin)
    test_loader = DataLoader(test_ds, batch_size=m_bs, shuffle=False, num_workers=0, pin_memory=pin)

    model = build_model(cfg).to(device)
    criterion = nn.CrossEntropyLoss()
    base_lr = float(m_cfg["lr"])
    wd = float(m_cfg["weight_decay"])
    use_fused = False
    if device.type == "cuda":
        try:
            optimizer = torch.optim.AdamW(
                model.parameters(), lr=base_lr, weight_decay=wd, betas=tuple(t_cfg["betas"]), fused=True
            )
            use_fused = True
        except Exception:
            optimizer = torch.optim.AdamW(model.parameters(), lr=base_lr, weight_decay=wd, betas=tuple(t_cfg["betas"]))
    else:
        optimizer = torch.optim.AdamW(model.parameters(), lr=base_lr, weight_decay=wd, betas=tuple(t_cfg["betas"]))

    epochs = int(t_cfg["epochs"])
    warmup = int(t_cfg["warmup_epochs"])
    eta_min = float(t_cfg["eta_min"])
    clip_norm = float(t_cfg["grad_clip_norm"])
    patience = int(t_cfg["early_stopping_patience"])

    with (out / "config_resolved.yaml").open("w", encoding="utf-8") as f:
        yaml.safe_dump({**cfg, "run": {"fold": fold, "seed": seed, "static_middle": static_middle, "ram_cache": ram_cache, "fused_adamw": use_fused}}, f)

    best_f1 = -1.0
    best_loss = float("inf")
    best_epoch = -1
    bad_epochs = 0
    epoch_log: list[dict[str, Any]] = []
    t_start = time.time()

    for ep in range(epochs):
        ep_t0 = time.time()
        cur_lr = lr_at_epoch(ep, epochs, warmup, base_lr, eta_min)
        for pg in optimizer.param_groups:
            pg["lr"] = cur_lr

        model.train()
        optimizer.zero_grad(set_to_none=True)
        tr_loss_sum = 0.0
        tr_n = 0
        tr_correct = 0

        for step, batch in enumerate(train_loader):
            if "pixel_values_u8" in batch:
                x_u8 = batch["pixel_values_u8"].to(device, non_blocking=True)
                x = preprocess_batch_gpu(x_u8, mean, std, train=True, aug_cfg=aug_cfg)
            else:
                x = batch["pixel_values"].to(device, non_blocking=True)
            y = batch["label"].to(device, non_blocking=True)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                logits = model(x)
                loss = criterion(logits, y) / float(grad_accum)
            loss.backward()

            bs = y.shape[0]
            tr_loss_sum += float(loss.item()) * float(grad_accum) * bs
            tr_n += bs
            tr_correct += int((logits.argmax(dim=-1) == y).sum().item())

            if ((step + 1) % grad_accum == 0) or (step + 1 == len(train_loader)):
                torch.nn.utils.clip_grad_norm_(model.parameters(), clip_norm)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)

        tr_loss = tr_loss_sum / max(1, tr_n)
        tr_acc = tr_correct / max(1, tr_n)
        val_loss, val_m, _ = evaluate_loader(model, val_loader, criterion, device, use_bf16, mean=mean, std=std)
        ep_sec = round(time.time() - ep_t0, 2)

        row_log = {
            "epoch": ep + 1,
            "lr": cur_lr,
            "train_loss": round(tr_loss, 6),
            "train_acc": round(tr_acc, 6),
            "val_loss": round(val_loss, 6),
            "val_acc": val_m["accuracy"],
            "val_macro_f1": val_m["macro_f1"],
            "epoch_sec": ep_sec,
        }
        epoch_log.append(row_log)
        print(
            f"[{m_cfg['name']} F{fold} s{seed}] ep {ep+1:02d}/{epochs} lr={cur_lr:.2e} "
            f"tr_loss={tr_loss:.4f} tr_acc={tr_acc:.4f} val_loss={val_loss:.4f} "
            f"val_f1={val_m['macro_f1']:.4f} ({ep_sec:.1f}s)",
            flush=True,
        )

        improved = (val_m["macro_f1"] > best_f1 + 1e-6) or (
            abs(val_m["macro_f1"] - best_f1) <= 1e-6 and val_loss < best_loss
        )
        if improved:
            best_f1 = val_m["macro_f1"]
            best_loss = val_loss
            best_epoch = ep + 1
            bad_epochs = 0
            torch.save(model.state_dict(), out / "best.pt")
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                print(f"Early stopping at epoch {ep+1} (best epoch {best_epoch}, val_f1={best_f1:.4f})", flush=True)
                break

    with (out / "epoch_log.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(epoch_log[0].keys()))
        w.writeheader()
        w.writerows(epoch_log)

    # Load best checkpoint and evaluate val & test
    model.load_state_dict(torch.load(out / "best.pt", map_location=device, weights_only=True))
    val_loss_b, val_m_b, val_rows = evaluate_loader(model, val_loader, criterion, device, use_bf16, mean=mean, std=std)
    test_loss_b, test_m_b, test_rows = evaluate_loader(model, test_loader, criterion, device, use_bf16, mean=mean, std=std)
    save_preds_csv(out / "preds_val.csv", val_rows)
    save_preds_csv(out / "preds_test.csv", test_rows)

    summary = {
        "model": m_cfg["name"],
        "fold": fold,
        "seed": seed,
        "static_middle": static_middle,
        "ram_cache": ram_cache,
        "ram_cache_sec": ram_cache_sec,
        "fused_adamw": use_fused,
        "best_epoch": best_epoch,
        "epochs_run": len(epoch_log),
        "elapsed_sec": round(time.time() - t_start, 2),
        "params": model.param_summary(),
        "val_loss": round(val_loss_b, 6),
        "val_metrics": val_m_b,
        "test_loss": round(test_loss_b, 6),
        "test_metrics": test_m_b,
        "decode_stats": stats.snapshot(),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
