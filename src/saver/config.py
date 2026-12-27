"""Config loading & validation for SAVER v2."""

from __future__ import annotations

import copy
import pathlib
from typing import Any

import yaml

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
BASE_CONFIG_PATH = REPO_ROOT / "configs" / "base.yaml"
MODELS_CONFIG_DIR = REPO_ROOT / "configs" / "models"


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def load_base_config(path: pathlib.Path = BASE_CONFIG_PATH) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_model_config(model_name: str, overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    base = load_base_config()
    cfg_path = MODELS_CONFIG_DIR / f"{model_name}.yaml"
    if not cfg_path.exists():
        raise FileNotFoundError(f"Model config not found: {cfg_path}")
    with cfg_path.open("r", encoding="utf-8") as f:
        model_cfg = yaml.safe_load(f)

    merged = _deep_merge(base, {"model": model_cfg})
    if overrides:
        merged = _deep_merge(merged, overrides)

    # Validate exact effective batch size invariant
    m_bs = int(merged["model"]["micro_batch_size"])
    acc = int(merged["model"]["grad_accum_steps"])
    eff = int(merged["training"]["effective_batch_size"])
    if m_bs * acc != eff:
        raise ValueError(
            f"{model_name}: micro_batch_size ({m_bs}) * grad_accum_steps ({acc}) = {m_bs * acc} != effective_batch_size ({eff})"
        )
    return merged


def list_all_model_names() -> list[str]:
    return sorted(p.stem for p in MODELS_CONFIG_DIR.glob("*.yaml"))
