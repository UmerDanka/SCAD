"""Unified 14-model loader & wrapper for SAVER v2.

Every model accepts normalized float32 RGB tensors shaped `(B, T, C, H, W)`
and returns `(B, 2)` binary logits (`[normal_logit, accident_logit]`).
"""

from __future__ import annotations

import os
import pathlib
import sys
import types
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

# Compatibility shim for pytorchvideo on torchvision >= 0.17
def _ensure_torchvision_compat() -> None:
    if "torchvision.transforms.functional_tensor" not in sys.modules:
        import torchvision.transforms.functional as _tvf
        mod = types.ModuleType("torchvision.transforms.functional_tensor")
        for attr in dir(_tvf):
            if not attr.startswith("__"):
                setattr(mod, attr, getattr(_tvf, attr))
        sys.modules["torchvision.transforms.functional_tensor"] = mod


def _extract_state_dict(ckpt: Any) -> dict[str, torch.Tensor]:
    if isinstance(ckpt, dict):
        for k in ("module", "model", "model_state", "state_dict", "backbone"):
            if k in ckpt and isinstance(ckpt[k], dict):
                return ckpt[k]
        return ckpt
    raise TypeError(f"Unsupported checkpoint type: {type(ckpt)}")


def _strip_prefix(sd: dict[str, torch.Tensor], prefixes: tuple[str, ...]) -> dict[str, torch.Tensor]:
    out = {}
    for k, v in sd.items():
        nk = k
        for p in prefixes:
            if nk.startswith(p):
                nk = nk[len(p):]
        out[nk] = v
    return out


class SAVERModelWrapper(nn.Module):
    """Unified binary classification wrapper exposing backbone/head params & load audit."""

    def __init__(
        self,
        name: str,
        backbone: nn.Module,
        head: nn.Module | None,
        input_layout: str,
        load_report: dict[str, Any],
        forward_fn,
    ) -> None:
        super().__init__()
        self.model_name = name
        self.backbone = backbone
        self.head = head
        self.input_layout = input_layout
        self.load_report = load_report
        self._forward_fn = forward_fn

    def forward(self, pixel_values_btchw: torch.Tensor) -> torch.Tensor:
        return self._forward_fn(pixel_values_btchw)

    def head_parameters(self) -> list[nn.Parameter]:
        if self.head is not None:
            return list(self.head.parameters())
        # Some official models hold .head or .proj inside backbone
        for attr in ("head", "classifier"):
            mod = getattr(self.backbone, attr, None)
            if isinstance(mod, nn.Module):
                return list(mod.parameters())
        return []

    def backbone_parameters(self) -> list[nn.Parameter]:
        head_ids = {id(p) for p in self.head_parameters()}
        return [p for p in self.parameters() if id(p) not in head_ids]

    def param_summary(self) -> dict[str, float]:
        tot = sum(p.numel() for p in self.parameters())
        tr = sum(p.numel() for p in self.parameters() if p.requires_grad)
        hd = sum(p.numel() for p in self.head_parameters())
        return {
            "total_m": round(tot / 1e6, 3),
            "trainable_m": round(tr / 1e6, 3),
            "head_params": int(hd),
        }


def _enable_grad_ckpt_if_supported(module: nn.Module, enabled: bool) -> bool:
    if not enabled:
        return False
    if hasattr(module, "gradient_checkpointing_enable"):
        try:
            module.gradient_checkpointing_enable()
            return True
        except Exception:
            pass
    if hasattr(module, "set_grad_checkpointing"):
        try:
            module.set_grad_checkpointing(True)
            return True
        except Exception:
            pass
    if hasattr(module, "use_checkpoint"):
        module.use_checkpoint = True
        return True
    if hasattr(module, "with_cp"):
        module.with_cp = True
        return True
    return False


def _mean_pool_head(dim: int, num_classes: int = 2) -> nn.Sequential:
    return nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, num_classes))


def _load_vjepa2_hub(cfg: dict[str, Any]) -> SAVERModelWrapper:
    m = cfg["model"]
    res_h = int(m["resolution"][0])
    # Work around upstream vjepa2 hubconf bug (VJEPA_BASE_URL left as http://localhost:8300)
    url_map = {
        "vjepa2_1_vit_base_384": "https://dl.fbaipublicfiles.com/vjepa2/vjepa2_1_vitb_dist_vitG_384.pt",
        "vjepa2_1_vit_large_384": "https://dl.fbaipublicfiles.com/vjepa2/vjepa2_1_vitl_dist_vitG_384.pt",
    }
    loaded = torch.hub.load(m["repo"], m["entrypoint"], pretrained=False, trust_repo=True)
    encoder = loaded[0] if isinstance(loaded, (tuple, list)) else loaded
    url = url_map.get(m["entrypoint"])
    if url is None:
        raise ValueError(f"Missing official V-JEPA 2.1 URL for entrypoint {m['entrypoint']}")
    state_dict = torch.hub.load_state_dict_from_url(url, map_location="cpu", check_hash=False)
    ckpt_key = "ema_encoder" if "ema_encoder" in state_dict else "target_encoder"
    enc_sd = _strip_prefix(state_dict[ckpt_key], ("module.", "backbone."))
    msg = encoder.load_state_dict(enc_sd, strict=True)

    dim = int(getattr(encoder, "embed_dim", 1024 if "large" in m["entrypoint"] else 768))
    head = _mean_pool_head(dim, 2)
    gc_on = _enable_grad_ckpt_if_supported(encoder, bool(m.get("grad_checkpointing", False)))

    def fwd(x_btchw: torch.Tensor) -> torch.Tensor:
        x_bcthw = x_btchw.permute(0, 2, 1, 3, 4).contiguous()
        feats = encoder(x_bcthw)
        if feats.ndim == 3:
            feats = feats.mean(dim=1)
        elif feats.ndim > 3:
            feats = feats.flatten(2).mean(dim=-1)
        return head(feats)

    return SAVERModelWrapper(
        name=m["name"],
        backbone=encoder,
        head=head,
        input_layout="BCTHW",
        load_report={"source": url, "ckpt_key": ckpt_key, "missing_keys": list(msg.missing_keys), "unexpected_keys": list(msg.unexpected_keys), "grad_ckpt": gc_on, "resolution_h": res_h},
        forward_fn=fwd,
    )


def _load_hf_vjepa2(cfg: dict[str, Any]) -> SAVERModelWrapper:
    from transformers import AutoModel

    m = cfg["model"]
    model = AutoModel.from_pretrained(m["repo"])
    dim = int(getattr(model.config, "hidden_size", 1024))
    head = _mean_pool_head(dim, 2)
    gc_on = _enable_grad_ckpt_if_supported(model, bool(m.get("grad_checkpointing", False)))

    def fwd(x_btchw: torch.Tensor) -> torch.Tensor:
        out = model(pixel_values_videos=x_btchw)
        feats = out.last_hidden_state
        if feats.ndim == 3:
            feats = feats.mean(dim=1)
        return head(feats)

    return SAVERModelWrapper(
        name=m["name"],
        backbone=model,
        head=head,
        input_layout="BTCHW",
        load_report={"source": f"hf:{m['repo']}", "missing_keys": [], "unexpected_keys": [], "grad_ckpt": gc_on},
        forward_fn=fwd,
    )


def _load_hf_videomae(cfg: dict[str, Any]) -> SAVERModelWrapper:
    from transformers import VideoMAEForVideoClassification

    m = cfg["model"]
    model = VideoMAEForVideoClassification.from_pretrained(
        m["repo"],
        num_labels=2,
        ignore_mismatched_sizes=True,
    )
    gc_on = _enable_grad_ckpt_if_supported(model, bool(m.get("grad_checkpointing", False)))

    def fwd(x_btchw: torch.Tensor) -> torch.Tensor:
        return model(pixel_values=x_btchw).logits

    return SAVERModelWrapper(
        name=m["name"],
        backbone=model,
        head=model.classifier,
        input_layout="BTCHW",
        load_report={"source": f"hf:{m['repo']}", "missing_keys": [], "unexpected_keys": [], "grad_ckpt": gc_on, "note": "classifier re-init for 2 classes"},
        forward_fn=fwd,
    )


def _isolate_models_namespace(repo_dir: str) -> None:
    """Prevent `models` package collisions across VideoMAEv2, InternVideo2, and VideoMamba."""
    for k in list(sys.modules.keys()):
        if k == "models" or k.startswith("models."):
            del sys.modules[k]
    for p in list(sys.path):
        repos_root = os.environ.get("SAVER_REPOS_DIR", "/opt/repos")
        if any(r in p for r in (f"{repos_root}/VideoMAEv2", f"{repos_root}/InternVideo", f"{repos_root}/VideoMamba", "/opt/repos/VideoMAEv2", "/opt/repos/InternVideo", "/opt/repos/VideoMamba")):
            sys.path.remove(p)
    sys.path.insert(0, repo_dir)


def _stub_flash_attn_if_missing() -> list[str]:
    """Temporarily stub flash_attn for InternVideo2 import; return injected keys for cleanup."""
    if "flash_attn" in sys.modules:
        return []
    try:
        import flash_attn  # noqa: F401
        return []
    except ImportError:
        pass
    fa = types.ModuleType("flash_attn")
    fa.flash_attn_func = None
    fa.flash_attn_varlen_qkvpacked_func = None
    fa.flash_attn_varlen_kvpacked_func = None
    fa.flash_attn_qkvpacked_func = None
    fa_if = types.ModuleType("flash_attn.flash_attn_interface")
    fa_if.flash_attn_varlen_qkvpacked_func = None
    fa_if.flash_attn_varlen_kvpacked_func = None
    fa_if.flash_attn_qkvpacked_func = None
    fa_if.flash_attn_func = None
    fa_mod = types.ModuleType("flash_attn.modules")
    fa_mlp = types.ModuleType("flash_attn.modules.mlp")
    fa_mlp.FusedMLP = None
    fa_ops = types.ModuleType("flash_attn.ops")
    fa_rms = types.ModuleType("flash_attn.ops.rms_norm")
    fa_rms.DropoutAddRMSNorm = None
    fa_bert = types.ModuleType("flash_attn.bert_padding")
    fa_bert.unpad_input = None
    fa_bert.pad_input = None
    injected = [
        ("flash_attn", fa),
        ("flash_attn.flash_attn_interface", fa_if),
        ("flash_attn.modules", fa_mod),
        ("flash_attn.modules.mlp", fa_mlp),
        ("flash_attn.ops", fa_ops),
        ("flash_attn.ops.rms_norm", fa_rms),
        ("flash_attn.bert_padding", fa_bert),
    ]
    for name, mod in injected:
        sys.modules[name] = mod
    return [name for name, _ in injected]


def _stub_pytorchvideo_distributed() -> None:
    import pytorchvideo.layers.distributed as pvd
    if not hasattr(pvd, "cat_all_gather"):
        pvd.cat_all_gather = lambda x, group=None: x
    if not hasattr(pvd, "get_local_process_group"):
        pvd.get_local_process_group = lambda: None
    if not hasattr(pvd, "get_local_rank"):
        pvd.get_local_rank = lambda: 0
    if not hasattr(pvd, "get_local_size"):
        pvd.get_local_size = lambda: 1
    if not hasattr(pvd, "get_world_size"):
        pvd.get_world_size = lambda: 1
    if not hasattr(pvd, "init_distributed_training"):
        pvd.init_distributed_training = lambda *a, **kw: None
    # Stub cv2 and matplotlib.pyplot imported by unused slowfast utilities
    if "cv2" not in sys.modules:
        try:
            import cv2  # noqa: F401
        except ImportError:
            sys.modules["cv2"] = types.ModuleType("cv2")
    if "matplotlib" not in sys.modules:
        try:
            import matplotlib.pyplot  # noqa: F401
        except ImportError:
            mpl = types.ModuleType("matplotlib")
            mpl_p = types.ModuleType("matplotlib.pyplot")
            mpl.pyplot = mpl_p
            sys.modules["matplotlib"] = mpl
            sys.modules["matplotlib.pyplot"] = mpl_p
    # Stub detectron2.layers.ROIAlign imported by unused slowfast/models/head_helper.py
    if "detectron2" not in sys.modules:
        try:
            import detectron2.layers  # noqa: F401
        except ImportError:
            d2 = types.ModuleType("detectron2")
            d2_l = types.ModuleType("detectron2.layers")
            d2_l.ROIAlign = nn.Identity
            d2.layers = d2_l
            sys.modules["detectron2"] = d2
            sys.modules["detectron2.layers"] = d2_l
    # Stub missing pytorchvideo.losses imported by unused slowfast/models/contrastive.py
    if "pytorchvideo.losses" not in sys.modules:
        try:
            import pytorchvideo.losses  # noqa: F401
        except ImportError:
            pvl = types.ModuleType("pytorchvideo.losses")
            pvl_ce = types.ModuleType("pytorchvideo.losses.soft_target_cross_entropy")
            pvl_ce.SoftTargetCrossEntropy = nn.CrossEntropyLoss
            pvl_ce.SoftTargetCrossEntropyLoss = nn.CrossEntropyLoss
            pvl.soft_target_cross_entropy = pvl_ce
            sys.modules["pytorchvideo.losses"] = pvl
            sys.modules["pytorchvideo.losses.soft_target_cross_entropy"] = pvl_ce


def _patch_videomaev2_sdpa(model: nn.Module) -> int:
    """Replace VideoMAEv2 naive matmul attention with native PyTorch SDPA (FlashAttention-2 on L4)."""
    patched = 0

    def _sdpa_fwd(self, x: torch.Tensor) -> torch.Tensor:
        B, N, C = x.shape
        qkv_bias = None
        if self.q_bias is not None:
            qkv_bias = torch.cat(
                (self.q_bias, torch.zeros_like(self.v_bias, requires_grad=False), self.v_bias)
            )
        qkv = F.linear(input=x, weight=self.qkv.weight, bias=qkv_bias)
        qkv = qkv.reshape(B, N, 3, self.num_heads, -1).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        dp = self.attn_drop.p if self.training else 0.0
        x = F.scaled_dot_product_attention(q, k, v, dropout_p=dp, scale=self.scale)
        x = x.transpose(1, 2).reshape(B, N, -1)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x

    for mod in model.modules():
        if mod.__class__.__name__ == "Attention" and hasattr(mod, "qkv") and hasattr(mod, "q_bias"):
            mod.forward = types.MethodType(_sdpa_fwd, mod)
            patched += 1
    assert patched > 0, "Expected to patch at least 1 VideoMAEv2 Attention block for SDPA"
    return patched


def _patch_internvideo_sdpa(model: nn.Module) -> int:
    """Replace InternVideo2 / InternVideo-Next _naive_attn with native PyTorch SDPA (preserves QK-norm)."""
    patched = 0

    def _sdpa_naive(self, x: torch.Tensor) -> torch.Tensor:
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        if self.qk_normalization:
            B_, H_, N_, D_ = q.shape
            q = self.q_norm(q.transpose(1, 2).flatten(-2, -1)).view(B_, N_, H_, D_).transpose(1, 2)
            k = self.k_norm(k.transpose(1, 2).flatten(-2, -1)).view(B_, N_, H_, D_).transpose(1, 2)
        dp = self.attn_drop.p if self.training else 0.0
        x = F.scaled_dot_product_attention(q, k, v, dropout_p=dp, scale=self.scale)
        x = x.transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x

    for mod in model.modules():
        if hasattr(mod, "_naive_attn") and hasattr(mod, "qkv") and hasattr(mod, "qk_normalization"):
            mod._naive_attn = types.MethodType(_sdpa_naive, mod)
            patched += 1
    assert patched > 0, "Expected to patch at least 1 InternVideo Attention block for SDPA"
    return patched


def _load_videomaev2_official(cfg: dict[str, Any]) -> SAVERModelWrapper:
    from huggingface_hub import hf_hub_download

    m = cfg["model"]
    repo_dir = str(pathlib.Path(os.environ.get("SAVER_REPOS_DIR", "/opt/repos")) / "VideoMAEv2")
    _isolate_models_namespace(repo_dir)
    from models import modeling_finetune

    builder = getattr(modeling_finetune, m["arch"])
    model = builder(
        num_classes=2,
        all_frames=int(m["num_frames"]),
        tubelet_size=2,
        drop_path_rate=0.1,
        with_cp=bool(m.get("grad_checkpointing", False)),
    )
    ckpt_path = hf_hub_download(repo_id=m["repo"], filename=m["filename"])
    raw = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = _strip_prefix(_extract_state_dict(raw), ("module.", "encoder."))
    # Drop classification head keys (K710 -> binary)
    sd = {k: v for k, v in sd.items() if not k.startswith("head.")}
    msg = model.load_state_dict(sd, strict=False)
    bad_missing = [k for k in msg.missing_keys if not k.startswith("head.")]
    bad_unexp = list(msg.unexpected_keys)
    assert not bad_missing and not bad_unexp, (
        f"{m['name']} bad load: missing={bad_missing}, unexpected={bad_unexp}"
    )
    # VideoMAEv2 defaults init_scale=0.001 on head which underflows to 0 grads in BF16 step 1
    nn.init.trunc_normal_(model.head.weight, std=0.02)
    if model.head.bias is not None:
        nn.init.zeros_(model.head.bias)
    sdpa_n = _patch_videomaev2_sdpa(model)

    def fwd(x_btchw: torch.Tensor) -> torch.Tensor:
        return model(x_btchw.permute(0, 2, 1, 3, 4).contiguous())

    return SAVERModelWrapper(
        name=m["name"],
        backbone=model,
        head=model.head,
        input_layout="BCTHW",
        load_report={"source": f"hf_file:{m['repo']}/{m['filename']}", "missing_keys": list(msg.missing_keys), "unexpected_keys": list(msg.unexpected_keys), "sdpa_blocks": sdpa_n},
        forward_fn=fwd,
    )


def _load_hf_internvideo_next(cfg: dict[str, Any]) -> SAVERModelWrapper:
    import importlib.util
    import json
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file

    m = cfg["model"]
    repo = m["repo"]
    cfg_path = hf_hub_download(repo_id=repo, filename="config.json")
    mod_cfg_path = hf_hub_download(repo_id=repo, filename="modeling_config.py")
    mod_path = hf_hub_download(repo_id=repo, filename="modeling_internvideo_next.py")
    weights_path = hf_hub_download(repo_id=repo, filename="model.safetensors")

    with open(cfg_path, "r", encoding="utf-8") as f:
        raw_cfg = json.load(f)

    # Load custom package directly inside a scoped flash_attn stub so transformers check_imports never triggers
    pkg_name = "_saver_ivnext_pkg"
    for k in list(sys.modules.keys()):
        if k == pkg_name or k.startswith(pkg_name + "."):
            del sys.modules[k]
    pkg = types.ModuleType(pkg_name)
    pkg.__path__ = [str(pathlib.Path(mod_path).parent)]
    sys.modules[pkg_name] = pkg

    # Pre-import transformers BEFORE stubbing flash_attn so is_flash_attn_2_available() never sees __spec__=None
    from transformers import AutoConfig as _ac, PreTrainedModel as _ptm  # noqa: F401

    injected_fa = _stub_flash_attn_if_missing()
    try:
        spec_c = importlib.util.spec_from_file_location(f"{pkg_name}.modeling_config", mod_cfg_path)
        mod_c = importlib.util.module_from_spec(spec_c)
        sys.modules[f"{pkg_name}.modeling_config"] = mod_c
        spec_c.loader.exec_module(mod_c)

        spec_m = importlib.util.spec_from_file_location(f"{pkg_name}.modeling_internvideo_next", mod_path)
        mod_m = importlib.util.module_from_spec(spec_m)
        sys.modules[f"{pkg_name}.modeling_internvideo_next"] = mod_m
        spec_m.loader.exec_module(mod_m)
    finally:
        for name in injected_fa:
            sys.modules.pop(name, None)

    # Force pure-PyTorch attention/norm/MLP (no flash_attn kernels required)
    model_kwargs = dict(raw_cfg["model_config"])
    model_kwargs["use_flash_attn"] = False
    model_kwargs["use_fused_rmsnorm"] = False
    model_kwargs["use_fused_mlp"] = False
    if bool(m.get("grad_checkpointing", True)):
        model_kwargs["use_checkpoint"] = True
        model_kwargs["checkpoint_num"] = int(model_kwargs.get("depth", 24))

    acfg = mod_c.InternVideoNextConfig(model_config=model_kwargs)
    model = mod_m.InternVideoNext(acfg)
    sd = load_file(weights_path, device="cpu")
    msg = model.load_state_dict(sd, strict=False)
    bad_unexp = list(msg.unexpected_keys)
    bad_missing = list(msg.missing_keys)
    assert not bad_unexp and not bad_missing, (
        f"{m['name']} bad load: missing={bad_missing[:10]}, unexpected={bad_unexp[:10]}"
    )

    dim = int(model_kwargs.get("embed_dim", 1024))
    head = _mean_pool_head(dim, 2)
    sdpa_n = _patch_internvideo_sdpa(model)

    def fwd(x_btchw: torch.Tensor) -> torch.Tensor:
        x_bcthw = x_btchw.permute(0, 2, 1, 3, 4).contiguous()
        feats = model.extract_features(pixel_values=x_bcthw)
        if isinstance(feats, (tuple, list)):
            feats = feats[0]
        if feats.ndim == 3:
            feats = feats.mean(dim=1)
        elif feats.ndim > 3:
            feats = feats.flatten(2).mean(dim=-1)
        return head(feats)

    return SAVERModelWrapper(
        name=m["name"],
        backbone=model,
        head=head,
        input_layout="BCTHW",
        load_report={
            "source": f"hf_direct:{repo}",
            "missing_keys": list(msg.missing_keys),
            "unexpected_keys": list(msg.unexpected_keys),
            "grad_ckpt": bool(m.get("grad_checkpointing", True)),
            "sdpa_blocks": sdpa_n,
        },
        forward_fn=fwd,
    )


def _load_internvideo2_official(cfg: dict[str, Any]) -> SAVERModelWrapper:
    from huggingface_hub import hf_hub_download

    m = cfg["model"]
    repo_dir = str(pathlib.Path(os.environ.get("SAVER_REPOS_DIR", "/opt/repos")) / "InternVideo" / "InternVideo2" / "single_modality")
    _isolate_models_namespace(repo_dir)
    # Pre-import transformers BEFORE stubbing flash_attn so is_flash_attn_2_available() never sees __spec__=None
    from transformers import AutoConfig as _ac, PreTrainedModel as _ptm  # noqa: F401

    injected_fa = _stub_flash_attn_if_missing()
    try:
        from models.internvideo2 import internvideo2_small_patch14_224
    finally:
        # Clean up dummy flash_attn immediately so transformers.is_flash_attn_2_available() stays clean!
        for name in injected_fa:
            sys.modules.pop(name, None)

    model = internvideo2_small_patch14_224(
        pretrained=False,
        num_frames=int(m["num_frames"]),
        num_classes=2,
        use_flash_attn=False,
        use_fused_rmsnorm=False,
        use_fused_mlp=False,
    )

    ckpt_path = hf_hub_download(repo_id=m["repo"], filename=m["filename"])
    raw = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = _strip_prefix(_extract_state_dict(raw), ("module.", "vision_encoder.", "encoder."))
    sd = {k: v for k, v in sd.items() if not k.startswith("head.")}
    msg = model.load_state_dict(sd, strict=False)
    bad_missing = [k for k in msg.missing_keys if not k.startswith("head.")]
    bad_unexp = list(msg.unexpected_keys)
    assert not bad_missing and not bad_unexp, (
        f"{m['name']} bad load: missing={bad_missing[:10]}, unexpected={bad_unexp[:10]}"
    )
    sdpa_n = _patch_internvideo_sdpa(model)

    def fwd(x_btchw: torch.Tensor) -> torch.Tensor:
        return model(x_btchw.permute(0, 2, 1, 3, 4).contiguous())

    return SAVERModelWrapper(
        name=m["name"],
        backbone=model,
        head=model.head,
        input_layout="BCTHW",
        load_report={"source": f"hf_file:{m['repo']}/{m['filename']}", "missing_keys": list(msg.missing_keys), "unexpected_keys": list(msg.unexpected_keys), "sdpa_blocks": sdpa_n},
        forward_fn=fwd,
    )


def _load_mvitv2_b_k400(cfg: dict[str, Any]) -> SAVERModelWrapper:
    _ensure_torchvision_compat()
    _stub_pytorchvideo_distributed()
    m = cfg["model"]
    repo_dir = str(pathlib.Path(os.environ.get("SAVER_REPOS_DIR", "/opt/repos")) / "SlowFast")
    if repo_dir not in sys.path:
        sys.path.insert(0, repo_dir)
    from slowfast.config.defaults import get_cfg
    from slowfast.models.video_model_builder import MViT

    sf_cfg = get_cfg()
    cfg_file = pathlib.Path(repo_dir) / m.get("slowfast_cfg", "configs/Kinetics/MVITv2_B_32x3.yaml")
    sf_cfg.merge_from_file(str(cfg_file))
    sf_cfg.MODEL.NUM_CLASSES = 400
    sf_cfg.TRAIN.ENABLE = False
    model = MViT(sf_cfg)

    raw = torch.hub.load_state_dict_from_url(m["url"], map_location="cpu", check_hash=False)
    sd = _extract_state_dict(raw)
    msg = model.load_state_dict(sd, strict=True)
    # Replace 400-class projection with binary linear head
    in_f = model.head.projection.in_features
    model.head.projection = nn.Linear(in_f, 2)

    def fwd(x_btchw: torch.Tensor) -> torch.Tensor:
        return model([x_btchw.permute(0, 2, 1, 3, 4).contiguous()])

    return SAVERModelWrapper(
        name=m["name"],
        backbone=model,
        head=model.head.projection,
        input_layout="BCTHW",
        load_report={"source": m["url"], "missing_keys": list(msg.missing_keys), "unexpected_keys": list(msg.unexpected_keys)},
        forward_fn=fwd,
    )


def _load_torchvision_swin3d_s(cfg: dict[str, Any]) -> SAVERModelWrapper:
    from torchvision.models.video import Swin3D_S_Weights, swin3d_s

    m = cfg["model"]
    model = swin3d_s(weights=Swin3D_S_Weights.KINETICS400_V1)
    model.head = nn.Linear(model.head.in_features, 2)

    def fwd(x_btchw: torch.Tensor) -> torch.Tensor:
        return model(x_btchw.permute(0, 2, 1, 3, 4).contiguous())

    return SAVERModelWrapper(
        name=m["name"],
        backbone=model,
        head=model.head,
        input_layout="BCTHW",
        load_report={"source": "torchvision:swin3d_s(KINETICS400_V1)", "missing_keys": [], "unexpected_keys": []},
        forward_fn=fwd,
    )


def _load_videomamba_official(cfg: dict[str, Any]) -> SAVERModelWrapper:
    from huggingface_hub import hf_hub_download

    # Load VideoMamba's own bimamba Mamba module using the installed selective_scan_cuda kernel
    vm_mamba_dir = str(pathlib.Path(os.environ.get("SAVER_REPOS_DIR", "/opt/repos")) / "VideoMamba" / "mamba")
    if vm_mamba_dir not in sys.path:
        sys.path.insert(0, vm_mamba_dir)
    # Remove standard mamba_ssm from sys.modules so VideoMamba's bimamba fork loads cleanly,
    # while preserving the compiled selective_scan_cuda / causal_conv1d_cuda C extensions!
    _saved_cuda_ext = {}
    for _ek in ("selective_scan_cuda", "causal_conv1d_cuda"):
        try:
            _saved_cuda_ext[_ek] = __import__(_ek)
        except ImportError:
            pass
    for _k in list(sys.modules.keys()):
        if _k == "mamba_ssm" or _k.startswith("mamba_ssm."):
            del sys.modules[_k]
    import mamba_ssm.ops.triton.layernorm as _vm_ln  # noqa: F401
    import mamba_ssm.ops.selective_scan_interface as _vm_ssi
    from mamba_ssm.modules.mamba_simple import Mamba as _BiMamba  # noqa: F401

    # Adapt VideoMamba's old 4-arg causal_conv1d_fwd call to causal_conv1d>=1.5's 7-arg signature
    _cc_fwd = getattr(_vm_ssi, "causal_conv1d_cuda", None)
    if _cc_fwd is not None and hasattr(_cc_fwd, "causal_conv1d_fwd") and not getattr(_cc_fwd, "_saver_patched", False):
        _orig_fwd = _cc_fwd.causal_conv1d_fwd
        _orig_bwd = _cc_fwd.causal_conv1d_bwd
        def _fwd_wrap(x, weight, bias, *args):
            if len(args) == 1:  # (silu_activation,)
                return _orig_fwd(x, weight, bias, None, None, None, args[0])
            if len(args) == 2:  # (seq_idx, silu_activation)
                return _orig_fwd(x, weight, bias, args[0], None, None, args[1])
            return _orig_fwd(x, weight, bias, *args)
        def _bwd_wrap(x, weight, bias, dout, *args):
            if len(args) == 2:  # old VideoMamba 6-arg call: (dx, silu_activation)
                dx_out, dw_out, db_out, _ = _orig_bwd(x, weight, bias, dout, None, None, None, args[0], False, args[1])
                return dx_out, dw_out, db_out
            return _orig_bwd(x, weight, bias, dout, *args)
        class _CCProxy:
            _saver_patched = True
            causal_conv1d_fwd = staticmethod(_fwd_wrap)
            causal_conv1d_bwd = staticmethod(_bwd_wrap)
            def __getattr__(self, k):
                return getattr(_cc_fwd, k)
        _vm_ssi.causal_conv1d_cuda = _CCProxy()

    m = cfg["model"]
    repo_dir = str(pathlib.Path(os.environ.get("SAVER_REPOS_DIR", "/opt/repos")) / "VideoMamba" / "videomamba" / "video_sm")
    _isolate_models_namespace(repo_dir)
    from models.videomamba import videomamba_small

    model = videomamba_small(num_frames=int(m["num_frames"]), img_size=int(m["resolution"][0]), num_classes=2)
    ckpt_path = hf_hub_download(repo_id=m["repo"], filename=m["filename"])
    raw = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = _strip_prefix(_extract_state_dict(raw), ("module.",))
    sd = {k: v for k, v in sd.items() if not k.startswith("head.")}
    msg = model.load_state_dict(sd, strict=False)
    bad_missing = [k for k in msg.missing_keys if not k.startswith("head.")]
    bad_unexp = list(msg.unexpected_keys)
    assert not bad_missing and not bad_unexp, (
        f"{m['name']} bad load: missing={bad_missing[:10]}, unexpected={bad_unexp[:10]}"
    )

    def fwd(x_btchw: torch.Tensor) -> torch.Tensor:
        return model(x_btchw.permute(0, 2, 1, 3, 4).contiguous())

    return SAVERModelWrapper(
        name=m["name"],
        backbone=model,
        head=model.head,
        input_layout="BCTHW",
        load_report={"source": f"hf_file:{m['repo']}/{m['filename']}", "missing_keys": list(msg.missing_keys), "unexpected_keys": list(msg.unexpected_keys)},
        forward_fn=fwd,
    )


def _load_pytorchvideo_slowfast_r50(cfg: dict[str, Any]) -> SAVERModelWrapper:
    _ensure_torchvision_compat()
    m = cfg["model"]
    model = torch.hub.load("facebookresearch/pytorchvideo", "slowfast_r50", pretrained=True, trust_repo=True)
    in_f = model.blocks[6].proj.in_features
    model.blocks[6].proj = nn.Linear(in_f, 2)

    def fwd(x_btchw: torch.Tensor) -> torch.Tensor:
        fast = x_btchw.permute(0, 2, 1, 3, 4).contiguous()  # (B, C, 32, H, W)
        slow = fast[:, :, ::4, :, :].contiguous()           # (B, C, 8, H, W)
        return model([slow, fast])

    return SAVERModelWrapper(
        name=m["name"],
        backbone=model,
        head=model.blocks[6].proj,
        input_layout="SLOWFAST[8,32]",
        load_report={"source": "pytorchvideo:slowfast_r50", "missing_keys": [], "unexpected_keys": []},
        forward_fn=fwd,
    )


def _load_pytorchvideo_x3d_s(cfg: dict[str, Any]) -> SAVERModelWrapper:
    _ensure_torchvision_compat()
    m = cfg["model"]
    model = torch.hub.load("facebookresearch/pytorchvideo", "x3d_s", pretrained=True, trust_repo=True)
    # Allow rectangular 360x480 input cleanly by switching final AvgPool3d to AdaptiveAvgPool3d
    res_head = model.blocks[5]
    if hasattr(res_head.pool, "pool"):
        res_head.pool.pool = nn.AdaptiveAvgPool3d((1, 1, 1))
    else:
        res_head.pool = nn.AdaptiveAvgPool3d((1, 1, 1))
    in_f = res_head.proj.in_features
    res_head.proj = nn.Linear(in_f, 2)

    def fwd(x_btchw: torch.Tensor) -> torch.Tensor:
        return model(x_btchw.permute(0, 2, 1, 3, 4).contiguous())

    return SAVERModelWrapper(
        name=m["name"],
        backbone=model,
        head=res_head.proj,
        input_layout="BCTHW",
        load_report={"source": "pytorchvideo:x3d_s", "missing_keys": [], "unexpected_keys": []},
        forward_fn=fwd,
    )


class _TemporalAttnPoolHead(nn.Module):
    """Lightweight temporal attention pooling over per-frame [CLS; mean_patch] embeddings."""

    def __init__(self, in_dim: int, num_classes: int = 2) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(in_dim)
        self.attn = nn.Linear(in_dim, 1)
        self.classifier = nn.Linear(in_dim, num_classes)

    def forward(self, x_btd: torch.Tensor) -> torch.Tensor:
        h = self.norm(x_btd)
        w = torch.softmax(self.attn(h), dim=1)  # (B, T, 1)
        pooled = (h * w).sum(dim=1)             # (B, D)
        return self.classifier(pooled)


def _load_hf_dinov3(cfg: dict[str, Any]) -> SAVERModelWrapper:
    import os
    from transformers import AutoModel

    m = cfg["model"]
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or None
    model = AutoModel.from_pretrained(m["repo"], token=token)
    dim = int(getattr(model.config, "hidden_size", 768))
    num_reg = int(getattr(model.config, "num_register_tokens", 0))
    gc_on = _enable_grad_ckpt_if_supported(model, bool(m.get("grad_checkpointing", False)))
    head = _TemporalAttnPoolHead(2 * dim, num_classes=2)

    def fwd(x_btchw: torch.Tensor) -> torch.Tensor:
        b, t, c, h, w = x_btchw.shape
        x_flat = x_btchw.reshape(b * t, c, h, w)
        out = model(pixel_values=x_flat)
        tokens = out.last_hidden_state  # (B*T, 1 + num_reg + P, D)
        cls_tok = tokens[:, 0, :]
        patch_mean = tokens[:, 1 + num_reg :, :].mean(dim=1)
        feat = torch.cat([cls_tok, patch_mean], dim=-1).view(b, t, 2 * dim)
        return head(feat)

    return SAVERModelWrapper(
        name=m["name"],
        backbone=model,
        head=head,
        input_layout="BTCHW",
        load_report={
            "source": f"hf:{m['repo']}",
            "missing_keys": [],
            "unexpected_keys": [],
            "num_register_tokens": num_reg,
            "grad_ckpt": gc_on,
            "token_present": bool(token),
        },
        forward_fn=fwd,
    )


def build_model(cfg: dict[str, Any]) -> SAVERModelWrapper:
    m = cfg["model"]
    if m.get("deferred", False):
        raise RuntimeError(f"Model {m['name']} is marked deferred: {m.get('deferred_reason', '')}")
    loader = m["loader"]
    registry = {
        "vjepa2_hub": _load_vjepa2_hub,
        "hf_vjepa2": _load_hf_vjepa2,
        "hf_videomae": _load_hf_videomae,
        "hf_dinov3": _load_hf_dinov3,
        "videomaev2_official": _load_videomaev2_official,
        "hf_internvideo_next": _load_hf_internvideo_next,
        "internvideo2_official": _load_internvideo2_official,
        "mvitv2_b_k400": _load_mvitv2_b_k400,
        "torchvision_swin3d_s": _load_torchvision_swin3d_s,
        "videomamba_official": _load_videomamba_official,
        "pytorchvideo_slowfast_r50": _load_pytorchvideo_slowfast_r50,
        "pytorchvideo_x3d_s": _load_pytorchvideo_x3d_s,
    }
    if loader not in registry:
        raise ValueError(f"Unknown loader '{loader}' for model '{m['name']}'")
    return registry[loader](cfg)
