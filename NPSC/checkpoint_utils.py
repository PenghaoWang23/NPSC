from __future__ import annotations

from pathlib import Path
import hashlib
import json
import torch

from config import ChannelConfig, FusionConfig, LDPCConfig, ModelConfig, WatermarkConfig, WATERMARK_SCHEME, require_watermark_scheme
from model import WatermarkConformer

DEFAULT_CHECKPOINT = Path(__file__).parent / "weights" / "npsc.pt"


def load_configs_from_checkpoint(ckpt: dict) -> tuple[LDPCConfig, WatermarkConfig, ChannelConfig, ModelConfig, FusionConfig]:
    ldpc_cfg = LDPCConfig(**ckpt["ldpc_cfg"])
    wm_data = dict(ckpt["wm_cfg"])
    wm_data["scheme"] = WATERMARK_SCHEME
    wm_cfg = WatermarkConfig(**wm_data)
    ch_cfg = ChannelConfig(**ckpt["ch_cfg"])
    model_cfg = ModelConfig(**ckpt["model_cfg"])
    fusion_cfg = FusionConfig(**ckpt.get("fusion_cfg", {}))
    return ldpc_cfg, wm_cfg, ch_cfg, model_cfg, fusion_cfg


def build_model_from_configs(ldpc_cfg: LDPCConfig, ch_cfg: ChannelConfig, model_cfg: ModelConfig, device: torch.device) -> WatermarkConformer:
    model = WatermarkConformer(
        input_dim=5,
        design_len=ldpc_cfg.n_code,
        d_model=model_cfg.d_model,
        num_layers=model_cfg.num_layers,
        num_heads=model_cfg.num_heads,
        ff_mult=model_cfg.ff_mult,
        conv_kernel=model_cfg.conv_kernel,
        dropout=model_cfg.dropout,
        max_read_len=model_cfg.max_read_len,
        max_drift=ch_cfg.max_drift,
    ).to(device)
    return model


def load_checkpoint(path: str | Path, device: torch.device) -> tuple[dict, WatermarkConformer, LDPCConfig, WatermarkConfig, ChannelConfig, ModelConfig, FusionConfig]:
    path = Path(path)
    ckpt = torch.load(path, map_location=device, weights_only=True)
    if ckpt.get("training_objective") != "base_only":
        raise RuntimeError(
            f"Checkpoint is not compatible with base-only training: {path}. "
            "Use the bundled NPSC checkpoint."
        )
    if ckpt.get("wm_cfg", {}).get("scheme") != WATERMARK_SCHEME:
        manifest = json.loads((DEFAULT_CHECKPOINT.parent / "manifest.json").read_text(encoding="utf-8"))
        if (hashlib.sha256(path.read_bytes()).hexdigest() != manifest["sha256"] or
                ckpt.get("wm_cfg", {}).get("scheme") != manifest["stored_watermark_scheme"]):
            raise RuntimeError("Checkpoint is not the verified bundled model and uses an unsupported schema.")
    else:
        require_watermark_scheme(ckpt.get("wm_cfg", {}), f"Checkpoint {path}")
    ldpc_cfg, wm_cfg, ch_cfg, model_cfg, fusion_cfg = load_configs_from_checkpoint(ckpt)
    model = build_model_from_configs(ldpc_cfg, ch_cfg, model_cfg, device)
    model.load_state_dict(ckpt["model_state"], strict=True)
    model.eval()
    return ckpt, model, ldpc_cfg, wm_cfg, ch_cfg, model_cfg, fusion_cfg
