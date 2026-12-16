"""Portable inference configuration loading without importing PyTorch."""
from dataclasses import fields
import json
from pathlib import Path
from config import ChannelConfig, FusionConfig, LDPCConfig, ModelConfig, WatermarkConfig, require_watermark_scheme

DEFAULT_CONFIG = Path(__file__).parent / "configs" / "default.json"
GROUPS = {"ldpc_cfg": LDPCConfig, "wm_cfg": WatermarkConfig, "ch_cfg": ChannelConfig,
          "fusion_cfg": FusionConfig, "model_cfg": ModelConfig}


def load_settings(path=None):
    raw = json.loads(Path(path or DEFAULT_CONFIG).read_text(encoding="utf-8-sig"))
    if set(raw) - set(GROUPS):
        raise ValueError(f"Unknown configuration groups: {sorted(set(raw)-set(GROUPS))}")
    result = {}
    for name, cls in GROUPS.items():
        values = raw.get(name, {})
        extra = set(values) - {f.name for f in fields(cls)}
        if extra:
            raise ValueError(f"Unknown fields in {name}: {sorted(extra)}")
        result[name] = cls(**values)
    validate_settings(result)
    return result


def validate_settings(cfg):
    ldpc, wm, ch, model = (cfg[k] for k in ["ldpc_cfg", "wm_cfg", "ch_cfg", "model_cfg"])
    if ldpc.k_payload < 2 or ldpc.parity_bits < 2:
        raise ValueError("LDPC requires at least two information bits and two checks.")
    if not 0 <= wm.header_bits < ldpc.k_payload:
        raise ValueError("header_bits must leave at least one user bit.")
    require_watermark_scheme({"scheme": wm.scheme}, "Configuration")
    if wm.q < 0 or wm.header_salt_len < 0 or wm.feedback_strength < 1:
        raise ValueError("Invalid watermark parameters.")
    if not (0 <= ch.p_ins < 1 and 0 <= ch.p_del < 1 and 0 <= ch.p_sub <= 1):
        raise ValueError("Invalid IDS probabilities.")
    if model.num_heads < 1 or model.d_model % model.num_heads or model.d_model % 2:
        raise ValueError("d_model must be even and divisible by positive num_heads.")
    if model.conv_kernel < 1 or model.conv_kernel % 2 != 1:
        raise ValueError("conv_kernel must be a positive odd integer.")
    if min(model.max_read_len, model.num_layers, model.num_copies) < 1:
        raise ValueError("Lengths and counts must be positive.")
