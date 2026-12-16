from dataclasses import dataclass


WATERMARK_SCHEME = "seed_position_salt_fixed0_v1"


def require_watermark_scheme(wm_cfg_data: dict, source: str) -> None:
    scheme = wm_cfg_data.get("scheme")
    if scheme != WATERMARK_SCHEME:
        raise RuntimeError(
            f"{source} uses watermark scheme {scheme!r}, but the current code requires "
            f"{WATERMARK_SCHEME!r}. Use matching encoding and checkpoint configurations."
        )


@dataclass
class LDPCConfig:
    k_payload: int = 64
    parity_bits: int = 32
    seed: int = 7

    @property
    def n_code(self) -> int:
        return self.k_payload + self.parity_bits


@dataclass
class WatermarkConfig:
    scheme: str = WATERMARK_SCHEME
    global_seed: int = 12345
    q: int = 7
    r: int = 0
    header_salt_len: int = 16
    header_bits: int = 16
    header_weight: float = 2.0
    feedback_strength: float = 4096.0


@dataclass
class ChannelConfig:
    p_ins: float = 0.01
    p_del: float = 0.01
    p_sub: float = 0.01
    max_drift: int = 8


@dataclass
class FusionConfig:
    use_simple_fused_backend: bool = True
    posterior_fusion: str = "mean"
    fusion_temperature: float = 2.0
    fusion_agreement_strength: float = 1.0
    fusion_global_strength: float = 0.5
    fusion_top_k: int | None = None


@dataclass
class ModelConfig:
    d_model: int = 128
    num_layers: int = 4
    num_heads: int = 4
    ff_mult: int = 4
    conv_kernel: int = 15
    dropout: float = 0.1
    max_read_len: int = 160
    num_copies: int = 8
