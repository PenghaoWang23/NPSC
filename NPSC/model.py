from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class FeedForwardModule(nn.Module):
    def __init__(self, d_model: int, mult: int, dropout: float) -> None:
        super().__init__()
        hidden = d_model * mult
        self.net = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, hidden),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + 0.5 * self.net(x)


class ConvModule(nn.Module):
    def __init__(self, d_model: int, kernel_size: int, dropout: float) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.pointwise1 = nn.Conv1d(d_model, 2 * d_model, kernel_size=1)
        self.depthwise = nn.Conv1d(
            d_model,
            d_model,
            kernel_size=kernel_size,
            padding=kernel_size // 2,
            groups=d_model,
        )
        self.gn = nn.GroupNorm(1, d_model)
        self.pointwise2 = nn.Conv1d(d_model, d_model, kernel_size=1)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = self.norm(x)
        x = x.transpose(1, 2)
        x = self.pointwise1(x)
        x1, x2 = x.chunk(2, dim=1)
        x = x1 * torch.sigmoid(x2)
        x = self.depthwise(x)
        x = self.gn(x)
        x = F.silu(x)
        x = self.pointwise2(x)
        x = self.dropout(x)
        x = x.transpose(1, 2)
        return residual + x


class MHSA(nn.Module):
    def __init__(self, d_model: int, num_heads: int, dropout: float) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, num_heads, dropout=dropout, batch_first=True)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, key_padding_mask: torch.Tensor | None = None) -> torch.Tensor:
        residual = x
        x = self.norm(x)
        out, _ = self.attn(x, x, x, key_padding_mask=key_padding_mask, need_weights=False)
        out = self.dropout(out)
        return residual + out


class ConformerBlock(nn.Module):
    def __init__(self, d_model: int, num_heads: int, ff_mult: int, conv_kernel: int, dropout: float) -> None:
        super().__init__()
        self.ff1 = FeedForwardModule(d_model, ff_mult, dropout)
        self.mhsa = MHSA(d_model, num_heads, dropout)
        self.conv = ConvModule(d_model, conv_kernel, dropout)
        self.ff2 = FeedForwardModule(d_model, ff_mult, dropout)
        self.final_norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor, key_padding_mask: torch.Tensor | None = None) -> torch.Tensor:
        x = self.ff1(x)
        x = self.mhsa(x, key_padding_mask=key_padding_mask)
        x = self.conv(x)
        x = self.ff2(x)
        return self.final_norm(x)


class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 512) -> None:
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, : x.size(1)]


class CrossCopyBlock(nn.Module):
    """Exchange information across copies at the same design position."""

    def __init__(self, d_model: int, num_heads: int, ff_mult: int, dropout: float) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, num_heads, dropout=dropout, batch_first=True)
        self.dropout = nn.Dropout(dropout)
        self.ff = FeedForwardModule(d_model, ff_mult, dropout)
        self.final_norm = nn.LayerNorm(d_model)

    def forward(self, z: torch.Tensor, copy_valid: torch.Tensor | None = None) -> torch.Tensor:
        # z: [B, R, N, D]
        bsz, num_copies, design_len, dim = z.shape
        x = z.permute(0, 2, 1, 3).reshape(bsz * design_len, num_copies, dim)
        residual = x
        x = self.norm(x)
        key_padding_mask = None
        if copy_valid is not None:
            mask = ~copy_valid.bool()  # [B, R]
            key_padding_mask = mask.unsqueeze(1).expand(bsz, design_len, num_copies).reshape(bsz * design_len, num_copies)
        out, _ = self.attn(x, x, x, key_padding_mask=key_padding_mask, need_weights=False)
        x = residual + self.dropout(out)
        x = self.ff(x)
        x = self.final_norm(x)
        x = x.reshape(bsz, design_len, num_copies, dim).permute(0, 2, 1, 3)
        return x


class WatermarkConformer(nn.Module):
    def __init__(
        self,
        input_dim: int,
        design_len: int,
        d_model: int = 128,
        num_layers: int = 4,
        num_heads: int = 4,
        ff_mult: int = 4,
        conv_kernel: int = 15,
        dropout: float = 0.1,
        max_read_len: int = 160,
        max_drift: int = 8,
    ) -> None:
        super().__init__()
        self.design_len = design_len
        self.max_drift = max_drift
        self.read_proj = nn.Linear(input_dim, d_model)
        self.read_pos = PositionalEncoding(d_model, max_len=max_read_len)
        self.blocks = nn.ModuleList([
            ConformerBlock(d_model, num_heads, ff_mult, conv_kernel, dropout)
            for _ in range(num_layers)
        ])
        self.design_queries = nn.Parameter(torch.randn(1, design_len, d_model) * 0.02)
        self.cross_attn = nn.MultiheadAttention(d_model, num_heads, dropout=dropout, batch_first=True)
        self.head_norm = nn.LayerNorm(d_model)
        self.cross_copy = CrossCopyBlock(d_model, num_heads, ff_mult, dropout)
        self.base_head = nn.Linear(d_model, 4)

    def forward(self, input_feat: torch.Tensor, input_mask: torch.Tensor) -> dict[str, torch.Tensor]:
        # input_feat: [B, R, T, C], input_mask: [B, R, T]
        if input_feat.dim() != 4 or input_mask.dim() != 3:
            raise ValueError("Expected input_feat [B, R, T, C] and input_mask [B, R, T]")
        batch_size, num_copies, time_steps, channels = input_feat.shape
        x = input_feat.reshape(batch_size * num_copies, time_steps, channels)
        mask = input_mask.reshape(batch_size * num_copies, time_steps)

        x = self.read_proj(x)
        x = self.read_pos(x)
        key_padding_mask = ~mask
        for block in self.blocks:
            x = block(x, key_padding_mask=key_padding_mask)

        q = self.design_queries.expand(batch_size * num_copies, -1, -1)
        aligned, attn = self.cross_attn(q, x, x, key_padding_mask=key_padding_mask, need_weights=True)
        z = self.head_norm(aligned)
        z = z.reshape(batch_size, num_copies, self.design_len, -1)
        attn = attn.reshape(batch_size, num_copies, self.design_len, time_steps)

        copy_valid = input_mask.any(dim=-1)  # [B, R]
        z = self.cross_copy(z, copy_valid=copy_valid)

        base_logits_per_copy = self.base_head(z)

        # Convenience fused outputs for metrics/debugging.
        base_probs_per_copy = F.softmax(base_logits_per_copy, dim=-1)
        copy_valid_f = copy_valid.float().unsqueeze(-1).unsqueeze(-1)
        fused_base_probs = (base_probs_per_copy * copy_valid_f).sum(dim=1) / copy_valid_f.sum(dim=1).clamp_min(1.0)
        base_logits_fused = torch.log(fused_base_probs.clamp_min(1e-8))
        attn_fused = (attn * copy_valid_f).sum(dim=1) / copy_valid_f.sum(dim=1).clamp_min(1.0)

        return {
            "base_logits_per_copy": base_logits_per_copy,
            "base_logits": base_logits_fused,
            "attn": attn_fused,
        }
