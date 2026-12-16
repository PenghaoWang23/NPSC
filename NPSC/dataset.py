from __future__ import annotations

from dataclasses import dataclass
from typing import Dict
import numpy as np
import torch
from torch.utils.data import Dataset

from channel import ids_channel
from config import ChannelConfig, LDPCConfig, WatermarkConfig
from ldpc import make_systematic_ldpc
from watermark_code import BASE_TO_IDX, generate_watermark, int_to_bits, map_bits_to_dna, one_hot_dna


@dataclass
class Sample:
    input_feat: np.ndarray
    input_mask: np.ndarray
    base_target: np.ndarray
    base_valid: np.ndarray
    codeword_bits: np.ndarray
    payload_bits: np.ndarray
    header_bits: np.ndarray
    clean_seq: str
    noisy_seq_list: list[str]
    header_id: int


class DNAWatermarkDataset(Dataset):
    def __init__(
        self,
        num_samples: int,
        ldpc_cfg: LDPCConfig,
        wm_cfg: WatermarkConfig,
        ch_cfg: ChannelConfig,
        max_read_len: int,
        num_copies: int = 8,
        seed: int = 0,
    ) -> None:
        self.num_samples = num_samples
        self.ldpc_cfg = ldpc_cfg
        self.wm_cfg = wm_cfg
        self.ch_cfg = ch_cfg
        self.max_read_len = max_read_len
        self.num_copies = num_copies
        self.seed = int(seed)
        self.ldpc = make_systematic_ldpc(ldpc_cfg.k_payload, ldpc_cfg.parity_bits, seed=ldpc_cfg.seed)
        self.design_len = self.ldpc.n
        if wm_cfg.header_bits > ldpc_cfg.k_payload:
            raise ValueError("header_bits must be <= k_payload for systematic header protection")

    def __len__(self) -> int:
        return self.num_samples

    def _rng_for_idx(self, idx: int) -> np.random.Generator:
        return np.random.default_rng(self.seed + int(idx))

    def _build_payload(self, header_id: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
        payload = rng.integers(0, 2, size=self.ldpc_cfg.k_payload, dtype=np.uint8)
        header = int_to_bits(header_id % (2 ** self.wm_cfg.header_bits), self.wm_cfg.header_bits)
        payload[: self.wm_cfg.header_bits] = header
        return payload, header

    def _encode_copy(self, noisy_seq: str) -> tuple[np.ndarray, np.ndarray]:
        one_hot = one_hot_dna(noisy_seq)
        L = min(one_hot.shape[0], self.max_read_len)
        feat = np.zeros((self.max_read_len, 5), dtype=np.float32)
        feat[:L, :4] = one_hot[:L]
        if L > 0:
            feat[:L, 4] = np.arange(L, dtype=np.float32) / max(1.0, float(self.max_read_len - 1))
        input_mask = np.zeros(self.max_read_len, dtype=np.bool_)
        input_mask[:L] = True
        return feat, input_mask

    def _build_item(self, idx: int) -> Sample:
        rng = self._rng_for_idx(idx)
        header_id = idx
        payload, header = self._build_payload(header_id, rng)
        codeword = self.ldpc.encode(payload)
        watermark = generate_watermark(
            codeword,
            global_seed=self.wm_cfg.global_seed,
            q=self.wm_cfg.q,
            r=self.wm_cfg.r,
            header_salt_len=self.wm_cfg.header_salt_len,
        )
        clean_seq = map_bits_to_dna(codeword, watermark)

        input_feat = np.zeros((self.num_copies, self.max_read_len, 5), dtype=np.float32)
        input_mask = np.zeros((self.num_copies, self.max_read_len), dtype=np.bool_)
        base_valid = np.zeros((self.num_copies, self.design_len), dtype=np.float32)
        noisy_seq_list: list[str] = []

        for copy_idx in range(self.num_copies):
            trace = ids_channel(
                clean_seq,
                p_ins=self.ch_cfg.p_ins,
                p_del=self.ch_cfg.p_del,
                p_sub=self.ch_cfg.p_sub,
                rng=rng,
            )
            noisy_seq = trace.noisy_seq
            noisy_seq_list.append(noisy_seq)
            feat, mask = self._encode_copy(noisy_seq)
            input_feat[copy_idx] = feat
            input_mask[copy_idx] = mask
            base_valid[copy_idx] = (trace.align_pos >= 0).astype(np.float32)

        base_target = np.array([BASE_TO_IDX[b] for b in clean_seq], dtype=np.int64)

        return Sample(
            input_feat=input_feat,
            input_mask=input_mask,
            base_target=base_target,
            base_valid=base_valid,
            codeword_bits=codeword.astype(np.int64),
            payload_bits=payload.astype(np.int64),
            header_bits=header.astype(np.int64),
            clean_seq=clean_seq,
            noisy_seq_list=noisy_seq_list,
            header_id=header_id,
        )

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        s = self._build_item(idx)
        return {
            "input_feat": torch.tensor(s.input_feat, dtype=torch.float32),
            "input_mask": torch.tensor(s.input_mask, dtype=torch.bool),
            "base_target": torch.tensor(s.base_target, dtype=torch.long),
            "base_valid": torch.tensor(s.base_valid, dtype=torch.float32),
            "codeword_bits": torch.tensor(s.codeword_bits, dtype=torch.long),
            "payload_bits": torch.tensor(s.payload_bits, dtype=torch.long),
            "header_bits": torch.tensor(s.header_bits, dtype=torch.long),
            "header_id": torch.tensor(s.header_id, dtype=torch.long),
        }
