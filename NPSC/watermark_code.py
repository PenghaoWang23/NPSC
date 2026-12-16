from __future__ import annotations

import hashlib
import numpy as np

BASES = np.array(["A", "C", "G", "T"])
BASE_TO_IDX = {b: i for i, b in enumerate(BASES.tolist())}
IDX_TO_BASE = {i: b for b, i in BASE_TO_IDX.items()}
BASE_TO_BITS = {
    "A": (0, 0),
    "C": (0, 1),
    "G": (1, 0),
    "T": (1, 1),
}


def int_to_bits(value: int, num_bits: int) -> np.ndarray:
    return np.array([(value >> i) & 1 for i in range(num_bits - 1, -1, -1)], dtype=np.uint8)


def _hash_bit(global_seed: int, pos_mod: int, salt: int) -> int:
    """Generate a shared watermark bit with its ID field fixed to zero."""
    text = f"{global_seed}|0|{pos_mod}|{salt}"
    digest = hashlib.blake2b(text.encode("utf-8"), digest_size=8).digest()
    return digest[0] & 1


def generate_watermark(
    codeword_bits: np.ndarray,
    global_seed: int,
    q: int,
    r: int,
    header_salt_len: int,
) -> np.ndarray:
    """Generate a deterministic watermark shared by every block.

    ``codeword_bits`` determines only the output length. The watermark itself
    depends on the global seed, position, and optional header salt. The
    serialized ID field is always zero and cannot be overridden by callers.
    ``r`` is retained for configuration compatibility.
    """
    codeword_bits = np.asarray(codeword_bits, dtype=np.uint8).reshape(-1)
    n = codeword_bits.size
    w = np.zeros(n, dtype=np.uint8)
    period = 2 ** int(q)
    for i in range(n):
        salt = (0x9E3779B1 ^ i) if i < header_salt_len else 0
        w[i] = _hash_bit(global_seed, i % period, salt)
    return w


def map_bits_to_dna(data_bits: np.ndarray, watermark_bits: np.ndarray) -> str:
    data_bits = np.asarray(data_bits, dtype=np.uint8).reshape(-1)
    watermark_bits = np.asarray(watermark_bits, dtype=np.uint8).reshape(-1)
    if data_bits.size != watermark_bits.size:
        raise ValueError("data_bits and watermark_bits must have the same length")
    symbols = []
    for w, c in zip(watermark_bits.tolist(), data_bits.tolist()):
        idx = (int(w) << 1) | int(c)
        symbols.append(BASES[idx])
    return ''.join(symbols)


def dna_to_indices(seq: str) -> np.ndarray:
    return np.array([BASE_TO_IDX[b] for b in seq], dtype=np.int64)


def one_hot_dna(seq: str) -> np.ndarray:
    idx = dna_to_indices(seq)
    out = np.zeros((len(seq), 4), dtype=np.float32)
    out[np.arange(len(seq)), idx] = 1.0
    return out


def base_probs_to_data_llr(base_probs: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    base_probs = np.asarray(base_probs, dtype=np.float64)
    p0 = base_probs[:, 0] + base_probs[:, 2]
    p1 = base_probs[:, 1] + base_probs[:, 3]
    return np.log((p0 + eps) / (p1 + eps))


def sharpen_base_probs_with_watermark(base_probs: np.ndarray, watermark_bits: np.ndarray, strength: float = 8.0, eps: float = 1e-8) -> np.ndarray:
    """Reweight base probabilities using an expected watermark sequence.

    If w_i=0, only A/C are consistent. If w_i=1, only G/T are consistent.
    strength is a multiplicative ratio between consistent and inconsistent bases.
    """
    base_probs = np.asarray(base_probs, dtype=np.float64)
    watermark_bits = np.asarray(watermark_bits, dtype=np.uint8).reshape(-1)
    if base_probs.shape[0] != watermark_bits.size:
        raise ValueError("base_probs length and watermark_bits length must match")
    out = base_probs.copy()
    consistent = np.ones_like(out)
    for i, w in enumerate(watermark_bits.tolist()):
        if int(w) == 0:
            consistent[i, 2:] = 1.0 / strength
        else:
            consistent[i, :2] = 1.0 / strength
    out *= consistent
    out /= np.clip(out.sum(axis=1, keepdims=True), eps, None)
    return out
