"""Encoding and inference utilities for pre-grouped DNA read clusters."""
import numpy as np

from ldpc import make_systematic_ldpc, bp_decode_llr
from watermark_code import (int_to_bits, generate_watermark, map_bits_to_dna,
                            one_hot_dna, sharpen_base_probs_with_watermark,
                            base_probs_to_data_llr)


def watermark_for_length(n, wm_cfg):
    return generate_watermark(np.zeros(n, dtype=np.uint8), wm_cfg.global_seed,
                              wm_cfg.q, wm_cfg.r, wm_cfg.header_salt_len)


def encode_bits(user_bits, header_id, ldpc_cfg, wm_cfg):
    bits = np.asarray(user_bits)
    user_len = ldpc_cfg.k_payload - wm_cfg.header_bits
    if bits.shape != (user_len,) or not np.isin(bits, [0, 1]).all():
        raise ValueError(f"Expected {user_len} binary user bits.")
    if not 0 <= header_id < 2 ** wm_cfg.header_bits:
        raise ValueError("Header ID is outside the configured bit range.")
    header = int_to_bits(header_id, wm_cfg.header_bits)
    information = np.concatenate([header, bits.astype(np.uint8)])
    code = make_systematic_ldpc(ldpc_cfg.k_payload, ldpc_cfg.parity_bits, seed=ldpc_cfg.seed)
    word = code.encode(information)
    watermark = watermark_for_length(code.n, wm_cfg)
    return {"header_id": header_id, "user_bits": bits.astype(int).tolist(),
            "codeword_bits": word.astype(int).tolist(), "dna": map_bits_to_dna(word, watermark)}


def read_features(reads, max_read_len):
    if not reads or any(not r or set(r) - set("ACGT") for r in reads):
        raise ValueError("Each cluster must contain nonempty uppercase A/C/G/T reads.")
    features = np.zeros((len(reads), max_read_len, 5), dtype=np.float32)
    mask = np.zeros((len(reads), max_read_len), dtype=bool)
    for i, read in enumerate(reads):
        length = min(len(read), max_read_len)
        features[i, :length, :4] = one_hot_dna(read[:length])
        features[i, :length, 4] = np.arange(length) / max(1, max_read_len - 1)
        mask[i, :length] = True
    return features, mask


def decode_posterior(probs, ldpc_cfg, wm_cfg, max_iter=40):
    probs = np.asarray(probs, dtype=np.float64)
    if probs.shape != (ldpc_cfg.n_code, 4) or not np.isfinite(probs).all():
        raise ValueError("Expected a finite [code_length,4] nucleotide posterior.")
    if np.any(probs < 0) or np.any(probs.sum(axis=-1) <= 0):
        raise ValueError("Posterior rows must have positive mass and nonnegative entries.")
    probs = probs / probs.sum(axis=-1, keepdims=True)
    code = make_systematic_ldpc(ldpc_cfg.k_payload, ldpc_cfg.parity_bits, seed=ldpc_cfg.seed)
    watermark = watermark_for_length(code.n, wm_cfg)
    conditioned = sharpen_base_probs_with_watermark(probs, watermark, wm_cfg.feedback_strength)
    llr = base_probs_to_data_llr(conditioned)
    word, success, _ = bp_decode_llr(code.H, llr, max_iter=max_iter)
    return {"codeword_bits": word.astype(int).tolist(),
            "header_bits": word[:wm_cfg.header_bits].astype(int).tolist(),
            "user_bits": word[wm_cfg.header_bits:ldpc_cfg.k_payload].astype(int).tolist(),
            "parity_check_satisfied": bool(success)}


def decode_reads(reads, model, device, ldpc_cfg, wm_cfg, model_cfg):
    import torch
    features, mask = read_features(reads, model_cfg.max_read_len)
    with torch.inference_mode():
        output = model(torch.from_numpy(features)[None].to(device),
                       torch.from_numpy(mask)[None].to(device))
        probs = output["base_logits"][0].softmax(dim=-1).cpu().numpy()
    return decode_posterior(probs, ldpc_cfg, wm_cfg)
