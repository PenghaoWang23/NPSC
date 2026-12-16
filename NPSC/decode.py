from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from ldpc import bp_decode_llr
from watermark_code import base_probs_to_data_llr, generate_watermark, sharpen_base_probs_with_watermark

def logits_to_base_probs(base_logits: torch.Tensor) -> np.ndarray:
    probs = F.softmax(base_logits, dim=-1)
    return probs.detach().cpu().numpy()

def logits_to_drift_probs(drift_logits: torch.Tensor) -> np.ndarray:
    probs = F.softmax(drift_logits, dim=-1)
    return probs.detach().cpu().numpy()


def fused_base_logits_to_codeword_llr(base_logits: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
    fused_base_probs = F.softmax(base_logits, dim=-1).detach().cpu().numpy()
    if fused_base_probs.ndim != 2 or fused_base_probs.shape[-1] != 4:
        raise ValueError(f"Expected fused base logits -> [N,4], got {fused_base_probs.shape}")
    fused_llr = base_probs_to_data_llr(fused_base_probs)
    return fused_llr, fused_base_probs

def drift_weighted_smooth_base_probs_per_copy(
    base_probs_per_copy: np.ndarray,
    drift_probs_per_copy: np.ndarray,
    max_drift: int,
    eps: float = 1e-8,
) -> np.ndarray:
    """
    base_probs_per_copy: [R, N, 4]
    drift_probs_per_copy: [R, N, 2*D+1]
    return: [R, N, 4]
    """
    base_probs_per_copy = np.asarray(base_probs_per_copy, dtype=np.float64)
    drift_probs_per_copy = np.asarray(drift_probs_per_copy, dtype=np.float64)
    if base_probs_per_copy.ndim != 3:
        raise ValueError(f"Expected base_probs_per_copy [R,N,4], got {base_probs_per_copy.shape}")
    if drift_probs_per_copy.ndim != 3:
        raise ValueError(f"Expected drift_probs_per_copy [R,N,K], got {drift_probs_per_copy.shape}")

    r_copies, n_pos, c = base_probs_per_copy.shape
    k = drift_probs_per_copy.shape[-1]
    if c != 4 or k != 2 * max_drift + 1:
        raise ValueError("Shape mismatch in drift_weighted_smooth_base_probs_per_copy")

    out = np.zeros_like(base_probs_per_copy, dtype=np.float64)
    offsets = np.arange(-max_drift, max_drift + 1, dtype=np.int64)
    for r in range(r_copies):
        for i in range(n_pos):
            acc = np.zeros(4, dtype=np.float64)
            z = 0.0
            for k_idx, delta in enumerate(offsets):
                j = i + int(delta)
                if 0 <= j < n_pos:
                    w = drift_probs_per_copy[r, i, k_idx]
                    acc += w * base_probs_per_copy[r, j]
                    z += w
            if z > eps:
                out[r, i] = acc / z
            else:
                out[r, i] = base_probs_per_copy[r, i]
    out /= np.clip(out.sum(axis=-1, keepdims=True), eps, None)
    return out

def fuse_copy_posteriors(
    gathered_base_probs_per_copy: np.ndarray,
    mode: str = "mean",
    eps: float = 1e-8,
    temperature: float = 2.0,
    agreement_strength: float = 1.0,
    global_strength: float = 0.5,
    top_k: int | None = None,
    return_weights: bool = False,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """
    Fuse per-copy gathered base posterior into one global posterior.

    Parameters
    ----------
    gathered_base_probs_per_copy : [R, N, 4]
        Per-copy posterior after drift gathering/smoothing.
    mode : str
        "mean", "conf_mean", or "pos_weighted"
    temperature : float
        Sharpen the per-position fusion weights. Higher => more selective.
    agreement_strength : float
        How much to reward copies that agree with the consensus at each position.
    global_strength : float
        How much to incorporate each copy's global quality.
    top_k : int | None
        If set, keep only the top_k copies per position before fusion.
    return_weights : bool
        Whether to also return per-copy per-position fusion weights [R, N].

    Returns
    -------
    fused : [N, 4]
        Fused posterior over DNA bases for each design position.
    weights : [R, N], optional
        Returned when return_weights=True.
    """
    gathered_base_probs_per_copy = np.asarray(gathered_base_probs_per_copy, dtype=np.float64)
    if gathered_base_probs_per_copy.ndim != 3:
        raise ValueError(f"Expected [R,N,4], got {gathered_base_probs_per_copy.shape}")

    R, N, C = gathered_base_probs_per_copy.shape
    if C != 4:
        raise ValueError(f"Expected last dim = 4, got {C}")

    probs = np.clip(gathered_base_probs_per_copy, eps, 1.0)
    probs /= np.clip(probs.sum(axis=-1, keepdims=True), eps, None)

    if mode == "mean":
        weights = np.full((R, N), 1.0 / max(1, R), dtype=np.float64)
        fused = probs.mean(axis=0)

    elif mode == "conf_mean":
        weights = probs.max(axis=-1)
        weights = weights / np.clip(weights.sum(axis=0, keepdims=True), eps, None)
        fused = (probs * weights[:, :, None]).sum(axis=0)

    elif mode == "pos_weighted":
        peak_conf = probs.max(axis=-1)

        entropy = -np.sum(probs * np.log(probs), axis=-1)
        entropy_norm = entropy / np.log(4.0)
        entropy_conf = 1.0 - entropy_norm

        local_conf = 0.5 * peak_conf + 0.5 * entropy_conf

        rough_consensus = probs.mean(axis=0, keepdims=True)
        agreement = np.sum(probs * rough_consensus, axis=-1)

        global_peak = peak_conf.mean(axis=1)
        global_entropy = entropy_conf.mean(axis=1)
        global_quality = 0.5 * global_peak + 0.5 * global_entropy
        global_quality = global_quality / np.clip(global_quality.mean(), eps, None)

        score = (
            np.log(np.clip(local_conf, eps, None))
            + agreement_strength * np.log(np.clip(agreement, eps, None))
            + global_strength * np.log(np.clip(global_quality[:, None], eps, None))
        )

        if top_k is not None:
            if not (1 <= int(top_k) <= R):
                raise ValueError(f"top_k must satisfy 1 <= top_k <= R={R}, got {top_k}")
            if int(top_k) < R:
                keep_mask = np.zeros((R, N), dtype=bool)
                top_idx = np.argpartition(score, kth=R - int(top_k), axis=0)[-int(top_k):, :]
                cols = np.arange(N)[None, :]
                keep_mask[top_idx, cols] = True
                score = np.where(keep_mask, score, -1e30)

        score = temperature * score
        score = score - np.max(score, axis=0, keepdims=True)
        weights = np.exp(score)
        weights /= np.clip(weights.sum(axis=0, keepdims=True), eps, None)

        fused = np.sum(probs * weights[:, :, None], axis=0)

    else:
        raise ValueError(f"Unknown posterior fusion mode: {mode}")

    fused /= np.clip(fused.sum(axis=-1, keepdims=True), eps, None)
    if return_weights:
        return fused, weights
    return fused

def per_copy_logits_to_fused_codeword_llr(
    base_logits_per_copy: torch.Tensor,
    drift_logits_per_copy: torch.Tensor | None = None,
    max_drift: int | None = None,
    posterior_fusion: str = "pos_weighted",
    fusion_temperature: float = 2.0,
    fusion_agreement_strength: float = 1.0,
    fusion_global_strength: float = 0.5,
    fusion_top_k: int | None = None,
    return_weights: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Returns:
        fused_llr: [N]
        fused_base_probs: [N, 4]
        gathered_base_probs_per_copy: [R, N, 4]
        fusion_weights: [R, N]  (optional, when return_weights=True)
    """
    base_probs_per_copy = logits_to_base_probs(base_logits_per_copy)
    if base_probs_per_copy.ndim != 3:
        raise ValueError(f"Expected base_logits_per_copy -> [R,N,4], got {base_probs_per_copy.shape}")

    if drift_logits_per_copy is None:
        gathered_base_probs_per_copy = base_probs_per_copy
    else:
        if max_drift is None:
            raise ValueError("max_drift must be provided when drift_logits_per_copy is not None")
        drift_probs_per_copy = logits_to_drift_probs(drift_logits_per_copy)
        gathered_base_probs_per_copy = drift_weighted_smooth_base_probs_per_copy(
            base_probs_per_copy=base_probs_per_copy,
            drift_probs_per_copy=drift_probs_per_copy,
            max_drift=max_drift,
        )

    if return_weights:
        fused_base_probs, fusion_weights = fuse_copy_posteriors(
            gathered_base_probs_per_copy,
            mode=posterior_fusion,
            temperature=fusion_temperature,
            agreement_strength=fusion_agreement_strength,
            global_strength=fusion_global_strength,
            top_k=fusion_top_k,
            return_weights=True,
        )
    else:
        fused_base_probs = fuse_copy_posteriors(
            gathered_base_probs_per_copy,
            mode=posterior_fusion,
            temperature=fusion_temperature,
            agreement_strength=fusion_agreement_strength,
            global_strength=fusion_global_strength,
            top_k=fusion_top_k,
            return_weights=False,
        )
        fusion_weights = None

    fused_llr = base_probs_to_data_llr(fused_base_probs)
    if return_weights:
        return fused_llr, fused_base_probs, gathered_base_probs_per_copy, fusion_weights
    return fused_llr, fused_base_probs, gathered_base_probs_per_copy

def iterative_soft_decode_codeword(
    H: np.ndarray,
    base_logits_per_copy: torch.Tensor,
    global_seed: int,
    q: int,
    r: int,
    header_salt_len: int,
    header_bits: int = 16,
    drift_logits_per_copy: torch.Tensor | None = None,
    max_drift: int | None = None,
    feedback_strength: float = 4096.0,
    bp_iter_1: int = 20,
    bp_iter_2: int = 40,
    posterior_fusion: str = "pos_weighted",
    fusion_temperature: float = 2.0,
    fusion_agreement_strength: float = 1.0,
    fusion_global_strength: float = 0.5,
    fusion_top_k: int | None = None,
    return_stage1_weights: bool = False,
    fused_base_logits: torch.Tensor | None = None,
    use_simple_fused_backend: bool = False,
) -> dict[str, np.ndarray | bool | int]:
    if use_simple_fused_backend:
        if fused_base_logits is None:
            raise ValueError("fused_base_logits must be provided when use_simple_fused_backend=True")
        llr_stage1, fused_base_probs_stage1 = fused_base_logits_to_codeword_llr(fused_base_logits)
        gathered_base_probs_per_copy_stage1 = logits_to_base_probs(base_logits_per_copy)
        fusion_weights_stage1 = None
    elif return_stage1_weights:
        llr_stage1, fused_base_probs_stage1, gathered_base_probs_per_copy_stage1, fusion_weights_stage1 = per_copy_logits_to_fused_codeword_llr(
            base_logits_per_copy=base_logits_per_copy,
            drift_logits_per_copy=drift_logits_per_copy,
            max_drift=max_drift,
            posterior_fusion=posterior_fusion,
            fusion_temperature=fusion_temperature,
            fusion_agreement_strength=fusion_agreement_strength,
            fusion_global_strength=fusion_global_strength,
            fusion_top_k=fusion_top_k,
            return_weights=True,
        )
    else:
        llr_stage1, fused_base_probs_stage1, gathered_base_probs_per_copy_stage1 = per_copy_logits_to_fused_codeword_llr(
            base_logits_per_copy=base_logits_per_copy,
            drift_logits_per_copy=drift_logits_per_copy,
            max_drift=max_drift,
            posterior_fusion=posterior_fusion,
            fusion_temperature=fusion_temperature,
            fusion_agreement_strength=fusion_agreement_strength,
            fusion_global_strength=fusion_global_strength,
            fusion_top_k=fusion_top_k,
            return_weights=False,
        )
        fusion_weights_stage1 = None

    stage1_bits, stage1_success, stage1_post = bp_decode_llr(H, llr_stage1, max_iter=bp_iter_1)

    est_watermark = generate_watermark(
        stage1_bits.astype(np.uint8),
        global_seed=global_seed,
        q=q,
        r=r,
        header_salt_len=header_salt_len,
    )

    fully_refined_base_probs_stage2 = sharpen_base_probs_with_watermark(
        fused_base_probs_stage1,
        est_watermark,
        strength=feedback_strength,
    )
    refined_fused_base_probs_stage2 = fully_refined_base_probs_stage2
    llr_stage2 = base_probs_to_data_llr(refined_fused_base_probs_stage2)
    stage2_bits, stage2_success, stage2_post = bp_decode_llr(H, llr_stage2, max_iter=bp_iter_2)

    out = {
        "llr_stage1": llr_stage1,
        "stage1_bits": stage1_bits,
        "stage1_success": stage1_success,
        "stage1_posterior": stage1_post,
        "gathered_base_probs_per_copy_stage1": gathered_base_probs_per_copy_stage1,
        "fused_base_probs_stage1": fused_base_probs_stage1,
        "estimated_watermark": est_watermark,
        "refined_fused_base_probs_stage2": refined_fused_base_probs_stage2,
        "llr_stage2": llr_stage2,
        "stage2_bits": stage2_bits,
        "stage2_success": stage2_success,
        "stage2_posterior": stage2_post,
    }
    if fusion_weights_stage1 is not None:
        out["fusion_weights_stage1"] = fusion_weights_stage1
    return out
