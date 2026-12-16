from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass
class LDPCCode:
    H: np.ndarray  # shape (m, n)
    A: np.ndarray  # shape (m, k)
    k: int
    n: int

    def encode(self, payload_bits: np.ndarray) -> np.ndarray:
        payload_bits = np.asarray(payload_bits, dtype=np.uint8).reshape(-1)
        if payload_bits.size != self.k:
            raise ValueError(f"Expected payload length {self.k}, got {payload_bits.size}")
        parity = (self.A @ payload_bits) % 2
        codeword = np.concatenate([payload_bits, parity.astype(np.uint8)])
        syndrome = (self.H @ codeword) % 2
        if np.any(syndrome):
            raise RuntimeError("Encoded codeword does not satisfy parity checks")
        return codeword.astype(np.uint8)


def make_systematic_ldpc(k: int, m: int, density: float = 0.18, seed: int = 0) -> LDPCCode:
    rng = np.random.default_rng(seed)
    A = (rng.random((m, k)) < density).astype(np.uint8)

    # Ensure every payload bit participates in at least two checks.
    for j in range(k):
        col_w = int(A[:, j].sum())
        while col_w < 2:
            i = int(rng.integers(0, m))
            A[i, j] = 1
            col_w = int(A[:, j].sum())

    # Ensure every check touches at least two payload bits.
    for i in range(m):
        row_w = int(A[i].sum())
        while row_w < 2:
            j = int(rng.integers(0, k))
            A[i, j] = 1
            row_w = int(A[i].sum())

    H = np.concatenate([A, np.eye(m, dtype=np.uint8)], axis=1)
    return LDPCCode(H=H, A=A, k=k, n=k + m)


def bp_decode_llr(H: np.ndarray, llr: np.ndarray, max_iter: int = 50) -> tuple[np.ndarray, bool, np.ndarray]:
    """Min-sum belief propagation on an LDPC Tanner graph.

    Args:
        H: Parity check matrix of shape (m, n)
        llr: Channel LLRs, positive means bit 0 is more likely.
        max_iter: Number of BP iterations.

    Returns:
        hard_bits, success, posterior_llr
    """
    H = np.asarray(H, dtype=np.uint8)
    llr = np.asarray(llr, dtype=np.float64).reshape(-1)
    m, n = H.shape
    if llr.size != n:
        raise ValueError(f"Expected {n} LLR values, got {llr.size}")

    checks_for_var = [np.flatnonzero(H[:, j]).tolist() for j in range(n)]
    vars_for_check = [np.flatnonzero(H[i]).tolist() for i in range(m)]

    v_to_c = {}
    c_to_v = {}
    for j in range(n):
        for i in checks_for_var[j]:
            v_to_c[(i, j)] = llr[j]
            c_to_v[(i, j)] = 0.0

    posterior = llr.copy()
    for _ in range(max_iter):
        # Check to variable update (normalized min-sum).
        for i in range(m):
            vars_i = vars_for_check[i]
            for j in vars_i:
                incoming = [v_to_c[(i, k)] for k in vars_i if k != j]
                if not incoming:
                    c_to_v[(i, j)] = 0.0
                    continue
                sign = np.prod(np.sign(incoming))
                mag = np.min(np.abs(incoming)) * 0.8
                c_to_v[(i, j)] = sign * mag

        posterior = llr.copy()
        # Variable to check update.
        for j in range(n):
            checks_j = checks_for_var[j]
            total = llr[j] + sum(c_to_v[(i, j)] for i in checks_j)
            posterior[j] = total
            for i in checks_j:
                v_to_c[(i, j)] = total - c_to_v[(i, j)]

        hard = (posterior < 0).astype(np.uint8)
        syndrome = (H @ hard) % 2
        if not np.any(syndrome):
            return hard, True, posterior

    hard = (posterior < 0).astype(np.uint8)
    syndrome = (H @ hard) % 2
    return hard, not np.any(syndrome), posterior
