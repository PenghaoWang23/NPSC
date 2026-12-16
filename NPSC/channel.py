from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from watermark_code import BASES


@dataclass
class ChannelTrace:
    clean_seq: str
    noisy_seq: str
    align_pos: np.ndarray      # design-position -> observed index, -1 if deleted
    drift: np.ndarray          # observed_index - design_index, clipped later
    sub_mask: np.ndarray       # substitution occurred at design position
    del_mask: np.ndarray       # deletion occurred at design position
    ins_after: np.ndarray      # insertion occurred after design position


def mutate_base(base: str, rng: np.random.Generator) -> str:
    choices = [b for b in BASES.tolist() if b != base]
    return str(choices[int(rng.integers(0, len(choices)))])


def ids_channel(seq: str, p_ins: float, p_del: float, p_sub: float, rng: np.random.Generator) -> ChannelTrace:
    noisy = []
    n = len(seq)
    align_pos = np.full(n, -1, dtype=np.int64)
    drift = np.zeros(n, dtype=np.int64)
    sub_mask = np.zeros(n, dtype=np.uint8)
    del_mask = np.zeros(n, dtype=np.uint8)
    ins_after = np.zeros(n, dtype=np.uint8)

    obs_idx = 0
    for i, base in enumerate(seq):
        # Optional insertion before current base.
        while rng.random() < p_ins:
            noisy.append(str(BASES[int(rng.integers(0, 4))]))
            obs_idx += 1
            ins_after[i - 1 if i > 0 else 0] = 1

        if rng.random() < p_del:
            del_mask[i] = 1
            drift[i] = obs_idx - i
            continue

        out_base = base
        if rng.random() < p_sub:
            out_base = mutate_base(base, rng)
            sub_mask[i] = 1
        noisy.append(out_base)
        align_pos[i] = obs_idx
        drift[i] = obs_idx - i
        obs_idx += 1

    # Optional insertions after the last clean symbol.
    while rng.random() < p_ins:
        noisy.append(str(BASES[int(rng.integers(0, 4))]))
        obs_idx += 1
        ins_after[-1] = 1

    return ChannelTrace(
        clean_seq=seq,
        noisy_seq=''.join(noisy),
        align_pos=align_pos,
        drift=drift,
        sub_mask=sub_mask,
        del_mask=del_mask,
        ins_after=ins_after,
    )
