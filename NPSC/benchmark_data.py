"""Read the grouped-read and clean-reference text files used by Experiment 1."""
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset

from codec import read_features
from watermark_code import BASE_TO_BITS


class ExistingReadDataset(Dataset):
    def __init__(self, reads_path, reference_path, max_read_len, code_length, copies=None, max_blocks=0):
        groups, current = [], []
        for raw in Path(reads_path).read_text(encoding="utf-8-sig").splitlines():
            line = raw.strip().upper()
            if line and set(line) == {"="}:
                if current:
                    groups.append(current)
                    current = []
            elif line:
                current.append(line)
        if current:
            groups.append(current)
        references = [x.strip().upper() for x in Path(reference_path).read_text(encoding="utf-8-sig").splitlines() if x.strip()]
        if not groups or len(groups) != len(references):
            raise ValueError("Read-cluster and reference counts must agree and be nonzero.")
        self.num_copies = copies or len(groups[0])
        if any(len(g) != self.num_copies for g in groups):
            raise ValueError("Every cluster must have the requested copy count.")
        if any(len(x) != code_length or set(x) - set("ACGT") for x in references):
            raise ValueError("References must be clean A/C/G/T strands of the checkpoint code length.")
        count = min(len(groups), max_blocks) if max_blocks else len(groups)
        self.groups, self.references = groups[:count], references[:count]
        self.max_read_len = max_read_len

    def __len__(self):
        return len(self.groups)

    def __getitem__(self, idx):
        feat, mask = read_features(self.groups[idx], self.max_read_len)
        target = np.array([BASE_TO_BITS[b][1] for b in self.references[idx]], dtype=np.int64)
        return {"input_feat": torch.from_numpy(feat), "input_mask": torch.from_numpy(mask),
                "codeword_bits": torch.from_numpy(target)}
