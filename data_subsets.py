"""Deterministic nested, class-stratified subsets of the fixed training split."""
import numpy as np


def select_fraction(rows, fraction, seed=42):
    if not 0 < fraction <= 1:
        raise ValueError('fraction must be in (0, 1]')
    if fraction == 1:
        return list(rows)
    rng = np.random.RandomState(seed)
    selected = set()
    for label in (0, 1):
        indices = np.array([i for i, row in enumerate(rows) if row['label'] == label])
        rng.shuffle(indices)
        count = max(1, int(round(len(indices) * fraction)))
        selected.update(indices[:count].tolist())
    return [row for i, row in enumerate(rows) if i in selected]
