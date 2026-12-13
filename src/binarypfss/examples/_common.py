"""Helpers shared by the packaged examples."""

from __future__ import annotations

import numpy as np


def save_field_lines(path, lines) -> None:
    """Store a list of field lines (arrays of shape (N, 3)) as ``.npz``."""
    flat = []
    offsets = [0]
    for line in lines:
        array = np.asarray(line, dtype=float)
        flat.append(array)
        offsets.append(offsets[-1] + array.shape[0])
    np.savez_compressed(
        path,
        points=np.vstack(flat) if flat else np.zeros((0, 3)),
        offsets=np.asarray(offsets, dtype=np.int64),
    )
