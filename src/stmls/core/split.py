"""Split input cells into spatial blocks for classifier validation."""

from __future__ import annotations

import numpy as np


def robust_scale(values: np.ndarray) -> np.ndarray:
    """Use the interquartile range, falling back to the standard deviation."""

    values = np.asarray(values)
    q25, q75 = np.quantile(values, [0.25, 0.75], axis=0)
    scale = (q75 - q25).astype(np.float32)
    fallback = np.std(values, axis=0).astype(np.float32)
    return np.where(scale > 1.0e-6, scale, np.maximum(fallback, 1.0e-3)).astype(
        np.float32
    )


def spatial_split(
    coords: np.ndarray,
    slice_id: np.ndarray,
    eligible: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Split input points deterministically into 5 × 5 spatial blocks."""

    coords = np.asarray(coords, np.float64)
    slice_id = np.asarray(slice_id).astype(str)
    eligible = np.asarray(eligible, bool)
    if coords.ndim != 2 or coords.shape[1] < 2:
        raise ValueError("coordinates must contain at least x and y")
    if len(coords) != len(slice_id) or len(coords) != len(eligible):
        raise ValueError("spatial-split arrays must have equal length")
    validation = np.zeros(len(coords), dtype=bool)
    for slice_code, name in enumerate(sorted(np.unique(slice_id[eligible]))):
        rows = np.flatnonzero(eligible & (slice_id == name))
        if len(rows) == 0:
            continue
        x_edge = np.unique(np.quantile(coords[rows, 0], np.linspace(0.0, 1.0, 6)))
        y_edge = np.unique(np.quantile(coords[rows, 1], np.linspace(0.0, 1.0, 6)))
        x_bin = np.digitize(coords[rows, 0], x_edge[1:-1])
        y_bin = np.digitize(coords[rows, 1], y_edge[1:-1])
        validation[rows] = ((x_bin + 2 * y_bin + slice_code) % 5) == 0
    train = np.flatnonzero(eligible & ~validation).astype(np.int64)
    valid = np.flatnonzero(eligible & validation).astype(np.int64)
    if len(train) == 0 or len(valid) == 0:
        raise RuntimeError("spatial split produced an empty training or validation set")
    return train, valid
