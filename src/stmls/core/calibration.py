"""Normalize and combine class probabilities in log space."""

from __future__ import annotations

import numpy as np

EPS = 1.0e-12


def normalize(values: np.ndarray) -> np.ndarray:
    probability = np.maximum(np.asarray(values, np.float64), EPS)
    probability /= probability.sum(axis=1, keepdims=True)
    return probability


def log_pool(
    geometry_probability: np.ndarray,
    expression_probability: np.ndarray,
    expression_weight: float,
) -> np.ndarray:
    """Pool neighborhood and expression probabilities with a weighted log mean."""
    rho = float(expression_weight)
    log_probability = (1.0 - rho) * np.log(
        np.maximum(np.asarray(geometry_probability), EPS)
    ) + rho * np.log(np.maximum(np.asarray(expression_probability), EPS))
    raw = np.exp(log_probability - log_probability.max(axis=1, keepdims=True))
    raw /= raw.sum(axis=1, keepdims=True)
    return raw
