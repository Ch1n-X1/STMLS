"""Estimate local boundary evidence for in-plane relaxation."""
from __future__ import annotations

import time
from typing import Any

import numpy as np
from scipy.spatial import cKDTree
from scipy.stats import rankdata


EPS = 1.0e-12
QUANTILES = [0.0, 0.5, 0.9, 0.95, 0.99, 1.0]


def _rank(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, np.float64)
    if len(values) <= 1:
        return np.zeros(len(values), np.float64)
    return (rankdata(values, method="average") - 1.0) / (len(values) - 1.0)


def _boundary_evidence(
    coords: np.ndarray, neighbors: int
) -> tuple[np.ndarray, dict[str, Any]]:
    """Return a scale-free union of global-envelope and local-edge evidence."""

    planar = np.asarray(coords, np.float64)[:, :2]
    center = np.median(planar, axis=0)
    scale = np.maximum(
        np.quantile(planar, 0.75, axis=0) - np.quantile(planar, 0.25, axis=0),
        EPS,
    )
    radial = np.linalg.norm((planar - center) / scale, axis=1)
    radial_rank = _rank(radial)

    width = min(int(neighbors) + 1, len(planar))
    if width <= 1:
        outwardness = np.zeros(len(planar), np.float64)
    else:
        neighbour = cKDTree(planar).query(planar, k=width, workers=-1)[1]
        neighbour = np.asarray(neighbour, np.int64)[:, 1:]
        vector = planar[neighbour] - planar[:, None, :]
        vector /= np.maximum(np.linalg.norm(vector, axis=2, keepdims=True), EPS)
        outwardness = np.linalg.norm(np.mean(vector, axis=1), axis=1)
    outwardness_rank = _rank(outwardness)
    evidence = np.maximum(radial_rank, outwardness_rank)
    return evidence, {
        "robust_radial_rank_quantiles": np.quantile(radial_rank, QUANTILES).tolist(),
        "local_outwardness_rank_quantiles": np.quantile(
            outwardness_rank, QUANTILES
        ).tolist(),
        "combined_boundary_evidence_quantiles": np.quantile(
            evidence, QUANTILES
        ).tolist(),
    }


def inplane_relaxation_field(
    coords: np.ndarray,
    side: np.ndarray,
    config: dict[str, Any],
) -> tuple[np.ndarray, dict[str, Any]]:
    """Compute an in-plane MLS relaxation coefficient for each input point.

    With base relaxation ``r0``, maximum boundary relaxation ``r1``, empirical
    boundary evidence ``b`` and onset quantile ``q``, the field is

        r_i = r0 + (r1-r0) [clip((b_i-q)/(1-q), 0, 1)]^p.

    Disabling boundary adaptation gives a constant relaxation of ``r0``.
    """

    started = time.perf_counter()
    coords = np.asarray(coords, np.float64)
    side = np.asarray(side).astype(str)
    base = float(config.get("inplane_convergence_relaxation", 0.0))
    enabled = bool(config.get("boundary_adaptive_relaxation", False))
    maximum = float(config.get("boundary_relaxation_maximum", base))
    onset = float(config.get("boundary_relaxation_quantile", 0.90))
    power = float(config.get("boundary_relaxation_power", 1.0))
    neighbors = int(config.get("boundary_relaxation_neighbors", 20))
    relaxation = np.full(len(coords), base, np.float64)
    evidence = np.zeros(len(coords), np.float64)
    side_audit: dict[str, Any] = {}
    if enabled and maximum > base:
        for name in np.unique(side):
            index = np.flatnonzero(side == name)
            current, audit = _boundary_evidence(coords[index], neighbors)
            evidence[index] = current
            activation = (
                np.clip((current - onset) / max(1.0 - onset, EPS), 0.0, 1.0) ** power
            )
            relaxation[index] = base + (maximum - base) * activation
            side_audit[str(name)] = {
                **audit,
                "row_count": int(len(index)),
                "active_fraction": float(np.mean(activation > 0.0)),
                "activation_quantiles": np.quantile(activation, QUANTILES).tolist(),
                "relaxation_quantiles": np.quantile(
                    relaxation[index], QUANTILES
                ).tolist(),
            }
    return relaxation, {
        "called": bool(enabled and maximum > base),
        "enabled": enabled,
        "base_relaxation": base,
        "maximum_relaxation": maximum,
        "onset_quantile": onset,
        "power": power,
        "neighbors": neighbors,
        "formula": "r0+(r1-r0)*clip((max(rank_radial,rank_outward)-q)/(1-q),0,1)^p",
        "relaxation_quantiles": np.quantile(relaxation, QUANTILES).tolist(),
        "boundary_evidence_quantiles": np.quantile(evidence, QUANTILES).tolist(),
        "side": side_audit,
        "seconds": time.perf_counter() - started,
    }
