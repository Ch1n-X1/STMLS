"""Reconcile warped points with the spatial support of the opposite section."""
from __future__ import annotations
import time
from typing import Any
import numpy as np
from scipy.spatial import cKDTree

EPS = 1e-12
QUANTILES = [0.0, 0.5, 0.9, 0.95, 0.99, 1.0]


def _spacing(coords: np.ndarray, side: np.ndarray, dimensions: int) -> float:
    values: list[np.ndarray] = []
    for name in np.unique(side):
        index = np.flatnonzero(side == name)
        if len(index) < 2:
            continue
        distance = cKDTree(coords[index, :dimensions]).query(
            coords[index, :dimensions], k=2, workers=-1
        )[0][:, 1]
        values.append(distance[np.isfinite(distance) & (distance > EPS)])
    available = np.concatenate(values) if values else np.empty(0, np.float64)
    if not len(available):
        raise RuntimeError("cannot estimate positive within-flank spacing")
    return float(np.median(available))


def _bounded_delta(delta: np.ndarray, cap: float) -> tuple[np.ndarray, int]:
    norm = np.linalg.norm(delta, axis=1)
    scale = np.minimum(1.0, float(cap) / np.maximum(norm, EPS))
    return (delta * scale[:, None], int(np.sum(norm > float(cap))))


def _opposite_xy_mls(
    query: np.ndarray, reference: np.ndarray, neighbors: int, batch_size: int
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Gaussian local-constant MLS of one opposite warped flank in XY."""
    query = np.asarray(query, np.float64)
    reference = np.asarray(reference, np.float64)
    width = min(int(neighbors), len(reference))
    if width < 1:
        raise RuntimeError("cross-flank envelope MLS requires a nonempty flank")
    tree = cKDTree(reference[:, :2])
    target = np.empty((len(query), 2), np.float64)
    nearest = np.empty(len(query), np.float64)
    bandwidth = np.empty(len(query), np.float64)
    effective = np.empty(len(query), np.float64)
    for start in range(0, len(query), int(batch_size)):
        stop = min(start + int(batch_size), len(query))
        (distance, local) = tree.query(query[start:stop, :2], k=width, workers=-1)
        if width == 1:
            distance = np.asarray(distance, np.float64)[:, None]
            local = np.asarray(local, np.int64)[:, None]
        else:
            distance = np.asarray(distance, np.float64)
            local = np.asarray(local, np.int64)
        local_bandwidth = np.maximum(distance[:, -1], EPS)
        weight = np.exp(-0.5 * (distance / local_bandwidth[:, None]) ** 2)
        total = np.maximum(weight.sum(axis=1), EPS)
        target[start:stop] = np.einsum(
            "nk,nkd->nd", weight / total[:, None], reference[local, :2], optimize=True
        )
        nearest[start:stop] = distance[:, 0]
        bandwidth[start:stop] = local_bandwidth
        effective[start:stop] = (
            total * total / np.maximum(np.sum(weight * weight, axis=1), EPS)
        )
    return (
        target,
        nearest,
        {
            "neighbors_requested": int(neighbors),
            "neighbors_effective": int(width),
            "bandwidth_quantiles": np.quantile(bandwidth, QUANTILES).tolist(),
            "effective_neighbors_quantiles": np.quantile(effective, QUANTILES).tolist(),
            "bounded_by_convex_weights": True,
        },
    )


def _stable_percentile_rank(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, np.float64)
    order = np.lexsort((np.arange(len(values), dtype=np.int64), values))
    rank = np.empty(len(values), np.float64)
    rank[order] = np.arange(len(values), dtype=np.float64) / max(len(values) - 1, 1)
    return rank


def _cross_flank_envelope_mls(
    pool: dict[str, Any], left: str, right: str, t: float, config: dict[str, Any]
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Contract only unilateral warped-envelope tails toward opposite MLS support."""
    coords = np.asarray(pool["coords"], np.float64)
    side = np.asarray(pool["side"]).astype(str)
    lindex = np.flatnonzero(side == left)
    rindex = np.flatnonzero(side == right)
    neighbors = int(config.get("neighbors", 36))
    batch_size = int(config.get("batch_size", 2048))
    (left_target, left_nearest, left_audit) = _opposite_xy_mls(
        coords[lindex], coords[rindex], neighbors, batch_size
    )
    (right_target, right_nearest, right_audit) = _opposite_xy_mls(
        coords[rindex], coords[lindex], neighbors, batch_size
    )
    quantile = float(config.get("activation_quantile", 0.9))
    left_rank = _stable_percentile_rank(left_nearest)
    right_rank = _stable_percentile_rank(right_nearest)
    left_activation = np.clip(
        (left_rank - quantile) / max(1.0 - quantile, EPS), 0.0, 1.0
    )
    right_activation = np.clip(
        (right_rank - quantile) / max(1.0 - quantile, EPS), 0.0, 1.0
    )
    strength = float(config.get("strength", 0.0))
    left_fraction = strength * float(t) * left_activation
    right_fraction = strength * (1.0 - float(t)) * right_activation
    output = coords.copy()
    output[lindex, :2] += left_fraction[:, None] * (left_target - coords[lindex, :2])
    output[rindex, :2] += right_fraction[:, None] * (right_target - coords[rindex, :2])
    support = np.ones(len(coords), np.float64)
    support[lindex] = 1.0 - left_activation
    support[rindex] = 1.0 - right_activation
    movement = np.linalg.norm(output[:, :2] - coords[:, :2], axis=1)
    return (
        output,
        support,
        {
            "called": True,
            "method": "cross_flank_gaussian_local_constant_envelope_MLS",
            "neighbors": neighbors,
            "activation_quantile": quantile,
            "strength": strength,
            "depth_interpolation_fraction": {left: float(t), right: 1.0 - float(t)},
            "active_fraction": {
                left: float(np.mean(left_activation > 0.0)),
                right: float(np.mean(right_activation > 0.0)),
            },
            "opposite_nearest_distance_quantiles": {
                left: np.quantile(left_nearest, QUANTILES).tolist(),
                right: np.quantile(right_nearest, QUANTILES).tolist(),
            },
            "activation_quantiles": {
                left: np.quantile(left_activation, QUANTILES).tolist(),
                right: np.quantile(right_activation, QUANTILES).tolist(),
            },
            "movement_quantiles": np.quantile(movement, QUANTILES).tolist(),
            "left_mls": left_audit,
            "right_mls": right_audit,
            "convex_segment_bounded": True,
        },
    )


def couple_warped_pool(
    pool: dict[str, Any],
    source: dict[str, Any],
    left: str,
    right: str,
    t: float,
    planar: bool,
    config: dict[str, Any],
) -> dict[str, Any]:
    """Return a cardinality/provenance-preserving coupled warped pool."""
    started = time.perf_counter()
    output = dict(pool)
    coords = np.asarray(pool["coords"], np.float64)
    side = np.asarray(pool["side"]).astype(str)
    mode = str(config.get("mode", "none"))
    enabled = bool(config.get("enabled", False)) and mode != "none"
    dimensions = 2 if planar else 3
    spacing = _spacing(coords, side, dimensions)
    if not enabled or float(config.get("strength", 0.0)) == 0.0:
        refined = coords.copy()
        support = np.ones(len(coords), np.float64)
        detail: dict[str, Any] = {"called": False, "reason": "disabled_identity"}
    elif mode == "cross_flank_envelope_mls":
        (refined, support, detail) = _cross_flank_envelope_mls(
            pool, left, right, t, config
        )
    else:
        raise ValueError(
            "consensus.mode must be none, anchor_region_mls, label_barycentric, or cross_flank_envelope_mls"
        )
    if planar:
        refined[:, 2] = coords[:, 2]
    if refined.shape != coords.shape or not np.isfinite(refined).all():
        raise RuntimeError("warped-flank consensus returned invalid coordinates")
    output["coords"] = refined.astype(np.float32)
    output["consensus_support"] = np.asarray(support, np.float64)
    movement = np.linalg.norm(refined[:, :dimensions] - coords[:, :dimensions], axis=1)
    audit = dict(pool.get("audit", {}))
    audit["consensus"] = {
        "enabled": enabled,
        "mode": mode,
        "source_supported_spacing": spacing,
        "movement_quantiles": np.quantile(movement, QUANTILES).tolist(),
        "cardinality_preserved": bool(len(refined) == len(coords)),
        "provenance_preserved": True,
        "seconds": time.perf_counter() - started,
        "detail": detail,
    }
    output["audit"] = audit
    return output
