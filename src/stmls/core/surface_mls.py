"""Optional source-supported depth-surface refinement."""
from __future__ import annotations

import time
from typing import Any

import numpy as np
from scipy.spatial import cKDTree


EPS = 1.0e-12
QUANTILES = [0.0, 0.5, 0.9, 0.95, 0.99, 1.0]


def _surface(
    source_coords: np.ndarray,
    query_xy: np.ndarray,
    neighbors: int,
    bandwidth_scale: float,
    batch_size: int,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    source_coords = np.asarray(source_coords, np.float64)
    query_xy = np.asarray(query_xy, np.float64)
    width = min(int(neighbors), len(source_coords))
    if width < 1:
        raise RuntimeError("surface MLS requires a nonempty source flank")
    tree = cKDTree(source_coords[:, :2])
    output = np.empty(len(query_xy), np.float64)
    neff = np.empty(len(query_xy), np.float64)
    bandwidth = np.empty(len(query_xy), np.float64)
    for start in range(0, len(query_xy), int(batch_size)):
        stop = min(start + int(batch_size), len(query_xy))
        distance, index = tree.query(query_xy[start:stop], k=width, workers=-1)
        if width == 1:
            distance = np.asarray(distance, np.float64)[:, None]
            index = np.asarray(index, np.int64)[:, None]
        else:
            distance = np.asarray(distance, np.float64)
            index = np.asarray(index, np.int64)
        local_bandwidth = np.maximum(distance[:, -1] * float(bandwidth_scale), EPS)
        weight = np.exp(-0.5 * (distance / local_bandwidth[:, None]) ** 2)
        total = np.maximum(weight.sum(axis=1), EPS)
        output[start:stop] = np.sum(weight * source_coords[index, 2], axis=1) / total
        neff[start:stop] = (
            total * total / np.maximum(np.sum(weight * weight, axis=1), EPS)
        )
        bandwidth[start:stop] = local_bandwidth
    return (
        output,
        neff,
        {
            "source_row_count": int(len(source_coords)),
            "neighbors_requested": int(neighbors),
            "neighbors_effective": int(width),
            "bandwidth_quantiles": np.quantile(bandwidth, QUANTILES).tolist(),
            "effective_neighbors_quantiles": np.quantile(neff, QUANTILES).tolist(),
            "bounded_by_convex_weights": True,
        },
    )


def reconcile_depth_surface(
    pool: dict[str, Any],
    source: dict[str, Any],
    left: str,
    right: str,
    t: float,
    planar: bool,
    config: dict[str, Any],
) -> dict[str, Any]:
    """Return a provenance-preserving pool with dual-source MLS depth."""

    started = time.perf_counter()
    output = dict(pool)
    coords = np.asarray(pool["coords"], np.float64)
    enabled = bool(config.get("enabled", False)) and not bool(planar)
    if not enabled:
        audit = {
            "called": False,
            "enabled": bool(config.get("enabled", False)),
            "reason": "disabled_identity"
            if not config.get("enabled", False)
            else "planar_identity",
            "seconds": time.perf_counter() - started,
        }
        result_audit = dict(pool.get("audit", {}))
        result_audit["surface_mls"] = audit
        output["audit"] = result_audit
        output["surface_mls_effective_neighbors"] = np.ones(len(coords), np.float64)
        return output

    source_coords = np.asarray(source["coords"], np.float64)
    source_side = np.asarray(source["slice_id"]).astype(str)
    lcoords = source_coords[source_side == left]
    rcoords = source_coords[source_side == right]
    if not len(lcoords) or not len(rcoords):
        raise RuntimeError(
            "dual-source surface MLS could not recover both source flanks"
        )
    neighbors = int(config.get("neighbors", 36))
    bandwidth_scale = float(config.get("bandwidth_scale", 1.0))
    batch_size = int(config.get("batch_size", 8192))
    left_z, left_neff, left_audit = _surface(
        lcoords, coords[:, :2], neighbors, bandwidth_scale, batch_size
    )
    right_z, right_neff, right_audit = _surface(
        rcoords, coords[:, :2], neighbors, bandwidth_scale, batch_size
    )
    surface_z = (1.0 - float(t)) * left_z + float(t) * right_z
    strength = float(config.get("strength", 1.0))
    refined_z = (1.0 - strength) * coords[:, 2] + strength * surface_z
    target_mean = (1.0 - float(t)) * float(np.mean(lcoords[:, 2])) + float(t) * float(
        np.mean(rcoords[:, 2])
    )
    mean_shift = 0.0
    if bool(config.get("mean_calibration", True)):
        mean_shift = target_mean - float(np.mean(refined_z))
        refined_z = refined_z + mean_shift
    refined = coords.copy()
    refined[:, 2] = refined_z
    if not np.isfinite(refined).all():
        raise RuntimeError("dual-source surface MLS produced non-finite coordinates")
    output["coords"] = refined.astype(np.float32)
    output["surface_mls_effective_neighbors"] = np.minimum(
        left_neff, right_neff
    ).astype(np.float64)
    movement = np.abs(refined_z - coords[:, 2])
    audit = {
        "called": True,
        "enabled": True,
        "method": "dual_source_gaussian_local_constant_MLS",
        "formula": "z(q)=(1-t)sum(w_L z_L)/sum(w_L)+t sum(w_R z_R)/sum(w_R)",
        "neighbors": neighbors,
        "bandwidth_scale": bandwidth_scale,
        "strength": strength,
        "mean_calibration": bool(config.get("mean_calibration", True)),
        "source_implied_target_mean": target_mean,
        "mean_shift": float(mean_shift),
        "depth_before_quantiles": np.quantile(coords[:, 2], QUANTILES).tolist(),
        "surface_depth_quantiles": np.quantile(surface_z, QUANTILES).tolist(),
        "depth_after_quantiles": np.quantile(refined_z, QUANTILES).tolist(),
        "absolute_movement_quantiles": np.quantile(movement, QUANTILES).tolist(),
        "left": left_audit,
        "right": right_audit,
        "cardinality_preserved": True,
        "provenance_preserved": True,
        "seconds": time.perf_counter() - started,
    }
    result_audit = dict(pool.get("audit", {}))
    result_audit["surface_mls"] = audit
    output["audit"] = result_audit
    return output
