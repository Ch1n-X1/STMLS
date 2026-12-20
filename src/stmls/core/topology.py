"""Expand sparse candidate pools and track the input cell for each point."""

from __future__ import annotations

import math
import time
from typing import Any
import numpy as np
from scipy.spatial import cKDTree

EPS = 1.0e-12


def _copy_audit(value: dict[str, Any]) -> dict[str, Any]:
    return {key: item for key, item in value.items()}


def _virtual_candidates(
    pool: dict[str, Any], needed: int, dimensions: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Construct deterministic within-flank interpolants for a rare deficit.

    The interpolants are query/selection candidates only.  They are never
    admitted to the donor pool, so duplicating a provenance row cannot amplify
    its expression or class contribution.
    """

    coords = np.asarray(pool["coords"], np.float64)
    side = np.asarray(pool["side"]).astype(str)
    source_row = np.asarray(pool["source_row"], np.int64)
    names = np.unique(side)
    if len(names) != 2:
        raise RuntimeError("candidate augmentation requires exactly two flanks")
    by_side: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for name in names:
        index = np.flatnonzero(side == name)
        if len(index) < 2:
            raise RuntimeError(f"flank {name!r} cannot supply virtual neighbour pairs")
        neighbour = cKDTree(coords[index, :dimensions]).query(
            coords[index, :dimensions], k=2, workers=-1
        )[1][:, 1]
        by_side[str(name)] = (index, index[np.asarray(neighbour, np.int64)])

    virtual_coords = np.empty((needed, coords.shape[1]), np.float64)
    virtual_source = np.empty(needed, np.int64)
    virtual_side = np.empty(needed, dtype=side.dtype)
    for row in range(needed):
        name = str(names[row % 2])
        origin, neighbour = by_side[name]
        local = (row // 2) % len(origin)
        a, b = int(origin[local]), int(neighbour[local])
        # Alternating one-third/two-third interpolation avoids exact midpoint
        # collisions when the deficit exceeds the number of source edges.
        fraction = 1.0 / 3.0 if ((row // (2 * len(origin))) % 2 == 0) else 2.0 / 3.0
        virtual_coords[row] = (1.0 - fraction) * coords[a] + fraction * coords[b]
        virtual_source[row] = source_row[a]
        virtual_side[row] = side[a]
    return virtual_coords, virtual_source, virtual_side


def ensure_candidate_capacity(
    pool: dict[str, Any], count: int, planar: bool, config: dict[str, Any]
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Expand the candidate pool only when the inputs supply too few points.

    The MLS warp preserves the number of candidates.
    """

    started = time.perf_counter()
    count = int(count)
    factor = float(config.get("minimum_candidate_factor", 1.0))
    if not np.isfinite(factor) or factor < 1.0:
        raise ValueError("topology.minimum_candidate_factor must be finite and >= 1")
    original = int(len(pool["coords"]))
    required = max(count, int(math.ceil(count * factor)))
    output = dict(pool)
    output["donor_pool_index"] = np.arange(original, dtype=np.int64)
    output["is_virtual_candidate"] = np.zeros(original, bool)
    if original >= required:
        return output, {
            "called": True,
            "cardinality_preserving_warp": True,
            "original_candidate_count": original,
            "required_candidate_count": required,
            "virtual_candidate_count": 0,
            "augmentation_triggered": False,
            "seconds": time.perf_counter() - started,
        }

    needed = required - original
    dimensions = 2 if planar else 3
    virtual_coords, virtual_source, virtual_side = _virtual_candidates(
        pool, needed, dimensions
    )
    output["coords"] = np.vstack((np.asarray(pool["coords"]), virtual_coords)).astype(
        np.asarray(pool["coords"]).dtype, copy=False
    )
    output["source_row"] = np.concatenate(
        (np.asarray(pool["source_row"], np.int64), virtual_source)
    )
    output["side"] = np.concatenate((np.asarray(pool["side"]), virtual_side))
    output["donor_pool_index"] = np.concatenate(
        (np.arange(original, dtype=np.int64), np.full(needed, -1, np.int64))
    )
    output["is_virtual_candidate"] = np.concatenate(
        (np.zeros(original, bool), np.ones(needed, bool))
    )

    # Extend all known per-candidate quality arrays conservatively.  Anchor
    # pairs/region tables remain indexed in the untouched original prefix.
    parents = np.asarray(
        [
            np.flatnonzero(np.asarray(pool["source_row"], np.int64) == row)[0]
            for row in virtual_source
        ],
        np.int64,
    )
    for key in (
        "support",
        "region_support",
        "mls_condition",
        "mls_effective_neighbors",
        "mls_region_prior_fraction",
        "mls_projection_hit",
        "anchor_margin",
        "region_id",
        "inplane_relaxation",
        "surface_mls_effective_neighbors",
    ):
        if key not in pool:
            continue
        base = np.asarray(pool[key])
        extension = base[parents].copy()
        if key == "anchor_margin":
            extension[...] = 0
        elif key == "region_id":
            extension[...] = -1
        output[key] = np.concatenate((base, extension))
    output["audit"] = _copy_audit(pool.get("audit", {}))
    output["audit"].update(
        {
            "selection_candidate_count": int(len(output["coords"])),
            "virtual_selection_candidate_count": int(needed),
            "donor_pool_unchanged": True,
        }
    )
    return output, {
        "called": True,
        "cardinality_preserving_warp": True,
        "original_candidate_count": original,
        "required_candidate_count": required,
        "virtual_candidate_count": int(needed),
        "augmentation_triggered": True,
        "virtual_rule": "within-flank one-third/two-third nearest-edge interpolation",
        "virtual_candidates_are_donors": False,
        "seconds": time.perf_counter() - started,
    }


def resolve_provenance_indices(
    donor_pool: dict[str, Any],
    selection_pool: dict[str, Any],
    selected: np.ndarray,
    query_coords: np.ndarray,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Map selected/virtual candidates to original donor-pool identities."""

    selected = np.asarray(selected, np.int64)
    mapping = np.asarray(selection_pool["donor_pool_index"], np.int64)[selected].copy()
    virtual = np.flatnonzero(mapping < 0)
    if len(virtual):
        donor_side = np.asarray(donor_pool["side"]).astype(str)
        selected_side = np.asarray(selection_pool["side"]).astype(str)[selected]
        donor_coords = np.asarray(donor_pool["coords"], np.float64)
        query_coords = np.asarray(query_coords, np.float64)
        for name in np.unique(selected_side[virtual]):
            rows = virtual[selected_side[virtual] == name]
            subset = np.flatnonzero(donor_side == name)
            nearest = cKDTree(donor_coords[subset]).query(
                query_coords[rows], k=1, workers=-1
            )[1]
            mapping[rows] = subset[np.asarray(nearest, np.int64)]
    if np.any(mapping < 0) or np.any(mapping >= len(donor_pool["coords"])):
        raise RuntimeError("failed to resolve generated-point provenance")
    return mapping, {
        "virtual_provenance_resolution_count": int(len(virtual)),
        "all_provenance_in_original_donor_pool": True,
    }
