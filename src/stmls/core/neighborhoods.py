"""Source-neighborhood queries and label histograms used by anchor construction."""
from __future__ import annotations

from typing import Any

import numpy as np
from scipy.spatial import cKDTree


def _points(value: np.ndarray, name: str) -> np.ndarray:
    out = np.asarray(value, np.float64)
    if out.ndim != 2 or out.shape[0] == 0 or out.shape[1] == 0:
        raise ValueError(f"{name} must be a non-empty two-dimensional array")
    if not np.isfinite(out).all():
        raise ValueError(f"{name} must contain only finite coordinates")
    return out


def _radii(value: float | np.ndarray, rows: int, name: str) -> np.ndarray:
    out = np.asarray(value, np.float64)
    if out.ndim == 0:
        out = np.full(rows, float(out), np.float64)
    elif out.shape == (rows,):
        out = out.copy()
    else:
        raise ValueError(f"{name} must be scalar or have one value per query")
    if not np.isfinite(out).all() or np.any(out <= 0.0):
        raise ValueError(f"{name} must be finite and positive")
    return out


def _stable_ranks(value: np.ndarray | None, rows: int) -> np.ndarray:
    """Map caller-provided stable IDs to a deterministic integer tie rank."""
    if value is None:
        return np.arange(rows, dtype=np.int64)
    ids = np.asarray(value)
    if ids.ndim != 1 or len(ids) != rows:
        raise ValueError("stable_ids must have one entry per reference point")
    try:
        order = np.argsort(ids, kind="stable")
        if np.any(ids[order][1:] == ids[order][:-1]):
            raise ValueError("stable_ids must be unique")
    except TypeError as error:
        raise ValueError("stable_ids must be mutually orderable") from error
    rank = np.empty(rows, np.int64)
    rank[order] = np.arange(rows, dtype=np.int64)
    return rank


def _quantiles(value: np.ndarray) -> dict[str, float]:
    finite = np.asarray(value, np.float64)
    finite = finite[np.isfinite(finite)]
    if not len(finite):
        return {key: float("nan") for key in ("q0", "q10", "q50", "q90", "q100")}
    result = np.quantile(finite, [0.0, 0.1, 0.5, 0.9, 1.0])
    return {
        key: float(item)
        for key, item in zip(("q0", "q10", "q50", "q90", "q100"), result)
    }


def estimate_lattice_spacing(
    coordinates: np.ndarray,
    *,
    degree_tolerance: float = 0.08,
) -> dict[str, Any]:
    """Estimate a lattice's physical first-shell spacing robustly.

    Exact duplicate coordinates are collapsed before the calculation.  The
    estimator is the median positive one-nearest-neighbor distance over unique
    points.  It is invariant to input order, translation, reflection and
    rotation; a minority of holes or isolated points cannot move the median.

    ``degree_tolerance`` is used only for the diagnostic first-shell degree and
    does not affect the spacing estimate itself.
    """
    points = _points(coordinates, "coordinates")
    tolerance = float(degree_tolerance)
    if not np.isfinite(tolerance) or tolerance < 0.0:
        raise ValueError("degree_tolerance must be finite and non-negative")
    unique = np.unique(points, axis=0)
    if len(unique) < 2:
        raise ValueError("at least two unique coordinates are required")

    tree = cKDTree(unique)
    nearest = np.asarray(tree.query(unique, k=2, workers=-1)[0][:, 1], np.float64)
    if not np.isfinite(nearest).all() or np.any(nearest <= 0.0):
        raise RuntimeError("failed to obtain positive unique-point distances")
    spacing = float(np.median(nearest))
    mad = float(np.median(np.abs(nearest - spacing)))

    shell_radius = np.nextafter(spacing * (1.0 + tolerance), np.inf)
    shell_degree = (
        np.asarray(
            tree.query_ball_point(unique, shell_radius, return_length=True, workers=-1),
            np.int64,
        )
        - 1
    )
    return {
        "spacing": spacing,
        "mad": mad,
        "relative_mad": float(mad / spacing),
        "point_count": int(len(points)),
        "unique_count": int(len(unique)),
        "duplicate_count": int(len(points) - len(unique)),
        "nearest_distance_quantiles": _quantiles(nearest),
        "first_shell_degree_quantiles": _quantiles(shell_degree),
        "degree_tolerance": tolerance,
    }


def hybrid_within_side_query(
    reference_coordinates: np.ndarray,
    query_coordinates: np.ndarray,
    *,
    radius: float | np.ndarray,
    k_min: int,
    k_max: int,
    exclude_index: np.ndarray | None = None,
    stable_ids: np.ndarray | None = None,
) -> dict[str, Any]:
    r"""Return a deterministic radius/K hybrid neighborhood.

    For query :math:`i`, the returned set is

    .. math::

       N_i=\operatorname{Top}_{k_{\max}}
       \left(B_i(r_i)\cup\operatorname{Top}_{k_{\min}}(i)\right).

    The union is sorted by ``(exact distance, stable ID)``.  Ties at the
    fallback or cap boundary are therefore deterministic even when the
    reference array is permuted, provided the same stable IDs are supplied.
    An optional ``exclude_index[i]`` removes one reference row (normally self).
    """
    reference = _points(reference_coordinates, "reference_coordinates")
    query = _points(query_coordinates, "query_coordinates")
    if reference.shape[1] != query.shape[1]:
        raise ValueError("reference and query coordinates must have equal width")
    k_min = int(k_min)
    k_max = int(k_max)
    if k_min < 1 or k_max < k_min:
        raise ValueError("require 1 <= k_min <= k_max")
    if k_max > len(reference):
        raise ValueError("k_max cannot exceed reference size")
    radii = _radii(radius, len(query), "radius")
    rank = _stable_ranks(stable_ids, len(reference))

    if exclude_index is None:
        excluded = np.full(len(query), -1, np.int64)
    else:
        excluded = np.asarray(exclude_index, np.int64)
        if excluded.shape != (len(query),):
            raise ValueError("exclude_index must have one entry per query")
        if np.any((excluded < -1) | (excluded >= len(reference))):
            raise ValueError("exclude_index contains an invalid reference row")
    available = len(reference) - (excluded >= 0).astype(np.int64)
    if np.any(available < k_min):
        raise ValueError("too few legal reference points for k_min")

    tree = cKDTree(reference)
    # k_min plus one is enough to survive removal of at most one excluded row.
    provisional_k = min(len(reference), k_min + int(np.any(excluded >= 0)))
    provisional_distance, provisional_index = tree.query(
        query, k=provisional_k, workers=-1
    )
    if provisional_k == 1:
        provisional_distance = provisional_distance[:, None]
        provisional_index = provisional_index[:, None]

    fallback_radius = np.empty(len(query), np.float64)
    for row in range(len(query)):
        legal = provisional_index[row] != excluded[row]
        legal_distance = np.asarray(provisional_distance[row][legal], np.float64)
        if len(legal_distance) < k_min:
            raise RuntimeError("KNN query did not return k_min legal references")
        fallback_radius[row] = np.nextafter(legal_distance[k_min - 1], np.inf)

    radius_ball = tree.query_ball_point(
        query, np.nextafter(radii, np.inf), workers=-1, return_sorted=False
    )
    fallback_ball = tree.query_ball_point(
        query, fallback_radius, workers=-1, return_sorted=False
    )

    index = np.full((len(query), k_max), -1, np.int64)
    distance = np.full((len(query), k_max), np.inf, np.float64)
    mask = np.zeros((len(query), k_max), bool)
    radius_count = np.zeros(len(query), np.int64)
    fallback_added = np.zeros(len(query), np.int64)
    union_count = np.zeros(len(query), np.int64)
    tie_at_cap = np.zeros(len(query), bool)

    for row in range(len(query)):
        in_radius = np.asarray(radius_ball[row], np.int64)
        fallback = np.asarray(fallback_ball[row], np.int64)
        if excluded[row] >= 0:
            in_radius = in_radius[in_radius != excluded[row]]
            fallback = fallback[fallback != excluded[row]]
        radius_count[row] = len(in_radius)

        # Sorting the full fallback shell before truncating makes boundary ties
        # independent of cKDTree's internal ordering.
        fallback_distance = np.linalg.norm(reference[fallback] - query[row], axis=1)
        fallback_order = np.lexsort((rank[fallback], fallback_distance))
        fallback = fallback[fallback_order[:k_min]]
        candidates = np.unique(np.concatenate((in_radius, fallback)))
        exact = np.linalg.norm(reference[candidates] - query[row], axis=1)
        order = np.lexsort((rank[candidates], exact))
        candidates, exact = candidates[order], exact[order]
        union_count[row] = len(candidates)
        if len(candidates) > k_max:
            tie_at_cap[row] = bool(
                np.isclose(exact[k_max - 1], exact[k_max], rtol=0.0, atol=1.0e-12)
            )
        take = min(k_max, len(candidates))
        chosen = candidates[:take]
        index[row, :take] = chosen
        distance[row, :take] = exact[:take]
        mask[row, :take] = True
        fallback_added[row] = int(np.sum(~np.isin(chosen, in_radius)))

    count = np.sum(mask, axis=1, dtype=np.int64)
    return {
        "index": index,
        "distance": distance,
        "mask": mask,
        "count": count,
        "radius_count": radius_count,
        "fallback_added_count": fallback_added,
        "audit": {
            "query_count": int(len(query)),
            "reference_count": int(len(reference)),
            "k_min": k_min,
            "k_max": k_max,
            "count_quantiles": _quantiles(count),
            "radius_count_quantiles": _quantiles(radius_count),
            "fallback_row_count": int(np.sum(fallback_added > 0)),
            "fallback_fraction": float(np.mean(fallback_added > 0)),
            "cap_truncated_row_count": int(np.sum(union_count > k_max)),
            "cap_truncated_fraction": float(np.mean(union_count > k_max)),
            "tie_at_cap_row_count": int(np.sum(tie_at_cap)),
        },
    }


def masked_label_histogram(
    reference_labels: np.ndarray,
    neighbor_index: np.ndarray,
    neighbor_mask: np.ndarray,
    classes: int,
) -> np.ndarray:
    """Average one-hot labels over a padded variable-width neighborhood.

    This is the context aggregation companion to
    :func:`hybrid_within_side_query`.  Invalid padding is ignored through the
    required mask; rows without a legal neighbor return an all-zero histogram.
    """
    labels = np.asarray(reference_labels, np.int64)
    index = np.asarray(neighbor_index, np.int64)
    mask = np.asarray(neighbor_mask, bool)
    classes = int(classes)
    if labels.ndim != 1:
        raise ValueError("reference_labels must be one-dimensional")
    if index.ndim != 2 or index.shape != mask.shape:
        raise ValueError(
            "neighbor_index and neighbor_mask must be same-shaped matrices"
        )
    if classes < 1:
        raise ValueError("classes must be positive")
    if labels.size and (labels.min() < 0 or labels.max() >= classes):
        raise ValueError("reference_labels fall outside [0, classes)")
    if np.any(mask & ((index < 0) | (index >= len(labels)))):
        raise ValueError("a valid neighbor index falls outside the reference array")

    safe = np.where(mask, index, 0)
    neighbor_labels = labels[safe]
    denominator = np.sum(mask, axis=1, keepdims=True, dtype=np.int64)
    output = np.zeros((len(index), classes), np.float32)
    for label in range(classes):
        numerator = np.sum(mask & (neighbor_labels == label), axis=1, dtype=np.int64)
        output[:, label] = np.divide(
            numerator,
            denominator[:, 0],
            out=np.zeros(len(index), np.float64),
            where=denominator[:, 0] > 0,
        ).astype(np.float32)
    return output


def cross_flank_excess_band_candidates(
    source_coordinates: np.ndarray,
    target_coordinates: np.ndarray,
    source_labels: np.ndarray,
    target_labels: np.ndarray,
    *,
    spacing: float,
    excess_multiplier: float,
    rejection_quantile: float = 0.90,
    k_max: int = 60,
    stable_target_ids: np.ndarray | None = None,
) -> dict[str, Any]:
    r"""Build same-label cross-flank candidates in a local excess band.

    Let :math:`\delta_i` be the nearest same-label target distance.  Rows with
    :math:`\delta_i>Q_q(\delta)` are rejected as source-visible coverage
    outliers.  Every accepted row keeps candidates satisfying

    .. math:: d_{ij}-\delta_i\leq a\widehat h,

    then applies a deterministic ``k_max`` safety cap.  Unlike a global raw
    distance radius, this remains local when an entire label is displaced
    between flanks.
    """
    source = _points(source_coordinates, "source_coordinates")
    target = _points(target_coordinates, "target_coordinates")
    if source.shape[1] != target.shape[1]:
        raise ValueError("source and target coordinates must have equal width")
    source_labels = np.asarray(source_labels)
    target_labels = np.asarray(target_labels)
    if source_labels.shape != (len(source),) or target_labels.shape != (len(target),):
        raise ValueError("labels must have one entry per coordinate row")
    spacing = float(spacing)
    multiplier = float(excess_multiplier)
    quantile = float(rejection_quantile)
    k_max = int(k_max)
    if not np.isfinite(spacing) or spacing <= 0.0:
        raise ValueError("spacing must be finite and positive")
    if not np.isfinite(multiplier) or multiplier < 0.0:
        raise ValueError("excess_multiplier must be finite and non-negative")
    if not 0.0 < quantile <= 1.0:
        raise ValueError("rejection_quantile must be in (0, 1]")
    if k_max < 1:
        raise ValueError("k_max must be positive")
    target_rank = _stable_ranks(stable_target_ids, len(target))

    nearest = np.full(len(source), np.inf, np.float64)
    shared = np.zeros(len(source), bool)
    label_trees: dict[Any, tuple[np.ndarray, cKDTree]] = {}
    for label in np.unique(source_labels):
        source_rows = np.flatnonzero(source_labels == label)
        target_rows = np.flatnonzero(target_labels == label)
        if not len(target_rows):
            continue
        tree = cKDTree(target[target_rows])
        nearest[source_rows] = np.asarray(
            tree.query(source[source_rows], k=1, workers=-1)[0], np.float64
        )
        shared[source_rows] = True
        # numpy scalar labels are hashable and preserve exact equality.
        label_trees[label.item() if hasattr(label, "item") else label] = (
            target_rows,
            tree,
        )

    finite_nearest = nearest[np.isfinite(nearest)]
    if not len(finite_nearest):
        raise ValueError("source and target have no shared labels")
    threshold = float(np.quantile(finite_nearest, quantile))
    accepted = shared & (nearest <= threshold + 1.0e-12 * max(1.0, threshold))

    index = np.full((len(source), k_max), -1, np.int64)
    distance = np.full((len(source), k_max), np.inf, np.float64)
    mask = np.zeros((len(source), k_max), bool)
    pre_cap_count = np.zeros(len(source), np.int64)
    tie_at_cap = np.zeros(len(source), bool)

    for label, (target_rows, tree) in label_trees.items():
        source_rows = np.flatnonzero((source_labels == label) & accepted)
        if not len(source_rows):
            continue
        row_radius = nearest[source_rows] + multiplier * spacing
        balls = tree.query_ball_point(
            source[source_rows],
            np.nextafter(row_radius, np.inf),
            workers=-1,
            return_sorted=False,
        )
        for local_row, source_row in enumerate(source_rows):
            candidates = target_rows[np.asarray(balls[local_row], np.int64)]
            exact = np.linalg.norm(target[candidates] - source[source_row], axis=1)
            order = np.lexsort((target_rank[candidates], exact))
            candidates, exact = candidates[order], exact[order]
            pre_cap_count[source_row] = len(candidates)
            if len(candidates) > k_max:
                tie_at_cap[source_row] = bool(
                    np.isclose(exact[k_max - 1], exact[k_max], rtol=0.0, atol=1.0e-12)
                )
            take = min(k_max, len(candidates))
            index[source_row, :take] = candidates[:take]
            distance[source_row, :take] = exact[:take]
            mask[source_row, :take] = True

    count = np.sum(mask, axis=1, dtype=np.int64)
    return {
        "index": index,
        "distance": distance,
        "mask": mask,
        "count": count,
        "pre_cap_count": pre_cap_count,
        "nearest_same_label_distance": nearest,
        "shared_label": shared,
        "accepted": accepted,
        "rejection_threshold": threshold,
        "audit": {
            "source_count": int(len(source)),
            "target_count": int(len(target)),
            "spacing": spacing,
            "excess_multiplier": multiplier,
            "rejection_quantile": quantile,
            "rejection_threshold": threshold,
            "unshared_label_row_count": int(np.sum(~shared)),
            "rejected_shared_row_count": int(np.sum(shared & ~accepted)),
            "zero_candidate_row_count": int(np.sum(count == 0)),
            "accepted_count_quantiles": _quantiles(count[accepted]),
            "accepted_pre_cap_count_quantiles": _quantiles(pre_cap_count[accepted]),
            "cap_truncated_row_count": int(np.sum(pre_cap_count > k_max)),
            "tie_at_cap_row_count": int(np.sum(tie_at_cap)),
        },
    }


def side_separated_donor_candidates(
    pool_coordinates: np.ndarray,
    pool_side: np.ndarray,
    selected: np.ndarray,
    *,
    left_value: Any,
    right_value: Any,
    left_radius: float | np.ndarray,
    right_radius: float | np.ndarray,
    k_min_per_side: int,
    k_max_per_side: int,
    stable_ids: np.ndarray | None = None,
    source_row: np.ndarray | None = None,
    exclude_self: bool = True,
) -> dict[str, Any]:
    """Retrieve donors independently from the two flanks.

    Each side uses :func:`hybrid_within_side_query`, so a non-empty flank with
    enough legal rows supplies at least ``k_min_per_side`` donors regardless of
    the other flank's density.  Results are padded to ``2*k_max_per_side`` and
    must be consumed through ``mask``.  Left candidates occupy the first block
    and right candidates the second; valid side codes are ``-1`` and ``+1``.
    """
    coordinates = _points(pool_coordinates, "pool_coordinates")
    sides = np.asarray(pool_side)
    selected = np.asarray(selected, np.int64)
    if sides.shape != (len(coordinates),):
        raise ValueError("pool_side must have one entry per pool coordinate")
    if selected.ndim != 1 or not len(selected):
        raise ValueError("selected must be a non-empty one-dimensional array")
    if np.any((selected < 0) | (selected >= len(coordinates))):
        raise ValueError("selected contains an invalid pool index")
    legal_side = (sides == left_value) | (sides == right_value)
    if not np.all(legal_side):
        raise ValueError("every pool row must be either left_value or right_value")
    if left_value == right_value:
        raise ValueError("left_value and right_value must differ")

    stable = (
        np.arange(len(coordinates), dtype=np.int64)
        if stable_ids is None
        else np.asarray(stable_ids)
    )
    if stable.shape != (len(coordinates),):
        raise ValueError("stable_ids must have one entry per pool row")
    queries = coordinates[selected]
    side_results: list[tuple[int, np.ndarray, dict[str, Any]]] = []
    for side_code, side_value, radius in (
        (-1, left_value, left_radius),
        (1, right_value, right_radius),
    ):
        global_rows = np.flatnonzero(sides == side_value)
        inverse = np.full(len(coordinates), -1, np.int64)
        inverse[global_rows] = np.arange(len(global_rows), dtype=np.int64)
        excluded = (
            inverse[selected] if exclude_self else np.full(len(selected), -1, np.int64)
        )
        result = hybrid_within_side_query(
            coordinates[global_rows],
            queries,
            radius=radius,
            k_min=k_min_per_side,
            k_max=k_max_per_side,
            exclude_index=excluded,
            stable_ids=stable[global_rows],
        )
        side_results.append((side_code, global_rows, result))

    width = 2 * int(k_max_per_side)
    pool_index = np.full((len(selected), width), -1, np.int64)
    distance = np.full((len(selected), width), np.inf, np.float64)
    side = np.zeros((len(selected), width), np.int8)
    mask = np.zeros((len(selected), width), bool)
    counts: list[np.ndarray] = []
    audits: dict[str, Any] = {}
    for block, (side_code, global_rows, result) in enumerate(side_results):
        start = block * int(k_max_per_side)
        stop = start + int(k_max_per_side)
        local_mask = result["mask"]
        mapped = np.full_like(result["index"], -1)
        mapped[local_mask] = global_rows[result["index"][local_mask]]
        pool_index[:, start:stop] = mapped
        distance[:, start:stop] = result["distance"]
        mask[:, start:stop] = local_mask
        side[:, start:stop][local_mask] = side_code
        counts.append(np.asarray(result["count"], np.int64))
        audits["left" if side_code < 0 else "right"] = result["audit"]

    if source_row is None:
        donor_source_row = None
    else:
        source_row = np.asarray(source_row, np.int64)
        if source_row.shape != (len(coordinates),):
            raise ValueError("source_row must have one entry per pool row")
        donor_source_row = np.full_like(pool_index, -1)
        donor_source_row[mask] = source_row[pool_index[mask]]
    self_leak = int(np.sum(mask & (pool_index == selected[:, None])))
    return {
        "pool_index": pool_index,
        "source_row": donor_source_row,
        "distance": distance,
        "side": side,
        "mask": mask,
        "left_count": counts[0],
        "right_count": counts[1],
        "self_leak_count": self_leak,
        "missing_left_count": int(np.sum(counts[0] == 0)),
        "missing_right_count": int(np.sum(counts[1] == 0)),
        "exclude_self": bool(exclude_self),
        "audit": {
            **audits,
            "selected_count": int(len(selected)),
            "k_min_per_side": int(k_min_per_side),
            "k_max_per_side": int(k_max_per_side),
            "self_leak_count": self_leak,
        },
    }
