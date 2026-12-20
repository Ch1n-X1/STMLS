"""Balanced cross-flank donor retrieval and sparse donor aggregation."""

from __future__ import annotations

import warnings
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import maximum_flow
from scipy.spatial import cKDTree

EPS = 1.0e-12


def depth_side_mass(
    t: float,
    mode: str = "linear",
    power: float = 1.5,
) -> tuple[float, float]:
    """Return continuous left/right interpolation masses."""

    t = float(t)
    if not np.isfinite(t) or not 0.0 <= t <= 1.0:
        raise ValueError("target depth t must be finite and lie in [0, 1]")
    mode = str(mode)
    if mode == "linear":
        right = t
    elif mode == "smoothstep":
        right = t * t * (3.0 - 2.0 * t)
    elif mode == "symmetric_power":
        power = float(power)
        if not np.isfinite(power) or power <= 0.0:
            raise ValueError("depth mass power must be finite and positive")
        a = t**power
        b = (1.0 - t) ** power
        right = 0.5 if a + b == 0.0 else a / (a + b)
    else:
        raise ValueError(
            "depth mass mode must be linear, smoothstep, or symmetric_power"
        )
    return float(1.0 - right), float(right)


def build_nonself_candidates(
    pool: dict,
    selected: np.ndarray,
    k: int,
    left: str,
    right: str,
    *,
    retrieval_mode: str = "full_pool",
    query_coords: np.ndarray | None = None,
    query_self_index: np.ndarray | None = None,
) -> dict:
    """Find the nearest eligible donors, excluding the query's own input row."""
    coords = np.asarray(pool["coords"], np.float64)
    selected = np.asarray(selected, np.int64)
    query = (
        coords[selected]
        if query_coords is None
        else np.asarray(query_coords, np.float64)
    )
    if query.ndim != 2 or query.shape != (len(selected), coords.shape[1]):
        raise ValueError("donor query coordinates must align with selected outputs")
    self_index = (
        selected if query_self_index is None else np.asarray(query_self_index, np.int64)
    )
    if self_index.shape != selected.shape:
        raise ValueError("query_self_index must align with selected outputs")
    if np.any(self_index < -1) or np.any(self_index >= len(coords)):
        raise ValueError("query_self_index is outside the donor pool")
    eligible = np.asarray(pool.get("donor_eligible", np.ones(len(coords), bool)), bool)
    if eligible.shape != (len(coords),):
        raise ValueError("donor_eligible must align with the donor pool")
    k = int(k)
    if k < 1:
        raise ValueError("donor k must be positive")
    retrieval_mode = str(retrieval_mode)

    def query_subset(subset: np.ndarray, count: int) -> tuple[np.ndarray, np.ndarray]:
        subset = np.asarray(subset, np.int64)
        count = int(count)
        if count < 1 or len(subset) < count:
            raise RuntimeError(
                f"donor subset cannot supply {count} rows from {len(subset)} cells"
            )
        # One extra slot is sufficient when the query is itself a member of the
        # requested flank; when it is not, the harmless extra result is dropped.
        kk = min(count + 1, len(subset))
        local_d, local_j = cKDTree(coords[subset]).query(query, k=kk, workers=-1)
        if kk == 1:
            local_d, local_j = local_d[:, None], local_j[:, None]
        global_j = subset[np.asarray(local_j, np.int64)]
        chosen_i = np.empty((len(query), count), np.int64)
        chosen_d = np.empty((len(query), count), np.float32)
        for row in range(len(query)):
            keep = (
                global_j[row] != self_index[row]
                if self_index[row] >= 0
                else np.ones(kk, bool)
            )
            candidate = global_j[row][keep][:count]
            value = np.asarray(local_d[row])[keep][:count]
            if len(candidate) != count:
                raise RuntimeError("donor query did not return K legal donors")
            chosen_i[row], chosen_d[row] = candidate, value
        return chosen_i, chosen_d

    if retrieval_mode == "full_pool":
        out_i, out_d = query_subset(np.flatnonzero(eligible), k)
        left_slots = None
        right_slots = None
    elif retrieval_mode == "balanced_flanks":
        if k < 2:
            raise ValueError("balanced_flanks donor retrieval requires k >= 2")
        pool_side = np.asarray(pool["side"]).astype(str)
        left_slots = k // 2
        right_slots = k - left_slots
        left_i, left_d = query_subset(
            np.flatnonzero((pool_side == left) & eligible), left_slots
        )
        right_i, right_d = query_subset(
            np.flatnonzero((pool_side == right) & eligible), right_slots
        )
        out_i = np.concatenate([left_i, right_i], axis=1)
        out_d = np.concatenate([left_d, right_d], axis=1)
    else:
        raise ValueError(f"unknown donor retrieval_mode: {retrieval_mode}")
    sides = np.asarray(pool["side"]).astype(str)[out_i]
    return {
        "pool_index": out_i,
        "source_row": np.asarray(pool["source_row"], np.int64)[out_i],
        "distance": out_d,
        "side": np.where(sides == left, -1, 1).astype(np.int8),
        "self_leak_count": int(
            np.sum((self_index[:, None] >= 0) & (out_i == self_index[:, None]))
        ),
        "missing_left_count": int(np.sum(~np.any(sides == left, axis=1))),
        "missing_right_count": int(np.sum(~np.any(sides == right, axis=1))),
        "exclude_self": True,
        "retrieval_mode": retrieval_mode,
        "left_slots": left_slots,
        "right_slots": right_slots,
        "query_coordinates": (
            "selected_warped_pool_rows"
            if query_coords is None
            else "terminal_refined_generated_coordinates"
        ),
        "eligible_donor_count": int(np.sum(eligible)),
    }


def limit_donor_support(
    weight: np.ndarray,
    source_row: np.ndarray,
    distance: np.ndarray,
    side: np.ndarray,
    active_support: int,
    lambda_left: float,
    lambda_right: float,
    *,
    balance_sides: bool = True,
    allocation_mode: str = "equal_fixed",
    reuse_cap_multiplier: float | None = None,
    strict_reuse_cap: bool = False,
    vectorized: bool = False,
) -> tuple[np.ndarray, dict]:
    """Reduce active donor support, optionally with a strict source-use cap.

    The retrieval matrix may be wider than the active averaging support.
    ``equal_fixed`` splits support evenly between the two sides.  The two ``hard``
    modes change integer support at depth-dependent boundaries.  The
    ``continuous_capped_taper`` mode keeps the strict equal maximum allocation
    but smoothly fades the farthest selected donors into or out of the actual
    weighted average.  The prescribed interpolation masses are restored after
    selection.  ``reuse_cap_multiplier`` requests a global per-flank cap
    relative to the pigeonhole lower bound.  If locality makes that cap
    infeasible for the deterministic greedy assignment, the smallest feasible
    cap found by monotone search is used and reported explicitly.  When
    ``strict_reuse_cap`` is true, the requested cap is a hard contract: an
    infeasible assignment raises instead of silently relaxing the cap.
    """
    base = np.asarray(weight)
    source_row = np.asarray(source_row, np.int64)
    distance = np.asarray(distance, np.float64)
    side = np.asarray(side, np.int8)
    if base.ndim != 2 or source_row.shape != base.shape:
        raise ValueError("weight and source_row must be equal-shaped matrices")
    if distance.shape != base.shape or side.shape != base.shape:
        raise ValueError("distance and side must match weight")
    active_support = int(active_support)
    if active_support < 1 or active_support > base.shape[1]:
        raise ValueError("active_support must be in [1, retrieval width]")
    if reuse_cap_multiplier is not None:
        reuse_cap_multiplier = float(reuse_cap_multiplier)
        if not np.isfinite(reuse_cap_multiplier) or reuse_cap_multiplier < 1.0:
            raise ValueError("reuse_cap_multiplier must be finite and >= 1")
    allocation_mode = str(allocation_mode)
    allowed_allocation_modes = {
        "equal_fixed",
        "hard_total_linear",
        "hard_capped_linear",
        "continuous_capped_taper",
    }
    if allocation_mode not in allowed_allocation_modes:
        raise ValueError(
            f"allocation_mode must be one of {sorted(allowed_allocation_modes)}"
        )

    if (
        active_support == base.shape[1]
        and reuse_cap_multiplier is None
        and allocation_mode == "equal_fixed"
    ):
        return base, {
            "bypassed": True,
            "retrieval_width": int(base.shape[1]),
            "active_support": active_support,
            "reuse_cap_requested": None,
            "reuse_cap_effective": None,
            "cap_relaxed_for_feasibility": False,
        }

    n_rows, width = base.shape
    selected = np.zeros((n_rows, width), bool)
    cap_records: dict[str, dict] = {}
    ranked_slots: dict[int, np.ndarray] = {}

    def allocate(sign: int, count: int) -> None:
        legal = side == sign if sign else np.ones_like(side, bool)
        if np.any(np.sum(legal, axis=1) < count):
            raise RuntimeError(
                f"donor retrieval has fewer than {count} legal slots for side {sign}"
            )
        available_ids = np.unique(source_row[legal])
        lower = int(np.ceil(n_rows * count / max(len(available_ids), 1)))
        requested = None
        if reuse_cap_multiplier is not None:
            requested = max(1, int(np.ceil(lower * reuse_cap_multiplier)))

        # With uncapped reuse, each row selects its nearest donors independently.
        # Break equal distances by source row and then by candidate slot.
        if requested is None:
            slot_key = np.broadcast_to(
                np.arange(width, dtype=np.int64), (n_rows, width)
            )
            order = np.lexsort(
                (slot_key, source_row, distance, (~legal).astype(np.int8)),
                axis=1,
            )
            chosen = order[:, :count]
            row_index = np.arange(n_rows, dtype=np.int64)[:, None]
            if not np.all(legal[row_index, chosen]):
                raise RuntimeError(
                    "vectorized donor selection retained an illegal slot"
                )
            local_mask = np.zeros((n_rows, width), bool)
            local_mask[row_index, chosen] = True
            if (
                vectorized
                and balance_sides
                and allocation_mode == "continuous_capped_taper"
            ):
                # Preserve the distance, source and slot tie order without
                # retaining the full sorted candidate matrix.
                ranked_slots[sign] = chosen.copy()
            maximum_id = int(np.max(source_row)) if source_row.size else -1
            use = np.bincount(source_row[local_mask], minlength=maximum_id + 1).astype(
                np.int64, copy=False
            )
            result = (local_mask, use)
            effective = None
        else:
            # Stable lexicographic candidate order: distance, source identity,
            # slot.  The explicit representation is retained for the global
            # capacity algorithms below, which repeatedly scan this order.
            order = np.empty((n_rows, width), np.int64)
            for row in range(n_rows):
                slot = np.flatnonzero(legal[row])
                local = np.lexsort((slot, source_row[row, slot], distance[row, slot]))
                ordered = slot[local]
                if len(ordered) < width:
                    ordered = np.concatenate(
                        [
                            ordered,
                            np.setdiff1d(np.arange(width), ordered, assume_unique=True),
                        ]
                    )
                order[row] = ordered

        def exact_maxflow(cap: int) -> tuple[np.ndarray, np.ndarray, int, float] | None:
            """Find a globally feasible capacitated assignment.

            Candidate prefixes expand geometrically.  The first feasible
            prefix is retained, so a wide retrieval pool does not force every
            selected donor to come from its far tail.
            """
            prefix_grid = sorted(
                set(
                    min(width, value)
                    for value in (count, 8, 16, 32, 64, 128, 256, width)
                    if value >= count
                )
            )
            for prefix in prefix_grid:
                row_sources: list[np.ndarray] = []
                row_slots: list[dict[int, int]] = []
                source_union: list[np.ndarray] = []
                for row in range(n_rows):
                    seen: dict[int, int] = {}
                    for pos in order[row]:
                        if not legal[row, pos]:
                            continue
                        sid = int(source_row[row, pos])
                        if sid not in seen:
                            seen[sid] = int(pos)
                            if len(seen) >= prefix:
                                break
                    ids = np.fromiter(seen.keys(), dtype=np.int64)
                    if len(ids) < count:
                        row_sources = []
                        break
                    row_sources.append(ids)
                    row_slots.append(seen)
                    source_union.append(ids)
                if not row_sources:
                    continue
                donor_ids = np.unique(np.concatenate(source_union))
                donor_lookup = {int(sid): idx for idx, sid in enumerate(donor_ids)}
                n_donors = len(donor_ids)
                source_node = 0
                row_start = 1
                donor_start = row_start + n_rows
                sink_node = donor_start + n_donors
                rr: list[int] = []
                cc: list[int] = []
                vv: list[int] = []
                for row, ids in enumerate(row_sources):
                    rr.append(source_node)
                    cc.append(row_start + row)
                    vv.append(count)
                    for sid in ids:
                        rr.append(row_start + row)
                        cc.append(donor_start + donor_lookup[int(sid)])
                        vv.append(1)
                for donor in range(n_donors):
                    rr.append(donor_start + donor)
                    cc.append(sink_node)
                    vv.append(cap)
                capacity = coo_matrix(
                    (np.asarray(vv, np.int64), (rr, cc)),
                    shape=(sink_node + 1, sink_node + 1),
                ).tocsr()
                result = maximum_flow(capacity, source_node, sink_node)
                if int(result.flow_value) != n_rows * count:
                    continue

                # Feasibility alone can return an arbitrary (and unnecessarily
                # distant) maximum flow.  On the first feasible local prefix,
                # solve the corresponding capacitated transportation LP.  Its
                # bipartite incidence matrix is totally unimodular, hence an LP
                # vertex is integral; this preserves the strict cap while
                # choosing the minimum-distance active donor set.
                edge_row: list[int] = []
                edge_donor: list[int] = []
                edge_slot: list[int] = []
                edge_cost: list[float] = []
                for row, ids in enumerate(row_sources):
                    for sid in ids:
                        donor = donor_lookup[int(sid)]
                        slot = row_slots[row][int(sid)]
                        edge_row.append(row)
                        edge_donor.append(donor)
                        edge_slot.append(slot)
                        edge_cost.append(float(distance[row, slot]))
                n_edges = len(edge_row)
                columns = np.arange(n_edges, dtype=np.int64)
                a_eq = coo_matrix(
                    (np.ones(n_edges), (np.asarray(edge_row), columns)),
                    shape=(n_rows, n_edges),
                ).tocsr()
                a_ub = coo_matrix(
                    (np.ones(n_edges), (np.asarray(edge_donor), columns)),
                    shape=(n_donors, n_edges),
                ).tocsr()
                cost = np.asarray(edge_cost, np.float64)
                positive = cost[cost > 0.0]
                scale = float(np.median(positive)) if len(positive) else 1.0
                normalized_cost = cost / max(scale, EPS)
                # Stable source/slot order resolves exact cost ties without
                # changing any practically distinct distance comparison.
                normalized_cost += np.arange(n_edges, dtype=np.float64) * (
                    1.0e-12 / max(n_edges, 1)
                )
                optimum = linprog(
                    normalized_cost,
                    A_ub=a_ub,
                    b_ub=np.full(n_donors, cap, np.float64),
                    A_eq=a_eq,
                    b_eq=np.full(n_rows, count, np.float64),
                    bounds=(0.0, 1.0),
                    method="highs",
                    options={"presolve": True, "time_limit": 180.0},
                )
                if not optimum.success:
                    raise RuntimeError(
                        "strict donor min-cost flow failed after feasibility: "
                        f"{optimum.message}"
                    )
                fractional = float(
                    np.max(np.minimum(np.abs(optimum.x), np.abs(1.0 - optimum.x)))
                )
                if fractional > 1.0e-6:
                    raise RuntimeError(
                        f"strict donor flow is fractional (max={fractional:.3e})"
                    )
                mask = np.zeros((n_rows, width), bool)
                use = np.zeros(int(np.max(source_row)) + 1, np.int64)
                active_edges = np.flatnonzero(optimum.x > 0.5)
                for edge in active_edges:
                    row = edge_row[int(edge)]
                    donor = edge_donor[int(edge)]
                    slot = edge_slot[int(edge)]
                    sid = int(donor_ids[donor])
                    mask[row, slot] = True
                    use[sid] += 1
                if np.any(mask.sum(axis=1) != count):
                    raise RuntimeError("minimum-cost donor assignment is incomplete")
                objective = float(np.sum(cost[active_edges]))
                return mask, use, int(prefix), objective
            return None

        def attempt(cap: int | None) -> tuple[np.ndarray, np.ndarray] | None:
            mask = np.zeros((n_rows, width), bool)
            max_id = int(np.max(source_row)) if source_row.size else -1
            use = np.zeros(max_id + 1, np.int64)
            for _round in range(count):
                available_count = np.zeros(n_rows, np.int64)
                best_distance = np.full(n_rows, np.inf, np.float64)
                for row in range(n_rows):
                    for pos in order[row]:
                        if not legal[row, pos] or mask[row, pos]:
                            continue
                        sid = int(source_row[row, pos])
                        if cap is None or use[sid] < cap:
                            available_count[row] += 1
                            best_distance[row] = min(
                                best_distance[row], distance[row, pos]
                            )
                if np.any(available_count == 0):
                    return None
                row_order = np.lexsort(
                    (np.arange(n_rows), best_distance, available_count)
                )
                for row in row_order:
                    chosen = -1
                    for pos in order[row]:
                        if not legal[row, pos] or mask[row, pos]:
                            continue
                        sid = int(source_row[row, pos])
                        if cap is None or use[sid] < cap:
                            chosen = int(pos)
                            break
                    if chosen < 0:
                        return None
                    mask[row, chosen] = True
                    use[int(source_row[row, chosen])] += 1
            return mask, use

        if requested is None:
            # Constructed by the vectorized independent-local path above.
            pass
        elif strict_reuse_cap:
            exact = exact_maxflow(requested)
            if exact is None:
                raise RuntimeError(
                    f"strict donor reuse cap {requested} is globally infeasible "
                    f"for side {sign} within retrieval width {width}"
                )
            strict_mask, strict_use, strict_prefix, strict_objective = exact
            result = (strict_mask, strict_use)
            effective = requested
        else:
            effective = requested
            result = attempt(effective)
            while result is None:
                effective = max(effective + 1, int(np.ceil(effective * 1.5)))
                if effective > n_rows:
                    raise RuntimeError("failed to find a feasible donor reuse cap")
                result = attempt(effective)
            # Tighten to the smallest feasible integer cap below the first hit.
            lo, hi = requested, effective
            best = result
            while lo < hi:
                mid = (lo + hi) // 2
                trial = attempt(mid)
                if trial is None:
                    lo = mid + 1
                else:
                    hi = mid
                    best = trial
            effective = lo
            result = best if effective == hi else attempt(effective)
        if result is None:
            raise RuntimeError("donor support allocation failed")
        local_mask, use = result
        selected[:] |= local_mask
        used = use[use > 0]
        cap_records[str(sign)] = {
            "active_slots_per_row": int(count),
            "available_unique_source_cells": int(len(available_ids)),
            "pigeonhole_lower_bound": lower,
            "reuse_cap_requested": requested,
            "reuse_cap_effective": effective,
            "cap_relaxed_for_feasibility": bool(
                requested is not None
                and effective is not None
                and effective > requested
            ),
            "maximum_observed_reuse": int(np.max(used)) if len(used) else 0,
            "allocation_mode": (
                "progressive_global_mincost_flow" if strict_reuse_cap else "greedy"
            ),
            "maxflow_candidate_prefix": (
                int(strict_prefix) if strict_reuse_cap else None
            ),
            "mincost_total_distance": (
                float(strict_objective) if strict_reuse_cap else None
            ),
        }

    if balance_sides:
        if active_support < 2:
            raise ValueError(
                "side-balanced active support requires at least two donors"
            )
        half = active_support // 2
        if allocation_mode in {"equal_fixed", "continuous_capped_taper"}:
            left_count = half
            right_count = active_support - half
        elif allocation_mode == "hard_total_linear":
            right_count = int(np.floor(active_support * float(lambda_right) + 0.5))
            right_count = min(max(right_count, 1), active_support - 1)
            left_count = active_support - right_count
        else:
            left_count = min(
                half,
                max(1, int(np.ceil(active_support * float(lambda_left) - 1.0e-12))),
            )
            right_count = min(
                active_support - half,
                max(1, int(np.ceil(active_support * float(lambda_right) - 1.0e-12))),
            )
        allocate(-1, left_count)
        allocate(1, right_count)
    else:
        left_count, right_count = None, None
        allocate(0, active_support)

    raw = np.where(selected, np.asarray(base, np.float64), 0.0)
    activation = np.where(selected, 1.0, 0.0)
    if balance_sides and allocation_mode == "continuous_capped_taper":
        for sign, mass, count in (
            (-1, float(lambda_left), int(left_count)),
            (1, float(lambda_right), int(right_count)),
        ):
            capacity = float(active_support) * mass
            if sign in ranked_slots:
                activation[np.arange(n_rows)[:, None], ranked_slots[sign]] = np.clip(
                    capacity - np.arange(count, dtype=np.float64), 0.0, 1.0
                )
                continue
            for row in range(n_rows):
                slots = np.flatnonzero(selected[row] & (side[row] == sign))
                order = np.lexsort(
                    (slots, source_row[row, slots], distance[row, slots])
                )
                ranked = slots[order]
                if len(ranked) != count:
                    raise RuntimeError(
                        "selected taper support has the wrong flank size"
                    )
                activation[row, ranked] = np.clip(
                    capacity - np.arange(count, dtype=np.float64), 0.0, 1.0
                )
        raw *= activation
    output = np.zeros_like(raw)
    if balance_sides:
        for sign, mass in ((-1, lambda_left), (1, lambda_right)):
            active = (side == sign) & selected
            denominator = np.sum(np.where(active, raw, 0.0), axis=1, keepdims=True)
            if float(mass) > EPS and np.any(denominator <= 0.0):
                raise RuntimeError("active donor support lost a required flank")
            if float(mass) <= EPS:
                continue
            output += np.divide(
                np.where(active, raw, 0.0),
                denominator,
                out=np.zeros_like(raw),
                where=denominator > 0.0,
            ) * float(mass)
    else:
        denominator = np.sum(raw, axis=1, keepdims=True)
        output = np.divide(
            raw, denominator, out=np.zeros_like(raw), where=denominator > 0.0
        )
    row_error = float(np.max(np.abs(output.sum(axis=1) - 1.0)))
    if row_error > 1.0e-8:
        raise RuntimeError("support-limited donor normalization failed")
    positive = output > 0.0
    positive_left = np.sum(positive & (side == -1), axis=1)
    positive_right = np.sum(positive & (side == 1), axis=1)
    activation_left = np.sum(np.where(side == -1, activation, 0.0), axis=1)
    activation_right = np.sum(np.where(side == 1, activation, 0.0), axis=1)
    return output.astype(np.float32), {
        "bypassed": False,
        "retrieval_width": int(width),
        "active_support": active_support,
        "side_support_allocation": allocation_mode,
        "requested_side_mass": {
            "left": float(lambda_left),
            "right": float(lambda_right),
        },
        "active_left": left_count,
        "active_right": right_count,
        "positive_support": {
            "left_min": int(np.min(positive_left)),
            "left_max": int(np.max(positive_left)),
            "right_min": int(np.min(positive_right)),
            "right_max": int(np.max(positive_right)),
            "total_min": int(np.min(positive_left + positive_right)),
            "total_max": int(np.max(positive_left + positive_right)),
        },
        "activation_mass": {
            "left_min": float(np.min(activation_left)),
            "left_max": float(np.max(activation_left)),
            "right_min": float(np.min(activation_right)),
            "right_max": float(np.max(activation_right)),
        },
        "reuse_cap_multiplier": reuse_cap_multiplier,
        "strict_reuse_cap": bool(strict_reuse_cap),
        "per_side": cap_records,
        "row_sum_error": row_error,
    }


def kernel_weights(
    distance: np.ndarray,
    side: np.ndarray,
    bandwidth: float,
    lambda_left: float,
    lambda_right: float,
    *,
    balance_sides: bool = True,
    kernel: str = "gaussian",
    kernel_power: float = 1.0,
    distance_floor: float = 1.0e-3,
    adaptive_scale_k: int | None = None,
) -> np.ndarray:
    """Compute local donor weights and redistribute mass when one side is missing.

    Other options besides Gaussian and uniform weights include the following.

    * ``inverse_rank`` uses :math:`r^{-p}` after stable distance ranking;
    * ``inverse_distance`` uses :math:`(d/s+d_0)^{-p}`;
    * ``bisquare``/``compact`` uses Tukey's compact biweight on the same
      adaptive row scale as the Gaussian kernel.

    A compact kernel can assign zero score to every legal donor on one side.
    In that case only, the closest donor(s) on that side receive equal fallback
    weights so the prescribed mass on each side is preserved.
    """
    distance = np.asarray(distance, np.float64)
    side = np.asarray(side, np.int8)
    if distance.shape != side.shape or distance.ndim != 2:
        raise ValueError("distance and side must be same-shaped matrices")
    if not np.isfinite(distance).all() or np.any(distance < 0.0):
        raise ValueError("donor distances must be finite and non-negative")
    bandwidth = float(bandwidth)
    power = float(kernel_power)
    floor = float(distance_floor)
    if not np.isfinite(bandwidth) or bandwidth <= 0.0:
        raise ValueError("donor bandwidth must be finite and positive")
    if not np.isfinite(power) or power <= 0.0:
        raise ValueError("donor kernel_power must be finite and positive")
    if not np.isfinite(floor) or floor <= 0.0:
        raise ValueError("donor distance_floor must be finite and positive")

    positive = np.where(distance > 0, distance, np.nan)
    scale_positive = positive
    if adaptive_scale_k is not None:
        adaptive_scale_k = int(adaptive_scale_k)
        if not 1 <= adaptive_scale_k <= distance.shape[1]:
            raise ValueError("adaptive_scale_k must lie within the donor matrix width")
        selected_scale = np.zeros_like(side, dtype=bool)
        if balance_sides:
            left_count = adaptive_scale_k // 2
            right_count = adaptive_scale_k - left_count
            if left_count < 1 or right_count < 1:
                raise ValueError(
                    "side-balanced adaptive_scale_k must retain both flanks"
                )
            for sign, count in ((-1, left_count), (1, right_count)):
                available = np.sum(side == sign, axis=1)
                if np.any(available < count):
                    raise ValueError(
                        "adaptive scale support exceeds an available donor flank"
                    )
                legal_distance = np.where(side == sign, distance, np.inf)
                order = np.argsort(legal_distance, axis=1, kind="stable")
                selected_scale[
                    np.arange(len(distance))[:, None], order[:, :count]
                ] = True
        else:
            order = np.argsort(distance, axis=1, kind="stable")
            selected_scale[
                np.arange(len(distance))[:, None], order[:, :adaptive_scale_k]
            ] = True
        scale_positive = np.where(selected_scale, positive, np.nan)

    def adaptive_scale() -> np.ndarray:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            sigma = np.nanmedian(scale_positive, axis=1)
            fallback = np.nanmedian(scale_positive)
        if not np.isfinite(fallback) or fallback <= 0.0:
            fallback = 1.0
        sigma = np.where(np.isfinite(sigma) & (sigma > 0), sigma, fallback)
        return np.maximum(sigma, EPS)

    if kernel == "gaussian":
        sigma = adaptive_scale()
        score = np.exp(-0.5 * (distance / (bandwidth * sigma[:, None])) ** 2)
    elif kernel == "uniform":
        score = np.ones_like(distance, np.float64)
    elif kernel == "inverse_rank":
        order = np.argsort(distance, axis=1, kind="stable")
        rank = np.empty_like(order, np.int64)
        np.put_along_axis(
            rank,
            order,
            np.broadcast_to(np.arange(1, distance.shape[1] + 1), order.shape),
            axis=1,
        )
        score = np.power(rank.astype(np.float64), -power)
    elif kernel == "inverse_distance":
        sigma = adaptive_scale()
        scaled = distance / sigma[:, None]
        score = np.power(scaled + floor, -power)
    elif kernel in {"bisquare", "compact"}:
        sigma = adaptive_scale()
        scaled = distance / (bandwidth * sigma[:, None])
        score = np.square(np.maximum(1.0 - np.square(scaled), 0.0))
    else:
        raise ValueError(f"unknown donor kernel: {kernel}")

    if kernel in {"bisquare", "compact"}:
        # Repair only empty compact supports.  The fallback remains local and
        # deterministic; ties at the minimum distance share equal raw score.
        masks = (-1, 1) if balance_sides else (0,)
        for sign in masks:
            legal = np.ones_like(side, bool) if sign == 0 else side == sign
            empty = np.any(legal, axis=1) & ~np.any((score > 0.0) & legal, axis=1)
            if not np.any(empty):
                continue
            legal_distance = np.where(legal, distance, np.inf)
            closest = np.min(legal_distance, axis=1, keepdims=True)
            fallback = empty[:, None] & legal & (legal_distance == closest)
            score[fallback] = 1.0

    output = np.zeros_like(score)
    if balance_sides:
        both = np.any(side < 0, axis=1) & np.any(side > 0, axis=1)
        for sign, mass in ((-1, lambda_left), (1, lambda_right)):
            active = (side == sign) & both[:, None]
            denominator = np.sum(np.where(active, score, 0.0), axis=1, keepdims=True)
            output += (
                np.divide(
                    np.where(active, score, 0.0),
                    denominator,
                    out=np.zeros_like(score),
                    where=denominator > 0,
                )
                * mass
            )
        fallback_rows = ~both
        active = np.ones_like(side, bool) & fallback_rows[:, None]
        denominator = np.sum(np.where(active, score, 0.0), axis=1, keepdims=True)
        output += np.divide(
            np.where(active, score, 0.0),
            denominator,
            out=np.zeros_like(score),
            where=denominator > 0,
        )
    else:
        denominator = np.sum(score, axis=1, keepdims=True)
        output = np.divide(
            score, denominator, out=np.zeros_like(score), where=denominator > 0
        )
    if np.max(np.abs(output.sum(axis=1) - 1.0)) > 1.0e-8:
        raise RuntimeError("kernel weight row normalization failed")
    return output.astype(np.float32)


def aggregate(
    value: np.ndarray,
    candidate: np.ndarray,
    weight: np.ndarray,
    batch: int = 1024,
) -> np.ndarray:
    """Weighted donor aggregation with bounded temporary memory."""
    value = np.asarray(value)
    candidate = np.asarray(candidate, np.int64)
    weight = np.asarray(weight)
    output = np.empty((len(candidate), value.shape[1]), np.float32)
    for start in range(0, len(candidate), int(batch)):
        stop = min(len(candidate), start + int(batch))
        output[start:stop] = np.einsum(
            "nk,nkd->nd",
            weight[start:stop],
            value[candidate[start:stop]],
            optimize=True,
        )
    return output
