"""Allocate points to sections and select representative medoids."""
from __future__ import annotations
from concurrent.futures import Executor
import math
import time
from typing import Callable
import numpy as np
from scipy import sparse
from scipy.optimize import linprog
from scipy.spatial import cKDTree

EPS = 1e-12


def _capacity_bounds(
    point_count: int, center_count: int, relaxation: float
) -> tuple[int, int]:
    """Bound cluster sizes around the mean number of points per center.

    Zero relaxation uses the floor and ceiling of the mean. Positive
    relaxation widens the bounds while keeping every cluster nonempty.
    """
    relaxation = float(relaxation)
    if not 0.0 <= relaxation < 1.0:
        raise ValueError("capacity_relaxation must be in [0, 1)")
    if point_count < center_count or center_count < 1:
        raise ValueError("capacity bounds require 1 <= centers <= points")
    if relaxation == 0.0:
        return (point_count // center_count, int(math.ceil(point_count / center_count)))
    target = point_count / center_count
    lower = max(1, int(math.floor((1.0 - relaxation) * target)))
    upper = max(lower, int(math.ceil((1.0 + relaxation) * target)))
    lower = min(lower, point_count // center_count)
    upper = max(upper, int(math.ceil(point_count / center_count)))
    return (lower, upper)


def _tail_cost(
    squared_distance: np.ndarray, weight: float, threshold: float | None
) -> np.ndarray:
    squared_distance = np.asarray(squared_distance, np.float64)
    if float(weight) == 0.0:
        return squared_distance
    if threshold is None or not np.isfinite(threshold):
        raise ValueError("positive tail_loss_weight requires a finite threshold")
    return squared_distance + float(weight) * np.maximum(
        squared_distance - float(threshold), 0.0
    )


def _standardize(coords: np.ndarray, mode: str = "median_iqr") -> np.ndarray:
    coords = np.asarray(coords, np.float64)
    if mode == "none":
        return coords.copy()
    if mode != "median_iqr":
        raise ValueError(f"unknown coordinate scaling mode: {mode}")
    median = np.median(coords, axis=0)
    scale = np.quantile(coords, 0.75, axis=0) - np.quantile(coords, 0.25, axis=0)
    active = scale > 1e-08
    if not active.any():
        raise RuntimeError("all coordinate dimensions are constant")
    return (coords[:, active] - median[active]) / scale[active]


def _partition(value: np.ndarray, count: int, original: np.ndarray) -> list[np.ndarray]:
    (cells, stack) = ([], [(np.arange(len(value), dtype=np.int64), int(count))])
    while stack:
        (index, wanted) = stack.pop()
        if wanted == 1:
            cells.append(index)
            continue
        first = wanted // 2
        second = wanted - first
        axis = int(np.argmax(np.ptp(value[index], axis=0)))
        ordered = index[np.lexsort((original[index], value[index, axis]))]
        size = min(
            max(int(round(len(index) * first / wanted)), first), len(index) - second
        )
        stack.extend(((ordered[size:], second), (ordered[:size], first)))
    return cells


def _initial(
    value: np.ndarray, count: int, original: np.ndarray
) -> tuple[np.ndarray, np.ndarray, float]:
    cells = _partition(value, count, original)
    label = np.empty(len(value), np.int64)
    medoid = np.empty(count, np.int64)
    for cluster, index in enumerate(cells):
        label[index] = cluster
        mean = value[index].mean(axis=0)
        distance = np.sum((value[index] - mean) ** 2, axis=1)
        medoid[cluster] = index[np.lexsort((original[index], distance))[0]]
    objective = float(np.sum((value - value[medoid[label]]) ** 2))
    return (medoid, label, objective)


def _assignment(
    value: np.ndarray,
    medoid: np.ndarray,
    old_label: np.ndarray,
    width: int,
    time_limit: float,
    *,
    enforce_ownership: bool = False,
    capacity_relaxation: float = 0.0,
    tail_loss_weight: float = 0.0,
    tail_quantile: float = 0.9,
    query_workers: int = -1,
) -> tuple[np.ndarray, dict]:
    started = time.perf_counter()
    (point_count, center_count) = (len(value), len(medoid))
    k = min(int(width), center_count)
    neighbor = cKDTree(value[medoid]).query(value, k=k, workers=query_workers)[1]
    if k == 1:
        neighbor = neighbor[:, None]
    incumbent_added = int(np.sum(~np.any(neighbor == old_label[:, None], axis=1)))
    row = np.concatenate((np.repeat(np.arange(point_count), k), np.arange(point_count)))
    col = np.concatenate((neighbor.ravel(), old_label))
    ownership_edges_added = 0
    if enforce_ownership:
        owner_row = np.asarray(medoid, np.int64)
        owner_col = np.arange(center_count, dtype=np.int64)
        existing = set(
            (row.astype(np.int64) * center_count + col.astype(np.int64)).tolist()
        )
        ownership_edges_added = int(
            np.sum(
                [
                    int(r) * center_count + int(c) not in existing
                    for (r, c) in zip(owner_row, owner_col)
                ]
            )
        )
        row = np.concatenate((row, owner_row))
        col = np.concatenate((col, owner_col))
    code = np.unique(row.astype(np.int64) * center_count + col.astype(np.int64))
    (row, col) = (code // center_count, code % center_count)
    if enforce_ownership:
        owner = np.full(point_count, -1, np.int64)
        owner[np.asarray(medoid, np.int64)] = np.arange(center_count, dtype=np.int64)
        legal = (owner[row] < 0) | (col == owner[row])
        (row, col) = (row[legal], col[legal])
    realized_degree = np.bincount(row, minlength=point_count)
    squared_cost = np.sum((value[row] - value[medoid[col]]) ** 2, axis=1)
    tail_loss_weight = float(tail_loss_weight)
    tail_quantile = float(tail_quantile)
    if tail_loss_weight < 0.0:
        raise ValueError("tail_loss_weight must be non-negative")
    if not 0.0 < tail_quantile < 1.0:
        raise ValueError("tail_quantile must be in (0, 1)")
    tail_threshold = None
    if tail_loss_weight > 0.0:
        incumbent_cost = np.sum(
            (value - value[medoid[np.asarray(old_label, np.int64)]]) ** 2, axis=1
        )
        tail_threshold = float(np.quantile(incumbent_cost, tail_quantile))
    cost = _tail_cost(squared_cost, tail_loss_weight, tail_threshold)
    variable = np.arange(len(cost))
    point = sparse.coo_matrix(
        (np.ones(len(cost)), (row, variable)), shape=(point_count, len(cost))
    ).tocsr()
    center = sparse.coo_matrix(
        (np.ones(len(cost)), (col, variable)), shape=(center_count, len(cost))
    ).tocsr()
    (lower, upper) = _capacity_bounds(
        point_count, center_count, float(capacity_relaxation)
    )
    result = linprog(
        cost,
        A_ub=sparse.vstack((center, -center)),
        b_ub=np.r_[np.full(center_count, upper), np.full(center_count, -lower)],
        A_eq=point,
        b_eq=np.ones(point_count),
        bounds=(0.0, 1.0),
        method="highs",
        options={"presolve": True, "time_limit": float(time_limit)},
    )
    if not result.success:
        raise RuntimeError(f"balanced assignment failed: {result.message}")
    solution = np.asarray(result.x)
    active = solution > 0.5
    fractionality = float(np.max(np.minimum(solution, 1.0 - solution)))
    if active.sum() != point_count or fractionality > 1e-06:
        raise RuntimeError("assignment LP was not integral")
    label = np.full(point_count, -1, np.int64)
    label[row[active]] = col[active]
    sizes = np.bincount(label, minlength=center_count)
    if np.any(sizes < lower) or np.any(sizes > upper):
        raise RuntimeError("assignment violates configured capacity bounds")
    ownership_violations = int(
        np.sum(label[np.asarray(medoid, np.int64)] != np.arange(center_count))
    )
    if enforce_ownership and ownership_violations:
        raise RuntimeError("assignment violates medoid ownership")
    return (
        label,
        {
            "assignment_seconds": time.perf_counter() - started,
            "assignment_edges": len(cost),
            "fractionality": fractionality,
            "capacitated": True,
            "linear_program_called": True,
            "solver": "HiGHS_capacitated_assignment",
            "lp_width_effective": int(k),
            "incumbent_edges_added": incumbent_added,
            "candidate_degree_min": int(realized_degree.min()),
            "candidate_degree_max": int(realized_degree.max(initial=0)),
            "time_limit_effective": float(time_limit),
            "capacity_relaxation": float(capacity_relaxation),
            "capacity_lower": int(lower),
            "capacity_upper": int(upper),
            "cluster_size_quantiles": np.quantile(
                sizes, [0, 0.25, 0.5, 0.75, 1]
            ).tolist(),
            "ownership_constraints": bool(enforce_ownership),
            "ownership_edges_added": int(ownership_edges_added),
            "ownership_violations": int(ownership_violations),
            "tail_loss_weight": tail_loss_weight,
            "tail_quantile": tail_quantile,
            "tail_threshold_squared_distance": tail_threshold,
            "tail_loss_applied": bool(tail_loss_weight > 0.0),
        },
    )


def _medoids(
    value: np.ndarray,
    label: np.ndarray,
    old_medoid: np.ndarray,
    width: int,
    time_limit: float,
    *,
    query_workers: int = -1,
) -> tuple[np.ndarray, float, dict]:
    started = time.perf_counter()
    (center_count, point_count) = (len(old_medoid), len(value))
    sizes = np.bincount(label, minlength=center_count)
    sums = np.zeros((center_count, value.shape[1]))
    np.add.at(sums, label, value)
    means = sums / sizes[:, None]
    k = min(int(width), point_count)
    neighbor = cKDTree(value).query(means, k=k, workers=query_workers)[1]
    if k == 1:
        neighbor = neighbor[:, None]
    incumbent_added = int(np.sum(~np.any(neighbor == old_medoid[:, None], axis=1)))
    row = np.concatenate(
        (np.repeat(np.arange(center_count), k), np.arange(center_count))
    )
    col = np.concatenate((neighbor.ravel(), old_medoid))
    code = np.unique(row.astype(np.int64) * point_count + col.astype(np.int64))
    (row, col) = (code // point_count, code % point_count)
    realized_degree = np.bincount(row, minlength=center_count)
    cost = sizes[row] * np.sum((means[row] - value[col]) ** 2, axis=1)
    variable = np.arange(len(cost))
    cluster = sparse.coo_matrix(
        (np.ones(len(cost)), (row, variable)), shape=(center_count, len(cost))
    ).tocsr()
    point = sparse.coo_matrix(
        (np.ones(len(cost)), (col, variable)), shape=(point_count, len(cost))
    ).tocsr()
    result = linprog(
        cost,
        A_ub=point,
        b_ub=np.ones(point_count),
        A_eq=cluster,
        b_eq=np.ones(center_count),
        bounds=(0.0, 1.0),
        method="highs",
        options={"presolve": True, "time_limit": float(time_limit)},
    )
    medoid_retry = None
    if (
        not result.success
        and result.status == 4
        and "HiGHS Status 15" in str(result.message)
    ):
        # Some HiGHS builds report an unknown presolve status on a feasible
        # matching LP. Retry that exact LP once without presolve; the initial
        # solve and every successful path retain the original configuration.
        medoid_retry = {
            "initial_status": int(result.status),
            "initial_message": str(result.message),
            "retry_method": "highs",
            "retry_presolve": False,
            "objective_and_constraints_unchanged": True,
        }
        result = linprog(
            cost,
            A_ub=point,
            b_ub=np.ones(point_count),
            A_eq=cluster,
            b_eq=np.ones(center_count),
            bounds=(0.0, 1.0),
            method="highs",
            options={"presolve": False, "time_limit": float(time_limit)},
        )
        medoid_retry["retry_status"] = int(result.status)
        medoid_retry["retry_message"] = str(result.message)
    if not result.success:
        raise RuntimeError(f"medoid matching failed: {result.message}")
    solution = np.asarray(result.x)
    if medoid_retry is not None:
        # A recovered result must also satisfy the original LP explicitly.
        residual = max(
            float(np.max(np.abs(cluster @ solution - 1.0))),
            float(np.max(np.maximum(point @ solution - 1.0, 0.0))),
            float(np.max(np.maximum(-solution, 0.0))),
            float(np.max(np.maximum(solution - 1.0, 0.0))),
        )
        if not np.isfinite(solution).all() or residual > 1e-06:
            raise RuntimeError("recovered medoid LP violates feasibility")
        medoid_retry["constraint_max_residual"] = residual
    active = solution > 0.5
    fractionality = float(np.max(np.minimum(solution, 1.0 - solution)))
    if active.sum() != center_count or fractionality > 1e-06:
        raise RuntimeError("medoid LP was not integral")
    medoid = np.full(center_count, -1, np.int64)
    medoid[row[active]] = col[active]
    if len(np.unique(medoid)) != center_count:
        raise RuntimeError("medoids are not unique")
    objective = float(np.sum((value - value[medoid[label]]) ** 2))
    return (
        medoid,
        objective,
        {
            "medoid_seconds": time.perf_counter() - started,
            "medoid_edges": len(cost),
            "medoid_fractionality": fractionality,
            "unique_medoids": True,
            "medoid_linear_program_called": True,
            "medoid_solver": "HiGHS_unique_medoid_matching",
            "medoid_lp_width_effective": int(k),
            "medoid_incumbent_edges_added": incumbent_added,
            "medoid_candidate_degree_min": int(realized_degree.min()),
            "medoid_candidate_degree_max": int(realized_degree.max(initial=0)),
            "medoid_time_limit_effective": float(time_limit),
            "medoid_presolve_fallback": medoid_retry,
        },
    )


def _solve_side(
    coords: np.ndarray, quota: int, original: np.ndarray, config: dict
) -> tuple[np.ndarray, list[dict], dict]:
    if quota < 1 or quota > len(coords):
        raise ValueError(f"side quota {quota} is outside [1, {len(coords)}]")
    scaling = str(config.get("coordinate_scaling", "median_iqr"))
    value = _standardize(coords, scaling)
    mode = str(config.get("point_selection_mode", "balanced_matching"))
    if mode not in {"balanced_matching", "trusted_incluster"}:
        raise ValueError(f"unknown point_selection_mode: {mode}")
    trusted = mode == "trusted_incluster"
    capacity_relaxation = float(config.get("capacity_relaxation", 0.0))
    tail_loss_weight = float(config.get("tail_loss_weight", 0.0))
    tail_quantile = float(config.get("tail_quantile", 0.9))
    safety_weight = float(config.get("safety_weight", 0.0))
    trusted_alpha = float(config.get("trusted_alpha", 0.0))
    density_k = int(config.get("density_k", 20))
    if not 0.0 <= trusted_alpha < 1.0:
        raise ValueError("trusted_alpha must be in [0, 1)")
    if density_k < 1:
        raise ValueError("density_k must be positive")
    if (tail_loss_weight > 0.0 or safety_weight > 0.0 or trusted_alpha > 0.0) and (
        not trusted
    ):
        raise ValueError(
            "tail/safety controls require point_selection_mode=trusted_incluster"
        )
    started = time.perf_counter()
    (medoid, label, objective) = _initial(value, quota, original)
    initial = objective
    history = []
    stop = "max_iterations"
    capacitated = bool(config.get("capacity_balance", True))
    for iteration in range(1, int(config["max_iterations"]) + 1):
        (label, assignment_audit) = _assignment(
            value,
            medoid,
            label,
            config["lp_width"],
            config["time_limit"],
            enforce_ownership=trusted,
            capacity_relaxation=capacity_relaxation,
            tail_loss_weight=tail_loss_weight,
            tail_quantile=tail_quantile,
            query_workers=config.get("query_workers", -1),
        )
        (new_medoid, new_objective, medoid_audit) = _medoids(
            value,
            label,
            medoid,
            config["lp_width"],
            config["time_limit"],
            query_workers=config.get("query_workers", -1),
        )
        improvement = (objective - new_objective) / max(objective, EPS)
        unchanged = np.array_equal(new_medoid, medoid)
        history.append(
            {
                "iteration": iteration,
                "objective": new_objective,
                "relative_improvement": improvement,
                **assignment_audit,
                **medoid_audit,
            }
        )
        (medoid, objective) = (new_medoid, new_objective)
        if unchanged:
            stop = "medoids_unchanged"
            break
        if (
            not trusted
            and improvement < float(config["relative_tolerance"])
            or (
                trusted
                and improvement >= 0.0
                and (improvement < float(config["relative_tolerance"]))
            )
        ):
            stop = "relative_tolerance"
            break
    (lower, upper) = _capacity_bounds(len(value), quota, capacity_relaxation)
    final_sizes = np.bincount(label, minlength=quota)
    final_ownership_violations = int(
        np.sum(label[medoid] != np.arange(quota, dtype=np.int64))
    )
    if capacitated and (np.any(final_sizes < lower) or np.any(final_sizes > upper)):
        raise RuntimeError("final point clusters violate capacity bounds")
    return (
        original[medoid],
        history,
        {
            "quota": int(quota),
            "pool_count": len(coords),
            "iterations": len(history),
            "stop_reason": stop,
            "initial_objective": initial,
            "final_objective": objective,
            "optimization_seconds": time.perf_counter() - started,
            "solver_seconds": sum(
                (
                    item["assignment_seconds"] + item["medoid_seconds"]
                    for item in history
                )
            ),
            "coordinate_scaling": scaling,
            "capacity_balance": capacitated,
            "capacity_solver_called": capacitated,
            "max_iterations_configured": int(config["max_iterations"]),
            "lp_width_requested": int(config["lp_width"]),
            "lp_width_effective": int(config["lp_width"]) if capacitated else None,
            "time_limit_requested": float(config["time_limit"]),
            "time_limit_effective": float(config["time_limit"])
            if capacitated
            else None,
            "point_selection_mode": mode,
            "medoid_ownership_enforced": trusted,
            "final_ownership_violations": final_ownership_violations,
            "capacity_relaxation": capacity_relaxation,
            "capacity_lower": int(lower),
            "capacity_upper": int(upper),
            "final_cluster_size_quantiles": np.quantile(
                final_sizes, [0, 0.25, 0.5, 0.75, 1]
            ).tolist(),
            "safety_weight": safety_weight,
            "trusted_alpha": trusted_alpha,
            "tail_loss_weight": tail_loss_weight,
            "tail_quantile": tail_quantile,
        },
    )


def _side_quotas(
    left: str, right: str, n_left: int, n_right: int, t: float, count: int, config: dict
) -> tuple[int, int, str, dict]:
    mode = config.get("side_quota_mode", "depth_density")
    if mode != "depth_density":
        raise ValueError("Expected depth_density allocation")
    # CV keeps the relative abundance of the full sections. The sampled
    # pools determine how many distinct points each side can contribute.
    full_left, full_right = config.get("allocation_counts", (n_left, n_right))
    mass_left = (
        full_left
        * (1.0 - float(t))
        / max(full_left * (1.0 - float(t)) + full_right * float(t), EPS)
    )
    nominal_left = int(np.floor(count * mass_left + 0.5))
    lower = max(1, int(count) - int(n_right))
    upper = min(int(n_left), int(count) - 1)
    if lower > upper:
        raise ValueError(
            f"no two-sided unique quota exists: count={count}, n_left={n_left}, n_right={n_right}, feasible_left_interval=[{lower}, {upper}]"
        )
    q_left = int(np.clip(nominal_left, lower, upper))
    q_right = int(count - q_left)
    mode += "+feasible_projection" if q_left != nominal_left else "+feasible_noop"
    quota_audit = {
        "side_quota_nominal": {
            left: nominal_left,
            right: int(count - nominal_left),
        },
        "side_quota_feasible_interval_left": [lower, upper],
        "side_quota_projection_shifted_rows": int(q_left - nominal_left),
    }
    if q_left + q_right != int(count):
        raise ValueError("side quotas do not sum to requested count")
    return (q_left, q_right, mode, quota_audit)


def select_points(
    pool: dict,
    left: str,
    right: str,
    t: float,
    count: int,
    planar: bool,
    config: dict,
    *,
    executor: Executor | None = None,
    on_submit: Callable | None = None,
) -> tuple[np.ndarray, dict]:
    """Select actual warped medoids while retaining their pool identities."""
    side = np.asarray(pool["side"]).astype(str)
    (n_left, n_right) = (int(np.sum(side == left)), int(np.sum(side == right)))
    (q_left, q_right, quota_mode, quota_audit) = _side_quotas(
        left, right, n_left, n_right, t, int(count), config
    )
    dimensions = slice(0, 2) if planar else slice(0, 3)
    mode = str(config.get("point_selection_mode", "balanced_matching"))
    (selected, audits, histories) = ([], {}, [])
    jobs = []
    try:
        for name, quota in ((left, q_left), (right, q_right)):
            index = np.flatnonzero(side == name)
            coords = np.asarray(pool["coords"])[index, dimensions]
            if executor is None:
                task = _solve_side(coords, quota, index, config)
            else:
                task = executor.submit(
                    _solve_side, coords, quota, index, dict(config, query_workers=1)
                )
            jobs.append((name, task))
        if executor is not None and on_submit is not None:
            on_submit()
        # Retain flank order even when the second solve finishes first.
        solved = [
            (name, task if executor is None else task.result()) for name, task in jobs
        ]
    except BaseException:
        if executor is not None:
            for _, task in jobs:
                task.cancel()
        raise
    for name, (choice, history, audit) in solved:
        selected.append(choice)
        audits[name] = audit
        histories.extend(({"side": name, **row} for row in history))
    result = np.sort(np.concatenate(selected).astype(np.int64))
    if len(result) != count or len(np.unique(result)) != count:
        raise RuntimeError("selected point count/uniqueness failure")
    capacitated = bool(config.get("capacity_balance", True))
    return (
        result,
        {
            "method": "trusted_incluster_capacitated_medoids"
            if capacitated and mode == "trusted_incluster"
            else "balanced_squared_distance_capacitated_k_medoids"
            if capacitated
            else "deterministic_unbalanced_voronoi_k_medoids",
            "point_selection_mode": mode,
            "side_quota": {left: q_left, right: q_right},
            "side_quota_mode": quota_mode,
            "side": audits,
            "history": histories,
            "total_seconds": sum(
                (audit["optimization_seconds"] for audit in audits.values())
            ),
            "capacity_balance": capacitated,
            "capacity_solver_called": capacitated,
            "max_iterations_configured": int(config["max_iterations"]),
            "lp_width_requested": int(config["lp_width"]),
            "lp_width_effective": int(config["lp_width"]) if capacitated else None,
            "time_limit_requested": float(config["time_limit"]),
            "time_limit_effective": float(config["time_limit"])
            if capacitated
            else None,
            "capacity_relaxation": float(config.get("capacity_relaxation", 0.0)),
            "medoid_ownership_enforced": mode == "trusted_incluster",
            "density_k": int(config.get("density_k", 20)),
            "trusted_alpha": float(config.get("trusted_alpha", 0.0)),
            "safety_weight": float(config.get("safety_weight", 0.0)),
            "tail_loss_weight": float(config.get("tail_loss_weight", 0.0)),
            "tail_quantile": float(config.get("tail_quantile", 0.9)),
        },
    )
