"""Hierarchical source anchors and region-regularized moving least squares."""
from __future__ import annotations
from copy import deepcopy
import time
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from .envelope import inplane_relaxation_field
from .neighborhoods import (
    estimate_lattice_spacing,
    hybrid_within_side_query,
    masked_label_histogram,
)

EPS = 1e-12


def _nonself_neighbors(xy: np.ndarray, k: int) -> np.ndarray:
    count = min(int(k) + 1, len(xy))
    index = cKDTree(np.asarray(xy, np.float64)).query(xy, k=count, workers=-1)[1]
    if count == 1:
        return np.empty((len(xy), 0), np.int64)
    return np.asarray(index[:, 1:], np.int64)


def _context_histogram(
    xy: np.ndarray, label_id: np.ndarray, classes: int, k: int
) -> np.ndarray:
    neighbor = _nonself_neighbors(xy, k)
    output = np.zeros((len(xy), int(classes)), np.float32)
    if neighbor.shape[1] == 0:
        return output
    values = np.asarray(label_id, np.int64)[neighbor]
    for label in range(int(classes)):
        output[:, label] = np.mean(values == label, axis=1)
    return output


def _soft_context_histogram(
    xy: np.ndarray, probability: np.ndarray, classes: int, k: int
) -> np.ndarray:
    """Average label probabilities over the neighbors within each section.

    Candidate pairs across sections still use the assigned class labels.
    """
    probability = np.asarray(probability, np.float32)
    if probability.shape != (len(xy), int(classes)):
        raise ValueError("context probability has the wrong shape")
    if not np.all(np.isfinite(probability)) or np.any(probability < 0.0):
        raise ValueError("context probability is non-finite or negative")
    mass = probability.sum(axis=1)
    if np.any(np.abs(mass - 1.0) > 1e-06):
        raise ValueError("context probability rows must sum to one")
    neighbor = _nonself_neighbors(xy, k)
    if neighbor.shape[1] == 0:
        return np.zeros((len(xy), int(classes)), np.float32)
    return probability[neighbor].mean(axis=1, dtype=np.float32)


def _masked_soft_context_histogram(
    probability: np.ndarray,
    neighbor_index: np.ndarray,
    neighbor_mask: np.ndarray,
    classes: int,
) -> np.ndarray:
    """Probability analogue of ``masked_label_histogram`` for hybrid KNN."""
    probability = np.asarray(probability, np.float32)
    index = np.asarray(neighbor_index, np.int64)
    mask = np.asarray(neighbor_mask, bool)
    if probability.ndim != 2 or probability.shape[1] != int(classes):
        raise ValueError("context probability has the wrong shape")
    if index.ndim != 2 or index.shape != mask.shape:
        raise ValueError("neighbor index/mask shape mismatch")
    if np.any(mask & ((index < 0) | (index >= len(probability)))):
        raise ValueError("valid context neighbor falls outside source rows")
    if not np.all(np.isfinite(probability)) or np.any(probability < 0.0):
        raise ValueError("context probability is non-finite or negative")
    if np.any(np.abs(probability.sum(axis=1) - 1.0) > 1e-06):
        raise ValueError("context probability rows must sum to one")
    safe = np.where(mask, index, 0)
    values = probability[safe] * mask[..., None]
    count = mask.sum(axis=1, keepdims=True, dtype=np.int64)
    return np.divide(
        values.sum(axis=1, dtype=np.float32),
        count,
        out=np.zeros((len(index), int(classes)), np.float32),
        where=count > 0,
    )


def _context_view(
    xy: np.ndarray,
    label_id: np.ndarray,
    soft_label: np.ndarray,
    classes: int,
    config: dict,
    stable_ids: np.ndarray,
) -> tuple[np.ndarray, dict]:
    """Build the local class distribution around each point.

    Fixed-size neighborhoods use the nearest K points. The hybrid mode
    also constrains the neighborhood radius.
    """
    mode = str(config.get("context_neighborhood_mode", "fixed_k"))
    label_mode = str(config.get("context_label_mode", "hard"))
    if label_mode not in {"hard", "soft"}:
        raise ValueError(f"unknown context label mode: {label_mode}")
    soft_label = np.asarray(soft_label, np.float32)
    hard_one_hot = np.eye(int(classes), dtype=np.float32)[
        np.asarray(label_id, np.int64)
    ]
    non_onehot = np.max(np.abs(soft_label - hard_one_hot), axis=1) > 1e-07
    label_audit = {
        "label_mode": label_mode,
        "source_soft_non_onehot_count": int(np.count_nonzero(non_onehot)),
        "source_soft_non_onehot_fraction": float(np.mean(non_onehot)),
        "source_soft_argmax_hard_agreement": float(
            np.mean(soft_label.argmax(axis=1) == np.asarray(label_id, np.int64))
        ),
    }
    if mode in {"fixed_k", "shell_fixed_k"}:
        context_k = int(config["context_k"])
        context = (
            _context_histogram(xy, label_id, classes, context_k)
            if label_mode == "hard"
            else _soft_context_histogram(xy, soft_label, classes, context_k)
        )
        return (
            context,
            {
                "mode": mode,
                "context_k": context_k,
                "context_k_consumed": True,
                "fixed_k_arithmetic": True,
                **label_audit,
            },
        )
    if mode != "hybrid_radius_k":
        raise ValueError(f"unknown context neighborhood mode: {mode}")
    multiplier = config.get("context_radius_multiplier")
    k_min = config.get("context_k_min")
    k_max = config.get("context_k_max")
    if multiplier is None or k_min is None or k_max is None:
        raise ValueError(
            "hybrid_radius_k requires context_radius_multiplier, context_k_min and context_k_max"
        )
    spacing_audit = estimate_lattice_spacing(
        xy, degree_tolerance=float(config.get("context_spacing_degree_tolerance", 0.08))
    )
    radius = float(multiplier) * float(spacing_audit["spacing"])
    query = hybrid_within_side_query(
        xy,
        xy,
        radius=radius,
        k_min=int(k_min),
        k_max=int(k_max),
        exclude_index=np.arange(len(xy), dtype=np.int64),
        stable_ids=stable_ids,
    )
    context = (
        masked_label_histogram(label_id, query["index"], query["mask"], classes)
        if label_mode == "hard"
        else _masked_soft_context_histogram(
            soft_label, query["index"], query["mask"], classes
        )
    )
    return (
        context,
        {
            "mode": mode,
            "context_k": int(config["context_k"]),
            "context_k_consumed": False,
            "fixed_k_arithmetic": False,
            "spacing": float(spacing_audit["spacing"]),
            "spacing_mad": float(spacing_audit["mad"]),
            "radius_multiplier": float(multiplier),
            "radius": radius,
            "k_min": int(k_min),
            "k_max": int(k_max),
            "count_quantiles": query["audit"]["count_quantiles"],
            "radius_count_quantiles": query["audit"]["radius_count_quantiles"],
            "fallback_row_count": query["audit"]["fallback_row_count"],
            "fallback_fraction": query["audit"]["fallback_fraction"],
            "cap_truncated_row_count": query["audit"]["cap_truncated_row_count"],
            "cap_truncated_fraction": query["audit"]["cap_truncated_fraction"],
            "tie_at_cap_row_count": query["audit"]["tie_at_cap_row_count"],
            **label_audit,
        },
    )


def _boundary_score(xy: np.ndarray, label_id: np.ndarray, k: int) -> np.ndarray:
    xy = np.asarray(xy, np.float64)
    labels = np.asarray(label_id, np.int64)
    output = np.full(len(xy), np.nan, np.float32)
    for label in np.unique(labels):
        rows = np.flatnonzero(labels == label)
        if len(rows) < 4:
            continue
        kk = min(int(k) + 1, len(rows))
        neighbor = cKDTree(xy[rows]).query(xy[rows], k=kk, workers=-1)[1][:, 1:]
        delta = xy[rows][neighbor] - xy[rows, None, :]
        norm = np.linalg.norm(delta, axis=2, keepdims=True)
        norm[norm <= 1e-08] = 1.0
        output[rows] = np.linalg.norm((delta / norm).mean(axis=1), axis=1).astype(
            np.float32
        )
    finite = np.isfinite(output)
    output[~finite] = float(np.median(output[finite])) if finite.any() else 0.0
    return output


def _views(
    source: dict, left: str, right: str, feature: np.ndarray, config: dict
) -> dict:
    slices = np.asarray(source["slice_id"]).astype(str)
    use_boundary_cost = bool(config.get("cost_boundary", True))
    result = {}
    for side in (left, right):
        row = np.flatnonzero(slices == side)
        if not len(row):
            raise RuntimeError(f"empty direct flank {side}")
        xy = np.asarray(source["coords"][row, :2], np.float32)
        labels = np.asarray(source["label_id"][row], np.int32)
        if "cell_id" in source:
            stable_ids = np.asarray(source["cell_id"])[row].astype(str)
            if len(np.unique(stable_ids)) != len(stable_ids):
                stable_ids = row.astype(np.int64)
        else:
            stable_ids = row.astype(np.int64)
        (context, context_audit) = _context_view(
            xy,
            labels,
            np.asarray(source["soft_label"][row], np.float32)
            if "soft_label" in source
            else np.eye(len(source["label_names"]), dtype=np.float32)[labels],
            len(source["label_names"]),
            config,
            stable_ids,
        )
        view = {
            "row": row.astype(np.int64),
            "coords": np.asarray(source["coords"][row], np.float32),
            "label_id": labels,
            "feature": np.asarray(feature[row], np.float32),
            "context": context,
            "context_neighborhood_audit": context_audit,
        }
        if use_boundary_cost:
            view["boundary"] = _boundary_score(xy, labels, int(config["boundary_k"]))
        result[side] = view
    return result


def _candidate_table(
    a: dict,
    b: dict,
    candidate_k: int,
    coordinate_quantile: float = 0.9,
    *,
    coordinate_reference_mode: str = "nearest_d1",
    compute_coordinate_reference: bool = True,
    compute_coordinate_threshold: bool = True,
    batch_size=8192,
) -> tuple[pd.DataFrame, float | None, np.ndarray | None]:
    use_boundary_cost = "boundary" in a and "boundary" in b
    if ("boundary" in a) != ("boundary" in b):
        raise RuntimeError("boundary-cost feature availability differs across flanks")
    shared = np.intersect1d(np.unique(a["label_id"]), np.unique(b["label_id"]))
    if not len(shared):
        raise RuntimeError("direct flanks share no labels")
    if compute_coordinate_threshold and (not compute_coordinate_reference):
        raise ValueError("coordinate threshold requires its D1 reference")
    coordinate_reference_mode = str(coordinate_reference_mode)
    if coordinate_reference_mode not in {"nearest_d1", "base_edge_distances"}:
        raise ValueError(
            "coordinate_reference_mode must be nearest_d1 or base_edge_distances"
        )
    coordinate_reference: np.ndarray | None = None
    if compute_coordinate_reference and coordinate_reference_mode == "nearest_d1":
        nearest = []
        for label in shared:
            ai = np.flatnonzero(a["label_id"] == label)
            bi = np.flatnonzero(b["label_id"] == label)
            nearest.append(
                cKDTree(b["coords"][bi]).query(a["coords"][ai], k=1, workers=-1)[0]
            )
        coordinate_reference = np.concatenate(nearest)
    coordinate_threshold = None
    if compute_coordinate_threshold and coordinate_reference_mode == "nearest_d1":
        coordinate_threshold = float(
            np.quantile(coordinate_reference, float(coordinate_quantile))
        )
    records = []
    base_edge_distances = []
    for label in shared:
        ai = np.flatnonzero(a["label_id"] == label)
        bi = np.flatnonzero(b["label_id"] == label)
        kk = min(int(candidate_k), len(bi))
        (distance, local) = cKDTree(b["coords"][bi]).query(
            a["coords"][ai], k=kk, workers=-1
        )
        if kk == 1:
            (distance, local) = (distance[:, None], local[:, None])
        if (
            compute_coordinate_reference
            and coordinate_reference_mode == "base_edge_distances"
        ):
            base_edge_distances.append(np.asarray(distance, np.float64).ravel())
        source_local = np.repeat(ai, kk)
        target_local = bi[np.asarray(local).ravel()]
        pcc = np.empty(len(source_local), np.float32)
        context_l1 = np.empty(len(source_local), np.float32)
        for start in range(0, len(source_local), int(batch_size)):
            stop = min(start + int(batch_size), len(source_local))
            (si, ti) = (source_local[start:stop], target_local[start:stop])
            pcc[start:stop] = np.sum(
                a["feature"][si] * b["feature"][ti], axis=1
            ).astype(np.float32)
            context_l1[start:stop] = (
                np.abs(a["context"][si] - b["context"][ti])
                .sum(axis=1)
                .astype(np.float32)
            )
        record = {
            "source_local": source_local.astype(np.int32),
            "target_local": target_local.astype(np.int32),
            "cell_type": np.full(len(source_local), int(label), np.int32),
            "spatial_dist": distance.ravel().astype(np.float32),
            "pcc": pcc,
            "context_l1": context_l1,
        }
        if use_boundary_cost:
            record["boundary_diff"] = np.abs(
                a["boundary"][source_local] - b["boundary"][target_local]
            ).astype(np.float32)
        records.append(pd.DataFrame(record))
    if (
        compute_coordinate_reference
        and coordinate_reference_mode == "base_edge_distances"
    ):
        coordinate_reference = np.concatenate(base_edge_distances)
        if compute_coordinate_threshold:
            coordinate_threshold = float(
                np.quantile(coordinate_reference, float(coordinate_quantile))
            )
    return (
        pd.concat(records, ignore_index=True),
        coordinate_threshold,
        coordinate_reference,
    )


def _rank_and_margin(
    gated: pd.DataFrame, singleton_second_gap: float = 1.0
) -> pd.DataFrame:
    gated = gated.sort_values(
        ["cost", "source_local", "target_local"], kind="mergesort"
    ).reset_index(drop=True)
    gated["src_rank"] = gated.groupby("source_local")["cost"].rank(method="first")
    gated["tgt_rank"] = gated.groupby("target_local")["cost"].rank(method="first")
    for prefix, key in (("src", "source_local"), ("tgt", "target_local")):
        best = gated[gated[f"{prefix}_rank"] == 1][[key, "cost"]].rename(
            columns={"cost": f"{prefix}_best"}
        )
        second = gated[gated[f"{prefix}_rank"] == 2][[key, "cost"]].rename(
            columns={"cost": f"{prefix}_second"}
        )
        gated = gated.merge(best, on=key, how="left").merge(second, on=key, how="left")
        gated[f"{prefix}_margin"] = (
            gated[f"{prefix}_second"].fillna(
                gated[f"{prefix}_best"] + float(singleton_second_gap)
            )
            - gated[f"{prefix}_best"]
        )
        gated[f"{prefix}_regret"] = gated["cost"] - gated[f"{prefix}_best"]
    gated["mnn_margin"] = np.minimum(gated["src_margin"], gated["tgt_margin"])
    return gated


def _empty_region_tables() -> tuple[pd.DataFrame, pd.DataFrame]:
    columns = [
        "region_id",
        "cell_type",
        "left_count",
        "right_count",
        "edge_count",
        "left_x",
        "left_y",
        "left_z",
        "right_x",
        "right_y",
        "right_z",
        "left_rms_radius",
        "right_rms_radius",
    ]
    return (
        pd.DataFrame(columns=columns),
        pd.DataFrame(columns=["region_id", "side", "local_index", "cell_type"]),
    )


def _region_components(
    edges: pd.DataFrame, a: dict, b: dict
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if edges.empty:
        return _empty_region_tables()
    left_nodes = np.sort(edges["source_local"].unique().astype(np.int64))
    right_nodes = np.sort(edges["target_local"].unique().astype(np.int64))
    left_map = {int(value): index for (index, value) in enumerate(left_nodes)}
    right_map = {
        int(value): index + len(left_nodes) for (index, value) in enumerate(right_nodes)
    }
    row = np.asarray(
        [left_map[int(value)] for value in edges["source_local"]], np.int64
    )
    col = np.asarray(
        [right_map[int(value)] for value in edges["target_local"]], np.int64
    )
    count_nodes = len(left_nodes) + len(right_nodes)
    graph = sparse.coo_matrix(
        (np.ones(len(row)), (row, col)), shape=(count_nodes, count_nodes)
    )
    graph = (graph + graph.T).tocsr()
    (count, component) = connected_components(graph, directed=False, return_labels=True)
    (region_rows, member_rows) = ([], [])
    for old_id in range(count):
        left_index = left_nodes[component[: len(left_nodes)] == old_id]
        right_index = right_nodes[component[len(left_nodes) :] == old_id]
        if not len(left_index) or not len(right_index):
            continue
        labels = np.r_[a["label_id"][left_index], b["label_id"][right_index]]
        if len(np.unique(labels)) != 1:
            raise RuntimeError("ambiguity component mixes cell types")
        region_id = len(region_rows)
        left_coords = np.asarray(a["coords"][left_index], np.float64)
        right_coords = np.asarray(b["coords"][right_index], np.float64)
        (left_mean, right_mean) = (left_coords.mean(axis=0), right_coords.mean(axis=0))
        region_edges = edges[
            edges["source_local"].isin(left_index)
            & edges["target_local"].isin(right_index)
        ]
        region_rows.append(
            {
                "region_id": region_id,
                "cell_type": int(labels[0]),
                "left_count": int(len(left_index)),
                "right_count": int(len(right_index)),
                "edge_count": int(len(region_edges)),
                "left_x": left_mean[0],
                "left_y": left_mean[1],
                "left_z": left_mean[2],
                "right_x": right_mean[0],
                "right_y": right_mean[1],
                "right_z": right_mean[2],
                "left_rms_radius": float(
                    np.sqrt(np.mean(np.sum((left_coords - left_mean) ** 2, axis=1)))
                ),
                "right_rms_radius": float(
                    np.sqrt(np.mean(np.sum((right_coords - right_mean) ** 2, axis=1)))
                ),
            }
        )
        member_rows.extend(
            (
                {
                    "region_id": region_id,
                    "side": "left",
                    "local_index": int(value),
                    "cell_type": int(labels[0]),
                }
                for value in left_index
            )
        )
        member_rows.extend(
            (
                {
                    "region_id": region_id,
                    "side": "right",
                    "local_index": int(value),
                    "cell_type": int(labels[0]),
                }
                for value in right_index
            )
        )
    return (pd.DataFrame(region_rows), pd.DataFrame(member_rows))


def _clip_setting(config: dict, component: str) -> bool:
    setting = config.get("clip_costs", True)
    if isinstance(setting, dict):
        return bool(setting.get(component, True))
    return bool(setting)


def _reference_rms(values: np.ndarray, name: str) -> float:
    array = np.asarray(values, np.float64)
    if not array.size or not np.isfinite(array).all():
        raise RuntimeError(f"invalid {name} reference for RMS cost scaling")
    return float(np.sqrt(np.mean(array * array)))


def _gate_and_cost(
    base: pd.DataFrame,
    coordinate_threshold: float | None,
    coordinate_reference: np.ndarray | None,
    config: dict,
) -> tuple[pd.DataFrame, dict]:
    gate_quantiles = config.get("gate_quantiles", {})
    coordinate_quantile = float(
        config.get("coordinate_quantile", gate_quantiles.get("coordinate", 0.9))
    )
    expression_quantile = float(
        config.get("expression_quantile", gate_quantiles.get("expression", 0.5))
    )
    context_quantile = float(
        config.get("context_quantile", gate_quantiles.get("context", 0.5))
    )
    gate_coordinate = bool(config.get("gate_coordinate", True))
    gate_expression = bool(config.get("gate_expression", True))
    gate_context = bool(config.get("gate_context", True))
    enabled = np.asarray(
        [
            bool(config.get("cost_coordinate", True)),
            bool(config.get("cost_context", True)),
            bool(config.get("cost_expression", True)),
            bool(config.get("cost_boundary", True)),
        ],
        np.float64,
    )
    active_CXE = {
        "coordinate": bool(enabled[0]) or gate_coordinate,
        "context": bool(enabled[1]) or gate_context,
        "expression": bool(enabled[2]) or gate_expression,
    }
    normalize_costs = bool(config.get("normalize_costs", True))
    cost_scale_mode = (
        str(config.get("cost_scale_mode", "gate_threshold"))
        if normalize_costs
        else "raw"
    )
    if cost_scale_mode not in {"gate_threshold", "reference_rms", "raw"}:
        raise ValueError(f"unknown cost scale mode: {cost_scale_mode}")
    needs_coordinate_threshold = gate_coordinate or (
        bool(enabled[0]) and cost_scale_mode == "gate_threshold"
    )
    needs_expression_threshold = gate_expression or (
        bool(enabled[2]) and cost_scale_mode == "gate_threshold"
    )
    needs_context_threshold = gate_context or (
        bool(enabled[1]) and cost_scale_mode == "gate_threshold"
    )
    threshold_calls: dict[str, str] = {}
    if needs_coordinate_threshold:
        if "coordinate_threshold" in config:
            coordinate_threshold = float(config["coordinate_threshold"])
            threshold_calls["coordinate"] = "provided"
        elif coordinate_threshold is not None:
            coordinate_threshold = float(coordinate_threshold)
            threshold_calls["coordinate"] = "computed_quantile"
        else:
            raise RuntimeError("coordinate threshold was required but not computed")
    else:
        coordinate_threshold = None
        threshold_calls["coordinate"] = "not_called"
    if needs_expression_threshold:
        if "expression_threshold" in config:
            expression_threshold = float(config["expression_threshold"])
            threshold_calls["expression"] = "provided"
        else:
            expression_threshold = float(np.quantile(base["pcc"], expression_quantile))
            threshold_calls["expression"] = "computed_quantile"
    else:
        expression_threshold = None
        threshold_calls["expression"] = "not_called"
    if needs_context_threshold:
        if "context_threshold" in config:
            context_threshold = float(config["context_threshold"])
            threshold_calls["context"] = "provided"
        else:
            context_threshold = float(np.quantile(base["context_l1"], context_quantile))
            threshold_calls["context"] = "computed_quantile"
    else:
        context_threshold = None
        threshold_calls["context"] = "not_called"
    mask = np.ones(len(base), bool)
    if gate_coordinate:
        assert coordinate_threshold is not None
        mask &= base["spatial_dist"].to_numpy() <= coordinate_threshold
    if gate_expression:
        assert expression_threshold is not None
        mask &= base["pcc"].to_numpy() >= expression_threshold
    if gate_context:
        assert context_threshold is not None
        mask &= base["context_l1"].to_numpy() <= context_threshold
    gated = base[mask].copy()
    if gated.empty:
        raise RuntimeError("independent gate intersection is empty")
    zero = np.zeros(len(gated), np.float64)
    coordinate = context = expression = zero
    coordinate_scale = context_scale = expression_scale = None
    disabled_source = "not_called_disabled_and_ungated"
    scale_sources = [
        disabled_source,
        disabled_source,
        disabled_source,
        "unit_boundary_scale",
    ]
    if cost_scale_mode == "gate_threshold":
        if active_CXE["coordinate"]:
            assert coordinate_threshold is not None
            coordinate_scale = max(coordinate_threshold, EPS)
            coordinate = gated["spatial_dist"].to_numpy(float) / max(
                coordinate_threshold, EPS
            )
            scale_sources[0] = "coordinate_gate_threshold"
        if active_CXE["context"]:
            assert context_threshold is not None
            context_scale = max(context_threshold, EPS)
            context = gated["context_l1"].to_numpy(float) / max(context_threshold, EPS)
            scale_sources[1] = "context_gate_threshold"
        if active_CXE["expression"]:
            assert expression_threshold is not None
            expression_scale = max(1.0 - expression_threshold, EPS)
            expression = (1.0 - gated["pcc"].to_numpy(float)) / max(
                1.0 - expression_threshold, EPS
            )
            scale_sources[2] = "one_minus_expression_gate_threshold"
    elif cost_scale_mode == "reference_rms":
        if active_CXE["coordinate"]:
            if coordinate_reference is None:
                raise RuntimeError(
                    "coordinate RMS cost was required but D1 was not built"
                )
            coordinate_scale = max(
                _reference_rms(coordinate_reference, "coordinate D1"), EPS
            )
            coordinate = gated["spatial_dist"].to_numpy(float) / coordinate_scale
            scale_sources[0] = "rms_coordinate_D1"
        if active_CXE["context"]:
            context_scale = max(
                _reference_rms(
                    base["context_l1"].to_numpy(np.float64), "context E_base"
                ),
                EPS,
            )
            context = gated["context_l1"].to_numpy(float) / context_scale
            scale_sources[1] = "rms_context_E_base"
        if active_CXE["expression"]:
            expression_scale = max(
                _reference_rms(
                    1.0 - base["pcc"].to_numpy(np.float64), "expression E_base"
                ),
                EPS,
            )
            expression = (1.0 - gated["pcc"].to_numpy(float)) / expression_scale
            scale_sources[2] = "rms_one_minus_expression_E_base"
    else:
        if active_CXE["coordinate"]:
            coordinate = gated["spatial_dist"].to_numpy(float)
            scale_sources[0] = "raw"
        if active_CXE["context"]:
            context = gated["context_l1"].to_numpy(float)
            scale_sources[1] = "raw"
        if active_CXE["expression"]:
            expression = 1.0 - gated["pcc"].to_numpy(float)
            scale_sources[2] = "raw"
    use_boundary_cost = bool(config.get("cost_boundary", True))
    boundary_feature_called = "boundary_diff" in gated.columns
    if boundary_feature_called != use_boundary_cost:
        raise RuntimeError(
            "boundary-cost feature execution does not match cost_boundary"
        )
    boundary = (
        gated["boundary_diff"].to_numpy(float)
        if use_boundary_cost
        else np.zeros_like(coordinate)
    )
    components = {
        "coordinate": coordinate,
        "context": context,
        "expression": expression,
        "boundary": boundary,
    }
    component_array_calls = {**active_CXE, "boundary": boundary_feature_called}
    clip_component_calls = {}
    for name, values in components.items():
        clip_component_calls[name] = bool(
            component_array_calls[name] and _clip_setting(config, name)
        )
        if clip_component_calls[name]:
            components[name] = np.clip(values, 0.0, 1.0)
    weights = np.asarray(
        config.get("weights_CXEB", [0.35, 0.35, 0.15, 0.15]), np.float64
    )
    if weights.shape != (4,) or not np.isfinite(weights).all():
        raise ValueError("weights_CXEB must contain four finite values")
    if bool(config.get("normalize_cost_weights", False)):
        weights = weights / max(float(weights.sum()), EPS)
    effective_weights = weights * enabled
    renormalize_active = bool(config.get("renormalize_active_cost_weights", False))
    if renormalize_active:
        effective_weights /= max(float(effective_weights.sum()), EPS)
    if not np.any(effective_weights):
        raise ValueError("at least one cost component must remain enabled")
    gated["cost"] = effective_weights @ np.vstack(
        (
            components["coordinate"],
            components["context"],
            components["expression"],
            components["boundary"],
        )
    )
    audit = {
        "coordinate_threshold": coordinate_threshold,
        "pcc_threshold": expression_threshold,
        "context_threshold": context_threshold,
        "coordinate_q90": coordinate_threshold,
        "pcc_q50": expression_threshold,
        "context_q50": context_threshold,
        "coordinate_quantile": coordinate_quantile,
        "expression_quantile": expression_quantile,
        "context_quantile": context_quantile,
        "threshold_calls": threshold_calls,
        "quantile_threshold_call_count": int(
            sum((value == "computed_quantile" for value in threshold_calls.values()))
        ),
        "gate_coordinate": gate_coordinate,
        "gate_expression": gate_expression,
        "gate_context": gate_context,
        "normalize_costs": normalize_costs,
        "cost_scale_mode": cost_scale_mode,
        "cost_scales_CXEB": [coordinate_scale, context_scale, expression_scale, 1.0],
        "cost_scale_sources_CXEB": scale_sources,
        "quantile_thresholds_consumed_for_cost": bool(
            cost_scale_mode == "gate_threshold" and np.any(enabled[:3])
        ),
        "thresholds_consumed_for_cost_CXE": {
            "coordinate": bool(enabled[0]) and cost_scale_mode == "gate_threshold",
            "context": bool(enabled[1]) and cost_scale_mode == "gate_threshold",
            "expression": bool(enabled[2]) and cost_scale_mode == "gate_threshold",
        },
        "coordinate_reference_called": coordinate_reference is not None,
        "coordinate_reference_mode": str(
            config.get("coordinate_reference_mode", "nearest_d1")
        ),
        "coordinate_reference_count": int(len(coordinate_reference))
        if coordinate_reference is not None
        else None,
        "normalized_cost_component_calls_CXEB": [
            active_CXE["coordinate"],
            active_CXE["context"],
            active_CXE["expression"],
            boundary_feature_called,
        ],
        "clip_cost_component_calls_CXEB": [
            clip_component_calls["coordinate"],
            clip_component_calls["context"],
            clip_component_calls["expression"],
            clip_component_calls["boundary"],
        ],
        "disabled_and_ungated_cost_components": [
            name
            for name in ("coordinate", "context", "expression")
            if not active_CXE[name]
        ],
        "clip_costs": {
            name: _clip_setting(config, name)
            for name in ("coordinate", "context", "expression", "boundary")
        },
        "weights_CXEB": weights.tolist(),
        "enabled_costs_CXEB": enabled.astype(bool).tolist(),
        "boundary_feature_called": boundary_feature_called,
        "renormalize_active_cost_weights": renormalize_active,
        "effective_weights_CXEB": effective_weights.tolist(),
    }
    return (gated, audit)


def _build_hierarchy(
    source: dict,
    left: str,
    right: str,
    feature: np.ndarray,
    config: dict,
    *,
    dual: bool,
) -> dict:
    views = _views(source, left, right, feature, config)
    (left_view, right_view) = (views[left], views[right])
    gate_quantiles = config.get("gate_quantiles", {})
    coordinate_quantile = float(
        config.get("coordinate_quantile", gate_quantiles.get("coordinate", 0.9))
    )
    normalize_costs = bool(config.get("normalize_costs", True))
    cost_scale_mode = (
        str(config.get("cost_scale_mode", "gate_threshold"))
        if normalize_costs
        else "raw"
    )
    gate_coordinate = bool(config.get("gate_coordinate", True))
    cost_coordinate = bool(config.get("cost_coordinate", True))
    coordinate_active = gate_coordinate or cost_coordinate
    needs_coordinate_threshold = gate_coordinate or (
        cost_coordinate and cost_scale_mode == "gate_threshold"
    )
    compute_coordinate_threshold = (
        needs_coordinate_threshold and "coordinate_threshold" not in config
    )
    compute_coordinate_reference = compute_coordinate_threshold or (
        coordinate_active and cost_scale_mode == "reference_rms"
    )
    (base, coordinate_threshold, coordinate_reference) = _candidate_table(
        left_view,
        right_view,
        int(config["candidate_k"]),
        coordinate_quantile,
        coordinate_reference_mode=str(
            config.get("coordinate_reference_mode", "nearest_d1")
        ),
        compute_coordinate_reference=compute_coordinate_reference,
        compute_coordinate_threshold=compute_coordinate_threshold,
        batch_size=int(config.get("candidate_rows", 8192)),
    )
    (gated, cost_audit) = _gate_and_cost(
        base, coordinate_threshold, coordinate_reference, config
    )
    gated = _rank_and_margin(gated, float(config.get("singleton_second_gap", 1.0)))
    mnn = gated[(gated["src_rank"] == 1) & (gated["tgt_rank"] == 1)].copy()
    if dual:
        high_threshold = float(config["landmark_margin_threshold_high"])
        low_threshold = float(config["region_margin_threshold_low"])
        if low_threshold > high_threshold:
            raise ValueError(
                "region low threshold must not exceed landmark high threshold"
            )
    else:
        high_threshold = float(config["landmark_margin_threshold"])
        low_threshold = high_threshold
    landmark_selection = str(config.get("landmark_selection", "high_margin"))
    if landmark_selection == "high_margin":
        landmarks = mnn[mnn["mnn_margin"] >= high_threshold].copy()
    elif landmark_selection == "all_mnn":
        landmarks = mnn.copy()
    else:
        raise ValueError(f"unknown landmark_selection: {landmark_selection}")
    low = mnn[mnn["mnn_margin"] < low_threshold].copy()
    middle = mnn[
        (mnn["mnn_margin"] >= low_threshold) & (mnn["mnn_margin"] < high_threshold)
    ].copy()
    use_region_layer = bool(config.get("use_region_layer", True))
    if landmarks.empty or (use_region_layer and low.empty):
        message = (
            "dual hierarchy needs nonempty high and low layers"
            if dual
            else "hierarchical split needs both layers"
        )
        raise RuntimeError(message)
    if use_region_layer:
        high_source = set(landmarks["source_local"].astype(int))
        high_target = set(landmarks["target_local"].astype(int))
        low_source = set(low["source_local"].astype(int))
        low_target = set(low["target_local"].astype(int))
        top_k = int(config.get("region_top_k", 2))
        seeded = gated[
            (gated["src_rank"] <= top_k)
            & (gated["tgt_rank"] <= top_k)
            & (
                gated["source_local"].isin(low_source)
                | gated["target_local"].isin(low_target)
            )
            & ~gated["source_local"].isin(high_source)
            & ~gated["target_local"].isin(high_target)
        ].copy()
        low_pairs = set(
            map(tuple, low[["source_local", "target_local"]].to_numpy(np.int64))
        )
        seeded_pairs = set(
            map(tuple, seeded[["source_local", "target_local"]].to_numpy(np.int64))
        )
        if not low_pairs.issubset(seeded_pairs):
            raise RuntimeError("region graph dropped a low-margin MNN seed")
        (regions, membership) = _region_components(seeded, left_view, right_view)
        if regions.empty:
            raise RuntimeError("ambiguity-region construction is empty")
        source_degree = seeded.groupby("source_local").size().to_numpy()
        target_degree = seeded.groupby("target_local").size().to_numpy()
        if source_degree.max(initial=0) > top_k or target_degree.max(initial=0) > top_k:
            raise RuntimeError("region graph exceeded top-k degree contract")
    else:
        top_k = int(config.get("region_top_k", 2))
        seeded = gated.iloc[0:0].copy()
        (regions, membership) = _empty_region_tables()
        source_degree = np.empty(0, np.int64)
        target_degree = np.empty(0, np.int64)
    audit = {
        "base_rows": int(len(base)),
        "gate_rows": int(len(gated)),
        "mnn_count": int(len(mnn)),
        "landmark_count": int(len(landmarks)),
        "low_mnn_count": int(len(low)),
        "ambiguity_edge_count": int(len(seeded)),
        "region_count": int(len(regions)),
        "landmark_selection": landmark_selection,
        "use_region_layer": use_region_layer,
        "region_layer_called": use_region_layer,
        "region_top_k_requested": top_k,
        "region_top_k_effective": top_k if use_region_layer else None,
        "region_top_k": top_k if use_region_layer else None,
        "context_neighborhood_mode": str(
            config.get("context_neighborhood_mode", "fixed_k")
        ),
        "context_label_mode": str(config.get("context_label_mode", "hard")),
        "context_neighborhood": {
            left: left_view["context_neighborhood_audit"],
            right: right_view["context_neighborhood_audit"],
        },
        "region_edge_rule": f"bidirectional_top{top_k}_on_low_margin_endpoints"
        if use_region_layer
        else None,
        "singleton_second_gap": float(config.get("singleton_second_gap", 1.0)),
        "maximum_left_degree": int(source_degree.max(initial=0)),
        "maximum_right_degree": int(target_degree.max(initial=0)),
        **cost_audit,
    }
    if dual:
        audit.update(
            {
                "middle_mnn_count": int(len(middle)),
                "landmark_margin_threshold_high": high_threshold,
                "region_margin_threshold_low": low_threshold,
            }
        )
    else:
        audit["landmark_margin_threshold"] = high_threshold
    if len(regions):
        audit.update(
            {
                "largest_region_left": int(regions["left_count"].max()),
                "largest_region_right": int(regions["right_count"].max()),
                "largest_region_edges": int(regions["edge_count"].max()),
                "multi_left_region_fraction": float(np.mean(regions["left_count"] > 1)),
                "multi_right_region_fraction": float(
                    np.mean(regions["right_count"] > 1)
                ),
            }
        )
    result = {
        "views": views,
        "base": base,
        "gated": gated,
        "mnn": mnn,
        "landmarks": landmarks,
        "low_mnn": low,
        "region_edges": seeded,
        "regions": regions,
        "region_membership": membership,
        "audit": audit,
    }
    if dual:
        result["middle_mnn"] = middle
    return result


def build_hierarchical_anchors(
    source: dict, left: str, right: str, feature: np.ndarray, config: dict
) -> dict:
    """Select landmarks with one margin threshold and group the top matches."""
    return _build_hierarchy(source, left, right, feature, config, dual=False)


def build_hierarchical_anchors_dual(
    source: dict, left: str, right: str, feature: np.ndarray, config: dict
) -> dict:
    """Use separate margin thresholds for landmark and region anchors."""
    return _build_hierarchy(source, left, right, feature, config, dual=True)


def _kernel_scale(points: np.ndarray, neighbors: int) -> float:
    points = np.asarray(points, np.float64)
    if len(points) <= 1:
        return 1.0
    k = min(int(neighbors) + 1, len(points))
    distance = cKDTree(points).query(points, k=k, workers=-1)[0]
    if k == 1:
        values = np.asarray(distance).reshape(-1)
    else:
        values = np.asarray(distance)[:, -1]
    positive = values[np.isfinite(values) & (values > 0)]
    if not len(positive):
        positive = cKDTree(points).query(points, k=2, workers=-1)[0][:, 1]
        positive = positive[positive > 0]
    return max(float(np.median(positive)), 1e-08)


class ConvexDisplacementField:
    """Gaussian interpolation whose output stays in observed convex hull."""

    def __init__(
        self,
        source: np.ndarray,
        displacement: np.ndarray,
        confidence: np.ndarray,
        neighbors: int,
        scale: float | None = None,
    ):
        self.source = np.asarray(source, np.float64)
        self.displacement = np.asarray(displacement, np.float64)
        self.confidence = np.maximum(np.asarray(confidence, np.float64), EPS)
        if len(self.source) == 0:
            raise ValueError("empty displacement field")
        self.neighbors = min(int(neighbors), len(self.source))
        self.scale = (
            _kernel_scale(self.source, max(1, self.neighbors - 1))
            if scale is None
            else float(scale)
        )
        self.tree = cKDTree(self.source)

    def predict(self, query: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        query = np.asarray(query, np.float64)
        (distance, index) = self.tree.query(query, k=self.neighbors, workers=-1)
        if self.neighbors == 1:
            (distance, index) = (distance[:, None], index[:, None])
        weight = np.exp(-0.5 * (distance / self.scale) ** 2) * self.confidence[index]
        denominator = np.maximum(weight.sum(axis=1, keepdims=True), EPS)
        weight /= denominator
        displacement = np.einsum(
            "nk,nkd->nd", weight, self.displacement[index], optimize=True
        )
        nearest = distance[:, 0]
        support = np.exp(-0.5 * (nearest / self.scale) ** 2)
        effective = 1.0 / np.maximum(np.sum(weight**2, axis=1), EPS)
        return (displacement, support, effective)


def _centroids(regions: pd.DataFrame, side: str) -> np.ndarray:
    return regions[[f"{side}_x", f"{side}_y", f"{side}_z"]].to_numpy(np.float64)


class RegionRegularizedMLS:
    """Slow reference query-centered, bounded, region-regularized MLS."""

    def __init__(
        self,
        landmark_source: np.ndarray,
        landmark_target: np.ndarray,
        confidence: np.ndarray,
        region_source: np.ndarray,
        region_target: np.ndarray,
        neighbors: int,
        ridge: float = 0.0001,
        *,
        use_region_prior: bool = True,
        region_prior_strength: float = 1.0,
        bounded_projection: bool = True,
        affine_slope: bool = True,
    ):
        self.source = np.asarray(landmark_source, np.float64)
        self.displacement = np.asarray(landmark_target, np.float64) - self.source
        self.confidence = np.maximum(np.asarray(confidence, np.float64), EPS)
        self.k = min(int(neighbors), len(self.source))
        if self.k < 1:
            raise ValueError("empty landmark displacement field")
        self.sigma = _kernel_scale(self.source, max(1, self.k - 1))
        self.tree = cKDTree(self.source)
        region_source = np.asarray(region_source, np.float64)
        region_target = np.asarray(region_target, np.float64)
        self.use_region_prior = bool(use_region_prior)
        if self.use_region_prior:
            self.region = ConvexDisplacementField(
                region_source,
                region_target - region_source,
                np.ones(len(region_source)),
                neighbors,
            )
        else:
            self.region = None
        self.region_prior_strength = float(region_prior_strength)
        self.bounded_projection = bool(bounded_projection)
        self.affine_slope = bool(affine_slope)
        self.ridge = float(ridge)

    def predict(self, query: np.ndarray) -> tuple[np.ndarray, dict]:
        query = np.asarray(query, np.float64)
        (distance, index) = self.tree.query(query, k=self.k, workers=-1)
        if self.k == 1:
            (distance, index) = (distance[:, None], index[:, None])
        if self.region is not None:
            (region_displacement, _, region_neff) = self.region.predict(query)
        else:
            region_displacement = np.zeros_like(query)
            region_neff = np.zeros(len(query), np.float64)
        output = np.empty_like(query)
        condition = np.empty(len(query), np.float64)
        high_neff = np.empty(len(query), np.float64)
        prior_fraction = np.empty(len(query), np.float64)
        clipped = np.zeros(len(query), bool)
        shadow_axis_hit = np.zeros((len(query), query.shape[1]), bool)
        shadow_excess_l2 = np.empty(len(query), np.float64)
        shadow_relative_excess = np.empty(len(query), np.float64)
        for row, point in enumerate(query):
            ids = index[row]
            x = self.source[ids] - point
            y = self.displacement[ids]
            weight = (
                np.exp(-0.5 * (distance[row] / self.sigma) ** 2) * self.confidence[ids]
            )
            total = max(float(weight.sum()), EPS)
            neff = total * total / max(float(np.sum(weight**2)), EPS)
            region_weight = (
                total / max(neff, 1.0) * self.region_prior_strength
                if self.region is not None
                else 0.0
            )
            if self.affine_slope:
                design = np.column_stack((x, np.ones(len(x))))
                lhs = design.T @ (design * weight[:, None])
                rhs = design.T @ (y * weight[:, None])
                slope_scale = max(float(np.trace(lhs[:3, :3])) / 3.0, 1.0)
                lhs[:3, :3] += self.ridge * slope_scale * np.eye(3)
                lhs[3, 3] += region_weight
                rhs[3] += region_weight * region_displacement[row]
                condition[row] = np.linalg.cond(lhs)
                intercept = np.linalg.solve(lhs, rhs)[3]
            else:
                intercept = (
                    np.sum(y * weight[:, None], axis=0)
                    + region_weight * region_displacement[row]
                ) / max(total + region_weight, EPS)
                condition[row] = 1.0
            candidates = (
                np.vstack((y, region_displacement[row]))
                if self.region is not None
                else y
            )
            shadow_projected = np.clip(
                intercept, candidates.min(axis=0), candidates.max(axis=0)
            )
            shadow_delta = shadow_projected - intercept
            shadow_axis_hit[row] = np.abs(shadow_delta) > 1e-10
            shadow_excess_l2[row] = np.linalg.norm(shadow_delta)
            shadow_relative_excess[row] = shadow_excess_l2[row] / max(
                float(np.linalg.norm(intercept)), EPS
            )
            projected = shadow_projected if self.bounded_projection else intercept
            clipped[row] = self.bounded_projection and bool(
                np.any(shadow_axis_hit[row])
            )
            output[row] = projected
            high_neff[row] = neff
            prior_fraction[row] = region_weight / (total + region_weight)
        self.last_query_quality = {
            "condition": condition.copy(),
            "effective_neighbors": high_neff.copy(),
            "region_prior_fraction": prior_fraction.copy(),
            "projection_hit": np.any(shadow_axis_hit, axis=1),
        }
        return (
            output,
            _mls_audit(
                condition,
                high_neff,
                prior_fraction,
                region_neff,
                clipped,
                shadow_axis_hit,
                shadow_excess_l2,
                shadow_relative_excess,
                implementation="query_centered_mls",
                use_region_prior=self.region is not None,
                bounded_projection=self.bounded_projection,
                affine_slope=self.affine_slope,
            ),
        )


def _mls_audit(
    condition: np.ndarray,
    high_neff: np.ndarray,
    prior_fraction: np.ndarray,
    region_neff: np.ndarray,
    clipped: np.ndarray,
    shadow_axis_hit: np.ndarray,
    shadow_excess_l2: np.ndarray,
    shadow_relative_excess: np.ndarray,
    **extra,
) -> dict:
    affine_called = bool(extra.get("affine_slope", True))
    region_called = bool(extra.get("use_region_prior", True))
    projection_called = bool(extra.get("bounded_projection", True))
    shadow_hit = np.any(shadow_axis_hit, axis=1)
    shadow_quantiles = [0.0, 0.5, 0.9, 0.95, 0.99, 1.0]
    return {
        **extra,
        "affine_solve_called": affine_called,
        "region_prior_called": region_called,
        "bounded_projection_called": projection_called,
        "shadow_projection_evaluated": True,
        "shadow_projection_applied": projection_called,
        "shadow_projection_hit_tolerance": 1e-10,
        "shadow_projection_fraction": float(np.mean(shadow_hit)),
        "shadow_projection_axis_hit_counts": shadow_axis_hit.sum(axis=0).tolist(),
        "shadow_projection_axis_fraction": shadow_axis_hit.mean(axis=0).tolist(),
        "shadow_excess_quantile_levels": shadow_quantiles,
        "shadow_excess_l2_quantiles": np.quantile(
            shadow_excess_l2, shadow_quantiles
        ).tolist(),
        "shadow_relative_excess_quantiles": np.quantile(
            shadow_relative_excess, shadow_quantiles
        ).tolist(),
        "condition_quantiles": np.quantile(
            condition, [0, 0.5, 0.9, 0.95, 0.99, 1]
        ).tolist()
        if affine_called
        else None,
        "landmark_effective_neighbors_quantiles": np.quantile(
            high_neff, [0, 0.25, 0.5, 0.75, 1]
        ).tolist(),
        "regional_prior_fraction_quantiles": np.quantile(
            prior_fraction, [0, 0.25, 0.5, 0.75, 1]
        ).tolist()
        if region_called
        else None,
        "regional_effective_neighbors_mean": float(np.mean(region_neff))
        if region_called
        else None,
        "bounded_projection_fraction": float(np.mean(clipped))
        if projection_called
        else None,
    }


class BatchedRegionRegularizedMLS(RegionRegularizedMLS):
    """Batched implementation of the same query-centered 4x4 solves."""

    def __init__(self, *args, batch_size: int = 2048, **kwargs):
        super().__init__(*args, **kwargs)
        self.batch_size = int(batch_size)

    def predict(self, query: np.ndarray) -> tuple[np.ndarray, dict]:
        started = time.perf_counter()
        query = np.asarray(query, np.float64)
        (distance, index) = self.tree.query(query, k=self.k, workers=-1)
        if self.k == 1:
            (distance, index) = (distance[:, None], index[:, None])
        if self.region is not None:
            (region_displacement, _, region_neff) = self.region.predict(query)
        else:
            region_displacement = np.zeros_like(query)
            region_neff = np.zeros(len(query), np.float64)
        output = np.empty_like(query)
        condition = np.empty(len(query), np.float64)
        high_neff = np.empty(len(query), np.float64)
        prior_fraction = np.empty(len(query), np.float64)
        clipped = np.zeros(len(query), bool)
        shadow_axis_hit = np.zeros((len(query), query.shape[1]), bool)
        shadow_excess_l2 = np.empty(len(query), np.float64)
        shadow_relative_excess = np.empty(len(query), np.float64)
        eye = np.eye(3, dtype=np.float64)
        for start in range(0, len(query), self.batch_size):
            stop = min(len(query), start + self.batch_size)
            ids = index[start:stop]
            x = self.source[ids] - query[start:stop, None, :]
            y = self.displacement[ids]
            weight = (
                np.exp(-0.5 * (distance[start:stop] / self.sigma) ** 2)
                * self.confidence[ids]
            )
            total = np.maximum(weight.sum(axis=1), EPS)
            neff = total * total / np.maximum(np.sum(weight * weight, axis=1), EPS)
            region_weight = (
                total / np.maximum(neff, 1.0) * self.region_prior_strength
                if self.region is not None
                else np.zeros(stop - start, np.float64)
            )
            if self.affine_slope:
                design = np.concatenate(
                    (x, np.ones((stop - start, self.k, 1), np.float64)), axis=2
                )
                lhs = np.einsum(
                    "nki,nkj,nk->nij", design, design, weight, optimize=True
                )
                rhs = np.einsum("nki,nkj,nk->nij", design, y, weight, optimize=True)
                slope_scale = np.maximum(
                    np.trace(lhs[:, :3, :3], axis1=1, axis2=2) / 3.0, 1.0
                )
                lhs[:, :3, :3] += self.ridge * slope_scale[:, None, None] * eye[None]
                lhs[:, 3, 3] += region_weight
                rhs[:, 3, :] += region_weight[:, None] * region_displacement[start:stop]
                solution = np.linalg.solve(lhs, rhs)
                intercept = solution[:, 3, :]
                condition[start:stop] = np.linalg.cond(lhs)
            else:
                intercept = (
                    np.einsum("nk,nkd->nd", weight, y, optimize=True)
                    + region_weight[:, None] * region_displacement[start:stop]
                ) / np.maximum(total + region_weight, EPS)[:, None]
                condition[start:stop] = 1.0
            low = y.min(axis=1)
            high = y.max(axis=1)
            if self.region is not None:
                low = np.minimum(low, region_displacement[start:stop])
                high = np.maximum(high, region_displacement[start:stop])
            shadow_projected = np.clip(intercept, low, high)
            shadow_delta = shadow_projected - intercept
            shadow_axis_hit[start:stop] = np.abs(shadow_delta) > 1e-10
            shadow_excess_l2[start:stop] = np.linalg.norm(shadow_delta, axis=1)
            shadow_relative_excess[start:stop] = shadow_excess_l2[
                start:stop
            ] / np.maximum(np.linalg.norm(intercept, axis=1), EPS)
            projected = shadow_projected if self.bounded_projection else intercept
            output[start:stop] = projected
            high_neff[start:stop] = neff
            prior_fraction[start:stop] = region_weight / (total + region_weight)
            if self.bounded_projection:
                clipped[start:stop] = np.any(shadow_axis_hit[start:stop], axis=1)
        self.last_query_quality = {
            "condition": condition.copy(),
            "effective_neighbors": high_neff.copy(),
            "region_prior_fraction": prior_fraction.copy(),
            "projection_hit": np.any(shadow_axis_hit, axis=1),
        }
        return (
            output,
            _mls_audit(
                condition,
                high_neff,
                prior_fraction,
                region_neff,
                clipped,
                shadow_axis_hit,
                shadow_excess_l2,
                shadow_relative_excess,
                implementation="batched_query_centered_mls",
                batch_size=self.batch_size,
                solve_seconds=time.perf_counter() - started,
                use_region_prior=self.region is not None,
                bounded_projection=self.bounded_projection,
                affine_slope=self.affine_slope,
            ),
        )


def _model(
    hierarchy: dict, forward: bool, left: str, right: str, config: dict, model_class
):
    (views, landmarks, regions) = (
        hierarchy["views"],
        hierarchy["landmarks"],
        hierarchy["regions"],
    )
    if forward:
        landmark_source = views[left]["coords"][
            landmarks["source_local"].to_numpy(np.int64)
        ]
        landmark_target = views[right]["coords"][
            landmarks["target_local"].to_numpy(np.int64)
        ]
        (region_source, region_target) = (
            _centroids(regions, "left"),
            _centroids(regions, "right"),
        )
    else:
        landmark_source = views[right]["coords"][
            landmarks["target_local"].to_numpy(np.int64)
        ]
        landmark_target = views[left]["coords"][
            landmarks["source_local"].to_numpy(np.int64)
        ]
        (region_source, region_target) = (
            _centroids(regions, "right"),
            _centroids(regions, "left"),
        )
    confidence = landmarks["mnn_margin"].to_numpy(float)
    if not bool(config.get("use_landmark_margin_weights", True)):
        confidence = np.ones(len(confidence), np.float64)
    confidence_scale = float(config.get("landmark_margin_confidence_scale", 1.0))
    if not 0.0 < confidence_scale <= 1.0:
        raise ValueError("landmark margin confidence scale must be in (0, 1]")
    confidence = confidence * confidence_scale
    kwargs = {
        "use_region_prior": bool(config.get("use_region_prior", True)),
        "region_prior_strength": float(config.get("region_prior_strength", 1.0)),
        "bounded_projection": bool(config.get("bounded_projection", True)),
        "affine_slope": bool(config.get("affine_slope", True)),
    }
    if model_class is BatchedRegionRegularizedMLS:
        kwargs["batch_size"] = int(config.get("batch_size", 2048))
    return model_class(
        landmark_source,
        landmark_target,
        confidence,
        region_source,
        region_target,
        int(config["field_neighbors"]),
        float(config.get("ridge", 0.0001)),
        **kwargs,
    )


def _warp_pool(
    source: dict,
    left: str,
    right: str,
    t: float,
    hierarchy: dict,
    config: dict,
    model_class,
    *,
    cache: dict | None = None,
) -> dict:
    started = time.perf_counter()
    left_coords = np.asarray(hierarchy["views"][left]["coords"], np.float64)
    right_coords = np.asarray(hierarchy["views"][right]["coords"], np.float64)
    relaxation = float(config.get("inplane_convergence_relaxation", 0.0))
    if not 0.0 <= relaxation <= 0.5:
        raise ValueError("in-plane convergence relaxation must be in [0, 0.5]")
    source_side = np.asarray([left] * len(left_coords) + [right] * len(right_coords))
    # The fitted hierarchy is immutable. Cache only its two displacement
    # fields and boundary relaxation, never a query's depth-dependent warp.
    def predict_field(forward, coords):
        model = _model(hierarchy, forward, left, right, config, model_class)
        displacement, details = model.predict(coords)
        return displacement, details, model.sigma, model.last_query_quality

    key = (left, right, model_class, dict(config))
    if (
        cache is not None
        and cache.get("hierarchy") is hierarchy
        and cache["key"] == key
    ):
        fields = cache["fields"]
    else:
        fields = (
            predict_field(True, left_coords),
            predict_field(False, right_coords),
            inplane_relaxation_field(
                np.vstack((left_coords, right_coords)), source_side, config
            ),
        )
        if cache is not None:
            cache.clear()
            cache.update(hierarchy=hierarchy, key=key, fields=fields)
    left_displacement, left_audit, forward_sigma, left_quality = fields[0]
    right_displacement, right_audit, backward_sigma, right_quality = fields[1]
    relaxation_field, envelope_audit = fields[2]
    if cache is not None:
        # Audit dictionaries are returned to the caller and may be edited.
        left_audit, right_audit, envelope_audit = deepcopy(
            (left_audit, right_audit, envelope_audit)
        )
    left_relaxation = relaxation_field[: len(left_coords)]
    right_relaxation = relaxation_field[len(left_coords) :]
    left_step = float(t) * left_displacement
    right_step = (1.0 - float(t)) * right_displacement
    left_step[:, :2] *= (1.0 - left_relaxation)[:, None]
    right_step[:, :2] *= (1.0 - right_relaxation)[:, None]
    coords = np.vstack((left_coords + left_step, right_coords + right_step)).astype(
        np.float32
    )
    if bool(config["planar"]):
        coords[:, 2] = (1.0 - float(t)) * left_coords[:, 2].mean() + float(
            t
        ) * right_coords[:, 2].mean()
    source_row = np.concatenate(
        (hierarchy["views"][left]["row"], hierarchy["views"][right]["row"])
    ).astype(np.int64)
    side = source_side
    scaled = np.vstack((left_step, right_step))
    norm = np.linalg.norm(scaled, axis=1)
    audit = {
        "method": "region_regularized_query_centered_bounded_MLS",
        "implementation": "batched"
        if model_class is BatchedRegionRegularizedMLS
        else "slow",
        "pool_count": int(len(coords)),
        "forward_sigma": forward_sigma,
        "backward_sigma": backward_sigma,
        "forward": left_audit,
        "backward": right_audit,
        "displacement_norm_quantiles": np.quantile(
            norm, [0, 0.5, 0.9, 0.95, 0.99, 1]
        ).tolist(),
        "finite": bool(np.isfinite(coords).all()),
        "total_seconds": time.perf_counter() - started,
        "use_region_prior": bool(config.get("use_region_prior", True)),
        "region_prior_called": bool(config.get("use_region_prior", True)),
        "region_prior_strength_requested": float(
            config.get("region_prior_strength", 1.0)
        ),
        "region_prior_strength": float(config.get("region_prior_strength", 1.0))
        if bool(config.get("use_region_prior", True))
        else None,
        "bounded_projection": bool(config.get("bounded_projection", True)),
        "bounded_projection_called": bool(config.get("bounded_projection", True)),
        "affine_slope": bool(config.get("affine_slope", True)),
        "affine_solve_called": bool(config.get("affine_slope", True)),
        "ridge_requested": float(config.get("ridge", 0.0001)),
        "ridge_effective": float(config.get("ridge", 0.0001))
        if bool(config.get("affine_slope", True))
        else None,
        "use_landmark_margin_weights": bool(
            config.get("use_landmark_margin_weights", True)
        ),
        "landmark_margin_confidence_scale": float(
            config.get("landmark_margin_confidence_scale", 1.0)
        ),
        "inplane_convergence_relaxation": relaxation,
        "inplane_warp_fraction": float(1.0 - relaxation),
        "inplane_warp_fraction_quantiles": np.quantile(
            1.0 - relaxation_field, [0, 0.5, 0.9, 0.95, 0.99, 1]
        ).tolist(),
        "boundary_adaptive_relaxation": envelope_audit,
        "depth_warp_fraction": 1.0,
    }
    if not audit["finite"]:
        raise RuntimeError("region-regularized MLS produced non-finite coordinates")
    if audit["region_prior_called"]:
        left_support = np.full(
            len(left_coords),
            1.0 - np.median(left_audit["regional_prior_fraction_quantiles"]),
            np.float32,
        )
        right_support = np.full(
            len(right_coords),
            1.0 - np.median(right_audit["regional_prior_fraction_quantiles"]),
            np.float32,
        )
    else:
        left_support = np.ones(len(left_coords), np.float32)
        right_support = np.ones(len(right_coords), np.float32)
    support = np.concatenate((left_support, right_support))
    condition = np.concatenate(
        (left_quality["condition"], right_quality["condition"])
    ).astype(np.float64)
    effective_neighbors = np.concatenate(
        (left_quality["effective_neighbors"], right_quality["effective_neighbors"])
    ).astype(np.float64)
    region_prior_fraction = np.concatenate(
        (left_quality["region_prior_fraction"], right_quality["region_prior_fraction"])
    ).astype(np.float64)
    projection_hit = np.concatenate(
        (left_quality["projection_hit"], right_quality["projection_hit"])
    ).astype(bool)
    left_count = len(left_coords)
    landmarks = hierarchy["landmarks"]
    anchor_pairs = np.column_stack(
        (
            landmarks["source_local"].to_numpy(np.int64),
            left_count + landmarks["target_local"].to_numpy(np.int64),
        )
    )
    anchor_pair_margin = landmarks["mnn_margin"].to_numpy(np.float64)
    anchor_margin = np.zeros(len(coords), np.float64)
    for pair, margin in zip(anchor_pairs, anchor_pair_margin):
        anchor_margin[pair] = np.maximum(anchor_margin[pair], float(margin))
    region_id = np.full(len(coords), -1, np.int64)
    membership = hierarchy["region_membership"]
    for side_name, offset in (("left", 0), ("right", left_count)):
        rows = membership[membership["side"] == side_name]
        if len(rows):
            local = rows["local_index"].to_numpy(np.int64)
            global_row = offset + local
            existing = region_id[global_row]
            incoming = rows["region_id"].to_numpy(np.int64)
            conflict = (existing >= 0) & (existing != incoming)
            if np.any(conflict):
                raise RuntimeError("one pool row belongs to multiple ambiguity regions")
            region_id[global_row] = incoming
    return {
        "coords": coords,
        "source_row": source_row,
        "side": side,
        "support": support,
        "region_support": 1.0 - support,
        "mls_condition": condition,
        "mls_effective_neighbors": effective_neighbors,
        "mls_region_prior_fraction": region_prior_fraction,
        "mls_projection_hit": projection_hit,
        "anchor_pairs": anchor_pairs.astype(np.int64),
        "anchor_pair_margin": anchor_pair_margin.astype(np.float64),
        "anchor_margin": anchor_margin,
        "region_id": region_id,
        "inplane_relaxation": relaxation_field.astype(np.float64),
        "audit": audit,
    }


def warp_pool_hierarchical(
    source: dict, left: str, right: str, t: float, hierarchy: dict, config: dict
) -> dict:
    """Warp both input sections using a local MLS fit at each query."""
    return _warp_pool(source, left, right, t, hierarchy, config, RegionRegularizedMLS)


def warp_pool_hierarchical_fast(
    source: dict,
    left: str,
    right: str,
    t: float,
    hierarchy: dict,
    config: dict,
    *,
    cache: dict | None = None,
) -> dict:
    """Warp both input sections by fitting local MLS models in batches."""
    return _warp_pool(
        source,
        left,
        right,
        t,
        hierarchy,
        config,
        BatchedRegionRegularizedMLS,
        cache=cache,
    )
