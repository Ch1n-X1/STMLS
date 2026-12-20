"""Generate virtual sections from one fitted pair."""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any
import time
import numpy as np
from . import _defaults as defaults
from .acceleration import PairAcceleration
from .cv.sampling import current_full_counts
from .core.config import (
    deformation_runtime_config,
    point_runtime_config,
    joint_runtime_config,
)
from .core.geometry import warp_pool_hierarchical_fast
from .core.consensus import couple_warped_pool
from .core.surface_mls import reconcile_depth_surface
from .core.topology import ensure_candidate_capacity, resolve_provenance_indices
from .core.pointcloud import select_points
from .core.donors import (
    aggregate,
    build_nonself_candidates,
    depth_side_mass,
    kernel_weights,
    limit_donor_support,
)
from .core.spectral import RepresentationSpec, decode
from .core.class_head import fit_class_head
from .core.joint import JointConfig, run_joint_assembly


@dataclass
class NativeResult:
    arrays: dict[str, np.ndarray]
    audit: dict[str, Any]
    operands: dict[str, Any] = field(default_factory=dict)


def representation_specs(method, joint_config=None, *, geometry_only=False):
    """Choose the SVD roles needed for this prediction, skipping d_2 at alpha=0."""
    representation = method["representation"]
    scaling = representation["latent_scaling"]

    def mode(role):
        return str(scaling["default"] if scaling.get(role) is None else scaling[role])

    specs = {
        "geometry": RepresentationSpec(
            int(method["geometry_dimension"]), mode("geometry")
        )
    }
    if not geometry_only:
        specs["low_expression"] = RepresentationSpec(
            int(representation["class_dimension"]), mode("low_expression")
        )
        if float(method["joint"]["spectral_alpha"]) != 0.0:
            specs["high_expression"] = RepresentationSpec(
                int(representation["expression_dimension"]), mode("high_expression")
            )
    return specs


def _quantile_audit(values: np.ndarray) -> dict[str, float]:
    """Return the fixed donor-diagnostic quantiles as JSON-native floats."""
    values = np.asarray(values, np.float64).reshape(-1)
    if not len(values) or not np.isfinite(values).all():
        raise ValueError("audit values must be a non-empty finite vector")
    quantiles = np.quantile(values, [0.0, 0.5, 0.9, 0.95, 0.99])
    return {
        "q0": float(quantiles[0]),
        "q50": float(quantiles[1]),
        "q90": float(quantiles[2]),
        "q95": float(quantiles[3]),
        "q99": float(quantiles[4]),
        "max": float(np.max(values)),
    }


def _donor_weight_summary(
    weight: np.ndarray,
    side: np.ndarray,
    lambda_left: float,
    lambda_right: float,
    *,
    balance_sides: bool,
) -> dict[str, Any]:
    """Summarize donor weights without changing the predictions.

    Side-mass errors are evaluated only on rows containing donors from both
    flanks and only when the side-mass contract is enabled.  Single-flank rows
    assign all mass to the available side and are counted separately.
    """
    weight64 = np.asarray(weight, np.float64)
    side = np.asarray(side, np.int8)
    if weight64.ndim != 2 or side.shape != weight64.shape or not len(weight64):
        raise ValueError("weight and side must be non-empty equal-shaped matrices")
    if not np.isfinite(weight64).all() or np.any(weight64 < 0.0):
        raise ValueError("donor weights must be finite and non-negative")
    if not np.all(np.isin(side, (-1, 1))):
        raise ValueError("donor sides must be -1 or 1")

    row_sum = weight64.sum(axis=1)
    squared_mass = np.sum(np.square(weight64), axis=1)
    effective_sample_size = np.divide(
        np.square(row_sum),
        squared_mass,
        out=np.zeros_like(row_sum),
        where=squared_mass > 0.0,
    )
    positive_support = np.count_nonzero(weight64 > 0.0, axis=1)
    maximum_weight = np.max(weight64, axis=1)
    left_mass = np.sum(np.where(side < 0, weight64, 0.0), axis=1)
    right_mass = np.sum(np.where(side > 0, weight64, 0.0), axis=1)
    has_left = np.any(side < 0, axis=1)
    has_right = np.any(side > 0, axis=1)
    both = has_left & has_right
    fallback = ~both
    side_contract = bool(balance_sides) and bool(np.any(both))

    mass_audit: dict[str, Any] = {
        "contract_enabled": bool(balance_sides),
        "contract_applicable": side_contract,
        "expected_left_mass": float(lambda_left) if balance_sides else None,
        "expected_right_mass": float(lambda_right) if balance_sides else None,
        "both_side_row_count": int(np.sum(both)),
        "single_side_fallback_row_count": int(np.sum(fallback)),
        "missing_left_row_count": int(np.sum(~has_left)),
        "missing_right_row_count": int(np.sum(~has_right)),
        "row_sum_absolute_error": _quantile_audit(np.abs(row_sum - 1.0)),
        "left_absolute_error_on_both_side_rows": None,
        "right_absolute_error_on_both_side_rows": None,
    }
    if side_contract:
        mass_audit["left_absolute_error_on_both_side_rows"] = _quantile_audit(
            np.abs(left_mass[both] - float(lambda_left))
        )
        mass_audit["right_absolute_error_on_both_side_rows"] = _quantile_audit(
            np.abs(right_mass[both] - float(lambda_right))
        )

    return {
        "row_count": int(len(weight64)),
        "donor_slots_per_row": int(weight64.shape[1]),
        "effective_sample_size": _quantile_audit(effective_sample_size),
        "positive_support": _quantile_audit(positive_support),
        "maximum_weight": _quantile_audit(maximum_weight),
        "side_mass": mass_audit,
    }


def _source_reuse_summary(
    weight: np.ndarray,
    candidate_rows: np.ndarray,
    source_slice: np.ndarray,
    left: str,
    right: str,
) -> dict[str, Any]:
    """Audit how often and how strongly each source cell is reused."""
    weight64 = np.asarray(weight, np.float64)
    candidate = np.asarray(candidate_rows, np.int64)
    source_slice = np.asarray(source_slice).astype(str)
    if weight64.shape != candidate.shape:
        raise ValueError("weight and candidate_rows must have equal shapes")
    if candidate.size and (candidate.min() < 0 or candidate.max() >= len(source_slice)):
        raise ValueError("candidate source row outside source table")
    active = weight64 > 0.0
    occurrence = np.bincount(candidate[active], minlength=len(source_slice)).astype(
        np.float64
    )
    weighted = np.bincount(
        candidate.ravel(), weights=weight64.ravel(), minlength=len(source_slice)
    ).astype(np.float64)

    def summarize(mask: np.ndarray) -> dict[str, Any]:
        local_occurrence = occurrence[mask]
        local_weighted = weighted[mask]
        used = local_occurrence > 0.0
        return {
            "source_cell_count": int(np.sum(mask)),
            "used_source_cell_count": int(np.sum(used)),
            "unused_source_fraction": float(1.0 - np.mean(used)) if len(used) else 0.0,
            "active_occurrence_all_cells": _quantile_audit(local_occurrence),
            "active_occurrence_used_cells": (
                _quantile_audit(local_occurrence[used]) if np.any(used) else None
            ),
            "weighted_mass_all_cells": _quantile_audit(local_weighted),
            "weighted_mass_used_cells": (
                _quantile_audit(local_weighted[used]) if np.any(used) else None
            ),
        }

    return {
        "all": summarize(np.ones(len(source_slice), bool)),
        "left": summarize(source_slice == left),
        "right": summarize(source_slice == right),
    }


def validate_cost_scale_audit(method: dict[str, Any], audit: dict[str, Any]) -> None:
    """Fail closed if an executed hierarchy violates its requested scale contract."""

    anchor = method["anchor"]
    expected_mode = str(anchor.get("cost_scale_mode", "gate_threshold"))
    actual_mode = str(audit.get("cost_scale_mode"))
    if actual_mode != expected_mode:
        raise RuntimeError(
            f"cost scale audit mismatch: requested {expected_mode}, executed {actual_mode}"
        )
    scales = audit.get("cost_scales_CXEB")
    if not isinstance(scales, list) or len(scales) != 4:
        raise RuntimeError(f"invalid audited cost scales: {scales!r}")

    # The readable anchor order is C, X, E, B, whereas the gate fields are
    # named coordinate, context and expression.  A C/X/E scale is required
    # exactly when that component is used by either the feasible-set gate or
    # the soft objective.  When both uses are disabled the implementation must
    # not compute a threshold, scale, normalized component or clip.
    gates = (
        bool(anchor["gate_coordinate"]),
        bool(anchor["gate_context"]),
        bool(anchor["gate_expression"]),
    )
    enabled = tuple(bool(value) for value in anchor["enabled_costs_CXEB"][:3])
    names = ("coordinate", "context", "expression")
    threshold_keys = ("coordinate_threshold", "context_threshold", "pcc_threshold")
    calls = audit.get("threshold_calls", {})
    normalized_calls = audit.get("normalized_cost_component_calls_CXEB")
    clip_calls = audit.get("clip_cost_component_calls_CXEB")
    scale_sources = audit.get("cost_scale_sources_CXEB")
    consumed = audit.get("thresholds_consumed_for_cost_CXE", {})
    for index, (name, threshold_key, gate, cost_enabled) in enumerate(
        zip(names, threshold_keys, gates, enabled)
    ):
        active = bool(gate or cost_enabled)
        scale = scales[index]
        if active:
            try:
                numeric_scale = float(scale)
            except (TypeError, ValueError) as error:
                raise RuntimeError(
                    f"active {name} scale is invalid: {scale!r}"
                ) from error
            if not np.isfinite(numeric_scale) or numeric_scale <= 0.0:
                raise RuntimeError(f"active {name} scale is invalid: {scale!r}")
            if calls.get(name) == "not_called":
                raise RuntimeError(f"active {name} threshold was not called")
            if gate and audit.get(threshold_key) is None:
                raise RuntimeError(f"active {name} gate has no threshold")
            if not bool(normalized_calls[index]):
                raise RuntimeError(f"active {name} normalized component was not built")
        else:
            if scale is not None:
                raise RuntimeError(f"disabled-and-ungated {name} has scale {scale!r}")
            if calls.get(name) != "not_called":
                raise RuntimeError(f"disabled-and-ungated {name} called a threshold")
            if audit.get(threshold_key) is not None:
                raise RuntimeError(f"disabled-and-ungated {name} retained a threshold")
            if bool(normalized_calls[index]) or bool(clip_calls[index]):
                raise RuntimeError(f"disabled-and-ungated {name} built a cost or clip")
            if scale_sources[index] != "not_called_disabled_and_ungated":
                raise RuntimeError(f"disabled-and-ungated {name} has wrong scale audit")
        expected_consumption = bool(cost_enabled and expected_mode == "gate_threshold")
        if bool(consumed.get(name)) != expected_consumption:
            raise RuntimeError(f"unexpected threshold-cost consumption for {name}")

    boundary_scale = float(scales[3])
    if not np.isfinite(boundary_scale) or boundary_scale <= 0.0:
        raise RuntimeError(f"invalid boundary scale: {scales[3]!r}")
    if expected_mode == "reference_rms" and not any(gates):
        if int(audit.get("quantile_threshold_call_count", -1)) != 0:
            raise RuntimeError(
                "all-gates-off reference_rms hierarchy called a quantile"
            )
        if bool(audit.get("quantile_thresholds_consumed_for_cost", True)):
            raise RuntimeError(
                "reference_rms hierarchy reports quantile cost consumption"
            )
    expected_any_consumption = bool(expected_mode == "gate_threshold" and any(enabled))
    if (
        bool(audit.get("quantile_thresholds_consumed_for_cost", False))
        != expected_any_consumption
    ):
        raise RuntimeError("unexpected aggregate quantile cost-consumption audit")


def _geometry_probability(source, candidate, weight, left, right, t):
    # Normalize in float64, but preserve float32 source means for this local prior.
    local = aggregate(
        np.asarray(source["soft_label"], np.float32), candidate["source_row"], weight
    ).astype(np.float64)
    local = np.maximum(local, 1.0e-12)
    local /= local.sum(axis=1, keepdims=True)
    slices = np.asarray(source["slice_id"]).astype(str)
    prior = (1.0 - float(t)) * np.asarray(source["soft_label"])[slices == left].mean(
        axis=0
    ) + float(t) * np.asarray(source["soft_label"])[slices == right].mean(axis=0)
    prior = np.maximum(prior, 1.0e-12)
    prior /= prior.sum()
    audit = {
        "prior": prior,
        "candidate_self_leak_count": int(candidate["self_leak_count"]),
        "missing_left_count": int(candidate["missing_left_count"]),
        "missing_right_count": int(candidate["missing_right_count"]),
        "weight_row_sum_error": float(np.max(np.abs(weight.sum(axis=1) - 1.0))),
        "probability_row_sum_error": float(np.max(np.abs(local.sum(axis=1) - 1.0))),
    }
    if audit["candidate_self_leak_count"]:
        raise RuntimeError("donor retrieval contains a selected self donor")
    return local, audit


def generate_target(
    *,
    source,
    hierarchy,
    representations,
    method,
    t,
    count,
    left,
    right,
    device="cpu",
    geometry_only=False,
    capture_operands=False,
    acceleration: PairAcceleration | None = None,
):
    """Generate one query from a fitted source pair without reading target truth.

    Coordinates are in the caller's paired-source normalization. The caller owns
    inverse coordinate transformation, output persistence and elapsed-time policy.
    No module functions are replaced or patched during this operation.
    """
    started = time.perf_counter()
    t, count, left, right = float(t), int(count), str(left), str(right)
    planar = bool(method["planar"])
    warp_options = {}
    selection_options = {}
    support_options = {}
    if acceleration is not None:
        warp_options["cache"] = acceleration.fields
        support_options["vectorized"] = True
    pool = warp_pool_hierarchical_fast(
        source,
        left,
        right,
        t,
        hierarchy,
        deformation_runtime_config(method),
        **warp_options,
    )
    pool = couple_warped_pool(pool, source, left, right, t, planar, method["consensus"])
    pool = reconcile_depth_surface(
        pool, source, left, right, t, planar, method["surface_mls"]
    )
    selection_pool, capacity_audit = ensure_candidate_capacity(
        pool, count, planar, {"minimum_candidate_factor": 1.0}
    )
    # Each depth has a new warped pool. Training on it can overlap medoid selection.
    low = None if geometry_only else representations.by_role["low_expression"]
    class_cache = {}

    def classifier_supplier():
        if "model" in class_cache:
            return class_cache["model"]
        pool_rows = np.asarray(pool["source_row"], np.int64)
        pool_probability = np.asarray(source["soft_label"], np.float32)[pool_rows]
        model, _, audit = fit_class_head(
            np.asarray(low.latent, np.float32)[pool_rows],
            pool_probability.argmax(axis=1).astype(np.int64),
            np.asarray(pool["coords"], np.float32),
            np.asarray(pool["side"]).astype(str),
            len(source["label_names"]),
            device=device,
        )
        class_cache.update(model=model, audit=audit)
        return model

    point_config = point_runtime_config(method)
    full_counts = current_full_counts()
    if full_counts is not None:
        point_config["allocation_counts"] = full_counts
    if acceleration is not None:
        selection_options["executor"] = acceleration.executor
        if not geometry_only and float(method["joint"]["final_class_blend"]) != 0.0:
            selection_options["on_submit"] = classifier_supplier
    selected, point_audit = select_points(
        selection_pool,
        left,
        right,
        t,
        count,
        planar,
        point_config,
        **selection_options,
    )
    # Keep the selected coordinates and map each point back to its donor pool.
    coords = np.asarray(selection_pool["coords"], np.float64)[
        np.asarray(selected, np.int64)
    ].copy()
    coords = coords.astype(np.float32)
    identity, provenance_audit = resolve_provenance_indices(
        pool, selection_pool, selected, coords
    )
    source_rows = np.asarray(pool["source_row"], np.int64)[identity]
    point_audit.update(
        candidate_capacity=capacity_audit,
        provenance_resolution=provenance_audit,
    )
    if geometry_only:
        return NativeResult(
            {
                "coords_pred": coords,
                "source_identity_row": source_rows,
                "result_scope": np.asarray("geometry_only"),
            },
            {
                "pool": pool["audit"],
                "point": point_audit,
                "runtime_seconds": time.perf_counter() - started,
            },
        )
    retrieval = int(method["donor_k"])
    candidate = build_nonself_candidates(
        pool,
        identity,
        retrieval,
        left,
        right,
        retrieval_mode="balanced_flanks",
        query_coords=coords,
        query_self_index=identity,
    )
    lambda_left, lambda_right = depth_side_mass(t, mode="linear", power=1.5)
    kernel = kernel_weights(
        candidate["distance"],
        candidate["side"],
        defaults.EXPRESSION_BANDWIDTH,
        lambda_left,
        lambda_right,
        balance_sides=True,
        kernel="gaussian",
        kernel_power=1.0,
        distance_floor=1.0e-3,
    )
    class_kernel = kernel_weights(
        candidate["distance"],
        candidate["side"],
        defaults.CLASS_BANDWIDTH,
        lambda_left,
        lambda_right,
        balance_sides=True,
        kernel="gaussian",
        kernel_power=1.0,
        distance_floor=1.0e-3,
        adaptive_scale_k=retrieval,
    )
    weight, support_audit = limit_donor_support(
        kernel,
        candidate["source_row"],
        candidate["distance"],
        candidate["side"],
        defaults.ACTIVE_DONORS,
        lambda_left,
        lambda_right,
        balance_sides=True,
        allocation_mode="continuous_capped_taper",
        reuse_cap_multiplier=None,
        strict_reuse_cap=False,
        **support_options,
    )
    class_weight, class_support_audit = limit_donor_support(
        class_kernel,
        candidate["source_row"],
        candidate["distance"],
        candidate["side"],
        min(defaults.CLASS_ACTIVE_LIMIT, retrieval),
        lambda_left,
        lambda_right,
        balance_sides=True,
        allocation_mode="continuous_capped_taper",
        reuse_cap_multiplier=None,
        strict_reuse_cap=False,
        **support_options,
    )
    weight = np.asarray(weight, np.float32)
    geometry_probability, geometry_audit = _geometry_probability(
        source, candidate, class_weight, left, right, t
    )

    def high_expression(adjusted):
        high = representations.by_role["high_expression"]
        return decode(
            aggregate(high.latent, candidate["source_row"], adjusted), high.codec
        )

    result = run_joint_assembly(
        config=JointConfig(**joint_runtime_config(method)),
        geometry_probability=geometry_probability,
        weight=weight,
        build_low_expression=lambda adjusted: decode(
            aggregate(low.latent, candidate["source_row"], adjusted), low.codec
        ),
        classifier_supplier=classifier_supplier,
        build_high_expression=high_expression,
        build_final_class_latent=lambda: aggregate(
            low.latent, candidate["source_row"], class_weight
        ),
        inference_batch=int(method.get("runtime", {}).get("inference_batch", 2048)),
        diagnostic_rows=int(method.get("runtime", {}).get("diagnostic_rows", 1024)),
        compact=acceleration is not None and not capture_operands,
    )
    arrays = {
        "coords_pred": coords,
        "expression_pred": result.expression,
        "probability": result.probability,
        "hard_label_id": result.probability.argmax(axis=1).astype(np.int32),
        "gene_names": np.asarray(source["gene_names"]).astype("U"),
        "label_names": np.asarray(source["label_names"]).astype("U"),
        "source_identity_row": source_rows,
        "result_scope": np.asarray("full"),
    }
    audit = {
        "pool": pool["audit"],
        "point": point_audit,
        "donor_weighting": {
            "active_support": defaults.ACTIVE_DONORS,
            "retrieval_width": retrieval,
            "support_control": support_audit,
            "classification_support_control": class_support_audit,
            "weight_summary": _donor_weight_summary(
                weight, candidate["side"], 1.0 - t, t, balance_sides=True
            ),
            "source_reuse": _source_reuse_summary(
                weight, candidate["source_row"], source["slice_id"], left, right
            ),
        },
        "geometry_class": geometry_audit,
        "joint": result.audit,
        "class_head": class_cache.get("audit", {"bypassed": True, "reason": "pi_zero"}),
        "runtime_seconds": time.perf_counter() - started,
    }
    operands = {}
    if capture_operands:
        operands = {
            "low_expression": result.low_expression,
            "high_expression": result.high_expression,
            "E_low": result.low_expression,
            "E_high": result.high_expression,
            "geometry_probability": np.asarray(geometry_probability, np.float32),
            "expression_probability": result.final_expression_probability,
            "candidate_source_row": candidate["source_row"],
            "candidate_side": candidate["side"],
            "candidate_weight": weight,
            "classification_weight": class_weight,
        }
    return NativeResult(arrays, audit, operands)
