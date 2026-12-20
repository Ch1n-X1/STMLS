"""Map reconstruction settings to the individual numerical routines."""
from __future__ import annotations
from typing import Any

from .. import _defaults as defaults


def anchor_runtime_config(method: dict[str, Any]) -> dict[str, Any]:
    """Set neighborhood sizes, anchor thresholds and matching costs."""
    anchor = method["anchor"]
    enabled = list(anchor["enabled_costs_CXEB"])
    if len(enabled) != 4:
        raise ValueError("enabled_costs_CXEB must have four entries")
    output = {
        "context_k": int(method["context_k"]),
        "context_neighborhood_mode": str(
            method.get("context_neighborhood_mode", "fixed_k")
        ),
        "context_label_mode": str(method.get("context_label_mode", "hard")),
        "context_radius_multiplier": method.get("context_radius_multiplier"),
        "context_k_min": method.get("context_k_min"),
        "context_k_max": method.get("context_k_max"),
        "context_spacing_degree_tolerance": float(
            method.get("context_spacing_degree_tolerance", 0.08)
        ),
        "boundary_k": int(method["boundary_k"]),
        "candidate_k": int(method["candidate_edge_k"]),
        "coordinate_quantile": float(anchor["coordinate_quantile"]),
        "coordinate_reference_mode": str(
            anchor.get("coordinate_reference_mode", "nearest_d1")
        ),
        "expression_quantile": float(anchor["expression_quantile"]),
        "context_quantile": float(anchor["context_quantile"]),
        "gate_coordinate": bool(anchor["gate_coordinate"]),
        "gate_expression": bool(anchor["gate_expression"]),
        "gate_context": bool(anchor["gate_context"]),
        "normalize_costs": True,
        "cost_scale_mode": str(anchor.get("cost_scale_mode", "gate_threshold")),
        "clip_costs": {
            "coordinate": bool(anchor["clip_coordinate_cost"]),
            "context": bool(anchor["clip_context_cost"]),
            "expression": bool(anchor["clip_expression_cost"]),
            "boundary": bool(anchor["clip_boundary_cost"]),
        },
        "weights_CXEB": [float(value) for value in anchor["weights_CXEB"]],
        "cost_coordinate": bool(enabled[0]),
        "cost_context": bool(enabled[1]),
        "cost_expression": bool(enabled[2]),
        "cost_boundary": bool(enabled[3]),
        "renormalize_active_cost_weights": bool(anchor["renormalize_enabled_costs"]),
        "singleton_second_gap": float(anchor["singleton_second_gap"]),
        "region_top_k": int(anchor["region_top_k"]),
        "use_region_layer": bool(method["deformation"]["region_layer"]),
    }
    if output["coordinate_reference_mode"] not in {"nearest_d1", "base_edge_distances"}:
        raise ValueError(
            "anchor.coordinate_reference_mode must be nearest_d1 or base_edge_distances"
        )
    if method["anchor_mode"] == "dual":
        output["landmark_margin_threshold_high"] = float(
            method["landmark_margin_threshold_high"]
        )
        output["region_margin_threshold_low"] = float(
            method["region_margin_threshold_low"]
        )
    else:
        output["landmark_margin_threshold"] = float(
            method["landmark_margin_threshold_high"]
        )
    output["candidate_rows"] = int(
        method.get("runtime", {}).get("candidate_rows", 8192)
    )
    return output


def deformation_runtime_config(method: dict[str, Any]) -> dict[str, Any]:
    deformation = method["deformation"]
    return {
        "field_neighbors": int(method["mls_k"]),
        "ridge": float(deformation["ridge"]),
        "planar": bool(method["planar"]),
        "use_landmark_margin_weights": bool(method["anchor"]["landmark_margin_weight"]),
        "landmark_margin_confidence_scale": float(
            method["anchor"].get("landmark_margin_confidence_scale", 1.0)
        ),
        "use_region_prior": bool(
            deformation["region_penalty"] and deformation["region_layer"]
        ),
        "region_prior_strength": 1.0,
        "bounded_projection": bool(deformation["displacement_envelope"]),
        "affine_slope": bool(deformation["affine_slope"]),
        "inplane_convergence_relaxation": float(
            deformation.get("inplane_convergence_relaxation", 0.0)
        ),
        "boundary_adaptive_relaxation": bool(
            deformation.get("boundary_adaptive_relaxation", False)
        ),
        "boundary_relaxation_maximum": float(
            deformation.get("boundary_relaxation_maximum", 1.0)
        ),
        "boundary_relaxation_quantile": float(
            deformation.get("boundary_relaxation_quantile", 0.9)
        ),
        "boundary_relaxation_power": float(
            deformation.get("boundary_relaxation_power", 1.0)
        ),
        "boundary_relaxation_neighbors": int(
            deformation.get("boundary_relaxation_neighbors", 20)
        ),
        "batch_size": int(method.get("runtime", {}).get("mls_batch", 2048)),
    }


def point_runtime_config(method):
    point = method["point_generation"]
    return {
        "point_selection_mode": "balanced_matching",
        "max_iterations": defaults.POINT_MAX_ITERATIONS,
        "relative_tolerance": defaults.POINT_RELATIVE_TOLERANCE,
        "lp_width": defaults.POINT_LP_WIDTH,
        "time_limit": float(point["time_limit_seconds"]),
        "capacity_balance": True,
        "side_quota_mode": str(point["side_quota_mode"]),
    }


def joint_runtime_config(method):
    return {
        "spectral_alpha": float(method["joint"]["spectral_alpha"]),
        "final_class_blend": float(method["joint"]["final_class_blend"]),
    }
