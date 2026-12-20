"""Combine expression estimates and pool label probabilities."""
from __future__ import annotations
from dataclasses import dataclass
from typing import Any
import numpy as np
from .calibration import log_pool
from .class_head import infer_class


@dataclass(frozen=True)
class JointConfig:
    spectral_alpha: float = 1.0
    final_class_blend: float = 0.5


@dataclass
class JointResult:
    expression: np.ndarray
    probability: np.ndarray
    low_expression: np.ndarray | None
    high_expression: np.ndarray | None
    adjusted_weight: np.ndarray
    final_expression_probability: np.ndarray | None
    audit: dict[str, Any]


def required_components(config):
    return {
        "class_head": float(config.final_class_blend) != 0.0,
        "high_expression": float(config.spectral_alpha) != 0.0,
    }


def _norm_audit(value, batch_size=1024):
    if value is None:
        return None
    value = np.asarray(value)
    row_norm = np.empty(len(value), np.float64)
    maximum = 0.0
    for start in range(0, len(value), int(batch_size)):
        block = np.asarray(value[start : start + int(batch_size)], np.float64)
        row_norm[start : start + len(block)] = np.linalg.norm(block, axis=1)
        maximum = max(maximum, float(np.max(np.abs(block))))
    return {
        "mean_row_l2": float(np.mean(row_norm)),
        "q95_row_l2": float(np.quantile(row_norm, 0.95)),
        "max_abs": maximum,
    }


def run_joint_assembly(
    *,
    config,
    geometry_probability,
    weight,
    build_low_expression,
    classifier_supplier=None,
    build_high_expression=None,
    build_final_class_latent=None,
    inference_batch=2048,
    diagnostic_rows=1024,
    compact=False,
):
    """Assemble active branches, dropping expression operands in compact mode."""
    geometry_probability = np.asarray(geometry_probability, np.float32)
    if geometry_probability.ndim != 2 or geometry_probability.shape[1] == 0:
        raise ValueError("geometry probabilities must have one or more class columns")
    if not np.isfinite(geometry_probability).all() or np.any(geometry_probability < 0):
        raise ValueError("geometry probabilities must be finite and nonnegative")
    active = required_components(config)
    called = []
    classifier = None
    if active["class_head"]:
        if classifier_supplier is None:
            raise ValueError("nonzero pi requires a fitted classifier")
        classifier = classifier_supplier()
        called.append("class_head")
    adjusted = np.asarray(weight, np.float32).copy()
    low_decoded = np.asarray(build_low_expression(adjusted), np.float32)
    called.append("low_expression")
    if low_decoded.ndim != 2 or len(low_decoded) != len(geometry_probability):
        raise ValueError("decoded expression does not align with generated rows")
    low_expression = np.maximum(low_decoded, 0.0)
    del low_decoded
    high_expression = None
    correction_audit = None
    if active["high_expression"]:
        if build_high_expression is None:
            raise ValueError(
                "nonzero alpha requires the high-dimensional expression role"
            )
        high_decoded = np.asarray(build_high_expression(adjusted), np.float32)
        if high_decoded.shape != low_expression.shape:
            raise ValueError("spectral branches have inconsistent gene spaces")
        high_expression = np.maximum(high_decoded, 0.0)
        del high_decoded
        # Use the same operation order in both paths to match float32 rounding.
        if compact:
            # Clipping allocated a fresh array that can hold the correction and output.
            high_expression -= low_expression
            high_expression *= float(config.spectral_alpha)
            correction_audit = _norm_audit(high_expression, diagnostic_rows)
            expression = np.add(low_expression, high_expression, out=high_expression)
            np.maximum(expression, 0.0, out=expression)
        else:
            correction = float(config.spectral_alpha) * (high_expression - low_expression)
            expression = np.maximum(low_expression + correction, 0.0).astype(np.float32)
            correction_audit = _norm_audit(correction, diagnostic_rows)
            del correction
        called.append("high_expression")
    else:
        expression = low_expression if compact else low_expression.copy()
    if compact:
        low_expression = high_expression = None
    expression_probability = None
    if classifier is None:
        probability = log_pool(geometry_probability, geometry_probability, 0.0).astype(
            np.float32
        )
        called.append("final_class_geometry_endpoint")
    else:
        latent = np.asarray(build_final_class_latent(), np.float32)
        expression_probability = infer_class(
            classifier,
            latent,
            geometry_probability.shape[1],
            batch_size=int(inference_batch),
        )
        expression_probability = expression_probability.astype(np.float32, copy=True)
        probability = log_pool(
            geometry_probability,
            expression_probability,
            float(config.final_class_blend),
        ).astype(np.float32)
        called.extend(["compact_class_measure", "final_class_recompute"])
    if not np.isfinite(expression).all() or not np.isfinite(probability).all():
        raise FloatingPointError("joint assembly produced a non-finite result")
    audit = {
        "active_components": active,
        "called_components": called,
        "config": dict(config.__dict__),
        "spectral_correction": correction_audit,
        "probability_row_sum_error": float(
            np.max(np.abs(probability.sum(axis=1) - 1.0))
        ),
    }
    return JointResult(
        expression,
        probability,
        low_expression,
        high_expression,
        adjusted,
        expression_probability,
        audit,
    )
