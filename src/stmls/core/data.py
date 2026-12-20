"""Validate paired expression, coordinate and label arrays."""

from __future__ import annotations

from typing import Any
import numpy as np
from scipy import sparse


def _one_hot(labels: np.ndarray, classes: int) -> np.ndarray:
    labels = np.asarray(labels, np.int64)
    if labels.size and (labels.min() < 0 or labels.max() >= classes):
        raise RuntimeError("label IDs outside canonical class range")
    return np.eye(classes, dtype=np.float32)[labels]


def _finite_expression(expression: Any) -> bool:
    values = expression.data if sparse.issparse(expression) else np.asarray(expression)
    return bool(np.all(np.isfinite(values)))


def normalize_source(source: dict[str, Any]) -> dict[str, Any]:
    """Normalize paired inputs and check that each cell has matching metadata."""
    value = dict(source)
    value["coords"] = np.asarray(value["coords"], np.float32)
    expression = value["expression"]
    if sparse.issparse(expression):
        expression = sparse.csr_matrix(expression, dtype=np.float32)
    else:
        expression = np.asarray(expression, np.float32)
    value["expression"] = expression
    value["gene_names"] = np.asarray(value["gene_names"]).astype(str)
    value["label_id"] = np.asarray(value["label_id"], np.int32)
    value["label_names"] = np.asarray(value["label_names"]).astype(str)
    rows = len(value["coords"])
    if value["coords"].ndim != 2 or value["coords"].shape[1] != 3:
        raise RuntimeError("source coordinates must have shape (N,3)")
    if expression.ndim != 2 or expression.shape != (rows, len(value["gene_names"])):
        raise RuntimeError("source expression shape does not match rows/genes")
    if len(value["label_id"]) != rows:
        raise RuntimeError("source label row mismatch")
    if len(np.unique(value["gene_names"])) != len(value["gene_names"]):
        raise RuntimeError("source gene names are not unique")
    if len(np.unique(value["label_names"])) != len(value["label_names"]):
        raise RuntimeError("source label names are not unique")
    if not np.all(np.isfinite(value["coords"])) or not _finite_expression(expression):
        raise RuntimeError("source contains non-finite coordinates/expression")
    if value["label_id"].size and (
        value["label_id"].min() < 0
        or value["label_id"].max() >= len(value["label_names"])
    ):
        raise RuntimeError("source labels outside canonical range")
    if "soft_label" not in value:
        value["soft_label"] = _one_hot(value["label_id"], len(value["label_names"]))
    else:
        probability = np.asarray(value["soft_label"], np.float32)
        if probability.shape != (rows, len(value["label_names"])):
            raise RuntimeError("source soft-label shape mismatch")
        if not np.all(np.isfinite(probability)) or np.any(probability < 0):
            raise RuntimeError("source soft labels are invalid")
        mass = probability.sum(axis=1)
        if not np.all(np.isfinite(mass)):
            raise RuntimeError("source soft labels have non-finite row mass")
        if np.any(mass <= 0):
            raise RuntimeError("source soft label has zero-mass rows")
        if np.any(np.abs(mass - 1.0) > 1.0e-6):
            raise RuntimeError("source soft-label rows do not sum to one")
        # Keep valid probabilities unchanged to avoid a second rounding step.
        value["soft_label"] = probability
    if "slice_id" not in value:
        raise RuntimeError("source slice_id is required")
    value["slice_id"] = np.asarray(value["slice_id"]).astype(str)
    if len(value["slice_id"]) != rows:
        raise RuntimeError("source slice_id row mismatch")
    if "cell_id" not in value:
        value["cell_id"] = np.asarray([f"row_{index}" for index in range(rows)])
    else:
        value["cell_id"] = np.asarray(value["cell_id"]).astype(str)
    value["label_name"] = value["label_names"][value["label_id"]]
    return value
