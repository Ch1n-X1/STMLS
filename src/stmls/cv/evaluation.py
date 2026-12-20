"""Reuse expression estimates and label probabilities across validation weights."""
from __future__ import annotations

from dataclasses import dataclass, field
import copy
import hashlib
import json
import os
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from .._paths import validate_output_path
from ..core.calibration import log_pool
from . import metrics, policy
from .checkpoint import atomic_json, content_digest, digest
from .sampling import use_full_counts

_REPLAY_FIELDS = frozenset(
    {"E_low", "E_high", "geometry_probability", "expression_probability"}
)


@dataclass(frozen=True)
class LoadedFold:
    """Two input sections, their validation data and one or more queries.

    ``validation`` is ``(expression, metadata)`` or a corresponding dictionary.
    Compute t and target_z from complete sections before sampling. For sampled
    data, supply the training section sizes in contract["full_counts"] or use
    the (expression, metadata) pairs returned by sample_fold.
    """

    pair: Any
    validation: Any
    queries: tuple[Any, ...]
    matching_dims: int = 3
    graph_dims: int | None = None
    attribute_mask: np.ndarray | None = None
    source_ids: tuple[str, str] | None = None
    validation_source_id: str | None = None
    contract: Mapping[str, Any] = field(default_factory=dict)


def expression_from_operands(operands: Mapping[str, Any], alpha: float) -> np.ndarray:
    """Interpolate between the two expression estimates and clip at zero."""
    if not 0 <= alpha <= 1:
        raise ValueError("alpha must lie in [0, 1]")
    return np.maximum(
        operands["E_low"] + float(alpha) * (operands["E_high"] - operands["E_low"]), 0
    ).astype(np.float32)


def probability_from_operands(operands: Mapping[str, Any], pi: float) -> np.ndarray:
    """Combine spatial and expression probabilities by logarithmic pooling."""
    if not 0 <= pi <= 1:
        raise ValueError("pi must lie in [0, 1]")
    probabilities = log_pool(
        operands["geometry_probability"],
        operands["expression_probability"],
        float(pi),
    )
    return probabilities.astype(np.float32, copy=False)


def merge_predictions(predictions: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Stack the predictions for all queries in a fold before evaluation."""
    if not predictions:
        raise ValueError("A fold requires at least one query")
    merged = {"coords_pred": np.vstack([p["coords_pred"] for p in predictions])}
    if "expression_pred" in predictions[0]:
        merged["expression_pred"] = np.vstack(
            [p["expression_pred"] for p in predictions]
        )
    if "gene_names" in predictions[0]:
        names = np.asarray(predictions[0]["gene_names"])
        for prediction in predictions[1:]:
            np.testing.assert_array_equal(names, prediction["gene_names"])
        merged["gene_names"] = names
    if "labels" in predictions[0] or "label_names" in predictions[0]:
        labels = []
        for prediction in predictions:
            if "labels" in prediction:
                labels.append(np.asarray(prediction["labels"]).astype(str))
            else:
                hard = prediction.get("hard_label_id")
                if hard is None:
                    hard = np.asarray(prediction["probability"]).argmax(1)
                labels.append(
                    np.asarray(prediction["label_names"]).astype(str)[
                        np.asarray(hard, int)
                    ]
                )
        merged["labels"] = np.concatenate(labels)
    return merged


def _unpack_native(value: Any) -> tuple[dict[str, Any], dict[str, Any]]:
    if hasattr(value, "arrays") and hasattr(value, "operands"):
        return dict(value.arrays), dict(value.operands or {})
    if isinstance(value, Mapping):
        if "prediction" in value:
            return dict(value["prediction"]), dict(value.get("operands", {}))
        return dict(value), {}
    if isinstance(value, tuple) and len(value) == 2:
        return dict(value[0]), dict(value[1] or {})
    if isinstance(value, tuple) and len(value) == 3:
        return dict(value[0]), dict(value[2] or {})
    raise TypeError("predict must return a prediction or (prediction, operands)")


class ReplayEvaluator:
    """Evaluate weight combinations from a shared reconstruction.

    ``load_fold(fold_id, full=bool)`` returns :class:`LoadedFold`.
    ``predict(pair, query, candidate, geometry_only=bool,
    capture_operands=bool)`` returns a prediction and, when requested, the
    expression estimates and class probabilities.

    For each geometry, reconstruct the validation section at alpha=1 and
    pi=0.5. Reuse the resulting arrays to score different weights. Full
    validation recomputes the arrays on complete sections.
    """

    def __init__(
        self,
        load_fold: Callable[..., LoadedFold],
        predict: Callable[..., Any],
        *,
        work_dir: str | Path | None = None,
        known_source_ids: Sequence[str] | None = None,
        bindings: Mapping[str, Any] | None = None,
        probability_replay: Callable[
            [Mapping[str, Any], float], np.ndarray
        ] = probability_from_operands,
    ):
        self.load_fold = load_fold
        self.predict = predict
        self.known_source_ids = (
            None if known_source_ids is None else frozenset(map(str, known_source_ids))
        )
        self.bindings = dict(bindings or {})
        self.probability_replay = probability_replay
        self.work_dir = None if work_dir is None else validate_output_path(work_dir)
        if self.work_dir is not None:
            self.work_dir.mkdir(parents=True, exist_ok=True)
        self._loaded_key = None
        self._loaded = None
        self._loaded_digest = None
        self._base_key = None
        self._base_value = None

    def fingerprint(self) -> dict[str, Any]:
        return {
            "policy_version": policy.VERSION,
            "bindings": self.bindings,
            "known_source_ids": None
            if self.known_source_ids is None
            else sorted(self.known_source_ids),
        }

    def _load(self, fold: str, full: bool) -> LoadedFold:
        key = (str(fold), bool(full))
        if key != self._loaded_key:
            # Release the previous fold before loading a potentially large pair.
            self._base_key = self._base_value = None
            self._loaded_key = self._loaded = self._loaded_digest = None
            loaded = self.load_fold(fold, full=full)
            if not isinstance(loaded, LoadedFold):
                raise TypeError("load_fold must return a LoadedFold")
            if not loaded.queries:
                raise ValueError("A fold has no query conditions")
            if loaded.matching_dims not in (2, 3) or loaded.graph_dims not in (
                None,
                2,
                3,
            ):
                raise ValueError("Matching and graph dimensions must be 2 or 3")
            if self.known_source_ids is not None:
                ids = loaded.source_ids
                if ids is None or loaded.validation_source_id is None:
                    raise ValueError(
                        "Cross-validation requires stable section IDs"
                    )
                if (
                    not set((*ids, loaded.validation_source_id))
                    <= self.known_source_ids
                ):
                    raise ValueError("Fold layer IDs must be among the supplied known sections")
                if loaded.validation_source_id in ids or ids[0] == ids[1]:
                    raise ValueError(
                        "The two training sections and validation section must be distinct"
                    )
            self._loaded = loaded
            self._loaded_digest = content_digest(loaded)
            self._loaded_key = key
        return self._loaded

    @staticmethod
    def _annotate(
        rows: Sequence[Mapping[str, Any]], fold: str, candidate: Mapping[str, Any]
    ) -> list[dict[str, Any]]:
        return [
            dict(row, fold_id=str(fold), candidate_id=candidate["id"]) for row in rows
        ]

    def _run(
        self,
        loaded: LoadedFold,
        candidate: Mapping[str, Any],
        *,
        geometry_only: bool,
        capture: bool,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        predictions, operands = [], []
        counts = loaded.contract.get("full_counts")
        if counts is None and isinstance(loaded.pair, (list, tuple)) and all(
            isinstance(layer, (list, tuple))
            and len(layer) == 2
            and isinstance(layer[1], Mapping)
            and "full_layer_N" in layer[1]
            for layer in loaded.pair
        ):
            counts = tuple(layer[1]["full_layer_N"] for layer in loaded.pair)
        for query in loaded.queries:
            with use_full_counts(counts):
                prediction, parts = _unpack_native(
                    self.predict(
                        loaded.pair,
                        query,
                        candidate,
                        geometry_only=geometry_only,
                        capture_operands=capture,
                    )
                )
            if capture:
                missing = _REPLAY_FIELDS.difference(parts)
                if missing:
                    raise ValueError(
                        "Missing arrays for weight evaluation: " + ", ".join(sorted(missing))
                    )
                if not np.array_equal(
                    expression_from_operands(parts, float(candidate["alpha"])),
                    prediction["expression_pred"],
                ):
                    raise ValueError(
                        "Recomputed expression differs from the initial prediction"
                    )
                expected = self.probability_replay(
                    parts, float(candidate["final_class_blend"])
                )
                if not np.array_equal(expected, prediction["probability"]):
                    raise ValueError(
                        "Recomputed probabilities differ from the initial prediction"
                    )
            predictions.append(prediction)
            operands.append(parts)
        return predictions, operands

    def geometry(
        self, fold: str, candidate: Mapping[str, Any], *, full: bool = False
    ) -> list[dict[str, Any]]:
        loaded = self._load(fold, full)
        predictions, _ = self._run(loaded, candidate, geometry_only=True, capture=False)
        value = metrics.evaluate_geometry(
            merge_predictions(predictions), loaded.validation
        )
        rows = [
            dict(value, direction=direction) for direction in ("GT_to_G", "G_to_GT")
        ]
        return self._annotate(rows, fold, candidate)

    def _operand_base(
        self, fold: str, candidate: Mapping[str, Any], loaded: LoadedFold
    ):
        base = policy.identify(
            dict(policy.config_only(candidate), alpha=1.0, final_class_blend=0.5), "A"
        )
        identity = digest(
            {
                "fold": str(fold),
                "inputs": self._loaded_digest,
                "full": self._loaded_key[1],
                "base": base,
                "bindings": self.fingerprint(),
            }
        )
        if identity == self._base_key:
            return self._base_value
        self._base_key = self._base_value = None
        marker = archive = None
        if self.work_dir is not None and not self._loaded_key[1]:
            marker = self.work_dir / ("cv_operand_" + identity + ".json")
            archive = self.work_dir / ("cv_operand_" + identity + ".npz")
        if marker is not None and marker.exists() and archive.exists():
            proof = json.loads(marker.read_text("utf-8-sig"))
            if (
                proof["identity"] != identity
                or hashlib.sha256(archive.read_bytes()).hexdigest() != proof["sha256"]
            ):
                raise ValueError("Changed CV operand cache")
            with np.load(archive, allow_pickle=False) as arrays:
                predictions = [
                    {name: arrays[key].copy() for name, key in record.items()}
                    for record in proof["predictions"]
                ]
                operands = [
                    {name: arrays[key].copy() for name, key in record.items()}
                    for record in proof["operands"]
                ]
        else:
            predictions, operands = self._run(
                loaded, base, geometry_only=False, capture=True
            )
            if archive is not None:
                arrays, pred_maps, operand_maps = {}, [], []
                for index, values in enumerate(predictions):
                    mapping = {}
                    for name, value in values.items():
                        if isinstance(value, np.ndarray):
                            key = f"prediction_{index}_{name}"
                            arrays[key] = value
                            mapping[name] = key
                    pred_maps.append(mapping)
                for index, values in enumerate(operands):
                    mapping = {}
                    for name, value in values.items():
                        if name in _REPLAY_FIELDS:
                            key = f"operand_{index}_{name}"
                            arrays[key] = np.asarray(value)
                            mapping[name] = key
                    operand_maps.append(mapping)
                temporary = archive.with_suffix(".tmp.npz")
                np.savez_compressed(temporary, **arrays)
                os.replace(temporary, archive)
                atomic_json(
                    marker,
                    {
                        "identity": identity,
                        "sha256": hashlib.sha256(archive.read_bytes()).hexdigest(),
                        "predictions": pred_maps,
                        "operands": operand_maps,
                    },
                )
        merged = merge_predictions(predictions)
        context = metrics.prepare_context(
            merged,
            loaded.validation,
            matching_dims=loaded.matching_dims,
            graph_dims=loaded.graph_dims,
            attribute_mask=loaded.attribute_mask,
        )
        value = (predictions, operands, context)
        self._base_key, self._base_value = identity, value
        return value

    def attributes(
        self, fold: str, candidates: Sequence[Mapping[str, Any]], *, full: bool = False
    ) -> list[dict[str, Any]]:
        if not candidates:
            return []
        loaded = self._load(fold, full)
        signatures = {
            (policy.geometry_signature(c), int(c["retrieval"])) for c in candidates
        }
        if len(signatures) != 1:
            rows = []
            for signature in dict.fromkeys(
                (policy.geometry_signature(c), int(c["retrieval"])) for c in candidates
            ):
                subset = [
                    c
                    for c in candidates
                    if (policy.geometry_signature(c), int(c["retrieval"])) == signature
                ]
                rows.extend(self.attributes(fold, subset, full=full))
            return rows
        predictions, operands, context = self._operand_base(fold, candidates[0], loaded)
        expression_rows, result = {}, []
        _, _, truth_labels, _ = metrics._truth(loaded.validation)
        for candidate in candidates:
            alpha, pi = float(candidate["alpha"]), float(candidate["final_class_blend"])
            replayed = []
            for prediction, parts in zip(predictions, operands):
                probability = self.probability_replay(parts, pi)
                value = dict(
                    prediction,
                    probability=probability,
                    hard_label_id=probability.argmax(1).astype(np.int32),
                )
                value.pop("labels", None)
                if alpha not in expression_rows:
                    value["expression_pred"] = expression_from_operands(parts, alpha)
                replayed.append(value)
            merged = merge_predictions(replayed)
            if alpha not in expression_rows:
                values = metrics.evaluate_prediction(
                    merged,
                    loaded.validation,
                    matching_dims=loaded.matching_dims,
                    graph_dims=loaded.graph_dims,
                    attribute_mask=loaded.attribute_mask,
                    context=context,
                )
                expression_rows[alpha] = copy.deepcopy(values)
            else:
                values = copy.deepcopy(expression_rows[alpha])
                for row in values:
                    scope = context["scopes"][row["direction"]]
                    row.update(
                        metrics._classify(
                            truth_labels[scope["gt_rows"]],
                            merged["labels"][scope["pred_rows"]],
                        )
                    )
            result.extend(self._annotate(values, fold, candidate))
        return result

    def cleanup(self, stage: str, group_id: str) -> None:
        """Release the fold cache and remove temporary arrays after screening."""
        self._base_key = self._base_value = None
        self._loaded_key = self._loaded = self._loaded_digest = None
        if stage == "cap_complete" and self.work_dir is not None:
            for path in self.work_dir.iterdir():
                if path.name.startswith("cv_operand_") and path.suffix in {
                    ".npz",
                    ".json",
                }:
                    if not path.resolve().is_relative_to(self.work_dir):
                        raise ValueError(
                            "CV cache cleanup path escaped its output directory"
                        )
                    path.unlink()
