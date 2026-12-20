"""Cross-validation over geometry, expression and classification weights."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path
import time
from typing import Any, Callable, Mapping, Protocol, Sequence

from . import policy
from .checkpoint import Checkpoints, digest, plain
from .sampling import HASH_SEED, SOURCE_CAP, VALIDATION_CAP


class Evaluator(Protocol):
    """Compute both directional validation scores for every candidate."""

    def attributes(
        self, fold: str, candidates: Sequence[Mapping[str, Any]], *, full: bool = False
    ) -> list[dict[str, Any]]:
        ...


@dataclass(frozen=True)
class CVPreset:
    """Sampling limits, seeds and refinement size used by the search."""

    version: str = policy.VERSION
    source_cap: int = SOURCE_CAP
    validation_cap: int = VALIDATION_CAP
    hash_seed: int = HASH_SEED
    native_seed: int = 42
    maximum_fine_candidates: int = 36


def _implementation_binding() -> dict[str, str]:
    directory = Path(__file__).resolve().parent
    return {
        name: hashlib.sha256((directory / name).read_bytes()).hexdigest()
        for name in (
            "policy.py",
            "metrics.py",
            "evaluation.py",
            "sampling.py",
            "search.py",
            "checkpoint.py",
        )
    }


class CVSearch:
    """Screen four geometries and validate distinct finalists at full resolution.

    Each fold holds out one known section. The evaluator handles preprocessing,
    generation and scoring. For resumable runs, supply a dedicated output_dir
    and bindings that identify the input data, conditions and implementation.
    """

    def __init__(
        self,
        evaluator: Evaluator,
        *,
        output_dir: str | Path | None = None,
        bindings: Mapping[str, Any] | None = None,
        status: Callable[[Mapping[str, Any]], None] | None = None,
    ):
        if output_dir is not None and not bindings:
            raise ValueError(
                "Checkpointed CV requires data, task and implementation bindings"
            )
        self.evaluator = evaluator
        self.output_dir = output_dir
        self.bindings = dict(bindings or {})
        self.status = status

    def run(
        self,
        folds: Sequence[str],
        *,
        group_id: str = "source_group",
        resume: bool = True,
    ) -> dict[str, Any]:
        fold_ids = tuple(str(fold) for fold in folds)
        if not fold_ids or not all(fold_ids) or len(set(fold_ids)) != len(fold_ids):
            raise ValueError("CV fold IDs must be nonempty and unique")
        if (
            not resume
            and self.output_dir is not None
            and (Path(self.output_dir) / "cv_scope.json").exists()
        ):
            raise FileExistsError(
                "Use a fresh output directory when resume is disabled"
            )
        binding = {
            "version": policy.VERSION,
            "implementation": _implementation_binding(),
            "group_id": str(group_id),
            "folds": fold_ids,
            "caller": self.bindings,
        }
        if hasattr(self.evaluator, "fingerprint"):
            binding["evaluator"] = self.evaluator.fingerprint()
        store = Checkpoints(self.output_dir, binding)

        def notify(stage, active_seconds, fold=None, candidate=None, **details):
            if self.status is not None:
                self.status({
                    "stage": stage,
                    "group_id": str(group_id),
                    "fold": fold,
                    "candidate": candidate,
                    "active_seconds": active_seconds,
                    "fold_index": fold_ids.index(fold) + 1 if fold else None,
                    "fold_count": len(fold_ids),
                    **details,
                })

        complete = store.read("complete", binding)
        if complete is not None:
            notify("cv_cached", complete["active_search_seconds"])
            return complete
        previous = store.read("active_wall", binding)
        prior_seconds = 0.0 if previous is None else float(previous["active_seconds"])
        started = time.perf_counter()

        def emit(
            stage: str, fold: str | None = None, candidate: str | None = None
        ) -> None:
            value = {
                "stage": stage,
                "group_id": str(group_id),
                "fold": fold,
                "candidate": candidate,
                "active_seconds": prior_seconds + time.perf_counter() - started,
            }
            store.write("active_wall", binding, value)
            notify(stage, value["active_seconds"], fold, candidate)

        def cached_rows(
            stage: str,
            fold: str,
            candidates: Sequence[Mapping[str, Any]],
            *,
            full: bool = False,
        ) -> list[dict[str, Any]]:
            identity = {
                "stage": stage,
                "fold": fold,
                "candidates": candidates,
                "full": full,
            }
            name = "rows/" + digest(identity)
            rows = store.read(name, identity)
            if rows is None:
                emit(stage, fold, candidates[0]["geometry_id"] if not full else None)
                rows = self.evaluator.attributes(fold, candidates, full=full)
                expected = {candidate["id"] for candidate in candidates}
                actual = {row.get("candidate_id") for row in rows}
                if actual != expected:
                    raise ValueError(
                        "Evaluator returned an incomplete candidate cohort"
                    )
                rows = [dict(row, fold_id=fold, group_id=str(group_id)) for row in rows]
                policy.aggregate_rows(rows, screen=not full)
                store.write(name, identity, rows)
            return rows

        try:
            geometries = policy.geometry_candidates()
            notify("cv_start", prior_seconds, geometry_count=len(geometries))
            paired = [policy.paired_candidates(g) for g in geometries]
            screen_rows = []
            for fold in fold_ids:
                for candidates in paired:
                    screen_rows.extend(cached_rows("screen", fold, candidates))
                emit("screen_fold_complete", fold)
            store.write("attribute_per_fold", binding, screen_rows)
            if hasattr(self.evaluator, "cleanup"):
                self.evaluator.cleanup("cap_complete", str(group_id))

            scores = {
                row["candidate_id"]: row
                for row in policy.aggregate_rows(screen_rows, screen=True)
            }
            geometry_rank = policy.rank_geometry(
                policy.combine_scores(geometries, scores), geometries
            )
            store.write("geometry_selection", binding, geometry_rank)

            def rank_screen(candidates):
                return policy.rank_attribute(
                    policy.combine_scores(candidates, scores),
                    candidates,
                    geometry_rank["reference"],
                    "screen",
                )

            coarse_candidates = policy.attribute_candidates(geometry_rank["selected"])
            coarse_rank = rank_screen(coarse_candidates)
            store.write("coarse_selection", binding, coarse_rank)
            fine_candidates = policy.fine_candidates(coarse_rank, coarse_candidates)
            capped_rank = rank_screen(coarse_candidates + fine_candidates)
            store.write("cap_selection", binding, capped_rank)
            confirmation = policy.confirmation_candidates(capped_rank)
            manifest = {
                "G": geometries,
                "paired": paired,
                "coarse_attributes": coarse_candidates,
                "fine": fine_candidates,
                "confirmation": confirmation,
            }
            store.write("actual_candidate_manifest", binding, manifest)

            final_rank = capped_rank
            confirmation_seconds = 0.0
            if confirmation:
                confirmation_started = time.perf_counter()
                confirmation_rows = []
                for fold in fold_ids:
                    confirmation_rows.extend(
                        cached_rows("full_validation", fold, confirmation, full=True)
                    )
                    emit("full_validation_fold_complete", fold)
                aggregates = policy.aggregate_rows(confirmation_rows)
                full_geometry = policy.rank_geometry(aggregates, confirmation)
                final_rank = policy.rank_attribute(
                    aggregates, confirmation, full_geometry["reference"], "complete"
                )
                store.write("confirmation_per_fold", binding, confirmation_rows)
                store.write("confirmation_selection", binding, final_rank)
                confirmation_seconds = time.perf_counter() - confirmation_started
            if hasattr(self.evaluator, "cleanup"):
                self.evaluator.cleanup("end", str(group_id))
            result = {
                "status": "complete",
                "version": policy.VERSION,
                "group_id": str(group_id),
                "top1": final_rank["top2"][0],
                "top2": final_rank["top2"][1],
                "cP": final_rank["cP"],
                "structure_goal_met": final_rank["structure_goal_met"],
                "explicit_fallback_to_cP": final_rank["explicit_fallback_to_cP"],
                "selected_scalar_evidence": [
                    row
                    for row in final_rank["all_scored"]
                    if row["id"]
                    in {candidate["id"] for candidate in final_rank["top2"]}
                ],
                "folds": list(fold_ids),
                "logical_geometry_candidates": len(geometries),
                "logical_attribute_candidates": len(coarse_candidates),
                "logical_fine_candidates": len(fine_candidates),
                "unique_confirmation_candidates": len(confirmation),
                "active_search_seconds": prior_seconds + time.perf_counter() - started,
                "full_validation_folds": len(fold_ids) if confirmation else 0,
                "paired_evaluations_per_geometry": len(paired[0]),
                "confirmation_seconds": confirmation_seconds,
                "timing_includes": [
                    "input loading and fitting",
                    "validation section reconstruction",
                    "validation metrics",
                    "ranking",
                    "cache IO",
                    "full-resolution validation when needed",
                    "cleanup",
                ],
                "timing_excludes": [
                    "imports/CUDA initialization",
                    "preflight",
                    "data preparation",
                    "final reconstruction and evaluation",
                ],
                "implementation_binding": binding,
            }
            result = plain(result)
            result["selection_seal"] = digest(result)
            store.write("complete", binding, result)
            emit("complete")
            return result
        except BaseException:
            emit("exception")
            raise
