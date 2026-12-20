"""Plain-text progress for notebooks, terminals and static documentation."""
from __future__ import annotations

from typing import Any, Callable, Mapping

Status = Callable[[Mapping[str, Any]], None]


def show_progress(event: Mapping[str, Any]) -> None:
    """Pass as status=show_progress to cross_validate, fit_pair or predict.

    Cross-validation reports cumulative active time. Fit and reconstruction
    report their individual computation times. Only completed stages report
    elapsed time, so the same output works in a notebook and a static page.
    """
    stage = event["stage"]
    if stage == "cv_start":
        message = f"[CV] Screening {event['geometry_count']} geometries."
    elif stage in ("screen_fold_complete", "full_validation_fold_complete"):
        label = "Screening" if stage == "screen_fold_complete" else "Full validation"
        message = (
            f"[CV] {label} {event['fold_index']}/{event['fold_count']} "
            f"({event['fold']}) complete | {event['active_seconds']:.1f} s elapsed"
        )
    elif stage == "full_validation" and event["fold_index"] == 1:
        message = "[CV] Comparing finalists at full resolution."
    elif stage == "complete":
        message = f"[CV] Selection complete | {event['active_seconds']:.1f} s total"
    elif stage == "cv_cached":
        message = "[CV] Loaded the completed selection from disk."
    elif stage == "exception":
        message = "[CV] Selection interrupted."
    elif stage == "fit_start":
        message = "[Fit] Learning expression profiles and spatial anchors."
    elif stage == "fit_complete":
        message = (
            f"[Fit] {event['left']} + {event['right']} ready "
            f"| {event['algorithm_seconds']:.2f} s"
        )
    elif stage == "predict_start":
        message = (
            f"[Reconstruction] Generating {event['n_points']:,} points "
            f"for {event['query_id']}."
        )
    elif stage == "predict_complete":
        message = (
            f"[Reconstruction] {event['query_id']} ready "
            f"| {event['algorithm_seconds']:.2f} s"
        )
    else:
        return
    print(message, flush=True)
