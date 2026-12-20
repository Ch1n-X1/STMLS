"""Fixed-grid CV and replay checks with small, in-memory folds."""
from __future__ import annotations

import numpy as np
import pytest

from stmls.cv import CVSearch, LoadedFold, ReplayEvaluator, policy
from stmls.cv.evaluation import probability_from_operands
from stmls.cv.sampling import current_full_counts, use_full_counts


def test_fixed_grid_and_refinement():
    geometries = policy.geometry_candidates()
    assert [policy.geometry_signature(g) for g in geometries] == [
        (b, c, 0.7, 20, 50, 36) for b in (0.25, 0.5) for c in (0.5, 0.75)
    ]
    coarse = policy.attribute_candidates(geometries[:2])
    assert len(coarse) == 90
    assert {c["retrieval"] for c in coarse} == {32}
    assert {c["alpha"] for c in coarse} == {i / 4 for i in range(5)}
    assert {c["final_class_blend"] for c in coarse} == {i / 8 for i in range(9)}
    # Neighboring bases share a midpoint. Evaluate it only once.
    fine = policy.fine_candidates({"top2": [coarse[9], coarse[18]]}, coarse)
    assert {c["alpha"] for c in fine} == {0.125, 0.375, 0.625}
    assert len(fine) == len({c["id"] for c in fine}) == 27


@pytest.mark.parametrize(
    "loss, gain, selected",
    [(0.025, 0.05, True), (0.075, 0.149, False), (0.10, 0.20, True), (0.11, 0.30, False)],
)
def test_structure_gain_must_cover_twice_the_correlation_loss(loss, gain, selected):
    geometry = policy.geometry_candidates()[0]
    grid = policy.attribute_candidates([geometry])
    reference, trial = grid[0], grid[9]  # Same pi, different alpha.
    distances = dict.fromkeys(policy.GEOMETRY, 1.0)
    baseline = {
        **distances,
        **dict.fromkeys(policy.CLASS, 0.8),
        **dict.fromkeys(policy.PCC, 1.0),
        "Moran_MAE": 1.0,
        "Geary_MAE": 1.0,
        "candidate_id": reference["id"],
    }
    alternative = dict(
        baseline,
        gene_PCC=1.0 - loss,
        Moran_MAE=1.0 - gain,
        Geary_MAE=1.0 - gain,
        candidate_id=trial["id"],
    )
    result = policy.rank_attribute(
        [baseline, alternative], [reference, trial], distances, "screen"
    )
    assert result["cP"] == reference
    assert result["top2"][0] == (trial if selected else reference)
    assert result["all_scored"][1]["required_structural_gain"] == pytest.approx(2 * loss)
    if not selected:
        assert result["all_scored"][1]["backup_not_joint_feasible"]


class Scores:
    """Expression and label optima differ, with optional structural improvement."""

    def __init__(self, improve=False):
        self.improve = improve
        self.calls = []

    def attributes(self, fold, candidates, *, full):
        self.calls.append((fold, full, candidates))
        rows = []
        for c in candidates:
            alpha, pi = c["alpha"], c["final_class_blend"]
            error = 1.0
            if self.improve and not full:
                error = 0.5 + abs(alpha - 0.375)
            score = {
                **dict.fromkeys(policy.GEOMETRY, 1.0),
                **dict.fromkeys(policy.PCC, 0.9 - 0.08 * abs(alpha - 0.75)),
                **dict.fromkeys(policy.CLASS, 0.8 - abs(pi - 0.125)),
                "Moran_MAE": error,
                "Geary_MAE": error,
            }
            for direction in ("GT_to_G", "G_to_GT"):
                rows.append(dict(score, candidate_id=c["id"], direction=direction))
        return rows


@pytest.mark.parametrize("improve", [False, True])
def test_screen_then_recheck_distinct_finalists_only(improve):
    evaluator = Scores(improve)
    result = CVSearch(evaluator).run(["a", "b"])
    assert result["top1"]["alpha"] == 0.75
    assert result["top1"]["final_class_blend"] == 0.125
    assert result["full_validation_folds"] == (2 if improve else 0)
    assert len(evaluator.calls) == 8 + result["full_validation_folds"]
    for _, full, candidates in evaluator.calls[:8]:
        assert not full
        assert [(c["alpha"], c["final_class_blend"]) for c in candidates] == [
            (i / 8, i / 8) for i in range(9)
        ]
    for _, full, candidates in evaluator.calls[8:]:
        assert full
        assert [c["alpha"] for c in candidates] == [0.375, 0.75]
        assert all(c["final_class_blend"] == 0.125 for c in candidates)


def test_checkpoint_identity_and_incompatible_scope(tmp_path):
    evaluator = Scores()
    search = CVSearch(evaluator, output_dir=tmp_path, bindings={"data": "a"})
    expected = search.run(["fold"])
    assert search.run(["fold"]) == expected
    assert len(evaluator.calls) == 4
    with pytest.raises(ValueError, match="changed"):
        CVSearch(evaluator, output_dir=tmp_path, bindings={"data": "b"}).run(["fold"])
    (tmp_path / "cv_other_scope.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="Incompatible CV checkpoints"):
        search.run(["fold"])


def test_full_counts_are_scoped_even_on_failure():
    assert current_full_counts() is None
    with use_full_counts((200, 400)):
        with pytest.raises(RuntimeError):
            with use_full_counts((10, 20)):
                assert current_full_counts() == (10, 20)
                raise RuntimeError
        assert current_full_counts() == (200, 400)
    assert current_full_counts() is None


def test_probability_replay_uses_the_logarithmic_pool_across_the_grid():
    geometry = np.array([[0.25, 0.75], [0.1, 0.9]], dtype=np.float32)
    expression = np.array([[0.5, 0.5], [0.6, 0.4]], dtype=np.float32)
    operands = dict(geometry_probability=geometry, expression_probability=expression)
    for i in range(9):
        pi = i / 8
        actual = probability_from_operands(operands, pi)
        expected = geometry ** (1 - pi) * expression ** pi
        expected /= expected.sum(axis=1, keepdims=True)
        assert actual.dtype == np.float32
        np.testing.assert_allclose(actual, expected, rtol=1e-6)


def test_replay_multiquery_and_full_fold_reuse():
    x = np.arange(24, dtype=np.float32).reshape(8, 3)
    coords = np.column_stack((np.arange(8), np.zeros((8, 2))))
    names = np.array(["a", "b"])
    labels = names[np.arange(8) % 2]
    validation = dict(X=x, coords=coords, labels=labels)
    calls = []

    def load(fold, *, full):
        return LoadedFold(
            pair=full,
            validation=validation,
            queries=(slice(0, 4), slice(4, 8)),
            contract={"full_counts": (100, 300)},
        )

    def predict(pair, query, candidate, *, geometry_only, capture_operands):
        assert capture_operands and not geometry_only
        assert current_full_counts() == (100, 300)
        calls.append((pair, candidate["geometry_id"]))
        prob = np.eye(2, dtype=np.float32)[np.arange(8)[query] % 2]
        prediction = dict(
            coords_pred=coords[query],
            expression_pred=x[query],
            probability=prob,
            label_names=names,
        )
        operands = dict(
            E_low=x[query],
            E_high=x[query],
            geometry_probability=prob,
            expression_probability=prob,
        )
        return prediction, operands

    evaluator = ReplayEvaluator(
        load, predict, probability_replay=lambda operands, pi: operands["geometry_probability"]
    )
    g1, g2 = policy.geometry_candidates()[:2]
    c1, c2 = policy.paired_candidates(g1)[:2]
    c3 = policy.paired_candidates(g2)[0]
    for full in (False, True):
        rows = evaluator.attributes("fold", [c1, c2, c3], full=full)
        assert len(rows) == 6
        assert all(r["ACC"] == 1 and r["N_pred"] == 8 for r in rows)
        assert current_full_counts() is None
    assert calls == [(full, g) for full in (False, True) for g in ("G01", "G02") for _ in range(2)]


@pytest.mark.parametrize("improve", [False, True])
def test_progress_reports_cv_folds_and_cached_results(tmp_path, capsys, improve):
    from stmls import show_progress

    baseline = CVSearch(Scores(improve)).run(["a", "b"])
    assert capsys.readouterr().out == ""
    search = CVSearch(
        Scores(improve), status=show_progress, output_dir=tmp_path, bindings={"data": "a"}
    )
    result = search.run(["a", "b"])
    assert result["top1"] == baseline["top1"]
    assert result["selected_scalar_evidence"] == baseline["selected_scalar_evidence"]
    output = capsys.readouterr().out
    assert "[CV] Screening 4 geometries" in output
    assert "Screening 1/2 (a)" in output
    assert "Screening 2/2 (b)" in output
    assert ("Full validation 2/2 (b)" in output) == improve
    assert "Selection complete" in output
    assert search.run(["a", "b"]) == result
    assert "Loaded the completed selection" in capsys.readouterr().out
