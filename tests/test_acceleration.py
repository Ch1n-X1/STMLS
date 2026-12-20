"""CPU regression tests for the optional fitted-pair acceleration path."""

import unittest
from unittest.mock import patch

import numpy as np

from stmls import MethodConfig, Query, RuntimeConfig, SliceData, fit_pair
from stmls.acceleration import PairAcceleration
from stmls.core.donors import limit_donor_support
from stmls.core.pointcloud import _side_quotas
from stmls.cv.sampling import use_full_counts


def _pair():
    rng = np.random.default_rng(7)
    n = 224
    xy = rng.random((n, 2))
    baseline = rng.poisson(3, (n, 80))
    for z, name in enumerate(("L", "R")):
        yield SliceData(
            baseline + rng.poisson(2.5, baseline.shape),
            np.column_stack([xy + rng.normal(0, 0.095, xy.shape), np.full(n, z)]),
            np.where(xy[:, 0] > 0.5, "A", "B"),
            [f"g{i}" for i in range(baseline.shape[1])],
            [f"{name}_{i}" for i in range(n)],
            name,
        )


class AccelerationTests(unittest.TestCase):
    def test_vectorized_taper_preserves_ties_and_audit(self):
        rng = np.random.default_rng(3)
        sides = np.tile([-1, 1], (40, 16))
        matrix = {
            "weight": rng.uniform(0.1, 1.0, sides.shape),
            "source_row": rng.integers(0, 11, sides.shape),
            "distance": rng.integers(0, 4, sides.shape),
            "side": sides,
            "allocation_mode": "continuous_capped_taper",
        }
        for k in (2, 24):
            for t in (0.01, 0.33, 0.5, 0.95):
                opts = dict(matrix, active_support=k, lambda_left=1 - t, lambda_right=t)
                expected, reference = limit_donor_support(**opts)
                actual, audit = limit_donor_support(**opts, vectorized=True)
                np.testing.assert_array_equal(actual, expected)
                self.assertEqual(audit, reference)

    def test_original_sizes_set_mass_and_sample_sizes_set_bounds(self):
        config = {"side_quota_mode": "depth_density", "allocation_counts": (900, 100)}
        left, right, _, audit = _side_quotas("L", "R", 30, 30, 0.5, 40, config)
        self.assertEqual(audit["side_quota_nominal"], {"L": 36, "R": 4})
        self.assertEqual((left, right), (30, 10))

    def test_compact_expression_preserves_endpoints_and_inputs(self):
        from stmls.core.joint import JointConfig, run_joint_assembly

        rng = np.random.default_rng(64)
        low, high = rng.normal(size=(2, 23, 10)).astype(np.float32)
        originals = (low.copy(), high.copy())
        for alpha in (0.0, 0.3, 1.0):
            options = dict(
                config=JointConfig(spectral_alpha=alpha, final_class_blend=0),
                geometry_probability=np.full((23, 2), 0.5),
                weight=np.ones((23, 1)),
                build_low_expression=lambda _: low,
                build_high_expression=lambda _: high,
                diagnostic_rows=7,
            )
            expected = run_joint_assembly(**options)
            actual = run_joint_assembly(**options, compact=True)
            np.testing.assert_array_equal(expected.expression, actual.expression)
            np.testing.assert_array_equal(expected.probability, actual.probability)
            self.assertEqual(actual.audit, expected.audit)
            self.assertIsNone(actual.low_expression)
            self.assertIsNone(actual.high_expression)
            np.testing.assert_array_equal((low, high), originals)

    def test_interactive_fallback_and_close(self):
        state = PairAcceleration()
        with patch("stmls.acceleration._can_spawn", return_value=False):
            self.assertIsNone(state.executor)
        state.fields["sentinel"] = object()
        state.close()
        state.close()
        self.assertFalse(state.fields)
        with self.assertRaises(RuntimeError):
            _ = state.executor

    def test_two_depths_match_reference_with_and_without_operands(self):
        runtime = RuntimeConfig(device="cpu", threads_per_worker=1)
        config = MethodConfig(planar=True, d_2=72, alpha=0.4, pi=0.5)
        queries = (Query(100, t=0.4), Query(100, t=0.6))
        with fit_pair(*_pair(), config, runtime) as reference:
            self.assertIsNone(reference._acceleration)
            expected = [reference.predict(q, capture_operands=True) for q in queries]

        with fit_pair(*_pair(), config, runtime, accelerate=True) as fast:
            first = fast.predict(queries[0])
            self.assertFalse(first.operands)
            fields = fast._acceleration.fields["fields"]
            second = fast.predict(queries[1], capture_operands=True)
            self.assertIs(fields, fast._acceleration.fields["fields"])
        self.assertFalse(fast._acceleration.fields)
        self.assertIsNone(fast._acceleration._executor)
        for actual, ref in zip((first, second), expected):
            self.assertEqual(actual.arrays.keys(), ref.arrays.keys())
            for name, value in ref.arrays.items():
                np.testing.assert_array_equal(actual.arrays[name], value)
            self.assertEqual(actual.audit["joint"], ref.audit["joint"])
        for name, value in expected[1].operands.items():
            np.testing.assert_array_equal(second.operands[name], value)

    def test_geometry_uses_original_counts_only_within_fold(self):
        runtime = RuntimeConfig(device="cpu", threads_per_worker=1)
        config = MethodConfig(planar=True, alpha=0.0, pi=0.0)
        with fit_pair(*_pair(), config, runtime, geometry_only=True) as pair:
            query = Query(100, t=0.5)
            with use_full_counts((600, 400)):
                quotas = pair.predict(query).audit["point"]["side_quota"]
                self.assertEqual(quotas, {"L": 60, "R": 40})
            quotas = pair.predict(query).audit["point"]["side_quota"]
            self.assertEqual(quotas, {"L": 50, "R": 50})


def test_progress_preserves_predictions_and_default_silence(capsys):
    from stmls import predict, show_progress

    runtime = RuntimeConfig(device="cpu", threads_per_worker=1)
    config = MethodConfig(planar=True, d_2=72, alpha=0.4, pi=0.5)
    query = Query(100, t=0.4, query_id="middle")
    expected = predict(*_pair(), query, config, runtime)
    assert capsys.readouterr().out == ""
    actual = predict(*_pair(), query, config, runtime, status=show_progress)
    progress = capsys.readouterr().out
    assert "[Fit] L + R ready" in progress
    assert "[Reconstruction] Generating 100 points for middle" in progress
    assert "[Reconstruction] middle ready" in progress
    assert actual.arrays.keys() == expected.arrays.keys()
    for key in expected.arrays:
        np.testing.assert_array_equal(actual.arrays[key], expected.arrays[key])


if __name__ == "__main__":
    unittest.main()
