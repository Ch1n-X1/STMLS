"""Exception timing and success-path semantics without model or GPU execution."""
import sys
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest

from stmls import MethodConfig, Query
from stmls import api


def fake_pair(monkeypatch, generate, *, stop_fails=False):
    events = []
    invocations = []

    class Clock:
        def __init__(self, synchronize):
            assert synchronize is None

        def start(self):
            events.append("start")

        def stop(self):
            events.append("stop")
            if stop_fails:
                raise ValueError("synthetic clock stop failure")

        def result(self):
            events.append("result")
            return {"algorithm_seconds": 0.75, "native_wall_seconds": 1.0,
                    "excluded_seconds": 0.25, "exclusions": {"test": 0.25}}

    class State:
        def clone(self):
            return self

    def native_generate(**kwargs):
        events.append("generate")
        invocations.append(kwargs)
        return generate()

    native = ModuleType("stmls.native")
    native.generate_target = native_generate
    monkeypatch.setitem(sys.modules, "stmls.native", native)
    monkeypatch.setattr(api, "ComputeClock", Clock)
    pair = api.FittedPair.__new__(api.FittedPair)
    pair.closed = False
    pair._acceleration = None
    pair.left = SimpleNamespace(source_id="left", reference_mean_z=0.0)
    pair.right = SimpleNamespace(source_id="right", reference_mean_z=2.0)
    pair.device = "cpu"
    pair.torch = SimpleNamespace(set_rng_state=lambda state: events.append("rng"))
    pair._rng = (np.random.get_state(), State(), [])
    pair.source = {"sentinel": "source"}
    pair.hierarchy = {"sentinel": "hierarchy"}
    pair.representations = {"sentinel": "representations"}
    pair.method = {"sentinel": "method"}
    pair.config = MethodConfig(d_g=2, d_1=4, d_2=6)
    pair.geometry_only = False
    pair.coordinate_min = np.asarray([1.0, 2.0, 3.0], np.float32)
    pair.coordinate_scale = np.asarray([4.0, 5.0, 6.0], np.float32)
    return pair, events, invocations


def test_native_exception_preserves_identity_and_exact_clock_result(monkeypatch):
    error = RuntimeError("synthetic native failure")

    def fail():
        raise error

    pair, events, invocations = fake_pair(monkeypatch, fail)
    with pytest.raises(RuntimeError, match="synthetic native failure") as caught:
        pair.predict(Query(1, target_z=1.0))
    assert caught.value is error
    assert error.native_timing == {
        "algorithm_seconds": 0.75, "native_wall_seconds": 1.0,
        "excluded_seconds": 0.25, "exclusions": {"test": 0.25},
        "shared_source_fit_excluded": True,
    }
    assert events == ["rng", "start", "generate", "stop", "result"]
    assert len(invocations) == 1


def test_clock_failure_never_masks_native_exception_or_fabricates_timing(monkeypatch):
    error = RuntimeError("original native failure")

    def fail():
        raise error

    pair, events, invocations = fake_pair(monkeypatch, fail, stop_fails=True)
    with pytest.raises(RuntimeError, match="original native failure") as caught:
        pair.predict(Query(1, target_z=1.0))
    assert caught.value is error
    assert not hasattr(error, "native_timing")
    assert events == ["rng", "start", "generate", "stop"]
    assert len(invocations) == 1


def test_success_preserves_array_bytes_and_single_native_call(monkeypatch):
    original_coords = np.asarray([[0.25, 0.5, 0.75]], np.float32)
    expression = np.asarray([[2.0, 7.0]], np.float32)
    original_bytes = original_coords.tobytes()
    native_result = SimpleNamespace(
        arrays={"coords_pred": original_coords, "expression_pred": expression},
        audit={"native": "unchanged"}, operands={"sentinel": "operand"},
    )
    pair, events, invocations = fake_pair(monkeypatch, lambda: native_result)
    prediction = pair.predict(Query(1, target_z=1.0))
    expected = np.asarray([[2.0, 4.5, 7.5]], np.float32)
    assert prediction.arrays["coords_pred"].tobytes() == expected.tobytes()
    assert original_coords.tobytes() == original_bytes
    assert prediction.arrays["expression_pred"] is expression
    assert prediction.operands is native_result.operands
    assert native_result.audit == {"native": "unchanged"}
    assert prediction.audit["query"]["t"] == 0.5
    assert prediction.timing["algorithm_seconds"] == 0.75
    assert prediction.timing["shared_source_fit_excluded"] is True
    assert events == ["rng", "start", "generate", "stop", "result"]
    assert len(invocations) == 1