"""CPU tests for prediction files, timing and worker coordination."""
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from scipy import sparse

from stmls.runtime import ComputeClock, RuntimeConfig
from stmls.runtime.executor import validate_output_directory
from stmls.runtime.io import content_fingerprint, file_sha256, save_arrays
from stmls.runtime.locks import OwnershipError, OwnershipLock


@pytest.mark.parametrize(
    "field,value",
    [
        ("workers", 0),
        ("workers", True),
        ("threads_per_worker", 1.5),
        ("worker_ram_gib", float("nan")),
        ("ram_reserve_gib", -1),
        ("gpu_index", 0.5),
        ("cpu_ids", (0, 0)),
        ("overwrite", True),
    ],
)
def test_invalid_resource_budgets_are_rejected(field, value):
    with pytest.raises((TypeError, ValueError)):
        RuntimeConfig(**{field: value})


def test_clock_nested_exclusions_count_once():
    with patch("stmls.runtime.clock.perf_counter", side_effect=[0.0, 2.0, 5.0, 10.0]):
        clock = ComputeClock()
        clock.start()
        with clock.exclude("write"):
            with clock.exclude("nested"):
                pass
        clock.stop()
    assert clock.result() == {
        "algorithm_seconds": 7.0,
        "native_wall_seconds": 10.0,
        "excluded_seconds": 3.0,
        "exclusions": {"write": 3.0},
    }


def test_sparse_fingerprint_binds_expression_and_order():
    original = sparse.csr_matrix([[0.0, 1.0], [2.0, 0.0]])
    assert content_fingerprint(original) == content_fingerprint(original.copy())
    changed = original.copy()
    changed.data[0] = 3.0
    assert content_fingerprint(original) != content_fingerprint(changed)
    assert content_fingerprint(original) != content_fingerprint(original[::-1])


def test_archive_roundtrip_is_lossless_and_hashed(tmp_path):
    arrays = {
        "coords": np.arange(12, dtype=np.float64).reshape(4, 3),
        "labels": np.asarray(["A", "B", "A", "C"]),
    }
    output = tmp_path / "prediction.npz"
    metadata = save_arrays(output, arrays, compress=True)
    assert metadata["sha256"] == file_sha256(output)
    with np.load(output, allow_pickle=False) as archive:
        for name, value in arrays.items():
            np.testing.assert_array_equal(archive[name], value)
    with pytest.raises(ValueError):
        save_arrays(tmp_path / "object.npz", {"unsafe": np.asarray([object()])})


def test_live_owner_is_never_reclaimed(tmp_path):
    path = tmp_path / "owner.lock"
    with OwnershipLock(path):
        before = path.read_bytes()
        with pytest.raises(OwnershipError):
            with OwnershipLock(path):
                pass
        assert path.read_bytes() == before
    assert not path.exists()


def test_outputs_cannot_enter_method_repository(tmp_path):
    import stmls

    package = Path(stmls.__file__).resolve().parent
    with pytest.raises(ValueError):
        validate_output_directory(package / "results")
    assert (
        validate_output_directory(tmp_path / "predictions") == tmp_path / "predictions"
    )


def test_custom_install_allows_sibling_outputs(tmp_path, monkeypatch):
    from stmls import _paths
    from stmls.cv.checkpoint import Checkpoints

    package = tmp_path / "libraries" / "stmls"
    monkeypatch.setattr(_paths, "__file__", str(package / "_paths.py"))
    output = tmp_path / "results"
    assert Checkpoints(output, {}).directory == output.resolve()
    with pytest.raises(ValueError):
        Checkpoints(package / "results", {})


def test_source_checkout_keeps_outputs_outside_repo(tmp_path, monkeypatch):
    from stmls import _paths

    checkout = tmp_path / "checkout"
    checkout.mkdir()
    (checkout / "pyproject.toml").touch()
    monkeypatch.setattr(_paths, "__file__", str(checkout / "src" / "stmls" / "_paths.py"))
    with pytest.raises(ValueError):
        validate_output_directory(checkout / "predictions")
    assert validate_output_directory(tmp_path / "results") == (tmp_path / "results").resolve()


def test_atomic_json_nested_numpy(tmp_path):
    from stmls.runtime.io import atomic_json, read_json

    arrays = {
        "vector": np.asarray([0.25, 0.75], dtype=np.float32),
        "matrix": np.asarray([[1, 2], [3, 4]], dtype=np.int16),
        "zero_d": np.asarray(2.5, dtype=np.float32),
        "text": np.asarray(["left", "right"], dtype="U5"),
        "empty": np.empty((0, 3), dtype=np.float64),
    }
    before = {key: (value.copy(), value.shape, value.dtype, value.flags.writeable)
              for key, value in arrays.items()}
    payload = {"audit": {"prior": arrays["vector"], "nested": [arrays["matrix"],
               {"z": arrays["zero_d"], "names": arrays["text"], "empty": arrays["empty"]}],
               "count": np.int64(7), "weight": np.float32(0.5), "enabled": np.bool_(True)}}
    path = tmp_path / "audit.json"
    atomic_json(path, payload)
    assert read_json(path) == {"audit": {"prior": [0.25, 0.75],
        "nested": [[[1, 2], [3, 4]], {"z": 2.5, "names": ["left", "right"], "empty": []}],
        "count": 7, "weight": 0.5, "enabled": True}}
    for key, value in arrays.items():
        original, shape, dtype, writeable = before[key]
        np.testing.assert_array_equal(value, original)
        assert value.shape == shape and value.dtype == dtype
        assert value.flags.writeable == writeable
    assert not list(tmp_path.glob("*.tmp"))


def test_batch_api_uses_stmls_by_default(tmp_path):
    from stmls import run_pair_jobs

    with pytest.raises(ValueError, match="No source pairs"):
        run_pair_jobs([], output_dir=tmp_path)


def test_prediction_metadata_is_portable(tmp_path):
    import json
    from types import SimpleNamespace

    from stmls.io import save_prediction

    path = tmp_path / "level.npz"
    prediction = SimpleNamespace(arrays={"values": np.arange(3)}, audit={}, timing={})
    save_prediction(path, prediction)
    audit = path.with_suffix(".audit.json")
    assert json.loads(audit.read_text(encoding="utf-8"))["prediction"] == path.name
    path.unlink()
    with pytest.raises(FileExistsError):
        save_prediction(path, prediction)
