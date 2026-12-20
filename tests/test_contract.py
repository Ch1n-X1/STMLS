"""Input validation, interpolation conditions and cross-validation sampling."""

from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from stmls import MethodConfig, Query, RuntimeConfig, SliceData, cross_validate
from stmls.cv import KnownTriplet
from stmls.inputs import as_slice


def layer(source_id, offset, n=12):
    coords = np.column_stack(
        [
            np.arange(n, dtype=np.float64) + 1.23456789123,
            np.arange(n, dtype=np.float64) * 0.31,
            offset + np.arange(n, dtype=np.float64) * 0.001,
        ]
    )
    return SliceData(
        sparse.csr_matrix(np.ones((n, 8), np.float32)),
        coords,
        np.full(n, "domain"),
        np.asarray([f"g{i}" for i in range(8)]),
        np.asarray([f"{source_id}_{i}" for i in range(n)]),
        source_id,
    )


@pytest.mark.parametrize("field", ["labels", "cell_ids", "gene_names"])
@pytest.mark.parametrize("missing", [None, np.nan, pd.NA, "", "  "])
def test_missing_metadata_is_rejected_before_string_conversion(field, missing):
    data = layer("A", 0)
    values = list(getattr(data, field))
    values[0] = missing
    with pytest.raises(ValueError, match=field):
        replace(data, **{field: values})


def test_anndata_preserves_category_values_and_rejects_missing_labels():
    data = layer("A", 0, n=2)
    adata = SimpleNamespace(
        X=data.expression,
        obsm={"xyz": data.coords},
        obs=pd.DataFrame({"group": pd.Categorical(["B", "A"])}),
        var_names=data.gene_names,
        obs_names=data.cell_ids,
    )
    options = {"source_id": "A", "coordinate_key": "xyz", "label_key": "group"}
    result = SliceData.from_anndata(adata, **options)
    np.testing.assert_array_equal(result.labels, ["B", "A"])
    adata.obs.loc[0, "group"] = pd.NA
    with pytest.raises(ValueError, match="labels"):
        SliceData.from_anndata(adata, **options)


@pytest.mark.parametrize(
    "field,value",
    [
        ("source_id", "  "),
        ("source_id", 3),
        ("labels", [["a"], ["b"]]),
        ("gene_names", np.arange(8).reshape(-1, 1)),
        ("cell_ids", [["A"], ["B"]]),
        ("coords", 0.0),
        ("coords", np.zeros((2, 2))),
        ("coords", np.full((2, 3), np.inf)),
        ("expression", np.arange(16)),
        ("expression", np.full((2, 8), np.nan)),
        ("expression", np.ones((2, 8), dtype=complex)),
        ("reference_mean_z", [1.0]),
    ],
)
def test_invalid_section_inputs(field, value):
    with pytest.raises(ValueError, match=field):
        replace(layer("A", 0, n=2), **{field: value})


def test_folder_depth_and_identifier_overrides_are_validated(tmp_path):
    data = layer("A", 0)
    sparse.save_npz(tmp_path / "expression.npz", data.expression)
    np.savez(
        tmp_path / "metadata.npz",
        source_id=data.source_id,
        coords=data.coords,
        labels=data.labels,
        genes=data.gene_names,
        cell_id=data.cell_ids,
    )
    assert as_slice(tmp_path).source_id == "A"
    assert as_slice({"path": tmp_path, "reference_mean_z": 5}).reference_mean_z == 5
    with pytest.raises(ValueError, match="reference_mean_z"):
        as_slice({"path": tmp_path, "reference_mean_z": np.nan})
    with pytest.raises(ValueError, match="source_id"):
        as_slice({"path": tmp_path, "source_id": ""})


def test_subset_accepts_boolean_masks_and_integer_indices():
    data = layer("A", 0, n=3)
    subset = data.subset([True, False, True])
    np.testing.assert_array_equal(subset.cell_ids, ["A_0", "A_2"])
    assert subset.reference_mean_z == data.reference_mean_z
    assert subset.fingerprint() == data.subset([0, 2]).fingerprint()
    for rows in ([True, False], [1.5], [[0, 1]]):
        with pytest.raises(ValueError):
            data.subset(rows)


def test_fraction_and_absolute_depth_must_agree():
    left, right = layer("L", 0, n=1), layer("R", 10, n=1)
    assert Query(10, t=0.5, target_z=5).resolve(left, right) == (0.5, 5.0)
    with pytest.raises(ValueError, match="same depth"):
        Query(10, t=0.5, target_z=9).resolve(left, right)
    for query in (Query(10, t=np.nan), Query(10, t=[0.5]), Query(10, target_z=np.inf)):
        with pytest.raises(ValueError):
            query.resolve(left, right)


def test_coordinate_precision_and_sampling_preserve_query_condition():
    left, middle, right = layer("left", 0), layer("middle", 10), layer("right", 20)
    assert left.coords.dtype == np.float64
    assert left.coords[0, 0] == 1.23456789123
    reference = Query(7, target_z=middle.reference_mean_z).resolve(left, right)
    np.testing.assert_equal(
        Query(7, target_z=middle.reference_mean_z).resolve(
            left.subset(np.asarray([1, 4])),
            right.subset(np.asarray([8, 9])),
        ),
        reference,
    )


@pytest.mark.parametrize(
    "override",
    [
        {"unexpected_field": 0.25},
        {"feature_mode": "counts"},
        {"active": 4},
        {"bandwidth": 0.1},
        {"raw_blend": 0.3},
    ],
)
def test_candidate_rejects_unrecognized_or_inconsistent_fields(override):
    with pytest.raises((ValueError, TypeError)):
        MethodConfig.from_candidate(override)


def test_infeasible_query_fails_before_generation():
    left, right = layer("left", 0), layer("right", 20)
    with pytest.raises(ValueError):
        Query(10, target_z=30).resolve(left, right)
    with pytest.raises(ValueError):
        Query(0, t=0.5).resolve(left, right)


def test_cross_validation_uses_only_the_input_sections():
    known = [layer("L", 0, 3000), layer("M", 10, 3000), layer("R", 20, 3000)]
    seen = []

    def check_search(search, fold_ids, **kwargs):
        assert search.evaluator.known_source_ids == frozenset({"L", "M", "R"})
        capped = search.evaluator._load("fold", False)
        full = search.evaluator._load("fold", True)
        assert [len(x.coords) for x in capped.pair] == [2048, 2048]
        assert len(capped.validation[1]["coords"]) == 1024
        assert len(full.validation[1]["coords"]) == 3000
        assert capped.queries[0].t == full.queries[0].t
        assert capped.queries[0].target_z == full.queries[0].target_z
        assert capped.queries[0].resolve(*capped.pair) == full.queries[0].resolve(
            *full.pair
        )
        assert capped.contract["full_counts"] == (3000, 3000)
        assert capped.validation_source_id == "M"
        assert capped.source_ids == ("L", "R")
        assert not ({"M"} & {x.source_id for x in capped.pair})
        seen.append(True)
        return {"status": "complete"}

    with patch("stmls.workflow._device", return_value=(None, "cpu")), patch(
        "stmls.workflow.importlib.metadata.version", return_value="test"
    ), patch("stmls.workflow.CVSearch.run", check_search):
        result = cross_validate(
            known,
            folds=[KnownTriplet("fold", "L", "M", "R")],
            config=MethodConfig(d_g=3, d_1=4, d_2=6),
            runtime=RuntimeConfig(device="cpu"),
        )
    assert result["status"] == "complete"
    assert seen == [True]


def test_panels_and_masks_follow_section_ids():
    sections = [layer(k, depth, 2200) for k, depth in zip("LMR", [20, 10, 0])]
    sections[0].gene_names = sections[0].gene_names[::-1].copy()
    for section in sections:
        values = np.array([int(g[1:]) for g in section.gene_names], np.float32)
        section.expression = sparse.csr_matrix(np.tile(values, (2200, 1)))
    mask = np.arange(2200) % 3 == 0

    def check_search(search, fold_ids, **kwargs):
        for full in (False, True):
            data = search.evaluator._load("test", full)
            expression, meta = data.validation
            np.testing.assert_array_equal(meta["genes"], ["g4", "g0", "g7"])
            rows = meta["original_row_indices"]
            np.testing.assert_array_equal(meta["attribute_mask"], mask[rows])
            assert data.source_ids == ("L", "R")
            assert data.queries[0].t == pytest.approx(0.5)
            for matrix in (data.pair[0].expression, data.pair[1].expression, expression):
                np.testing.assert_array_equal(matrix.toarray()[0], [4, 0, 7])
        return {"status": "complete"}

    with patch("stmls.workflow._device", return_value=(None, "cpu")), patch(
        "stmls.workflow.importlib.metadata.version", return_value="test"
    ), patch("stmls.workflow.CVSearch.run", check_search):
        cross_validate(
            sections,
            folds=[KnownTriplet("test", "L", "M", "R")],
            fold_genes={"test": ["g4", "g0", "g7"]},
            attribute_masks={"M": mask},
        )


def test_cli_reads_selected_method(tmp_path):
    from stmls.cli import _read_manifest
    import json

    method = tmp_path / "selected_method.json"
    method.write_text(json.dumps(MethodConfig(pi=0.125).to_dict()), encoding="utf8")
    manifest = tmp_path / "predict.json"
    spec = {"schema_version": 1, "method_file": method.name, "output_dir": "out"}
    manifest.write_text(json.dumps(spec), encoding="utf8")
    values, _ = _read_manifest(manifest, {"method_file"})
    assert values["method"].pi == 0.125
    spec["method"] = {}
    manifest.write_text(json.dumps(spec), encoding="utf8")
    with pytest.raises(ValueError, match="either method or method_file"):
        _read_manifest(manifest, {"method_file"})
