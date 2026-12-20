"""Validate input sections and resolve virtual section depths."""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd
from scipy import sparse


def _names(values: Any, field: str) -> np.ndarray:
    # Preserve missing entries in mixed lists until they have been checked.
    dtype = object if isinstance(values, (list, tuple)) else None
    values = np.asarray(values, dtype=dtype)
    if values.ndim != 1 or not values.size:
        raise ValueError(f"{field} must be a nonempty one-dimensional array")
    if pd.isna(values).any():
        raise ValueError(f"{field} contains missing values")
    names = values.astype(str)
    if any(not name.strip() for name in names):
        raise ValueError(f"{field} contains blank values")
    return names


def _finite_scalar(value: Any, field: str) -> float:
    if np.ndim(value) != 0 or np.asarray(value).dtype.kind in "bc":
        raise ValueError(f"{field} must be a finite scalar")
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{field} must be a finite scalar") from exc
    if not np.isfinite(number):
        raise ValueError(f"{field} must be a finite scalar")
    return number


@dataclass
class SliceData:
    """Expression, XYZ coordinates and observation labels for one input section."""

    expression: Any
    coords: np.ndarray
    labels: np.ndarray
    gene_names: np.ndarray
    cell_ids: np.ndarray
    source_id: str
    reference_mean_z: float | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.source_id, str) or not self.source_id.strip():
            raise ValueError("source_id must be a nonempty string")
        self.labels = _names(self.labels, "labels")
        self.gene_names = _names(self.gene_names, "gene_names")
        self.cell_ids = _names(self.cell_ids, "cell_ids")
        n = len(self.labels)
        if len(self.cell_ids) != n:
            raise ValueError("Each observation needs one label and one cell ID")
        if len(np.unique(self.cell_ids)) != n or len(np.unique(self.gene_names)) != len(
            self.gene_names
        ):
            raise ValueError("Cell IDs and gene names must be unique within a section")

        self.coords = np.asarray(self.coords)
        if self.coords.shape != (n, 3) or np.iscomplexobj(self.coords):
            raise ValueError("coords must be a real array with shape (n, 3)")
        if self.coords.dtype.kind != "f" or self.coords.dtype.itemsize < 4:
            try:
                self.coords = self.coords.astype(np.float64)
            except (TypeError, ValueError) as exc:
                raise ValueError("coords must contain real numbers") from exc
        if not np.isfinite(self.coords).all():
            raise ValueError("coords must contain finite XYZ coordinates")

        if np.shape(self.expression) != (n, len(self.gene_names)):
            raise ValueError("expression must have shape (observations, genes)")
        if np.iscomplexobj(self.expression):
            raise ValueError("expression must be real-valued")
        try:
            self.expression = sparse.csr_matrix(self.expression, dtype=np.float32)
        except (TypeError, ValueError) as exc:
            raise ValueError("expression must contain real numbers") from exc
        values = self.expression.data
        if not np.isfinite(values).all() or (values < 0).any():
            raise ValueError("expression must be finite and nonnegative")
        if self.reference_mean_z is None:
            self.reference_mean_z = np.mean(self.coords[:, 2], dtype=np.float64)
        self.reference_mean_z = _finite_scalar(self.reference_mean_z, "reference_mean_z")

    def subset(self, rows: np.ndarray) -> "SliceData":
        """Select observations by index or mask and keep the section's mean depth."""
        rows = np.asarray(rows)
        if rows.ndim != 1 or rows.dtype.kind not in "iub":
            raise ValueError("rows must be a 1D integer index or boolean mask")
        if rows.dtype.kind == "b" and len(rows) != len(self.coords):
            raise ValueError("A boolean mask must have one entry per observation")
        return SliceData(
            self.expression[rows],
            self.coords[rows],
            self.labels[rows],
            self.gene_names.copy(),
            self.cell_ids[rows],
            self.source_id,
            self.reference_mean_z,
        )

    def fingerprint(self) -> str:
        h = hashlib.sha256(self.source_id.encode())
        for x in (
            self.expression.data,
            self.expression.indices,
            self.expression.indptr,
            self.coords,
            self.labels,
            self.gene_names,
            self.cell_ids,
        ):
            x = np.ascontiguousarray(x)
            h.update(str((x.shape, x.dtype)).encode())
            h.update(x.tobytes())
        return h.hexdigest()

    @classmethod
    def from_folder(
        cls,
        path: str | Path,
        *,
        source_id: str | None = None,
        reference_mean_z: float | None = None,
    ) -> "SliceData":
        """Read a prepared source: expression.npz and metadata.npz."""
        p = Path(path)
        with np.load(p / "metadata.npz", allow_pickle=False) as z:
            m = {k: z[k] for k in z.files}
        if source_id is None:
            source_id = m["source_id"].tolist() if "source_id" in m else p.name
        return cls(
            sparse.load_npz(p / "expression.npz"),
            m["coords"],
            m["labels"],
            m.get("gene_names", m.get("genes")),
            m.get("cell_ids", m.get("cell_id")),
            source_id,
            reference_mean_z,
        )

    @classmethod
    def from_anndata(
        cls,
        adata: Any,
        *,
        source_id: str,
        coordinate_key: str,
        label_key: str,
        reference_mean_z: float | None = None,
    ) -> "SliceData":
        """Read labels from AnnData using category values instead of codes."""
        return cls(
            adata.X,
            adata.obsm[coordinate_key],
            adata.obs[label_key].to_numpy(),
            adata.var_names,
            adata.obs_names,
            source_id,
            reference_mean_z,
        )


@dataclass(frozen=True)
class Query:
    """Specify a point count and a depth or interpolation fraction."""

    n_points: int
    t: float | None = None
    target_z: float | None = None
    query_id: str = "query"

    def resolve(self, left: SliceData, right: SliceData) -> tuple[float, float]:
        if (
            not isinstance(self.n_points, int)
            or isinstance(self.n_points, bool)
            or self.n_points < 1
        ):
            raise ValueError("n_points must be a positive integer")
        z_l, z_r = float(left.reference_mean_z), float(right.reference_mean_z)
        z_t = (
            None if self.target_z is None else _finite_scalar(self.target_z, "target_z")
        )
        if self.t is None:
            if z_t is None or abs(z_r - z_l) <= 1e-12:
                raise ValueError("Give t, or target_z with distinct section depths")
            t = (z_t - z_l) / (z_r - z_l)
        else:
            t = _finite_scalar(self.t, "t")
        if not np.isfinite(t) or not 0 <= t <= 1:
            raise ValueError("The interpolation fraction t must lie in [0, 1]")
        depth = (1 - t) * z_l + t * z_r
        if z_t is None:
            z_t = depth
        elif self.t is not None and not np.isclose(z_t, depth, rtol=1e-7, atol=1e-8):
            raise ValueError("t and target_z must specify the same depth")
        return t, z_t


def as_slice(value: SliceData | Mapping[str, Any] | str | Path) -> SliceData:
    if isinstance(value, SliceData):
        return value
    if isinstance(value, (str, Path)):
        return SliceData.from_folder(value)
    if "path" in value:
        return SliceData.from_folder(
            value["path"],
            source_id=value.get("source_id"),
            reference_mean_z=value.get("reference_mean_z"),
        )
    return SliceData(**dict(value))
