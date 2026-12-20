"""Independent source-fitted randomized SVD roles and nonnegative gene-space decoding."""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Iterable, Literal, Mapping

import numpy as np
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import StandardScaler


DEFAULT_RANDOM_STATE = 42
DEFAULT_ALGORITHM = "randomized"
DEFAULT_N_ITER = 5
DEFAULT_N_OVERSAMPLES = 10
DEFAULT_POWER_ITERATION_NORMALIZER = "auto"
DEFAULT_TOL = 0.0
LATENT_SCALING_MODES = ("standard", "center", "none")
LatentScalingMode = Literal["standard", "center", "none"]


@dataclass(slots=True)
class SpectralRepresentation:
    """An SVD representation fitted to the input expression matrix."""

    dimension: int
    codec: dict[str, np.ndarray]
    latent: np.ndarray
    profile: np.ndarray
    audit: dict
    raw_scores: np.ndarray | None = None


@dataclass(frozen=True, slots=True)
class RepresentationSpec:
    """Dimension and scaling for one use of the SVD representation."""

    dimension: int
    scaling_mode: LatentScalingMode = "standard"


@dataclass(slots=True)
class RoleSeparatedRepresentations:
    """Role aliases plus the unique ``(dimension, scaling_mode)`` fit cache."""

    by_role: dict[str, SpectralRepresentation]
    cache: dict[tuple[int, LatentScalingMode], SpectralRepresentation]
    specs: dict[str, RepresentationSpec]


def centered_unit(values: np.ndarray) -> np.ndarray:
    """Return the row-centred, unit-norm profile used for anchor PCC cost."""

    values = np.asarray(values, np.float32)
    centered = values - values.mean(axis=1, keepdims=True)
    norm = np.linalg.norm(centered, axis=1, keepdims=True)
    norm[norm <= 1.0e-8] = 1.0
    return (centered / norm).astype(np.float32)


def _nonzero_count(expression) -> int:
    return (
        int(expression.nnz)
        if sparse.issparse(expression)
        else int(np.count_nonzero(expression))
    )


def normalize_latent_scaling_mode(value: str) -> LatentScalingMode:
    """Check the scaling mode for SVD coordinates."""

    mode = str(value)
    if mode not in LATENT_SCALING_MODES:
        raise ValueError(
            f"latent scaling mode must be one of {list(LATENT_SCALING_MODES)}, "
            f"got {mode!r}"
        )
    return mode  # type: ignore[return-value]


def fit_svd_representation(
    expression,
    dimension: int,
    *,
    random_state: int = DEFAULT_RANDOM_STATE,
    algorithm: str = DEFAULT_ALGORITHM,
    n_iter: int = DEFAULT_N_ITER,
    n_oversamples: int = DEFAULT_N_OVERSAMPLES,
    power_iteration_normalizer: str = DEFAULT_POWER_ITERATION_NORMALIZER,
    tol: float = DEFAULT_TOL,
    scaling_mode: LatentScalingMode = "standard",
) -> SpectralRepresentation:
    """Fit a truncated SVD on the input expression matrix.

    The default scaling uses StandardScaler on the fitted scores.
    """

    if not hasattr(expression, "shape") or len(expression.shape) != 2:
        raise ValueError("expression must be a two-dimensional matrix")
    rows, genes = map(int, expression.shape)
    dimension = int(dimension)
    scaling_mode = normalize_latent_scaling_mode(scaling_mode)
    if rows < 2 or genes < 2:
        raise ValueError("at least two source rows and two genes are required")
    if dimension < 1 or dimension > genes:
        raise ValueError(f"dimension must lie in [1, {genes}], got {dimension}")
    if not sparse.issparse(expression):
        expression = np.asarray(expression, np.float32)
    started = time.perf_counter()
    svd = TruncatedSVD(
        n_components=dimension,
        algorithm=str(algorithm),
        n_iter=int(n_iter),
        n_oversamples=int(n_oversamples),
        power_iteration_normalizer=str(power_iteration_normalizer),
        tol=float(tol),
        random_state=int(random_state),
    )
    raw = svd.fit_transform(expression).astype(np.float32)
    if scaling_mode == "standard":
        scaler = StandardScaler().fit(raw)
        latent = scaler.transform(raw).astype(np.float32)
        scaler_mean = scaler.mean_.astype(np.float64)
        scaler_scale = scaler.scale_.astype(np.float64)
        audit_method = "truncated_svd_standard_scaler"
    elif scaling_mode == "center":
        scaler = StandardScaler(with_mean=True, with_std=False).fit(raw)
        latent = scaler.transform(raw).astype(np.float32)
        scaler_mean = scaler.mean_.astype(np.float64)
        scaler_scale = np.ones(dimension, np.float64)
        audit_method = "truncated_svd_center_only"
    else:
        latent = raw.copy()
        scaler_mean = np.zeros(dimension, np.float64)
        scaler_scale = np.ones(dimension, np.float64)
        audit_method = "truncated_svd_unscaled"
    codec = {
        "components": svd.components_.astype(np.float32),
        "scaler_mean": scaler_mean,
        "scaler_scale": scaler_scale,
        "explained_variance_ratio": svd.explained_variance_ratio_.astype(np.float64),
        "singular_values": svd.singular_values_.astype(np.float64),
    }
    audit = {
        "method": audit_method,
        "latent_scaling_mode": scaling_mode,
        "fit_seconds": float(time.perf_counter() - started),
        "source_rows": rows,
        "genes": genes,
        "source_nnz": _nonzero_count(expression),
        "dimension": dimension,
        "algorithm": str(algorithm),
        "n_iter": int(n_iter),
        "n_oversamples": int(n_oversamples),
        "power_iteration_normalizer": str(power_iteration_normalizer),
        "tol": float(tol),
        "random_state": int(random_state),
        "explained_variance_ratio_sum": float(svd.explained_variance_ratio_.sum()),
    }
    return SpectralRepresentation(
        dimension, codec, latent, centered_unit(latent), audit, raw.copy()
    )


def _rescale_fitted_representation(
    fitted: SpectralRepresentation,
    scaling_mode: LatentScalingMode,
) -> SpectralRepresentation:
    """Reuse the fitted SVD basis and scores with a different affine scaling."""

    scaling_mode = normalize_latent_scaling_mode(scaling_mode)
    raw = fitted.raw_scores
    if raw is None:
        raise RuntimeError("raw SVD scores are unavailable for role rescaling")
    raw = np.asarray(raw, np.float32)
    started = time.perf_counter()
    if scaling_mode == "standard":
        scaler = StandardScaler().fit(raw)
        latent = scaler.transform(raw).astype(np.float32)
        scaler_mean = scaler.mean_.astype(np.float64)
        scaler_scale = scaler.scale_.astype(np.float64)
        audit_method = "truncated_svd_standard_scaler"
    elif scaling_mode == "center":
        scaler = StandardScaler(with_mean=True, with_std=False).fit(raw)
        latent = scaler.transform(raw).astype(np.float32)
        scaler_mean = scaler.mean_.astype(np.float64)
        scaler_scale = np.ones(fitted.dimension, np.float64)
        audit_method = "truncated_svd_center_only"
    else:
        latent = raw.copy()
        scaler_mean = np.zeros(fitted.dimension, np.float64)
        scaler_scale = np.ones(fitted.dimension, np.float64)
        audit_method = "truncated_svd_unscaled"
    codec = {
        "components": np.asarray(fitted.codec["components"]).copy(),
        "scaler_mean": scaler_mean,
        "scaler_scale": scaler_scale,
        "explained_variance_ratio": np.asarray(
            fitted.codec["explained_variance_ratio"]
        ).copy(),
        "singular_values": np.asarray(fitted.codec["singular_values"]).copy(),
    }
    audit = dict(fitted.audit)
    audit.update(
        {
            "method": audit_method,
            "latent_scaling_mode": scaling_mode,
            "affine_transform_seconds": float(time.perf_counter() - started),
            "shared_svd_basis": True,
            "svd_refit_for_role": False,
        }
    )
    return SpectralRepresentation(
        fitted.dimension, codec, latent, centered_unit(latent), audit, raw
    )


def fit_svd_dimensions(
    expression,
    dimensions: Iterable[int] = (50, 64, 256),
    **kwargs,
) -> dict[int, SpectralRepresentation]:
    """Fit each distinct SVD dimension once, in the requested order."""

    requested = tuple(int(value) for value in dimensions)
    if not requested:
        raise ValueError("at least one SVD dimension is required")
    result: dict[int, SpectralRepresentation] = {}
    for dimension in requested:
        if dimension not in result:
            result[dimension] = fit_svd_representation(expression, dimension, **kwargs)
    return result


def fit_svd_roles(
    expression,
    role_specs: Mapping[str, RepresentationSpec],
    **kwargs,
) -> RoleSeparatedRepresentations:
    """Fit representations in the order requested.

    Representations with the same dimension and scaling share one fit.
    """

    if not role_specs:
        raise ValueError("at least one representation role is required")
    normalized: dict[str, RepresentationSpec] = {}
    cache: dict[tuple[int, LatentScalingMode], SpectralRepresentation] = {}
    basis_by_dimension: dict[int, SpectralRepresentation] = {}
    by_role: dict[str, SpectralRepresentation] = {}
    for raw_role, raw_spec in role_specs.items():
        role = str(raw_role)
        if not role:
            raise ValueError("representation role names must be non-empty")
        if not isinstance(raw_spec, RepresentationSpec):
            raise TypeError(f"representation role {role!r} requires RepresentationSpec")
        spec = RepresentationSpec(
            int(raw_spec.dimension),
            normalize_latent_scaling_mode(raw_spec.scaling_mode),
        )
        key = (spec.dimension, spec.scaling_mode)
        if key not in cache:
            if spec.dimension not in basis_by_dimension:
                cache[key] = fit_svd_representation(
                    expression,
                    spec.dimension,
                    scaling_mode=spec.scaling_mode,
                    **kwargs,
                )
                cache[key].audit.update(
                    {
                        "shared_svd_basis": False,
                        "svd_refit_for_role": True,
                    }
                )
                basis_by_dimension[spec.dimension] = cache[key]
            else:
                cache[key] = _rescale_fitted_representation(
                    basis_by_dimension[spec.dimension], spec.scaling_mode
                )
        normalized[role] = spec
        by_role[role] = cache[key]
    return RoleSeparatedRepresentations(by_role, cache, normalized)


def decode(latent: np.ndarray, codec: dict[str, np.ndarray]) -> np.ndarray:
    """Decode latent rows and clip negative expression values to zero."""

    latent = np.asarray(latent, np.float32)
    mean = np.asarray(codec["scaler_mean"], np.float32)
    scale = np.asarray(codec["scaler_scale"], np.float32)
    components = np.asarray(codec["components"], np.float32)
    if latent.ndim != 2 or latent.shape[1] != len(mean):
        raise ValueError("latent width does not match codec")
    return np.maximum((latent * scale + mean) @ components, 0.0).astype(np.float32)


def reencode(expression: np.ndarray, codec: dict[str, np.ndarray]) -> np.ndarray:
    """Project expression onto a fitted, standardized SVD basis."""

    expression = np.asarray(expression, np.float32)
    components = np.asarray(codec["components"], np.float32)
    mean = np.asarray(codec["scaler_mean"], np.float32)
    scale = np.asarray(codec["scaler_scale"], np.float32)
    if expression.ndim != 2 or expression.shape[1] != components.shape[1]:
        raise ValueError("expression width does not match codec gene space")
    raw = expression @ components.T
    return ((raw - mean) / scale).astype(np.float32)


__all__ = [
    "DEFAULT_RANDOM_STATE",
    "LATENT_SCALING_MODES",
    "LatentScalingMode",
    "RepresentationSpec",
    "RoleSeparatedRepresentations",
    "SpectralRepresentation",
    "centered_unit",
    "decode",
    "fit_svd_dimensions",
    "fit_svd_representation",
    "fit_svd_roles",
    "normalize_latent_scaling_mode",
    "reencode",
]
