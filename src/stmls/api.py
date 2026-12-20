"""Fitting, prediction and cross-validation for virtual sections."""
from __future__ import annotations
from dataclasses import dataclass, field
import copy
import json
from pathlib import Path
from typing import Any, Mapping
import numpy as np
from scipy import sparse
from .config import MethodConfig
from .progress import Status
from .inputs import SliceData, Query, as_slice
from .runtime import RuntimeConfig, PredictionBundle, ComputeClock

_TORCH_READY = False


def _device(runtime: RuntimeConfig):
    global _TORCH_READY
    import torch

    torch.set_num_threads(runtime.threads_per_worker)
    if not _TORCH_READY:
        try:
            torch.set_num_interop_threads(1)
        except RuntimeError:
            pass
        _TORCH_READY = True
    device = runtime.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is unavailable")
        torch.cuda.set_device(runtime.gpu_index)
        torch.cuda.init()
        torch.empty(1, device="cuda")
        torch.cuda.synchronize()
    return torch, device


@dataclass
class Prediction(PredictionBundle):
    """Native output arrays, timing, audit and optional validation operands."""

    operands: dict[str, Any] = field(default_factory=dict)

    def save(self, path: str | Path, *, compress: bool = True) -> None:
        from .io import save_prediction

        save_prediction(path, self, compress=compress)


class FitCache:
    """Reuse pair representations and anchors across validation candidates.

    The key includes source expression, IDs, gene order, positions and method
    operands. For prediction, reuse the fitted pair across queries in the
    same gap.
    """

    def __init__(self):
        self.representations: dict[tuple, Any] = {}
        self.hierarchies: dict[tuple, Any] = {}

    def clear(self) -> None:
        self.representations.clear()
        self.hierarchies.clear()


class FittedPair:
    """Fit the input pair once and infer labels for each requested section."""

    def __init__(
        self,
        left: SliceData,
        right: SliceData,
        config: MethodConfig | None = None,
        runtime: RuntimeConfig | None = None,
        *,
        geometry_only: bool = False,
        cache: FitCache | None = None,
        accelerate: bool = False,
    ):
        if not isinstance(accelerate, bool):
            raise TypeError("accelerate must be a boolean")
        from threadpoolctl import threadpool_limits

        self.left, self.right = as_slice(left), as_slice(right)
        self.config = config or MethodConfig()
        self.runtime = runtime or RuntimeConfig()
        self.geometry_only = geometry_only
        if self.left.source_id == self.right.source_id:
            raise ValueError("The two sources need distinct stable source IDs")
        if not np.array_equal(self.left.gene_names, self.right.gene_names):
            raise ValueError("Source gene names and order must match exactly")
        # Load Torch before capturing native thread limits for this pair.
        import torch

        self._torch_threads = torch.get_num_threads()
        self._thread_limit = threadpool_limits(limits=self.runtime.threads_per_worker)
        try:
            self.torch, self.device = _device(self.runtime)
            self._fit(cache, accelerate)
        except BaseException:
            self._thread_limit.restore_original_limits()
            torch.set_num_threads(self._torch_threads)
            raise

    def _fit(self, cache: FitCache | None, accelerate: bool) -> None:
        from .acceleration import PairAcceleration
        from .core.data import normalize_source
        from .core.config import anchor_runtime_config
        from .core.geometry import build_hierarchical_anchors
        from .core.spectral import fit_svd_roles, RoleSeparatedRepresentations
        from .native import representation_specs, validate_cost_scale_audit

        self.method = self.config.native_method(self.runtime)
        expression = sparse.vstack(
            [self.left.expression, self.right.expression], format="csr"
        )
        coordinates = np.vstack([self.left.coords, self.right.coords])
        self.coordinate_min = coordinates.min(axis=0)
        self.coordinate_scale = coordinates.max(axis=0) - self.coordinate_min
        self.coordinate_scale[self.coordinate_scale <= 1e-12] = 1.0
        labels = np.concatenate([self.left.labels, self.right.labels])
        names = np.unique(labels)
        self.source = normalize_source(
            dict(
                coords=(coordinates - self.coordinate_min) / self.coordinate_scale,
                expression=expression,
                gene_names=self.left.gene_names,
                label_names=names,
                label_id=np.searchsorted(names, labels),
                cell_id=np.concatenate([self.left.cell_ids, self.right.cell_ids]),
                slice_id=np.concatenate(
                    [
                        np.full(len(self.left.coords), self.left.source_id),
                        np.full(len(self.right.coords), self.right.source_id),
                    ]
                ),
            )
        )
        specs = representation_specs(self.method, geometry_only=self.geometry_only)
        for role, spec in specs.items():
            if spec.dimension > min(expression.shape):
                raise ValueError(
                    f"The {role} dimension ({spec.dimension}) exceeds the input matrix dimensions {expression.shape}"
                )
        rep = self.method["representation"]
        kwargs = dict(
            random_state=42,
            algorithm=rep["algorithm"],
            n_iter=rep["n_iter"],
            n_oversamples=rep["n_oversamples"],
            power_iteration_normalizer=rep["power_iteration_normalizer"],
            tol=rep["tol"],
        )
        cache_key = (
            (self.left.fingerprint(), self.right.fingerprint())
            if cache is not None
            else None
        )
        np.random.seed(42)
        self.torch.manual_seed(42)
        if self.device == "cuda":
            self.torch.cuda.manual_seed_all(42)
        sync = self.torch.cuda.synchronize if self.device == "cuda" else None
        clock = ComputeClock(sync)
        clock.start()
        rep_hits = 0
        if cache is None:
            self.representations = fit_svd_roles(expression, specs, **kwargs)
        else:
            by_role, by_spec = {}, {}
            for role, spec in specs.items():
                key = (cache_key, spec.dimension, spec.scaling_mode)
                if key in cache.representations:
                    fitted = cache.representations[key]
                    rep_hits += 1
                else:
                    fitted = fit_svd_roles(expression, {role: spec}, **kwargs).by_role[
                        role
                    ]
                    cache.representations[key] = fitted
                by_role[role] = fitted
                by_spec[(spec.dimension, spec.scaling_mode)] = fitted
            self.representations = RoleSeparatedRepresentations(by_role, by_spec, specs)
        anchor_cfg = anchor_runtime_config(self.method)
        hierarchy_key = (
            cache_key,
            self.config.d_g,
            json.dumps(anchor_cfg, sort_keys=True),
        )
        hierarchy_hit = cache is not None and hierarchy_key in cache.hierarchies
        if hierarchy_hit:
            self.hierarchy = cache.hierarchies[hierarchy_key]
        else:
            self.hierarchy = build_hierarchical_anchors(
                self.source,
                self.left.source_id,
                self.right.source_id,
                self.representations.by_role["geometry"].profile,
                anchor_cfg,
            )
            if cache is not None:
                cache.hierarchies[hierarchy_key] = self.hierarchy
        validate_cost_scale_audit(self.method, self.hierarchy["audit"])
        clock.stop()
        self.fit_timing = {
            **clock.result(),
            "source_fit_shared_across_queries": True,
            "selection_cache_enabled": cache is not None,
            "representation_cache_hits": rep_hits,
            "hierarchy_cache_hit": hierarchy_hit,
        }
        self._rng = (
            copy.deepcopy(np.random.get_state()),
            self.torch.get_rng_state().clone(),
            [x.clone() for x in self.torch.cuda.get_rng_state_all()]
            if self.device == "cuda"
            else [],
        )
        self._acceleration = PairAcceleration() if accelerate else None
        self.closed = False

    def predict(
        self,
        query: Query | Mapping[str, Any],
        *,
        capture_operands: bool = False,
        status: Status | None = None,
    ) -> Prediction:
        from .native import generate_target

        if self.closed:
            raise RuntimeError("FittedPair is closed")
        if not isinstance(query, Query):
            query = Query(**dict(query))
        t, target_z = query.resolve(self.left, self.right)
        if status is not None:
            status({
                "stage": "predict_start",
                "query_id": query.query_id,
                "n_points": query.n_points,
            })
        np.random.set_state(copy.deepcopy(self._rng[0]))
        self.torch.set_rng_state(self._rng[1].clone())
        if self.device == "cuda":
            self.torch.cuda.set_rng_state_all([x.clone() for x in self._rng[2]])
        sync = self.torch.cuda.synchronize if self.device == "cuda" else None
        clock = ComputeClock(sync)
        clock.start()
        try:
            result = generate_target(
                source=self.source,
                hierarchy=self.hierarchy,
                representations=self.representations,
                method=self.method,
                t=t,
                count=query.n_points,
                left=self.left.source_id,
                right=self.right.source_id,
                device=self.device,
                geometry_only=self.geometry_only,
                capture_operands=capture_operands,
                acceleration=self._acceleration,
            )
            arrays = dict(result.arrays)
            arrays["coords_pred"] = (
                arrays["coords_pred"] * self.coordinate_scale + self.coordinate_min
            ).astype(np.float32)
            clock.stop()
        except BaseException as error:
            try:
                clock.stop()
                error.native_timing = {
                    **clock.result(),
                    "shared_source_fit_excluded": True,
                }
            except BaseException:
                # A timing failure must not replace the original native error.
                pass
            raise
        audit = dict(result.audit)
        audit.update(
            query={
                "n_points": query.n_points,
                "t": t,
                "target_z": target_z,
                "query_id": query.query_id,
            },
            method=self.config.to_dict(),
            sections=[self.left.source_id, self.right.source_id],
            coordinate_transform={
                "min": self.coordinate_min.tolist(),
                "scale": self.coordinate_scale.tolist(),
            },
        )
        prediction = Prediction(
            arrays=arrays,
            timing={**clock.result(), "shared_source_fit_excluded": True},
            audit=audit,
            operands=result.operands,
        )
        if status is not None:
            status({
                "stage": "predict_complete",
                "query_id": query.query_id,
                "algorithm_seconds": prediction.timing["algorithm_seconds"],
            })
        return prediction

    def close(self) -> None:
        if not self.closed:
            if self._acceleration is not None:
                self._acceleration.close()
            self.source = None
            self.representations = None
            self.hierarchy = None
            self._thread_limit.restore_original_limits()
            self.torch.set_num_threads(self._torch_threads)
            self.closed = True
            import gc

            gc.collect()
            if self.device == "cuda":
                self.torch.cuda.empty_cache()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


def fit_pair(
    left, right, config=None, runtime=None, *, status: Status | None = None, **kwargs
) -> FittedPair:
    """Fit a reusable pair. Pass status=show_progress to report fit time."""
    if status is not None:
        status({"stage": "fit_start"})
    fitted = FittedPair(left, right, config, runtime, **kwargs)
    if status is not None:
        try:
            status({
                "stage": "fit_complete",
                "left": fitted.left.source_id,
                "right": fitted.right.source_id,
                "algorithm_seconds": fitted.fit_timing["algorithm_seconds"],
            })
        except BaseException:
            fitted.close()
            raise
    return fitted


def predict(
    left, right, query, config=None, runtime=None, *,
    accelerate=False, status: Status | None = None,
) -> Prediction:
    """Fit and reconstruct one section, optionally reporting both stages."""
    with fit_pair(
        left, right, config, runtime, accelerate=accelerate, status=status
    ) as fitted:
        return fitted.predict(query, status=status)


class _RuntimeEngine:
    def __init__(self, payload, context):
        self.pair = fit_pair(
            as_slice(payload["left"]),
            as_slice(payload["right"]),
            (
                payload["method"]
                if isinstance(payload.get("method"), MethodConfig)
                else MethodConfig(**payload.get("method", {}))
            ),
            context.runtime,
        )
        self.fit_timing = self.pair.fit_timing

    def predict(self, payload):
        return self.pair.predict(payload)

    def close(self):
        self.pair.close()


def _runtime_engine_factory(payload, context):
    return _RuntimeEngine(payload, context)


def tune_sources(
    evaluator,
    fold_ids,
    *,
    group_id="sources",
    output_dir=None,
    bindings=None,
    resume=True,
    status=None,
):
    """Run cross-validation with a custom fold loader and evaluator."""
    from .cv.search import CVSearch

    return CVSearch(
        evaluator, output_dir=output_dir, bindings=bindings, status=status
    ).run(fold_ids, group_id=group_id, resume=resume)
