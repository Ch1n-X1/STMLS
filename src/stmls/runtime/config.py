"""Execution resources, separate from the method and cross-validation settings."""
from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Literal, Mapping, Protocol, Sequence


@dataclass(frozen=True)
class RuntimeConfig:
    """Plan worker counts from CPU, RAM and GPU memory budgets."""

    device: Literal["auto", "cpu", "cuda"] = "auto"
    workers: int | Literal["auto"] = "auto"
    threads_per_worker: int = 4
    cpu_policy: Literal["partition", "unrestricted"] = "partition"
    cpu_ids: tuple[int, ...] | None = None
    ram_reserve_gib: float = 2.0
    worker_ram_gib: float = 4.0
    gpu_reserve_gib: float = 1.0
    worker_gpu_gib: float = 1.0
    min_available_ram_gib: float = 1.0
    gpu_index: int = 0
    external_gpu_policy: Literal["forbid", "allow"] = "forbid"
    candidate_rows: int = 8192
    diagnostic_rows: int = 1024
    inference_batch: int = 2048
    mls_batch: int = 2048
    solver_time_limit_seconds: float = 180.0
    compress_outputs: bool = True
    resume: bool = True
    overwrite: bool = False
    pause_file: str | None = None
    progress_interval_seconds: float = 1.0

    def __post_init__(self) -> None:
        if self.device not in ("auto", "cpu", "cuda"):
            raise ValueError("device must be auto, cpu or cuda")
        if self.workers != "auto" and (
            not isinstance(self.workers, int)
            or isinstance(self.workers, bool)
            or self.workers < 1
        ):
            raise ValueError("workers must be a positive integer or auto")
        for name in (
            "threads_per_worker",
            "candidate_rows",
            "diagnostic_rows",
            "inference_batch",
            "mls_batch",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        for name in (
            "worker_ram_gib",
            "worker_gpu_gib",
            "solver_time_limit_seconds",
            "progress_interval_seconds",
        ):
            value = float(getattr(self, name))
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        for name in ("ram_reserve_gib", "gpu_reserve_gib", "min_available_ram_gib"):
            value = float(getattr(self, name))
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
        if self.cpu_policy not in ("partition", "unrestricted"):
            raise ValueError("unknown CPU policy")
        if self.external_gpu_policy not in ("forbid", "allow"):
            raise ValueError("unknown external GPU policy")
        if self.cpu_ids is not None:
            if (
                not self.cpu_ids
                or len(set(self.cpu_ids)) != len(self.cpu_ids)
                or any(
                    isinstance(value, bool) or not isinstance(value, int) or value < 0
                    for value in self.cpu_ids
                )
            ):
                raise ValueError(
                    "cpu_ids must contain distinct nonnegative integer CPU IDs"
                )
        if self.overwrite:
            raise ValueError(
                "In-place overwrite is not supported; use a new output directory"
            )
        if (
            isinstance(self.gpu_index, bool)
            or not isinstance(self.gpu_index, int)
            or self.gpu_index < 0
        ):
            raise ValueError("gpu_index must be a nonnegative integer")


@dataclass(frozen=True)
class WorkerContext:
    worker_id: str
    device: str
    threads: int
    cpu_ids: tuple[int, ...]
    runtime: RuntimeConfig


@dataclass(frozen=True)
class QueryJob:
    query_id: str
    payload: Any


@dataclass(frozen=True)
class PairJob:
    pair_id: str
    payload: Any
    queries: Sequence[QueryJob]
    # Required when payload contains file references; identifies the actual
    # source bytes, preprocessing, stable IDs, and selected method parameters.
    source_fingerprint: str | None = None
    source_files: tuple[str, ...] = ()


@dataclass
class PredictionBundle:
    arrays: Mapping[str, Any]
    timing: Mapping[str, Any] = field(default_factory=dict)
    audit: Mapping[str, Any] = field(default_factory=dict)


class PairEngine(Protocol):
    fit_timing: Mapping[str, Any]

    def predict(self, query: Any) -> PredictionBundle:
        ...

    def close(self) -> None:
        ...
