"""Conservative startup planning and isolated worker resource configuration."""
from __future__ import annotations
from dataclasses import asdict, dataclass
import os
from pathlib import Path
import subprocess
import tempfile
import hashlib
from typing import Sequence

from .config import RuntimeConfig
from .locks import OwnershipLock


@dataclass(frozen=True)
class ResourcePlan:
    device: str
    workers: int
    threads_per_worker: int
    cpu_masks: tuple[tuple[int, ...], ...]
    available_ram_gib: float
    available_gpu_gib: float | None
    cpu_worker_limit: int
    ram_worker_limit: int
    gpu_worker_limit: int | None
    gpu_index: int

    def to_dict(self) -> dict:
        return asdict(self)


def gpu_memory(gpu_index: int = 0) -> float | None:
    selector = gpu_selector(gpu_index)
    if selector is None:
        return None
    try:
        output = subprocess.check_output(
            [
                "nvidia-smi",
                "-i",
                selector,
                "--query-gpu=memory.free",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=15,
        )
        return float(output.strip().splitlines()[0]) / 1024.0
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


def gpu_compute_pids(gpu_index: int = 0) -> set[int]:
    selector = gpu_selector(gpu_index)
    if selector is None:
        raise RuntimeError("Requested GPU is hidden by CUDA_VISIBLE_DEVICES")
    output = subprocess.check_output(
        [
            "nvidia-smi",
            "-i",
            selector,
            "--query-compute-apps=pid",
            "--format=csv,noheader,nounits",
        ],
        text=True,
        stderr=subprocess.DEVNULL,
        timeout=15,
    )
    return {int(line.strip()) for line in output.splitlines() if line.strip().isdigit()}


def require_gpu_cohort(allowed_pids: Sequence[int], gpu_index: int = 0) -> None:
    unexpected = gpu_compute_pids(gpu_index) - set(allowed_pids)
    if unexpected:
        raise RuntimeError(
            f"Unrelated GPU compute processes are active: {sorted(unexpected)}"
        )


def gpu_lease_path(index: int) -> Path:
    # The lease spans output directories, preventing two independent schedulers
    # from treating each other's workers as their own GPU cohort.
    selector = gpu_selector(index)
    if selector is None:
        raise RuntimeError("Requested GPU is not visible")
    key = hashlib.sha256(selector.encode()).hexdigest()[:16]
    return Path(tempfile.gettempdir()) / "stmls-runtime" / f"gpu-{key}.lock"


def gpu_selector(index: int) -> str | None:
    """Map a visible CUDA ordinal to an NVML index or UUID without widening access."""
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible is None:
        return str(index)
    choices = [item.strip() for item in visible.split(",") if item.strip()]
    if index >= len(choices) or choices[index] == "-1":
        return None
    return choices[index]


def plan_resources(config: RuntimeConfig, pair_count: int) -> ResourcePlan:
    import psutil

    if pair_count < 1:
        raise ValueError("At least one source pair is required")
    current = psutil.Process()
    try:
        allowed = tuple(current.cpu_affinity())
    except (AttributeError, NotImplementedError):
        allowed = tuple(range(os.cpu_count() or 1))
    if config.cpu_ids is not None:
        if not set(config.cpu_ids).issubset(allowed):
            raise ValueError("Requested CPU IDs are not available to this process")
        allowed = config.cpu_ids
    cpu_limit = max(1, len(allowed) // config.threads_per_worker)
    available = psutil.virtual_memory().available / 2**30
    ram_limit = max(
        0, int((available - config.ram_reserve_gib) // config.worker_ram_gib)
    )
    free_gpu = gpu_memory(config.gpu_index) if config.device != "cpu" else None
    device = (
        "cuda"
        if config.device == "cuda" or (config.device == "auto" and free_gpu is not None)
        else "cpu"
    )
    if device == "cuda" and free_gpu is None:
        raise RuntimeError(
            "CUDA requested, but nvidia-smi could not report usable GPU memory"
        )
    gpu_limit = (
        None
        if device == "cpu"
        else max(0, int((free_gpu - config.gpu_reserve_gib) // config.worker_gpu_gib))
    )
    limit = min(
        pair_count,
        cpu_limit,
        ram_limit,
        gpu_limit if gpu_limit is not None else pair_count,
    )
    if limit < 1:
        message = (
            f"Insufficient memory for one {device} worker. "
            f"Available RAM: {available:.2f} GiB. "
            f"Required RAM including reserve: {config.worker_ram_gib + config.ram_reserve_gib:.2f} GiB."
        )
        if device == "cuda":
            message += (
                f" Free GPU memory: {free_gpu:.2f} GiB. "
                f"Required: {config.worker_gpu_gib + config.gpu_reserve_gib:.2f} GiB."
            )
        raise MemoryError(message)
    workers = limit if config.workers == "auto" else config.workers
    if workers > limit:
        raise MemoryError(
            f"Requested {workers} workers exceed resource budget {limit}; adjust explicit budgets only after profiling"
        )
    if config.cpu_policy == "partition":
        masks = tuple(
            tuple(
                allowed[
                    index
                    * len(allowed)
                    // workers : (index + 1)
                    * len(allowed)
                    // workers
                ]
            )
            for index in range(workers)
        )
    else:
        masks = tuple(tuple(allowed) for _ in range(workers))
    return ResourcePlan(
        device,
        workers,
        config.threads_per_worker,
        masks,
        available,
        free_gpu,
        cpu_limit,
        ram_limit,
        gpu_limit,
        config.gpu_index,
    )


def configure_worker(threads: int, cpu_ids: Sequence[int]) -> None:
    for variable in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "NUMBA_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
    ):
        os.environ[variable] = str(threads)
    import psutil

    if cpu_ids:
        try:
            psutil.Process().cpu_affinity(list(cpu_ids))
        except (AttributeError, NotImplementedError):
            pass
