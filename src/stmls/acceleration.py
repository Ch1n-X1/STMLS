"""Optional CPU workers and pair-local state for serial reconstruction."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
from pathlib import Path
import sys


def _limit_worker_threads() -> None:
    # Each worker solves a single flank. Leave the parent's thread limits alone.
    from threadpoolctl import threadpool_limits

    threadpool_limits(limits=1)


def _can_spawn() -> bool:
    # Spawning requires an importable main script. In notebooks, stdin and
    # existing process pools keep the vectorized and cached serial path.
    main = sys.modules.get("__main__")
    path = getattr(main, "__file__", None)
    return bool(
        mp.parent_process() is None
        and not mp.current_process().daemon
        and not getattr(sys, "frozen", False)
        and "ipykernel" not in sys.modules
        and path
        and Path(path).is_file()
    )


class PairAcceleration:
    """One cache and at most two CPU workers, owned by one fitted pair."""

    def __init__(self):
        self.fields: dict = {}
        self._executor: ProcessPoolExecutor | None = None
        self._closed = False

    @property
    def executor(self) -> ProcessPoolExecutor | None:
        if self._closed:
            raise RuntimeError("pair acceleration has been closed")
        if self._executor is None and _can_spawn():
            self._executor = ProcessPoolExecutor(
                max_workers=2,
                mp_context=mp.get_context("spawn"),
                initializer=_limit_worker_threads,
            )
        return self._executor

    def close(self) -> None:
        self._closed = True
        self.fields.clear()
        if self._executor is not None:
            self._executor.shutdown(wait=True, cancel_futures=True)
            self._executor = None
