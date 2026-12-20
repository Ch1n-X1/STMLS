"""Native computation clocks with explicit exclusions."""
from __future__ import annotations
from contextlib import contextmanager
from time import perf_counter
from typing import Callable, Iterator


class ComputeClock:
    """Measure native execution without disk output or other excluded work.

    Pass a synchronizer for asynchronous devices. The clock never imports or
    initializes a GPU by itself.
    """

    def __init__(self, synchronize: Callable[[], None] | None = None):
        self._sync = synchronize or (lambda: None)
        self._started: float | None = None
        self._ended: float | None = None
        self._excluded = 0.0
        self._depth = 0
        self.exclusions: dict[str, float] = {}

    def start(self) -> None:
        if self._started is not None:
            raise RuntimeError("Clock has already started")
        self._sync()
        self._started = perf_counter()

    def stop(self) -> None:
        if self._started is None:
            raise RuntimeError("Clock has not started")
        if self._ended is None:
            self._sync()
            self._ended = perf_counter()

    @contextmanager
    def exclude(self, reason: str = "IO") -> Iterator[None]:
        if self._started is None or self._ended is not None:
            yield
            return
        outer = self._depth == 0
        if outer:
            self._sync()
            started = perf_counter()
        self._depth += 1
        try:
            yield
        finally:
            self._depth -= 1
            if outer:
                self._sync()
                elapsed = perf_counter() - started
                self._excluded += elapsed
                self.exclusions[reason] = self.exclusions.get(reason, 0.0) + elapsed

    def result(self) -> dict:
        if self._started is None or self._ended is None:
            raise RuntimeError("Clock must be started and stopped")
        wall = self._ended - self._started
        return {
            "algorithm_seconds": max(0.0, wall - self._excluded),
            "native_wall_seconds": wall,
            "excluded_seconds": self._excluded,
            "exclusions": dict(self.exclusions),
        }
