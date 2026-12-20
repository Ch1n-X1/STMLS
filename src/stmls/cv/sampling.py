"""Deterministic row sampling and fold descriptions for cross-validation."""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
import hashlib
from typing import Any, Iterator, Mapping, Sequence

import numpy as np

SOURCE_CAP = 2048
VALIDATION_CAP = 1024
HASH_SEED = 314159
LEFT_SEED = HASH_SEED + 17
RIGHT_SEED = HASH_SEED + 18
VALIDATION_SEED = HASH_SEED + 104729


_full_counts: ContextVar[tuple[int, int] | None] = ContextVar("full_counts", default=None)


def current_full_counts() -> tuple[int, int] | None:
    """Original training section sizes used to allocate a subsampled query."""
    return _full_counts.get()


@contextmanager
def use_full_counts(counts: Sequence[int] | None) -> Iterator[None]:
    """Keep input sizes local to a single prediction, including nested callbacks."""
    pair = None
    if counts is not None:
        if len(counts) != 2 or any(
            isinstance(n, bool) or not isinstance(n, (int, np.integer)) or n <= 0
            for n in counts
        ):
            raise ValueError("full_counts must contain two positive integers")
        pair = (int(counts[0]), int(counts[1]))
    token = _full_counts.set(pair)
    try:
        yield
    finally:
        _full_counts.reset(token)


def hash_rows(
    ids: Sequence[Any], source_id: str, seed: int, cap: int | None
) -> np.ndarray:
    """Select rows by hashing IDs and preserve their original order.

    The seed, section ID and cell ID determine each row's sampling priority.
    """
    if cap is None or len(ids) <= int(cap):
        return np.arange(len(ids), dtype=np.int64)
    if int(cap) <= 0:
        raise ValueError("Sampling cap must be positive or None")
    prefix = f"{seed}\0{source_id}\0".encode("utf-8")
    scores = np.fromiter(
        (
            int.from_bytes(
                hashlib.blake2b(
                    prefix + str(i).encode("utf-8"), digest_size=8
                ).digest(),
                "little",
            )
            for i in ids
        ),
        dtype=np.uint64,
        count=len(ids),
    )
    return np.sort(np.lexsort((np.arange(len(ids)), scores))[: int(cap)])


def sample_layer(
    expression: Any,
    metadata: Mapping[str, Any],
    *,
    source_id: str,
    seed: int,
    cap: int | None,
) -> tuple[Any, dict[str, Any]]:
    """Sample an in-memory layer without changing its genes or expression scale."""
    cell_ids = np.asarray(metadata.get("cell_ids", metadata.get("cell_id"))).astype("U")
    if cell_ids.ndim != 1 or len(cell_ids) != expression.shape[0]:
        raise ValueError("Each input row requires a stable cell ID")
    rows = hash_rows(cell_ids, source_id, seed, cap)
    n_rows = expression.shape[0]
    gene_fields = {"genes", "gene_names"}
    selected = {}
    for name, value in metadata.items():
        if isinstance(value, np.ndarray):
            selected[name] = (
                value[rows].copy()
                if value.ndim and value.shape[0] == n_rows and name not in gene_fields
                else value.copy()
            )
        else:
            selected[name] = value
    selected.update(
        cell_id=cell_ids[rows],
        cell_ids=cell_ids[rows],
        source_id=source_id,
        original_row_indices=rows,
        full_layer_N=n_rows,
        full_layer_mean_Z=float(
            np.asarray(metadata["coords"])[:, 2].mean(dtype=np.float64)
        ),
    )
    return expression[rows].copy(), selected


def sample_fold(
    pair: Sequence[tuple[Any, Mapping[str, Any]]],
    validation: tuple[Any, Mapping[str, Any]],
    *,
    full: bool = False,
) -> tuple[tuple[Any, Any], tuple[Any, dict[str, Any]]]:
    """Apply fixed side-specific seeds and caps to an in-memory fold.

    Use the sampled validation size for the query count and the original section
    depths for t and target_z. For multiple queries, count the sampled validation
    rows assigned to each query in the metadata.
    """
    if len(pair) != 2:
        raise ValueError("Each fold requires two training sections")
    selected = []
    for (expression, metadata), seed in zip(pair, (LEFT_SEED, RIGHT_SEED)):
        if "source_id" not in metadata:
            raise ValueError("Each training section requires a source_id")
        selected.append(
            sample_layer(
                expression,
                metadata,
                source_id=str(metadata["source_id"]),
                seed=seed,
                cap=None if full else SOURCE_CAP,
            )
        )
    expression, metadata = validation
    if "source_id" not in metadata:
        raise ValueError("The validation section requires a source_id")
    target = sample_layer(
        expression,
        metadata,
        source_id=str(metadata["source_id"]),
        seed=VALIDATION_SEED,
        cap=None if full else VALIDATION_CAP,
    )
    return tuple(selected), target


@dataclass(frozen=True)
class KnownTriplet:
    """A validation section and the two sections used to reconstruct it."""

    fold_id: str
    left: str
    validation: str
    right: str


def nearest_triplets(ordered_known: Sequence[str]) -> tuple[KnownTriplet, ...]:
    """Form one validation fold per interior section in depth order."""
    ids = tuple(str(x) for x in ordered_known)
    if len(set(ids)) != len(ids):
        raise ValueError("Known-layer identifiers must be unique")
    if len(ids) < 3:
        raise ValueError("Cross-validation requires at least three known layers")
    return tuple(
        KnownTriplet(
            f"{ids[i - 1]}__{ids[i]}__{ids[i + 1]}", ids[i - 1], ids[i], ids[i + 1]
        )
        for i in range(1, len(ids) - 1)
    )
