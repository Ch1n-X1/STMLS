"""Cross-validation for registered sections with a common gene panel.

Prepare aligned sections and gene panels before calling cross_validate.
Use ReplayEvaluator for folds with multiple queries.
"""
from __future__ import annotations

from dataclasses import asdict
from contextlib import ExitStack
import os
from pathlib import Path
from typing import Mapping, Sequence
import hashlib
import importlib.metadata
import numpy as np

from .api import FitCache, _device, fit_pair
from .config import MethodConfig
from .inputs import Query, SliceData, as_slice
from .runtime import RuntimeConfig
from .runtime.locks import OwnershipLock
from .runtime.resources import gpu_lease_path, require_gpu_cohort
from .cv.evaluation import LoadedFold, ReplayEvaluator
from .cv.sampling import KnownTriplet, nearest_triplets, sample_fold
from .cv.search import CVSearch


def _tuple(layer: SliceData):
    return layer.expression, {
        "coords": layer.coords,
        "labels": layer.labels,
        "genes": layer.gene_names,
        "cell_id": layer.cell_ids,
        "source_id": layer.source_id,
    }


def _layer(value, original: SliceData):
    expression, metadata = value
    return SliceData(
        expression,
        metadata["coords"],
        metadata["labels"],
        metadata["genes"],
        metadata["cell_id"],
        original.source_id,
        original.reference_mean_z,
    )


def _select_genes(layer, panel):
    expression, metadata = layer
    columns = {gene: index for index, gene in enumerate(metadata["genes"])}
    try:
        indices = [columns[gene] for gene in panel]
    except KeyError as exc:
        raise ValueError(f"Missing gene {exc} in {metadata['source_id']}") from exc
    return expression[:, indices], {**metadata, "genes": np.asarray(panel)}


def cross_validate(
    sections: Sequence[SliceData | Mapping | str | Path],
    *,
    folds: Sequence[KnownTriplet | Mapping] | None = None,
    attribute_masks: Mapping[str, Sequence[bool]] | None = None,
    fold_genes: Mapping[str, Sequence[str]] | None = None,
    config: MethodConfig | None = None,
    runtime: RuntimeConfig | None = None,
    matching_dims: int = 3,
    graph_dims: int | None = None,
    group_id: str = "sources",
    output_dir: str | Path | None = None,
    resume: bool = True,
    status=None,
):
    """Choose one configuration per group of input sections.

    Sections are sorted by mean depth by default. Each consecutive triple
    reconstructs its middle section. Pass folds to choose specific triples.
    attribute_masks maps validation section IDs to Boolean vectors for
    scoring expression and labels after matching. fold_genes optionally maps
    fold IDs to ordered gene panels chosen from the two training sections.
    """
    prepared = [as_slice(source) for source in sections]
    if len(prepared) < 3:
        raise ValueError("Cross-validation requires at least three input sections")
    known = {source.source_id: source for source in prepared}
    if len(known) != len(prepared):
        raise ValueError("Input section IDs must be distinct")
    if fold_genes is None and any(
        not np.array_equal(prepared[0].gene_names, x.gene_names) for x in prepared[1:]
    ):
        raise ValueError("Input sections must use identical gene names and order")
    config = config or MethodConfig()
    runtime = runtime or RuntimeConfig()
    if matching_dims not in (2, 3) or graph_dims not in (None, 2, 3):
        raise ValueError("Matching and graph dimensions must be 2 or 3")
    if folds is None:
        ordered = sorted(prepared, key=lambda value: value.reference_mean_z)
        folds = nearest_triplets([source.source_id for source in ordered])
    admitted = [
        fold if isinstance(fold, KnownTriplet) else KnownTriplet(**dict(fold))
        for fold in folds
    ]
    by_id = {fold.fold_id: fold for fold in admitted}
    if not admitted or len(by_id) != len(admitted):
        raise ValueError("Fold IDs must be nonempty and unique")
    for fold in admitted:
        if not {fold.left, fold.validation, fold.right} <= set(known):
            raise ValueError("Each fold must reference sections in the input group")
        if len({fold.left, fold.validation, fold.right}) != 3:
            raise ValueError("A fold requires three distinct sections")

    masks = {}
    if attribute_masks is not None:
        if set(attribute_masks) != {fold.validation for fold in admitted}:
            raise ValueError("Provide one attribute mask per validation section")
        for key, values in attribute_masks.items():
            mask = np.asarray(values)
            if mask.dtype.kind != "b" or mask.shape != (len(known[key].coords),) or not mask.any():
                raise ValueError(f"Invalid attribute mask for {key}")
            masks[key] = mask.copy()
    panels = {}
    if fold_genes is not None:
        if set(fold_genes) != set(by_id):
            raise ValueError("Provide one gene panel per fold")
        for name, genes in fold_genes.items():
            if isinstance(genes, str):
                raise ValueError("Each panel must be a sequence of gene names")
            panel = list(map(str, genes))
            if not panel or len(panel) != len(set(panel)):
                raise ValueError("Gene panels must be nonempty and unique")
            panels[name] = panel

    # Imports, device initialization, and content preflight are outside search time.
    _, resolved_device = _device(runtime)
    bindings = {
        "native_implementation": {
            str(path.relative_to(Path(__file__).parent)): hashlib.sha256(
                path.read_bytes()
            ).hexdigest()
            for path in sorted(Path(__file__).parent.rglob("*.py"))
        },
        "dependencies": {
            name: importlib.metadata.version(name)
            for name in ("numpy", "scipy", "scikit-learn", "torch")
        },
        "known_content": {key: value.fingerprint() for key, value in known.items()},
        "reference_mean_z": {key: value.reference_mean_z for key, value in known.items()},
        "folds": [asdict(fold) for fold in admitted],
        "attribute_masks": {
            key: hashlib.sha256(mask.tobytes()).hexdigest() for key, mask in masks.items()
        },
        "fold_genes": panels,
        "method": config.to_dict(),
        "runtime_numerics": {
            key: getattr(runtime, key)
            for key in (
                "device",
                "threads_per_worker",
                "candidate_rows",
                "diagnostic_rows",
                "inference_batch",
                "mls_batch",
                "solver_time_limit_seconds",
            )
        },
        "matching_dims": matching_dims,
        "graph_dims": graph_dims,
    }
    cache = FitCache()
    active_pair = [None]

    full_resolution = False

    def load_fold(fold_id, *, full):
        nonlocal full_resolution
        full_resolution = full
        if full:
            cache.clear()
            active_pair[0] = None
        fold = by_id[fold_id]
        left, truth, right = (
            known[key] for key in (fold.left, fold.validation, fold.right)
        )
        full_query = Query(
            len(truth.coords), target_z=truth.reference_mean_z, query_id=fold.fold_id
        )
        t, z_t = full_query.resolve(left, right)
        validation_layer = _tuple(truth)
        if masks:
            validation_layer[1]["attribute_mask"] = masks[fold.validation]
        pair, validation = sample_fold(
            (_tuple(left), _tuple(right)),
            validation_layer,
            full=full,
        )
        if panels:
            panel = panels[fold_id]
            pair = tuple(_select_genes(layer, panel) for layer in pair)
            validation = _select_genes(validation, panel)
        sampled = (_layer(pair[0], left), _layer(pair[1], right))
        return LoadedFold(
            sampled,
            validation,
            (Query(validation[0].shape[0], t=t, target_z=z_t, query_id=fold.fold_id),),
            matching_dims=matching_dims,
            graph_dims=graph_dims,
            source_ids=(left.source_id, right.source_id),
            validation_source_id=truth.source_id,
            contract={
                "full_layer_condition": True,
                "full": full,
                "full_counts": (len(left.coords), len(right.coords)),
            },
        )

    def generate(pair, query, candidate, *, geometry_only, capture_operands):
        pair_key = tuple(source.fingerprint() for source in pair)
        if active_pair[0] != pair_key:
            cache.clear()
            active_pair[0] = pair_key
        method = MethodConfig.from_candidate(candidate, config)
        with fit_pair(
            *pair, method, runtime, geometry_only=geometry_only,
            cache=None if full_resolution else cache,
        ) as fitted:
            return fitted.predict(query, capture_operands=capture_operands)

    operands = None if output_dir is None else Path(output_dir) / "temporary_operands"
    evaluator = ReplayEvaluator(
        load_fold,
        generate,
        work_dir=operands,
        known_source_ids=list(known),
        bindings=bindings,
    )
    with ExitStack() as ownership:
        if output_dir is not None:
            ownership.enter_context(OwnershipLock(Path(output_dir) / "cv_run.lock"))
        if resolved_device == "cuda":
            ownership.enter_context(OwnershipLock(gpu_lease_path(runtime.gpu_index)))
            if runtime.external_gpu_policy == "forbid":
                require_gpu_cohort([os.getpid()], runtime.gpu_index)
        try:
            return CVSearch(
                evaluator,
                output_dir=output_dir,
                bindings=bindings,
                status=status,
            ).run(list(by_id), group_id=group_id, resume=resume)
        finally:
            cache.clear()
            evaluator.cleanup("cap_complete", group_id)
