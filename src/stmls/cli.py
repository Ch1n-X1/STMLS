"""Select STMLS parameters and reconstruct sections from JSON manifests.

Relative paths resolve from the directory containing the manifest.
"""
from __future__ import annotations

import argparse
import sys
import json
from pathlib import Path
from typing import Any

from .config import MethodConfig
from .inputs import Query
from .runtime import PairJob, QueryJob, RuntimeConfig, run_pair_jobs
from .runtime.executor import PairExecutionError, validate_output_directory
from .runtime.io import atomic_json


def _path(value: str, base: Path) -> str:
    path = Path(value).expanduser()
    return str((base / path).resolve() if not path.is_absolute() else path.resolve())


def _source(value: Any, base: Path) -> tuple[dict, tuple[str, ...]]:
    source = {"path": value} if isinstance(value, str) else dict(value)
    if "path" not in source:
        raise ValueError("CLI sources must reference a prepared source folder")
    unknown = set(source) - {"path", "source_id", "reference_mean_z"}
    if unknown:
        raise ValueError(f"Unknown source fields: {sorted(unknown)}")
    source["path"] = _path(source["path"], base)
    folder = Path(source["path"])
    files = tuple(str(folder / name) for name in ("expression.npz", "metadata.npz"))
    if not all(Path(path).is_file() for path in files):
        raise FileNotFoundError(f"Prepared source files are missing from {folder}")
    return source, files


def _read_manifest(path: str, allowed: set[str]) -> tuple[dict, Path]:
    manifest = Path(path).expanduser().resolve()
    with manifest.open(encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise ValueError("The manifest must be a JSON object")
    if value.get("schema_version") != 1:
        raise ValueError("schema_version must be 1")
    unknown = (
        set(value) - allowed - {"schema_version", "method", "runtime", "output_dir"}
    )
    if unknown:
        raise ValueError(f"Unknown manifest fields: {sorted(unknown)}")
    if "output_dir" not in value:
        raise ValueError("An external output_dir is required")
    value["output_dir"] = str(
        validate_output_directory(_path(value["output_dir"], manifest.parent))
    )
    runtime = dict(value.get("runtime", {}))
    if runtime.get("pause_file") is not None:
        runtime["pause_file"] = _path(runtime["pause_file"], manifest.parent)
    value["runtime"] = RuntimeConfig(**runtime)
    if "method_file" in value:
        if "method" in value:
            raise ValueError("Choose either method or method_file")
        with open(_path(value["method_file"], manifest.parent), encoding="utf-8") as handle:
            value["method"] = json.load(handle)
    value["method"] = MethodConfig(**value.get("method", {}))
    return value, manifest.parent


def predict_manifest(path: str) -> dict:
    """Fit each pair of input sections once and save its requested predictions."""
    manifest, base = _read_manifest(path, {"pairs", "method_file"})
    pairs = manifest.get("pairs", [])
    if not isinstance(pairs, list) or not pairs:
        raise ValueError("pairs must be a nonempty list")
    jobs = []
    for pair in pairs:
        unknown = set(pair) - {"pair_id", "left", "right", "queries"}
        if unknown:
            raise ValueError(f"Unknown pair fields: {sorted(unknown)}")
        left, left_files = _source(pair["left"], base)
        right, right_files = _source(pair["right"], base)
        queries = []
        for item in pair["queries"]:
            query = Query(**item)
            queries.append(QueryJob(query.query_id, query))
        payload = {"left": left, "right": right, "method": manifest["method"].to_dict()}
        jobs.append(
            PairJob(
                pair["pair_id"], payload, queries, source_files=left_files + right_files
            )
        )
    return run_pair_jobs(
        jobs, output_dir=manifest["output_dir"], config=manifest["runtime"]
    )


def cv_manifest(path: str) -> dict:
    """Cross-validate the input sections and write selected_method.json."""
    from .workflow import cross_validate

    manifest, base = _read_manifest(
        path, {"sections", "sources", "folds", "fold_genes", "attribute_masks", "matching_dims", "graph_dims", "group_id"}
    )
    if "sections" in manifest and "sources" in manifest:
        raise ValueError("Provide only one list of input sections")
    items = manifest.get("sections", manifest.get("sources", []))
    sections = [_source(value, base)[0] for value in items]

    def progress(event):
        fields = (event.get(key) for key in ("stage", "fold", "candidate"))
        print("[CV]", *(value for value in fields if value), file=sys.stderr, flush=True)

    report = cross_validate(
        sections,
        status=progress,
        folds=manifest.get("folds"),
        fold_genes=manifest.get("fold_genes"),
        attribute_masks=manifest.get("attribute_masks"),
        config=manifest["method"],
        runtime=manifest["runtime"],
        matching_dims=manifest.get("matching_dims", 3),
        graph_dims=manifest.get("graph_dims"),
        group_id=manifest.get("group_id", "sources"),
        output_dir=manifest["output_dir"],
        resume=manifest["runtime"].resume,
    )
    atomic_json(
        Path(manifest["output_dir"]) / "selected_method.json",
        MethodConfig.from_candidate(report["top1"], manifest["method"]).to_dict(),
    )
    return report


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Select STMLS parameters and reconstruct virtual sections."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    for command, help_text in (
        ("cv", "Select parameters by cross-validation and save selected_method.json"),
        ("predict", "Reconstruct virtual sections from registered input pairs"),
    ):
        subparser = subparsers.add_parser(command, help=help_text, description=help_text)
        subparser.add_argument(
            "manifest", help="JSON manifest with paths relative to its directory"
        )
    args = parser.parse_args(argv)
    try:
        result = (
            predict_manifest(args.manifest)
            if args.command == "predict"
            else cv_manifest(args.manifest)
        )
    except PairExecutionError as error:
        print(json.dumps(error.summary, ensure_ascii=False, indent=2))
        parser.exit(1, str(error) + "\n")
    except (ValueError, TypeError, KeyError, OSError, MemoryError) as error:
        parser.exit(1, str(error) + "\n")
    print(json.dumps(result, ensure_ascii=False, indent=2, default=str))
    return 0
