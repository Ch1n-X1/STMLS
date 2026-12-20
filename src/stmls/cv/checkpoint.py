"""Checkpoints bound to the validation inputs and implementation."""
from __future__ import annotations

from dataclasses import asdict, is_dataclass
import hashlib
import json
import os
from pathlib import Path
import time
import uuid
from typing import Any

import numpy as np
from scipy import sparse

from .._paths import validate_output_path


def plain(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    if is_dataclass(value):
        return plain(asdict(value))
    return value


def digest(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(
            plain(value),
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            default=str,
        ).encode("utf-8")
    ).hexdigest()


def content_digest(value: Any) -> str:
    """Hash arrays, sparse matrices and task structures without densifying."""
    hasher = hashlib.sha256()

    def visit(item: Any) -> None:
        if sparse.issparse(item):
            hasher.update(str((item.format, item.shape)).encode())
            for part in (item.data, item.indices, item.indptr):
                visit(part)
        elif isinstance(item, np.ndarray):
            array = np.ascontiguousarray(item)
            if array.dtype.hasobject:
                visit(array.tolist())
            else:
                hasher.update(str((array.shape, str(array.dtype))).encode())
                hasher.update(memoryview(array).cast("B"))
        elif is_dataclass(item):
            for field in item.__dataclass_fields__:
                hasher.update(field.encode())
                visit(getattr(item, field))
        elif isinstance(item, dict):
            for key in sorted(item, key=str):
                hasher.update(str(key).encode())
                visit(item[key])
        elif isinstance(item, (list, tuple)):
            hasher.update(str(len(item)).encode())
            for part in item:
                visit(part)
        elif hasattr(item, "__dict__"):
            visit(vars(item))
        else:
            hasher.update(json.dumps(plain(item), sort_keys=True, default=str).encode())

    visit(value)
    return hasher.hexdigest()


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    temporary.write_text(
        json.dumps(plain(value), ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        "utf-8",
    )
    for attempt in range(20):
        try:
            os.replace(temporary, path)
            return
        except PermissionError:
            if attempt == 19:
                raise
            time.sleep(0.025 * (attempt + 1))


class Checkpoints:
    """Bind saved scores to the input data, search settings and implementation."""

    def __init__(self, directory: str | Path | None, binding: Any):
        self.directory = None if directory is None else validate_output_path(directory)
        self.scope = digest(binding)
        if self.directory is not None:
            self.directory.mkdir(parents=True, exist_ok=True)
            seal = self.directory / "cv_scope.json"
            if any(path != seal for path in self.directory.glob("cv*_scope.json")):
                raise ValueError("Incompatible CV checkpoints require a fresh output directory")
            if seal.exists():
                old = json.loads(seal.read_text("utf-8-sig"))
                if old["scope"] != self.scope:
                    raise ValueError(
                        "CV checkpoint inputs, settings or implementation changed"
                    )
            else:
                atomic_json(seal, {"scope": self.scope, "binding": plain(binding)})

    def read(self, name: str, identity: Any) -> Any | None:
        if self.directory is None:
            return None
        path = self.directory / (name + ".json")
        if not path.exists():
            return None
        value = json.loads(path.read_text("utf-8-sig"))
        if value.get("scope") != self.scope or value.get("identity") != digest(
            identity
        ):
            raise ValueError("Refusing a stale CV checkpoint: " + name)
        return value["value"]

    def write(self, name: str, identity: Any, value: Any) -> None:
        if self.directory is not None:
            atomic_json(
                self.directory / (name + ".json"),
                {
                    "scope": self.scope,
                    "identity": digest(identity),
                    "value": plain(value),
                },
            )
