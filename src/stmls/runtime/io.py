"""Atomic metadata and one-pass prediction storage."""
from __future__ import annotations
import dataclasses
import hashlib
import json
import math
import os
from pathlib import Path
import time
import uuid
from typing import Any


def json_default(value: Any) -> Any:
    if dataclasses.is_dataclass(value):
        return dataclasses.asdict(value)
    if isinstance(value, Path):
        return str(value)
    # Arrays must become nested lists before the scalar item() fallback.
    if hasattr(value, "tolist"):
        return value.tolist()
    if hasattr(value, "item"):
        return value.item()
    raise TypeError(f"Not JSON serializable: {type(value).__name__}")


def read_json(path: str | Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def atomic_json(path: str | Path, value: Any) -> None:
    """Publish metadata only after the complete temporary file is flushed."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    try:
        with temporary.open("w", encoding="utf-8", newline="\n") as stream:
            json.dump(
                value,
                stream,
                ensure_ascii=False,
                sort_keys=True,
                indent=2,
                allow_nan=False,
                default=json_default,
            )
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        for attempt in range(30):
            try:
                os.replace(temporary, path)
                return
            except PermissionError:
                if attempt == 29:
                    raise
                time.sleep(min(0.02 * (attempt + 1), 0.3))
    finally:
        temporary.unlink(missing_ok=True)


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def save_arrays(path: str | Path, arrays: Any, *, compress: bool = True) -> dict:
    """Write each prediction once; storage never changes numerical values."""
    import numpy as np

    path = Path(path)
    if path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    values = {str(key): np.asarray(value) for key, value in arrays.items()}
    for key, value in values.items():
        if value.dtype.hasobject:
            raise ValueError(f"Object/pickle array is not allowed: {key}")
    saver = np.savez_compressed if compress else np.savez
    # Opening the exact path avoids NumPy silently appending a suffix.
    with path.open("xb") as stream:
        saver(stream, **values)
        stream.flush()
        os.fsync(stream.fileno())
    return {
        "path": str(path.resolve()),
        "bytes": path.stat().st_size,
        "sha256": file_sha256(path),
    }


def content_fingerprint(value: Any) -> str:
    """Hash scientific inputs without serializing large arrays to JSON."""
    digest = hashlib.sha256()

    def update(item: Any) -> None:
        if dataclasses.is_dataclass(item):
            digest.update(type(item).__qualname__.encode())
            for field in dataclasses.fields(item):
                update(field.name)
                update(getattr(item, field.name))
        elif isinstance(item, dict):
            digest.update(b"mapping")
            for key in sorted(item, key=lambda x: str(x)):
                update(str(key))
                update(item[key])
        elif isinstance(item, (list, tuple)):
            digest.update(b"sequence")
            update(len(item))
            for child in item:
                update(child)
        elif isinstance(item, Path):
            digest.update(b"path")
            update(str(item.resolve()))
            if item.is_file():
                update(file_sha256(item))
        elif (
            hasattr(item, "indptr")
            and hasattr(item, "indices")
            and hasattr(item, "data")
        ):
            digest.update(b"sparse")
            update(tuple(item.shape))
            update(item.indptr)
            update(item.indices)
            update(item.data)
        elif (
            hasattr(item, "dtype")
            and hasattr(item, "shape")
            and hasattr(item, "tobytes")
        ):
            import numpy as np

            array = np.asarray(item)
            if array.dtype.hasobject:
                digest.update(b"object_values")
                update(array.tolist())
            else:
                digest.update(b"array")
                update(array.dtype.str)
                update(tuple(array.shape))
                # Chunked contiguous buffers avoid a second full matrix copy.
                array = np.ascontiguousarray(array)
                raw = memoryview(array).cast("B")
                for start in range(0, len(raw), 4 << 20):
                    digest.update(raw[start : start + (4 << 20)])
        else:
            digest.update(
                json.dumps(
                    item,
                    sort_keys=True,
                    ensure_ascii=False,
                    allow_nan=False,
                    default=json_default,
                ).encode("utf8")
            )
            digest.update(b"\0")

    update(value)
    return digest.hexdigest()
