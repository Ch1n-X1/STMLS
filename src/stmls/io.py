"""Save predictions with portable JSON metadata."""
from __future__ import annotations
from dataclasses import asdict, is_dataclass
from pathlib import Path
import hashlib, json, os, uuid
import numpy as np

from ._paths import validate_output_path


def json_value(x):
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, Path):
        return str(x)
    if is_dataclass(x):
        return asdict(x)
    raise TypeError(type(x).__name__)


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, default=json_value) + "\n",
        "utf8",
    )
    os.replace(temporary, path)


def save_prediction(path, prediction, *, compress=True):
    path = validate_output_path(path)
    for target in (path, path.with_suffix(".audit.json")):
        if target.exists():
            raise FileExistsError(target)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    with temporary.open("wb") as stream:
        (np.savez_compressed if compress else np.savez)(stream, **prediction.arrays)
    digest = hashlib.sha256()
    with temporary.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    os.replace(temporary, path)
    atomic_json(
        path.with_suffix(".audit.json"),
        {
            "prediction": path.name,
            "sha256": digest.hexdigest(),
            "bytes": path.stat().st_size,
            "audit": prediction.audit,
            "timing": prediction.timing,
        },
    )
