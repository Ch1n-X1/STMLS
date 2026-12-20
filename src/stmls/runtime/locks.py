"""Process-identity ownership; a PID alone is not proof of liveness."""
from __future__ import annotations
import json
import os
from pathlib import Path
import socket
import uuid
from datetime import datetime, timezone

from .io import read_json


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def process_identity() -> dict:
    import psutil

    current = psutil.Process()
    return {
        "pid": current.pid,
        "create_time": current.create_time(),
        "host": socket.gethostname(),
    }


def owner_is_alive(owner: dict) -> bool:
    """Unknown, inaccessible and foreign-host owners are conservatively live."""
    import psutil

    if owner.get("host") != socket.gethostname():
        return True
    try:
        actual = psutil.Process(int(owner["pid"]))
        return abs(actual.create_time() - float(owner["create_time"])) < 0.01
    except psutil.NoSuchProcess:
        return False
    except (psutil.AccessDenied, KeyError, TypeError, ValueError):
        return True


class OwnershipError(RuntimeError):
    pass


class OwnershipLock:
    """Atomic acquisition and serialized recovery of a confirmed dead owner."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.token = uuid.uuid4().hex
        self.acquired = False

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        for _ in range(3):
            try:
                descriptor = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            except FileExistsError:
                try:
                    original = read_json(self.path)
                except (OSError, ValueError):
                    raise OwnershipError(
                        f"Busy or incomplete lock: {self.path}"
                    ) from None
                if owner_is_alive(original):
                    raise OwnershipError(f"Live owner holds: {self.path}")
                gate = self.path.with_name(self.path.name + ".recovery")
                try:
                    descriptor = os.open(gate, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                except FileExistsError:
                    raise OwnershipError(
                        f"Another process is recovering: {self.path}"
                    ) from None
                try:
                    current = read_json(self.path)
                    if owner_is_alive(current):
                        raise OwnershipError(f"Lock became live: {self.path}")
                    stale = self.path.with_name(
                        self.path.name + ".stale." + uuid.uuid4().hex + ".json"
                    )
                    os.replace(self.path, stale)
                finally:
                    os.close(descriptor)
                    gate.unlink(missing_ok=True)
                continue
            with os.fdopen(descriptor, "w", encoding="utf8") as stream:
                json.dump(
                    {**process_identity(), "token": self.token, "utc": utc_now()},
                    stream,
                )
                stream.flush()
                os.fsync(stream.fileno())
            self.acquired = True
            return self
        raise OwnershipError(f"Cannot acquire lock: {self.path}")

    def __exit__(self, exc_type, exc, traceback):
        if not self.acquired:
            return
        try:
            value = read_json(self.path)
            if value.get("token") != self.token:
                raise OwnershipError(f"Lock ownership changed: {self.path}")
            self.path.unlink()
        except FileNotFoundError:
            raise OwnershipError(f"Owned lock disappeared: {self.path}") from None
        finally:
            self.acquired = False
