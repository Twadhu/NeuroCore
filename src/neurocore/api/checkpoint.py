"""Checksummed atomic JSON persistence for complete runtime sessions."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

from .contracts import SpikeEvent

MAX_CHECKPOINT_BYTES = 32 * 1024 * 1024


class RuntimeCheckpointError(ValueError):
    """A runtime checkpoint is malformed, unsupported, or fails integrity checks."""


def _jsonable(value: Any) -> Any:
    if isinstance(value, SpikeEvent):
        return {"__spike__": True, "time_us": value.time_us, "neuron_id": value.neuron_id, "weight": value.weight, "channel": value.channel}
    if isinstance(value, np.ndarray):
        return {"__ndarray__": value.dtype.str, "values": value.tolist()}
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    raise TypeError(f"unsupported checkpoint value: {type(value).__name__}")


def _from_jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        if value.get("__spike__") is True:
            return SpikeEvent(value["time_us"], value["neuron_id"], value["weight"], value["channel"])
        if "__ndarray__" in value:
            return np.asarray(value["values"], dtype=np.dtype(value["__ndarray__"]))
        return {key: _from_jsonable(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_from_jsonable(item) for item in value]
    return value


def _digest(body: Mapping[str, Any]) -> str:
    encoded = json.dumps(body, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(encoded).hexdigest()


def save_runtime_checkpoint(path: str | Path, checkpoint: Mapping[str, Any]) -> None:
    body = _jsonable(checkpoint)
    document = {"payload": body, "sha256": _digest(body)}
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(dir=target.parent, prefix=target.name, suffix=".tmp")
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            json.dump(document, stream, sort_keys=True, separators=(",", ":"), allow_nan=False)
            stream.write("\n")
        os.replace(temporary, target)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise


def load_runtime_checkpoint(path: str | Path) -> Mapping[str, Any]:
    source = Path(path)
    try:
        if source.stat().st_size > MAX_CHECKPOINT_BYTES:
            raise RuntimeCheckpointError("runtime checkpoint is too large")
        document = json.loads(source.read_text(encoding="utf-8"))
    except RuntimeCheckpointError:
        raise
    except (OSError, UnicodeError, ValueError) as exc:
        raise RuntimeCheckpointError("runtime checkpoint is not readable JSON") from exc
    if not isinstance(document, dict) or set(document) != {"payload", "sha256"} or document["sha256"] != _digest(document["payload"]):
        raise RuntimeCheckpointError("runtime checkpoint checksum mismatch")
    checkpoint = _from_jsonable(document["payload"])
    supported = isinstance(checkpoint, dict) and ((
        checkpoint.get("schema") == "neurocore.runtime-state" and checkpoint.get("version") == 2
    ) or (
        checkpoint.get("schema") == "neurocore.temporal-association-state"
        and checkpoint.get("version") in (1, 2)
    ) or (
        checkpoint.get("schema") == "neurocore.physical-prediction-state"
        and checkpoint.get("version") == 1
    ))
    if not supported:
        raise RuntimeCheckpointError("unsupported runtime checkpoint")
    return checkpoint
