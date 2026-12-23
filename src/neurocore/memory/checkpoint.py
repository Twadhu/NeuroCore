"""Versioned, checksummed and atomic learning-state files.

Adapted from NeuroSafe's context checkpoint rules. Safety settings and live sensor
state are deliberately excluded.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from math import isfinite
from pathlib import Path

from ..brain import ChannelReliability
from ..learning import RewardModulatedPlasticity
from .context import ContextMemory

SCHEMA = "neurocore.learning-state"
VERSION = 1
MAX_FILE_BYTES = 128 * 1024
TOP_KEYS = {"schema", "version", "reliability", "plasticity", "contexts", "sha256"}


class LearningCheckpointError(ValueError):
    """The checkpoint cannot be trusted."""


def _body(reliability: dict, plasticity: dict, contexts: dict) -> dict:
    return {"schema": SCHEMA, "version": VERSION, "reliability": reliability, "plasticity": plasticity, "contexts": contexts}


def _digest(reliability: dict, plasticity: dict, contexts: dict) -> str:
    encoded = json.dumps(_body(reliability, plasticity, contexts), sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def save_learning_checkpoint(path: str | Path, reliability: ChannelReliability, plasticity: RewardModulatedPlasticity, contexts: ContextMemory) -> dict:
    gains = {"channels": list(reliability.channels), "gains": dict(reliability.gains)}
    weights = {"channels": list(plasticity.channels), "weights": dict(plasticity.weights)}
    context_data = contexts.to_dict()
    document = {**_body(gains, weights, context_data), "sha256": _digest(gains, weights, context_data)}
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(dir=target.parent, prefix=target.name, suffix=".tmp")
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            json.dump(document, stream, indent=2, sort_keys=True)
            stream.write("\n")
        os.replace(temporary, target)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise
    return document


def _section(document: dict, name: str) -> tuple[list[str], dict[str, float]]:
    section = document.get(name)
    key = "gains" if name == "reliability" else "weights"
    if not isinstance(section, dict) or set(section) != {"channels", key}:
        raise LearningCheckpointError(f"invalid {name} section")
    channels, values = section["channels"], section[key]
    if not isinstance(channels, list) or not channels or any(not isinstance(item, str) or not item for item in channels) or len(set(channels)) != len(channels):
        raise LearningCheckpointError(f"invalid {name} channels")
    if not isinstance(values, dict) or set(values) != set(channels):
        raise LearningCheckpointError(f"invalid {name} values")
    clean: dict[str, float] = {}
    for channel in channels:
        value = values[channel]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(value):
            raise LearningCheckpointError(f"invalid {name} value")
        clean[channel] = float(value)
    return channels, clean


def load_learning_checkpoint(path: str | Path) -> tuple[ChannelReliability, RewardModulatedPlasticity, ContextMemory]:
    source = Path(path)
    try:
        if source.stat().st_size > MAX_FILE_BYTES:
            raise LearningCheckpointError("checkpoint is too large")
        document = json.loads(source.read_text(encoding="utf-8"))
    except LearningCheckpointError:
        raise
    except (OSError, UnicodeDecodeError, ValueError) as exc:
        raise LearningCheckpointError("checkpoint is not readable JSON") from exc
    if not isinstance(document, dict) or set(document) != TOP_KEYS or document["schema"] != SCHEMA or document["version"] != VERSION:
        raise LearningCheckpointError("unsupported checkpoint schema")
    channels, gains = _section(document, "reliability")
    skill_channels, weights = _section(document, "plasticity")
    contexts = document["contexts"]
    if not isinstance(contexts, dict) or document["sha256"] != _digest(document["reliability"], document["plasticity"], contexts):
        raise LearningCheckpointError("checkpoint checksum mismatch")
    try:
        reliability = ChannelReliability(tuple(channels))
        if any(not reliability.lower <= gain <= reliability.upper for gain in gains.values()):
            raise ValueError("channel gain outside bounds")
        reliability.gains = gains
        plasticity = RewardModulatedPlasticity(skill_channels)
        if any(not plasticity.minimum_weight <= weight <= plasticity.maximum_weight for weight in weights.values()):
            raise ValueError("plasticity weight outside bounds")
        plasticity.weights = weights
        memory = ContextMemory.from_dict(contexts)
    except (TypeError, ValueError, KeyError) as exc:
        raise LearningCheckpointError(str(exc)) from exc
    return reliability, plasticity, memory
