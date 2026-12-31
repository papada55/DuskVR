"""Single-request inference from backbone features. All motion weights stay on CPU."""
from hashlib import sha256
import json
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch
from safetensors.torch import load

import activity
import continuous
from temporal13 import sensor
from temporal88 import rhythm88
from temporal116 import temporal_rhythm


HERE = Path(__file__).resolve().parent
VERSIONS = ("t100", "t234-dev")


def _manifest():
    return json.loads((HERE / "weights.json").read_text(encoding="utf-8"))


def base_metadata():
    return _manifest()["qwen_metadata"]


def checked(relative):
    """Reject accidental substitutions, including same-shaped tensors from a different run."""
    data = (HERE / relative).read_bytes()
    if sha256(data).hexdigest() != _manifest()["files"][relative]:
        raise ValueError(f"checksum mismatch: {relative}")
    return data


class Response(NamedTuple):
    status: str
    score: float
    duration_estimate: float
    motion: np.ndarray | None


class Backend:
    """Choose a matched, frozen backend once. No clip state is saved."""

    def __init__(self, version="t100"):
        if version not in VERSIONS:
            raise ValueError("choose t100 or t234-dev")
        self.version = version
        self.activity = activity.unpack(load(checked("activity.safetensors")))
        weights = load(checked(version + "/motion.safetensors"))
        required = {"launch", "calibration", "projection", "residual", "decoder"}
        if version == "t234-dev":
            extra = load(checked(version + "/alignment.safetensors"))
            if set(extra).intersection(weights):
                raise ValueError("duplicate parameters")
            weights.update(extra)
            required.update(("steady", "startup", "correction"))
        self.weights = continuous.unpack(weights)
        if set(self.weights) != required:
            raise ValueError("incomplete or mismatched backend")

    @torch.no_grad()
    def condition(self, rgb, times, hidden, spatial):
        """Read one clip's features and return the continuous latent, score and duration."""
        cadence = rhythm88.extract(rgb, times)
        measured = sensor.observe(rgb)
        vec = activity.vector(hidden, spatial, rgb, self.activity, lambda _: measured)
        if self.version == "t100":
            return continuous.condition100(hidden, vec, cadence, self.weights)
        anchors = measured["anchors"]
        aligned, _ = temporal_rhythm.aligned(rgb, anchors)
        return continuous.condition(hidden, vec, cadence, aligned, anchors, self.weights)

    def __call__(self, rgb, times, hidden, spatial):
        item = self.condition(rgb, times, hidden, spatial)
        motion = None
        if item.status == "generated":
            motion = continuous.decode(*item, self.weights["decoder"])
        return Response(item.status, item.score, item.duration_estimate, motion)
