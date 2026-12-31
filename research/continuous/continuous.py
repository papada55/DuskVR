"""Frozen, single-observation motion inference on CPU.

This is the numeric path after feature extraction. It neither opens files nor
loads a visual model. All inputs must come from the same 16-frame observation.
Use the matching activity vector and raw temporal measurement. The T234
development model additionally requires aligned rhythm and scale anchors. No output is padded,
quantized, resampled or supplied in place of a rejected motion.

Weights may be nested mappings of NumPy arrays or detached CPU tensors. For
flat archives, pass the already loaded mapping through unpack(). Dimensions
and dtypes are specified below. The caller is responsible for authenticating
the weights and for any downstream timing, simulation and safety checks.
"""

import math
from collections.abc import Mapping
from numbers import Real
from typing import NamedTuple

import numpy as np
import torch
import torch.nn.functional as F


_LAYERS = ((0, 92, 128), (2, 128, 128), (4, 128, 128), (6, 128, 64))


def _calibration_shapes(n):
    return {"mean": (n,), "scale": (n,), "weight": (n,), "bias": (1,), "ridge": (1,)}


# Linear decoder weights have PyTorch's [out, in] layout. All other
# projections below are right multipliers. Only inference entries are listed.
WEIGHT_SHAPES = {
    "launch": _calibration_shapes(26),
    "calibration": _calibration_shapes(50),
    "projection": {
        "center": (15, 2560), "scale": (15, 1), "gate": (38400, 1), "gb": (1,),
        "proj": (38400, 24), "bias": (24,), "duration": (24, 1), "db": (1,),
    },
    "residual": {"W": (38496, 25), "b": (25,)},
    "startup": {"weights": (38496, 26), "bias": (26,), "prior": (2,)},
    "steady": {
        "level": (38496, 1), "offset": (1,), "gain": (1,),
        "steady_w": (38496, 24), "steady_b": (24,),
    },
    "correction": {
        "first_w": (38496, 2), "first_b": (2,), "prior": (2, 2),
        "anchored_w": (38496, 24), "anchored_b": (24,),
    },
    "decoder": {
        f"net.{i}.{key}": shape
        for i, width, out in _LAYERS
        for key, shape in (("weight", (out, width)), ("bias", (out,)))
    },
}


class MotionRejected(ValueError):
    """The start or duration gate produced no motion."""

    def __init__(self, status, score, duration_estimate):
        super().__init__(status)
        self.status = status
        self.score = score
        self.duration_estimate = duration_estimate


class Condition(NamedTuple):
    latent: np.ndarray
    score: float
    duration_estimate: float

    @property
    def status(self):
        if self.score <= 0:
            return "idle"
        return "generated" if 1 <= round(self.duration_estimate) <= 305 else "rejected_duration"


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _scalar(value, name):
    _require(isinstance(value, Real) and not isinstance(value, bool) and math.isfinite(value),
             f"{name} must be a finite real number")
    return float(value)


def _array(value, shape, name, dtype=torch.float64):
    if isinstance(value, np.ndarray):
        expected = np.float32 if dtype == torch.float32 else np.float64
        _require(value.shape == shape and value.dtype == expected,
                 f"{name} must have shape {shape} and dtype {np.dtype(expected)}")
        if not value.flags.writeable or not value.flags.c_contiguous:
            value = value.copy(order="C")
        value = torch.from_numpy(value)
    _require(isinstance(value, torch.Tensor) and value.layout == torch.strided
             and value.device.type == "cpu" and value.dtype == dtype
             and tuple(value.shape) == shape and not value.requires_grad
             and torch.isfinite(value).all().item(), f"invalid {name}, expected finite CPU {dtype} {shape}")
    return value


def _group(name, data, keys=None):
    shapes = WEIGHT_SHAPES[name]
    _require(isinstance(data, Mapping), f"missing {name} weights")
    result = {}
    for key in shapes if keys is None else keys:
        _require(key in data, f"missing {name}.{key}")
        single = name == "decoder" or (name == "projection" and key in ("center", "scale"))
        dtype = torch.float32 if single else torch.float64
        result[key] = _array(data[key], shapes[key], f"{name}.{key}", dtype)
        if key in ("scale", "ridge"):
            _require((result[key] > 0).all().item(), f"invalid {name}.{key}")
    return result


def unpack(flat):
    """Convert a flat mapping (e.g. decoder.net.0.weight) to validated groups.

    A decoder-only export is supported. Every group supplied must be complete.
    """
    nested = {}
    for name in flat:
        group, _, key = name.partition(".")
        _require(group in WEIGHT_SHAPES and key in WEIGHT_SHAPES[group], f"unexpected key {name}")
        nested.setdefault(group, {})[key] = flat[name]
    _require(nested, "empty weights")
    return {name: _group(name, group) for name, group in nested.items()}


def _blend(level):
    floor = 1. / (1. + math.exp(24. * .45))
    return ((torch.sigmoid(24. * (level - .45)) - floor) / (1. - floor)).square()


def _scale16(anchors):
    # Missing support disables only the shape correction. It does not suppress
    # the learned startup correction or infer a movement direction.
    _require(isinstance(anchors, (list, tuple)) and len(anchors) == 16, "expected 16 anchors")
    ends = []
    for group in (anchors[:3], anchors[-3:]):
        logs = []
        for item in group:
            if item is None:
                continue
            _require(isinstance(item, Mapping), "invalid anchor")
            support = item.get("support")
            _require(isinstance(support, (list, tuple, np.ndarray)) and len(support) > 0
                     and all(_scalar(x, "support") >= 0 for x in support), "invalid support")
            if min(support) < 4:
                continue
            scale = _scalar(item.get("scale"), "scale")
            _require(.6 < scale < 1.5, "invalid anchor scale")
            logs.append(math.log(scale))
        ends.append(logs)
    if min(map(len, ends)) < 2:
        return 0.
    first, last = (sorted(x)[1] if len(x) == 3 else sum(x) / 2. for x in ends)
    alpha = -math.expm1(-((last - first) / .08) ** 4)
    boost = 1. if alpha == 1. else -math.expm1(16. * math.log1p(-alpha))
    _require(0. <= alpha <= boost <= 1., "invalid scale coefficient")
    return boost


def _finite(*values):
    _require(all(torch.isfinite(v).all().item() for v in values), "nonfinite intermediate")


@torch.no_grad()
@torch.autocast(device_type="cpu", enabled=False)
def project(raw, body, score58, anchors, weights):
    """Project a normalized float64[38496] row and float64[96] aligned rhythm.

    raw is the 38400 normalized visual entries followed by raw rhythm.
    score58 is the calibrated launch scalar from this same observation.
    """
    a = _array(raw, (38496,), "raw")[None]
    b = _array(body, (96,), "body")[None]
    _require(a[:, 38400:].abs().max().item() <= 1. and b.abs().max().item() <= 1.,
             "rhythm outside [-1,1]")
    s = torch.tensor([_scalar(score58, "score58")], dtype=torch.float64, device="cpu")
    boost = _scale16(anchors)
    p = _group("projection", weights.get("projection"), ("proj", "bias", "duration", "db"))
    r = _group("residual", weights.get("residual"))
    start = _group("startup", weights.get("startup"))
    steady = _group("steady", weights.get("steady"))
    correction = _group("correction", weights.get("correction"))

    # Keep raw rhythm for this gate only. All pose products use aligned rhythm.
    x = torch.cat((a[:, :38400], b), 1)
    u0 = a[:, :38400] @ p["proj"] + p["bias"]
    pose = x @ r["W"][:, :24].contiguous()
    gate = a @ r["W"][:, 24:].contiguous()
    dense = torch.cat((pose, gate), 1) + r["b"]
    delta = torch.cat((dense[:, :24] - u0, (1. - s)[:, None]), 1) * _blend(dense[:, 24])[:, None]
    u = u0 + delta[:, :24]
    prior = (s + delta[:, 24]).tanh()
    _finite(u0, dense, delta, u, prior)

    baseline = (x @ start["weights"][:, 24:] + start["bias"][24:]
                + prior[:, None] * start["prior"])[:, 1]
    level = (x @ steady["level"] + steady["offset"] + prior[:, None] * steady["gain"])[:, 0]
    u = u + _blend(level)[:, None] * (x @ steady["steady_w"] + steady["steady_b"] - u)
    _finite(baseline, level, u)

    phase = torch.stack((prior, baseline), dim=1)
    residual = x @ correction["first_w"] + phase @ correction["prior"] + correction["first_b"]
    score = baseline + residual[:, 0]
    gain = _blend(residual[:, 1]) * boost
    candidate = x @ correction["anchored_w"] + correction["anchored_b"]
    adjusted = u + gain[:, None] * (candidate - u)
    _finite(residual, score, gain, candidate, adjusted)
    _require(0. <= gain.item() <= 1., "invalid blend")
    latent = torch.tanh(2.5 * adjusted).float()
    duration = (latent.double() @ p["duration"] + p["db"]).flatten()
    _finite(latent, duration)
    return Condition(latent[0].numpy(), score.item(), duration.item())


def _numpy_weights(name, weights):
    return {k: v.numpy() for k, v in _group(name, weights.get(name)).items()}


@torch.no_grad()
@torch.autocast(device_type="cpu", enabled=False)
def _input(hidden, vector, raw_rhythm, weights):
    """Common observations and launch calibration before version-specific projection.

    hidden: float32[9,2560], eight pooled visual states then the last token.
    vector: float64[26], the original activity and bilateral motion observations.
    raw_rhythm: float64[96], without scale alignment.
    """
    h = _array(hidden, (9, 2560), "hidden", torch.float32)[None]
    vec = _array(vector, (26,), "vector").numpy()
    cadence = _array(raw_rhythm, (96,), "raw_rhythm")
    p = _group("projection", weights.get("projection"))
    old = _numpy_weights("launch", weights)
    cal = _numpy_weights("calibration", weights)
    # The original normalization happens in fp32 before widening to fp64.
    v = h[:, :8]
    f = torch.cat((v - v[:, :1], v[:, 1:] - v[:, :-1], h[:, 8:]), 1)[:, 1:]
    visual = ((f - p["center"]) / p["scale"]).flatten(1).double()
    standardized = (vec - old["mean"]) / old["scale"]
    parent = float(vec[13] + standardized @ old["weight"] + old["bias"][0])
    baseline = torch.tensor([parent], dtype=torch.float64, device="cpu")
    baseline = baseline + (visual @ p["gate"] + p["gb"]).flatten()
    u0 = visual @ p["proj"] + p["bias"]
    z0 = torch.tanh(2.5 * u0).float()
    _finite(visual, baseline, u0, z0, z0.double() @ p["duration"] + p["db"])
    query = np.column_stack((vec.reshape(1, 26), z0.numpy().astype(np.float64)))
    adjust = ((query - cal["mean"]) / cal["scale"]) @ cal["weight"] + cal["bias"][0]
    score58 = float((baseline.numpy() + adjust)[0])
    raw = torch.cat((visual[0], cadence))
    _require(cadence.abs().max().item() <= 1., "rhythm outside [-1,1]")
    return raw, _scalar(score58, "score58")


@torch.no_grad()
@torch.autocast(device_type="cpu", enabled=False)
def condition100(hidden, vector, raw_rhythm, weights):
    """T100, frozen six-response model. Use only the unaligned rhythm here."""
    _require("correction" not in weights and "steady" not in weights and "startup" not in weights,
             "T100 requires six-response weights")
    raw, score58 = _input(hidden, vector, raw_rhythm, weights)
    p = _group("projection", weights.get("projection"))
    r = _group("residual", weights.get("residual"))
    u0 = raw[None, :38400] @ p["proj"] + p["bias"]
    dense = raw[None] @ r["W"] + r["b"]
    s = torch.tensor([score58], device="cpu", dtype=torch.float64)
    delta = torch.cat((dense[:, :24] - u0, (1. - s)[:, None]), 1) * _blend(dense[:, 24])[:, None]
    score = s + delta[:, 24]
    adjusted = u0 + delta[:, :24]
    latent = torch.tanh(2.5 * adjusted).float()
    duration = (latent.double() @ p["duration"] + p["db"]).flatten()
    _finite(u0, dense, delta, score, adjusted, latent, duration)
    return Condition(latent[0].numpy(), score.item(), duration.item())


@torch.no_grad()
@torch.autocast(device_type="cpu", enabled=False)
def condition(hidden, vector, raw_rhythm, aligned_rhythm, anchors, weights):
    """T234 development model. Use both rhythms and 16 anchors from the same clip."""
    raw, score58 = _input(hidden, vector, raw_rhythm, weights)
    return project(raw, aligned_rhythm, score58, anchors, weights)


@torch.no_grad()
@torch.autocast(device_type="cpu", enabled=False)
def decode(latent, score, duration_estimate, decoder):
    """Generate unmodified float32[N,64] or raise MotionRejected before decoding."""
    z = _array(latent, (24,), "latent", torch.float32)
    score = _scalar(score, "score")
    length = _scalar(duration_estimate, "duration_estimate")
    if score <= 0.:
        raise MotionRejected("idle", score, length)
    n = round(length)
    if not 1 <= n <= 305:
        raise MotionRejected("rejected_duration", score, length)
    params = _group("decoder", decoder)
    clock = torch.linspace(0., 1., n, dtype=torch.float32, device="cpu")
    phase = clock[:, None] * torch.arange(1, 35, device="cpu") * math.pi
    x = torch.cat((z[None].expand(n, -1), phase.sin(), phase.cos()), 1)
    for i, _, _ in _LAYERS:
        x = F.linear(x, params[f"net.{i}.weight"], params[f"net.{i}.bias"])
        if i != 6:
            x = F.silu(x)
    x = x.contiguous()
    _require(x.shape == (n, 64) and x.dtype == torch.float32 and torch.isfinite(x).all().item()
             and x.abs().max().item() <= 2**20, "invalid decoded motion")
    return x.numpy()


def predict(hidden, vector, raw_rhythm, aligned_rhythm, anchors, weights):
    """Compute a single condition and decode once, with no fallback or carry-over."""
    item = condition(hidden, vector, raw_rhythm, aligned_rhythm, anchors, weights)
    return decode(*item, weights.get("decoder"))
