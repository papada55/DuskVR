"""CPU reconstruction of the 26 activity inputs used by the six-response model.

Call vector(h, x, rgb, weights, observe) with a single observation. The arrays
h and x must come from the same backbone call as each other and the same clip
as rgb. Pass the matching screen-motion sensor's observe function. No files
are opened, no labels are consulted and nothing is retained between calls.

Weights are nested groups of NumPy arrays or detached CPU tensors. unpack()
accepts a flat archive with names such as "global.gain". base_activity is
the earlier scalar readout, NOT the gate of the final motion projection.
Only that score is needed from the earlier network. The return value is a
NumPy float64[26] input to the separate learned startup calibration.
"""
from collections.abc import Mapping
from numbers import Real
import math

import numpy as np
import torch


def _probe_shapes(groups):
    return {
        "center": (2, groups, 2560),
        "gain": (2, groups),
        "weight": (2 * groups * 2560, 8),
        "bias": (8,),
        "ridge": (1,),
    }


# base_activity is float32. Every other group is float64.
WEIGHT_SHAPES = {
    "base_activity": {
        "center": (15, 2560), "scale": (15, 1), "gate": (38400, 1), "gb": (1,),
    },
    "global": _probe_shapes(1),
    "quadrants": _probe_shapes(5),
    "activity_residual": {
        "mean": (13,), "scale": (13,), "weight": (13,), "bias": (1,), "ridge": (1,),
    },
}


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _array(value, shape, dtype, name):
    if isinstance(value, torch.Tensor):
        kind = {np.float32: torch.float32, np.float64: torch.float64,
                np.uint8: torch.uint8}[dtype]
        _require(value.device.type == "cpu" and value.layout == torch.strided
                 and not value.requires_grad and value.dtype == kind,
                 f"{name} must be a detached CPU tensor of type {kind}")
        value = value.numpy()
    _require(isinstance(value, np.ndarray) and value.shape == shape and value.dtype == dtype,
             f"{name} must have shape {shape} and dtype {np.dtype(dtype)}")
    if dtype != np.uint8:
        _require(np.isfinite(value).all(), f"nonfinite {name}")
    return value


def _weights(groups):
    _require(isinstance(groups, Mapping) and set(groups) == set(WEIGHT_SHAPES),
             "expected all four activity weight groups")
    result = {}
    for name, shapes in WEIGHT_SHAPES.items():
        group = groups[name]
        _require(isinstance(group, Mapping) and set(group) == set(shapes),
                 f"unexpected {name} entries")
        dtype = np.float32 if name == "base_activity" else np.float64
        result[name] = {}
        for key, shape in shapes.items():
            a = _array(group[key], shape, dtype, f"{name}.{key}")
            if key in ("gain", "ridge", "scale"):
                _require((a > 0).all(), f"nonpositive {name}.{key}")
            result[name][key] = a
    _require((result["activity_residual"]["scale"] >= 1e-6).all(),
             "invalid residual normalization")
    return result


def unpack(flat):
    """Validate an activity-only flat mapping and return four nested groups."""
    _require(isinstance(flat, Mapping), "expected a flat mapping")
    nested = {}
    for name in flat:
        _require(isinstance(name, str), "expected string weight names")
        group, _, key = name.partition(".")
        _require(group in WEIGHT_SHAPES and key in WEIGHT_SHAPES[group],
                 f"unexpected weight name {name}")
        nested.setdefault(group, {})[key] = flat[name]
    return _weights(nested)


def _tensor(a):
    if not a.flags.writeable or not a.flags.c_contiguous:
        a = a.copy(order="C")
    return torch.from_numpy(a)


def _base(h, p):
    # Match the original CPU FP32 normalization, reduction and addition.
    with torch.autocast(device_type="cpu", enabled=False):
        state = _tensor(h)[None]
        visual = state[:, :8]
        features = torch.cat((visual - visual[:, :1], visual[:, 1:] - visual[:, :-1],
                              state[:, 8:]), dim=1)[:, 1:]
        row = ((features - _tensor(p["center"])) / _tensor(p["scale"])).flatten(1)
        score = row @ _tensor(p["gate"]) + _tensor(p["gb"])
        return score.item()


def _wrists(x, p):
    # Per time pair, use the current feature and its backward difference.
    # Cast before subtracting. The first difference has no predecessor.
    blocks = np.empty((8, 2, x.shape[1], 2560), dtype=np.float64)
    blocks[:, 0] = x
    blocks[0, 1] = 0.
    np.subtract(blocks[1:, 0], blocks[:-1, 0], out=blocks[1:, 1])
    blocks -= p["center"]
    blocks *= p["gain"][None, :, :, None]
    pred = blocks.reshape(8, -1) @ p["weight"] + p["bias"]
    _require(np.isfinite(pred).all(), "invalid predicted wrist offsets")
    return pred.reshape(16, 2, 2)


def _statistics(x, weights):
    whole = _wrists(x[:, :1], weights["global"])
    spatial = _wrists(x, weights["quadrants"])
    stats = []
    for offsets in (whole, spatial):
        path = offsets[4:12, 1, 0]
        stats.extend((np.abs(np.diff(path)).sum(), np.abs(np.diff(path, n=2)).sum(),
                      path[-1] - path[0], path.std(ddof=0)))
    current = np.asarray(x, dtype=np.float64)[2:6]
    for grid in (current[:, :1], current[:, 1:]):
        for order in (1, 2):
            delta = np.diff(grid, n=order, axis=0)
            stats.append(np.sqrt(np.mean(delta * delta)))
    return np.asarray(stats, dtype=np.float64)


def _prior(stats, raw, p):
    base = np.array([raw], dtype=np.float64)
    design = np.column_stack((stats[None], base))
    # Preserve the original elementwise product, sum and intercept order.
    correction = ((design - p["mean"]) / p["scale"] * p["weight"]).sum(axis=1)
    return float((base + correction + p["bias"][0])[0])


def _arm(side):
    _require(isinstance(side, Mapping) and "relative" in side and "sweep" in side,
             "missing screen-motion measurements")
    track, sweep = side["relative"], side["sweep"]
    _require(isinstance(track, (list, tuple)) and len(track) == 16,
             "expected 16 relative positions")
    observed = [v for v in track if v is not None]
    for v in observed + [sweep]:
        _require(v is None or (isinstance(v, Real) and not isinstance(v, bool)
                               and math.isfinite(v) and v >= 0.),
                 "invalid screen measurement")
    t = np.asarray(observed, dtype=np.float64)
    return (len(t) / 16., float(sweep is not None),
            np.log1p(384 * sweep) if sweep is not None else 0.,
            np.sqrt(sweep) if sweep is not None else 0.,
            np.max(t) if t.size else 0., np.median(t) if t.size else 0.)


@torch.no_grad()
def vector(h, x, rgb, weights, observe):
    """Return 12 visual statistics, two scores and six features per screen side.

    h is float32[9,2560], with eight video means and the last prompt state.
    x is float32[8,5,2560], with the same means in x[:,0] and four quadrant
    means minus their respective global mean in raster order. rgb is contiguous
    uint8[16,384,384,3] in RGB order. observe must process this clip only.
    """
    h = _array(h, (9, 2560), np.float32, "h")
    x = _array(x, (8, 5, 2560), np.float32, "x")
    rgb = _array(rgb, (16, 384, 384, 3), np.uint8, "rgb")
    _require(rgb.flags.c_contiguous, "expected contiguous RGB")
    _require(np.array_equal(h[:8], x[:, 0]), "inconsistent backbone features")
    _require(callable(observe), "expected the RGB sensor's observe function")
    w = _weights(weights)
    stats = _statistics(x, w)
    raw = _base(h, w["base_activity"])
    prior = _prior(stats, raw, w["activity_residual"])
    motion = observe(rgb)
    _require(isinstance(motion, Mapping) and "left" in motion and "right" in motion,
             "missing sensor output")
    result = np.array([*stats, raw, prior, *_arm(motion["left"]), *_arm(motion["right"])],
                      dtype=np.float64)
    _require(result.shape == (26,) and np.isfinite(result).all(), "invalid activity vector")
    return result
