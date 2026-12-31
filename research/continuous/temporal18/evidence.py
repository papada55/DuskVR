"""Scale evidence for a single semantic prefill. The CPU audit never imports torch."""
import base64
from contextlib import contextmanager, ExitStack
from hashlib import sha256
import importlib.util
import json
import math
from pathlib import Path
import sys
from threading import Lock

import numpy as np


if not __debug__ or sys.byteorder != 'little':
    raise RuntimeError('Scale evidence requires assertions and little-endian tensor storage')

SENSOR = Path(__file__).resolve().parent.parent/'temporal13/sensor.py'
SENSOR_SHA256 = 'd6c49ee3f3dd100a6c9dee9c924306506f9a92d8a97e4d47028d937049957029'
assert sha256(SENSOR.read_bytes()).hexdigest() == SENSOR_SHA256
_spec = importlib.util.spec_from_file_location('_scale_sensor13', SENSOR)
_sensor = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_sensor)

WIDTH = 2560
MERGE = 2
ALPHA = 0.18
S0 = 0.06
_SERIAL = Lock()
# Storage type and unit roundoff, including the implicit significand bit.
_FORMATS = {'torch.bfloat16': ('<u2', 2.**-8), 'torch.float16': ('<f2', 2.**-11),
            'torch.float32': ('<f4', 2.**-24)}


def _basis():
    n = np.arange(WIDTH, dtype=np.float64)[:, None]
    k = np.array([1., 2., 3.], dtype=np.float64)
    b = np.sqrt(2./WIDTH) * np.cos(np.pi * (n + .5) * k / WIDTH)
    assert np.allclose(b.T @ b, np.eye(3), rtol=0., atol=1e-12)
    b = np.ascontiguousarray(b, dtype=np.float32)
    b.flags.writeable = False
    return b


B = _basis()


def _slots(grid):
    assert type(grid) is list and len(grid) == 1 and type(grid[0]) is list
    assert len(grid[0]) == 3 and all(type(x) is int and x > 0 for x in grid[0])
    t, h, w = grid[0]
    assert t == 8 and h % MERGE == w % MERGE == 0
    return (h // MERGE) * (w // MERGE)


def _measurement(rgb):
    assert not _sensor.cv2.ocl.useOpenCL()
    m = _sensor.observe(rgb)
    tail = [None if a is None else float(a['scale'] - 1.) for a in m['anchors'][-3:]]
    valid = [v for v in tail if v is not None]
    s = m['scale_change']
    if s is None:
        assert len(valid) < 2
        q = u = 0.
    else:
        assert len(valid) >= 2 and s == float(np.median(valid)) and math.isfinite(s)
        q = len(valid) / 3.
        u = math.tanh(math.log1p(s) / S0)
    return dict(rgb_sha256=sha256(rgb.tobytes()).hexdigest(), sensor_sha256=SENSOR_SHA256,
                tail_changes=tail, scale_change=s, q=q, u=u, z=[q*u, q*u*u, q])


def _decode(raw, dtype, slots):
    storage, _ = _FORMATS[dtype]
    assert len(raw) == slots * WIDTH * np.dtype(storage).itemsize
    a = np.frombuffer(raw, dtype=storage).reshape(slots, WIDTH)
    if dtype == 'torch.bfloat16':
        return (a.astype('<u4') << 16).view('<f4')
    return a.astype('<f4', copy=False)


def _encode(a, dtype):
    assert a.dtype == np.float32 and np.isfinite(a).all()
    if dtype == 'torch.bfloat16':
        # Round float32 to nearest BF16 with ties to even.
        bits = a.view('<u4')
        rounded = (bits + np.uint32(0x7fff) + ((bits >> 16) & 1)) >> 16
        return rounded.astype('<u2').tobytes()
    return a.astype(_FORMATS[dtype][0], copy=False).tobytes()


def _plan(rgb, grid, dtype, raw):
    """Compute the FP32 addend on CPU and predict the exact stored last group."""
    slots = _slots(grid)
    rec = _measurement(rgb)
    original = _decode(raw, dtype, slots)
    assert np.isfinite(original).all()
    rms = np.sqrt(np.mean(np.square(original), dtype=np.float32))
    assert np.isfinite(rms) and rms > 0.
    z = np.asarray(rec['z'], dtype=np.float32)
    projected = np.sum(B * z, axis=1, dtype=np.float32)
    gain = np.float32(ALPHA) * rms * np.float32(math.sqrt(WIDTH/3.))
    delta = np.ascontiguousarray(gain * projected, dtype=np.float32)
    # With missing scale, preserve even signed zeros byte for byte.
    expected = _encode(original + delta, dtype) if rec['q'] else raw
    stored = _decode(expected, dtype, slots)
    assert np.isfinite(stored).all()
    diff = stored - original
    changed = int(np.count_nonzero(diff))
    actual = math.sqrt(float(np.mean(np.square(diff), dtype=np.float64))) / float(rms)
    nominal = ALPHA * math.sqrt(sum(v*v for v in rec['z']) / 3.)
    tolerance = (1. + nominal) * _FORMATS[dtype][1] + 2e-6
    assert 0. <= nominal <= ALPHA and abs(actual - nominal) <= tolerance
    assert (changed > 0) == (rec['q'] > 0.)
    rec.update(grid=grid, merge_size=MERGE, shape=[8*slots, WIDTH], last_shape=[slots, WIDTH],
               last_start=7*slots, dtype=dtype, alpha=ALPHA, s0=S0, rms=float(rms),
               basis_sha256=sha256(B.tobytes()).hexdigest(),
               delta_sha256=sha256(delta.tobytes()).hexdigest(),
               original_last_b64=base64.b64encode(raw).decode('ascii'),
               original_last_sha256=sha256(raw).hexdigest(),
               injected_last_sha256=sha256(expected).hexdigest(),
               nominal_relative_rms=nominal, relative_rms=actual, rms_tolerance=tolerance,
               changed_elements=changed)
    return rec, delta, expected


def audit(trace, rgb, grid):
    """Replay from the recorded original last group and independently supplied RGB and grid."""
    assert type(trace) is dict and trace['grid'] == grid
    assert sha256(SENSOR.read_bytes()).hexdigest() == SENSOR_SHA256
    raw = base64.b64decode(trace['original_last_b64'], validate=True)
    rec, _, _ = _plan(rgb, grid, trace['dtype'], raw)
    rec.update(prefix_unchanged=True, visual_forwards=1, merger_calls=1, hooks_removed=True)
    # Exact JSON comparison also rejects boolean/integer substitutions and extra fields.
    assert json.dumps(trace, sort_keys=True, allow_nan=False) == json.dumps(rec, sort_keys=True, allow_nan=False)
    return True


@contextmanager
def inject(enc, rgb, grid=None):
    """Use packet grid during training or infer it on the first core call during greedy decode."""
    import torch

    def grid_list(value):
        rows = value.detach().cpu().tolist() if torch.is_tensor(value) else value
        _slots(rows)
        return [rows[0].copy()]

    def storage(t):
        return t.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()

    supplied = None if grid is None else grid_list(grid)
    core = enc._core
    visual = core.visual
    merger = visual.merger
    assert visual.spatial_merge_size == enc._model.config.vision_config.spatial_merge_size == MERGE
    assert not visual.training and core.rope_deltas is None
    trace = {}
    seen_grid = None
    calls = 0
    initial = enc._visual_calls

    def prefill(module, args, kwargs):
        nonlocal seen_grid
        assert module is core and kwargs.get('pixel_values') is None
        value = kwargs.get('video_grid_thw')
        if value is None:
            # Only single-token continuation with a request-local cache can bypass vision.
            assert seen_grid is not None and calls == 1 and kwargs.get('past_key_values') is not None
            assert kwargs.get('pixel_values_videos') is None and kwargs['input_ids'].shape == (1, 1)
            return
        assert seen_grid is None and kwargs.get('past_key_values') is None
        assert kwargs.get('pixel_values_videos') is not None
        seen_grid = grid_list(value)
        assert supplied is None or seen_grid == supplied

    def add_scale(module, args, out):
        nonlocal calls
        assert module is merger and calls == 0 and seen_grid is not None
        calls += 1
        slots = _slots(seen_grid)
        assert out.shape == (8*slots, WIDTH) and str(out.dtype) in _FORMATS
        last = out[-slots:]
        rec, delta, expected = _plan(rgb, seen_grid, str(out.dtype), storage(last))
        if rec['q']:
            # Only the signal and RMS are detached. Keep the original path to the LoRA intact.
            shifted = (last.float() + torch.from_numpy(delta).to(device=out.device)).to(dtype=out.dtype)
            result = torch.cat((out[:-slots], shifted), dim=0)
        else:
            result = out
        assert result.shape == out.shape and result.dtype == out.dtype
        assert torch.equal(result[:-slots].contiguous().view(torch.uint8),
                           out[:-slots].contiguous().view(torch.uint8))
        assert storage(result[-slots:]) == expected
        trace.update(rec, prefix_unchanged=True)
        return result

    # Never hold enc._serial across describe(), whose verification takes the same lock.
    if not _SERIAL.acquire(blocking=False):
        raise RuntimeError('Overlapping semantic evidence requests')
    try:
        with ExitStack() as cleanup:
            pre = core.register_forward_pre_hook(prefill, with_kwargs=True)
            cleanup.callback(pre.remove)
            hook = merger.register_forward_hook(add_scale)
            cleanup.callback(hook.remove)
            yield trace
        assert pre.id not in core._forward_pre_hooks and hook.id not in merger._forward_hooks
        assert seen_grid is not None and calls == 1 and enc._visual_calls == initial+1
        trace.update(visual_forwards=enc._visual_calls-initial, merger_calls=calls, hooks_removed=True)
    finally:
        _SERIAL.release()
