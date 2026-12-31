"""Per-request scale, arm sweeps and two-frame bilateral extent. No label or routing."""
import base64
from contextlib import contextmanager, ExitStack
from hashlib import sha256
import importlib.util
import json
import math
from pathlib import Path
from threading import Lock
import numpy as np


if not __debug__:
    raise RuntimeError('Rank evidence requires assertions')

C = Path(__file__).resolve().parents[1]
A18 = C/'temporal18/evidence.py'
A18_SHA256 = '91224c652f85c35418a53f99c7fb0950c6b8efc99d7dd6f13d9cb22d303941b8'
assert sha256(A18.read_bytes()).hexdigest() == A18_SHA256
_spec = importlib.util.spec_from_file_location('_measurement18', A18)
_old = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_old)
SENSOR, SENSOR_SHA256, S0, MERGE = _old.SENSOR, _old.SENSOR_SHA256, _old.S0, _old.MERGE
assert SENSOR == C/'temporal13/sensor.py' and S0 == .06 and MERGE == 2

_sensor = _old._sensor
ALPHA = .24
SWEEP_S0 = .018
WIDTH = 16
LAYERS = (15, 19, 23, 27)
FREQUENCIES = (1, 2, 3, 4, 5, 6)
VID = 248057
_SERIAL = Lock()


def _basis():
    n = np.arange(WIDTH, dtype=np.float64)[:, None]
    k = np.asarray(FREQUENCIES, dtype=np.float64)
    b = np.sqrt(2./WIDTH) * np.cos(np.pi * (n + .5) * k / WIDTH)
    assert np.allclose(b.T @ b, np.eye(len(FREQUENCIES)), rtol=0., atol=1e-12)
    assert np.allclose(b.sum(0), 0., rtol=0., atol=1e-12)
    b = np.ascontiguousarray(b, dtype=np.float32)
    b.flags.writeable = False
    return b


B = _basis()


def _arm_value(sweep):
    # An observed hold is distinct from lack of tracking support.
    if sweep is None:
        return 0.
    assert math.isfinite(sweep) and sweep >= 0.
    return (sweep-SWEEP_S0)/(sweep+SWEEP_S0)


def _measurement(rgb):
    # Same signed scale calculation as temporal18. Use the two corrected
    # image-side tracks from this single observation, never the screen tracks.
    assert not _sensor.cv2.ocl.useOpenCL()
    seen = _sensor.observe(rgb)
    tail = [None if a is None else float(a['scale']-1.) for a in seen['anchors'][-3:]]
    valid = [v for v in tail if v is not None]
    s = seen['scale_change']
    if s is None:
        assert len(valid) < 2
        q = u = 0.
    else:
        assert len(valid) >= 2 and s == float(np.median(valid)) and math.isfinite(s)
        q = len(valid)/3.
        u = math.tanh(math.log1p(s)/S0)
    sweep, relative = {}, {}
    for side in ('left', 'right'):
        track = seen[side]['relative']
        assert len(track) == 16 and all(v is None or math.isfinite(v) for v in track)
        relative[side] = [None if v is None else float(v) for v in track]
        value = seen[side]['sweep']
        assert (value is None) == all(None in track[j:j+4] for j in range(13))
        sweep[side] = None if value is None else float(value)
    l, r = _arm_value(sweep['left']), _arm_value(sweep['right'])
    return dict(rgb_sha256=sha256(rgb.tobytes()).hexdigest(), sensor_sha256=SENSOR_SHA256,
                tail_changes=tail, scale_change=s, q=q, u=u, sweep_s0=SWEEP_S0,
                sweep=sweep, relative=relative, l=l, r=r, z=[q*u, q*u*u, l, r])


# These bounds are the fixed support band in temporal13/sensor.py::_lateral.
BAND=(.068,.385)
RADIUS=.5

def extent(left,right):
    for side in (left,right):
        if len(side)!=16 or any(v is not None and (type(v) not in (int,float) or
                 not math.isfinite(v) or not BAND[0]<=v<=BAND[1]) for v in side):
            raise ValueError('bad lateral track')
    together=[None if a is None or b is None else min(a,b) for a,b in zip(left,right,strict=True)]
    values=[min(a,b) for a,b in zip(together[:-1],together[1:],strict=True) if a is not None and b is not None]
    if not values:return None,0,[0.,0.]
    peak=max(values)
    phase=math.pi*((peak-BAND[0])/(BAND[1]-BAND[0]))
    return peak,len(values),[RADIUS*math.cos(phase),RADIUS*math.sin(phase)]

def project(z):
    a=np.asarray(z,dtype=np.float32)
    assert a.shape==(6,) and np.isfinite(a).all()
    legacy=np.sum(np.ascontiguousarray(B[:,:4])*a[:4],axis=1,dtype=np.float32)
    if a[4]!=0 or a[5]!=0:
        legacy+=np.sum(np.ascontiguousarray(B[:,4:])*a[4:],axis=1,dtype=np.float32)
    return np.float32(ALPHA*math.sqrt(WIDTH/2.))*legacy

def _signal(rgb):
    m=_measurement(rgb)
    peak,count,extra=extent(m['relative']['left'],m['relative']['right'])
    m.update(outer=peak,outer_windows=count,outer_support=list(BAND),outer_radius=RADIUS)
    m['z'].extend(extra)
    delta=project(m['z'])
    assert delta.shape == (WIDTH,) and delta.dtype == np.float32 and np.isfinite(delta).all()
    m.update(s0=S0, alpha=ALPHA, channels=WIDTH, frequencies=list(FREQUENCIES),
             measurement_sha256=A18_SHA256, basis_sha256=sha256(B.tobytes()).hexdigest(),
             delta=delta.tolist(), delta_sha256=sha256(delta.tobytes()).hexdigest())
    return m, delta


def _layout(grid, starts, length):
    slots = _old._slots(grid)
    assert type(starts) is list and len(starts) == 8
    assert all(type(x) is int and x >= 0 for x in starts)
    assert all(a+slots < b for a,b in zip(starts, starts[1:]))
    cut = starts[-1] + slots
    assert type(length) is int and 0 < cut < length
    return dict(grid=grid, merge_size=MERGE, video_token_id=VID, video_starts=starts,
                video_tokens=8*slots, last_video_index=cut-1, tail_start=cut,
                prefill_tokens=length, shape=[1, length, WIDTH], dtype='torch.float32')


def _record(signal, delta, layout, training, continuation, records):
    """Original and actual B input rows are in prefill then continuation order."""
    assert type(training) is bool and type(continuation) is int and continuation >= 0
    assert not training or continuation == 0
    length = layout['prefill_tokens'] + continuation
    cut = layout['tail_start']
    details = {}
    assert set(records) == set(LAYERS)
    for i in LAYERS:
        raw, actual, replay = records[i]
        assert len(raw) == length * WIDTH * 4
        x = np.frombuffer(raw, dtype='<f4').reshape(length, WIDTH)
        assert np.isfinite(x).all()
        y = x.copy()
        if np.any(delta):
            y[cut:] += delta
        assert np.isfinite(y).all()
        expected = y.tobytes()
        if actual is not None:
            assert actual == expected
            assert actual[:cut*WIDTH*4] == raw[:cut*WIDTH*4]
            if training:
                assert replay == (raw, actual)
            else:
                assert replay is None
        changed = int(np.count_nonzero(y != x))
        details[str(i)] = dict(original_b64=base64.b64encode(raw).decode('ascii'),
            original_sha256=sha256(raw).hexdigest(), injected_sha256=sha256(expected).hexdigest(),
            recompute_original_sha256=sha256(raw).hexdigest() if training else None,
            recompute_injected_sha256=sha256(expected).hexdigest() if training else None,
            changed_elements=changed, rows=length, suffix_rows=length-cut,
            prefill=1, recompute=int(training), continuation=continuation)
    return dict(**signal, **layout, layers=list(LAYERS), by_layer=details, training=training,
                visual_forwards=1, prefix_unchanged=True, hooks_removed=True,
                prefill_calls=len(LAYERS), recompute_calls=len(LAYERS) if training else 0,
                continuation_tokens=continuation, continuation_calls=len(LAYERS)*continuation)


def audit(trace, rgb, grid):
    """CPU-only replay of the complete FP32 adjustment, without a model or adapter."""
    assert type(trace) is dict and trace['grid'] == grid
    assert sha256(A18.read_bytes()).hexdigest() == A18_SHA256
    assert sha256(SENSOR.read_bytes()).hexdigest() == SENSOR_SHA256
    signal, delta = _signal(rgb)
    layout = _layout(grid, trace['video_starts'], trace['prefill_tokens'])
    records = {i: (base64.b64decode(trace['by_layer'][str(i)]['original_b64'], validate=True),
                   None, None) for i in LAYERS}
    expected = _record(signal, delta, layout, trace['training'], trace['continuation_tokens'], records)
    assert json.dumps(trace, sort_keys=True, allow_nan=False) == json.dumps(expected, sort_keys=True, allow_nan=False)
    return True


def _modules(enc):
    import torch
    core = enc._core
    assert enc._model.config.video_token_id == VID and core.visual.spatial_merge_size == MERGE
    assert not core.visual.training and core.rope_deltas is None
    pairs = {}
    for i in LAYERS:
        block = core.language_model.layers[i]
        assert block.layer_type == 'full_attention'
        if core.training:
            assert block.training and block.gradient_checkpointing
        proj = block.self_attn.o_proj
        assert not proj.disable_adapters and not proj.merged and proj.active_adapters == ['default']
        assert 'default' not in proj.lora_variant
        a, b = proj.lora_A['default'], proj.lora_B['default']
        assert a.out_features == b.in_features == WIDTH
        assert a.weight.dtype == b.weight.dtype == torch.float32
        assert a.weight.requires_grad == b.weight.requires_grad == core.training
        pairs[i] = (a, b)
    assert len({id(m) for ab in pairs.values() for m in ab}) == 2*len(LAYERS)
    return pairs


@contextmanager
def inject(enc, rgb, grid=None):
    """Keep hooks installed through backward in training, or through the entire greedy request."""
    import torch

    def grid_list(t):
        rows = t.detach().cpu().tolist() if torch.is_tensor(t) else t
        _old._slots(rows)
        return [rows[0].copy()]

    core = enc._core
    pairs = _modules(enc)
    training = core.training
    supplied = grid_list(grid) if grid is not None else None
    initial = enc._visual_calls
    trace, pending = {}, {}
    captured = {i: [] for i in LAYERS}
    active = False
    continuation = 0
    layout = signal = delta = offset = None
    nonzero = False

    def begin(module, args, kw):
        nonlocal layout, signal, delta, offset, nonzero, active, continuation
        assert module is core and not active and not pending and kw.get('pixel_values') is None
        ids = kw['input_ids']
        assert ids.ndim == 2 and ids.shape[0] == 1 and ids.dtype == torch.long
        if layout is None:
            assert kw.get('past_key_values') is None and kw.get('pixel_values_videos') is not None
            rows = grid_list(kw['video_grid_thw'])
            assert supplied is None or supplied == rows
            # Only the visual placeholder mask is read, never text content.
            mask = (ids[0] == VID).detach().cpu().numpy()
            positions = np.flatnonzero(mask).reshape(8, _old._slots(rows))
            assert np.all(np.diff(positions, axis=1) == 1)
            layout = _layout(rows, positions[:, 0].tolist(), ids.shape[1])
            signal, delta = _signal(rgb)
            nonzero = bool(np.any(delta))
            offset = torch.from_numpy(delta).to(ids.device)
        else:
            assert not training and ids.shape == (1, 1) and kw.get('past_key_values') is not None
            assert kw.get('video_grid_thw') is None and kw.get('pixel_values_videos') is None
            continuation += 1
        active = True

    def end(module, args, output):
        nonlocal active
        assert module is core and active and not pending
        assert all(len(captured[i]) == 1+continuation for i in LAYERS)
        active = False

    def hooks(i):
        def add(module, args, out):
            # Checkpoint replay re-enters the decoder layer, outside the core forward.
            # Hooks remain installed for the same span and identical detached offset.
            assert layout is not None and i not in pending and module is pairs[i][0]
            assert active or training
            assert len(captured[i]) == (continuation if active else 1)
            length = 1 if continuation else layout['prefill_tokens']
            start = 0 if continuation else layout['tail_start']
            assert out.shape == (1, length, WIDTH) and out.dtype == torch.float32
            assert out.device == offset.device and out.requires_grad == training
            if not nonzero:
                adjusted = out
            elif start:
                adjusted = torch.cat((out[:, :start], out[:, start:]+offset), dim=1)
            else:
                adjusted = out + offset
            pending[i] = (out.detach(), adjusted.detach())
            return adjusted

        def receive(module, args):
            assert module is pairs[i][1] and len(args) == 1
            raw, adjusted = pending.pop(i)
            y = args[0]
            assert y.data_ptr() == adjusted.data_ptr() and y.shape == adjusted.shape and y.dtype == raw.dtype
            # No scalar device reads or copies to the host inside a generation step.
            captured[i].append((raw, y.detach()))
        return add, receive

    if not _SERIAL.acquire(blocking=False):
        raise RuntimeError('Overlapping semantic evidence requests')
    try:
        handles = []
        with ExitStack() as cleanup:
            def register(handle, registry):
                handles.append((handle.id, registry))
                cleanup.callback(handle.remove)
            register(core.register_forward_pre_hook(begin, with_kwargs=True), core._forward_pre_hooks)
            register(core.register_forward_hook(end), core._forward_hooks)
            for i, (a,b) in pairs.items():
                add, receive = hooks(i)
                register(a.register_forward_hook(add), a._forward_hooks)
                register(b.register_forward_pre_hook(receive), b._forward_pre_hooks)
            yield trace
        assert all(k not in registry for k,registry in handles)
        assert not active and not pending and layout is not None and enc._visual_calls == initial+1
        assert all(len(events) == 1+continuation+int(training) for events in captured.values())
        # A single bulk transfer covers original A outputs, actual B inputs and any replays.
        packed = torch.cat([tensor for i in LAYERS for event in captured[i] for tensor in event], dim=1)
        host = packed.detach().cpu().numpy().reshape(-1, WIDTH)
        records = {}
        cursor = 0
        for i in LAYERS:
            blocks = []
            for raw, adjusted in captured[i]:
                n = raw.shape[1]
                blocks.append((host[cursor:cursor+n], host[cursor+n:cursor+2*n]))
                cursor += 2*n
            if training:
                replay = tuple(a.tobytes() for a in blocks.pop())
            else:
                replay = None
            original, injected = (np.concatenate(side, axis=0).tobytes() for side in zip(*blocks))
            records[i] = (original, injected, replay)
        assert cursor == len(host)
        trace.update(_record(signal, delta, layout, training, continuation, records))
    finally:
        pending.clear()
        captured.clear()
        _SERIAL.release()
