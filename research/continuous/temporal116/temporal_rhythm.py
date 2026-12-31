"""One observation, two image sides, no learned parameters or model I/O.

The caller validates timestamps with the frozen rhythm88.measure first.
Only the original RGB and the anchors already measured by T13 are accepted.
This is a separate candidate representation, never an input to the T88 baseline.
"""
from hashlib import sha256
import json
import math

import cv2
import numpy as np


WIDTH = 96
_SIZE = 128
_N = 16
_STRIDE = 3
_NOISE = 8.
_RANGE = 40.
_AREA = .0015
_PROMINENCE = .24
_MASS = .35
_FB = 1.25
_LK = dict(winSize=(11, 11), maxLevel=2,
           criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, .025),
           flags=cv2.OPTFLOW_USE_INITIAL_FLOW, minEigThreshold=1.e-4)


def settings():
    """Plain JSON values for preregistration. All pixel units below use the 128 grid."""
    return dict(version='body-rhythm-v1', width=WIDTH, dtype='float64', bounds=[-1., 1.],
                frames=_N, sample_hz=10, span_s=1.5, input='contiguous uint8 RGB 384x384',
                anchors='temporal13.sensor.observe, same request', origin_rgb_px=[192., 99.84],
                scale_interval_open=[.6, 1.5], min_band_support=4, grid=_SIZE,
                resampling='INTER_AREA then INTER_LINEAR, spatial only',
                crop_rows=[8, 76], left_columns=[20, 60], right_columns=[68, 108],
                horizontal_ramp=[4., 11., 27., 44.], vertical_ramp=[8., 15., 58., 76.],
                noise_floor=_NOISE, range_floor=_RANGE, area_floor=_AREA,
                lk=dict(window=list(_LK['winSize']), levels=_LK['maxLevel'], iterations=20,
                        eps=.025, min_eigenvalue=_LK['minEigThreshold'], forward_backward_px=_FB,
                        step=_STRIDE, border_px=6., mass_floor=_MASS, speed_floor_px=2.,
                        vertical_scale_px=3., max_flow_px=24.),
                pair_floor=_PROMINENCE, pair_exponent=6, time_quantile=.90,
                time_floor=.12, coherence_floor=.04, max_band_points=64,
                missing='zero evidence, no comparisons or integration across anchor gaps',
                layout=['end_left[15]', 'end_right[15]', 'up_left[15]', 'up_right[15]',
                        'step[15]', 'lag[15]', 'pair_spacing', 'later_peak', 'pair_prominence',
                        'vertical_coherence', 'motion_center', 'motion_completion'])


def _validated(frames, anchors):
    if not (isinstance(frames, np.ndarray) and frames.dtype == np.uint8
            and frames.shape == (_N, 384, 384, 3) and frames.flags.c_contiguous):
        raise ValueError('expected contiguous uint8[16,384,384,3]')
    if not isinstance(anchors, (list, tuple)) or len(anchors) != _N:
        raise ValueError('expected 16 T13 anchor observations')
    valid = np.zeros(_N, dtype=bool)
    for j, a in enumerate(anchors):
        if a is None:
            continue
        if not isinstance(a, dict) or set(a) != {'dx', 'dy', 'scale', 'support'}:
            raise ValueError('anchor schema')
        xy = (a['dx'], a['dy'], a['scale'])
        if (not all(type(v) in (float, int) and math.isfinite(v) for v in xy)
                or not .6 < a['scale'] < 1.5 or max(abs(a['dx']), abs(a['dy'])) > 768):
            raise ValueError('invalid anchor transform')
        s = a['support']
        if not (isinstance(s, list) and len(s) == 2 and all(type(v) is int and 0 <= v <= 64 for v in s)):
            raise ValueError('invalid two-band support')
        if j == 0 and xy != (0., 0., 1.):
            raise ValueError('anchor 0 must use the first frame as reference')
        valid[j] = min(s) >= 4
    if anchors[0] is None and any(a is not None for a in anchors):
        raise ValueError('T13 cannot track without a reference frame')
    return valid


def _runs(valid):
    start = None
    for i, ok in enumerate([*valid, False]):
        if ok and start is None:
            start = i
        if not ok and start is not None:
            yield start, i
            start = None


def _grid():
    # Mirrors in screen space, not an anatomical left/right assignment.
    y, r = np.mgrid[8:76, 4:44].astype(np.float32)
    x = np.stack((63. - r, 64. + r))
    xy = np.stack((x, np.broadcast_to(y, x.shape)), axis=-1)
    # De-emphasize central torso, legs and background without a color model.
    wx = np.clip((r - 4.) / 7., 0., 1.) * np.clip((44. - r) / 17., 0., 1.)
    wy = np.clip((y - 8.) / 7., 0., 1.) * np.clip((76. - y) / 18., 0., 1.)
    return xy, wx * wy


def _window(frame, a, xy):
    # Grid pixel x corresponds to RGB pixel 3*(x+.5)-.5.
    pivot = np.array([(192. + .5)/3. - .5, (99.84 + .5)/3. - .5], np.float32)
    delta = np.array([a['dx'], a['dy']], np.float32)/3.
    src = np.ascontiguousarray(pivot + delta + a['scale'] * (xy - pivot), dtype=np.float32)
    valid = ((src >= 0.) & (src < _SIZE - 1.)).all(-1)
    im = cv2.resize(frame, (_SIZE, _SIZE), interpolation=cv2.INTER_AREA)
    rect = cv2.remap(im, src.reshape(-1, src.shape[2], 2), None, cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_CONSTANT)
    rect = rect.reshape(*valid.shape, 3).astype(np.float32)
    # Out-of-bounds pixels never enter a comparison, even for one frame.
    return rect, valid, cv2.cvtColor(im, cv2.COLOR_RGB2GRAY), src


def _flow(first, second, weight, change, next_scale):
    """Signed movement after compensating for the estimated body transform.

    Points start in the two raw views. Anchor transport gives the initial
    guess and the expected position of a point fixed to the moving torso.
    No temporal extrapolation, search over action names or expected peak times.
    """
    _, _, im0, map0 = first
    _, _, im1, map1 = second
    grid = (slice(None), slice(1, None, _STRIDE), slice(1, None, _STRIDE))
    p, q = (np.ascontiguousarray(m[grid].reshape(-1, 1, 2)) for m in (map0, map1))
    w = (weight * change)[grid].reshape(-1).astype(np.float64)
    side = np.repeat([0, 1], len(w)//2)
    speed = np.zeros(2, np.float64)
    mass = np.zeros(2, np.float64)
    count = np.zeros(2, np.int64)

    def inside(pts):
        return ((pts >= 6.) & (pts < _SIZE - 6.)).all(axis=(1, 2))

    eligible = (w > 0.) & inside(p) & inside(q)
    if not eligible.any():
        return speed, mass, count
    p, q, w, side = (a[eligible] for a in (p, q, w, side))
    dst, ok, _ = cv2.calcOpticalFlowPyrLK(im0, im1, p, q.copy(), **_LK)
    good = (ok[:, 0] != 0) & inside(dst)
    if not good.any():
        return speed, mass, count
    p, q, dst, w, side = (a[good] for a in (p, q, dst, w, side))
    back, rev, _ = cv2.calcOpticalFlowPyrLK(im1, im0, dst, p.copy(), **_LK)
    err = np.linalg.norm((back - p)[:, 0], axis=1)
    diff = (dst - q)[:, 0].astype(np.float64) / next_scale
    mag2 = (diff * diff).sum(1)
    keep = (rev[:, 0] != 0) & (err < _FB) & (mag2 < 24.**2)
    err, diff, mag2, w, side = (a[keep] for a in (err, diff, mag2, w, side))
    # Changing edges with reversible motion carry more weight than tiny
    # residuals from breathing or sampling. Positive means moving up.
    w *= (1. - (err/_FB)**2)**2 * mag2 / (mag2 + 2.**2)
    dy = -diff[:, 1] / np.sqrt(3.**2 + diff[:, 1]**2)
    for s in range(2):
        ix = (side == s) & (w > 0.)
        count[s] = ix.sum()
        mass[s] = w[ix].sum()
        speed[s] = (w[ix] * dy[ix]).sum() / (mass[s] + _MASS)
    return speed, mass, count


def _repeat(up, usable):
    # The common signed component is zero for opposing or unilateral motion.
    common = np.maximum(up, 0.).min(1) - np.maximum(-up, 0.).min(1)
    mass = spacing = later = strength = 0.
    for lo, hi in _runs(usable):
        if hi - lo < 4:
            continue
        h = np.r_[0., np.cumsum(common[lo:hi])]
        a, b = np.triu_indices(len(h) - 2, k=2)
        a, b = a+1, b+1
        j = np.arange(len(h))
        between = np.where((j > a[:, None]) & (j < b[:, None]), h, np.inf).min(1)
        left = np.minimum.accumulate(h)[a-1]
        right = np.minimum.accumulate(h[::-1])[::-1][b+1]
        first = h[a] - np.maximum(left, between)
        second = h[b] - np.maximum(right, between)
        evidence = np.maximum(0., np.minimum(first, second))
        # Soft pool over all pairs. No hard peak selection or class thresholds.
        weights = evidence**6
        mass += float(weights.sum())
        strength = max(strength, float(evidence.max()))
        spacing += float((weights * ((b - a)/15.)).sum())
        later += float((weights * ((lo + b)/15.)).sum())
    total = mass + _PROMINENCE**6
    peak = strength / (strength + _PROMINENCE)
    return (spacing/total, later/total, peak), dict(
        support=mass/total, strength=peak, excursion=strength,
        spacing_fraction=spacing/mass if mass else None, later_fraction=later/mass if mass else None)


def _timing(steps):
    e = steps**2
    total = float(e.sum())
    if total == 0.:
        return (0., 0.), dict(support=0., center_fraction=None, completion_fraction=None)
    center = float((e * ((np.arange(15)+.5)/15.)).sum()/total)
    # Use the observed interval endpoint. No estimate inside a missing interval.
    j = int(np.searchsorted(np.cumsum(e), .90*total))
    end = (j+1)/15.
    support = total/(total+.12**2)
    return (center*support, end*support), dict(
        support=support, center_fraction=center, completion_fraction=end)


def aligned(frames, anchors):
    """Return a C-contiguous float64[96] and JSON evidence; never mutate caller data."""
    valid = _validated(frames, anchors)
    xy, taper = _grid()
    windows = [_window(frames[i], anchors[i], xy) if valid[i] else None for i in range(_N)]
    dist = np.zeros((_N, _N, 2), np.float64)
    available = np.zeros((_N, _N), bool)
    up, flow_mass = (np.zeros((15, 2), np.float64) for _ in range(2))
    tracks = np.zeros((15, 2), np.int64)
    coverage = []
    for lo, hi in _runs(valid):
        block = windows[lo:hi]
        support = np.logical_and.reduce([z[1] for z in block])
        weight = support * taper
        coverage.append(dict(start=lo, stop=hi, fraction=(weight.sum((1, 2), dtype=np.float64)
                        / taper.sum(dtype=np.float64)).tolist()))
        if hi - lo < 2 or not weight.any():
            continue
        pixels = np.stack([z[0] for z in block])
        swing = (pixels.max(0) - pixels.min(0)).max(-1)
        denom = np.maximum(swing, _RANGE) - _NOISE
        for t in range(hi - lo - 1):
            i = lo + t
            d = np.abs(pixels[t+1:] - pixels[t]).max(-1)
            d = np.maximum(d-_NOISE, 0.) / denom
            dist[i, i+1:hi] = ((d*d)*weight).sum((2, 3), dtype=np.float64)
            available[i, i+1:hi] = True
            up[i], flow_mass[i], tracks[i] = _flow(
                block[t], block[t+1], weight, d[0], anchors[i+1]['scale'])
    peak = float(dist.max())
    scale = peak + _AREA*_SIZE**2
    dist /= scale
    end = dist[:-1, -1]
    idx = np.arange(15)
    steps = dist[idx, idx+1].mean(1)
    # Unsupported lags contribute no evidence. Use the full nominal denominator
    # so a single supported interval cannot stand in for an entire observation.
    lag = np.array([np.diagonal(dist, offset=k, axis1=0, axis2=1).mean()
                    for k in range(1, 16)], np.float64)
    usable = available[idx, idx+1] & (tracks > 0).all(1)
    pair, repeat = _repeat(up, usable)
    timing, activity = _timing(steps)
    coherence = float(2.*(up[:, 0]*up[:, 1]).sum() / ((up*up).sum()+.04**2))
    result = np.ascontiguousarray(np.concatenate((end.T.ravel(), up.T.ravel(), steps, lag,
                                                 pair, [coherence], timing)), dtype=np.float64)
    if result.shape != (WIDTH,) or not np.isfinite(result).all() or float(np.abs(result).max()) > 1.:
        raise ValueError('invalid aligned measurements')
    diag = dict(width=WIDTH, frames=_N, span_s=1.5, vector_sha256=sha256(result.tobytes()).hexdigest(),
                anchors_sha256=sha256(json.dumps(anchors, sort_keys=True, separators=(',', ':'),
                                                allow_nan=False).encode('ascii')).hexdigest(),
                valid_anchors=valid.tolist(), crops=coverage, all_anchors_valid=bool(valid.all()),
                has_comparisons=bool(available.any()), has_motion_evidence=bool(peak > 0.),
                available_steps=available[idx, idx+1].tolist(), available_end=available[:-1, -1].tolist(),
                lag_pairs=[int(np.diagonal(available, offset=k).sum()) for k in range(1, 16)],
                tracks=tracks.tolist(), flow_mass=flow_mass.tolist(), bilateral_steps=usable.tolist(),
                change_support=peak/scale, vertical_coherence=coherence,
                repeated_excursion=repeat, motion_time=activity)
    return result, diag
