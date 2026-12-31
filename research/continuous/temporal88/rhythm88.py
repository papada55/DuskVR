"""Within-observation two-sided motion and cadence, for a centered fixed camera.

No model, rendering metadata, pose landmarks, tables of gestures, family
decisions, I/O, clock, stored trajectories, or state from another request.
Only the timestamps and RGB visible at the decision instant are accepted.
"""
from hashlib import sha256

import cv2
import numpy as np


WIDTH = 96
_SIZE = 128
_NOISE = 8.
_RANGE = 40.
_ACTIVITY = .0015
_VERTICAL = .0003
_SPEED = .04
_PROMINENCE = .12


def settings():
    """JSON-compatible contract for the outer protocol."""
    return dict(width=WIDTH, dtype='float64', frames=16, size=384, color='RGB uint8',
                time_unit='seconds', sample_hz=10, decision_time=1.5, tolerance=1e-10,
                resample='CPU INTER_AREA', grid=_SIZE, crop_rows=[8,84],
                columns_image_left=[20,60], columns_image_right=[68,108],
                channel_reduction='max absolute temporal change', noise_floor=_NOISE,
                min_range=_RANGE, area_floor=_ACTIVITY, novelty_floor=_VERTICAL,
                speed_floor=_SPEED, pair_soft_floor=_PROMINENCE, pair_exponent=6,
                time_quantile=.90, bounds=[-1.,1.], layout=[
                    'end_left[15]', 'end_right[15]', 'up_left[15]', 'up_right[15]',
                    'step[15]', 'lag[15]', 'pair_spacing', 'later_peak', 'pair_prominence',
                    'vertical_coherence', 'motion_center', 'motion_completion'])


def _history(rgb, times):
    if not (isinstance(rgb,np.ndarray) and rgb.shape==(16,384,384,3)
            and rgb.dtype==np.uint8 and rgb.flags.c_contiguous):
        raise ValueError('expected contiguous RGB uint8[16,384,384,3]')
    if not (isinstance(times,np.ndarray) and times.shape==(16,) and times.dtype==np.float64
            and np.isfinite(times).all() and np.allclose(times,np.arange(16)/10.,rtol=0.,atol=1e-10)):
        raise ValueError('expected float64[16] timestamps in seconds, 0..1.5 at 10 Hz')
    # Half-open, symmetric upper-body windows. Keep screen sides separate.
    view = np.stack([cv2.resize(frame,(_SIZE,_SIZE),interpolation=cv2.INTER_AREA)
                     for frame in rgb])
    return np.stack((view[:,8:84,20:60],view[:,8:84,68:108]),axis=1).astype(np.float32)


def _change(pixels):
    """Pair dissimilarity and moving vertical support, all computed within the 16 frames."""
    swing = (pixels.max(0)-pixels.min(0)).max(-1)
    denom = np.maximum(swing,_RANGE)-_NOISE
    dist = np.zeros((16,16,2),dtype=np.float64)
    novelty = np.zeros(pixels.shape[:-1],dtype=np.float64)
    for i in range(15):
        # Per-pixel range normalization suppresses garment contrast. A pixel
        # that never changes contributes exactly zero in every feature.
        diff = np.abs(pixels[i+1:]-pixels[i]).max(-1)
        diff = np.maximum(diff-_NOISE,0.) / denom
        diff *= diff
        mass = diff.sum((2,3),dtype=np.float64)
        dist[i,i+1:] = mass
        dist[i+1:,i] = mass
        novelty[i] += diff.sum(0,dtype=np.float64)
        novelty[i+1:] += diff
    # A common scale preserves weak/strong side asymmetry. No global statistics.
    peak = float(dist.max())
    scale = peak + _ACTIVITY*_SIZE**2
    dist /= scale
    # De-emphasize pixels with a time-independent mismatch. This estimates
    # a vertical motion centroid, not wrist or finger coordinates.
    novelty /= 15.
    novelty -= novelty.min(0)
    rows = np.square(novelty).sum(-1)
    y = np.arange(rows.shape[-1],dtype=np.float64)/_SIZE
    total = rows.sum(0)
    center = (total*y).sum(1)/np.maximum(total.sum(1),1e-12)
    motion = (rows*(center[:,None]-y)).sum(-1)
    height = motion/(rows.sum(-1)+_VERTICAL*_SIZE**2)
    # Positive velocity means a rise. The common normalization never
    # amplifies a vanishing excursion to a unit-amplitude trace.
    velocity = np.diff(height,axis=0)
    velocity /= max(float(np.abs(velocity).max()),_SPEED)
    return dist, velocity, peak/scale


def _repeat(end_distance, t):
    """Continuously pool all pairs of internal crests with an intervening valley.

    Two-sided simultaneous excursions receive the smaller side's evidence.
    Neither exact arrival frames nor intervals are assumed. Include a soft
    null mass for an absent/weak pair. No peak or cadence class is selected.
    """
    d = end_distance.min(1)
    a,b = np.triu_indices(len(t)-2,k=2)
    a,b = a+1,b+1
    left = np.minimum.accumulate(d)
    right = np.minimum.accumulate(d[::-1])[::-1]
    # Minimum of d[a+1:b] for every distinct pair (a,b) with b >= a+2.
    ids = np.arange(len(t))
    valley = np.where((ids>a[:,None]) & (ids<b[:,None]),d,np.inf).min(1)
    first = d[a]-np.maximum(left[a-1],valley)
    second = d[b]-np.maximum(valley,right[b+1])
    prominence = np.maximum(0.,np.minimum(first,second))
    weight = prominence**6
    mass = float(weight.sum())
    normalizer = mass+_PROMINENCE**6
    spacing = float((weight*(t[b]-t[a])).sum())
    later = float((weight*t[b]).sum())
    strength = float(prominence.max())
    pair = (spacing/normalizer,later/normalizer,strength)
    return pair, dict(strength=strength, support=mass/normalizer,
                      spacing_fraction=spacing/mass if mass else None,
                      later_fraction=later/mass if mass else None)


def _timing(steps, t):
    """Activity-weighted time and 90% completion with a soft no-motion state."""
    energy = steps**2
    total = float(energy.sum())
    if total==0.:
        return (0.,0.), dict(support=0.,center_fraction=None,completion_fraction=None)
    cumulative = np.cumsum(energy)
    j = min(int(np.searchsorted(cumulative,.90*total)),len(steps)-1)
    prev = float(cumulative[j-1]) if j else 0.
    fraction = (.90*total-prev)/float(energy[j])
    completion = float(t[j]+fraction*(t[j+1]-t[j]))
    center = float((energy*(t[:-1]+t[1:])*.5).sum()/total)
    support = total/(total+_PROMINENCE**2)
    return (center*support,completion*support), dict(support=support,
                center_fraction=center,completion_fraction=completion)


def measure(rgb,times):
    """Return a contiguous float64[96] vector and scalar JSON audit evidence.

    The caller includes this call inside the same request and timing boundary
    as the other motion measurements. There are no model or label arguments.
    """
    pixels = _history(rgb,times)
    span = float(times[-1]-times[0])
    t = (times-times[0])/span
    dist,v,support = _change(pixels)
    end = dist[:,-1]
    i = np.arange(15)
    steps = dist[i,i+1].mean(1)
    # Mean mismatch for every observable positive lag, including both sides.
    lag = np.array([np.diagonal(dist,offset=h,axis1=0,axis2=1).mean()
                    for h in range(1,16)],dtype=np.float64)
    pair,repeat = _repeat(end,t)
    duration,activity = _timing(steps,t)
    coherence = float(2.*(v[:,0]*v[:,1]).sum() / ((v*v).sum()+_SPEED**2))
    result = np.ascontiguousarray(np.concatenate((end[:-1].T.ravel(),v.T.ravel(),
                                                 steps,lag,pair,[coherence],duration)),dtype=np.float64)
    if result.shape!=(WIDTH,) or not np.isfinite(result).all() or float(np.abs(result).max())>1.:
        raise ValueError('invalid rhythm evidence')
    diag = dict(width=WIDTH,frames=16,span_s=span,vector_sha256=sha256(result.tobytes()).hexdigest(),
                change_support=support,vertical_coherence=coherence,
                repeated_excursion=repeat, motion_time=activity)
    return result, diag


def extract(rgb,times):
    """Vector-only interface. Use either extract or measure once per request."""
    return measure(rgb,times)[0]
