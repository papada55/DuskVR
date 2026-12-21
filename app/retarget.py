"""One causal SOMA77 upper-body stream per independently simulated response.

The browser consumes global bind-space rotations (xyzw) for the rig's mobile
joints, followed by a single root-height offset. Limbs use the live segment
direction and a twist reference relative to the initial sensor orientation.
"""
import math

import numpy as np

# BEGIN RIG
MOBILE = (0, 1, 2, 3, 4, 6, 12, 13, 14, 40, 41, 42, 67, 68, 69, 72, 73, 74)
BIND_DIR = (
    (0.6247880264673226, -0.7797100052121877, 0.04113672027615486),  # LeftArm
    (0.6974167294920938, -0.579083348645173, 0.42222314094142765),  # LeftForeArm
    (0.45416628893845484, -0.7507645180427, 0.4796724095046372),  # LeftHand
    (-0.6225310954767984, -0.7815985870352635, 0.0394801710854563),  # RightArm
    (-0.6980908098658467, -0.5775321671742145, 0.42323258033840133),  # RightForeArm
    (-0.45412623227347854, -0.7511711888519365, 0.4790732827030361),  # RightHand
)
# END RIG

_STRIDE = len(MOBILE) * 4 + 1
_TORSO_GAINS = (0.4, 0.77, 1.0, 0.95, 0.85)
_IDENTITY = (0., 0., 0., 1.)


def _unit(x, y, z):
    r = math.sqrt(x*x + y*y + z*z)
    if not math.isfinite(r) or r < 1e-10:
        raise ValueError("Invalid segment direction")
    return x/r, y/r, z/r


def _swing(a, b):
    """Shortest swing from a to b, with a deterministic axis at a half turn."""
    ax, ay, az = a
    bx, by, bz = b
    x, y, z = ay*bz-az*by, az*bx-ax*bz, ax*by-ay*bx
    w = 1. + ax*bx + ay*by + az*bz
    norm = math.sqrt(x*x+y*y+z*z+w*w)
    if norm < 1e-10:
        axis = _unit(0., az, -ay) if abs(ax) < 0.8 else _unit(-az, 0., ax)
        return (*axis, 0.)
    return x/norm, y/norm, z/norm, w/norm


def _mul(a, b):
    x, y, z, w = a
    i, j, k, s = b
    return (w*i+x*s+y*k-z*j, w*j+y*s+z*i-x*k,
            w*k+z*s+x*j-y*i, w*s-x*i-y*j-z*k)


def _inv(a):
    x, y, z, w = a
    return -x, -y, -z, w


def _rotate(q, vec):
    x, y, z, w = q
    a, b, c = vec
    u, v, t = 2*(y*c-z*b), 2*(z*a-x*c), 2*(x*b-y*a)
    return a+w*u+y*t-z*v, b+w*v+z*u-x*t, c+w*t+x*v-y*u


def _spine(q):
    x, y, z, w = q
    if w < 0:
        x, y, z, w = -x, -y, -z, -w
    s = math.sqrt(x*x+y*y+z*z)
    if s < 1e-10:
        return [_IDENTITY]*len(_TORSO_GAINS)
    half_angle = math.atan2(s, w)
    out = []
    for gain in _TORSO_GAINS:
        value = gain*half_angle
        f = math.sin(value)/s
        out.append((x*f, y*f, z*f, math.cos(value)))
    return out


_REST = tuple(
    _swing(direction, _unit(*aim))
    for direction, aim in zip(BIND_DIR, (
        (.17, -1., -.08), (.08, -1., .24), (.06, -1., .10),
        (-.17, -1., -.08), (-.08, -1., .24), (-.06, -1., .10),
    ))
)


class _Mapper:
    """Bound to one stream. Only the calibration and previous output persist."""

    def __init__(self):
        self._reference = None
        self._previous = None

    def frame(self, rotations, directions):
        if self._reference is None:
            self._reference = (_inv(rotations[0]),) + tuple(
                _mul(_inv(q), neutral) for q, neutral in zip(rotations[1:], _REST)
            )

        # Hips, legs and root offset stay fixed. The standing mesh supplies support.
        values = [_IDENTITY] + _spine(_mul(rotations[0], self._reference[0]))
        for i, aim in enumerate(directions):
            ref = _mul(rotations[i+1], self._reference[i+1])
            correction = _swing(_rotate(ref, BIND_DIR[i]), aim)
            values.append(_mul(correction, ref))
        quats = np.asarray(values, dtype=np.float64)

        # Causal nlerp at 50 Hz. Choose the same hemisphere even when the
        # source representation changes sign, then average with one past output.
        if self._previous is not None:
            dots = (quats*self._previous).sum(axis=1)
            quats[dots < 0.] *= -1.
            quats = 0.62*quats + 0.38*self._previous
        norms = np.sqrt((quats*quats).sum(axis=1))
        if not np.isfinite(norms).all() or np.any(norms < 1e-9):
            raise ValueError("Invalid SOMA77 bind rotation")
        quats /= norms[:, None]
        self._previous = quats
        frame = np.zeros(_STRIDE, dtype='<f4')
        frame[:48] = quats.ravel()
        frame[51:72:4] = 1.
        return frame


class SomaStream:
    """Create with the engine's MjModel once per response. Call push for each qpos."""

    def __init__(self, model):
        import mujoco as mj
        if model.nq != 50:
            raise ValueError("Expected G1 free root and 43 joints")
        self.model = model
        self.data = mj.MjData(model)
        self._kinematics = mj.mj_kinematics
        self._mapper = _Mapper()
        self._rot = [model.body('torso_link').id]
        self._segments = []
        for side in ('left_', 'right_'):
            def body(bone):
                return model.body(side+bone+'_link').id
            self._rot.extend((body('shoulder_yaw'), body('elbow'), body('wrist_yaw')))
            joints = (body('shoulder_roll'), body('elbow'),
                      body('wrist_yaw'), body('hand_middle_1'))
            self._segments.extend(zip(joints, joints[1:]))

    def push(self, qpos):
        q = np.asarray(qpos, dtype=np.float64)
        if q.shape != (50,) or not np.isfinite(q).all():
            raise ValueError("Expected 50 finite qpos components")
        if abs(q[3:7] @ q[3:7] - 1.) > 1e-3:
            raise ValueError("Invalid root quaternion")
        d = self.data
        d.qpos[:] = q
        # No integration, collision solver, torque or mutation of the engine's state.
        self._kinematics(self.model, d)
        rotations, directions = [], []
        for idx in self._rot:
            # MuJoCo (forward, left, up) -> SOMA (left, up, forward).
            w, x, y, z = d.xquat[idx].tolist()
            rotations.append((y, z, x, w))
        for start, end in self._segments:
            x, y, z = (d.xpos[end] - d.xpos[start]).tolist()
            directions.append(_unit(y, z, x))
        return self._mapper.frame(rotations, directions)
