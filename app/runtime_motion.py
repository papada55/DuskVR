"""Dusk VR: trained 30-action heads, SONIC GPU decoding, local MuJoCo only.

Each request begins from the same warmed standing simulator state. There is
no action clip, action token sequence, video, or trajectory lookup here.
"""
from collections import deque
from pathlib import Path
from time import perf_counter
import hashlib
import json
import math
import threading

import mujoco as mj
import numpy as np
from decoder import Sonic
import torch
from torch import nn

LABELS = {
    1: '浅鞠躬', 2: '前倾致意', 5: '指向回应', 6: '张臂欢迎', 7: '摊手回应',
    9: '举手示意', 10: '欢庆', 12: '挥手回礼', 13: '敬礼', 14: '鼓掌',
    15: '双手挥别', 16: '合掌致谢', 20: '伸手邀握', 21: '招手请近',
    22: '侧身请进', 23: '双手递呈', 24: '双掌下压安抚', 25: '双臂托举鼓励',
    26: '单臂振拳加油', 27: '双臂交替打气', 28: '侧耳倾听', 29: '侧展介绍',
    30: '双臂平展', 31: '高举邀击掌', 32: '双手框景', 33: '双臂画弧',
    34: '低位指引', 35: '双肘外展亮相', 36: '交替摆臂律动', 37: '斜举欢呼',
}
ASSETS = Path(__file__).resolve().parent / 'assets'
HASHES = {
    'decoder_layout.json': '20c9ee7a8454a745593420d8bd80a21037d2756c37de7406a8a094e26bbca00b',
    'start.json': 'fd07e01e467fc841979300c0d8222b3b44f1a74ee1acb88f2be8fee84ff0b233',
    'neutral.pt': '3967d3cad69a785dfcb50789786386858ae2ed90c5f71af68af10ea73a11de82',
    'base.pt': '1e7c1afac5bc0496dbd089c807eec25a23bd753d1f875c1170f330fa135fc071',
    'candidate03.pt': '7a5abffb459780d449cc96543ddd0bd437f071138e2af62e79964dbbac83c94a',
    'candidate04.pt': 'e7110a07473a7d002001b557891c824b40f20da4433225a388e1013e2e7b1478',
    'fit01.pt': 'ee82fc876674da89070077bd728785540f3c51f6d3bf131973a86dc786836414',
    'policy.json': 'f14708f0f1483dc294babd226c157e3c11af30537f4fc1fa4838d034428feb19',
}

# Only these 29 axes of the free-root model are driven by SONIC.
USE = np.r_[0:22, 29:36]
HANDS = np.r_[22:29, 36:43]
UPPER = np.r_[19:29, 36:43]
QJ = USE + 7
VJ = USE + 6
QH = HANDS + 7
VH = HANDS + 6
STATE = mj.mjtState.mjSTATE_INTEGRATION
ACTIVE = 299
WARMUP = 150
RETURN = 76


def _yaw(q):
    return math.atan2(2*(q[3]*q[6]+q[4]*q[5]), 1-2*(q[5]**2+q[6]**2))


def _require(ok, reason):
    if not ok:
        raise RuntimeError(reason)


class _Cancelled(Exception):
    pass


class _Head(nn.Module):
    """Exact trained embeddings and MLP. Slots vary between the extensions."""
    def __init__(self, filename, slots):
        super().__init__()
        self.phase = nn.Embedding(300 if slots else 150, 32)
        if slots:
            self.action = nn.Embedding(slots, 16)
        self.net = nn.Sequential(nn.Linear(52 if slots else 36, 128), nn.GELU(),
                                 nn.Linear(128, 128), nn.GELU(), nn.Linear(128, 64))
        state = torch.load(ASSETS / filename, map_location='cpu', weights_only=True)
        self.load_state_dict(state, strict=True)
        self.requires_grad_(False).eval()

    def forward(self, quat, phase, action=None):
        parts = [quat, self.phase(phase)]
        if action is not None:
            parts.append(self.action(action))
        return self.net(torch.cat(parts, 1))[0].numpy()


class _MotionHeads:
    def __init__(self):
        with torch.random.fork_rng(devices=[]):
            self.standing = _Head('neutral.pt', 0)
            self.base = _Head('base.pt', 11)
            self.wave = _Head('candidate03.pt', 17)
            self.tuned = _Head('candidate04.pt', 20)
            self.extra = _Head('fit01.pt', 38)
        self.indices = torch.arange(300, dtype=torch.long, device='cpu').reshape(-1, 1)

    def __call__(self, root, phase, action):
        # Base and standing networks enforce a positive w. The expansion networks
        # were trained with plain normalized input. Keep that distinction.
        q = torch.from_numpy(root)
        unit = q / q.norm(dim=1, keepdim=True)
        canonical = torch.where(unit[:, :1] < 0, -unit, unit)*5
        idx = self.indices
        if phase < 0:
            return self.standing(canonical, idx[149])
        if action < 12:
            value = self.base(canonical, idx[phase], idx[action])
            if action != 7:
                return value
            # Palms up: maintain thumb-to-hip clearance just at the two passes.
            u = (min(1., (30-phase)/19.) if phase < 50 else
                 min(1., (phase-109)/25., (193-phase)/24.))
            if u <= 0:
                return value
            blend = (.09 if phase < 50 else .21)*u*u*(3-2*u)
            wide = self.tuned(5*nn.functional.normalize(q,dim=1),idx[0],idx[19])
            return (1-blend)*value+blend*wide
        pose = 5 * nn.functional.normalize(q, dim=1)
        wide = self.tuned(pose, idx[0], idx[19]) if action >= 16 else None
        if action >= 20:
            value = .93*self.extra(pose, idx[phase], idx[action]) + .07*wide
        elif action == 16:
            value = (1-.042)*self.tuned(pose, idx[phase], idx[18]) + .042*wide
        else:
            value = self.wave(pose, idx[phase], idx[action]).astype(np.float64)
        # Match the previously verified start, return and arm-clearance blends.
        rising = phase < 149
        u = min(phase, 298-phase) / (30 if rising else 26)
        if u >= 1:
            return value
        v = max(0., (phase-8)/22) if rising else u
        weight = .5-.5*math.cos(math.pi*v)
        cross = (.36 if rising else .12)*math.sin(math.pi*u)**2
        idle = self.standing(canonical, idx[149]).astype(np.float64)
        if rising:
            guide = self.base(canonical, idx[135], idx[6]).astype(np.float64)
        else:
            guide = wide if wide is not None else self.tuned(pose, idx[0], idx[19])
        return (1-cross)*(weight*value + (1-weight)*idle) + cross*guide


class MotionEngine:
    """Single-owner 50 Hz step generator. Consume promptly from a worker.

    The iterator outputs a copy of the pre-step pose and a freshly computed
    quantized token after all four physics substeps pass the safety checks.
    A negative phase denotes a standing step. A cancelled request ends without
    emitting another pose. Only normal exhaustion marks the request complete.
    """
    def __init__(self, scene_path, decoder_path):
        self._gate = threading.Lock()
        for name, digest in HASHES.items():
            _require(hashlib.sha256((ASSETS/name).read_bytes()).hexdigest() == digest,
                     '动作生成文件校验失败 ' + name)
        get = lambda name: json.loads((ASSETS/name).read_text(encoding='utf8'))
        policy = get('policy.json')
        self.ij = np.asarray(policy['mujoco_to_isaaclab'], dtype=np.int64)
        self.mj = np.asarray(policy['isaaclab_to_mujoco'], dtype=np.int64)
        _require(np.array_equal(self.ij[self.mj], np.arange(29)), '关节映射不匹配')
        self.nom, self.scale, self.kp, self.kd = (
            np.asarray(policy[key], dtype=np.float64).reshape(29) for key in
            ('default_angles', 'g1_action_scale', 'kps', 'kds'))
        self.origin = np.asarray(get('start.json'), dtype=np.float64)
        _require(self.origin.shape == (50,) and np.isfinite(self.origin).all(),
                 '初始站姿无效')
        self.ref = _yaw(self.origin)
        self.c, self.s = math.cos(self.ref/2), math.sin(self.ref/2)
        if Path(scene_path).suffix.lower() == '.xml':
            model = mj.MjModel.from_xml_path(str(scene_path))
            model.opt.timestep = .005
        else:
            model = mj.MjModel.from_binary_path(str(scene_path))
        _require(model.nq == 50 and model.nv == 49 and model.nu == 43
                 and model.opt.timestep == .005 and model.jnt_type[0] == 0
                 and np.array_equal(model.jnt_qposadr[model.actuator_trnid[:, 0]],
                                    np.arange(7, 50)), '仿真模型结构不匹配')
        self.model, self.data = model, mj.MjData(model)
        self.heads = _MotionHeads()
        self.decoder = Sonic(decoder_path, get('decoder_layout.json'))
        self._warm_start()

    @staticmethod
    def _stats(action):
        return dict(action=action, frames=0, standing_frames=0, complete=False,
                    returned=False, cancelled=False, failure=None, head_ms=0.,
                    control_ms=0., step_ms=0., min_height=None, max_xy=0.,
                    max_yaw=0., tail_speed=None, rest_deg=None, hand_contacts=0,
                    main_contacts=0, elapsed_ms=0., terminal_ms=None)

    @torch.inference_mode()
    def _warm_start(self):
        d = self.data
        d.qpos[:] = self.origin
        mj.mj_forward(self.model, d)
        self.hist = deque(maxlen=10)
        self.last = np.zeros(29)
        # Warm the CPU kernels without advancing the simulation or saving actions.
        for _ in range(5):
            self.heads(np.array([[1, 0, 0, 0]], dtype=np.float32), -1, 0)
            self.decoder(np.zeros((1, 994), dtype=np.float32))
        self.stats = self._stats(0)
        rest = []
        for k in range(WARMUP):
            if k >= WARMUP-20:
                rest.append(d.qpos[UPPER])
            self._step(-1, 0, lambda: False)
        _require(d.time >= 2 and d.qpos[2] >= .65
                 and 1-2*(d.qpos[4]**2+d.qpos[5]**2) >= .9,
                 '起始站姿未通过就绪检查')
        self._standing = np.empty(mj.mj_stateSize(self.model, STATE), dtype=np.float64)
        mj.mj_getState(self.model, d, self._standing, STATE)
        self._standing_hist = tuple(self.hist)
        self._standing_last = self.last.copy()
        self._rest = np.asarray(rest)
        self.warmup_stats = dict(self.stats)
        self.stats = self._stats(0)

    def _restore(self):
        mj.mj_resetData(self.model, self.data)
        mj.mj_setState(self.model, self.data, self._standing, STATE)
        self.last = self._standing_last.copy()
        self.hist = deque(self._standing_hist, maxlen=10)

    def _check_root(self, q, v):
        xy = math.hypot(q[0]-self.origin[0], q[1]-self.origin[1])
        delta = _yaw(q)-self.ref
        angle = abs(math.degrees(math.atan2(math.sin(delta), math.cos(delta))))
        m = self.stats
        m['max_xy'] = max(m['max_xy'], xy)
        m['max_yaw'] = max(m['max_yaw'], angle)
        height = float(q[2])
        if m['min_height'] is None or height < m['min_height']:
            m['min_height'] = height
        _require(np.isfinite(q).all() and np.isfinite(v).all() and height > .5
                 and xy <= .3 and angle <= 30, '仿真根姿态保护触发')

    @torch.inference_mode()
    def _step(self, phase, action, cancelled):
        start = perf_counter()
        d = self.data
        q, v = d.qpos, d.qvel
        before = q.copy()
        w, x, y, z = q[3:7]
        c, s = self.c, self.s
        root = np.array([[c*w+s*z, c*x+s*y, c*y-s*x, c*z-s*w]], dtype=np.float32)
        _require(np.isfinite(root).all() and np.dot(root[0], root[0]) > 1e-12,
                 '无效根姿态')
        token = np.rint(self.heads(root, phase, action)*16).astype(np.float32)/16
        _require(token.shape == (64,) and np.isfinite(token).all(), '动作编码无效')
        m = self.stats
        m['head_ms'] = max(m['head_ms'], (perf_counter()-start)*1000)
        _require(m['head_ms'] <= 20, '自训生成器超过 20 ms')
        gravity = np.array([2*(w*y-x*z), -2*(w*x+y*z), 2*(x*x+y*y)-1])
        h = (v[3:6].copy(), (q[QJ]-self.nom)[self.ij], v[VJ][self.ij],
             self.last.copy(), gravity)
        self.hist.append(h)
        while len(self.hist) < 10:
            self.hist.append(h)
        obs = np.concatenate([token]+[np.concatenate(b) for b in zip(*self.hist)])
        inp = obs.astype(np.float32)[None, :]
        _require(np.isfinite(inp).all(), '仿真观测无效')
        self.last = self.decoder(inp).reshape(29)
        _require(np.isfinite(self.last).all(), 'SONIC 解码失败')
        target = self.nom + self.scale*self.last[self.mj]
        if cancelled():
            raise _Cancelled()
        m['control_ms'] = max(m['control_ms'], (perf_counter()-start)*1000)
        _require(m['control_ms'] <= 20, '仿真控制计算超过 20 ms')
        for _ in range(4):
            d.ctrl[USE] = self.kp*(target-q[QJ])-self.kd*v[VJ]
            d.ctrl[HANDS] = -2*q[QH]-.08*v[VH]
            mj.mj_step(self.model, d)
            self._check_root(q, v)
            for contact in d.contact:
                i, j = sorted(self.model.geom_bodyid[contact.geom])
                if i > 0:
                    if 25 <= phase < 270:
                        m['main_contacts'] += 1
                    if 21 <= i <= 30 and j >= 35:
                        m['hand_contacts'] += 1
        m['step_ms'] = max(m['step_ms'], (perf_counter()-start)*1000)
        _require(m['step_ms'] <= 25, '单步仿真超过 25 ms')
        return before, token

    def generate(self, action_id, cancelled=lambda: False):
        if type(action_id) is not int or action_id not in LABELS:
            raise ValueError('不支持的社交动作')
        if not self._gate.acquire(blocking=False):
            raise RuntimeError('已有动作正在生成')
        start = perf_counter()
        self.stats = m = self._stats(action_id)
        try:
            self._restore()
            rest = []
            last_heights = deque(maxlen=50)
            for k in range(ACTIVE+RETURN):
                if cancelled():
                    raise _Cancelled()
                phase = k if k < ACTIVE else -1
                if phase >= 0:
                    _require(perf_counter()-start < 6.1, '生成超过 6.1 秒')
                q, token = self._step(phase, action_id, cancelled)
                if cancelled():
                    raise _Cancelled()
                if phase >= 0:
                    delta = perf_counter()-start
                    _require(delta < 6.1 and phase/50 < 6.1, '生成超过 6.1 秒')
                    if phase == ACTIVE-1:
                        m['terminal_ms'] = delta*1000
                    m['frames'] += 1
                else:
                    m['standing_frames'] += 1
                    last_heights.append(float(q[2]))
                    if k >= ACTIVE+RETURN-20:
                        rest.append(q[UPPER])
                yield phase, q, token
            m['tail_speed'] = float(np.linalg.norm(self.data.qvel[:3]))
            m['rest_deg'] = float(np.rad2deg(np.sqrt(np.mean((np.asarray(rest)-self._rest)**2))))
            m['returned'] = (m['standing_frames'] == RETURN and min(last_heights) > .65
                             and m['tail_speed'] < .05 and m['rest_deg'] <= 6)
            _require(m['returned'], '仿真角色尚未回稳')
            m['complete'] = m['frames'] == ACTIVE
        except (_Cancelled, GeneratorExit):
            m['cancelled'] = True
            return
        except Exception as exc:
            m['failure'] = str(exc)
            raise
        finally:
            m['elapsed_ms'] = (perf_counter()-start)*1000
            try:
                self._restore()
            finally:
                self._gate.release()
