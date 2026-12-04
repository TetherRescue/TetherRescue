"""지나가던 사람이 익수자를 발견하고, 배를 찾아, 물가에 밀어 띄우는 연출.

화면용 mocap이다. 배의 추력·익수자 물리는 바꾸지 않는다.
연출이 켜진 동안만 배 자세를 붙잡고, 끝나면 그 자리(물가)에서 기존 항해를 시작한다.
동작은 네 박자로 나눈다. 걸음, 발견(가리키기), 배로 달리기, 밀어 띄우기. 끝나면 옆으로 비켜 배를 배웅한다.

2026-12-02 태수: 몸을 물놀이 사람들(bathers.py, 가영)과 같은 골격으로 바꿨다.
  예전에는 다리가 몸통에 붙어 움직이지 않아 미끄러지듯 이동했고, 팔은 옆으로 벌린 채였고,
  upright_quat 의 lean 이 실제로는 뒤로 젖혀서 달리기·밀기 때 몸이 뒤로 누웠다.
  이제 걸음·달리기·밀기는 지나간 거리로 다리를 움직여(보폭 고정) 발이 미끄러지지 않고,
  낮은 발이 늘 땅에 닿게 골반 높이를 정한다. 밀고 난 뒤 10 m 를 1.8 초에 미끄러지던 '비켜서기'는
  물가에서 옆으로 한두 걸음 비켜서 손을 흔드는 동작으로 바꿨다.
"""

import math

import numpy as np

from sim import config
from sim.world.bathers import SEGMENTS, _qrot, skeleton, solve, upright


_LABELS = {
    'walk': '1/4  WALK along the shore',
    'spot': '2/4  SPOT the person in the water',
    'seek': '3/4  RUN to the boat',
    'push': '4/4  PUSH the boat into the water',
    'aside': 'DONE  boat is afloat',
}
_SHIRT = (1.0, .82, .08, 1)   # 발견자만 노란 옷. 몸 형상은 익수자와 같다.
_TROUSERS = (0.10, 0.14, 0.20, 1)
_SKIN = (0.72, 0.48, 0.32, 1)
_SHOES = (0.055, 0.065, 0.075, 1)
_NAME = 'shore_caller'

# 걸음새: 다리 흔드는 각(rad), 한 주기(왼발·오른발 한 번씩)에 나아가는 거리 [m].
#   다리 길이 약 0.65 m 에서 흔드는 각 a 면 한 주기에 약 4·0.65·sin(a) 를 간다.
WALK = dict(swing=.38, stride=1.0, knee=.5, arm=.3, elbow=.35, lean=.06, bounce=.02)
RUN = dict(swing=.62, stride=1.75, knee=1.25, arm=.75, elbow=1.45, lean=.28, bounce=.06)
PUSH = dict(swing=.34, stride=.85, knee=.6, arm=0.0, elbow=.3, lean=.62, bounce=.015)
WALK_SPEED = 1.35       # 걷는 속도 [m/s]. 대기 시간을 늘려도 이 속도로 더 먼 곳에서 걸어온다
WALK_STOP = .8          # 걸음을 멈추는 데 드는 시간 [s]
PUSH_SPEED = 1.7        # 배를 미는 속도 [m/s]
ASIDE_STEP = 1.4        # 밀고 난 뒤 옆으로 비켜서는 거리 [m]
HOP_DROP = .5           # 이 높이 [m] 넘게 땅이 꺼지면 걸어 내려가지 않고 뛰어내린다


def _smooth(u):
    u = float(np.clip(u, 0.0, 1.0))
    return u * u * (3.0 - 2.0 * u)


def _wrap(angle):
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def _mix_angle(a, b, u):
    return a + _wrap(b - a) * u


def _yaw_quat(yaw):
    return np.array([math.cos(yaw / 2.0), 0.0, 0.0, math.sin(yaw / 2.0)])


def _yaw_of(quat):
    w, x, y, z = quat
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def _toward(src, dst):
    return math.atan2(dst[1] - src[1], dst[0] - src[0])


def _travel(t, duration, ramp_in, ramp_out):
    """사다리꼴 속도로 움직일 때 (간 거리 비율 0~1, 지금 속도 / 최고 속도)."""
    t = float(np.clip(t, 0.0, duration))
    ramp_in, ramp_out = min(ramp_in, duration / 2), min(ramp_out, duration / 2)
    peak = 1.0 / (duration - ramp_in / 2 - ramp_out / 2)
    if ramp_in > 0 and t < ramp_in:
        return peak * t * t / (2 * ramp_in), t / ramp_in
    done = peak * ramp_in / 2
    if t <= duration - ramp_out:
        return done + peak * (t - ramp_in), 1.0
    left = duration - t
    return 1.0 - peak * left * left / (2 * ramp_out), left / ramp_out


def _beat(name, duration, p0, p1, yaw0, yaw1, ramp=(0.0, 0.0), hop=None):
    return dict(name=name, duration=float(duration),
                p0=np.asarray(p0, dtype=float), p1=np.asarray(p1, dtype=float),
                yaw0=float(yaw0), yaw1=float(yaw1), ramp=tuple(float(r) for r in ramp), hop=hop)


def _float_z():
    draft = config.Expect.DRAFT or 0.0
    return config.WaterParams.SURFACE_Z + config.Hull.HEIGHT / 2 - draft


def _beach_z(x, tide):
    """월미도 모래 경사 윗면 높이. 위 끝보다 육지 쪽은 해변 위 높이로 둔다."""
    cfg = config.Wolmido
    local = float(x) - cfg.WALL_FACE_X
    (top_x, top_z), (toe_x, toe_z) = cfg.BEACH_TOP, cfg.BEACH_TOE
    if local >= top_x:
        z = top_z
    elif local <= toe_x:
        z = toe_z
    else:
        z = top_z + (local - top_x) / (toe_x - top_x) * (toe_z - top_z)
    return z + tide


def _gait(style, phase, amount):
    """걷기·달리기·밀기 팔다리. phase 는 걸음 주기 [rad], amount 0~1 은 흔드는 크기(멈추면 0)."""
    arms, legs = {}, {}
    for side, off in (('l', 0.0), ('r', math.pi)):
        p = phase + off
        a = style['swing'] * amount * math.sin(p)
        # 앞으로 나가는 다리는 무릎을 굽혀 든다. 몸을 숙인 만큼 다리를 앞으로 당겨 발이 몸 밑에 오게 한다.
        knee = .1 + style['knee'] * amount * max(0.0, math.sin(p - .9))
        legs[side] = (math.cos(a + style['lean'] * .8), .08, math.sin(a + style['lean'] * .8), knee)
        s = -style['arm'] * amount * math.sin(p)
        arms[side] = (-math.cos(s), .22, math.sin(s) + .1 * style['elbow'], style['elbow'])
    return arms, legs


_STAND_LEGS = {'l': (1.0, .1, .02, .1), 'r': (1.0, .1, .02, .1)}
_REST_ARMS = {'l': (-1.0, .25, .12, .3), 'r': (-1.0, .25, .12, .3)}


class _Route:
    def __init__(self, beats, boat_stow, boat_end, boat_yaw, victim_look, aside, feet_z, boat_z=None):
        self.beats = beats
        self.boat_stow = np.asarray(boat_stow, dtype=float)
        self.boat_end = np.asarray(boat_end, dtype=float)
        self.boat_yaw = float(boat_yaw)
        self.victim_look = np.asarray(victim_look, dtype=float)
        self.aside = np.asarray(aside, dtype=float)
        self.feet_z = feet_z
        self.boat_z = boat_z
        self._chain()

    def _chain(self):
        """박자마다 그 앞까지 간 거리 [m]. 이어지는 달리기 박자끼리 걸음 주기가 끊기지 않게 한다."""
        travelled = 0.0
        for beat in self.beats:
            beat['s0'] = travelled
            beat['length'] = float(np.linalg.norm(beat['p1'][:2] - beat['p0'][:2]))
            travelled += beat['length']

    @property
    def duration(self):
        return sum(beat['duration'] for beat in self.beats)


class ShoreCall:
    """노란 옷의 발견자. 맵이 켜기 전에는 제자리에 서 있기만 한다."""

    REQUIRES = {}

    def __init__(self, route, *, playing=False):
        self.route = route
        self.playing = playing
        self.elapsed = 0.0
        self.done = False
        self._armed = False
        self._mission = None
        self._mocap = None
        self._limbs = []
        self._boat_home = self._boat_quat = None
        self._ring_adr = self._ring_dof = None
        self._ring_home = self._ring_quat = None
        self._eq = None
        self._cache = None

    # ── 시간 → 박자 ──

    def extend_walk(self, extra):
        """해안을 더 걷게 한다. 0 이하면 그대로 둔다.

        같은 속도(WALK_SPEED)로 걷도록 출발점을 걷는 길 뒤쪽으로 그만큼 물린다.
        예전에는 같은 길을 시간만 늘려 걸어서, 대기 0 초면 3 m/s 로 '걷는' 등 속도가 대기 시간에 따라 바뀌었다.
        """
        extra = float(extra)
        if not math.isfinite(extra) or extra <= 0:
            return
        for beat in self.route.beats:
            if beat['name'] == 'walk':
                path = beat['p1'][:2] - beat['p0'][:2]
                back = path / max(float(np.linalg.norm(path)), 1e-9) * WALK_SPEED * extra
                start = beat['p0'].copy()
                start[:2] -= back
                start[2] = self.route.feet_z(float(start[0]), float(start[1]))
                beat['p0'] = start
                beat['duration'] += extra
                self.route._chain()
                self._cache = None
                return

    @property
    def duration(self):
        return self.route.duration

    def _beat(self):
        remaining = min(self.elapsed, self.duration)
        for beat in self.route.beats:
            if remaining <= beat['duration'] or beat is self.route.beats[-1]:
                span = beat['duration']
                u = 0.0 if span <= 0 else min(remaining / span, 1.0)
                return beat, u
            remaining -= beat['duration']
        beat = self.route.beats[-1]
        return beat, 1.0

    def phase_name(self):
        return self._beat()[0]['name']

    def label(self):
        return _LABELS[self.phase_name()]

    # ── 배 ──

    def boat_position(self):
        beat, u = self._beat()
        if beat['name'] == 'push':
            blend = _travel(u * beat['duration'], beat['duration'], *beat['ramp'])[0]
            pos = (1.0 - blend) * self.route.boat_stow + blend * self.route.boat_end
            if self.route.boat_z is not None:
                # 모래 위에서는 바닥을 따라 미끄러지고, 뜰 만큼 깊어지면 물 위 높이로 둔다.
                pos[2] = self.route.boat_z(float(pos[0]))
            return pos
        if beat['name'] == 'aside' or self.elapsed >= self.duration:
            return self.route.boat_end.copy()
        return self.route.boat_stow.copy()

    def _stern(self, boat):
        yaw = self.route.boat_yaw
        forward = np.array([math.cos(yaw), math.sin(yaw)])
        right = np.array([-math.sin(yaw), math.cos(yaw)])
        xy = boat[:2] - forward * (config.Hull.LENGTH / 2 + 0.32) + right * 0.28
        return np.array([xy[0], xy[1], self.route.feet_z(float(xy[0]), float(xy[1]))])

    # ── 사람 ──

    def _motion(self):
        """지금 박자의 (발 위치, 얼굴 방향, 몸 숙임, 팔, 다리, 들린 높이)."""
        beat, u = self._beat()
        name, span = beat['name'], beat['duration']
        t = u * span
        feet_z = self.route.feet_z

        if name == 'push':
            frac, pace = _travel(t, span, *beat['ramp'])
            foot = self._stern(self.boat_position())
            arms, legs = _gait(PUSH, 2 * math.pi * frac * beat['length'] / PUSH['stride'], max(pace, .25))
            # 두 손을 앞으로 뻗어 선미에 댄다.
            hands = (-.35, .35, 1.0, .35)
            arms = {'l': hands, 'r': hands}
            return foot, self.route.boat_yaw, PUSH['lean'], arms, legs, 0.0

        if name == 'spot':
            # 먼저 몸을 익수자 쪽으로 돌리고, 그다음 오른팔로 가리키며 왼팔을 머리 위로 흔든다.
            turn = _smooth(t / .7)
            raise_ = _smooth((t - .4) / .5)
            point = (.18, .12, 1.0, 0.0)
            ang = .5 + .45 * math.sin(2 * math.pi * 1.8 * t)
            wave = (math.cos(ang), math.sin(ang), .25, .35)
            arms = {'r': tuple(a + (b - a) * raise_ for a, b in zip(_REST_ARMS['r'], point)),
                    'l': tuple(a + (b - a) * _smooth((t - .9) / .5) for a, b in zip(_REST_ARMS['l'], wave))}
            lift = .04 * raise_ * max(0.0, math.sin(2 * math.pi * 1.8 * t))
            return (beat['p0'].copy(), _mix_angle(beat['yaw0'], beat['yaw1'], turn), .03 * raise_,
                    arms, _STAND_LEGS, lift)

        if name == 'aside':
            # 한두 걸음 옆으로 비켜서서 떠나는 배에 손을 흔들고, 끝에는 팔을 내린다.
            step = min(span, 1.2)
            frac, pace = _travel(min(t, step), step, .3, .4)
            start = self._stern(self.route.boat_end)
            xy = (1.0 - frac) * start[:2] + frac * self.route.aside[:2]
            foot = np.array([xy[0], xy[1], feet_z(float(xy[0]), float(xy[1]))])
            if t < step:
                arms, legs = _gait(WALK, 2 * math.pi * frac * ASIDE_STEP / WALK['stride'], pace)
                return foot, self.route.boat_yaw, WALK['lean'], arms, legs, 0.0
            w = t - step
            gate = _smooth(w / .3) * (1.0 - _smooth((w - (span - step - .45)) / .4))
            ang = .5 + .45 * math.sin(2 * math.pi * 1.8 * w)
            wave = (math.cos(ang), math.sin(ang), .25, .35)
            arms = {'l': _REST_ARMS['l'],
                    'r': tuple(a + (b - a) * gate for a, b in zip(_REST_ARMS['r'], wave))}
            return foot, self.route.boat_yaw, .02, arms, _STAND_LEGS, 0.0

        # walk · seek: 길을 따라 이동한다.
        frac, pace = _travel(t, span, *beat['ramp'])
        xy = (1.0 - frac) * beat['p0'][:2] + frac * beat['p1'][:2]
        z = feet_z(float(xy[0]), float(xy[1]))
        style = WALK if name == 'walk' else RUN
        lift = style['bounce'] * pace * abs(math.sin(2 * math.pi * (beat['s0'] + frac * beat['length'])
                                                     / style['stride']))
        if beat['hop'] is not None:
            start, width = beat['hop']
            if frac < start:
                z = float(beat['p0'][2])
            elif frac < start + width:
                # 턱에서 뛰어내린다: 살짝 떴다가 아래 땅으로 떨어진다.
                land = beat['p0'][:2] + (start + width) * (beat['p1'][:2] - beat['p0'][:2])
                low = feet_z(float(land[0]), float(land[1]))
                k = (frac - start) / width
                z = (1.0 - k * k) * float(beat['p0'][2]) + k * k * low
                lift += .25 * 4 * k * (1 - k)
        foot = np.array([xy[0], xy[1], z])
        heading = _toward(beat['p0'], beat['p1']) if beat['length'] > 1e-6 else beat['yaw0']
        if name == 'walk':
            facing = heading
        else:
            # 달리는 쪽으로 빨리 돌아서고, 배에 거의 닿으면 배가 향한 쪽(밀 방향)으로 돈다.
            facing = _mix_angle(beat['yaw0'], heading, _smooth(t / .3))
            facing = _mix_angle(facing, beat['yaw1'], _smooth((frac - .8) / .2))
        phase = 2 * math.pi * (beat['s0'] + frac * beat['length']) / style['stride']
        arms, legs = _gait(style, phase, pace)
        return foot, facing, style['lean'] * pace + .03, arms, legs, lift

    def foot_position(self):
        return self._motion()[0]

    def facing(self):
        return self._motion()[1]

    def posture(self):
        """bathers.solve 에 넣을 자세 (pos=골반, quat, arms, legs). 낮은 발이 땅에 닿는 높이로 둔다."""
        key = (self.elapsed, id(self._beat()[0]))
        if self._cache is not None and self._cache[0] == key:
            return self._cache[1]
        foot, facing, lean, arms, legs, lift = self._motion()
        quat = upright(facing, lean)
        pose = dict(pos=(0.0, 0.0, 0.0), quat=quat, arms=arms, legs=legs)
        segments, _hands = solve(pose)
        sk = skeleton()
        low = 0.0
        for (pos, q), seg in zip(segments[1:], SEGMENTS):
            if seg.startswith('shin'):
                ankle = np.add(pos, _qrot(q, sk.sides[seg[-1]]['shin']))
                low = min(low, float(ankle[2]))
        # 선 자세에서 발목 아래로 신발 바닥까지 (stand_height 와 맞춘다).
        height = -low + _sole()
        pose['pos'] = (float(foot[0]), float(foot[1]), float(foot[2]) + height + lift)
        self._cache = (key, pose)
        return pose

    def pelvis_position(self):
        """골반(몸 원점) 위치."""
        return np.array(self.posture()['pos'])

    def head_position(self):
        pose = self.posture()
        head = np.asarray(config.Human.HEAD_POS_B, dtype=float) * skeleton().s
        return np.add(pose['pos'], _qrot(pose['quat'], head))

    def sample(self, time):
        """테스트용. 시각만 바꾸고 자세 숫자를 돌려준다."""
        self.elapsed = float(np.clip(time, 0.0, self.duration))
        beat, _u = self._beat()
        foot, facing, lean, arms, legs, _lift = self._motion()
        pose = self.posture()
        return dict(phase=beat['name'], feet=foot, boat=self.boat_position().copy(), facing=facing,
                    lean=lean, arms=arms, legs=legs, pelvis=pose['pos'][2] - foot[2], head=self.head_position())

    # ── MuJoCo ──

    def build(self, spec):
        import mujoco
        from sim.world.human import add_visual_human

        self.elapsed = 0.0
        (root, *limbs), _hands = solve(self.posture())
        add_visual_human(spec, _NAME, root[0], root[1], shirt=_SHIRT, limbs=False)
        sk = skeleton()
        s = sk.s
        r_arm = config.Human.ARM_RADIUS * sk.g
        r_leg = config.Human.LEG_RADIUS * sk.g
        visual = dict(group=config.Groups.VISUAL, contype=0, conaffinity=0, mass=0.0)
        for seg, (pos, quat) in zip(SEGMENTS, limbs):
            kind, side = seg.split('_')
            part = sk.sides[side]
            body = spec.worldbody.add_body(name=f'{_NAME}_{seg}', pos=pos, quat=quat, mocap=True)

            def capsule(tip, radius, rgba, label, body=body, side=side):
                body.add_geom(name=f'{_NAME}_{label}_{side}', type=mujoco.mjtGeom.mjGEOM_CAPSULE,
                              fromto=(0, 0, 0, *tip), size=(radius, 0, 0), rgba=rgba, **visual)

            def ellipsoid(pos, size, rgba, label, body=body, side=side):
                body.add_geom(name=f'{_NAME}_{label}_{side}', type=mujoco.mjtGeom.mjGEOM_ELLIPSOID,
                              pos=pos, size=size, rgba=rgba, **visual)

            if kind == 'upper':
                capsule(part['upper'], r_arm, _SHIRT, 'arm')
            elif kind == 'lower':
                capsule(part['lower'], r_arm * .78, _SKIN, 'forearm')
                ellipsoid(np.add(part['lower'], sk.hand_offset[side]), (.037 * s, .065 * s, .022 * s), _SKIN, 'hand')
            elif kind == 'thigh':
                capsule(part['thigh'], r_leg, _TROUSERS, 'leg')
            else:
                capsule(part['shin'], r_leg * .7, _TROUSERS, 'shin')
                ellipsoid(np.add(part['shin'], (-.04 * s, 0, .035 * s)), (.08 * s, .045 * s, .045 * s),
                          _SHOES, 'foot')
        from sim.world.keypoints import add_segment_sites
        add_segment_sites(spec, _NAME)   # 자세추정 표준 17점 (화면에 안 보이는 표시점)

    def bind(self, model):
        self._mocap = [int(model.body(_NAME).mocapid[0])]
        self._mocap += [int(model.body(f'{_NAME}_{seg}').mocapid[0]) for seg in SEGMENTS]

    def add_forces(self, model, data, acc):
        self.write(model, data)

    def write(self, model, data):
        if self._mocap is None:
            return
        segments, _hands = solve(self.posture())
        for mocap, (pos, quat) in zip(self._mocap, segments):
            data.mocap_pos[mocap] = pos
            data.mocap_quat[mocap] = quat

    def arm(self, world, robot, mission):
        """월미도: 지금 물가 자세를 기억하고, 배를 모래 위로 옮겨 연출을 시작한다."""
        import mujoco

        if self._armed:
            return
        model, data = world.model, world.data
        mujoco.mj_forward(model, data)
        boat = int(model.jnt_qposadr[robot.joint_id])
        self._boat_adr = boat
        self._boat_dof = int(model.jnt_dofadr[robot.joint_id])
        self._boat_home = data.qpos[boat:boat + 3].copy()
        self._boat_quat = data.qpos[boat + 3:boat + 7].copy()
        self._boat_quat /= np.linalg.norm(self._boat_quat)
        self.route.boat_end = self._boat_home.copy()
        self.route.boat_yaw = _yaw_of(self._boat_quat)
        # 구명환이 없는 배(no_tube, 2026-12-04)는 배만 옮긴다
        if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, config.Names.LIFEBUOY_FREE) >= 0:
            ring = model.joint(config.Names.LIFEBUOY_FREE).id
            self._ring_adr = int(model.jnt_qposadr[ring])
            self._ring_dof = int(model.jnt_dofadr[ring])
            self._ring_home = data.qpos[self._ring_adr:self._ring_adr + 3].copy()
            self._ring_quat = data.qpos[self._ring_adr + 3:self._ring_adr + 7].copy()
            self._eq = int(model.equality(config.Names.LAUNCHER_MOUNT_EQ).id)
            data.eq_active[self._eq] = False
        self._mission = mission
        self._armed = True
        self.playing = True
        self.place(world, robot)
        self.write(model, data)
        mujoco.mj_forward(model, data)

    def place(self, world, robot):
        """배(와 실려 있는 구명환)를 연출 위치로 둔다. 사람 속도는 건드리지 않는다.

        배에 달린 관절(카메라 회전 팔 등)의 속도도 0 으로 둔다. 연출은 매 스텝 배를 순간 이동시키므로
        안 막으면 그 관절이 수천 rad/s 까지 빨라져, 연출이 끝나는 첫 물리 스텝에 배가 구명환을 실은 채
        튀어 오른다 (2026-12-01 가영 view_wolmido 에서 찾음, run_sim 월미도에서도 같은 일이 났다).
        """
        model, data = world.model, world.data
        pos = self.boat_position()
        adr = int(model.jnt_qposadr[robot.joint_id])
        dof = int(model.jnt_dofadr[robot.joint_id])
        quat = _yaw_quat(self.route.boat_yaw) if self._boat_quat is None else self._boat_quat
        data.qpos[adr:adr + 3] = pos
        data.qpos[adr + 3:adr + 7] = quat
        data.qvel[dof:dof + 6] = 0.0
        self._still_boat_joints(model, data, robot)
        if self._ring_adr is not None:
            delta = pos - self._boat_home
            data.qpos[self._ring_adr:self._ring_adr + 3] = self._ring_home + delta
            data.qpos[self._ring_adr + 3:self._ring_adr + 7] = self._ring_quat
            data.qvel[self._ring_dof:self._ring_dof + 6] = 0.0
        robot.set_command(0, 0)

    @staticmethod
    def _still_boat_joints(model, data, robot):
        import mujoco

        root = robot.body_id
        for joint in range(model.njnt):
            body = int(model.jnt_bodyid[joint])
            if body == root or int(model.body_rootid[body]) != root:
                continue
            start = int(model.jnt_dofadr[joint])
            count = {int(mujoco.mjtJoint.mjJNT_FREE): 6, int(mujoco.mjtJoint.mjJNT_BALL): 3}.get(
                int(model.jnt_type[joint]), 1)
            data.qvel[start:start + count] = 0.0

    def _restore(self, world):
        import mujoco

        model, data = world.model, world.data
        data.qpos[self._boat_adr:self._boat_adr + 3] = self._boat_home
        data.qpos[self._boat_adr + 3:self._boat_adr + 7] = self._boat_quat
        data.qvel[self._boat_dof:self._boat_dof + 6] = 0.0
        if self._ring_adr is not None:
            data.qpos[self._ring_adr:self._ring_adr + 3] = self._ring_home
            data.qpos[self._ring_adr + 3:self._ring_adr + 7] = self._ring_quat
            data.qvel[self._ring_dof:self._ring_dof + 6] = 0.0
            data.eq_active[self._eq] = True
        mujoco.mj_forward(model, data)

    def play_step(self, world, robot):
        """연출 한 스텝. 끝났으면 True."""
        import mujoco
        from sim.world.world import advance_world

        if self.done:
            return True
        if not self.playing:
            return False
        self.elapsed = min(self.duration, self.elapsed + float(world.model.opt.timestep))
        finished = self.elapsed >= self.duration - 1e-12
        self.place(world, robot)
        advance_world(world)
        if not finished:
            self.place(world, robot)
            return False
        self.elapsed = self.duration
        if self._mission is not None:
            self._restore(world)
            self._mission.approach.reset()
            self._mission.watchdog.reset(float(world.data.time), self._mission.stage.value)
            self._mission.robot.set_command(0, 0)
        else:
            self.place(world, robot)
            mujoco.mj_forward(world.model, world.data)
        self.done = True
        return True

    def draw(self, scene):
        """박자마다 다른 표식. 걸음은 없고, 발견은 빨강, 배는 노란 기둥, 밀기는 주황 막대."""
        if self.done or scene.maxgeom - scene.ngeom < 3:
            return

        beat, u = self._beat()
        name = beat['name']
        if name == 'spot' and u * beat['duration'] >= .9:
            head = self.head_position()
            _sphere(scene, head + np.array([0.0, 0.0, .45]), .16, (1, .15, .08, 1))
            flat = self.route.victim_look - head
            flat[2] = 0.0
            length = float(np.linalg.norm(flat))
            if length > 1e-6:
                start = head + np.array([0.0, 0.0, .45])
                _arrow(scene, start, start + flat / length * 2.6, .06, (1, .2, .1, 1))
        elif name == 'seek':
            boat = self.boat_position()
            base = np.array([boat[0], boat[1], boat[2] + .3])
            _arrow(scene, base, base + np.array([0.0, 0.0, 2.4]), .09, (1, .9, .1, 1))
        elif name == 'push':
            boat = self.boat_position()
            yaw = self.route.boat_yaw
            forward = np.array([math.cos(yaw), math.sin(yaw), 0.0])
            center = np.array([boat[0], boat[1], boat[2] + .2])
            # 납작한 선체가 안 보이므로, 배 위에 주황 기둥을 세워 밀리는 배라는 걸 표시한다.
            _arrow(scene, center, center + np.array([0.0, 0.0, 1.6]), .08, (1, .4, .05, 1))
            _arrow(scene, center - forward * .2, center + forward * (config.Hull.LENGTH / 2 + .8),
                   .07, (1, .55, .05, 1))


def _sole():
    """선 자세(bathers.stand_height)에서 발목보다 아래로 내려간 신발 바닥 길이 [m]."""
    sk = skeleton()
    pose = dict(pos=(0.0, 0.0, 0.0), quat=upright(0.0), arms=_REST_ARMS,
                legs={'l': (1.0, 0.0, 0.0, 0.0), 'r': (1.0, 0.0, 0.0, 0.0)})
    segments, _hands = solve(pose)
    ankle = min(float(np.add(pos, _qrot(q, sk.sides[seg[-1]]['shin']))[2])
                for (pos, q), seg in zip(segments[1:], SEGMENTS) if seg.startswith('shin'))
    return sk.stand_height + ankle


def _sphere(scene, pos, radius, rgba):
    import mujoco

    geom = scene.geoms[scene.ngeom]
    mujoco.mjv_initGeom(geom, mujoco.mjtGeom.mjGEOM_SPHERE, np.array([radius, 0, 0]),
                        np.asarray(pos, dtype=float), np.eye(3).ravel(), rgba)
    scene.ngeom += 1


def _arrow(scene, start, end, radius, rgba):
    import mujoco

    geom = scene.geoms[scene.ngeom]
    mujoco.mjv_initGeom(geom, mujoco.mjtGeom.mjGEOM_ARROW, np.zeros(3), np.zeros(3),
                        np.eye(3).ravel(), rgba)
    mujoco.mjv_connector(geom, mujoco.mjtGeom.mjGEOM_ARROW, radius,
                         np.asarray(start, dtype=float), np.asarray(end, dtype=float))
    scene.ngeom += 1


def hanagae_shore_call(victim_xy):
    """하나개: 모래사장에서 바다를 보고, 해안 쪽 배를 얕은 물까지 민다."""
    from sim.world.coast_map import SHORE_X, land_boat_pose, sand_height

    stow, yaw = land_boat_pose()
    stow = np.asarray(stow, dtype=float)
    end = np.array([SHORE_X - 8.0, stow[1], _float_z()])
    surface = config.WaterParams.SURFACE_Z
    rest = stow[2] - sand_height(stow[0])   # 모래 위 배 중심 높이

    def feet_z(x, y=0.0):
        return sand_height(x) if x >= SHORE_X - 25.0 else surface - 0.2

    def boat_z(x):
        return max(sand_height(x) + rest, _float_z())

    route = _script(stow, end, yaw, np.asarray(victim_xy, dtype=float), feet_z,
                    walk_from=np.array([4.0, 9.5, sand_height(4.0)]),
                    walk_to=np.array([4.0, 5.5, sand_height(4.0)]), boat_z=boat_z)
    return ShoreCall(route, playing=True)


def wolmido_shore_call(world_map, boat_xy, boat_yaw, victim_xy):
    """월미도: 산책로에서 바다를 보고, 해변으로 뛰어내려 모래 위 배를 물가 출발 지점까지 민다."""
    cfg = config.Wolmido
    tide = float(world_map.tide_drop)
    boat_xy = np.asarray(boat_xy, dtype=float)
    lift = config.Hull.HEIGHT / 2 + 0.08
    stow = np.array([cfg.WALL_FACE_X + 2.4, boat_xy[1], _beach_z(cfg.WALL_FACE_X + 2.4, tide) + lift])
    end = np.array([boat_xy[0], boat_xy[1], _float_z()])
    top = cfg.WALL_TOP_Z + tide + 0.02

    def feet_z(x, y=None):
        # 해변 구간(BEACH_Y) 밖의 방파제 뒤는 산책로 높이. 물속에서는 바닥을 딛는다.
        if y is not None and not cfg.BEACH_Y[0] <= y <= cfg.BEACH_Y[1] and x > cfg.WALL_FACE_X:
            return top
        return _beach_z(x, tide) + 0.02

    def boat_z(x):
        return max(_beach_z(x, tide) + lift, _float_z())

    # 산책로 벤치(x 3.25~3.75)·구명환 보관함(x 0.4~0.7) 사이로 걷는다. x 3.2 면 y=2 벤치를 뚫고 지나갔다.
    walk_to = np.array([2.4, 4.6, top])
    via = np.array([1.6, 9.0, feet_z(1.6, 9.0)])
    # 산책로 끝(해변 구간 시작 y)에서 뛰어내린다
    edge = (cfg.BEACH_Y[0] - walk_to[1]) / (via[1] - walk_to[1])
    route = _script(stow, end, boat_yaw, np.asarray(victim_xy, dtype=float), feet_z,
                    walk_from=np.array([2.4, .6, top]), walk_to=walk_to, via=via,
                    hop=(float(edge), .3), boat_z=boat_z)
    return ShoreCall(route, playing=False)


def _script(stow, end, yaw, victim_xy, feet_z, walk_from, walk_to, via=None, hop=None, boat_z=None):
    victim_look = np.array([victim_xy[0], victim_xy[1], config.WaterParams.SURFACE_Z + 0.45])
    walk_yaw = _toward(walk_from, walk_to)
    spot_yaw = _toward(walk_to, victim_xy)
    forward = np.array([math.cos(yaw), math.sin(yaw)])
    right = np.array([-math.sin(yaw), math.cos(yaw)])

    def stern_at(boat):
        xy = boat[:2] - forward * (config.Hull.LENGTH / 2 + 0.32) + right * 0.28
        return np.array([xy[0], xy[1], feet_z(float(xy[0]), float(xy[1]))])

    stern = stern_at(stow)
    # 밀고 난 자리에서 배 오른쪽으로 비켜선다 (배가 지나갈 길을 비운다).
    aside_xy = stern_at(end)[:2] + right * ASIDE_STEP
    aside = np.array([aside_xy[0], aside_xy[1], feet_z(float(aside_xy[0]), float(aside_xy[1]))])
    distance = float(np.linalg.norm(end[:2] - stow[:2]))
    push_time = float(np.clip(distance / PUSH_SPEED, 3.0, 9.0))
    # 걸음은 멈추며 끝난다 (처음부터 걷던 중이라 시작은 바로 걷는 속도).
    walk_time = float(np.linalg.norm(walk_to[:2] - walk_from[:2])) / WALK_SPEED + WALK_STOP / 2
    beats = [
        _beat('walk', walk_time, walk_from, walk_to, walk_yaw, walk_yaw, ramp=(0.0, WALK_STOP)),
        _beat('spot', 2.8, walk_to, walk_to, walk_yaw, spot_yaw),
    ]
    if via is not None:
        beats.append(_beat('seek', 1.8, walk_to, via, spot_yaw, _toward(via, stern), ramp=(.5, 0.0), hop=hop))
        beats.append(_beat('seek', 1.8, via, stern, _toward(via, stern), yaw, ramp=(0.0, .6)))
    else:
        beats.append(_beat('seek', 3.0, walk_to, stern, spot_yaw, yaw, ramp=(.5, .6)))
    beats.append(_beat('push', push_time, stow, end, yaw, yaw, ramp=(.8, 1.0)))
    beats.append(_beat('aside', 2.8, stern_at(end), aside, yaw, yaw))
    return _Route(beats, stow, end, yaw, victim_look, aside, feet_z, boat_z=boat_z)
