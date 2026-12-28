"""하나개 얕은 바다의 물놀이 사람들 (담당: 가영).

화면 전용이다. 몸통·위팔·아래팔·허벅지·정강이를 각각 mocap 몸체로 두고, 화면 시각마다
골반 자세 → 어깨·팔꿈치·엉덩이·무릎 순서로 위치를 계산해 옮긴다 (관절·질량·접촉 없음).
물리 자유도가 늘지 않으므로 배·익수자 계산에는 영향이 없다.

몸 좌표는 Human과 같다. +x 머리, +y 왼쪽, +z 얼굴(앞). 팔·다리 목표 방향은 이 좌표로 적는다.
  팔 (위, 바깥, 앞, 팔꿈치 굽힘 rad)    위 = +x(머리 쪽), 바깥 = 그 팔 쪽 옆, 앞 = 얼굴 쪽
  다리 (아래, 바깥, 앞, 무릎 굽힘 rad)  아래 = −x(발 쪽)
엎드린 사람은 얼굴이 물속을 보므로 '앞'이 물 아래 방향이다.
"""

import math

import numpy as np

from sim import config
from sim.world.coast_map import sand_height


UPDATE_INTERVAL = 1 / 30      # 화면용이라 시뮬 시간 1/30 s마다 자세를 갱신한다
SINK = .03                    # 선 사람 발을 모래에 살짝 묻는 깊이 [m]


# ── 사원수 (w, x, y, z). 매 화면 수백 번 부르므로 numpy 대신 float 계산 ──

def _qmul(a, b):
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return (aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw)


def _qaxis(axis, angle):
    half = .5 * angle
    s = math.sin(half)
    return (math.cos(half), axis[0] * s, axis[1] * s, axis[2] * s)


def _qrot(q, v):
    w, x, y, z = q
    tx = 2 * (y * v[2] - z * v[1])
    ty = 2 * (z * v[0] - x * v[2])
    tz = 2 * (x * v[1] - y * v[0])
    return (v[0] + w * tx + y * tz - z * ty,
            v[1] + w * ty + z * tx - x * tz,
            v[2] + w * tz + x * ty - y * tx)


def _unit(v):
    n = math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])
    return (v[0] / n, v[1] / n, v[2] / n)


def _qaim(a, b):
    """단위 벡터 a를 b로 돌리는 가장 짧은 회전."""
    d = a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
    if d < -.9999:
        axis = _unit((0.0, -a[2], a[1]) if abs(a[0]) < .9 else (-a[2], 0.0, a[0]))
        return _qaxis(axis, math.pi)
    cx = a[1] * b[2] - a[2] * b[1]
    cy = a[2] * b[0] - a[0] * b[2]
    cz = a[0] * b[1] - a[1] * b[0]
    w = 1.0 + d
    n = math.sqrt(w * w + cx * cx + cy * cy + cz * cz)
    return (w / n, cx / n, cy / n, cz / n)


def _add(a, b):
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


_X, _Y, _Z = (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)


def upright(facing, lean=0.0):
    """선 자세. facing: 얼굴이 보는 수평 방향, lean>0이면 앞(얼굴 쪽)으로 숙이고 <0이면 뒤로 기댄다.

    human.upright_quat(facing, lean)은 lean>0일 때 실제로는 뒤로 젖혀진다 (그쪽 설명과 반대).
    여기서는 upright_quat(facing, -lean)과 같은 회전이다.
    """
    return _qmul(_qaxis(_Z, facing + math.pi), _qaxis(_Y, -math.pi / 2 - lean))


def prone(heading, pitch_down=0.0, roll=0.0):
    """엎드려 머리가 heading 쪽. pitch_down>0이면 머리가 물속으로 숙여진다."""
    return _qmul(_qaxis(_Z, heading), _qmul(_qaxis(_Y, pitch_down), _qaxis(_X, math.pi + roll)))


def supine(heading, pitch_down=0.0, roll=0.0):
    """하늘을 보고 누워 머리가 heading 쪽."""
    return _qmul(_qaxis(_Z, heading), _qmul(_qaxis(_Y, pitch_down), _qaxis(_X, roll)))


# ── 몸 치수 (add_visual_human과 같은 형상) ──

class _Skeleton:
    """화면용 뼈대 (mh_body.skeleton: MakeHuman 비율, 2026-12-07 태수). 쉬는 자세 팔다리 방향은 예전과 같다."""

    def __init__(self):
        from sim.world import mh_body
        from sim.world.human import Human

        cfg = config.Human
        _height, _mass, s, g = Human._size_scales(cfg.SIZE)
        self.s, self.g = s, g
        mh = mh_body.skeleton(s)
        self.sides = {}
        for side in ('l', 'r'):
            shoulder, elbow, wrist = (tuple(float(v) for v in mh.joints[f'{j}_{side}'])
                                      for j in ('shoulder', 'elbow', 'wrist'))
            hip, knee, ankle = (tuple(float(v) for v in mh.joints[f'{j}_{side}']) for j in ('hip', 'knee', 'ankle'))
            sign = 1.0 if side == 'l' else -1.0
            upper = tuple(e - o for e, o in zip(elbow, shoulder))
            thigh = tuple(k - h for k, h in zip(knee, hip))
            self.sides[side] = dict(
                sign=sign, shoulder=shoulder, hip=hip, upper=upper, thigh=thigh,
                lower=tuple(w - e for w, e in zip(wrist, elbow)),
                shin=tuple(a - k for a, k in zip(ankle, knee)),
                upper_dir=_unit(upper), thigh_dir=_unit(thigh),
                # 팔꿈치: 옆으로 뻗은 팔에서 아래팔이 얼굴 쪽으로 굽는다. 무릎: 정강이가 등 쪽으로 굽는다.
                elbow_axis=(sign, 0.0, 0.0), knee_axis=(0.0, -1.0, 0.0))
        # 발바닥(MakeHuman 몸 메시의 가장 낮은 점)에서 골반까지. 선 자세 골반 높이.
        self.stand_height = -mh.sole - SINK
        self.hand_offset = {'l': (-.015 * s, .035 * s, 0.0), 'r': (-.015 * s, -.035 * s, 0.0)}


_SKELETON = None


def skeleton():
    global _SKELETON
    if _SKELETON is None:
        _SKELETON = _Skeleton()
    return _SKELETON


SEGMENTS = ('upper_l', 'lower_l', 'thigh_l', 'shin_l', 'upper_r', 'lower_r', 'thigh_r', 'shin_r')


def solve(pose):
    """자세 → [(pos, quat)] (몸통, SEGMENTS 순서) 와 손 위치 {'l','r'}."""
    sk = skeleton()
    root, q = pose['pos'], pose['quat']
    out = [(root, q)]
    hands = {}
    for side in ('l', 'r'):
        part = sk.sides[side]
        sign = part['sign']
        up, out_, fwd, elbow = pose['arms'][side]
        aim = _unit((up, out_ * sign, fwd))
        q_upper = _qmul(q, _qaim(part['upper_dir'], aim))
        p_upper = _add(root, _qrot(q, part['shoulder']))
        q_lower = _qmul(q_upper, _qaxis(part['elbow_axis'], elbow))
        p_lower = _add(p_upper, _qrot(q_upper, part['upper']))
        hands[side] = _add(p_lower, _qrot(q_lower, part['lower']))

        down, out_, fwd, knee = pose['legs'][side]
        aim = _unit((-down, out_ * sign, fwd))
        q_thigh = _qmul(q, _qaim(part['thigh_dir'], aim))
        p_thigh = _add(root, _qrot(q, part['hip']))
        q_shin = _qmul(q_thigh, _qaxis(part['knee_axis'], knee))
        p_shin = _add(p_thigh, _qrot(q_thigh, part['thigh']))
        out += [(p_upper, q_upper), (p_lower, q_lower), (p_thigh, q_thigh), (p_shin, q_shin)]
    return out, hands


# ── 동작 보조 ──

def _smooth(w):
    w = min(1.0, max(0.0, w))
    return w * w * (3 - 2 * w)


def _mix(a, b, w):
    return tuple(x + (y - x) * w for x, y in zip(a, b))


def _keys(u, frames):
    """0~1 주기 u에서 (u, 값) 키 사이를 부드럽게 잇는다. 값은 숫자 또는 숫자 튜플."""
    for (u0, v0), (u1, v1) in zip(frames, frames[1:]):
        if u <= u1:
            w = _smooth((u - u0) / (u1 - u0)) if u1 > u0 else 1.0
            if isinstance(v0, tuple):
                return _mix(v0, v1, w)
            return v0 + (v1 - v0) * w
    return frames[-1][1]


def _frac(x):
    return x - math.floor(x)


def _both(value):
    return {'l': value, 'r': value}


_LEGS_STAND = (1.0, .13, .03, .12)
TAU = 2 * math.pi


# ── 동작별 자세. 반환: pos, quat, arms, legs ──

class Motions:
    """배치 정보와 수면 높이를 받아 시각 t의 자세를 만든다."""

    def __init__(self, layout, surface_height):
        self.layout = layout
        self.surface = surface_height

    def _stand_z(self, x, lift=0.0):
        return sand_height(x) + skeleton().stand_height + lift

    def pose(self, index, t):
        """index번 사람의 시각 t 자세. 동작 시계에는 phase를 더하지만 수면 높이는 실제 시각으로 본다."""
        b = self.layout[index]
        self._now = float(t)
        return getattr(self, '_' + b['kind'])(b, self._now + b.get('phase', 0.0))

    def _water(self, x, y):
        return self.surface(x, y, self._now)

    # 물장구: 마주 선 친구에게 두 팔로 번갈아 물을 끼얹는다.
    def _splash(self, b, t):
        ph = TAU * 1.5 * t
        arms = {}
        for side, off in (('l', 0.0), ('r', math.pi)):
            p = ph + off
            below = .3 + .55 * math.sin(p)                  # 앞으로 뻗은 팔이 수평 아래로 내려간 각
            arms[side] = (-math.sin(below), .38, math.cos(below), .3 + .3 * max(0.0, math.cos(p)))
        twist = .22 * math.sin(ph)
        lift = .03 * abs(math.sin(ph))
        return dict(pos=(b['x'], b['y'], self._stand_z(b['x'], lift)),
                    quat=upright(b['facing'] + twist, .35),
                    arms=arms, legs=_both((1.0, .16, .06, .22)))

    def _circle(self, b, t, speed):
        theta = speed / b['radius'] * t
        x = b['x'] + b['radius'] * math.cos(theta)
        y = b['y'] + b['radius'] * math.sin(theta)
        return x, y, theta + math.pi / 2

    # 자유형: 작은 원을 그리며 헤엄친다. 팔 돌리기 + 몸 굴리기 + 발차기.
    def _crawl(self, b, t):
        x, y, heading = self._circle(b, t, .8)
        return self._crawl_at(x, y, heading, t)

    # 항로 왕복 (2026-12-04 태수): 긴 타원을 따라 자유형으로 돌며 배 항로를 계속 가로지른다 (route_swimmer_layout).
    #   긴 축(axis)이 항로를 가로지르는 방향이라 한 바퀴에 항로를 두 번 건넌다. 화면 전용이라 배와 부딪히지 않는다.
    def _lap(self, b, t):
        a, c = b['half_length'], b['half_width']
        perimeter = math.pi * (3 * (a + c) - math.sqrt((3 * a + c) * (a + 3 * c)))   # 타원 둘레 (Ramanujan 근사)
        theta = TAU * b.get('speed', .8) * t / perimeter
        ux, uy = math.cos(b['axis']), math.sin(b['axis'])
        wx, wy = -uy, ux
        along, side = a * math.sin(theta), c * math.cos(theta)
        x = b['x'] + along * ux + side * wx
        y = b['y'] + along * uy + side * wy
        dx = a * math.cos(theta) * ux - c * math.sin(theta) * wx
        dy = a * math.cos(theta) * uy - c * math.sin(theta) * wy
        return self._crawl_at(x, y, math.atan2(dy, dx), t)

    def _crawl_at(self, x, y, heading, t):
        """(x, y)에서 heading 쪽으로 자유형하는 자세: 팔 돌리기 + 몸 굴리기 + 발차기."""
        ph = TAU * .65 * t
        arms = {}
        for side, off in (('l', 0.0), ('r', math.pi)):
            p = ph + off
            pull = math.sin(p)                               # >0: 팔이 물속(얼굴 쪽)을 긁는다
            arms[side] = (math.cos(p), .22, pull, .35 + 1.05 * max(0.0, -pull))
        kick = TAU * 1.9 * t
        legs = {}
        for side, off in (('l', 0.0), ('r', math.pi)):
            a = .22 * math.sin(kick + off)
            legs[side] = (math.cos(a), .06, math.sin(a), .15 + .2 * (.5 + .5 * math.sin(kick + off + 1)))
        z = self._water(x, y) - .06
        return dict(pos=(x, y, z), quat=prone(heading, .05, .45 * math.cos(ph)), arms=arms, legs=legs)

    # 평영: 팔 벌려 모으기 → 개구리 발차기 → 쭉 미끄러지기.
    _BREAST_ARMS = ((0, (1.0, .12, -.05, .05)), (.3, (.55, .8, .2, .5)), (.45, (-.1, .45, .9, 1.7)),
                    (.62, (.9, .1, .35, .5)), (1, (1.0, .12, -.05, .05)))
    _BREAST_LEGS = ((0, (1.0, .05, 0.0, .05)), (.4, (1.0, .05, 0.0, .05)), (.62, (.75, .3, .45, 1.9)),
                    (.78, (.7, .7, 0.0, .4)), (.92, (1.0, .05, 0.0, .05)), (1, (1.0, .05, 0.0, .05)))
    _BREAST_PITCH = ((0, .05), (.45, -.35), (.7, .1), (1, .05))

    def _breast(self, b, t):
        x, y, heading = self._circle(b, t, .55)
        u = _frac(t / 1.9)
        pitch = _keys(u, self._BREAST_PITCH)
        z = self._water(x, y) - .06 + .08 * max(0.0, -pitch)
        return dict(pos=(x, y, z), quat=prone(heading, pitch),
                    arms=_both(_keys(u, self._BREAST_ARMS)), legs=_both(_keys(u, self._BREAST_LEGS)))

    # 배영 자세로 떠서 쉰다. 팔을 벌려 천천히 젓고 몸이 천천히 돈다.
    def _float(self, b, t):
        x, y = b['x'], b['y']
        scull = math.sin(TAU * .45 * t)
        a = .45 + .25 * scull
        arms = _both((.6 * math.sin(a), math.cos(a), .12 * math.sin(TAU * .45 * t + 1), .2))
        legs = _both((1.0, .18 + .05 * math.sin(TAU * .2 * t), 0.0, .12))
        quat = supine(b['facing'] + .04 * t, -.12, .05 * math.sin(.7 * t))
        return dict(pos=(x, y, self._water(x, y) - .02), quat=quat, arms=arms, legs=legs)

    # 깊은 곳 입영: 어깨까지 잠겨 두 팔로 물을 젓고 다리는 번갈아 원을 그린다. 고개로 둘러본다.
    def _tread(self, b, t):
        x, y = b['x'], b['y']
        sweep = .55 + .5 * math.sin(TAU * .9 * t)
        arms = _both((-.3, math.cos(sweep), math.sin(sweep), .55))
        legs = {}
        for side, off in (('l', 0.0), ('r', math.pi)):
            psi = TAU * 1.1 * t + off
            legs[side] = (.55, .4 + .25 * math.sin(psi), .55 + .25 * math.cos(psi), 1.35 + .3 * math.sin(psi + 1))
        z = self._water(x, y) - .48 + .05 * math.sin(TAU * t)
        return dict(pos=(x, y, z), quat=upright(b['facing'] + .35 * math.sin(.25 * t), -.05),
                    arms=arms, legs=legs)

    # 잠수: 수면에서 미끄러지다 머리부터 숙여 다리를 들고 들어갔다가, 떠올라 숨을 쉰다 (10 s 주기).
    _DIVE_PITCH = ((0, 0.0), (.3, 0.0), (.4, 1.5), (.5, 1.5), (.62, .4), (.78, -.9), (.88, -1.35),
                   (.95, -.6), (1, 0.0))
    _DIVE_DEPTH = ((0, -.06), (.3, -.06), (.4, -.35), (.5, -1.05), (.62, -1.1), (.78, -.7), (.88, -.45),
                   (.95, -.25), (1, -.06))
    _DIVE_ARMS = ((0, (1.0, .15, 0.0, .1)), (.3, (1.0, .15, 0.0, .1)), (.4, (1.0, .1, .1, .05)),
                  (.5, (1.0, .1, .1, .05)), (.62, (-.2, .6, .6, .4)), (.78, (.3, .85, .3, .6)),
                  (.88, (-.3, .85, .4, .6)), (.95, (.4, .8, .3, .4)), (1, (1.0, .15, 0.0, .1)))
    _DIVE_LEGS = ((0, (1.0, .08, 0.0, .1)), (.3, (1.0, .08, 0.0, .1)), (.36, (.3, .05, .95, 1.6)),
                  (.42, (1.0, .05, 0.0, 0.0)), (.5, (1.0, .05, 0.0, 0.0)), (.62, (.85, .25, .3, 1.2)),
                  (.7, (1.0, .05, 0.0, .1)), (.88, (.6, .35, .5, 1.3)), (.95, (.9, .2, .2, .6)),
                  (1, (1.0, .08, 0.0, .1)))

    def _dive(self, b, t):
        u = _frac(t / 10.0)
        x, y = b['x'], b['y']
        z = self._water(x, y) + _keys(u, self._DIVE_DEPTH)
        down, out, fwd, knee = _keys(u, self._DIVE_LEGS)
        kick = .18 * math.sin(TAU * 1.6 * t)                 # 미끄러지거나 헤엄칠 때 가볍게 발차기
        legs = {'l': (down, out, fwd + kick, knee), 'r': (down, out, fwd - kick, knee)}
        return dict(pos=(x, y, z), quat=prone(b['facing'], _keys(u, self._DIVE_PITCH)),
                    arms=_both(_keys(u, self._DIVE_ARMS)), legs=legs)

    # 해변 쪽으로 손 흔들기: 한 손을 머리 위로 흔들며 통통 뛰다가 잠깐 쉰다.
    def _wave(self, b, t):
        # 7 s 주기 중 앞 4.5 s 동안 흔든다. 시작·끝 0.6 s는 팔을 천천히 올리고 내린다.
        clock = _frac(t / 7.0) * 7.0
        gate = _smooth(min(clock, 4.5 - clock) / .6) if clock < 4.5 else 0.0
        ph = TAU * 1.7 * t
        ang = .45 + .4 * math.sin(ph)
        wave = (math.cos(ang), math.sin(ang), .2, .4 + .25 * math.sin(ph + 1))
        rest = (-.6, .5, .45 + .08 * math.sin(TAU * .5 * t), .5)
        lift = .05 * gate * max(0.0, math.sin(TAU * 1.2 * t))
        return dict(pos=(b['x'], b['y'], self._stand_z(b['x'], lift)), quat=upright(b['facing'], .05),
                    arms={'l': rest, 'r': _mix(rest, wave, gate)}, legs=_both(_LEGS_STAND))

    # 파도 뛰어넘기: 웅크렸다가 팔을 치켜들며 뛰어오르고 내려앉는다 (4.2 s 주기).
    _JUMP_LIFT = ((0, 0.0), (.25, -.18), (.38, -.22), (.48, .5), (.58, .45), (.7, -.2), (.8, -.1), (1, 0.0))
    _JUMP_KNEE = ((0, .12), (.25, .9), (.38, 1.0), (.48, .15), (.55, .9), (.7, 1.0), (.85, .3), (1, .12))
    _JUMP_ARMS = ((0, (-.8, .45, .3, .3)), (.3, (-.6, .3, -.6, .2)), (.45, (1.0, .35, .3, .2)),
                  (.6, (.9, .4, .2, .3)), (.75, (-.3, .7, .5, .5)), (1, (-.8, .45, .3, .3)))
    _JUMP_LEAN = ((0, .05), (.3, .35), (.45, -.05), (.7, .25), (1, .05))

    def _jump(self, b, t):
        u = _frac(t / 4.2)
        knee = _keys(u, self._JUMP_KNEE)
        return dict(pos=(b['x'], b['y'], self._stand_z(b['x'], _keys(u, self._JUMP_LIFT))),
                    quat=upright(b['facing'], _keys(u, self._JUMP_LEAN)),
                    arms=_both(_keys(u, self._JUMP_ARMS)), legs=_both((1.0, .14, .45 * knee, knee)))

    # 물속 걷기: 해안과 나란히 오가며 걷는다. 끝에서 해변 쪽을 보며 돌아선다.
    def _wade(self, b, t):
        half = b['span'] / 2
        omega = .55 / half
        y = b['y'] + half * math.sin(omega * t)
        heading = math.cos(omega * t)
        facing = math.pi / 2 * math.tanh(4 * heading)
        stride = .35 + .65 * abs(heading)
        psi = TAU * .85 * t
        arms, legs = {}, {}
        for side, off in (('l', 0.0), ('r', math.pi)):
            p = psi + off
            a = .38 * stride * math.sin(p)
            legs[side] = (math.cos(a), .1, math.sin(a), .12 + .5 * max(0.0, math.sin(p - .9)))
            s = -.3 * stride * math.sin(p)
            arms[side] = (-math.cos(s), .35, math.sin(s), .4)
        lift = .025 * math.cos(2 * psi)
        return dict(pos=(b['x'], y, self._stand_z(b['x'], lift)), quat=upright(facing, .08),
                    arms=arms, legs=legs)

    # 공놀이: 두 사람이 비치볼을 주고받는다. 공이 오면 두 팔을 들어 받고 잠깐 들고 있다 던진다.
    BALL_FLIGHT = 1.3
    BALL_HOLD = .5
    BALL_APEX = 2.0

    def ball_hands(self, index):
        """공을 잡는 자리: 골반 위 0.95 m, 상대 쪽으로 0.35 m."""
        b = self.layout[index]
        o = self.layout[b['partner']]
        dx, dy = o['x'] - b['x'], o['y'] - b['y']
        n = math.hypot(dx, dy)
        return (b['x'] + .35 * dx / n, b['y'] + .35 * dy / n, self._stand_z(b['x']) + .95)

    def ball_position(self, lead, t):
        """lead가 t=0에 던진다. 반 주기마다 방향이 바뀐다."""
        half = self.BALL_FLIGHT + self.BALL_HOLD
        partner = self.layout[lead]['partner']
        k, tau = divmod(float(t), half)
        src, dst = (lead, partner) if int(k) % 2 == 0 else (partner, lead)
        a, b = self.ball_hands(src), self.ball_hands(dst)
        if tau >= self.BALL_FLIGHT:
            dip = .12 * math.sin(math.pi * (tau - self.BALL_FLIGHT) / self.BALL_HOLD)
            return (b[0], b[1], b[2] - dip)
        s = tau / self.BALL_FLIGHT
        return (a[0] + (b[0] - a[0]) * s, a[1] + (b[1] - a[1]) * s,
                a[2] + (b[2] - a[2]) * s + 4 * self.BALL_APEX * s * (1 - s))

    def _ball_ready(self, index, t):
        """이 사람이 공을 받는 중·들고 있음·막 던짐이면 1에 가깝다."""
        b = self.layout[index]
        lead = index if b.get('lead') else b['partner']
        half = self.BALL_FLIGHT + self.BALL_HOLD
        mine = 0 if index == lead else 1                # 내가 던지는 반 주기의 짝홀
        k, tau = divmod(float(t), half)
        if int(k) % 2 == mine:
            # 내가 던진 뒤: 0.35 s 동안 팔을 내린다
            return 1.0 - _smooth(tau / .35)
        # 공이 날아오는 중: 도착 0.5 s 전부터 팔을 들고, 도착하면 들고 있는다
        return _smooth((tau - (self.BALL_FLIGHT - .5)) / .4)

    def ball_clock(self, index, t):
        """공 시계: 먼저 던지는 사람의 phase를 쓴다 (두 사람이 같은 공을 본다)."""
        b = self.layout[index]
        lead = index if b.get('lead') else b['partner']
        return float(t) + self.layout[lead].get('phase', 0.0)

    def _ball(self, b, t):
        index = b['index']
        o = self.layout[b['partner']]
        facing = math.atan2(o['y'] - b['y'], o['x'] - b['x'])
        ready = self._ball_ready(index, self.ball_clock(index, t - b.get('phase', 0.0)))
        relaxed = (-.55, .45, .5 + .06 * math.sin(TAU * .6 * t), .6)
        catch = (.75, .25, .65, .5)
        arm = _mix(relaxed, catch, ready)
        lift = .06 * ready
        return dict(pos=(b['x'], b['y'], self._stand_z(b['x'], lift)), quat=upright(facing, .1 - .15 * ready),
                    arms=_both(arm), legs=_both(_LEGS_STAND))

    # 튜브 놀이: 튜브와 함께 천천히 돌며 떠다닌다. 튜브는 수면에 뜨고 물결 따라 흔들린다.
    #   seat=False  튜브를 겨드랑이에 끼고 팔을 걸친 채 발을 젓다가, 가끔 두 손으로 물을 저어 나아간다.
    #   seat=True   튜브 구멍에 엉덩이를 넣고 뒤로 기대 앉아 다리를 튜브 앞에 걸치고 발장구를 친다.
    RING_UPRIGHT = (.40, .13)     # (튜브 중심 반지름, 굵기) [m]
    RING_SEAT = (.48, .16)

    def _tube(self, b, t):
        wander = .12 * t
        x = b['x'] + b.get('drift', 1.0) * math.cos(wander)
        y = b['y'] + b.get('drift', 1.0) * math.sin(wander)
        water = self._water(x, y)
        spin = b['facing'] + .18 * t + .25 * math.sin(.4 * t)
        rock = .07 * math.sin(TAU * .35 * t)
        legs = {}
        if b.get('seat'):
            # 7 s 중 2 s는 두 손으로 물을 철썩철썩 친다
            clock = _frac(t / 7.0) * 7.0
            splash = _smooth(min(clock - 4.5, 6.5 - clock) / .4) if 4.5 < clock < 6.5 else 0.0
            arms = {}
            for side, off in (('l', 0.0), ('r', math.pi)):
                p = TAU * 2.2 * t + off
                rest = (-.25, .95, -.1, .3)
                slap = (-.5 + .35 * math.sin(p), .8, .3, .5)
                arms[side] = _mix(rest, slap, splash)
                kick = TAU * 1.3 * t + off
                # 허벅지를 들어 무릎을 튜브 앞 테두리에 걸치고, 정강이는 테두리 밖 물속으로 내려 찬다
                legs[side] = (math.cos(.95), .2, math.sin(.95), 1.5 + .4 * math.sin(kick))
            pos = (x, y, water - .05)
            quat = upright(spin, -1.2 + rock)      # 등을 튜브 뒤 테두리에 기댄다
            ring = (x, y, water + .03)
        else:
            # 9 s 중 3 s는 튜브를 낀 채 두 팔로 번갈아 물을 젓는다
            clock = _frac(t / 9.0) * 9.0
            paddle = _smooth(min(clock - 5.0, 8.0 - clock) / .5) if 5.0 < clock < 8.0 else 0.0
            arms = {}
            for side, off in (('l', 0.0), ('r', math.pi)):
                p = TAU * 1.1 * t + off
                rest = (.05, .85, .45, 1.0 + .1 * math.sin(.8 * t + off))     # 튜브 위에 팔을 걸침
                stroke = (-.35 + .3 * math.sin(p), .7, .5 + .4 * math.cos(p), .4)
                arms[side] = _mix(rest, stroke, paddle)
                psi = TAU * .8 * t + off
                legs[side] = (.85, .15, .3 + .25 * math.sin(psi), .6 + .35 * math.sin(psi + 1))
            pos = (x, y, water - .38)
            quat = upright(spin, .1 + rock)
            ring = (x, y, water + .02)
        ring_quat = _qmul(_qaxis(_Z, spin), _qaxis(_X, rock))
        return dict(pos=pos, quat=quat, arms=arms, legs=legs, ring=(ring, ring_quat))


    # ── 모래사장에서 쉬는 사람들. 모래 경사(바다 쪽으로 내려감)만큼 몸 전체를 기울인다 ──
    SLOPE = math.atan2(sand_height(10.0) - sand_height(0.0), 10.0)

    def _on_sand(self, quat):
        return _qmul(_qaxis(_Y, -self.SLOPE), quat)

    # 타월 위 일광욕: 숨 쉬며 누워 있다가 한쪽 무릎을 세우고, 가끔 팔로 햇빛을 가린다 (20 s 주기).
    def _sunbathe(self, b, t):
        breath = math.sin(TAU * .22 * t)
        u = _frac(t / 20.0)
        knee_up = _keys(u, ((0, 0.0), (.2, 0.0), (.28, 1.0), (.7, 1.0), (.78, 0.0), (1, 0.0)))
        shade = _keys(u, ((0, 0.0), (.4, 0.0), (.47, 1.0), (.62, 1.0), (.69, 0.0), (1, 0.0)))
        rest_arm = (-.9, .35, .05, .15)
        shade_arm = (.45, .45, .75, 2.0)                     # 팔을 들어 눈 위를 가림
        flat = (1.0, .1, 0.0, .05)
        raised = (.6, .12, .8, 1.6)                          # 무릎 세움 (얼굴 = 하늘 쪽)
        legs = {'l': _mix(flat, raised, knee_up), 'r': flat}
        arms = {'l': rest_arm, 'r': _mix(rest_arm, shade_arm, shade)}
        z = sand_height(b['x']) + .11 + .008 * breath
        return dict(pos=(b['x'], b['y'], z), quat=self._on_sand(supine(b['facing'])), arms=arms, legs=legs)

    # 엎드려 책 읽기: 팔꿈치로 상체를 받치고, 종아리를 번갈아 천천히 흔든다.
    def _read(self, b, t):
        legs = {}
        for side, off in (('l', 0.0), ('r', math.pi)):
            legs[side] = (1.0, .08, 0.0, 1.0 + .65 * math.sin(TAU * .3 * t + off))
        u = _frac(t / 9.0)
        turn = _keys(u, ((0, 0.0), (.8, 0.0), (.86, 1.0), (.92, 0.0), (1, 0.0)))  # 책장 넘기기
        prop = (.35, .25, .9, 1.7)
        arms = {'l': prop, 'r': _mix(prop, (.6, .05, .75, 1.2), turn)}
        z = sand_height(b['x']) + .12
        return dict(pos=(b['x'], b['y'], z), quat=self._on_sand(prone(b['facing'], -.3)), arms=arms, legs=legs)

    # 파라솔 아래 앉아 쉬기: 두 손을 뒤로 짚고 기대어 바다를 보며 고개를 돌린다. 한쪽 무릎을 세운다.
    def _sit(self, b, t):
        look = .2 * math.sin(.13 * t)
        quat = self._on_sand(upright(b['facing'] + look, -.45))
        legs = {'l': (math.cos(1.15), .12, math.sin(1.15), .05 + .04 * math.sin(.5 * t)),
                'r': (math.cos(1.9), .15, math.sin(1.9), 1.9)}
        arms = _both((-.75, .3, -.6, .05))
        z = sand_height(b['x']) + .14
        return dict(pos=(b['x'], b['y'], z), quat=quat, arms=arms, legs=legs)

    # 비치체어에 기대 누워 쉬다가, 가끔 오른손을 입으로 가져가 음료를 마신다 (12 s 중 3 s).
    def _chair(self, b, t):
        clock = _frac(t / 12.0) * 12.0
        drink = _smooth(min(clock - 7.0, 10.0 - clock) / .7) if 7.0 < clock < 10.0 else 0.0
        rest = (-.55, .6, .35, .7)
        arms = {'l': rest, 'r': _mix(rest, (.1, .25, .95, 2.3), drink)}
        tap = .12 * math.sin(TAU * .4 * t)                   # 발 까딱이기
        legs = {'l': (math.cos(1.0), .12, math.sin(1.0), .5 + tap), 'r': (math.cos(1.0), .12, math.sin(1.0), .5 - tap)}
        z = sand_height(b['x']) + .38
        look = .12 * math.sin(.2 * t)
        return dict(pos=(b['x'], b['y'], z), quat=upright(b['facing'] + look, -.75 + .05 * drink),
                    arms=arms, legs=legs)

    # 물가 모래성 쌓기: 무릎 꿇고 앉아 두 손으로 번갈아 모래를 퍼 올린다.
    def _castle(self, b, t):
        arms = {}
        for side, off in (('l', 0.0), ('r', math.pi)):
            p = TAU * .7 * t + off
            arms[side] = (-.55 + .35 * math.sin(p), .25, .8, .5 + .4 * math.cos(p))
        z = sand_height(b['x']) + .5
        return dict(pos=(b['x'], b['y'], z), quat=self._on_sand(upright(b['facing'] + .15 * math.sin(.3 * t), .45)),
                    arms=arms, legs=_both((1.0, .15, .1, 1.65)))


# 얕은 바다 배치. 해안선 x=0, 서쪽(−x)이 바다. 수심 ≈ −0.3 − 0.1·x [m] (x=−10이면 0.7 m).
# 출항 직선(y≈0)과 암초 자리는 비워 둔다. 색: top=None이면 맨몸(웃옷 없음).
_SKIN = (0.72, 0.48, 0.32, 1)
LAYOUT = (
    dict(kind='splash', x=-10.0, y=-16.0, facing=math.pi / 2, top=(.85, .15, .4, 1), trunks=(.85, .15, .4, 1)),
    dict(kind='splash', x=-10.5, y=-13.2, facing=-math.pi / 2, phase=.4, top=None, trunks=(.2, .45, .75, 1)),
    dict(kind='crawl', x=-18.0, y=-21.0, radius=3.5, top=None, trunks=(.1, .1, .12, 1)),
    dict(kind='float', x=-17.0, y=14.0, facing=math.pi * .9, top=(.95, .8, .2, 1), trunks=(.95, .8, .2, 1)),
    dict(kind='dive', x=-23.0, y=21.0, facing=math.pi, top=None, trunks=(.15, .55, .35, 1)),
    dict(kind='breast', x=-19.5, y=-31.0, radius=3.0, phase=1.0, top=(.55, .25, .7, 1), trunks=(.55, .25, .7, 1)),
    dict(kind='wave', x=-8.5, y=9.0, facing=0.0, top=(.9, .45, .2, 1), trunks=(.25, .7, .75, 1)),
    dict(kind='ball', x=-11.5, y=25.5, partner=8, lead=True, top=None, trunks=(.75, .22, .18, 1)),
    dict(kind='ball', x=-13.0, y=31.0, partner=7, top=(.25, .7, .75, 1), trunks=(.25, .7, .75, 1)),
    dict(kind='tread', x=-21.0, y=8.0, facing=.3, phase=2.0, top=None, trunks=(.35, .35, .85, 1)),
    dict(kind='jump', x=-11.5, y=-25.0, facing=math.pi, top=(.7, .55, .3, 1), trunks=(.1, .14, .2, 1)),
    dict(kind='wade', x=-9.0, y=42.0, span=12.0, top=(.95, .95, .95, 1), trunks=(.2, .3, .55, 1)),
    dict(kind='tube', x=-20.0, y=-8.0, facing=.5, top=(.95, .4, .6, 1), trunks=(.95, .4, .6, 1),
         ring=((.98, .45, .1, 1), (.98, .95, .92, 1))),
    dict(kind='tube', seat=True, x=-16.0, y=20.0, facing=-2.0, phase=3.0, top=None, trunks=(.9, .75, .15, 1),
         ring=((.15, .6, .9, 1), (.98, .95, .92, 1))),
    # 모래사장 (x 0~12). 해안 행인이 걷는 x≈4~5, y −2~16 과 배 대기 자리(y≈0)는 비운다.
    # towel_shift: 타월 중심을 facing 쪽으로 옮기는 거리. parasol: (dx, dy, 색).
    dict(kind='sunbathe', x=7.0, y=-12.0, facing=0.0, top=(.9, .2, .3, 1), trunks=(.9, .2, .3, 1),
         towel=(.95, .55, .65, 1), parasol=(1.2, -1.15, (.95, .35, .2, 1))),
    dict(kind='sunbathe', x=7.0, y=-14.3, facing=0.0, phase=9.0, top=None, trunks=(.15, .3, .6, 1),
         towel=(.95, .85, .3, 1)),
    dict(kind='read', x=5.5, y=22.0, facing=math.pi, top=(.3, .75, .5, 1), trunks=(.3, .75, .5, 1),
         towel=(.35, .55, .9, 1), book=True),
    dict(kind='sit', x=8.0, y=26.0, facing=math.pi, top=(.95, .95, .95, 1), trunks=(.2, .2, .25, 1),
         towel=(.4, .8, .8, 1), towel_shift=.45, parasol=(.9, .7, (.2, .6, .9, 1)), cooler=True),
    dict(kind='sit', x=8.0, y=27.4, facing=math.pi, phase=4.0, top=(.95, .6, .2, 1), trunks=(.95, .6, .2, 1),
         towel=(.9, .4, .5, 1), towel_shift=.45),
    dict(kind='chair', x=8.5, y=-24.0, facing=math.pi, top=None, trunks=(.6, .2, .2, 1),
         chair=True, parasol=(.7, -.95, (.95, .9, .3, 1))),
    dict(kind='castle', x=2.0, y=-19.0, facing=math.pi, top=(.95, .8, .2, 1), trunks=(.2, .5, .85, 1),
         castle=True),
)
LAYOUT = tuple(dict(entry, index=i) for i, entry in enumerate(LAYOUT))
BEACH_KINDS = ('sunbathe', 'read', 'sit', 'chair', 'castle')


# 몸 종류 (2026-12-07 태수, MakeHuman 몸): 웃옷과 하의 색이 같으면 원피스 수영복 → 여성, 맨몸(top=None) → 남성,
#   티셔츠 + 반바지는 번호 홀짝으로 나눈다. 같은 성별 안에서 체형을 돌려 쓴다. body= 로 직접 고를 수도 있다.
_MALE = ('male', 'male_heavy', 'male_slim')
_FEMALE = ('female', 'female_slim', 'female_heavy')


def body_style(b):
    """배치 한 줄 → (MakeHuman 몸 종류, 색 영역별 rgba). sim.world.mh_body.palette 참고."""
    from sim.world import mh_body

    top, trunks, i = b.get('top'), b['trunks'], b['index']
    swimsuit = top is not None and tuple(top) == tuple(trunks)
    female = swimsuit or (top is not None and i % 2 == 1)
    variant = b.get('body') or (_FEMALE if female else _MALE)[i % 3]
    colors = mh_body.palette(top, trunks, skin=_SKIN, legs='short', sleeves=not swimsuit)
    return variant, colors

# 배 항로로 옮기는 물놀이 사람들 (2026-12-28 동경): 헤엄치거나 떠 있는 사람만 (모래를 딛고 선 사람은 깊은 곳에 못 간다).
#   (LAYOUT 번호, 항로에서 옆으로 벗어난 거리 [m]). 출항 쪽부터 차례로 고르게 놓는다
ON_ROUTE = ((12, 2.0), (2, -2.5), (9, 1.5), (3, -2.0), (5, 2.5), (13, -1.5), (4, 2.0))
ON_ROUTE_START, ON_ROUTE_GOAL = 8.0, 12.0   # 출항 지점·익수자에서 적어도 이만큼 떨어뜨린다 [m]
ON_ROUTE_GAP = 6.0                          # 옮긴 사람끼리 적어도 이만큼 띄운다 [m]. 짧은 항로에는 덜 옮긴다
ON_ROUTE_CLEAR = 4.0                        # 바위 겉에서 적어도 이만큼 [m] (나란하면 배가 지나갈 틈이 없다)


def bathers_on_route(start_xy, goal_xy, rocks=(), layout=LAYOUT):
    """layout 에서 ON_ROUTE 사람들을 start → goal 항로 위로 옮긴 배치. 자리가 없는 사람은 원래 자리에 둔다.
    rocks: 피할 바위 (x, y, 반지름) 목록."""
    start, goal = np.asarray(start_xy, dtype=float)[:2], np.asarray(goal_xy, dtype=float)[:2]
    length = float(np.linalg.norm(goal - start))
    room = length - ON_ROUTE_START - ON_ROUTE_GOAL
    if room <= 0:
        return layout
    along = (goal - start) / length
    left = np.array([-along[1], along[0]])
    count = min(len(ON_ROUTE), int(room // ON_ROUTE_GAP) + 1)
    out = list(layout)
    for k, (index, side) in enumerate(ON_ROUTE[:count]):
        base = ON_ROUTE_START + room * (k + .5) / count
        reach = layout[index].get('radius', 0.) + ON_ROUTE_CLEAR
        slack = room / count / 2
        for shift, sign in sorted(((d, e) for d in np.linspace(-slack, slack, 21) for e in (1, -1)),
                                  key=lambda v: (abs(v[0]), -v[1])):
            spot = start + along * (base + shift) + left * side * sign
            if all(math.hypot(spot[0] - x, spot[1] - y) >= r + reach for x, y, r in rocks):
                out[index] = dict(layout[index], x=float(spot[0]), y=float(spot[1]))
                break
    return tuple(out)


# 항로 수영자 (2026-12-04 태수): 출항 지점 → 익수자 항로 위. 화면 전용 (배 회피는 나중에 카메라 학습으로 한다).
ROUTE_SWIMMER_AT = .25        # 출항 지점에서 익수자까지 거리의 이 비율 지점에 둔다
ROUTE_SWIMMER_CLEAR = 20.0    # 출항 지점·익수자에서 적어도 이만큼 떨어뜨린다 [m]. 안 되면 두지 않는다
ROUTE_SWIMMER_SPAN = 8.0      # 항로에서 양옆으로 헤엄쳐 나가는 거리 [m] (타원 긴 반지름)


def route_swimmer_layout(start_xy, goal_xy):
    """start → goal 항로를 가로지르며 헤엄치는 사람 배치 (Bathers layout). 항로가 짧으면 빈 배치."""
    start, goal = np.asarray(start_xy, dtype=float)[:2], np.asarray(goal_xy, dtype=float)[:2]
    gap = goal - start
    length = float(np.linalg.norm(gap))
    distance = max(ROUTE_SWIMMER_AT * length, ROUTE_SWIMMER_CLEAR)
    if length - distance < ROUTE_SWIMMER_CLEAR:
        return ()
    x, y = start + gap / length * distance
    return (dict(kind='lap', x=float(x), y=float(y), axis=math.atan2(gap[1], gap[0]) + math.pi / 2,
                 half_length=ROUTE_SWIMMER_SPAN, half_width=1.5, speed=.8, top=None, trunks=(.95, .3, .1, 1),
                 index=0),)


class Bathers:
    """하나개 물놀이 사람들. CoastalMap이 build·bind·animate를 그대로 넘긴다."""

    BALL = 'hanagae_beach_ball'

    def __init__(self, layout=LAYOUT, *, surface_height=None, prefix='hanagae_bather', interval=UPDATE_INTERVAL):
        if surface_height is None:
            def surface_height(x, y, t):
                return config.WaterParams.SURFACE_Z
        self.layout = layout
        self.motions = Motions(layout, surface_height)
        self.prefix = prefix
        self.interval = float(interval)
        self._mocap = []          # 사람마다 [몸통, SEGMENTS...] mocap 번호
        self._ball = None
        self._last = None
        self._ball_lead = next((b['index'] for b in layout if b['kind'] == 'ball' and b.get('lead')), None)

    def name(self, index):
        return f'{self.prefix}_{index}'

    def build(self, spec):
        import mujoco
        from sim.world import mh_body
        from sim.world.keypoints import add_segment_sites

        sk = skeleton()
        visual = dict(group=config.Groups.VISUAL, contype=0, conaffinity=0, mass=0.0)
        for b in self.layout:
            name = self.name(b['index'])
            (root, *limbs), _hands = solve(self.motions.pose(b['index'], 0.0))
            spec.worldbody.add_body(name=name, pos=root[0], quat=root[1], mocap=True)
            for seg, (pos, quat) in zip(SEGMENTS, limbs):
                spec.worldbody.add_body(name=f'{name}_{seg}', pos=pos, quat=quat, mocap=True)
            variant, colors = body_style(b)
            bones = {'torso': name, **{seg: f'{name}_{seg}' for seg in SEGMENTS}}
            mh_body.add_person(spec, name, bones, colors, variant=variant, s=sk.s, g=sk.g, lod='low')
            add_segment_sites(spec, name)   # 자세추정 표준 17점 (화면에 안 보이는 표시점)
            if b['kind'] == 'tube':
                self._build_ring(spec, b, visual)
            if b['kind'] in BEACH_KINDS:
                self._build_props(spec, b, visual)
        if self._ball_lead is not None:
            ball = spec.worldbody.add_body(name=self.BALL, pos=self.motions.ball_position(self._ball_lead, 0.0),
                                           mocap=True)
            ball.add_geom(name=f'{self.BALL}_shell', type=mujoco.mjtGeom.mjGEOM_SPHERE, size=(.2, 0, 0),
                          rgba=(.95, .95, .95, 1), **visual)
            for k, rgba in enumerate(((.9, .15, .15, 1), (.15, .35, .9, 1), (.95, .8, .1, 1))):
                ball.add_geom(name=f'{self.BALL}_stripe_{k}', type=mujoco.mjtGeom.mjGEOM_ELLIPSOID,
                              size=(.205, .07, .205), quat=_qaxis(_Z, k * math.pi / 3), rgba=rgba, **visual)

    def _build_ring(self, spec, b, visual):
        """튜브: 캡슐 16개를 둥글게 이어 도넛 모양. 두 색을 두 칸씩 번갈아 칠한다."""
        import mujoco

        radius, thick = self.motions.RING_SEAT if b.get('seat') else self.motions.RING_UPRIGHT
        pos, quat = self.motions.pose(b['index'], 0.0)['ring']
        body = spec.worldbody.add_body(name=f"{self.name(b['index'])}_tube", pos=pos, quat=quat, mocap=True)
        count = 16
        points = [(radius * math.cos(TAU * k / count), radius * math.sin(TAU * k / count), 0.0)
                  for k in range(count + 1)]
        for k in range(count):
            body.add_geom(name=f"{self.name(b['index'])}_tube_{k}", type=mujoco.mjtGeom.mjGEOM_CAPSULE,
                          fromto=(*points[k], *points[k + 1]), size=(thick, 0, 0),
                          rgba=b['ring'][(k // 2) % 2], **visual)

    def _build_props(self, spec, b, visual):
        """모래사장 소품: 타월·파라솔·비치체어·모래성·책·아이스박스. 움직이지 않으므로 바닥에 바로 붙인다."""
        import mujoco

        G = mujoco.mjtGeom
        name = self.name(b['index'])
        f = b['facing']
        c, s = math.cos(f), math.sin(f)
        yaw = _qaxis(_Z, f)
        on_sand = _qmul(_qaxis(_Y, -Motions.SLOPE), yaw)

        def local(dx, dy, dz):
            """사람 기준 (앞, 왼쪽, 모래 위 높이) → 월드."""
            x, y = b['x'] + c * dx - s * dy, b['y'] + s * dx + c * dy
            return (x, y, sand_height(x) + dz)

        def geom(label, kind, pos, size, rgba, quat=(1.0, 0.0, 0.0, 0.0)):
            spec.worldbody.add_geom(name=f'{name}_{label}', type=kind, pos=pos, size=size, rgba=rgba,
                                    quat=quat, **visual)

        if 'towel' in b:
            geom('towel', G.mjGEOM_BOX, local(b.get('towel_shift', -.05), 0, .012), (.95, .45, .01),
                 b['towel'], on_sand)
        if 'parasol' in b:
            dx, dy, rgba = b['parasol']
            px, py = b['x'] + dx, b['y'] + dy
            base = sand_height(px)
            geom('parasol_pole', G.mjGEOM_CYLINDER, (px, py, base + 1.05), (.025, 1.1, 0), (.92, .92, .92, 1))
            geom('parasol_top', G.mjGEOM_ELLIPSOID, (px, py, base + 2.15), (1.15, 1.15, .22), rgba)
            geom('parasol_tip', G.mjGEOM_SPHERE, (px, py, base + 2.4), (.05, 0, 0), (.92, .92, .92, 1))
        if b.get('chair'):
            wood, cloth = (.55, .38, .22, 1), (.15, .45, .7, 1)
            geom('chair_seat', G.mjGEOM_BOX, local(.1, 0, .28), (.32, .28, .03), cloth, yaw)
            geom('chair_back', G.mjGEOM_BOX, local(-.42, 0, .5), (.03, .28, .3), cloth,
                 _qmul(yaw, _qaxis(_Y, -.75)))
            for k, (dx, dy) in enumerate(((.35, .25), (.35, -.25), (-.2, .25), (-.2, -.25))):
                geom(f'chair_leg_{k}', G.mjGEOM_CYLINDER, local(dx, dy, .13), (.015, .14, 0), wood)
            for k, dy in enumerate((.31, -.31)):
                geom(f'chair_arm_{k}', G.mjGEOM_BOX, local(.05, dy, .45), (.25, .02, .02), wood, yaw)
        if b.get('castle'):
            wet = (.72, .62, .42, 1)
            geom('castle_base', G.mjGEOM_CYLINDER, local(.6, 0, .06), (.32, .06, 0), wet)
            geom('castle_keep', G.mjGEOM_CYLINDER, local(.6, 0, .3), (.14, .2, 0), wet)
            geom('castle_keep_top', G.mjGEOM_ELLIPSOID, local(.6, 0, .52), (.12, .12, .07), wet)
            for k, (dx, dy) in enumerate(((.2, .2), (.2, -.2), (-.2, .2), (-.2, -.2))):
                geom(f'castle_tower_{k}', G.mjGEOM_CYLINDER, local(.6 + dx, dy, .2), (.07, .13, 0), wet)
            geom('castle_flag', G.mjGEOM_BOX, local(.6, .05, .66), (.005, .05, .03), (.9, .15, .15, 1), yaw)
            geom('castle_pole', G.mjGEOM_CYLINDER, local(.6, 0, .6), (.006, .08, 0), (.9, .9, .9, 1))
            geom('bucket', G.mjGEOM_CYLINDER, local(.25, .5, .1), (.1, .1, 0), (.9, .2, .2, 1))
        if b.get('book'):
            geom('book', G.mjGEOM_BOX, local(.78, 0, .03), (.11, .15, .015), (.95, .93, .88, 1), on_sand)
        if b.get('cooler'):
            geom('cooler', G.mjGEOM_BOX, local(-.3, -.9, .17), (.25, .18, .17), (.2, .55, .85, 1), yaw)
            geom('cooler_lid', G.mjGEOM_BOX, local(-.3, -.9, .35), (.26, .19, .02), (.95, .95, .95, 1), yaw)

    def bind(self, model):
        self._mocap = []
        for b in self.layout:
            name = self.name(b['index'])
            ids = [name] + [f'{name}_{seg}' for seg in SEGMENTS]
            if b['kind'] == 'tube':
                ids.append(f'{name}_tube')
            self._mocap.append([int(model.body(n).mocapid[0]) for n in ids])
        self._ball = int(model.body(self.BALL).mocapid[0]) if self._ball_lead is not None else None
        self._last = None

    def animate(self, model, data, *, force=False):
        """data.time의 자세로 mocap을 옮긴다. 같은 시각 근처(interval 안)면 건너뛴다."""
        if not self._mocap:
            return
        t = float(data.time)
        if not force and self._last is not None and 0.0 <= t - self._last < self.interval:
            return
        self._last = t
        for b, ids in zip(self.layout, self._mocap):
            pose = self.motions.pose(b['index'], t)
            segments, _hands = solve(pose)
            if 'ring' in pose:
                segments.append(pose['ring'])
            for mocap, (pos, quat) in zip(ids, segments):
                data.mocap_pos[mocap] = pos
                data.mocap_quat[mocap] = quat
        if self._ball is not None:
            clock = self.motions.ball_clock(self._ball_lead, t)
            data.mocap_pos[self._ball] = self.motions.ball_position(self._ball_lead, clock)
            data.mocap_quat[self._ball] = _qaxis(_unit((.3, 1.0, .2)), 4.0 * t)

    def mocap_ids(self, index):
        return list(self._mocap[index])


def bather_positions(layout=LAYOUT):
    """배치 중심 (x, y) 배열. 테스트·맵 확인용."""
    return np.array([(b['x'], b['y']) for b in layout], dtype=float)
