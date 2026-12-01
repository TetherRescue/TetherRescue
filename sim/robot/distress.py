"""물에 빠진 사람 vs 수영하는 사람 판정 (담당: 동경). 2026-12-01 시작, 1단계 = 정답 관절점 + 규칙.

목표: 여러 사람 중 누가 위험한지 가린다. 사진 한 장이 아니라 몇 초 동안의 관절점 흐름으로 본다.
판정은 세 단계다.
  NORMAL  수영·물놀이
  WATCH   주의 (얼굴을 위로 하고 오래 가만히 떠 있음 등, 맞히기 어려운 경우를 억지로 가르지 않는다)
  DANGER  위험 (허우적, 물속에서 안 나옴, 얼굴 묻고 움직임 없음)
어려운 짝은 구별하지 않고 시간 규칙으로 처리한다 (2026-12-01 동경 결정):
  잠수 vs 가라앉음 → 물속에서 SUBMERGED_ALARM 초 넘게 안 나오면 DANGER
  편히 뜬 사람 vs 의식 잃고 뜬 사람 → 얼굴 위 + 가만히 = WATCH, 얼굴 아래 + 가만히 = DANGER

이 단계는 시뮬레이터 정답 관절점을 쓴다 (몸 일부가 물속이어도 안다). 카메라로 바꿀 때는 보이는 부위만으로
같은 단서를 다시 만들어야 한다 (person_camera.py, 다음 단계).

정답 관절점 출처:
  bathers_track   하나개 물놀이 사람 (가영 bathers.py, 물리 없는 동작) → 정답 NORMAL
  struggle_track  허우적대는 익수자 (가영 struggle.py, 물리 계산)        → 정답 DANGER
  passive_track   가만히 떠 있는 사람 (Human 만, 물리 계산)              → 정답 WATCH 이상
"""
import dataclasses
import math

import numpy as np

from sim import config

SAMPLE_DT = .1   # 관절점 흐름 간격 [s] = 카메라 10 Hz 와 같게


@dataclasses.dataclass
class Observation:
    """한 사람의 한 시각 관절점 (월드 좌표 [m])."""
    time: float
    head: np.ndarray       # 머리 중심
    pelvis: np.ndarray     # 몸 원점 (허리)
    hands: np.ndarray      # (2, 3) 왼손, 오른손
    feet: np.ndarray       # (2, 3)
    face_up: float         # 얼굴 방향과 위쪽의 내적: +1 하늘을 봄, −1 물속을 봄
    surface: float         # 그 자리 수면 높이


# ── 정답 관절점 출처 ──────────────────────────────────────────

def _qrot(q, v):
    from sim.world.bathers import _qrot as rotate
    return np.asarray(rotate(q, v))


def bather_observation(motions, index, t, surface_height):
    """하나개 물놀이 사람 index 번의 시각 t 관절점 (가영 bathers.py 동작 식 그대로, 물리 없음)."""
    from sim.world.bathers import SEGMENTS, skeleton, solve

    sk = skeleton()
    pose = motions.pose(index, t)
    (root, *limbs), hands = solve(pose)
    pos, q = np.asarray(root[0]), root[1]
    feet = []
    for side in ('l', 'r'):
        shin_pos, shin_q = limbs[SEGMENTS.index(f'shin_{side}')]
        feet.append(np.asarray(shin_pos) + _qrot(shin_q, sk.sides[side]['shin']))
    head = pos + _qrot(q, np.asarray(config.Human.HEAD_POS_B) * sk.s)
    return Observation(float(t), head, pos, np.array([hands['l'], hands['r']]), np.array(feet),
                       float(_qrot(q, (0., 0., 1.))[2]), float(surface_height(pos[0], pos[1], t)))


def human_observation(data, human, struggle, surface_height, grip_sites=None):
    """물리로 계산하는 사람(Human)의 지금 관절점. struggle 이 있으면 손·발은 허우적 팔다리 그림 위치,
    없으면 손 = grip_sites (왼손, 오른손 site 번호)."""
    s = human.length_scale
    rotation, pos = data.xmat[human.body_id].reshape(3, 3), data.xpos[human.body_id].copy()
    if struggle is not None:
        segments = struggle.limb_segments(data, struggle.intensity(data))
        hands = [segments[2][1], segments[8][1]]   # 한쪽마다 [위팔, 아래팔, 손, 허벅지, 정강이, 발]
        feet = [segments[5][1], segments[11][1]]
    else:
        hands = [data.site_xpos[i].copy() for i in grip_sites]
        feet = [pos + rotation @ (np.asarray(getattr(config.Human, f'LEG_{side}_FROMTO_B')[1]) * s) for side in 'LR']
    head = pos + rotation @ (np.asarray(config.Human.HEAD_POS_B) * s)
    return Observation(float(data.time), head, pos, np.array(hands), np.array(feet), float(rotation[2, 2]),
                       float(surface_height(pos[0], pos[1], data.time)))


def bathers_track(index, seconds, *, waves=None, start=0.):
    """하나개 물놀이 사람 index 번의 관절점 흐름 (물리 없이 동작 식으로 계산)."""
    from sim.water.water import wave_height
    from sim.world.bathers import LAYOUT, Motions

    waves = config.WaterParams.WAVES_CALM if waves is None else waves

    def surface(x, y, t):
        return wave_height(x, y, t, waves)

    motions = Motions(LAYOUT, surface)
    return [bather_observation(motions, index, float(t), surface) for t in np.arange(start, start + seconds, SAMPLE_DT)]


def _physics_track(seconds, waves, struggle):
    """물에 사람 한 명만 띄워 물리로 계산한 관절점 흐름. struggle=True 면 허우적 (구명환 없음 → 계속)."""
    from sim.water.water import Water, wave_height
    from sim.world.human import Human
    from sim.world.victim import make_victim
    from sim.world.world import advance_world, build_world

    waves = config.WaterParams.WAVES_CALM if waves is None else waves
    if struggle:
        human, motion = make_victim((0., 0.), 0.)
    else:
        human, motion = Human(position=(0., 0., config.WaterParams.SURFACE_Z - .03), grip_sites=True), None
    water = Water(waves=waves, floating_bodies=[config.Names.HUMAN_BODY], include_boat=False)
    world = build_world(parts=(water, human) + ((motion,) if motion is not None else ()))
    data = world.data
    grips = [world.model.site(name).id for name in (config.Names.HUMAN_GRIP_L_SITE, config.Names.HUMAN_GRIP_R_SITE)]

    def surface(x, y, t):
        return wave_height(x, y, t, waves)

    track, next_sample = [], 0.
    while data.time < seconds:
        if data.time >= next_sample - 1e-9:
            next_sample += SAMPLE_DT
            track.append(human_observation(data, human, motion, surface, grips))
        advance_world(world)
    return track


def struggle_track(seconds, *, waves=None):
    return _physics_track(seconds, waves, True)


def passive_track(seconds, *, waves=None):
    return _physics_track(seconds, waves, False)


# ── 단서 ──────────────────────────────────────────────

WINDOW = 4.0   # 단서를 계산하는 최근 시간 [s]


@dataclasses.dataclass
class Cues:
    head_height: float     # 머리 중심의 수면 위 높이 평균 [m]
    head_under: float      # 머리가 물에 잠긴 시간 비율 0~1 (자유형처럼 얼굴만 담근 것도 포함)
    hidden_seconds: float  # 지금까지 몸 전체가 계속 물속에 있는 시간 [s] (가장 높은 부위가 HIDDEN_DEPTH 보다 깊음)
    tilt: float            # 몸(골반→머리)이 세로에서 기운 각 평균 [deg]. 0 = 서 있음, 90 = 누움
    progress: float        # 창 동안 골반이 나아간 속도 [m/s] (알짜 이동 / 시간)
    arm_speed: float       # 손의 골반 대비 속력 평균 [m/s]
    arm_rhythm: float      # 손 높이 흐름의 규칙성 0~1 (자기상관 최댓값, 0.4~2.5 s 주기). 참고용, 규칙에는 안 씀 (공백 있으면 부정확)
    hands_high: float      # 창 동안 손이 수면 위로 가장 높이 올라간 높이 [m]
    face_up: float         # 얼굴 방향 평균 (+1 위, −1 아래)


HEAD_UNDER = -.08   # 머리 중심이 수면 아래 이만큼이면 머리가 잠긴 것 [m] (머리 반지름 약 0.1)
HEAD_RADIUS = .1    # 머리 꼭대기 = 머리 중심 + 이 값 [m] (근사)
# 몸 전체가 물속 = 가장 높은 부위(머리 꼭대기·손·발·골반)가 수면 아래 이만큼보다 깊음 [m].
# 머리만 보면 자유형(얼굴을 담금, 머리 중심 −0.09 m)이 계속 '잠김'이라 사라진 것으로 오판했다 (2026-12-01 측정).
# 카메라로 봐도 몸 어딘가가 수면 가까이 보이면 사라진 게 아니다.
HIDDEN_DEPTH = .15


def top_height(o):
    """몸에서 가장 높은 부위의 수면 위 높이 [m]."""
    return max(o.head[2] + HEAD_RADIUS, o.hands[:, 2].max(), o.feet[:, 2].max(), o.pelvis[2]) - o.surface


def _rhythm(signal, dt):
    x = np.asarray(signal, float) - np.mean(signal)
    if len(x) < 8 or np.allclose(x, 0):
        return 0.
    full = np.correlate(x, x, mode='full')[len(x) - 1:]
    full = full / full[0]
    lo, hi = int(round(.4 / dt)), min(len(x) - 2, int(round(2.5 / dt)))
    if hi <= lo:
        return 0.
    # 겹치는 길이가 줄어드는 만큼 보정 (짧은 창에서 긴 주기가 불리하지 않게)
    n = len(x)
    lags = np.arange(lo, hi + 1)
    corrected = full[lo:hi + 1] * n / (n - lags)
    return float(np.clip(corrected.max(), 0., 1.))


def cues(track, *, window=WINDOW):
    """흐름의 마지막 window 초로 단서를 계산한다."""
    end = track[-1].time
    recent = [o for o in track if o.time > end - window - 1e-9]
    head = np.array([o.head[2] - o.surface for o in recent])
    axis = np.array([o.head - o.pelvis for o in recent])
    tilt = np.degrees(np.arccos(np.clip(axis[:, 2] / np.linalg.norm(axis, axis=1), -1, 1)))
    pelvis = np.array([o.pelvis for o in recent])
    span = max(recent[-1].time - recent[0].time, SAMPLE_DT)
    rel = np.array([o.hands - o.pelvis for o in recent])            # (n, 2, 3)
    # 손 속도는 바로 이어진 관측끼리만 (카메라가 띄엄띄엄 보면 공백을 0.1초로 나눠 속도가 부풀었다, 2026-12-01)
    times = np.array([o.time for o in recent])
    joined = np.diff(times) < 1.5 * SAMPLE_DT
    if joined.any():
        speed = np.linalg.norm(np.diff(rel, axis=0)[joined], axis=2) / np.diff(times)[joined][:, None]
    else:
        speed = np.zeros((1, 2))
    hands_z = np.array([o.hands[:, 2] - o.surface for o in recent])
    hidden = 0.
    for o in reversed(track):
        if top_height(o) >= -HIDDEN_DEPTH:
            break
        hidden = end - o.time + SAMPLE_DT
    return Cues(head_height=float(head.mean()), head_under=float(np.mean(head < HEAD_UNDER)), hidden_seconds=hidden,
                tilt=float(tilt.mean()), progress=float(np.linalg.norm(pelvis[-1, :2] - pelvis[0, :2]) / span),
                arm_speed=float(speed.mean()),
                arm_rhythm=max(_rhythm(hands_z[:, 0], SAMPLE_DT), _rhythm(hands_z[:, 1], SAMPLE_DT)),
                hands_high=float(hands_z.max()), face_up=float(np.mean([o.face_up for o in recent])))


# ── 판정 ──────────────────────────────────────────────

NORMAL, WATCH, DANGER = 'NORMAL', 'WATCH', 'DANGER'
LEVELS = (NORMAL, WATCH, DANGER)

# 기준값. 2026-12-01 하나개 물놀이 11종·허우적·가만히 뜬 사람의 정답 관절점 단서 분포로 정함 (잔잔한 물, 60초).
SUBMERGED_ALARM = 15.0   # 몸 전체가 이만큼 [s] 계속 물속이면 DANGER (잠수 vs 가라앉음을 가르지 않는다)
UPRIGHT_TILT = 50.0      # 이보다 덜 기울면 선 자세 [deg] (허우적 21°, 선헤엄 3°, 자유형·평영 86~93°)
STANDING_HEAD = .35      # 머리가 수면 위 이보다 높으면 얕은 물에 서 있음 [m] (물장구·손 흔들기 0.58~1.03, 허우적 0.04)
STILL_PROGRESS = .1      # 이보다 느리면 제자리 [m/s] (자유형 0.77, 평영 0.54)
FRANTIC_ARMS = 1.3       # 손이 이보다 빠르면 허우적 [m/s] (허우적 2.1~2.6, 선헤엄 0.76, 물장구 1.4는 서 있음)
STILL_ARMS = .3          # 손이 이보다 느리면 가만히 [m/s] (가만히 뜬 사람 0.0, 편히 뜬 사람 0.2)
FACE_DOWN, FACE_UP = -.5, .5
STRUGGLE_CONFIRM = 3.0   # 허우적 조건이 최근 이 시간 [s] 중 STRUGGLE_SHARE 이상이면 DANGER
STRUGGLE_SHARE = .7      # (공황 주기에 가라앉는 1~2초 동안 팔이 느려져도 끊기지 않게)
STILL_ALARM = 10.0       # 얼굴 아래 + 가만히 이만큼 [s] 이면 DANGER, 얼굴 위 + 가만히 이만큼이면 WATCH
WATCH_RELEASE = 5.0      # WATCH 조건이 이만큼 [s] 없으면 NORMAL 로 돌아간다


COVERAGE = .4           # 최근 WINDOW 안에 관측이 이 비율보다 적으면 단서를 내지 않는다 (카메라가 띄엄띄엄 볼 때)
GAP_RESET = 1.0          # 관측이 이 시간 [s] 보다 오래 끊기면 '계속 가만히' 세던 시간을 처음부터 다시 센다
STRUGGLE_MIN_SEEN = 1.0  # 허우적 확인에 필요한 최소 관측 [s] (최근 STRUGGLE_CONFIRM 초 안에서)


class DistressJudge:
    """한 사람의 관절점을 시간 순서로 받아 NORMAL/WATCH/DANGER 를 낸다. DANGER 는 한 번 나면 유지한다
    (허우적대던 사람이 조용해지는 건 힘이 빠진 것일 수 있어 더 위험하다).

    카메라가 볼 때만 관측이 들어온다 (2026-12-01 동경: 비전 카메라에 들어오는 사람만 판단).
      update(관측)   보였다
      missing(시각)  카메라가 그 사람 자리를 보는데 안 보였다 → 물에 잠긴 증거. SUBMERGED_ALARM 넘으면 DANGER
      (시야 밖이면 아무것도 부르지 않는다 = 모름)
    """

    def __init__(self):
        self.track = []
        self.level = NORMAL
        self.reason = ''
        self.code = ''               # 화면용 영어 이유 (MuJoCo 글꼴은 한글이 안 나온다)
        self.danger_since = None
        self.cues = None
        self.last_seen = None        # 마지막으로 보인 시각
        self.absent_since = None     # 보는데 안 보이기 시작한 시각
        self._struggle = []          # (시각, 허우적 조건)
        self._still_down_since = self._still_up_since = self._watch_off_since = None

    def _danger(self, now, reason, code):
        self.level, self.reason, self.code, self.danger_since = DANGER, reason, code, now

    def missing(self, time):
        """카메라가 이 사람 자리를 보는데 안 보였다. 한 번도 본 적 없으면 무시."""
        if self.last_seen is None:
            return self.level
        if self.absent_since is None:
            self.absent_since = self.last_seen
        absent = time - self.absent_since
        if self.level != DANGER and absent >= SUBMERGED_ALARM:
            self._danger(time, f'보는데 {absent:.0f}초 안 보임 (물속)', f'not seen for {absent:.0f} s (under water)')
        return self.level

    def update(self, observation):
        now = observation.time
        if self.last_seen is not None and now - self.last_seen > GAP_RESET + 1e-9:
            # '계속 가만히' 는 이어서 봐야 안다. 허우적 기록은 지우지 않는다: 최근 STRUGGLE_CONFIRM 초 동안 본 장면의
            # 대부분이 허우적이면 충분하다 (1초씩 끊어 보면 확인을 영영 못 채웠다, 2026-12-01)
            self._still_down_since = self._still_up_since = None
        self.last_seen, self.absent_since = now, None
        self.track.append(observation)
        while self.track[0].time < now - WINDOW - SUBMERGED_ALARM - 1.:   # 물속 시간 셀 만큼만 남긴다
            self.track.pop(0)
        recent = sum(o.time > now - WINDOW - 1e-9 for o in self.track)
        if now - self.track[0].time < WINDOW - 1e-9 or recent < COVERAGE * WINDOW / SAMPLE_DT:
            return self.level   # 단서를 낼 만큼 쌓일 때까지
        c = self.cues = cues(self.track)
        upright = c.tilt < UPRIGHT_TILT and c.head_height < STANDING_HEAD
        frantic = upright and c.progress < STILL_PROGRESS and c.arm_speed > FRANTIC_ARMS
        self._struggle.append((now, frantic))
        self._struggle = [(t, f) for t, f in self._struggle if t > now - STRUGGLE_CONFIRM - 1e-9]
        enough = (self._struggle[-1][0] - self._struggle[0][0] >= STRUGGLE_CONFIRM - SAMPLE_DT - 1e-9
                  and len(self._struggle) >= STRUGGLE_MIN_SEEN / SAMPLE_DT)
        struggling = enough and np.mean([f for _, f in self._struggle]) >= STRUGGLE_SHARE
        # 물속에 있는지는 보지 않는다: 파도에 몸 전체가 0.5초씩 잠겨 가만히 센 시간이 끊겼다 (2026-12-01, 파도 속 가만히 뜬 사람).
        # 오래 물속인 경우는 SUBMERGED_ALARM 이 따로 본다.
        still = c.progress < STILL_PROGRESS and c.arm_speed < STILL_ARMS
        down, up = still and c.face_up < FACE_DOWN, still and c.face_up > FACE_UP
        self._still_down_since = (self._still_down_since if self._still_down_since is not None else now) if down else None
        self._still_up_since = (self._still_up_since if self._still_up_since is not None else now) if up else None
        still_down = 0. if self._still_down_since is None else now - self._still_down_since + SAMPLE_DT
        still_up = 0. if self._still_up_since is None else now - self._still_up_since + SAMPLE_DT

        if self.level == DANGER:
            return self.level
        if c.hidden_seconds >= SUBMERGED_ALARM:
            self._danger(now, f'물속에서 {c.hidden_seconds:.0f}초 안 나옴', f'under water {c.hidden_seconds:.0f} s')
        elif struggling:
            self._danger(now, '허우적 (선 자세·제자리·팔 빠름)', 'struggling (upright, in place, fast arms)')
        elif still_down >= STILL_ALARM - 1e-9:
            self._danger(now, f'얼굴 묻고 {still_down:.0f}초 움직임 없음', 'face down, not moving')
        elif still_up >= STILL_ALARM - 1e-9:
            self.level, self.reason, self.code = WATCH, f'얼굴 위로 {still_up:.0f}초 가만히 뜸', 'face up, not moving'
            self._watch_off_since = None
        elif self.level == WATCH:
            self._watch_off_since = self._watch_off_since if self._watch_off_since is not None else now
            if now - self._watch_off_since >= WATCH_RELEASE - 1e-9:
                self.level, self.reason, self.code = NORMAL, '', ''
        return self.level


def judge_track(track):
    """흐름 전체를 판정 → (시각별 단계 목록, 판정기)."""
    judge = DistressJudge()
    return [judge.update(o) for o in track], judge


# ── 평가: python -m sim.robot.distress [--seconds 120] ──

def evaluate(seconds=120., waves=None):
    """하나개 물놀이 사람(정답 NORMAL, 편히 뜬 사람은 WATCH 허용)·허우적(DANGER)·가만히 뜬 사람(WATCH) 판정 결과 목록."""
    from sim.world.bathers import BEACH_KINDS, LAYOUT

    cases = [(f"{b['index']} {b['kind']}", bathers_track(b['index'], seconds, waves=waves),
              (WATCH, NORMAL) if b['kind'] == 'float' else (NORMAL,))
             for b in LAYOUT if b['kind'] not in BEACH_KINDS]
    cases += [('struggle', struggle_track(seconds, waves=waves), (DANGER,)),
              ('passive', passive_track(seconds, waves=waves), (WATCH,))]
    rows = []
    for name, track, expected in cases:
        levels, judge = judge_track(track)
        first = {level: next((o.time for o, got in zip(track, levels) if got == level), None) for level in (WATCH, DANGER)}
        rows.append(dict(name=name, expected=expected, final=levels[-1], ok=levels[-1] in expected and
                         (DANGER not in levels or expected == (DANGER,)), share={L: float(np.mean([g == L for g in levels]))
                                                                                 for L in LEVELS},
                         first=first, reason=judge.reason))
    return rows


def main():
    import argparse

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--seconds', type=float, default=120.)
    args = parser.parse_args()
    for name, waves in (('calm', None), ('waves', config.WaterParams.WAVES_DEFAULT)):
        print(f"== {name} ({args.seconds:g} s)   맞음 | 이름 | 기대 → 최종 | 시간 비율 NORMAL/WATCH/DANGER | 첫 WATCH·DANGER [s] | 이유")
        for r in evaluate(args.seconds, waves):
            share = '/'.join(f"{r['share'][L]:.2f}" for L in LEVELS)
            first = ' '.join('-' if r['first'][L] is None else f"{r['first'][L]:.1f}" for L in (WATCH, DANGER))
            print(f"  {'O' if r['ok'] else 'X'} {r['name']:11s} {'/'.join(r['expected']):13s} → {r['final']:6s} "
                  f"{share}  {first:11s} {r['reason']}")


if __name__ == '__main__':
    main()
