"""튜브 없는 배 구조 시나리오: 접근 → 선미를 사람 쪽으로 정렬 → 후진 → 사람이 배를 잡기 → 견인.

2026-12-07 동경 손잡이 작업 (아래 12-04 설명 중 손잡이 자리·선 자세는 이것으로 바뀜):
- 손잡이: 홈 앞끝 가운데, 선체 높이 가운데 (config.Hull.GRIP_POINT_B). 배 무게중심 가까이라 사람이 배를 비트는 힘이
  작다. 배는 손잡이가 아니라 홈 입구 가운데(entrance_point_b)를 사람 잡는 점 쪽으로 대고 후진한다.
- 사람은 배를 본 채(뒤로 돌지 않음) 발버둥(Struggle)으로 헤엄쳐 홈 안으로 들어와 손잡이를 잡는다.
  배 손잡이 site 는 처음부터 손잡이 자리에 있다 (끌어 들이기 없음).
- 잡기(in_slot): 사람 잡는 점이 홈 안(입구 − entrance_margin ~ 손잡이 + entrance_margin, |y| ≤ entrance_width)이고
  손잡이에서 grab_reach 안일 때만. 거리만 보면 뱃머리 쪽에서 선체 너머로 잡았다 (스크래치 측정).
  몸은 홈에 있고 손끝만 손잡이를 지나쳤으면(past_handle) 팔을 굽혀 bent_arm_reach 안에서도 잡는다 (2026-12-11 동경).
- 사람 잡는 점: 두 손을 앞으로 뻗어 모아 쥐는 자리 (HOLD_GRIP_B, 몸 좌표). HoldGrip 이 손 잡기 site 를 여기로 옮긴다.
  팔 모양(화면)은 가영 님 팔 자세 작업 몫.
- 잡은 뒤 자세: HoldSettings.after_grab → Struggle.after_grab. 기본 prone (배를 보며 60° 엎드림, 킥판 잡은 자세).
  측정은 HOLD_GRIP_B 주석과 CONTRACT.
- 선미 정렬 중 잡기 대기로 넘어가는 지름길(freeze_range)은 배 방향이 align_heading 안일 때만. 뱃머리가 사람 쪽인 채
  넘어가 그 자리에서 돌다 사람이 선체에 닿아 CONTROL_ERROR 로 끝났다 ((15, 3) 출발).

2026-12-04 태수: no_tube 배는 구명환·발사대·윈치가 없고 사람이 배를 직접 잡는다 (config 배 2종 주석, CONTRACT
"U-Safe 선체" 표). 그동안 시나리오가 없어 하나개·월미도는 구명환 있는 배(tube)만 돌았다.
- 배 손잡이: 선미 홈 입구 가운데, 바닥 위 3 cm (BoatHandle). 사람은 배 뒤에서 이 점을 잡고 선 자세로 끌려온다.
  가운데여야 끄는 힘이 두 추진기 사이에 걸린다 (다리 끝을 잡게 했더니 그쪽 추진기 하나로만 끌었음, 78 N 상한).
  높이는 선 자세 손 높이(수면 근처)에 맞춘다
- 잡는 손은 몸통 옆 0.6 m (팔을 옆으로 뻗은 선 자세)라 사람 몸이 선체에 닿을 수 있다 → 선체 ↔ 사람 간격 하한을
  0.1 → 0.03 m 로 낮춘다 (후진은 0.3 m/s). 사람은 잡은 뒤 눕지 않는다 (make_victim(lay_back=False))
- 접근: RescueApproach (바깥 경로 → 선미 정렬 → 저속 후진). 선미 기준점만 줄 묶는 점 대신 손잡이.
  다가갈 기준 = 사람 손 (카메라 추정도 가능)
- 잡기: HumanGrasp(target_body=배). 손이 홈 안 손잡이 가까이(in_slot)이고 느리면 잡는다. 발버둥(Struggle)은
  손잡이가 REACH_RANGE 안에 오면 팔을 뻗어 헤엄쳐 오고, 잡은 뒤에는 손잡이를 손으로 끌어온다 (구명환과 같음)
- 견인·완료 판정 설정값은 RescueMissionSettings (튜브 정리 2026-12-07: 옛 rescue_mission.py 에서 옮김)
- 실패하면 추진 0·물리 동결, 화면은 마지막 정상 자세 (옛 RescueMission 과 같음). 추론 응답 감시(InferenceWatchdog)도 같다
근사: 손으로 잡는 동작은 손잡이 한 점 고정(weld, 회전 자유). 줄이 없으므로 tension 은 잡기 제약 힘 [N].
"""

from dataclasses import dataclass, replace
from enum import Enum
import math

import numpy as np

from sim import config
from sim.frames import body_velocity_w
from sim.robot.phase_manager import ApproachSettings, WindowMean
from sim.robot.rescue_approach import RescueApproach, RescueApproachSettings
from sim.world.struggle import Struggle
from sim.world.watchdog import FailureCode, InferenceWatchdog, MissionWatchdog, WatchdogSettings

BOAT_GRIP_SITE = config.Names.BOAT_GRIP_SITE   # 배 손잡이 site 는 Robot 이 만든다 (config.Hull.GRIP_POINT_B, 2026-12-04)
# 사람 잡는 점 (몸 좌표 +x 머리 쪽, +z 얼굴 쪽 [m]). 머리 중심 x 0.63, 어깨 x 0.5, 팔 길이 약 0.55.
#   'prone'(기본) 등 배를 보는 자세: 배를 본 채 홈 안까지 헤엄쳐 들어와 두 손을 앞으로 뻗어 모아 쥐는 자리.
#   2026-12-07 동경 스크래치 측정 (잡은 뒤 배 쪽으로 60° 엎드린 자세, 잔잔한 물, 견인 목표 1.2 m/s, 출발 6곳):
#     (0.75, 0, 0.45) → 모두 잡고 견인 1.00 m/s, 배 기울기 6° (최대 9°), 머리 수면 위 0.32 m /
#     (0.55, 0, 0.55) → 잡기 전 CONTROL_ERROR (머리가 선체에 닿음).
#     비교: 가영 (1.05, 0, 0.3) 입구에서 머리 위로 잡고 끌어 들이기 → 머리 0.104 m·배 12° (Struggle 주석) [시험값]
#   'supine'(가영: 머리 위 (1.05, 0, −0.15)로 잡고 굴러 눕기)은 홈 입구에서 잡고 끌어 들이던 방식용이라 뺐다:
#     홈 안까지 헤엄쳐 들어오면 머리가 홈 안쪽 아치에 걸려 잡기 전에 CONTROL_ERROR (2026-12-07 동경 측정) [시험값]
HOLD_GRIP_B = (.75, 0., .45)


# 견인 목표 속도 [m/s]. 2026-12-07 동경: .7 → 1.2. 엎드려(prone) 끌리면 추진기 둘(156 N)로 1.00 m/s 까지 나와
#   (스크래치 측정, 잔잔한 물) .7 이면 0.6 m/s 대로 묶였다. 하나개 견인 약 185 m: 약 300초 → 약 180초 [시험값]
TOW_SPEED = 1.2


def entrance_point_b():
    """배가 사람 쪽으로 대는 기준점: 선미 홈 입구 가운데, 손잡이 높이 (배 몸체 좌표 [m])."""
    return np.array([-config.Hull.LENGTH / 2, 0., config.Hull.GRIP_POINT_B[2]])


class HoldStage(str, Enum):
    APPROACH = 'APPROACH'
    GRAB = 'GRAB'          # (Watchdog 에는 ATTACH 로 보인다) 후진하며 사람이 잡기를 기다림
    TOW = 'TOW'
    COMPLETE = 'COMPLETE'
    FAILED = 'FAILED'


_WATCHDOG_STAGE = {HoldStage.GRAB: 'ATTACH'}


@dataclass(frozen=True)
class RescueMissionSettings:
    """견인·완료 판정 설정 (거리 m, 속도 m/s, 힘 N, 시간 s). 옛 rescue_mission.py 에서 옮김 (2026-12-07 튜브 정리)."""
    tow_distance: float = 6.0  # 잡은 순간의 배 무게중심에서 견인 방향으로 이동할 거리
    tow_speed: float = .4
    minimum_tow_progress: float = 2.0  # 사람의 실제 진행 거리가 이 이상이어야 완료
    human_speed_tolerance: float = .05
    residual_tension: float = 10.0
    completion_hold_seconds: float = 1.0

    def __post_init__(self):
        for value in vars(self).values():
            if not math.isfinite(value) or value <= 0:
                raise ValueError('견인 설정은 유한한 양수여야 합니다.')


# 잡은 뒤 자세 선택지 (가영 님 Struggle.AFTER_GRAB). 'lay_back' 은 구명환 견인용, 'supine' 은 홈 입구에서 잡던
#   방식용이라 뺀다 (HOLD_GRIP_B 주석)
_AFTER_GRAB = tuple(mode for mode in Struggle.AFTER_GRAB if mode not in ('lay_back', 'supine'))


@dataclass(frozen=True)
class HoldSettings:
    """시연용 가정값. 거리 m, 속도 m/s, 힘 N."""

    # 후진해 멈춘 자리(standoff)의 상한 [m]. 잡기는 아래 in_slot 기준 (2026-12-07 동경: 사람이 헤엄쳐 들어와 잡음)
    reach: float = .45
    # 잡을 때 손 ↔ 손잡이 상대 속도 [m/s]·상대 회전 속도 [rad/s] 상한. 2026-12-09 동경: .25·.5(기본 잡기 설정) →
    #   .7·1.5. 파도 0.2 m 이상이면 배가 출렁여 손이 손잡이 0.07 m 앞에 와도 상대 속도 0.36~0.63 m/s·회전
    #   0.25~0.85 rad/s 라 못 잡고 선체에 닿아 멈췄다. 측정 (대시보드 시나리오): 빈 바다 파도 0.2·0.5 m 실패 → 완료,
    #   잔잔·0.1·0.15 m 결과 같음, 1.0·2.5 로 더 풀어도 같음 [시험값]
    grab_relative_speed: float = .7
    grab_relative_angular_speed: float = 1.5
    # 잡는 점이 홈 안(입구 − entrance_margin ~ 손잡이 + entrance_margin, |y| ≤ entrance_width)이고 손잡이에서
    #   grab_reach 안이면 잡는다 (사람이 헤엄쳐 들어와 손이 손잡이에 닿을 때) [m] [시험값]
    entrance_margin: float = .05
    entrance_width: float = .15
    grab_reach: float = .15
    # 손이 손잡이를 지나쳤을 때 (past_handle) 팔을 굽혀 잡을 수 있는 손끝 ↔ 손잡이 거리 [m]. 손끝은 몸에 고정된 점이라
    #   팔을 굽히지 못한다. 2026-12-11 동경 (파도 1 m, (8, 3) 출발): 몸은 홈 안에 들어왔는데 손끝만 손잡이를
    #   0.23~0.37 m 지나친 채 옆으로 뻗은 팔 형상이 홈 다리에 걸려 30 초 시간 초과. 배를 손 쪽으로 옮기면 사람도
    #   같이 밀려 소용없었다 [시험값]
    bent_arm_reach: float = .35
    # 잡은 뒤 사람 자세 = Struggle.after_grab (선택지 Struggle.AFTER_GRAB, 'lay_back' 제외):
    #   'stand' 선 자세 그대로 → 선 몸이 홈 안에서 배를 41° 들어 견인 0 m/s
    #   'free' 자세를 붙잡지 않음 (머리 최저 약 0.1 m, 배 13°)
    #   'prone' 배를 보며 헤엄쳐 와 잡고, 잡은 뒤에도 배를 보며 60° 엎드려 끌려감 ← 기본 (2026-12-07 동경·가영:
    #     "앞을 보고 잡아서 가야". 측정은 HOLD_GRIP_B 주석)
    after_grab: str = 'prone'
    # 잡은 뒤 끌어 들이는 시간 [s]. 2026-12-07 동경: 사람이 홈 안까지 헤엄쳐 들어와 잡으므로 끌어 들이기를 뺐다
    #   (항상 0). tests/world/test_hold_arms.py 가 이 값을 읽어 남겨 둔다
    pull_seconds: float = 0.
    # 잡기 대기 중 자리를 고정한 동안(사람이 홈 안으로 헤엄쳐 들어오는 중)의 선체 ↔ 사람 간격 하한 [m]: 실제로 닿을 때만
    #   멈춘다. 2026-12-07 동경 측정 (월미도 파도): 잡기 직전 배가 출렁여 간격이 0.005 m 까지 줄었다가 다음 순간 잡고
    #   끝까지 견인 (0.03 m 하한이면 CONTROL_ERROR). 잔잔하면 최저 0.06~0.09 m [시험값]
    wait_clearance: float = .001
    # 홈 통로: 사람 잡는 점이 배 좌표 x 가 (입구 − slot_corridor_behind) ~ (손잡이 + entrance_margin), |y| ≤ slot_corridor_half
    #   안이면 잡기 대기 중 선체에 닿아도 멈추지 않는다 (홈 안으로 들어오며 홈 벽에 부딪히는 건 정상). 2026-12-09 동경:
    #   월미도 파도 0.3 m 에서 상대 속도 최대 1.65 m/s 로 출렁여 손잡이 0.12 m 앞에서 홈에 닿아 CONTROL_ERROR [시험값]
    slot_corridor_behind: float = .6
    slot_corridor_half: float = .3
    # 선미 정렬 중 잡기 대기로 넘어가도 되는 배 방향 오차 [rad] [시험값]
    align_heading: float = math.radians(25)
    # 후진해서 멈출 자리: 잡는 점이 선미 홈 입구에서 이만큼 뒤 [m]. reach 보다 작아야 멈춘 자리에서 잡을 수 있다.
    #   선체 ↔ 사람 최소 간격 검사(RescueApproachSettings.minimum_clearance 0.1 m)도 지켜야 한다 [시험값]
    standoff: float = .3
    # 선미 정렬을 시작하는 자리: 손이 선미 홈 입구에서 이만큼 뒤 [m]. 여기서 docking_speed 로 후진한다
    staging: float = 1.5
    # 후진하며 잡기를 기다릴 때 멈출 자리를 고정하는 거리 [m] (손 ↔ 손잡이). 발버둥은 손잡이가 2 m
    #   (Struggle.REACH_RANGE) 안이면 헤엄쳐 오는데, 배가 계속 손을 기준으로 자리를 잡으면 사람이 다가온 만큼
    #   물러나 서로 쫓기만 했다 (2026-12-04 측정: 둘 다 0.18 m/s, 30초 시간 초과). 이 안에서는 자리를 고정한다
    freeze_range: float = 2.5
    # 사람이 홈 통로 안까지 왔는데 손잡이에 못 닿으면 배가 이 속도 [m/s] 로 뒤로 다가가 손잡이를 손에 댄다.
    #   2026-12-10 동경 측정 (하나개 바다 쪽 바람 20 m/s): 바람이 사람을 배 반대쪽으로 밀어 손잡이 0.2~0.4 m 앞에서
    #   더 못 와서 잡기 40 초 시간 초과. 자리를 고정하고 기다리기만 하면 못 잡는다 [시험값]
    wait_creep_speed: float = .1
    # 접근·잡기 중 선체와 사람이 너무 가까워지면 (파도·바람에 밀려 닿을 뻔함) 미션을 끝내지 않고 그 자리에 멈춰
    #   사람이 헤엄쳐 와 잡기를 기다린다 (잡기 대기로 넘어감). 2026-12-10 동경: 한 번 닿으면 바로 CONTROL_ERROR 로
    #   끝났다 (하나개 바람 20 m/s). 물러났다 다시 접근하지 않는다 — 1 분 1 초를 다투고, 패닉 상태의 사람은 어떻게든
    #   배 쪽으로 헤엄쳐 온다.
    # 견인 속도 이득 [N/(m/s)]·힘 상한 [N]. 발사 구조(200, 100 N)는 누운 사람 머리가 잠겨 힘을 줄였지만, 배를 잡은
    #   사람은 선 자세라 물 저항이 크고 머리는 잠기지 않는다. 2026-12-04 측정 (잔잔한 물, 견인 중 평균):
    #     200·100 N → 사람 0.27 m/s, 머리 수면 위 0.18 m / 600·156 N(추진기 둘 다) → 0.43 m/s, 0.22 m
    #   하나개 견인 약 185 m 가 0.27 m/s 면 견인 시간 제한(600초)을 넘는다 → 추진기 힘을 다 쓴다 [시험값]
    tow_speed_gain: float = 600.
    tow_max_force: float = 2 * config.Thruster.MAX_FORWARD
    # 견인 중 회전: 돌림힘 상한 [N·m]·회전 속도 이득 [N·m/(rad/s)]. 상한 = 추진기 둘이 낼 수 있는 최대 돌림힘
    #   (워터젯 간격 × (전진 + 후진 추력) / 2, 약 35 N·m). 접근 기본값(25 N·m, 이득 12)이면 방향 오차 90° 에서
    #   요청이 약 18 N·m 라, 사람을 끄는 배가 목표에서 옆을 본 채 돌아오지 못했다. 2026-12-18 동경 (하나개 바다 쪽
    #   바람 15 m/s + 파도 1.5 m, 잡을 때 뱃머리 23° 틀어짐): 기본값 → 84~103° 에 510 s 갇혀 56 m 밀림·600 s 미완료,
    #   이 값 → 466 s 완료. 회전 적분(2 s)은 600 s 에 85 m, 제자리 회전 끝 각 60° 는 효과 없음 [시험값]
    tow_max_yaw_torque: float = (.5 * (config.Thruster.POS_L_B[1] - config.Thruster.POS_R_B[1])
                                 * (config.Thruster.MAX_FORWARD + config.Thruster.MAX_REVERSE))
    tow_yaw_speed_gain: float = 24.
    # 견인 끝 도착 허용 오차 [m] = 발사 구조 stop_tolerance. 0.3 m 로 두었더니 사람을 붙잡은 배가 0.30~0.35 m 에서
    #   도착·재접근을 오가며 사람을 밀어 (잡기 힘 20~46 N) 완료 판정을 못 받았다 (2026-12-04 월미도 측정)
    tow_end_tolerance: float = .7
    # 재접근 간격·완료 평균 시간은 발사 구조(LaunchSettings)와 같다
    tow_reapproach_margin: float = .05
    completion_average_seconds: float = 3.
    # 견인 중 손 놓침 (2026-12-10 가영): 잡기 힘(grip_force, 수평)이 grip_break_force [N] 를 grip_break_seconds [s]
    #   넘게 이어지면 사람이 손을 놓친다. 2026-12-10 측정 ((8, 3) 출발, 견인 10 m): 잔잔한 물 평균 69·최대 140 N,
    #   기본 파도(WAVES_DEFAULT) 평균 63·최대 229 N (순간) → 둘 다 놓치지 않는 값으로 둔다 [시험값].
    #   놓치면 배가 다시 와서 다시 잡는다: 손 ↔ 손잡이가 freeze_range 안이면 그 자리에서 잡기 대기(GRAB), 멀면 처음처럼
    #   접근(APPROACH)부터. 놓친 횟수가 max_regrabs 를 넘으면 GRIP_LOST 로 멈춘다.
    grip_break_force: float = 250.
    grip_break_seconds: float = .5
    max_regrabs: int = 3
    # 놓친 뒤 다시 잡을 수 있기까지 [s]. 없으면 놓친 그 스텝에 손이 아직 손잡이 옆이라 바로 다시 잡았다 [시험값]
    regrab_delay: float = 3.

    def __post_init__(self):
        for name, value in vars(self).items():
            if name == 'after_grab':
                if value not in _AFTER_GRAB:
                    raise ValueError(f"after_grab 은 {_AFTER_GRAB} 중 하나여야 합니다.")
                continue
            if name == 'pull_seconds':
                if value != 0:
                    raise ValueError('끌어 들이기는 2026-12-07 에 뺐습니다 (pull_seconds 는 0).')
                continue
            if not math.isfinite(value) or value <= 0:
                raise ValueError('잡기 구조 설정은 유한한 양수여야 합니다.')
        if int(self.max_regrabs) != self.max_regrabs:
            raise ValueError('max_regrabs 는 정수여야 합니다.')
        if self.standoff >= self.reach:
            raise ValueError('standoff 는 reach 보다 작아야 멈춘 자리에서 잡을 수 있습니다.')
        if self.staging <= self.standoff:
            raise ValueError('staging 은 standoff 보다 커야 합니다.')


class HoldGrip:
    """사람 잡는 점을 옮기는 부품 (2026-12-07 동경). 질량·접촉 없음.

    사람 손 잡기 site → 두 손을 앞으로 뻗어 모아 쥐는 자리(HOLD_GRIP_B). Struggle.build 가 선 자세 손끝(몸 옆 0.6 m)으로
    옮긴 뒤에 덮어써야 하므로 build 가 아니라 bind(컴파일 뒤)에서 model.site_pos 를 바꾼다.
    카메라 몸 모델(PersonCamera)·발버둥 손 뻗기도 이 점을 손으로 본다. 배 손잡이 site 는 손잡이 자리 그대로 둔다."""
    REQUIRES = {}

    def __init__(self, hand_site, grip_b=HOLD_GRIP_B):
        self.hand_site = hand_site
        self.grip_b = tuple(grip_b)   # 사람 잡는 점 [몸 좌표]

    def build(self, spec):
        if spec.site(self.hand_site) is None:
            raise ValueError(f'HoldGrip 전에 사람 손 site {self.hand_site} 가 필요합니다 (Human(grip_sites=True)).')

    def bind(self, model):
        site = model.site(self.hand_site).id
        if int(model.site_bodyid[site]) != model.body(config.Names.HUMAN_BODY).id:
            raise ValueError('HoldGrip 은 사람 몸체에 붙은 손 site 에 쓴다 (고정 팔 모델).')
        model.site_pos[site] = np.asarray(self.grip_b) * _length_scale(model)

    def add_forces(self, model, data, acc):
        pass


def _length_scale(model):
    """사람 키 배율 (머리 geom 높이 기준). Human 기본 몸집이면 1."""
    head = model.geom(config.Names.HUMAN_HEAD_GEOM).id
    pos = model.geom_pos[head]
    return float(np.linalg.norm(pos) / np.linalg.norm(config.Human.HEAD_POS_B)) if np.linalg.norm(pos) > 0 else 1.


class BoatHandle:
    """배 손잡이 확인 부품. 손잡이 site 는 Robot 이 config.Hull.GRIP_POINT_B 에 만든다 (2026-12-04 동경: 배 쪽으로 옮김,
    같은 이름을 여기서 또 만들면 MuJoCo 이름 중복 오류). 부르는 곳을 바꾸지 않으려고 부품은 남겨 둔다. Robot 다음에 조립."""
    REQUIRES = {}

    def build(self, spec):
        if spec.body(config.Names.BOAT_BODY) is None:
            raise ValueError('BoatHandle.build 전에 Robot build 가 필요합니다.')
        if config.Hull.GRIP_POINT_B is None:
            raise ValueError('config.Hull.GRIP_POINT_B 가 없어 배 손잡이 site 가 없습니다.')

    def bind(self, model):
        pass

    def add_forces(self, model, data, acc):
        pass


def hold_grasp(*, hand='left', settings=None):
    """배 손잡이를 잡는 HumanGrasp. settings 는 HoldSettings (grab_reach·상대 속도).

    잡을지는 HoldMission 이 홈 안 기준(in_slot·past_handle)으로 정한다."""
    from sim.world.grasp import GraspSettings, HumanGrasp

    settings = HoldSettings() if settings is None else settings
    return HumanGrasp(hand=hand, target_site=BOAT_GRIP_SITE, target_body=config.Names.BOAT_BODY, free_rotation=True,
                      settings=GraspSettings(max_distance=max(settings.grab_reach, settings.bent_arm_reach) + .05,
                                             max_relative_speed=settings.grab_relative_speed,
                                             max_relative_angular_speed=settings.grab_relative_angular_speed))


def hold_parts(*, hand='left', settings=None):
    """조립 부품 [BoatHandle, HumanGrasp, HoldGrip] (Robot·Human 다음에 넣는다). make_victim(grasp=...) 에 grasp(두 번째)를
    넘긴다. HoldGrip 은 2026-12-07 추가 (목록 끝이라 kit[1] 로 grasp 를 꺼내는 곳은 그대로 된다)."""
    grasp = hold_grasp(hand=hand, settings=settings)
    return [BoatHandle(), grasp, HoldGrip(grasp.hand_name)]


class HandleApproach(RescueApproach):
    """RescueApproach 와 같고, 선미 기준점(_stern_b)만 줄 묶는 점 대신 홈 입구 가운데(entrance_point_b)로 바꾼다."""

    def handle_target(self, gap):
        """홈 입구가 사람 잡는 점에서 견인 방향으로 gap [m] 앞에 오는 배 무게중심 자리 (월드 xy)."""
        return self._body_target(gap).copy()

    def use_entrance(self, point_b):
        """선미 기준점을 배 몸체 좌표 point_b 로 바꾼다 (2026-12-07: 손잡이 site 대신 홈 입구)."""
        model = self.world.model
        self._stern_b = np.asarray(point_b, dtype=float) - model.body_ipos[self.robot.body_id]
        self._staging_distance = self.settings.staging_gap - self._stern_b[0]
        if self.settings.route_radius < self._staging_distance:
            raise ValueError('바깥 경로 반지름은 대기 위치 거리 이상이어야 합니다.')


class HoldMission:
    """구조 임무 겉모습 (옛 LaunchMission 과 같음) (step·readings·failed·arrived·stage·settings·controller·approach·watchdog).

    rope 는 None (줄 없음). person_camera: 사람 손 위치를 카메라 추정으로 쓴다 (접근). 잡았는지는 물리 정답.
    tow_avoid: 견인 중 배 카메라로 장애물(하나개 암초·물놀이 사람)을 돌아간다.
    approach_avoid: 사람 둘레 경로로 다가가는 동안의 같은 설정 (2026-12-28). 선미 정렬·잡기 중에는 피하지 않는다.
    """
    rope = None

    def __init__(self, world, robot, grasp, *, tow_heading=0., settings=None, hold=None,
                 watchdog_settings=None, person_camera=None, tow_avoid=None, inference_settings=None,
                 inference_clock=None, approach_avoid=None):
        import mujoco

        if grasp not in world.parts or grasp.target_body_id != robot.body_id:
            raise ValueError('배 손잡이를 잡는 HumanGrasp(hold_grasp) 가 조립되어 있어야 합니다.')
        self.world, self.robot, self.grasp = world, robot, grasp
        self.settings = RescueMissionSettings(tow_distance=10., tow_speed=TOW_SPEED) if settings is None else settings
        self.hold = HoldSettings() if hold is None else hold
        navigation = replace(ApproachSettings(), capture_radius=.1, position_tolerance=.3, reapproach_radius=.4,
                             heading_tolerance=math.radians(15), speed_tolerance=.1, yaw_speed_tolerance=.1,
                             arrival_hold_seconds=.2)
        # 간격 = 배 손잡이 ↔ 사람 손 (HandleApproach 가 선미 기준점을 손잡이로 바꾼다)
        approach = RescueApproachSettings(staging_gap=self.hold.staging, connection_gap=self.hold.standoff,
                                          minimum_clearance=.03)
        self.person_camera = person_camera
        self.tow_avoid, self.approach_avoid = tow_avoid, approach_avoid
        source = None if person_camera is None else self._camera_hand
        self.approach = HandleApproach(world, robot, tow_heading=tow_heading, settings=approach, navigation=navigation,
                                       target_site=grasp.hand_name, victim_bodies=(config.Names.HUMAN_BODY,),
                                       target_source=source)
        self.approach.use_entrance(entrance_point_b())
        self._handle_b = np.asarray(config.Hull.GRIP_POINT_B, dtype=float)   # 끌어 들인 끝 (손잡이)
        self.controller = self.approach.controller
        self.human_body = world.model.body(config.Names.HUMAN_BODY).id
        self._struggle = None   # 잡기와 묶인 발버둥 (잡은 뒤 자세·잡기 대기 알림)
        self._configure_struggle()
        # 잡기: 후진 시작부터 사람이 헤엄쳐 와 잡을 때까지 (발사는 쏘고 떨어지면 바로 잡음) → 30초.
        # 견인: 선 자세 사람은 0.43 m/s 라 구명환 견인보다 느리다 → 견인 200초·전체 400초 [시험값]
        self.watchdog = MissionWatchdog(WatchdogSettings(attach_timeout=30., tow_timeout=200., mission_timeout=400.)
                                        if watchdog_settings is None else watchdog_settings)
        self.inference = InferenceWatchdog(inference_settings, clock=inference_clock)
        self._initial = mujoco.MjData(world.model)
        mujoco.mj_copyData(self._initial, world.model, world.data)
        self.reset()

    def _configure_struggle(self):
        """잡기와 묶인 발버둥(Struggle)의 잡은 뒤 자세를 HoldSettings.after_grab 으로 정한다.

        자세별 동작은 Struggle.AFTER_GRAB 주석 참고 (2026-12-07 동경이 정하고 측정, 가영이 Struggle 선택지로 옮김).
        사람은 배를 보며 헤엄쳐 홈 안으로 들어와 손잡이를 잡는다 (2026-12-07 동경: 뒤로 돌아 잡는 방식은 비현실적).
        prone(기본)은 잡은 뒤에도 배를 보며 엎드린다. set_waiting 은 잡기 대기 중인지 알리기만 한다."""
        from sim.world.struggle import Struggle

        for part in self.world.parts:
            if isinstance(part, Struggle) and part.grasp is self.grasp:
                part.after_grab = self.hold.after_grab
                self._struggle = part
                break

    def grip_point_b(self):
        """사람 잡는 점의 배 몸체 좌표 [m]. 호출 전 mj_forward."""
        data = self.world.data
        rotation = data.xmat[self.robot.body_id].reshape(3, 3)
        return rotation.T @ (data.site_xpos[self.grasp.hand_site] - data.xpos[self.robot.body_id])

    def in_slot(self):
        """사람 잡는 점(두 손)이 홈 안에 들어와 손잡이에 닿았는지 (잡아도 되는 자리). 호출 전 mj_forward."""
        point, entrance = self.grip_point_b(), entrance_point_b()
        return bool(entrance[0] - self.hold.entrance_margin <= point[0] <= self._handle_b[0] + self.hold.entrance_margin
                    and abs(point[1]) <= self.hold.entrance_width
                    and np.linalg.norm(point - self._handle_b) <= self.hold.grab_reach)

    def past_handle(self):
        """사람 몸통은 홈에 있는데 손끝만 손잡이를 지나쳐, 손잡이가 몸통과 손끝 사이 팔 닿는 곳(bent_arm_reach)에
        있는지 (팔을 굽혀 잡을 수 있는 자리). 호출 전 mj_forward."""
        data = self.world.data
        rotation = data.xmat[self.robot.body_id].reshape(3, 3)
        torso = rotation.T @ (data.xpos[self.human_body] - data.xpos[self.robot.body_id])
        point = self.grip_point_b()
        return bool(torso[0] < self._handle_b[0] < point[0]
                    and max(abs(point[1]), abs(torso[1])) <= self.hold.entrance_width
                    and np.linalg.norm(point - self._handle_b) <= self.hold.bent_arm_reach)

    def in_slot_corridor(self):
        """사람 잡는 점이 홈으로 들어오는 통로(선미 뒤 ~ 손잡이) 안인지. 호출 전 mj_forward."""
        point, entrance = self.grip_point_b(), entrance_point_b()
        return bool(entrance[0] - self.hold.slot_corridor_behind <= point[0]
                    <= self._handle_b[0] + self.hold.entrance_margin and abs(point[1]) <= self.hold.slot_corridor_half)

    def _heading_error(self):
        rotation = self.world.data.xmat[self.robot.body_id].reshape(3, 3)
        error = self.approach.target_heading - math.atan2(rotation[1, 0], rotation[0, 0])
        return abs(math.atan2(math.sin(error), math.cos(error)))

    # ── 상태 ─────────────────────────────────────────────────
    @property
    def failed(self):
        return self.watchdog.failure is not None

    @property
    def failure(self):
        return self.watchdog.failure

    @property
    def arrived(self):
        return self.stage == HoldStage.COMPLETE

    @property
    def display_data(self):
        """화면에 그릴 data. 실패하면 마지막 정상 자세 (수치 오류가 난 실제 data 는 렌더러에 넘기지 않는다)."""
        return self._failure_display if self.failed else self.world.data

    @property
    def target_xy(self):
        return self.controller.target_xy

    @property
    def target_heading(self):
        return self.approach.target_heading

    @property
    def minimum_observed_clearance(self):
        return self.approach.minimum_observed_clearance

    def reset(self):
        """출발 배치로 되돌린다."""
        import mujoco

        model, data = self.world.model, self.world.data
        mujoco.mj_copyData(data, model, self._initial)
        self.robot.reset_inversion(model)
        self.grasp.reset(model, data)
        self.robot.set_command(0, 0)
        mujoco.mj_forward(model, data)
        if self.person_camera is not None:
            self.person_camera.reset()
        self.approach.reset()
        if self.controller.camera is not None:
            self.controller.camera.close()
            self.controller.camera = self.controller.memory = None
        parked = getattr(self, '_parked_camera', None)
        if parked is not None:
            parked[0].close()
        self._parked_camera = None   # 손을 놓친 동안 치워 둔 장애물 카메라 (camera, memory)
        self.stage = HoldStage.APPROACH
        self.clearance_holds = 0   # 닿을 뻔해 그 자리에 멈춘 횟수
        self._wait_xy = None   # 잡기를 기다리며 멈출 자리 (월드 xy, 무게중심)
        self._wait_settings = None   # 잡기 대기에 들어설 때의 제어 설정 (자리를 고정하면 정착 범위를 넓힌 값으로 바꿈)
        if self._struggle is not None:
            self._struggle.set_waiting(False)
        self.grab_time = None   # 처음 잡은 시각 (다시 잡아도 바꾸지 않는다)
        self.regrab_times = []   # 손을 놓친 뒤 다시 잡은 시각들
        self.grip_losses = []    # 손 놓침 기록: dict(time, reason, force, tow_progress)
        self._grip_over_since = None   # 잡기 힘이 grip_break_force 를 넘기 시작한 시각
        self._regrab_after = None   # 놓친 뒤 이 시각부터 다시 잡을 수 있다
        self._grip_loss_after = None   # 강제 놓침 (request_grip_loss): 견인 시작 뒤 이 시간 [s] 이 지나면 놓친다
        self._tow_start_time = None
        self._tow_target = None   # 처음 잡을 때 정한 견인 목표 (다시 잡아도 그대로)
        self._human_start = None
        self._complete_since = None
        self._tow_recent = WindowMean(self.hold.completion_average_seconds)   # (사람 vx, vy, 잡기 힘)
        self.watchdog.reset(data.time, self.stage.value)
        self.inference.reset()
        self._failure_display = None
        self._save_valid_state()

    def grip_force(self):
        """잡기 제약(weld)이 사람·배 사이에 내는 수평 힘 크기 [N] (줄 장력에 해당). 안 잡았으면 0. 호출 전 mj_forward.

        위아래 성분은 뺀다: 손 높이와 손잡이 높이 차이를 받치는 힘이라 멈춘 뒤에도 약 40 N 남아 완료 판정
        (residual_tension 10 N)을 막았다 (2026-12-04 측정). 위치 행 3개는 월드 x·y·z 순서."""
        import mujoco

        data = self.world.data
        if not self.grasp.is_held(data):
            return 0.
        rows = np.flatnonzero((data.efc_type == int(mujoco.mjtConstraint.mjCNSTR_EQUALITY))
                              & (data.efc_id == self.grasp.eq_id))
        return float(np.linalg.norm(data.efc_force[rows[:2]])) if rows.size else 0.

    def readings(self):
        if self.failed:
            state = self._last_readings.copy()
            state.update(phase=self.stage.value, failure_code=self.failure.code.value,
                         failure_message=self.failure.message, failure_time=self.failure.time,
                         forward=0., steering=0.)
            return state
        model, data = self.world.model, self.world.data
        state = self.approach.readings()
        grab = self.grasp.metrics(model, data)
        progress = (0.0 if self._human_start is None else float(
            (data.xpos[self.human_body, :2] - self._human_start) @ self.approach.direction))
        velocity, _ = body_velocity_w(model, data, self.human_body)
        phase = f'APPROACH / {self.approach.stage.value}' if self.stage == HoldStage.APPROACH else self.stage.value
        state.update(phase=phase, held=grab['held'], hand_gap=grab['distance'],
                     hand_relative_speed=grab['relative_speed'], tension=self.grip_force(), tow_progress=progress,
                     human_speed=float(np.linalg.norm(velocity[:2])), inverted=self.robot.inverted,
                     grip_losses=len(self.grip_losses))
        if self.person_camera is not None:
            state.update(self.person_camera.readings())
        return state

    # ── 한 스텝 ──────────────────────────────────────────────
    def _watch_stage(self):
        return _WATCHDOG_STAGE.get(self.stage, self.stage.value)

    def _save_valid_state(self):
        data = self.world.data
        self._valid_pose = (data.qpos.copy(), data.act.copy(), float(data.time))
        self._last_readings = self.readings()

    def _stop(self):
        """추진·외력을 비우고 실패를 고정한다. 실제 물리 상태는 고치지 않는다."""
        import mujoco

        self.stage = HoldStage.FAILED
        self.robot.set_command(0, 0)
        self.controller.forward = self.controller.steering = 0.
        self.world.acc.reset()
        self.world.acc.apply(self.world.model, self.world.data)
        # 시간 초과면 지금 자세가 정상이라 그대로, 수치 오류면 마지막 정상 자세를 그린다
        if self.failure.code in (FailureCode.STAGE_TIMEOUT, FailureCode.MISSION_TIMEOUT,
                                 FailureCode.INFERENCE_TIMEOUT, FailureCode.GRIP_LOST):
            data = self.world.data
            pose = (data.qpos, data.act, data.time)
        else:
            pose = self._valid_pose
        display = mujoco.MjData(self.world.model)
        display.qpos[:] = pose[0]
        display.act[:] = pose[1]
        display.time = pose[2]
        mujoco.mj_forward(self.world.model, display)
        self._failure_display = display
        return False

    def request_inference(self, now=None):
        """정책 추론을 요청한 실제 시각을 기록한다. 이미 실패했으면 그 기록을 유지한다."""
        if self.failed:
            self.robot.set_command(0, 0)
            return self.failure
        return self.inference.request(now)

    def receive_inference(self, now=None):
        """응답을 기록한다. 제한 시간을 넘기면 안전 모드로 멈추고 False 를 돌려준다."""
        if self.failed:
            self.robot.set_command(0, 0)
            return False
        self.inference.respond(now)
        if self.inference.failure is not None:
            self._stop_for_inference()
            return False
        return True

    def _stop_for_inference(self):
        self.watchdog.trip(FailureCode.INFERENCE_TIMEOUT, self.world.data.time, self._watch_stage(),
                           self.inference.failure.message)
        return self._stop()

    def step(self):
        """제어 + 물리 한 스텝. 실패하면 False (명령 0 으로 멈춤)."""
        if self.failed:
            self.robot.set_command(0, 0)
            return False
        world = self.world
        if self.inference.check():
            return self._stop_for_inference()
        if self.watchdog.check(world.model, world.data, self.robot.body_id, self._watch_stage()):
            return self._stop()
        from sim.robot.rescue_approach import ClearanceError

        try:
            self._step_active()
        except ClearanceError as error:
            if self.stage not in (HoldStage.APPROACH, HoldStage.GRAB):
                self.watchdog.trip(FailureCode.CONTROL_ERROR, world.data.time, self._watch_stage(), str(error))
                return self._stop()
            self._hold_here()
        except RuntimeError as error:
            self.watchdog.trip(FailureCode.CONTROL_ERROR, world.data.time, self._watch_stage(), str(error))
            return self._stop()
        if self.watchdog.check(world.model, world.data, self.robot.body_id, self._watch_stage()):
            return self._stop()
        self._save_valid_state()
        return True

    def _camera_hand(self):
        """카메라로 추정한 잡을 손 위치 (월드 xy). 아직 못 봤으면 처음 받은 대략의 위치(신고 위치)."""
        camera = self.person_camera
        if not camera.seen:
            if camera.initial_guess is None:
                raise RuntimeError('카메라가 사람을 아직 못 찾았고 대략의 위치(initial_guess)도 없습니다.')
            return camera.initial_guess
        return camera.hand_estimate('hand_l' if self.grasp.hand == 'left' else 'hand_r')

    def _hold_here(self):
        """선체와 사람이 닿을 뻔함: 지금 자리에 멈춰 잡기 대기로 넘어간다 (사람이 헤엄쳐 와 잡는다)."""
        self.clearance_holds += 1
        self._park_camera()
        self._wait_xy = self.world.data.xipos[self.robot.body_id, :2].copy()
        if self._wait_settings is None:
            self._wait_settings = self.controller.settings
        self.stage = HoldStage.GRAB

    def _creep_to_hand(self, model):
        """고정한 기다릴 자리를 손잡이가 사람 손에 닿는 자리 쪽으로 wait_creep_speed 만큼 옮긴다 (한 물리 스텝)."""
        inside = float(self._handle_b[0] - entrance_point_b()[0])   # 홈 입구 → 손잡이 [m]
        goal = self.approach.handle_target(-inside)
        offset = goal - self._wait_xy
        distance = float(np.linalg.norm(offset))
        step = self.hold.wait_creep_speed * model.opt.timestep
        self._wait_xy = goal if distance <= step else self._wait_xy + offset * (step / distance)

    def _start_tow(self):
        data = self.world.data
        if self._tow_target is None:
            self.grab_time = float(data.time)
            self._human_start = data.xpos[self.human_body, :2].copy()
            self._tow_target = (data.xipos[self.robot.body_id, :2]
                                + self.settings.tow_distance * self.approach.direction)
        else:   # 놓친 뒤 다시 잡음: 견인 목표·진행 기준점은 처음 잡을 때 그대로
            self.regrab_times.append(float(data.time))
        self._grip_over_since = None
        self._tow_start_time = float(data.time)
        self.controller.target_xy[:] = self._tow_target
        tolerance = self.hold.tow_end_tolerance
        self.controller.settings = replace(
            self.approach.navigation, max_speed=self.settings.tow_speed, speed_gain=self.hold.tow_speed_gain,
            max_force=self.hold.tow_max_force, turn_in_place=True,   # 견인 중 파도에 돌아가도 후진하지 않음
            max_yaw_torque=self.hold.tow_max_yaw_torque, yaw_speed_gain=self.hold.tow_yaw_speed_gain,
            capture_radius=tolerance, position_tolerance=tolerance,
            reapproach_radius=tolerance + self.hold.tow_reapproach_margin)
        self.controller.reset()
        if self.tow_avoid is not None:
            self._mount_camera(self.tow_avoid)
            self.controller.memory.clear()
        self._tow_recent.reset()
        self.stage = HoldStage.TOW

    def _mount_camera(self, settings):
        """장애물 카메라를 제어기에 단다 (치워 둔 것이 있으면 그것을)."""
        from sim.robot.obstacle import ObstacleMemory, make_sensor

        if self._parked_camera is not None:
            self.controller.camera, self.controller.memory = self._parked_camera
            self._parked_camera = None
        if self.controller.camera is None:
            self.controller.camera = make_sensor(self.world, self.robot, settings)
            self.controller.memory = ObstacleMemory(settings.memory_seconds)
        self.controller.camera.use(settings)

    def _park_camera(self):
        """장애물 카메라를 떼어 둔다 (정렬·잡기처럼 사람 바로 옆에서는 피하지 않는다)."""
        if self.controller.camera is not None:
            self._parked_camera = (self.controller.camera, self.controller.memory)
            self.controller.camera = self.controller.memory = None
            self.controller.avoiding = False   # 피하는 중에 떼면 제어기가 없는 카메라를 찾다 멈춘다 (2026-12-28)

    def request_grip_loss(self, after=0.):
        """시험·시연용 강제 손 놓침: 견인이 시작되고 after [s] 뒤에 사람이 손을 놓친다 (한 번).
        지금 견인 중이면 이번 견인 시작 기준이다."""
        if not math.isfinite(after) or after < 0:
            raise ValueError('after 는 0 이상 유한한 값이어야 합니다.')
        self._grip_loss_after = float(after)

    def _check_grip(self, state):
        """견인 중 손을 놓쳤는지 보고, 놓쳤으면 다시 잡으러 간다 (True). 호출 전 readings() 로 state 를 얻는다."""
        now = float(self.world.data.time)
        reason = None
        if not state['held']:
            reason = 'released'   # 다른 곳에서 잡기 제약을 풀었다
        elif self._grip_loss_after is not None and now - self._tow_start_time >= self._grip_loss_after - 1e-9:
            reason = 'forced'
        elif state['tension'] > self.hold.grip_break_force:
            if self._grip_over_since is None:
                self._grip_over_since = now
            if now - self._grip_over_since >= self.hold.grip_break_seconds - 1e-9:
                reason = 'force'
        else:
            self._grip_over_since = None
        if reason is None:
            return False
        self._lose_grip(reason, state)
        return True

    def _lose_grip(self, reason, state):
        """손을 놓는다. 다시 잡기를 max_regrabs 번 넘게 해야 하면 GRIP_LOST 로 멈추고, 아니면
        손이 freeze_range 안이면 그 자리에서 잡기 대기(GRAB), 멀면 접근(APPROACH)부터 다시 한다."""
        import mujoco

        model, data = self.world.model, self.world.data
        if reason == 'forced':
            self._grip_loss_after = None
        self._grip_over_since = None
        self.grasp.release(model, data)
        mujoco.mj_forward(model, data)
        self.grip_losses.append(dict(time=float(data.time), reason=reason, force=float(state['tension']),
                                     tow_progress=float(state['tow_progress'])))
        self._complete_since = None
        self._tow_recent.reset()
        self._regrab_after = float(data.time) + self.hold.regrab_delay
        if len(self.grip_losses) > self.hold.max_regrabs:
            self.watchdog.trip(FailureCode.GRIP_LOST, data.time, self._watch_stage(),
                               f'Grip lost {len(self.grip_losses)} times during tow '
                               f'(max re-grabs {self.hold.max_regrabs:g})')
            return
        self._park_camera()   # 다시 다가가거나 견인할 때까지 치워 둔다
        self._wait_xy = self._wait_settings = None
        if self.grasp.metrics(model, data)['distance'] <= self.hold.freeze_range:
            self.controller.settings = replace(self.approach.navigation, max_speed=self.approach.settings.docking_speed)
            self.controller.reset()
            self.stage = HoldStage.GRAB
        else:
            lowest = self.approach.minimum_observed_clearance
            self.approach.reset()
            self.approach.minimum_observed_clearance = min(lowest, self.approach.minimum_observed_clearance)
            self.stage = HoldStage.APPROACH

    def _step_active(self):
        import mujoco
        from sim.robot.rescue_approach import RescueStage

        model, data = self.world.model, self.world.data
        mujoco.mj_forward(model, data)
        if self.person_camera is not None:
            self.person_camera.update(data)
        if self.stage == HoldStage.APPROACH:
            # 선미 정렬이 끝나 후진(BACK_IN)에 들어서면 사람이 손을 뻗어 잡을 수 있다
            # 선미 정렬 중에 손이 이미 freeze_range 안이면 바로 잡기 대기로 넘어간다 (2026-12-07 동경).
            #   정렬 목표가 사람 손을 따라가서, 손잡이로 헤엄쳐 오는 사람만큼 배가 물러나 둘이 같이 해안 쪽으로
            #   0.27 m/s 로 떠밀려 갔다 (하나개 40 m, 손 ↔ 손잡이 0.8 m 유지, 150 초 APPROACH 시간 초과).
            #   배 방향이 align_heading 안일 때만 (2026-12-07 동경: 뱃머리가 사람 쪽인 채 넘어가 CONTROL_ERROR).
            near = (self.approach.stage == RescueStage.ALIGN_STERN
                    and self.grasp.metrics(model, data)['distance'] <= self.hold.freeze_range
                    and self._heading_error() <= self.hold.align_heading)
            if self.approach_avoid is not None:
                if self.approach.stage != RescueStage.TRANSIT:
                    self._park_camera()
                elif self.controller.camera is None:
                    self._mount_camera(self.approach_avoid)
            if self.approach.stage not in (RescueStage.BACK_IN, RescueStage.READY) and not near:
                self.approach.step()   # 안에서 controller.step() → 물리 한 스텝
                return
            self._park_camera()
            self.stage = HoldStage.GRAB
        if self.stage == HoldStage.GRAB:
            ready = (self.in_slot() or self.past_handle()) and (self._regrab_after is None or data.time >= self._regrab_after)
            if self.grasp.try_grab(model, data, delivery_ready=ready):
                mujoco.mj_forward(model, data)
                self._start_tow()
            else:
                # 멀면 손을 따라 자리를 다시 잡고, 가까우면 (사람이 헤엄쳐 오는 중) 그 자리에서 기다린다
                far = self.grasp.metrics(model, data)['distance'] > self.hold.freeze_range
                if self._wait_xy is None or far:
                    self._wait_xy = self.approach.handle_target(self.hold.standoff)
                elif self.in_slot_corridor():
                    self._creep_to_hand(model)
                # 자리를 고정하면 방향도 붙잡는다 (2026-12-07 동경): 접근 모드는 뱃머리(후진이면 선미)를 목표 쪽으로 돌려서,
                #   고정한 자리 가까이 오면 옆 오차를 따라 배가 13°/s 로 돌았다 → 사람이 홈 다리 옆에 닿아 CONTROL_ERROR.
                #   고정한 동안은 정착(SETTLE) 범위를 freeze_range 로 넓혀 위치·방향 보정만 한다.
                if self._wait_settings is None:
                    self._wait_settings = self.controller.settings
                if self._struggle is not None:
                    self._struggle.set_waiting(not far)   # 잡기 대기 중인지 알림 (자세는 안 바꿈)
                if far:
                    self.controller.settings = self._wait_settings
                elif self.controller.settings is self._wait_settings:
                    radius = self.hold.freeze_range
                    self.controller.settings = replace(self._wait_settings, capture_radius=radius,
                                                       position_tolerance=radius, reapproach_radius=radius + .5)
                self.controller.target_xy[:] = self._wait_xy
                if far or not self.in_slot_corridor():   # 홈 통로 안에서 홈 벽에 닿는 건 멈추지 않는다
                    from sim.robot.rescue_approach import ClearanceError
                    try:
                        self.approach.check_clearance(None if far else self.hold.wait_clearance)
                    except ClearanceError:   # 닿을 뻔하면 그 자리에 멈춰 기다린다 (물리는 계속 돈다)
                        self.clearance_holds += 1
                        self._wait_xy = data.xipos[self.robot.body_id, :2].copy()
                self.controller.step()
                return
        # 견인 중엔 사람이 배를 잡고 붙어 있으므로 선체 ↔ 사람 간격 검사(approach.check_clearance)는 하지 않는다
        self.controller.step()
        state = self.readings()
        if self._check_grip(state):
            return
        velocity, _ = body_velocity_w(model, data, self.human_body)
        self._tow_recent.add(float(data.time), (velocity[0], velocity[1], state['tension']))
        # 손으로 잡고 있어 멈춘 뒤에도 잡기 힘이 남는다 (줄처럼 느슨해지지 않음) → 힘 조건은 보지 않고,
        # 목표까지 tow_end_tolerance 안으로 끌어왔고 사람이 멈췄으면 완료 (배가 0.74 m 에서 멈춰 끝나지 않던 문제)
        settled = state['human_speed'] <= self.settings.human_speed_tolerance
        recent = self._tow_recent.mean()
        if not settled and recent is not None:
            settled = math.hypot(recent[0], recent[1]) <= self.settings.human_speed_tolerance
        near = np.linalg.norm(self.controller.target_xy - data.xipos[self.robot.body_id, :2]) <= self.hold.tow_end_tolerance + .1
        # 목표선을 넘어 더 끌고 갔어도 완료 (사람은 더 얕은 쪽에 있다). 뒷바람 20 m/s 면 배가 지나친 뒤 바람을 거슬러
        #   돌아서지 못해 (추진기 회전력을 다 써도 방향 오차 45° 에서 멈춤) 견인 600 초 시간 초과였다 (2026-12-10 동경)
        passed = state['tow_progress'] >= self.settings.tow_distance - self.hold.tow_end_tolerance
        complete = state['held'] and state['tow_progress'] >= self.settings.minimum_tow_progress and (
            (near and settled) or passed)
        if complete:
            if self._complete_since is None:
                self._complete_since = float(data.time)
            if data.time - self._complete_since >= self.settings.completion_hold_seconds:
                self.stage = HoldStage.COMPLETE
        else:
            self._complete_since = None
            if self.stage == HoldStage.COMPLETE:
                self.stage = HoldStage.TOW


def build_hold_mission(*, start=(8., 3.), victim=(0., 0.), yaw=0., tow_heading=0., tow_distance=10., waves=(),
                       hand='left', hold=None, watchdog_settings=None, camera=False, report_offset=(3., -2.),
                       camera_settings=None, inference_settings=None, inference_clock=None):
    """튜브 없는 배·물에 빠져 허우적대는 사람으로 잡기 구조 시나리오를 만든다 (단독 시험용). 각도 rad.

    camera=True: 사람 손 위치를 카메라로 찾는다 (person_camera.py). 처음엔 신고 위치 = 사람 + report_offset [m]
    쪽을 보고 출발한다 (정답 위치를 주지 않으려고 일부러 어긋나게 둔다).
    """
    import mujoco

    from sim.robot.robot import Robot
    from sim.water.water import Water
    from sim.world.victim import make_victim
    from sim.world.world import build_world

    start, victim = np.asarray(start, dtype=float), np.asarray(victim, dtype=float)
    if (start.shape != (2,) or victim.shape != (2,) or not np.isfinite(start).all()
            or not np.isfinite(victim).all() or not math.isfinite(yaw) or not math.isfinite(tow_heading)):
        raise ValueError('출발·사람 위치와 방향은 유한한 값이어야 합니다.')
    height = config.WaterParams.SURFACE_Z + config.Hull.HEIGHT / 2 - config.Expect.DRAFT
    robot = Robot(position=(*start, height), yaw=yaw)
    water = Water(waves=tuple(waves), floating_bodies=[config.Names.HUMAN_BODY], surface_visual=not waves)
    kit = hold_parts(hand=hand, settings=hold)
    grasp = kit[1]
    human, struggle = make_victim(victim, tow_heading, grasp=grasp, lay_back=False)
    world = build_world(parts=[water, robot, human, *kit, struggle])
    mujoco.mj_forward(world.model, world.data)
    person_camera = None
    if camera:
        from sim.robot.person_camera import PersonCamera

        person_camera = PersonCamera(world, robot, settings=camera_settings,
                                     initial_guess=victim + np.asarray(report_offset, dtype=float))
    return HoldMission(world, robot, grasp, tow_heading=tow_heading, hold=hold,
                       settings=RescueMissionSettings(tow_distance=tow_distance, tow_speed=TOW_SPEED),
                       watchdog_settings=watchdog_settings, person_camera=person_camera,
                       inference_settings=inference_settings, inference_clock=inference_clock)


def apply_failure_demo(mission, kind):
    """Watchdog 중단 동작 확인용 오류 주입 (시험·시연에서만). kind: timeout·nonfinite·warning·inference·grip.
    grip 은 멈추지 않고 견인 중 손 놓침 → 다시 잡기를 보여 준다."""
    import mujoco

    if kind == 'timeout':
        mission.watchdog.settings = replace(mission.watchdog.settings, approach_timeout=1.)
    elif kind == 'nonfinite':
        mission.world.data.qpos[0] = float('nan')
    elif kind == 'warning':
        mission.world.data.warning[mujoco.mjtWarning.mjWARN_BADQACC].number += 1
    elif kind == 'grip':
        # 견인 5초 뒤 사람이 손을 놓친다 → 배가 다시 와서 다시 잡는다 (실패가 아니라 복구 시연)
        mission.request_grip_loss(after=5.)
    elif kind == 'inference':
        # 다음 step 이 시계를 읽을 때 제한 시각이 되도록, 요청은 0초에 고정한다
        mission.request_inference(now=0.0)
        mission.inference.clock = lambda: mission.inference.settings.response_timeout
    else:
        raise ValueError('알 수 없는 실패 시연입니다.')
