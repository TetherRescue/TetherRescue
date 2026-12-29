"""하나개 출항 시나리오: 발견 → 배를 물가에 띄움 → 익수자 GPS 찍기 → 항해 → 사람이 배를 잡음 → 견인.

GPS 는 set_gps(x, y) 로 넣는다. 안 넣으면 익수자 실제 좌표를 자동으로 쓰고(gps_mode='auto', 기본), 'manual' 이면 넣을 때까지 기다린다.
2026-12-28 미현: 'report' 는 익수자를 본 사람의 신고(방향 + 눈대중 거리, victim_report.py)로 정한다. GUI 가 쓴다.
  신고한 자리에 익수자가 없으면 신고 방향을 따라 바다 끝까지 가며 카메라로 찾는다 (SortieSettings.search_along_report).

2026-12-02 동경: 도착 뒤 월미도와 같은 구조 흐름을 잇는다. 견인은 해안(+x) 쪽으로, 사람이 물 깊이 TOW_END_DEPTH 인 곳까지.
견인 중에도 배 카메라로 암초를 돌아간다.
2026-12-07 동경: 튜브 있는 배(구명환 발사 LaunchMission)를 빼고 사람이 배를 잡는 HoldMission(태수 hold_mission.py)만 쓴다.
"""

from dataclasses import dataclass, field
from enum import Enum
import math

import numpy as np

from sim import config
from sim.robot.obstacle import AvoidSettings
from sim.robot.person_camera import PersonCamera, PersonCameraSettings
from sim.robot.phase_manager import ApproachSettings, PhaseManager
from sim.world.coast_map import (
    FLAT_WIDTH, SEA_BOUNDS, SHORE_X, VICTIM_RANGE, build_hanagae_world, sand_toe_z, sand_top_xz,
    sand_waterline_x, water_launch_pose, _set_boat_pose,
)
from sim.world.shore_call import ShoreCall
from sim.world.victim_report import ReportSettings, make_report


class SortieStage(str, Enum):
    STOWED = 'STOWED'          # 지상에 대기
    LAUNCHING = 'LAUNCHING'    # 사람이 배를 물에 띄움
    TRANSIT = 'TRANSIT'        # GPS 목표로 항해
    SEARCH = 'SEARCH'       # GPS 에 다 왔는데 익수자를 못 찾아 둘러보는 중
    ARRIVED = 'ARRIVED'        # 익수자 근처 도착 (구조 장비가 없으면 여기서 끝)
    RESCUE = 'RESCUE'          # 잡기 구조 (HoldMission: 접근·후진 → 사람이 배를 잡음 → 견인)
    COMPLETE = 'COMPLETE'      # 얕은 물까지 견인 완료
    FAILED = 'FAILED'          # 구조 실패 (watchdog)


# 견인 끝 = 사람 위치 물 깊이 [m] (월미도 BEACH_TOW_END_DEPTH 와 같게, 2026-11-29 팀 결정)
TOW_END_DEPTH = 1.2
# 견인 속도 기본값 [m/s] (월미도와 같게). run_sim 배 속도 슬라이더가 견인 중에는 이 값을 바꾼다
#   2026-12-07 동경 (태수 님 확인): .7 → 1.2 (hold_mission.TOW_SPEED 와 같음). 등을 대고 누워 끌리면 1.02 m/s 까지 나온다.
#   측정 (사람 40 m, 잔잔한 물): 완료 72.2 → 57.9초
TOW_SPEED = 1.2


def x_at_depth(depth):
    """하나개 모래 경사에서 물 깊이가 depth [m] 인 x (모래 윗면은 x 에 대해 직선)."""
    x_top, z_top = sand_top_xz()
    x_toe, z_toe = SHORE_X - FLAT_WIDTH, sand_toe_z()
    z = config.WaterParams.SURFACE_Z - depth
    if not z_toe <= z <= z_top:
        raise ValueError(f'물 깊이 {depth} m 는 모래 경사 밖입니다.')
    return x_top + (z - z_top) / (z_toe - z_top) * (x_toe - x_top)


# 항해 최고 속도 [m/s] = U-Safe 공식 최고 속도 15 km/h (config.Thruster 추력을 이 속도에 맞춤).
#   2026-12-02 동경: 1.5 m/s(5.4 km/h) 는 너무 느렸다. 실측 잔잔한 물 최고 약 3.9 m/s.
CRUISE_SPEED = 15 / 3.6


def _long_range_approach():
    return ApproachSettings(
        max_speed=CRUISE_SPEED,
        # 기본 제어 힘 60 N 으로는 약 2.4 m/s 에서 멈춘다 → 추진기 두 대의 힘을 다 쓴다
        max_force=2 * config.Thruster.MAX_FORWARD,
        # 속도 비례 이득 [N/(m/s)]. 기본 60 이면 힘 = 60 × (4.17 − 속도) 가 물 저항과 2.47 m/s 에서 같아져 멈춘다
        #   (2026-12-02 측정, 하나개 192 m: 60 → 12 m 도착 73.8 s, 200 → 54.3 s, 600 → 53.7 s).
        #   200 이면 추진기 힘을 다 쓴다. 구조 장비를 실은 배는 156 N 으로 약 3.4 m/s 가 한계
        speed_gain=200.0,
        distance_gain=.25,
        capture_radius=3.0,
        position_tolerance=5.0,
        reapproach_radius=8.0,
        arrival_hold_seconds=1.0,
        # 항로 한가운데 암초(coast_map REEF_CENTER)를 배 카메라로 보고 돌아간다 (sim/robot/obstacle.py).
        #   꺼 두면 GPS 로 곧장 가다 암초에 박혀 멈춘다.
        avoid_obstacles=True,
        # 파도에 돌아가도 후진하지 않고 제자리에서 돌아 전진 (phase_manager.ApproachSettings.turn_in_place)
        turn_in_place=True,
    )


# 항해 중 카메라가 익수자를 이만큼 연속으로 찾으면 GPS 대신 그쪽으로 간다 (초당 5장이면 0.6초) [시험값]
SIGHTING_FRAMES = 3
SIGHTING_ERROR = 20.0      # 위치 오차 σ 가 이 값 [m] 이하일 때만 그쪽으로 간다 (80 m 에서 한 장이면 약 20)
RESCUE_ERROR = 2.0         # 위치 오차 σ 가 이 값 [m] 이하일 때만 구조를 시작한다 (12 m 에서 약 0.5)
RESCUE_MIN_GAP = 6.0       # 구조를 시작하는 가장 가까운 거리 [m] (접근 경로 반지름 4.5 m + 여유)
SEARCH_POINTS = 8          # 둘레 수색: 원을 나누는 자리 수
SEARCH_REACHED = 12.0      # 이 거리 [m] 안에 오면 다음 자리로 (목표 가까이서 줄어드는 속도를 피한다)
SEARCH_POINT_SECONDS = 30.0   # 한 자리에 이보다 오래 걸리면 건너뛴다 (자리가 돌섬 위일 때) [s]
SEARCH_MARGIN = 10.0       # 바다 끝에서 이만큼 [m] 안쪽으로만 돈다
# 둘레를 돌 때 카메라 회전 [도/s] = 한 바퀴 4 초. 익수자가 가까운 때가 짧으니 놓친 뒤 훑기(40, 한 바퀴 9 초)보다 빨리
#   돌려 여러 번 본다 [시험값]. 시야 52 도, 초당 5 장이라 한 바퀴에 두세 장 찍힌다
SEARCH_CIRCLE_RATE = 90.0
SEARCH_LEG = 40.0    # 신고 방향을 따라 찾을 때 자리 사이 간격 [m]. 짧게 나눠야 돌섬을 비켜 간 뒤 가던 줄로 돌아온다
SEARCH_LOOK = 40.0   # 둘러볼 때 카메라가 겨누는 수면까지 거리 [m] (내려다보는 각도만 정한다)


@dataclass(frozen=True)
class SortieSettings:
    launch_delay: float = 3.0       # 지상 대기 [s]
    launch_hold: float = 1.0        # 출항 후 GPS 찍기 전 수면 안정 [s]
    victim_range: float = VICTIM_RANGE
    approach: ApproachSettings = field(default_factory=_long_range_approach)
    # 암초·수영하는 사람을 돌아갈 때도 감속하지 않는다 (full_speed). 4 m/s 로 달리므로 멀리 보고 넓게 비킨다
    #   (2026-12-28 하나개 8 번: 12 m 앞·간격 1.6 m → 사람 8 번 부딪힘, 22 m·2.5 m → 3 번, 도착 시간은 비슷)
    avoid: AvoidSettings = field(default_factory=lambda: AvoidSettings(full_speed=True, clearance=2.5, lookahead=22.0))
    # 도착 뒤 구명환 발사·견인까지 한다. False 면 구조 장비 없이 도착에서 끝난다
    rescue: bool = True
    # 익수자 GPS 까지 이 거리 [m] 안에 들어오면 발사 구조로 넘긴다. 구조 접근은 사람 둘레 경로(반지름 4.5 m)
    #   밖에서 시작해야 해서, 항해 도착(5 m 안 정지)까지 기다리지 않는다
    rescue_range: float = 12.0
    # GPS 근처까지 왔는데 익수자를 못 찾았을 때 (SEARCH) [시험값]: 먼저 GPS 자리에서 카메라를 두 바퀴(한 바퀴 9 초) 돌리고,
    #   그래도 없으면 GPS 둘레를 이 반지름 [m] 으로 한 바퀴 돈다. 카메라가 한 장에서 찾을 확률 (2026-12-25
    #   측정): 잔잔한 물 50 m 대 100 %, 60~70 m 대 57 %, 파도 1 m 30 m 대 48~61 %, 40~50 m 대 0~21 %, 60 m 밖 거의 0.
    #   GPS 가 100 m 넘게 빗나가면 잔잔한 물 2번은 찾고 파도 1 m 5번은 못 찾았다 (61 m 까지는 8번 모두 찾음).
    #   화면 없이 돌리면 카메라가 평평한 수면을 봐서 더 잘 찾는다: 파도 성능은 수면을 올리는 GUI 조건으로 잴 것
    search_look_seconds: float = 18.0
    search_radius: float = 60.0
    # 신고한 자리에서 못 찾으면 둘레 대신 신고 방향을 따라 찾는다 (victim_report.search_route): 멈추지 않고 바다 끝까지 간 뒤,
    #   search_radius 만큼 옆으로 비켜 돌아오고, 반대쪽으로 비켜 다시 나간다. 거리를 짧게 말했을 때(실제 200 m 를 80 m 로)
    #   둘레만 돌면 놓친다. 2026-12-28 측정 (하나개 200 m, 파도 1 m, 신고 오차 방향 10도·거리 30 %·20 % 짧게):
    #   같은 신고 10개에서 둘레 7번, 신고 방향 10번 찾음. 둘 다 찾은 7번은 신고 방향이 평균 10초 빨랐다
    search_along_report: bool = True
    search_timeout: float = 360.0   # 다 돌거나 이 시간 [s] 을 넘기면 FAILED (신고 방향을 따라 다 돌면 길어야 약 270 초)
    # 견인 중 암초 돌아가기. 사람이 줄 끝에서 안쪽으로 따라오므로 항해(1.6 m)보다 넓게 비켜 간다 [시험값]
    #   견인은 약 0.5 m/s 라 0.5 초에 25 cm 움직인다 → 초당 2번만 본다 (10번이면 계산 시간의 약 1/3 이 카메라)
    tow_avoid: AvoidSettings = field(default_factory=lambda: AvoidSettings(clearance=4.0, tight_clearance=4.0, scan_hz=2.0))
    # 익수자 둘레 경로로 다가가는 동안 (2026-12-28 동경). 경유점이 바위 가까이일 수 있어 무시 거리를 줄인다 [시험값]
    approach_avoid: AvoidSettings = field(default_factory=lambda: AvoidSettings(scan_hz=5.0, ignore_near_goal=1.0))
    # 사람 추적 회전대 카메라 (person_camera.py). 항해 시작부터 GPS 쪽을 보고, 찾으면 계속 따라 고개를 돌린다.
    #   초당 5번 그린다 (10번이면 WSL 에서 눈에 띄게 느려진다)
    person_camera: PersonCameraSettings = field(default_factory=lambda: PersonCameraSettings(update_hz=5.0))
    # 발사 조준: 'camera' = 회전대 카메라로 추정한 손, 'truth' = 손 위치 정답 (카메라는 화면용으로만 돈다)
    #   기본 'camera' (2026-12-02 측정): 서서 허우적대는 사람은 머리·팔만 물 위라 머리 → 왼팔·오른팔 방향으로
    #   몸 방향을 잡는다 (person_camera.BodyPrior.yaw_from_arms). 하나개 40·60·120·200 m 잔잔, 40·120·200 m 파도 0.2 m
    #   모두 COMPLETE. 구명환이 떨어진 곳 → 손: 잔잔 0.15~0.19 m, 파도 0.69~1.36 m (파도에 밀려 와서 잡음)
    aim: str = 'camera'
    # 익수자 GPS: 'auto' = 안 찍었으면 익수자 실제 좌표를 쓴다, 'manual' = set_gps 로 찍을 때까지 물 위에서 기다린다,
    #   'report' = 익수자를 본 사람의 신고로 정한다 (오차 크기는 report)
    gps_mode: str = 'auto'
    report: ReportSettings = field(default_factory=ReportSettings)

    def __post_init__(self):
        if not math.isfinite(self.launch_delay) or self.launch_delay < 0:
            raise ValueError('launch_delay는 0 이상이어야 합니다.')
        if not math.isfinite(self.launch_hold) or self.launch_hold < 0:
            raise ValueError('launch_hold는 0 이상이어야 합니다.')
        if not math.isfinite(self.victim_range) or self.victim_range <= 0:
            raise ValueError('victim_range는 유한한 양수여야 합니다.')
        if self.aim not in ('camera', 'truth'):
            raise ValueError("aim은 'camera' 또는 'truth'입니다.")
        for name in ('search_look_seconds', 'search_radius', 'search_timeout'):
            if not math.isfinite(getattr(self, name)) or getattr(self, name) <= 0:
                raise ValueError(f'{name}은 유한한 양수여야 합니다.')
        if self.gps_mode not in ('auto', 'manual', 'report'):
            raise ValueError("gps_mode는 'auto', 'manual', 'report' 중 하나입니다.")
        if not isinstance(self.rescue, bool):
            raise ValueError('rescue는 True/False여야 합니다.')
        if not math.isfinite(self.rescue_range) or self.rescue_range <= 6.0:
            raise ValueError('rescue_range는 6 m보다 커야 합니다 (사람 둘레 접근 경로 밖에서 넘긴다).')


class RescueSortie:
    """전체 틀의 한 에피소드. 익수자 GPS 는 신고로 받거나, set_gps 로 찍거나, 자동으로 정한다 (SortieSettings.gps_mode)."""

    person_detector = None   # 사람 검출기. None 이면 정답 검출기 (run_sim --detector yolo 가 넣는다)

    def __init__(self, *, waves=None, settings=None, splash_sea=False, skip_intro=False):
        self.settings = SortieSettings() if settings is None else settings
        self._assemble(waves, splash_sea)
        self.stage = SortieStage.STOWED
        self.gps_fix = None
        self.report = None   # 신고자가 알려 준 방향·거리 (VictimReport, gps_mode='report')
        self.along_report = False   # 수색 중: 둘레가 아니라 신고 방향을 따라 찾는지
        self.controller = None
        self.mission = None
        self.person_camera = None   # 항해 시작 때 켠다
        self._transit_since = None   # 항해를 시작한 시각 [s]
        self._search_since = self._look_since = None   # 첫 수색·이번 둘러보기를 시작한 시각 [s]
        self._search_center = self._search_pan = None   # 수색 중심 (월드 xy), 카메라를 돌리는 방향 [rad]
        self._search_route = self._search_leg_since = None   # 둘레 수색에서 남은 자리들, 지금 자리로 떠난 시각 [s]
        self.failure = None   # 구조를 시작하기 전에 실패한 이유 (Failure). 구조 중 실패는 mission.failure
        self._sighted = False   # 항해 목표를 찾은 익수자로 옮겼는지
        self._sightings = self._seen_frames = 0   # 익수자를 연속으로 찾은 장 수, 지난번까지 찾은 장 수
        self.tow_goal = None   # 견인할 거리 [m] (구조 시작 때 정함)
        self.shore = next((part for part in self.world.parts if isinstance(part, ShoreCall)), None)
        if self.shore is None:
            raise RuntimeError('육지 출항에는 발견 연출이 필요합니다.')
        self.shore.extend_walk(self.settings.launch_delay)
        self._afloat_since = None
        if skip_intro:
            self._skip_intro()

    # ── 맵마다 다른 것 (월미도: wolmido_sortie.WolmidoSortie) ──
    def _assemble(self, waves, splash_sea):
        """맵·배·사람을 조립하고, 배를 물에 띄우는 자리를 정한다."""
        self.world, self.robot, self.water, self.human = build_hanagae_world(
            waves=waves, boat_on_land=True, victim_range=self.settings.victim_range,
            splash_sea=splash_sea, rescue=self.settings.rescue)
        self._launch_pos, self._launch_yaw = water_launch_pose()

    def _in_sea(self, x, y):
        """GPS 로 받을 수 있는 바다 위 자리인지."""
        west, _, south, north = SEA_BOUNDS
        return west <= x < sand_waterline_x() and south <= y <= north

    def _search_limits(self):
        """둘레 수색 때 배가 갈 수 있는 범위 (남서쪽 끝, 북동쪽 끝) [m]."""
        west, _, south, north = SEA_BOUNDS
        return ((west + SEARCH_MARGIN, south + SEARCH_MARGIN),
                (float(self._launch_pos[0]), north - SEARCH_MARGIN))   # 해안 쪽은 배를 띄운 자리까지만

    def _tow_plan(self):
        """(견인 방향 [rad], 견인 거리 [m]). 해안(+x) 쪽, 사람이 TOW_END_DEPTH 물까지."""
        return 0., float(x_at_depth(TOW_END_DEPTH) - self.world.data.xpos[self.human.body_id, 0])

    @property
    def arrived(self):
        """익수자 GPS 에 도착했는지 (그 뒤 구조 단계 포함)."""
        return self.stage in (SortieStage.ARRIVED, SortieStage.RESCUE, SortieStage.COMPLETE, SortieStage.FAILED)

    @property
    def done(self):
        """에피소드가 끝났는지: 구조를 하면 완료·실패, 안 하면 도착."""
        if not self.settings.rescue:
            return self.stage == SortieStage.ARRIVED
        return self.stage in (SortieStage.COMPLETE, SortieStage.FAILED)

    @property
    def can_set_gps(self):
        """GPS 를 찍을 수 있는 때인지 (항해를 시작하기 전)."""
        return self.stage in (SortieStage.STOWED, SortieStage.LAUNCHING)

    @property
    def waiting_for_gps(self):
        """배는 떠서 출발할 준비가 됐는데 GPS 를 아직 안 찍어 기다리는 중인지 (gps_mode='manual')."""
        return (self.settings.gps_mode == 'manual' and self.gps_fix is None
                and self.stage == SortieStage.LAUNCHING and self._launch_settled())

    def set_gps(self, x, y):
        """익수자 위치를 찍는다 (월드 좌표 [m], +x 해안·+y 북). 항해를 시작하기 전까지는 다시 찍을 수 있다.

        배가 뜨기 전에 찍으면 저장해 두었다가 쓴다. 바다 밖 좌표는 ValueError, 출발한 뒤에는 RuntimeError."""
        if not self.can_set_gps:
            raise RuntimeError('이미 출발해서 GPS를 바꿀 수 없습니다.')
        x, y = float(x), float(y)
        if not (math.isfinite(x) and math.isfinite(y)):
            raise ValueError('GPS 좌표는 유한한 숫자여야 합니다.')
        if not self._in_sea(x, y):
            raise ValueError(f'GPS 좌표 ({x:.1f}, {y:.1f})는 바다 밖입니다.')
        self.gps_fix = np.array([x, y])
        self.report = None   # 직접 찍으면 신고 대신 쓴다

    def _take_report(self):
        """발견 연출의 사람이 익수자를 가리키고 나면 그 자리에서 한 신고를 받는다. 연출을 건너뛰면 처음에 받는다."""
        if self.settings.gps_mode != 'report' or self.gps_fix is not None or self.shore.phase_name() in ('walk', 'spot'):
            return
        caller = next(beat['p1'] for beat in self.shore.route.beats if beat['name'] == 'spot')
        self.report = make_report(caller[:2], self.world.data.xpos[self.human.body_id, :2], self.settings.report)
        self.gps_fix = self.report.point_within(*self._search_limits())   # 눈대중이 길어도 배가 갈 수 있는 바다 안으로

    def readings(self):
        boat = self.world.data.xpos[self.robot.body_id]
        victim = self.world.data.xpos[self.human.body_id]
        state = dict(stage=self.stage.value, time=float(self.world.data.time),
                     boat_xy=boat[:2].copy(), victim_xy=victim[:2].copy(),
                     gps_xy=None if self.gps_fix is None else self.gps_fix.copy(),
                     shore_gap=float(abs(victim[0] - SHORE_X)),
                     distance_to_gps=None, phase=None, forward=0., steering=0.)
        if self.controller is not None:
            nav = self.controller.readings()
            state.update(distance_to_gps=nav['distance'], phase=nav['phase'],
                         forward=nav['forward'], steering=nav['steering'])
        if self.mission is not None:
            rescue = self.mission.readings()
            state.update(rescue_phase=(self.mission.failure.code.value if self.mission.failed
                                       else 'COMPLETE' if self.mission.arrived else rescue['phase']),
                         tow_progress=rescue['tow_progress'], tow_goal=self.tow_goal,
                         held=rescue['held'], tension=rescue['tension'])
        return state

    def step(self):
        world = self.world
        if self.can_set_gps:
            self._take_report()
        if self.stage == SortieStage.STOWED:
            finished = self.shore.play_step(world, self.robot)
            if finished:
                self._launch()
            return True

        if self.stage == SortieStage.LAUNCHING:
            from sim.world.world import advance_world
            advance_world(world)
            if self._afloat_since is None:
                self._afloat_since = float(world.data.time)
            if self._launch_settled() and not self.waiting_for_gps:
                self._start_transit()
            return True

        if self.stage == SortieStage.TRANSIT:
            self.controller.step()
            self._sweep_until_seen()
            self._follow_sighting(self.person_camera.update(world.data))
            self._drop_wrong_person()
            if self.settings.rescue:
                if self._person_in_range():
                    self._start_rescue()
                elif (self.controller.readings()['distance'] <= self.settings.rescue_range
                      and not self._recently_seen()):
                    self._start_search()
            elif self.controller.arrived:
                self.stage = SortieStage.ARRIVED
            return True

        if self.stage == SortieStage.SEARCH:
            self._search_step()
            return True

        if self.stage == SortieStage.RESCUE:
            self.mission.step()
            if self.mission.person_camera is None:   # 정답 조준: 카메라는 화면용으로만 따라 돈다
                self.person_camera.update(world.data)
            if self.mission.failed:
                self.stage = SortieStage.FAILED
            elif self.mission.arrived:
                self.stage = SortieStage.COMPLETE
            return True

        if self.stage == SortieStage.ARRIVED:
            self.controller.step()
            return True
        # 완료·실패 뒤: 배는 멈추고 물리만 흐른다
        from sim.world.world import advance_world
        self.robot.set_command(0, 0)
        advance_world(world)
        return True

    def _start_search(self):
        """목표 근처까지 왔는데 익수자가 안 보임: 카메라를 한쪽으로 계속 돌려 사방을 보며 찾는다.

        목표 = 신고받거나 찍은 GPS, 또는 멀리서 본 자리 (멀면 거리 오차가 커서 가 보면 없을 수 있다).
        신고한 자리에 왔는데 한 번도 못 봤으면 멈추지 않고 신고 방향을 따라가고, 아니면 그 자리에 멈춰 둘러본다."""
        now = float(self.world.data.time)
        if self._search_since is None:
            self._search_since = now   # 제한 시간은 첫 수색부터 잰다 (본 자리를 헛걸음해도 끝없이 되풀이하지 않게)
        self._look_since = now
        self._search_center = self.controller.target_xy.copy()
        self.along_report = (self.settings.search_along_report and self.report is not None
                             and np.array_equal(self._search_center, self.gps_fix))
        self._search_route = None
        self._forget_sighting()
        self.stage = SortieStage.SEARCH

    def _forget_sighting(self):
        """지금까지의 추적을 버리고 카메라가 보던 쪽부터 다시 돌린다."""
        from sim.robot.person_camera import PersonTracker
        camera = self.person_camera
        camera.tracker = PersonTracker(camera.settings)
        self._search_pan = camera.gimbal.pan
        self._sighted, self._sightings = False, 0

    def _drop_wrong_person(self):
        """검출기가 따라가던 사람을 정상으로 보고 놓았으면 (pose_detector) 추적을 버리고 가던 곳으로 되돌아간다."""
        if not getattr(self.person_detector, 'released', False):
            return
        self.person_detector.released = False
        moved = self._sighted
        self._forget_sighting()
        self.person_camera.keypoint_trackers = {}
        if moved:
            self.controller.target_xy[:] = self.gps_fix if self._search_center is None else self._search_center

    def _search_step(self):
        """신고 방향을 따라가거나, 제자리에서 둘러본 뒤 둘레를 돈다. 찾으면 그쪽으로 다시 항해하고, 다 돌아도 없으면 실패로 끝낸다."""
        camera, now = self.person_camera, float(self.world.data.time)
        if self.person_detector is not None and self._recently_seen():
            self._look_since += float(self.world.model.opt.timestep)   # 찾은 사람을 지켜보는 동안은 둘러본 시간에서 뺀다
        looked = self.along_report or now - self._look_since >= self.settings.search_look_seconds
        searched = looked and not self._next_search_point()
        self.controller.step()
        if camera.seen and not self._recently_seen():
            self._forget_sighting()   # 언뜻 보고 놓침: 그쪽만 훑지 말고 계속 돌린다
        if not camera.seen:
            rate = camera.settings.search_rate_deg if self._search_route is None else SEARCH_CIRCLE_RATE
            self._search_pan += math.radians(rate) * float(self.world.model.opt.timestep)
            mount = camera.gimbal.mount(self.world.data)[:2]
            camera.initial_guess = mount + SEARCH_LOOK * np.array([math.cos(self._search_pan), math.sin(self._search_pan)])
        self._follow_sighting(camera.update(self.world.data))
        self._drop_wrong_person()
        if self._sighted:
            self.controller.reset()   # 멈춰 있던 시간을 '갇힘'으로 보고 후진하지 않게 접근을 새로 시작한다
            self.stage = SortieStage.TRANSIT
        elif searched or now - self._search_since >= self.settings.search_timeout:
            from sim.world.watchdog import Failure, FailureCode
            where = '신고 방향을 따라' if self.along_report else 'GPS 근처에서'
            self.failure = Failure(FailureCode.STAGE_TIMEOUT, SortieStage.SEARCH.value, now,
                                   f'{where} {now - self._search_since:.0f}초 동안 익수자를 찾지 못했습니다')
            self.stage = SortieStage.FAILED

    def _circle_route(self):
        """수색 중심 둘레를 한 바퀴 도는 자리들 (월드 xy). 바다 밖으로 나가는 자리는 안쪽으로 당긴다. 뱃머리 쪽부터 돈다."""
        rotation = self.world.data.xmat[self.robot.body_id].reshape(3, 3)
        start = math.atan2(rotation[1, 0], rotation[0, 0])
        angles = start + 2 * math.pi * np.arange(SEARCH_POINTS + 1) / SEARCH_POINTS   # 처음 자리로 돌아와 끝난다
        points = self._search_center + self.settings.search_radius * np.column_stack([np.cos(angles), np.sin(angles)])
        return list(np.clip(points, *self._search_limits()))

    def _next_search_point(self):
        """수색 목표를 필요하면 다음 자리로 옮긴다. 다 돌았으면 False."""
        now = float(self.world.data.time)
        if self._search_route is None and self.along_report:   # 달리던 그대로 이어 간다
            self._search_route = self.report.search_route(*self._search_limits(), self.settings.search_radius, SEARCH_LEG)
        elif self._search_route is None:
            self._search_route = self._circle_route()
            self.controller.reset()   # 멈춰 둘러본 시간을 '갇힘'으로 보지 않게
        elif (self.controller.readings()['distance'] > SEARCH_REACHED
              and now - self._search_leg_since < SEARCH_POINT_SECONDS):
            return True
        if not self._search_route:
            return False
        self.controller.target_xy[:] = self._search_route.pop(0)
        self._search_leg_since = now
        return True

    def _sweep_until_seen(self):
        """익수자를 한 번도 못 찾은 동안 카메라가 볼 곳을 GPS 방향 좌우로 훑는다 (폭·빠르기는 카메라의 놓친 뒤 훑기와 같다).

        GPS 쪽만 보면 시야(좌우 26도) 밖의 익수자를 끝까지 못 찾는다. 찾은 뒤에는 카메라가 스스로 따라간다."""
        camera = self.person_camera
        if camera.seen:
            return
        width = math.radians(camera.settings.search_half_width_deg)
        rate = math.radians(camera.settings.search_rate_deg)
        angle = width * math.sin(rate / width * (self.world.data.time - self._transit_since))
        boat = self.world.data.xpos[self.robot.body_id, :2]
        east, north = self.gps_fix - boat
        camera.initial_guess = boat + (east * math.cos(angle) - north * math.sin(angle),
                                       east * math.sin(angle) + north * math.cos(angle))

    def _recently_seen(self):
        """카메라가 익수자를 방금(놓침 판정 시간 안에) 봤는지."""
        camera = self.person_camera
        return camera.seen and (float(self.world.data.time) - camera.tracker.last_seen
                                <= camera.settings.search_after_seconds)

    def _sighting_error(self):
        """추적한 익수자 위치의 오차 σ [m]. 거리 오차는 거리 제곱에 비례한다 (12 m 에서 약 0.5, 80 m 20, 165 m 84)."""
        return math.sqrt(float(np.linalg.eigvalsh(self.person_camera.tracker.covariance[:2, :2])[-1]))

    def _follow_sighting(self, rendered):
        """항해 중 카메라가 익수자를 SIGHTING_FRAMES 장 연속으로 찾으면 항해 목표를 그 자리로 옮긴다.

        찍은 gps_fix 는 기록으로 남긴다. 놓치면 마지막으로 본 자리로 계속 간다. rendered: 이번 스텝에 새 장을 그렸는지."""
        if not rendered:
            return
        camera = self.person_camera
        found = camera.seen_frames > self._seen_frames   # 화면에 있어도 거리를 못 재면 세지 않는다
        self._seen_frames = camera.seen_frames
        self._sightings = self._sightings + 1 if found else 0
        if (self._sightings >= SIGHTING_FRAMES and self._sighting_error() <= SIGHTING_ERROR
                and getattr(self.person_detector, 'confirmed', True)):
            self.controller.target_xy[:] = camera.estimate()
            self._sighted = True

    def _person_in_range(self):
        """구조를 시작할 수 있게 익수자 앞(rescue_range 안)에 왔는지.

        찍은 GPS 만 보면 익수자 너머를 찍었을 때 사람 바로 옆에서야 넘어가 접근 경로(반지름 4.5 m)를 못 만들고 멈춘다.
        카메라로 볼 때는 방금 봤고 위치가 정확할 때만 믿는다: 2026-12-25 측정에서 165 m 밖의 사람을 한 장 보고
        0.3 m 앞으로 재거나, 멀리서 잘못 잰 자리에 도착해 82 m 떨어진 채 구조를 시작했다."""
        if self.settings.aim == 'truth':
            person, confirmed = self.world.data.xpos[self.human.body_id, :2], True
        elif self._recently_seen() and self._sighting_error() <= RESCUE_ERROR:
            person = self.person_camera.estimate()
            confirmed = getattr(self.person_detector, 'confirmed', True)
        else:
            return False
        offset = self.world.data.xpos[self.robot.body_id, :2] - person
        gap = float(np.linalg.norm(offset))
        if gap < RESCUE_MIN_GAP:   # 늦게 찾아 이미 너무 가까움: 접근 경로를 만들 만큼 물러난 뒤 시작한다
            away = offset / gap if gap > .1 else np.array([1., 0.])
            self.controller.target_xy[:] = person + self.settings.rescue_range * away
            return False
        return confirmed and gap <= self.settings.rescue_range

    def _start_rescue(self):
        """도착한 자리에서 잡기 구조를 시작한다. 견인 방향·거리는 _tow_plan.

        사람이 배를 직접 잡는 HoldMission (2026-12-04 태수, hold_mission.py). 12-07 동경: 구명환 발사 구조는 뺐다."""
        from sim.world.grasp import HumanGrasp
        from sim.world.hold_mission import HoldMission
        from sim.world.hold_mission import RescueMissionSettings
        from sim.world.watchdog import WatchdogSettings

        grasp = next(part for part in self.world.parts if isinstance(part, HumanGrasp))
        tow_heading, self.tow_goal = self._tow_plan()
        # 견인이 200 m 가까이 되므로 월미도(견인 100 초·전체 240 초)보다 넉넉히. [시험값]
        # 잡기는 후진 시작부터 사람이 헤엄쳐 와 잡을 때까지라 attach_timeout 을 길게 [시험값]
        watchdog = WatchdogSettings(attach_timeout=40., tow_timeout=600., mission_timeout=900.)
        tow = RescueMissionSettings(tow_distance=self.tow_goal, tow_speed=TOW_SPEED)
        camera = self.person_camera if self.settings.aim == 'camera' else None
        if camera is not None and camera.seen:
            # HoldMission 이 카메라 추적을 초기화한다. 찾은 위치를 넘기지 않으면 빗나간 GPS 를 다시 목표로 삼는다
            camera.initial_guess = camera.estimate()
        self.mission = HoldMission(
            self.world, self.robot, grasp, tow_heading=tow_heading, settings=tow, watchdog_settings=watchdog,
            tow_avoid=self.settings.tow_avoid, approach_avoid=self.settings.approach_avoid, person_camera=camera)
        self.stage = SortieStage.RESCUE

    def close(self):
        """카메라 렌더러를 닫는다. 다음 에피소드 렌더러가 쓰이는 중에 늦게 지워지면 그 GL 자원을 지운다."""
        cameras = [self.person_camera]
        for controller in (self.controller, None if self.mission is None else self.mission.controller):
            cameras.append(None if controller is None else controller.camera)
        parked = None if self.mission is None else self.mission._parked_camera
        if parked is not None:
            cameras.append(parked[0])
            self.mission._parked_camera = None
        for camera in cameras:
            if camera is not None:
                camera.close()
        self.person_camera = None
        for controller in (self.controller, None if self.mission is None else self.mission.controller):
            if controller is not None:
                controller.camera = controller.memory = None

    def _skip_intro(self):
        """발견 연출 없이, 배가 이미 물가에 떠 있는 상태에서 시작한다."""
        import mujoco

        _set_boat_pose(self.world, self.robot, self.shore.route.boat_end, self.shore.route.boat_yaw)
        self.shore.elapsed = self.shore.duration
        self.shore.done = True
        self.shore.playing = False
        self.shore.write(self.world.model, self.world.data)
        mujoco.mj_forward(self.world.model, self.world.data)
        self.stage = SortieStage.LAUNCHING
        self._afloat_since = 0.0

    def _launch(self):
        """발견 연출이 배를 물가에 둔 직후. 연출이 없으면 수면 배치로 옮긴다."""
        if self.shore is None or not self.shore.done:
            _set_boat_pose(self.world, self.robot, self._launch_pos, self._launch_yaw)
        self.robot.set_command(0, 0)
        self.stage = SortieStage.LAUNCHING
        self._afloat_since = float(self.world.data.time)

    def _launch_settled(self):
        """물에 뜬 뒤 launch_hold 가 지났는지."""
        return (self._afloat_since is not None
                and self.world.data.time - self._afloat_since + 1e-12 >= self.settings.launch_hold)

    def _start_transit(self):
        """신고받거나 찍은 GPS 로 항해를 시작한다. 없으면(auto) 지금 익수자 수평 좌표를 쓴다."""
        if self.gps_fix is None:
            self.gps_fix = self.world.data.xpos[self.human.body_id, :2].copy()
        target = self.gps_fix.copy()   # 기록용 gps_fix 와 제어 목표를 따로 둔다
        boat = self.world.data.xpos[self.robot.body_id, :2]
        heading = math.atan2(target[1] - boat[1], target[0] - boat[0])
        self.controller = PhaseManager(
            self.world, self.robot, target, target_heading=heading, settings=self.settings.approach,
            avoid=self.settings.avoid)
        if self.person_camera is None:
            self.person_camera = PersonCamera(self.world, self.robot, settings=self.settings.person_camera,
                                              initial_guess=target, detector=self.person_detector)
        self._transit_since = float(self.world.data.time)
        self.stage = SortieStage.TRANSIT
