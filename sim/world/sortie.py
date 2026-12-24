"""하나개 출항 시나리오: 발견 → 배를 물가에 띄움 → 익수자 GPS 찍기 → 항해 → 사람이 배를 잡음 → 견인.

GPS 는 set_gps(x, y) 로 넣는다. 안 넣으면 익수자 실제 좌표를 자동으로 쓰고(gps_mode='auto', 기본), 'manual' 이면 넣을 때까지 기다린다.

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


class SortieStage(str, Enum):
    STOWED = 'STOWED'          # 지상에 대기
    LAUNCHING = 'LAUNCHING'    # 사람이 배를 물에 띄움
    TRANSIT = 'TRANSIT'        # GPS 목표로 항해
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


@dataclass(frozen=True)
class SortieSettings:
    launch_delay: float = 3.0       # 지상 대기 [s]
    launch_hold: float = 1.0        # 출항 후 GPS 찍기 전 수면 안정 [s]
    victim_range: float = VICTIM_RANGE
    approach: ApproachSettings = field(default_factory=_long_range_approach)
    # 암초를 돌아갈 때도 감속하지 않는다 (full_speed)
    avoid: AvoidSettings = field(default_factory=lambda: AvoidSettings(full_speed=True))
    # 도착 뒤 구명환 발사·견인까지 한다. False 면 구조 장비 없이 도착에서 끝난다
    rescue: bool = True
    # 익수자 GPS 까지 이 거리 [m] 안에 들어오면 발사 구조로 넘긴다. 구조 접근은 사람 둘레 경로(반지름 4.5 m)
    #   밖에서 시작해야 해서, 항해 도착(5 m 안 정지)까지 기다리지 않는다
    rescue_range: float = 12.0
    # 견인 중 암초 돌아가기. 사람이 줄 끝에서 안쪽으로 따라오므로 항해(1.6 m)보다 넓게 비켜 간다 [시험값]
    #   견인은 약 0.5 m/s 라 0.5 초에 25 cm 움직인다 → 초당 2번만 본다 (10번이면 계산 시간의 약 1/3 이 카메라)
    tow_avoid: AvoidSettings = field(default_factory=lambda: AvoidSettings(clearance=4.0, scan_hz=2.0))
    # 사람 추적 회전대 카메라 (person_camera.py). 항해 시작부터 GPS 쪽을 보고, 찾으면 계속 따라 고개를 돌린다.
    #   초당 5번 그린다 (10번이면 WSL 에서 눈에 띄게 느려진다)
    person_camera: PersonCameraSettings = field(default_factory=lambda: PersonCameraSettings(update_hz=5.0))
    # 발사 조준: 'camera' = 회전대 카메라로 추정한 손, 'truth' = 손 위치 정답 (카메라는 화면용으로만 돈다)
    #   기본 'camera' (2026-12-02 측정): 서서 허우적대는 사람은 머리·팔만 물 위라 머리 → 왼팔·오른팔 방향으로
    #   몸 방향을 잡는다 (person_camera.BodyPrior.yaw_from_arms). 하나개 40·60·120·200 m 잔잔, 40·120·200 m 파도 0.2 m
    #   모두 COMPLETE. 구명환이 떨어진 곳 → 손: 잔잔 0.15~0.19 m, 파도 0.69~1.36 m (파도에 밀려 와서 잡음)
    aim: str = 'camera'
    # 익수자 GPS: 'auto' = 안 찍었으면 익수자 실제 좌표를 쓴다, 'manual' = set_gps 로 찍을 때까지 물 위에서 기다린다
    gps_mode: str = 'auto'

    def __post_init__(self):
        if not math.isfinite(self.launch_delay) or self.launch_delay < 0:
            raise ValueError('launch_delay는 0 이상이어야 합니다.')
        if not math.isfinite(self.launch_hold) or self.launch_hold < 0:
            raise ValueError('launch_hold는 0 이상이어야 합니다.')
        if not math.isfinite(self.victim_range) or self.victim_range <= 0:
            raise ValueError('victim_range는 유한한 양수여야 합니다.')
        if self.aim not in ('camera', 'truth'):
            raise ValueError("aim은 'camera' 또는 'truth'입니다.")
        if self.gps_mode not in ('auto', 'manual'):
            raise ValueError("gps_mode는 'auto' 또는 'manual'입니다.")
        if not isinstance(self.rescue, bool):
            raise ValueError('rescue는 True/False여야 합니다.')
        if not math.isfinite(self.rescue_range) or self.rescue_range <= 6.0:
            raise ValueError('rescue_range는 6 m보다 커야 합니다 (사람 둘레 접근 경로 밖에서 넘긴다).')


class RescueSortie:
    """전체 틀의 한 에피소드. 익수자 GPS 는 set_gps 로 찍거나 자동으로 정한다 (SortieSettings.gps_mode)."""

    def __init__(self, *, waves=None, settings=None, splash_sea=False, skip_intro=False):
        self.settings = SortieSettings() if settings is None else settings
        self.world, self.robot, self.water, self.human = build_hanagae_world(
            waves=waves, boat_on_land=True, victim_range=self.settings.victim_range,
            splash_sea=splash_sea, rescue=self.settings.rescue)
        self.stage = SortieStage.STOWED
        self.gps_fix = None
        self.controller = None
        self.mission = None
        self.person_camera = None   # 항해 시작 때 켠다
        self.tow_goal = None   # 견인할 거리 [m] (구조 시작 때 정함)
        self.shore = next((part for part in self.world.parts if isinstance(part, ShoreCall)), None)
        if self.shore is None:
            raise RuntimeError('육지 출항에는 발견 연출이 필요합니다.')
        self.shore.extend_walk(self.settings.launch_delay)
        self._launch_pos, self._launch_yaw = water_launch_pose()
        self._afloat_since = None
        if skip_intro:
            self._skip_intro()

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
        west, _, south, north = SEA_BOUNDS
        if not (west <= x < sand_waterline_x() and south <= y <= north):
            raise ValueError(f'GPS 좌표 ({x:.1f}, {y:.1f})는 바다 밖입니다.')
        self.gps_fix = np.array([x, y])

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
            self.person_camera.update(world.data)
            if self.settings.rescue:
                if self.controller.readings()['distance'] <= self.settings.rescue_range:
                    self._start_rescue()
            elif self.controller.arrived:
                self.stage = SortieStage.ARRIVED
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

    def _start_rescue(self):
        """도착한 자리에서 잡기 구조를 시작한다. 견인은 해안(+x) 쪽, 사람이 TOW_END_DEPTH 물까지.

        사람이 배를 직접 잡는 HoldMission (2026-12-04 태수, hold_mission.py). 12-07 동경: 구명환 발사 구조는 뺐다."""
        from sim.world.grasp import HumanGrasp
        from sim.world.hold_mission import HoldMission
        from sim.world.hold_mission import RescueMissionSettings
        from sim.world.watchdog import WatchdogSettings

        grasp = next(part for part in self.world.parts if isinstance(part, HumanGrasp))
        victim_x = float(self.world.data.xpos[self.human.body_id, 0])
        self.tow_goal = float(x_at_depth(TOW_END_DEPTH) - victim_x)
        # 견인이 200 m 가까이 되므로 월미도(견인 100 초·전체 240 초)보다 넉넉히. [시험값]
        # 잡기는 후진 시작부터 사람이 헤엄쳐 와 잡을 때까지라 attach_timeout 을 길게 [시험값]
        watchdog = WatchdogSettings(attach_timeout=40., tow_timeout=600., mission_timeout=900.)
        tow = RescueMissionSettings(tow_distance=self.tow_goal, tow_speed=TOW_SPEED)
        camera = self.person_camera if self.settings.aim == 'camera' else None
        self.mission = HoldMission(
            self.world, self.robot, grasp, tow_heading=0., settings=tow, watchdog_settings=watchdog,
            tow_avoid=self.settings.tow_avoid, person_camera=camera)
        self.stage = SortieStage.RESCUE

    def close(self):
        """카메라 렌더러를 닫는다. 다음 에피소드 렌더러가 쓰이는 중에 늦게 지워지면 그 GL 자원을 지운다."""
        cameras = [self.person_camera]
        for controller in (self.controller, None if self.mission is None else self.mission.controller):
            cameras.append(None if controller is None else controller.camera)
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
        """찍은 GPS 로 항해를 시작한다. 안 찍었으면(auto) 지금 익수자 수평 좌표를 쓴다."""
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
                                              initial_guess=target)
        self.stage = SortieStage.TRANSIT
