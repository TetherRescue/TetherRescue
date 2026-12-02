"""구명환 발사 구조 시나리오: 접근 → 선미를 사람 쪽으로 정렬 → 발사 → 사람이 잡기 → 견인 → 정지.

2026-11-19 결정 (동경): 줄을 풀어 건네는 대신 배 홈 위 발사대에서 구명환을 쏜다.
- 배 쪽 (robot/launcher.py, robot.py 윈치, 동경): 발사대 고정·겨누기·발사, 발사 순간 윈치 자유 풀림
- 받는 쪽 (grasp.py, 가영): HumanGrasp.try_grab(delivery_ready=...) 가 거리·속도를 확인해 손에 연결
- 로프 (tether.py, 가영): 처음부터 배 tow_point ↔ 환 lifebuoy_tow_point 에 연결 (발사 전엔 느슨)
기존 rescue_mission.py (환을 처음부터 사람이 착용, 도착 후 로프 연결) 는 그대로 둔다.

근사: 공기 저항·바람 없음. 사람이 팔을 뻗는 동작은 없고, 잡는 점이 손에서 reach 안이고 느리면 잡았다고 본다.
"""

from dataclasses import dataclass, replace
from enum import Enum
import math

import numpy as np

from sim import config
from sim.frames import body_velocity_w
from sim.robot.launcher import Launcher, LOADED
from sim.robot.phase_manager import ApproachSettings, WindowMean
from sim.robot.rescue_approach import RescueApproach, RescueApproachSettings, RescueStage
from sim.world.rescue_mission import RescueMissionSettings
from sim.world.watchdog import FailureCode, MissionWatchdog, WatchdogSettings


class LaunchStage(str, Enum):
    APPROACH = 'APPROACH'
    LAUNCH = 'LAUNCH'      # 발사 후 환이 물에 떨어질 때까지
    GRAB = 'GRAB'          # 떨어진 환을 사람이 잡을 때까지
    TOW = 'TOW'
    COMPLETE = 'COMPLETE'
    FAILED = 'FAILED'


# Watchdog 단계 시간 제한은 APPROACH / ATTACH / TOW 이름으로 걸린다. 발사·잡기 = 사람에게 연결되는 단계 → ATTACH
_WATCHDOG_STAGE = {LaunchStage.LAUNCH: 'ATTACH', LaunchStage.GRAB: 'ATTACH'}


@dataclass(frozen=True)
class LaunchSettings:
    """시연용 가정값. 거리 m, 속도 m/s."""

    # 사람이 팔을 뻗어 환을 잡을 수 있는 거리 (손 site ↔ 환 잡는 점). HumanGrasp 기본 0.08 m 보다 넓게:
    # 팔 뻗는 동작이 아직 없어서 이 범위 안에 오면 잡았다고 본다 (고정 잡기 근사). 실험(2026-11-19) 기준
    reach: float = .45
    grab_relative_speed: float = .25
    # 물에 닿았다고 보는 환 중심 높이 (수면 위) [m]
    landing_height: float = .06
    # 발사 자리에 멈추는 허용 오차. 발사대가 손을 향해 다시 겨누므로 5 cm 정밀 정지가 필요 없다.
    # 이유 (2026-11-19 측정): 5 cm·8°·1 초 유지로는 정렬에만 14~19 초. 아래 값으로 발사 12~26 초, 착수 오차 그대로
    # [실험값 — 11/23 회의에서 확정]
    # 변경 2026-11-30: stop_tolerance .4 → .7, 다시 다가가는 간격 .3 → .1 (stop_reapproach_margin).
    #   U-Safe 크기(12 kg) 배는 월미도 기본 파도에서 사람과 함께 밀려 0.5~0.65 m 에 멈춘 채, 제자리 회전만 하는
    #   정착 상태로 150 초 시간 초과 (도착 0.4 m 와 재접근 0.7 m 사이). 발사대가 쏠 때 손을 다시 겨누므로 넓혀도 됨
    stop_radius: float = .3
    stop_tolerance: float = .7
    stop_heading_deg: float = 15.
    stop_hold_seconds: float = .2
    # 견인 속도 제어 이득 [N/(m/s)]. 접근·정밀 정지용 60 이면 60 × 0.7 m/s = 최대 42 N 이라 사람이 0.23 m/s 로만 끌려왔다.
    # 이유 (2026-11-25 측정, 50 m 잔잔한 물): 60 → 200 이면 견인 46 → 28 초, 사람 최대 0.23 → 0.40 m/s,
    # 최대 장력 155 → 175 N. 힘 상한 60 N 은 그대로 (160 N 으로 올려도 거의 같은 시간, 허우적대는 사람에게서 장력만 커짐)
    tow_speed_gain: float = 200.
    # 견인 힘 상한 [N]. 추진기 전부는 2 × 78 = 156 N. [시험값]
    #   2026-12-02 동경, 하나개 185 m 견인 잔잔한 물 측정 (힘 상한 → 견인 시간·장력 평균·머리 중심이 물 아래인 시간):
    #     60 N 350 초·54 N·0.1% / 100 N 297 초·93 N·0.1% / 156 N 351 초·125 N·19%
    #   세게 끌수록 사람이 물을 헤쳐 빨라지지 않고 머리만 잠긴다 → 100 N (전에는 접근용 60 N 을 그대로 썼다)
    tow_max_force: float = 100.
    # 견인 끝에서 배가 stop_tolerance 보다 이만큼 [m] 더 벗어나면 다시 다가간다 (아래 _start_tow)
    tow_reapproach_margin: float = .05
    # 발사 자리에서 stop_tolerance 보다 이만큼 [m] 더 벗어나면 다시 다가간다
    stop_reapproach_margin: float = .1
    # 2026-11-30: 환이 홈 안 높이 가운데에 실려 파도 마루가 배를 덮으면 환이 물속에 잠긴다. 그때 쏘면 물을 헤치며
    #   느려져 (월미도 기본 파도: 4.85 → 1.98 m/s) 손에서 1.37 m 앞에 떨어졌다 → 환 아래면이 수면 아래로
    #   이만큼 [m] 넘게 잠겨 있으면 기다린다. fire_wait_seconds 를 넘게 기다리면 그냥 쏜다
    # 고침 2026-11-30: 처음엔 "환 아래면이 수면보다 0.02 m 위" 였는데, 잔잔한 물에서도 환 아래면이 수면 아래
    #   0.005 m 라 늘 5 초를 다 기다린 뒤 쏘았다 → 잔잔한 물 높이보다 조금 더 잠긴 정도까지 허용
    fire_max_submerge: float = .008
    fire_wait_seconds: float = 5.
    # 견인 완료 판정의 평균 시간 [s] (2026-11-30 동경). 사람 속도·줄 장력을 순간값 또는 최근 이 시간 평균으로 판정한다.
    #   이유 (기본 파도 2배·만조 측정): 57 초에 이미 8 m 끌려와 목표 0.33 m 안이었는데, 파도에 흔들린 사람 속도가
    #   0.04~0.18 m/s 를 오가 "0.05 m/s 이하 1 초 유지"를 못 채우고 125 초에 견인 시간 초과. [제안 / 시험값]
    completion_average_seconds: float = 3.

    def __post_init__(self):
        for value in vars(self).values():
            if not math.isfinite(value) or value <= 0:
                raise ValueError('발사 설정은 유한한 양수여야 합니다.')


class LaunchMission:
    def __init__(self, world, robot, launcher, grasp, rope, *, tow_heading=0., settings=None, launch=None,
                 watchdog_settings=None, person_camera=None, tow_avoid=None):
        """person_camera: PersonCamera 를 주면 사람 손 위치를 정답 대신 카메라 추정으로 쓴다 (접근·발사 조준).
        잡았는지·간격 판정은 그대로 물리 정답이다 (판정은 센서가 아니라 시뮬레이터 몫).
        tow_avoid: AvoidSettings 를 주면 견인(TOW) 중에만 배 카메라로 고정 장애물을 돌아간다 (하나개 암초).
          사람 둘레를 도는 접근·정렬 중에는 켜지 않는다 (갇힘 후진이 정밀 정렬을 방해할 수 있다)."""
        import mujoco

        if not robot.winch:
            raise ValueError('winch=True 인 로봇이 필요합니다.')
        if rope not in world.parts or not rope.attached or launcher not in world.parts:
            raise ValueError('발사 시나리오의 로프는 처음부터 연결, 발사대는 조립되어 있어야 합니다.')
        self.world, self.robot, self.launcher, self.grasp, self.rope = world, robot, launcher, grasp, rope
        # 견인 속도 상한 0.4 → 0.7 m/s (2026-11-19 측정: 사람 실제 속도 최고 0.23 m/s, 최대 장력 158 N,
        # 머리 높이 변화는 0.4 와 0.3 cm 차이). 1.0 이면 장력 221 N. [실험값 — 11/23 회의에서 확정]
        self.settings = RescueMissionSettings(tow_distance=10., tow_speed=.7) if settings is None else settings
        self.launch = LaunchSettings() if launch is None else launch
        launch_nav = self.launch
        navigation = replace(ApproachSettings(), capture_radius=launch_nav.stop_radius,
                             position_tolerance=launch_nav.stop_tolerance,
                             reapproach_radius=launch_nav.stop_tolerance + launch_nav.stop_reapproach_margin,
                             heading_tolerance=math.radians(launch_nav.stop_heading_deg),
                             speed_tolerance=.1, yaw_speed_tolerance=.1,
                             arrival_hold_seconds=launch_nav.stop_hold_seconds)
        approach = RescueApproachSettings(staging_gap=config.Launcher.STAGING_GAP,
                                          connection_gap=config.Launcher.STAGING_GAP - 1.)
        # 환은 배에 실려 있으므로 다가갈 기준은 사람 손, 선체 간격 검사 대상은 사람만
        self.person_camera = person_camera
        self.tow_avoid = tow_avoid
        source = None if person_camera is None else self._camera_hand
        self.approach = RescueApproach(world, robot, tow_heading=tow_heading, settings=approach, navigation=navigation,
                                       target_site=grasp.hand_name, victim_bodies=(config.Names.HUMAN_BODY,),
                                       target_source=source)
        self.controller = self.approach.controller
        self.human_body = world.model.body(config.Names.HUMAN_BODY).id
        self.watchdog = MissionWatchdog(WatchdogSettings(attach_timeout=20.)
                                        if watchdog_settings is None else watchdog_settings)
        self._initial = mujoco.MjData(world.model)
        mujoco.mj_copyData(self._initial, world.model, world.data)
        self.reset()

    def attach_person_camera(self, person_camera):
        """이미 만든 미션에 카메라를 붙인다 (다른 담당의 맵 조립 함수를 고치지 않고 카메라를 쓰려고). 출발 배치로 리셋한다."""
        self.person_camera = person_camera
        self.approach.target_source = self._camera_hand
        self.reset()

    # ── 상태 ─────────────────────────────────────────────────
    @property
    def failed(self):
        return self.watchdog.failure is not None

    @property
    def failure(self):
        return self.watchdog.failure

    @property
    def arrived(self):
        return self.stage == LaunchStage.COMPLETE

    @property
    def display_data(self):
        return self.world.data

    @property
    def target_xy(self):
        return self.controller.target_xy

    @property
    def target_heading(self):
        return self.approach.target_heading

    @property
    def ring_site(self):
        return self.world.model.site(config.Names.LIFEBUOY_TOW_SITE).id

    @property
    def minimum_observed_clearance(self):
        return self.approach.minimum_observed_clearance

    def reset(self):
        """출발 배치(환은 발사대에 고정)로 되돌린다."""
        import mujoco

        model, data = self.world.model, self.world.data
        mujoco.mj_copyData(data, model, self._initial)
        self.robot.reset_winch(model)
        self.robot.reset_inversion(model)
        self.launcher.reset(model, data)
        self.grasp.reset(model, data)
        self.robot.set_command(0, 0)
        mujoco.mj_forward(model, data)
        if self.person_camera is not None:
            self.person_camera.reset()
        self.approach.reset()
        if self.tow_avoid is not None and self.controller.camera is not None:
            # 견인 때 붙인 장애물 카메라는 떼어 낸다 (접근·정렬 중에는 끈다)
            self.controller.camera.close()
            self.controller.camera = self.controller.memory = None
        self.stage = LaunchStage.APPROACH
        self.launch_time = self.landing = self.grab_time = None
        self._human_start = None
        self._complete_since = None
        self._fire_wait_since = None
        self._tow_recent = WindowMean(self.launch.completion_average_seconds)   # (사람 vx, vy, 장력)
        self.watchdog.reset(data.time, self.stage.value)

    def readings(self):
        model, data = self.world.model, self.world.data
        state = self.approach.readings()
        grab = self.grasp.metrics(model, data)
        progress = (0.0 if self._human_start is None else float(
            (data.xpos[self.human_body, :2] - self._human_start) @ self.approach.direction))
        velocity, _ = body_velocity_w(model, data, self.human_body)
        phase = f'APPROACH / {self.approach.stage.value}' if self.stage == LaunchStage.APPROACH else self.stage.value
        state.update(phase=phase, launcher=self.launcher.state, rope_length=self.robot.rope_length(model),
                     held=grab['held'], hand_gap=grab['distance'], hand_relative_speed=grab['relative_speed'],
                     tension=self.rope.tension(model, data), tow_progress=progress,
                     human_speed=float(np.linalg.norm(velocity[:2])),
                     shot=self.launcher.shot, landing=self.landing, inverted=self.robot.inverted)
        if self.person_camera is not None:
            state.update(self.person_camera.readings())
            hand = self._hand_target()
            state.update(hand_estimate_error=float(np.linalg.norm(hand[:2] - data.site_xpos[self.grasp.hand_site, :2])))
        if self.failed:
            state.update(failure_code=self.failure.code.value, failure_message=self.failure.message,
                         failure_time=self.failure.time)
        return state

    # ── 한 스텝 ──────────────────────────────────────────────
    def _watch_stage(self):
        return _WATCHDOG_STAGE.get(self.stage, self.stage.value)

    def _stop(self):
        self.stage = LaunchStage.FAILED
        self.robot.set_command(0, 0)
        self.controller.forward = self.controller.steering = 0.
        return False

    def step(self):
        """제어 + 물리 한 스텝. 실패하면 False (명령 0 으로 멈춤)."""
        if self.failed:
            self.robot.set_command(0, 0)
            return False
        world = self.world
        if self.watchdog.check(world.model, world.data, self.robot.body_id, self._watch_stage()):
            return self._stop()
        try:
            self._step_active()
        except RuntimeError as error:
            self.watchdog.trip(FailureCode.CONTROL_ERROR, world.data.time, self._watch_stage(), str(error))
            return self._stop()
        if self.watchdog.check(world.model, world.data, self.robot.body_id, self._watch_stage()):
            return self._stop()
        return True

    def _camera_hand(self):
        """카메라로 추정한 잡을 손 위치 (월드 xy). 아직 못 봤으면 처음 받은 대략의 위치(신고 위치)."""
        camera = self.person_camera
        if not camera.seen:
            if camera.initial_guess is None:
                raise RuntimeError('카메라가 사람을 아직 못 찾았고 대략의 위치(initial_guess)도 없습니다.')
            return camera.initial_guess
        return camera.hand_estimate('hand_l' if self.grasp.hand == 'left' else 'hand_r')

    def _hand_target(self):
        """발사 조준점 (월드). 카메라가 있으면 추정, 없으면 손 site 정답."""
        data = self.world.data
        if self.person_camera is None:
            return data.site_xpos[self.grasp.hand_site]
        x, y = self._camera_hand()
        return np.array([x, y, config.WaterParams.SURFACE_Z])

    def _hold_here(self):
        """지금 위치·견인 방향으로 목표를 고정한다. 발사 반동이나 사람 움직임을 쫓아가지 않는다."""
        data = self.world.data
        self.controller.target_xy[:] = data.xipos[self.robot.body_id, :2]
        self.controller.settings = replace(self.approach.navigation, max_speed=self.approach.settings.docking_speed)
        self.controller.reset()

    def _fire(self):
        model, data = self.world.model, self.world.data
        self._hold_here()
        hand = self._hand_target()
        velocity, distance, aim = self.launcher.aim(data, hand)
        self.launcher.fire(model, data, velocity)
        self.robot.release_winch(distance + config.Launcher.ROPE_SLACK)
        self.launch_time = float(data.time)
        self.launcher.shot = dict(time=self.launch_time, distance=distance,
                                  speed=float(np.linalg.norm(velocity)), aim=aim.copy())
        self.stage = LaunchStage.LAUNCH

    def ring_clearance(self):
        """실린 환 아래면 − 그 자리 수면 높이 [m]. 물 높이 함수가 없으면 고요한 수면 기준."""
        data = self.world.data
        ring = data.xpos[self.launcher.ring_body]
        bottom = ring[2] - config.Lifebuoy.TUBE_RADIUS
        surface = self.robot.surface_height
        if surface is None:
            return float(bottom - config.WaterParams.SURFACE_Z)
        level = surface(np.array([ring[0]]), np.array([ring[1]]), float(data.time))
        return float(bottom - np.asarray(level).ravel()[0])

    def _ring_clear_of_water(self):
        return self.ring_clearance() > -self.launch.fire_max_submerge

    def _waited_to_fire(self):
        now = float(self.world.data.time)
        if self._fire_wait_since is None:
            self._fire_wait_since = now
            self._hold_here()
        return now - self._fire_wait_since >= self.launch.fire_wait_seconds

    def _check_landing(self):
        data = self.world.data
        ring = self.launcher.ring_body
        velocity, _ = body_velocity_w(self.world.model, data, ring)
        if velocity[2] < 0 and data.xpos[ring, 2] <= config.WaterParams.SURFACE_Z + self.launch.landing_height:
            self.landing = dict(time=float(data.time),
                                grip_to_hand=self.grasp.metrics(self.world.model, data)['distance'],
                                impact_speed=float(np.linalg.norm(velocity)))
            self.stage = LaunchStage.GRAB

    def _start_tow(self):
        data = self.world.data
        self.grab_time = float(data.time)
        self._human_start = data.xpos[self.human_body, :2].copy()
        self.controller.target_xy[:] = (data.xipos[self.robot.body_id, :2]
                                        + self.settings.tow_distance * self.approach.direction)
        # 정착(SETTLE) 중인 배는 옆으로 못 간다. 허용 오차와 재접근 반경 사이가 넓으면 (전에는 0.4 ~ 0.8 m)
        # 그 사이에 멈춘 배가 완료도 재접근도 못 하고 시간 초과된다 → 간격을 좁혀 다시 다가가게 한다
        tolerance = self.approach.navigation.position_tolerance
        self.controller.settings = replace(
            self.approach.navigation, max_speed=self.settings.tow_speed, speed_gain=self.launch.tow_speed_gain,
            max_force=self.launch.tow_max_force,
            capture_radius=tolerance, reapproach_radius=tolerance + self.launch.tow_reapproach_margin)
        self.controller.reset()
        if self.tow_avoid is not None:
            self._start_tow_avoidance()
        self._tow_recent.reset()
        self.stage = LaunchStage.TOW

    def _start_tow_avoidance(self):
        from sim.robot.obstacle import CameraObstacleSensor, ObstacleMemory

        controller = self.controller
        if controller.camera is None:
            controller.camera = CameraObstacleSensor(self.world, self.robot, self.tow_avoid)
            controller.memory = ObstacleMemory(self.tow_avoid.memory_seconds)
        controller.memory.clear()

    def _step_active(self):
        import mujoco

        model, data = self.world.model, self.world.data
        mujoco.mj_forward(model, data)
        if self.person_camera is not None:
            self.person_camera.update(data)
        if self.stage == LaunchStage.APPROACH:
            # 선미 정렬(ALIGN_STERN)이 끝나 후진(BACK_IN)으로 넘어가는 순간 = 발사 자리. 후진하지 않고 쏜다
            if self.approach.stage == RescueStage.BACK_IN and self.launcher.state == LOADED:
                if self._ring_clear_of_water() or self._waited_to_fire():
                    self._fire()
                else:   # 파도 골을 기다리며 그 자리에 선다
                    self.controller.step()
                    return
            else:
                self.approach.step()   # 안에서 controller.step() → 물리 한 스텝
                return
        self.approach.check_clearance()
        landed_now = False
        if self.stage == LaunchStage.LAUNCH:
            self._check_landing()
            landed_now = self.stage == LaunchStage.GRAB
        # 물에 닿은 스텝에는 잡지 않는다 → GRAB 단계가 최소 한 스텝은 보인다 (손 바로 옆에 떨어져도)
        if self.stage == LaunchStage.GRAB and not landed_now:
            if self.grasp.try_grab(model, data, delivery_ready=self.robot.delivery_ready):
                mujoco.mj_forward(model, data)
                self._start_tow()
        self.controller.step()
        if self.stage in (LaunchStage.TOW, LaunchStage.COMPLETE):
            state = self.readings()
            velocity, _ = body_velocity_w(model, data, self.human_body)
            self._tow_recent.add(float(data.time), (velocity[0], velocity[1], state['tension']))
            settled = (state['human_speed'] <= self.settings.human_speed_tolerance
                       and state['tension'] <= self.settings.residual_tension)
            # 파도 속: 순간값이 허용값을 오가도 최근 completion_average_seconds 평균이 허용 안이면 멈춘 것으로 본다
            recent = self._tow_recent.mean()
            if not settled and recent is not None:
                settled = (math.hypot(recent[0], recent[1]) <= self.settings.human_speed_tolerance
                           and recent[2] <= self.settings.residual_tension)
            complete = (self.controller.arrived and state['held']
                        and state['tow_progress'] >= self.settings.minimum_tow_progress and settled)
            if complete:
                if self._complete_since is None:
                    self._complete_since = float(data.time)
                if data.time - self._complete_since >= self.settings.completion_hold_seconds:
                    self.stage = LaunchStage.COMPLETE
            else:
                self._complete_since = None
                if self.stage == LaunchStage.COMPLETE:
                    self.stage = LaunchStage.TOW


def build_launch_mission(*, start=(8., 3.), victim=(0., 0.), yaw=0., tow_heading=0., tow_distance=10.,
                         hand='left', launch=None, watchdog_settings=None, camera=False, report_offset=(3., -2.),
                         camera_settings=None):
    """구명환을 발사대에 실은 배·물에 뜬 사람으로 발사 시나리오를 만든다. 각도 rad.

    camera=True: 사람 손 위치를 카메라로 찾는다 (person_camera.py). 처음엔 신고 위치 = 사람 + report_offset [m]
    쪽을 보고 출발한다 (정답 위치를 주지 않으려고 일부러 어긋나게 둔다).
    """
    import mujoco

    from sim.robot.robot import Robot
    from sim.water.water import Water
    from sim.world.grasp import GraspSettings, HumanGrasp
    from sim.world.human import Human
    from sim.world.lifebuoy import Lifebuoy
    from sim.world.tether import Tether
    from sim.world.world import build_world

    if config.ROBOT_VARIANT != 'tube':
        raise ValueError('발사 구조는 구명환 있는 배(TETHER_ROBOT=tube)만 됩니다.')
    start, victim = np.asarray(start, dtype=float), np.asarray(victim, dtype=float)
    if (start.shape != (2,) or victim.shape != (2,) or not np.isfinite(start).all()
            or not np.isfinite(victim).all() or not math.isfinite(yaw) or not math.isfinite(tow_heading)):
        raise ValueError('출발·사람 위치와 방향은 유한한 값이어야 합니다.')
    launch = LaunchSettings() if launch is None else launch
    height = config.WaterParams.SURFACE_Z + config.Hull.HEIGHT / 2 - config.Expect.DRAFT
    # 배 방향은 build 전에 정해야 발사대가 환을 배 기준 자리에 놓는다
    robot = Robot(position=(*start, height), yaw=yaw, winch=True)
    human = Human(position=(*victim, config.WaterParams.SURFACE_Z - .03), grip_sites=True)
    water = Water(waves=(), floating_bodies=[config.Names.HUMAN_BODY, config.Names.LIFEBUOY_BODY],
                  surface_visual=True)
    ring = Lifebuoy(attached=False, grip_sites=True)
    rope = Tether(enabled=True, attached=True)
    grasp = HumanGrasp(hand=hand, settings=GraspSettings(max_distance=launch.reach,
                                                         max_relative_speed=launch.grab_relative_speed))
    launcher = Launcher(ring_site=grasp.ring_name)
    world = build_world(parts=[water, robot, human, ring, rope, grasp, launcher])
    mujoco.mj_forward(world.model, world.data)
    settings = RescueMissionSettings(tow_distance=tow_distance, tow_speed=.7)
    person_camera = None
    if camera:
        from sim.robot.person_camera import PersonCamera

        person_camera = PersonCamera(world, robot, settings=camera_settings,
                                     initial_guess=victim + np.asarray(report_offset, dtype=float))
    return LaunchMission(world, robot, launcher, grasp, rope, tow_heading=tow_heading, settings=settings,
                         launch=launch, watchdog_settings=watchdog_settings, person_camera=person_camera)
