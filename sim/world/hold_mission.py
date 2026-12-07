"""튜브 없는 배(TETHER_ROBOT=no_tube) 구조 시나리오: 접근 → 선미를 사람 쪽으로 정렬 → 후진 → 사람이 배를 잡기 → 견인.

2026-12-04 태수: no_tube 배는 구명환·발사대·윈치가 없고 사람이 배를 직접 잡는다 (config 배 2종 주석, CONTRACT
"U-Safe 선체" 표). 그동안 시나리오가 없어 하나개·월미도는 구명환 있는 배(tube)만 돌았다.
- 배 손잡이: 선미 홈 입구 가운데, 바닥 위 3 cm (BoatHandle). 사람은 배 뒤에서 이 점을 잡고 선 자세로 끌려온다.
  가운데여야 끄는 힘이 두 추진기 사이에 걸린다 (다리 끝을 잡게 했더니 그쪽 추진기 하나로만 끌었음, 78 N 상한).
  높이는 선 자세 손 높이(수면 근처)에 맞춘다
- 잡는 손은 몸통 옆 0.6 m (팔을 옆으로 뻗은 선 자세)라 사람 몸이 선체에 닿을 수 있다 → 선체 ↔ 사람 간격 하한을
  0.1 → 0.03 m 로 낮춘다 (후진은 0.3 m/s). 사람은 잡은 뒤 눕지 않는다 (make_victim(lay_back=False))
- 접근: RescueApproach (바깥 경로 → 선미 정렬 → 저속 후진). 선미 기준점만 줄 묶는 점 대신 손잡이.
  다가갈 기준 = 사람 손 (카메라 추정도 가능)
- 잡기: HumanGrasp(target_body=배). 손이 손잡이에서 reach 안이고 느리면 잡는다. 발버둥(Struggle)은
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
from sim.world.watchdog import FailureCode, InferenceWatchdog, MissionWatchdog, WatchdogSettings

BOAT_GRIP_SITE = config.Names.BOAT_GRIP_SITE   # 배 손잡이 site 는 Robot 이 만든다 (config.Hull.GRIP_POINT_B, 2026-12-04)
GRIP_ABOVE_BOTTOM = .03   # 손잡이 높이: 선체 바닥 위 [m] (config.Hull.GRIP_POINT_B 와 같은 값)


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


@dataclass(frozen=True)
class HoldSettings:
    """시연용 가정값. 거리 m, 속도 m/s, 힘 N."""

    # 손 ↔ 배 손잡이 거리가 이 안이고 상대 속도가 grab_relative_speed 이하면 잡는다 (발사 구조 reach 와 같음)
    reach: float = .45
    grab_relative_speed: float = .25
    # 후진해서 멈출 자리: 손이 선미 홈 입구에서 이만큼 뒤 [m]. reach 보다 작아야 멈춘 자리에서 잡을 수 있다.
    #   선체 ↔ 사람 최소 간격 검사(RescueApproachSettings.minimum_clearance 0.1 m)도 지켜야 한다 [시험값]
    standoff: float = .3
    # 선미 정렬을 시작하는 자리: 손이 선미 홈 입구에서 이만큼 뒤 [m]. 여기서 docking_speed 로 후진한다
    staging: float = 1.5
    # 후진하며 잡기를 기다릴 때 멈출 자리를 고정하는 거리 [m] (손 ↔ 손잡이). 발버둥은 손잡이가 2 m
    #   (Struggle.REACH_RANGE) 안이면 헤엄쳐 오는데, 배가 계속 손을 기준으로 자리를 잡으면 사람이 다가온 만큼
    #   물러나 서로 쫓기만 했다 (2026-12-04 측정: 둘 다 0.18 m/s, 30초 시간 초과). 이 안에서는 자리를 고정한다
    freeze_range: float = 2.5
    # 견인 속도 이득 [N/(m/s)]·힘 상한 [N]. 발사 구조(200, 100 N)는 누운 사람 머리가 잠겨 힘을 줄였지만, 배를 잡은
    #   사람은 선 자세라 물 저항이 크고 머리는 잠기지 않는다. 2026-12-04 측정 (잔잔한 물, 견인 중 평균):
    #     200·100 N → 사람 0.27 m/s, 머리 수면 위 0.18 m / 600·156 N(추진기 둘 다) → 0.43 m/s, 0.22 m
    #   하나개 견인 약 185 m 가 0.27 m/s 면 견인 시간 제한(600초)을 넘는다 → 추진기 힘을 다 쓴다 [시험값]
    tow_speed_gain: float = 600.
    tow_max_force: float = 2 * config.Thruster.MAX_FORWARD
    # 견인 끝 도착 허용 오차 [m] = 발사 구조 stop_tolerance. 0.3 m 로 두었더니 사람을 붙잡은 배가 0.30~0.35 m 에서
    #   도착·재접근을 오가며 사람을 밀어 (잡기 힘 20~46 N) 완료 판정을 못 받았다 (2026-12-04 월미도 측정)
    tow_end_tolerance: float = .7
    # 재접근 간격·완료 평균 시간은 발사 구조(LaunchSettings)와 같다
    tow_reapproach_margin: float = .05
    completion_average_seconds: float = 3.

    def __post_init__(self):
        for value in vars(self).values():
            if not math.isfinite(value) or value <= 0:
                raise ValueError('잡기 구조 설정은 유한한 양수여야 합니다.')
        if self.standoff >= self.reach:
            raise ValueError('standoff 는 reach 보다 작아야 멈춘 자리에서 잡을 수 있습니다.')
        if self.staging <= self.standoff:
            raise ValueError('staging 은 standoff 보다 커야 합니다.')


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
    """배 손잡이를 잡는 HumanGrasp. settings 는 HoldSettings (reach·상대 속도)."""
    from sim.world.grasp import GraspSettings, HumanGrasp

    settings = HoldSettings() if settings is None else settings
    return HumanGrasp(hand=hand, target_site=BOAT_GRIP_SITE, target_body=config.Names.BOAT_BODY, free_rotation=True,
                      settings=GraspSettings(max_distance=settings.reach,
                                             max_relative_speed=settings.grab_relative_speed))


def hold_parts(*, hand='left', settings=None):
    """조립 부품 [BoatHandle, HumanGrasp] (Robot·Human 다음에 넣는다). make_victim(grasp=...) 에 grasp 를 넘긴다."""
    return [BoatHandle(), hold_grasp(hand=hand, settings=settings)]


class HandleApproach(RescueApproach):
    """RescueApproach 와 같고, 선미 기준점(_stern_b)만 줄 묶는 점 대신 배 손잡이 site 로 바꾼다."""

    def handle_target(self, gap):
        """손잡이가 손에서 견인 방향으로 gap [m] 앞에 오는 배 무게중심 자리 (월드 xy)."""
        return self._body_target(gap).copy()

    def use_handle(self, site):
        model = self.world.model
        if model.site_bodyid[site] != self.robot.body_id:
            raise ValueError('손잡이는 배에 있어야 합니다.')
        self.stern_site = site
        self._stern_b = model.site_pos[site] - model.body_ipos[self.robot.body_id]
        self._staging_distance = self.settings.staging_gap - self._stern_b[0]
        if self.settings.route_radius < self._staging_distance:
            raise ValueError('바깥 경로 반지름은 대기 위치 거리 이상이어야 합니다.')


class HoldMission:
    """구조 임무 겉모습 (옛 LaunchMission 과 같음) (step·readings·failed·arrived·stage·settings·controller·approach·watchdog).

    rope 는 None (줄 없음). person_camera: 사람 손 위치를 카메라 추정으로 쓴다 (접근). 잡았는지는 물리 정답.
    tow_avoid: 견인 중에만 배 카메라로 고정 장애물을 돌아간다 (하나개 암초).
    """
    rope = None

    def __init__(self, world, robot, grasp, *, tow_heading=0., settings=None, hold=None,
                 watchdog_settings=None, person_camera=None, tow_avoid=None, inference_settings=None,
                 inference_clock=None):
        import mujoco

        if grasp not in world.parts or grasp.target_body_id != robot.body_id:
            raise ValueError('배 손잡이를 잡는 HumanGrasp(hold_grasp) 가 조립되어 있어야 합니다.')
        self.world, self.robot, self.grasp = world, robot, grasp
        self.settings = RescueMissionSettings(tow_distance=10., tow_speed=.7) if settings is None else settings
        self.hold = HoldSettings() if hold is None else hold
        navigation = replace(ApproachSettings(), capture_radius=.1, position_tolerance=.3, reapproach_radius=.4,
                             heading_tolerance=math.radians(15), speed_tolerance=.1, yaw_speed_tolerance=.1,
                             arrival_hold_seconds=.2)
        # 간격 = 배 손잡이 ↔ 사람 손 (HandleApproach 가 선미 기준점을 손잡이로 바꾼다)
        approach = RescueApproachSettings(staging_gap=self.hold.staging, connection_gap=self.hold.standoff,
                                          minimum_clearance=.03)
        self.person_camera = person_camera
        self.tow_avoid = tow_avoid
        source = None if person_camera is None else self._camera_hand
        self.approach = HandleApproach(world, robot, tow_heading=tow_heading, settings=approach, navigation=navigation,
                                       target_site=grasp.hand_name, victim_bodies=(config.Names.HUMAN_BODY,),
                                       target_source=source)
        self.approach.use_handle(grasp.target_site)
        self.controller = self.approach.controller
        self.human_body = world.model.body(config.Names.HUMAN_BODY).id
        # 잡기: 후진 시작부터 사람이 헤엄쳐 와 잡을 때까지 (발사는 쏘고 떨어지면 바로 잡음) → 30초.
        # 견인: 선 자세 사람은 0.43 m/s 라 구명환 견인보다 느리다 → 견인 200초·전체 400초 [시험값]
        self.watchdog = MissionWatchdog(WatchdogSettings(attach_timeout=30., tow_timeout=200., mission_timeout=400.)
                                        if watchdog_settings is None else watchdog_settings)
        self.inference = InferenceWatchdog(inference_settings, clock=inference_clock)
        self._initial = mujoco.MjData(world.model)
        mujoco.mj_copyData(self._initial, world.model, world.data)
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
        if self.tow_avoid is not None and self.controller.camera is not None:
            self.controller.camera.close()
            self.controller.camera = self.controller.memory = None
        self.stage = HoldStage.APPROACH
        self._wait_xy = None   # 잡기를 기다리며 멈출 자리 (월드 xy, 무게중심)
        self.grab_time = None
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
                     human_speed=float(np.linalg.norm(velocity[:2])), inverted=self.robot.inverted)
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
                                 FailureCode.INFERENCE_TIMEOUT):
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
        try:
            self._step_active()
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

    def _start_tow(self):
        data = self.world.data
        self.grab_time = float(data.time)
        self._human_start = data.xpos[self.human_body, :2].copy()
        self.controller.target_xy[:] = (data.xipos[self.robot.body_id, :2]
                                        + self.settings.tow_distance * self.approach.direction)
        tolerance = self.hold.tow_end_tolerance
        self.controller.settings = replace(
            self.approach.navigation, max_speed=self.settings.tow_speed, speed_gain=self.hold.tow_speed_gain,
            max_force=self.hold.tow_max_force,
            capture_radius=tolerance, position_tolerance=tolerance,
            reapproach_radius=tolerance + self.hold.tow_reapproach_margin)
        self.controller.reset()
        if self.tow_avoid is not None:
            from sim.robot.obstacle import CameraObstacleSensor, ObstacleMemory

            if self.controller.camera is None:
                self.controller.camera = CameraObstacleSensor(self.world, self.robot, self.tow_avoid)
                self.controller.memory = ObstacleMemory(self.tow_avoid.memory_seconds)
            self.controller.memory.clear()
        self._tow_recent.reset()
        self.stage = HoldStage.TOW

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
            near = (self.approach.stage == RescueStage.ALIGN_STERN
                    and self.grasp.metrics(model, data)['distance'] <= self.hold.freeze_range)
            if self.approach.stage not in (RescueStage.BACK_IN, RescueStage.READY) and not near:
                self.approach.step()   # 안에서 controller.step() → 물리 한 스텝
                return
            self.stage = HoldStage.GRAB
        if self.stage == HoldStage.GRAB:
            if self.grasp.try_grab(model, data, delivery_ready=True):
                mujoco.mj_forward(model, data)
                self._start_tow()
            else:
                # 멀면 손을 따라 자리를 다시 잡고, 가까우면 (사람이 헤엄쳐 오는 중) 그 자리에서 기다린다
                if self._wait_xy is None or self.grasp.metrics(model, data)['distance'] > self.hold.freeze_range:
                    self._wait_xy = self.approach.handle_target(self.hold.standoff)
                self.controller.target_xy[:] = self._wait_xy
                self.approach.check_clearance()
                self.controller.step()
                return
        # 견인 중엔 사람이 배를 잡고 붙어 있으므로 선체 ↔ 사람 간격 검사(approach.check_clearance)는 하지 않는다
        self.controller.step()
        state = self.readings()
        velocity, _ = body_velocity_w(model, data, self.human_body)
        self._tow_recent.add(float(data.time), (velocity[0], velocity[1], state['tension']))
        # 손으로 잡고 있어 멈춘 뒤에도 잡기 힘이 남는다 (줄처럼 느슨해지지 않음) → 힘 조건은 보지 않고,
        # 목표까지 tow_end_tolerance 안으로 끌어왔고 사람이 멈췄으면 완료 (배가 0.74 m 에서 멈춰 끝나지 않던 문제)
        settled = state['human_speed'] <= self.settings.human_speed_tolerance
        recent = self._tow_recent.mean()
        if not settled and recent is not None:
            settled = math.hypot(recent[0], recent[1]) <= self.settings.human_speed_tolerance
        near = np.linalg.norm(self.controller.target_xy - data.xipos[self.robot.body_id, :2]) <= self.hold.tow_end_tolerance + .1
        complete = (near and state['held']
                    and state['tow_progress'] >= self.settings.minimum_tow_progress and settled)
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
    handle, grasp = hold_parts(hand=hand, settings=hold)
    human, struggle = make_victim(victim, tow_heading, grasp=grasp, lay_back=False)
    world = build_world(parts=[water, robot, human, handle, grasp, struggle])
    mujoco.mj_forward(world.model, world.data)
    person_camera = None
    if camera:
        from sim.robot.person_camera import PersonCamera

        person_camera = PersonCamera(world, robot, settings=camera_settings,
                                     initial_guess=victim + np.asarray(report_offset, dtype=float))
    return HoldMission(world, robot, grasp, tow_heading=tow_heading, hold=hold,
                       settings=RescueMissionSettings(tow_distance=tow_distance, tow_speed=.7),
                       watchdog_settings=watchdog_settings, person_camera=person_camera,
                       inference_settings=inference_settings, inference_clock=inference_clock)


def apply_failure_demo(mission, kind):
    """Watchdog 중단 동작 확인용 오류 주입 (시험·시연에서만). kind: timeout·nonfinite·warning·inference."""
    import mujoco

    if kind == 'timeout':
        mission.watchdog.settings = replace(mission.watchdog.settings, approach_timeout=1.)
    elif kind == 'nonfinite':
        mission.world.data.qpos[0] = float('nan')
    elif kind == 'warning':
        mission.world.data.warning[mujoco.mjtWarning.mjWARN_BADQACC].number += 1
    elif kind == 'inference':
        # 다음 step 이 시계를 읽을 때 제한 시각이 되도록, 요청은 0초에 고정한다
        mission.request_inference(now=0.0)
        mission.inference.clock = lambda: mission.inference.settings.response_timeout
    else:
        raise ValueError('알 수 없는 실패 시연입니다.')
