"""사람(다가갈 기준 site)에게 접근해 선미를 정렬하는 제어. 잡기 구조(hold_mission)가 손잡이 기준으로 쓴다."""

from dataclasses import dataclass, replace
from enum import Enum
import math

import numpy as np

from sim import config
from sim.robot.phase_manager import PhaseManager, ApproachSettings


class ClearanceError(RuntimeError):
    """선체와 사람이 너무 가까워짐. 미션이 잡아서 물러났다 다시 접근할 수 있다 (hold_mission)."""


class RescueStage(str, Enum):
    TRANSIT = 'TRANSIT'
    ALIGN_STERN = 'ALIGN_STERN'
    BACK_IN = 'BACK_IN'
    READY = 'READY'


@dataclass(frozen=True)
class RescueApproachSettings:
    # 모두 시연용 가정값. route_radius는 선체가 방향을 바꿀 공간을 포함한다.
    route_radius: float = 4.5
    staging_gap: float = 3.0
    # 줄 묶는 점 ↔ 구명환 연결점 거리. A형(2026-11-19)은 묶는 점이 홈 앞끝이라 다리가 그 뒤로 0.9 m 더 나옴
    #   → 다리 끝에서 0.7 m (직육면체 때 선미에서 0.7 m 와 같은 여유) = 0.7 + 0.9. 로프 REST_LENGTH 2.0 보다 짧아 느슨
    connection_gap: float = 1.6
    waypoint_tolerance: float = .5
    # 바깥 경로(TRANSIT) 중간 경유점에서는 멈추지 않고 이 속도 [m/s] 로 지나간다. 마지막 경유점·대기 위치는
    # 기존 정밀 정지(navigation)를 그대로 쓴다. 이유 (2026-11-19 측정): 경유점마다 감속해 접근 평균 0.24~0.34 m/s.
    # [실험값 — 11/23 회의에서 확정]
    transit_speed: float = 4.5   # A형 최고 속도 약 4.9 m/s (추진기 100 N, 2026-11-19 측정)
    transit_gain: float = 2.0    # 경유점까지 거리 × 이 값 = 원하는 속도 (멈추지 않게 크게)
    # 사람 근처(route_radius + near_margin 안)에서는 near_speed 로 줄인다. 밖에서는 경계까지 거리에 비례해 감속.
    # 이유 (2026-11-19): 3 m/s 로 곧장 들어오다 첫 경유점에서 다 못 꺾고 사람 쪽으로 파고들어 간격 0.25 m.
    near_speed: float = 1.2
    near_margin: float = 2.0
    docking_speed: float = .3  # 마지막 후진 속도 .2 → .3 (2026-11-17)
    gap_tolerance: float = .15
    relative_speed_tolerance: float = .06
    ready_hold_seconds: float = 1.0
    minimum_clearance: float = .1

    def __post_init__(self):
        for value in vars(self).values():
            if not math.isfinite(value) or value <= 0:
                raise ValueError('구조 접근 설정은 유한한 양수여야 합니다.')
        if self.connection_gap <= self.gap_tolerance or self.staging_gap <= self.connection_gap:
            raise ValueError('연결 간격·허용 오차·대기 간격을 확인하세요.')


class RescueApproach:
    """바깥 경로 → 선미 정렬 → 저속 후진 → 연결 대기. 로프는 연결하지 않는다.

    목표 위치는 현재 기준 site(사람 손)를 따라 갱신한다. 목표 방향은 지정한 견인 방향이다.
    고정된 사람이 아닌 강체 부유 시험이며 전역 장애물 회피 계획기는 아니다.
    """

    def __init__(self, world, robot, *, tow_heading=0., settings=None, navigation=None,
                 target_site=None, victim_bodies=None, target_source=None):
        """target_site: 다가갈 기준 site 이름 (예: 사람 손 잡기 점). 2026-12-07 튜브 정리로 구명환 기본값은 뺐다.
        target_source: 다가갈 기준 위치를 돌려주는 함수 () → 월드 xy. 주면 site 대신 이 값을 쓴다
        (카메라로 찾은 사람 손, person_camera.py). site 는 간격 검사·기록(readings)에만 쓴다.
        victim_bodies: 선체와의 간격을 검사할 body 이름들 (기본 = 사람·target_site 가 붙은 몸체).
        """
        import mujoco

        if not target_site:
            raise ValueError('다가갈 기준 site(target_site) 이름이 필요합니다.')
        if robot not in world.parts or robot.body_id is None:
            raise ValueError('world에 조립·bind된 로봇이 필요합니다.')
        self.world, self.robot = world, robot
        self.target_source = target_source
        self.settings = RescueApproachSettings() if settings is None else settings
        if not math.isfinite(tow_heading):
            raise ValueError('견인 방향은 유한한 각도여야 합니다.')
        self.target_heading = math.atan2(math.sin(tow_heading), math.cos(tow_heading))
        try:
            self.target_site = world.model.site(target_site).id
            self.stern_site = world.model.site(config.Names.TOW_POINT_SITE).id
            if victim_bodies is None:
                victim_bodies = (config.Names.HUMAN_BODY, int(world.model.site_bodyid[self.target_site]))
            victim_ids = {name if isinstance(name, int) else world.model.body(name).id for name in victim_bodies}
        except KeyError as error:
            raise ValueError('다가갈 기준 site·선미 연결점이 먼저 조립되어야 합니다.') from error
        if world.model.site_bodyid[self.stern_site] != robot.body_id:
            raise ValueError('선미 연결점은 로봇에 속해야 합니다.')
        self.navigation = ApproachSettings() if navigation is None else navigation
        self.direction = np.array([math.cos(self.target_heading), math.sin(self.target_heading)])
        # 선미 연결점 위치는 무게중심 기준 (PhaseManager 가 무게중심을 목표에 맞추므로)
        self._stern_b = world.model.site_pos[self.stern_site] - world.model.body_ipos[robot.body_id]
        # A형은 줄 묶는 점이 홈 앞끝(원점보다 앞, x +0.15)이라 "x < 0" 대신 "선체 앞끝보다 뒤" 만 확인한다
        if world.model.site_pos[self.stern_site][0] >= config.Hull.LENGTH / 2:
            raise ValueError('선미 연결점은 선체 앞끝보다 뒤에 있어야 합니다.')
        self._staging_distance = self.settings.staging_gap - self._stern_b[0]
        if self.settings.route_radius < self._staging_distance:
            raise ValueError('바깥 경로 반지름은 대기 위치 거리 이상이어야 합니다.')
        mujoco.mj_forward(world.model, world.data)
        self._plan_route()
        self.controller = PhaseManager(world, robot, self._route_target(),
                                       target_heading=self.target_heading, settings=self.navigation)
        self.stage = RescueStage.TRANSIT
        self._ready_since = None
        self.victim_geoms = tuple(i for i in range(world.model.ngeom)
                                  if world.model.geom_bodyid[i] in victim_ids)
        self._clearance = self.clearance()
        self.minimum_observed_clearance = self._clearance
        self._next_clearance_time = float(world.data.time)
        self._last_time = float(world.data.time)

    def reset(self):
        """월드가 출발 배치로 리셋된 뒤 경로·대기 판정을 초기화한다."""
        import mujoco

        mujoco.mj_forward(self.world.model, self.world.data)
        self._plan_route()
        self.stage = RescueStage.TRANSIT
        self._ready_since = None
        self.controller.settings = self.navigation
        self.controller.target_xy[:] = self._route_target()
        self.controller.reset()
        self._clearance = self.clearance()
        self.minimum_observed_clearance = self._clearance
        self._next_clearance_time = float(self.world.data.time)
        self._last_time = float(self.world.data.time)

    def clearance(self):
        """현재 배 충돌 형상과 사람 사이 최소 표면 간격. 파생 위치 갱신 후 호출한다."""
        import mujoco

        return min(mujoco.mj_geomDistance(self.world.model, self.world.data, boat, geom, 10., None)
                   for boat in self.robot.collision_geom_ids for geom in self.victim_geoms)

    def check_clearance(self, minimum=None):
        """현재 파생 위치에서 간격을 제어 주기로 검사한다. 견인 단계에서도 재사용한다.
        minimum: 이번 검사 하한 [m] (생략하면 settings.minimum_clearance). 잡기 대기처럼 사람이 일부러 선체로
        다가오는 동안 더 낮게 준다 (hold_mission)."""
        world = self.world
        if world.data.time + 1e-12 >= self._next_clearance_time:
            self._clearance = self.clearance()
            self.minimum_observed_clearance = min(self.minimum_observed_clearance, self._clearance)
            self._next_clearance_time = float(world.data.time) + self.controller.control_period
            if self._clearance < (self.settings.minimum_clearance if minimum is None else minimum):
                self.robot.set_command(0, 0)
                raise ClearanceError('선체와 사람의 간격이 너무 작아 접근 시험을 중단했습니다.')

    def _plan_route(self):
        offset = self.world.data.xipos[self.robot.body_id, :2] - self.target_point()
        radius = float(np.linalg.norm(offset))
        if radius < self.settings.route_radius:
            raise ValueError('이 시험은 배를 기준 site에서 route_radius 이상 떨어뜨려 시작해야 합니다.')
        start_angle = math.atan2(offset[1], offset[0])
        turn = math.atan2(math.sin(self.target_heading - start_angle),
                          math.cos(self.target_heading - start_angle))
        count = max(1, math.ceil(abs(turn) / math.radians(30)))
        self._angles = list(np.linspace(start_angle, start_angle + turn, count + 1))
        self._route_index = 0

    def target_point(self):
        """다가갈 기준 위치 (월드 xy). target_source 가 있으면 그 값 (카메라 추정), 없으면 site 정답."""
        if self.target_source is not None:
            return np.asarray(self.target_source(), dtype=float)[:2]
        return self.world.data.site_xpos[self.target_site, :2]

    @property
    def arrived(self):
        return self.stage == RescueStage.READY

    @property
    def target_xy(self):
        return self.controller.target_xy

    def _body_target(self, gap):
        # yaw만의 초기 추정 대신 현재 roll/pitch도 반영해 실제 선미 site를 목표에 맞춘다.
        rotation = self.world.data.xmat[self.robot.body_id].reshape(3, 3)
        # 목표 yaw와 현재 yaw의 차이만 회전한다. 수면 위 선체의 작은 기울기는 유지한다.
        current_yaw = math.atan2(rotation[1, 0], rotation[0, 0])
        angle = self.target_heading - current_yaw
        yaw_rotation = np.array([[math.cos(angle), -math.sin(angle)],
                                 [math.sin(angle), math.cos(angle)]])
        stern_offset = yaw_rotation @ (rotation @ self._stern_b)[:2]
        return self.target_point() + gap * self.direction - stern_offset

    def _passed_waypoint(self):
        """중간 경유점을 사람 둘레 각도로 이미 지났는지. 마지막 경유점은 정확히 가야 하므로 False.

        빠르게 달리면 회전 반경(속도 ÷ 최대 회전 속도)이 waypoint_tolerance 보다 커서 경유점 주위를 맴돈다
        (2026-11-19, 1.5 m/s 에서 확인). 각도로 지났으면 다음 경유점으로 넘긴다.
        """
        if self._route_index + 1 >= len(self._angles):
            return False
        offset = self.world.data.xipos[self.robot.body_id, :2] - self.target_point()
        # 아직 멀리서 들어오는 중이면 각도가 같아도 지난 게 아니다 (출발점이 첫 경유점과 같은 방향일 때
        # 출발하자마자 지났다고 판정해, 먼 거리를 정밀 정지 속도로 달렸음 — 2026-11-19 확인)
        if np.linalg.norm(offset) > self.settings.route_radius + 1.0:
            return False
        angle = math.atan2(offset[1], offset[0])
        waypoint = self._angles[self._route_index]
        turn = self._angles[-1] - self._angles[0]
        ahead = math.atan2(math.sin(angle - waypoint), math.cos(angle - waypoint))
        return ahead * math.copysign(1., turn) >= 0

    def _set_transit_speed(self):
        """중간 경유점은 빠르게 지나가고, 마지막 경유점부터는 정밀 정지 설정으로 감속한다."""
        if self.stage != RescueStage.TRANSIT:
            return
        last = self._route_index + 1 >= len(self._angles)
        if last:
            self.controller.settings = self.navigation
            return
        # 사람에게서 멀면 빠르게, 가까워지면 near_speed 로 (경계까지 거리 × transit_gain 만큼 여유)
        data = self.world.data
        radius = float(np.linalg.norm(data.xipos[self.robot.body_id, :2] - self.target_point()))
        outside = radius - (self.settings.route_radius + self.settings.near_margin)
        speed = min(self.settings.transit_speed,
                    self.settings.near_speed + self.settings.transit_gain * max(0., outside))
        # 추진기 전진 한계(2대 합)까지 쓰고 속도 이득을 키운다. 정밀 정지 설정(60 N, 60 N/(m/s))으로는 최고 약 2.2 m/s
        self.controller.settings = replace(
            self.navigation, max_speed=speed, distance_gain=self.settings.transit_gain,
            max_force=max(self.navigation.max_force, 2 * config.Thruster.MAX_FORWARD),
            speed_gain=max(self.navigation.speed_gain, 300.))

    def _route_target(self):
        angle = self._angles[self._route_index]
        return (self.target_point()
                + self.settings.route_radius * np.array([math.cos(angle), math.sin(angle)]))

    def readings(self):
        import mujoco

        state = self.controller.readings()
        data, model = self.world.data, self.world.model
        start, end = data.site_xpos[self.stern_site], data.site_xpos[self.target_site]
        velocities = []
        for site in (self.stern_site, self.target_site):
            velocity = np.zeros(6)
            mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_SITE, site, velocity, 0)
            velocities.append(velocity[3:])
        state.update(phase=self.stage.value, endpoint_gap=float(np.linalg.norm(start - end)),
                     relative_speed=float(np.linalg.norm(velocities[0] - velocities[1])),
                     clearance=self._clearance)
        return state

    def step(self):
        import mujoco

        world = self.world
        mujoco.mj_forward(world.model, world.data)
        if world.data.time < self._last_time - 1e-12:
            self.reset()
        self.check_clearance()
        # 이 제어기는 물리 상태를 리셋하거나 사람 위치를 직접 바꾸지 않는다.
        if self.stage == RescueStage.TRANSIT:
            self._set_transit_speed()
            self.controller.target_xy[:] = self._route_target()
            near = np.linalg.norm(self.controller.target_xy - world.data.xipos[self.robot.body_id, :2]) < self.settings.waypoint_tolerance
            if near or self._passed_waypoint():
                if self._route_index + 1 < len(self._angles):
                    self._route_index += 1
                else:
                    self.stage = RescueStage.ALIGN_STERN
                    self.controller.settings = self.navigation
                self._set_transit_speed()
                self.controller.reset(keep_memory=self.stage == RescueStage.TRANSIT)
        if self.stage == RescueStage.ALIGN_STERN:
            self.controller.target_xy[:] = self._body_target(self.settings.staging_gap)
            if self.controller.arrived:
                self.stage = RescueStage.BACK_IN
                self.controller.settings = replace(self.navigation, max_speed=self.settings.docking_speed)
                self.controller.reset()
        if self.stage in (RescueStage.BACK_IN, RescueStage.READY):
            self.controller.target_xy[:] = self._body_target(self.settings.connection_gap)
        self.controller.step()
        if self.stage in (RescueStage.BACK_IN, RescueStage.READY):
            state = self.readings()
            ready = (self.controller.arrived
                     and abs(state['endpoint_gap'] - self.settings.connection_gap) <= self.settings.gap_tolerance
                     and state['relative_speed'] <= self.settings.relative_speed_tolerance)
            if ready:
                if self._ready_since is None:
                    self._ready_since = float(world.data.time)
                if world.data.time - self._ready_since >= self.settings.ready_hold_seconds:
                    self.stage = RescueStage.READY
            else:
                self._ready_since = None
                self.stage = RescueStage.BACK_IN
        self._last_time = float(world.data.time)
