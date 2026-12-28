"""목표 위치·방향으로 접근해 정지하는 첫 단계 제어.

구조 대상 접근·로프 연결·견인 단계는 아직 포함하지 않는다.
"""

from collections import deque
from dataclasses import dataclass, fields
from enum import Enum
import math

import numpy as np

from sim import config


class Phase(str, Enum):
    APPROACH = "APPROACH"
    SETTLE = "SETTLE"
    ARRIVED = "ARRIVED"


@dataclass(frozen=True)
class ApproachSettings:
    """잔잔한 물의 현재 선체에 맞춘 시험용 제어값. 거리 m, 속도 m/s, 각도 rad."""

    max_speed: float = 1.0  # 2026-11-17 접근 속도 조정: .5 → 1.0
    distance_gain: float = .4  # 가까워질 때 감속 기울기: .18 → .4 (2 m 앞에서 0.8 m/s)
    speed_gain: float = 60.0  # N / (m/s)
    position_gain: float = 30.0  # 정지 유지 N/m
    heading_gain: float = 1.4  # 목표 yaw 속도 / 방향 오차
    yaw_speed_gain: float = 12.0  # N·m / (rad/s)
    max_yaw_speed: float = 1.5  # .8 → 1.5 (2026-11-19 A형, 실험값 — 11/23 회의에서 확정)
    max_force: float = 60.0
    max_brake_force: float = 30.0
    # 추진기 한계 ≈ 73 N·m (A형 lever 1.05 m × (100 + 40) N / 2). 직육면체 때 12.6 이라 10 이었음.
    # 10 → 25 (2026-11-19, 실험값 — 11/23 회의에서 확정): 선미 정렬 회전이 빨라짐
    max_yaw_torque: float = 25.0
    capture_radius: float = .05
    position_tolerance: float = .20
    reapproach_radius: float = .21
    speed_tolerance: float = .05
    heading_tolerance: float = math.radians(8)
    yaw_speed_tolerance: float = .03
    arrival_hold_seconds: float = 1.0
    # 파도 속 도착 판정 (2026-11-30 동경): 순간 속도가 아니라 최근 이 시간 [s] 의 평균으로도 판정한다.
    #   파도에 흔들리는 배는 제자리에서도 순간 속도가 허용값을 오가서, 도착했는데도 판정을 못 내렸다.
    #   기본 파도의 가장 긴 주기(파장 8 m) 약 2.3 초, WAVES_THREE(12 m) 약 2.8 초보다 길게. [제안 / 시험값]
    average_seconds: float = 3.0
    # 목표가 선수에서 이 각보다 뒤에 있으면 후진, 이 각 안으로 들어오면 전진 복귀
    reverse_enter_angle: float = math.radians(120)
    reverse_exit_angle: float = math.radians(60)
    # 접근(APPROACH) 중 고정 장애물 피하기 (sim/robot/obstacle.py). 기본은 꺼짐 → 기존 시나리오는 그대로.
    # 하나개 출항처럼 길에 암초가 있는 맵에서 켠다 (2026-11-27)
    avoid_obstacles: bool = False
    # 먼 길(항해·견인)에서는 후진하지 않는다: 목표가 turn_in_place_angle 보다 뒤에 있으면 앞뒤 속도를 0 으로 붙잡고
    #   제자리에서 돈 다음 전진한다. 파도에 배가 돌아가도 후진으로 가지 않게 (2026-12-10 동경 측정, 잔잔한 물 40 m:
    #   목표가 135~179° 뒤일 때 후진 24~25 s, 제자리 회전 16~17 s, 전진하며 크게 돌기 17~19 s·길 30~40 % 더 김).
    #   False(기본)면 예전처럼 reverse_enter_angle 밖에서 후진한다 (잡기 직전 선미를 대는 정밀 접근).
    turn_in_place: bool = False
    # 90°: 암초를 돌아가는 방향(45~60°)에서도 멈춰 돌면, 사람을 끌며 파도 1.5 m 속에서는 돌지 못하고 밀려
    #   암초 앞에서 견인 시간 초과 (2026-12-10). 100° 에서는 제자리 회전과 크게 돌기가 같았다
    turn_in_place_angle: float = math.radians(90)
    # 바람·물살처럼 계속 미는 힘 보정 (속도 오차 적분). 비례 제어만으로는 미는 힘 F 를 이기려면 속도 오차가
    #   F / speed_gain 만큼 남는다: 20 m/s 바람(약 45 N), 정밀 접근(이득 60)이면 0.75 m/s 밀려 사람과 부딪혔다
    #   (2026-12-10 동경 측정, 하나개 바다 쪽 바람). 남은 오차를 disturbance_seconds 에 걸쳐 힘으로 쌓는다 [시험값]
    disturbance_seconds: float = 4.0
    disturbance_max: float = 100.0   # 보정 힘 상한 [N] (추진기 둘 156 N)

    def __post_init__(self):
        for field in fields(self):
            value = getattr(self, field.name)
            if field.name in ('avoid_obstacles', 'turn_in_place'):
                if not isinstance(value, bool):
                    raise ValueError(f"{field.name}는 True/False여야 합니다.")
                continue
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{field.name}은 유한한 양수여야 합니다.")
        if not self.capture_radius <= self.position_tolerance < self.reapproach_radius:
            raise ValueError("capture_radius <= position_tolerance < reapproach_radius가 필요합니다.")
        if self.heading_tolerance >= math.pi:
            raise ValueError("방향 허용 오차는 pi보다 작아야 합니다.")
        if not self.reverse_exit_angle < self.reverse_enter_angle < math.pi:
            raise ValueError("reverse_exit_angle < reverse_enter_angle < pi가 필요합니다.")


# 갇힘 판정 기간 동안 평균 이 속도 [m/s] 넘게 움직였으면 갇힌 게 아니라 파도·바람에 밀리는 중이다 [시험값]
STUCK_MOVING_SPEED = 0.5


def _angle(value):
    return math.atan2(math.sin(value), math.cos(value))


class WindowMean:
    """최근 seconds 초 동안 넣은 값(숫자 또는 배열)의 평균.

    파도에 흔들리는 순간값(속도·장력 등) 대신 판정에 쓴다. 파도 한 주기보다 길게 평균하면
    왔다 갔다 하는 흔들림은 지워지고, 실제로 떠밀려 가는 몫만 남는다.
    시간이 seconds 만큼 쌓이기 전(full=False)에는 mean() 이 None 이다.
    시간이 되돌아가면(월드 리셋) 처음부터 다시 쌓는다.
    """

    def __init__(self, seconds):
        if not math.isfinite(seconds) or seconds <= 0:
            raise ValueError("평균 시간은 유한한 양수여야 합니다.")
        self.seconds = float(seconds)
        self.reset()

    def reset(self):
        self._samples = deque()
        self._sum = None

    def add(self, time, value):
        value = np.array(value, dtype=float)
        if self._samples and time < self._samples[-1][0]:
            self.reset()
        self._samples.append((float(time), value))
        self._sum = value.copy() if self._sum is None else self._sum + value
        while time - self._samples[0][0] > self.seconds + 1e-9:
            _, old = self._samples.popleft()
            self._sum -= old

    @property
    def full(self):
        # 샘플 간격만큼은 모자랄 수 있어 95% 를 넘으면 찼다고 본다
        return len(self._samples) > 1 and self._samples[-1][0] - self._samples[0][0] >= .95 * self.seconds

    def mean(self):
        return self._sum / len(self._samples) if self.full else None


class PhaseManager:
    """50Hz 명령 갱신과 물리 스텝을 관리한다. 목표는 선체 원점의 월드 xy와 yaw.

    ARRIVED도 저속 제동·위치 유지를 계속한다. 허용 범위를 벗어나면 재접근한다.
    """

    def __init__(self, world, robot, target_xy, *, target_heading=0.0, settings=None, avoid=None):
        if robot not in world.parts or robot.body_id is None:
            raise ValueError("world에 조립·bind된 로봇을 전달하세요.")
        target = np.asarray(target_xy, dtype=float)
        if target.shape != (2,) or not np.isfinite(target).all() or not math.isfinite(target_heading):
            raise ValueError("목표는 유한한 xy 좌표 2개와 방향이어야 합니다.")
        if config.Sim.CONTROL_HZ is None or not math.isfinite(config.Sim.CONTROL_HZ) or config.Sim.CONTROL_HZ <= 0:
            raise ValueError("Sim.CONTROL_HZ에 유한한 양수를 지정하세요.")
        self.world, self.robot = world, robot
        self.target_xy = target.copy()
        self.target_heading = _angle(target_heading)
        self.settings = ApproachSettings() if settings is None else settings
        self.control_period = 1 / config.Sim.CONTROL_HZ
        # 장애물 피하기: settings.avoid_obstacles 가 켜져 있거나 avoid(AvoidSettings)를 주면 쓴다
        self.camera = self.memory = None
        if self.settings.avoid_obstacles or avoid is not None:
            from sim.robot.obstacle import ObstacleMemory, make_sensor
            self.camera = make_sensor(world, robot, avoid)
            self.memory = ObstacleMemory(self.camera.settings.memory_seconds)
        left, right = robot.site_ids
        self._lever = world.model.site_pos[left, 1] - world.model.site_pos[right, 1]
        if self._lever <= 0 or not np.isfinite(self._lever):
            raise ValueError("왼쪽 추진기 y가 오른쪽보다 커야 합니다.")
        for maximum in (config.Thruster.MAX_FORWARD, config.Thruster.MAX_REVERSE):
            if not math.isfinite(maximum) or maximum <= 0:
                raise ValueError("추진기 최대 추력은 유한한 양수여야 합니다.")
        self.reset()

    def reset(self, keep_memory=False):
        """월드 리셋 또는 새 접근 시험 시작 후 호출한다. 물리 상태는 바꾸지 않는다.
        keep_memory: 이어지는 경유점으로 넘어갈 때 True (본 장애물을 잊지 않는다)."""
        self.phase = Phase.APPROACH
        self.arrival_seconds = 0.0
        self._recent = WindowMean(self.settings.average_seconds)   # (거리, vx, vy, 방향 오차, 회전 속도)
        self.reversing = False
        self.disturbance = np.zeros(2)   # 추정한 바깥 힘 (월드 xy) [N]
        self._last_control_time = None
        self._next_control_time = float(self.world.data.time)
        self.forward = self.steering = 0.0
        self.avoid_side = 0              # 지난번에 돌아간 쪽 (+1 왼쪽, −1 오른쪽, 0 직진)
        self.avoiding = False
        self.obstacle_ahead = math.inf
        self.stuck_count = 0
        self._next_scan_time = float(self.world.data.time)
        self._progress = None            # (시각, 그때 목표까지 거리) — 갇힘 판정용
        self._recover_until = None
        self._last_position = None       # 갇힘 판정: 진척 없는 동안 실제로 움직인 거리 [m]
        self._moved = 0.0
        if self.memory is not None and not keep_memory:
            self.memory.clear()
        self.robot.set_command(0, 0)

    @property
    def arrived(self):
        return self.phase == Phase.ARRIVED

    def readings(self):
        """현재 파생 위치·속도에서 표시용 상태를 읽는다. 호출 전 mj_forward가 필요하다."""
        from sim.frames import body_velocity_w

        data, model = self.world.data, self.world.model
        rotation = data.xmat[self.robot.body_id].reshape(3, 3)
        yaw = math.atan2(rotation[1, 0], rotation[0, 0])
        velocity, omega = body_velocity_w(model, data, self.robot.body_id)
        # 목표에 맞추는 점 = 무게중심(xipos). 차동 추력으로 제자리에서 돌면 배는 무게중심 둘레로 돈다.
        # 원점(상자 중심)으로 맞추면 A형(무게중심이 원점 앞 0.19 m)은 돌 때마다 원점이 0.38 m 원을 그려
        # 정착 → 재접근을 끝없이 반복한다 (2026-11-19 측정).
        error = self.target_xy - data.xipos[self.robot.body_id, :2]
        return dict(distance=float(np.linalg.norm(error)), speed=float(np.linalg.norm(velocity[:2])),
                    heading_error=_angle(self.target_heading - yaw), yaw_speed=float(omega[2]),
                    yaw=yaw, error=error, velocity=velocity[:2], phase=self.phase.value,
                    forward=self.forward, steering=self.steering,
                    avoiding=self.avoiding, obstacle_ahead=self.obstacle_ahead,
                    recovering=self._recover_until is not None, stuck_count=self.stuck_count)

    def _set_force(self, force, torque):
        # 정·역추력 최대값이 달라 명령 ±같은 값은 순수 회전이 아니다.
        # 먼저 좌우 힘[N]으로 분배한 뒤 각 추진기의 정규화 명령으로 역변환한다.
        # 요 토크를 먼저 가능한 범위로 제한하고, 두 노즐 한계 안에서 합력을 배분한다.
        # 좌우를 각각 잘라 버리면 원하는 순수 회전이 전진 운동으로 바뀐다.
        maximum, minimum = config.Thruster.MAX_FORWARD, -config.Thruster.MAX_REVERSE
        torque = float(np.clip(torque, -.5 * self._lever * (maximum - minimum),
                               .5 * self._lever * (maximum - minimum)))
        difference = 2 * torque / self._lever
        force = float(np.clip(force, 2 * minimum + abs(difference), 2 * maximum - abs(difference)))
        forces = np.array([(force - difference) / 2, (force + difference) / 2])
        commands = forces / np.where(forces >= 0, config.Thruster.MAX_FORWARD,
                                      config.Thruster.MAX_REVERSE)
        self.forward = float((commands[0] + commands[1]) / 2)
        self.steering = float((commands[1] - commands[0]) / 2)
        self.robot.set_command(self.forward, self.steering)

    def _update_control(self, elapsed):
        state, settings = self.readings(), self.settings
        if not np.isfinite(self.world.data.qpos).all() or not np.isfinite(self.world.data.qvel).all():
            self.robot.set_command(0, 0)
            raise RuntimeError("비정상 물리 상태로 접근 제어를 중단했습니다.")
        if self.phase != Phase.APPROACH and state['distance'] > settings.reapproach_radius:
            self.phase = Phase.APPROACH
        if self.phase == Phase.APPROACH and state['distance'] <= settings.capture_radius:
            self.phase = Phase.SETTLE
        direction = np.array([math.cos(state['yaw']), math.sin(state['yaw'])])
        surge_speed = float(state['velocity'] @ direction)
        if self.phase == Phase.APPROACH:
            desired_speed = min(settings.max_speed, settings.distance_gain * state['distance'])
            desired_velocity = desired_speed * state['error'] / state['distance']
            if self.camera is not None:
                desired_velocity = self._avoid(state, desired_velocity, direction)
            force_w = settings.speed_gain * (desired_velocity - state['velocity'])
            # 뱃머리는 목표 방향을 본다. 보정 힘(force_w)은 작을 때 방향이 크게 흔들려
            # 그쪽을 보면 좌우 회전이 계속 뒤바뀐다 (2026-11-17 측정: 접근 중 32~50회).
            # 제동·가속은 아래 force(보정 힘의 선수 방향 성분)가 맡는다.
            heading_error = _angle(math.atan2(desired_velocity[1], desired_velocity[0]) - state['yaw'])
            # 목표가 뒤쪽이면 선미로 간다. 경계(90°)에서 오가지 않게 전환 각에 여유를 둔다.
            if settings.turn_in_place:
                self.reversing = False
            elif not self.reversing and abs(heading_error) > settings.reverse_enter_angle:
                self.reversing = True
            elif self.reversing and abs(heading_error) < settings.reverse_exit_angle:
                self.reversing = False
            if self.reversing:
                heading_error = _angle(heading_error + math.pi)
            force = float(force_w @ direction)
            if (self.avoiding and self.camera.settings.full_speed and self._recover_until is None
                    and not self.reversing):
                # 돌아가는 중: 원하는 속도 벡터가 진행 방향과 어긋나 위 식은 제동이 된다 → 속력 크기만 붙잡고 방향은 회전이 맡는다
                force = settings.speed_gain * (float(np.linalg.norm(desired_velocity)) - surge_speed)
            if settings.turn_in_place and abs(heading_error) > settings.turn_in_place_angle:
                force = -settings.speed_gain * surge_speed   # 목표가 뒤쪽: 제자리에서 돌기만 (앞뒤 속도 0)
        else:
            heading_error = state['heading_error']
            force = settings.position_gain * float(state['error'] @ direction) - settings.speed_gain * surge_speed
            desired_velocity = settings.position_gain / settings.speed_gain * state['error']
        force = float(np.clip(force, -settings.max_brake_force, settings.max_force))
        force = self._compensate(force, desired_velocity - state['velocity'], direction, heading_error, elapsed)
        yaw_speed = float(np.clip(settings.heading_gain * heading_error,
                                  -settings.max_yaw_speed, settings.max_yaw_speed))
        torque = settings.yaw_speed_gain * (yaw_speed - state['yaw_speed'])
        self._set_force(force, float(np.clip(torque, -settings.max_yaw_torque, settings.max_yaw_torque)))
        stable = self.phase != Phase.APPROACH and self._within(
            state['distance'], state['speed'], state['heading_error'], state['yaw_speed'])
        # 파도 속: 순간값이 허용값을 오가도 최근 average_seconds 평균이 허용 안이면 멈춘 것으로 본다
        self._recent.add(float(self.world.data.time), (state['distance'], *state['velocity'],
                                                        state['heading_error'], state['yaw_speed']))
        recent = self._recent.mean()
        if not stable and recent is not None and self.phase != Phase.APPROACH:
            distance, vx, vy, heading_error, yaw_speed = recent
            stable = self._within(distance, math.hypot(vx, vy), heading_error, yaw_speed)
        self.arrival_seconds = self.arrival_seconds + elapsed if stable else 0.0
        if self.arrival_seconds + 1e-12 >= settings.arrival_hold_seconds:
            self.phase = Phase.ARRIVED
        elif self.phase == Phase.ARRIVED:
            self.phase = Phase.SETTLE

    def _compensate(self, force, velocity_error, direction, heading_error, elapsed):
        """바깥 힘 추정(disturbance)을 속도 오차로 쌓고, 선수 방향 성분을 force 에 더한다.

        쌓지 않는 때 (적분 폭주 막기): 선수가 목표에서 45° 넘게 돌아 있을 때 (그 방향으로 밀 수 없음),
        추진기가 이미 한계인데 더 밀라고 할 때."""
        settings = self.settings
        along = float(self.disturbance @ direction)
        total = force + along
        limit = 2 * config.Thruster.MAX_FORWARD
        push = float(velocity_error @ direction)
        saturated = (total >= limit and push > 0) or (total <= -2 * config.Thruster.MAX_REVERSE and push < 0)
        if elapsed > 0 and abs(heading_error) < math.radians(45) and not saturated:
            # 선수 방향 성분만 쌓는다: 배는 옆으로 밀 수 없어서, 옆 오차까지 쌓으면 쓰지도 못하는 힘이 상한까지 찬다
            #   (2026-12-10: 물러나기 중 옆 성분 97 N)
            self.disturbance = self.disturbance + settings.speed_gain * push * direction * elapsed / settings.disturbance_seconds
            norm = float(np.linalg.norm(self.disturbance))
            if norm > settings.disturbance_max:
                self.disturbance *= settings.disturbance_max / norm
            along = float(self.disturbance @ direction)
        return force + along

    def _avoid(self, state, desired_velocity, direction):
        """장애물이 목표 방향을 막으면 지나갈 수 있는 방향으로 바꾼 원하는 속도를 돌려준다.

        갇힘(오래 진척 없음)이면 잠깐 뒤로 뺀다. 장애물 점은 기억에 남아 있으므로
        물러난 뒤에는 다시 옆으로 돌아간다.
        """
        from sim.robot.obstacle import choose_heading

        data, avoid = self.world.data, self.camera.settings
        now = float(data.time)
        position = data.xipos[self.robot.body_id, :2].copy()
        if now + 1e-12 >= self._next_scan_time:
            for points, seconds in self.camera.look(data):
                self.memory.add(now, points, seconds)
            self._next_scan_time = now + 1 / avoid.scan_hz
        self.memory.forget(now)
        if self._recover_until is not None:
            if now < self._recover_until:
                self.avoiding = True
                return -avoid.recover_speed * direction
            self._recover_until = None
            self._progress = (now, state['distance'])
            self._moved = 0.0
        if self._last_position is not None:
            self._moved += float(np.linalg.norm(position - self._last_position))
        self._last_position = position
        if self._progress is None or state['distance'] < self._progress[1] - avoid.stuck_progress:
            self._progress = (now, state['distance'])
            self._moved = 0.0
        elif now - self._progress[0] > avoid.stuck_seconds and self._moved > STUCK_MOVING_SPEED * avoid.stuck_seconds:
            # 많이 움직였는데 진척이 없음 = 파도·바람에 밀리는 중이지 막힌 게 아니다 → 뒤로 빼지 않고 계속 민다.
            #   하나개 쇄파대에서 맞바람·Hs 1.5 m: 후진 탈출이 150 초 동안 6 번 돌아 해안 쪽으로 더 밀렸다 (2026-12-10).
            #   바위에 닿아 막히면 거의 안 움직인다 (그때 카메라는 바위가 너무 가까워 못 봐서 장애물 기억으로는 못 가름)
            self._progress = (now, state['distance'])
            self._moved = 0.0
        elif now - self._progress[0] > avoid.stuck_seconds:
            self.stuck_count += 1
            self._recover_until = now + avoid.recover_seconds
            self.avoiding = True
            return -avoid.recover_speed * direction
        heading, ahead, side = choose_heading(position, self.target_xy, self.memory.points, avoid, self.avoid_side)
        self.obstacle_ahead = ahead
        self.avoiding = side != 0
        if side:
            self.avoid_side = side
        if not self.avoiding:
            return desired_velocity
        speed = float(np.linalg.norm(desired_velocity))
        if not avoid.full_speed:
            speed = min(speed, max(avoid.min_speed, avoid.slow_gain * (ahead - avoid.clearance)))
        return speed * np.array([math.cos(heading), math.sin(heading)])
    def _within(self, distance, speed, heading_error, yaw_speed):
        """위치·속도·방향·회전 속도가 모두 도착 허용 범위 안인지."""
        settings = self.settings
        return (distance <= settings.position_tolerance and speed <= settings.speed_tolerance
                and abs(heading_error) <= settings.heading_tolerance
                and abs(yaw_speed) <= settings.yaw_speed_tolerance)

    def step(self):
        """위치 갱신 → 주기적 명령 → reset/add/apply → mj_step. 월드를 리셋하지 않는다."""
        import mujoco

        world = self.world
        mujoco.mj_forward(world.model, world.data)
        now = float(world.data.time)
        if self._last_control_time is not None and now < self._last_control_time - 1e-12:
            self.reset()
        if now + 1e-12 >= self._next_control_time:
            elapsed = 0.0 if self._last_control_time is None else now - self._last_control_time
            self._update_control(elapsed)
            self._last_control_time = now
            self._next_control_time = now + self.control_period
        world.acc.reset()
        for part in world.parts:
            part.add_forces(world.model, world.data, world.acc)
        world.acc.apply(world.model, world.data)
        mujoco.mj_step(world.model, world.data)
        mujoco.mj_forward(world.model, world.data)
