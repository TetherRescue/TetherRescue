"""장애물 피하기: 배 카메라 영상 → 최근 장애물 점 기억 → 지나갈 수 있는 방향 고르기.

센서는 비전 카메라 하나다 (2026-11-27 팀 결정: 소나·열화상 안 함).
장애물은 고정된 충돌 물체(월드에 붙은 충돌 geom, 예: 하나개 암초)와 물놀이 사람(2026-12-28)이다.
익수자·다른 배는 장애물로 치지 않는다 → 익수자를 피하지 않는다. 사람은 움직이므로 PERSON_MEMORY 초만 기억한다.
화면용 지형·수면은 장애물이 아니다 (대신 뒤를 가린다).
찾는 방법은 둘이다: CameraObstacleSensor (시뮬레이터 정답 영상), obstacle_detector.YoloObstacleSensor (학습한 모델).

장애물 정보는 "월드 xy 점 목록" 한 형식으로 다룬다. 나중에 카메라나 지도에서 온 장애물도
같은 형식으로 `ObstacleMemory.add`에 넣으면 그대로 쓸 수 있다.
"""

from dataclasses import dataclass, fields
import math

import numpy as np

from sim import config


PERSON_MEMORY = 1.5   # 헤엄치는 사람을 본 자리를 기억하는 시간 [s] (길면 지나간 자리까지 막힌다)
SWIMMERS = ('hanagae_bather_', 'hanagae_route_swimmer_')   # 피할 사람 이름 앞부분


def make_sensor(world, robot, settings=None):
    """장애물 센서 하나. world.obstacle_sensor 를 넣어 두면 (run_sim --obstacle-model) 그것으로 만든다."""
    make = getattr(world, 'obstacle_sensor', None)
    return CameraObstacleSensor(world, robot, settings) if make is None else make(robot, settings)


@dataclass(frozen=True)
class AvoidSettings:
    """장애물 피하기 시험값 (2026-11-27, 하나개 암초 기준). 거리 m, 각도 rad, 시간 s."""

    # 카메라 영상 크기 [화소]. 16:9, 세로 시야각은 카메라(cam_bow) fovy → 가로 약 72°
    image_width: int = 160
    image_height: int = 90
    # 이 거리 [m] 안의 장애물만 쓴다 (실제 카메라 인식 거리 가정)
    scan_range: float = 25.0
    scan_hz: float = 10.0
    # 수면 아래 이 깊이 [m] 보다 낮은 점은 뺀다 (파도 골 정도)
    min_height_below_surface: float = 0.3
    # 센서 시야 밖으로 나간 장애물을 이 시간 동안 기억한다 (옆을 지날 때 다시 붙지 않게)
    memory_seconds: float = 8.0
    # 지나갈 길과 장애물 점 사이에 남길 옆 간격 = 배 반폭 0.6 m + 여유 1.0 m
    clearance: float = config.Hull.BEAM / 2 + 1.0
    # 좌우 90° 안에 clearance 만큼 빈 길이 없으면 이 간격으로 다시 찾는다 (clearance 이상이면 다시 찾지 않음)
    tight_clearance: float = config.Hull.BEAM / 2 + 1.0
    # 고른 방향으로 이 거리까지 비어 있어야 한다
    lookahead: float = 12.0
    heading_step: float = math.radians(5)
    # 앞이 막혀 돌아갈 때 속도: 장애물까지 거리에 비례, 최소 min_speed
    slow_gain: float = 0.25
    min_speed: float = 0.5
    # 목표 근처의 점은 무시한다 (목표가 벽 바로 앞이어도 다가갈 수 있게)
    ignore_near_goal: float = 3.0
    # 갇힘: stuck_seconds 동안 목표까지 거리가 stuck_progress 만큼도 줄지 않으면 recover_seconds 후진
    stuck_seconds: float = 8.0
    stuck_progress: float = 0.5
    recover_seconds: float = 3.0
    recover_speed: float = 0.6
    # True 면 돌아갈 때 감속하지 않고 접근 최고 속도를 유지한다 (2026-12-02 동경, 하나개 출항).
    #   선회 중에도 속력 크기를 붙잡는다. 감속하면 4 m/s 항해 중 피하는 동안 평균 0.7 m/s 로 떨어졌다.
    full_speed: bool = False

    def __post_init__(self):
        for field in fields(self):
            value = getattr(self, field.name)
            if field.name == 'full_speed':
                if not isinstance(value, bool):
                    raise ValueError("full_speed는 True/False여야 합니다.")
                continue
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{field.name}은 유한한 양수여야 합니다.")
        for name in ('image_width', 'image_height'):
            if int(getattr(self, name)) != getattr(self, name) or getattr(self, name) < 2:
                raise ValueError(f"{name}은 2 이상의 정수여야 합니다.")
        if self.heading_step >= math.pi:
            raise ValueError("heading_step < π가 필요합니다.")


class ObstacleMemory:
    """최근 장애물 점(월드 xy)을 시각과 함께 기억한다."""

    def __init__(self, seconds):
        self.seconds = float(seconds)
        self._times = np.zeros(0)
        self._points = np.zeros((0, 2))

    def add(self, now, points_xy, seconds=None):
        """seconds: 이 점들만 기억할 시간 [s] (생략하면 self.seconds)."""
        points = np.asarray(points_xy, dtype=float).reshape(-1, 2)
        self._times = np.concatenate([self._times, np.full(len(points), float(now) - (0. if seconds is None else self.seconds - seconds))])
        self._points = np.concatenate([self._points, points])
        self.forget(now)

    def forget(self, now):
        keep = self._times >= float(now) - self.seconds
        self._times, self._points = self._times[keep], self._points[keep]

    def clear(self):
        self._times, self._points = np.zeros(0), np.zeros((0, 2))

    @property
    def points(self):
        return self._points.copy()


class CameraObstacleSensor:
    """배 카메라(Names.CAMERA_BOW)로 장애물을 찾는다 (방법 A: 시뮬레이터 정답 영상).

    한 번 볼 때 영상 두 장을 그린다.
      깊이 영상      화소마다 카메라 축 방향 거리 [m]
      구분 영상      화소마다 어떤 geom 인지 (MuJoCo segmentation)
    구분 영상에서 "고정된 충돌 물체" 화소만 남기고, 깊이로 월드 좌표를 되살린 뒤
    영상 세로줄마다 가장 가까운 점 하나만 장애물 점으로 넘긴다 (세로줄 수 = 최대 점 수).

    실제 인식보다 완벽하다 (놓침·오인식·거리 오차 없음). 나중에 일반 영상 + 인식으로
    바꿀 때도 points() 가 같은 월드 xy 점 목록을 돌려주면 나머지는 그대로 쓴다.
    """

    def __init__(self, world, robot, settings=None):
        import mujoco

        self.model, self.robot = world.model, robot
        self.settings = AvoidSettings() if settings is None else settings
        s, model = self.settings, world.model
        self.camera_id = robot.camera_id
        from sim.robot.camera_render import Renderer
        self.renderer = Renderer(model, int(s.image_height), int(s.image_width))
        # 화면용(VISUAL)과 물리(PHYSICS) geom 을 모두 그린다 (하나개 암초는 PHYSICS 그룹)
        self._option = mujoco.MjvOption()
        self._option.geomgroup[:] = 0
        self._option.geomgroup[config.Groups.VISUAL] = 1
        self._option.geomgroup[config.Groups.PHYSICS] = 1
        # 장애물 = 월드에 붙은(움직이지 않는) 충돌 geom. 익수자·구명환·배는 움직이므로 제외
        static = model.body_rootid[model.geom_bodyid] == 0
        self._obstacle_geom = static & (model.geom_contype != 0)
        name = lambda kind, i: mujoco.mj_id2name(model, kind, i) or ''   # noqa: E731
        obj = mujoco.mjtObj
        self._swimmer_geom = np.array([name(obj.mjOBJ_BODY, model.geom_bodyid[i]).startswith(SWIMMERS)
                                       for i in range(model.ngeom)], bool)
        self._swimmer_skin = np.array([name(obj.mjOBJ_SKIN, i).startswith(SWIMMERS) for i in range(model.nskin)], bool)
        # 화소 → 카메라 좌표 방향 (MuJoCo 카메라: x 오른쪽, y 위, −z 앞)
        height, width = int(s.image_height), int(s.image_width)
        focal = (height / 2) / math.tan(math.radians(model.cam_fovy[self.camera_id]) / 2)
        u = (np.arange(width) + .5 - width / 2) / focal
        v = (np.arange(height) + .5 - height / 2) / focal
        self._ray_x, self._ray_y = np.meshgrid(u, -v)
        self.horizontal_fov = 2 * math.atan(width / 2 / focal)

    def use(self, settings):
        """단계가 바뀌면 (접근 ↔ 견인) 피하기 설정만 바꾼다. 영상 크기는 처음 만든 그대로다."""
        self.settings = settings

    def images(self, data):
        """(깊이 [m], 구분 영상 (H, W, 2) = geom 번호·종류) 를 그린다."""
        from sim.robot.camera_render import render_segment_depth

        self.renderer.update_scene(data, self.camera_id, self._option)
        segment, depth = render_segment_depth(self.renderer)   # 한 번 그려 둘 다 읽는다
        return depth, segment

    def points(self, data):
        """이번에 본 고정 장애물 점의 월드 xy (N, 2). 세로줄마다 가장 가까운 점 하나."""
        return self.look(data)[0][0]

    def look(self, data):
        """[(점 (N, 2), 기억할 시간 [s] 또는 None)]: 고정 장애물, 물놀이 사람."""
        import mujoco

        depth, segment = self.images(data)
        ids, kinds = segment[..., 0], segment[..., 1]
        geom = (kinds == mujoco.mjtObj.mjOBJ_GEOM) & (ids >= 0)
        rock, person = geom.copy(), geom.copy()
        rock[geom], person[geom] = self._obstacle_geom[ids[geom]], self._swimmer_geom[ids[geom]]
        skin = (kinds == mujoco.mjtObj.mjOBJ_SKIN) & (ids >= 0)
        person[skin] = self._swimmer_skin[ids[skin]]
        return [(self._nearest(data, depth, rock), None), (self._nearest(data, depth, person), PERSON_MEMORY)]

    def _nearest(self, data, depth, mask):
        s = self.settings
        mask = mask & (depth <= s.scan_range)
        if not mask.any():
            return np.zeros((0, 2))
        rotation = data.cam_xmat[self.camera_id].reshape(3, 3)
        camera = np.stack([self._ray_x * depth, self._ray_y * depth, -depth], -1)
        world = data.cam_xpos[self.camera_id] + camera @ rotation.T
        # 물속 깊이 보이는 점(파도 골 아래)은 배가 그 위로 지나가므로 뺀다
        mask &= world[..., 2] >= config.WaterParams.SURFACE_Z - s.min_height_below_surface
        horizontal = np.linalg.norm(world[..., :2] - data.cam_xpos[self.camera_id, :2], axis=-1)
        horizontal = np.where(mask, horizontal, np.inf)
        rows = np.argmin(horizontal, axis=0)
        columns = np.arange(horizontal.shape[1])
        keep = np.isfinite(horizontal[rows, columns])
        return world[rows[keep], columns[keep], :2]

    def close(self):
        self.renderer.close()


def blocked(position, heading, points, settings, reach, clearance=None):
    """position 에서 heading 방향으로 reach 까지 가는 길이 막혔으면 (True, 가장 가까운 앞 거리)."""
    if len(points) == 0:
        return False, math.inf
    relative = points - position
    unit = np.array([math.cos(heading), math.sin(heading)])
    along = relative @ unit
    lateral = np.abs(relative[:, 0] * unit[1] - relative[:, 1] * unit[0])
    hit = (along > 0) & (along < reach) & (lateral < (settings.clearance if clearance is None else clearance))
    return bool(hit.any()), float(along[hit].min()) if hit.any() else math.inf


def choose_heading(position, goal, points, settings, preferred_side=0):
    """목표 방향에 가장 가까운, 막히지 않은 방향 → (방향 rad, 앞 장애물 거리, 고른 쪽 −1/0/+1).

    preferred_side: 지난번에 돌아간 쪽. 양쪽이 똑같이 가까우면 그쪽을 골라 좌우로 오락가락하지 않는다.
    전부 막혔으면 목표 방향과 그 방향 장애물 거리를 돌려준다 (갇힘 복구가 맡는다).
    """
    position, goal = np.asarray(position, float), np.asarray(goal, float)
    offset = goal - position
    distance = float(np.linalg.norm(offset))
    goal_heading = math.atan2(offset[1], offset[0])
    points = np.asarray(points, float).reshape(-1, 2)
    if len(points):
        points = points[np.linalg.norm(points - goal, axis=1) > settings.ignore_near_goal]
    reach = min(settings.lookahead, distance)
    is_blocked, ahead = blocked(position, goal_heading, points, settings, reach)
    if not is_blocked:
        return goal_heading, math.inf, 0
    steps = int(math.pi / settings.heading_step)
    sides = (1, -1) if preferred_side >= 0 else (-1, 1)
    searches = [(settings.clearance, steps)]
    if settings.tight_clearance < settings.clearance:
        searches = [(settings.clearance, steps // 2), (settings.tight_clearance, steps)]
    for clearance, count in searches:
        for k in range(1, count + 1):
            for side in sides:
                heading = goal_heading + side * k * settings.heading_step
                side_blocked, _ = blocked(position, heading, points, settings, settings.lookahead, clearance)
                if not side_blocked:
                    return math.atan2(math.sin(heading), math.cos(heading)), ahead, side
    return goal_heading, ahead, 0
