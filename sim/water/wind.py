"""바람: 세기·방향을 정하면 물 위로 나온 몸체(배·사람·구명환)를 밀고, 화면에 깃발·바람 줄·화살표로 보여 준다.

담당: config.Owner.WIND (= 물). 2026-12-07 태수 요청으로 처음 넣음 — 값은 손 계산 [시험값].

힘: 물 위로 나온 면이 받는 공기 저항 F = ½ ρ_air Cd A |u| u, u = 바람 − 몸체 속도 (수평만).
  받는 면적 A 는 몸체 앞뒤 방향과 바람이 이루는 각으로 앞면·옆면 넓이를 섞는다.
  배는 바람 받는 면의 가운데(boat_windage_center_b)에 걸어 돌림힘(선수 돌림·기울임)이 생긴다 (2026-12-15).
  사람·구명환은 무게중심에 건다 (돌림힘 없음).
  MuJoCo 내장 바람(option.wind)은 쓰지 않는다: 내장 유체 모델은 물 저항과 겹쳐서 꺼 둔다 (config.WaterAPI.BUILTIN_FLUID_OFF).
풍랑: 바다 → 육지로 부는 바람이 파도를 키운다 (sea_hs, Wind.wave_hs). 파고만 바뀌고 파도 방향·주기는 그대로다
  (하나개 바다는 해변 반사·돌섬 그늘을 방향·주기별로 미리 계산해 두어서 실시간으로 못 바꾼다).
바람이 만드는 표면 해류와 조난자 바람 표류는 sim.water.current (2026-12-21). 해류를 켜면 사람 몸의 바람 힘은
  여기서 빼고(leeway_bodies) 해류 쪽 바람 표류 몫(CurrentParams.VICTIM_WIND_FACTOR)으로 대신한다.
아직 없는 것: 사람이 바람에 돌아가는 힘.

화면 (뷰어 user_scn 에만 — 배 카메라 영상에는 들어가지 않는다):
  배 위 깃발 : 바람 쪽으로 날리고, 약하면 처지며, 셀수록 빨리 펄럭인다.
  바람 줄    : 맵 전체 공중을 바람 속도로 흘러가는 가는 흰 줄. 셀수록 많고 길다.
  화살표     : 배 위에 바람이 불어 가는 쪽, 길이는 세기에 비례.
"""
import math

import numpy as np

from sim import config
from sim.frames import body_velocity_w, point_body_to_world

RHO_AIR = 1.225   # 공기 밀도 [kg/m³] (15 °C 해면)
SPEED_MAX = 20.0  # 슬라이더 최고 풍속 [m/s] (보퍼트 8 큰바람)
# 물 위로 나온 넓이 [m²] (앞면, 옆면)과 공기 저항 계수. 손 계산 [시험값]
#   배: U-Safe 0.96 × 0.78 × 0.255 m, 물 위 약 0.15 m + 카메라 팔·장비
#   사람: 물 위 머리·어깨 (선 자세 / 누운 자세 구분 없이 같은 값)
#   구명환: 바깥지름 0.8 m, 물 위 약 5 cm
def boat_windage_center_b():
    """배가 바람을 받는 면의 가운데 (몸체 좌표) [m]. 여기에 힘을 걸어 돌림힘이 생기게 한다 (2026-12-15).

    길이·폭 방향은 선체 상자 가운데 (원점). 옆에서 본 물 위 면이 선체 길이 전체에 걸친 직사각형이라 가운데가 원점.
      무게중심은 원점 앞 Hull.COM[0] 이라, 옆바람은 무게중심 뒤를 밀어 선수를 바람 불어 가는 쪽으로 돌린다
      (물속 옆 저항은 부력 중심에 걸린다 → 실제로 도는 방향은 두 점의 위치로 정해진다).
    높이는 설계 흘수의 물 위 부분 가운데: 수면(−H/2 + 흘수)과 갑판(+H/2)의 중간. 무게중심보다 높아 옆바람에 기운다.
    카메라 팔·장비는 넣지 않은 손 계산 [시험값].
    """
    half = config.Hull.HEIGHT / 2
    return np.array([0.0, 0.0, 0.5 * ((-half + config.Expect.DRAFT) + half)])


WINDAGE = {
    # center_b: 힘을 거는 점 (몸체 좌표). 없으면 무게중심 (사람·구명환은 아직 돌림힘 없음)
    config.Names.BOAT_BODY: dict(front=.16, side=.19, cd=1.0, center_b=boat_windage_center_b()),
    config.Names.HUMAN_BODY: dict(front=.06, side=.06, cd=1.0),
    config.Names.LIFEBUOY_BODY: dict(front=.04, side=.04, cd=1.0),
}
# 돌풍: 평균 풍속에 느린 사인 둘을 더한 흔들림 (비율). 방향도 조금 흔들린다 [rad]
GUST = .15
GUST_TURN = math.radians(6)
# 풍랑 (바람이 키운 파도). 취송거리 제한 JONSWAP Hs = 0.0016·U·√(F/g),
#   다 자란 바다 Pierson–Moskowitz Hs = 0.24·U²/g 를 넘지 않는다. U = 수면 10 m 위 평균 풍속.
#   F = 20 km 이면 5 m/s → 0.36 m, 10 m/s → 0.72 m, 20 m/s → 1.44 m.
WAVE_FETCH = 20_000.0      # 바람이 바다 위를 불어 온 거리 [m]. 두 맵 모두 서쪽 앞바다 [시험값]
WAVE_ONSHORE = 0.0         # 육지 쪽 방향 [rad]. 두 맵 모두 바다 −x, 육지 +x
WAVE_GROW_SECONDS = 20.0   # 파고가 새 값까지 63% 가는 시간 [시뮬 s]. 실제는 몇 시간이라 화면에서 보이게 줄였다
WAVE_STEP = .02            # 파고를 이 단위로만 바꾼다 [m] (바꿀 때마다 바다 진폭 캐시를 비워 느려진다)
# 바람 줄 (화면)
# 바람 줄은 맵 전체에 깔린 무늬다: 한 변 STREAK_BOX 인 칸 무늬가 월드에 고정돼 맵 전체에 반복되고, 바람 속도로 흘러간다.
#   카메라가 멀어지면 칸을 2배씩 키워(줄도 길고 높게) 보이는 화면 전체를 덮는다 (2026-12-08 "맵 전체에 불었으면").
STREAK_BOX = 64.0          # 가까이서 본 칸 한 변 [m]
STREAK_BOX_MAX = 1024.0
STREAK_VIEW = 2.5          # 칸 한 변 ≥ 카메라 거리 × 이 값
STREAK_HEIGHT = (.3, 6.0)  # 수면 위 높이 범위 [m] (가까이서 본 칸 기준)
STREAK_PER_MS = 12         # 풍속 1 m/s 마다 줄 수 (가까이서 본 칸 기준, 칸이 커지면 한 변에 비례해 늘린다)
STREAK_MAX = 900
STREAK_SECONDS = .15       # 줄 길이 = 풍속 × 이 시간 (가까이서 본 칸 기준). .25 → .15 (2026-12-24 태수: 더 가늘고 짧게)
STREAK_WIDTH = 1.0         # 줄 굵기 [화소] (2026-12-08: 2 는 너무 굵었다. 1 화소가 가장 가늘다)
# 줄 색 (2026-12-24 태수): 반투명 흰색 대신 바다색과 흰색 사이의 불투명한 옅은 색. 반투명 흰색은 1 화소여도 굵어 보였고,
#   맵 밖(하늘 배경 자리)에서는 검은 바탕에 섞인 뒤 하늘색으로 바뀌지 않아 짙은 회색 점선으로 남았다
#   (sim_gui 는 검은 화소만 하늘색으로 바꾼다). 섞는 비율은 셀수록 조금 더 밝게.
STREAK_BASE_RGB = (.06, .31, .43)   # 바다 표면 색 근처
STREAK_MIX = (.30, .55)             # (약한 바람, 센 바람) 흰색을 섞는 비율
# 깃발 (화면)
POLE_HEIGHT = 1.2          # 배 위 깃대 높이 [m]
FLAG_LENGTH = .45
FLAG_SEGMENTS = 4
FLAG_HEIGHT = .25
FLAG_FULL = 8.0            # 이 풍속 [m/s] 이상이면 깃발이 수평으로 선다


def direction_vector(angle):
    """바람이 불어 가는 방향 (월드 xy 단위 벡터). angle: 월드 x 축에서 반시계 [rad]."""
    return np.array([math.cos(angle), math.sin(angle)])


def sea_hs(speed, direction, onshore=WAVE_ONSHORE, fetch=WAVE_FETCH):
    """바람이 오래 불어 다 키운 풍랑 유의파고 [m]. speed: 평균 풍속 [m/s], direction: 불어 가는 방향 [rad].

    바다 → 육지로 불 때 다 크고, 해안을 따라 불면 절반, 육지 → 바다로 불면 0 이다 ((1 + cos) / 2).
    육지에서 바다로 부는 바람은 해변 앞 몇백 m 에서 파도를 거의 못 키운다 (불어 온 바다가 짧다).
    """
    speed = max(0.0, float(speed))
    if speed <= 0:
        return 0.0
    gravity = config.Physics.GRAVITY
    hs = min(.0016 * speed * math.sqrt(fetch / gravity), .24 * speed * speed / gravity)
    return hs * .5 * (1 + math.cos(direction - onshore))


class Wind:
    """world.parts 에 붙이는 바람 부품. build 없이 attach(world) 로 지은 세계에 붙인다 (몸체 번호만 찾음)."""

    REQUIRES = {}

    def __init__(self, speed=0.0, direction=0.0, *, gust=True, seed=0):
        """speed: 평균 풍속 [m/s]. direction: 불어 가는 방향, 월드 x 축에서 반시계 [rad]."""
        self.speed = float(speed)
        self.direction = float(direction)
        self.gust = bool(gust)
        self.bodies = {}        # 몸체 번호 → WINDAGE 값
        self.boat_id = None
        self.leeway_bodies = frozenset()   # 바람 힘을 걸지 않는 몸체 (해류 모델이 바람 표류로 미는 조난자, Current.attach)
        rng = np.random.default_rng(seed)
        # 바람 줄 처음 자리 (0~1, 상자 안 비율)와 길이 비율
        self._streaks = rng.random((STREAK_MAX, 3))
        self._streak_scale = .6 + .8 * rng.random(STREAK_MAX)
        self._phase = rng.random(2) * 2 * math.pi
        self._wave = (None, 0.0)  # 풍랑 (마지막 시뮬 시각, 유의파고 [m])
        # 바람 줄을 그리는 범위 (x0, x1, y0, y1) [월드 m]. None 이면 어디든. 맵 밖 허공의 줄은 하늘 배경 위에서 짙은 점선으로
        #   보여서 run_sim 이 맵 범위를 넣는다 (2026-12-24 태수)
        self.bounds = None

    # ── 세계에 붙이기 (World 부품 규칙: build·bind·add_forces) ─────────
    def build(self, spec):
        pass

    def bind(self, model):
        import mujoco

        self.bodies = {}
        for name, windage in WINDAGE.items():
            body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
            if body >= 0:
                self.bodies[body] = windage
        boat = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, config.Names.BOAT_BODY)
        self.boat_id = boat if boat >= 0 else None

    def attach(self, world):
        """이미 지은 세계에 붙인다. 두 번 붙이지 않는다."""
        if config.Owner.WIND != config.Owner.WATER:
            raise RuntimeError('바람 힘은 물 담당일 때만 넣는다 (config.Owner.WIND)')
        if self not in world.parts:
            self.bind(world.model)
            world.parts = (*world.parts, self)
        return self

    # ── 바람 값 ───────────────────────────────────────────
    def now(self, t):
        """지금 바람 (풍속 [m/s], 불어 가는 방향 [rad]). 돌풍이 켜져 있으면 평균 둘레로 천천히 흔들린다."""
        if not self.gust or self.speed <= 0:
            return self.speed, self.direction
        a, b = self._phase
        wobble = .6 * math.sin(2 * math.pi * t / 7.3 + a) + .4 * math.sin(2 * math.pi * t / 3.1 + b)
        turn = math.sin(2 * math.pi * t / 11.7 + b)
        return max(0.0, self.speed * (1 + GUST * wobble)), self.direction + GUST_TURN * turn

    def velocity_w(self, t):
        """지금 바람 속도 (월드 xyz) [m/s]."""
        speed, angle = self.now(t)
        return np.array([*(speed * direction_vector(angle)), 0.0])

    def wave_hs(self, t):
        """지금 풍랑 유의파고 [m] (WAVE_STEP 단위). 바람이 바뀌면 WAVE_GROW_SECONDS 에 걸쳐 커지거나 잦아든다.
        t: 시뮬 시각. 시각이 뒤로 가면 (다시 시작) 처음부터 다시 키운다."""
        t = float(t)
        last, hs = self._wave
        target = sea_hs(self.speed, self.direction)
        if last is None or t < last:
            last, hs = t, 0.0
        hs = target + (hs - target) * math.exp(-(t - last) / WAVE_GROW_SECONDS)
        if abs(hs - target) < WAVE_STEP / 2:
            hs = target
        self._wave = (t, hs)
        return round(hs / WAVE_STEP) * WAVE_STEP

    # ── 힘 ────────────────────────────────────────────────
    def force_w(self, model, data, body, windage, wind_w):
        """한 몸체가 받는 바람 힘 (월드) [N]."""
        velocity, _ = body_velocity_w(model, data, body)
        relative = wind_w[:2] - velocity[:2]
        speed = float(np.hypot(*relative))
        if speed < 1e-9:
            return np.zeros(3)
        # 몸체 앞(x 축)의 수평 방향과 상대 바람이 이루는 각으로 앞면·옆면 넓이를 섞는다
        forward = data.xmat[body].reshape(3, 3)[:2, 0]
        norm = float(np.hypot(*forward))
        along = abs(float(forward @ relative)) / (norm * speed) if norm > 1e-9 else 1.0
        area = along * windage['front'] + math.sqrt(max(0.0, 1 - along * along)) * windage['side']
        return np.array([*(.5 * RHO_AIR * windage['cd'] * area * speed * relative), 0.0])

    def add_forces(self, model, data, acc):
        if self.speed <= 0 or not self.bodies:
            return
        wind_w = self.velocity_w(float(data.time))
        for body, windage in self.bodies.items():
            if body in self.leeway_bodies:
                continue
            center_b = windage.get('center_b')
            point_w = None if center_b is None else point_body_to_world(data, body, center_b)
            acc.add(body, self.force_w(model, data, body, windage, wind_w), point_w=point_w)

    # ── 화면 ──────────────────────────────────────────────
    def label(self, t=0.0):
        """왼쪽 위 글자용."""
        if self.speed <= 0:
            return 'wind 0'
        speed, angle = self.now(t)
        return f'wind {speed:4.1f}m/s -> {math.degrees(angle) % 360:3.0f}deg'

    def draw(self, scene, model, data, center, distance=0.0):
        """깃발·화살표(배 위)와 바람 줄을 뷰어 장면에 더한다. center·distance = 카메라가 보는 점·거리 (바람 줄이
        그 둘레 화면을 덮게). 장면이 차면 남는 것은 그리지 않는다."""
        t = float(data.time)
        speed, angle = self.now(t)
        if self.boat_id is not None:
            self._draw_flag(scene, data, t, speed, angle)
        if speed > .3:
            self._draw_streaks(scene, center, t, speed, angle, distance)

    def _geom(self, scene, kind, rgba):
        import mujoco

        if scene.ngeom >= scene.maxgeom:
            return None
        geom = scene.geoms[scene.ngeom]
        mujoco.mjv_initGeom(geom, kind, np.zeros(3), np.zeros(3), np.eye(3).ravel(), np.asarray(rgba, np.float32))
        scene.ngeom += 1
        return geom

    def _connector(self, scene, kind, width, start, end, rgba):
        import mujoco

        geom = self._geom(scene, kind, rgba)
        if geom is not None:
            mujoco.mjv_connector(geom, kind, width, np.asarray(start, float), np.asarray(end, float))

    def _panel(self, scene, start, end, rgba, half_height=FLAG_HEIGHT / 2, thickness=.004):
        """깃발 한 조각: start→end 위쪽 모서리에 매달린 얇은 판 (높이 FLAG_HEIGHT)."""
        import mujoco

        along = end - start
        length = float(np.linalg.norm(along))
        if length < 1e-9:
            return
        x = along / length
        z = np.array([0., 0., 1.]) - x[2] * x
        z /= max(float(np.linalg.norm(z)), 1e-9)
        y = np.cross(z, x)
        geom = self._geom(scene, mujoco.mjtGeom.mjGEOM_BOX, rgba)
        if geom is None:
            return
        geom.size[:] = (length / 2, thickness, half_height)
        geom.pos[:] = (start + end) / 2 - half_height * z
        geom.mat[:] = np.column_stack([x, y, z])

    def _draw_flag(self, scene, data, t, speed, angle):
        import mujoco

        base = np.array(data.xpos[self.boat_id], dtype=float)
        top = base + np.array([0., 0., POLE_HEIGHT])
        self._connector(scene, mujoco.mjtGeom.mjGEOM_CAPSULE, .012, base, top, (.85, .85, .85, 1.))
        # 처짐: 바람 0 이면 깃대를 따라 아래로, FLAG_FULL 이상이면 수평. 펄럭임은 셀수록 빠르고 끝으로 갈수록 크다
        lift = min(speed / FLAG_FULL, 1.0)
        downwind = direction_vector(angle)
        side = np.array([-downwind[1], downwind[0]])
        flap = 2 * math.pi * (1.5 + .5 * speed)
        point = top.copy()
        for i in range(FLAG_SEGMENTS):
            k = (i + 1) / FLAG_SEGMENTS
            droop = (1 - lift) * (math.pi / 2 - .15) + .1 * (1 - k)
            wave = (.05 + .15 * lift) * k * math.sin(flap * t - 2.5 * k)
            step = FLAG_LENGTH / FLAG_SEGMENTS
            direction = math.cos(droop) * (downwind * math.cos(wave) + side * math.sin(wave))
            nxt = point + step * np.array([*direction, -math.sin(droop)])
            self._panel(scene, point, nxt, (.95, .35, .1, 1.))
            point = nxt
        if speed > .3:
            # 바람 화살표: 깃대 꼭대기 위에서 불어 가는 쪽으로, 길이 = 0.1 m × 풍속
            start = top + np.array([0., 0., .35])
            end = start + np.array([*(min(.1 * speed, 2.) * downwind), 0.])
            self._connector(scene, mujoco.mjtGeom.mjGEOM_ARROW, .025, start, end, (.3, .75, 1., .9))

    @staticmethod
    def streak_box(distance):
        """카메라 거리에 맞는 칸 한 변 [m] (2배씩만 바뀌어 줌할 때 무늬가 자꾸 바뀌지 않게)."""
        box = STREAK_BOX
        while box < STREAK_VIEW * distance and box < STREAK_BOX_MAX:
            box *= 2
        return box

    def streak_segments(self, center, t, speed, angle, distance=0.0):
        """바람 줄 (시작, 끝) 목록 [월드]. 월드에 고정된 칸 무늬가 바람 속도로 흘러가고, center 둘레 한 칸만 그린다."""
        box = self.streak_box(distance)
        grow = box / STREAK_BOX
        count = min(STREAK_MAX, int(STREAK_PER_MS * speed * grow))
        if count <= 0:
            return []
        downwind = direction_vector(angle)
        travel = speed * t * downwind
        low, high = STREAK_HEIGHT[0], STREAK_HEIGHT[1] * math.sqrt(grow)
        length = speed * STREAK_SECONDS * math.sqrt(grow)
        out = []
        for (fx, fy, fz), scale in zip(self._streaks[:count], self._streak_scale[:count]):
            # 월드 자리 = 무늬 자리 + 흘러간 거리를 center 에서 반 칸 안으로 접는다 (카메라를 옮겨도 줄은 제자리)
            x = (fx * box + travel[0] - center[0] + box / 2) % box - box / 2 + center[0]
            y = (fy * box + travel[1] - center[1] + box / 2) % box - box / 2 + center[1]
            z = config.WaterParams.SURFACE_Z + low + fz * (high - low)
            if self.bounds is not None and not (self.bounds[0] <= x <= self.bounds[1]
                                                and self.bounds[2] <= y <= self.bounds[3]):
                continue
            tail = np.array([*(-length * scale * downwind), 0.0])
            start = np.array([x, y, z])
            out.append((start + tail, start))
        return out

    def _draw_streaks(self, scene, center, t, speed, angle, distance):
        import mujoco

        mix = min(STREAK_MIX[0] + (STREAK_MIX[1] - STREAK_MIX[0]) * speed / SPEED_MAX, STREAK_MIX[1])
        rgba = (*(b + (1. - b) * mix for b in STREAK_BASE_RGB), 1.)
        for start, end in self.streak_segments(center, t, speed, angle, distance):
            if scene.ngeom >= scene.maxgeom:
                return
            self._connector(scene, mujoco.mjtGeom.mjGEOM_LINE, STREAK_WIDTH, start, end, rgba)
