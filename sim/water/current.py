"""해류: 기본 해류 + 바람이 만든 흐름. 물 저항(water.py)과 조난자 제자리 유지(struggle.py)가 이 값을 쓴다.

담당: config.Owner.CURRENT (= 물). 2026-12-21 태수. 설정값은 config.CurrentParams.

모델: 전 영역에 같은 2D 속도 (CFD·전향력·대륙 영향 계산 없음). 월드 ENU (x 동, y 북) [m/s], 바람은 불어 가는 방향
  (sim.water.wind 와 같은 기준이라 변환 없음).
  해류 = base + wind_current
  base         : 바람과 무관한 기본 해류. 시나리오마다 방향·세기 (results_dashboard.RunSpec.current·current_dir).
  wind_current : 바람이 만든 흐름. 목표 = 바람 × WIND_FACTOR 를 불어 가는 방향 오른쪽(시계 방향)으로 WIND_TURN_DEG 돌린 것.
                 매 스텝 w += (목표 − w) · dt / τ. 처음 값 = 목표 → 바람이 일정하면 늘 목표와 같다.
                 바람은 돌풍이 섞인 지금 값(Wind.velocity_w)을 쓴다. τ(1시간)가 길어 돌풍은 거의 걸러진다.

물체에 적용
  배(로봇): 동역학 방식만 쓴다. 물 저항을 (배 속도 − 해류)로 계산한다 (Water.add_forces → water_drag 의 flow_w).
    추진이 없으면 저항이 배를 해류 속도로 끌고 간다. 배 속도에 해류를 직접 더하는 방식은 쓰지 않는다 (두 번 들어가지 않게).
  조난자: 물 저항을 (사람 속도 − (해류 + 바람 × VICTIM_WIND_FACTOR))로 계산 → 떠 있으면 그 속도로 흘러간다.
    사람 몸의 바람 힘(wind.WINDAGE)은 끈다 (Wind.leeway_bodies): 바람에 직접 밀리는 몫은 VICTIM_WIND_FACTOR 하나로만.
    발버둥의 제자리 유지(Struggle.drift)는 기준점이 같은 속도로 흘러간다 (선헤엄은 물에 대해 버티지, 땅에 대해 버티지 못함).
  파도: 떠 있는 몸은 물 저항이 파도 물 입자 속도(WAVE_ORBITAL_FLOW)를 몸이 있는 자리에서 쓰기 때문에 이미 파도 진행
    방향으로 밀려간다 (스토크스 표류가 저절로 생김). 그래서 물 속도에는 파도 표류를 더하지 않는다 (더하면 두 번).
    발버둥의 제자리 기준점만 파도 표류(water.stokes_drift)로도 흘러가게 한다 (CurrentParams.WAVE_DRIFT, 2026-12-24):
    안 그러면 제자리 유지 힘이 파도에 밀리는 것까지 붙잡아 익수자가 파도에도 안 밀렸다.
  맵 설정 창 바람 슬라이더를 바꾸면 restart_wind() 로 바람이 만든 흐름을 새 바람의 목표값에서 다시 시작한다
    (슬라이더 = 그 바람에서 새로 시작. τ 로 따라가면 1시간이 걸려 몇 분짜리 시뮬에서 해류가 거의 안 생긴다).

화면 (뷰어 user_scn 에만, 2026-12-24 태수): draw() 가 물 표면 바로 위에 해류 방향으로 흘러가는 하늘색 화살표를 깔고
  (눈에 보이게 실제보다 빠르게 움직인다: FLOW_PLAY), 익수자 위에 떠내려가는 방향·세기 화살표를 그린다. run_sim._draw_wind 가 부른다.
조회는 get_current(position, t) 하나로만 한다. 지금은 위치와 무관한 값이고, 위치별 해류로 바꿀 때 이 함수만 고친다.
기본으로 켜져 있고, 바람을 붙이는 곳(run_sim 맵 설정 창, results_dashboard 시나리오)에서 같이 붙는다.
꺼져 있으면(CurrentParams.ENABLED = False, 예전 결과 비교용) attach 가 아무것도 연결하지 않는다 → 물·바람·발버둥이 예전 그대로.
"""
import math

import numpy as np

from sim import config
from sim.water.water import Water, stokes_drift
from sim.water.wind import Wind

# 화면: 물 위를 흘러가는 해류 화살표 (어디서 어디로 흐르는지). 멀리서 보면 간격·크기·움직임을 같이 키워 화면에서 비슷하게 보인다
FLOW_BOX = 48.0            # 가까이서 본 칸 한 변 [m]. 카메라가 멀어지면 2배씩 키운다
FLOW_BOX_MAX = 1024.0
FLOW_VIEW = 2.5            # 칸 한 변 ≥ 카메라 거리 × 이 값
FLOW_ROWS = 14             # 칸 한 변의 화살표 수 (전체 = 제곱)
FLOW_LENGTH = .055         # 해류 FLOW_SPEED_REF 일 때 화살표 길이 = 칸 한 변 × 이 값
FLOW_SPEED_REF = .2        # [m/s]. 길이는 속도의 제곱근에 비례 (느려도 보이게), FLOW_SCALE 범위 안
FLOW_SCALE = (.6, 1.6)
FLOW_WIDTH = .025          # 화살표 굵기 = 길이 × 이 값
FLOW_PLAY = 6.0            # 화살표가 움직이는 빠르기 = 실제 해류 × 이 값 × (칸 / FLOW_BOX). 실제 0.2 m/s 는 눈에 안 보인다.
                           #   화면만 빠르다. 배·익수자는 실제 해류 속도로 밀린다
FLOW_LIFT = .05            # 수면 위 높이 [m] (물에 묻히지 않게)
FLOW_RGBA = (.35, .9, 1., 1.)
FLOW_SHOW = .01            # 이보다 느린 해류는 그리지 않는다 [m/s]
COMPASS = ('E', 'NE', 'N', 'NW', 'W', 'SW', 'S', 'SE')
# 화면: 익수자 떠내려가는 화살표 (해류 + 바람 표류 + 파도 표류)
DRIFT_ARROW_PER_MS = 12.0  # 화살표 길이 [m] = 속도 [m/s] × 이 값 (0.3 m/s → 3.6 m)
DRIFT_ARROW_MAX = 8.0
DRIFT_ARROW_HEIGHT = .35   # 수면 위 높이 [m] (머리 높이. 더 높으면 HELP! 글자에 가린다)
DRIFT_ARROW_WIDTH = .09
DRIFT_ARROW_RGBA = (1., .75, .1, .95)   # 해류 화살표와 헷갈리지 않게 노란색


def base_vector(speed, direction):
    """기본 해류 (월드 x, y) [m/s]. speed: 세기 [m/s], direction: 흘러가는 방향, 월드 x 축에서 반시계 [rad]."""
    return np.array([speed * math.cos(direction), speed * math.sin(direction)])


def rotate_clockwise(vector_xy, angle):
    """xy 벡터를 위에서 볼 때 시계 방향으로 angle [rad] 돌린다 (진행 방향 기준 오른쪽)."""
    c, s = math.cos(angle), math.sin(angle)
    x, y = float(vector_xy[0]), float(vector_xy[1])
    return np.array([c * x + s * y, -s * x + c * y])


def wind_current_target(wind_xy, factor=None, turn_deg=None):
    """바람이 오래 불었을 때 만드는 흐름 (월드 x, y) [m/s] = 바람 × factor 를 시계 방향으로 turn_deg 돌린 것."""
    params = config.CurrentParams
    factor = params.WIND_FACTOR if factor is None else factor
    turn_deg = params.WIND_TURN_DEG if turn_deg is None else turn_deg
    return rotate_clockwise(factor * np.asarray(wind_xy, dtype=float)[:2], math.radians(turn_deg))


class Current:
    """world.parts 에 붙이는 해류 부품. build 없이 attach(world) 로 지은 세계에 붙인다 (Wind 와 같은 방식).

    힘은 직접 걸지 않는다. Water 가 저항을 계산할 때 이 값을 물 속도로 쓴다.
    바람은 wind 로 주거나, 주지 않으면 세계에 붙은 Wind 를 찾아 쓴다 (나중에 붙은 바람도 찾는다). 바람이 없으면 0.
    """

    REQUIRES = {}

    def __init__(self, base_w=None, *, wind=None, enabled=None, wind_factor=None, turn_deg=None, tau=None,
                 victim_wind_factor=None, wave_drift=None):
        """base_w: 기본 해류 (월드 x, y) [m/s]. None 이면 CurrentParams.BASE_W. 나머지 None 은 CurrentParams 값."""
        params = config.CurrentParams
        self.enabled = params.ENABLED if enabled is None else bool(enabled)
        base = np.asarray(params.BASE_W if base_w is None else base_w, dtype=float)
        if base.shape != (2,) or not np.isfinite(base).all():
            raise ValueError('기본 해류는 유한한 (x, y) 두 값이어야 합니다 [m/s].')
        if float(np.hypot(*base)) > params.BASE_SPEED_MAX + 1e-9:
            raise ValueError(f'기본 해류 세기는 0~{params.BASE_SPEED_MAX:g} m/s 입니다 (지금 {np.hypot(*base):.3g}).')
        self.base_w = base
        self.wind_factor = float(params.WIND_FACTOR if wind_factor is None else wind_factor)
        self.turn_deg = float(params.WIND_TURN_DEG if turn_deg is None else turn_deg)
        self.tau = float(params.WIND_TAU if tau is None else tau)
        self.victim_wind_factor = float(params.VICTIM_WIND_FACTOR if victim_wind_factor is None else victim_wind_factor)
        self.wave_drift = bool(params.WAVE_DRIFT if wave_drift is None else wave_drift)
        self.water = None                 # 파도 스토크스 표류를 계산할 물 (attach 가 찾는다)
        self.bounds = None                # 해류 화살표를 그리는 바다 범위 (x0, x1, y0, y1). None 이면 어디든 (run_sim 이 넣는다)
        if not (math.isfinite(self.tau) and self.tau > 0):
            raise ValueError('WIND_TAU 는 양수여야 합니다 [s].')
        self.wind = wind
        self.wind_current = np.zeros(2)   # 바람이 만든 흐름 (월드 x, y) [m/s]
        self._time = None                 # wind_current 를 마지막으로 갱신한 시뮬 시각
        self._world = None
        self.leeway_bodies = frozenset()  # 물 속도에 바람 표류 몫을 더하는 몸체 번호 (조난자)

    # ── 세계에 붙이기 (World 부품 규칙: build·bind·add_forces) ─────────
    def build(self, spec):
        pass

    def bind(self, model):
        import mujoco

        human = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, config.Names.HUMAN_BODY)
        self.leeway_bodies = frozenset({human}) if human >= 0 else frozenset()

    def attach(self, world):
        """이미 지은 세계에 붙인다. 꺼져 있으면 아무것도 하지 않는다 (예전 결과 그대로). 두 번 붙이지 않는다.

        연결: Water.current = self (저항의 물 속도), Struggle.drift = victim_drift_w (제자리 기준점이 흘러감),
        Wind.leeway_bodies = 조난자 (사람 몸 바람 힘을 끄고 VICTIM_WIND_FACTOR 몫으로 대신).
        """
        if not self.enabled or self in world.parts:
            return self
        if config.Owner.CURRENT != config.Owner.WATER:
            raise RuntimeError('해류는 물 담당일 때만 넣는다 (config.Owner.CURRENT)')
        timestep = float(world.model.opt.timestep)
        if self.tau < config.CurrentParams.TAU_MIN_STEPS * timestep:
            raise ValueError(f'WIND_TAU={self.tau:g} s 가 timestep {timestep:g} s 에 비해 너무 짧습니다 '
                             f'(≥ {config.CurrentParams.TAU_MIN_STEPS} 배).')
        from sim.world.struggle import Struggle   # 조립 연결이라 여기서만 (world.py _connect_surface 와 같은 방식)

        self.bind(world.model)
        self._world = world
        for part in world.parts:
            if isinstance(part, Water):
                part.current = self
                self.water = part if self.water is None else self.water
            elif isinstance(part, Struggle):
                part.drift = self.victim_drift_w
        self._link_wind()
        world.parts = (*world.parts, self)
        return self

    def _link_wind(self):
        """쓸 바람을 정하고, 그 바람이 조난자 몸은 밀지 않게 한다. 바람이 없으면 None."""
        if self.wind is None and self._world is not None:
            self.wind = next((part for part in self._world.parts if isinstance(part, Wind)), None)
        if self.wind is not None and self._world is not None:
            self.wind.leeway_bodies = self.leeway_bodies
        return self.wind

    def add_forces(self, model, data, acc):
        """힘은 없다. 물이 이번 스텝에 묻지 않았어도 바람이 만든 흐름을 시간에 맞춰 갱신해 둔다."""
        if self.enabled:
            self._advance(float(data.time))

    # ── 해류 값 ───────────────────────────────────────────
    def wind_xy(self, t):
        """지금 바람 속도 (월드 x, y) [m/s]. 바람이 없으면 0."""
        wind = self.wind if self.wind is not None else self._link_wind()
        if wind is None:
            return np.zeros(2)
        return np.asarray(wind.velocity_w(t), dtype=float)[:2]

    def restart_wind(self):
        """바람이 만든 흐름을 다음 조회 때 지금 바람의 목표값에서 다시 시작한다 (맵 설정 창에서 바람을 바꿀 때)."""
        self._time = None

    def target(self, t):
        """바람이 만든 흐름의 지금 목표값 (월드 x, y) [m/s]."""
        return wind_current_target(self.wind_xy(t), self.wind_factor, self.turn_deg)

    def _advance(self, t):
        """wind_current 를 시각 t 까지 갱신한다: w += (목표 − w) · dt / τ. 같은 시각에 여러 번 불러도 한 번만.
        처음이거나 시각이 뒤로 가면 (다시 시작) 목표값에서 새로 시작한다. dt ≥ τ 인 큰 건너뛰기는 목표값까지만 간다."""
        if self._time is None or t < self._time:
            self.wind_current = self.target(t)
            self._time = t
            return
        dt = t - self._time
        if dt > 0:
            self.wind_current = self.wind_current + (self.target(t) - self.wind_current) * min(dt / self.tau, 1.0)
            self._time = t

    def get_current(self, position, t):
        """position (월드 [m]), 시각 t [s] 의 해류 (월드 xyz, z = 0) [m/s]. 해류는 이 함수로만 조회한다.

        지금은 전 영역 같은 값이라 position 을 쓰지 않는다 (위치별 해류로 바꿀 자리).
        꺼져 있으면 예전 상수 WaterParams.WATER_VELOCITY_W.
        """
        if not self.enabled:
            return np.asarray(config.WaterParams.WATER_VELOCITY_W, dtype=float).copy()
        self._advance(float(t))
        return np.array([*(self.base_w + self.wind_current), 0.0])

    def leeway_w(self, t):
        """조난자가 바람에 직접 밀리는 몫 (월드 xyz) [m/s] = 바람 × VICTIM_WIND_FACTOR."""
        return np.array([*(self.victim_wind_factor * self.wind_xy(t)), 0.0])

    def wave_drift_w(self, position, t):
        """파도에 밀려가는 몫 (스토크스 표류, 월드 xyz) [m/s]. 꺼져 있거나 물·위치가 없으면 0."""
        if not (self.enabled and self.wave_drift) or self.water is None or position is None or not self.water.waves:
            return np.zeros(3)
        x, y, z = (float(v) for v in np.asarray(position, dtype=float)[:3])
        return np.array([*np.asarray(stokes_drift(x, y, z, t, self.water.waves), dtype=float).reshape(2), 0.0])

    def victim_flow_w(self, position, t):
        """조난자 물 저항에 쓰는 물 속도 (월드 xyz) [m/s] = 해류 + 바람 × VICTIM_WIND_FACTOR."""
        return self.get_current(position, t) + self.leeway_w(t)

    def victim_drift_w(self, position, t):
        """조난자가 떠 있으면 흘러가는 평균 속도 (월드 xyz) [m/s] = 해류 + 바람 × VICTIM_WIND_FACTOR + 파도 표류.
        발버둥 제자리 기준점이 이 속도로 흘러간다 (Struggle.drift)."""
        return self.victim_flow_w(position, t) + self.wave_drift_w(position, t)

    def flow_w(self, body_id, position, t):
        """Water 저항에 쓰는 물 속도 (월드 xyz) [m/s] = 해류. 조난자는 바람 표류 몫까지.
        파도 물 입자 속도는 Water 가 더한다 (그것으로 파도 표류도 저절로 생겨 여기서는 더하지 않는다)."""
        if body_id in self.leeway_bodies:
            return self.victim_flow_w(position, t)
        return self.get_current(position, t)

    # ── 화면 ──────────────────────────────────────────────
    def label(self, t):
        """상태 글자: 지금 해류의 세기와 흘러가는 방향 (+x 동, +y 북)."""
        flow = self.get_current((0., 0., 0.), t)[:2]
        speed = float(np.hypot(*flow))
        if speed < FLOW_SHOW:
            return 'current 0 m/s'
        return f"current {speed:.2f} m/s to {COMPASS[round(math.atan2(flow[1], flow[0]) / (math.pi / 4)) % 8]}"

    def flow_arrows(self, center, t, distance=0.0):
        """해류 화살표 (꼬리, 머리) 목록 [월드]. 월드에 고정된 칸 무늬가 해류 방향으로 흘러가고, center 둘레 한 칸만 그린다."""
        flow = self.get_current(center, t)[:2]
        speed = float(np.hypot(*flow))
        if not self.enabled or speed < FLOW_SHOW:
            return []
        box = FLOW_BOX
        while box < FLOW_VIEW * distance and box < FLOW_BOX_MAX:
            box *= 2
        if not hasattr(self, '_flow_pattern'):   # 고르게 깔되 줄 맞춘 티가 안 나게 조금씩 흩는다 (0~1)
            row, column = np.divmod(np.arange(FLOW_ROWS ** 2), FLOW_ROWS)
            jitter = np.random.default_rng(7).random((FLOW_ROWS ** 2, 2)) * .6
            self._flow_pattern = (np.column_stack([column, row]) + jitter) / FLOW_ROWS
        travel = flow * t * FLOW_PLAY * box / FLOW_BOX
        middle = np.asarray(center, dtype=float)[:2]
        heads = (self._flow_pattern * box + travel - middle + box / 2) % box - box / 2 + middle
        length = FLOW_LENGTH * box * float(np.clip(math.sqrt(speed / FLOW_SPEED_REF), *FLOW_SCALE))
        tails = heads - length * flow / speed
        if self.bounds is not None:
            x0, x1, y0, y1 = self.bounds
            low, high = np.minimum(heads, tails), np.maximum(heads, tails)
            inside = (low >= (x0, y0)).all(axis=1) & (high <= (x1, y1)).all(axis=1)
            heads, tails = heads[inside], tails[inside]
        lift = FLOW_LIFT + FLOW_WIDTH * length
        return [(np.array([*tail, self._surface(*tail, t) + lift]), np.array([*head, self._surface(*head, t) + lift]))
                for tail, head in zip(tails, heads)]

    def _surface(self, x, y, t):
        if self.water is not None and self.water.waves:
            return float(self.water.wave_height(x, y, t))
        return config.WaterParams.SURFACE_Z

    def draw(self, scene, model, data, center, distance=0.0):
        """해류 화살표와 익수자 떠내려가는 화살표를 뷰어 장면에 더한다. center·distance = 카메라가 보는 점·거리.
        장면이 차면 남는 것은 그리지 않는다."""
        import mujoco

        if not self.enabled:
            return
        t = float(data.time)
        for start, end in self.flow_arrows(np.asarray(center, dtype=float), t, distance):
            width = FLOW_WIDTH * float(np.linalg.norm(end - start))
            if not self._connector(scene, mujoco.mjtGeom.mjGEOM_ARROW, width, start, end, FLOW_RGBA):
                return
        for body in self.leeway_bodies:
            position = np.array(data.xipos[body], dtype=float)
            drift = self.victim_drift_w(position, t)[:2]
            speed = float(np.hypot(*drift))
            if speed < FLOW_SHOW:
                continue
            start = np.array([position[0], position[1], config.WaterParams.SURFACE_Z + DRIFT_ARROW_HEIGHT])
            end = start + np.array([*(min(DRIFT_ARROW_PER_MS * speed, DRIFT_ARROW_MAX) * drift / speed), 0.])
            self._connector(scene, mujoco.mjtGeom.mjGEOM_ARROW, DRIFT_ARROW_WIDTH, start, end, DRIFT_ARROW_RGBA)

    @staticmethod
    def _connector(scene, kind, width, start, end, rgba):
        """장면에 선·화살표 하나를 더한다. 장면이 차 있으면 False."""
        import mujoco

        if scene.ngeom >= scene.maxgeom:
            return False
        geom = scene.geoms[scene.ngeom]
        mujoco.mjv_initGeom(geom, kind, np.zeros(3), np.zeros(3), np.eye(3).ravel(), np.asarray(rgba, np.float32))
        mujoco.mjv_connector(geom, kind, width, np.asarray(start, float), np.asarray(end, float))
        scene.ngeom += 1
        return True
