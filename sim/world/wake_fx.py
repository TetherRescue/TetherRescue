"""배 항적 (화면 전용, 힘에는 영향 없음).

배가 물 위를 지나가면 EMIT_DIST 마다 "부스러기"(지나간 자리·방향·속도·시각)를 남긴다. 부스러기마다
  · 가운데 흰 거품   : 추진기가 뒤집은 물. 넓어지며 FOAM_LIFE 안에 사라진다.
  · V자 팔           : 깊은 물 켈빈 항적. 반각은 배 속도와 상관없이 asin(1/3) ≈ 19.47°
                       → a 초 지난 부스러기의 팔은 길에서 반폭 + U·a·tan(19.47°) 옆. 비스듬한 짧은 물결 줄로 그린다.
  · 가로 물결        : V 안쪽, 배 뒤 nλ 거리 (λ = 2πU²/g) 에 옅은 줄.
  · 뱃머리 물보라    : 배 앞 양옆, 빠를수록 진하게.
를 viewer.user_scn 에 장식(decor)으로 덧그린다. 수면 높이는 water.wave_height 로 맞춘다.

방향은 선체 앞이 아니라 실제로 움직이는 방향 → 후진해도 지나간 쪽에 항적이 남는다.
배가 물에 잠겨 있지 않으면 (모래 위, 들려 있음) 부스러기를 남기지 않는다.

물리 항적(수면을 실제로 솟게 해 부력에 넣기)은 시험 결과 사람 몸 변화 2 cm 이하, 계산은 1.3배 느려져 넣지 않았다
(2026-12-08 채연, scratch/wake_physics_check.py · wake_speed_check.py).
"""

import math

import mujoco
import numpy as np

from sim import config

G = 9.81
KELVIN = math.asin(1 / 3)          # V자 반각 19.47°
CREST_TILT = math.radians(54.7)    # V자 팔 물결 줄이 진행선과 이루는 각
EMIT_DIST = 0.25                   # 부스러기 간격 [m]
MIN_SPEED = 0.3                    # 이보다 느리면 항적 없음 [m/s]
MIN_SUBMERGED = 1e-4               # 배 잠긴 부피가 이보다 작으면 물 밖으로 본다 [m³]
ARM_LIFE = 14.0                    # 부스러기 수명 [s]
ARM_TAU = 4.0                      # 팔이 옅어지는 시간 [s]
FOAM_LIFE = 5.0                    # 가운데 거품 수명 [s]
FOAM_TAU = 1.6
TRANSVERSE_N = 5                   # 가로 물결 줄 수
LIFT = 0.07                        # 수면 위로 띄움 [m]. 0.5 m 수면 메시가 파도 골에서 위로 지나가 가리지 않게
                                   #   (splash_fx.FOAM_LIFT 와 같은 값)
MAX_CRUMBS = 600                   # 부스러기 최대 수 (빠르게 오래 달려도 그릴 양이 한정되게)
WHITE = np.array([0.93, 0.97, 1.0], dtype=np.float32)
CREST = np.array([0.78, 0.90, 0.97], dtype=np.float32)

# 부스러기 열: x, y, 방향 x, 방향 y, 속도, 생긴 시각, 번호, 흔들림 x, 흔들림 y
_X, _Y, _HX, _HY, _U, _T0, _ID, _JX, _JY = range(9)


class WakeFX:
    """update() 는 화면 프레임마다 (시뮬 시각 기준), draw() 는 그 다음. 같은 scene 에 이어 그린다."""

    def __init__(self, water, robot, seed=0):
        self.water, self.robot = water, robot
        self.crumbs = np.zeros((0, 9))
        self.last_xy = None
        self.prev = None                    # (시각, 배 중심 xy) — 속도 계산용
        self.speed = 0.0
        self.heading = np.array([1.0, 0.0])
        self.count = 0
        self.rng = np.random.default_rng(seed)

    def reset(self):
        self.crumbs = np.zeros((0, 9))
        self.last_xy = None
        self.prev = None
        self.speed = 0.0

    def _in_water(self):
        return float(getattr(self.water, 'submerged_volume', 0.0)) > MIN_SUBMERGED

    def update(self, data):
        t = float(data.time)
        center = np.array(data.xpos[self.robot.body_id][:2], dtype=float)
        if self.prev is not None and t < self.prev[0]:
            self.reset()                    # 시뮬을 처음부터 다시 시작했다
        if self.prev is not None and t > self.prev[0]:
            move = center - self.prev[1]
            dist = float(np.linalg.norm(move))
            self.speed = 0.8 * self.speed + 0.2 * dist / (t - self.prev[0])   # 살짝 부드럽게
            if dist > 1e-6:
                self.heading = move / dist  # 실제로 움직이는 방향 (후진이면 선미 쪽)
        self.prev = (t, center)
        tail = center - self.heading * config.Hull.LENGTH / 2
        if self.last_xy is None or self.speed <= MIN_SPEED or not self._in_water():
            self.last_xy = tail
        else:
            gap = float(np.linalg.norm(tail - self.last_xy))
            if gap >= EMIT_DIST:
                n = int(gap // EMIT_DIST)   # 한 프레임에 여러 칸 지나갔으면 사이를 채운다
                rows = []
                for k in range(1, n + 1):
                    p = self.last_xy + (tail - self.last_xy) * k / n
                    jx, jy = self.rng.normal(0, 0.06, 2)
                    rows.append([p[0], p[1], *self.heading, self.speed, t, self.count, jx, jy])
                    self.count += 1
                self.crumbs = np.vstack([self.crumbs, rows])
                self.last_xy = tail
        keep = t - self.crumbs[:, _T0] < ARM_LIFE
        self.crumbs = self.crumbs[keep][-MAX_CRUMBS:]

    def _z(self, x, y, t):
        return np.asarray(self.water.wave_height(np.asarray(x, float), np.asarray(y, float), t), float) + LIFT

    @staticmethod
    def _add(scene, size, pos, yaw, rgb, alpha):
        if scene.ngeom >= scene.maxgeom or alpha < 0.02:
            return
        c, s = math.cos(yaw), math.sin(yaw)
        geom = scene.geoms[scene.ngeom]
        mujoco.mjv_initGeom(geom, mujoco.mjtGeom.mjGEOM_ELLIPSOID, np.asarray(size, float),
                            np.asarray(pos, float), np.array([c, -s, 0, s, c, 0, 0, 0, 1], float),
                            np.append(rgb, np.float32(alpha)))
        geom.category = int(mujoco.mjtCatBit.mjCAT_DECOR)   # 그림자 없음
        geom.emission = 0.35
        geom.specular = 0.0
        scene.ngeom += 1

    def draw(self, scene, data):
        t = float(data.time)
        c = self.crumbs
        if len(c):
            self._draw_trail(scene, c, t)
        if self.speed > MIN_SPEED and self._in_water():
            self._draw_bow(scene, data, t)

    def _draw_trail(self, scene, c, t):
        x, y, hx, hy, U = c[:, _X], c[:, _Y], c[:, _HX], c[:, _HY], c[:, _U]
        age = t - c[:, _T0]
        nx, ny = -hy, hx                                    # 왼쪽 법선
        track_yaw = np.arctan2(hy, hx)
        half_beam = config.Hull.BEAM / 2
        fade_in = np.clip(age / 0.25, 0, 1)
        strength = np.clip(U / 2.0, 0.25, 1.0)

        # 1) V자 팔: 한 칸 걸러 (번호 기준이라 오래된 부스러기가 지워져도 깜빡이지 않음)
        spread = half_beam + U * age * math.tan(KELVIN)
        arm_alpha = 0.6 * strength * fade_in * np.exp(-age / ARM_TAU)
        crest_len = np.minimum(0.15 + 0.04 * U * age, 0.8)
        every = np.nonzero(c[:, _ID] % 2 == 0)[0]
        for side in (1.0, -1.0):
            ax, ay = x + side * nx * spread, y + side * ny * spread
            az = self._z(ax[every], ay[every], t)
            yaw = track_yaw + math.pi - side * CREST_TILT    # 바깥 끝이 뒤로 젖혀진 줄
            for k, i in enumerate(every):
                self._add(scene, (crest_len[i], 0.04, 0.012), (ax[i], ay[i], az[k]), yaw[i], CREST, arm_alpha[i])

        # 2) 가로 물결: 배 뒤 nλ 거리에 V 안쪽을 가로지르는 옅은 줄 (가운데 진하고 양옆 옅은 조각 3개)
        if self.speed > MIN_SPEED:
            lam = 2 * math.pi * self.speed ** 2 / G
            dist = (len(c) - 1 - np.arange(len(c))) * EMIT_DIST       # 최신 부스러기부터 거리
            for n in range(1, TRANSVERSE_N + 1):
                i = int(np.argmin(np.abs(dist - n * lam)))
                if abs(dist[i] - n * lam) > EMIT_DIST:
                    continue
                w = 0.6 * spread[i]
                for off, a in ((0.0, 1.0), (0.5, 0.5), (-0.5, 0.5)):
                    px, py = x[i] + nx[i] * off * w * 1.4, y[i] + ny[i] * off * w * 1.4
                    self._add(scene, (0.06, w * 0.45, 0.01), (px, py, float(self._z(px, py, t))),
                              track_yaw[i], CREST, 0.35 * a * arm_alpha[i] / n ** 0.5)

        # 3) 가운데 흰 거품
        foam = np.nonzero(age < FOAM_LIFE)[0]
        if len(foam):
            fx, fy = x[foam] + c[foam, _JX], y[foam] + c[foam, _JY]
            fz = self._z(fx, fy, t)
            for k, i in enumerate(foam):
                width = 0.6 * half_beam + 0.18 * age[i]
                alpha = 0.7 * strength[i] * fade_in[i] * math.exp(-age[i] / FOAM_TAU)
                self._add(scene, (0.22, width, 0.015), (fx[k], fy[k], fz[k]), track_yaw[i], WHITE, alpha)

    def _draw_bow(self, scene, data, t):
        """움직이는 쪽 끝 양옆 흰 물보라."""
        half_beam = config.Hull.BEAM / 2
        front = np.array(data.xpos[self.robot.body_id][:2]) + self.heading * config.Hull.LENGTH / 2
        n_vec = np.array([-self.heading[1], self.heading[0]])
        yaw0 = math.atan2(self.heading[1], self.heading[0])
        alpha = 0.8 * min(1.0, self.speed / 3.0)
        for side in (1.0, -1.0):
            p = front - self.heading * 0.15 + side * n_vec * (half_beam + 0.05)
            self._add(scene, (0.25, 0.07, 0.02), (p[0], p[1], float(self._z(p[0], p[1], t))),
                      yaw0 + math.pi - side * 0.5, WHITE, alpha)
