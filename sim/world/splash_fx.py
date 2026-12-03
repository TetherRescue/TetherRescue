"""하나개 물보라·해변 물 오르내림 (화면 전용, 힘에는 영향 없음).

tools/my_lab/splash_fx.py SplashFX 를 본 시뮬 하나개 지형에 맞춰 옮겼다 (2026-12-03).
팀 WaveImpact 를 이어받아 Water.impact 자리에 들어간다 (dress: 수면 메시 손질, update/draw: 물보라).

  해변   : 물결이 벽처럼 접히지 않고 모래 위로 올라갔다 빠진다 (해안 앞 기준선의 파도를 경사 위로 늦춰 재생).
           마른 모래 자리의 수면은 모래 아래로 숨긴다. 작은 솟음·물방울·거품.
  쇄파선 : 수심 BREAK_DEPTH 부근에서 흰 거품이 생겨 해안으로 밀려온다.
  돌섬   : 마루가 바다 쪽 면을 타고 오르고 (rock_runup), 꼭대기에서 물막·물방울·물안개 조각이 날아간다.
           솟음·타고 오름은 바위 주변 얕은 물 계산을 붙이면 끈다 (rock_runup=False).

실험실과 다른 점: 해안선(물과 모래가 만나는 곳)이 x = 0 이 아니라 coast_map.sand_waterline_x() (약 −3 m).
기준선·쇄파선·해변 물결 띠는 모두 그 해안선을 기준으로 같은 거리에 둔다. 모래 높이는 coast_map 의 한 직선 경사.
"""

import math

import mujoco
import numpy as np

from sim.world import sea_textures
from sim.world.wave_impact import WaveImpact

G = 9.81
# 부딪힘 감지
RISE_TH = 0.25          # 수면이 이보다 빨리 올라올 때만 [m/s]
COOLDOWN = 0.9          # 같은 표본 점은 이 시간 안에 다시 터지지 않는다 [s]
IMPACT_DELAY = 0.2      # 솟음이 바위를 타고 오른 뒤 이만큼 지나 꼭대기에서 물보라 [s]
MAX_EVENTS = 3          # 한 프레임 새 사건 최대 수
BREAK_SPRAY_CHANCE = 0.25
# 솟음 (dress 가 self.bumps = (x, y, 시작 시각, 높이) 로 그린다)
BULGE_ROCK = (0.30, 0.30)   # 높이 = a + b x 세기 [m]
BULGE_BEACH = 0.10
RUNUP_GAIN = 0.6        # 마루가 바위 바다 쪽 면을 그 높이의 이 비율만큼 더 타고 오른다 (화면)
RUNUP_REACH = 1.5       # 바위에서 이 거리 밖이면 타고 오름이 사라진다 [m]
# 해변 물 오르내림: 해안선 바로 앞 기준선의 파도를 모래 경사 위로 늦춰 재생
SWASH_REF_OFFSET = -3.0  # 기준선 = 해안선 + 이 값 [m] (바다 쪽)
SWASH_SPEED = 2.0       # 물막이 경사를 오르내리는 속도 [m/s]
SWASH_GAIN = 1.3        # 오름 높이 = 이 값 x 기준선 파고
SWASH_MAX = 0.12        # 모래 위 물막 최대 두께 [m]
SWASH_MIN = 0.012       # 이보다 얇으면 마른 모래
SWASH_HIDE = 0.05       # 마른 곳: 수면 메시를 모래 아래 이만큼 숨긴다 [m]
SWASH_HISTORY = 15.0    # 기준선 기록 길이 [s] (가장 느린 오름보다 길게)
BREAK_DEPTH = 0.5       # 이 수심 부근에서 파도가 부서진다 (흰 거품) [m]
# 사건마다 조각 수 (해변은 일부만)
SPRAY_N = dict(sheet=6, drop=12, mist=4)
SPRAY_EMIT = 0.3        # 조각이 한 번에가 아니라 이 시간에 걸쳐 나온다 [s]
MAX_SPRAY = 260
SPLASH_UP, SPLASH_OUT, SPLASH_DRAG = 0.75, 0.8, 1.5
SPLASH_FADE_IN, MIST_FADE_IN = 0.15, 0.06
SPLASH_ALPHA = 1.3      # 날아가는 물보라 불투명도 올림 (파란 물 위 얇은 조각이 회색으로 보이지 않게)
SPLASH_LAND_FADE = 0.3  # 떨어질 때 수면 위 이 높이부터 옅어진다 [m]
SPLASH_FALL_FADE = 1.5  # 이 낙하 속도에서 완전히 옅어진다 [m/s] (꼭대기에서 흩어짐, 물에 "다이빙" 안 함)
SPLASH_FALL_GROW = 0.8
SPLASH_LIFT = 0.8       # 조각 아래 끝이 수면 위에 있게
# 거품: x y 시작 수명 크기 방향 vx 불투명도
MAX_FOAM = 90
FOAM_LIFE = (1.6, 2.6)
FOAM_LIFT = 0.07        # 실제 수면보다 위 (0.5 m 메시가 골에서 현처럼 위로 지나간다)
WHITEWATER_SPEED = 0.35  # 부서진 거품이 해안으로 밀려오는 속도 [m/s]

VIEW_COS = 0.35         # 보는 방향에서 약 70° 넘게 벗어난 조각은 그리지 않는다
SPRITE_NAMES = sea_textures.SPRITE_NAMES


def _decor(geom, emission):
    geom.category = int(mujoco.mjtCatBit.mjCAT_DECOR)   # 그림자 없음
    geom.emission = emission
    geom.specular = 0.0
    geom.shininess = 0.0
    geom.reflectance = 0.0


def cam_forward(cam):
    az, el = math.radians(cam.azimuth), math.radians(cam.elevation)
    return np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)])


def cam_position(cam):
    return np.array(cam.lookat) - cam.distance * cam_forward(cam)


def billboard(pos, cam_pos, roll=0.0):
    """국소 z 가 카메라를 보는 회전 (행 우선 9개)."""
    z = cam_pos - pos
    z /= max(np.linalg.norm(z), 1e-9)
    x = np.cross([0.0, 0.0, 1.0], z)
    nx = np.linalg.norm(x)
    x = x / nx if nx > 1e-6 else np.array([1.0, 0.0, 0.0])
    y = np.cross(z, x)
    if roll:
        c, s = math.cos(roll), math.sin(roll)
        x, y = c * x + s * y, -s * x + c * y
    return np.column_stack([x, y, z]).ravel()


def hanagae_terrain_z(x):
    """하나개 모래·바닥 높이 [m] (x 만의 함수). 모래 한 직선 경사, 육지 쪽은 잔디 높이에서 멈춘다."""
    from sim.world.coast_map import LAND_TOP, sand_height, sand_top_xz
    from sim import config
    x = np.asarray(x, float)
    x_top, z_top = sand_top_xz()
    slope = (z_top - sand_height(x_top - 1.0))       # 1 m 당 높이
    z = z_top + (x - x_top) * slope
    return np.minimum(z, config.WaterParams.SURFACE_Z + LAND_TOP)


def _spray_frames(pos, vel, size, sheet, roll, cam_pos):
    """보이는 물보라 조각들의 회전 (n, 9) · 반크기 (n, 3) · 그릴지 (n). billboard 를 한 번에 계산한다.

    물막(sheet): 국소 y 를 날아가는 방향 (카메라 쪽 성분을 뺀 속도), 국소 z 는 카메라. 그 외: 카메라를 보며 roll 만큼 돈다.
    """
    zc = cam_pos[None, :] - pos
    zc /= np.maximum(np.linalg.norm(zc, axis=1, keepdims=True), 1e-9)
    # 카메라를 보는 판: x = up × z, y = z × x, roll 만큼 돌림
    x = np.cross(np.array([0.0, 0.0, 1.0])[None, :], zc)
    nx = np.linalg.norm(x, axis=1, keepdims=True)
    x = np.where(nx > 1e-6, x / np.maximum(nx, 1e-12), np.array([1.0, 0.0, 0.0]))
    y = np.cross(zc, x)
    c, s = np.cos(roll)[:, None], np.sin(roll)[:, None]
    bx, by = c * x + s * y, -s * x + c * y
    # 물막: 날아가는 방향으로 세운다
    yv = vel - (vel * zc).sum(1, keepdims=True) * zc
    ny = np.linalg.norm(yv, axis=1, keepdims=True)
    yv = yv / np.maximum(ny, 1e-12)
    sx = np.cross(yv, zc)
    use = sheet[:, None]
    ax, ay = np.where(use, sx, bx), np.where(use, yv, by)
    mats = np.stack([ax, ay, zc], axis=-1).reshape(-1, 9)       # 열 = 국소 x, y, z
    stretch = 1 + 0.12 * np.maximum(vel[:, 2], 0.0)
    halves = np.stack([np.where(sheet, size * 0.6, size), np.where(sheet, size * stretch, size),
                       np.full(len(size), 0.0005)], axis=1)
    ok = ~sheet | (ny[:, 0] >= 1e-6)
    return mats, halves, ok


class SplashFX(WaveImpact):
    """세계 부품 (build/bind: 물보라 그림) + Water.impact (dress: 메시 손질·솟음, update/draw: 물보라)."""

    REQUIRES = {}

    def __init__(self, sea, *, shore_x, rock_center, rock_half, half_y, break_x, seed=0):
        super().__init__(sea, shore_x=shore_x, reef_center=rock_center,
                         reef_length=2 * rock_half[0], reef_width=2 * rock_half[1])
        self.swash_ref = self.shore_x + SWASH_REF_OFFSET
        self.ref_y = np.linspace(-half_y - 1, half_y + 1, 105)
        self._hist_t, self._hist_eta = [], []
        self.rng = np.random.default_rng(seed)
        shore_y = np.linspace(-half_y + 2, half_y - 2, 11)
        break_y = np.arange(-half_y + 1.5, half_y - 1.4, 1.5)
        ang = np.linspace(-1.1, 1.1, 9)
        rx, ry = self.reef[2] + 0.4, self.reef[3] + 0.35
        self.sx = np.concatenate([np.full(shore_y.shape, self.shore_x - 0.35), self.reef[0] - rx * np.cos(ang),
                                  np.full(break_y.shape, break_x)])
        self.sy = np.concatenate([shore_y, self.reef[1] + ry * np.sin(ang), break_y])
        self.kind = np.concatenate([np.zeros(len(shore_y)), np.ones(len(ang)),
                                    np.full(len(break_y), 2)]).astype(int)
        self.cool = np.full(len(self.sx), -1e9)
        self.pending = []                    # (터질 시각, x, y, 세기, 꼭대기)
        self.spray = np.zeros((0, 17))       # x0 y0 z0 vx vy vz 시작 수명 크기 커짐 재질 회전 처음각 저항 세움 g 불투명도
        self.foam = np.zeros((0, 8))         # x y 시작 수명 크기 방향 vx 불투명도
        self.mat = {}
        self.ms = 0.0
        # 바위 주변 물을 따로 계산하면 (얕은 물 계산, swe_rock) 솟음·타고 오름을 흉내 내지 않는다
        self.swe = getattr(sea, 'swe', None)
        self.rock_runup = self.swe is None

    # ── 세계 부품 ─────────────────────────────────────────────
    def build(self, spec):
        sea_textures.add_textures(spec, SPRITE_NAMES, prefix='spr_')

    def bind(self, model):
        for name in SPRITE_NAMES:
            mid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_MATERIAL, f'spr_{name}')
            assert mid >= 0, f'물보라 재질 spr_{name} 없음'
            self.mat[name] = mid

    def add_forces(self, model, data, acc):
        pass

    def terrain_z(self, x):
        return hanagae_terrain_z(x)

    # ── 수면 메시 손질 (Water.update_surface_visual 이 부른다) ──
    def dress(self, verts, t):
        """솟음을 더하고, 해변에서는 물이 모래 위로 오르내리게, 바위 바다 쪽 면에서는 마루가 타고 오르게.

        팀 WaveImpact.dress 는 바위에 닿은 꼭짓점을 z ≤ 0.02 m 로 눌러 바위 앞 물이 멈춘 듯 보였다.
        바위는 불투명하므로 메시를 접지 않는다 (바위 안의 물은 바위가 가린다).
        """
        out = np.array(verts, dtype=float, copy=True)
        if len(self.bumps):
            lift = np.zeros(len(out))
            for bx, by, born, height in self.bumps:
                tau = float(t) - born
                if 0 <= tau < 0.55:
                    env = math.sin(math.pi * tau / 0.55) ** 1.5
                    np.maximum(lift, height * env * np.exp(-((out[:, 0] - bx) / 1.3) ** 2
                                                           - ((out[:, 1] - by) / 2.4) ** 2), out=lift)
            out[:, 2] += lift
        band = out[:, 0] > self.swash_ref
        if band.any():
            out[band, 2] = self.visible_z(out[band, 0], out[band, 1], out[band, 2], t)
        if self.rock_runup:
            out[:, 2] += self._runup(out[:, 0], out[:, 1], out[:, 2])
        return out

    def _runup(self, x, y, z):
        """바위 바다 쪽 면에서 마루가 타고 오르는 높이 (바위에서 멀어질수록 0)."""
        cx, cy, rx, ry = self.reef
        nx, ny = (x - cx) / rx, (y - cy) / ry
        r = np.maximum(np.hypot(nx, ny), 1e-3)
        out = np.zeros(np.shape(x))
        near = r < 1.0 + RUNUP_REACH / min(rx, ry)
        if near.any():
            gap = np.maximum(r[near] - 1.0, 0.0) * min(rx, ry)          # 바위 밖으로 잰 대략의 거리 [m]
            seaward = np.clip(-nx[near] / r[near], 0.0, 1.0) ** 0.7
            fade = np.exp(-(gap / (0.5 * RUNUP_REACH)) ** 2)
            out[near] = RUNUP_GAIN * seaward * fade * np.maximum(np.asarray(z)[near], 0.0)
        return out

    # ── 해변 물 오르내림 ──────────────────────────────────────
    def _record(self, t):
        """기준선의 파도를 시간마다 기록 (새 시각마다 105점 질의 한 번)."""
        if self._hist_t and t <= self._hist_t[-1]:
            if t < self._hist_t[-1] - 1.0:                       # 시간이 되돌아감 (처음부터)
                self._hist_t, self._hist_eta = [], []
            else:
                return
        self._hist_t.append(t)
        ref_x = np.full(len(self.ref_y), self.swash_ref)
        self._hist_eta.append(np.asarray(self.sea.eta(ref_x, self.ref_y, t), float).reshape(-1))
        while self._hist_t[-1] - self._hist_t[0] > SWASH_HISTORY:
            self._hist_t.pop(0)
            self._hist_eta.pop(0)

    def _swash_level(self, x, y, t):
        """경사 위로 재생한 물 높이: 기준선 파도를 기준선에서 걸리는 시간만큼 늦춘 값."""
        self._record(t)
        T = np.asarray(self._hist_t)
        H = np.asarray(self._hist_eta)
        if x.ndim == 2 and x.shape[0] > 1 and np.array_equal(x[0], x[-1]) and np.array_equal(y[:, 0], y[:, -1]):
            # 격자 (행 = y, 열 = x, 해변 물결 메시): 늦춘 시각은 열마다, y 보간은 행마다 한 번만 (약 3만 점 → 수십 번)
            return self._swash_level_grid(x[0], y[:, 0], t, T, H)
        tq = t - np.maximum(x - self.swash_ref, 0.0) / SWASH_SPEED
        ti = np.clip(np.searchsorted(T, tq) - 1, 0, len(T) - 1)
        tn = np.minimum(ti + 1, len(T) - 1)
        span = np.where(tn > ti, T[tn] - T[ti], 1.0)
        ft = np.clip((tq - T[ti]) / span, 0.0, 1.0)
        yi = np.clip((y - self.ref_y[0]) / (self.ref_y[1] - self.ref_y[0]), 0, len(self.ref_y) - 1.001)
        j = yi.astype(int)
        fy = yi - j
        h0 = H[ti, j] * (1 - fy) + H[ti, j + 1] * fy
        h1 = H[tn, j] * (1 - fy) + H[tn, j + 1] * fy
        return SWASH_GAIN * (h0 * (1 - ft) + h1 * ft)

    def _swash_level_grid(self, xs, ys, t, T, H):
        tq = t - np.maximum(xs - self.swash_ref, 0.0) / SWASH_SPEED          # 열마다
        ti = np.clip(np.searchsorted(T, tq) - 1, 0, len(T) - 1)
        tn = np.minimum(ti + 1, len(T) - 1)
        span = np.where(tn > ti, T[tn] - T[ti], 1.0)
        ft = np.clip((tq - T[ti]) / span, 0.0, 1.0)
        yi = np.clip((ys - self.ref_y[0]) / (self.ref_y[1] - self.ref_y[0]), 0, len(self.ref_y) - 1.001)
        j = yi.astype(int)                                                   # 행마다
        fy = yi - j
        Hy = H[:, j] * (1 - fy) + H[:, j + 1] * fy                           # (기록 시각, 행)
        level = Hy[ti].T * (1 - ft) + Hy[tn].T * ft                          # (행, 열)
        return SWASH_GAIN * level

    def swash_water(self, x, y, eta, t):
        """모래에 맞추기 전 물 높이: 기준선 바다 쪽은 파도, 해안선까지 오름 높이로 섞는다."""
        x, y, eta = (np.asarray(v, float) for v in (x, y, eta))
        level = self._swash_level(x, y, t)
        b = np.clip((x - self.swash_ref) / (self.shore_x - self.swash_ref), 0.0, 1.0)
        b = b * b * (3 - 2 * b)
        return (1 - b) * eta + b * level

    def visible_z(self, x, y, eta, t):
        """해변 근처 보이는 물 높이: 모래를 뚫지 않는다. 마른 곳은 모래 아래로 숨긴다."""
        x, y, eta = (np.asarray(v, float) for v in (x, y, eta))
        water = self.swash_water(x, y, eta, t)
        ground = self.terrain_z(x)
        depth = water - ground
        on_sand = x > self.shore_x
        shown = np.where(on_sand, ground + np.minimum(depth, SWASH_MAX), water)
        return np.where(depth > SWASH_MIN, shown, ground - SWASH_HIDE)

    # ── 보이는 수면 = 파도 + 솟음 ────────────────────────────
    def surface_z(self, x, y, t):
        x, y = np.asarray(x, float), np.asarray(y, float)
        z = np.asarray(self.sea.eta(x, y, t), float).reshape(x.shape)
        if len(self.bumps):
            lift = np.zeros_like(z)
            for bx, by, born, h in self.bumps:
                tau = t - born
                if 0 <= tau < 0.55:
                    env = math.sin(math.pi * tau / 0.55) ** 1.5
                    np.maximum(lift, h * env * np.exp(-((x - bx) / 1.3) ** 2 - ((y - by) / 2.4) ** 2), out=lift)
            z = z + lift
        band = x > self.swash_ref
        if band.any():
            z = np.array(z, dtype=float, copy=True)
            z[band] = np.maximum(self.visible_z(x[band], y[band], z[band], t), self.terrain_z(x[band]))
        if self.rock_runup:   # dress 와 같은 타고 오름 (아니면 바위 근처 물보라·거품이 올라간 메시 아래에 묻힌다)
            z = z + self._runup(x, y, z)
        return z

    # ── 프레임마다 ────────────────────────────────────────────
    def update(self, t):
        import time
        t0 = time.perf_counter()
        t = float(t)
        if self._t is not None and t < self._t:          # 시간이 되돌아감 (처음부터)
            self.spray, self.foam, self.bumps = np.zeros((0, 17)), np.zeros((0, 8)), np.zeros((0, 4))
            self.pending, self.cool[:] = [], -1e9
        self._t = t
        if len(self.spray):
            self.spray = self.spray[t - self.spray[:, 6] < self.spray[:, 7]]
        if len(self.foam):
            self.foam = self.foam[t - self.foam[:, 2] < self.foam[:, 3]]
        if len(self.bumps):
            self.bumps = self.bumps[t - self.bumps[:, 2] < 0.55]

        eta = np.asarray(self.sea.eta(self.sx, self.sy, t), float).reshape(-1)
        rise = np.asarray(self.sea.rise(self.sx, self.sy, t), float).reshape(-1)
        ready = np.flatnonzero((rise > RISE_TH) & (eta > 0.02) & (t - self.cool > COOLDOWN))
        for i in ready[np.argsort(rise[ready])[-MAX_EVENTS:]]:
            self.cool[i] = t
            self._hit(float(self.sx[i]), float(self.sy[i]), float(rise[i]), t, int(self.kind[i]))

        if self.swe is not None:
            self._overtop_foam(t)
        fire = [p for p in self.pending if p[0] <= t]
        self.pending = [p for p in self.pending if p[0] > t]
        for _, x, y, s, top in fire:
            self._emit_spray(x, y, s, top, t, scale=1.0)
        self.ms = 1000 * (time.perf_counter() - t0)

    def _hit(self, x, y, rise, t, kind):
        U = self.rng.uniform
        s = min(rise / 0.6, 1.5)
        if kind == 1:                                     # 바위: 솟음이 오르고, 꼭대기에서 물보라
            h = BULGE_ROCK[0] + BULGE_ROCK[1] * s
            if self.rock_runup:
                self.bumps = np.vstack([self.bumps, [[x - 0.1, y, t, h]]])[-24:]
            self.pending.append((t + IMPACT_DELAY, x, y, s, h))
            self._add_foam(x - 0.3, y, t, size=U(0.5, 0.8), vx=-0.1)
        elif kind == 0:                                   # 해변: 작은 물 오름
            self.bumps = np.vstack([self.bumps, [[x - 0.15, y, t, BULGE_BEACH * (0.6 + 0.4 * s)]]])[-24:]
            self._emit_spray(x, y, 0.45 * s, 0.1, t, scale=0.25)
            for _ in range(2):
                self._add_foam(x - U(0.2, 0.9), y + U(-.6, .6), t, size=U(0.45, 0.7), vx=0.0)
        else:                                             # 쇄파선: 흰 거품이 해안으로
            for _ in range(2):
                self._add_foam(x + U(-.3, .3), y + U(-.6, .6), t, size=U(0.5, 0.85), vx=WHITEWATER_SPEED)
            if self.rng.random() < BREAK_SPRAY_CHANCE:
                self._emit_spray(x, y, 0.4 * s, 0.05, t, scale=0.2, kinds=('mist',))

    def _overtop_foam(self, t, per_frame=2):
        """바위 위로 쏟아지는 곳 (바위 위 얇고 빠른 물) 에 흰 거품."""
        swe = self.swe
        if swe.t is None:            # 계산은 첫 물리 스텝부터
            return
        h, qx, qy = swe.h, swe.qx, swe.qy
        ux = 0.5 * (qx[:, :-1] + qx[:, 1:]) / np.maximum(h, 1e-3)
        uy = 0.5 * (qy[:-1, :] + qy[1:, :]) / np.maximum(h, 1e-3)
        pour = (swe.b > swe.surface) & (h > 0.04) & (np.hypot(ux, uy) > 0.6)
        j, i = np.nonzero(pour)
        if len(i) == 0:
            return
        U = self.rng.uniform
        for k in self.rng.choice(len(i), size=min(per_frame, len(i)), replace=False):
            self._add_foam(float(swe.xc[i[k]]) + U(-.1, .1), float(swe.yc[j[k]]) + U(-.1, .1), t,
                           size=U(0.35, 0.6), vx=float(np.clip(ux[j[k], i[k]], -1, 1)) * 0.5)

    def _add_foam(self, x, y, t, size, vx):
        U = self.rng.uniform
        row = [[x, y, t, U(*FOAM_LIFE), size, U(0, 2 * math.pi), vx, U(0.75, 1.0)]]
        self.foam = np.vstack([self.foam, row])[-MAX_FOAM:]

    def _emit_spray(self, x, y, s, top, t, scale=1.0, kinds=('sheet', 'drop', 'mist')):
        """사건 하나 → 물막·물방울 무리·물안개 조각."""
        U = self.rng.uniform
        f = 0.6 + 0.6 * s
        mats = {k: [self.mat[n] for n in SPRITE_NAMES if n.rstrip('0123456789') == k] for k in kinds}
        rows = []
        for kind in kinds:
            for _ in range(max(1, int(round(SPRAY_N[kind] * scale)))):
                born = t + U(0, SPRAY_EMIT) + (U(0.0, 0.1) if kind == 'mist' else 0.0)
                px, py = x - 0.15 + U(-.1, .1), y + U(-.5, .5)
                bz = U(0.02, 0.3)        # 수면 위 높이 (아래에서 세계 z 로 바꾼다)
                mat = float(self.rng.choice(mats[kind]))
                if kind == 'sheet':      # 얇은 물막: 빠르고 날아가는 방향으로 길다
                    v = (U(-2.4, -0.6) * f * SPLASH_OUT, U(-1.2, 1.2) * f * SPLASH_OUT, U(4.0, 7.0) * f * SPLASH_UP)
                    rows.append((px, py, bz, *v, born, U(0.7, 1.0), U(0.3, 0.45), 1.0, mat,
                                 0.0, 0.0, 0.6 * SPLASH_DRAG, 1, G, 0.95))
                elif kind == 'drop':     # 물방울 무리: 넓게 퍼지고 돌며 떨어진다
                    v = (U(-3.0, -0.4) * f * SPLASH_OUT, U(-1.8, 1.8) * f * SPLASH_OUT, U(3.0, 6.5) * f * SPLASH_UP)
                    rows.append((px, py, bz, *v, born, U(0.9, 1.4), U(0.22, 0.38), 0.7, mat,
                                 U(-3, 3), U(0, 2 * math.pi), 0.4 * SPLASH_DRAG, 0, G, 0.9))
                else:                    # 물안개: 늦게, 천천히 떠오르며 커진다
                    v = (U(-0.6, -0.1), U(-0.3, 0.3), U(0.6, 1.4) * f)
                    rows.append((px - 0.2, py, bz + top * U(0.2, 0.7), *v, born, U(0.5, 0.8),
                                 U(0.4, 0.65) * f, 1.4, mat, U(-.6, .6), U(0, 2 * math.pi), 2.0, 0, 0.4, 0.4))
        rows = np.array(rows, float)
        rows[:, 2] += self.surface_z(rows[:, 0], rows[:, 1], t)
        self.spray = np.vstack([self.spray, rows])[-MAX_SPRAY:]

    def draw(self, scene, t, cam_pos=None, cam_fwd=None):
        import time
        t0 = time.perf_counter()
        t = float(t)
        cam_pos = np.array([0.0, 0.0, 20.0]) if cam_pos is None else np.asarray(cam_pos, float)
        g = [scene.ngeom]

        def seen(x, y, z):   # 뒤쪽·화면 밖 조각은 건너뛴다 (조각마다 파이썬 시간이 든다)
            if cam_fwd is None:
                return np.ones(len(x), bool)
            d = np.stack([x - cam_pos[0], y - cam_pos[1], z - cam_pos[2]], -1)
            return d @ np.asarray(cam_fwd, float) > VIEW_COS * np.linalg.norm(d, axis=1)

        def add(size, pos, mat9, alpha, emission, matid):
            if g[0] >= scene.maxgeom:
                return
            geom = scene.geoms[g[0]]
            mujoco.mjv_initGeom(geom, mujoco.mjtGeom.mjGEOM_BOX, np.asarray(size, float), np.asarray(pos, float),
                                mat9, np.array([1, 1, 1, min(0.99, alpha)], np.float32))
            _decor(geom, emission)
            geom.matid = matid
            g[0] += 1

        # 수면에 누운 거품 (eta 한 번에)
        if len(self.foam):
            F = self.foam
            tau = t - F[:, 2]
            x = np.minimum(F[:, 0] + F[:, 6] * tau, self.shore_x - 0.1)
            z = self.surface_z(x, F[:, 1], t) + FOAM_LIFT
            u = tau / F[:, 3]
            alpha = F[:, 7] * np.clip(tau / 0.15, 0, 1) * (1 - u) ** 1.2
            size = F[:, 4] * (1 + 0.35 * u)
            for i in np.nonzero(seen(x, F[:, 1], z))[0]:
                c, s_ = math.cos(F[i, 5]), math.sin(F[i, 5])
                add((size[i], size[i], 0.0005), (x[i], F[i, 1], z[i]),
                    np.array([c, -s_, 0, s_, c, 0, 0, 0, 1.0]), alpha[i], 0.85, self.mat['foam'])

        # 물보라 조각: 공기 저항 있는 닫힌 식 운동
        if len(self.spray):
            P = self.spray
            tau = t - P[:, 6]
            live = tau >= 0
            P, tau = P[live], tau[live]
            if len(P):
                c, gg = P[:, 13], P[:, 15]
                e = np.exp(-c * tau)
                k = (1 - e) / c
                pos = np.stack([P[:, 0] + P[:, 3] * k, P[:, 1] + P[:, 4] * k,
                                P[:, 2] + (P[:, 5] + gg / c) * k - gg * tau / c], axis=1)
                vel = np.stack([P[:, 3] * e, P[:, 4] * e, (P[:, 5] + gg / c) * e - gg / c], axis=1)
                u = np.clip(tau / P[:, 7], 0, 1)
                mist = gg < 1.0
                alpha = (np.minimum(P[:, 16] * SPLASH_ALPHA, 1.0)
                         * np.clip(tau / np.where(mist, MIST_FADE_IN, SPLASH_FADE_IN), 0, 1)
                         * np.where(mist, (1 - u) ** 1.5, 1 - u ** 2))
                sea = self.surface_z(pos[:, 0], pos[:, 1], t)
                falling = vel[:, 2] < 0
                alpha[falling] *= np.clip((pos[falling, 2] - sea[falling]) / SPLASH_LAND_FADE, 0, 1)
                fall = np.clip(-vel[:, 2] / SPLASH_FALL_FADE, 0, 1)
                alpha[~mist] *= (1 - fall[~mist]) ** 1.5
                alpha[pos[:, 2] < sea - 0.02] = 0
                size = P[:, 8] * (1 + P[:, 9] * tau) * (1 + SPLASH_FALL_GROW * fall * ~mist)
                pos[:, 2] = np.maximum(pos[:, 2], sea + SPLASH_LIFT * size)
                show = np.nonzero((alpha > 0.01) & seen(pos[:, 0], pos[:, 1], pos[:, 2]))[0]
                # 회전은 보이는 조각 전부를 한 번에 (조각마다 np.cross·norm 을 부르면 프레임당 10 ms 넘게 들었다)
                mats, halves, ok = _spray_frames(pos[show], vel[show], size[show], P[show, 14] > 0.5,
                                                 P[show, 12] + P[show, 11] * tau[show], cam_pos)
                for k, i in enumerate(show):
                    if ok[k]:
                        add(halves[k], pos[i], mats[k], alpha[i], 0.95, int(P[i, 10]))
        scene.ngeom = g[0]
        self.ms += 1000 * (time.perf_counter() - t0)
