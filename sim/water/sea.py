"""반사·그늘·해안 감쇠가 있는 수면. 화면 시험 도구와 본 시뮬이 이 파일만 쓴다.

성분 하나 = (진폭 m, 파장 m, 진행 방향 rad, 위상 rad). 숫자는 config.WaterParams.
"""

import math
import threading

import numpy as np

from sim import config

# regular: 시험 도구가 처음 쓰던 사인파 하나. three·team 은 config 를 읽는다.
REGULAR_AMP = 0.30
REGULAR_LENGTH = 6.0
REGULAR_PERIOD = 3.0
# 반사 (벽)
R_ROCK = 0.8          # 바위(수직 벽) 반사율
R_BEACH = 0.3         # 모래사장(경사면) 반사율
ROCK_SPREAD_DEG = 35  # 바위 반사파가 퍼지는 각
ROCK_DECAY = 8.0      # 바위 반사파가 약해지는 거리 [m]
# 해안: 파고가 SHORE_GAMMA x (수심 + SHORE_SWASH) 를 넘지 못하게 줄인다.
SHORE_GAMMA = 0.8
SHORE_SWASH = 0.35
SHADOW_EDGE = 0.15    # 바위 바로 뒤 그늘 경계의 번짐 [m]
SHADOW_BLUR = 0.35    # 멀어질수록 경계가 번지는 정도
SHADOW_KEEP = 2.0     # 그늘이 유지되는 거리 = 이 값 x 바위 반폭 + 4 w0²/λ
# 큰 격자 진폭 캐시에 남길 최대 개수 (가장 오래 안 쓴 것부터 버린다).
# 화면 수면처럼 같은 격자를 되풀이하는 경우만 득이고, 부력 복셀처럼 매 스텝 자리가 바뀌는 점은
# 다시 쓰이지 않는다. 제한이 없으면 하나개 출항에서 시뮬 1초당 약 30 MB씩 늘어 WSL 메모리가 바닥났다 (2026-12-01).
STATIC_CACHE_MAX = 8


class Sea:
    """수면 = 사인파 성분들의 합 + 벽 반사 + 바위 그늘.

    three     : config.WaterParams.WAVES_THREE
    team      : config.WaterParams.WAVES_DEFAULT
    regular   : 사인파 하나 (REGULAR_*)
    irregular : Pierson–Moskowitz. 시드가 같으면 같은 바다.
    """

    def __init__(self, kind='regular', hs=2 * REGULAR_AMP, tp=REGULAR_PERIOD, spread_deg=30.0, n=16, seed=0):
        self.kind = kind
        # 처음 만든 유의파고 [m] (irregular 만). 파도 높이 슬라이더가 이 값을 기준으로 scaled() 배율을 정한다
        self.hs = float(hs) if kind == 'irregular' else None
        if kind in ('regular', 'three', 'team'):
            comps = {
                'regular': ((REGULAR_AMP, REGULAR_LENGTH, 0.0, 0.0),),
                'three': config.WaterParams.WAVES_THREE,
                'team': config.WaterParams.WAVES_DEFAULT,
            }[kind]
            a = np.array([c[0] for c in comps])
            k = 2 * math.pi / np.array([c[1] for c in comps])
            th = np.array([c[2] for c in comps])
            gravity = config.Physics.GRAVITY
            w = np.array([2 * math.pi / REGULAR_PERIOD]) if kind == 'regular' else np.sqrt(gravity * k)
            ph = np.array([c[3] for c in comps]) + math.pi / 2
            a_ref = float(np.sqrt(np.sum(a ** 2)))
            rise_ref = float(np.sqrt(np.sum((a * w) ** 2)))
        else:
            rng = np.random.default_rng(seed)
            fp = 1 / tp
            edges = np.linspace(0.65 * fp, 2.6 * fp, n + 1)
            f = 0.5 * (edges[:-1] + edges[1:]) + rng.uniform(-.3, .3, n) * np.diff(edges)
            df = np.diff(edges)
            spectrum = (5 / 16) * hs ** 2 * fp ** 4 * f ** -5 * np.exp(-1.25 * (fp / f) ** 4)
            a = np.sqrt(2 * spectrum * df)
            a *= (hs / 4) / math.sqrt(0.5 * np.sum(a ** 2))
            w = 2 * math.pi * f
            k = w ** 2 / config.Physics.GRAVITY
            th = np.radians(spread_deg) * np.clip(rng.normal(0, 0.5, n), -1.5, 1.5)
            ph = rng.uniform(0, 2 * math.pi, n)
            a_ref = hs / 2
            rise_ref = a_ref * 2 * math.pi / tp
        self.a_ref, self.rise_ref = a_ref, rise_ref
        self.groups = [(None, a, k * np.cos(th), k * np.sin(th), w, ph, True)]
        self.walls = []
        self.shadows = []
        self.shores = []

    def scaled(self, factor):
        """입사·반사 진폭을 처음 만든 바다의 factor 배로 둔다. 여러 번 불러도 곱이 쌓이지 않는다."""
        factor = float(factor)
        if not np.isfinite(factor) or factor < 0:
            raise ValueError('파도 배율은 0 이상이어야 합니다.')
        if not hasattr(self, '_base_amps'):
            self._base_amps = [np.array(group[1], copy=True) for group in self.groups]
            self._base_refs = (self.a_ref, self.rise_ref)
        for group, base in zip(self.groups, self._base_amps):
            group[1][:] = base * factor
        self.a_ref = self._base_refs[0] * factor
        self.rise_ref = self._base_refs[1] * factor
        self.__dict__.pop('_cache', None)
        self.__dict__.pop('_active', None)
        return self

    def add_shore(self, point, seaward, slope):
        """경사 해안: point 에서 수심 0, seaward 방향으로 갈수록 slope 로 깊어짐."""
        n = np.asarray(seaward, float)
        self.shores.append((np.asarray(point, float), n / np.linalg.norm(n), float(slope)))
        self.__dict__.pop('_cache', None)

    def _shore_factor(self, x, y):
        """해안 감쇠 (0~1). 깊은 곳은 1."""
        f = np.ones(np.broadcast(x, y).shape)
        a_sig = 1.4 * self.a_ref
        for p, n, slope in self.shores:
            depth = slope * ((x - p[0]) * n[0] + (y - p[1]) * n[1])
            f = np.minimum(f, np.clip(SHORE_GAMMA * (depth + SHORE_SWASH) / (2 * a_sig), 0.0, 1.0))
        return f

    def add_shadow(self, center, yaw, half_x, half_y):
        """파도를 가리는 박스. 성분마다 진행 방향 뒤쪽에 그늘이 생긴다."""
        self.shadows.append((np.asarray(center, float), yaw, half_x, half_y))

    def _shadow_factor(self, kx, ky, x, y):
        """성분마다 그 위치에서 남는 진폭 비율 (1 = 그늘 없음)."""
        sh = (-1,) + (1,) * x.ndim
        k = np.hypot(kx, ky)
        th = np.arctan2(ky, kx).reshape(sh)
        lam = (2 * math.pi / k).reshape(sh)
        factor = np.ones((len(kx),) + x.shape)
        for center, yaw, hx, hy in self.shadows:
            rel = th - yaw
            w0 = hx * np.abs(np.sin(rel)) + hy * np.abs(np.cos(rel))
            hd = hx * np.abs(np.cos(rel)) + hy * np.abs(np.sin(rel))
            dx, dy = x - center[0], y - center[1]
            along = np.cos(th) * dx + np.sin(th) * dy
            lat = -np.sin(th) * dx + np.cos(th) * dy
            behind = np.maximum(along - hd, 0.0)
            sigma = SHADOW_EDGE + SHADOW_BLUR * np.sqrt(lam * behind)
            lateral = 0.5 * (1 - np.tanh((np.abs(lat) - w0) / sigma))
            started = 0.5 * (1 + np.tanh((along + hd) / 0.1))
            recover = np.exp(-behind / (SHADOW_KEEP * w0 + 4 * w0 ** 2 / lam))
            factor *= 1 - started * lateral * recover
        return factor

    @property
    def amax(self):
        """입사 진폭 합 x (1 + 반사율 합). 화면 범위용."""
        return float(np.sum(np.abs(self.groups[0][1]))) * (1 + sum(reflect for _, reflect in self.walls))

    def add_wall(self, center, normal, reflect, half_len=None, spread_deg=ROCK_SPREAD_DEG, decay=ROCK_DECAY,
                 name='wall', shadowed=True):
        """벽 하나. normal 은 벽에서 바다 쪽. half_len 이 없으면 끝없이 긴 벽."""
        _, amp, kx, ky, omega, phase, _ = self.groups[0]
        n = np.asarray(normal, float) / np.linalg.norm(normal)
        c = np.asarray(center, float)
        kn = kx * n[0] + ky * n[1]
        hit = kn < 0
        if not hit.any():
            return
        kx_r, ky_r = kx - 2 * kn * n[0], ky - 2 * kn * n[1]
        phase_r = phase + 2 * kn * (n @ c)
        if half_len is None:
            window, gain = None, reflect
        else:
            t_dir = np.array([-n[1], n[0]])
            tan_s = math.tan(math.radians(spread_deg))

            def window(x, y):
                dx, dy = x - c[0], y - c[1]
                s = dx * n[0] + dy * n[1]
                u = dx * t_dir[0] + dy * t_dir[1]
                sp = np.maximum(s, 0.0)
                width = half_len + sp * tan_s
                lateral = 0.5 * (1 - np.tanh((np.abs(u) - width) / 0.4))
                front = 0.5 * (1 + np.tanh((s + 0.3) / 0.1))
                return reflect * front * lateral * np.sqrt(half_len / width) * np.exp(-sp / decay)

            gain = 1.0
        self.groups.append((window, amp[hit] * gain, kx_r[hit], ky_r[hit], omega[hit], phase_r[hit], shadowed))
        self.walls.append((name, reflect))
        self.__dict__.pop('_base_amps', None)

    def _static(self, gi, x, y):
        """그룹 gi 의 시간 무관 진폭. 큰 격자는 한 번만 계산한다."""
        window, amp, kx, ky, _, _, shadowed = self.groups[gi]
        key = None
        if x.size > 1000:
            key = (gi, x.shape, float(x.flat[0]), float(x.flat[-1]), float(y.flat[0]), float(y.flat[-1]))
            cache = self.__dict__.get('_cache', {})
            hit = cache.pop(key, None)
            if hit is not None:
                cache[key] = hit   # 맨 뒤로 = 방금 씀
                return hit
        sh = (-1,) + (1,) * x.ndim
        amplitude = np.broadcast_to(amp.reshape(sh), (len(amp),) + x.shape)
        if shadowed and self.shadows:
            amplitude = amplitude * self._shadow_factor(kx, ky, x, y)
        if window is not None:
            amplitude = amplitude * window(x, y)
        if self.shores:
            amplitude = amplitude * self._shore_factor(x, y)
        if key is not None:
            cache = self.__dict__.setdefault('_cache', {})
            cache[key] = amplitude
            while len(cache) > STATIC_CACHE_MAX:
                del cache[next(iter(cache))]   # dict 는 넣은 순서 → 맨 앞이 가장 오래 안 쓴 것
        return amplitude

    def _sum(self, x, t, y, deriv):
        x, y = np.broadcast_arrays(np.asarray(x, float), np.asarray(0.0 if y is None else y, float))
        sh = (-1,) + (1,) * x.ndim
        out = np.zeros(x.shape)
        for gi, (_, amp, kx, ky, omega, phase, _) in enumerate(self.groups):
            angle = kx.reshape(sh) * x + ky.reshape(sh) * y - omega.reshape(sh) * t + phase.reshape(sh)
            amplitude = self._static(gi, x, y)
            if deriv:
                out += np.einsum('i...,i...->...', amplitude * (-omega).reshape(sh), np.cos(angle))
            else:
                out += np.einsum('i...,i...->...', amplitude, np.sin(angle))
        return out

    def orbital(self, x, y, z, t):
        """(x, y, z) 의 물 입자 속도 (u, v, w) [m/s]."""
        x, y, z = (np.asarray(v, float) for v in (x, y, z))
        depth = np.minimum(z - self.eta(x, y, t), 0.0)
        sh = (-1,) + (1,) * x.ndim
        velocity = np.zeros((3,) + x.shape)
        for gi, (_, amp, kx, ky, omega, phase, _) in enumerate(self.groups):
            k = np.hypot(kx, ky)
            theta = kx.reshape(sh) * x + ky.reshape(sh) * y - omega.reshape(sh) * t + phase.reshape(sh)
            amplitude = self._static(gi, x, y) * omega.reshape(sh) * np.exp(k.reshape(sh) * depth)
            horiz = amplitude * np.sin(theta)
            velocity[0] += np.sum(horiz * (kx / k).reshape(sh), axis=0)
            velocity[1] += np.sum(horiz * (ky / k).reshape(sh), axis=0)
            velocity[2] += np.sum(-amplitude * np.cos(theta), axis=0)
        return velocity

    def stokes(self, x, y, z, t):
        """(x, y, z) 의 스토크스 표류 (u, v) [m/s] (2026-12-24 태수). 물 입자가 한 주기 돌고 나서 파도 진행 방향으로
        조금 나아가는 평균 흐름. 성분마다 ω·k·a²·e^(2k·d), d = 수면에서 잰 깊이 (orbital 과 같은 늘이기), a = 그 자리 진폭.
        출처: Dean & Dalrymple (1991) 7장, 선형 깊은 물 파도의 질량 수송."""
        x, y, z = (np.asarray(v, float) for v in (x, y, z))
        depth = np.minimum(z - self.eta(x, y, t), 0.0)
        sh = (-1,) + (1,) * x.ndim
        drift = np.zeros((2,) + x.shape)
        for gi, (_, amp, kx, ky, omega, phase, _) in enumerate(self.groups):
            k = np.hypot(kx, ky)
            a = self._static(gi, x, y)
            speed = omega.reshape(sh) * k.reshape(sh) * a * a * np.exp(2 * k.reshape(sh) * depth)
            drift[0] += np.sum(speed * (kx / k).reshape(sh), axis=0)
            drift[1] += np.sum(speed * (ky / k).reshape(sh), axis=0)
        return drift

    def eta(self, x, y, t):
        """수면 높이 [m]. wave_height(x, y, t) 와 인자 순서가 같다."""
        return self._sum(x, t, y, False)

    def rise(self, x, y, t):
        """수면이 올라가는 속도 [m/s]."""
        return self._sum(x, t, y, True)


# ── 빠른 바다 (하나개 불규칙 파도용) ─────────────────────────────
# tools/my_lab/my_sea.py MySea 의 속도 개선을 옮겼다 (2026-12-03). 결과는 Sea 와 격자 보간 오차 안에서 같다.
#   측정 (my_lab, 2026-11-28): 물리 1스텝의 58 % 가 Sea.eta 였고, 그 2/3 가 시간과 무관한 진폭
#   (바위 그늘·벽 반사 창·해안 감쇠) 을 매 스텝 다시 계산하는 데 들었다.
AMP_GRID = 0.5       # [m] 진폭 격자 간격. 하나개 바다 260 x 160 m, 성분 48개 → float32 약 33 MB
ACTIVE_MIN = 1e-4    # [m] 이보다 작은 진폭은 큰 격자에서 건너뛴다 (벽 반사는 벽 근처에만 있다)
POINTS_MAX = 5000    # 이 개수 이하 질의(부력 복셀·물보라 표본)만 진폭 격자를 쓴다. 수면 메시(10201점)는 제외
#   my_lab 은 1000 이었는데, 익수자 몸 복셀이 1284 점이라 매 스텝 그늘을 새로 계산해 물리가 두 배 느렸다 (2026-12-03)
# 작은 질의 재사용: 배는 2 ms 마다 복셀 수면 높이를 묻지만 파도는 약 4 s 주기로 바뀐다.
# REUSE_DT 안에서, 점이 REUSE_DX 보다 덜 움직였으면 eta + (d eta/dt)·(t − t0) 로 답한다.
REUSE_DT = 0.010     # [s]
REUSE_DX = 0.03      # [m]
REUSE_SLOTS = 4      # 점 개수마다 기억하는 질의 묶음 수 (부르는 곳이 여럿이라 개수가 겹칠 수 있다)


class FastSea(Sea):
    """Sea + 진폭 격자 + 짧은 시간 재사용. 성분 수가 많은 불규칙 파도를 본 시뮬 속도로 돌리기 위한 것.

    set_amp_grid(): 모든 벽·그늘·해안을 넣은 뒤 한 번 부른다. 그 뒤 scaled() 로 높이를 바꿔도 격자는 그대로 쓴다
      (격자 = 만들 때 진폭, 쓸 때 지금 배율을 곱한다).
      해안 감쇠는 격자에 넣지 않고 질의할 때 곱한다. 감쇠는 파고(a_ref)에 따라 달라서 (작은 파도는 덜 줄어든다)
      배율만 곱하면 슬라이더를 내렸을 때 해안 가까이에서 13 cm 까지 틀렸다 (2026-12-03 확인).
    reuse: True 면 작은 질의(POINTS_MAX 이하)를 REUSE_DT 안에서 다시 쓴다. 스레드마다 따로 기억한다.
    """

    reuse = True
    _amp = None

    def scaled(self, factor):
        super().scaled(factor)
        self._factor = float(factor)
        return self

    def _grid_scale(self):
        return getattr(self, '_factor', 1.0) / self._amp[6]

    def set_amp_grid(self, x0, x1, y0, y1, step=AMP_GRID):
        """그룹마다 시간과 무관한 진폭을 격자에 미리 계산한다. 벽·그늘·해안을 모두 넣은 뒤에 부른다."""
        factor = getattr(self, '_factor', 1.0)
        if factor <= 0:
            raise ValueError('파도 배율이 0 이면 진폭 격자를 만들 수 없다 (scaled 전에 부른다).')
        self._amp = None
        gx, gy = np.arange(x0, x1 + step, step), np.arange(y0, y1 + step, step)
        X, Y = np.meshgrid(gx, gy)
        shores, self.shores = self.shores, []          # 해안 감쇠는 빼고 계산 (질의 때 곱한다)
        try:
            grids = [np.ascontiguousarray(Sea._static(self, gi, X, Y), dtype=np.float32)
                     for gi in range(len(self.groups))]
        finally:
            self.shores = shores
        self.__dict__.pop('_cache', None)
        self.__dict__.pop('_active', None)
        self._amp = (float(x0), float(y0), float(step), len(gx), len(gy), grids, factor)
        # 그룹마다 진폭이 0 이 아닌 칸 (벽 반사는 벽 근처에만 있다)
        self._grp = [(G, G.max(axis=0) > ACTIVE_MIN, g[2], g[3], g[4], g[5]) for G, g in zip(grids, self.groups)]
        return self

    def _grid_index(self, xf, yf):
        """격자 안이면 (i, j, 네 모서리 가중치), 밖이면 None."""
        x0, y0, step, nx, ny = self._amp[:5]
        u, v = (xf - x0) / step, (yf - y0) / step
        if u.min() < 0 or v.min() < 0 or u.max() > nx - 1.001 or v.max() > ny - 1.001:
            return None
        i, j = u.astype(int), v.astype(int)
        fu, fv = u - i, v - j
        return i, j, ((1 - fu) * (1 - fv), fu * (1 - fv), (1 - fu) * fv, fu * fv)

    def _grid_gain(self, xf, yf):
        """격자 진폭에 곱할 값 (점마다): 지금 배율 / 격자 만들 때 배율 x 해안 감쇠."""
        gain = np.full(xf.shape, self._grid_scale())
        if self.shores and self.a_ref > 0:   # 배율 0 이면 a_ref = 0 → 해안 감쇠 식이 0 으로 나뉜다 (어차피 진폭 0)
            gain = gain * self._shore_factor(xf, yf)
        return gain

    def _static(self, gi, x, y):
        if self._amp is None or x.size == 0 or x.size > POINTS_MAX:
            return super()._static(gi, x, y)
        hit = self._grid_index(x.ravel(), y.ravel())
        if hit is None:
            return super()._static(gi, x, y)
        i, j, (w00, w10, w01, w11) = hit
        G = self._amp[5][gi]
        A = G[:, j, i] * w00 + G[:, j, i + 1] * w10 + G[:, j + 1, i] * w01 + G[:, j + 1, i + 1] * w11
        return (A * self._grid_gain(x.ravel(), y.ravel())).reshape((len(G),) + x.shape)

    def _grid_both(self, x, t, y, want=(True, True)):
        """진폭 격자로 (eta, rise) 를 한 번에. 격자 밖·질의가 크면 None. want 로 필요한 것만 (아니면 None).

        eta 와 rise 는 같은 진폭 A 와 위상을 쓴다 (sin, −ω cos). 따로 구하면 보간·위상 계산을 두 번 한다.
        """
        x, y = np.broadcast_arrays(np.asarray(x, float), np.asarray(0.0 if y is None else y, float))
        if self._amp is None or not 0 < x.size <= POINTS_MAX:
            return None
        xf, yf = x.ravel(), y.ravel()
        hit = self._grid_index(xf, yf)
        if hit is None:
            return None
        i, j, (w00, w10, w01, w11) = hit
        gain = self._grid_gain(xf, yf)
        eta = np.zeros(xf.size) if want[0] else None
        rise = np.zeros(xf.size) if want[1] else None
        for G, active, kx, ky, w, ph in self._grp:
            if not active[j, i].any():          # 예: 배에서 먼 돌섬 반사
                continue
            A = (G[:, j, i] * w00 + G[:, j, i + 1] * w10 + G[:, j + 1, i] * w01
                 + G[:, j + 1, i + 1] * w11) * gain
            phase = kx[:, None] * xf + ky[:, None] * yf - (w * t - ph)[:, None]
            if want[0]:
                eta += (A * np.sin(phase)).sum(0)
            if want[1]:
                rise += ((A * -w[:, None]) * np.cos(phase)).sum(0)
        return tuple(None if v is None else v.reshape(x.shape) for v in (eta, rise))

    def _sum(self, x, t, y, deriv):
        x, y = np.broadcast_arrays(np.asarray(x, float), np.asarray(0.0 if y is None else y, float))
        both = self._grid_both(x, t, y, want=(not deriv, deriv))
        if both is not None:
            return both[1] if deriv else both[0]
        if x.size <= POINTS_MAX:
            return super()._sum(x, t, y, deriv)
        # 큰 격자 (수면 메시): 벽 반사처럼 국소적인 그룹은 진폭이 ~0 인 점을 건너뛴다
        out = np.zeros(x.size)
        cache = self.__dict__.setdefault('_active', {})
        for gi, (window, a, kx, ky, w, ph, _) in enumerate(self.groups):
            key = (gi, x.shape, float(x.flat[0]), float(x.flat[-1]), float(y.flat[0]), float(y.flat[-1]))
            hit = cache.get(key)
            if hit is None:
                A = super()._static(gi, x, y).reshape(len(a), -1)
                idx = np.nonzero(A.max(axis=0) > ACTIVE_MIN)[0] if window is not None else slice(None)
                if len(cache) > 64:
                    cache.clear()
                hit = cache[key] = (idx, np.ascontiguousarray(A[:, idx]), x.ravel()[idx], y.ravel()[idx])
            idx, A, xs, ys = hit
            phase = kx[:, None] * xs + ky[:, None] * ys - (w * t - ph)[:, None]
            if deriv:
                out[idx] += np.einsum('ij,ij->j', A * (-w)[:, None], np.cos(phase))
            else:
                out[idx] += np.einsum('ij,ij->j', A, np.sin(phase))
        return out.reshape(x.shape)

    # 재사용 아래의 실제 계산. 바위 주변 얕은 물 계산(swe_rock.SweSea)이 이 둘을 바꿔 끼운다
    def _eta_now(self, x, y, t):
        return Sea.eta(self, x, y, t)

    def _rise_now(self, x, y, t):
        return Sea.rise(self, x, y, t)

    def _eta_rise_now(self, x, y, t):
        """(eta, rise) 를 같이. 재사용 기록에 둘 다 필요하다 (물리 스텝마다 부력 복셀 수천 점)."""
        both = self._grid_both(x, t, y)
        if both is not None:
            return both
        return self._eta_now(x, y, t), self._rise_now(x, y, t)

    def rise(self, x, y, t):
        return self._rise_now(x, y, t)

    def eta(self, x, y, t):
        x, y = np.broadcast_arrays(np.asarray(x, float), np.asarray(y, float))
        n = x.size
        if not self.reuse or n == 0 or n > POINTS_MAX:
            return self._eta_now(x, y, t)
        local = self.__dict__.get('_tls')
        if local is None:
            local = self.__dict__.setdefault('_tls', threading.local())
        slots = getattr(local, 'slots', None)
        if slots is None:
            slots = local.slots = {}
        t = float(t)
        factor = getattr(self, '_factor', 1.0)
        entries = slots.setdefault(n, [])
        for t0, f0, x0, y0, eta0, rate0 in entries:
            if (f0 == factor and 0.0 <= t - t0 < REUSE_DT and x0.shape == x.shape
                    and np.abs(x - x0).max() < REUSE_DX and np.abs(y - y0).max() < REUSE_DX):
                return eta0 + rate0 * (t - t0)
        eta0, rate0 = self._eta_rise_now(x, y, t)
        eta0 = np.asarray(eta0, float).reshape(x.shape)
        rate0 = np.asarray(rate0, float).reshape(x.shape)
        entries.insert(0, (t, factor, x.copy(), y.copy(), eta0, rate0))
        del entries[REUSE_SLOTS:]
        return eta0
