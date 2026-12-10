"""바위 주변 얕은 물 계산 (화면 + 부력). tools/my_lab/swe_rock.py 를 옮겼다 (2026-12-03).

왜: 해석식 바다(Sea)는 바위를 흉내만 낸다 (반사 창 + 그늘 + 메시 타고 오름). 여기서는 바위 둘레 물을 직접
계산한다: 파도가 바위 앞에 쌓이고, 마루가 바위보다 높으면 넘쳐 흐르고, 뒤로 흘러내리며 뒤쪽이 잔잔해진다.
바위에 맞춘 값은 없다.

방법: LISFLOOD-ACC 국소 관성 얕은 물 (Bates et al. 2010, J. Hydrol. 387) + de Almeida et al. 2012 (WRR 48) 의
θ 가중 유량, Manning 마찰. 엇갈린 격자: 수심 h 는 칸 가운데, 단위 폭 유량 qx / qy 는 칸 면.
젖음·마름은 면의 흐름 깊이 max(eta) − max(bed) 로 정해져 바위 꼭대기를 넘는 물도 따로 다룰 필요가 없다.
한계: 깊이 평균 (말리는 쇄파·공중의 물은 없음 → 물보라 조각이 맡는다), 파속 sqrt(g h) (전체 분산 대신이라
짧은 성분이 조금 빠르다).

경계: 가장자리 SPONGE 띠에서 수위·유량을 들어오는 바다 (바위 없는 같은 Sea) 로 당긴다 → 파도가 들어오고,
바위 반사파는 되튀지 않고 나간다.
"""

import math
import time

import mujoco
import numpy as np

from sim.water.sea import FastSea, Sea

G = 9.81
DX = 0.25          # [m] 칸 크기
SPONGE = 2.0       # [m] 가장자리 당김 띠
BLEND = 4.0        # [m] 질의(수면 메시·부력) 값이 해석식 바다 → 계산 결과로 바뀌는 띠
CFL = 0.7          # dt = CFL * dx / (sqrt(g h_max) + 1 m/s)
DT_MAX = 0.04      # [s]
THETA = 0.7        # 유량 평활 (1 = 없음). 1 보다 작으면 양해법의 바둑판 모드를 줄인다
MANNING = 0.015    # [s/m^(1/3)] 바닥 마찰 (매끈한 모래·바위)
WET = 1e-3         # [m] 이보다 얕은 면은 흐르지 않는다
SAMPLE_WET = 0.01  # [m] 질의할 때 이보다 얕은 칸은 "마름"
BREAK_GAMMA = 0.55  # 정수면 위 마루 > 이 값 x 정수 깊이 → 그곳에서 파도가 부서진다
BREAK_TAU = 0.4    # [s] 부서지는 칸의 유량 감쇠 시간 (에너지 손실, 질량은 그대로)


def ellipsoid_top(center, size, quat, x, y):
    """(돌린) 타원체의 (x, y) 위 가장 높은 z. 수직선이 비켜 가면 −inf."""
    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, np.asarray(quat, float))
    R = R.reshape(3, 3)
    r = np.asarray(size, float)
    x, y = np.asarray(x, float), np.asarray(y, float)
    p0 = np.stack([x - center[0], y - center[1], np.full_like(x, -center[2])], axis=-1)
    q0 = p0 @ R / r                  # 국소·크기 맞춤: q = Rᵀ (p − c) / r (행 벡터)
    d = R[2, :] / r                  # d q / d z
    a = float(d @ d)
    b = 2.0 * (q0 @ d)
    c = np.einsum('...i,...i->...', q0, q0) - 1.0
    disc = b * b - 4 * a * c
    top = (-b + np.sqrt(np.maximum(disc, 0.0))) / (2 * a)
    return np.where(disc >= 0, top + 0.0, -np.inf)


class RockSWE:
    """[x0, x1] x [y0, y1] 의 얕은 물.

    bed(x, y) → z. target(x, y, t) → (eta, ex, ey): 들어오는 수위와 같은 파도를 진행 방향으로 가중한 값
    (Σ a sin(th) k/|k|). 들어오는 유량 q = sqrt(g h) * (ex, ey): 이 계산에서 파도가 실제로 가는 속도.
    해석식 ω/k (Tp 4 s 깊은 물 6.2 m/s, 1.9 m 에서 sqrt(g h) = 4.3 m/s) 를 쓰면 물을 너무 많이 밀어 넣어
    상자 안 파도가 커졌다 (바위 없는 상자 가운데 Hs 1.97 m, 가장자리 Hs 1.0, 실험실 측정).
    """

    def __init__(self, bounds, bed, target, surface=0.0, dx=DX):
        x0, x1, y0, y1 = bounds
        self.bounds, self.dx, self.surface = bounds, dx, surface
        self.nx, self.ny = int(round((x1 - x0) / dx)), int(round((y1 - y0) / dx))
        self.xc = x0 + (np.arange(self.nx) + 0.5) * dx
        self.yc = y0 + (np.arange(self.ny) + 0.5) * dx
        X, Y = np.meshgrid(self.xc, self.yc)
        self.X, self.Y = X, Y
        self.b = bed(X, Y)
        self.still = np.maximum(surface - self.b, 0.0)   # 정수 깊이 (바위 위 0)
        self.target = target
        # 당김 가중치: 가장자리 1, 안쪽 SPONGE 에서 0
        d = np.minimum.reduce([X - x0, x1 - X, Y - y0, y1 - Y])
        self.w = np.clip(1.0 - (d - 0.5 * dx) / SPONGE, 0.0, 1.0) ** 2
        band = self.w > 0
        grow = band.copy()                       # 한 칸 더: 띠의 모든 면이 양쪽 칸을 갖게
        grow[1:, :] |= band[:-1, :]
        grow[:-1, :] |= band[1:, :]
        grow[:, 1:] |= band[:, :-1]
        grow[:, :-1] |= band[:, 1:]
        self.band_idx = np.nonzero(grow.ravel())[0]
        self._c_band = np.sqrt(G * np.maximum(self.still.ravel()[self.band_idx], 0.05))
        pad = np.pad(self.w, 1, mode='edge')
        self.wfx = np.maximum(pad[1:-1, :-1], pad[1:-1, 1:])   # (ny, nx+1)
        self.wfy = np.maximum(pad[:-1, 1:-1], pad[1:, 1:-1])   # (ny+1, nx)
        self.t = None
        self.steps = 0
        self.ms = 0.0

    # ── 상태 ──────────────────────────────────────────────────
    def reset(self, t):
        """어디서나 들어오는 바다로 시작 ("잔잔한 상자" 를 파도가 먼저 채울 필요 없게)."""
        eta, ex, ey = self.target(self.X.ravel(), self.Y.ravel(), t)
        eta, ex, ey = (v.reshape(self.X.shape) for v in (eta, ex, ey))
        c = np.sqrt(G * np.maximum(self.still, 0.05))
        qx, qy = c * ex, c * ey
        self.h = np.maximum(eta - self.b, 0.0)
        dry = self.h <= WET
        qx, qy = np.where(dry, 0.0, qx), np.where(dry, 0.0, qy)
        self.qx = np.zeros((self.ny, self.nx + 1))
        self.qy = np.zeros((self.ny + 1, self.nx))
        self.qx[:, 1:-1] = 0.5 * (qx[:, :-1] + qx[:, 1:])
        self.qy[1:-1, :] = 0.5 * (qy[:-1, :] + qy[1:, :])
        self.rate = np.zeros_like(self.h)
        self.breaking = np.zeros(self.h.shape, bool)
        self.level = self._level(self.h)
        self.t = float(t)

    def _level(self, h):
        """질의용 수위: 젖은 곳 eta, 마른 곳 NaN (마른 바위가 파도를 들어 올리지 않게)."""
        return np.where(h > SAMPLE_WET, self.b + h, np.nan)

    def _targets(self, t):
        n = self.X.size
        eta, qx, qy = (np.zeros(n) for _ in range(3))
        i = self.band_idx
        eta[i], ex, ey = self.target(self.X.ravel()[i], self.Y.ravel()[i], t)
        c = self._c_band
        qx[i], qy[i] = c * ex, c * ey
        eta, qx, qy = (v.reshape(self.X.shape) for v in (eta, qx, qy))
        pad_x, pad_y = np.pad(qx, ((0, 0), (1, 1)), mode='edge'), np.pad(qy, ((1, 1), (0, 0)), mode='edge')
        return eta, 0.5 * (pad_x[:, :-1] + pad_x[:, 1:]), 0.5 * (pad_y[:-1, :] + pad_y[1:, :])

    def advance(self, t):
        """시각 t 까지 물을 진행한다 (물리 스텝마다 부른다. 대개 아무 일도 안 한다)."""
        # self.t 는 t 보다 한 스텝 앞설 수 있다. 진짜로 되돌아갔을 때만 (처음부터) 상자를 다시 시작한다
        if self.t is None or t < self.t - 2 * DT_MAX:
            self.reset(t)
            return
        t0 = time.perf_counter()
        while self.t < t - 1e-9:
            dt = min(CFL * self.dx / (math.sqrt(G * max(float(self.h.max()), 0.05)) + 1.0), DT_MAX)
            if self.t + dt > t + DT_MAX:          # 부르는 쪽보다 한 스텝 넘게 앞서지 않는다
                break
            self._step(dt, self.t + dt)
            self.t += dt
            self.steps += 1
        self.ms = 1000 * (time.perf_counter() - t0)

    def _face_flux(self, q, eta_l, eta_r, b_l, b_r, q_prev, q_next, dt):
        hf = np.maximum(eta_l, eta_r) - np.maximum(b_l, b_r)
        slope = (eta_r - eta_l) / self.dx
        q_s = THETA * q + 0.5 * (1.0 - THETA) * (q_prev + q_next)
        hs = np.maximum(hf, WET)
        out = (q_s - G * hs * dt * slope) / (1.0 + G * dt * MANNING ** 2 * np.abs(q) / hs ** (7.0 / 3.0))
        return np.where(hf > WET, out, 0.0)

    def _step(self, dt, t_new):
        h, b, dx = self.h, self.b, self.dx
        eta = b + h
        qx, qy = self.qx, self.qy
        nqx, nqy = np.zeros_like(qx), np.zeros_like(qy)
        # 안쪽 면 (θ 용 이웃 유량: 가장자리 면은 자기 자신)
        pqx = np.pad(qx, ((0, 0), (1, 1)), mode='edge')
        nqx[:, 1:-1] = self._face_flux(qx[:, 1:-1], eta[:, :-1], eta[:, 1:], b[:, :-1], b[:, 1:],
                                       pqx[:, 1:-3], pqx[:, 3:-1], dt)
        pqy = np.pad(qy, ((1, 1), (0, 0)), mode='edge')
        nqy[1:-1, :] = self._face_flux(qy[1:-1, :], eta[:-1, :], eta[1:, :], b[:-1, :], b[1:, :],
                                       pqy[1:-3, :], pqy[3:-1, :], dt)
        # 수심이 정하는 쇄파 (얕은 물 방정식은 스스로 부서지지 않아, 얕아지는 바닥에서 파도가 계속 커졌다:
        # 먼바다 Hs 1.0 에 수심 1.2 m 에서 Hs 1.97 m, 실험실 측정)
        brk = (eta - self.surface > BREAK_GAMMA * self.still) & (self.still > 0)
        if brk.any():
            damp = 1.0 / (1.0 + dt / BREAK_TAU)
            bx = np.pad(brk, ((0, 0), (1, 1)))
            by = np.pad(brk, ((1, 1), (0, 0)))
            nqx *= np.where(bx[:, :-1] | bx[:, 1:], damp, 1.0)
            nqy *= np.where(by[:-1, :] | by[1:, :], damp, 1.0)
        self.breaking = brk
        # 당김: 유량·수위를 들어오는 바다로 (가장자리 면 = 완전히 정해짐)
        eta_t, qx_t, qy_t = self._targets(t_new)
        nqx += self.wfx * (qx_t - nqx)
        nqy += self.wfy * (qy_t - nqy)
        # 어느 칸도 가진 물보다 많이 내보내지 않는다 (마르는 바위·모래에서 h ≥ 0)
        out = (np.maximum(nqx[:, 1:], 0) + np.maximum(-nqx[:, :-1], 0)
               + np.maximum(nqy[1:, :], 0) + np.maximum(-nqy[:-1, :], 0)) * dt / dx
        f = np.where(out > h, h / np.maximum(out, 1e-12), 1.0)
        fx = np.pad(f, ((0, 0), (1, 1)), constant_values=1.0)
        fy = np.pad(f, ((1, 1), (0, 0)), constant_values=1.0)
        nqx *= np.where(nqx > 0, fx[:, :-1], fx[:, 1:])
        nqy *= np.where(nqy > 0, fy[:-1, :], fy[1:, :])
        h_new = h + dt / dx * (nqx[:, :-1] - nqx[:, 1:] + nqy[:-1, :] - nqy[1:, :])
        h_new = np.maximum(h_new, 0.0)
        h_new += self.w * (np.maximum(eta_t - b, 0.0) - h_new)
        self.qx, self.qy = nqx, nqy
        self.rate = (h_new - h) / dt
        self.h = h_new                         # 제자리에서 고치지 않고 바꿔 끼운다 (화면이 읽는 중일 수 있다)
        self.level = self._level(h_new)

    # ── 질의 ──────────────────────────────────────────────────
    def contains(self, x, y):
        x0, x1, y0, y1 = self.bounds
        h = 0.5 * self.dx
        return (x >= x0 + h) & (x <= x1 - h) & (y >= y0 + h) & (y <= y1 - h)

    def _corners(self, x, y):
        u = np.clip((x - self.xc[0]) / self.dx, 0, self.nx - 1.001)
        v = np.clip((y - self.yc[0]) / self.dx, 0, self.ny - 1.001)
        i, j = u.astype(int), v.astype(int)
        fu, fv = u - i, v - j
        return i, j, ((1 - fu) * (1 - fv), fu * (1 - fv), (1 - fu) * fv, fu * fv)

    def sample(self, x, y):
        """(x, y) 수위: 젖은 모서리만으로 보간, 모두 마르면 바닥 (바위 면)."""
        level, b = self.level, self.b
        i, j, w = self._corners(x, y)
        idx = ((j, i), (j, i + 1), (j + 1, i), (j + 1, i + 1))
        num, den, bed = 0.0, 0.0, 0.0
        for (jj, ii), wk in zip(idx, w):
            lv = level[jj, ii]
            wet = ~np.isnan(lv)
            num = num + np.where(wet, wk * np.nan_to_num(lv), 0.0)
            den = den + np.where(wet, wk, 0.0)
            bed = bed + wk * b[jj, ii]
        return np.where(den > 1e-6, num / np.maximum(den, 1e-6), bed)

    def sample_rate(self, x, y):
        i, j, (w00, w10, w01, w11) = self._corners(x, y)
        r = self.rate
        return r[j, i] * w00 + r[j, i + 1] * w10 + r[j + 1, i] * w01 + r[j + 1, i + 1] * w11

    def sample_weight(self, x, y):
        """질의 때 해석식 바다의 가중치: 상자 가장자리 1, BLEND 보다 안쪽 0.

        일부러 SPONGE 보다 넓다 (실험실 측정 2026-12-01, 30 s, Hs 1.0): 당김 띠 안에서는 해석식 바다와 ~1 cm 로
        맞지만, 바로 안쪽 (1.5 → 3 m) 에서 0.22 m 까지 벗어난다. 당김 띠에서만 섞으면 그 차이가 1.5 m 띠의
        가파른 턱 = 상자 윤곽으로 보였다. BLEND 에 걸치면 같은 0.22 m 가 약 5 % 기울기로 파도보다 완만하다.
        """
        x0, x1, y0, y1 = self.bounds
        d = np.minimum.reduce([x - x0, x1 - x, y - y0, y1 - y]) - 0.5 * self.dx
        u = np.clip(1.0 - d / BLEND, 0.0, 1.0)
        return u * u * (3.0 - 2.0 * u)          # smoothstep: 섞기 시작·끝에 꺾임 없음

    def wet_fraction(self):
        """정수면 위로 나온 바위 중 지금 FILM 이상 물에 덮인 비율 (넘침 정도 확인용)."""
        if self.t is None:
            return 0.0
        dry = self.b > self.surface + 0.1
        return float(((self.h > 0.02) & dry).sum()) / max(int(dry.sum()), 1)


class SweSea(FastSea):
    """FastSea (바위 반사·그늘 없이 만든 것) + 그 상자 안은 RockSWE.

    상자 안 eta / rise 는 계산 결과라 부력·저항·수면 메시·해변 물결·물보라가 모두 같은 물을 본다.
    상자 밖은 해석식 바다이고, 그것이 당김 띠의 목표이기도 하다.
    advance(t) 는 물리 스텝마다 불러야 한다 (하나개 물 HanagaeWater.add_forces).
    orbital 은 해석식 그대로 (바위 영향 없음).
    """

    swe = None

    def attach_swe(self, bounds, bed, surface=0.0):
        """상자와 바닥(바위 포함)을 붙인다. 벽·그늘·해안·진폭 격자를 다 넣은 뒤, 높이 배율을 바꾸기 전에 부른다."""
        self._tcache = {}
        self._tfactor = getattr(self, '_factor', 1.0)
        if self._tfactor <= 0:
            raise ValueError('파도 배율이 0 이면 얕은 물 상자를 붙일 수 없다 (scaled 전에 부른다).')
        self.swe = RockSWE(bounds, bed, self.incoming, surface=surface)
        # 상자가 쓰는 두 점 묶음 (처음 상태 = 상자 전체, 당김 띠) 의 시간 무관 부분을 지금 (배율 1) 만들어 둔다
        swe = self.swe
        self._amps(swe.X.ravel(), swe.Y.ravel())
        self._amps(swe.X.ravel()[swe.band_idx], swe.Y.ravel()[swe.band_idx])
        return self

    def _amps(self, x, y):
        """이 점들에서 모든 성분의 시간 무관 부분 (성분 수, 점 수) 행렬.

        sin(th0 − w t) = sin(th0) cos(w t) − cos(th0) sin(w t), th0 = kx x + ky y + 위상 → 질의 하나가 출력마다
        작은 행렬·벡터 곱 두 번 (성분·점마다 sin 하나 대신).
        """
        key = (x.size, float(x[0]), float(x[-1]), float(y[0]), float(y[-1]))
        hit = self._tcache.get(key)
        if hit is None:
            rows_s, rows_c, ws = [], [], []
            for gi, (_, _, kx, ky, w, ph, _) in enumerate(self.groups):
                A = np.asarray(Sea._static(self, gi, x, y), float).reshape(len(kx), -1)
                th0 = kx[:, None] * x + ky[:, None] * y + ph[:, None]
                k = np.hypot(kx, ky)
                for scale in (np.ones_like(k), kx / k, ky / k):   # eta, 진행 방향 가중 eta (x, y)
                    rows_s.append(A * np.sin(th0) * scale[:, None])
                    rows_c.append(A * np.cos(th0) * scale[:, None])
                ws.append(w)
            S = [np.vstack(rows_s[j::3]) for j in range(3)]
            C = [np.vstack(rows_c[j::3]) for j in range(3)]
            hit = (np.concatenate(ws), S, C, getattr(self, '_factor', 1.0))
            if len(self._tcache) > 8:
                self._tcache.clear()
            self._tcache[key] = hit
        return hit

    def incoming(self, x, y, t):
        """바위 없는 해석식 바다: (eta, ex, ey). RockSWE 가 (ex, ey) 를 sqrt(g h) 로 유량으로 바꾼다."""
        x, y = np.ravel(x).astype(float), np.ravel(y).astype(float)
        w, S, C, made = self._amps(x, y)
        cw, sw = np.cos(w * t), np.sin(w * t)
        # einsum (@ 아님): 이 작은 곱에서 BLAS 스레드가 약 2.6 ms 들고 계속 돈다 (실험실 측정)
        eta, qx, qy = (np.einsum('i,ij->j', cw, S[j]) - np.einsum('i,ij->j', sw, C[j]) for j in range(3))
        k = getattr(self, '_factor', 1.0) / made if made > 0 else 0.0
        return self.swe.surface + k * eta, k * qx, k * qy

    def advance(self, t):
        if self.swe is not None:
            self.swe.advance(float(t))

    def _split(self, x, y, t, inner, outer):
        x, y = np.broadcast_arrays(np.asarray(x, float), np.asarray(y, float))
        if self.swe is None or self.swe.t is None:
            return outer(x, y, t)
        inside = self.swe.contains(x, y)
        if not inside.any():
            return outer(x, y, t)
        out = np.empty(x.shape)
        xi, yi = x[inside], y[inside]
        value = np.asarray(inner(xi, yi), float).reshape(-1)
        # 가장자리 띠 (BLEND): 해석식 바다 쪽으로 섞어 (가장자리 가중치 1) 상자 가장자리 근처 수면에 가파른 턱이
        # 없게. 없으면 수면 메시에 상자 윤곽이 보였다 (계산은 분산이 없고 마찰·쇄파가 있어 해석식에서 벗어난다).
        weight = self.swe.sample_weight(xi, yi)
        band = weight > 0
        if band.any():
            sea = np.asarray(outer(xi[band], yi[band], t), float).reshape(-1)
            value[band] = (1.0 - weight[band]) * value[band] + weight[band] * sea
        out[inside] = value
        if not inside.all():
            out[~inside] = np.asarray(outer(x[~inside], y[~inside], t), float).reshape(-1)
        return out

    def _eta_rise_now(self, x, y, t):
        """(eta, rise) 를 같이: 상자 밖·가장자리 띠는 해석식 바다를 한 번에, 상자 안은 계산 결과."""
        x, y = np.broadcast_arrays(np.asarray(x, float), np.asarray(y, float))
        swe = self.swe
        if swe is None or swe.t is None:
            return super()._eta_rise_now(x, y, t)
        inside = swe.contains(x, y)
        if not inside.any():
            return super()._eta_rise_now(x, y, t)
        eta, rise = np.empty(x.shape), np.empty(x.shape)
        xi, yi = x[inside], y[inside]
        e_in = np.asarray(swe.sample(xi, yi), float).reshape(-1)
        r_in = np.asarray(swe.sample_rate(xi, yi), float).reshape(-1)
        weight = swe.sample_weight(xi, yi)
        # np.array: 점 하나로 물으면 inside 가 numpy.bool_ 이라 칸 지정이 안 된다 (wake_fx, 2026-12-10 미현)
        need = np.array(~inside)
        need[inside] = weight > 0                        # 해석식이 필요한 점: 상자 밖 + 가장자리 띠
        if need.any():
            e_out, r_out = super()._eta_rise_now(x[need], y[need], t)
            e_out, r_out = np.asarray(e_out, float).reshape(-1), np.asarray(r_out, float).reshape(-1)
            eta[need], rise[need] = e_out, r_out
            band = weight > 0
            wb = weight[band]
            e_in[band] = (1.0 - wb) * e_in[band] + wb * eta[inside][band]
            r_in[band] = (1.0 - wb) * r_in[band] + wb * rise[inside][band]
        eta[inside], rise[inside] = e_in, r_in
        return eta, rise

    # FastSea.eta 가 이 둘을 작은 질의 재사용으로 감싼다
    def _eta_now(self, x, y, t):
        return self._split(x, y, t, self.swe.sample if self.swe else None, super()._eta_now)

    def _rise_now(self, x, y, t):
        return self._split(x, y, t, self.swe.sample_rate if self.swe else None, super()._rise_now)
