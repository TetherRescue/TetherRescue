"""하나개 해변 물 모양 (화면 전용): 얕을수록 모래가 비치는 물, 레이스 거품.

tools/my_lab/beach_fx.py BeachFX 를 본 시뮬 하나개에 맞춰 옮겼다 (2026-12-03). 참고 사진: 모래 해변의 물 오르내림.
  - 얕을수록 모래가 비친다 (모래 → 청록 → 바다),
  - 물이 올라오는 앞자락에 흰 레이스 거품 띠, 물이 빠지면 레이스 줄이 남는다.
실험실의 젖은 모래 (방금 잠겼던 모래가 몇 초 동안 어두움) 는 넣지 않았다 (2026-12-03 결정, 화면 비용 줄이기).

MuJoCo 는 형상마다 한 색이라 셰이더 없이 이렇게 한다:
  1. 해변 띠에 더 촘촘한 메시를 깔아 0.5 m 바다 메시 대신 그린다. 꼭짓점마다 텍스처 좌표 u 를 수심으로 정하고,
     텍스처는 색 띠 (마른 모래 | 물가 | 얕은 물 … 깊은 바다) → 색이 수심을 따른다. 마른 곳은 모래 위 4 mm 의
     모래 색 껍질 (구멍이 없어 모래 위에 경계가 보이지 않는다).
  2. 레이스 거품 = 무늬 텍스처를 입힌 납작한 판. 매 프레임 물 앞자락을 따라 놓고, 지나간 자리에 잠깐 남긴다.
해변 띠는 해안선(splash_fx.shore_x) 기준 SWASH_BAND 만큼 (실험실 x −9 ~ 4 m 와 같은 폭).
메시 간격: 바다↔모래 방향(x) 0.25 m (수심에 따른 색), 해안 따라(y) 0.5 m. 앞자락 굴곡은 파장(약 25 m) 크기라
y 를 0.5 m 로 해도 렌더에서 차이가 거의 없었고, 갱신 시간은 6.4 → 2.6 ms/프레임 (2026-12-03 비교).
"""

import math
import time

import mujoco
import numpy as np

from sim import config
from sim.world import sea_textures
from sim.world import splash_fx as fx_mod

MESH_NAME = 'hanagae_swash'
SWASH_BAND = (-9.0, 4.0)  # 해안선 기준 해변 물결 메시가 덮는 띠 [m]
SWASH_STEP_X = 0.25       # 바다↔모래 방향 간격 [m]
SWASH_STEP_Y = 0.5        # 해안 따라 간격 [m]
DEPTH_FULL = 0.6          # 이 수심에서 색이 바다 색에 닿는다 [m]
DRY_LIFT = 0.004          # 마른 곳: 모래 색 껍질을 모래 위로 [m]
U_WET = sea_textures.U_WET   # 텍스처 u: 0 = 마른 모래, [U_WET, 1] = 물 0 → DEPTH_FULL
U_DRY = 0.004             # 마른 모래 u (텍스처 끝을 피한다: 선형 보간이 u=0 을 u=1 (바다) 쪽으로 감쌌다)

LACE_ROW_EVERY = 2        # 해변 물결 메시 2줄마다 거품 자리 하나 (해안 따라 1.0 m)
LACE_RANGE = 28.0         # 카메라에서 이보다 먼 자리는 건너뛴다 [m]
LACE_VIEW_COS = 0.35      # 보는 방향에서 약 70° 밖은 건너뛴다 (화면 밖)
LACE_TRAIL_DT = (0.25, 0.45)   # 한 자리에서 남기는 거품 간격 [s]
LACE_TRAIL_LIFE = (1.6, 3.2)   # [s]
MAX_LACE = 120            # 동시에 남아 있는 거품 수
LACE_LIFT = 0.012         # 보이는 수면 위 [m] (판은 수면 기울기에도 맞춘다)


class BeachFX:
    """세계 부품 (build/bind) + 프레임마다 메시 갱신 (update) + 레이스 거품 그리기 (draw)."""

    REQUIRES = {}

    def __init__(self, fx, *, half_y, seed=0):
        self.fx = fx                      # SplashFX: 오름 높이, 모래 높이, 해안선
        self.half_y = half_y
        self.rng = np.random.default_rng(seed + 7)
        self.x0, self.x1 = fx.shore_x + SWASH_BAND[0], fx.shore_x + SWASH_BAND[1]
        x = np.arange(self.x0, self.x1 + 1e-9, SWASH_STEP_X)
        y = np.arange(-half_y, half_y + 1e-9, SWASH_STEP_Y)
        self.X, self.Y = np.meshgrid(x, y)
        self.ground = fx.terrain_z(self.X)
        self.t_last = None
        self.mesh = None
        self.shown = self.ground.copy()                  # 거품을 얹을 면 (물 또는 모래)
        self.slope = np.gradient(self.shown, SWASH_STEP_Y, SWASH_STEP_X)
        self.front = np.full(len(y), np.nan)             # 줄마다 물 앞자락 x
        self.front_prev = self.front.copy()
        self.stations = np.arange(0, len(y), LACE_ROW_EVERY)
        self.next_trail = np.zeros(len(self.stations))
        self.trail = np.zeros((0, 7))                    # x y 시작 수명 크기 방향 그림
        self.mat = {}
        self.ms = 0.0
        self.ms_draw = 0.0

    # ── 세계 부품 ─────────────────────────────────────────────
    def build(self, spec):
        mats = sea_textures.add_textures(spec, sea_textures.BEACH_NAMES)
        # 맨 geom (모래) 과 같은 조명: 마른 모래 색이 모래와 똑같이 보이게
        mats['beach_ramp'].specular, mats['beach_ramp'].shininess, mats['beach_ramp'].reflectance = 0.5, 0.5, 0.0
        ny, nx = self.X.shape
        verts = np.stack([self.X, self.Y, self.ground - 0.05 + 0.01 * np.sin(self.X)], -1).reshape(-1, 3)
        idx = np.arange(nx * ny).reshape(ny, nx)
        a, b, c, d = idx[:-1, :-1], idx[:-1, 1:], idx[1:, 1:], idx[1:, :-1]
        faces = np.concatenate([np.stack([a, b, c], -1).reshape(-1, 3), np.stack([a, c, d], -1).reshape(-1, 3)])
        tex = np.zeros((nx * ny, 2))
        tex[:, 1] = 0.5
        spec.add_mesh(name=MESH_NAME, uservert=verts.ravel().tolist(), userface=faces.ravel().tolist(),
                      usertexcoord=tex.ravel().tolist(), inertia=mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL)
        spec.worldbody.add_geom(name=MESH_NAME, type=mujoco.mjtGeom.mjGEOM_MESH, meshname=MESH_NAME,
                                material='beach_ramp', rgba=(1, 1, 1, 1), contype=0, conaffinity=0,
                                group=config.Groups.VISUAL)

    def bind(self, model):
        for name in sea_textures.BEACH_NAMES:
            self.mat[name] = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_MATERIAL, name)
            assert self.mat[name] >= 0, name
        mesh_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_MESH, MESH_NAME)
        geom_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, MESH_NAME)
        assert mesh_id >= 0 and geom_id >= 0
        n = self.X.size
        # 꼭짓점 i ↔ 법선 i ↔ 텍스처 좌표 i (셋을 같은 순서로 덮어쓴다)
        assert model.mesh_vertnum[mesh_id] == n and model.mesh_normalnum[mesh_id] == n
        assert model.mesh_texcoordnum[mesh_id] == n
        rot = np.zeros(9)
        mujoco.mju_quat2Mat(rot, model.geom_quat[geom_id])
        self.mesh = (int(mesh_id), model.mesh_vertadr[mesh_id], model.mesh_normaladr[mesh_id],
                     model.mesh_texcoordadr[mesh_id], rot.reshape(3, 3), model.geom_pos[geom_id].copy())

    def add_forces(self, model, data, acc):
        pass

    # ── 프레임마다 (수면 메시와 같이) ─────────────────────────
    def update(self, model, eta_grid, t):
        """eta_grid(x, y) → 바다 높이 (이번 프레임 바다 메시 위 보간값). 해변 물결 메시 번호를 돌려준다."""
        t0 = time.perf_counter()
        fx = self.fx
        X, Y, ground = self.X, self.Y, self.ground
        eta = eta_grid(X, Y)
        water = fx.swash_water(X, Y, eta, t)          # 바다 높이를 오름 높이로 섞은 물 높이
        depth = water - ground
        wet = depth > fx_mod.SWASH_MIN
        on_sand = X > fx.shore_x
        # 모래 위에서는 바다와 이어진 물만 그린다. 재생한 오름 높이가 위쪽 모래에 남아 있는데 아래쪽은 이미
        # 말랐으면, 계단 윤곽의 평평한 웅덩이가 생겼다 (렌더 2026-11-28). 그런 곳은 젖은 모래로 보인다.
        connected = np.cumprod(wet | ~on_sand, axis=1).astype(bool)
        wet &= connected
        z_water = np.where(on_sand, ground + np.minimum(depth, fx_mod.SWASH_MAX), water)
        if self.t_last is not None and t < self.t_last:   # 시간이 되돌아감 (처음부터): 남은 거품 지움
            self.trail = np.zeros((0, 7))
            self.next_trail[:] = 0.0
        self.t_last = t
        # 마른 곳은 모래 색 껍질 (구멍 없음): 모래 위에 경계가 보이지 않는다
        z = np.where(wet, z_water, ground + DRY_LIFT)
        # 색은 DEPTH_FULL 에서 기울기 0 으로 시작: 갑자기 시작하는 색 변화는 물 위에 선으로 보였다 (2026-11-28)
        f = 1 - (1 - np.clip(depth / DEPTH_FULL, 0, 1)) ** 2.2
        u = np.clip(np.where(wet, U_WET + (1 - U_WET) * f, U_DRY), U_DRY, 1 - U_DRY)
        dz_dy, dz_dx = np.gradient(z, SWASH_STEP_Y, SWASH_STEP_X)
        normals = np.stack([-dz_dx, -dz_dy, np.ones_like(z)], -1).reshape(-1, 3)
        normals /= np.linalg.norm(normals, axis=1, keepdims=True)
        mesh_id, vadr, nadr, tadr, rot, pos = self.mesh
        verts = np.stack([X, Y, z], -1).reshape(-1, 3)
        n = len(verts)
        model.mesh_vert[vadr:vadr + n] = (verts - pos) @ rot
        model.mesh_normal[nadr:nadr + n] = normals @ rot
        model.mesh_texcoord[tadr:tadr + n, 0] = u.ravel()
        model.mesh_texcoord[tadr:tadr + n, 1] = 0.5
        # 줄마다 앞자락: 바다와 이어진 물의 마지막 젖은 꼭짓점 (바다 쪽부터 센다)
        last = np.cumprod(wet, axis=1).sum(axis=1) - 1
        rows = np.arange(len(last))
        ok = (last >= 0) & (last < X.shape[1] - 1)
        front = np.full(len(last), np.nan)
        # 칸 안: 마지막 젖은 꼭짓점과 첫 마른 꼭짓점 사이에서 수심이 SWASH_MIN 을 지나는 곳
        i = np.clip(last, 0, X.shape[1] - 2)
        d0, d1 = depth[rows, i], depth[rows, i + 1]
        frac = np.clip((d0 - fx_mod.SWASH_MIN) / np.maximum(d0 - d1, 1e-6), 0, 1)
        front[ok] = X[rows[ok], i[ok]] + frac[ok] * SWASH_STEP_X
        self.front_prev, self.front = self.front, front
        self.shown = np.maximum(z, ground + DRY_LIFT)
        self.slope = np.gradient(self.shown, SWASH_STEP_Y, SWASH_STEP_X)   # (d/dy, d/dx): 거품 판 기울이기
        self.ms = 1000 * (time.perf_counter() - t0)
        return mesh_id

    def shown_at(self, x, y, grid=None):
        """해변 물결 메시가 보여 주는 높이 (물 또는 모래) 보간값."""
        u = np.clip((x - self.x0) / SWASH_STEP_X, 0, self.X.shape[1] - 1.001)
        v = np.clip((y + self.half_y) / SWASH_STEP_Y, 0, self.X.shape[0] - 1.001)
        i, j = u.astype(int), v.astype(int)
        fu, fv = u - i, v - j
        S = self.shown if grid is None else grid
        return (S[j, i] * (1 - fu) * (1 - fv) + S[j, i + 1] * fu * (1 - fv)
                + S[j + 1, i] * (1 - fu) * fv + S[j + 1, i + 1] * fu * fv)

    def _frames(self, x, y, yaw):
        """보이는 면에 누운 회전 (행 우선 9개씩), 면 법선 둘레로 yaw 만큼 돌림."""
        sy, sx = self.slope
        gx, gy = self.shown_at(x, y, sx), self.shown_at(x, y, sy)
        n = np.stack([-gx, -gy, np.ones_like(gx)], -1)
        n /= np.linalg.norm(n, axis=1, keepdims=True)
        a = np.stack([np.cos(yaw), np.sin(yaw), np.zeros_like(yaw)], -1)
        a -= (a * n).sum(1, keepdims=True) * n
        a /= np.linalg.norm(a, axis=1, keepdims=True)
        b = np.cross(n, a)
        return np.stack([a, b, n], -1).reshape(-1, 9)   # 열 = 국소 x, y, z

    # ── 프레임마다: 레이스 거품 ──────────────────────────────
    def _visible(self, x, y, z, cam_pos, cam_fwd):
        d = np.stack([x - cam_pos[0], y - cam_pos[1], z - cam_pos[2]], -1)
        dist = np.linalg.norm(d, axis=-1)
        ok = np.hypot(d[..., 0], d[..., 1]) < LACE_RANGE
        if cam_fwd is not None:
            ok &= (d @ np.asarray(cam_fwd, float)) > LACE_VIEW_COS * np.maximum(dist, 1e-6)
        return ok

    def draw(self, scene, t, cam_pos, cam_fwd=None):
        t0 = time.perf_counter()
        t = float(t)
        U = self.rng.uniform
        front = self.front
        ys = self.Y[self.stations, 0]
        fx_st = front[self.stations]
        near = np.isfinite(fx_st)
        near[near] = self._visible(fx_st[near], ys[near], np.zeros(near.sum()), cam_pos, cam_fwd)
        # 지나간 자리: 앞자락에 가끔 거품을 떨어뜨린다. 그 자리에 머물며 옅어진다
        if len(self.trail):
            self.trail = self.trail[t - self.trail[:, 2] < self.trail[:, 3]]
        due = np.nonzero(near & (t >= self.next_trail))[0]
        if len(due):
            k = len(due)
            rows = np.column_stack([fx_st[due] - U(0.0, 0.5, k), ys[due] + U(-.35, .35, k), np.full(k, t),
                                    U(*LACE_TRAIL_LIFE, k), U(0.45, 0.8, k), U(0, 2 * math.pi, k),
                                    self.rng.integers(0, 3, k)])
            self.trail = np.vstack([self.trail, rows])[-MAX_LACE:]
            self.next_trail[due] = t + U(*LACE_TRAIL_DT, k)
        g = scene.ngeom

        def add(x, y, z, hx, hy, mat9, alpha, tex):
            nonlocal g
            if g >= scene.maxgeom:
                return
            geom = scene.geoms[g]
            mujoco.mjv_initGeom(geom, mujoco.mjtGeom.mjGEOM_BOX, np.array([hx, hy, 0.0005]),
                                np.array([x, y, z]), mat9, np.array([1, 1, 1, min(alpha, 0.99)], np.float32))
            geom.category = int(mujoco.mjtCatBit.mjCAT_DECOR)
            geom.emission, geom.specular, geom.shininess, geom.reflectance = 0.55, 0.0, 0.0, 0.0
            geom.matid = self.mat[f'beach_lace{int(tex)}']
            g += 1

        if len(self.trail):
            T = self.trail
            age = (t - T[:, 2]) / T[:, 3]
            alpha = np.clip((t - T[:, 2]) / 0.2, 0, 1) * (1 - age) ** 1.3 * 0.9
            z = self.shown_at(T[:, 0], T[:, 1]) + LACE_LIFT
            size = T[:, 4] * (1 + 0.25 * age)            # 물이 빠지며 거품이 얇게 퍼진다
            R = self._frames(T[:, 0], T[:, 1], T[:, 5])
            show = self._visible(T[:, 0], T[:, 1], z, cam_pos, cam_fwd) & (alpha > 0.03)
            for k in np.nonzero(show)[0]:
                add(T[k, 0], T[k, 1], z[k], size[k], size[k] * 0.8, R[k], alpha[k], T[k, 6])
        # 앞자락: 앞자락 바로 위 레이스 띠, 물이 올라오는 중이면 더 넓게
        idx = np.nonzero(near)[0]
        if len(idx):
            x = fx_st[idx]
            run = np.nan_to_num(x - self.front_prev[self.stations][idx], nan=0.0)
            xs = x - 0.15
            z = self.shown_at(xs, ys[idx]) + LACE_LIFT + 0.002
            R = self._frames(xs, ys[idx], 0.15 * np.sin(idx * 1.7))
            for k, s in enumerate(idx):
                w = 0.35 + np.clip(run[k] * 8, 0, 0.35)
                add(xs[k], ys[s], z[k], w, LACE_ROW_EVERY * SWASH_STEP_Y * 0.75, R[k], 0.95, s % 3)
        scene.ngeom = g
        self.ms_draw = 1000 * (time.perf_counter() - t0)
