"""하나개 크기 불규칙 파도 실험 맵: irregular_lab 환경을 본 시뮬로 옮기면 체감 렉이 얼마인지 보는 도구.

irregular_lab.py --hs 1.0 의 파도·효과를 그대로 쓰되, 맵 크기와 계산 부담을 본 시뮬 하나개에 맞춘다.
sim/ 은 import 만 하고 바꾸지 않는다. irregular_lab.py 도 바꾸지 않는다 (그 모듈 값을 실행 중에만 바꿔 씀).

  irregular_lab 에서 가져온 것 : 불규칙 파도(MySea + 진폭 격자), 바위 주변 얕은 물(SweSea), 물보라(SplashFX),
                                 해변 물색·거품(BeachFX), 둥근 바위, 파도 세기 슬라이더
  본 시뮬 하나개에 맞춘 것      : 바다 260 x 160 m, 모래사장 12 m, 육지 68 m, 바다 깊이 2.2 m (coast_map 값)
                                 바위 = 하나개 돌섬 자리 (REEF_CENTER, x −110 m)
                                 배 = 출항 위치(해안 앞 20 m), 익수자 = 해안에서 200 m (몸 부력 + 허우적)
                                 물놀이 사람들(Bathers), 팀 dt 0.002 s (irregular_lab 은 0.004)
                                 50 m 촘촘한 파도 패치가 배를 따라감 (본 시뮬과 같음, --patch camera 로 바꿈)
  바다 전체 화면용 파도      : 패치 바깥도 2 m 격자로 파도가 보인다 (화면 전용, 물 힘 없음).
                                 부력·물 저항은 원래 배·사람 몸의 점에서만 계산하므로 바깥 바다는 물리와 무관

실행 (저장소 루트, 가상환경 켠 상태):
  python tools/my_lab/hanagae_irregular_lab.py --hs 1.0                 # 본 시뮬로 옮긴 경우 (기본)
  python tools/my_lab/hanagae_irregular_lab.py --hs 1.0 --render gpu    # NVIDIA 그래픽카드로 그림 (WSL)
  python tools/my_lab/hanagae_irregular_lab.py --hs 1.0 --dt 0.004      # irregular_lab 과 같은 물리 간격
  python tools/my_lab/hanagae_irregular_lab.py --no-victim --no-bathers # 사람 부담 빼고 비교
  python tools/my_lab/hanagae_irregular_lab.py --headless 10            # 화면 없이 계산 속도만

렉 읽는 법: 터미널에 2초마다 찍히는 줄
  fps         : 화면 프레임 수 (60 이 목표)
  sim/real    : 시뮬 시간 ÷ 실제 시간. 1.00 = 실시간, 0.50 = 반 속도(슬로모션)
"""

import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(os.path.dirname(HERE))
for path in (REPO_ROOT, HERE):
    if path not in sys.path:
        sys.path.insert(0, path)

import numpy as np  # noqa: E402

import irregular_lab as L  # noqa: E402
from sim import config  # noqa: E402
from sim.world import coast_map as C  # noqa: E402

# ── 본 시뮬 하나개 치수 (sim/world/coast_map.py) ──────────────────────
SEA_WEST = C.SEA_WEST                 # −260 m
HALF_Y = C.SEA_HALF_Y                 # 80 m
BED_SLOPE = 0.1                       # 하나개 모래 경사: 육지 끝 (12, +1.5) → 갯벌 끝 (−25, −2.2) 약 0.1
SEA_DEPTH = -C.REEF_BOTTOM            # 2.2 m. 경사가 이 깊이에 닿으면(x −22 m) 그 서쪽은 평평한 바닥
BEACH_TOP = BED_SLOPE * C.BEACH_WIDTH  # 모래사장 끝 높이 1.2 m (같은 경사)
ROCK_CENTER = C.REEF_CENTER           # 하나개 돌섬 자리 (−110, 0)
VICTIM_XY = C.victim_spawn_position()[:2]   # 해안에서 200 m
BOAT_START = C.water_launch_pose()[0][:2]   # 본 시뮬 출항 위치 (해안 앞 20 m)

# irregular_lab 모듈 값을 하나개 크기로 바꾼다. 그 모듈 함수들이 실행할 때 이 값을 읽는다.
L.SEA_WEST = SEA_WEST
L.HALF_Y = HALF_Y
L.SEA_BOUNDS = (SEA_WEST, 0.0, -HALF_Y, HALF_Y)
L.BED_SLOPE = BED_SLOPE
L.BEACH_WIDTH = C.BEACH_WIDTH
L.BEACH_TOP = BEACH_TOP
L.LAND_WIDTH = C.LAND_EAST - C.BEACH_WIDTH
L.LAND_TOP = C.LAND_TOP
L.ROCK_CENTER = ROCK_CENTER
_swe = L.SWE_BOUNDS                    # 얕은 물 계산 상자: irregular_lab 과 같은 크기, 바위 기준 같은 자리
_rc = (-18.0, -5.0)                    # irregular_lab 원래 바위 자리
L.SWE_BOUNDS = (_swe[0] - _rc[0] + ROCK_CENTER[0], _swe[1] - _rc[0] + ROCK_CENTER[0],
                _swe[2] - _rc[1] + ROCK_CENTER[1], _swe[3] - _rc[1] + ROCK_CENTER[1])
# irregular_lab.run_viewer 는 처음 카메라를 (BOAT_XY + ROCK_CENTER) / 2 에 맞춘다 → 배 위에서 시작하도록 거꾸로 계산
L.BOAT_XY = (2 * BOAT_START[0] - ROCK_CENTER[0], 2 * BOAT_START[1] - ROCK_CENTER[1])
L.PROBE_XY = (-150.0, 30.0)            # 깊은 곳 파고 측정점
TEAM_DT = config.Sim.TIMESTEP


def hanagae_bed(x, y, rock=True):
    """하나개 바닥: 해안에서 경사 BED_SLOPE 로 내려가다 깊이 SEA_DEPTH 에서 평평 (+ 바위)."""
    surface = config.WaterParams.SURFACE_Z
    x = np.asarray(x, float)
    bed = surface + np.maximum(BED_SLOPE * np.minimum(x, 0.0), -SEA_DEPTH) + 0.0 * np.asarray(y, float)
    return np.maximum(bed, L.rock_top(x, y, surface)) if rock else bed


L.lab_bed = hanagae_bed                # 얕은 물 계산(make_sea → attach_swe)이 이 바닥을 쓴다


class HanagaeMap(L.LabMap):
    """하나개 크기 지형 (화면 전용). 경사 모래 + 평평한 바닥 + 육지 + 둥근 바위."""

    def build(self, spec):
        surface = config.WaterParams.SURFACE_Z
        toe_x = -SEA_DEPTH / BED_SLOPE
        L._extruded(spec, 'lab_seabed', [(SEA_WEST, surface - SEA_DEPTH), (toe_x, surface - SEA_DEPTH)],
                    L.BOTTOM_Z, L.BED_RGBA)
        L._extruded(spec, 'lab_shore', [(toe_x, surface - SEA_DEPTH), (0.0, surface),
                                        (C.BEACH_WIDTH, surface + BEACH_TOP)], L.BOTTOM_Z, L.SAND_RGBA)
        L._extruded(spec, 'lab_land', [(C.BEACH_WIDTH, surface + C.LAND_TOP), (C.LAND_EAST, surface + C.LAND_TOP)],
                    L.BOTTOM_Z, L.LAND_RGBA)
        spec.worldbody.add_light(pos=(0, 0, 40), dir=(.3, 0, -1), diffuse=(.75, .75, .75),
                                 type=L.mujoco.mjtLightType.mjLIGHT_DIRECTIONAL, castshadow=False)
        if self.rock:
            L._add_rock(spec, surface)
        spec.add_texture(name='lab_sky', type=L.mujoco.mjtTexture.mjTEXTURE_SKYBOX,
                         builtin=L.mujoco.mjtBuiltin.mjBUILTIN_GRADIENT, rgb1=[.55, .72, .9], rgb2=[.93, .96, 1],
                         width=64, height=64)


# ── 바다 전체 화면용 파도 (물 힘 없음) ─────────────────────────────
# 부력·물 저항은 원래부터 면적이 아니라 몸체(배·사람) 복셀 점에서만 계산한다. 그래서 바깥 바다는 화면에만 그린다.
#   배 주변 50 m : 0.5 m 패치 (팀 Water 와 같은 촘촘한 수면, 모든 파도 성분, 바위·해변 효과)
#   그 바깥       : FAR_STEP 격자 한 장 (시간 무관 부분을 시작 때 한 번 계산 → 프레임마다 행렬 곱 2번)
FAR_STEP = 2.0                     # 바깥 바다 격자 [m] (260 x 160 m → 약 1만 꼭짓점)
FAR_MIN_LENGTH = 2.5 * FAR_STEP    # 이보다 짧은 파장 성분은 바깥에서 뺌 (격자가 성겨 그리면 엉뚱한 무늬가 됨)
FAR_X1 = L.SWASH_X[1] + FAR_STEP   # 바깥 격자 동쪽 끝: 해변 물결 메시(BeachFX, x −9 ~ 4 m) 아래까지 깐다
#   해변 물결은 이 격자 높이를 물높이로 쓰고(패치 밖), 격자의 그 구간 꼭짓점은 해변 물결 아래로 숨긴다.
#   격자가 −9 m 에서 끝나면 해변 물결(패치 가장자리 값을 늘려 씀)과 높이가 달라 물이 끊겨 보였다 (2026-12-01).
FAR_SINK = 3.0                     # 패치 안쪽 바깥 격자 꼭짓점은 이만큼 아래로 숨김 (패치가 그림)
SEAM_BAND = 8.0                    # 패치 가장자리 이 폭에서 패치 높이를 바깥 격자 높이로 서서히 맞춤 [m]
#   패치는 모든 성분(잔물결 포함), 바깥은 FAR_MIN_LENGTH 이상만 → 그냥 붙이면 경계에서 몇 cm 어긋나 선이 보였다
#   (렌더 2026-12-01). 패치 가운데를 홀수 m 에 맞추면 테두리(가운데 ± 25 m)가 바깥 격자선(짝수 m) 위에 온다.
#   5 m 일 때는 잔물결이 좁은 띠에서 갑자기 사라져 경계가 보였다 → 8 m (안쪽 34 m 는 그대로 촘촘)
# 바깥 법선은 파도 식을 미분해 구한다. 2 m 격자 높이 차이로 구하면 파장 5 m 파도의 기울기가 약 1/4 로 뭉개져
#   바깥만 밋밋하고 어두워 패치 경계가 드러났다 (렌더 2026-12-01).
HIDDEN_GROUP = 5                   # 팀 패치 geom 을 옮길 geom group (뷰어 기본 표시 0~2 + 선체 3 밖)
_FLAT_FADE = None


def _no_patch_fade():
    """팀 패치는 가장자리 5 m 에서 파도를 0 으로 줄여 평평한 바다에 붙인다. 바깥도 파도라 줄이지 않는다."""
    global _FLAT_FADE
    if _FLAT_FADE is None:
        n = len(L.W.wave_surface_grid())
        _FLAT_FADE = (np.ones((n, n)), np.zeros((n, n)), np.zeros((n, n)))
    return _FLAT_FADE


L.W._wave_surface_fade = _no_patch_fade   # 이 실험 프로세스 안에서만
L.W.surface_mesh._wave_surface_fade = _no_patch_fade   # 2026-12-15 분리 후 메시 함수가 실제로 부르는 곳


class HanagaeWater(L.LabWater):
    """팀 Water(부력·저항) + 50 m 패치 + 바다 전체 화면용 파도.

    patch_follow='boat'  : 패치가 배를 따라감 (본 시뮬과 같음, 기본)
    patch_follow='camera': 패치가 카메라가 보는 곳을 따라감 (바위·해변을 촘촘히 보고 싶을 때)
    """

    viewer = None
    patch_follow = 'boat'
    _far = None

    def build(self, spec):
        super().build(spec)
        if not self.waves:
            return
        xs = np.arange(SEA_WEST, FAR_X1 + 1e-9, FAR_STEP)
        ys = np.arange(-HALF_Y, HALF_Y + 1e-9, FAR_STEP)
        X, Y = np.meshgrid(xs, ys)                        # 행 = y, 열 = x
        self._far_xy = (X, Y)
        verts = np.stack([X, Y, config.WaterParams.SURFACE_Z + 0.01 * np.sin(X)], -1).reshape(-1, 3)
        ny, nx = X.shape
        idx = np.arange(nx * ny).reshape(ny, nx)
        a, b, c, d = idx[:-1, :-1], idx[:-1, 1:], idx[1:, 1:], idx[1:, :-1]
        faces = np.concatenate([np.stack([a, b, c], -1).reshape(-1, 3), np.stack([a, c, d], -1).reshape(-1, 3)])
        # 50 m 패치도 이 메시 뒤쪽에 붙인다 (꼭짓점 nx*ny 번부터). 두 메시를 따로 올리면 그 사이에 그려진 프레임에서
        # 새 패치 + 옛 바깥 격자가 섞여 패치 경계가 깜빡였다 (2026-12-02). 팀 패치 메시는 계산에만 쓰고 숨긴다.
        # 처음 높이는 1 m 아래로: 바깥 격자 꼭짓점과 같은 자리가 되면 컴파일 때 합쳐져 개수가 달라질 수 있다
        patch_verts, _ = L.W.wave_surface_mesh((0.0, 0.0), 0.0, self.waves, None)
        patch_verts = patch_verts - (0.0, 0.0, 1.0)
        patch_faces = L.W.wave_surface_faces(False) + len(verts)
        verts = np.vstack([verts, patch_verts])
        faces = np.vstack([faces, patch_faces])
        spec.add_mesh(name='lab_far_sea', uservert=verts.ravel().tolist(), userface=faces.ravel().tolist(),
                      inertia=L.mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL)
        spec.worldbody.add_geom(name='lab_far_sea', type=L.mujoco.mjtGeom.mjGEOM_MESH, meshname='lab_far_sea',
                                rgba=list(self.sea_rgba), contype=0, conaffinity=0, group=config.Groups.VISUAL)

    def bind(self, model):
        super().bind(model)
        self._far = None
        if not self.waves:
            return
        mujoco = L.mujoco
        mesh_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_MESH, 'lab_far_sea')
        geom_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, 'lab_far_sea')
        X, Y = self._far_xy
        x, y = X.ravel(), Y.ravel()
        self._patch_n = len(L.W.wave_surface_grid()) ** 2
        count = x.size + self._patch_n
        assert model.mesh_vertnum[mesh_id] == count and model.mesh_normalnum[mesh_id] == count
        face = slice(model.mesh_faceadr[mesh_id], model.mesh_faceadr[mesh_id] + model.mesh_facenum[mesh_id])
        assert np.array_equal(model.mesh_facenormal[face], model.mesh_face[face])   # 법선 i = 꼭짓점 i
        # 팀 패치 geom 은 숨긴다 (높이 계산·가장자리 맞추기는 그 메시 배열에서 하고, 그림은 이 메시가 그림)
        patch_geom = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, config.Names.WAVE_SURFACE_GEOM)
        model.geom_group[patch_geom] = HIDDEN_GROUP
        rot = np.zeros(9)
        mujoco.mju_quat2Mat(rot, model.geom_quat[geom_id])
        # 시간 무관 부분: eta = Σ A sin(kx x + ky y + 위상 − ω t) = Σ A [sin θ0 cos ωt − cos θ0 sin ωt]
        #   기울기 ∂eta/∂x = Σ A kx cos(θ0 − ωt) = Σ A kx [cos θ0 cos ωt + sin θ0 sin ωt]  (y 도 같음, A 의 변화는 무시)
        rows = {key: [] for key in ('s', 'c', 'xs', 'xc', 'ys', 'yc')}
        omegas = []
        for gi, (_, _, kx, ky, omega, phase, _) in enumerate(self.waves.groups):
            keep = 2 * np.pi / np.hypot(kx, ky) >= FAR_MIN_LENGTH
            if not keep.any():
                continue
            amp = np.asarray(self.waves._static(gi, x, y), float).reshape(len(kx), -1)[keep]  # 그늘·반사·해안 감쇠 포함
            theta0 = kx[keep, None] * x + ky[keep, None] * y + phase[keep, None]
            a_sin, a_cos = amp * np.sin(theta0), amp * np.cos(theta0)
            rows['s'].append(a_sin)
            rows['c'].append(a_cos)
            rows['xs'].append(a_sin * kx[keep, None])
            rows['xc'].append(a_cos * kx[keep, None])
            rows['ys'].append(a_sin * ky[keep, None])
            rows['yc'].append(a_cos * ky[keep, None])
            omegas.append(omega[keep])
        self._far_rows = {key: np.vstack(value) for key, value in rows.items()}
        self._far_omega = np.concatenate(omegas)
        surface = config.WaterParams.SURFACE_Z
        top = L.rock_top(x, y, surface)
        self._far_rock = np.nonzero(top > surface - 0.2)[0]
        self._far_rock_z = top[self._far_rock] - L.FILM_HIDE
        self._far_swe = np.nonzero(self.swe.contains(x, y))[0] if self.swe is not None else np.zeros(0, int)
        # 해변 물결 메시(x −9 m ~)가 덮는 꼭짓점. 첫 줄(−9 m 바로 안쪽)은 살짝만 내린다: 그 줄과 바깥 줄 사이
        # 삼각형은 −9 m 바깥(해변 물결이 없는 곳)까지 걸쳐 있어, 깊이 내리면 바닥이 보이는 틈이 생겼다 (렌더 2026-12-01)
        first = (x > L.SWASH_X[0]) & (x <= L.SWASH_X[0] + FAR_STEP)
        self._far_swash_edge = np.nonzero(first)[0]
        self._far_swash = np.nonzero(x > L.SWASH_X[0] + FAR_STEP)[0]
        if self.beach is not None:
            # 나머지는 지형(바닥·모래)보다 아래로. 해변 물결 −3 cm 로만 내리면 2 m 삼각형이
            # 0.25 m 해변 물결의 굴곡 사이로 튀어나와 물가에 파란 얼룩이 보였다 (렌더 2026-12-01)
            self._far_swash_z = self.beach.fx.terrain_z(x[self._far_swash]) - 0.05
        self._far = (int(mesh_id), model.mesh_vertadr[mesh_id], model.mesh_normaladr[mesh_id],
                     rot.reshape(3, 3), model.geom_pos[geom_id].copy())
        if self.beach is not None and not getattr(self.beach, '_hanagae_wrapped', False):
            # 해변 물결의 물높이: 패치 안은 패치, 밖은 바깥 격자 (LabWater 는 패치 높이만 넘긴다)
            update = self.beach.update

            def beach_update(model, eta_grid, t):
                return update(model, self._swash_eta(eta_grid), t)

            self.beach.update = beach_update
            self.beach._hanagae_wrapped = True

    def _patch_center(self, data):
        if self.patch_follow == 'camera' and self.viewer is not None:
            return np.array(self.viewer.cam.lookat[:2], dtype=float)
        if self.body_id is not None:
            return np.array(data.xpos[self.body_id][:2], dtype=float)
        return np.zeros(2)

    def update_surface_visual(self, model, data, viewer=None, center_xy=None):
        if center_xy is None:
            center_xy = self._patch_center(data)
        center = np.asarray(center_xy, dtype=float)
        if self._far is not None:
            # 가운데를 홀수 m 에 → 패치 테두리가 바깥 격자선 위 (FAR_STEP = 2 m, 바깥 격자는 짝수 m)
            center = np.floor(center / FAR_STEP) * FAR_STEP + FAR_STEP / 2
            far = self._far_heights(data.time)
            self._swash_ctx = (center, far)         # 해변 물결이 super() 안에서 이 값을 쓴다
        mesh_id = super().update_surface_visual(model, data, viewer, center)
        if self._far is not None:
            self._join_patch_edge(model, center, far)
            self._update_far(model, center, far)
            self._copy_patch(model)
            return self._far[0]          # 바깥 격자 + 패치를 한 번에 올린다
        return mesh_id

    def _copy_patch(self, model):
        """팀 패치 메시에 계산해 둔 꼭짓점·법선을 합친 메시 뒤쪽(패치 자리)으로 옮긴다."""
        _, vadr, nadr, rot, pos = self._wave_mesh
        _, fvadr, fnadr, frot, fpos = self._far
        n, off = self._patch_n, self._far_xy[0].size
        world = model.mesh_vert[vadr:vadr + n] @ rot.T + pos
        model.mesh_vert[fvadr + off:fvadr + off + n] = (world - fpos) @ frot
        model.mesh_normal[fnadr + off:fnadr + off + n] = (model.mesh_normal[nadr:nadr + n] @ rot.T) @ frot

    def _patch_keep(self, center, x, y):
        """패치 높이를 쓰는 비율: 패치 안쪽 1 → 가장자리 SEAM_BAND 에서 0 (패치 밖도 0)."""
        edge = L.W.WAVE_SURFACE_HALF - np.maximum(np.abs(x - center[0]), np.abs(y - center[1]))
        u = np.clip(edge / SEAM_BAND, 0.0, 1.0)
        return u * u * (3.0 - 2.0 * u)

    def _far_at(self, far, x, y):
        """바깥 격자 높이 보간 (격자선 위에서는 격자 삼각형 모서리와 같은 직선). (값, 격자 안인지)."""
        X, Y = self._far_xy
        fu, fv = (x - X[0, 0]) / FAR_STEP, (y - Y[0, 0]) / FAR_STEP
        covered = (fu >= 0) & (fv >= 0) & (fu <= X.shape[1] - 1) & (fv <= X.shape[0] - 1)
        fu, fv = np.clip(fu, 0, X.shape[1] - 1.000001), np.clip(fv, 0, X.shape[0] - 1.000001)
        i, j = fu.astype(int), fv.astype(int)
        a, b = fu - i, fv - j
        value = (far[j, i] * (1 - a) * (1 - b) + far[j, i + 1] * a * (1 - b)
                 + far[j + 1, i] * (1 - a) * b + far[j + 1, i + 1] * a * b)
        return value, covered

    def _swash_eta(self, patch_eta):
        center, far = self._swash_ctx

        def eta(x, y):
            # 해변 격자는 약 3만 4천 점: 패치 높이는 필요한 점(패치 안·격자 밖)에서만 한 번씩 계산
            far_z, covered = self._far_at(far, x, y)
            keep = self._patch_keep(center, x, y)
            out = np.array(far_z, dtype=float)
            use = (keep > 0) & covered
            if use.any():
                out[use] = keep[use] * patch_eta(x[use], y[use]) + (1.0 - keep[use]) * far_z[use]
            if not covered.all():
                out[~covered] = patch_eta(x[~covered], y[~covered])
            return out
        return eta

    def _far_heights(self, t):
        """바깥 격자 수면 높이 (행 = y, 열 = x). 패치에 가려지는 곳도 계산 (패치 가장자리 맞추기에 씀)."""
        X, Y = self._far_xy
        x, y = X.ravel(), Y.ravel()
        omega, rows = self._far_omega, self._far_rows
        cw, sw = np.cos(omega * t), np.sin(omega * t)
        k = getattr(self.waves, 'strength', 1.0)

        def mix(first, a, second, b):
            # einsum (BLAS 아님): 작은 행렬 곱에서 BLAS 스레드가 오히려 느렸다 (swe_rock.incoming 과 같은 이유)
            return np.einsum('i,ij->j', a, rows[first]) + np.einsum('i,ij->j', b, rows[second])

        z = config.WaterParams.SURFACE_Z + k * mix('s', cw, 'c', -sw)
        slope_x = k * mix('xc', cw, 'xs', sw)
        slope_y = k * mix('yc', cw, 'ys', sw)
        special = np.zeros(z.shape, bool)
        if len(self._far_swe) and self.swe.t is not None:   # 바위 주변은 얕은 물 계산 결과 (경계는 섞여 있음)
            i = self._far_swe
            z[i] = np.asarray(self.waves.eta(x[i], y[i], t), float).reshape(-1)
            special[i] = True
        z[self._far_rock] = np.minimum(z[self._far_rock], self._far_rock_z)
        special[self._far_rock] = True
        grid = z.reshape(X.shape)
        if special.any():   # 식이 아닌 높이(얕은 물·바위)는 격자 높이 차이로 기울기
            gy_, gx_ = np.gradient(grid, FAR_STEP)
            slope_x[special], slope_y[special] = gx_.ravel()[special], gy_.ravel()[special]
        self._far_slopes = (slope_x, slope_y)
        return grid

    def _join_patch_edge(self, model, center, far):
        """패치 가장자리 SEAM_BAND 에서 패치 높이를 바깥 격자 면(같은 자리 보간값)으로 서서히 맞춘다.
        테두리에서는 두 면이 정확히 같아 이음선이 안 보인다. 바깥 격자가 없는 곳(해변·맵 밖)은 그대로."""
        _, vadr, nadr, rot, pos = self._wave_mesh
        axis = L.W.wave_surface_grid()
        gx, gy = np.meshgrid(center[0] + axis, center[1] + axis)        # 팀 패치와 같은 순서 (행 = y)
        n = gx.size
        world = model.mesh_vert[vadr:vadr + n] @ rot.T + pos             # 메시 좌표 → 월드
        z = world[:, 2].reshape(gx.shape)
        keep = self._patch_keep(center, gx, gy)                           # 1 = 패치 그대로, 0 = 바깥 격자 높이
        far_z, covered = self._far_at(far, gx, gy)
        # 해변 물결 구간은 LabWater 가 이미 해변 물결 아래로 내려 두었다 (그 물결이 같은 섞인 높이를 씀)
        band = covered & (keep < 1.0) & (gx <= L.SWASH_X[0] + 0.1)
        if not band.any():
            return
        z[band] = keep[band] * z[band] + (1.0 - keep[band]) * far_z[band]
        world[:, 2] = z.ravel()
        model.mesh_vert[vadr:vadr + n] = (world - pos) @ rot
        # 맞춘 띠만 법선을 다시 (배·바위·해변 아래로 내린 곳의 법선은 건드리지 않음). 기울기도 높이처럼 섞는다:
        # 안쪽은 새 높이의 0.5 m 차이, 테두리 쪽은 바깥 바다와 같은 식 미분값 (보간면의 각진 음영이 안 생기게)
        dz_dy, dz_dx = np.gradient(z, L.W.WAVE_SURFACE_STEP)
        X, _ = self._far_xy
        far_sx, _ = self._far_at(self._far_slopes[0].reshape(X.shape), gx, gy)
        far_sy, _ = self._far_at(self._far_slopes[1].reshape(X.shape), gx, gy)
        dz_dx = np.where(band, keep * dz_dx + (1.0 - keep) * far_sx, dz_dx)
        dz_dy = np.where(band, keep * dz_dy + (1.0 - keep) * far_sy, dz_dy)
        normals = np.stack([-dz_dx, -dz_dy, np.ones_like(z)], -1)
        normals /= np.linalg.norm(normals, axis=-1, keepdims=True)
        flat = band.ravel()
        model.mesh_normal[nadr:nadr + n][flat] = normals.reshape(-1, 3)[flat] @ rot

    def _update_far(self, model, center, far):
        mesh_id, vadr, nadr, rot, pos = self._far
        X, Y = self._far_xy
        x, y = X.ravel(), Y.ravel()
        # 패치 안쪽(테두리 제외) 꼭짓점은 숨긴다: 테두리가 격자선 위라 패치 밖 삼각형은 하나도 안 내려간다
        half = L.W.WAVE_SURFACE_HALF - 1e-6
        deep = (np.abs(x - center[0]) < half) & (np.abs(y - center[1]) < half)
        z = far.ravel() - FAR_SINK * deep
        if self.beach is not None and self.beach.mesh is not None:
            # 해변 물결 구간: 해변 물결 메시가 물·모래를 다 그리므로 격자 면은 지형 아래로 숨긴다
            z[self._far_swash] = np.minimum(z[self._far_swash], self._far_swash_z)
            z[self._far_swash_edge] -= 0.04        # 해변 물결 첫 칸: 겹쳐 깜빡이지 않게 살짝만 아래
        slope_x, slope_y = self._far_slopes                           # 법선은 숨기기 전 수면의 기울기로
        normals = np.column_stack([-slope_x, -slope_y, np.ones_like(slope_x)])
        normals /= np.linalg.norm(normals, axis=1, keepdims=True)
        verts = np.column_stack([x, y, z])
        n = len(verts)
        model.mesh_vert[vadr:vadr + n] = (verts - pos) @ rot
        model.mesh_normal[nadr:nadr + n] = normals @ rot


_uploader_init = L._MeshUploader.__init__


def _uploader_with_camera(self, viewer, water, model, data):
    _uploader_init(self, viewer, water, model, data)
    water.viewer = viewer   # --patch camera 일 때 패치가 카메라를 따라가도록 화면 핸들을 넘긴다


L._MeshUploader.__init__ = _uploader_with_camera


class FrameData:
    """메시 계산용 data 사본 (시각·몸체 위치·자세).

    메시는 뒤 스레드에서 물리와 동시에 계산된다. data 를 그대로 넘기면 계산 도중 data.time·배 위치가 바뀌어
    바깥 격자·패치·물보라·해변 물결이 한 프레임 안에서 서로 다른 시각의 파도를 썼다 (2026-12-02).
    물리가 멈춰 있는 메인 스레드(uploader.start)에서 한 번 찍어 둔다.
    """

    def __init__(self, data):
        self.time = float(data.time)
        self.xpos = data.xpos.copy()
        self.xmat = data.xmat.copy()


_uploader_start = L._MeshUploader.start


def _uploader_start_snapshot(self):
    self.frame = FrameData(self.data)
    _uploader_start(self)


def _uploader_work_snapshot(self):
    mesh_id = self.water.update_surface_visual(self.model, self.frame)
    if mesh_id is not None:
        self.viewer.update_mesh(mesh_id)
        for extra in self.water.extra_meshes:
            self.viewer.update_mesh(extra)


L._MeshUploader.start = _uploader_start_snapshot
L._MeshUploader._work = _uploader_work_snapshot


class BathersPart:
    """본 시뮬 하나개 물놀이 사람들 (sim/world/bathers.py) 을 그대로 세계 부품으로."""

    REQUIRES = {}

    def __init__(self, surface_height):
        from sim.world.bathers import Bathers
        self.bathers = Bathers(surface_height=surface_height)

    def build(self, spec):
        self.bathers.build(spec)

    def bind(self, model):
        self.bathers.bind(model)

    def add_forces(self, model, data, acc):
        self.bathers.animate(model, data)


class BoatReturn:
    """배가 맵 끝(바다 서쪽·남북 끝에서 MARGIN 안)에 닿으면 출항 위치로 되돌린다 (이 실험 맵 전용).

    이 맵에는 조종도 경계 벽도 없어 --throttle 을 주면 배가 바다 밖으로 계속 나갔다 (2026-12-02).
    물리 스텝마다 다른 부품이 힘을 계산하기 전에 확인하도록 parts 맨 앞에 둔다.
    """

    REQUIRES = {}
    MARGIN = 10.0     # 맵 끝에서 이만큼 안쪽에 오면 되돌림 [m]

    def __init__(self):
        self.count = 0

    def build(self, spec):
        pass

    def bind(self, model):
        mujoco = L.mujoco
        self.body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, config.Names.BOAT_BODY)
        self.joints = []   # (qpos 주소, qpos 길이, dof 주소, dof 길이): 배 자유 관절 + 카메라 팔 경첩
        sizes = {mujoco.mjtJoint.mjJNT_FREE: (7, 6), mujoco.mjtJoint.mjJNT_HINGE: (1, 1)}
        for name in (config.Names.BOAT_FREE, config.Names.CAMERA_ARM_JOINT):
            j = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
            assert j >= 0, f'관절 {name} 없음'
            nq, nv = sizes[mujoco.mjtJoint(model.jnt_type[j])]
            self.joints.append((model.jnt_qposadr[j], nq, model.jnt_dofadr[j], nv))

    def outside(self, x, y):
        return x < SEA_WEST + self.MARGIN or abs(y) > HALF_Y - self.MARGIN

    def add_forces(self, model, data, acc):
        x, y = data.xpos[self.body_id][:2]
        if not self.outside(x, y):
            return
        for qadr, nq, dadr, nv in self.joints:      # 처음 자세(qpos0) = 출항 위치·방향, 속도 0
            data.qpos[qadr:qadr + nq] = model.qpos0[qadr:qadr + nq]
            data.qvel[dadr:dadr + nv] = 0.0
        L.mujoco.mj_forward(model, data)            # 뒤 부품들이 새 위치로 힘을 계산하게
        self.count += 1
        print(f'  배가 맵 끝 ({x:.0f}, {y:.0f}) m 에 닿아 출항 위치로 되돌림 ({self.count}번째)', flush=True)


def build(args):
    """irregular_lab.build_lab 과 같은 조립 + 본 시뮬 하나개의 배 위치·익수자·물놀이 사람들."""
    from sim.robot.robot import Robot
    from sim.world.victim import make_victim
    from sim.world.world import build_world

    waves = L.make_sea(args)
    surface = config.WaterParams.SURFACE_Z
    position, yaw = C.water_launch_pose()              # 본 시뮬 출항 위치: 해안 앞 20 m, 바다(−x)를 봄
    floating = [] if args.no_victim else [config.Names.HUMAN_BODY]
    # sea_bounds=None: 팀 메시의 "패치 바깥 평평한 바다" 띠를 안 만든다 (바깥은 lab_far_sea 가 파도로 그림)
    water = HanagaeWater(waves=waves, surface_visual=False, wave_visual=bool(waves), sea_bounds=None,
                         sea_rgba=L.SEA_RGBA, floating_bodies=floating, flow='none')
    water.patch_follow = args.patch
    robot = Robot(position=position, yaw=yaw)
    parts = [BoatReturn(), water, HanagaeMap(rock=not args.no_rock), robot]
    if isinstance(waves, L.MySea) and not args.no_splash:
        rock_center = ROCK_CENTER if not args.no_rock else (SEA_WEST - 50.0, 0.0)
        water.impact = L.SplashFX(waves, shore_x=0.0, rock_center=rock_center,
                                  rock_half=(L.ROCK_HALF_X, L.ROCK_HALF_Y), half_y=HALF_Y,
                                  break_x=-L.BREAK_DEPTH / BED_SLOPE, seed=args.seed, bed_slope=BED_SLOPE,
                                  beach_width=C.BEACH_WIDTH, beach_top=BEACH_TOP, land_top=C.LAND_TOP)
        water.impact.rock_runup = getattr(waves, 'swe', None) is None
        parts.append(water.impact)
        if not args.no_beach_fx:
            water.beach = L.BeachFX(water.impact, half_y=HALF_Y, seed=args.seed)
            parts.append(water.beach)
    if not args.no_victim:
        human, struggle = make_victim(VICTIM_XY, 0.0)  # 본 시뮬처럼 해안(동쪽)을 보고 허우적
        parts += [human, struggle]
    if not args.no_bathers:
        parts.append(BathersPart(water.wave_height))
    knob = None
    if isinstance(waves, L.MySea):
        base = args.hs if args.sea == 'irregular' else 1.0
        knob = L.WaveKnob(base, 'wave_Hs_m' if args.sea == 'irregular' else 'wave_strength')
        knob.base = base
        parts.append(knob)
    world = build_world(parts=parts, timestep=args.dt)
    if knob is not None:
        world.data.ctrl[knob.actuator_id] = knob.base
    world.knob = knob
    robot.set_command(throttle=args.throttle)
    return world, water, robot, waves


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--sea', default='irregular', choices=('irregular', 'three', 'team', 'regular', 'calm'))
    p.add_argument('--hs', type=float, default=1.0, help='유의파고 [m] (irregular)')
    p.add_argument('--tp', type=float, default=4.0, help='첨두 주기 [s] (irregular)')
    p.add_argument('--spread', type=float, default=30.0, help='방향 퍼짐 [deg] (irregular)')
    p.add_argument('--n', type=int, default=16, help='파도 성분 수 (irregular)')
    p.add_argument('--seed', type=int, default=L.SEEDS[0])
    p.add_argument('--no-rock', action='store_true', help='바위 없음')
    p.add_argument('--no-swe', action='store_true', help='바위 주변 얕은 물 계산 끔')
    p.add_argument('--no-splash', action='store_true', help='물보라 끔')
    p.add_argument('--no-beach-fx', action='store_true', help='해변 물색·거품 끔')
    p.add_argument('--no-victim', action='store_true', help='익수자(몸 부력·허우적) 빼기')
    p.add_argument('--no-bathers', action='store_true', help='물놀이 사람들 빼기')
    p.add_argument('--throttle', type=float, default=0.0, help='배 전진 명령 (−1 ~ 1)')
    p.add_argument('--follow', action='store_true', help='카메라가 배를 따라감')
    p.add_argument('--patch', choices=('boat', 'camera'), default='boat',
                   help='촘촘한 50 m 수면이 따라갈 곳: boat (본 시뮬과 같음) / camera (보는 곳)')
    p.add_argument('--dt', type=float, default=TEAM_DT, help=f'물리 간격 [s] (기본 팀 값 {TEAM_DT})')
    p.add_argument('--render', choices=tuple(L.RENDER_ENV), default=None,
                   help='화면 OpenGL: cpu (llvmpipe), gpu (NVIDIA via d3d12), igpu (Intel)')
    p.add_argument('--headless', type=float, default=None, metavar='SECONDS', help='화면 없이 계산 속도만')
    args = p.parse_args()
    # irregular_lab.make_sea 가 읽는 나머지 옵션은 irregular_lab 기본값
    args.no_shore = args.no_reflect = args.exact_sea = args.human = False
    args.flow = 'none'

    if args.dt > L.LAB_DT:
        raise SystemExit(f'--dt 는 {L.LAB_DT} 이하 (irregular_lab 이 확인한 최대 간격)')
    L.LabWater.REQUIRES = {**config.WaterParams.REQUIRES, 'max_dt': max(args.dt, TEAM_DT)}

    world, water, robot, waves = build(args)
    print(f'하나개 크기 실험 맵: 바다 {-SEA_WEST:.0f} x {2 * HALF_Y:.0f} m, 바위 {ROCK_CENTER}, '
          f'익수자 {"없음" if args.no_victim else VICTIM_XY}, 물놀이 사람들 {"없음" if args.no_bathers else "있음"}')
    print(f'dt={world.model.opt.timestep} (팀 {TEAM_DT}) sea={args.sea} hs={args.hs} n={args.n} '
          f'swe={getattr(waves, "swe", None) is not None} splash={water.impact is not None} '
          f'beach_fx={water.beach is not None}', flush=True)
    if args.headless is not None:
        L.run_headless(world, water, robot, waves, args.headless)
        return
    if args.render is not None:
        for key in ('LIBGL_ALWAYS_SOFTWARE', 'GALLIUM_DRIVER', 'MESA_D3D12_DEFAULT_ADAPTER_NAME'):
            os.environ.pop(key, None)
        os.environ.update(L.RENDER_ENV[args.render])
    print(f'renderer: {L.gl_renderer_name() or "unknown"}')
    print('렉 읽기: 2초마다 fps (목표 60) · sim/real (1.00 = 실시간, 0.50 = 반 속도)', flush=True)
    L.run_viewer(world, water, robot, waves, follow=args.follow)


if __name__ == '__main__':
    main()
