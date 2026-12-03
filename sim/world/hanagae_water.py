"""하나개 물 화면: 바다 전체 파도 + 배 주변 촘촘한 수면 + 해변 물결 (화면 전용, 부력·저항은 팀 Water 그대로).

tools/my_lab/hanagae_irregular_lab.py HanagaeWater 와 irregular_lab.LabWater 의 화면 부분을 옮겼다 (2026-12-03).

  배 주변 50 m : 0.5 m 패치. 모든 파도 성분, 물보라 솟음·해변 물 오르내림·바위 타고 오름 (splash_fx.dress)
  그 바깥       : FAR_STEP 격자 한 장으로 바다 전체 (260 x 160 m). 짧은 파장 성분은 뺀다. 시간 무관 부분은 bind 때 한 번
  이음          : 패치 테두리를 바깥 격자선에 맞추고, 가장자리 SEAM_BAND 에서 패치 높이·기울기를 바깥 격자로 섞는다
  해변          : beach_fx 가 더 촘촘한 메시로 그리고, 그 띠의 바다 메시는 그 아래로 숨긴다
  배            : 갑판 아래로 수면을 눌러 배 안으로 물이 비치지 않게
  돌섬          : 바다가 얕은 물 계산(swe_rock.SweSea)을 붙이고 있으면 물리 스텝마다 진행하고 (add_forces),
                  바위 안 수면은 바위 면 아래로 숨기고, 바위 위로 넘친 물은 더 촘촘한 물막 메시로 그린다

바깥 격자, 패치, 바위 물막, 해변 물결은 메시 하나다 (꼭짓점 순서대로 네 구역).
  - 따로 올리면 그 사이에 그려진 프레임에서 새 패치 + 옛 바깥 격자가 섞여 패치 경계가 깜빡였다 (실험실 2026-12-02).
  - 화면에 올리는 호출 (viewer.update_mesh) 은 화면 스레드가 한 장 그릴 때까지 기다린다. CPU 렌더링에서 한 장 약 60 ms
    라 메시 3개를 올리면 수면이 초당 2~3번만 바뀌었다 (2026-12-03 측정) → 하나로 합쳐 한 번에 올린다.
  - 해변 물결은 색 띠 텍스처(beach_ramp)로 수심에 따라 색을 바꾼다. 메시 하나라 재질도 하나이므로 바다·패치·물막도
    같은 텍스처를 쓰고, 텍스처 좌표를 색 띠의 바다 색 끝 (SEA_U) 에 둔다 → 색은 전과 같다.
팀 Water 의 패치 메시(wave_visual)는 만들지 않는다.
"""

import math

import mujoco
import numpy as np

from sim import config
from sim.water import water as W
from sim.water.sea import Sea
from sim.water.water import Water

MESH_NAME = 'hanagae_sea'
FAR_STEP = 2.0                     # 바깥 바다 격자 [m] (260 x 160 m → 약 1만 꼭짓점)
FAR_MIN_LENGTH = 2.5 * FAR_STEP    # 이보다 짧은 파장 성분은 바깥에서 뺀다 (성긴 격자에 그리면 엉뚱한 무늬)
FAR_SINK = 3.0                     # 패치 안쪽 바깥 격자 꼭짓점은 이만큼 아래로 숨긴다 (패치가 그린다)
SEAM_BAND = 8.0                    # 패치 가장자리 이 폭에서 패치 높이를 바깥 격자 높이로 서서히 맞춘다 [m]
#   패치는 모든 성분 (잔물결 포함), 바깥은 FAR_MIN_LENGTH 이상만 → 그냥 붙이면 경계에서 몇 cm 어긋나 선이 보였다.
#   5 m 일 때는 잔물결이 좁은 띠에서 갑자기 사라져 경계가 보였다 → 8 m (안쪽 34 m 는 그대로 촘촘)
# 바깥 법선은 파도 식을 미분해 구한다. 2 m 격자 높이 차이로 구하면 파장 5 m 파도의 기울기가 약 1/4 로 뭉개져
#   바깥만 밋밋하고 어두워 패치 경계가 드러났다 (실험실 렌더 2026-12-01).
BOAT_GAP = 0.02                    # 배 둘레 수면은 갑판보다 이만큼 아래 [m]
BEACH_UNDER = 0.03                 # 해변 물결 띠의 바다 메시는 해변 물결보다 이만큼 아래 [m]
SEA_U = 0.996                      # 바다·패치·물막의 텍스처 좌표 u: 해변 색 띠의 바다 색 끝 (끝 화소는 피한다)
FILM_MIN = 0.02                    # 바위 위 이보다 얇은 물은 그리지 않는다 [m]
FILM_HIDE = 0.06                   # 마른 바위: 물막·바다 메시를 바위 면 아래 이만큼 숨긴다 [m]
FILM_UNDER = 0.03                  # 바위 밖 물 위 물막 칸은 바다 메시 바로 아래 (바다 메시가 그린다) [m]
ROCK_NEAR = 0.2                    # 바위 면이 정수면 − 이 값보다 높은 곳만 바위로 본다 [m]


def _grid_faces(ny, nx):
    """행 = y, 열 = x 격자 꼭짓점 (번호 = 행 x nx + 열) 의 삼각형 2개씩. 위에서 보면 반시계 → 법선이 위."""
    idx = np.arange(nx * ny).reshape(ny, nx)
    a, b, c, d = idx[:-1, :-1], idx[:-1, 1:], idx[1:, 1:], idx[1:, :-1]
    return np.concatenate([np.stack([a, b, c], -1).reshape(-1, 3), np.stack([a, c, d], -1).reshape(-1, 3)])


class HanagaeWater(Water):
    """팀 Water (부력·저항) + 하나개 바다 화면 메시 하나 (바깥 격자 + 배 주변 패치).

    impact: splash_fx.SplashFX (물보라·메시 손질). beach: beach_fx.BeachFX (해변 물결). 둘 다 없어도 된다.
    update_surface_visual() 은 합친 메시 번호 하나를 돌려준다 (바위 물막·해변 물결도 그 안에 있다).
    """

    def __init__(self, waves, *, sea_bounds, sea_rgba, floating_bodies=(), rock_top=None, rock_box=None):
        """rock_top(x, y) → 바위 면 높이 (없으면 −inf). rock_box = (x0, x1, y0, y1): 바위가 들어 있는 범위."""
        if not isinstance(waves, Sea):
            raise TypeError('하나개 물 화면은 바다(Sea) 객체가 필요하다.')
        super().__init__(waves=waves, surface_visual=False, wave_visual=False, sea_bounds=None,
                         sea_rgba=sea_rgba, floating_bodies=floating_bodies)
        self.sea = waves                      # 슬라이더가 0 이면 self.waves 는 () 가 되지만 바다 객체는 그대로
        self.bounds = tuple(float(v) for v in sea_bounds)
        self.beach = None
        self.extra_meshes = ()
        self.patch_z = None                   # 이번 프레임 패치 높이 (행 = y, 열 = x), 시험·측정용
        self.patch_xy = None                  # 그 꼭짓점의 (x, y) 격자
        self._mesh = None
        self._film = None
        self._patch_cache = None              # (패치 가운데, 시간 무관 행렬, 만들 때 배율)
        self.rock_top = rock_top
        self.rock_box = rock_box
        axis = W.wave_surface_grid()
        self._axis = axis
        self._patch_n = len(axis) ** 2

    @property
    def swe(self):
        return getattr(self.sea, 'swe', None)

    def add_forces(self, model, data, acc):
        # 바위 주변 얕은 물은 물리와 같이 진행한다 (아래 부력이 그 수위를 읽는다). 슬라이더 0 이어도 진행 (잔잔해짐)
        advance = getattr(self.sea, 'advance', None)
        if advance is not None:
            advance(data.time)
        return super().add_forces(model, data, acc)

    # ── 바위 위 물막 (얕은 물 계산 칸, 0.5 m 바다 메시보다 촘촘) ──
    def _film_cells(self):
        swe = self.swe
        surface = config.WaterParams.SURFACE_Z
        rock = self.rock_top(swe.X, swe.Y) > surface - ROCK_NEAR
        rows, cols = np.nonzero(rock)
        j0, j1 = max(rows.min() - 2, 0), min(rows.max() + 3, swe.ny)
        i0, i1 = max(cols.min() - 2, 0), min(cols.max() + 3, swe.nx)
        return (slice(j0, j1), slice(i0, i1)), rock[j0:j1, i0:i1]

    def _film_mesh(self):
        """바위 물막 구역의 처음 꼭짓점·면 (얕은 물 계산 칸)."""
        (sj, si), _ = self._film_cells()
        X, Y, b = self.swe.X[sj, si], self.swe.Y[sj, si], self.swe.b[sj, si]
        verts = np.stack([X, Y, b - FILM_HIDE], axis=-1).reshape(-1, 3)   # 바위 모양
        return verts, _grid_faces(*X.shape)

    def _update_film(self, model):
        mesh_id, vadr, nadr, rot, pos, sj, si, rock = self._film
        swe = self.swe
        h, b = swe.h[sj, si], swe.b[sj, si]          # 한 번에 읽는다 (계산은 배열을 바꿔 끼우고 제자리에서 안 고친다)
        wet = h > FILM_MIN
        # 마른 칸: 바위 면 아래, 그리고 옆 젖은 물보다 높지 않게. 아니면 골에서 물막이 바위 테두리부터 물까지
        # 벽을 만들었다 (실험실 렌더 2026-11-28)
        level = np.where(wet, b + h, np.nan)
        pad = np.pad(level, 1, constant_values=np.nan)
        nb = np.stack([pad[1 + dj:pad.shape[0] - 1 + dj, 1 + di:pad.shape[1] - 1 + di]
                       for dj in (-1, 0, 1) for di in (-1, 0, 1)])
        near = np.where(np.isnan(nb).all(0), np.inf, np.nanmin(np.where(np.isnan(nb), np.inf, nb), 0))
        z = np.where(wet, b + h, np.minimum(b - FILM_HIDE, near))
        z = np.where(rock | ~wet, z, z - FILM_UNDER)
        dz_dy, dz_dx = np.gradient(z, swe.dx)
        normals = np.stack([-dz_dx, -dz_dy, np.ones_like(z)], -1).reshape(-1, 3)
        normals /= np.linalg.norm(normals, axis=1, keepdims=True)
        verts = np.stack([swe.X[sj, si], swe.Y[sj, si], z], -1).reshape(-1, 3)
        n = len(verts)
        model.mesh_vert[vadr:vadr + n] = (verts - pos) @ rot
        model.mesh_normal[nadr:nadr + n] = normals @ rot
        return mesh_id

    def _hide_in_rock(self, verts):
        """바위 안 수면 꼭짓점은 바위 면 아래로 (바위 위 물은 물막이 그린다)."""
        if self.rock_top is None or self.rock_box is None:
            return verts
        x0, x1, y0, y1 = self.rock_box
        near = np.nonzero((verts[:, 0] >= x0) & (verts[:, 0] <= x1) & (verts[:, 1] >= y0) & (verts[:, 1] <= y1))[0]
        if not len(near):
            return verts
        top = self.rock_top(verts[near, 0], verts[near, 1])
        rock = top > config.WaterParams.SURFACE_Z - ROCK_NEAR
        idx = near[rock]
        verts[idx, 2] = np.minimum(verts[idx, 2], top[rock] - FILM_HIDE)
        return verts

    # ── 조립 ──────────────────────────────────────────────────
    def _far_axes(self):
        x0, x1, y0, y1 = self.bounds
        if self.beach is not None:
            x1 = self.beach.x1 + FAR_STEP      # 해변 물결 메시 아래까지 깐다 (그 구간은 숨긴다)
        xs = np.arange(math.floor(x0 / FAR_STEP) * FAR_STEP, x1 + 1e-9, FAR_STEP)
        ys = np.arange(math.floor(y0 / FAR_STEP) * FAR_STEP, y1 + 1e-9, FAR_STEP)
        return xs, ys

    def _has_film(self):
        return self.swe is not None and self.rock_top is not None

    def build(self, spec):
        super().build(spec)
        xs, ys = self._far_axes()
        X, Y = np.meshgrid(xs, ys)                        # 행 = y, 열 = x
        self._far_xy = (X, Y)
        surface = config.WaterParams.SURFACE_Z
        # 구역 1: 바깥 격자. 완전 평면이면 관성 계산이 퇴화한다
        parts = [(np.stack([X, Y, surface + 0.01 * np.sin(X)], -1).reshape(-1, 3), _grid_faces(*X.shape))]
        # 구역 2: 패치. 처음 높이는 1 m 아래: 다른 구역 꼭짓점과 같은 자리면 컴파일 때 합쳐질 수 있다
        gx, gy = np.meshgrid(self._axis, self._axis)
        parts.append((np.stack([gx, gy, surface - 1.0 + 0.01 * np.cos(gx + 0.3 * gy)], -1).reshape(-1, 3),
                      W.wave_surface_faces(False)))
        if self._has_film():                              # 구역 3: 바위 물막
            parts.append(self._film_mesh())
        if self.beach is not None:                        # 구역 4: 해변 물결 (텍스처 좌표는 해변이 매 프레임 쓴다)
            parts.append(self.beach.grid_mesh())
        verts, faces, start = [], [], 0
        self._sections = []
        for v, f in parts:
            verts.append(v)
            faces.append(f + start)
            self._sections.append((start, len(v)))
            start += len(v)
        verts, faces = np.vstack(verts), np.vstack(faces)
        mesh = dict(name=MESH_NAME, uservert=verts.ravel().tolist(), userface=faces.ravel().tolist(),
                    inertia=mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL)
        geom = dict(name=MESH_NAME, type=mujoco.mjtGeom.mjGEOM_MESH, meshname=MESH_NAME,
                    contype=0, conaffinity=0, group=config.Groups.VISUAL)
        if self.beach is not None:
            tex = np.zeros((len(verts), 2))
            tex[:, 0], tex[:, 1] = SEA_U, 0.5
            mesh['usertexcoord'] = tex.ravel().tolist()
            geom.update(material=self.beach.material, rgba=(1, 1, 1, 1))
        else:
            geom.update(rgba=list(self.sea_rgba))
        spec.add_mesh(**mesh)
        spec.worldbody.add_geom(**geom)

    def bind(self, model):
        super().bind(model)
        mesh_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_MESH, MESH_NAME)
        geom_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, MESH_NAME)
        assert mesh_id >= 0 and geom_id >= 0, '하나개 바다 메시를 찾지 못함'
        X, Y = self._far_xy
        x, y = X.ravel(), Y.ravel()
        count = sum(n for _, n in self._sections)
        assert self._sections[0] == (0, x.size) and self._sections[1] == (x.size, self._patch_n)
        # 꼭짓점 i ↔ 법선 i (↔ 텍스처 좌표 i): 컴파일이 꼭짓점을 합치거나 바꾸지 않았는지
        assert model.mesh_vertnum[mesh_id] == count and model.mesh_normalnum[mesh_id] == count
        face = slice(model.mesh_faceadr[mesh_id], model.mesh_faceadr[mesh_id] + model.mesh_facenum[mesh_id])
        assert np.array_equal(model.mesh_facenormal[face], model.mesh_face[face])
        vadr, nadr = model.mesh_vertadr[mesh_id], model.mesh_normaladr[mesh_id]
        rot = np.zeros(9)
        mujoco.mju_quat2Mat(rot, model.geom_quat[geom_id])
        rot, pos = rot.reshape(3, 3), model.geom_pos[geom_id].copy()
        self._mesh = (int(mesh_id), vadr, nadr, rot, pos)
        self._bind_far(x, y)
        sections = iter(self._sections[2:])
        self._film = None
        if self._has_film():
            start, n = next(sections)
            (sj, si), rock = self._film_cells()
            assert n == rock.size
            self._film = (int(mesh_id), vadr + start, nadr + start, rot, pos, sj, si, rock)
        if self.beach is not None:
            start, n = next(sections)
            assert model.mesh_texcoordnum[mesh_id] == count
            assert np.array_equal(model.mesh_facetexcoord[face], model.mesh_face[face])
            tadr = model.mesh_texcoordadr[mesh_id]
            self.beach.attach(int(mesh_id), vadr + start, nadr + start, tadr + start, rot, pos, n)
        self.extra_meshes = ()      # 따로 올릴 메시 없음 (모두 이 메시 안)

    def _bind_far(self, x, y):
        """바깥 격자의 시간 무관 부분. eta = Σ A sin(θ0 − ωt) = Σ A [sin θ0 cos ωt − cos θ0 sin ωt].

        기울기 ∂eta/∂x = Σ A kx cos(θ0 − ωt) (A 의 변화는 무시). 해안 감쇠는 빼고 계산해 프레임마다 곱한다
        (감쇠는 파고에 따라 달라 슬라이더 배율만 곱하면 틀린다).
        """
        sea = self.sea
        self._far_factor = getattr(sea, '_factor', 1.0)
        if self._far_factor <= 0:
            raise ValueError('파도 배율이 0 인 바다로는 바깥 격자를 만들 수 없다.')
        rows = {key: [] for key in ('s', 'c', 'xs', 'xc', 'ys', 'yc')}
        omegas = []
        shores, sea.shores = sea.shores, []
        try:
            for gi, (_, _, kx, ky, omega, phase, _) in enumerate(sea.groups):
                keep = 2 * np.pi / np.hypot(kx, ky) >= FAR_MIN_LENGTH
                if not keep.any():
                    continue
                amp = np.asarray(Sea._static(sea, gi, x, y), float).reshape(len(kx), -1)[keep]
                theta0 = kx[keep, None] * x + ky[keep, None] * y + phase[keep, None]
                a_sin, a_cos = amp * np.sin(theta0), amp * np.cos(theta0)
                rows['s'].append(a_sin)
                rows['c'].append(a_cos)
                rows['xs'].append(a_sin * kx[keep, None])
                rows['xc'].append(a_cos * kx[keep, None])
                rows['ys'].append(a_sin * ky[keep, None])
                rows['yc'].append(a_cos * ky[keep, None])
                omegas.append(omega[keep])
        finally:
            sea.shores = shores
            sea.__dict__.pop('_cache', None)          # 해안 감쇠 없이 계산한 큰 격자 진폭은 남기지 않는다
        self._far_rows = {key: np.vstack(value) for key, value in rows.items()}
        self._far_omega = np.concatenate(omegas)
        # 해변 물결 메시가 덮는 바깥 꼭짓점. 첫 줄(띠 바로 안쪽)은 살짝만 내린다: 그 줄과 바깥 줄 사이
        # 삼각형은 띠 밖까지 걸쳐 있어, 깊이 내리면 바닥이 보이는 틈이 생겼다 (실험실 렌더 2026-12-01)
        if self.beach is not None:
            x0 = self.beach.x0
            self._far_swash_edge = np.nonzero((x > x0) & (x <= x0 + FAR_STEP))[0]
            self._far_swash = np.nonzero(x > x0 + FAR_STEP)[0]
            # 나머지는 지형 아래로. 해변 물결 −3 cm 로만 내리면 2 m 삼각형이 0.25 m 해변 물결의 굴곡 사이로
            # 튀어나와 물가에 파란 얼룩이 보였다 (실험실 렌더 2026-12-01)
            self._far_swash_z = self.beach.fx.terrain_z(x[self._far_swash]) - 0.05
        # 바위 안 꼭짓점 (바위 면 아래로) 과 얕은 물 상자 안 꼭짓점 (계산된 수위)
        surface = config.WaterParams.SURFACE_Z
        self._far_rock, self._far_rock_z = np.zeros(0, int), np.zeros(0)
        if self.rock_top is not None:
            top = self.rock_top(x, y)
            self._far_rock = np.nonzero(top > surface - ROCK_NEAR)[0]
            self._far_rock_z = top[self._far_rock] - FILM_HIDE
        swe = self.swe
        self._far_swe = np.nonzero(swe.contains(x, y))[0] if swe is not None else np.zeros(0, int)

    # ── 프레임마다 ────────────────────────────────────────────
    def _strength(self):
        """바깥 격자에 곱할 배율 (bind 때 배율 대비). 슬라이더 0 이면 0."""
        if not self.waves:
            return 0.0
        return getattr(self.sea, '_factor', 1.0) / self._far_factor

    def _far_heights(self, t):
        """바깥 격자 수면 높이 (행 = y, 열 = x) 와 기울기. 패치에 가려지는 곳도 계산 (가장자리 맞추기에 씀)."""
        X, Y = self._far_xy
        surface = config.WaterParams.SURFACE_Z
        k = self._strength()
        if k <= 0:
            zeros = np.zeros(X.size)
            z = np.full(X.size, surface)
            z[self._far_rock] = np.minimum(z[self._far_rock], self._far_rock_z)
            self._far_slopes = (zeros, zeros)
            return z.reshape(X.shape)
        omega, rows = self._far_omega, self._far_rows
        cw, sw = np.cos(omega * t), np.sin(omega * t)

        def mix(first, a, second, b):
            # einsum (BLAS 아님): 작은 행렬 곱에서 BLAS 스레드가 오히려 느렸다
            return np.einsum('i,ij->j', a, rows[first]) + np.einsum('i,ij->j', b, rows[second])

        gain = k
        if self.sea.shores and self.sea.a_ref > 0:
            gain = k * self.sea._shore_factor(X.ravel(), Y.ravel())
        z = surface + gain * mix('s', cw, 'c', -sw)
        slope_x, slope_y = gain * mix('xc', cw, 'xs', sw), gain * mix('yc', cw, 'ys', sw)
        special = np.zeros(z.shape, bool)
        swe = self.swe
        if len(self._far_swe) and swe is not None and swe.t is not None:   # 돌섬 둘레는 계산 결과 (가장자리는 섞임)
            i = self._far_swe
            z[i] = np.asarray(self.sea.eta(X.ravel()[i], Y.ravel()[i], t), float).reshape(-1)
            special[i] = True
        z[self._far_rock] = np.minimum(z[self._far_rock], self._far_rock_z)
        special[self._far_rock] = True
        grid = z.reshape(X.shape)
        if special.any():   # 식이 아닌 높이 (얕은 물·바위) 는 격자 높이 차이로 기울기
            gy_, gx_ = np.gradient(grid, FAR_STEP)
            slope_x[special], slope_y[special] = gx_.ravel()[special], gy_.ravel()[special]
        self._far_slopes = (slope_x, slope_y)
        return grid

    def _patch_keep(self, center, x, y):
        """패치 높이를 쓰는 비율: 패치 안쪽 1 → 가장자리 SEAM_BAND 에서 0 (패치 밖도 0)."""
        edge = W.WAVE_SURFACE_HALF - np.maximum(np.abs(x - center[0]), np.abs(y - center[1]))
        u = np.clip(edge / SEAM_BAND, 0.0, 1.0)
        return u * u * (3.0 - 2.0 * u)

    def _far_weights(self, x, y):
        """바깥 격자 보간 가중치 (격자선 위에서는 격자 삼각형 모서리와 같은 직선). 같은 점에 여러 값을 보간할 때 한 번만."""
        X, Y = self._far_xy
        fu, fv = (x - X[0, 0]) / FAR_STEP, (y - Y[0, 0]) / FAR_STEP
        covered = (fu >= 0) & (fv >= 0) & (fu <= X.shape[1] - 1) & (fv <= X.shape[0] - 1)
        fu, fv = np.clip(fu, 0, X.shape[1] - 1.000001), np.clip(fv, 0, X.shape[0] - 1.000001)
        i, j = fu.astype(int), fv.astype(int)
        a, b = fu - i, fv - j
        return (i, j, (1 - a) * (1 - b), a * (1 - b), (1 - a) * b, a * b), covered

    @staticmethod
    def _far_apply(grid, weights):
        i, j, w00, w10, w01, w11 = weights
        return grid[j, i] * w00 + grid[j, i + 1] * w10 + grid[j + 1, i] * w01 + grid[j + 1, i + 1] * w11

    def _far_at(self, grid, x, y):
        """바깥 격자 값 보간. (값, 격자 안인지)."""
        weights, covered = self._far_weights(x, y)
        return self._far_apply(grid, weights), covered

    def _far_at_grid(self, grid, xs, ys):
        """_far_at 과 같은 값을 격자 (행 = ys, 열 = xs) 에서: 행·열로 나눠 보간한다 (해변 물결 3만여 점)."""
        X, Y = self._far_xy
        fu, fv = (xs - X[0, 0]) / FAR_STEP, (ys - Y[0, 0]) / FAR_STEP
        covered = (((fv >= 0) & (fv <= X.shape[0] - 1))[:, None]
                   & ((fu >= 0) & (fu <= X.shape[1] - 1))[None, :])
        fu, fv = np.clip(fu, 0, X.shape[1] - 1.000001), np.clip(fv, 0, X.shape[0] - 1.000001)
        i, j = fu.astype(int), fv.astype(int)
        a, b = fu - i, fv - j
        rows = grid[j] * (1 - b)[:, None] + grid[j + 1] * b[:, None]          # (행, 바깥 열)
        return rows[:, i] * (1 - a) + rows[:, i + 1] * a, covered

    def _patch_center(self, data, center_xy):
        if center_xy is None:
            center_xy = (0.0, 0.0) if self.body_id is None else data.xpos[self.body_id][:2]
        center = np.asarray(center_xy, dtype=float)
        # 가운데를 홀수 m 에 → 패치 테두리(가운데 ± 25 m)가 바깥 격자선(짝수 m) 위에 온다
        return np.floor(center / FAR_STEP) * FAR_STEP + FAR_STEP / 2

    def update_surface_visual(self, model, data, viewer=None, center_xy=None):
        """수면 메시(바깥 격자 + 패치)와 해변 물결 메시를 지금 시각으로 채운다. 합친 메시 번호를 돌려준다."""
        if self._mesh is None:
            return None
        t = float(data.time)
        surface = config.WaterParams.SURFACE_Z
        step = W.WAVE_SURFACE_STEP
        center = self._patch_center(data, center_xy)
        gx, gy = np.meshgrid(center[0] + self._axis, center[1] + self._axis)
        if self.waves:
            rise = self._patch_rise(center, gx, gy, t)
        else:
            rise = np.zeros(gx.shape)
        dz_dy, dz_dx = np.gradient(rise, step)
        heights = surface + rise
        verts = np.stack([gx, gy, heights], axis=-1).reshape(-1, 3)
        far = self._far_heights(t)
        if self.impact is not None:
            verts = self.impact.dress(verts, t)
        verts = self._hide_in_rock(verts)
        if self._film is not None and self.swe.t is not None:   # 계산은 첫 물리 스텝부터
            self._update_film(model)
        if self.beach is not None and self.beach.mesh is not None:
            self.beach.update(model, self._beach_eta(center, heights, far), t)
            # 해변 띠는 해변 물결 메시가 그린다. 바다 메시는 바로 그 아래에
            band = np.nonzero(verts[:, 0] > self.beach.x0 + 0.1)[0]
            under = self.beach.shown_at(verts[band, 0], verts[band, 1]) - BEACH_UNDER
            verts[band, 2] = np.minimum(verts[band, 2], under)
        verts = self._clear_boat(verts, data)
        z = verts[:, 2].reshape(gx.shape)
        dz_dx, dz_dy = self._join_patch_edge(center, gx, gy, z, dz_dx, dz_dy, far)
        normals = np.stack([-dz_dx, -dz_dy, np.ones_like(z)], -1).reshape(-1, 3)
        normals /= np.linalg.norm(normals, axis=1, keepdims=True)
        self.patch_z, self.patch_xy = z, (gx, gy)
        mesh_id, vadr, nadr, rot, pos = self._mesh
        off = self._far_xy[0].size
        model.mesh_vert[vadr + off:vadr + off + self._patch_n] = (np.stack([gx, gy, z], -1).reshape(-1, 3) - pos) @ rot
        model.mesh_normal[nadr + off:nadr + off + self._patch_n] = normals @ rot
        self._update_far(model, center, far)
        if viewer is not None:
            viewer.update_mesh(mesh_id)
            for extra in self.extra_meshes:
                viewer.update_mesh(extra)
        return mesh_id

    def _patch_rise(self, center, gx, gy, t):
        """패치 수면 높이 − 정수면 (행 = y, 열 = x).

        바깥 격자와 같은 방법: 시간 무관 부분 (A sin θ0, A cos θ0) 을 패치가 옮겨질 때만 (2 m 마다) 다시 만들고,
        프레임마다 행렬·벡터 곱 두 번. 매 프레임 성분 32 x 점 1만 개의 sin 을 구하던 것보다 수 ms 빠르다.
        해안 감쇠는 빼고 만들어 프레임마다 곱한다. 돌섬 얕은 물 상자 안 점은 바다에 직접 묻는다 (계산 결과).
        """
        sea = self.sea
        x, y = gx.ravel(), gy.ravel()
        factor = getattr(sea, '_factor', 1.0)
        cache = self._patch_cache
        key = (float(center[0]), float(center[1]))
        if cache is None or cache[0] != key or cache[3] <= 0:
            S, C, omega = [], [], []
            shores, sea.shores = sea.shores, []
            try:
                for gi, (_, _, kx, ky, w, ph, _) in enumerate(sea.groups):
                    A = np.asarray(Sea._static(sea, gi, x, y), float).reshape(len(kx), -1)
                    th0 = kx[:, None] * x + ky[:, None] * y + ph[:, None]
                    S.append(A * np.sin(th0))
                    C.append(A * np.cos(th0))
                    omega.append(w)
            finally:
                sea.shores = shores
                sea.__dict__.pop('_cache', None)      # 해안 감쇠 없이 계산한 큰 격자 진폭은 남기지 않는다
            inside = np.zeros(0, int)
            swe = self.swe
            if swe is not None:
                inside = np.nonzero(swe.contains(x, y))[0]
            cache = self._patch_cache = (key, (np.vstack(S), np.vstack(C), np.concatenate(omega), inside), None, factor)
        _, (S, C, omega, inside), _, made = cache
        k = factor / made
        eta = np.einsum('i,ij->j', np.cos(omega * t), S) - np.einsum('i,ij->j', np.sin(omega * t), C)
        if sea.shores and sea.a_ref > 0:
            eta = eta * sea._shore_factor(x, y)
        eta = k * eta
        swe = self.swe
        if len(inside) and swe is not None and swe.t is not None:
            eta[inside] = np.asarray(sea.eta(x[inside], y[inside], t), float).reshape(-1) - config.WaterParams.SURFACE_Z
        return eta.reshape(gx.shape)

    def _beach_eta(self, center, heights, far):
        """해변 물결이 쓸 바다 높이: 패치 안은 패치 (가장자리는 바깥 격자와 섞음), 밖은 바깥 격자."""
        step = W.WAVE_SURFACE_STEP
        x0, y0 = center[0] + self._axis[0], center[1] + self._axis[0]
        n = heights.shape[0]

        def patch_eta(x, y):   # 0.5 m 패치 위 보간 → 꼭짓점을 그대로 지난다
            u = np.clip((x - x0) / step, 0, n - 1.001)
            v = np.clip((y - y0) / step, 0, n - 1.001)
            i, j = u.astype(int), v.astype(int)
            fu, fv = u - i, v - j
            return (heights[j, i] * (1 - fu) * (1 - fv) + heights[j, i + 1] * fu * (1 - fv)
                    + heights[j + 1, i] * (1 - fu) * fv + heights[j + 1, i + 1] * fu * fv)

        def eta(x, y):
            if x.ndim == 2 and np.array_equal(x[0], x[-1]) and np.array_equal(y[:, 0], y[:, -1]):
                far_z, covered = self._far_at_grid(far, x[0], y[:, 0])
            else:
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

    def _join_patch_edge(self, center, gx, gy, z, dz_dx, dz_dy, far):
        """패치 가장자리 SEAM_BAND 에서 높이·기울기를 바깥 격자 면 (같은 자리 보간값) 으로 서서히 맞춘다.

        테두리에서는 두 면이 정확히 같아 이음선이 안 보인다. 해변 띠·바깥 격자 밖은 그대로. z 는 제자리에서 바꾼다.
        """
        keep = self._patch_keep(center, gx, gy)
        band = keep < 1.0
        if self.beach is not None:
            band &= gx <= self.beach.x0 + 0.1
        weights, covered = self._far_weights(gx[band], gy[band])   # 가장자리 띠의 점만, 가중치는 한 번
        idx = tuple(axis[covered] for axis in np.nonzero(band))
        if not len(idx[0]):
            return dz_dx, dz_dy
        weights = tuple(w[covered] for w in weights)
        k = keep[idx]
        X, _ = self._far_xy
        z[idx] = k * z[idx] + (1.0 - k) * self._far_apply(far, weights)
        dz_dx, dz_dy = dz_dx.copy(), dz_dy.copy()
        dz_dx[idx] = k * dz_dx[idx] + (1.0 - k) * self._far_apply(self._far_slopes[0].reshape(X.shape), weights)
        dz_dy[idx] = k * dz_dy[idx] + (1.0 - k) * self._far_apply(self._far_slopes[1].reshape(X.shape), weights)
        return dz_dx, dz_dy

    def _update_far(self, model, center, far):
        mesh_id, vadr, nadr, rot, pos = self._mesh
        X, Y = self._far_xy
        x, y = X.ravel(), Y.ravel()
        # 패치 안쪽(테두리 제외) 꼭짓점은 숨긴다: 테두리가 격자선 위라 패치 밖 삼각형은 하나도 안 내려간다
        half = W.WAVE_SURFACE_HALF - 1e-6
        deep = (np.abs(x - center[0]) < half) & (np.abs(y - center[1]) < half)
        z = far.ravel() - FAR_SINK * deep
        if self.beach is not None and self.beach.mesh is not None:
            # 해변 물결 구간: 해변 물결 메시가 물·모래를 다 그리므로 격자 면은 지형 아래로 숨긴다
            z[self._far_swash] = np.minimum(z[self._far_swash], self._far_swash_z)
            z[self._far_swash_edge] -= 0.04        # 해변 물결 첫 칸: 겹쳐 깜빡이지 않게 살짝만 아래
        slope_x, slope_y = self._far_slopes        # 법선은 숨기기 전 수면의 기울기로
        normals = np.column_stack([-slope_x, -slope_y, np.ones_like(slope_x)])
        normals /= np.linalg.norm(normals, axis=1, keepdims=True)
        verts = np.column_stack([x, y, z])
        n = len(verts)
        model.mesh_vert[vadr:vadr + n] = (verts - pos) @ rot
        model.mesh_normal[nadr:nadr + n] = normals @ rot

    def _clear_boat(self, verts, data):
        """배 안으로 물이 비치지 않게 갑판 둘레 수면을 갑판 아래로 누른다.

        배는 파도를 타지만 높이 0.2 m·길이 1.5 m 라, 0.5 m 메시가 갑판보다 높이 설 수 있다. 선체 발자국 둘레
        메시 대각선 하나 거리까지의 꼭짓점을 (기울어진) 갑판 면 아래로 → 선체 위로 뚫고 나오는 삼각형이 없다.
        """
        if self.body_id is None:
            return verts
        hull = config.Hull
        p = np.array(data.xpos[self.body_id])
        R = np.array(data.xmat[self.body_id]).reshape(3, 3)
        margin = W.WAVE_SURFACE_STEP * math.sqrt(2.0)
        local = (verts[:, :2] - p[:2]) @ R[:2, :2]
        near = (np.abs(local[:, 0]) <= hull.LENGTH / 2 + margin) & (np.abs(local[:, 1]) <= hull.BEAM / 2 + margin)
        if not near.any():
            return verts
        top = p + R[:, 2] * (hull.HEIGHT / 2)
        n = R[:, 2]
        deck = top[2] - (n[0] * (verts[near, 0] - top[0]) + n[1] * (verts[near, 1] - top[1])) / max(n[2], 0.2)
        verts[near, 2] = np.minimum(verts[near, 2], deck - BOAT_GAP)
        return verts

