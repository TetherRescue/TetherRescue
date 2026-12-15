"""1 물: 파도·복셀 부력·저항·부가질량 (담당: 미현).

설정값은 전부 config.WaterParams(물 설정)·config.Physics(밀도·중력)·config.Hull(선체)에서 읽는다.
물성 계수는 config에서 읽고, 복셀 적분의 수치 연산은 이 모듈에서 수행한다.
"""

import math

import numpy as np

from sim import config, frames
from sim.water.sea import Sea


# ─────────────────────────────────────────────────────────────
# 파도: 수면 높이
# ─────────────────────────────────────────────────────────────
def _sea(waves):
    """수면이 sim.water.sea.Sea 일 때만 그 계산을 쓴다."""
    return waves if isinstance(waves, Sea) else None


def wave_height(x, y, t, waves=config.WaterParams.WAVES_DEFAULT):
    """(x, y) 위치, t 초에서의 수면 높이 z [m] (월드 좌표, ENU).

    x, y 는 숫자 하나도, numpy 배열도 된다 (WaterAPI.WAVE_HEIGHT_VECTORIZED = True).
      - 숫자를 넣으면 숫자(float) 하나가 나온다.
      - 배열을 넣으면 같은 모양의 배열이 나온다. 예: 복셀 128개 위치를 한 번에 물어볼 수 있다.
    t 는 숫자 하나 (지금 시각).

    파도 = 사인파 성분들의 합. 성분 하나 = (진폭, 파장, 진행 방향, 위상)
      높이 = 진폭 · cos(파수 · (진행 방향으로 잰 거리) − 각진동수 · t + 위상)
      파수 = 2π / 파장,  각진동수 = sqrt(g · 파수)  ("깊은 물" 공식)
    waves=WaterParams.WAVES_CALM(빈 튜플)이면 어디서나 수면 높이 = SURFACE_Z.
    """
    sea = _sea(waves)
    if sea is not None:
        height = np.asarray(sea.eta(x, y, t), dtype=float)
        return float(height) if height.ndim == 0 else height
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    z = np.full(np.broadcast(x, y).shape, config.WaterParams.SURFACE_Z, dtype=float)

    g = config.Physics.GRAVITY
    for amp, length, direction, phase in waves:
        k = 2.0 * math.pi / length       # 파수: 1 m 당 물결이 몇 rad 만큼 바뀌나
        omega = math.sqrt(g * k)         # 각진동수: 1 초 당 몇 rad 만큼 오르내리나
        along = x * math.cos(direction) + y * math.sin(direction)  # 진행 방향으로 잰 거리
        z = z + amp * np.cos(k * along - omega * t + phase)

    return float(z) if z.ndim == 0 else z


def wave_orbital_velocity(x, y, z, t, waves=config.WaterParams.WAVES_DEFAULT):
    """(x, y, z) 위치, t 초에서 파도 때문에 움직이는 물 입자 속도 (u, v, w) [m/s] (월드 좌표). 2026-12-10 미현.

    선형(작은 진폭) 깊은 물 파도의 물 입자 속도. 성분 하나 = 높이 a·cos(θ) 일 때
      진행 방향 속도 = a·ω·e^(k·d)·cos(θ),  위아래 속도 = a·ω·e^(k·d)·sin(θ)   (θ = k·거리 − ω·t + 위상)
      d = 그 점이 지금 수면보다 얼마나 아래인가 (≤ 0). 수면 위 점은 수면 값(d = 0)을 쓴다.
        → 깊이 대신 "수면에서 잰 깊이"를 쓰는 늘이기(Wheeler 식)라, 마루 위로 올라간 점에서 e^(k·z) 가 커지지 않는다.
      마루 아래에서는 물이 파도 진행 방향으로, 골 아래에서는 반대로 움직이고, 수면 위아래 속도는 수면이 오르내리는 속도와 같다.
    sim.water.sea.Sea 이면 그 객체의 orbital 을 쓴다 (같은 식, 성분이 많을 뿐). 잔잔한 물(빈 튜플)은 0.
    출처: Dean & Dalrymple, "Water Wave Mechanics for Engineers and Scientists" (1991) 4장 선형 파 이론.
    돌려주는 값: 모양 (3,) + x 모양 배열.
    """
    sea = _sea(waves)
    if sea is not None:
        return np.asarray(sea.orbital(x, y, z, t), dtype=float)
    x, y, z = np.broadcast_arrays(np.asarray(x, float), np.asarray(y, float), np.asarray(z, float))
    velocity = np.zeros((3,) + x.shape)
    if not waves:
        return velocity
    depth = np.minimum(z - np.asarray(wave_height(x, y, t, waves), dtype=float), 0.0)
    g = config.Physics.GRAVITY
    for amp, length, direction, phase in waves:
        k = 2.0 * math.pi / length
        omega = math.sqrt(g * k)
        theta = k * (x * math.cos(direction) + y * math.sin(direction)) - omega * t + phase
        speed = amp * omega * np.exp(k * depth)
        along = speed * np.cos(theta)
        velocity[0] += along * math.cos(direction)
        velocity[1] += along * math.sin(direction)
        velocity[2] += speed * np.sin(theta)
    return velocity


def wave_slope(x, y, t, waves=config.WaterParams.WAVES_DEFAULT):
    """수면 기울기 (∂z/∂x, ∂z/∂y) [m/m]. wave_height 를 x, y 로 미분한 값 (화면 수면의 법선 계산용)."""
    if _sea(waves) is not None:
        step = 0.5
        here = wave_height(x, y, t, waves)
        return (wave_height(np.asarray(x) + step, y, t, waves) - here) / step, (
            wave_height(x, np.asarray(y) + step, t, waves) - here) / step
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    shape = np.broadcast(x, y).shape
    dz_dx, dz_dy = np.zeros(shape), np.zeros(shape)
    g = config.Physics.GRAVITY
    for amp, length, direction, phase in waves:
        k = 2.0 * math.pi / length
        omega = math.sqrt(g * k)
        along = x * math.cos(direction) + y * math.sin(direction)
        s = -amp * k * np.sin(k * along - omega * t + phase)   # ∂z/∂(진행 방향 거리)
        dz_dx = dz_dx + s * math.cos(direction)
        dz_dy = dz_dy + s * math.sin(direction)
    return dz_dx, dz_dy


# ─────────────────────────────────────────────────────────────
# 회전 감쇠: 감쇠비 → 계수
# ─────────────────────────────────────────────────────────────
def restoring_stiffness(mass):
    """배를 살짝 기울였을 때 되돌아오려는 힘의 세기 k [N·m/rad] = (roll, pitch).

    벽이 곧은 선체(config.Hull, 위에서 본 모양 hull_contains) 공식:
      흘수 T = m / (rho · A)                # 물에 잠기는 깊이. A = Hull.WATERPLANE_AREA
      KB = T / 2                            # 바닥 → 부력 중심 (잠긴 부분의 가운데)
      BM = I / V                            # 부력 중심 → 메타센터. I = Hull.WATERPLANE_INERTIA (roll, pitch),
                                            #   V = m / rho. 상자면 I = L·B³/12 → BM = B² / (12 · T)
      KG = HEIGHT / 2 + COM_z               # 바닥 → 무게중심 (원점이 상자 중심, COM_z 는 원점 기준)
      GM = KB + BM − KG                     # 메타센터 높이: 클수록 오뚝이처럼 잘 일어남
      k  = m · g · GM

    mass 는 MuJoCo 모델에서 읽은 배 무게(body_subtreemass)를 넣는다.
    GM ≤ 0 이면 배가 스스로 일어나지 못해 뒤집히는 설계라 바로 에러.
    """
    rho = config.Physics.RHO_WATER
    g = config.Physics.GRAVITY
    H = config.Hull.HEIGHT
    volume = mass / rho

    draft = volume / config.Hull.WATERPLANE_AREA
    kb = draft / 2.0
    kg = H / 2.0 + config.Hull.COM[2]

    stiffness = []
    for name, inertia in zip(("roll", "pitch"), config.Hull.WATERPLANE_INERTIA):
        gm = kb + inertia / volume - kg
        if gm <= 0:
            raise ValueError(
                f"{name} 메타센터 높이 GM = {gm:.3f} m ≤ 0 → 기울면 되돌아오지 못하고 뒤집힘. "
                "무게중심(Hull.COM)을 낮추거나 선체 크기를 확인할 것."
            )
        stiffness.append(mass * g * gm)
    return tuple(stiffness)


def rot_drag_linear(mass, inertia):
    """회전 속도에 비례하는 저항 계수 [N·m·s/rad] = (roll, pitch, yaw).

    roll·pitch: 감쇠비 WaterParams.ROT_DAMPING_RATIO 에서 c = 2 · zeta · sqrt(k · I) 로 계산.
    yaw: 되돌아오려는 힘이 없어 감쇠비를 쓸 수 없으므로 WaterParams.ROT_DRAG_LINEAR[2] 를 그대로 쓴다.

    mass    = 배 무게 [kg]           (MuJoCo model.body_subtreemass)
    inertia = (roll, pitch, yaw) 관성 [kg·m²]  (MuJoCo model.body_inertia)
    """
    coeffs = []
    for zeta, k, inertia_axis in zip(config.WaterParams.ROT_DAMPING_RATIO, restoring_stiffness(mass), inertia):
        coeffs.append(2.0 * zeta * math.sqrt(k * inertia_axis))
    coeffs.append(config.WaterParams.ROT_DRAG_LINEAR[2])
    return tuple(coeffs)


def voxel_restoring_stiffness(points_b, cell_size, cell_volume, mass, com_b, tilt=1e-3):
    """복셀 몸체를 잔잔한 물에 띄웠을 때 기울면 되돌아오려는 세기 k [N·m/rad] = (roll, pitch). 무게중심 기준.

    사람처럼 모양이 불규칙해 restoring_stiffness(상자 선체 공식)를 못 쓰는 몸체용 (2026-12-15).
      1) 몸체 z 축이 위를 향한 자세에서, 잠긴 부피 × ρ = 질량 이 되는 높이를 이분법으로 찾는다
      2) 몸체 x·y 축으로 ±tilt 만큼 돌려 무게중심 둘레 부력 토크를 재고, k = −dτ/dθ (가운데 차분)
    칸은 수면이 칸 높이 안을 지나면 잠긴 높이 비율만큼 잠긴 것으로 본다 (voxel_buoyancy 와 같은 근사).

    points_b    : (칸 수, 3) 칸 중심 (몸체 좌표)
    cell_size   : 칸 크기 (x, y, z) [m]
    cell_volume : 칸 부피 [m³]
    mass        : 물이 떠받치는 질량 [kg]
    com_b       : 무게중심 (몸체 좌표)
    """
    rho, g = config.Physics.RHO_WATER, config.Physics.GRAVITY
    rel = np.asarray(points_b, dtype=float) - np.asarray(com_b, dtype=float)
    height = float(np.asarray(cell_size, dtype=float)[2])

    def lift(z):
        return rho * g * cell_volume * np.clip(0.5 - z / height, 0.0, 1.0)

    if lift(rel[:, 2] - rel[:, 2].max() - height).sum() < mass * g:
        raise ValueError("복셀 부피가 질량을 떠받치지 못함 → 가라앉는 몸체라 복원 강성을 정할 수 없음.")
    low, high = -rel[:, 2].max() - height, -rel[:, 2].min() + height  # 무게중심 높이: 다 잠김 ~ 다 나옴
    for _ in range(60):
        mid = 0.5 * (low + high)
        if lift(rel[:, 2] + mid).sum() > mass * g:
            low = mid
        else:
            high = mid
    offset = 0.5 * (low + high)
    stiffness = []
    for axis in (0, 1):
        torque = []
        for angle in (tilt, -tilt):
            c, s = math.cos(angle), math.sin(angle)
            rot = (np.array([[1, 0, 0], [0, c, -s], [0, s, c]]) if axis == 0
                   else np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]]))
            p = rel @ rot.T
            f = lift(p[:, 2] + offset)
            # 위쪽 힘 (0, 0, f) 의 토크 r × F: x 성분 = y·f, y 성분 = −x·f
            torque.append((p[:, 1] * f).sum() if axis == 0 else -(p[:, 0] * f).sum())
        stiffness.append(-(torque[0] - torque[1]) / (2 * tilt))
    return tuple(stiffness)


def rescue_rot_drag_linear(pitch_stiffness, pitch_inertia):
    """사람 회전 선형 저항 계수 [N·m·s/rad] = (roll, pitch, yaw).

    pitch 는 감쇠비 RescueWater.PITCH_DAMPING_RATIO 에서 c = 2 · ζ · sqrt(k · I) 로 계산 (2026-12-15).
    roll·yaw 는 RescueWater.ROT_DRAG_LINEAR 숫자 그대로 (이유는 config 주석).
    k ≤ 0 이면 몸이 앞뒤로 뒤집히는 모양이라 바로 에러.
    """
    if not pitch_stiffness > 0 or not pitch_inertia > 0:
        raise ValueError(f"사람 pitch 복원 강성·관성은 양수여야 함 (k={pitch_stiffness}, I={pitch_inertia}).")
    roll, _, yaw = config.RescueWater.ROT_DRAG_LINEAR
    pitch = 2.0 * config.RescueWater.PITCH_DAMPING_RATIO * math.sqrt(pitch_stiffness * pitch_inertia)
    return roll, pitch, yaw


# ─────────────────────────────────────────────────────────────
# 복셀 부력: 선체를 작은 상자로 잘라 칸마다 잠긴 만큼 부력을 건다
# ─────────────────────────────────────────────────────────────
# 부력용 수면 높이를 계산하는 격자 간격 [m] (2026-12-03).
#   파장(Tp 4 s → 주 파장 약 25 m, 가장 짧은 성분 약 3.7 m)에 비해 몸체가 작아서, 몸 위 수면은 거의 기울어진 판이다.
#   칸(사람 1284개)마다 파도 성분을 모두 더하는 대신 0.5 m 격자 점에서만 계산하고 칸은 이중 선형 보간한다.
BUOYANCY_SURFACE_STEP = 0.5


def sparse_surface(x, y, t, sea, step=BUOYANCY_SURFACE_STEP):
    """점들(x, y)의 수면 높이를 그 점들을 덮는 성긴 격자에서 계산해 이중 선형 보간한다.

    격자 = 점들의 월드 x·y 범위를 step 이하 간격으로 나눈 것 (축마다 2점 이상).
    격자 점이 원래 점보다 많아지면, 또는 SweSea 의 얕은 물 계산 상자에 걸치면 점마다 그대로 계산한다
      (바위에 부딪힌 물은 짧은 거리에서 갑자기 바뀌어 보간이 맞지 않는다).
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if x.size == 0:
        return np.asarray(sea.eta(x, y, t), dtype=float)
    x0, x1, y0, y1 = float(x.min()), float(x.max()), float(y.min()), float(y.max())
    swe = getattr(sea, 'swe', None)
    if swe is not None and swe.t is not None:
        bx0, bx1, by0, by1 = swe.bounds
        if x1 >= bx0 and x0 <= bx1 and y1 >= by0 and y0 <= by1:
            return np.asarray(sea.eta(x, y, t), dtype=float)
    nx = max(2, math.ceil((x1 - x0) / step) + 1)
    ny = max(2, math.ceil((y1 - y0) / step) + 1)
    if nx * ny >= x.size:
        return np.asarray(sea.eta(x, y, t), dtype=float)
    # 격자 간격 (범위가 0 인 축은 아무 값이나 → 모든 점이 첫 칸)
    sx = (x1 - x0) / (nx - 1) or 1.0
    sy = (y1 - y0) / (ny - 1) or 1.0
    gx = np.repeat(x0 + sx * np.arange(nx), ny)       # 격자 점 순서: x 가 바깥, y 가 안쪽 (k = i·ny + j)
    gy = np.tile(y0 + sy * np.arange(ny), nx)
    z = np.asarray(sea.eta(gx, gy, t), dtype=float).ravel()
    # 칸이 속한 격자 칸 (i, j) 와 그 안 위치 (fu, fv)
    u = (x - x0) * (1.0 / sx)
    v = (y - y0) * (1.0 / sy)
    i = np.minimum(u.astype(np.intp), nx - 2)
    j = np.minimum(v.astype(np.intp), ny - 2)
    fu, fv = u - i, v - j
    k = i * ny + j
    z00, z10, z01, z11 = z.take(k), z.take(k + ny), z.take(k + 1), z.take(k + ny + 1)
    low = z00 + fu * (z10 - z00)
    high = z01 + fu * (z11 - z01)
    return low + fv * (high - low)


def make_voxels(size=None, res=None):
    """선체 상자를 res = (nx, ny, nz) 칸으로 자른다.

    돌려주는 값
      centers_b : (칸 수, 3) 배열. 칸 중심 위치 (몸체 좌표, 원점 = 선체 상자 중심)
      cell_size : (dx, dy, dz) 칸 하나의 길이·폭·높이 [m]
      cell_volume : 칸 하나의 부피 [m³]
    size 를 안 주면 config.Hull (길이, 폭, 높이), res 를 안 주면 WaterParams.VOXEL_RES.
    """
    if size is None:
        size = (config.Hull.LENGTH, config.Hull.BEAM, config.Hull.HEIGHT)
    if res is None:
        res = config.WaterParams.VOXEL_RES

    cell_size = np.array(size, dtype=float) / np.array(res)
    # 축마다 칸 중심 좌표: 예) 길이 2.4 m 를 8칸 → −1.05, −0.75, …, +1.05
    axes = [(np.arange(n) + 0.5) * d - s / 2 for n, d, s in zip(res, cell_size, size)]
    gx, gy, gz = np.meshgrid(*axes, indexing="ij")
    centers_b = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=1)
    return centers_b, cell_size, float(np.prod(cell_size))


def make_hull_voxels(size=None, res=None):
    """선체 모양(config.hull_contains)에 맞춘 부분 복셀. 돌려주는 값은 make_voxels 와 같은 (중심, 칸 크기, 칸 부피)지만
    칸 부피가 칸마다 다른 배열이다 (2026-12-01).

    칸을 위에서 보고 선체가 덮는 비율(0~1)만큼만 부피를 주고, 중심은 덮인 부분의 가운데로 옮긴다.
    선체를 하나도 안 덮는 칸은 버린다. 벽이 곧은 선체라 비율은 위에서 본 모양으로만 정하고 모든 층에 같게 쓴다.
    → 다리·곡선이 칸 경계와 안 맞아도 넓이·부력 중심이 실제 모양과 맞음 (칸 중심 하나로 정하면 no_tube 넓이 −6%).
    """
    if size is None:
        size = (config.Hull.LENGTH, config.Hull.BEAM, config.Hull.HEIGHT)
    if res is None:
        res = config.WaterParams.VOXEL_RES
    centers_b, cell_size, cell_volume = make_voxels(size=size, res=res)
    cx, cy, cover = config.hull_cell_cover(size[:2], res[:2])
    # make_voxels 는 (x, y, z) 순서로 펼침 → x·y 칸 값을 z 층 수만큼 반복하면 칸 순서와 맞음
    nz = int(res[2])
    cover = np.repeat(cover.ravel(), nz)
    centers_b = centers_b.copy()
    centers_b[:, 0] = np.repeat(cx.ravel(), nz)
    centers_b[:, 1] = np.repeat(cy.ravel(), nz)
    keep = cover > 0
    return centers_b[keep], cell_size, cell_volume * cover[keep]


def total_voxel_volume(voxels):
    """복셀 부피 합 [m³]. 칸 부피가 숫자 하나(사람·환)든 칸마다 다른 배열(선체 부분 복셀)이든 같게 센다."""
    centers_b, _, cell_volume = voxels
    return float(np.sum(np.broadcast_to(cell_volume, (len(centers_b),))))


def voxel_buoyancy(data, body_id, t=None, waves=config.WaterParams.WAVES_DEFAULT, voxels=None,
                   gravity=config.Physics.GRAVITY):
    """지금 MuJoCo 상태(data)에서 몸체의 칸마다 부력과 작용점 (월드 좌표).

    data    : MuJoCo MjData. 몸체의 현재 위치·기울기가 들어 있다
    body_id : body 번호. bind 때 한 번 찾아 둔 값
    t       : 시각 [s] (파도 계산용). 안 주면 data.time (시뮬레이션 현재 시각)
    voxels  : (칸 중심(몸체 좌표), 칸 크기, 칸 부피). 안 주면 선체 make_hull_voxels().
              칸 부피는 숫자 하나 또는 칸마다 다른 배열 (선체 부분 복셀)
              배 모양은 안 변하니 bind 때 한 번 만들어 넘기면 됨
    gravity : 중력 크기 [m/s²]. Water 는 MuJoCo model.opt.gravity 크기를 넘긴다

    돌려주는 값
      forces_w : (칸 수, 3) 칸마다 부력. 위쪽(+z)만 있음
      points_w : (칸 수, 3) 칸마다 부력을 거는 점 = 그 칸에서 잠긴 부분의 가운데
      submerged_volume : 잠긴 부피 합 [m³]

    좌표 변환은 직접 계산하지 않고 전부 sim/frames.py 함수로 한다 (노션 06 문제 2, 동경 요청).
      각자 회전행렬을 곱하면 축이 어긋나도 오류 없이 조용히 틀리기 때문.
    """
    centers_b, cell_size, cell_volume = voxels if voxels is not None else make_hull_voxels()
    if t is None:
        t = data.time

    # 1) 칸 중심을 월드 좌표로 옮기기
    #    centers_b = "배 기준" 위치 (예: 배 중심에서 앞으로 1 m, 왼쪽 0.3 m)
    #    centers_w = "세상 기준" 위치 (예: 동쪽 5 m, 북쪽 2 m, 높이 −0.05 m)
    #    point_body_to_world 가 배의 기울기만큼 돌리고 배 위치만큼 옮겨 준다. 128 칸을 (128, 3) 배열로 한 번에.
    centers_w = frames.point_body_to_world(data, body_id, centers_b)

    # 2) 칸마다 그 자리의 수면 높이 (128 칸을 한 번에)
    #    Sea(불규칙 파도 등)는 몸체를 덮는 성긴 격자에서만 계산하고 칸은 보간한다 (sparse_surface)
    sea = _sea(waves)
    if sea is not None:
        surface = sparse_surface(centers_w[:, 0], centers_w[:, 1], t, sea)
    else:
        surface = wave_height(centers_w[:, 0], centers_w[:, 1], t, waves)

    # 3) 칸의 "위아래 폭" 구하기
    #    똑바로 떠 있으면 칸 높이 dz(0.1 m) 그대로지만, 배가 기울면 칸도 비스듬해져서
    #    맨 아래 꼭짓점 ~ 맨 위 꼭짓점의 높이 차이가 커진다.
    #    칸의 세 모서리(앞뒤 dx, 좌우 dy, 위아래 dz)를 각각 세상 방향으로 돌려 보고,
    #    그 모서리들이 위아래로 얼마나 서 있는지(z 성분 크기)를 더하면 된다.
    #      body_to_world = 방향만 돌리는 함수 (위치 이동 없음) → 모서리 "방향·길이" 변환에 맞음
    edges_b = np.diag(cell_size)   # 행 0 = (dx,0,0) 앞뒤 모서리, 행 1 = (0,dy,0) 좌우, 행 2 = (0,0,dz) 위아래
    height = sum(abs(frames.body_to_world(data, body_id, edge_b)[2]) for edge_b in edges_b)

    # 4) 잠긴 비율 = (수면 − 칸 바닥) ÷ 칸 위아래 폭, 0 ~ 1 로 자름
    #    0 = 물 밖, 1 = 완전히 잠김, 0.3 = 아래쪽 30% 만 잠김
    bottom = centers_w[:, 2] - height / 2
    fraction = np.clip((surface - bottom) / height, 0.0, 1.0)

    # 5) 부력 = 잠긴 부피 × 물 밀도 × g, 방향은 위 (+z). 중력은 크기만 양수로 적기로 함
    #    부력은 원래 "세상 기준 위쪽"이라 월드 좌표에서 바로 만든다 (변환 필요 없음)
    volume = fraction * cell_volume
    forces_w = np.zeros_like(centers_w)
    forces_w[:, 2] = config.Physics.RHO_WATER * gravity * volume

    # 6) 작용점: 칸 중심 대신 "잠긴 부분의 가운데" 높이 (반쯤 잠긴 칸은 아래쪽에 걸림)
    #    → 기울었을 때 되돌리는 힘(토크)이 더 정확해진다
    points_w = centers_w.copy()
    points_w[:, 2] = bottom + fraction * height / 2

    return forces_w, points_w, float(volume.sum())


# ─────────────────────────────────────────────────────────────
# 물 저항: 배가 움직이면 물이 반대 방향으로 브레이크를 건다
# ─────────────────────────────────────────────────────────────
# 저항은 세 가지를 더한 것이다.
#   ① 선형 저항   F = −c · v                  느릴 때 주로 작용 (배를 완전히 멈추게 해 줌)
#   ② 2차 저항    F = −½·ρ·Cd·A · |v| · v     빠를 때 주로 작용 (속도 2배 → 힘 4배)
#   ③ 감쇠        c = 2·ζ·√(m·k)              위아래 출렁임·좌우앞뒤 기울기를 멈추게 함 (①의 계수를 감쇠비로 정한 것)
# 축마다 따로 계산한다. 배는 앞으로는 잘 나가고 옆으로는 잘 안 밀리듯, 방향마다 저항이 다르기 때문.
#   이동 축 순서: (surge 앞뒤, sway 좌우, heave 위아래)   — 배 기준(몸체 좌표, FLU)
#   회전 축 순서: (roll 좌우 기울기, pitch 앞뒤 기울기, yaw 방향 돌기)


def heave_damping(mass, area=None, gravity=config.Physics.GRAVITY):
    """위아래 출렁임을 멈추게 하는 선형 계수 c [N·s/m] (감쇠비 HEAVE_DAMPING_RATIO 에서 계산).

    배를 살짝 눌렀다 놓으면 용수철처럼 위아래로 출렁인다.
      용수철 세기 k = ρ · g · A   (1 m 더 잠기면 부력이 이만큼 늘어남 = 수면에 닿은 면적 A × ρg)
      무게       m = 배 무게
    감쇠비 ζ 로 "얼마나 빨리 멎을지"를 정하면 필요한 계수는 c = 2 · ζ · √(m · k).
    → 배 무게·크기가 바뀌어도 출렁임이 멎는 빠르기는 그대로 유지된다.
    area 를 안 주면 Hull.WATERPLANE_AREA. Water 는 MuJoCo 모델의 중력을 넘긴다.
    """
    if area is None:
        area = config.Hull.WATERPLANE_AREA
    k = config.Physics.RHO_WATER * gravity * area
    return 2.0 * config.WaterParams.HEAVE_DAMPING_RATIO * math.sqrt(mass * k)


def drag_coefficients(linear, angular, cd, angular_quad, dimensions, area=None):
    """완전히 잠겼을 때 기준 저항 계수. 몸 모양은 안 변하니 bind 때 한 번만 부르면 됨.

    linear       : 이동 선형 계수 (surge, sway, heave)       [N·s/m]
    angular      : 회전 선형 계수 (roll, pitch, yaw)         [N·m·s/rad]
    cd           : 이동 항력 계수 Cd (surge, sway, heave)
    angular_quad : 회전 2차 계수 (roll, pitch, yaw)          [N·m·s²/rad²]
    dimensions   : 몸체 상자 크기 (길이, 폭, 높이) [m]
    area         : 축별 정면 면적 (x, y, z) [m²]. 주면 상자 면적 대신 쓴다.
                   사람·구명환은 buoyancy.projected_areas (복셀 그림자 넓이), 배는 None (상자 면적).
                   (2026-12-04, 미현) 팔 벌린 사람·가운데 빈 고리는 상자 면적이 실제의 2~5배라서.

    돌려주는 dict (모두 길이 3 배열, 축 순서는 위 설명 참고)
      lin      : 이동 선형 계수 c        [N·s/m]       → F = −lin · v
      quad     : 이동 2차 계수 ½·ρ·Cd·A  [N·s²/m²]     → F = −quad · |v| · v   (A = 완전히 잠긴 면적)
      rot_lin  : 회전 선형 계수          [N·m·s/rad]   → τ = −rot_lin · ω
      rot_quad : 회전 2차 계수           [N·m·s²/rad²] → τ = −rot_quad · |ω| · ω
    잠긴 정도에 맞춘 값은 wetted_drag() 로 매 스텝 만든다.
    """
    coeffs = np.asarray([linear, angular, cd, angular_quad], dtype=float)
    if coeffs.shape != (4, 3) or not np.isfinite(coeffs).all() or np.any(coeffs < 0):
        raise ValueError("물 저항 계수는 유한한 0 이상 값이어야 합니다.")
    if area is None:
        L, B, H = dimensions
        # 각 방향에서 "물을 정면으로 미는 면적" A [m²]: 앞뒤 = 폭 × 높이, 좌우 = 길이 × 높이, 위아래 = 길이 × 폭
        area = np.array([B * H, L * H, L * B])
    else:
        area = np.asarray(area, dtype=float)
        if area.shape != (3,) or not np.isfinite(area).all() or np.any(area < 0):
            raise ValueError("저항 면적은 유한한 0 이상 값 3개여야 합니다.")
    return {
        "lin": coeffs[0],
        "quad": 0.5 * config.Physics.RHO_WATER * coeffs[2] * area,  # ½ · ρ · Cd · A (속도만 빼고 미리 곱함)
        "rot_lin": coeffs[1],
        "rot_quad": coeffs[3],
    }


def boat_drag_coefficients(mass, inertia, size=None, gravity=config.Physics.GRAVITY):
    """선체 기준 저항 계수 (drag_coefficients 에 선체 값을 채운 것).

    선형 계수: 앞뒤·좌우는 config 숫자, 위아래는 감쇠비로 계산 (config 에서 None 으로 비워 둔 칸).
    회전 선형: roll·pitch 는 감쇠비로 계산, yaw 는 config 숫자 (rot_drag_linear).
    size 를 안 주면 config.Hull (길이, 폭, 높이).
    """
    if size is None:
        size = (config.Hull.LENGTH, config.Hull.BEAM, config.Hull.HEIGHT)
    surge_lin, sway_lin, _ = config.WaterParams.DRAG_LINEAR
    linear = (surge_lin, sway_lin, heave_damping(mass, gravity=gravity))
    return drag_coefficients(linear, rot_drag_linear(mass, inertia), config.WaterParams.DRAG_CD,
                             config.WaterParams.ROT_DRAG_QUAD, size)


def wetted_drag(coeffs, wet_ratio, damping_scale, flat_axis=2):
    """잠긴 정도에 맞춰 저항 계수를 줄인다. 물 밖으로 나오면 저항이 사라진다.

    wet_ratio     : 잠긴 부피 ÷ 전체 부피 (0 ~ 1). 2차 항 중 앞뒤·옆(surge·sway) 면적을 이만큼 줄인다
                    (똑바로 떠 있으면 높이 × wet_ratio = 흘수 → 앞면 넓이 = 폭 × 흘수)
    damping_scale : min(1, 잠긴 부피 × ρ ÷ 질량). 평형 잠김량 이상이면 1 → 감쇠비 계약값 그대로.
                    선형 항, 회전 항, heave 2차 항에 곱한다

    heave(위아래) 2차 항은 wet_ratio 로 줄이지 않는다.
      위아래로 물을 미는 면은 바닥(길이 × 폭)이라, 얼마나 잠겼든 넓이가 같기 때문.
      (wet_ratio 를 곱하면 흘수 상태에서 바닥 넓이가 약 1/8 로 줄어든 것처럼 계산됨)
      물 밖으로 나오면 사라지도록 damping_scale 만 곱한다.
    flat_axis     : 그렇게 다루는 몸체 축 (물에 누웠을 때 위아래가 되는 축). 배·사람 2 (z)
    """
    quad_scale = np.full(3, float(wet_ratio))
    quad_scale[flat_axis] = damping_scale
    return {
        "lin": coeffs["lin"] * damping_scale,
        "quad": coeffs["quad"] * quad_scale,
        "rot_lin": coeffs["rot_lin"] * damping_scale,
        "rot_quad": coeffs["rot_quad"] * damping_scale,
    }


def drag_b(vel_b, omega_b, coeffs):
    """배 기준(몸체 좌표) 속도를 넣으면 배 기준 저항 힘·토크를 돌려준다. 좌표 변환 없는 순수 계산.

    vel_b   : 물에 대한 배의 이동 속도 (앞뒤, 좌우, 위아래) [m/s]
    omega_b : 배의 회전 속도 (roll, pitch, yaw) [rad/s]
    coeffs  : drag_coefficients() 결과

    공식 (축마다 따로)
      힘  F = −lin · v − quad · |v| · v
      토크 τ = −rot_lin · ω − rot_quad · |ω| · ω
    부호가 항상 "−" 라서 저항은 언제나 움직이는 반대 방향이다.
    |v| · v 로 쓰는 이유: v² 는 항상 양수라 방향을 잃는데, |v|·v 는 크기는 v² 이면서 부호는 v 를 따라감.
    """
    v = np.asarray(vel_b, dtype=float)
    w = np.asarray(omega_b, dtype=float)
    force_b = -coeffs["lin"] * v - coeffs["quad"] * np.abs(v) * v
    torque_b = -coeffs["rot_lin"] * w - coeffs["rot_quad"] * np.abs(w) * w
    return force_b, torque_b


def water_drag(model, data, body_id, coeffs, heave_world_only=False, flow_w=None):
    """지금 MuJoCo 상태에서 배가 받는 물 저항 (월드 좌표). 힘은 무게중심에 작용한다.

    heave_world_only: True 면 몸체 z 축(heave) 저항을 세상 위아래 속도로만 계산하고, 그 힘도 세상 위아래로만 건다
      (아래 3-1, 5-1).
      몸체 z 축이 위를 향한다고 가정하는 보정이라 배에만 쓴다. 사람·구명환은 몸체 축이 어디로든 누울 수 있어
      (예: 착수한 환은 몸체 z 축이 옆을 향함) 켜면 그 축의 저항이 사라진다 → 기본값 False.

    순서
      1) 배 속도를 세상 기준으로 받는다 (무게중심의 이동 속도, 회전 속도)
      2) 해류를 뺀다 → "물에 대한" 속도. 물과 같이 떠내려가면 저항이 없어야 하므로
      3) 배 기준으로 돌린다 → 앞뒤·좌우·위아래로 나눠 계산하기 위해
      4) 축마다 저항 계산 (drag_b)
      5) 다시 세상 기준으로 돌린다 → ForceAccumulator 에는 월드 좌표만 넣는 규칙
    좌표 변환은 전부 sim/frames.py 함수로 한다 (직접 회전행렬 곱하지 않기).

    돌려주는 값: (force_w, torque_w). acc.add(body_id, force_w, torque_w) 로 넣으면 됨
      (point_w 를 안 주면 ForceAccumulator 가 무게중심에 건다 → body_velocity_w 도 무게중심 기준이라 맞음)

    flow_w: 물 속도 (월드) [m/s]. None 이면 해류(WATER_VELOCITY_W)만.
      Water.add_forces 는 해류 + 파도 물 입자 속도(wave_orbital_velocity)를 넘긴다 (2026-12-10).
    """
    # 1) 세상 기준 속도. ⚠️ mj_objectVelocity(..., 1) 을 직접 쓰지 않는다 (PoC 발산 원인) → frames 함수만
    vel_w, omega_w = frames.body_velocity_w(model, data, body_id)

    # 2) 물에 대한 속도 = 배 속도 − 물 속도 (해류 + 파도 물 입자). 회전은 물이 돌지 않으므로 그대로
    if flow_w is None:
        flow_w = config.WaterParams.WATER_VELOCITY_W
    rel_vel_w = vel_w - np.asarray(flow_w, dtype=float)

    # 3) 배 기준으로 돌리기 (방향만 돌림)
    rel_vel_b = frames.world_to_body(data, body_id, rel_vel_w)
    omega_b = frames.world_to_body(data, body_id, omega_w)

    # 3-1) heave(위아래) 저항은 "실제로 위아래로 움직이는 속도"로만 계산한다 (2026-11-20, 동경 님 고속 문제 제기).
    #   배가 기울면 앞으로 가는 속도 일부가 배 기준 z 축에 섞인다. 이걸 그대로 쓰면 큰 heave 계수
    #   (바닥 전체 넓이 · Cd 1.5, 감쇠비 선형 항)가 앞으로 달리는 배를 위로 밀어 올리는 가짜 양력이 되어,
    #   고속에서 배가 뜨고 → 잠긴 부피가 줄어 저항이 줄고 → 더 빨라지는 되먹임으로 물 밖까지 날아갔다.
    #   → 월드 위아래 속도만 배 기준으로 돌려 heave 칸에 쓴다. 앞으로 달릴 때 생기는 활주 양력은 따로 넣는다.
    #   배에만 적용 (heave_world_only). 사람·구명환에 쓰면 몸체 z 축이 옆을 향할 때 그 방향 저항이 0 이 되어,
    #   착수한 환이 멈추지 않고 미끄러졌다 (2026-11-20, 발사 미션 ATTACH 시간 초과의 원인).
    if heave_world_only:
        rel_vel_b[2] = frames.world_to_body(data, body_id, np.array([0.0, 0.0, rel_vel_w[2]]))[2]

    # 4) 축마다 저항
    force_b, torque_b = drag_b(rel_vel_b, omega_b, coeffs)

    # 5) 세상 기준으로 되돌리기
    # 5-1) heave_world_only 면 heave 힘도 세상 위아래(월드 z)로만 건다 (2026-11-24, 채연 님 월미도 견인 시간 초과 분석).
    #   몸체 z 축으로 되돌리면 배가 기운 만큼 옆으로 미는 성분이 생긴다. 파도 속에서는 배의 위아래 속도와 기울기가
    #   같은 박자로 바뀌어 이 옆 성분이 상쇄되지 않고 쌓였다 → 추력 0 인데 파도를 거슬러 0.61 m/s 표류.
    #   그래서 예전 힘(몸체 z 방향)에서 월드 위아래 몫만 남기고 옆 몫은 뺀다: 월드 z 힘 = heave 힘 × up,
    #   up = 몸체 z 축의 월드 z 성분 (똑바로 1, 기울면 cosθ, 뒤집히면 −1 → 뒤집혀도 부호가 맞다).
    #   heave 속도도 up × vz 라서 힘 · 속도 = −c·up²·vz² ≤ 0 → 언제나 위아래 움직임만 멈추는 감쇠기 (표류 0.013 m/s).
    #   똑바로 떠 있으면 up = 1 이라 결과가 같다.
    if heave_world_only:
        up = frames.body_to_world(data, body_id, np.array([0.0, 0.0, 1.0]))[2]
        heave_b = force_b[2]
        force_b = force_b.copy()
        force_b[2] = 0.0
        force_w = frames.body_to_world(data, body_id, force_b) + np.array([0.0, 0.0, heave_b * up])
    else:
        force_w = frames.body_to_world(data, body_id, force_b)
    torque_w = frames.body_to_world(data, body_id, torque_b)
    return force_w, torque_w


# ─────────────────────────────────────────────────────────────
# 고속 활주 양력: 빨리 달리는 배가 물을 아래로 밀어내며 떠오르는 힘 (2026-11-21, 동경 님 요청 1)
# ─────────────────────────────────────────────────────────────
def planing_lift(data, body_id, voxels, forces_w, gravity, vel_b, waves=()):
    """활주 양력 (월드 좌표 힘, 작용점). 힘이 없으면 (None, None).

    voxels   : 이 몸체의 (칸 중심(몸체 좌표), 칸 크기, 칸 부피). Water.targets 의 값
    forces_w : voxel_buoyancy 가 돌려준 칸별 부력 → 칸마다 얼마나 잠겼는지 거꾸로 구하는 데 씀
    gravity  : 중력 크기 [m/s²]
    vel_b    : 물에 대한 무게중심 속도 (몸체 좌표) [m/s]
    waves    : 파도 (wave_height 와 같은 값). 트림·위아래 속도를 배 아래 수면 기준으로 잴 때 쓴다

    순서 (식과 출처는 config.WaterParams.PLANING_* 주석)
      1) 뱃머리 방향 수평 속도 V, 뱃머리 들린 각도 τ, 받음각 α = τ − atan(vz / V).
         τ·vz 는 배 아래 수면 기준 (2026-12-04): τ 에서 수면 기울기를, vz 에서 배가 지나는 자리의 수면 오르내림
         속도를 뺀다. 잔잔한 물에서는 수면이 평평해 그대로다. 뒤로 가거나 α ≤ 0 이면 양력 없음
      2) 바닥 칸 중 젖은 칸으로 젖은 바닥의 길이·넓이 → 평균 폭 b, 길이비 λ
      3) L = ½ρV² · b² · C · λ^0.5 · α^1.1  (α 는 도 단위, Savitsky 의 속도 항만. 위아래로 안 움직이면 α = τ)
      4) 힘은 바닥에 수직(몸체 +z). 수직 성분이 L 이 되도록 L / cos τ 로 건다
         → 남는 수평 성분이 뒤를 향해 유도 저항이 된다 (L · tan τ)
      5) 작용점 = 젖은 바닥 뒤끝에서 앞으로 lp (Savitsky 압력 중심 식), 높이는 바닥면
    """
    if not config.WaterParams.PLANING_ENABLED or gravity <= 0:
        return None, None
    # 1) 트림 τ = 몸체 앞축(x_b)이 수평에서 위로 들린 각도
    fwd_w = frames.body_to_world(data, body_id, (1.0, 0.0, 0.0))
    horiz = math.hypot(fwd_w[0], fwd_w[1])
    if horiz <= 0:
        return None, None
    trim = math.atan2(fwd_w[2], horiz)
    # V = 뱃머리 방향으로 가는 수평 속도
    vel_w = frames.body_to_world(data, body_id, vel_b)
    speed = float((vel_w[0] * fwd_w[0] + vel_w[1] * fwd_w[1]) / horiz)
    if speed <= 0:
        return None, None
    # 2) 젖은 바닥의 길이·넓이 → 평균 폭 b, 길이비 λ
    wet = wet_bottom(voxels, forces_w, gravity)
    if wet is None:
        return None, None
    beam = wet['area'] / wet['length']
    lam = wet['length'] / beam
    #    Savitsky 검증 범위(Cv ≥ 0.6) 아래는 활주가 아니라 배수량 상태 → PLANING_CV_FADE 로 0 까지 줄인다
    cv = speed / math.sqrt(gravity * beam)
    lo, hi = config.WaterParams.PLANING_CV_FADE
    u = min(max((cv - lo) / (hi - lo), 0.0), 1.0)
    fade = u * u * (3.0 - 2.0 * u)
    if fade <= 0:
        return None, None

    # 1-2) 배 아래 수면 기준 (2026-12-04). 파도 비탈을 따라 기운 만큼은 트림이 아니고, 수면과 같이 오르내리는
    #   만큼은 바닥이 물을 치는 속도가 아니다. 수평 기준으로 재면 파도에서 위로만 미는 힘이 쌓여 배가 떠올랐다
    #   (내려갈 때는 양력이 커지고, 올라갈 때는 0 으로 잘려 아래로 당기지 않는다).
    surface_slope, surface_rise = _surface_under_bottom(data, body_id, wet, fwd_w, horiz, speed, waves)
    # 1-1) 받음각 α = τ − atan(위아래 속도 ÷ V)   (2026-11-21, 300 N 출렁임 보완)
    #   바닥이 물을 치는 실제 각도. 배가 내려앉는 중이면(vz < 0) 더 세게 치고, 떠오르는 중이면 약하게 친다.
    #   → 활주 양력이 위아래 움직임을 스스로 멈추게 하는 감쇠 역할을 한다 (실제 활주선의 위아래 감쇠).
    #   이게 없으면 떠오른 배는 잠긴 부피가 줄어 heave 감쇠(damping_scale)도 사라져서, 300 N 에서
    #   떴다 가라앉았다를 반복했다.
    trim -= math.atan(surface_slope)
    alpha = trim - math.atan2(vel_w[2] - surface_rise, speed)
    # 1-3) 받음각을 트림 중심으로 위아래 같은 폭(0 ~ 2τ)으로 제한한다 (2026-12-04).
    #   양력은 음수가 될 수 없어 0 에서 잘린다. 위쪽만 열어 두면 피칭·출렁임마다 위로 미는 힘만 쌓였다
    #   (수면 기준으로 고친 뒤에도 파도 최대 명령 4.46 m/s, 잔잔한 물 4.19). 제한 후 4.12 m/s.
    #   뱃머리가 숙여진(τ ≤ 0) 채 내려앉을 때의 충격(슬래밍)은 Savitsky 활주 식의 범위가 아니라 넣지 않는다.
    alpha = min(alpha, 2.0 * trim)
    if alpha <= 0:
        return None, None
    alpha_deg = min(math.degrees(alpha), config.WaterParams.PLANING_MAX_TRIM_DEG)
    # 힘 방향은 실제 바닥 기울기 (수평 기준 트림)
    trim_deg = min(math.degrees(math.atan2(fwd_w[2], horiz)), config.WaterParams.PLANING_MAX_TRIM_DEG)

    # 3) 양력 크기 (수직 성분)
    lift = (fade * 0.5 * config.Physics.RHO_WATER * speed ** 2 * beam ** 2
            * config.WaterParams.PLANING_LIFT_COEF * lam ** 0.5 * alpha_deg ** 1.1)

    # 4) 바닥에 수직인 힘 → 월드. 방향은 실제 바닥 기울기(τ)를 따른다. 뱃머리가 숙여져 있으면(τ < 0) 그대로 cos τ
    force_w = frames.body_to_world(data, body_id, (0.0, 0.0, lift / math.cos(math.radians(trim_deg))))

    # 5) 압력 중심: lp / (λ b) = 0.75 − 1 / (5.21 · Cv² / λ² + 2.39),  Cv = V / √(g b)
    lp = lam * beam * (0.75 - 1.0 / (5.21 * cv ** 2 / lam ** 2 + 2.39))
    point_b = (wet['x_aft'] + lp, wet['y_mid'], wet['z'])
    return force_w, frames.point_body_to_world(data, body_id, point_b)


def _surface_under_bottom(data, body_id, wet, fwd_w, horiz, speed, waves):
    """젖은 바닥 아래 수면의 (뱃머리 방향 기울기, 배가 지나는 자리에서 본 수면 오르내림 속도 [m/s]).

    기울기 = 젖은 바닥 앞끝·뒤끝 자리 수면 높이 차 ÷ 젖은 길이.
    오르내림 = ∂η/∂t + V · 기울기 (배가 V 로 지나가며 보는 수면 높이의 변화). 잔잔한 물이면 (0, 0).
    """
    if not waves:
        return 0.0, 0.0
    center = frames.point_body_to_world(data, body_id, (wet['x_mid'], wet['y_mid'], wet['z']))
    ux, uy = fwd_w[0] / horiz, fwd_w[1] / horiz
    half = 0.5 * wet['length']
    xs = np.array([center[0] + ux * half, center[0] - ux * half, center[0]])
    ys = np.array([center[1] + uy * half, center[1] - uy * half, center[1]])
    t, step = data.time, 1e-3
    now = wave_height(xs, ys, t, waves)
    slope = float(now[0] - now[1]) / (2.0 * half)
    # ∂η/∂t 는 같은 세 점을 1 ms 뒤에 다시 물어 차이로 (FastSea 는 짧은 시간 재사용에 걸려 거의 공짜.
    #   sea.rise 를 따로 부르면 재사용이 없어 하나개에서 스텝당 약 0.19 ms 들었다)
    later = wave_height(xs, ys, t + step, waves)
    rate = float(later[2] - now[2]) / step
    return slope, rate + speed * slope


def wet_bottom(voxels, forces_w, gravity):
    """배 바닥(가장 아래 층 칸) 중 물에 닿은 부분의 길이·넓이·위치 (몸체 좌표). 안 닿았으면 None.

    활주 양력(planing_lift)과 바닥 마찰(bottom_friction)이 같이 쓴다.
    칸이 얼마나 잠겼는지는 칸별 부력 ÷ (ρ · g · 칸 부피) 로 거꾸로 구한다 (부력 계산을 두 번 하지 않기).
    젖은 깊이가 PLANING_WET_DEPTH 보다 얕은 칸은 그 비율만큼만 젖었다고 본다 (닿는 순간 힘이 튀지 않게).

    돌려주는 dict
      area   : 젖은 바닥 넓이 [m²]
      length : 젖은 바닥 앞뒤 길이 [m] (젖은 칸 중 맨 뒤 ~ 맨 앞)
      x_aft  : 젖은 바닥 뒤끝 x,  x_mid, y_mid : 젖은 넓이의 가운데,  z : 바닥면 높이
    """
    if gravity <= 0:
        return None
    centers_b, cell_size, cell_volume = voxels
    z_low = centers_b[:, 2].min()
    bottom = np.isclose(centers_b[:, 2], z_low)
    # 부분 복셀은 칸마다 부피가 다르다 → 칸 자기 부피로 나눠 잠긴 깊이를 구하고, 덮는 비율만큼 넓이를 센다
    volume = np.broadcast_to(cell_volume, (len(centers_b),))[bottom]
    cover = volume / float(np.prod(cell_size))
    wet_depth = forces_w[bottom, 2] / (config.Physics.RHO_WATER * gravity * volume) * cell_size[2]
    weight = np.clip(wet_depth / config.WaterParams.PLANING_WET_DEPTH, 0.0, 1.0) * cover
    if weight.sum() <= 0:
        return None
    xs = centers_b[bottom, 0][weight > 0]
    return dict(area=float(weight.sum() * cell_size[0] * cell_size[1]),
                length=float(xs.max() - xs.min() + cell_size[0]),
                x_aft=float(xs.min() - cell_size[0] / 2),
                x_mid=float(np.average(centers_b[bottom, 0], weights=weight)),
                y_mid=float(np.average(centers_b[bottom, 1], weights=weight)),
                z=float(z_low - cell_size[2] / 2))


def friction_coefficient(speed, length):
    """ITTC-1957 마찰 계수 Cf = 0.075 / (log10 Re − 2)²,  Re = 속도 × 길이 ÷ 동점성계수.

    Re 가 너무 작으면 식이 터지므로(log10 Re → 2) FRICTION_RE_MIN 아래는 그 값으로 계산한다.
    """
    re = max(speed * length / config.WaterParams.WATER_KINEMATIC_VISCOSITY, config.WaterParams.FRICTION_RE_MIN)
    return 0.075 / (math.log10(re) - 2.0) ** 2


def bottom_friction(data, body_id, voxels, forces_w, gravity, vel_b):
    """물에 닿은 바닥이 받는 마찰 저항 (월드 좌표 힘, 작용점). 힘이 없으면 (None, None).

    F = ½ · ρ · |v|² · S · Cf,  방향은 바닥면을 따라 미끄러지는 속도의 반대 (2026-11-21, 동경 님 요청 2)
      S = 젖은 바닥 넓이 (잠긴 부피가 아니라 "닿은 넓이" → 활주로 떠올라도 닿아 있는 한 남는다)
      v = 몸체 x·y 방향 속도 (바닥면과 나란한 성분)
    작용점 = 젖은 바닥 넓이의 가운데. 무게중심보다 아래라 뱃머리를 숙이는 돌림힘이 생긴다 (실제 배와 같음).
    """
    if not config.WaterParams.FRICTION_ENABLED:
        return None, None
    v_t = np.array([vel_b[0], vel_b[1], 0.0], dtype=float)
    speed = float(np.linalg.norm(v_t))
    if speed <= 0:
        return None, None
    wet = wet_bottom(voxels, forces_w, gravity)
    if wet is None:
        return None, None
    cf = friction_coefficient(speed, wet['length'])
    force_b = -0.5 * config.Physics.RHO_WATER * wet['area'] * cf * speed * v_t
    point_b = (wet['x_mid'], wet['y_mid'], wet['z'])
    return frames.body_to_world(data, body_id, force_b), frames.point_body_to_world(data, body_id, point_b)


# ─────────────────────────────────────────────────────────────
# 부가질량: 배가 속도를 바꾸면 주변 물도 같이 밀려서 배가 더 무겁게 움직인다
# ─────────────────────────────────────────────────────────────
# 2026-12-04 부터 켜져 있다 (config.WaterParams.ADDED_MASS_ENABLED 주석 참고).
# 이번 구현 범위: surge·sway 만. heave·yaw, 축끼리 섞이는 결합항(Munk 모멘트 등)은 아직 없음.
def added_mass(mass):
    """축별 부가질량 [kg] = (surge, sway, heave). heave 는 미지원이라 0.

    mass = 배 무게 [kg] (MuJoCo model.body_subtreemass)
    """
    surge, sway, heave = config.WaterParams.ADDED_MASS_COEF
    if heave is not None:
        raise ValueError("heave 부가질량은 아직 지원하지 않습니다. ADDED_MASS_COEF 의 heave 는 None 으로 두세요.")
    for name, coef in (("surge", surge), ("sway", sway)):
        # 직전 스텝 가속도로 힘을 거는 방식이라 계수 ≥ 1 이면 계산이 발산할 수 있다
        if not 0.0 <= coef < 1.0:
            raise ValueError(f"{name} 부가질량 계수는 0 이상 1 미만이어야 합니다 (지금 {coef}).")
    return np.array([surge * mass, sway * mass, 0.0])


# 사람·구명환 부가질량에서 "부가질량 없을 때의 가속도" 추정을 거르는 시간 [s] (Water._rescue_added_mass_w)
ADDED_MASS_FILTER_TIME = 0.01


def rescue_added_mass_coef(coef):
    """사람·구명환 부가질량 계수 (잠긴 물 질량 대비, 몸체 축 3개)를 확인해 배열로 돌려준다.

    배(added_mass)와 달리 1 이상도 된다 (Water._rescue_added_mass_w 가 비율을 m/(m+m_a) 로 다룬다).
    """
    coef = np.asarray(coef, dtype=float)
    if coef.shape != (3,) or not np.isfinite(coef).all() or np.any(coef < 0):
        raise ValueError("부가질량 계수는 0 이상 유한한 값 3개여야 합니다.")
    return coef


def added_mass_force_w(data, body_id, accel_w, added_mass_b):
    """가속도 반대 방향의 부가질량 힘 (월드 좌표). F_b = −m_a · a_b (몸체 축마다 따로).

    accel_w      : 물에 대한 배 무게중심의 가속도 (월드 좌표) [m/s²]
    added_mass_b : added_mass() 결과 [kg]
    축마다 부가질량이 다르므로(옆이 앞보다 큼) 몸체 좌표로 돌려 계산하고 다시 월드로 되돌린다.
    """
    accel_b = frames.world_to_body(data, body_id, np.asarray(accel_w, dtype=float))
    return frames.body_to_world(data, body_id, -np.asarray(added_mass_b) * accel_b)


# ─────────────────────────────────────────────────────────────
# 파도 수면 표시 (화면 전용): 배를 따라다니는 격자 메시 패치
# ─────────────────────────────────────────────────────────────
# 파도는 부력·흡입구 판정에는 들어가지만, 예전 수면 표시는 평평한 판 하나라 "배만 출렁이고 물은 가만히" 보였다
# (2026-11-23 팀원 피드백). 파도가 있으면 격자 메시를 깔고, 화면 프레임마다 wave_height 로 꼭짓점 높이를 채운다.
#   - 물리에는 영향 없음: 접촉 끔(contype 0), worldbody 고정 geom 이라 질량도 없다.
#   - 바다 전체(수백 m)를 촘촘히 깔면 프레임마다 계산이 무거워서 배 주변 50 m 만 깔고 배를 따라 옮긴다
#     (2026-11-23 측정: 50 m 패치 14 ms/프레임, 바다 전체 240 ms/프레임).
#     옮길 때 격자 간격 단위로 끊어 옮겨야 물결이 미끄러져 보이지 않는다.
#   - 가장자리 FADE 구간에서 파도를 평균 수면으로 줄여, 바깥 평평한 바다와 이어지게 한다.
#   - 넓은 바다(sea_bounds)를 줄 때: 바깥 평평한 바다를 패치 둘레의 띠(액자 틀)로 같은 메시에 넣어 함께 옮긴다.
#     바다 판 한 장 위에 패치를 겹쳐 그리면 반투명 두 겹이 비쳐 "물 위에 물"처럼 보였다 (2026-11-23 실행 확인).
#   - 높이맵(hfield) 대신 메시: 높이맵은 가장자리 옆면 벽을 항상 그려서, 반투명 물 너머로 패치 테두리가 선으로 보였다.
#     메시는 윗면만 그린다. 꼭짓점은 월드 좌표로 계산한 뒤 메시 좌표로 바꿔 넣는다
#     (MuJoCo 가 컴파일 때 메시를 무게중심 기준으로 옮기고 돌리므로, bind 에서 그 변환을 한 번 읽어 둔다).
WAVE_SURFACE_HALF = 25.0                    # 패치 반폭 [m] → 50 m × 50 m
WAVE_SURFACE_STEP = 0.5                     # 격자 간격 [m]. 가장 짧은 기본 파장 2 m 를 4칸으로. 0.25 m 는 메시
                                            # 갱신·업로드·그리기가 프레임당 약 26 ms 라 느렸다 (2026-11-23 측정).
                                            # 성긴 격자로도 물결 음영이 살도록 법선은 파도 식을 미분해 구한다
WAVE_SURFACE_FADE = 5.0                     # 가장자리에서 파도가 0 으로 줄어드는 폭 [m]
WAVE_SURFACE_RGBA = (.06, .32, .45, .6)     # sea_rgba 를 주지 않을 때 패치 색
SEA_RING_CORNERS = 4                        # 바깥 바다 모서리 꼭짓점 수 (남서, 남동, 북동, 북서). 패치 꼭짓점 뒤에 붙는다


def wave_amplitude(waves):
    """파도 성분 진폭의 합 = 수면이 평균에서 오르내릴 수 있는 최대 높이 [m]."""
    if isinstance(waves, Sea):
        return float(waves.amax)
    return float(sum(abs(amp) for amp, *_ in waves))


def wave_surface_grid():
    """패치 한 변의 칸 중심 좌표 (패치 가운데 기준) [m] 배열."""
    n = int(round(2 * WAVE_SURFACE_HALF / WAVE_SURFACE_STEP)) + 1
    return np.linspace(-WAVE_SURFACE_HALF, WAVE_SURFACE_HALF, n)


def _wave_surface_fade():
    """패치 격자의 줄임 비율 (가운데 1 → 가장자리 0) 과 그 기울기 (∂/∂x, ∂/∂y). 행 = y, 열 = x."""
    axis = wave_surface_grid()
    ax, ay = np.abs(axis)[None, :], np.abs(axis)[:, None]
    edge = WAVE_SURFACE_HALF - np.maximum(ax, ay)
    fade = np.clip(edge / WAVE_SURFACE_FADE, 0.0, 1.0)
    ramp = (edge > 0) & (edge < WAVE_SURFACE_FADE)          # 줄어드는 띠 안에서만 기울기가 있다
    x_side = ax >= ay                                        # 가장 가까운 가장자리가 동·서쪽
    dfade_dx = np.where(ramp & x_side, -np.sign(axis)[None, :] / WAVE_SURFACE_FADE, 0.0)
    dfade_dy = np.where(ramp & ~x_side, -np.sign(axis)[:, None] / WAVE_SURFACE_FADE, 0.0)
    return fade, dfade_dx, dfade_dy


def wave_surface_heights(center_xy, t, waves):
    """패치 격자의 수면 높이 (행 = y, 열 = x) [m]. 가장자리 FADE 구간은 평균 수면 쪽으로 줄인다."""
    axis = wave_surface_grid()
    gx, gy = np.meshgrid(center_xy[0] + axis, center_xy[1] + axis)   # 행 = y, 열 = x
    fade, _, _ = _wave_surface_fade()
    surface = config.WaterParams.SURFACE_Z
    return surface + fade * (wave_height(gx, gy, t, waves) - surface)


def _sea_ring_sides():
    """바깥 바다 띠를 이루는 네 변: (패치 테두리 꼭짓점 번호 목록, 시작 쪽 모서리, 끝 쪽 모서리).

    모서리 번호는 패치 꼭짓점(n²) 뒤의 0 남서, 1 남동, 2 북동, 3 북서. 테두리는 서→동, 남→북 순서.
    """
    n = len(wave_surface_grid())
    cols, rows = np.arange(n), np.arange(n)
    return ((cols, 0, 1),                      # 남쪽 변 (행 0)
            (rows * n + n - 1, 1, 2),          # 동쪽 변 (열 n−1)
            ((n - 1) * n + cols, 3, 2),        # 북쪽 변 (행 n−1)
            (rows * n, 0, 3))                  # 서쪽 변 (열 0)


def wave_surface_faces(sea_ring=False):
    """격자 메시 삼각형 (꼭짓점 번호 3개씩). 꼭짓점 번호 = 행(y) × 한 변 개수 + 열(x). 위에서 보면 반시계 → 법선이 위.

    sea_ring=True: 패치 둘레의 평평한 바다도 같은 메시에 넣는다. 변마다 테두리 꼭짓점을 바다 모서리 두 개에
    부채꼴로 잇는다 (앞 절반은 시작 모서리, 뒤 절반은 끝 모서리, 가운데 한 장이 두 모서리를 잇는다).
    테두리 꼭짓점을 같이 쓰므로 패치와 바깥 바다 사이에 틈·겹침이 없다.
    """
    n = len(wave_surface_grid())
    a = (np.arange(n - 1)[:, None] * n + np.arange(n - 1)[None, :]).ravel()   # 칸의 남서 꼭짓점
    faces = [np.stack([a, a + 1, a + n, a + 1, a + n + 1, a + n], axis=1).reshape(-1, 3)]
    if sea_ring:
        corner = n * n
        mid = (n - 1) // 2
        # 감김 방향(위에서 반시계)은 패치가 바다 한가운데 있는 모양으로 한 번 정해 둔다
        probe = np.zeros((n * n + SEA_RING_CORNERS, 2))
        axis = wave_surface_grid()
        probe[:n * n] = np.stack(np.meshgrid(axis, axis), axis=-1).reshape(-1, 2)
        probe[corner:] = [(-100, -100), (100, -100), (100, 100), (-100, 100)]
        for edge, start, end in _sea_ring_sides():
            tris = [(corner + start, edge[i], edge[i + 1]) for i in range(mid)]
            tris += [(corner + end, edge[i], edge[i + 1]) for i in range(mid, n - 1)]
            tris.append((corner + start, edge[mid], corner + end))
            tris = np.array(tris)
            p = probe[tris]
            ccw = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]) > 0
            tris[~ccw] = tris[~ccw][:, [0, 2, 1]]
            faces.append(tris)
    return np.concatenate(faces)


def sea_ring_corners(sea_bounds, center_xy):
    """바깥 바다 모서리 4개 (남서, 남동, 북동, 북서) 의 (x, y).

    sea_bounds = (x0, x1, y0, y1). 패치가 바다 밖으로 나가면 그쪽 모서리를 패치 테두리까지 넓힌다
    → 그 변의 띠는 폭 0 이 되어 패치 위로 뒤집혀 겹치지 않는다 (맵의 육지가 패치를 가린다).
    """
    x0, x1, y0, y1 = sea_bounds
    x0 = min(x0, center_xy[0] - WAVE_SURFACE_HALF)
    x1 = max(x1, center_xy[0] + WAVE_SURFACE_HALF)
    y0 = min(y0, center_xy[1] - WAVE_SURFACE_HALF)
    y1 = max(y1, center_xy[1] + WAVE_SURFACE_HALF)
    return np.array([(x0, y0), (x1, y0), (x1, y1), (x0, y1)], dtype=float)


def wave_surface_mesh(center_xy, t, waves, sea_bounds=None):
    """패치 격자 메시의 월드 꼭짓점 (N, 3) 과 꼭짓점 법선 (N, 3).

    높이 = s + f·(h − s) 이므로 기울기 = f·∇h + (h − s)·∇f (s: 평균 수면, f: 가장자리 줄임 비율).
    sea_bounds 를 주면 뒤에 바깥 바다 모서리 4개 (평균 수면 높이, 법선 위) 를 붙인다.
    """
    axis = wave_surface_grid()
    gx, gy = np.meshgrid(center_xy[0] + axis, center_xy[1] + axis)
    fade, dfade_dx, dfade_dy = _wave_surface_fade()
    surface = config.WaterParams.SURFACE_Z
    rise = wave_height(gx, gy, t, waves) - surface
    heights = surface + fade * rise
    if _sea(waves) is not None:
        # 바다(Sea)는 격자 높이 차이로 기울기를 구한다 (같은 0.5 m 간격, 가운데 차분). wave_slope 는 파도를
        # 두 번 더 계산해서, 성분이 많은 불규칙 파도에서 메시 시간이 세 배가 됐다 (my_lab 2026-11-28 과 같은 방법)
        dh_dy, dh_dx = np.gradient(rise, WAVE_SURFACE_STEP)
    else:
        dh_dx, dh_dy = wave_slope(gx, gy, t, waves)
    dz_dx = fade * dh_dx + rise * dfade_dx
    dz_dy = fade * dh_dy + rise * dfade_dy
    normals = np.stack([-dz_dx, -dz_dy, np.ones_like(heights)], axis=-1).reshape(-1, 3)
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    verts = np.stack([gx, gy, heights], axis=-1).reshape(-1, 3)
    if sea_bounds is not None:
        corners = sea_ring_corners(sea_bounds, center_xy)
        verts = np.vstack([verts, np.column_stack([corners, np.full(len(corners), surface)])])
        normals = np.vstack([normals, np.tile([0.0, 0.0, 1.0], (len(corners), 1))])
    return verts, normals


# ─────────────────────────────────────────────────────────────
# 물 모듈 본체
# ─────────────────────────────────────────────────────────────
class Water:
    # 요구사항은 config 한 곳에만 적고 여기서는 가져다 쓴다 (값을 두 곳에 두지 않기).
    REQUIRES = config.WaterParams.REQUIRES

    def __init__(self, waves=config.WaterParams.WAVES_DEFAULT, *, floating_bodies=(), surface_visual=False, include_boat=True,
                 wave_visual=None, sea_bounds=None, sea_rgba=None):
        """surface_visual: 수면을 화면에 그린다. 파도가 없으면 평평한 판, 파도가 있으면 출렁이는 패치.
        wave_visual: 파도 패치만 따로 켜고 끈다. None 이면 surface_visual 을 따른다.
          해안 맵처럼 넓은 평평한 바다를 직접 그리는 곳은 surface_visual=False, wave_visual=True 로 쓴다.
        sea_bounds: (x0, x1, y0, y1). 주면 파도 패치 둘레의 평평한 바다도 물이 그린다 (같은 메시, 패치와 함께 이동).
          이때 맵은 파도가 있는 동안 자기 바다 판을 그리지 않는다 → 수면이 한 겹.
        sea_rgba: 패치와 둘레 판의 색. None 이면 WAVE_SURFACE_RGBA.
        파도 패치는 화면 루프에서 update_surface_visual() 을 불러야 움직인다. 화면 전용이라 힘에는 영향 없음.
        """
        self.waves = waves
        self.surface_visual = surface_visual
        self.wave_visual = bool(waves) and (surface_visual if wave_visual is None else wave_visual)
        self.sea_bounds = None if sea_bounds is None else tuple(float(v) for v in sea_bounds)
        self.sea_rgba = WAVE_SURFACE_RGBA if sea_rgba is None else tuple(sea_rgba)
        self.include_boat = include_boat
        self.impact = None   # 해안·암초 철썩 (화면 전용). 있으면 메시를 지형 밖으로 접는다.
        # 사람·구명환의 실험 부력은 명시적으로 선택한다. 선체 부력은 기본 적용.
        self.floating_bodies = tuple(floating_bodies)
        self.targets = []

    def wave_height(self, x, y, t):
        """이 물 객체의 파도로 계산한 수면 높이. 설명은 모듈 함수 wave_height 참고."""
        return wave_height(x, y, t, self.waves)

    def build(self, spec):
        """선택한 수면 표시는 접촉·질량이 없다. 파도가 있으면 격자 메시 패치, 없으면 평면."""
        import mujoco
        group = 0 if config.Groups.VISUAL is None else config.Groups.VISUAL
        if self.wave_visual:
            # 처음 모양은 t = 0 파도 (완전히 평평하면 메시 관성 계산이 퇴화한다). 윗면만 있는 열린 면이라 shell 관성
            # sea_bounds 가 있으면 바깥 평평한 바다도 같은 메시에 넣는다. 판을 따로 두면 메시 업로드(즉시)와
            # 판 위치 반영(viewer.sync)이 다른 순간이라, 그 사이 그려진 프레임에서 뒤쪽 테두리에 틈이 깜빡였다
            verts, _ = wave_surface_mesh((0.0, 0.0), 0.0, self.waves, self.sea_bounds)
            spec.add_mesh(name=config.Names.WAVE_SURFACE_GEOM, uservert=verts.ravel().tolist(),
                          userface=wave_surface_faces(self.sea_bounds is not None).ravel().tolist(),
                          inertia=mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL)
            spec.worldbody.add_geom(name=config.Names.WAVE_SURFACE_GEOM, type=mujoco.mjtGeom.mjGEOM_MESH,
                                    meshname=config.Names.WAVE_SURFACE_GEOM,
                                    rgba=list(self.sea_rgba), contype=0, conaffinity=0, group=group)
        if self.surface_visual and not self.wave_visual:
            spec.worldbody.add_geom(name=config.Names.WATER_SURFACE_GEOM,
                                    type=mujoco.mjtGeom.mjGEOM_PLANE,
                                    pos=[0, 0, config.WaterParams.SURFACE_Z], size=[50, 50, .1],
                                    rgba=[.06, .32, .45, .4], contype=0, conaffinity=0, group=group)
        if self.surface_visual:
            spec.worldbody.add_light(pos=[0, 0, 8], dir=[0, 0, -1], diffuse=[.7, .7, .7])

    def update_surface_visual(self, model, data, viewer=None, center_xy=None):
        """파도 수면 패치를 지금 시각(data.time)의 파도 높이로 채운다. 화면 프레임마다 부른다.

        center_xy: 패치 가운데 (x, y). None 이면 배 위치 (배가 없으면 원점). 격자 간격 단위로 맞춘다.
        viewer: mujoco.viewer 핸들을 주면 바뀐 메시를 화면에 올린다 (viewer.update_mesh).
          꼭짓점은 viewer.lock() 안에서 바꾸고, 화면 올리기는 lock 밖에서 하는 것을 권장.
        돌려주는 값: 메시 번호 (화면에 올릴 때 viewer.update_mesh 에 넘김). 파도 패치가 없으면 None.
        """
        if self._wave_mesh is None:
            return None
        if center_xy is None:
            center_xy = (0.0, 0.0) if self.body_id is None else data.xpos[self.body_id][:2]
        center = np.round(np.asarray(center_xy, dtype=float) / WAVE_SURFACE_STEP) * WAVE_SURFACE_STEP
        mesh_id, vert_adr, normal_adr, rot, pos = self._wave_mesh
        verts_w, normals_w = wave_surface_mesh(center, data.time, self.waves, self.sea_bounds)
        if self.impact is not None:
            verts_w = self.impact.dress(verts_w, data.time)
        count = len(verts_w)
        # 월드 → 메시 좌표: v_mesh = Rᵀ (v_w − p). 행 벡터로 쓰면 (v_w − p) @ R
        model.mesh_vert[vert_adr:vert_adr + count] = (verts_w - pos) @ rot
        model.mesh_normal[normal_adr:normal_adr + count] = normals_w @ rot
        if viewer is not None:
            viewer.update_mesh(mesh_id)
        return int(mesh_id)

    def bind(self, model):
        """선체 복셀과 명시한 고정 연결 몸체의 합집합 복셀을 준비한다."""
        from sim.water.buoyancy import body_voxels, projected_areas
        import mujoco

        self.targets = []
        # 파도 수면 패치: (메시 번호, 꼭짓점 시작 주소, 법선 시작 주소, 메시→월드 회전 R, 메시 원점 p). 없으면 None
        # MuJoCo 는 컴파일 때 메시를 옮기고 돌린다 → 월드 꼭짓점 = R · v_mesh + p (worldbody 고정 geom 이라 상수)
        self._wave_mesh = None
        if self.wave_visual:
            mesh_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_MESH, config.Names.WAVE_SURFACE_GEOM)
            geom_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, config.Names.WAVE_SURFACE_GEOM)
            assert mesh_id >= 0 and geom_id >= 0, "파도 수면 메시를 찾지 못함"
            count = len(wave_surface_grid()) ** 2 + (SEA_RING_CORNERS if self.sea_bounds is not None else 0)
            # 꼭짓점 i 의 법선 = 법선 i 여야 꼭짓점·법선을 같은 순서로 덮어쓸 수 있다
            assert model.mesh_vertnum[mesh_id] == count and model.mesh_normalnum[mesh_id] == count
            face = slice(model.mesh_faceadr[mesh_id], model.mesh_faceadr[mesh_id] + model.mesh_facenum[mesh_id])
            assert np.array_equal(model.mesh_facenormal[face], model.mesh_face[face])
            rot = np.zeros(9)
            mujoco.mju_quat2Mat(rot, model.geom_quat[geom_id])
            self._wave_mesh = (mesh_id, model.mesh_vertadr[mesh_id], model.mesh_normaladr[mesh_id],
                               rot.reshape(3, 3), model.geom_pos[geom_id].copy())
        # 부가질량 (선체만). 꺼져 있으면 None. 켜져 있으면 bind 때 축별 부가질량을 한 번 계산
        self.added_mass_b = None
        self._prev_vel = None   # (시각, 월드 속도): 가속도 = 속도 차이 ÷ 시간 간격 을 구하려고 기억
        seen = set()
        # 로봇 담당 PR 머지 전에도 쓰던 값: 미현 테스트·뷰어가 읽는 배 번호·복셀·잠긴 부피
        self.body_id = None
        self.voxels = None
        self.submerged_volume = 0.0
        if self.include_boat:
            def find(obj, name):
                # 이름이 틀리면 −1 이 조용히 들어가지 않도록 assert 로 바로 멈춘다
                i = mujoco.mj_name2id(model, obj, name)
                assert i >= 0, f"모델에 {name!r} 없음 — 로봇 build() 를 했는지, config.Names 와 같은지 확인"
                return i

            body_id = find(mujoco.mjtObj.mjOBJ_BODY, config.Names.BOAT_BODY)
            geom_id = find(mujoco.mjtObj.mjOBJ_GEOM, config.Names.HULL_GEOM)
            if model.geom_bodyid[geom_id] != body_id or int(model.geom_type[geom_id]) != int(mujoco.mjtGeom.mjGEOM_BOX):
                raise ValueError("선체 부력에는 boat body에 속한 box hull이 필요합니다.")
            counts = np.asarray(config.WaterParams.VOXEL_RES, dtype=int)
            if counts.shape != (3,) or np.any(counts < 1):
                raise ValueError("VOXEL_RES는 양의 정수 3개여야 합니다.")
            # hull geom의 회전은 지원하지 않는다 (위치는 body 좌표로 반영).
            rotation = np.empty(9)
            mujoco.mju_quat2Mat(rotation, model.geom_quat[geom_id])
            if not np.allclose(rotation.reshape(3, 3), np.eye(3)):
                raise ValueError("현재 선체 부력은 body 축과 정렬된 box hull만 지원합니다.")
            size = 2 * model.geom_size[geom_id]
            # 선체 상자를 VOXEL_RES 칸으로 자른 뒤 (make_voxels: 중심, 칸 크기, 칸 부피)
            # 선체 모양(config.hull_contains)이 덮는 비율만큼 칸 부피를 주고, 안 덮는 칸은 버린다 (부분 복셀)
            self.body_id = body_id
            self.voxels = make_hull_voxels(size=size)
            centers_b, cell_size, cell_volume = self.voxels
            voxels = (centers_b + model.geom_pos[geom_id], cell_size, cell_volume)
            mass = model.body_subtreemass[body_id]
            coeffs = boat_drag_coefficients(mass, model.body_inertia[body_id], size,
                                            float(np.linalg.norm(model.opt.gravity)))
            self.targets.append(dict(body_id=body_id, voxels=voxels, coeffs=coeffs))
            seen.add(body_id)
            if config.WaterParams.ADDED_MASS_ENABLED:
                self.added_mass_b = added_mass(mass)   # heave 값이 있거나 계수 ≥ 1 이면 여기서 에러
        for name in self.floating_bodies:
            extra_id = model.body(name).id
            if extra_id in seen or extra_id == 0:
                raise ValueError("부력 대상 몸체가 중복되거나 world입니다.")
            # 부모와 자식을 동시에 지정하면 같은 부피에 힘을 두 번 넣게 된다.
            for other in seen:
                for child, ancestor in ((extra_id, other), (other, extra_id)):
                    while child and child != ancestor:
                        child = int(model.body_parentid[child])
                    if child == ancestor:
                        raise ValueError("부력 대상은 서로 독립된 몸체여야 합니다.")
            seen.add(extra_id)
            points, half, dimensions = body_voxels(model, extra_id, config.RescueWater.VOXEL_SIZE)
            voxels = (points, 2 * half, float(np.prod(2 * half)))
            # 2026-12-09 구명환 전용 계수(LifebuoyWater) 삭제 — 구명환이 없어져 사람 값(RescueWater)만 쓴다
            params = config.RescueWater
            # 2차 저항 면적은 상자 대신 복셀 그림자 넓이 (2026-12-04). DRAG_CD 는 실제 면적 기준 Cd.
            area = projected_areas(points, half)
            # pitch 회전 저항은 감쇠비에서 (2026-12-15). 관성은 주축 좌표 → 몸체 좌표로 돌려 y 축 값을 쓴다
            iquat = np.zeros(9)
            mujoco.mju_quat2Mat(iquat, model.body_iquat[extra_id])
            iquat = iquat.reshape(3, 3)
            inertia_b = iquat @ np.diag(model.body_inertia[extra_id]) @ iquat.T
            _, pitch_k = voxel_restoring_stiffness(points, 2 * half, float(np.prod(2 * half)),
                                                   float(model.body_subtreemass[extra_id]), model.body_ipos[extra_id])
            rot_linear = rescue_rot_drag_linear(pitch_k, float(inertia_b[1, 1]))
            coeffs = drag_coefficients(params.DRAG_LINEAR, rot_linear,
                                       params.DRAG_CD, params.ROT_DRAG_QUAD, dimensions, area=area)
            target = dict(body_id=extra_id, voxels=voxels, coeffs=coeffs, dimensions=dimensions, area=area,
                          flat_axis=2)
            if config.RescueWater.ADDED_MASS_ENABLED:
                target['added_mass_coef'] = rescue_added_mass_coef(params.ADDED_MASS_COEF)
                target['added_state'] = None
            self.targets.append(target)

    def add_forces(self, model, data, acc):
        """부력은 잠긴 복셀 중심에, 저항은 현재 물 상대 속도에 적용한다.

        계산은 모듈 함수(voxel_buoyancy, wetted_drag, water_drag, added_mass_force_w)로 한다
        → 단위 테스트가 실제 경로를 검증.
        저항·활주 양력·바닥 마찰은 "물에 대한" 속도로 계산한다. 물 속도 = 해류 + 파도 물 입자 속도
          (WaterParams.WAVE_ORBITAL_FLOW, 2026-12-10). 물 입자 속도는 몸체마다 부력 중심 한 점에서 잰다.
        """
        accel_w = self._boat_accel_w(model, data)
        if model.opt.gravity[0] != 0 or model.opt.gravity[1] != 0 or model.opt.gravity[2] > 0:
            raise ValueError("물 모듈은 월드 -z 방향 중력만 지원합니다.")
        gravity = float(np.linalg.norm(model.opt.gravity))
        current = np.asarray(config.WaterParams.WATER_VELOCITY_W, dtype=float)
        if current.shape != (3,) or not np.isfinite(current).all():
            raise ValueError("물 속도는 유한한 월드 벡터여야 합니다.")
        self.submerged_volume = 0.0
        for target in self.targets:
            body_id = target['body_id']
            forces_w, points_w, volume = voxel_buoyancy(data, body_id, waves=self.waves,
                                                        voxels=target['voxels'], gravity=gravity)
            # 사람·구명환 부가질량: 물 밖(volume 0)이어도 속도 기록은 이어 가야 해서 continue 보다 먼저
            if 'added_mass_coef' in target:
                added_w = self._rescue_added_mass_w(model, data, target, volume)
                if added_w is not None:
                    acc.add(body_id, added_w)
            if volume == 0:
                continue
            if body_id == self.body_id:
                self.submerged_volume = volume  # 뷰어·디버깅용 (배의 잠긴 부피)
            # 칸별 부력을 합력 하나로: 크기 = 합, 작용점 = 부력 가중 평균 (토크가 같음)
            #   중력 0 이면 부력도 0 → 작용점을 구할 수 없으니 건너뛰고 저항만 건다
            lift = forces_w[:, 2]
            center_w = None
            if lift.sum() > 0:
                center_w = (points_w * lift[:, None]).sum(axis=0) / lift.sum()
                acc.add(body_id, [0.0, 0.0, lift.sum()], point_w=center_w)

            # 평형 잠김량에서는 감쇠비 계약값이 그대로 적용되고, 물 밖에서는 사라진다.
            wet_ratio = volume / total_voxel_volume(target['voxels'])
            damping_scale = min(1.0, volume * config.Physics.RHO_WATER / model.body_subtreemass[body_id])
            coeffs = wetted_drag(target['coeffs'], wet_ratio, damping_scale, target.get('flat_axis', 2))
            # 물 속도 = 해류 + 파도 물 입자 속도 (부력 중심에서). 파도가 몸체를 앞뒤·위아래로 밀고 당긴다 (2026-12-10).
            #   한 점이라 몸체보다 짧은 파도(2 m 성분 등)는 몸 전체 평균보다 조금 세게 잡힌다.
            flow_w = current
            if config.WaterParams.WAVE_ORBITAL_FLOW and self.waves and center_w is not None:
                flow_w = current + wave_orbital_velocity(center_w[0], center_w[1], center_w[2],
                                                         data.time, self.waves)
            force_w, torque_w = water_drag(model, data, body_id, coeffs,
                                           heave_world_only=(body_id == self.body_id), flow_w=flow_w)
            # 저항은 물에 잠긴 부분이 받으므로 잠긴 부분의 가운데(= 부력 중심)에 건다 (2026-11-20).
            #   무게중심에 걸면, 무게중심보다 아래(선체 바닥)를 미는 추진기가 선수를 드는 돌림힘을
            #   상쇄하는 힘이 없어 고속에서 선수가 계속 들렸다. 중력 0 등으로 부력 중심이 없으면 무게중심.
            acc.add(body_id, force_w, torque_w=torque_w, point_w=center_w)

            # 활주 양력은 배에만 (Savitsky 식은 배 바닥 같은 판 모양 기준. 사람·구명환에는 맞지 않음)
            if body_id == self.body_id:
                vel_w, _ = frames.body_velocity_w(model, data, body_id)
                vel_b = frames.world_to_body(data, body_id, vel_w - flow_w)
                lift_w, lift_point_w = planing_lift(data, body_id, target['voxels'], forces_w, gravity, vel_b,
                                                    self.waves)
                if lift_w is not None:
                    acc.add(body_id, lift_w, point_w=lift_point_w)
                # 젖은 바닥 마찰: 떠올라도 바닥이 닿아 있는 한 저항이 남게 (동경 님 요청 2)
                fric_w, fric_point_w = bottom_friction(data, body_id, target['voxels'], forces_w, gravity, vel_b)
                if fric_w is not None:
                    acc.add(body_id, fric_w, point_w=fric_point_w)

            # 부가질량도 감쇠처럼 물 밖으로 나오면 줄어든다 (같이 밀 물이 없으므로)
            if body_id == self.body_id and accel_w is not None:
                acc.add(body_id, damping_scale * added_mass_force_w(data, body_id, accel_w, self.added_mass_b))

    def _rescue_added_mass_w(self, model, data, target, volume):
        """사람·구명환 부가질량 힘 (월드 좌표, 무게중심에 건다). 걸 힘이 없으면 None.

        부가질량 m_a = 계수 × 잠긴 부피 × ρ (몸체 축마다). 이 몸체에 걸린 다른 힘들만으로 생겼을 가속도 a0 를
        알면, 물까지 같이 밀 때의 가속도는 a = m·a0 / (m + m_a) 이고 그 차이만큼의 힘이 F = −m_a·m/(m+m_a)·a0.
        a0 는 직접 모르니 한 스텝 늦게 추정한다: 관측 가속도 − (직전에 건 부가질량 힘 ÷ m).
          → 배용(added_mass_force_w, 직전 가속도에 −m_a 를 곱함)과 달리 m_a 가 m 보다 커도 되먹임이 커지지 않는다.
        추정값은 ADDED_MASS_FILTER_TIME 저역 필터를 거친다. 사람이 환을 잡아(용접) 둘이 같이 움직이면 두 몸체의
          추정이 서로를 되먹여 스텝마다 부호가 바뀌는 떨림이 커졌다 (2026-12-04, 수면 견인 시험에서 발산).
          부가질량이 중요한 느린 움직임(파도 주기 수 초)에는 수십 ms 지연이 거의 영향이 없다.
        리셋 등으로 시간이 한 칸 흐르지 않았으면 기록만 새로 하고 힘은 걸지 않는다.
        """
        body_id = target['body_id']
        mass = float(model.body_subtreemass[body_id])
        vel_w, _ = frames.body_velocity_w(model, data, body_id)
        prev, target['added_state'] = target['added_state'], None
        force_w = None
        base_w = np.zeros(3)
        if prev is not None and np.isclose(data.time - prev[0], model.opt.timestep) and mass > 0:
            accel_w = (vel_w - prev[1]) / model.opt.timestep          # 해류는 일정 → 물에 대한 가속도와 같다
            raw_w = accel_w - prev[2] / mass                           # 부가질량 힘이 없었다면의 가속도 a0
            alpha = min(1.0, model.opt.timestep / ADDED_MASS_FILTER_TIME)
            base_w = prev[3] + alpha * (raw_w - prev[3])
            added_b = target['added_mass_coef'] * volume * config.Physics.RHO_WATER
            if np.any(added_b > 0):
                base_b = frames.world_to_body(data, body_id, base_w)
                force_w = frames.body_to_world(data, body_id, -added_b * mass / (mass + added_b) * base_b)
        target['added_state'] = (data.time, vel_w.copy(), np.zeros(3) if force_w is None else force_w, base_w)
        return force_w

    def _boat_accel_w(self, model, data):
        """배 무게중심의 가속도 (월드 좌표) = (지금 속도 − 직전 스텝 속도) ÷ 시간 간격.

        부가질량이 꺼져 있으면 None.
        직전 기록이 없거나(첫 스텝) 시간이 한 칸만큼 흐르지 않았으면(리셋 등) None
        → 가짜로 큰 가속도가 생겨 배가 튕기는 것을 막는다.
        해류는 일정하므로 물에 대한 가속도 = 배 가속도.
        """
        if self.added_mass_b is None:
            return None
        vel_w, _ = frames.body_velocity_w(model, data, self.body_id)
        prev, self._prev_vel = self._prev_vel, (data.time, vel_w.copy())
        if prev is None or not np.isclose(data.time - prev[0], model.opt.timestep):
            return None
        return (vel_w - prev[1]) / model.opt.timestep
