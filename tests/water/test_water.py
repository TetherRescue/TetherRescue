"""물 단위 테스트 (담당: 미현). 1~3 은 MuJoCo 없이, 4(복셀 부력)는 상자 하나짜리 MuJoCo 모델로 확인합니다."""
import math
import types

import mujoco
import numpy as np
import pytest

from sim import config
from sim.water import water
from sim.config import WaterParams
from sim.water.sea import Sea


# ─────────────────────────────────────────────────────────────
# 1. REQUIRES 는 config 한 곳에만
# ─────────────────────────────────────────────────────────────
def test_requires_comes_from_config():
    # 같은 객체여야 함 → config 만 고치면 water.py 도 따라감
    assert water.Water.REQUIRES is WaterParams.REQUIRES


def test_requires_matches_timestep():
    # 노션 06 문제 5: 시뮬레이션 한 칸(Sim.TIMESTEP)이 물이 허용하는 최대값보다 크면 안 됨
    assert config.Sim.TIMESTEP <= WaterParams.REQUIRES["max_dt"]


# ─────────────────────────────────────────────────────────────
# 2. wave_height: 숫자·배열 모두 받기
# ─────────────────────────────────────────────────────────────
def test_calm_water_is_flat():
    x = np.linspace(-10, 10, 50)
    z = water.wave_height(x, np.zeros_like(x), t=3.0, waves=WaterParams.WAVES_CALM)
    assert np.all(z == WaterParams.SURFACE_Z)


def test_scalar_in_scalar_out():
    z = water.wave_height(1.0, 2.0, 0.5)
    assert isinstance(z, float)


def test_array_matches_scalar():
    # 배열로 한 번에 물어본 결과 = 점마다 하나씩 물어본 결과
    rng = np.random.default_rng(0)
    xs, ys = rng.uniform(-5, 5, 20), rng.uniform(-5, 5, 20)
    t = 1.7
    batch = water.wave_height(xs, ys, t)
    one_by_one = [water.wave_height(x, y, t) for x, y in zip(xs, ys)]
    np.testing.assert_allclose(batch, one_by_one)


def test_output_shape_follows_input():
    # 복셀 격자처럼 2차원 배열을 넣어도 같은 모양으로 나와야 함
    x, y = np.meshgrid(np.linspace(-1, 1, 8), np.linspace(-0.5, 0.5, 4))
    assert water.wave_height(x, y, 0.0).shape == (4, 8)


def test_single_component_by_hand():
    # 성분 하나를 손으로 계산한 값과 비교
    amp, length, direction, phase = 0.1, 8.0, 0.0, 0.3
    k = 2 * math.pi / length
    omega = math.sqrt(config.Physics.GRAVITY * k)
    x, t = 1.5, 2.0
    expected = WaterParams.SURFACE_Z + amp * math.cos(k * x - omega * t + phase)
    assert water.wave_height(x, 0.0, t, waves=((amp, length, direction, phase),)) == pytest.approx(expected)


def test_wave_travels_in_its_direction():
    # 진행 방향 90°(+y) 파도는 x 를 바꿔도 높이가 같고, y 를 바꾸면 달라짐
    waves = ((0.1, 8.0, math.pi / 2, 0.0),)
    assert water.wave_height(0.0, 1.0, 0.0, waves) == pytest.approx(water.wave_height(3.0, 1.0, 0.0, waves))
    assert water.wave_height(0.0, 1.0, 0.0, waves) != pytest.approx(water.wave_height(0.0, 3.0, 0.0, waves))


def test_water_object_uses_its_waves():
    assert water.Water(waves=WaterParams.WAVES_CALM).wave_height(1.0, 1.0, 1.0) == WaterParams.SURFACE_Z


# ─────────────────────────────────────────────────────────────
# 3. 회전 감쇠: 기울였다 놓으면 흔들림이 멎는지
# ─────────────────────────────────────────────────────────────
MASS = config.Hull.MASS
INERTIA = config.Hull.INERTIA


def _free_rock(stiffness, inertia, damping, tilt0=math.radians(15), seconds=3.0, dt=config.Sim.TIMESTEP):
    """배를 tilt0 만큼 기울였다가 놓았을 때 각도 기록 (회전 1방향만, 직선 저항만).
    I·θ'' + c·θ' + k·θ = 0 을 Sim.TIMESTEP 간격으로 계산."""
    theta, omega = tilt0, 0.0
    history = []
    for _ in range(int(seconds / dt)):
        omega += (-damping * omega - stiffness * theta) / inertia * dt
        theta += omega * dt
        history.append(theta)
    return np.array(history)


def test_waterplane_of_a_frame_by_hand():
    # A형 (2026-11-19, 1.5 × 1.2 m, 홈 0.9 × 0.9, 다리 폭 0.15, 뱃머리 x 0.45~0.75 에서 반폭 0.6 → 0.2)
    #   넓이 = 1.5·1.2 − 홈 0.9·0.9 − 뱃머리 양옆 삼각형 2·(0.3·0.4/2) = 1.8 − 0.81 − 0.12 = 0.87 m²
    #   roll 2차 모멘트 ∫y² dA (x 축 둘레):
    #     다리 2개  2 · 1.2 · (0.6³ − 0.45³)/3 = 0.09990
    #     연결부    0.3 · 2 · 0.45³/3          = 0.01823
    #     뱃머리    ∫ 2h³/3 dx, h: 0.6→0.2     = (2/3) · 0.3 · (0.6⁴ − 0.2⁴)/(4 · 0.4) = 0.01600
    #     합 ≈ 0.1341 m⁴
    if config.Hull.SHAPE != "a_frame":
        pytest.skip("A형 선체 손 계산")
    assert config.Hull.WATERPLANE_AREA == pytest.approx(0.87, rel=1e-3)
    assert config.Hull.WATERPLANE_INERTIA[0] == pytest.approx(0.1341, rel=0.01)


def test_box_waterplane_matches_box_formula(monkeypatch):
    # 상자 모양이면 예전 직육면체 공식과 같아야 함: 넓이 L·B, roll L·B³/12, pitch B·L³/12
    monkeypatch.setattr(config.Hull, "SHAPE", "box")
    L, B = config.Hull.LENGTH, config.Hull.BEAM
    area, center_x, (i_roll, i_pitch) = config._waterplane()
    assert area == pytest.approx(L * B)
    assert center_x == pytest.approx(0.0, abs=1e-12)
    assert i_roll == pytest.approx(L * B ** 3 / 12, rel=1e-3)
    assert i_pitch == pytest.approx(B * L ** 3 / 12, rel=1e-3)


def test_restoring_stiffness_by_hand():
    # 손 계산 (벽이 곧은 선체): 흘수 T = m/(ρA), KB = T/2, BM = I/V (V = m/ρ), KG = H/2 + COM_z
    # A형 19.6 kg: T = 19.6/(1025·0.87) ≈ 0.02198 m, V ≈ 0.019122 m³, KG ≈ 0.0771 m
    #   roll  GM = 0.01099 + 0.13412/0.019122 − 0.0771 ≈ 6.948 m → k = m·g·GM ≈ 1336
    #   pitch GM = 0.01099 + 0.12733/0.019122 − 0.0771 ≈ 6.593 m → k ≈ 1268
    rho, g = config.Physics.RHO_WATER, config.Physics.GRAVITY
    volume = MASS / rho
    draft = volume / config.Hull.WATERPLANE_AREA
    kg = config.Hull.HEIGHT / 2 + config.Hull.COM[2]
    expected = [MASS * g * (draft / 2 + i / volume - kg) for i in config.Hull.WATERPLANE_INERTIA]
    np.testing.assert_allclose(water.restoring_stiffness(MASS), expected, rtol=1e-12)
    if config.Hull.SHAPE == "a_frame":
        assert water.restoring_stiffness(MASS) == pytest.approx((1336, 1268), rel=0.01)


def test_rot_drag_gives_target_damping_ratio():
    c = water.rot_drag_linear(MASS, INERTIA)
    for axis, (zeta, k, inertia) in enumerate(zip(WaterParams.ROT_DAMPING_RATIO, water.restoring_stiffness(MASS), INERTIA)):
        assert c[axis] / (2 * math.sqrt(k * inertia)) == pytest.approx(zeta)
    assert c[2] == WaterParams.ROT_DRAG_LINEAR[2]  # yaw 는 숫자 그대로


def test_voxel_restoring_stiffness_matches_box_formula():
    # 상자 L×B×H, 무게중심 = 상자 가운데, 흘수 T: k = m·g·(KB + BM − KG), BM = (roll B², pitch L²) / (12·T)
    L, B, H, T, cell = 1.0, 0.6, 0.4, 0.2, 0.02
    axes = [(np.arange(n) + 0.5) * cell - size / 2 for n, size in ((50, L), (30, B), (20, H))]
    points = np.stack(np.meshgrid(*axes, indexing='ij'), axis=-1).reshape(-1, 3)
    mass = config.Physics.RHO_WATER * L * B * T
    k = water.voxel_restoring_stiffness(points, (cell,) * 3, cell ** 3, mass, np.zeros(3))
    mg = mass * config.Physics.GRAVITY
    for value, length in zip(k, (B, L)):
        assert value == pytest.approx(mg * (T / 2 + length ** 2 / (12 * T) - H / 2), rel=0.02)


def test_voxel_restoring_stiffness_rejects_sinking_body():
    points = np.zeros((1, 3))
    with pytest.raises(ValueError, match="가라앉는"):
        water.voxel_restoring_stiffness(points, (0.1,) * 3, 1e-3, 10.0, np.zeros(3))


def test_rescue_pitch_drag_gives_target_damping_ratio():
    k, inertia = 300.0, 12.0
    roll, pitch, yaw = water.rescue_rot_drag_linear(k, inertia)
    assert pitch / (2 * math.sqrt(k * inertia)) == pytest.approx(config.RescueWater.PITCH_DAMPING_RATIO)
    assert (roll, yaw) == (config.RescueWater.ROT_DRAG_LINEAR[0], config.RescueWater.ROT_DRAG_LINEAR[2])
    with pytest.raises(ValueError):
        water.rescue_rot_drag_linear(-1.0, inertia)


@pytest.mark.parametrize("axis, name", [(0, "roll"), (1, "pitch")])
def test_tilt_settles(axis, name):
    # 15° 기울였다 놓으면 3 초 뒤 마지막 0.5 초 동안 흔들림이 처음의 2% 미만이어야 함
    k = water.restoring_stiffness(MASS)[axis]
    c = water.rot_drag_linear(MASS, INERTIA)[axis]
    history = _free_rock(k, INERTIA[axis], c)
    tail = history[-int(0.5 / config.Sim.TIMESTEP):]
    assert np.max(np.abs(tail)) < 0.02 * math.radians(15), f"{name} 흔들림이 멎지 않음"


@pytest.mark.parametrize("axis", [0, 1])
def test_old_small_coefficient_keeps_rocking(axis):
    # 재발 방지: 예전 제안값 8.0 은 250 kg 배 기준 감쇠비 약 0.02 → 3 초 뒤에도 처음의 절반 넘게 흔들림
    # (동경 님 지적 재현). 선체가 바뀌어도 같은 뜻이 되게 숫자 대신 감쇠비 0.02 로 계수를 만들고,
    # 시간도 초 대신 흔들림 주기로 잰다 (가벼운 배는 주기가 짧아 3 초면 훨씬 많이 흔들림).
    k = water.restoring_stiffness(MASS)[axis]
    damping = 2 * 0.02 * math.sqrt(k * INERTIA[axis])
    period = 2 * math.pi * math.sqrt(INERTIA[axis] / k)
    history = _free_rock(k, INERTIA[axis], damping=damping, seconds=4 * period)
    tail = history[-int(period / config.Sim.TIMESTEP):]   # 마지막 한 주기
    assert np.max(np.abs(tail)) > 0.5 * math.radians(15)


def test_unstable_hull_raises(monkeypatch):
    # 무게중심이 너무 높으면 (GM ≤ 0) 바로 에러. A형은 넓어서 BM 이 약 7 m 라 10 m 위로 올린다
    monkeypatch.setattr(config.Hull, "COM", (0.0, 0.0, 10.0))
    with pytest.raises(ValueError, match="뒤집힘"):
        water.restoring_stiffness(MASS)


# ─────────────────────────────────────────────────────────────
# 4. 복셀 부력 — MuJoCo 상자 하나로 확인
# ─────────────────────────────────────────────────────────────
# voxel_buoyancy 는 좌표 변환을 frames.py 로 하므로 MuJoCo data 가 필요하다.
# world.py(가영) 없이도 되도록, 동경 님 tests/test_frames.py 처럼 상자 하나짜리 모델을 직접 만든다.
CALM = WaterParams.WAVES_CALM
RHO_G = config.Physics.RHO_WATER * config.Physics.GRAVITY
HULL_VOLUME = config.Hull.WATERPLANE_AREA * config.Hull.HEIGHT   # 벽이 곧은 선체: 위에서 본 넓이 × 높이
# 흘수만큼 잠긴 위치: 원점(상자 중심)이 수면 위 (높이/2 − 흘수) 에 있어야 선체 바닥이 수면 아래 흘수 깊이에 온다
#   0.2/2 − 0.022 ≈ +0.078 m   (Hull.HEIGHT 0.2 m, Expect.DRAFT ≈ 2.2 cm)
FLOAT_Z = config.Hull.HEIGHT / 2 - config.Expect.DRAFT


def _boat(z=FLOAT_Z, roll_deg=0.0, pitch_deg=0.0):
    """선체 상자 하나짜리 MuJoCo 모델을 만들어 원하는 높이·기울기에 놓는다.

    물리 시뮬레이션은 돌리지 않고(mj_forward 만) "이 자세일 때 부력이 얼마인가"만 본다.
    돌려주는 값: (model, data, body_id)
    """
    spec = mujoco.MjSpec()
    body = spec.worldbody.add_body(name=config.Names.BOAT_BODY)
    body.add_freejoint()
    body.add_geom(
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=(config.Hull.LENGTH / 2, config.Hull.BEAM / 2, config.Hull.HEIGHT / 2),  # MuJoCo box 는 절반 크기
    )
    body.explicitinertial = True
    body.mass = config.Hull.MASS
    body.ipos = config.Hull.COM
    body.inertia = config.Hull.INERTIA
    model = spec.compile()
    data = mujoco.MjData(model)

    # 자세 = 쿼터니언 (w, x, y, z). 롤은 x 축(앞), 피치는 y 축(왼쪽) 둘레 회전.
    # 두 회전을 곱해서 한 번에 (롤 → 피치 순서는 여기선 한쪽만 쓰므로 상관없음)
    roll_q = np.array([math.cos(math.radians(roll_deg) / 2), math.sin(math.radians(roll_deg) / 2), 0, 0])
    pitch_q = np.array([math.cos(math.radians(pitch_deg) / 2), 0, math.sin(math.radians(pitch_deg) / 2), 0])
    quat = np.zeros(4)
    mujoco.mju_mulQuat(quat, pitch_q, roll_q)

    data.qpos[0:3] = (0.0, 0.0, z)   # freejoint 위치
    data.qpos[3:7] = quat            # freejoint 자세
    mujoco.mj_forward(model, data)   # 위치·자세로부터 xpos, xmat, xipos(무게중심) 계산
    return model, data, model.body(config.Names.BOAT_BODY).id


def test_voxels_fill_the_hull():
    centers_b, cell_size, cell_volume = water.make_voxels()
    assert len(centers_b) == np.prod(WaterParams.VOXEL_RES)  # 감싸는 상자 전체 30×8×4 = 960 칸
    np.testing.assert_allclose(centers_b.mean(axis=0), 0.0, atol=1e-12)  # 칸들의 가운데 = 원점(상자 중심)
    # 부분 복셀: 칸마다 선체가 덮는 비율만큼 부피 → 부피 합 = 선체 부피, 부피 가중 가운데 x = 넓이 중심
    hull_b, _, hull_volume = water.make_hull_voxels()
    assert hull_volume.sum() == pytest.approx(HULL_VOLUME)
    assert np.average(hull_b[:, 0], weights=hull_volume) == pytest.approx(config.Hull.WATERPLANE_CENTER_X, abs=1e-6)
    assert np.all((hull_volume > 0) & (hull_volume <= cell_volume * (1 + 1e-12)))


def test_partial_voxels_match_exact_waterplane():
    # 칸 경계와 안 맞는 다리·곡선도 넓이·부력 중심이 실제 모양(촘촘한 격자)과 맞아야 함 (2026-12-01)
    #   칸 중심 하나로 안/밖을 정하던 때 no_tube 는 넓이 −6%, 부력 중심 +25 mm 였음
    exact_area, exact_x, _ = config._waterplane(step=0.001)
    assert config.Hull.WATERPLANE_AREA == pytest.approx(exact_area, rel=2e-3)
    assert config.Hull.WATERPLANE_CENTER_X == pytest.approx(exact_x, abs=1e-3)


def test_out_of_water_no_buoyancy():
    _, data, bid = _boat(z=5.0)
    forces, _, volume = water.voxel_buoyancy(data, bid, waves=CALM)
    assert volume == 0.0
    assert np.all(forces == 0.0)


def test_fully_submerged_buoyancy():
    # 완전히 잠기면 부력 = 선체 부피 × ρg
    _, data, bid = _boat(z=-5.0)
    forces, _, volume = water.voxel_buoyancy(data, bid, waves=CALM)
    assert volume == pytest.approx(HULL_VOLUME)
    assert forces[:, 2].sum() == pytest.approx(HULL_VOLUME * RHO_G)


def test_buoyancy_points_up_only():
    _, data, bid = _boat(roll_deg=17)
    forces, _, _ = water.voxel_buoyancy(data, bid, waves=WaterParams.WAVES_DEFAULT)
    assert np.all(forces[:, :2] == 0.0)  # 옆으로 미는 성분 없음
    assert np.all(forces[:, 2] >= 0.0)   # 아래로 당기는 부력 없음


def test_floats_at_hand_draft():
    # 완료 기준 미리 확인: 흘수(Expect.DRAFT ≈ 0.022 m) 위치에서 부력 합 = 배 무게
    model, data, bid = _boat()
    forces, _, _ = water.voxel_buoyancy(data, bid, waves=CALM)
    weight = model.body_subtreemass[bid] * config.Physics.GRAVITY  # 배 무게도 MuJoCo 모델에서 읽음
    assert forces[:, 2].sum() == pytest.approx(weight)


def test_uses_simulation_time():
    # t 를 안 주면 data.time 을 쓴다 → 파도가 있으면 시간에 따라 부력이 달라짐
    _, data, bid = _boat()
    early = water.voxel_buoyancy(data, bid)[2]
    data.time = 1.3
    late = water.voxel_buoyancy(data, bid)[2]
    assert early != pytest.approx(late)


class _CountingSea(Sea):
    """sea.eta 를 몇 점으로 불렀는지 기록하는 불규칙 바다 (하나개와 같은 Hs·Tp·성분 수)."""

    def __init__(self):
        super().__init__('irregular', hs=1.0, tp=4.0, n=16, seed=1004)
        self.asked = []

    def eta(self, x, y, t):
        self.asked.append(np.size(x))
        return super().eta(x, y, t)


def _body_cloud(cx, cy, n=1284, length=1.8, width=0.5, yaw=0.6, seed=0):
    """사람 크기 몸체를 덮는 점들 (월드 x, y). 기울어진 방향으로 놓는다."""
    rng = np.random.default_rng(seed)
    a, b = rng.uniform(-length / 2, length / 2, n), rng.uniform(-width / 2, width / 2, n)
    return cx + a * math.cos(yaw) - b * math.sin(yaw), cy + a * math.sin(yaw) + b * math.cos(yaw)


def test_sparse_surface_matches_every_point_on_irregular_sea():
    # 몸체가 파장(주 약 25 m)보다 훨씬 작아서 성긴 격자 보간이 칸마다 계산한 값과 거의 같다 (2026-12-03)
    sea = _CountingSea()
    for k, (cx, cy) in enumerate(((0.0, 0.0), (-12.0, 7.0), (30.0, -4.0))):
        x, y = _body_cloud(cx, cy, seed=k)
        for t in (3.0, 7.7, 12.4):
            sea.asked.clear()
            got = water.sparse_surface(x, y, t, sea)
            assert sea.asked and max(sea.asked) < 40               # 1284 점 대신 격자 점만 계산
            want = Sea.eta(sea, x, y, t)
            assert np.abs(got - want).max() < 0.01


def test_sparse_surface_asks_every_point_when_it_would_not_save_work():
    sea = _CountingSea()
    x, y = np.array([0.0, 3.0, 6.0]), np.array([0.0, 0.0, 1.0])   # 격자가 점보다 많아진다
    np.testing.assert_allclose(water.sparse_surface(x, y, 2.0, sea), Sea.eta(sea, x, y, 2.0))
    assert sea.asked == [3]


def test_sparse_surface_asks_every_point_inside_rock_water_box():
    # 바위 둘레 얕은 물 계산 상자에 걸치면 보간하지 않는다 (바위 앞 물은 짧은 거리에서 갑자기 솟는다)
    sea = _CountingSea()
    sea.swe = types.SimpleNamespace(t=0.0, bounds=(0.5, 10.0, -5.0, 5.0))
    x, y = _body_cloud(0.0, 0.0)
    water.sparse_surface(x, y, 2.0, sea)
    assert sea.asked == [x.size]
    sea.asked.clear()
    sea.swe.t = None                                            # 아직 계산 전이면 상자가 없는 것과 같다
    water.sparse_surface(x, y, 2.0, sea)
    assert max(sea.asked) < 40


def test_buoyancy_on_sea_uses_sparse_surface_and_matches_full_volume(monkeypatch):
    _, data, bid = _boat()
    sea = _CountingSea()
    _, _, volume = water.voxel_buoyancy(data, bid, t=5.0, waves=sea)
    assert max(sea.asked) < len(water.make_hull_voxels()[0])
    monkeypatch.setattr(water, 'sparse_surface', lambda x, y, t, s, **k: s.eta(x, y, t))   # 칸마다 계산
    _, _, full = water.voxel_buoyancy(data, bid, t=5.0, waves=sea)
    assert volume == pytest.approx(full, rel=0.01)


def _tilt_torque(**tilt):
    """흘수 위치에서 배를 기울였을 때, 무게중심 기준 부력 토크 (월드 좌표).
    토크 = Σ (작용점 − 무게중심) × 힘. 무게중심 위치는 MuJoCo 가 계산한 data.xipos 를 쓴다."""
    _, data, bid = _boat(**tilt)
    forces, points, _ = water.voxel_buoyancy(data, bid, waves=CALM)
    return np.cross(points - data.xipos[bid], forces).sum(axis=0)


# 바닥 모서리가 물 밖으로 나오는 각도 = atan(2·흘수 / 폭). A형(흘수 2.2 cm, 폭 1.2 m)은 약 2.1°.
# 이 각도를 넘으면 복원 토크가 거의 늘지 않아서 작은 각도 공식 k·θ 가 맞지 않는다.
EDGE_EMERGE_DEG = math.degrees(math.atan(2 * config.Expect.DRAFT / config.Hull.BEAM))


@pytest.mark.parametrize("deg", [3, -3, 15, -15])
def test_roll_restores(deg):
    # PoC 재발 방지: 기울이면 반대 방향으로 되돌리는 토크가 생겨야 함 (한 점 부력이면 0 이 됨)
    torque = _tilt_torque(roll_deg=deg)
    assert np.sign(torque[0]) == -np.sign(deg)


@pytest.mark.parametrize("deg", [1.5, -1.5])
def test_roll_small_angle_matches_hand(deg):
    # 크기는 모서리가 잠겨 있는 작은 각도에서만 직육면체 손 계산(k·θ)과 비교한다.
    # 30% 허용: 폭 방향 칸 수가 적어서 생기는 복셀 근사 오차
    assert abs(deg) < EDGE_EMERGE_DEG, "작은 각도 공식은 모서리가 잠겨 있을 때만 성립"
    torque = _tilt_torque(roll_deg=deg)
    k_roll = water.restoring_stiffness(config.Hull.MASS)[0]
    assert abs(torque[0]) == pytest.approx(k_roll * math.radians(abs(deg)), rel=0.3)


@pytest.mark.parametrize("deg", [3, -3])
def test_pitch_restores(deg):
    torque = _tilt_torque(pitch_deg=deg)
    assert np.sign(torque[1]) == -np.sign(deg)


# ─────────────────────────────────────────────────────────────
# 5. 물 저항
# ─────────────────────────────────────────────────────────────
# Water.add_forces 와 같은 경로: 완전히 잠긴 기준 계수 → 흘수만큼 잠긴 상태로 줄이기
# (똑바로 흘수에 떠 있으면 wet_ratio = 흘수 / 높이, damping_scale = 1)
BASE_COEFFS = water.boat_drag_coefficients(config.Hull.MASS, config.Hull.INERTIA)
COEFFS = water.wetted_drag(BASE_COEFFS, config.Expect.DRAFT / config.Hull.HEIGHT, 1.0)


def _moving_boat(yaw_deg=0.0, vel_w=(0.0, 0.0, 0.0), omega_b=(0.0, 0.0, 0.0)):
    """흘수 위치의 상자를 yaw_deg 만큼 돌려 놓고, 속도를 준 상태로 만든다.

    MuJoCo freejoint 속도(qvel) 규칙: 앞 3개 = 이동 속도(월드 좌표), 뒤 3개 = 회전 속도(몸체 좌표)
    """
    model, data, bid = _boat()
    half = math.radians(yaw_deg) / 2
    data.qpos[3:7] = (math.cos(half), 0, 0, math.sin(half))  # z 축(위) 둘레 회전 = 방향 돌리기
    data.qvel[0:3] = vel_w
    data.qvel[3:6] = omega_b
    mujoco.mj_forward(model, data)
    return model, data, bid


# ── 계수 ──
def test_heave_damping_ratio():
    # 계산한 위아래 계수를 거꾸로 감쇠비로 바꾸면 config 값(0.3)이 나와야 함 (용수철 세기 = ρ·g·수면 넓이)
    k = config.Physics.RHO_WATER * config.Physics.GRAVITY * config.Hull.WATERPLANE_AREA
    zeta = COEFFS["lin"][2] / (2 * math.sqrt(config.Hull.MASS * k))
    assert zeta == pytest.approx(WaterParams.HEAVE_DAMPING_RATIO)


def test_surge_drag_by_hand():
    # 앞으로 1 m/s: F = −(선형 계수 × 1 + ½ × 물 밀도 × Cd × 앞면 넓이(폭 × 흘수) × 1²)
    # 숫자를 직접 적지 않고 config 에서 읽는다 → 선체 크기가 바뀌어도 테스트를 고칠 필요 없음
    force_b, _ = water.drag_b([1.0, 0.0, 0.0], [0.0, 0.0, 0.0], COEFFS)
    expected = -(WaterParams.DRAG_LINEAR[0]
                 + 0.5 * config.Physics.RHO_WATER * WaterParams.DRAG_CD[0]
                 * (config.Hull.BEAM * config.Expect.DRAFT))
    assert force_b[0] == pytest.approx(expected)
    assert force_b[1] == 0.0 and force_b[2] == 0.0  # 앞으로만 움직이면 옆·위아래 저항 없음


def test_sideways_harder_than_forward():
    # 같은 속도라도 옆으로 미는 게 훨씬 힘들어야 함 (옆면이 앞면보다 넓고 Cd 도 큼)
    # A형은 길이 1.5 · 폭 1.2 로 옆면/앞면 넓이 비가 1.25 라 직육면체(2.2)보다 차이가 작음 → 2배로 확인
    forward, _ = water.drag_b([1.0, 0, 0], [0, 0, 0], COEFFS)
    sideways, _ = water.drag_b([0, 1.0, 0], [0, 0, 0], COEFFS)
    assert abs(sideways[1]) > 2 * abs(forward[0])


def test_heave_quad_uses_full_bottom_area():
    # 위아래로 물을 미는 면은 바닥(길이 × 폭)이라 잠긴 깊이와 상관없이 넓이가 같다.
    #   → 앞뒤·옆 2차 계수만 잠긴 비율만큼 줄고, heave 2차 계수는 damping_scale 만 곱해진다.
    wet = config.Expect.DRAFT / config.Hull.HEIGHT
    full = water.wetted_drag(BASE_COEFFS, wet, 1.0)
    np.testing.assert_allclose(full["quad"][:2], BASE_COEFFS["quad"][:2] * wet)
    assert full["quad"][2] == pytest.approx(BASE_COEFFS["quad"][2])
    # 물 밖으로 나오면(damping_scale 0) heave 2차 저항도 사라진다
    dry = water.wetted_drag(BASE_COEFFS, 0.0, 0.0)
    assert dry["quad"][2] == 0.0


# ── 방향: 저항은 언제나 움직임의 반대 ──
def test_no_motion_no_drag():
    force_b, torque_b = water.drag_b([0, 0, 0], [0, 0, 0], COEFFS)
    assert np.all(force_b == 0.0) and np.all(torque_b == 0.0)


def test_drag_opposes_motion():
    # 아무렇게나 움직여도, 축마다 저항 부호가 속도 부호의 반대
    rng = np.random.default_rng(1)
    for _ in range(20):
        v, w = rng.uniform(-3, 3, 3), rng.uniform(-2, 2, 3)
        force_b, torque_b = water.drag_b(v, w, COEFFS)
        assert np.all(force_b * v < 0)
        assert np.all(torque_b * w < 0)


def test_drag_grows_faster_than_speed():
    # 2차 항 때문에 속도 2배 → 힘은 2배보다 커야 함
    slow, _ = water.drag_b([1.0, 0, 0], [0, 0, 0], COEFFS)
    fast, _ = water.drag_b([2.0, 0, 0], [0, 0, 0], COEFFS)
    assert abs(fast[0]) > 2 * abs(slow[0])


# ── MuJoCo + frames 로 실제 상태에서 ──
def test_drag_uses_body_axes():
    # 좌표 축 검사 (노션 06 문제 2): 배를 90° 돌려 놓으면 "앞" = 월드 +y.
    # 월드 +y 로 1 m/s 움직이면, 배 입장에선 "앞으로" 가는 것이므로 앞뒤 저항(약 36 N)이 −y 로 나와야 함.
    # 축이 섞이면 좌우 저항(훨씬 큼)이 나와서 이 테스트가 깨진다.
    model, data, bid = _moving_boat(yaw_deg=90, vel_w=(0.0, 1.0, 0.0))
    force_w, _ = water.water_drag(model, data, bid, COEFFS)
    surge_drag, _ = water.drag_b([1.0, 0, 0], [0, 0, 0], COEFFS)
    np.testing.assert_allclose(force_w, (0.0, surge_drag[0], 0.0), atol=1e-9)


def test_current_pushes_still_boat(monkeypatch):
    # 해류: 배는 가만히 있고 물이 동쪽(+x)으로 1 m/s 흐르면, 배는 동쪽으로 밀려야 함
    monkeypatch.setattr(WaterParams, "WATER_VELOCITY_W", (1.0, 0.0, 0.0))
    model, data, bid = _moving_boat()
    force_w, _ = water.water_drag(model, data, bid, COEFFS)
    assert force_w[0] > 0
    np.testing.assert_allclose(force_w[1:], 0.0, atol=1e-9)


def test_drifting_with_current_no_drag(monkeypatch):
    # 물과 같은 속도로 떠내려가면 물에 대해선 멈춰 있는 것 → 저항 0
    monkeypatch.setattr(WaterParams, "WATER_VELOCITY_W", (0.5, -0.3, 0.0))
    model, data, bid = _moving_boat(yaw_deg=30, vel_w=(0.5, -0.3, 0.0))
    force_w, _ = water.water_drag(model, data, bid, COEFFS)
    np.testing.assert_allclose(force_w, 0.0, atol=1e-9)


def test_roll_rate_resisted():
    # 좌우로 기우는 중(roll 회전 속도 +)이면 반대 방향(−) 토크로 막아야 함
    model, data, bid = _moving_boat(omega_b=(0.5, 0.0, 0.0))
    _, torque_w = water.water_drag(model, data, bid, COEFFS)
    assert torque_w[0] < 0


def _sideways_body_moving_along_its_z():
    """x 축 둘레로 90° 눕혀 몸체 z 축이 세상 옆(−y)을 향하게 하고, 그 방향(월드 −y)으로 1 m/s 움직인다.

    착수한 구명환이 이런 자세였다 (몸체 z 축이 옆을 향하고 그 방향으로 미끄러짐, 2026-11-20).
    """
    model, data, bid = _boat()
    half = math.radians(90) / 2
    data.qpos[3:7] = (math.cos(half), math.sin(half), 0, 0)   # x 축 둘레 90° → 몸체 z = 월드 −y
    data.qvel[0:3] = (0.0, -1.0, 0.0)
    mujoco.mj_forward(model, data)
    return model, data, bid


def test_sideways_body_keeps_drag_along_its_z():
    # 재발 방지: 몸체 z 축이 옆을 향한 몸체(사람·구명환)가 그 축 방향으로 움직이면 저항이 있어야 한다.
    #   heave 보정(세상 위아래 속도만 쓰기)을 모든 몸체에 쓰면 이 저항이 0 이 되어,
    #   착수한 환이 멈추지 않고 0.31 m/s 로 미끄러져 사람이 못 잡았다 (발사 미션 ATTACH 시간 초과).
    model, data, bid = _sideways_body_moving_along_its_z()
    force_w, _ = water.water_drag(model, data, bid, COEFFS)          # 기본값 = 보정 없음 (사람·구명환 경로)
    along_z, _ = water.drag_b([0.0, 0.0, 1.0], [0, 0, 0], COEFFS)   # 몸체 z 축으로 1 m/s 일 때의 저항 크기
    np.testing.assert_allclose(force_w, (0.0, -along_z[2], 0.0), atol=1e-9)   # 움직임(−y)의 반대 = +y
    assert force_w[1] > 0


def test_heave_world_only_assumes_upright_body():
    # heave 보정은 "몸체 z = 위" 를 가정한다 → 옆으로 누운 몸체에 켜면 그 축 저항이 사라진다.
    #   그래서 Water 는 배에만 켠다 (heave_world_only=(body_id == 배)). 이 테스트는 그 가정을 기록해 둔다.
    model, data, bid = _sideways_body_moving_along_its_z()
    force_w, _ = water.water_drag(model, data, bid, COEFFS, heave_world_only=True)
    np.testing.assert_allclose(force_w, 0.0, atol=1e-9)


def _tilted_boat(roll_deg, pitch_deg, vel_w):
    """흘수 위치의 상자를 롤·피치만큼 기울이고 월드 속도 vel_w 를 준다."""
    model, data, bid = _boat()
    quat = np.zeros(4)
    mujoco.mju_euler2Quat(quat, np.radians([roll_deg, pitch_deg, 0.0]), "xyz")
    data.qpos[3:7] = quat
    data.qvel[0:3] = vel_w
    mujoco.mj_forward(model, data)
    return model, data, bid


def test_boat_drag_never_pushes_along_its_motion():
    # 배 저항은 움직임을 멈추게만 해야 한다: 힘 · 속도 ≤ 0 (어떤 기울기·속도에서도).
    #   heave 힘을 몸체 z 축으로 걸던 때는 기운 배가 위아래로 움직이면 옆으로 미는 성분이 생겨,
    #   파도 속에서 추력 0 인데 0.61 m/s 표류했다 (2026-11-24, 월미도 견인 시간 초과).
    #   앞뒤·옆 저항이 크면 heave 의 옆 성분을 가려서, heave 계수만 남겨 그 몫만 본다.
    heave_only = dict(COEFFS)
    heave_only["lin"] = COEFFS["lin"] * np.array([0.0, 0.0, 1.0])
    heave_only["quad"] = COEFFS["quad"] * np.array([0.0, 0.0, 1.0])
    rng = np.random.default_rng(1004)
    for _ in range(200):
        roll, pitch = rng.uniform(-15.0, 15.0, size=2)
        vel_w = rng.uniform(-2.0, 2.0, size=3)
        for coeffs in (COEFFS, heave_only):
            model, data, bid = _tilted_boat(roll, pitch, vel_w)
            force_w, _ = water.water_drag(model, data, bid, coeffs, heave_world_only=True)
            assert force_w @ vel_w <= 1e-9


def test_boat_heave_drag_is_world_vertical_and_unchanged_when_upright():
    # 기운·뒤집힌 배가 세상 위로만 움직이면: heave 몫은 예전 힘(몸체 z)의 월드 z 성분만 남는다 (옆 몫 없음).
    #   옆 성분은 sway·surge 저항(몸체 축)에서만 나온다. 뒤집힌 배(180°)도 heave 몫이 움직임을 막아야 한다.
    for roll in (10.0, 180.0):
        model, data, bid = _tilted_boat(roll, 0.0, (0.0, 0.0, 0.5))
        force_w, _ = water.water_drag(model, data, bid, COEFFS, heave_world_only=True)
        vel_b = frames.world_to_body(data, bid, np.array([0.0, 0.0, 0.5]))   # 월드 위로만 → heave 칸도 같은 값
        drag, _ = water.drag_b(vel_b, [0.0, 0.0, 0.0], COEFFS)
        side_w = frames.body_to_world(data, bid, np.array([drag[0], drag[1], 0.0]))
        up = frames.body_to_world(data, bid, np.array([0.0, 0.0, 1.0]))[2]
        np.testing.assert_allclose(force_w, side_w + np.array([0.0, 0.0, drag[2] * up]), atol=1e-9)
        assert force_w[2] - side_w[2] < 0                  # 위로 움직이면 heave 몫은 아래로
    # 똑바로 떠 있으면 몸체 z = 월드 z → 예전 계산(전부 몸체 축으로 되돌리기)과 같다
    model, data, bid = _moving_boat(yaw_deg=30.0, vel_w=(1.2, -0.4, 0.3))
    force_w, _ = water.water_drag(model, data, bid, COEFFS, heave_world_only=True)
    vel_b = frames.world_to_body(data, bid, np.array([1.2, -0.4, 0.3]))
    drag, _ = water.drag_b(vel_b, [0.0, 0.0, 0.0], COEFFS)
    np.testing.assert_allclose(force_w, frames.body_to_world(data, bid, drag), atol=1e-9)


# ─────────────────────────────────────────────────────────────
# 6. 실제 시뮬레이션: 물 + 로봇을 조립해서 시간을 흘려 본다 (1주차 완료 기준)
# ─────────────────────────────────────────────────────────────
# 지금까지(1~5)는 "이 자세라면 힘이 얼마인가"를 본 정지 사진 테스트.
# 여기서는 MuJoCo 가 0.002 초씩 배를 실제로 움직이게 하고, 몇 초 뒤 어디에 멈췄는지 본다.
# 부품이 각각 맞아도 조립(부호·중복·좌표·g 불일치 등)이 틀리면 여기서 드러난다.
from sim.robot.robot import Robot  # noqa: E402  (이 섹션에서만 씀)
from sim.water.water import Water  # noqa: E402
from sim.world.world import build_world  # noqa: E402

# 흘수 허용 오차: config.Expect.DRAFT_TOL 이 채연 님과 합의 전이라 None → 그때까지 임시로 1 mm
DRAFT_TOL = config.Expect.DRAFT_TOL if config.Expect.DRAFT_TOL is not None else 0.001


def _sim_world(lift=0.0, roll_deg=0.0):
    """가영 님 build_world 로 물(잔잔한 물) + 동경 님 로봇(배)만 조립.

    로봇 build 가 배를 처음부터 흘수 위치에 놓는다. lift 만큼 더 올리고 roll_deg 만큼 기울여서 시작.
    """
    world = build_world(parts=(Water(waves=CALM), Robot()))
    water_part, robot = world.parts
    adr = robot.qpos_adr
    world.data.qpos[adr + 2] += lift
    half = math.radians(roll_deg) / 2
    world.data.qpos[adr + 3:adr + 7] = (math.cos(half), math.sin(half), 0, 0)  # x 축(앞) 둘레 = 롤
    mujoco.mj_forward(world.model, world.data)
    return world, water_part, robot


def _run(world, seconds):
    """seconds 초만큼 시뮬레이션. 한 칸(0.002 초)마다 팀 약속 순서대로:
    acc 비우기 → 물 → 로봇 → acc 를 MuJoCo 에 쓰기 → 한 칸 전진 (phase_manager.py 의 순서)

    돌려주는 값: 칸마다의 흘수 기록 [m] (흘수 = 높이/2 − 배 원점 높이)
    """
    water_part, robot = world.parts
    adr = robot.qpos_adr
    drafts = []
    for _ in range(round(seconds / world.model.opt.timestep)):
        world.acc.reset()
        water_part.add_forces(world.model, world.data, world.acc)
        robot.add_forces(world.model, world.data, world.acc)  # 명령 0 → 추력 0
        world.acc.apply(world.model, world.data)
        mujoco.mj_step(world.model, world.data)
        drafts.append(config.Hull.HEIGHT / 2 - world.data.qpos[adr + 2])
    return np.array(drafts)


def _roll_deg(world):
    q = world.data.qpos[world.parts[1].qpos_adr + 3:][:4]  # 쿼터니언 (w, x, y, z)
    return math.degrees(math.atan2(2 * (q[0] * q[1] + q[2] * q[3]), 1 - 2 * (q[1] ** 2 + q[2] ** 2)))


def test_bind_fails_loudly_without_boat():
    # 로봇 없이 물만 조립하면 배를 못 찾음 → 조용히 넘어가지 말고 바로 멈춰야 함
    with pytest.raises(AssertionError, match="boat"):
        build_world(parts=(Water(),))


def test_bind_reads_model():
    world, water_part, _ = _sim_world()
    assert water_part.body_id == world.model.body(config.Names.BOAT_BODY).id
    assert len(water_part.voxels[0]) == len(water.make_hull_voxels()[0])   # 모양 밖 칸은 버림


def test_drop_settles_at_hand_draft():
    # ★ 1주차 완료 기준: 물 위 5 cm 에서 떨어뜨리면 출렁이다가 손 계산 흘수(Expect.DRAFT ≈ 0.022 m)에 멈춘다
    world, _, _ = _sim_world(lift=0.05)
    drafts = _run(world, seconds=5.0)
    assert np.all(np.isfinite(drafts)), "계산이 폭발함 (NaN)"
    assert drafts.max() > config.Expect.DRAFT + 0.005, "정답보다 더 깊이 내려갔다 올라오는 출렁임이 있어야 함"
    assert drafts[-1] == pytest.approx(config.Expect.DRAFT, abs=DRAFT_TOL)
    # 마지막 1 초 동안 흔들림이 거의 없어야 "멈췄다"고 봄
    last_second = drafts[-round(1.0 / config.Sim.TIMESTEP):]
    assert last_second.max() - last_second.min() < DRAFT_TOL


def test_starts_still_at_draft():
    # 로봇이 처음부터 흘수 위치에 놓으므로, 그대로 두면 거의 움직이지 않아야 함
    world, _, _ = _sim_world()
    drafts = _run(world, seconds=1.0)
    assert np.abs(drafts - config.Expect.DRAFT).max() < DRAFT_TOL


def test_roll_release_settles():
    # 동경 님 요청: 15° 기울였다 놓으면 흔들리다 멈추는지 (실제 MuJoCo + 복셀 부력 + 회전 감쇠)
    world, _, _ = _sim_world(roll_deg=15)
    _run(world, seconds=3.0)
    assert abs(_roll_deg(world)) < 0.5


def test_build_world_connects_surface_to_robot():
    # 파도-로봇 연동 (WaterAPI.SHARED_STATE: 함수 전달): 조립하면 로봇이 이 물의 wave_height 를 받는다
    _, water_part, robot = _sim_world()
    assert robot.surface_height == water_part.wave_height
    # 물 객체의 파도를 바꾸면 로봇이 보는 수면도 같이 바뀜 (같은 물을 봄)
    water_part.waves = ((0.5, 8.0, 0.0, 0.0),)
    assert robot.surface_height(0.0, 0.0, 0.0) == pytest.approx(0.5)


def test_build_world_keeps_explicit_surface():
    # 직접 준 수면 함수는 덮어쓰지 않음
    def own(x, y, t):
        return np.zeros_like(np.asarray(x, dtype=float))
    world = build_world(parts=(Water(waves=CALM), Robot(surface_height=own)))
    assert world.parts[1].surface_height is own


def test_no_water_no_connection():
    # 물이 없으면 연결할 수면도 없음 → 1주차 가정 "항상 물속" 그대로
    world = build_world(parts=(Robot(),), gravity=0)
    assert world.parts[0].surface_height is None


# ─────────────────────────────────────────────────────────────
# 7. 부가질량 (surge·sway 만. heave·yaw·결합항은 아직 없음)
# ─────────────────────────────────────────────────────────────
# 속도가 바뀔 때만 생기는 힘: F_b = −m_a · a_b (m_a = 계수 × 배 질량, 축마다 따로).
# 가속도는 직전 스텝과의 속도 차이로 구한다 (한 스텝 늦음 → 계수 < 1 이어야 안정).
from sim import frames  # noqa: E402

# 잔잔한 물 표류 기준: config.Expect.DRIFT_* 가 채연 님과 합의 전이라 None → 노션 초안 60 s / 0.1 m
DRIFT_SECONDS = config.Expect.DRIFT_SECONDS if config.Expect.DRIFT_SECONDS is not None else 60.0
DRIFT_MAX = config.Expect.DRIFT_MAX if config.Expect.DRIFT_MAX is not None else 0.1


@pytest.fixture
def added_mass_on(monkeypatch):
    monkeypatch.setattr(WaterParams, "ADDED_MASS_ENABLED", True)


@pytest.fixture
def no_surge_sway_drag(monkeypatch):
    # 손 계산을 깔끔하게: 앞뒤·좌우 저항을 0 으로 (위아래는 그대로 둬서 배가 떠 있게)
    monkeypatch.setattr(WaterParams, "DRAG_LINEAR", (0.0, 0.0, None))
    monkeypatch.setattr(WaterParams, "DRAG_CD", (0.0, 0.0, WaterParams.DRAG_CD[2]))


def _push(world, force_b, seconds):
    """배에 몸체 기준 일정한 힘 force_b [N] 을 무게중심에 걸고 seconds 초 진행.
    돌려주는 값: 마지막 몸체 기준 속도 (앞뒤, 좌우, 위아래) [m/s]"""
    water_part, robot = world.parts
    bid = water_part.body_id
    for _ in range(round(seconds / world.model.opt.timestep)):
        world.acc.reset()
        water_part.add_forces(world.model, world.data, world.acc)
        robot.add_forces(world.model, world.data, world.acc)
        world.acc.add(bid, frames.body_to_world(world.data, bid, force_b))
        world.acc.apply(world.model, world.data)
        mujoco.mj_step(world.model, world.data)
    vel_w, _ = frames.body_velocity_w(world.model, world.data, bid)
    return frames.world_to_body(world.data, bid, vel_w)


# ── 계수 ──
def test_added_mass_from_config():
    # 배 질량 대비 비율 (떠 있는 배는 배 질량 = 밀어낸 물 질량). heave 는 이번 주 미지원 → 0
    m_a = water.added_mass(MASS)
    assert m_a[0] == pytest.approx(WaterParams.ADDED_MASS_COEF[0] * MASS)
    assert m_a[1] == pytest.approx(WaterParams.ADDED_MASS_COEF[1] * MASS)
    assert m_a[2] == 0.0


def test_added_mass_coefficients_below_one():
    # 직전 스텝 가속도를 쓰는 방식은 계수 ≥ 1 이면 발산할 수 있음 → 설정 단계에서 막는다
    assert all(0.0 <= c < 1.0 for c in WaterParams.ADDED_MASS_COEF[:2])


def test_heave_added_mass_rejected(monkeypatch, added_mass_on):
    # heave 값을 넣으면 조용히 무시하지 말고 바로 멈춘다
    monkeypatch.setattr(WaterParams, "ADDED_MASS_COEF", (*WaterParams.ADDED_MASS_COEF[:2], 1.0))
    with pytest.raises(ValueError, match="heave"):
        build_world(parts=(Water(waves=CALM), Robot()))


# ── 방향 (노션 06 문제 2): 몸체 축 기준, 가속 반대 방향 ──
def test_added_mass_opposes_accel_in_body_axes():
    # 배를 90° 돌려 놓으면 몸체 앞(x) = 월드 +y, 몸체 왼쪽(y) = 월드 −x
    _, data, bid = _moving_boat(yaw_deg=90)
    m_a = water.added_mass(MASS)
    surge = water.added_mass_force_w(data, bid, (0.0, 1.0, 0.0), m_a)   # 앞으로 1 m/s²
    np.testing.assert_allclose(surge, (0.0, -m_a[0], 0.0), atol=1e-9)
    sway = water.added_mass_force_w(data, bid, (-1.0, 0.0, 0.0), m_a)   # 왼쪽으로 1 m/s²
    np.testing.assert_allclose(sway, (m_a[1], 0.0, 0.0), atol=1e-9)


# ── 실제 시뮬레이션 ──
@pytest.mark.parametrize("axis", [0, 1])
@pytest.mark.parametrize("enabled", [True, False])
def test_push_matches_hand(monkeypatch, no_surge_sway_drag, axis, enabled):
    # 저항 없이 일정한 힘 F 를 t 초 → 속도 = F · t / (m + m_a)   (부가질량 끄면 m_a = 0)
    monkeypatch.setattr(WaterParams, "ADDED_MASS_ENABLED", enabled)
    world, water_part, _ = _sim_world()
    mass = world.model.body_subtreemass[water_part.body_id]
    m_a = water.added_mass(mass)[axis] if enabled else 0.0
    force, seconds = 10.0, 0.5
    force_b = np.zeros(3)
    force_b[axis] = force
    vel_b = _push(world, force_b, seconds)
    assert vel_b[axis] == pytest.approx(force * seconds / (mass + m_a), rel=0.02)


def test_terminal_speed_unchanged(monkeypatch):
    # 부가질량은 속도가 바뀔 때만 작용 → 오래 밀어 일정 속도가 되면 켜든 끄든 같아야 함
    final = {}
    for enabled in (False, True):
        monkeypatch.setattr(WaterParams, "ADDED_MASS_ENABLED", enabled)
        world, _, _ = _sim_world()
        vel_b = _push(world, (0.0, 20.0, 0.0), seconds=8.0)
        assert np.all(np.isfinite(vel_b)), "계산이 폭발함 (NaN)"
        final[enabled] = vel_b[1]
    assert final[True] == pytest.approx(final[False], rel=0.01)


def _first_load(world, water_part):
    """배에 속도를 준 직후, 물이 처음 거는 외력 (xfrc_applied 사본)."""
    dof = world.model.body_dofadr[water_part.body_id]   # 배 freejoint 의 속도 시작 위치
    world.data.qvel[dof:dof + 3] = (1.0, 0.5, 0.0)      # 월드 기준 이동 속도
    mujoco.mj_forward(world.model, world.data)
    world.acc.reset()
    water_part.add_forces(world.model, world.data, world.acc)
    world.acc.apply(world.model, world.data)
    return world.data.xfrc_applied.copy()


def test_no_kick_on_first_step_or_reset(monkeypatch):
    # 직전 속도가 없을 때(첫 스텝, 리셋 직후)는 속도가 있어도 부가질량 힘 0
    # → 같은 상태에서 부가질량을 끈 물과 외력이 똑같아야 함
    loads = {}
    for enabled in (True, False):
        monkeypatch.setattr(WaterParams, "ADDED_MASS_ENABLED", enabled)
        world, water_part, _ = _sim_world()
        first = _first_load(world, water_part)
        _push(world, (0.0, 20.0, 0.0), seconds=0.1)       # 몇 스텝 돌려 직전 속도를 남김
        mujoco.mj_resetData(world.model, world.data)       # 시간이 0 으로 돌아감 = 리셋
        mujoco.mj_forward(world.model, world.data)
        loads[enabled] = (first, _first_load(world, water_part))
    for on, off in zip(loads[True], loads[False]):
        np.testing.assert_allclose(on, off, atol=1e-9)


def test_calm_water_no_drift(added_mass_on):
    # 노션 06 통합 테스트: 파도·추력 0 이면 오래 둬도 수평으로 거의 안 움직여야 함
    world, water_part, _ = _sim_world()
    bid = water_part.body_id
    start = world.data.xipos[bid, :2].copy()
    vel_b = _push(world, (0.0, 0.0, 0.0), seconds=DRIFT_SECONDS)
    assert np.all(np.isfinite(vel_b)), "계산이 폭발함 (NaN)"
    assert np.linalg.norm(world.data.xipos[bid, :2] - start) < DRIFT_MAX


def test_waves_do_not_push_idle_boat_away():
    # 파도 속 추력 0: 위아래로 출렁이기만 하고 한쪽으로 떠내려가지 않아야 함.
    #   heave 저항을 몸체 z 축으로 걸던 때는 기운 배를 옆으로 밀어 파도를 거슬러 0.61 m/s 표류했다
    #   (2026-11-24, 월미도 견인 시간 초과). 월드 위아래로만 걸면 약 0.013 m/s.
    world = build_world(parts=(Water(waves=WaterParams.WAVES_DEFAULT), Robot()))
    bid = world.parts[0].body_id
    start = world.data.xipos[bid, :2].copy()
    seconds = 30.0
    _run(world, seconds)
    drift = np.linalg.norm(world.data.xipos[bid, :2] - start) / seconds
    assert drift < 0.05


# ─────────────────────────────────────────────────────────────
# 8. 큰 각도 복원력: 복셀 부력이 "정답"을 잘 따라가는지 (재발 방지)
# ─────────────────────────────────────────────────────────────
# 왜 필요한가
#   복원력 소실각(넘으면 스스로 못 돌아옴)은 이 복셀 부력으로 잰 복원팔 GZ 에서 나온다 (전복 판정은 2026-11-19 없앰).
#   부력 코드나 VOXEL_RES 가 바뀌어 큰 각도 계산이 틀어지면, 전복 기준각 근거도 조용히 무너진다.
#   → 정답과 비교하는 테스트를 두어, 틀어지면 바로 실패하게 한다.
#
# "정답"은 어떻게 구하나
#   상자였을 때는 기울인 단면(직사각형)을 수면 아래만 잘라 정확히 계산했다 (2026-11-16).
#   A형(2026-11-19)은 길이 방향으로 단면이 달라(홈·뱃머리) 단면 하나로 못 구한다.
#   → 같은 모양을 각 방향 2~4배 촘촘한 칸(REFERENCE_RES)으로 잘라 잰 값을 정답으로 쓴다.
#     칸을 늘리면 값이 정답에 수렴한다는 건 상자 때 확인함 (16×8×8, 32×16×16).
#
# GZ (복원팔) 란
#   배를 기울였을 때 부력 중심이 무게중심에서 옆으로 떨어진 거리 [m].
#   양수 = 다시 일어섬, 음수 = 더 넘어감. GZ 가 0 이 되는 각도 = 복원력 소실각 (넘으면 못 돌아옴).
#   두 방법 모두 "부력 = 배 무게" 가 되는 높이에 띄운 뒤 GZ 를 잰다.
#
# 2026-11-19 측정 (A형, VOXEL_RES 30×8×4 vs 정답 60×32×16)
#   roll : 10~80° 에서 2~5% 작음 (폭 방향 8칸). pitch: 2% 이내. 90° GZ 는 둘 다 +0.023 m (소실각 90° 넘음)
LARGE_ANGLE_GZ_TOL = 0.15        # GZ 허용 오차 (측정 최대 약 5% + 상자 때와 같은 여유)
VANISHING_ANGLE_TOL_DEG = 2.0    # 소실각 허용 오차 [°]
REFERENCE_RES = (60, 32, 16)     # 정답용 촘촘한 칸 (칸 약 1.5만 개)


@pytest.fixture(scope="module")
def tilt_boat():
    """선체 상자 하나짜리 모델 (4번 섹션 _boat). 각도만 바꿔 가며 재사용."""
    return _boat()


def _voxel_gz(tilt_boat, deg, axis, voxels=None):
    """복셀 부력(water.voxel_buoyancy)으로 잰 GZ [m]. voxels 를 안 주면 실제 시뮬레이션 칸(VOXEL_RES)."""
    model, data, bid = tilt_boat
    half = math.radians(deg) / 2
    quat = [math.cos(half), 0.0, 0.0, 0.0]
    quat[1 + axis] = math.sin(half)   # roll = x 축, pitch = y 축 둘레 회전
    weight = model.body_subtreemass[bid] * config.Physics.GRAVITY

    def buoyancy_at(z):
        data.qpos[0:3] = (0.0, 0.0, z)
        data.qpos[3:7] = quat
        mujoco.mj_forward(model, data)
        return water.voxel_buoyancy(data, bid, waves=CALM, voxels=voxels)

    lo, hi = -1.0, 1.0
    for _ in range(60):  # 반씩 줄이며 "부력 = 무게" 인 높이 찾기
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if buoyancy_at(mid)[0][:, 2].sum() > weight else (lo, mid)
    forces, points, _ = buoyancy_at((lo + hi) / 2)
    torque = np.cross(points - data.xipos[bid], forces).sum(axis=0)   # 무게중심 기준 회전력
    return -torque[axis] / weight   # GZ = 회전력 ÷ 무게, 일어서는 쪽을 양수로


@pytest.fixture(scope="module")
def exact_gz(tilt_boat):
    """정답 GZ 함수 (deg, axis) → GZ [m]. 같은 선체 모양을 REFERENCE_RES 칸으로 잘라 잰다."""
    reference = water.make_hull_voxels(res=REFERENCE_RES)
    return lambda deg, axis: _voxel_gz(tilt_boat, deg, axis, voxels=reference)


def _vanishing_angle(gz_of, start=80.0, stop=110.0, step=0.5):
    """GZ 가 양수 → 음수로 바뀌는 각도 [°] (사이는 직선으로 보간)."""
    angles = np.arange(start, stop + step / 2, step)
    values = [gz_of(a) for a in angles]
    for a0, a1, g0, g1 in zip(angles, angles[1:], values, values[1:]):
        if g0 > 0 >= g1:
            return a0 + (a1 - a0) * g0 / (g0 - g1)
    pytest.fail(f"{start}~{stop}° 안에서 GZ 가 0 이 되지 않음")


@pytest.mark.parametrize("axis", [0, 1], ids=["roll", "pitch"])
@pytest.mark.parametrize("deg", [10, 30, 50, 70, 80])
def test_large_angle_gz_matches_exact(tilt_boat, exact_gz, axis, deg):
    # 큰 각도에서도 복셀 GZ 가 정답과 ±15% 안
    assert _voxel_gz(tilt_boat, deg, axis) == pytest.approx(exact_gz(deg, axis), rel=LARGE_ANGLE_GZ_TOL)


@pytest.mark.parametrize("axis", [0, 1], ids=["roll", "pitch"])
def test_vanishing_angle_matches_exact(tilt_boat, exact_gz, axis):
    # 복원력 소실각이 정답과 ±2° 안 (복셀 부력이 큰 각도에서도 맞는지)
    exact = _vanishing_angle(lambda a: exact_gz(a, axis))
    voxel = _vanishing_angle(lambda a: _voxel_gz(tilt_boat, a, axis))
    assert voxel == pytest.approx(exact, abs=VANISHING_ANGLE_TOL_DEG)


# ─────────────────────────────────────────────────────────────
# 고속 가짜 양력 회귀 시험 (2026-11-20, 동경 님 제기: 빨라지면 떠올라 저항이 0 이 됨)
# ─────────────────────────────────────────────────────────────
def test_forward_speed_does_not_lift_pitched_boat():
    # 선수를 5° 든 배가 5 m/s 로 앞으로만 달릴 때, heave 저항이 배를 위로 밀면 안 된다.
    #   예전: 앞 속도 일부가 배 기준 z 속도로 섞여 heave 저항(바닥 넓이 · Cd 1.5)이 위로 수백 N 을 냈다.
    #   지금: heave 저항은 월드 위아래 속도로만 계산 → 위쪽 힘이 없어야 한다 (앞뒤 저항의 기울어진 성분만 아래로).
    world, water_part, robot = _sim_world()
    adr, dof = robot.qpos_adr, world.model.body_dofadr[robot.body_id]
    half = math.radians(-5) / 2                       # y 축(왼쪽) 둘레 음수 회전 = 선수가 들림
    world.data.qpos[adr + 3:adr + 7] = (math.cos(half), 0, math.sin(half), 0)
    world.data.qvel[dof:dof + 6] = 0.0
    world.data.qvel[dof] = 5.0                        # 월드 +x 로 5 m/s
    mujoco.mj_forward(world.model, world.data)
    force_w, _ = water.water_drag(world.model, world.data, robot.body_id, water_part.targets[0]['coeffs'],
                                  heave_world_only=True)   # Water.add_forces 가 배에 쓰는 것과 같게
    assert force_w[0] < 0                             # 앞으로 가면 뒤로 미는 저항은 그대로
    assert force_w[2] <= 1e-9                         # 위로 띄우는 힘은 없음


def test_drag_acts_at_center_of_buoyancy():
    # 저항은 잠긴 부분 가운데(부력 중심)에 걸려야 한다. 무게중심에 걸면 추진기의 선수 들림 돌림힘을 못 막음.
    world, water_part, robot = _sim_world()
    world.acc.reset()
    water_part.add_forces(world.model, world.data, world.acc)
    loads = [load for load in world.acc._loads if load[0] == robot.body_id]
    buoyancy, drag = loads[0], loads[1]
    assert buoyancy[3] is not None
    np.testing.assert_allclose(drag[3], buoyancy[3])


# ─────────────────────────────────────────────────────────────
# 고속 활주 양력 (2026-11-21, 동경 님 요청 1)
# ─────────────────────────────────────────────────────────────
def _pitched_boat_buoyancy(trim_deg):
    """잔잔한 물의 배를 뱃머리 trim_deg 만큼 들고, 그 자세의 칸별 부력을 돌려준다."""
    world, water_part, robot = _sim_world()
    adr = robot.qpos_adr
    half = math.radians(-trim_deg) / 2               # y 축(왼쪽) 둘레 음수 회전 = 뱃머리가 들림
    world.data.qpos[adr + 3:adr + 7] = (math.cos(half), 0, math.sin(half), 0)
    mujoco.mj_forward(world.model, world.data)
    voxels = water_part.targets[0]['voxels']
    forces_w, _, _ = water.voxel_buoyancy(world.data, robot.body_id, waves=CALM, voxels=voxels,
                                          gravity=config.Physics.GRAVITY)
    return world, robot, voxels, forces_w


def _lift(trim_deg, speed, vz=0.0):
    # 세상 기준으로 앞(+x)으로 speed, 위로 vz 움직이는 배. planing_lift 는 몸체 좌표 속도를 받으므로 돌려서 넘김
    from sim import frames
    world, robot, voxels, forces_w = _pitched_boat_buoyancy(trim_deg)
    vel_b = frames.world_to_body(world.data, robot.body_id, np.array([speed, 0.0, vz]))
    return water.planing_lift(world.data, robot.body_id, voxels, forces_w, config.Physics.GRAVITY, vel_b)


@pytest.mark.parametrize("trim_deg, speed", [(3.0, 0.0), (3.0, -2.0), (0.0, 5.0), (-3.0, 5.0)])  # vz = 0
def test_planing_lift_needs_forward_speed_and_bow_up(trim_deg, speed):
    # 멈춰 있거나, 뒤로 가거나, 뱃머리가 들리지 않으면 활주 양력은 없다 → 정지 흘수·평형 테스트에 영향 없음
    force_w, point_w = _lift(trim_deg, speed)
    assert force_w is None and point_w is None


def test_planing_lift_grows_with_speed_squared():
    # 같은 자세에서 속도 2배 → 양력 4배 (L ∝ V²)
    slow, _ = _lift(3.0, 3.0)
    fast, _ = _lift(3.0, 6.0)
    assert slow[2] > 0
    assert fast[2] == pytest.approx(4.0 * slow[2], rel=1e-9)


def test_planing_lift_is_normal_to_bottom_and_gives_induced_drag():
    # 힘은 바닥에 수직 → 뱃머리를 들면 수평 성분이 뒤(−x)를 향한다 = 유도 저항 L · tan τ
    trim = 4.0
    force_w, point_w = _lift(trim, 5.0)
    assert force_w[0] < 0
    assert -force_w[0] == pytest.approx(force_w[2] * math.tan(math.radians(trim)), rel=1e-9)
    # 작용점은 배 바닥 높이 근처 (바닥면에 건다)
    assert point_w is not None and np.isfinite(point_w).all()


def test_planing_lift_can_be_turned_off(monkeypatch):
    monkeypatch.setattr(config.WaterParams, "PLANING_ENABLED", False)
    force_w, point_w = _lift(3.0, 5.0)
    assert force_w is None and point_w is None


def test_planing_lift_measures_trim_and_heave_against_the_wave_surface():
    # 2026-12-04: 파도 비탈을 따라 기울고 수면과 같이 오르내리는 배는 물을 치지 않는다 → 양력 없음.
    #   수평 기준으로 재면 "뱃머리를 들고 활주 중"으로 세어 파도에서 배가 떠올랐다 (최대 명령 5.96 vs 잔잔한 물 4.19 m/s)
    from sim import frames
    wave = ((0.1, 8.0, 0.0, 0.0),)
    speed, t = 4.0, 0.0
    world, robot, voxels, forces_w = _pitched_boat_buoyancy(0.0)
    wet = water.wet_bottom(voxels, forces_w, config.Physics.GRAVITY)
    center = frames.point_body_to_world(world.data, robot.body_id, (wet['x_mid'], wet['y_mid'], wet['z']))
    k, omega = 2 * math.pi / 8.0, math.sqrt(config.Physics.GRAVITY * 2 * math.pi / 8.0)
    t = (k * center[0] + math.pi / 2) / omega                       # 그 자리 수면 기울기가 가장 큰 순간 (뱃머리 쪽이 높음)
    slope = -0.1 * k * math.sin(k * center[0] - omega * t)
    rise = 0.1 * omega * math.sin(k * center[0] - omega * t) + speed * slope
    assert slope > 0.05
    world, robot, voxels, forces_w = _pitched_boat_buoyancy(math.degrees(math.atan(slope)))
    world.data.time = t
    vel_b = frames.world_to_body(world.data, robot.body_id, np.array([speed, 0.0, rise]))
    calm_ref, _ = water.planing_lift(world.data, robot.body_id, voxels, forces_w, config.Physics.GRAVITY,
                                     frames.world_to_body(world.data, robot.body_id, np.array([speed, 0.0, 0.0])))
    riding, _ = water.planing_lift(world.data, robot.body_id, voxels, forces_w, config.Physics.GRAVITY, vel_b, wave)
    assert calm_ref is not None and calm_ref[2] > 0                 # 잔잔한 물이라면 트림만큼 양력
    assert riding is None or riding[2] < 0.05 * calm_ref[2]         # 수면을 따라가면 (거의) 없음


def test_planing_lift_fades_below_savitsky_speed_range():
    # Cv = V / √(g b) < PLANING_CV_FADE[0] 이면 양력 0, 범위 위쪽 끝 이상이면 그대로 (L ∝ V²)
    _, _, voxels, forces_w = _pitched_boat_buoyancy(3.0)
    wet = water.wet_bottom(voxels, forces_w, config.Physics.GRAVITY)
    beam = wet['area'] / wet['length']
    v_of = lambda cv: cv * math.sqrt(config.Physics.GRAVITY * beam)
    lo, hi = WaterParams.PLANING_CV_FADE
    assert _lift(3.0, v_of(0.9 * lo))[0] is None
    middle, _ = _lift(3.0, v_of(0.5 * (lo + hi)))
    full_mid = _lift(3.0, v_of(hi))[0][2] * (0.5 * (lo + hi) / hi) ** 2
    assert 0 < middle[2] < full_mid


# ─────────────────────────────────────────────────────────────
# 젖은 바닥 마찰 (2026-11-21, 동경 님 요청 2: 떠올라도 저항이 사라지지 않게)
# ─────────────────────────────────────────────────────────────
def _friction(lift=0.0, vel_b=(3.0, 0.0, 0.0)):
    world, water_part, robot = _sim_world(lift=lift)
    voxels = water_part.targets[0]['voxels']
    forces_w, _, volume = water.voxel_buoyancy(world.data, robot.body_id, waves=CALM, voxels=voxels,
                                               gravity=config.Physics.GRAVITY)
    force_w, point_w = water.bottom_friction(world.data, robot.body_id, voxels, forces_w,
                                             config.Physics.GRAVITY, np.array(vel_b, dtype=float))
    return force_w, point_w, water.wet_bottom(voxels, forces_w, config.Physics.GRAVITY), volume


def test_friction_coefficient_matches_ittc_line():
    # Re = 1e7 → Cf = 0.075 / (7 − 2)² = 0.003
    length = 1.0
    speed = 1.0e7 * WaterParams.WATER_KINEMATIC_VISCOSITY / length
    assert water.friction_coefficient(speed, length) == pytest.approx(0.003, rel=1e-9)
    # 아주 느려도 식이 터지지 않음 (FRICTION_RE_MIN 으로 계산)
    assert np.isfinite(water.friction_coefficient(1e-6, length))


def test_bottom_friction_opposes_sliding_with_hand_value():
    force_w, point_w, wet, _ = _friction(vel_b=(3.0, 0.0, 0.0))
    cf = water.friction_coefficient(3.0, wet['length'])
    expected = 0.5 * config.Physics.RHO_WATER * 3.0 ** 2 * wet['area'] * cf
    assert force_w[0] == pytest.approx(-expected, rel=1e-9)   # 앞으로 가면 뒤로
    assert abs(force_w[1]) < 1e-9 and abs(force_w[2]) < 1e-9
    assert point_w is not None


def test_bottom_friction_stays_when_boat_lifts():
    # 핵심 회귀 시험: 배를 들어 올려 잠긴 부피가 줄어도, 바닥이 닿아 있는 한 마찰은 그대로.
    #   (DRAG_CD 2차 저항은 잠긴 비율만큼 줄어 떠오르면 0 으로 간다 → 그것만으로는 저항이 사라졌음)
    # 들어 올리는 높이 = 흘수의 60 % (2026-12-07, 미현). 전에는 1.2 cm 고정이라 tube(흘수 1.9 cm)에만 맞았고,
    #   no_tube(흘수 3.1 cm)는 잠긴 부피가 61 % 남아 아래 60 % 조건에 걸렸다. 비율로 들면 배와 상관없이 약 40 % 남는다.
    #   0.6 이면 남는 깊이(tube 0.77 cm, no_tube 1.24 cm)가 젖은 바닥 기준 PLANING_WET_DEPTH(0.5 cm)보다 깊다.
    rest, _, _, vol_rest = _friction()
    lifted, _, _, vol_lifted = _friction(lift=0.6 * config.Expect.DRAFT)
    assert vol_lifted < 0.6 * vol_rest
    assert lifted[0] == pytest.approx(rest[0], rel=1e-9)


def test_bottom_friction_zero_at_rest_or_out_of_water_or_off(monkeypatch):
    assert _friction(vel_b=(0.0, 0.0, 0.0))[0] is None             # 멈춰 있으면 없음
    assert _friction(lift=0.5)[0] is None                            # 물 밖이면 없음
    monkeypatch.setattr(config.WaterParams, "FRICTION_ENABLED", False)
    assert _friction()[0] is None


def test_planing_lift_damps_heave():
    # 300 N 출렁임 보완 (2026-11-21): 받음각 α = τ − atan(vz / V), 0 ~ 2τ 로 제한 (2026-12-04)
    #   내려앉는 중(vz < 0)이면 더 세게, 떠오르는 중(vz > 0)이면 약하게 받친다 → 위아래 움직임을 멈추게 함
    steady, _ = _lift(2.0, 8.0)
    falling, _ = _lift(2.0, 8.0, vz=-0.2)
    rising, _ = _lift(2.0, 8.0, vz=+0.2)
    assert rising[2] < steady[2] < falling[2]
    # 배 앞축을 따라 미끄러지면(받음각 0) 양력 없음
    along_keel, _ = _lift(2.0, 8.0, vz=8.0 * math.tan(math.radians(2.0)))
    assert along_keel is None or np.linalg.norm(along_keel) < 1e-9   # 반올림 오차로 아주 작은 값이 남을 수 있음
    # 받음각은 트림 중심으로 0 ~ 2τ (2026-12-04): 아무리 빨리 내려앉아도 2τ 를 넘지 않는다
    #   → 위로만 쌓이는 힘이 없어 파도에서 배가 떠오르지 않음
    hard, _ = _lift(2.0, 8.0, vz=-2.0)
    harder, _ = _lift(2.0, 8.0, vz=-5.0)
    assert hard[2] > falling[2]
    assert harder[2] == pytest.approx(hard[2], rel=1e-9)
    # 뱃머리가 숙여진 채 내려앉는 충격(슬래밍)은 활주 식의 범위가 아니라 양력 없음 (예전에는 받쳤음)
    assert _lift(-1.0, 8.0, vz=-0.5)[0] is None


# ─────────────────────────────────────────────────────────────
# 파도 수면 표시 (화면 전용 격자 메시 패치)
# ─────────────────────────────────────────────────────────────
WAVES = WaterParams.WAVES_DEFAULT


def test_calm_surface_visual_stays_flat_plane():
    # 파도가 없으면 예전과 같은 평면, 높이맵 없음 → update 는 아무것도 안 함
    world = build_world(parts=(Water(waves=CALM, surface_visual=True), Robot()))
    water_part = world.parts[0]
    model = world.model
    assert model.geom(config.Names.WATER_SURFACE_GEOM).type == mujoco.mjtGeom.mjGEOM_PLANE
    assert model.nhfield == 0
    assert water_part.update_surface_visual(model, world.data) is None


def _surface_mesh_w(model, data, mesh_id):
    """파도 수면 메시의 월드 꼭짓점·법선 (MuJoCo 가 옮기고 돌려 둔 메시 좌표를 geom 자세로 되돌림)."""
    geom = model.geom(config.Names.WAVE_SURFACE_GEOM).id
    rot, pos = data.geom_xmat[geom].reshape(3, 3), data.geom_xpos[geom]
    vert = slice(model.mesh_vertadr[mesh_id], model.mesh_vertadr[mesh_id] + model.mesh_vertnum[mesh_id])
    normal = slice(model.mesh_normaladr[mesh_id], model.mesh_normaladr[mesh_id] + model.mesh_normalnum[mesh_id])
    return model.mesh_vert[vert] @ rot.T + pos, model.mesh_normal[normal] @ rot.T


def test_wave_surface_visual_follows_wave_height():
    # 파도가 있으면 평면 대신 윗면만 있는 격자 메시 (높이맵은 옆면 벽이 반투명 물 너머로 선처럼 보였다).
    # 꼭짓점 높이 = 그 시각의 파도 높이 (가장자리 줄임 포함), 법선 = 그 자리 수면 기울기
    world = build_world(parts=(Water(waves=WAVES, surface_visual=True), Robot()))
    water_part, robot = world.parts
    model, data = world.model, world.data
    assert mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, config.Names.WATER_SURFACE_GEOM) == -1
    assert model.nhfield == 0
    data.time = 3.7
    mesh_id = water_part.update_surface_visual(model, data)
    assert mesh_id == model.mesh(config.Names.WAVE_SURFACE_GEOM).id
    mujoco.mj_forward(model, data)
    verts, normals = _surface_mesh_w(model, data, mesh_id)
    center = verts[:, :2].mean(axis=0)
    heights = water.wave_surface_heights(center, data.time, WAVES).ravel()
    assert np.allclose(verts[:, 2], heights, atol=1e-5)                       # float32 저장 오차 이내
    inner = np.all(np.abs(verts[:, :2] - center) < water.WAVE_SURFACE_HALF - water.WAVE_SURFACE_FADE, axis=1)
    sx, sy = water.wave_slope(verts[inner, 0], verts[inner, 1], data.time, WAVES)
    expected = np.stack([-sx, -sy, np.ones_like(sx)], axis=1)
    expected /= np.linalg.norm(expected, axis=1, keepdims=True)
    assert np.allclose(normals[inner], expected, atol=1e-5)
    assert np.all(normals[:, 2] > 0.9)                                         # 모두 위를 본다


def test_wave_slope_matches_finite_difference(monkeypatch):
    # 법선에 쓰는 기울기 = wave_height 를 수치 미분한 값. 가장자리 줄임 띠의 기울기도 높이와 맞아야 음영이 어긋나지 않음
    x, y, t, e = np.array([1.3, -7.2, 20.0]), np.array([0.4, 3.3, -11.0]), 2.1, 1e-5
    sx, sy = water.wave_slope(x, y, t, WAVES)
    assert np.allclose(sx, (water.wave_height(x + e, y, t, WAVES) - water.wave_height(x - e, y, t, WAVES)) / (2 * e))
    assert np.allclose(sy, (water.wave_height(x, y + e, t, WAVES) - water.wave_height(x, y - e, t, WAVES)) / (2 * e))
    # 메시 법선 전체 (줄임 띠 포함): 격자를 촘촘히 해서 높이 차분과 비교 (0.5 m 격자 차분은 짧은 물결을 못 따라감)
    step = 0.02
    monkeypatch.setattr(water.surface_mesh, "WAVE_SURFACE_STEP", step)   # 2026-12-15 분리: 메시 함수는 이 모듈 값을 읽음
    verts, normals = water.wave_surface_mesh((0.0, 0.0), t, WAVES)
    n = len(water.wave_surface_grid())
    dz_dy, dz_dx = np.gradient(verts[:, 2].reshape(n, n), step)
    nz = normals[:, 2].reshape(n, n)
    slope_x, slope_y = -normals[:, 0].reshape(n, n) / nz, -normals[:, 1].reshape(n, n) / nz
    # 줄임 띠 모서리(기울기가 꺾이는 곳)와 바깥 테두리 한 칸은 차분이 양쪽을 섞으므로 뺀다
    axis = np.abs(water.wave_surface_grid())
    edge = water.WAVE_SURFACE_HALF - np.maximum(axis[None, :], axis[:, None])
    kink = (np.abs(edge - water.WAVE_SURFACE_FADE) < 2 * step) | (edge < 2 * step) | \
           (np.abs(axis[None, :] - axis[:, None]) < 2 * step)
    assert np.allclose(slope_x[~kink], dz_dx[~kink], atol=2e-3)
    assert np.allclose(slope_y[~kink], dz_dy[~kink], atol=2e-3)


def test_wave_surface_visual_follows_boat_on_grid():
    # 패치 가운데는 배 위치를 격자 간격으로 맞춘 곳 (물결이 미끄러져 보이지 않게)
    world = build_world(parts=(Water(waves=WAVES, surface_visual=True), Robot()))
    water_part, robot = world.parts
    world.data.qpos[robot.qpos_adr:robot.qpos_adr + 2] = (12.34, -5.67)
    mujoco.mj_forward(world.model, world.data)
    mesh_id = water_part.update_surface_visual(world.model, world.data)
    verts, _ = _surface_mesh_w(world.model, world.data, mesh_id)
    center = verts[:, :2].mean(axis=0)
    step = water.WAVE_SURFACE_STEP
    assert np.allclose(center / step, np.round(center / step), atol=1e-4)
    assert np.all(np.abs(center - world.data.xpos[robot.body_id][:2]) <= step / 2 + 1e-4)


def test_wave_surface_edge_fades_to_mean_level():
    # 패치 가장자리는 평균 수면 → 바깥 평평한 바다와 이어진다
    heights = water.wave_surface_heights((3.0, -2.0), 1.3, WAVES)
    surface = WaterParams.SURFACE_Z
    for edge in (heights[0], heights[-1], heights[:, 0], heights[:, -1]):
        assert np.allclose(edge, surface)
    assert np.ptp(heights) > 0.05                           # 가운데는 실제로 출렁인다


def test_wave_surface_visual_does_not_change_forces():
    # 화면 전용: 같은 상태에서 물이 배에 주는 힘은 패치를 켜든 끄든 같다
    def forces(visual):
        world = build_world(parts=(Water(waves=WAVES, surface_visual=visual), Robot()))
        water_part = world.parts[0]
        world.data.time = 2.0
        water_part.update_surface_visual(world.model, world.data)
        mujoco.mj_forward(world.model, world.data)
        world.acc.reset()
        water_part.add_forces(world.model, world.data, world.acc)
        world.acc.apply(world.model, world.data)
        return world.data.xfrc_applied.copy()
    assert np.allclose(forces(True), forces(False))


def test_coast_map_draws_one_water_layer():
    # 해안 맵: 잔잔하면 맵의 바다 판 하나. 파도가 있으면 맵 판은 없고 물이 메시 하나(패치 + 둘레 바다)를 그린다
    # (두 겹이면 "물 위에 물"처럼 보였다).
    from sim.world.coast_map import build_hanagae_world
    def water_geoms(model):
        names = (model.geom(i).name for i in range(model.ngeom))
        return [name for name in names if name.startswith(config.Names.WAVE_SURFACE_GEOM)]

    calm, *_ = build_hanagae_world(waves=CALM)
    sea = calm.model.geom('hanagae_water_surface')
    assert sea.pos[2] + sea.size[2] == pytest.approx(WaterParams.SURFACE_Z + .05)
    assert water_geoms(calm.model) == []

    wavy, *_ = build_hanagae_world(waves=WAVES)
    model = wavy.model
    assert mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, 'hanagae_water_surface') == -1
    # 패치와 둘레 바다가 한 메시 → 한 번의 업로드로 함께 바뀐다 (따로면 화면 반영 시점이 어긋나 테두리가 깜빡였다)
    assert water_geoms(model) == [config.Names.WAVE_SURFACE_GEOM]
    assert model.geom('hanagae_beach').id >= 0


def _triangle_areas(verts, faces):
    """위에서 본 삼각형 넓이 (반시계면 +, 뒤집혔으면 −)."""
    p = verts[faces][:, :, :2]
    return 0.5 * np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])


@pytest.mark.parametrize("center", [(-80.0, 0.0), (-20.0, 10.0), (-250.0, -70.0), (500.0, 0.0)])
def test_sea_ring_fills_sea_around_patch_without_overlap(center):
    # 둘레 띠 + 패치 = 바깥 모서리 사각형 전체. 뒤집힌 삼각형 없음 → 겹치는 곳(두 겹으로 진해 보임)도 틈도 없다.
    # 패치가 바다 밖으로 나가면 그쪽 모서리가 패치 테두리까지 넓어져 띠 폭이 0 이 된다
    bounds = (-260.0, 0.0, -80.0, 80.0)
    verts, _ = water.wave_surface_mesh(center, 0.0, (), bounds)
    faces = water.wave_surface_faces(sea_ring=True)
    areas = _triangle_areas(verts, faces)
    assert np.all(areas > -1e-9)
    corners = water.sea_ring_corners(bounds, center)
    outer = (corners[1, 0] - corners[0, 0]) * (corners[2, 1] - corners[1, 1])
    assert areas.sum() == pytest.approx(outer)
    assert corners[0, 0] <= bounds[0] and corners[1, 0] >= bounds[1]           # 바다 범위를 모두 덮는다
    assert corners[0, 1] <= bounds[2] and corners[2, 1] >= bounds[3]


def test_sea_ring_follows_wave_patch():
    # 배가 움직이면 패치와 바깥 모서리 꼭짓점이 같은 메시 안에서 함께 바뀐다
    from sim.world.coast_map import SEA_BOUNDS, build_hanagae_world
    world, robot, water_part, _ = build_hanagae_world(waves=WAVES)
    model, data = world.model, world.data
    n2 = len(water.wave_surface_grid()) ** 2
    for boat_x in (-80.0, -20.0):
        data.qpos[robot.qpos_adr] = boat_x
        mujoco.mj_forward(model, data)
        mesh_id = water_part.update_surface_visual(model, data)
        verts, normals = _surface_mesh_w(model, data, mesh_id)
        assert len(verts) == n2 + water.SEA_RING_CORNERS
        center = verts[:n2, :2].mean(axis=0)
        assert center[0] == pytest.approx(boat_x, abs=water.WAVE_SURFACE_STEP / 2 + 1e-4)
        assert np.allclose(verts[n2:, :2], water.sea_ring_corners(SEA_BOUNDS, np.round(center / water.WAVE_SURFACE_STEP) * water.WAVE_SURFACE_STEP), atol=1e-3)
        assert np.allclose(verts[n2:, 2], WaterParams.SURFACE_Z, atol=1e-5)
        assert np.allclose(normals[n2:], [0.0, 0.0, 1.0], atol=1e-5)

