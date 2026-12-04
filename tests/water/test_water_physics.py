"""MuJoCo에서 부력·저항·흘수·수상 견인을 검증한다."""
import numpy as np
import pytest

mujoco = pytest.importorskip('mujoco')

from sim import config
from sim.frames import body_velocity_w
from sim.world.human import Human
from sim.world.lifebuoy import Lifebuoy
from sim.robot.robot import Robot
from sim.world.view_towing import advance, build_surface_towing_world
from sim.water import water as water_module
from sim.water.water import Water
from sim.world.world import build_world


def boat_at(height, *, gravity=None):
    boat = Robot(position=(0, 0, height))
    water = Water(waves=())
    return build_world(parts=[water, boat], gravity=gravity), water, boat


def applied_loads(world, water):
    mujoco.mj_forward(world.model, world.data)
    world.acc.reset()
    water.add_forces(world.model, world.data, world.acc)
    world.acc.apply(world.model, world.data)
    return world.data.xfrc_applied.copy()


@pytest.mark.parametrize('height,volume', [
    (1., 0.), (-1., config.Hull.WATERPLANE_AREA * config.Hull.HEIGHT),
    (0., config.Hull.WATERPLANE_AREA * config.Hull.HEIGHT / 2),
    (config.Hull.HEIGHT / 2 - config.Expect.DRAFT, config.Hull.MASS / config.Physics.RHO_WATER),
])
def test_archimedes_force_matches_analytic_box(height, volume):
    world, water, boat = boat_at(height)
    loads = applied_loads(world, water)
    np.testing.assert_allclose(loads[boat.body_id, :3],
                               [0, 0, volume * config.Physics.RHO_WATER * config.Physics.GRAVITY], atol=1e-9)
    # 부력 중심(똑바로 뜨면 x = 수면 넓이 중심)과 배 몸체 COM 의 x 간격만큼 pitch 토크가 생긴다.
    # 외력은 배 몸체에 걸리므로 몸체 COM(model.body_ipos, 카메라 팔 무게 제외) 기준 (2026-11-19)
    buoyancy_center = np.array([config.Hull.WATERPLANE_CENTER_X, 0., 0.])
    expected_torque = np.cross(buoyancy_center - world.model.body_ipos[boat.body_id],
                               [0., 0., volume * config.Physics.RHO_WATER * config.Physics.GRAVITY])
    # 뱃머리 비스듬한 면은 복셀 계단 근사라 부력 중심이 1 mm 안쪽으로 어긋날 수 있음 → 그만큼 허용
    lever_tol = 1e-3 * volume * config.Physics.RHO_WATER * config.Physics.GRAVITY
    np.testing.assert_allclose(loads[boat.body_id, 3:], expected_torque, atol=lever_tol + 1e-9)


def test_dry_body_has_no_water_drag_or_torque():
    world, water, _ = boat_at(2.)
    world.data.qvel[:6] = [1, 2, 3, .1, .2, .3]
    np.testing.assert_array_equal(applied_loads(world, water), 0)


def test_gravity_override_does_not_create_spurious_buoyancy():
    world, water, _ = boat_at(-1., gravity=0)
    np.testing.assert_array_equal(applied_loads(world, water), 0)


def test_actual_boat_settles_to_analytic_draft_without_drift():
    world, _, boat = boat_at(.15)
    for _ in range(3000):
        advance(world)
    draft = config.Hull.HEIGHT / 2 - world.data.xpos[boat.body_id, 2]
    assert draft == pytest.approx(config.Expect.DRAFT, abs=2e-4)
    # 비대칭 COM의 pitch 정착 동안 작은 원점 이동은 가능하지만 지속 표류하면 안 된다.
    assert np.linalg.norm(world.data.xpos[boat.body_id, :2]) < .02
    velocity, omega = body_velocity_w(world.model, world.data, boat.body_id)
    assert np.linalg.norm(velocity) < 1e-3 and np.linalg.norm(omega) < 1e-3
    assert not world.data.warning.number.any()


@pytest.mark.parametrize('axis', [0, 1])
@pytest.mark.parametrize('degrees', [-8, 8])
def test_heel_creates_restoring_torque_and_settles(axis, degrees):
    world, water, boat = boat_at(config.Hull.HEIGHT / 2 - config.Expect.DRAFT)
    angle = np.deg2rad(degrees)
    quaternion = np.zeros(4)
    quaternion[0] = np.cos(angle / 2)
    quaternion[1 + axis] = np.sin(angle / 2)
    world.data.qpos[3:7] = quaternion
    torque = applied_loads(world, water)[boat.body_id, 3 + axis]
    assert degrees * torque < 0
    dt = world.model.opt.timestep
    stable_since = None
    for _ in range(round(5 / dt)):
        advance(world)
        mujoco.mj_kinematics(world.model, world.data)
        up_z = world.data.xmat[boat.body_id, 8]
        tilt = np.rad2deg(np.arccos(np.clip(up_z, -1, 1)))
        # 단일 자유 관절의 각속도 크기는 좌표계 회전에 불변이다.
        speed = np.rad2deg(np.linalg.norm(world.data.qvel[3:6]))
        assert np.isfinite([tilt, speed]).all()
        if tilt > .3 or speed > 1:
            stable_since = None
        elif stable_since is None:
            stable_since = world.data.time
    assert stable_since is not None and world.data.time - stable_since >= .5
    axis_name = ('roll', 'pitch')[axis]
    print(f'{axis_name} {degrees:+d} deg: {torque:+.5f} N m, settled {stable_since:.3f} s')
    assert not world.data.warning.number.any()


def test_current_relative_drag_and_yaw_frame(monkeypatch):
    monkeypatch.setattr(config.WaterParams, 'WATER_VELOCITY_W', (0, .5, 0))
    world, water, boat = boat_at(-1.)
    world.data.qpos[3:7] = [2**-.5, 0, 0, 2**-.5]
    loads = applied_loads(world, water)[boat.body_id]
    assert loads[1] > 0
    assert loads[0] == pytest.approx(0, abs=1e-10)
    # 같은 해류 속도로 움직이면 상대 속도와 수평 저항이 0이다.
    world.data.qvel[1] = .5
    np.testing.assert_allclose(applied_loads(world, water)[boat.body_id, :2], 0, atol=1e-10)


def test_drag_removes_energy_for_translation_and_rotation():
    world, water, boat = boat_at(-1.)
    world.data.qvel[:6] = [1, -.3, 0, .2, -.1, .3]
    load = applied_loads(world, water)[boat.body_id]
    velocity, omega = body_velocity_w(world.model, world.data, boat.body_id)
    # 중력·부력과 무관한 수평 이동·회전의 수력 일률.
    assert np.dot(load[:2], velocity[:2]) + np.dot(load[3:], omega) < 0


def test_surface_towing_starts_slack_and_stays_afloat_for_ten_seconds():
    world, boat, human, rope = build_surface_towing_world()
    assert world.model.opt.gravity[2] == -config.Physics.GRAVITY
    assert rope.tension(world.model, world.data) == 0
    start = world.data.xpos[human.body_id].copy()
    maximum_tension = 0
    for i in range(5000):
        advance(world)
        maximum_tension = max(maximum_tension, rope.tension(world.model, world.data))
        for state in (world.data.qpos, world.data.qvel, world.data.qacc):
            assert np.isfinite(state).all()
        if i >= 1000:
            assert -.3 < world.data.xpos[boat.body_id, 2] < .4
            assert -.6 < world.data.xpos[human.body_id, 2] < .4
    assert world.data.time == pytest.approx(10)
    assert world.data.xpos[human.body_id, 0] > start[0] + 1
    assert maximum_tension > 1
    assert not world.data.warning.number.any()


def test_person_and_ring_float_without_thrust_or_rope():
    from sim.world.grasp import HumanGrasp
    human = Human(position=(0, 0, -.03), grip_sites=True)
    boat = Robot(position=(4, 0, .1))
    water = Water(waves=(), floating_bodies=[config.Names.HUMAN_BODY, config.Names.LIFEBUOY_BODY])
    # 구명환은 몸에 끼우지 않고 왼손에 쥔다 (2026-11-19 착용 삭제).
    world = build_world(parts=[water, boat, human, Lifebuoy(held_by=human), HumanGrasp(held=True)])
    for _ in range(5000):
        advance(world)
    assert -.6 < world.data.xpos[human.body_id, 2] < .4
    assert np.linalg.norm(body_velocity_w(world.model, world.data, human.body_id)[0]) < .05
    assert world.model.body_subtreemass[human.body_id] == pytest.approx(70)


def test_overlapping_water_targets_are_rejected():
    water = Water(waves=(), floating_bodies=[config.Names.HUMAN_BODY, config.Names.HUMAN_BODY])
    with pytest.raises(ValueError, match='중복'):
        build_world(parts=[water, Robot(), Human(), Lifebuoy()])


# ── 구명환 전용 저항 계수·사람·구명환 부가질량 (2026-12-04, 미현) ──
class _Push:
    """지정한 몸체에 월드 좌표 힘을 거는 시험용 부품 (on 일 때만)."""
    REQUIRES = {}

    def __init__(self, name, force):
        self.name, self.force, self.on = name, np.asarray(force, dtype=float), False

    def build(self, spec):
        pass

    def bind(self, model):
        self.body_id = model.body(self.name).id

    def add_forces(self, model, data, acc):
        if self.on:
            acc.add(self.body_id, self.force)


def _push_accel(monkeypatch, force, added, axis, name=config.Names.HUMAN_BODY):
    """물에 뜬 몸체를 밀고 0.05~0.07 s 사이 평균 가속도 (부가질량 추정 필터가 자리 잡은 뒤)."""
    monkeypatch.setattr(config.RescueWater, 'ADDED_MASS_ENABLED', added)
    push = _Push(name, force)
    water = Water(waves=(), floating_bodies=[config.Names.HUMAN_BODY, config.Names.LIFEBUOY_BODY])
    world = build_world(parts=[water, Robot(position=(6, 0, .1)), Human(position=(0, 0, -.03)), Lifebuoy(), push])
    for _ in range(2500):
        advance(world)
    push.on = True
    for _ in range(25):
        advance(world)
    before = body_velocity_w(world.model, world.data, push.body_id)[0].copy()
    for _ in range(10):
        advance(world)
    after = body_velocity_w(world.model, world.data, push.body_id)[0]
    assert np.isfinite(world.data.qpos).all()
    return (after - before)[axis] / (10 * world.model.opt.timestep), water, world


def test_person_added_mass_slows_sideways_push_like_theory(monkeypatch):
    # 옆으로 밀면 몸 둘레 물(계수 0.9 × 잠긴 물 약 70 kg)도 같이 밀어야 해서 가속이 m/(m+m_a) 배로 준다
    off, _, _ = _push_accel(monkeypatch, (0, 50, 0), False, 1)
    on, water, world = _push_accel(monkeypatch, (0, 50, 0), True, 1)
    human = world.model.body(config.Names.HUMAN_BODY).id
    target = next(t for t in water.targets if t['body_id'] == human)
    volume = water_module.voxel_buoyancy(world.data, human, waves=(), voxels=target['voxels'])[2]
    mass = world.model.body_subtreemass[human]
    added = config.RescueWater.ADDED_MASS_COEF[1] * volume * config.Physics.RHO_WATER
    assert on / off == pytest.approx(mass / (mass + added), rel=0.05)
    # 머리 방향(계수 0.05)은 거의 그대로
    off_x, _, _ = _push_accel(monkeypatch, (50, 0, 0), False, 0)
    on_x, _, _ = _push_accel(monkeypatch, (50, 0, 0), True, 0)
    assert on_x / off_x > 0.9


def test_added_mass_is_zero_out_of_water():
    # 공중(발사 중)의 환에는 부가질량이 없다: 잠긴 부피 0 이면 힘을 걸지 않고 기록만 이어 간다
    water = Water(waves=(), floating_bodies=[config.Names.HUMAN_BODY, config.Names.LIFEBUOY_BODY])
    world = build_world(parts=[water, Robot(position=(6, 0, .1)), Human(position=(0, 0, -.03)), Lifebuoy()])
    ring = world.model.body(config.Names.LIFEBUOY_BODY).id
    target = next(t for t in water.targets if t['body_id'] == ring)
    for _ in range(5):
        advance(world)                       # 환은 1 m 위에서 떨어지는 중
        assert water._rescue_added_mass_w(world.model, world.data, target, 0.0) is None
    assert target['added_state'] is not None


def test_lifebuoy_uses_its_own_drag_coefficients():
    water = Water(waves=(), floating_bodies=[config.Names.HUMAN_BODY, config.Names.LIFEBUOY_BODY])
    world = build_world(parts=[water, Robot(position=(6, 0, .1)), Human(position=(0, 0, -.03)), Lifebuoy()])
    by_name = {world.model.body(t['body_id']).name: t for t in water.targets}
    ring, person = by_name[config.Names.LIFEBUOY_BODY], by_name[config.Names.HUMAN_BODY]
    np.testing.assert_allclose(ring['coeffs']['lin'], config.LifebuoyWater.DRAG_LINEAR)
    np.testing.assert_allclose(ring['coeffs']['rot_quad'], config.LifebuoyWater.ROT_DRAG_QUAD)
    np.testing.assert_allclose(person['coeffs']['lin'], config.RescueWater.DRAG_LINEAR)
    assert ring['flat_axis'] == 0 and person['flat_axis'] == 2
    # 2차 계수 = ½ρ · Cd · 그림자 넓이 (상자 넓이 아님)
    for target, params in ((ring, config.LifebuoyWater), (person, config.RescueWater)):
        np.testing.assert_allclose(target['coeffs']['quad'],
                                   0.5 * config.Physics.RHO_WATER * np.asarray(params.DRAG_CD) * target['area'])


def _box_areas(dimensions):
    L, B, H = dimensions
    return np.array([B * H, L * H, L * B])


def test_projected_area_of_box_equals_box_faces():
    from sim.water.buoyancy import body_voxels, projected_areas
    world = build_world(parts=[Water(waves=(), include_boat=False, floating_bodies=[config.Names.HUMAN_BODY]),
                               Human(shape='box')])
    points, half, dims = body_voxels(world.model, world.model.body(config.Names.HUMAN_BODY).id, 0.04)
    np.testing.assert_allclose(projected_areas(points, half), _box_areas(dims), rtol=1e-9)


def test_projected_area_skips_gaps_between_arms_and_ring_hole():
    water = Water(waves=(), floating_bodies=[config.Names.HUMAN_BODY, config.Names.LIFEBUOY_BODY])
    world = build_world(parts=[water, Robot(position=(6, 0, .1)), Human(position=(0, 0, -.03)), Lifebuoy()])
    by_name = {world.model.body(t['body_id']).name: t for t in water.targets}
    person, ring = by_name[config.Names.HUMAN_BODY], by_name[config.Names.LIFEBUOY_BODY]
    # 팔 벌린 사람의 머리 방향: 어깨·팔 단면만 (상자의 약 40 %). 위아래(z)는 몸 윤곽만 (약 20 %)
    ratio = person['area'] / _box_areas(person['dimensions'])
    assert 0.3 < ratio[0] < 0.5 and 0.15 < ratio[2] < 0.3
    # 고리 면 수직: 고리 띠 넓이 4π·R·r ≈ 0.31 m² (가운데 구멍 제외). 12각 고리·칸 크기만큼 오차 허용
    annulus = 4 * np.pi * config.Lifebuoy.CENTERLINE_RADIUS * config.Lifebuoy.TUBE_RADIUS
    assert ring['area'][0] == pytest.approx(annulus, rel=0.1)


def test_drag_coefficients_area_overrides_box():
    coeffs = water_module.drag_coefficients((0, 0, 0), (0, 0, 0), (1, 1, 1), (0, 0, 0), (2, 1, 1),
                                            area=(0.1, 0.2, 0.3))
    np.testing.assert_allclose(coeffs['quad'], 0.5 * config.Physics.RHO_WATER * np.array([0.1, 0.2, 0.3]))
    with pytest.raises(ValueError):
        water_module.drag_coefficients((0, 0, 0), (0, 0, 0), (1, 1, 1), (0, 0, 0), (2, 1, 1), area=(0.1, -1, 0))


def test_wetted_drag_keeps_full_area_on_flat_axis():
    coeffs = {"lin": np.ones(3), "quad": np.full(3, 10.0), "rot_lin": np.ones(3), "rot_quad": np.ones(3)}
    boat = water_module.wetted_drag(coeffs, 0.1, 1.0)
    ring = water_module.wetted_drag(coeffs, 0.1, 1.0, flat_axis=0)
    np.testing.assert_allclose(boat["quad"], [1.0, 1.0, 10.0])
    np.testing.assert_allclose(ring["quad"], [10.0, 1.0, 1.0])


def test_rescue_added_mass_coef_accepts_large_and_rejects_bad_values():
    np.testing.assert_allclose(water_module.rescue_added_mass_coef((1.0, 2.0, 0.0)), [1.0, 2.0, 0.0])
    for bad in ((1.0, 2.0), (-0.1, 0, 0), (np.nan, 0, 0)):
        with pytest.raises(ValueError):
            water_module.rescue_added_mass_coef(bad)
