"""바람 (sim.water.wind): 힘 크기, 떠 있는 배가 바람 쪽으로 밀림, 풍랑 파고, 화면 그리기."""
import math

import numpy as np
import pytest

mujoco = pytest.importorskip('mujoco')

from sim import config
from sim.forces import ForceAccumulator
from sim.water.wind import RHO_AIR, STREAK_MAX, WAVE_GROW_SECONDS, WAVE_STEP, WINDAGE, Wind, sea_hs
from sim.world.world import advance_world, build_world


def _world():
    """물과 배만 (기본 세계는 사람이 배와 겹쳐 시작해 배를 밀어낸다)."""
    from sim.robot.robot import Robot
    from sim.water.water import Water

    return build_world(parts=(Water(), Robot()))


def _boat(world):
    return world.model.body(config.Names.BOAT_BODY).id


def test_still_body_feels_half_rho_cd_a_u_squared():
    world = _world()
    wind = Wind(10., 0., gust=False).attach(world)
    boat = _boat(world)
    world.data.qvel[:] = 0
    mujoco.mj_forward(world.model, world.data)
    force = wind.force_w(world.model, world.data, boat, WINDAGE[config.Names.BOAT_BODY], wind.velocity_w(0.))
    # 배 앞(x)이 바람(x)과 나란하면 앞면 넓이
    forward = world.data.xmat[boat].reshape(3, 3)[:2, 0]
    assert abs(forward[0]) > .99
    expected = .5 * RHO_AIR * 1.0 * WINDAGE[config.Names.BOAT_BODY]['front'] * 100.
    assert force == pytest.approx([expected, 0., 0.], rel=1e-6)


def test_no_wind_adds_no_force_and_attach_is_once():
    world = _world()
    wind = Wind(0.).attach(world)
    wind.attach(world)
    assert sum(part is wind for part in world.parts) == 1
    acc = ForceAccumulator()
    acc.reset()
    wind.add_forces(world.model, world.data, acc)
    acc.apply(world.model, world.data)
    assert not np.any(world.data.xfrc_applied)


def _drift(speed, direction, seconds=4.):
    world = _world()
    Wind(speed, direction, gust=False).attach(world)
    boat = _boat(world)
    start = world.data.xpos[boat, :2].copy()
    while world.data.time < seconds:
        advance_world(world)
    return world.data.xpos[boat, :2] - start


def test_floating_boat_is_pushed_downwind():
    calm = _drift(0., 0.)
    windy = _drift(12., math.pi / 2)     # +y 쪽으로
    push = windy - calm
    assert push[1] > .3                   # 4초에 30 cm 넘게 밀린다
    assert abs(push[0]) < .5 * push[1]


def test_boat_windage_center_is_above_design_waterline_at_hull_middle():
    from sim.water.wind import boat_windage_center_b

    center = boat_windage_center_b()
    half = config.Hull.HEIGHT / 2
    assert center[:2] == pytest.approx([0., 0.])
    assert -half + config.Expect.DRAFT < center[2] < half          # 물 위로 나온 부분 안
    assert center[2] > config.Hull.COM[2]                          # 무게중심보다 높다 → 옆바람에 기운다


def test_side_wind_on_boat_acts_at_windage_center_and_turns_it():
    world = _world()
    wind = Wind(10., math.pi / 2, gust=False).attach(world)       # 배 옆(+y)으로 부는 바람
    boat = _boat(world)
    world.data.qvel[:] = 0
    mujoco.mj_forward(world.model, world.data)
    acc = ForceAccumulator()
    acc.reset()
    wind.add_forces(world.model, world.data, acc)
    acc.apply(world.model, world.data)
    force = world.data.xfrc_applied[boat, :3]
    torque = world.data.xfrc_applied[boat, 3:]
    center_w = world.data.xpos[boat] + world.data.xmat[boat].reshape(3, 3) @ WINDAGE[config.Names.BOAT_BODY]['center_b']
    assert force[1] > 0
    np.testing.assert_allclose(torque, np.cross(center_w - world.data.xipos[boat], force), atol=1e-9)
    # 무게중심(원점 앞)보다 뒤를 +y 로 민다 → 시계 방향(−z) 돌림힘.
    # 무게중심보다 높은 곳을 +y 로 민다 → −x 축 둘레로 돌아 윗부분이 바람 불어 가는 쪽(+y)으로 기운다
    assert torque[2] < 0 and torque[0] < 0


def test_gust_stays_near_the_mean():
    wind = Wind(10., 0.)
    speeds = [wind.now(t)[0] for t in np.linspace(0, 60, 400)]
    assert 8. < min(speeds) and max(speeds) < 12.
    assert max(speeds) - min(speeds) > 1.


def test_streaks_grow_with_speed_and_respect_scene_size():
    wind = Wind()
    assert wind.streak_segments(np.zeros(3), 0., 0., 0.) == []
    few = wind.streak_segments(np.zeros(3), 1., 2., 0.)
    many = wind.streak_segments(np.zeros(3), 1., 15., 0.)
    assert 0 < len(few) < len(many) <= STREAK_MAX
    start, end = many[0]
    assert (end - start)[0] > 0 and abs((end - start)[1]) < 1e-9   # 불어 가는 쪽(+x)으로 놓인 줄

    world = _world()
    wind = Wind(15., 1.).attach(world)
    scene = mujoco.MjvScene(world.model, 50)
    wind.draw(scene, world.model, world.data, np.zeros(3))
    assert scene.ngeom == 50


def test_streaks_cover_the_view_and_stay_put_when_the_camera_moves():
    """2026-12-08: 바람 줄은 맵 전체 무늬 — 멀리서 보면 칸이 커지고, 카메라를 옮겨도 같은 줄은 제자리."""
    assert Wind.streak_box(0.) == 64. and Wind.streak_box(150.) >= 2.5 * 150.
    wind = Wind()
    here = {tuple(np.round(end, 6)) for _, end in wind.streak_segments(np.zeros(3), 3., 10., .4)}
    moved = {tuple(np.round(end, 6)) for _, end in wind.streak_segments(np.array([10., 5., 0.]), 3., 10., .4)}
    assert len(here & moved) > .5 * len(here)


def test_wind_sea_grows_with_speed_and_only_from_the_sea():
    # 바다 → 육지 (0°): 셀수록 크고, 20 m/s 에서 슬라이더 최대(1.5 m) 안쪽
    heights = [sea_hs(u, 0.) for u in (0., 5., 10., 20.)]
    assert heights[0] == 0. and heights == sorted(heights)
    assert heights[1] == pytest.approx(.36, abs=.01) and heights[3] == pytest.approx(1.44, abs=.01)
    # 약한 바람은 다 자란 바다(Pierson–Moskowitz) 를 넘지 않는다
    assert sea_hs(2., 0.) <= .24 * 4 / config.Physics.GRAVITY + 1e-12
    # 해안을 따라 불면 절반, 육지 → 바다면 0
    assert sea_hs(20., math.pi / 2) == pytest.approx(heights[3] / 2)
    assert sea_hs(20., math.pi) == pytest.approx(0., abs=1e-12)


def test_wind_sea_takes_time_to_grow_and_calm_down():
    wind = Wind(20., 0.)
    target = sea_hs(20., 0.)
    assert wind.wave_hs(0.) == 0.
    one = wind.wave_hs(WAVE_GROW_SECONDS)
    assert one == pytest.approx(target * (1 - math.exp(-1)), abs=WAVE_STEP)
    assert wind.wave_hs(10 * WAVE_GROW_SECONDS) == pytest.approx(target, abs=WAVE_STEP / 2)
    wind.speed = 0.
    assert 0 < wind.wave_hs(10.5 * WAVE_GROW_SECONDS) < target
    assert wind.wave_hs(20 * WAVE_GROW_SECONDS) == 0.
    # 다시 시작 (시각이 뒤로) 하면 잔잔한 바다부터
    wind.speed = 20.
    assert wind.wave_hs(0.) == 0.
