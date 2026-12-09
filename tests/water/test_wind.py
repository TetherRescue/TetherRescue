"""바람 (sim.water.wind): 힘 크기, 떠 있는 배가 바람 쪽으로 밀림, 화면 그리기."""
import math

import numpy as np
import pytest

mujoco = pytest.importorskip('mujoco')

from sim import config
from sim.forces import ForceAccumulator
from sim.water.wind import RHO_AIR, STREAK_MAX, WINDAGE, Wind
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
