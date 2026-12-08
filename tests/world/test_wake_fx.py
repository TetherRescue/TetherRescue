"""배 항적 (화면 전용) 시험: 물 위에서만 남고, V자로 벌어지고, 후진해도 지나간 쪽에 남는다."""

import math
from types import SimpleNamespace

import mujoco
import numpy as np

from sim import config
from sim.world.wake_fx import EMIT_DIST, KELVIN, MAX_CRUMBS, WakeFX


class _Water:
    def __init__(self, submerged=0.01):
        self.submerged_volume = submerged

    @staticmethod
    def wave_height(x, y, t):
        return np.full(np.broadcast(np.asarray(x), np.asarray(y)).shape, config.WaterParams.SURFACE_Z)


def _data(x, y, t):
    return SimpleNamespace(xpos=np.array([[0.0, 0.0, 0.0], [x, y, 0.0]]), time=t)


def _sail(wake, speed, seconds, direction=1.0, fps=60):
    for k in range(int(seconds * fps) + 1):
        t = k / fps
        wake.update(_data(direction * speed * t, 0.0, t))
    return t


def _scene(maxgeom=5000):
    model = mujoco.MjModel.from_xml_string('<mujoco><worldbody/></mujoco>')
    return mujoco.MjvScene(model, maxgeom)


def test_trail_is_left_only_when_the_boat_moves_in_water():
    robot = SimpleNamespace(body_id=1)
    moving = WakeFX(_Water(), robot)
    _sail(moving, 2.0, 5.0)
    expected = 2.0 * 5.0 / EMIT_DIST
    assert abs(len(moving.crumbs) - expected) < 0.15 * expected

    on_sand = WakeFX(_Water(submerged=0.0), robot)
    _sail(on_sand, 2.0, 5.0)
    assert len(on_sand.crumbs) == 0

    drifting = WakeFX(_Water(), robot)
    _sail(drifting, 0.1, 5.0)
    assert len(drifting.crumbs) == 0


def test_arms_spread_at_the_kelvin_angle_and_draw_on_the_scene():
    wake = WakeFX(_Water(), SimpleNamespace(body_id=1))
    t = _sail(wake, 2.0, 6.0)
    scene = _scene()
    wake.draw(scene, _data(12.0, 0.0, t))
    assert scene.ngeom > 50
    ys = np.array([abs(scene.geoms[i].pos[1]) for i in range(scene.ngeom)])
    xs = np.array([scene.geoms[i].pos[0] for i in range(scene.ngeom)])
    # 가장 멀리 벌어진 팔: 배 뒤 거리 × tan(19.47°) + 반폭 근처
    far = np.argmax(ys)
    behind = 12.0 - xs[far]
    assert abs(ys[far] - (config.Hull.BEAM / 2 + behind * math.tan(KELVIN))) < 0.5
    z = np.array([scene.geoms[i].pos[2] for i in range(scene.ngeom)])
    assert np.all(z > config.WaterParams.SURFACE_Z)


def test_reversing_leaves_the_trail_on_the_side_it_came_from():
    wake = WakeFX(_Water(), SimpleNamespace(body_id=1))
    _sail(wake, 1.0, 4.0, direction=-1.0)        # −x 로 후진
    assert len(wake.crumbs)
    assert np.all(wake.crumbs[:, 0] > -4.0 + config.Hull.LENGTH / 2 - 1e-6)
    assert wake.heading[0] < -0.99


def test_scene_never_overflows_and_restart_clears_the_trail():
    wake = WakeFX(_Water(), SimpleNamespace(body_id=1))
    t = _sail(wake, 8.0, 30.0, fps=30)
    assert len(wake.crumbs) <= MAX_CRUMBS
    scene = _scene(maxgeom=40)
    wake.draw(scene, _data(8.0 * t, 0.0, t))
    assert scene.ngeom == 40
    wake.update(_data(0.0, 0.0, 0.0))            # 시뮬을 처음부터 다시
    assert len(wake.crumbs) == 0
