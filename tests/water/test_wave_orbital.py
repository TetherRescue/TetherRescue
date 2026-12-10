"""파도 물 입자 속도 (water.wave_orbital_velocity) 와 그것을 물 속도로 쓰는 저항 (2026-12-10, 미현)."""
import math

import mujoco
import numpy as np
import pytest

from sim import config
from sim.robot.robot import Robot
from sim.water import water as water_module
from sim.water.sea import Sea
from sim.water.water import Water, wave_height, wave_orbital_velocity
from sim.world.world import build_world

ONE = ((0.1, 8.0, math.radians(30), 0.4),)          # 성분 하나: 진폭 0.1 m, 파장 8 m, 30° 방향


def test_calm_water_does_not_move():
    np.testing.assert_array_equal(wave_orbital_velocity(1.0, 2.0, -0.5, 3.0, ()), np.zeros(3))


def test_surface_vertical_speed_equals_surface_rise_speed():
    # 수면에 있는 물은 수면과 같이 오르내린다
    x, y, t, dt = np.array([0.0, 1.3, -2.0]), np.array([0.0, 0.7, 4.0]), 2.3, 1e-6
    for waves in (ONE, config.WaterParams.WAVES_DEFAULT):
        z = wave_height(x, y, t, waves)
        rise = (wave_height(x, y, t + dt, waves) - wave_height(x, y, t - dt, waves)) / (2 * dt)
        np.testing.assert_allclose(wave_orbital_velocity(x, y, z, t, waves)[2], rise, atol=1e-6)


def test_crest_pushes_along_wave_and_decays_with_depth():
    amp, length, direction, phase = ONE[0]
    k = 2 * math.pi / length
    omega = math.sqrt(config.Physics.GRAVITY * k)
    # t = 0 에서 마루 (cos = 1) 인 점: 진행 방향 거리 = −위상 / k
    x, y = -phase / k * math.cos(direction), -phase / k * math.sin(direction)
    crest = config.WaterParams.SURFACE_Z + amp
    top = wave_orbital_velocity(x, y, crest, 0.0, ONE)
    np.testing.assert_allclose(top, [amp * omega * math.cos(direction), amp * omega * math.sin(direction), 0],
                               atol=1e-12)
    deep = wave_orbital_velocity(x, y, crest - 1.0, 0.0, ONE)      # 수면에서 1 m 아래
    np.testing.assert_allclose(deep, top * math.exp(-k * 1.0), atol=1e-12)
    # 수면 위 점은 수면 값 그대로 (e^(k·z) 로 커지지 않음)
    np.testing.assert_allclose(wave_orbital_velocity(x, y, crest + 0.5, 0.0, ONE), top, atol=1e-12)


def test_sea_object_uses_same_surface_rule():
    sea = Sea('three')
    x, y, t = np.array([0.0, 3.0]), np.array([1.0, -2.0]), 1.7
    z = wave_height(x, y, t, sea)
    np.testing.assert_allclose(wave_orbital_velocity(x, y, z, t, sea)[2], sea.rise(x, y, t), atol=1e-9)


def _submerged_boat_loads(monkeypatch, flow, boat_vx, enabled=True):
    """완전히 잠긴 배 (물 입자 속도를 flow 로 고정). 수평 저항 (x, y) 을 돌려준다."""
    monkeypatch.setattr(config.WaterParams, 'WAVE_ORBITAL_FLOW', enabled)
    monkeypatch.setattr(water_module, 'wave_orbital_velocity', lambda *args: np.asarray(flow, float))
    boat = Robot(position=(0, 0, -1.0))
    water = Water(waves=ONE)
    world = build_world(parts=[water, boat])
    world.data.qvel[0] = boat_vx
    mujoco.mj_forward(world.model, world.data)
    world.acc.reset()
    water.add_forces(world.model, world.data, world.acc)
    world.acc.apply(world.model, world.data)
    return world.data.xfrc_applied[boat.body_id, :2].copy()


def test_moving_with_wave_water_has_no_horizontal_drag(monkeypatch):
    np.testing.assert_allclose(_submerged_boat_loads(monkeypatch, (0.3, 0, 0), 0.3), 0, atol=1e-9)


def test_wave_water_pushes_still_boat(monkeypatch):
    assert _submerged_boat_loads(monkeypatch, (0.3, 0, 0), 0.0)[0] > 0       # 물이 +x 로 밀면 배도 +x 로 밀림


def test_switch_off_keeps_old_still_water_drag(monkeypatch):
    on_off = _submerged_boat_loads(monkeypatch, (0.3, 0, 0), 0.3, enabled=False)
    assert on_off[0] < 0                                                    # 예전처럼 가만한 물에 대한 저항
    calm = _submerged_boat_loads(monkeypatch, (0.0, 0, 0), 0.3, enabled=True)
    np.testing.assert_allclose(on_off, calm, atol=1e-9)
