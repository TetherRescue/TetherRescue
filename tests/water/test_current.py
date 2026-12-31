"""해류 (sim.water.current): 꺼지면 예전 그대로, 조난자·추진 없는 배가 해류에 떠밀림, 바람이 만든 흐름."""
import math

import numpy as np
import pytest

mujoco = pytest.importorskip('mujoco')

from sim import config
from sim.water.current import Current, base_vector, wind_current_target
from sim.water.water import Water
from sim.water.wind import Wind
from sim.world.human import Human
from sim.world.victim import make_victim
from sim.world.world import advance_world, build_world

HUMAN = config.Names.HUMAN_BODY


def _velocity(world, body):
    out = np.zeros(6)
    mujoco.mj_objectVelocity(world.model, world.data, mujoco.mjtObj.mjOBJ_BODY, body, out, 0)
    return out[3:]


def _run(world, seconds):
    while world.data.time < seconds - 1e-9:
        advance_world(world)


def _rescue_world(waves=config.WaterParams.WAVES_DEFAULT):
    """물·배·발버둥 치는 사람 (기본 파도) — 해류가 닿는 곳(물 저항·바람·제자리 유지)을 모두 지난다."""
    from sim.robot.robot import Robot

    human, struggle = make_victim((3., 1.), math.pi)
    return build_world(parts=(Water(waves=waves, floating_bodies=[HUMAN]), Robot(), human, struggle))


# ── 1. 해류 off: 기존 결과와 같다 ─────────────────────────────
def test_disabled_current_keeps_old_results_bit_for_bit():
    def states(current):
        world = _rescue_world()
        Wind(10., 1., gust=True).attach(world)
        if current is not None:
            current.attach(world)
        _run(world, 2.)
        return world.data.qpos.copy(), world.data.qvel.copy()

    before = states(None)
    after = states(Current((.5, 0.), enabled=False))
    assert np.array_equal(before[0], after[0]) and np.array_equal(before[1], after[1])


def test_zero_current_without_wind_keeps_old_results_bit_for_bit():
    """해류는 기본으로 붙지만 기본 해류 0·바람 0 이면 해류도 0 → 예전 결과와 같다 (잔잔한 물: 파도 표류도 0)."""
    def states(current):
        world = _rescue_world(waves=())
        Wind(0.).attach(world)
        if current is not None:
            current.attach(world)
        _run(world, 2.)
        return world.data.qpos.copy(), world.data.qvel.copy()

    before = states(None)
    after = states(Current((0., 0.), enabled=True))
    assert np.array_equal(before[0], after[0]) and np.array_equal(before[1], after[1])


def test_disabled_current_attaches_nothing():
    world = _rescue_world()
    Current((.5, 0.), enabled=False).attach(world)
    assert not any(isinstance(part, Current) for part in world.parts)
    assert next(part for part in world.parts if isinstance(part, Water)).current is None


# ── 2. 바람 0, 기본 해류 (0.5, 0): 조난자가 100 초에 동쪽으로 50 m ─────
def test_victim_drifts_50_m_east_in_100_s():
    human, struggle = make_victim((0., 0.), 0.)
    world = build_world(parts=(Water(waves=(), include_boat=False, floating_bodies=[HUMAN]), human, struggle))
    Current((.5, 0.), enabled=True).attach(world)
    body = world.model.body(HUMAN).id
    start = world.data.xpos[body].copy()
    _run(world, 100.)
    moved = world.data.xpos[body] - start
    # 정지에서 출발해 해류 속도까지 붙는 동안(수 초) 조금 뒤처지고, 발버둥으로 출렁인다
    assert moved[0] == pytest.approx(50., abs=1.)
    assert abs(moved[1]) < .5


def test_floating_person_reaches_current_plus_leeway():
    """떠 있는 사람 (발버둥 없음): 북쪽으로 부는 10 m/s 바람이면 해류 + 바람 × 0.02 로 흘러간다."""
    world = build_world(parts=(Water(waves=(), include_boat=False, floating_bodies=[HUMAN]),
                               Human(position=(0., 0., -.03))))
    wind = Wind(10., math.pi / 2, gust=False).attach(world)
    current = Current((.5, 0.), enabled=True).attach(world)
    assert wind.leeway_bodies == {world.model.body(HUMAN).id}   # 사람 몸 바람 힘은 꺼진다 (두 번 밀지 않게)
    _run(world, 30.)
    expected = current.victim_drift_w(None, world.data.time)
    assert expected[:2] == pytest.approx([.5 + .0684, .188 + .2], abs=1e-3)
    assert _velocity(world, world.model.body(HUMAN).id)[:2] == pytest.approx(expected[:2], abs=2e-3)


# ── 3. 같은 조건에서 추진 없는 로봇은 해류 속도 (0.5, 0)에 수렴 ─────────
def test_unpowered_robot_converges_to_current():
    from sim.robot.robot import Robot

    world = build_world(parts=(Water(waves=()), Robot()))
    Current((.5, 0.), enabled=True).attach(world)
    _run(world, 40.)
    assert _velocity(world, world.model.body(config.Names.BOAT_BODY).id)[:2] == pytest.approx([.5, 0.], abs=1e-3)


# ── 4. 기본 해류 0, 북쪽으로 부는 10 m/s 바람: 바람이 만든 흐름 ≈ (0.068, 0.188) ─
def test_north_wind_makes_current_turned_20_deg_right():
    assert wind_current_target((0., 10.)) == pytest.approx([.0684, .1879], abs=1e-4)
    current = Current((0., 0.), wind=Wind(10., math.pi / 2, gust=False), enabled=True)
    for t in (0., 10., 3600.):
        assert current.get_current((123., -45.), t)[:2] == pytest.approx([.0684, .1879], abs=1e-4)


def test_wind_current_follows_new_wind_with_tau():
    """바람이 바뀌면 w += (목표 − w)·dt/τ 로 따라간다: τ 뒤 약 63 %."""
    wind = Wind(10., math.pi / 2, gust=False)
    current = Current((0., 0.), wind=wind, enabled=True, tau=3600.)
    current.get_current(None, 0.)
    wind.direction = 0.                      # 동쪽으로 부는 바람으로 바뀜
    dt = 1.
    for step in range(1, 3601):
        current.get_current(None, step * dt)
    old, new = wind_current_target((0., 10.)), wind_current_target((10., 0.))
    share = (current.wind_current - old) @ (new - old) / ((new - old) @ (new - old))
    assert share == pytest.approx(1 - math.exp(-1), abs=1e-3)


def test_base_vector_and_limits():
    assert base_vector(.5, math.pi / 2) == pytest.approx([0., .5], abs=1e-12)
    with pytest.raises(ValueError):
        Current((1.5, 0.))
    world = build_world(parts=(Water(waves=(), include_boat=False),))
    with pytest.raises(ValueError):
        Current(enabled=True, tau=.01).attach(world)


# ── 파도에 밀려감 (스토크스 표류) ───────────────────────────────
def test_stokes_drift_matches_deep_water_formula():
    from sim.water.water import stokes_drift

    amp, length = .5, 40.
    k = 2 * math.pi / length
    omega = math.sqrt(config.Physics.GRAVITY * k)
    waves = ((amp, length, math.pi / 2, 0.),)          # 북쪽으로 가는 파도
    # 마루·골에 상관없이 수면에서 잰 깊이로 계산 → 수면 위 점은 수면 값 ω·k·a²
    assert stokes_drift(0., 0., 5., 0., waves) == pytest.approx([0., omega * k * amp * amp], abs=1e-12)
    surface = float(__import__('sim.water.water', fromlist=['wave_height']).wave_height(0., 0., 0., waves))
    deep = stokes_drift(0., 0., surface - 2., 0., waves)
    assert deep[1] == pytest.approx(omega * k * amp * amp * math.exp(-2 * k * 2.), rel=1e-9)
    assert stokes_drift(0., 0., 0., 0., ()) == pytest.approx([0., 0.])


def test_struggling_victim_is_pushed_by_waves():
    """해류 0·바람 0 이어도 발버둥 치는 익수자가 파도 진행 방향으로 스토크스 표류만큼 밀려간다.
    제자리 기준점이 파도 표류로 흘러가지 않으면(wave_drift=False) 제자리 유지 힘이 붙잡아 거의 안 움직인다."""
    from sim.water.water import stokes_drift

    waves = ((.5, 40., 0., 0.),)                       # 동쪽으로 가는 파도, 주기 약 5 s

    def speed(wave_drift):
        human, struggle = make_victim((0., 0.), 0.)
        world = build_world(parts=(Water(waves=waves, include_boat=False, floating_bodies=[HUMAN]), human, struggle))
        Current((0., 0.), enabled=True, wave_drift=wave_drift).attach(world)
        body = world.model.body(HUMAN).id
        _run(world, 20.)
        start, t0 = world.data.xpos[body].copy(), world.data.time
        _run(world, 80.)
        return (world.data.xpos[body] - start) / (world.data.time - t0), world.data.xpos[body]

    held, _ = speed(False)
    pushed, where = speed(True)
    assert abs(held[0]) < .005
    expected = float(stokes_drift(*where, 80., waves)[0])
    assert expected > .02
    assert pushed[0] == pytest.approx(expected, rel=.3)


def test_changing_wind_restarts_wind_current():
    """맵 설정 창에서 바람을 바꾸면 (restart_wind) 바람이 만든 흐름이 바로 새 목표값이 된다."""
    wind = Wind(0., 0., gust=False)
    current = Current((0., 0.), wind=wind, enabled=True)
    assert current.get_current(None, 0.)[:2] == pytest.approx([0., 0.])
    wind.speed, wind.direction = 10., math.pi / 2
    assert current.get_current(None, 1.)[0] < 1e-3          # τ 로 따라가면 거의 그대로
    current.restart_wind()
    assert current.get_current(None, 2.)[:2] == pytest.approx([.0684, .1879], abs=1e-4)


def test_flow_arrows_point_and_move_with_the_current():
    """화면 화살표: 해류 방향을 가리키고 그쪽으로 움직이며, 바다 범위 안에만 있다. 해류가 없으면 안 그린다."""
    from sim.water.current import Current

    current = Current((0., .2))
    arrows = current.flow_arrows((0., 0., 0.), 0.)
    assert arrows
    for tail, head in arrows:
        assert head[1] > tail[1] and abs(head[0] - tail[0]) < 1e-9
    later = {round(float(head[0]), 6): head[1] for _tail, head in current.flow_arrows((0., 0., 0.), .5)}
    moved = [later[round(float(head[0]), 6)] - head[1] for _tail, head in arrows]
    assert np.median(moved) > 0
    current.bounds = (-10., 10., -10., 10.)
    assert all(abs(point[:2]).max() <= 10. for arrow in current.flow_arrows((0., 0., 0.), 0.) for point in arrow)
    assert current.label(0.) == 'current 0.20 m/s to N'
    assert Current((0., 0.)).flow_arrows((0., 0., 0.), 0.) == []
