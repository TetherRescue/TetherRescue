"""실제 물리 엔진에서 목표 접근·제동·방향 정렬·정지 유지를 확인한다."""
import math

import numpy as np
import pytest

mujoco = pytest.importorskip('mujoco')

from sim.robot.phase_manager import ApproachSettings, Phase, PhaseManager, WindowMean
from sim.world.view_approach import build_approach_demo


@pytest.mark.parametrize('start,yaw,target,heading,velocity', [
    ((0, 0), 0., (4, 2), 0., (0, 0)),
    ((6, 3), math.pi, (0, 0), math.pi / 2, (0, 0)),
    ((0, 0), 0., (-3, 0), 0., (0, 0)),
    ((0, 0), 0., (1, 0), 0., (1., 0)),
])
def test_arrives_from_different_positions_and_holds_for_five_seconds(start, yaw, target, heading, velocity):
    manager = build_approach_demo(start=start, target=target, yaw=yaw, target_heading=heading)
    world = manager.world
    dof = world.model.jnt_dofadr[manager.robot.joint_id]
    world.data.qvel[dof:dof + 2] = velocity
    first_arrival = None
    last_time = 0.
    used_reverse = False
    for _ in range(30000):
        manager.step()
        assert world.data.time == pytest.approx(last_time + world.model.opt.timestep)
        last_time = world.data.time
        used_reverse |= np.any(manager.robot._commands < 0)
        if manager.arrived:
            if first_arrival is None:
                first_arrival = world.data.time
        if first_arrival is not None:
            reading = manager.readings()
            assert manager.arrived
            assert reading['distance'] <= manager.settings.position_tolerance
            assert reading['speed'] <= manager.settings.speed_tolerance
            assert abs(reading['heading_error']) <= manager.settings.heading_tolerance
            assert abs(reading['yaw_speed']) <= manager.settings.yaw_speed_tolerance
            if world.data.time >= first_arrival + 5:
                break
    assert first_arrival is not None, manager.readings()
    assert world.data.time >= first_arrival + 5
    assert not world.data.warning.number.any()
    assert np.isfinite(world.data.qpos).all() and np.isfinite(world.data.qvel).all()
    if velocity == (1., 0):
        assert used_reverse  # 목표를 통과하기 전에 역추력으로 제동해야 한다.


def test_arrival_requires_dwell_not_just_crossing_goal():
    manager = build_approach_demo(target=(0, 0))
    for _ in range(250):
        manager.step()
    assert manager.phase == Phase.SETTLE
    assert not manager.arrived
    for _ in range(300):
        manager.step()
    assert manager.arrived

    moving = build_approach_demo(target=(0, 0))
    moving.world.data.qvel[0] = 1.
    moving.step()
    assert not moving.arrived
    assert moving.forward < 0  # 목표 지점에 있어도 속도가 남으면 먼저 제동한다.


def test_turning_at_goal_does_not_translate_due_to_asymmetric_thrusters():
    manager = build_approach_demo(target=(0, 0), yaw=math.pi)
    for _ in range(6500):
        manager.step()
    assert manager.arrived
    # 새 선체의 치우친 COM·수력에 따른 cm 단위 이동을 허용한다.
    # 순수 회전의 추력 합력 0은 별도의 실제 힘 검사로 검증한다.
    assert manager.readings()['distance'] < .05
    assert abs(manager.readings()['heading_error']) < manager.settings.heading_tolerance


def test_world_reset_clears_arrival_state_and_restarts_control():
    manager = build_approach_demo(target=(0, 0))
    for _ in range(600):
        manager.step()
    assert manager.arrived
    mujoco.mj_resetData(manager.world.model, manager.world.data)
    manager.step()
    assert not manager.arrived
    assert manager.arrival_seconds == 0
    assert manager.world.data.time == pytest.approx(manager.world.model.opt.timestep)


def test_displacement_after_arrival_triggers_reapproach():
    manager = build_approach_demo(target=(0, 0))
    for _ in range(600):
        manager.step()
    assert manager.arrived
    manager.world.data.qpos[0] += 1
    for _ in range(11):
        manager.step()
    assert manager.phase == Phase.APPROACH
    assert manager.arrival_seconds == 0


def test_commands_follow_control_rate_and_physics_keeps_running():
    manager = build_approach_demo(target=(4, 0))
    manager.step()
    first = manager.robot._commands.copy()
    # 다음 제어 시각 전에는 물리 스텝만 진행하고 명령은 유지한다.
    for _ in range(9):
        manager.step()
        np.testing.assert_array_equal(manager.robot._commands, first)
    assert manager.world.data.time == pytest.approx(.02)
    manager.step()
    assert not np.array_equal(manager.robot._commands, first)


@pytest.mark.parametrize('target,heading', [((float('nan'), 0), 0), ((1,), 0), ((0, 0), float('inf'))])
def test_invalid_goal_is_rejected(target, heading):
    manager = build_approach_demo()
    with pytest.raises(ValueError, match='목표'):
        PhaseManager(manager.world, manager.robot, target, target_heading=heading)


@pytest.mark.parametrize('options', [dict(max_speed=0), dict(speed_gain=float('nan')),
                                     dict(capture_radius=.4), dict(heading_tolerance=4)])
def test_invalid_settings_are_rejected(options):
    with pytest.raises(ValueError):
        ApproachSettings(**options)


@pytest.mark.parametrize('force,torque', [(0., 6.), (100., 6.), (-100., -6.)])
def test_thrust_saturation_preserves_requested_yaw_torque(force, torque):
    from sim import config

    manager = build_approach_demo(target=(0, 0))
    manager._set_force(force, torque)
    left, right = manager.robot.thrusts()
    assert -config.Thruster.MAX_REVERSE <= left <= config.Thruster.MAX_FORWARD
    assert -config.Thruster.MAX_REVERSE <= right <= config.Thruster.MAX_FORWARD
    world = manager.world
    world.acc.reset()
    manager.robot.add_forces(world.model, world.data, world.acc)
    world.acc.apply(world.model, world.data)
    load = world.data.xfrc_applied[manager.robot.body_id]
    assert load[5] == pytest.approx(torque)
    if force == 0:
        assert load[0] == pytest.approx(0.)


@pytest.mark.parametrize('start,yaw,target', [
    ((6, 3), 0., (4, 2)),        # 목표가 거의 바로 뒤 (구조 접근 첫 구간과 같은 배치)
    ((0, 0), 0., (0, 3)),        # 목표가 바로 옆
    ((0, 0), math.pi / 2, (-4, -2)),
])
def test_approach_does_not_zigzag(start, yaw, target):
    """접근 중 좌우 회전이 계속 뒤바뀌지 않는다 (보정 힘 방향을 쫓던 시절 32~50회)."""
    manager = build_approach_demo(start=start, target=target, yaw=yaw)
    world = manager.world
    velocity = np.zeros(6)
    flips, previous = 0, 0.
    while world.data.time < 40 and manager.phase == Phase.APPROACH:
        manager.step()
        mujoco.mj_objectVelocity(world.model, world.data, mujoco.mjtObj.mjOBJ_BODY,
                                 manager.robot.body_id, velocity, 0)
        if abs(velocity[2]) > .05:  # 의미 있는 회전만 센다 [rad/s]
            sign = math.copysign(1., velocity[2])
            flips += previous not in (0., sign)
            previous = sign
    assert manager.phase != Phase.APPROACH, manager.readings()
    assert flips <= 3, f'접근 중 회전 방향이 {flips}번 바뀜'


def test_reverse_angles_need_a_gap():
    with pytest.raises(ValueError):
        ApproachSettings(reverse_enter_angle=math.radians(60), reverse_exit_angle=math.radians(60))


def test_window_mean_cancels_wave_oscillation():
    # 파도처럼 제자리에서 왔다 갔다 하는 속도(진폭 0.15 m/s, 주기 2 s)는 순간값이 허용값(0.05)을 자주 넘지만
    # 주기보다 긴 평균은 허용값 안이다. 평균 시간이 주기의 배수가 아니면 진폭 × 약 0.21 은 남는다 (여기선 0.032).
    window = WindowMean(3.0)
    dt, tolerance = .02, .05
    over = 0
    for i in range(int(6 / dt)):
        t = i * dt
        value = .15 * math.sin(2 * math.pi * t / 2.0)
        over += abs(value) > tolerance
        window.add(t, (value,))
        if t >= 3.0:
            assert abs(window.mean()[0]) < tolerance
    assert over > 100   # 순간값은 절반 넘게 허용값 밖


def test_window_mean_waits_until_full_and_resets_when_time_goes_back():
    window = WindowMean(1.0)
    window.add(0.0, (1.0, 2.0))
    window.add(0.5, (3.0, 4.0))
    assert window.mean() is None   # 아직 1 초가 안 쌓임
    window.add(1.0, (5.0, 6.0))
    assert window.mean() == pytest.approx((3.0, 4.0))
    window.add(1.5, (7.0, 8.0))     # 0.0 샘플은 1 초 밖이라 빠짐 → 0.5·1.0·1.5
    assert window.mean() == pytest.approx((5.0, 6.0))
    window.add(1.6, (9.0, 9.0))     # 0.5 도 빠짐 → 1.0~1.6 은 0.6 초뿐이라 다시 '안 참'
    assert window.mean() is None
    window.add(0.2, (9.0, 9.0))     # 시간이 되돌아감 = 월드 리셋 → 처음부터
    assert window.mean() is None


@pytest.mark.parametrize("seconds", [0.0, -1.0, math.inf, math.nan])
def test_window_mean_rejects_invalid_seconds(seconds):
    with pytest.raises(ValueError):
        WindowMean(seconds)


@pytest.mark.parametrize('yaw_deg', [135., 179.])
def test_turn_in_place_goes_forward_instead_of_reversing(yaw_deg):
    """turn_in_place: 목표가 뒤쪽이면 후진하지 않고 제자리에서 돌아 전진한다 (파도에 돌아간 배, 2026-12-10).
    잔잔한 물 40 m 측정: 후진 24 s, 제자리 회전 16~17 s."""
    from dataclasses import replace
    from sim.world.sortie import _long_range_approach

    yaw = math.radians(yaw_deg)
    manager = build_approach_demo(start=(0., 0.), target=(40., 0.), yaw=yaw)
    manager.settings = replace(_long_range_approach(), avoid_obstacles=False)
    manager.reset()
    world = manager.world
    while world.data.time < 30 and manager.readings()['distance'] > 3.:
        manager.step()
        assert not manager.reversing
    assert manager.readings()['distance'] <= 3., manager.readings()
    assert world.data.time < 20.
