"""시뮬레이션 한계·수치 오류·전복 감시와 실패 후 물리 동결을 검사한다."""
from dataclasses import replace
import math

import numpy as np
import pytest

mujoco = pytest.importorskip('mujoco')

from sim import config
from sim.robot.robot import Robot
from sim.world.hold_mission import HoldStage, apply_failure_demo, build_hold_mission
from sim.world.view_approach import decorate_goal
from sim.world.view_hold import run_headless
from sim.world.watchdog import FailureCode, InferenceWatchdog, InferenceWatchdogSettings, MissionWatchdog, WatchdogSettings
from sim.world.world import build_world


@pytest.mark.parametrize('stage,field', [('APPROACH', 'approach_timeout'),
                                         ('ATTACH', 'attach_timeout'), ('TOW', 'tow_timeout')])
def test_each_stage_has_its_own_deadline(stage, field):
    robot = Robot()
    world = build_world(parts=[robot])
    watchdog = MissionWatchdog(replace(WatchdogSettings(), **{field: .008}))
    assert watchdog.check(world.model, world.data, robot.body_id, stage) is None
    world.data.time = .006
    assert watchdog.check(world.model, world.data, robot.body_id, stage) is None
    world.data.time = .008
    failure = watchdog.check(world.model, world.data, robot.body_id, stage)
    assert failure.code == FailureCode.STAGE_TIMEOUT and failure.stage == stage
    assert failure.time == pytest.approx(.008)


def test_changing_stages_does_not_restart_overall_deadline():
    robot = Robot()
    world = build_world(parts=[robot])
    watchdog = MissionWatchdog(WatchdogSettings(mission_timeout=1.))
    assert watchdog.check(world.model, world.data, robot.body_id, 'APPROACH') is None
    world.data.time = .8
    assert watchdog.check(world.model, world.data, robot.body_id, 'ATTACH') is None
    world.data.time = 1.
    failure = watchdog.check(world.model, world.data, robot.body_id, 'TOW')
    assert failure.code == FailureCode.MISSION_TIMEOUT


# 전복 판정은 없앴다 (2026-11-19): 크게 기울거나 뒤집혀도 자세만으로는 멈추지 않는다
@pytest.mark.parametrize('roll,pitch,yaw,expected', [
    (61, 0, 0, None), (0, 61, 0, None), (180, 0, 0, None), (0, 0, 180, None), (20, 20, 90, None),
])
def test_orientation_is_checked_from_qpos_before_forward(roll, pitch, yaw, expected):
    mission = build_hold_mission()
    angles = np.deg2rad([roll, pitch, yaw])
    quaternion = np.empty(4)
    mujoco.mju_euler2Quat(quaternion, angles, 'XYZ')
    address = mission.world.model.jnt_qposadr[mission.robot.joint_id]
    mission.world.data.qpos[address + 3:address + 7] = quaternion
    # mj_forward를 호출하지 않아 파생 행렬은 아직 초기 자세다.
    failure = mission.watchdog.check(mission.world.model, mission.world.data, mission.robot.body_id, 'APPROACH')
    assert (None if failure is None else failure.code) == expected


@pytest.mark.parametrize('kind,code', [('timeout', FailureCode.STAGE_TIMEOUT),
                                      ('nonfinite', FailureCode.INVALID_STATE),
                                      ('warning', FailureCode.ENGINE_WARNING),
                                      ('inference', FailureCode.INFERENCE_TIMEOUT)])
def test_injected_failure_latches_zero_commands_and_freezes_physics(kind, code):
    mission = build_hold_mission()
    apply_failure_demo(mission, kind)
    mission.robot.set_command(1, .2)
    for _ in range(600):
        mission.step()
        if mission.failed:
            break
    assert mission.failed and mission.stage == HoldStage.FAILED
    assert mission.failure.code == code and mission.failure.stage == 'APPROACH'
    assert not mission.arrived
    np.testing.assert_array_equal(mission.robot._commands, 0)
    np.testing.assert_array_equal(mission.world.data.xfrc_applied, 0)
    np.testing.assert_array_equal(mission.world.data.qfrc_applied, 0)
    frozen_time = mission.world.data.time
    frozen_qpos = mission.world.data.qpos.copy()
    frozen_qvel = mission.world.data.qvel.copy()
    original_failure = mission.failure
    for _ in range(20):
        assert mission.step() is False
    assert mission.world.data.time == frozen_time
    np.testing.assert_array_equal(mission.world.data.qpos, frozen_qpos)
    np.testing.assert_array_equal(mission.world.data.qvel, frozen_qvel)
    assert mission.failure is original_failure
    assert np.isfinite(mission.display_data.qpos).all()
    assert np.isfinite(mission.display_data.xmat).all()
    state = mission.readings()
    assert state['phase'] == 'FAILED' and state['failure_code'] == code.value
    scene = mujoco.MjvScene(mission.world.model, maxgeom=100)
    decorate_goal(mission, scene)
    assert all(np.isfinite(geom.pos).all() for geom in scene.geoms[:scene.ngeom])
    if kind == 'nonfinite':
        # MuJoCo가 qpos를 자동 복원하기 전에 중단해야 한다.
        assert np.isnan(mission.world.data.qpos[0])
        assert mission.world.data.warning.number.sum() == 0


@pytest.mark.parametrize('field', ['qvel', 'qacc', 'xfrc_applied', 'qfrc_applied'])
def test_nonfinite_state_arrays_are_rejected(field):
    mission = build_hold_mission()
    values = getattr(mission.world.data, field)
    values.flat[0] = float('inf')
    mission.step()
    assert mission.failed and mission.failure.code == FailureCode.INVALID_STATE
    assert mission.world.data.time == 0


def test_zero_quaternion_is_rejected_before_mujoco_normalizes_it():
    mission = build_hold_mission()
    mission.world.data.qpos[3:7] = 0
    mission.step()
    assert mission.failure.code == FailureCode.INVALID_STATE
    assert mission.world.data.time == 0


def test_post_step_warning_stops_before_any_further_physics(monkeypatch):
    mission = build_hold_mission()
    original_step = mission.controller.step

    def warning_step():
        original_step()
        mission.world.data.warning[mujoco.mjtWarning.mjWARN_BADQVEL].number += 1

    monkeypatch.setattr(mission.controller, 'step', warning_step)
    assert mission.step() is False
    assert mission.failure.code == FailureCode.ENGINE_WARNING
    assert mission.world.data.time == pytest.approx(mission.world.model.opt.timestep)
    for _ in range(10):
        mission.step()
    assert mission.world.data.time == pytest.approx(mission.world.model.opt.timestep)


def test_clearance_error_holds_in_place_instead_of_failing():
    """선체와 사람이 닿을 뻔하면 미션을 끝내지 않고 그 자리에 멈춰 잡기를 기다린다 (2026-12-10 동경:
    물러났다 다시 접근하지 않음 — 1 분 1 초를 다투고 사람이 헤엄쳐 온다). 물리는 계속 돈다."""
    mission = build_hold_mission()
    human = mission.world.model.body(config.Names.HUMAN_BODY).id
    mission.world.data.qpos[:2] = mission.world.data.xpos[human, :2]
    assert mission.step() is True
    assert mission.stage == HoldStage.GRAB and mission.clearance_holds >= 1 and not mission.failed
    for _ in range(50):
        assert mission.step() is True
    assert not mission.failed and mission.world.data.time > 0


def test_failure_requires_explicit_reset_and_restores_start():
    mission = build_hold_mission()
    start = mission.world.data.qpos.copy()
    apply_failure_demo(mission, 'nonfinite')
    mission.step()
    assert mission.failed
    mujoco.mj_resetData(mission.world.model, mission.world.data)
    assert mission.step() is False  # 실패 후에는 월드 리셋만으로 재출발하지 않는다.
    mission.reset()   # 출발 배치로 되돌린다 (잡기도 풀린다)
    assert not mission.failed and mission.failure is None
    assert mission.stage == HoldStage.APPROACH and not mission.grasp.is_held(mission.world.data)
    np.testing.assert_array_equal(mission.world.data.qpos, start)
    assert mission.step() is True


def test_headless_reports_a_nonzero_failure_instead_of_hanging():
    mission = build_hold_mission()
    with pytest.raises(RuntimeError, match='MISSION_TIMEOUT'):
        run_headless(mission, .01)
    assert mission.failed
    assert mission.world.data.time == pytest.approx(.01)


def test_completed_mission_keeps_monitoring_physics_without_success_timeout():
    mission = build_hold_mission()
    watchdog = MissionWatchdog(WatchdogSettings(mission_timeout=1.))
    mission.world.data.time = 10.
    assert watchdog.check(mission.world.model, mission.world.data, mission.robot.body_id, 'COMPLETE') is None
    apply_failure_demo(mission, 'nonfinite')
    failure = watchdog.check(mission.world.model, mission.world.data, mission.robot.body_id, 'COMPLETE')
    assert failure.code == FailureCode.INVALID_STATE


@pytest.mark.parametrize('options', [dict(approach_timeout=0), dict(attach_timeout=-1),
                                     dict(tow_timeout=float('nan')), dict(mission_timeout=0)])
def test_invalid_watchdog_settings_are_rejected(options):
    with pytest.raises(ValueError):
        WatchdogSettings(**options)


def test_idle_inference_watch_does_not_read_the_clock():
    calls = []
    watchdog = InferenceWatchdog(clock=lambda: calls.append(1) or 0.0)
    assert watchdog.check() is None and watchdog.command is None and calls == []
    mission = build_hold_mission(inference_clock=lambda: calls.append(1) or 0.0)
    assert mission.step() is True and calls == []


def test_inference_response_within_limit_keeps_the_mission_running():
    watchdog = InferenceWatchdog(InferenceWatchdogSettings(response_timeout=0.5))
    assert watchdog.request(now=0.0) is None
    assert watchdog.respond(now=0.49) is None
    assert not watchdog.safe_mode
    stalled = InferenceWatchdog(InferenceWatchdogSettings(response_timeout=0.5))
    stalled.request(now=0.0)
    stalled.request(now=0.4)  # 재요청은 최초 시각을 늘리지 않는다.
    assert stalled.check(now=0.5) is not None
    mission = build_hold_mission()
    mission.request_inference(now=0.0)
    assert mission.receive_inference(now=0.1) is True
    assert mission.step() is True and not mission.failed


def test_missing_inference_response_latches_zero_command_until_reset():
    watchdog = InferenceWatchdog(InferenceWatchdogSettings(response_timeout=0.5))
    robot = Robot()
    robot.set_command(1, .2)
    watchdog.request(now=0.0)
    failure = watchdog.check(now=0.5)
    assert failure is watchdog.respond(now=0.8) is watchdog.request(now=1.0)
    assert failure.code == FailureCode.INFERENCE_TIMEOUT and failure.stage == 'INFERENCE'
    assert watchdog.safe_mode and watchdog.command == (0.0, 0.0)
    assert watchdog.apply(robot) is True
    assert robot.throttle == 0 and robot.steer == 0
    assert '0.5s wall time' in failure.message
    watchdog.reset()
    assert watchdog.failure is None and watchdog.check(now=2.0) is None

    mission = build_hold_mission()
    mission.robot.set_command(1, .2)
    mission.request_inference(now=0.0)
    assert mission.receive_inference(now=0.5) is False
    assert mission.failed and mission.stage == HoldStage.FAILED
    assert mission.failure.code == FailureCode.INFERENCE_TIMEOUT and mission.failure.stage == 'APPROACH'
    assert mission.failure.time == pytest.approx(0)
    np.testing.assert_array_equal(mission.robot._commands, 0)
    np.testing.assert_array_equal(mission.world.data.xfrc_applied, 0)
    frozen = mission.world.data.time
    assert mission.step() is False and mission.world.data.time == frozen
    mujoco.mj_resetData(mission.world.model, mission.world.data)
    mission.reset()
    assert not mission.failed and mission.inference.failure is None
    assert mission.step() is True


@pytest.mark.parametrize('options', [dict(response_timeout=0), dict(response_timeout=float('nan'))])
def test_invalid_inference_settings_and_timestamps_are_rejected(options):
    with pytest.raises(ValueError):
        InferenceWatchdogSettings(**options)
    watchdog = InferenceWatchdog()
    with pytest.raises(ValueError, match='요청 없이'):
        watchdog.respond(now=0.0)
    watchdog.request(now=1.0)
    with pytest.raises(ValueError, match='역행'):
        watchdog.check(now=0.5)
    with pytest.raises(ValueError, match='유한'):
        InferenceWatchdog().request(now=float('nan'))


def test_nonfinite_time_is_reported_with_last_finite_failure_timestamp():
    mission = build_hold_mission()
    mission.world.data.time = float('nan')
    assert mission.step() is False
    assert mission.failure.code == FailureCode.INVALID_STATE
    assert math.isfinite(mission.failure.time)
    assert math.isfinite(mission.display_data.time)
    assert np.isnan(mission.world.data.time)


@pytest.mark.parametrize('kind,code', [('timeout', 'STAGE_TIMEOUT'),
                                      ('nonfinite', 'INVALID_STATE'), ('warning', 'ENGINE_WARNING'),
                                      ('inference', 'INFERENCE_TIMEOUT')])
def test_headless_cli_reports_failure_and_exits_nonzero(kind, code):
    import subprocess
    import sys

    result = subprocess.run([sys.executable, '-m', 'sim.world.view_hold', '--headless', '--failure-demo', kind],
                            capture_output=True, text=True, timeout=60)
    assert result.returncode == 1
    assert code in result.stderr
    assert 'Traceback' not in result.stderr
