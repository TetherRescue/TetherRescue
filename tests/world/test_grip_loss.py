"""견인 중 손 놓침 → 다시 잡기 (담당: 가영, 2026-12-10).

잡기 힘이 HoldSettings.grip_break_force 를 grip_break_seconds 넘게 받거나 강제로 놓치게 하면(request_grip_loss)
사람이 손을 놓고, 배는 regrab_delay 뒤에 다시 잡게 한다. max_regrabs 번을 넘게 놓치면 GRIP_LOST 로 멈춘다.
"""
import numpy as np
import pytest

mujoco = pytest.importorskip('mujoco')

from sim.world.hold_mission import HoldSettings, HoldStage, apply_failure_demo, build_hold_mission
from sim.world.watchdog import FailureCode


def _run(mission, until=200.):
    data = mission.world.data
    stages = []
    while data.time < until and not mission.arrived and not mission.failed:
        mission.step()
        if not stages or stages[-1][1] != mission.stage:
            stages.append((float(data.time), mission.stage))
    return stages


@pytest.mark.parametrize('kwargs', [dict(max_regrabs=1.5), dict(max_regrabs=0), dict(regrab_delay=0.),
                                    dict(grip_break_force=float('inf')), dict(grip_break_seconds=-1.)])
def test_grip_loss_settings_reject_bad_values(kwargs):
    with pytest.raises(ValueError):
        HoldSettings(**kwargs)


def test_request_grip_loss_rejects_bad_delay():
    mission = build_hold_mission()
    for after in (-1., float('nan')):
        with pytest.raises(ValueError):
            mission.request_grip_loss(after=after)


def test_forced_grip_loss_regrabs_after_delay_and_finishes_the_tow():
    mission = build_hold_mission(start=(8., 3.), tow_distance=10.)
    apply_failure_demo(mission, 'grip')   # 견인 5초 뒤 놓침
    stages = _run(mission)
    assert mission.arrived and mission.failure is None, mission.readings()
    assert [stage for _, stage in stages] == [HoldStage.APPROACH, HoldStage.GRAB, HoldStage.TOW, HoldStage.GRAB,
                                              HoldStage.TOW, HoldStage.COMPLETE]
    (loss,) = mission.grip_losses
    assert loss['reason'] == 'forced'
    assert loss['time'] == pytest.approx(mission.grab_time + 5., abs=.01)   # grab_time 은 처음 잡은 시각 그대로
    (regrab,) = mission.regrab_times
    assert regrab >= loss['time'] + mission.hold.regrab_delay   # 놓친 스텝에 바로 다시 잡지 않는다
    state = mission.readings()
    assert state['held'] and state['grip_losses'] == 1
    assert state['tow_progress'] >= mission.settings.minimum_tow_progress   # 진행 거리는 처음 잡은 자리 기준
    assert mission.minimum_observed_clearance >= .03


def test_grip_force_over_the_limit_drops_and_stops_after_too_many_losses():
    hold = HoldSettings(grip_break_force=40., grip_break_seconds=.2, max_regrabs=1)
    mission = build_hold_mission(start=(8., 3.), tow_distance=10., hold=hold)
    _run(mission)
    assert mission.failed and mission.stage == HoldStage.FAILED
    assert mission.failure.code == FailureCode.GRIP_LOST, mission.failure
    assert [loss['reason'] for loss in mission.grip_losses] == ['force', 'force']
    assert all(loss['force'] > 40. for loss in mission.grip_losses)
    assert len(mission.regrab_times) == 1
    assert not mission.grasp.is_held(mission.world.data)
    np.testing.assert_array_equal(mission.robot._commands, 0)
    # 시간 초과처럼 지금 자세가 정상이라 화면도 지금 자세
    np.testing.assert_array_equal(mission.display_data.qpos, mission.world.data.qpos)


def test_grip_lost_far_from_the_boat_starts_over_from_the_approach():
    mission = build_hold_mission(start=(8., 3.), tow_distance=10.)
    model, data = mission.world.model, mission.world.data
    while data.time < 60 and mission.stage != HoldStage.TOW and not mission.failed:
        mission.step()
    assert mission.stage == HoldStage.TOW, mission.readings()
    # 다른 곳에서 잡기를 풀고 사람을 배에서 6 m 옆으로 옮긴다 (freeze_range 2.5 m 밖)
    mission.grasp.release(model, data)
    joint = model.body_jntadr[mission.human_body]
    side = np.array([-mission.approach.direction[1], mission.approach.direction[0]])
    data.qpos[model.jnt_qposadr[joint]:][:2] += 6. * side
    mujoco.mj_forward(model, data)
    mission.step()
    assert mission.stage == HoldStage.APPROACH and not mission.failed
    assert [loss['reason'] for loss in mission.grip_losses] == ['released']
    assert mission.grab_time is not None and mission.regrab_times == []
