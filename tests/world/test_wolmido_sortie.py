"""월미도 GPS 출동 (wolmido_sortie): 찍을 때까지 물가에서 기다리고, 찍은 자리로 가며 카메라로 익수자를 찾는다."""

import argparse

import numpy as np
import pytest

from sim import run_sim
from sim.world.sortie import SortieStage
from sim.world.victim_report import ReportSettings, make_report


def _session(*, waves=False, tide='high', skip_launch=True, wave_height=0., gps_mode='manual', report_seed=None):
    session = run_sim.open_session(run_sim.SceneSetup('wolmido', waves, tide, 'clear', skip_launch),
                                   argparse.Namespace(launch_delay=3., victim_range=200., report_seed=report_seed),
                                   gps_mode=gps_mode)
    run_sim.apply_controls(session, {'wave_height': wave_height, 'boat_speed': run_sim.BOAT_SPEED_DEFAULT})
    return session


@pytest.mark.parametrize('tide, beach, off_beach', [('high', -5., -5.), ('low', -21., -7.)])
def test_gps_is_accepted_only_on_the_sea(tide, beach, off_beach):
    session = _session(tide=tide)
    sortie = session.sortie
    for x, y in ((-38., 4.), (beach, 15.), (off_beach, -15.)):
        sortie.set_gps(x, y)
        np.testing.assert_allclose(sortie.gps_fix, (x, y))
    land = sortie.map.beach_x_at_depth(0.) + 1.   # 간조에는 물가가 바다 쪽으로 내려온다
    for x, y in ((land, 15.), (1., -15.), (np.nan, 0.), (-80., 0.), (-38., 60.)):
        with pytest.raises(ValueError):
            sortie.set_gps(x, y)
    sortie.close()


def test_boat_is_held_at_the_waterline_until_gps_is_marked():
    """안 잡으면 파도에 밀려 모래에 얹힌다 (2026-12-28)."""
    session = _session(waves=True, tide='low', wave_height=1.)
    sortie, data = session.sortie, session.world.data
    start = data.xpos[sortie.robot.body_id].copy()
    heights = []
    while data.time < 15.:
        session.step()
        heights.append(data.xpos[sortie.robot.body_id, 2])
    assert sortie.waiting_for_gps and sortie.gps_fix is None and session.mission is None
    np.testing.assert_allclose(data.xpos[sortie.robot.body_id, :2], start[:2], atol=.01)
    assert np.ptp(heights) > .1   # 출렁임은 그대로
    assert 'not set yet' in session.lines()
    sortie.close()


def test_missed_gps_still_finds_the_victim_with_the_camera():
    session = _session()
    sortie, data = session.sortie, session.world.data
    victim = data.xpos[sortie.human.body_id, :2].copy()
    sortie.set_gps(*(victim + (0., 15.)))
    while sortie.stage != SortieStage.RESCUE and data.time < 60.:
        assert not session.step()
    assert sortie.stage == SortieStage.RESCUE, session.lines()
    assert session.mission.person_camera is sortie.person_camera   # 실제 좌표가 아니라 카메라로 접근한다
    np.testing.assert_allclose(sortie.person_camera.initial_guess, data.xpos[sortie.human.body_id, :2], atol=1.5)
    assert sortie.tow_goal > 10.
    assert 'Tow' in session.lines()
    sortie.close()


def test_gps_marked_during_the_intro_is_used_after_launch():
    session = _session(skip_launch=False)
    sortie, data = session.sortie, session.world.data
    assert sortie.stage == SortieStage.STOWED and 'on the sand' in session.lines()
    sortie.set_gps(-35., 6.)
    while sortie.stage in (SortieStage.STOWED, SortieStage.LAUNCHING):
        session.step()
        assert data.time < 60.
    assert sortie.stage == SortieStage.TRANSIT
    np.testing.assert_allclose(sortie.controller.target_xy, (-35., 6.))
    boat = data.xpos[sortie.robot.body_id]
    np.testing.assert_allclose(boat[:2], sortie.shore.route.boat_end[:2], atol=.2)
    assert abs(boat[2]) < .5   # 연출이 끝나며 튀어 오르지 않는다
    sortie.close()


def test_reported_position_is_enough_to_find_the_victim():
    """클릭 없이 신고(방향 + 눈대중 거리)만으로 출동해 카메라로 찾는다."""
    session = _session(gps_mode='report', report_seed=1)
    sortie, data = session.sortie, session.world.data
    while sortie.stage != SortieStage.RESCUE and data.time < 60.:
        assert not session.step()
    assert sortie.stage == SortieStage.RESCUE, session.lines()
    assert not sortie.settings.search_along_report   # 바다가 좁아 신고 방향을 따라가지 않고 둘레를 돈다
    victim = data.xpos[sortie.human.body_id, :2]
    assert np.linalg.norm(sortie.gps_fix - victim) > 5.   # 신고는 빗나갔고
    np.testing.assert_allclose(sortie.person_camera.initial_guess, victim, atol=1.5)   # 카메라로 찾았다
    sortie.close()


@pytest.mark.parametrize('tide', ['high', 'low'])
def test_every_report_points_to_water_the_boat_can_reach(tide):
    sortie = _session(tide=tide).sortie
    for seed in range(200):
        report = make_report((2.4, 4.6), (-38., 4.), ReportSettings(distance_error=.5, bearing_error_deg=15., seed=seed))
        sortie.set_gps(*report.point_within(*sortie._search_limits()))   # 바다 밖이면 ValueError
    sortie.close()
