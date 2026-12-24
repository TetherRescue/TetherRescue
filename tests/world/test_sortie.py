"""육지 출항 → GPS 자동 표기 → 항해 시나리오 검사."""
import numpy as np
import pytest

mujoco = pytest.importorskip('mujoco')

from sim.world.coast_map import SHORE_X
from sim.world.sortie import RescueSortie, SortieSettings, SortieStage


def test_boat_starts_on_land_then_auto_marks_victim_gps():
    sortie = RescueSortie(settings=SortieSettings(launch_delay=.2, launch_hold=.1, victim_range=30.))
    assert sortie.stage == SortieStage.STOWED
    assert sortie.world.data.xpos[sortie.robot.body_id, 0] > SHORE_X
    assert sortie.gps_fix is None

    seen = []
    while sortie.stage == SortieStage.STOWED:
        sortie.step()
        phase = sortie.shore.phase_name()
        if not seen or seen[-1] != phase:
            seen.append(phase)
        assert np.isfinite(sortie.world.data.qpos).all()
    assert seen == ['walk', 'spot', 'seek', 'push', 'aside']
    assert sortie.stage == SortieStage.LAUNCHING
    assert sortie.world.data.xpos[sortie.robot.body_id, 0] < SHORE_X
    assert not sortie.world.data.warning.number.any()

    while sortie.stage == SortieStage.LAUNCHING:
        sortie.step()
    assert sortie.stage == SortieStage.TRANSIT
    victim = sortie.world.data.xpos[sortie.human.body_id, :2]
    np.testing.assert_allclose(sortie.gps_fix, victim, atol=1e-6)
    assert sortie.controller is not None


def test_sortie_reaches_short_range_victim_gps():
    # 긴 200m 대신 짧은 거리로 도착까지 검사한다.
    from sim.robot.phase_manager import ApproachSettings
    approach = ApproachSettings(max_speed=2.0, distance_gain=.4, capture_radius=2.0,
                                position_tolerance=4.0, reapproach_radius=6.0,
                                arrival_hold_seconds=.5)
    sortie = RescueSortie(settings=SortieSettings(
        launch_delay=.05, launch_hold=.05, victim_range=25., approach=approach, rescue=False))
    for _ in range(80000):
        sortie.step()
        if sortie.arrived:
            break
        assert np.isfinite(sortie.world.data.qpos).all()
    assert sortie.arrived
    assert sortie.readings()['distance_to_gps'] <= 4.0 + 1e-6


def test_short_range_sortie_person_grabs_boat_and_is_towed_to_shallow_water():
    from sim.world.sortie import TOW_END_DEPTH, x_at_depth
    sortie = RescueSortie(settings=SortieSettings(launch_delay=.05, launch_hold=.05, victim_range=40.),
                          skip_intro=True)
    data = sortie.world.data
    while data.time < 200. and not sortie.done:
        sortie.step()
        assert np.isfinite(data.qpos).all()
    assert sortie.stage == SortieStage.COMPLETE, sortie.readings()
    state = sortie.readings()
    assert state['held']
    # 사람은 물 깊이 TOW_END_DEPTH 근처까지 해안 쪽으로 끌려왔다
    assert state['victim_xy'][0] > x_at_depth(TOW_END_DEPTH) - 5.


def _afloat_sortie(**settings):
    """배가 이미 물에 떠 있고 구조 장비 없이 짧은 거리만 가는 시나리오."""
    return RescueSortie(settings=SortieSettings(launch_hold=.05, victim_range=40., rescue=False, **settings),
                        skip_intro=True)


def _run(sortie, seconds):
    end = sortie.world.data.time + seconds
    while sortie.world.data.time < end:
        sortie.step()


def test_manual_gps_waits_for_mark_then_sails_to_it():
    sortie = _afloat_sortie(gps_mode='manual')
    assert not sortie.waiting_for_gps   # 아직 수면 안정 중
    _run(sortie, 1.)
    assert sortie.stage == SortieStage.LAUNCHING and sortie.waiting_for_gps
    assert sortie.gps_fix is None and sortie.controller is None

    sortie.set_gps(-35., 6.)   # 익수자 (-40, 0) 에서 빗나간 자리
    assert not sortie.waiting_for_gps
    sortie.step()
    assert sortie.stage == SortieStage.TRANSIT
    np.testing.assert_allclose(sortie.gps_fix, (-35., 6.))
    np.testing.assert_allclose(sortie.controller.target_xy, (-35., 6.))
    np.testing.assert_allclose(sortie.person_camera.initial_guess, (-35., 6.))
    before = sortie.readings()['distance_to_gps']
    _run(sortie, 5.)
    assert sortie.readings()['distance_to_gps'] < before - 2.
    with pytest.raises(RuntimeError):   # 출발한 뒤에는 못 바꾼다
        sortie.set_gps(-30., 0.)
    np.testing.assert_allclose(sortie.gps_fix, (-35., 6.))
    sortie.close()


@pytest.mark.parametrize('mode', ['auto', 'manual'])
def test_gps_marked_before_launch_is_kept_and_last_mark_wins(mode):
    sortie = RescueSortie(settings=SortieSettings(launch_delay=.05, launch_hold=.05, victim_range=40., rescue=False,
                                                  gps_mode=mode))
    assert sortie.stage == SortieStage.STOWED
    sortie.set_gps(-30., 3.)
    sortie.set_gps(-35., -4.)
    while sortie.stage in (SortieStage.STOWED, SortieStage.LAUNCHING):
        sortie.step()
        assert sortie.world.data.time < 60.
    assert sortie.stage == SortieStage.TRANSIT
    np.testing.assert_allclose(sortie.controller.target_xy, (-35., -4.))
    sortie.close()


def test_bad_gps_is_rejected_and_keeps_previous_mark():
    sortie = _afloat_sortie(gps_mode='manual')
    sortie.set_gps(-30., 3.)
    for x, y in ((np.nan, 0.), (-30., np.inf), (SHORE_X + 5., 0.), (SHORE_X - 1., 0.),   # 숫자 아님·육지·젖은 모래
                 (-1000., 0.), (-30., 500.), (-30., -500.)):                              # 맵 밖
        with pytest.raises(ValueError):
            sortie.set_gps(x, y)
    np.testing.assert_allclose(sortie.gps_fix, (-30., 3.))
    sortie.close()


def test_gps_mode_must_be_known():
    with pytest.raises(ValueError):
        SortieSettings(gps_mode='click')
