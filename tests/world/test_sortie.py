"""육지 출항 → GPS 자동 표기 → 항해 시나리오 검사."""
import numpy as np
import pytest

mujoco = pytest.importorskip('mujoco')

from sim import config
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


@pytest.mark.skipif(config.ROBOT_VARIANT != 'tube',
                    reason='실린 구명환은 구명환 있는 배(TETHER_ROBOT=tube)만')
def test_ring_stays_loaded_while_passerby_carries_the_boat():
    # 연출 동안 배는 사람이 옮긴다 (순간 이동). 실린 구명환이 발사대 자리를 따라가야 한다 (안 그러면 weld 가 튕긴다)
    from sim import config
    sortie = RescueSortie(settings=SortieSettings(launch_delay=.2, launch_hold=.1, victim_range=30.))
    model, data = sortie.world.model, sortie.world.data
    ring = model.body(config.Names.LIFEBUOY_BODY).id

    def ring_offset():
        offset = np.empty(3)
        mujoco.mju_rotVecQuat(offset, np.asarray(config.Launcher.MOUNT_B, float), data.xquat[sortie.robot.body_id])
        return float(np.linalg.norm(data.xpos[ring] - (data.xpos[sortie.robot.body_id] + offset)))

    assert ring_offset() < .01
    worst = 0.
    while sortie.stage == SortieStage.STOWED:
        sortie.step()
        worst = max(worst, ring_offset())
    assert worst < .05
    assert not data.warning.number.any()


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
