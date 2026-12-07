"""발견 → 배 찾기 → 물가에 띄우기. 박자가 서로 다르게 보여야 한다."""
import numpy as np
import pytest

mujoco = pytest.importorskip('mujoco')

from sim import config
from sim.world.coast_map import SHORE_X
from sim.world.map_wolmido import WolmidoMap
from sim.world.shore_call import ShoreCall, hanagae_shore_call, wolmido_shore_call
from sim.world.view_wolmido import beach_start


def _beat_start(call, phase):
    elapsed = 0.0
    for beat in call.route.beats:
        if beat['name'] == phase:
            return elapsed
        elapsed += beat['duration']
    raise AssertionError(phase)


def test_four_beats_use_different_poses_on_hanagae():
    call = hanagae_shore_call((SHORE_X - 40.0, 0.0))
    names = []
    previous = None
    boats = []
    t = 0.0
    while t <= call.duration:
        sample = call.sample(t)
        if sample['phase'] != previous:
            names.append(sample['phase'])
            previous = sample['phase']
        if sample['phase'] == 'push':
            boats.append(sample['boat'][0])
        t += 0.25
    assert names == ['walk', 'spot', 'seek', 'push', 'aside']
    assert boats[0] > SHORE_X > boats[-1]
    assert boats[-1] < boats[0] - 5.0

    # 걸음·달리기는 두 다리가 번갈아 앞뒤로, 달리기가 더 크게 흔든다 (예전엔 다리가 몸에 붙어 미끄러졌다).
    def swing(phase):
        t0 = _beat_start(call, phase)
        beat = next(b for b in call.route.beats if b['name'] == phase)
        legs = [call.sample(t0 + beat['duration'] * k / 40)['legs'] for k in range(5, 30)]
        return max(abs(np.arctan2(leg['l'][2], leg['l'][0]) - np.arctan2(leg['r'][2], leg['r'][0])) for leg in legs)

    assert swing('seek') > swing('walk') > 0.5
    spot = call.sample(_beat_start(call, 'spot') + 1.5)
    assert spot['arms']['r'][2] > 0.8 > abs(spot['arms']['r'][0])      # 오른팔을 앞으로 뻗어 가리킨다
    walk = call.sample(1.0)
    push = call.sample(_beat_start(call, 'push') + 1.5)
    assert push['lean'] > 0.5 > walk['lean']
    assert push['head'][2] - push['feet'][2] < walk['head'][2] - walk['feet'][2] - 0.1
    assert abs(call.sample(_beat_start(call, 'seek') + 2.0)['feet'][1]) < abs(call.sample(0.4)['feet'][1])

    # 앞으로 숙인다: 밀 때 머리가 발보다 미는 쪽(배가 향한 쪽)에 있다 (예전엔 뒤로 젖혀졌다).
    forward = np.array([np.cos(call.route.boat_yaw), np.sin(call.route.boat_yaw)])
    assert (push['head'][:2] - push['feet'][:2]) @ forward > 0.3


def test_shore_caller_never_glides_faster_than_a_run():
    """발이 한 번에 순간 이동하거나 걷는 자세로 빠르게 미끄러지지 않는다. 달리는 쪽을 보고 달린다."""
    call = hanagae_shore_call((SHORE_X - 40.0, 0.0))
    step = 0.05
    previous = call.sample(0.0)
    t = step
    while t <= call.duration:
        sample = call.sample(t)
        speed = np.linalg.norm(sample['feet'][:2] - previous['feet'][:2]) / step
        assert speed < 4.0, (sample['phase'], t, speed)
        if sample['phase'] in ('walk', 'aside', 'spot'):
            assert speed < 2.2, (sample['phase'], t, speed)
        assert 0.6 < sample['pelvis'] < 1.1
        previous = sample
        t += step
    seek = next(b for b in call.route.beats if b['name'] == 'seek')
    mid = call.sample(_beat_start(call, 'seek') + seek['duration'] / 2)
    heading = np.arctan2(*(seek['p1'] - seek['p0'])[1::-1])
    assert abs((mid['facing'] - heading + np.pi) % (2 * np.pi) - np.pi) < 0.3


def test_wolmido_pushes_the_boat_from_dry_sand_to_the_water_start():
    for drop in (0.0, config.Wolmido.LOW_TIDE_DROP):
        world_map = WolmidoMap(tide_drop=drop)
        start, yaw, _, _ = beach_start(world_map, (-38.0, 4.0))
        call = wolmido_shore_call(world_map, start, yaw, (-38.0, 4.0))
        assert call.route.boat_stow[0] > start[0] + 1.0
        assert call.sample(0.0)['phase'] == 'walk'
        assert call.sample(0.0)['feet'][2] > config.Wolmido.WALL_TOP_Z + drop
        end = call.sample(call.duration)['boat']
        np.testing.assert_allclose(end[:2], start, atol=1e-6)
        assert call.sample(call.duration)['phase'] == 'aside'


def test_skip_launch_starts_with_the_boat_afloat():
    from sim.world.coast_map import SHORE_X
    from sim.world.sortie import RescueSortie, SortieSettings, SortieStage

    sortie = RescueSortie(settings=SortieSettings(launch_delay=0.0, launch_hold=10.0, victim_range=30.0),
                          skip_intro=True)
    assert sortie.stage == SortieStage.LAUNCHING
    assert sortie.shore.done
    assert sortie.world.data.xpos[sortie.robot.body_id, 0] < SHORE_X
    # 발견자·물놀이 사람도 그대로 만든다 (2026-12-07부터 MakeHuman 몸 skin)
    model = sortie.world.model
    skins = [model.skin(i).name for i in range(model.nskin)]
    assert any(name.startswith('shore_caller_skin_head') for name in skins)
    assert any(name.startswith('hanagae_bather_0_skin_torso') for name in skins)


def test_prelude_steps_stay_finite_on_both_maps():
    from sim.run_sim import SceneSetup, open_session
    import argparse

    args = argparse.Namespace(launch_delay=0.0, victim_range=30.0)
    hanagae = open_session(SceneSetup('hanagae', waves=False, skip_launch=False), args)
    wolmido = open_session(SceneSetup('wolmido', waves=False, tide='high', weather='clear', skip_launch=False), args)
    for session in (hanagae, wolmido):
        for _ in range(30):
            session.step()
        data = session.world.data
        assert np.isfinite(data.qpos).all()
        assert not data.warning.number.any()
        assert session.shore.phase_name() == 'walk'
