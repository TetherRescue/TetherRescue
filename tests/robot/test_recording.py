"""기록 후 재생(recording.py): 되돌린 장면이 계산할 때 장면과 같은지."""
import mujoco
import numpy as np
import pytest

from sim import config
from sim.robot.recording import Recording
from sim.world.launch_mission import build_launch_mission
from sim.world.rope_visual import draw_rope

# 발사 구조(발사대·윈치)는 구명환 있는 배(tube)만 있다 → TETHER_ROBOT=no_tube 로 돌리면 건너뛴다 (2026-12-01)
tube_only = pytest.mark.skipif(config.ROBOT_VARIANT != 'tube',
                               reason='발사 구조는 구명환 있는 배(TETHER_ROBOT=tube)만')


def _record(seconds=14.):
    """발사·착수까지 기록하며, 장면마다 계산할 때의 위치·그림을 정답으로 따로 남긴다."""
    mission = build_launch_mission(start=(8., 3.))
    model, data = mission.world.model, mission.world.data
    recording = Recording(model, dict(name='launch'))
    truth = []

    def draw(scene):
        draw_rope(scene, model, data, mission.rope)

    next_frame = 0.
    while data.time < seconds and not mission.failed:
        if data.time >= next_frame:
            next_frame += .1
            recording.capture(data, draw)
            scene = recording._scene
            truth.append(dict(xpos=data.xpos.copy(), site=data.site_xpos.copy(), drawn=scene.ngeom,
                              first=np.array(scene.geoms[0].pos) if scene.ngeom else None,
                              tendon_rgba=model.tendon_rgba.copy()))
        mission.step()
    return mission, recording, truth


@pytest.fixture(scope='module')
def recorded():
    return _record()


@tube_only
def test_replay_restores_positions_and_drawings(recorded, tmp_path):
    mission, recording, truth = recorded
    assert any(t['drawn'] for t in truth), '줄이 한 번도 안 그려졌다 (발사 전에 끝남?)'
    path = tmp_path / 'replay.npz'
    recording.save(path)
    assert Recording.read_meta(path) == dict(name='launch')

    fresh = build_launch_mission(start=(8., 3.))   # 새로 만든 같은 장면에 불러와 되돌린다
    model, data = fresh.world.model, fresh.world.data
    loaded = Recording.load(path, model)
    assert len(loaded) == len(truth)
    scene = mujoco.MjvScene(model, maxgeom=2000)
    for frame, want in enumerate(truth):
        loaded.apply(data, frame)
        np.testing.assert_allclose(data.xpos, want['xpos'], atol=1e-9)
        np.testing.assert_allclose(data.site_xpos, want['site'], atol=1e-9)
        np.testing.assert_array_equal(model.tendon_rgba, want['tendon_rgba'])
        loaded.draw(scene, frame)
        assert scene.ngeom == want['drawn']
        if want['drawn']:
            np.testing.assert_allclose(scene.geoms[0].pos, want['first'], atol=1e-5)


@tube_only
def test_frame_at_picks_last_frame_not_after_time(recorded):
    _, recording, _ = recorded
    times = recording.times
    assert recording.frame_at(-1.) == 0
    assert recording.frame_at(times[3]) == 3
    assert recording.frame_at((times[3] + times[4]) / 2) == 3
    assert recording.frame_at(1e9) == len(recording) - 1


@tube_only
def test_load_rejects_other_model(recorded, tmp_path):
    _, recording, _ = recorded
    path = tmp_path / 'replay.npz'
    recording.save(path)
    other = mujoco.MjModel.from_xml_string('<mujoco><worldbody><body><freejoint/><geom size=".1"/></body></worldbody></mujoco>')
    with pytest.raises(ValueError):
        Recording.load(path, other)


def test_extra_index_follows_frames():
    model = mujoco.MjModel.from_xml_string('<mujoco><worldbody><geom size=".1"/></worldbody></mujoco>')
    data = mujoco.MjData(model)
    recording = Recording(model)
    for frame in range(6):
        if frame % 2 == 0:
            recording.add_extra('text', f't{frame}')
            recording.add_extra('text_frame', frame)
        recording.capture(data)
        data.time += .1
    assert recording.extra_index('text_frame', 0) == 0
    assert recording.extra_index('text_frame', 3) == 1
    assert recording.extra['text'][recording.extra_index('text_frame', 5)] == 't4'
