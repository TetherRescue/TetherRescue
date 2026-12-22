"""전체 시뮬레이션 GUI (sim.world.sim_gui, 2026-12-10 가영): MuJoCo 창 없이 3D 화면을 창 안에 그린다."""
import argparse
import time

import numpy as np
import pytest

mujoco = pytest.importorskip('mujoco')

from sim import run_sim
from sim.world import sim_gui

_XML = """<mujoco><worldbody><light pos="0 0 3"/><geom type="plane" size="5 5 .1" rgba=".5 .5 .5 1"/>
<body pos="0 0 1"><freejoint/><geom type="box" size=".2 .2 .2" rgba="1 0 0 1"/></body></worldbody></mujoco>"""


def _model():
    model = mujoco.MjModel.from_xml_string(_XML)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    return model, data


def _green_sphere(scene, pos, radius=.5):
    mujoco.mjv_initGeom(scene.geoms[scene.ngeom], mujoco.mjtGeom.mjGEOM_SPHERE, np.array([radius, 0, 0]),
                        np.asarray(pos, float), np.eye(3).ravel(), np.array([0, 1, 0, 1], np.float32))
    scene.ngeom += 1


def _look(screen):
    screen.cam.lookat[:] = (0, 0, .5)
    screen.cam.distance, screen.cam.azimuth, screen.cam.elevation = 6., 90., -25.


def test_copy_geoms_appends_decorations_and_stops_when_full():
    model, _data = _model()
    source, target = mujoco.MjvScene(model, maxgeom=5), mujoco.MjvScene(model, maxgeom=3)
    for x in range(4):
        _green_sphere(source, (x, 0, 0))
    target.ngeom = 1
    assert sim_gui._copy_geoms(source, target) == 2   # 빈 자리 2개만
    assert target.ngeom == 3
    np.testing.assert_allclose(target.geoms[1].pos, (0, 0, 0))
    np.testing.assert_allclose(target.geoms[2].pos, (1, 0, 0))
    assert target.geoms[2].type == mujoco.mjtGeom.mjGEOM_SPHERE
    np.testing.assert_allclose(target.geoms[2].rgba, (0, 1, 0, 1))


def test_geom_fields_cover_every_mjvgeom_field():
    # 빠진 필드는 렌더 장면에 예전 값으로 남는다 (2026-12-11: texid 가 빠져 mjr_render segfault)
    fields = {name for name in dir(mujoco.MjvGeom) if not name.startswith('_')}
    assert fields == set(sim_gui._GEOM_FIELDS)


def test_copy_geoms_overwrites_stale_texture_of_the_target_slot():
    model, _data = _model()
    source, target = mujoco.MjvScene(model, maxgeom=2), mujoco.MjvScene(model, maxgeom=2)
    _green_sphere(source, (0, 0, 0))   # mjv_initGeom: 텍스처 없음 (texid -1)
    stale = target.geoms[0]
    stale.texid, stale.texuniform, stale.texrepeat[:] = 385283830, 1, (7, 7)   # 그 칸에 남아 있던 쓰레기 값
    sim_gui._copy_geoms(source, target)
    copied = target.geoms[0]
    assert copied.texid == source.geoms[0].texid == -1
    assert copied.texuniform == source.geoms[0].texuniform
    np.testing.assert_allclose(copied.texrepeat, source.geoms[0].texrepeat)


def test_render_thread_draws_model_and_decorations_from_a_snapshot():
    model, data = _model()
    screen = sim_gui._Screen(model)
    _look(screen)
    _green_sphere(screen.user_scn, (1.2, 0, .5))
    view = sim_gui.RenderThread(model)
    try:
        assert view.idle() and view.frame == 0
        view.submit(data, screen)
        data.qpos[:3] = (50, 50, 50)   # 넘긴 뒤 물리가 바뀌어도 넘길 때의 사본으로 그린다
        deadline = time.monotonic() + 30
        while not view.idle() and time.monotonic() < deadline:
            time.sleep(.01)
        assert view.error is None and view.frame == 1
        image = view.image
        assert image.shape == (sim_gui.VIEW_HEIGHT, sim_gui.VIEW_WIDTH, 3)
        red = (image[..., 0] > 150) & (image[..., 1] < 80) & (image[..., 2] < 80)
        green = (image[..., 1] > 150) & (image[..., 0] < 80)
        assert red.sum() > 100 and green.sum() > 100   # 상자(모델) + 공(장식)
    finally:
        view.close()
    assert not view.thread.is_alive()


def test_pick_returns_the_surface_point_under_the_mouse():
    model, data = _model()
    screen = sim_gui._Screen(model)
    _look(screen)
    screen.cam.lookat[:] = (0, 0, 1)   # 화면 가운데 = 상자 가운데 → 카메라 쪽 상자 면
    scene = mujoco.MjvScene(model, maxgeom=100)
    point = sim_gui.pick(model, data, screen.cam, scene, sim_gui.VIEW_WIDTH / 2, sim_gui.VIEW_HEIGHT / 2)
    assert point is not None
    assert point[1] == pytest.approx(-.2, abs=.01) and abs(point[0]) < .01 and .8 < point[2] < 1.2
    # 화면 아래쪽 = 상자 앞 바닥
    floor = sim_gui.pick(model, data, screen.cam, scene, sim_gui.VIEW_WIDTH / 2, sim_gui.VIEW_HEIGHT - 5)
    assert floor is not None and floor[2] == pytest.approx(0, abs=1e-6)
    screen.cam.elevation = 30.   # 아래에서 올려다보면 하늘 → 아무것도 없음
    screen.cam.lookat[:] = (0, 0, 20)
    assert sim_gui.pick(model, data, screen.cam, scene, sim_gui.VIEW_WIDTH / 2, 5) is None


def test_window_runs_the_wolmido_scene_and_reacts_to_controls():
    tk = pytest.importorskip('tkinter')
    try:
        root = tk.Tk()
    except tk.TclError:
        pytest.skip('display 없음')
    setup = run_sim.SceneSetup('wolmido')
    state = {'setup': setup, 'quit': False}
    try:
        window = sim_gui.SimWindow(root, state)
        session = run_sim.open_session(setup, argparse.Namespace(launch_delay=3., victim_range=200.))
        start = time.monotonic()
        seen = {}

        def script():
            elapsed = time.monotonic() - start
            if window.screen is not None and 'drag' not in seen:
                seen['distance'] = float(window.screen.cam.distance)
                seen['azimuth'] = float(window.screen.cam.azimuth)
                press, move = type('E', (), {'x': 100, 'y': 100}), type('E', (), {'x': 300, 'y': 100})
                window._press(press, 1)
                window._move(move, 1)
                window.zoom(2)
                seen['drag'] = (float(window.screen.cam.azimuth), float(window.screen.cam.distance))
                state['wave_height'] = .4
            if elapsed > 6 and 'follow' not in seen:
                seen['follow'] = True
                window.follow.set(True)
            if elapsed > 10:
                seen['frames'] = window.view.frame
                seen['status'] = window.status.cget('text')
                seen['lookat'] = window.screen.cam.lookat.copy()
                seen['boat'] = session.world.data.xpos[window.boat].copy()
                seen['people'] = window.monitor.people.get('1.0', 'end')
                seen['events'] = window.monitor.events.get('1.0', 'end')
                seen['progress'] = window.monitor.progress.cget('text')
                state['quit'] = True
            root.after(100, script)

        root.after(100, script)
        assert window.drive(session) is None
        assert window.view is None and window.screen is None   # 장면을 닫았다
        azimuth, distance = seen['drag']
        assert azimuth != pytest.approx(seen['azimuth'])                         # 왼쪽 끌기 = 돌리기
        assert distance == pytest.approx(seen['distance'] / run_sim.ZOOM_STEP ** 2)   # 휠 두 칸 확대
        assert seen['frames'] >= 5
        assert 'WOLMIDO' in seen['status'] and 'wave 0.40 m' in seen['status']   # 슬라이더가 바로 반영
        np.testing.assert_allclose(seen['lookat'][:2], seen['boat'][:2], atol=1.)   # 배 따라가기
        assert session.world.data.time > 1.
        # 구조 모니터링: 월미도는 판정할 사람이 익수자 한 명, 단계 바뀜이 이벤트로 남는다
        assert '사람 1명' in seen['people'] and '익수자' in seen['people'], seen['people']
        assert '단계:' in seen['events'], seen['events']
        assert seen['progress']
        assert window.monitor.source is None   # 장면을 닫으면 판정기도 닫는다
    finally:
        session_close = getattr(getattr(locals().get('session'), 'sortie', None), 'close', None)
        if session_close is not None:
            session_close()
        root.destroy()


def test_scene_change_or_reset_returns_the_setup_to_open_next():
    tk = pytest.importorskip('tkinter')
    try:
        root = tk.Tk()
    except tk.TclError:
        pytest.skip('display 없음')
    setup = run_sim.SceneSetup('wolmido')
    state = {'setup': setup, 'quit': False}
    try:
        window = sim_gui.SimWindow(root, state)
        args = argparse.Namespace(launch_delay=3., victim_range=200.)
        session = run_sim.open_session(setup, args)
        state['reset'] = True
        assert window.drive(session) == setup and state['reset'] is False
        state['setup'] = run_sim.SceneSetup('wolmido', tide='low')
        assert window.drive(session) == state['setup']
    finally:
        root.destroy()


def test_wolmido_judge_runs_without_its_own_camera():
    """GUI 는 카메라 화면이 따로 있어 monitor.WolmidoSource 의 회전대 카메라를 만들지 않는다 (camera=False)."""
    from sim.world import monitor

    session = run_sim.open_session(run_sim.SceneSetup('wolmido'), argparse.Namespace(launch_delay=3., victim_range=200.))
    source = monitor.WolmidoSource(session.mission, shore=session.shore, camera=False)
    try:
        assert source.camera is None and source.feed is None
        for _ in range(500):
            session.step()
            source.update()
        snap = source.snapshot()
        assert snap.camera is None and snap.camera_note == '카메라 없음'
        assert [person.label for person in snap.people] == ['익수자']
    finally:
        source.close()


@pytest.mark.parametrize('argv,expected', [([], 'gui'), (['--viewer'], 'viewer')])
def test_run_sim_opens_the_gui_by_default(monkeypatch, argv, expected):
    opened = []
    monkeypatch.setattr(sim_gui, 'run_gui', lambda setup, args: opened.append(('gui', setup)))
    monkeypatch.setattr(run_sim, 'run_with_panel', lambda setup, args: opened.append(('viewer', setup)))
    monkeypatch.setattr(run_sim, '_flush_and_exit', lambda code: opened.append(('exit', code)))
    monkeypatch.setattr('sys.argv', ['run_sim', '--map', 'wolmido', *argv])
    run_sim.main()
    assert opened == [(expected, run_sim.SceneSetup('wolmido')), ('exit', 0)]


def test_live_panel_keeps_the_old_viewer_window(monkeypatch):
    from sim.world import live_panel

    calls = []
    monkeypatch.setattr(live_panel, 'install', lambda: calls.append('install'))
    monkeypatch.setattr(run_sim, 'main', lambda: calls.append(list(__import__('sys').argv[1:])))
    monkeypatch.setattr('sys.argv', ['live_panel', '--map', 'wolmido'])
    live_panel.main()
    assert calls == ['install', ['--map', 'wolmido', '--viewer']]


def test_wheel_burst_from_one_notch_zooms_once():
    """WSLg 는 휠 한 칸에 이벤트를 여러 개 보낸다: WHEEL_GAP_MS 안의 같은 방향 이벤트는 한 칸 (2026-12-10)."""
    window = sim_gui.SimWindow.__new__(sim_gui.SimWindow)
    window._last_wheel = None
    zooms = []
    window.zoom = zooms.append
    event = lambda ms: type('E', (), {'time': ms})
    for ms in (1000, 1005, 1010, 1020):   # 한 칸에 몰려온 4개
        window._wheel(event(ms), 1)
    window._wheel(event(1025), -1)         # 방향이 바뀌면 바로
    window._wheel(event(1200), -1)         # 충분히 뒤의 다음 칸
    assert zooms == [1, -1, -1]


def test_render_thread_closes_quickly_while_drawing():
    """그리는 중에 close 해도 바로 끝난다 (예전엔 종료 신호를 지워 3초 기다렸다 — 처음부터·맵 바꾸기 때 멈춤)."""
    model = mujoco.MjModel.from_xml_string('<mujoco><worldbody><geom type="sphere" size="1"/></worldbody></mujoco>')
    data = mujoco.MjData(model)
    for _ in range(5):
        view = sim_gui.RenderThread(model)
        view.submit(data, sim_gui._Screen(model))
        started = time.monotonic()
        view.close()
        assert time.monotonic() - started < 1.
        assert not view.thread.is_alive()


def test_main_view_ignores_fov_changed_by_another_camera_meanwhile():
    """사람 카메라가 그리는 동안 model.vis 시야각을 바꿔도 큰 화면은 맡길 때의 시야로 그린다
    (2026-12-10 "가만히 있어도 줌인·줌아웃이 빠르게 반복")."""
    model = mujoco.MjModel.from_xml_string(
        '<mujoco><worldbody><light pos="0 0 5"/><geom type="box" size="1 1 1" rgba="1 0 0 1"/></worldbody></mujoco>')
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    view = sim_gui.MainView(model, 160, 90)
    try:
        screen = sim_gui._Screen(model)
        screen.cam.distance = 6.
        extent = float(model.stat.extent)
        projection = (float(model.vis.global_.fovy), model.vis.map.znear * extent, model.vis.map.zfar * extent)
        before = view.render(data, screen).copy()
        model.vis.global_.fovy = 30.   # person_camera._projection 이 그리는 중
        assert not np.array_equal(view.render(data, screen), before)
        assert np.array_equal(view.render(data, screen, projection=projection), before)
    finally:
        view.close()


def test_wolmido_judge_opens_with_the_irregular_sea():
    """월미도 '출렁임'은 불규칙 바다(Sea) — 판정 창이 사인파 튜플을 가정하면 GUI 가 열리지 않았다 (2026-12-22)."""
    from sim.world import monitor

    session = run_sim.open_session(run_sim.SceneSetup('wolmido', waves=True),
                                   argparse.Namespace(launch_delay=3., victim_range=200.))
    source = monitor.WolmidoSource(session.mission, shore=session.shore, camera=False)
    try:
        assert dict(source.environment)['파도'] == f'유의파고 {run_sim.WAVE_HEIGHT_ON:.2f} m'
    finally:
        source.close()
