"""전체 시뮬레이션 GUI (sim.world.sim_gui, 2026-12-10 가영): MuJoCo 창 없이 3D 화면을 창 안에 그린다."""
import argparse
import time

import numpy as np
import pytest

mujoco = pytest.importorskip('mujoco')

from sim import run_sim
from sim.world import sim_gui
from sim.world.victim_report import VictimReport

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


# ── GPS 찍기 (2026-12-24 미현) ──────────────────────────────
def test_pick_sea_returns_the_water_point_even_when_the_ray_hits_the_seabed():
    """파도 수면 메시를 광선이 지나쳐 바닥에 맞아도, 누른 수면 자리를 돌려준다."""
    model = mujoco.MjModel.from_xml_string("""<mujoco><worldbody>
        <geom type="plane" pos="0 0 -2.2" size="50 50 .1"/><geom type="box" pos="5 0 .5" size=".5 .5 .5"/>
        </worldbody></mujoco>""")   # 수면(z 0)은 없고 바닥만 있다 + 수면 위 상자
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    screen, scene = sim_gui._Screen(model), mujoco.MjvScene(model, maxgeom=100)
    screen.cam.distance, screen.cam.azimuth, screen.cam.elevation = 20., 125., -28.
    middle = sim_gui.VIEW_WIDTH / 2, sim_gui.VIEW_HEIGHT / 2
    screen.cam.lookat[:] = (-3, 2, 0)   # 화면 가운데 = 수면 위 (-3, 2)
    seabed = sim_gui.pick(model, data, screen.cam, scene, *middle)
    assert seabed[2] == pytest.approx(-2.2, abs=1e-6) and np.hypot(*(seabed[:2] - (-3, 2))) > 4.
    np.testing.assert_allclose(sim_gui.pick_sea(model, data, screen.cam, scene, *middle), (-3, 2), atol=.01)
    screen.cam.lookat[:] = (5, 0, 1)   # 수면 위 물체는 맞은 자리 그대로 (상자 윗면 가운데)
    np.testing.assert_allclose(sim_gui.pick_sea(model, data, screen.cam, scene, *middle), (5, 0), atol=.01)
    screen.cam.elevation = 30.   # 하늘
    screen.cam.lookat[:] = (0, 0, 20)
    assert sim_gui.pick_sea(model, data, screen.cam, scene, sim_gui.VIEW_WIDTH / 2, 5) is None


def test_only_a_click_without_drag_marks_gps():
    model, _data = _model()
    window = sim_gui.SimWindow.__new__(sim_gui.SimWindow)
    window.model, window.screen, window.marking = model, sim_gui._Screen(model), True
    _look(window.screen)
    marks = []
    window.mark_gps = lambda x, y: marks.append((x, y))
    at = lambda x, y: type('E', (), {'x': x, 'y': y})
    azimuth = lambda: float(window.screen.cam.azimuth)

    def stroke(button, *points):
        window._press(at(*points[0]), button)
        for point in points[1:]:
            window._move(at(*point), button)
        window._release(button)

    before = azimuth()
    stroke(1, (100, 100), (103, 98))   # 손떨림: 화면은 그대로, 누른 자리를 찍는다
    assert marks == [(100, 100)] and azimuth() == before
    stroke(1, (100, 100), (160, 100), (100, 100))   # 끌었다가 제자리로 와도 끌기
    stroke(3, (100, 100))                           # 오른쪽 버튼
    assert marks == [(100, 100)]
    stroke(1, (100, 100), (160, 100))
    assert marks == [(100, 100)] and azimuth() != before   # 켜 둔 채로도 돌릴 수 있다
    window.marking, before = False, azimuth()
    stroke(1, (100, 100))
    stroke(1, (100, 100), (103, 100))   # 꺼져 있으면 예전처럼 바로 돌아간다
    assert marks == [(100, 100)] and azimuth() != before


@pytest.mark.parametrize('name', run_sim.MAPS)
def test_boat_waits_until_the_victim_is_clicked(name):
    tk = pytest.importorskip('tkinter')
    try:
        root = tk.Tk()
    except tk.TclError:
        pytest.skip('display 없음')
    setup = run_sim.SceneSetup(name, waves=True)
    state = {'setup': setup, 'quit': False, 'wave_height': run_sim.wave_height_on(name)}
    session, seen, failures = None, {}, []
    try:
        window = sim_gui.SimWindow(root, state)
        assert str(window.gps_button.cget('state')) == 'disabled'   # 장면을 열기 전
        session = run_sim.open_session(setup, argparse.Namespace(launch_delay=3., victim_range=60.), gps_mode='manual')
        sortie, data = session.sortie, session.world.data
        middle = sim_gui.VIEW_WIDTH // 2, sim_gui.VIEW_HEIGHT // 2

        clock = [0]   # 이벤트 시각 [ms]. 간격이 짧으면 Tk 가 두 번 누르기(그 자리 보기)로 본다

        def click():
            clock[0] += 1000
            for kind in ('Press', 'Release'):
                window.view_label.event_generate(f'<Button{kind}-1>', x=middle[0], y=middle[1], time=clock[0])

        def look(x, y, z=0., elevation=-28.):
            window.screen.cam.lookat[:] = (x, y, z)
            window.screen.cam.distance, window.screen.cam.elevation = 30., elevation

        def script():
            stage = sortie.stage.value
            if 'waited' not in seen:
                if sortie.waiting_for_gps:
                    assert str(window.gps_button.cget('state')) == 'normal'
                    assert '찍어 주세요' in window.notice.cget('text')
                    look(*data.xpos[sortie.human.body_id, :2])
                    click()   # 버튼을 켜기 전에는 눌러도 찍히지 않는다
                    assert sortie.gps_fix is None
                    window.gps_button.invoke()
                    assert window.marking and '한 번 누르세요' in window.notice.cget('text')
                    look(20., 0., 1.)   # 육지
                    click()
                    assert sortie.gps_fix is None and window.marking and '바다 밖' in window.notice.cget('text')
                    look(0., 0., 60., elevation=40.)   # 하늘
                    click()
                    assert sortie.gps_fix is None and window.marking and '하늘' in window.notice.cget('text')
                    victim = data.xpos[sortie.human.body_id, :2].copy()
                    look(*victim)
                    click()
                    seen['waited'], seen['error'] = True, float(np.hypot(*(sortie.gps_fix - victim)))
                    assert not window.marking and '찍었습니다' in window.notice.cget('text')
            elif stage == 'TRANSIT' and '처음부터' in window.notice.cget('text'):
                assert str(window.gps_button.cget('state')) == 'disabled'   # 출발하면 다시 못 찍는다
                seen['sailed'] = state['quit'] = True

        def tick():
            try:
                script()
            except Exception as error:   # Tk 콜백 안의 실패는 삼켜지므로 모아 두었다가 다시 올린다
                failures.append(error)
                state['quit'] = True
            if time.monotonic() - start > 60:
                state['quit'] = True
            root.after(50, tick)

        start = time.monotonic()
        root.after(50, tick)
        window.drive(session)
        if failures:
            raise failures[0]
        assert seen.get('sailed'), (sortie.stage, seen)
        assert seen['error'] < 1.   # 파도가 있어도 누른 사람 자리
    finally:
        if session is not None:
            session.sortie.close()
        root.destroy()


def test_gps_notice_tells_searching_and_not_found():
    from types import SimpleNamespace
    window = sim_gui.SimWindow.__new__(sim_gui.SimWindow)
    window._gps_error, window.marking = '', False
    report = VictimReport((4., 5.), 3.1, 183.)
    for mode in run_sim.GPS_MODES:
        text = lambda stage, failure=None: window._gps_text(SimpleNamespace(
            settings=SimpleNamespace(gps_mode=mode), report=report, along_report=False,
            gps_fix=(-40., 20.), can_set_gps=False, stage=SimpleNamespace(value=stage), failure=failure))
        assert '둘러보는 중' in text('SEARCH')
        assert '찾지 못했습니다' in text('FAILED', failure=object()) and '처음부터' in text('FAILED', failure=object())
        assert '찾지 못했습니다' not in text('FAILED')   # 구조를 시작한 뒤의 실패는 다른 이유다
    following = SimpleNamespace(settings=SimpleNamespace(gps_mode='report'), report=report, along_report=True,
                                stage=SimpleNamespace(value='SEARCH'), failure=None)
    assert '같은 방향으로 더 나아가며' in window._gps_text(following)


def test_reported_position_is_shown_and_the_click_button_stays_off():
    tk = pytest.importorskip('tkinter')
    try:
        root = tk.Tk()
    except tk.TclError:
        pytest.skip('display 없음')
    session = None
    try:
        window = sim_gui.SimWindow(root, {'setup': run_sim.SceneSetup('hanagae'), 'quit': False})
        session = run_sim.open_session(run_sim.SceneSetup('hanagae'),
                                       argparse.Namespace(launch_delay=3., victim_range=60., report_seed=2), gps_mode='report')
        window.session = session
        window._refresh_gps()
        assert '아직 신고가 없습니다' in window.notice.cget('text')
        session.step()
        window._refresh_gps()
        assert f'신고: 신고자 자리에서 {session.sortie.report.text()}' in window.notice.cget('text')
        assert session.sortie.can_set_gps and str(window.gps_button.cget('state')) == 'disabled'
    finally:
        if session is not None:
            session.sortie.close()
        root.destroy()


@pytest.mark.parametrize('chosen', [None, 'manual'])
def test_gui_opens_scenes_with_a_report_unless_clicking_is_chosen(monkeypatch, chosen):
    tk = pytest.importorskip('tkinter')
    try:
        tk.Tk().destroy()
    except tk.TclError:
        pytest.skip('display 없음')
    opened = []
    session = type('Session', (), {'title': 'HANAGAE'})()
    window = type('Window', (), {'drive': lambda self, _session: None})()
    monkeypatch.setattr(run_sim, 'open_session', lambda setup, args, **options: opened.append(options) or session)
    monkeypatch.setattr(run_sim, '_arm_interrupt', lambda: None)
    monkeypatch.setattr(sim_gui, 'SimWindow', lambda root, state: window)
    setup = run_sim.SceneSetup('hanagae') if chosen is None else run_sim.SceneSetup('hanagae', gps=chosen)
    sim_gui.run_gui(setup, argparse.Namespace())
    assert opened == [{'gps_mode': chosen or 'report'}]
