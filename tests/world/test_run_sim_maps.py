"""최종 실행이 맵 둘과 파도·물때·날씨 설정을 따로 여는지 확인한다."""
import argparse
import signal

import numpy as np
import pytest

mujoco = pytest.importorskip('mujoco')

from sim.run_sim import (BOAT_SPEED_MAX, GPS_MODES, MAPS, WAVE_HEIGHT_MAX, WAVE_HEIGHT_ON, WAVE_HEIGHT_ON_HANAGAE, SceneSetup,
                         _build_panel, _request_stop, _scene, apply_controls, open_session, wave_height_on)


def _args():
    return argparse.Namespace(launch_delay=.05, victim_range=30.)


def test_ctrl_c_kills_the_process_instead_of_waiting_on_the_viewer_lock():
    from sim.run_sim import _arm_interrupt
    previous = {name: signal.getsignal(getattr(signal, name))
                for name in ('SIGINT', 'SIGTERM', 'SIGTSTP')}
    try:
        _arm_interrupt()
        assert signal.getsignal(signal.SIGINT) is signal.SIG_DFL
        assert signal.getsignal(signal.SIGTSTP) is signal.SIG_IGN
    finally:
        for name, handler in previous.items():
            signal.signal(getattr(signal, name), handler)


def test_terminal_stop_marks_quit_without_closing_under_the_lock():
    closed = []

    class Viewer:
        def close(self):
            closed.append(True)

    state = {'quit': False, 'viewer': Viewer()}
    _request_stop(state, signal.SIGTSTP, None)
    assert state['quit'] is True
    assert closed == []


def test_settings_panel_explains_choices_and_hides_wolmido_extras():
    tk = pytest.importorskip('tkinter')
    try:
        root = tk.Tk()
    except tk.TclError:
        pytest.skip('display 없음')
    root.withdraw()

    def packed(frame):
        try:
            frame.pack_info()
        except tk.TclError:
            return False
        return True

    def walk(widget):
        yield widget
        for child in widget.winfo_children():
            yield from walk(child)

    try:
        state = {'setup': SceneSetup('hanagae', waves=False)}
        _build_panel(root, state)
        assert all(not packed(frame) for frame in state['extra'])

        def text_of(widget):
            try:
                return widget.cget('text')
            except tk.TclError:
                return ''

        buttons = [widget for widget in walk(root) if isinstance(widget, tk.Button)]
        name = next(widget for widget in buttons if text_of(widget) == '하나개')
        assert name.cget('image')
        assert all(widget.bind('<Enter>') for widget in buttons if text_of(widget) in ('하나개', '월미도', '잔잔', '출렁임'))
        root.deiconify()
        root.update()

        def tips():
            return [child for child in name.winfo_children() if isinstance(child, tk.Toplevel)]

        def pump(seconds):
            import time
            end = time.monotonic() + seconds
            while time.monotonic() < end:
                root.update()
                time.sleep(0.05)

        name.event_generate('<Enter>')
        name.event_generate('<Leave>')
        pump(1.2)
        assert tips() == []
        name.unbind('<Leave>')
        name.event_generate('<Enter>')
        root.update()
        assert tips() == []
        # 정해진 시간(1.15 s)만 기다리면 전체 pytest 부하가 클 때 가끔 안 떠서 실패했다 → 뜰 때까지 최대 5 초 (2026-12-10)
        import time
        deadline = time.monotonic() + 5.0
        while not tips() and time.monotonic() < deadline:
            pump(0.05)
        assert tips()
        assert '모래' in tips()[0].winfo_children()[0].cget('text')
        next(widget for widget in buttons if text_of(widget) == 'Pause').invoke()
        assert state['paused'] is True
        scales = [widget for widget in walk(root) if isinstance(widget, tk.Scale)]
        assert len(scales) == 4   # 파도 높이·배 속도·바람 세기·바람 방향
        assert state['wave_height'] == 0.0
        # 출렁임을 고르면 파도 높이 슬라이더가 올라가고, 창은 다시 열지 않는다
        next(widget for widget in buttons if text_of(widget) == '출렁임').invoke()
        assert state['setup'].waves is True
        assert state['wave_height'] == pytest.approx(wave_height_on('hanagae'))
        assert _scene(state['setup']) == _scene(SceneSetup('hanagae', waves=False))
        # 슬라이더를 0으로 내리면 잔잔으로 돌아간다
        scales[0].set(0.0)
        root.update()
        assert state['setup'].waves is False
        next(widget for widget in buttons if text_of(widget) == '월미도').invoke()
        scales[0].set(0.4)
        scales[1].set(BOAT_SPEED_MAX)
        root.update()
        assert state['wave_height'] == pytest.approx(0.4)
        assert state['setup'].waves is True
        assert state['boat_speed'] == pytest.approx(BOAT_SPEED_MAX)
        next(widget for widget in buttons if text_of(widget) == '비').invoke()
        assert state['weather'] == 'rain'
        # 재생 배속: 기본 x1, 버튼으로 바꾼다 (창은 다시 열지 않는다)
        assert state['play_speed'] == 1
        next(widget for widget in buttons if text_of(widget) == 'x4').invoke()
        assert state['play_speed'] == 4
        # 카메라 화면은 하나: 기본 추적 카메라, 버튼으로 앞 카메라
        assert state['camera_view'] == 'track'
        next(widget for widget in buttons if text_of(widget) == '앞 카메라').invoke()
        assert state['camera_view'] == 'bow'
        assert all(packed(frame) for frame in state['extra'])
        assert state['setup'].map == 'wolmido'
    finally:
        root.destroy()


def _surface_range(session):
    """화면에 그릴 수면 높이의 (최저, 최고) [m]. 하나개는 배 주변 메시, 월미도는 높이맵."""
    model, data = session.world.model, session.world.data
    if session.setup.map == 'hanagae':
        water = session.sortie.water
        water.update_surface_visual(model, data)
        # 배 주변 0.5 m 패치 중 바다 부분 (해변 띠는 해변 물결 메시가 그리고 패치는 그 아래 모래 높이로 숨는다)
        sea = water.patch_xy[0] < water.beach.x0
        z = water.patch_z[sea]
    else:
        from sim.world.wave_visual import WaveSurface
        wave = next(part for part in session.world.parts if isinstance(part, WaveSurface))
        wave.update(model, data.time)
        start = model.hfield_adr[wave.hfield_id]
        cells = model.hfield_data[start:start + wave.count ** 2]
        assert ((cells > 0) & (cells < 1)).mean() > .99, '높이맵 범위를 넘어 물결이 잘렸다'
        z = cells * model.hfield_size[wave.hfield_id][2] + data.geom_xpos[model.geom(wave.NAME).id][2]
    return float(z.min()), float(z.max())


def test_wave_height_and_boat_speed_change_the_running_scene():
    from sim.water.sea import Sea
    session = open_session(SceneSetup('hanagae', waves=False), _args())
    assert session.sortie.water.waves == ()
    apply_controls(session, {'wave_height': 0.4, 'boat_speed': 2.0, 'weather': 'rain'})
    sea = session.sortie.water.waves
    assert isinstance(sea, Sea)
    # 하나개 슬라이더 = 유의파고 Hs = 4 x 수면 표준편차 = 4 sqrt(Σ a² / 2)
    amps = sea.groups[0][1]
    assert 4 * np.sqrt(0.5 * np.sum(amps ** 2)) == pytest.approx(0.4)
    assert session.sortie.settings.approach.max_speed == pytest.approx(2.0)
    assert session._weather_box.name == 'rain'
    assert session.setup.waves is False
    apply_controls(session, {'wave_height': 0.0, 'boat_speed': 1.5, 'weather': 'clear'})
    assert session.sortie.water.waves == ()


def test_waves_on_default_is_hs_1_on_both_maps():
    assert wave_height_on('hanagae') == pytest.approx(WAVE_HEIGHT_ON_HANAGAE) == pytest.approx(1.0)
    assert wave_height_on('wolmido') == pytest.approx(WAVE_HEIGHT_ON) == pytest.approx(1.0)
    from sim.world.coast_map import HANAGAE_HS
    session = open_session(SceneSetup('hanagae', waves=True), _args())
    sea = session.sortie.water.waves
    assert sea.kind == 'irregular' and sea.hs == pytest.approx(HANAGAE_HS)
    assert 4 * np.sqrt(0.5 * np.sum(sea.groups[0][1] ** 2)) == pytest.approx(WAVE_HEIGHT_ON_HANAGAE)


def test_boat_speed_slider_tops_at_10_mps_and_uses_full_thrust():
    from sim import config
    from sim.run_sim import BOAT_SPEED_DEFAULT
    assert BOAT_SPEED_MAX == pytest.approx(10.0)
    assert BOAT_SPEED_DEFAULT == pytest.approx(15 / 3.6, abs=.01)
    session = open_session(SceneSetup('hanagae', waves=False), _args())
    apply_controls(session, {'wave_height': 0.0, 'boat_speed': 25.0, 'weather': 'clear'})
    approach = session.sortie.settings.approach
    assert approach.max_speed == pytest.approx(BOAT_SPEED_MAX)
    assert approach.max_force == pytest.approx(2 * config.Thruster.MAX_FORWARD)


def test_wolmido_boat_speed_only_changes_the_tow():
    session = open_session(SceneSetup('wolmido', waves=False, skip_launch=True), _args())
    mission = session.mission
    for _ in range(50):
        session.step()
    before = mission.controller.settings.max_speed
    apply_controls(session, {'wave_height': 0.0, 'boat_speed': BOAT_SPEED_MAX, 'weather': 'clear'})
    assert mission.settings.tow_speed == pytest.approx(BOAT_SPEED_MAX)
    assert mission.controller.settings.max_speed == pytest.approx(before)


@pytest.mark.parametrize('name', MAPS)
@pytest.mark.parametrize('waves', [False, True])
def test_wave_slider_moves_the_drawn_surface_on_every_map(name, waves):
    """잔잔으로 시작해도 슬라이더를 올리면 화면 수면이 출렁인다. 최대 높이에서도 물결이 잘리지 않는다."""
    session = open_session(SceneSetup(name, waves=waves, skip_launch=True), _args())
    low, high = _surface_range(session)
    if waves:
        assert high - low > WAVE_HEIGHT_ON
    else:
        assert high - low == pytest.approx(0.0, abs=1e-6)
    for meters in (.6, WAVE_HEIGHT_MAX):
        apply_controls(session, {'wave_height': meters, 'boat_speed': 1.5, 'weather': 'clear'})
        before = _surface_range(session)
        for _ in range(25):
            session.step()
        after = _surface_range(session)
        # 두 맵 모두 슬라이더 = 유의파고 Hs (불규칙 파도). 월미도 100 m 높이맵의 마루~골 폭은 그보다 크다.
        # 하나개: 배가 해안 앞 20 m 라 해안 감쇠도 받는다 → 절반 이상
        assert after[1] - after[0] > (meters / 2 if name == 'hanagae' else meters)
        assert after != pytest.approx(before)


def test_wolmido_sea_keeps_moving_after_the_mission_ends():
    """구조가 끝나도(완료·실패) 시간이 흘러 파도가 계속 출렁인다. 배는 명령 0."""
    session = open_session(SceneSetup('wolmido', waves=True, skip_launch=True), _args())
    from sim.world.hold_mission import HoldStage
    session.mission.stage = HoldStage.COMPLETE
    before_t, before = float(session.world.data.time), _surface_range(session)
    for _ in range(25):
        assert session.step()
    assert session.world.data.time > before_t
    assert _surface_range(session) != pytest.approx(before)


def test_wolmido_uses_the_irregular_sea_with_hs_on_the_slider():
    """월미도도 하나개와 같은 불규칙 파도 (미현 님 Sea). 부력과 화면이 같은 바다를 쓰고, 슬라이더 값 = 유의파고."""
    from sim.water.water import Water
    from sim.world.wave_visual import WaveSurface
    session = open_session(SceneSetup('wolmido', waves=True, skip_launch=True), _args())
    water = next(part for part in session.world.parts if isinstance(part, Water))
    wave = next(part for part in session.world.parts if isinstance(part, WaveSurface))
    assert water.waves is wave.waves and water.waves.kind == 'irregular'
    assert 4 * np.sqrt(0.5 * np.sum(water.waves.groups[0][1] ** 2)) == pytest.approx(WAVE_HEIGHT_ON)


def test_two_maps_and_wolmido_settings_are_separate():
    assert MAPS == ('hanagae', 'wolmido')
    hanagae = open_session(SceneSetup('hanagae', waves=False), _args())
    assert hanagae.step() is False
    assert np.isfinite(hanagae.world.data.qpos).all()
    wolmido = open_session(SceneSetup('wolmido', waves=True, tide='low', weather='rain'), _args())
    assert wolmido.world.model.geom('wolmido_wall').id >= 0
    assert wolmido.sky.name == 'rain'
    assert wolmido.step() is False
    assert np.isfinite(wolmido.world.data.qpos).all()

def test_inset_merges_touching_rock_boxes_and_keeps_nearest_distance():
    from sim.run_sim import _draw_box, _merge_boxes
    boxes = [((10, 20, 10, 20), 30.), ((15, 25, 22, 30), 25.), ((100, 110, 200, 210), 50.)]
    merged = sorted(_merge_boxes(boxes), key=lambda item: item[1])
    assert merged == [((10, 25, 10, 30), 25.), ((100, 110, 200, 210), 50.)]
    image = np.zeros((40, 40, 3), np.uint8)
    _draw_box(image, 5, 30, 5, 30, (255, 0, 0))
    assert (image[4, 10] == (255, 0, 0)).all() and (image[15, 15] == 0).all()   # 테두리만 칠한다


def test_wave_scaling_keeps_steepness_above_base():
    """2026-12-09: 높이를 키우면 파장도 같은 배율 → 파고/파장 유지. 줄일 때는 파장 그대로."""
    from sim.run_sim import scale_wave_components
    base = ((.2, 12., 0., 0.), (.1, 5., .4, 1.3))
    big = scale_wave_components(base, 5.)
    assert [c[0] for c in big] == pytest.approx([1., .5])
    assert [c[1] for c in big] == pytest.approx([60., 25.])
    assert big[0][0] / big[0][1] == pytest.approx(base[0][0] / base[0][1])
    small = scale_wave_components(base, .5)
    assert [c[1] for c in small] == pytest.approx([12., 5.])


def test_gps_is_marked_automatically_unless_the_gui_asks_for_a_report_or_clicks():
    """--viewer·--headless·결과 대시보드는 익수자 좌표를 자동으로 쓴다 (GUI 만 'report'·'manual')."""
    setup = SceneSetup('hanagae', waves=False)
    assert open_session(setup, _args()).sortie.settings.gps_mode == 'auto'
    for mode in GPS_MODES:
        assert open_session(setup, _args(), gps_mode=mode).sortie.settings.gps_mode == mode
    wolmido = SceneSetup('wolmido', waves=False)
    automatic = open_session(wolmido, _args())   # 월미도 'auto' 는 예전처럼 바로 구조한다 (측정 기준 유지)
    assert automatic.sortie is None and automatic.mission is not None
    for mode in GPS_MODES:
        assert open_session(wolmido, _args(), gps_mode=mode).sortie.settings.gps_mode == mode


def test_report_seed_reaches_the_scene():
    for name in MAPS:
        args = argparse.Namespace(launch_delay=.05, victim_range=30., report_seed=11)
        assert open_session(SceneSetup(name), args, gps_mode='report').sortie.settings.report.seed == 11
        assert open_session(SceneSetup(name), _args(), gps_mode='report').sortie.settings.report.seed is None


@pytest.mark.parametrize('gps_choice', [True, False])
def test_only_the_gui_panel_lets_you_choose_how_the_position_is_given(gps_choice):
    tk = pytest.importorskip('tkinter')
    try:
        root = tk.Tk()
    except tk.TclError:
        pytest.skip('display 없음')
    try:
        root.withdraw()
        state = {'setup': SceneSetup('hanagae'), 'quit': False, 'root': root}
        _build_panel(root, state, gps_choice=gps_choice)
        found = []

        def walk(widget):
            if isinstance(widget, tk.Button) and '직접 찍기' in widget.cget('text'):
                found.append(widget)
            for child in widget.winfo_children():
                walk(child)

        walk(root)
        assert len(found) == gps_choice and state['setup'].gps == 'report'
        if gps_choice:
            found[0].invoke()
            assert state['setup'].gps == 'manual'
            assert _scene(state['setup']) != _scene(SceneSetup('hanagae'))   # 바꾸면 장면을 다시 연다
    finally:
        root.destroy()


def test_failed_search_is_named_on_the_status_text_monitor_and_dashboard():
    """익수자를 못 찾고 끝나면 상태 글자·모니터·결과 대시보드에 단계 이름과 이유가 나온다."""
    from sim.world.monitor import STAGE_TEXT
    from sim.world.results_dashboard import _Scene
    from sim.world.sortie import SortieStage
    from sim.world.watchdog import Failure, FailureCode
    session = open_session(SceneSetup('hanagae', waves=False), _args())
    sortie = session.sortie
    sortie.stage = SortieStage.SEARCH
    assert 'searching' in session.lines() and STAGE_TEXT['SEARCH'] == '수색'
    sortie.stage = SortieStage.FAILED
    sortie.failure = Failure(FailureCode.STAGE_TIMEOUT, 'SEARCH', 50., '익수자를 찾지 못했습니다')
    assert 'person not found' in session.lines()
    scene = _Scene.__new__(_Scene)
    scene.session = session
    assert scene.outcome() == ('FAILED', 'STAGE_TIMEOUT: 익수자를 찾지 못했습니다')
