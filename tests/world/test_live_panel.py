"""맵 설정 창 + 실시간 그래프 (sim.world.live_panel, 2026-12-08 가영)."""
import argparse

import pytest

from sim.world import live_panel as lp


@pytest.fixture(scope='module')
def session():
    from sim import run_sim

    return run_sim.open_session(run_sim.SceneSetup('wolmido'), argparse.Namespace(launch_delay=3., victim_range=200.))


def _run(session, recorder, state, seconds):
    end = session.world.data.time + seconds
    while session.world.data.time < end:
        session.step()
        recorder.sample(session, state)


def test_recorder_follows_the_controls_and_marks_changes(session):
    recorder = lp.LiveRecorder()
    state = {'wave_height': 0., '_rate': 1.}
    _run(session, recorder, state, 1.)
    assert len(recorder.data['time']) == pytest.approx(1. / lp.SAMPLE_SECONDS, abs=2)
    assert len({len(values) for values in recorder.data.values()}) == 1   # 모든 칸 길이가 같다
    assert not recorder.events
    state['wave_height'] = .3
    state['wind_speed'] = 5.
    _run(session, recorder, state, .5)
    assert recorder.data['wave_height'][-1] == pytest.approx(.3)
    assert recorder.data['wind_speed'][-1] == pytest.approx(5.)
    texts = [text for _, text in recorder.events]
    assert '파도 0.30 m' in texts and '바람 5.0 m/s' in texts
    assert all(-2. < head < 2. for head in recorder.data['head'])


def test_new_session_starts_a_new_graph(session):
    from sim import run_sim

    recorder = lp.LiveRecorder()
    _run(session, recorder, {}, .3)
    other = run_sim.open_session(run_sim.SceneSetup('wolmido'), argparse.Namespace(launch_delay=3., victim_range=200.))
    recorder.sample(other, {})
    assert recorder.session is other and len(recorder.data['time']) == 1


def test_install_wraps_run_sim_without_changing_it(monkeypatch):
    from sim import run_sim

    original_build, original_apply = run_sim._build_panel, run_sim.apply_controls
    monkeypatch.setattr(run_sim, '_live_panel_installed', None, raising=False)
    monkeypatch.setattr(run_sim, '_build_panel', original_build)
    monkeypatch.setattr(run_sim, 'apply_controls', original_apply)
    recorder = lp.install()
    assert run_sim._build_panel is not original_build and run_sim.apply_controls is not original_apply
    assert lp.install() is recorder   # 두 번 감싸지 않는다


def test_panel_gets_graph_and_dashboard_buttons_and_graph_draws(session, monkeypatch):
    import tkinter as tk

    from sim import run_sim

    monkeypatch.setattr(run_sim, '_live_panel_installed', None, raising=False)
    monkeypatch.setattr(run_sim, '_build_panel', run_sim._build_panel)
    monkeypatch.setattr(run_sim, 'apply_controls', run_sim.apply_controls)
    recorder = lp.install()
    root = tk.Tk()
    try:
        state = {'setup': run_sim.SceneSetup('wolmido'), 'quit': False, 'root': root}
        run_sim._build_panel(root, state)
        assert set(state['live_windows']) == {'graph', 'dashboard'}
        assert not any(child.winfo_class() == 'Toplevel' for child in root.winfo_children())   # 따로 뜨는 창 없음
        root.update()
        panel = next(child for child in root.winfo_children() if child.winfo_class() == 'Canvas').winfo_children()[0]
        top = panel.pack_slaves()[0]   # 설정 창 맨 위 줄 = GUI 버튼
        assert top.winfo_y() < 20 and len(top.winfo_children()) == 2
        state['wave_height'] = .2
        end = session.world.data.time + 1.
        while session.world.data.time < end:
            session.step()
            run_sim.apply_controls(session, state)   # 감싼 함수가 기록까지 한다
        assert recorder.data['time'] and recorder.data['wave_height'][-1] == pytest.approx(.2)
        graph = lp.LiveGraph(root, recorder)
        root.update()
        assert len(graph.lines['boat_speed'].get_xdata()) == len(recorder.data['time'])
        assert '파도 0.20 m' in graph.status.get()
        graph.close()
        assert not graph.alive
    finally:
        root.destroy()


def test_wolmido_panel_scrolls_instead_of_cutting_off_the_bottom():
    import tkinter as tk

    from sim import run_sim

    root = tk.Tk()
    try:
        state = {'setup': run_sim.SceneSetup('wolmido'), 'quit': False, 'root': root}
        panel = lp.scroll_panel(root)
        run_sim._build_panel(panel, state)
        root.update()
        assert root.winfo_height() <= root.winfo_screenheight() - 80 + 2
        top, bottom = panel.canvas.yview()
        if panel.winfo_reqheight() > panel.canvas.winfo_height():   # 화면보다 길면 스크롤로 끝까지 내려간다
            assert bottom < 1.
            panel.canvas.yview_moveto(1.)
            root.update()
            assert panel.canvas.yview()[1] == pytest.approx(1.)
        buttons = [w for w in panel.winfo_children() for w in [w, *w.winfo_children()] if isinstance(w, tk.Button)]
        assert buttons   # 설정 창 버튼이 틀 안에 들어갔다
    finally:
        root.destroy()
