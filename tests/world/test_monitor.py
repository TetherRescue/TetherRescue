"""모니터링 화면 데이터 (sim/world/monitor.py). 창은 띄우지 않는다."""

import pytest

from sim.robot.distress import DANGER, NORMAL, WATCH, bathers_track
from sim.world.bathers import LAYOUT
from sim.world.monitor import HanagaeSource, PeopleWatch


def test_people_watch_logs_level_change_and_sorts_risky_first():
    floater = next(b['index'] for b in LAYOUT if b['kind'] == 'float')
    swimmer = next(b['index'] for b in LAYOUT if b['kind'] == 'crawl')
    tracks = {name: {round(o.time, 3): o for o in bathers_track(index, 20.)}
              for name, index in (('float', floater), ('crawl', swimmer))}
    watch = PeopleWatch({name: (name, lambda t, n=name: tracks[n][round(t, 3)], False) for name in tracks})
    for t in sorted(tracks['float']):
        watch.update(t)
    rows = watch.states()
    assert [r.id for r in rows] == ['float', 'crawl']
    assert rows[0].level == WATCH and rows[0].reason and rows[0].since > 0
    assert rows[1].level == NORMAL
    assert any('float 정상 → 의심' in text for _t, text in watch.events)


def test_hanagae_snapshot_has_boat_victim_and_bathers():
    from sim.world.sortie import RescueSortie

    sortie = RescueSortie(skip_intro=True)
    try:
        source = HanagaeSource(sortie)
        while sortie.world.data.time < 8.:
            sortie.step()
            source.update()
        snap = source.snapshot()
    finally:
        sortie.close()
    victim = next(p for p in snap.people if p.is_victim)
    assert victim.level == DANGER and snap.people[0] is victim
    assert len(snap.people) > 5
    assert snap.gps is not None and snap.boat.speed > 0
    assert snap.stage == '항해'
    assert [text for _t, text in snap.events[:2]] == ['단계: 입수', '단계: 항해']
    assert snap.progress_label == '항해 중' and 0. <= snap.progress <= 1. and snap.progress_value.startswith('목표까지')
    # 항해 중이면 회전대 카메라 영상이 들어온다
    assert snap.camera is not None and snap.camera.ndim == 3 and snap.camera.shape[2] == 3
    for box in snap.camera_boxes:
        u0, v0, u1, v1 = box.box
        assert u0 < u1 and v0 < v1


def test_camera_boxes_project_person_inside_image():
    import numpy as np

    from sim.robot.distress import Observation
    from sim.robot.person_camera import CameraPose
    from sim.world.monitor import camera_boxes

    pose = CameraPose(np.zeros(3), np.array([1., 0, 0]), np.array([0, 0, 1.]), np.array([0, -1., 0]),
                      focal=600., width=640, height=360)
    person = Observation(0., head=np.array([20., 0, .5]), pelvis=np.array([20., 0, 0]),
                         hands=np.array([[20., .3, .3], [20., -.3, .3]]), feet=np.array([[20., .1, -.8], [20., -.1, -.8]]),
                         face_up=0., surface=0.)
    behind = Observation(0., head=np.array([-20., 0, .5]), pelvis=np.array([-20., 0, 0]),
                         hands=np.zeros((2, 3)) - 20, feet=np.zeros((2, 3)) - 20, face_up=0., surface=0.)
    watch = PeopleWatch({'a': ('A', None, False), 'b': ('B', None, False)})
    watch.last_observation = {'a': person, 'b': behind}
    boxes = camera_boxes(pose, watch)
    assert [b.label for b in boxes] == ['A']
    u0, v0, u1, v1 = boxes[0].box
    assert u0 < 320 < u1 and v0 < 180 < v1 and boxes[0].distance == 20.


def test_wolmido_snapshot_has_boat_victim_camera_and_stage_events():
    from sim.world.monitor import WolmidoSource
    from sim.world.shore_call import ShoreCall
    from sim.world.view_wolmido import build_wolmido

    mission, _map = build_wolmido('calm', struggle=True)
    shore = next(part for part in mission.world.parts if isinstance(part, ShoreCall))
    WolmidoSource.skip_intro(mission, shore)
    source = WolmidoSource(mission, shore=shore)
    try:
        approach = None
        while mission.world.data.time < 36. and not mission.failed and not mission.arrived:
            mission.step()
            source.update()
            if approach is None and mission.world.data.time > 12.:
                approach = source.snapshot()   # 접근 중
        snap = source.snapshot()               # 견인 중
    finally:
        source.close()
    assert snap.map == 'wolmido' and snap.boat.speed > 0
    assert [p.label for p in snap.people] == ['익수자'] and snap.people[0].is_victim
    assert snap.people[0].level == DANGER           # 허우적대는 익수자
    assert snap.camera is not None and snap.camera.ndim == 3
    assert snap.events and snap.events[0][1].startswith('단계:')
    assert approach.progress is None and approach.progress_value.startswith('사람까지')         # 접근 중에는 막대 없이 거리
    assert snap.progress_label == '견인 중' and 0. < snap.progress < 1., (snap.progress_label, snap.progress)
    assert dict(snap.environment) == {'물때': '만조', '날씨': '맑음', '파도': '잔잔'}


def _window_snapshot(time, levels, *, camera=True):
    import numpy as np

    from sim.world.monitor import BoatState, CameraBox, PersonState, Snapshot

    people = [PersonState(f'p{i}', '익수자' if i == 0 else f'물놀이 {i}', (-60. + 3 * i, 5. - i), level,
                          {DANGER: '허우적 (선 자세·제자리·팔 빠름)', WATCH: '얼굴 위로 16초 가만히 뜸'}.get(level, ''), time - 5. - i,
                          is_victim=i == 0)
              for i, level in enumerate(levels)]
    boxes = [CameraBox((300, 160, 330, 220), '익수자', DANGER, 5.), CameraBox((10, 5, 60, 40), '물놀이 3', WATCH, 120.)]
    return Snapshot(time=time, map='hanagae', stage='견인', boat=BoatState((-30., 3.), .3, 2.5), people=people, gps=(-60., 0.),
                    events=[(float(7 * i), '익수자 정상 → 익수 — 허우적 (선 자세·제자리·팔 빠름)') for i in range(9)],
                    camera=np.zeros((360, 640, 3), np.uint8) if camera else None, camera_boxes=boxes if camera else [],
                    camera_note='카메라는 항해를 시작하면 켜집니다',
                    progress=.37 if camera else None, progress_label='견인 중' if camera else '사람 접근',
                    progress_value='12.3 / 33.6 m' if camera else '사람까지 36 m',
                    environment=[('물때', '만조'), ('날씨', '안개'), ('파도', '진폭 0.20 m')])


@pytest.mark.parametrize('levels, camera', [([DANGER, WATCH, WATCH] + [NORMAL] * 13, True), ([NORMAL] * 4, False), ([DANGER], True)])
def test_monitor_window_draws_without_text_overflowing(levels, camera):
    """창을 눈으로 못 볼 때를 위한 검사: 모든 글자·그림이 캔버스와 사람 카드 안에 들어가는지 (깜박임 두 번 포함)."""
    import tkinter as tk

    from sim.world.monitor import MonitorWindow

    try:
        root = tk.Tk()
    except tk.TclError:
        pytest.skip('화면이 없는 환경')
    root.withdraw()
    try:
        window = MonitorWindow(root)
        for now in (83.2, 83.7):
            window.show(_window_snapshot(now, levels, camera=camera))
            window.win.update()
            assert window.layout_problems() == []
        assert len(window.canvas.find_all()) > 40
    finally:
        root.destroy()


def test_phase_color_and_event_color_pick_by_keyword():
    from sim.world.monitor import event_color, phase_color

    assert phase_color('구조 실패 (STAGE_TIMEOUT)') != phase_color('구조 완료') != phase_color('견인')
    assert phase_color('접근') == phase_color('항해') and phase_color('견인') == phase_color('잡기 대기')
    assert event_color('익수자 정상 → 익수') == event_color('익수자 실패') and event_color('단계: 접근') != event_color('익수')


def test_control_bar_click_selects_map_and_env():
    """선택 줄: 월미도에서만 환경 버튼이 눌리고, 누르면 on_select(맵, 환경) 가 불린다."""
    import tkinter as tk

    from sim.world.monitor import ControlBar

    try:
        root = tk.Tk()
    except tk.TclError:
        pytest.skip('화면이 없는 환경')
    root.withdraw()
    try:
        picked = []
        bar = ControlBar(root, lambda m, e, w: picked.append((m, e, w)))

        def click(action):
            x0, y0, x1, y1 = next(r for r, a in bar._hits if a == action)
            bar._click(type('E', (), {'x': (x0 + x1) // 2, 'y': (y0 + y1) // 2})())
            bar.draw()

        assert not any(a[0] in ('env', 'weather') for _r, a in bar._hits)    # 하나개에서는 환경 버튼이 없다
        click(('map', 'wolmido'))
        click(('env', 'waves'))
        click(('env', 'waves'))                                  # 같은 것을 또 눌러도 다시 부르지 않는다
        click(('weather', 'fog'))
        click(('map', 'hanagae'))
        assert picked == [('wolmido', 'calm', 'clear'), ('wolmido', 'waves', 'clear'), ('wolmido', 'waves', 'fog'),
                          ('hanagae', 'waves', 'fog')]
    finally:
        root.destroy()


def test_demo_scenarios_and_summary_fit_window():
    """시연 모드: 시나리오 6개 순서와 결과표가 창 안에 들어간다."""
    import tkinter as tk

    from sim.world.monitor import DEMO_SCENARIOS, MonitorWindow

    assert [(m, e, w) for _t, m, e, w in DEMO_SCENARIOS] == [
        ('wolmido', 'calm', 'clear'), ('wolmido', 'waves', 'clear'), ('wolmido', 'low_tide', 'clear'),
        ('wolmido', 'calm', 'rain'), ('wolmido', 'calm', 'fog'), ('hanagae', 'calm', 'clear')]
    try:
        root = tk.Tk()
    except tk.TclError:
        pytest.skip('화면이 없는 환경')
    root.withdraw()
    try:
        window = MonitorWindow(root, on_select=lambda *a: None)
        window.bar.set_title('시나리오 1/6  ·  ' + DEMO_SCENARIOS[0][0])
        rows = [(t, '완료' if i % 2 else '시간 초과', bool(i % 2), 100. + i, '34.6 / 33.6 m') for i, (t, *_r) in enumerate(DEMO_SCENARIOS)]
        window.show_summary(rows)
        window.win.update()
        assert window.layout_problems() == [] and len(window.canvas.find_all()) > 30
    finally:
        root.destroy()


def test_session_waits_for_start_then_victim_struggles():
    """시작 전에는 익수자가 가만히 있고(정상) 배도 안 움직인다. start() 뒤에 허우적대고 익수로 판정된다."""
    import numpy as np

    from sim.robot.distress import DANGER, NORMAL
    from sim.world.monitor import Session

    session = Session('wolmido', 'calm', True, 'clear', wait=True)
    try:
        boat0 = session.source.world.data.xpos[session.source.mission.robot.body_id].copy()
        while session.data.time < 6.:
            session.step()
            session.source.update()
        snap = session.snapshot()
        assert snap.stage == '시작 대기' and snap.time == 0. and snap.events == []
        assert [p.level for p in snap.people] == [NORMAL]
        assert np.linalg.norm(session.source.world.data.xpos[session.source.mission.robot.body_id] - boat0) < 1.
        session.start()
        while session.data.time < session.t0 + 20. and session.snapshot().people[0].level != DANGER:
            session.step()
            session.source.update()
        snap = session.snapshot()
        assert snap.people[0].level == DANGER and 0. < snap.time <= 20.
        assert snap.events[0][1] == '단계: 접근'
    finally:
        session.close()
