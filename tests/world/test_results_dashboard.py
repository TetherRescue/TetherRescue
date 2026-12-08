"""잡기 구조 결과 대시보드 (담당: 가영, 2026-12-07)."""
import os

import pytest

mujoco = pytest.importorskip('mujoco')

from sim.world import results_dashboard as rd


@pytest.fixture(scope='module')
def result():
    return rd.run_scenario(rd.RunSpec('기본'))


def test_run_spec_rejects_unknown_waves_and_pose():
    with pytest.raises(ValueError):
        rd.RunSpec('x', waves='storm')
    with pytest.raises(ValueError):
        rd.RunSpec('x', after_grab='lay_back')


def test_default_scenario_completes_with_a_steady_tow(result):
    assert result.result == 'COMPLETE', result.failure
    assert 0 < result.grab_time < result.total_time
    # 동경 12-07 측정: prone(홈 안까지 헤엄쳐 와 잡기) 정속 견인 1.00 m/s (목표 1.2)
    assert result.steady_speed > .8
    assert 0 < result.tow_speed <= result.steady_speed
    assert result.min_head > -.05
    series = result.series
    assert len({len(v) for v in series.values()}) == 1
    assert series['time'] == sorted(series['time'])


def test_results_round_trip_through_json(result, tmp_path):
    path = rd.save_results([result], str(tmp_path / 'runs.json'))
    loaded = rd.load_results(path)
    assert len(loaded) == 1
    assert loaded[0].steady_speed == result.steady_speed
    assert loaded[0].series['time'] == result.series['time']
    assert loaded[0].spec['name'] == '기본'


def test_dashboard_window_shows_one_row_per_run(result):
    tk = pytest.importorskip('tkinter')
    if not os.environ.get('DISPLAY') and not os.environ.get('WAYLAND_DISPLAY'):
        pytest.skip('화면 없음')
    try:
        root = tk.Tk()
    except tk.TclError:
        pytest.skip('창을 열 수 없음')
    try:
        dashboard = rd.Dashboard(root, [result, result], source='시험')
        root.update()
        rows = dashboard.table.get_children()
        assert len(rows) == 2
        values = dashboard.table.item(rows[0])['values']
        assert values[1] == '빈 바다' and values[2] == 'COMPLETE'
        assert dashboard.selected() is result
    finally:
        root.destroy()


def test_run_spec_reads_old_files_and_describes_itself():
    spec = rd.RunSpec.from_dict({'name': 'old', 'start': [8, 3], 'after_grab': 'supine', 'waves': 'default'})
    assert spec.waves == 'on' and spec.map == 'test' and spec.start == (8, 3)
    assert '빈 바다' in spec.describe()
    assert '간조' in rd.RunSpec('w', map='wolmido', tide='low').describe()
    with pytest.raises(ValueError):
        rd.RunSpec('x', map='busan')


def test_default_groups_cover_both_maps():
    maps = {spec.map for spec in rd.GROUPS['맵']}
    assert maps == {'wolmido', 'hanagae'}
    assert rd.GROUPS['전체'] == rd.GROUPS['맵'] + rd.GROUPS['빈 바다']
    assert rd.DEFAULT_RUNS[0].map == 'wolmido'   # 시연 기본은 맵


def test_map_demo_opens_the_team_main_viewer_with_the_same_setup():
    command = rd.map_player_command(rd.RunSpec('w', map='wolmido', tide='low', waves='on', weather='fog'), 'py')
    assert command[:4] == ['py', '-m', 'sim.run_sim', '--map']
    assert command[4] == 'wolmido'
    assert '--waves' in command
    assert command[command.index('--tide') + 1] == 'low'
    assert command[command.index('--weather') + 1] == 'fog'
    assert '--tide' not in rd.map_player_command(rd.RunSpec('h', map='hanagae'), 'py')


def test_wolmido_scene_records_a_short_run():
    short = rd.run_scenario(rd.RunSpec('월미도 짧게', map='wolmido'), time_limit=5.)
    assert short.result == 'TIMEOUT'
    assert short.spec['map'] == 'wolmido'
    assert 4.5 < short.series['time'][-1] <= 5.1
    assert len({len(v) for v in short.series.values()}) == 1


def test_demo_button_always_opens_a_map(result, monkeypatch):
    tk = pytest.importorskip('tkinter')
    if not os.environ.get('DISPLAY') and not os.environ.get('WAYLAND_DISPLAY'):
        pytest.skip('화면 없음')
    try:
        root = tk.Tk()
    except tk.TclError:
        pytest.skip('창을 열 수 없음')
    opened = []
    monkeypatch.setattr(rd, 'spawn_player', lambda spec, speed=2.: opened.append(spec))
    try:
        hanagae = rd.RunResult(spec={**result.spec, 'name': '하나개', 'map': 'hanagae'}, result='COMPLETE',
                               series=result.series)
        dashboard = rd.Dashboard(root, [result, hanagae], source='시험')
        dashboard.play_selected()                  # 처음 고른 줄 = 하나개
        dashboard.table.selection_set('0')         # 빈 바다 줄을 골라도
        root.update()
        dashboard.play_selected()
        assert [spec.map for spec in opened] == ['hanagae', 'wolmido']
    finally:
        root.destroy()


def test_dashboard_starts_on_a_map_row(result):
    tk = pytest.importorskip('tkinter')
    if not os.environ.get('DISPLAY') and not os.environ.get('WAYLAND_DISPLAY'):
        pytest.skip('화면 없음')
    try:
        root = tk.Tk()
    except tk.TclError:
        pytest.skip('창을 열 수 없음')
    try:
        mapped = rd.RunResult(spec={**result.spec, 'name': '월미도', 'map': 'wolmido'}, result='COMPLETE',
                              series=result.series)
        dashboard = rd.Dashboard(root, [result, mapped], source='시험')   # 빈 바다가 먼저 있어도
        assert dashboard.selected() is mapped
        assert not hasattr(dashboard, 'group')   # 묶음 고르기 없음, [시나리오 실행] = 전체 (맵 먼저)
    finally:
        root.destroy()


def _fake(name, result='COMPLETE', steady=1., grab=10., tilt=5., **spec):
    return rd.RunResult(spec={**rd.asdict(rd.RunSpec(name, **spec))}, result=result, steady_speed=steady,
                        grab_time=grab, max_tilt=tilt, series={'time': [0., .1], 'human_speed': [0., steady],
                                                               'boat_speed': [0., 1.], 'tilt': [0., tilt],
                                                               'head': [.1, .1], 'force': [0., 50.],
                                                               'progress': [0., .1], 'held': [False, True]})


def test_change_knows_which_direction_is_better():
    assert rd.change('steady_speed', 1.1, 1.0)[1] == 'better'
    assert rd.change('grab_time', 12., 10.)[1] == 'worse'        # 늦게 잡으면 나빠짐
    assert rd.change('max_tilt', 3., 5.)[1] == 'better'
    assert rd.change('max_force', 80., 50.)[1] == 'same'        # 잡기 힘은 좋고 나쁨 없음
    assert rd.change('steady_speed', None, 1.0) == (None, None)
    assert rd.change('steady_speed', 1.0, 1.001)[1] == 'same'
    assert rd._fmt_change('steady_speed', 1.05, 1.0) == '1.05 (+0.05 ▲)'
    assert rd._fmt_change('steady_speed', 1.0, None) == '1.00'


def test_baseline_matches_by_name_then_by_setup():
    old = [_fake('예전 이름', steady=.9, map='wolmido'), _fake('빈 바다', steady=1.2)]
    new = [_fake('월미도 만조', steady=1.0, map='wolmido'), _fake('빈 바다', result='TIMEOUT', steady=None),
           _fake('하나개', map='hanagae')]
    matched = rd.match_baseline(new, old)
    assert matched[0] is old[0]          # 이름은 달라도 조건(월미도·만조·잔잔)이 같음
    assert matched[1] is old[1]          # 같은 이름
    assert matched[2] is None            # 예전에 없던 시나리오
    summary = rd.compare_summary(new, old)
    assert summary == {'matched': 2, 'faster': 1, 'slower': 0, 'result_changed': ['빈 바다']}


def test_dashboard_shows_changes_against_a_baseline():
    tk = pytest.importorskip('tkinter')
    if not os.environ.get('DISPLAY') and not os.environ.get('WAYLAND_DISPLAY'):
        pytest.skip('화면 없음')
    try:
        root = tk.Tk()
    except tk.TclError:
        pytest.skip('창을 열 수 없음')
    try:
        new = [_fake('월미도', steady=1.05, map='wolmido'), _fake('빈 바다', result='TIMEOUT', steady=None)]
        old = [_fake('월미도', steady=1.0, map='wolmido'), _fake('빈 바다')]
        dashboard = rd.Dashboard(root, new, source='시험', baseline=old, baseline_source='이전.json')
        root.update()
        columns = ('name', 'map') + tuple(key for key, _ in rd.RunResult.SUMMARY)
        first = dict(zip(columns, dashboard.table.item('0')['values']))
        second = dict(zip(columns, dashboard.table.item('1')['values']))
        assert first['steady_speed'] == '1.05 (+0.05 ▲)'
        assert second['result'] == 'TIMEOUT (전 COMPLETE)'
        assert dashboard.compare_text.get() == '비교 끄기'
        assert '결과 바뀜: 빈 바다' in dashboard.status.get()
        dashboard.toggle_compare()          # 비교 끄기
        assert dashboard.table.item('0')['values'][dashboard.table['columns'].index('steady_speed')] == '1.05'
        assert dashboard.compare_text.get() == '이전 결과와 비교'
    finally:
        root.destroy()
