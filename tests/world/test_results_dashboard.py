"""잡기 구조 결과 대시보드 (담당: 가영, 2026-12-07)."""
import math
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
    assert rd.GROUPS['전체'] == (rd.GROUPS['맵'] + rd.GROUPS['빈 바다'] + rd.GROUPS['바람'] + rd.GROUPS['몸집'] + rd.GROUPS['파도']
                                 + rd.GROUPS['손 놓침'])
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


def test_dashboard_has_no_demo_button(result):
    """[▶ 시연 보기]는 뺐다 (2026-12-08): 대시보드는 맵 창 옆 GUI 창에서 열고 시연은 그 맵 창에서 본다."""
    tk = pytest.importorskip('tkinter')
    if not os.environ.get('DISPLAY') and not os.environ.get('WAYLAND_DISPLAY'):
        pytest.skip('화면 없음')
    try:
        root = tk.Tk()
    except tk.TclError:
        pytest.skip('창을 열 수 없음')
    try:
        rd.Dashboard(root, [result], source='시험')
        texts = []

        def walk(widget):
            for child in widget.winfo_children():
                try:
                    texts.append(str(child.cget('text')))
                except tk.TclError:
                    pass
                walk(child)
        walk(root)
        assert not any('시연' in text for text in texts)
        assert not hasattr(rd.Dashboard, 'play_selected')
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


def _summary(series, grab=.2):
    return rd._summarize(rd.RunResult(spec={}, result='COMPLETE', grab_time=grab, series=series))


def test_summary_keeps_short_grip_spikes_and_head_dips_before_grab():
    """2026-12-23 채연: 최대 잡기 힘은 표본 사이 매 스텝 최댓값(force_peak), 99% 는 표본으로 짧은 튐을 뺀 견인 부하.
    잡기 전 머리 잠김은 min_head_before 로 따로 본다."""
    series = {'time': [0., .1, .2, .3, .4], 'human_speed': [0.] * 5, 'tilt': [0.] * 5, 'progress': [0.] * 5,
              'head': [.2, -.3, .1, .05, .08], 'force': [0., 0., 100., 120., 110.],
              'force_peak': [0., 0., 100., 959., 110.], 'held': [False, False, True, True, True]}
    result = _summary(series)
    assert result.max_force == 959.        # 표본(120 N) 사이에 튄 값을 놓치지 않는다
    assert result.force_p99 == pytest.approx(119.8)
    assert result.min_head == .05          # 잡은 뒤
    assert result.min_head_before == -.3   # 잡기 전


def test_summary_reads_old_results_and_runs_that_never_grab():
    old = {'time': [0., .1, .2], 'human_speed': [0.] * 3, 'tilt': [0.] * 3, 'progress': [0.] * 3,
           'head': [.1, -.2, .1], 'force': [0., 80., 90.], 'held': [False, True, True]}
    assert _summary(old).max_force == 90.   # force_peak 없는 예전 파일: 표본 최댓값
    never = dict(old, held=[False] * 3)
    result = _summary(never, grab=None)
    assert result.min_head_before == -.2 and result.max_force is None   # 못 잡으면 전체 구간이 잡기 전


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


def test_wind_spec_names_direction_against_the_tow():
    assert rd.wind_name(180.) == '맞바람' and rd.wind_name(0.) == '뒷바람'
    assert rd.wind_name(90.) == rd.wind_name(-90.) == '옆바람'
    assert rd.wind_name(45.) == '45°'
    assert '바람 10 m/s 맞바람' in rd.RunSpec('w', wind=10.).describe()
    assert '바람' not in rd.RunSpec('calm').describe()
    with pytest.raises(ValueError):
        rd.RunSpec('x', wind=-1.)
    with pytest.raises(ValueError):
        rd.RunSpec('x', wind=999.)
    # 바람 항목이 없는 12/07 파일 = 바람 없음 → 지금 '바람 없음' 시나리오와 조건으로 짝이 맞는다
    old = {'name': '예전', 'start': [8, 3], 'after_grab': 'prone', 'waves': 'calm', 'map': 'test',
           'tide': 'high', 'weather': 'clear'}
    assert rd._spec_key(old) == rd._spec_key(rd.asdict(rd.RunSpec('지금')))
    assert rd._spec_key(old) != rd._spec_key(rd.asdict(rd.RunSpec('바람', wind=5.)))


def test_wind_scenario_attaches_the_team_wind_and_pushes_the_boat():
    from sim.water.wind import Wind

    calm = rd._Scene(rd.RunSpec('calm'))
    assert calm.wind is None and not any(isinstance(p, Wind) for p in calm.world.parts)
    windy = rd._Scene(rd.RunSpec('w', wind=10., wind_dir=90.))
    assert isinstance(windy.wind, Wind) and windy.wind in windy.world.parts
    assert windy.wind.speed == 10. and windy.wind.direction == pytest.approx(math.pi / 2)
    assert windy.wind.bodies   # 배·사람 몸체를 찾았다


def test_wind_group_has_head_side_tail_and_a_map():
    group = rd.GROUPS['바람']
    names = {rd.wind_name(s.wind_dir) for s in group}
    assert names == {'맞바람', '옆바람', '뒷바람'}
    assert any(s.map == 'wolmido' for s in group)
    assert all(s.wind > 0 for s in group)


def test_person_size_builds_that_body_and_restores_the_default():
    from sim import config

    before = config.Human.SIZE
    scenes = {size: rd._Scene(rd.RunSpec(size, size=size)) for size in ('small', 'large')}
    assert config.Human.SIZE == before   # 다 지은 뒤 되돌림
    for size, scene in scenes.items():
        human = scene.struggle.human
        assert human.size == size
        mass = scene.world.model.body_subtreemass[scene.world.model.body(config.Names.HUMAN_BODY).id]
        assert mass == pytest.approx(config.Human.SIZES[size][1], rel=1e-3)
    with pytest.raises(RuntimeError):
        with rd.person_size('large'):
            raise RuntimeError('장면 짓다 실패')
    assert config.Human.SIZE == before   # 실패해도 되돌림
    with pytest.raises(ValueError):
        rd.RunSpec('x', size='huge')
    assert '작은 사람' in rd.RunSpec('s', size='small').describe()
    assert '사람' not in rd.RunSpec('m').describe()


def test_size_group_covers_small_and_large_on_both_scenes():
    group = rd.GROUPS['몸집']
    assert {(s.map, s.size) for s in group} == {('test', 'small'), ('test', 'large'),
                                                ('wolmido', 'small'), ('wolmido', 'large')}


def test_parallel_batch_matches_one_by_one_and_keeps_input_order():
    specs = [rd.RunSpec('빈 바다 짧게'), rd.RunSpec('월미도 짧게', map='wolmido'),
             rd.RunSpec('바람 짧게', wind=10., wind_dir=90.)]
    one = rd.run_batch(specs, time_limit=3., workers=1)
    seen, done = set(), []
    many = rd.run_batch(specs, time_limit=3., workers=3, progress=lambda i, n, t: seen.add(i),
                        on_done=lambda i, r: done.append(i))
    assert [r.spec['name'] for r in many] == [s.name for s in specs]   # 끝난 순서가 아니라 입력 순서
    for a, b in zip(one, many):
        assert a.result == b.result and a.series == b.series            # 따로 돌려도 같은 결과
    assert seen == {0, 1, 2} and sorted(done) == [0, 1, 2]


def test_default_workers_leaves_a_cpu_and_caps(monkeypatch):
    monkeypatch.setattr(rd.os, 'cpu_count', lambda: 12)
    assert rd.default_workers(19) == rd.MAX_WORKERS
    assert rd.default_workers(2) == 2
    monkeypatch.setattr(rd.os, 'cpu_count', lambda: 1)
    assert rd.default_workers(19) == 1
    assert rd.expected_seconds(rd.RunSpec('h', map='hanagae')) > rd.expected_seconds(rd.RunSpec('t'))


def test_export_csv_files_open_in_excel_with_korean_and_baseline(tmp_path):
    import csv

    new = [_fake('월미도', steady=1.05, map='wolmido'), _fake('빈 바다', result='TIMEOUT', steady=None)]
    old = [_fake('월미도', steady=1.0, map='wolmido')]
    path = rd.export_summary_csv(new, str(tmp_path / '요약.csv'), baseline=old)
    raw = open(path, 'rb').read()
    assert raw.startswith(b'\xef\xbb\xbf')   # 엑셀이 한글을 UTF-8 로 읽게 BOM
    rows = list(csv.DictReader(open(path, encoding='utf-8-sig')))
    assert rows[0]['시나리오'] == '월미도' and rows[0]['정속 견인 [m/s]'] == '1.05'
    assert rows[0]['이전 정속 견인 [m/s]'] == '1.0' and rows[0]['이전 결과'] == 'COMPLETE'
    assert rows[1]['정속 견인 [m/s]'] == '' and rows[1]['이전 결과'] == ''   # 값 없음·짝 없음은 빈칸
    assert '바람' not in rows[0]['조건'] and '월미도' in rows[0]['조건']
    series = list(csv.reader(open(rd.export_series_csv(new[0], str(tmp_path / 's.csv')), encoding='utf-8-sig')))
    assert series[0][0] == '시간 [s]' and len(series) == 1 + len(new[0].series['time'])
    assert rd.safe_filename('a/b:c*?"<>|') == 'a_b_c______' and rd.safe_filename(' . ') == '이름없음'


def test_export_all_writes_one_picture_per_scenario(tmp_path):
    tk = pytest.importorskip('tkinter')
    if not os.environ.get('DISPLAY') and not os.environ.get('WAYLAND_DISPLAY'):
        pytest.skip('화면 없음')
    try:
        root = tk.Tk()
    except tk.TclError:
        pytest.skip('창을 열 수 없음')
    try:
        runs = [_fake('월미도', map='wolmido'), _fake('빈/바다')]
        dashboard = rd.Dashboard(root, runs, source='시험')
        root.update()
        size = tuple(dashboard.figure.get_size_inches())
        out = dashboard.export_all(str(tmp_path))
        files = sorted(os.listdir(out))
        assert files == ['01 월미도.png', '02 빈_바다.png', '시간별', '요약.csv']
        assert sorted(os.listdir(os.path.join(out, '시간별'))) == ['01 월미도.csv', '02 빈_바다.csv']
        assert tuple(dashboard.figure.get_size_inches()) == size   # 창 그래프 크기는 그대로
        assert dashboard.selected() is runs[0]                      # 고른 줄도 그대로
    finally:
        root.destroy()


def test_wave_height_matches_the_map_slider_and_scales_the_three_waves():
    from sim import config
    from sim import run_sim

    assert rd.WAVE_HEIGHT_MAX == run_sim.WAVE_HEIGHT_MAX
    with pytest.raises(ValueError):
        rd.RunSpec('x', wave_height=-.1)
    with pytest.raises(ValueError):
        rd.RunSpec('x', wave_height=rd.WAVE_HEIGHT_MAX + .1)
    assert '파도 0.5 m' in rd.RunSpec('w', wave_height=.5).describe()
    waves = rd.empty_sea_waves(rd.RunSpec('w', wave_height=.5))
    assert max(abs(w[0]) for w in waves) == pytest.approx(.5)
    assert [w[1:] for w in waves] == [w[1:] for w in config.WaterParams.WAVES_THREE]   # 파장·방향은 그대로
    assert rd.empty_sea_waves(rd.RunSpec('c')) == ()
    assert rd.empty_sea_waves(rd.RunSpec('d', waves='on')) == tuple(config.WaterParams.WAVES_DEFAULT)


def test_map_wave_height_is_the_same_as_the_panel_waves_button():
    """월미도 '출렁임'(run_sim --waves = 0.2 m) 과 wave_height 0.2 는 같은 파도다."""
    button, slider = rd.run_batch([rd.RunSpec('a', map='wolmido', waves='on'),
                                   rd.RunSpec('b', map='wolmido', wave_height=run_sim_wave_on())],
                                  time_limit=3., workers=1)
    assert button.series == slider.series


def run_sim_wave_on():
    from sim import run_sim

    return run_sim.wave_height_on('wolmido')


def test_wave_group_brackets_the_failure_edge():
    heights = sorted(s.wave_height for s in rd.GROUPS['파도'] if s.map == 'test' and s.size == 'medium')
    assert heights[0] < .2 <= heights[-1]
    assert any(s.size == 'large' for s in rd.GROUPS['파도'])


def test_head_height_is_measured_from_the_local_wave_surface():
    """파도가 있으면 머리 높이는 평균 수면이 아니라 그 자리 파도 수면 기준이다."""
    from sim import config
    from sim.water.water import wave_height

    calm = rd._Scene(rd.RunSpec('calm'))
    surface = rd.local_surface(calm.world)
    assert surface(1., 2., 3.) == pytest.approx(config.WaterParams.SURFACE_Z)

    wavy = rd._Scene(rd.RunSpec('wavy', wave_height=.5))
    surface = rd.local_surface(wavy.world)
    waves = rd.empty_sea_waves(wavy.spec)
    for x, y, t in [(0., 0., 0.), (3., -1., 2.5), (-4., 2., 7.)]:
        assert surface(x, y, t) == pytest.approx(wave_height(x, y, t, waves))
    assert len({round(surface(x, 0., 1.), 4) for x in range(-5, 6)}) > 1   # 자리마다 다르다


def test_step_time_is_recorded_and_lower_is_better(result):
    assert result.step_ms is not None and 0 < result.step_ms < 100
    assert ('step_ms', '물리 1단계 [ms]') in rd.RunResult.SUMMARY
    assert rd.change('step_ms', 1.5, 2.)[1] == 'better'
    old = rd.RunResult(spec={'name': 'x'}, result='COMPLETE')   # 12/08 전 파일에는 이 칸이 없다
    assert old.step_ms is None


def test_summary_splits_head_before_grab_and_ignores_a_force_spike(tmp_path):
    n = 200
    run = rd.RunResult(spec=rd.asdict(rd.RunSpec('x')), result='COMPLETE', grab_time=1., series={
        'time': [i * .1 for i in range(n + 10)], 'head': [.1] * 5 + [-.2] * 5 + [.07] * n,
        'force': [0.] * 10 + [100.] * (n - 1) + [3338.], 'held': [False] * 10 + [True] * n,
        **{key: [0.] * (n + 10) for key in ('boat_speed', 'human_speed', 'tilt', 'progress')}})
    loaded = rd.load_results(rd.save_results([run], str(tmp_path / 'old.json')))[0]   # 새 칸이 빈 예전 파일도 채워진다
    assert loaded.min_head_before == -.2 and loaded.min_head == .07
    assert loaded.max_force == 3338. and loaded.force_p99 == 100.
    run.grab_time, run.series['held'] = None, [False] * (n + 10)   # 끝까지 못 잡음
    rd._summarize(run)
    assert run.min_head_before == -.2 and run.min_head is None and run.force_p99 is None


def test_grip_spec_checks_values_and_describes_itself():
    with pytest.raises(ValueError):
        rd.RunSpec('x', grip_drop=-1.)
    with pytest.raises(ValueError):
        rd.RunSpec('x', grip_limit=0.)
    spec = rd.RunSpec('x', grip_drop=5., grip_limit=120.)
    assert '5 s 뒤 놓침' in spec.describe() and '120 N' in spec.describe()
    assert rd.RunSpec.from_dict({'name': 'old'}).grip_drop is None   # 12-10 전 결과 파일


def test_grip_group_is_in_the_default_runs():
    group = rd.GROUPS['손 놓침']
    assert {spec.map for spec in group} == {'test', 'wolmido'}
    assert all(spec in rd.DEFAULT_RUNS for spec in group)
    assert rd.BETTER['grip_losses'] == -1 and rd.BETTER['regrab_seconds'] == -1


def test_forced_grip_loss_is_regrabbed_and_recorded(result):
    """견인 5 s 뒤 강제로 놓치면 배가 다시 와서 잡고 끝낸다 (12-10 측정: 다시 잡기 3.0 s, 완료)."""
    grip = rd.run_scenario(rd.RunSpec('놓침', grip_drop=5.))
    assert grip.result == 'COMPLETE', grip.failure
    assert grip.grip_losses == 1 and len(grip.loss_times) == 1
    assert grip.grab_time < grip.loss_times[0] < grip.total_time
    assert grip.regrab_seconds >= 3.   # HoldSettings.regrab_delay
    assert result.grip_losses == 0 and result.regrab_seconds is None
