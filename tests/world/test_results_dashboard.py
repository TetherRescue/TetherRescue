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
    # 동경 12-07 측정: supine 정속 견인 1.02 m/s (목표 1.2)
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
        assert dashboard.table.item(rows[0])['values'][1] == 'COMPLETE'
        assert dashboard.selected() is result
    finally:
        root.destroy()
