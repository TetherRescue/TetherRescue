"""신고자가 알려 주는 익수자 위치 (victim_report): 방향·거리가 조금씩 틀리고, 배에는 신고가 가리킨 자리만 넘어간다."""

import math

import numpy as np
import pytest

from sim.world.victim_report import ReportSettings, VictimReport, make_report

CALLER, VICTIM = (4., 5.5), (-200., 0.)
SEA = (-250., -70.), (-8., 70.)


def test_report_without_errors_points_at_the_victim():
    report = make_report(CALLER, VICTIM, ReportSettings(gps_error=0., bearing_error_deg=0., distance_error=0.))
    np.testing.assert_allclose(report.point_within(*SEA), VICTIM, atol=1e-9)
    assert report.text() == '서쪽 약 200 m'


def test_seed_repeats_the_report_and_no_seed_changes_it():
    assert make_report(CALLER, VICTIM, ReportSettings(seed=7)) == make_report(CALLER, VICTIM, ReportSettings(seed=7))
    assert make_report(CALLER, VICTIM, ReportSettings()) != make_report(CALLER, VICTIM, ReportSettings())


def test_errors_have_the_size_in_the_settings():
    settings = [ReportSettings(gps_error=5., bearing_error_deg=8., distance_error=.2, distance_bias=-.1, seed=seed)
                for seed in range(3000)]
    reports = [make_report(CALLER, VICTIM, one) for one in settings]
    distance, bearing = math.dist(CALLER, VICTIM), math.atan2(VICTIM[1] - CALLER[1], VICTIM[0] - CALLER[0])
    shares = np.array([report.distance for report in reports]) / distance
    turns = np.degrees([math.remainder(report.bearing - bearing, 2 * math.pi) for report in reports])
    assert shares.mean() == pytest.approx(.9, abs=.02) and shares.std() == pytest.approx(.2, abs=.02)
    assert turns.mean() == pytest.approx(0., abs=.6) and turns.std() == pytest.approx(8., abs=.6)
    np.testing.assert_allclose(np.std([report.caller_xy for report in reports], axis=0), 5., atol=.4)


@pytest.mark.parametrize('distance, x', [(400., -250.), (5., -8.), (100., None)])
def test_point_outside_the_sea_moves_along_the_reported_bearing(distance, x):
    bearing = math.radians(190.)
    point = VictimReport(CALLER, bearing, distance).point_within(*SEA)
    east, north = point - CALLER
    assert math.atan2(north, east) % (2 * math.pi) == pytest.approx(bearing)   # 방향은 그대로
    if x is None:
        assert math.hypot(east, north) == pytest.approx(distance)
    else:
        assert point[0] == pytest.approx(x)


def test_bearing_that_misses_the_sea_still_gives_a_point_in_it():
    point = VictimReport(CALLER, math.radians(60.), 100.).point_within(*SEA)
    assert np.all(point >= SEA[0]) and np.all(point <= SEA[1])


def _lanes(report, width=60., spacing=40.):
    """수색 자리들을 신고한 자리 기준 (신고 방향으로 간 거리, 왼쪽으로 비킨 거리) 로 바꾼다."""
    route = np.array(report.search_route(*SEA, width, spacing))
    offset, step = route - report.point_within(*SEA), np.array([math.cos(report.bearing), math.sin(report.bearing)])
    return route, offset @ step, offset @ (-step[1], step[0])


def test_search_goes_on_along_the_bearing_then_back_on_both_sides():
    report = VictimReport((4., 0.), math.pi, 104.)   # 신고한 자리 (-100, 0), 정서쪽
    route, along, aside = _lanes(report)
    np.testing.assert_allclose(route[0], (-137.5, 0.), atol=1e-6)   # 신고한 자리에서 같은 방향으로 더 간다
    last = int(np.argmax(np.abs(aside) > 1.)) - 1
    np.testing.assert_allclose(route[last], (-250., 0.), atol=1e-6)   # 바다 끝까지
    first = np.sign(aside[last + 1])   # 한쪽으로 60 m 비켜 신고한 자리보다 60 m 더 물가 쪽까지 돌아온 뒤, 반대쪽으로 다시 나간다
    for corner in ((-250., 60.), (-40., 60.), (-40., -60.), (-250., -60.)):
        lane = (corner[0], -first * corner[1])
        assert np.min(np.linalg.norm(route - lane, axis=1)) < 1e-6, lane
    np.testing.assert_allclose(route[-1], (-250., first * 60.), atol=1e-6)
    gaps = np.linalg.norm(np.diff(np.vstack([(-100., 0.), route]), axis=0), axis=1)
    assert gaps.max() <= 40. + 1e-6


def test_search_starts_on_the_side_with_more_sea():
    for y in (-40., 40.):
        route, _along, _aside = _lanes(VictimReport((4., y), math.pi, 104.))
        assert np.sign(route[np.argmax(np.abs(route[:, 1] - y) > 1.), 1] - y) == -np.sign(y)


def test_every_search_route_stays_in_the_sea_and_passes_near_the_victim():
    """신고가 많이 틀려도 자리는 모두 바다 안이고, 배가 익수자를 35 m 안으로 지나간다 (파도 1 m 에서도 보이는 거리)."""
    near = 0
    for seed in range(300):
        settings = ReportSettings(bearing_error_deg=10., distance_error=.3, distance_bias=-.2, seed=seed)
        report = make_report(CALLER, VICTIM, settings)
        route = np.array(report.search_route(*SEA, 60., 40.))
        assert np.all(route >= SEA[0]) and np.all(route <= SEA[1])
        path = np.vstack([(-8., 0.), report.point_within(*SEA), route])
        a, b = path[:-1], path[1:]
        share = np.clip(np.sum((VICTIM - a) * (b - a), 1) / np.maximum(np.sum((b - a) ** 2, 1), 1e-9), 0, 1)
        near += np.min(np.linalg.norm(a + share[:, None] * (b - a) - VICTIM, axis=1)) < 35.
    assert near >= .97 * 300


def test_text_names_the_compass_direction():
    names = [VictimReport(CALLER, math.radians(angle), 44.).text() for angle in (0., 50., 95., 180., -170., -90., -40.)]
    assert names == [f'{wind}쪽 약 40 m' for wind in ('동', '북동', '북', '서', '서', '남', '남동')]


@pytest.mark.parametrize('wrong', [dict(gps_error=-1.), dict(bearing_error_deg=math.nan), dict(distance_error=math.inf),
                                   dict(distance_bias=-1.)])
def test_bad_settings_are_rejected(wrong):
    with pytest.raises(ValueError):
        ReportSettings(**wrong)
