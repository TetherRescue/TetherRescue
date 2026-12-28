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


def test_text_names_the_compass_direction():
    names = [VictimReport(CALLER, math.radians(angle), 44.).text() for angle in (0., 50., 95., 180., -170., -90., -40.)]
    assert names == [f'{wind}쪽 약 40 m' for wind in ('동', '북동', '북', '서', '서', '남', '남동')]


@pytest.mark.parametrize('wrong', [dict(gps_error=-1.), dict(bearing_error_deg=math.nan), dict(distance_error=math.inf),
                                   dict(distance_bias=-1.)])
def test_bad_settings_are_rejected(wrong):
    with pytest.raises(ValueError):
        ReportSettings(**wrong)
