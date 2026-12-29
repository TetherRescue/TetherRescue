"""육지 출항 → GPS 자동 표기 → 항해 시나리오 검사."""
import numpy as np
import pytest

mujoco = pytest.importorskip('mujoco')

from sim.world.coast_map import SHORE_X
from sim.world.sortie import SEARCH_LEG, RescueSortie, SortieSettings, SortieStage
from sim.world.victim_report import ReportSettings, make_report


def test_boat_starts_on_land_then_auto_marks_victim_gps():
    sortie = RescueSortie(settings=SortieSettings(launch_delay=.2, launch_hold=.1, victim_range=30.))
    assert sortie.stage == SortieStage.STOWED
    assert sortie.world.data.xpos[sortie.robot.body_id, 0] > SHORE_X
    assert sortie.gps_fix is None

    seen = []
    while sortie.stage == SortieStage.STOWED:
        sortie.step()
        phase = sortie.shore.phase_name()
        if not seen or seen[-1] != phase:
            seen.append(phase)
        assert np.isfinite(sortie.world.data.qpos).all()
    assert seen == ['walk', 'spot', 'seek', 'push', 'aside']
    assert sortie.stage == SortieStage.LAUNCHING
    assert sortie.world.data.xpos[sortie.robot.body_id, 0] < SHORE_X
    assert not sortie.world.data.warning.number.any()

    while sortie.stage == SortieStage.LAUNCHING:
        sortie.step()
    assert sortie.stage == SortieStage.TRANSIT
    victim = sortie.world.data.xpos[sortie.human.body_id, :2]
    np.testing.assert_allclose(sortie.gps_fix, victim, atol=1e-6)
    assert sortie.controller is not None


def test_sortie_reaches_short_range_victim_gps():
    # 긴 200m 대신 짧은 거리로 도착까지 검사한다.
    from sim.robot.phase_manager import ApproachSettings
    approach = ApproachSettings(max_speed=2.0, distance_gain=.4, capture_radius=2.0,
                                position_tolerance=4.0, reapproach_radius=6.0,
                                arrival_hold_seconds=.5)
    sortie = RescueSortie(settings=SortieSettings(
        launch_delay=.05, launch_hold=.05, victim_range=25., approach=approach, rescue=False))
    for _ in range(80000):
        sortie.step()
        if sortie.arrived:
            break
        assert np.isfinite(sortie.world.data.qpos).all()
    assert sortie.arrived
    assert sortie.readings()['distance_to_gps'] <= 4.0 + 1e-6


def test_short_range_sortie_person_grabs_boat_and_is_towed_to_shallow_water():
    from sim.world.sortie import TOW_END_DEPTH, x_at_depth
    sortie = RescueSortie(settings=SortieSettings(launch_delay=.05, launch_hold=.05, victim_range=40.),
                          skip_intro=True)
    data = sortie.world.data
    while data.time < 200. and not sortie.done:
        sortie.step()
        assert np.isfinite(data.qpos).all()
    assert sortie.stage == SortieStage.COMPLETE, sortie.readings()
    state = sortie.readings()
    assert state['held']
    # 사람은 물 깊이 TOW_END_DEPTH 근처까지 해안 쪽으로 끌려왔다
    assert state['victim_xy'][0] > x_at_depth(TOW_END_DEPTH) - 5.


def _afloat_sortie(**settings):
    """배가 이미 물에 떠 있고 구조 장비 없이 짧은 거리만 가는 시나리오."""
    return RescueSortie(settings=SortieSettings(launch_hold=.05, victim_range=40., rescue=False, **settings),
                        skip_intro=True)


def _run(sortie, seconds):
    end = sortie.world.data.time + seconds
    while sortie.world.data.time < end:
        sortie.step()


def test_manual_gps_waits_for_mark_then_sails_to_it():
    sortie = _afloat_sortie(gps_mode='manual')
    assert not sortie.waiting_for_gps   # 아직 수면 안정 중
    _run(sortie, 1.)
    assert sortie.stage == SortieStage.LAUNCHING and sortie.waiting_for_gps
    assert sortie.gps_fix is None and sortie.controller is None

    sortie.set_gps(-35., 6.)   # 익수자 (-40, 0) 에서 빗나간 자리
    assert not sortie.waiting_for_gps
    sortie.step()
    assert sortie.stage == SortieStage.TRANSIT
    np.testing.assert_allclose(sortie.gps_fix, (-35., 6.))
    np.testing.assert_allclose(sortie.controller.target_xy, (-35., 6.))
    np.testing.assert_allclose(sortie.person_camera.initial_guess, (-35., 6.))
    before = sortie.readings()['distance_to_gps']
    _run(sortie, 5.)
    assert sortie.readings()['distance_to_gps'] < before - 2.
    with pytest.raises(RuntimeError):   # 출발한 뒤에는 못 바꾼다
        sortie.set_gps(-30., 0.)
    np.testing.assert_allclose(sortie.gps_fix, (-35., 6.))
    sortie.close()


@pytest.mark.parametrize('mode', ['auto', 'manual'])
def test_gps_marked_before_launch_is_kept_and_last_mark_wins(mode):
    sortie = RescueSortie(settings=SortieSettings(launch_delay=.05, launch_hold=.05, victim_range=40., rescue=False,
                                                  gps_mode=mode))
    assert sortie.stage == SortieStage.STOWED
    sortie.set_gps(-30., 3.)
    sortie.set_gps(-35., -4.)
    while sortie.stage in (SortieStage.STOWED, SortieStage.LAUNCHING):
        sortie.step()
        assert sortie.world.data.time < 60.
    assert sortie.stage == SortieStage.TRANSIT
    np.testing.assert_allclose(sortie.controller.target_xy, (-35., -4.))
    sortie.close()


def test_bad_gps_is_rejected_and_keeps_previous_mark():
    sortie = _afloat_sortie(gps_mode='manual')
    sortie.set_gps(-30., 3.)
    for x, y in ((np.nan, 0.), (-30., np.inf), (SHORE_X + 5., 0.), (SHORE_X - 1., 0.),   # 숫자 아님·육지·젖은 모래
                 (-1000., 0.), (-30., 500.), (-30., -500.)):                              # 맵 밖
        with pytest.raises(ValueError):
            sortie.set_gps(x, y)
    np.testing.assert_allclose(sortie.gps_fix, (-30., 3.))
    sortie.close()


@pytest.mark.parametrize('aim', ['camera', 'truth'])
def test_gps_beyond_the_victim_starts_rescue_before_passing_them(aim):
    """익수자보다 10 m 먼 바다를 찍어도 사람 둘레 접근 경로(4.5 m) 밖에서 구조로 넘어간다 (예전엔 ValueError)."""
    sortie = RescueSortie(settings=SortieSettings(launch_hold=.05, victim_range=30., gps_mode='manual', aim=aim),
                          skip_intro=True)
    try:
        victim = sortie.world.data.xpos[sortie.human.body_id, :2].copy()
        sortie.set_gps(victim[0] - 10., victim[1])
        while sortie.stage != SortieStage.RESCUE:
            sortie.step()
            assert sortie.world.data.time < 30.
        gap = np.linalg.norm(sortie.world.data.xpos[sortie.robot.body_id, :2] - sortie.readings()['victim_xy'])
        assert 10. < gap <= sortie.settings.rescue_range + 2.   # 카메라 추정 오차만큼 여유 (2026-12-25 측정 13.1 m)
        # 구조 목표는 찍은 GPS 가 아니라 찾은 익수자
        assert np.linalg.norm(sortie.mission.approach.target_point() - sortie.readings()['victim_xy']) < 2.
    finally:   # 실패해도 닫는다: 남은 렌더러가 다음 테스트 그림을 망친다
        sortie.close()


@pytest.mark.parametrize('victim_range, side', [(60., 20.), (60., 40.), (200., 40.)])   # (60, 40) 은 시야 밖: 훑어야 보인다
def test_boat_turns_to_the_victim_seen_on_the_way_when_gps_is_off_to_the_side(victim_range, side):
    """GPS 가 옆으로 빗나가도 가는 길에 카메라가 익수자를 찾으면 그쪽으로 간다. 찍은 gps_fix 는 그대로 남는다."""
    sortie = RescueSortie(settings=SortieSettings(launch_hold=.05, victim_range=victim_range, gps_mode='manual'),
                          skip_intro=True)
    try:
        data = sortie.world.data
        victim = data.xpos[sortie.human.body_id, :2].copy()
        marked = victim + (0., side)
        sortie.set_gps(*marked)
        while sortie.controller is None or np.allclose(sortie.controller.target_xy, marked):
            sortie.step()
            assert sortie.stage != SortieStage.RESCUE and data.time < 60.
        assert np.linalg.norm(data.xpos[sortie.robot.body_id, :2] - victim) > 30.   # 멀리서부터 방향을 바꾼다
        _run(sortie, 2.)   # 멀리서 잰 거리 오차가 줄 때까지
        assert np.linalg.norm(sortie.controller.target_xy - victim) < side / 4
        np.testing.assert_allclose(sortie.gps_fix, marked)
    finally:   # 실패해도 닫는다: 남은 렌더러가 다음 테스트 그림을 망친다
        sortie.close()


def _sail_to(gps, victim_range, until, **settings):
    """gps 를 찍고 until 단계가 될 때까지 돌린다. (시나리오, 지나온 단계들)"""
    sortie = RescueSortie(settings=SortieSettings(launch_hold=.05, victim_range=victim_range, gps_mode='manual',
                                                  **settings), skip_intro=True)
    sortie.set_gps(*gps)
    stages = [sortie.stage]
    try:
        while stages[-1] != until:
            sortie.step()
            if sortie.stage != stages[-1]:
                stages.append(sortie.stage)
            assert sortie.world.data.time < 200.
            assert sortie.stage not in {SortieStage.COMPLETE, SortieStage.FAILED} - {until}, sortie.failure
    except BaseException:
        sortie.close()   # 실패해도 닫는다: 남은 렌더러가 다음 테스트 그림을 망친다
        raise
    return sortie, stages


def test_search_at_the_gps_finds_the_victim_behind_the_boat():
    """가는 길에 훑어도 안 보이는 옆 뒤쪽 익수자를 GPS 근처에서 한 바퀴 둘러 찾고, 그쪽으로 가서 구조를 시작한다."""
    sortie, stages = _sail_to((-15., 50.), 50., SortieStage.RESCUE)   # 익수자 (-50, 0): 출발 때 82도 옆
    try:
        assert stages == [SortieStage.LAUNCHING, SortieStage.TRANSIT, SortieStage.SEARCH, SortieStage.TRANSIT,
                          SortieStage.RESCUE]
        gap = np.linalg.norm(sortie.world.data.xpos[sortie.robot.body_id, :2] - sortie.readings()['victim_xy'])
        assert 10. < gap <= sortie.settings.rescue_range + 2.
        assert sortie.failure is None
    finally:
        sortie.close()


def test_search_gives_up_with_a_reason_when_nobody_is_near_the_gps():
    """GPS 근처 카메라 거리 안에 익수자가 없으면 구조를 시작하지 않고 이유를 남기며 끝난다."""
    sortie, stages = _sail_to((-40., 20.), 200., SortieStage.FAILED, search_timeout=10.)
    try:
        assert stages[-2:] == [SortieStage.SEARCH, SortieStage.FAILED]
        assert sortie.done and sortie.mission is None
        assert sortie.failure.stage == 'SEARCH' and '찾지 못했습니다' in sortie.failure.message
        sortie.step()   # 실패 뒤에도 물리는 계속 흐른다
        assert sortie.stage == SortieStage.FAILED
    finally:
        sortie.close()


@pytest.mark.parametrize('name', ['search_look_seconds', 'search_radius', 'search_timeout'])
@pytest.mark.parametrize('value', [0., -1., np.inf])
def test_search_settings_must_be_positive_and_finite(name, value):
    with pytest.raises(ValueError):
        SortieSettings(**{name: value})


def test_rescue_starts_only_from_a_fresh_accurate_sighting_in_range():
    from types import SimpleNamespace
    sortie = _afloat_sortie(gps_mode='manual')
    try:
        boat = sortie.world.data.xpos[sortie.robot.body_id, :2].copy()
        now, person = float(sortie.world.data.time), boat - (10., 0.)
        sortie.controller = SimpleNamespace(target_xy=boat - (50., 0.), camera=None)

        def sight(offset, sigma, ago=0.):
            person[:] = boat - (offset, 0.)
            sortie.person_camera = SimpleNamespace(
                seen=True, estimate=lambda: person, settings=sortie.settings.person_camera, close=lambda: None,
                tracker=SimpleNamespace(last_seen=now - ago, covariance=np.eye(4) * sigma ** 2))
            return sortie._person_in_range()

        assert sight(10., .5)
        assert not sight(10., .5, ago=3.)   # 놓친 지 오래됨
        assert not sight(10., 84.)          # 165 m 밖을 한 장 본 것 같은 흐릿한 위치
        assert not sight(20., .5)           # 아직 멀다
        np.testing.assert_allclose(sortie.controller.target_xy, boat - (50., 0.))
        assert not sight(3., .5)            # 너무 가까우면 사람에게서 12 m 자리로 물러난다
        np.testing.assert_allclose(sortie.controller.target_xy, boat + (9., 0.))
    finally:
        sortie.close()


def test_circling_the_gps_finds_a_victim_too_far_to_see_from_it():
    """GPS 자리에서는 카메라 거리(80 m) 밖인 익수자를, 둘레를 돌다가 찾는다."""
    sortie, stages = _sail_to((-40., 50.), 140., SortieStage.RESCUE, search_look_seconds=2.)   # 익수자까지 112 m
    try:
        assert SortieStage.SEARCH in stages and sortie._search_route is not None   # 둘레를 돌기 시작한 뒤에 찾았다
        assert sortie.failure is None
    finally:
        sortie.close()


def test_circle_stays_in_the_sea_and_skips_points_it_cannot_reach():
    from types import SimpleNamespace
    from sim.world.coast_map import SEA_BOUNDS
    from sim.world.sortie import SEARCH_POINT_SECONDS, SEARCH_POINTS
    sortie = _afloat_sortie(gps_mode='manual')
    try:
        for gps in ((-20., 75.), (-250., -75.), (-110., 0.)):
            sortie._search_center = np.array(gps)
            route = np.array(sortie._circle_route())
            west, _, south, north = SEA_BOUNDS
            assert len(route) == SEARCH_POINTS + 1
            assert (route[:, 0] > west).all() and (route[:, 0] < SHORE_X - 3.).all()
            assert (route[:, 1] > south).all() and (route[:, 1] < north).all()
        np.testing.assert_allclose(np.linalg.norm(route - sortie._search_center, axis=1), sortie.settings.search_radius)   # 넓은 바다에서는 원 그대로
        # 못 가는 자리는 제한 시간 뒤 건너뛰고, 다 돌면 끝난다
        distance = [100.]
        sortie.controller = SimpleNamespace(target_xy=np.zeros(2), reset=lambda: None, camera=None,
                                            readings=lambda: dict(distance=distance[0]))
        assert sortie._next_search_point()
        np.testing.assert_allclose(sortie.controller.target_xy, route[0])
        assert sortie._next_search_point()
        np.testing.assert_allclose(sortie.controller.target_xy, route[0])   # 아직 가는 중
        sortie.world.data.time += SEARCH_POINT_SECONDS
        assert sortie._next_search_point()
        np.testing.assert_allclose(sortie.controller.target_xy, route[1])
        distance[0] = 1.
        assert [sortie._next_search_point() for _ in range(SEARCH_POINTS)] == [True] * (SEARCH_POINTS - 1) + [False]
    finally:
        sortie.close()


def test_target_moves_only_after_consecutive_sightings_and_stays_when_lost():
    from types import SimpleNamespace
    from sim.world.sortie import SIGHTING_FRAMES
    sortie = RescueSortie.__new__(RescueSortie)
    sortie._sightings = sortie._seen_frames = 0
    error = [1.]
    sortie._sighting_error = lambda: error[0]
    sortie.controller = SimpleNamespace(target_xy=np.array([-60., 20.]))
    spot = np.array([-60., 0.])
    sortie.person_camera = camera = SimpleNamespace(seen_frames=0, estimate=lambda: spot)

    def frame(seen):
        camera.seen_frames += seen
        sortie._follow_sighting(True)
        sortie._follow_sighting(False)   # 새 장이 없는 스텝은 세지도 끊지도 않는다

    for seen in [1] * (SIGHTING_FRAMES - 1) + [0] + [1] * (SIGHTING_FRAMES - 1):   # 중간에 끊김
        frame(seen)
    np.testing.assert_allclose(sortie.controller.target_xy, (-60., 20.))
    error[0] = 80.   # 연속으로 봐도 위치가 흐릿하면 가지 않는다
    frame(1)
    np.testing.assert_allclose(sortie.controller.target_xy, (-60., 20.))
    error[0] = 1.
    frame(1)
    np.testing.assert_allclose(sortie.controller.target_xy, (-60., 0.))
    spot[:] = -90., 5.   # 못 본 동안의 추정은 따라가지 않는다
    frame(0)
    np.testing.assert_allclose(sortie.controller.target_xy, (-60., 0.))


def test_report_sends_the_boat_without_a_click_to_the_reported_spot():
    report = ReportSettings(seed=5)
    sortie = _afloat_sortie(gps_mode='report', report=report)
    victim = sortie.world.data.xpos[sortie.human.body_id, :2].copy()
    _run(sortie, .2)
    assert sortie.stage == SortieStage.TRANSIT and not sortie.waiting_for_gps
    spot = next(beat['p1'] for beat in sortie.shore.route.beats if beat['name'] == 'spot')[:2]   # 신고자가 선 자리
    assert sortie.report == make_report(spot, victim, report)
    np.testing.assert_allclose(sortie.gps_fix, sortie.report.point_within(*sortie._search_limits()))
    np.testing.assert_allclose(sortie.controller.target_xy, sortie.gps_fix)
    assert np.linalg.norm(sortie.gps_fix - victim) > 1.   # 배는 실제 좌표를 받지 않는다
    sortie.close()


def test_short_report_is_followed_along_its_bearing_until_the_victim_is_seen():
    """실제 150 m 인데 60 m 라고 한 신고: 그 자리에 멈추지 않고 같은 방향으로 더 가서 찾는다."""
    exact_but_short = ReportSettings(gps_error=0., bearing_error_deg=0., distance_error=0., distance_bias=-.6)
    sortie = RescueSortie(settings=SortieSettings(launch_hold=.05, victim_range=150., gps_mode='report',
                                                  report=exact_but_short), skip_intro=True)
    data, boat, stages = sortie.world.data, sortie.robot.body_id, []
    try:
        while sortie.stage != SortieStage.RESCUE:
            sortie.step()
            if not stages or stages[-1] != sortie.stage:
                stages.append(sortie.stage)
                if sortie.stage == SortieStage.SEARCH:
                    assert sortie.along_report
                    np.testing.assert_allclose(sortie.controller.target_xy, sortie.gps_fix)
                    started = float(data.time)
            if sortie.stage == SortieStage.SEARCH and data.time > started + 1.:
                assert sortie.controller.target_xy[0] < sortie.gps_fix[0] - 5.   # 신고한 자리보다 더 바다 쪽
                assert np.linalg.norm(data.cvel[boat, 3:5]) > 1.                 # 멈춰 둘러보지 않는다
            assert data.time < 120. and sortie.stage != SortieStage.FAILED, sortie.failure
        assert stages[-3:] == [SortieStage.SEARCH, SortieStage.TRANSIT, SortieStage.RESCUE]
    finally:
        sortie.close()


@pytest.mark.parametrize('along', [True, False])
def test_only_a_reported_spot_without_any_sighting_is_searched_along_the_bearing(along):
    from types import SimpleNamespace
    sortie = _afloat_sortie(gps_mode='report', report=ReportSettings(seed=5), search_along_report=along)
    try:
        _run(sortie, .2)
        assert sortie.stage == SortieStage.TRANSIT
        sortie._start_search()
        assert sortie.along_report == along
        sortie.controller.target_xy[:] = sortie.gps_fix + (5., 0.)   # 멀리서 본 자리로 가 봤는데 없는 경우는 그 둘레를 본다
        sortie._start_search()
        assert not sortie.along_report
        # 직접 찍은 자리는 신고 방향이 없으니 둘레를 돈다
        sortie.stage = SortieStage.LAUNCHING
        sortie.set_gps(-30., 3.)
        assert sortie.report is None
        sortie.controller = SimpleNamespace(target_xy=sortie.gps_fix.copy(), camera=None)
        sortie._start_search()
        assert not sortie.along_report
    finally:
        sortie.close()


def test_following_the_bearing_ends_with_a_reason_when_the_whole_route_is_done():
    from types import SimpleNamespace
    sortie = _afloat_sortie(gps_mode='report', report=ReportSettings(seed=5))
    try:
        _run(sortie, .2)
        sortie.controller = SimpleNamespace(target_xy=sortie.gps_fix.copy(), camera=None, step=lambda: None,
                                            readings=lambda: dict(distance=1.))   # 자리마다 바로 도착
        sortie.person_camera = SimpleNamespace(
            seen=False, settings=sortie.settings.person_camera, update=lambda data: False, close=lambda: None,
            gimbal=SimpleNamespace(pan=0., mount=lambda data: np.zeros(3)))
        sortie._start_search()
        route = sortie.report.search_route(*sortie._search_limits(), sortie.settings.search_radius, SEARCH_LEG)
        for point in route:
            sortie.step()
            np.testing.assert_allclose(sortie.controller.target_xy, point)
        assert sortie.stage == SortieStage.SEARCH
        sortie.step()
        assert sortie.stage == SortieStage.FAILED and '신고 방향을 따라' in sortie.failure.message
    finally:
        sortie.close()


def test_report_comes_only_after_the_passerby_has_pointed_at_the_victim():
    sortie = RescueSortie(settings=SortieSettings(launch_delay=.05, victim_range=40., rescue=False, gps_mode='report'))
    seen = []
    while sortie.report is None:
        assert sortie.stage == SortieStage.STOWED and sortie.gps_fix is None
        seen.append(sortie.shore.phase_name())
        sortie.step()
    assert {'walk', 'spot'} <= set(seen) and 'push' not in seen
    first = sortie.report
    _run(sortie, .1)
    assert sortie.report is first   # 신고는 한 번만 받는다
    sortie.close()


def test_auto_and_manual_get_no_report():
    for mode in ('auto', 'manual'):
        sortie = _afloat_sortie(gps_mode=mode)
        _run(sortie, .1)
        assert sortie.report is None
        sortie.close()


def test_gps_mode_must_be_known():
    with pytest.raises(ValueError):
        SortieSettings(gps_mode='click')
