"""YOLO 검출기의 계산 부분 (모델·GPU 없이). 전체 동작은 run_sim --detector yolo 로 확인한다."""
import math

import numpy as np
import pytest

from sim.robot import pose_detector as pd
from sim.robot.person_camera import CameraPose

# 서 있는 사람: 몸 앞 = +x, 왼쪽 = +y
SHAPE = np.array([[.1, 0, 0], [.08, .03, .03], [.08, -.03, .03], [0, .08, 0], [0, -.08, 0], [0, .2, -.25], [0, -.2, -.25]])
SHAPE = SHAPE - SHAPE[:5].mean(axis=0)


def camera():
    return CameraPose(np.zeros(3), np.array([1., 0, 0]), np.array([0, 0, 1.]), np.array([0, -1., 0]), 670., 640, 360)


def seen(yaw, center=(6., .5, 0.)):
    c, s = math.cos(yaw), math.sin(yaw)
    points = SHAPE @ np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]]) + center
    return np.array([camera().project(p)[:2] for p in points])


@pytest.mark.parametrize('deg', range(0, 360, 45))
@pytest.mark.parametrize('side', (0., .5, 2.5))   # 2.5 = 화면 가장자리
def test_yaw_from_face_and_shoulders(deg, side):
    yaw = pd.fit_yaw(SHAPE, seen(math.radians(deg), (6., side, 0.)), np.ones(7), 6., camera())
    assert abs(math.remainder(yaw - math.radians(deg), 2 * math.pi)) < math.radians(6)


def test_yaw_needs_a_shoulder_and_a_matching_shape():
    weight = np.ones(7)
    weight[5:] = .1
    assert pd.fit_yaw(SHAPE, seen(0.), weight, 6., camera()) is None
    assert pd.fit_yaw(SHAPE, seen(0.) * 5, np.ones(7), 6., camera()) is None


def person(xy, level='UNKNOWN'):
    p = pd.Person(1)
    p.xy, p.sigma, p.judge.level = np.array(xy, float), .1, level
    return p


def test_choose_skips_normal_and_prefers_danger():
    near, far, normal = person((4., 0.)), person((6., 0.), 'DANGER'), person((5., 0.), 'NORMAL')
    here = np.array([5., 0.])
    assert pd.choose([near, normal], (here, 3.)) is near
    assert pd.choose([near, far, normal], (here, 3.)) is far
    assert pd.choose([normal], (here, 3.)) is None
    assert pd.choose([near], (np.array([20., 0.]), 3.)) is None and pd.choose([near], None) is None


def test_people_keep_their_number_when_they_move():
    people = pd.People()
    box, joints = (0, 0, 10, 10), np.zeros((17, 3))
    def look(t, places):
        found = people.match(t, [(np.array(p, float), .1) for p in places])
        for p, xy in zip(found, places):
            p.see(t, box, joints, 10., 670., xy, .1, (0., 1.))
        return [p.number for p in found]
    assert look(0., [(0, 0), (8, 0)]) == [1, 2]
    assert look(.2, [(8.1, 0), (.1, 0)]) == [2, 1]      # 순서가 바뀌어도
    assert look(1., [(8.5, 0), (30, 0)]) == [2, 3]
    assert look(100., [(8.5, 0)]) == [4]                # 오래 안 보이면 새 사람


def test_body_pixels_skip_the_water_behind():
    depth = np.full((360, 640), 40.)
    depth[100:120, 200:210] = 6.
    joints = np.array([[205., 105., .9], [230., 105., .9], [204., 110., .9], [206., 112., .1]])   # 둘째 점은 물 위
    z, rows, cols = pd.body_pixels(depth, (195., 95., 235., 125.), joints)
    assert z == 6. and cols.max() < 210 and rows.min() >= 100
    z, *_ = pd.body_pixels(depth, (198., 98., 212., 122.), joints[:0])
    assert z == 6.
    assert pd.body_pixels(depth, (700., 95., 720., 125.), joints) is None


def test_two_records_of_one_person_are_merged():
    people = pd.People()
    a, b = solid((0., 0.), 'DANGER'), solid((.3, 0.))
    a.number, b.number, a.time, b.time = 1, 2, 1., 1.
    people.known, people.count = [a, b], 2
    assert people.match(1.2, [(np.array([.3, 0.]), .1)]) == [a] and people.known == [a]


def test_one_frame_is_not_solid():
    p = pd.Person(1)
    for k, t in enumerate((0., .2, .4)):
        p.see(t, (0, 0, 10, 10), np.zeros((17, 3)), 10., 670., (0., 0.), .1, (0., 1.))
        assert p.solid == (k == 2)
    p.see(9., (0, 0, 10, 10), np.zeros((17, 3)), 10., 670., (0., 0.), .1, (0., 1.))
    assert not p.solid


class Approach:
    """구조 접근 중인 검출기 (모델·화면 없이 고르기만)."""

    def __new__(cls, target=None, tracked=None):
        from types import SimpleNamespace as N
        from sim.robot.person_camera import PersonCameraSettings, PersonTracker
        d = object.__new__(pd.YoloPersonDetector)
        settings = PersonCameraSettings()
        tracker = PersonTracker(settings)
        if tracked is not None:
            tracker.update(0., tracked, .1)
        camera = N(settings=settings, tracker=tracker, keypoint_trackers={}, initial_guess=np.zeros(2))
        camera.estimate = lambda: camera.tracker.position(0.)
        d.settings = settings
        d.sortie, d.mission = None, N(person_camera=camera, stage=N(value='APPROACH'))
        d.target, d.danger_xy, d.reported = target, None, np.zeros(2)
        return d


def solid(xy, level='UNKNOWN'):
    p = person(xy, level)
    p.times = [0., .2, .4]
    return p


def test_approach_ignores_a_single_frame_and_switches_to_the_real_victim():
    wrong, real = solid((9., 0.)), solid((1., 0.), 'DANGER')
    assert Approach()._pick([person((1., 0.))], 'APPROACH') is None
    d = Approach(target=wrong, tracked=(9., 0.))
    assert d._pick([wrong], 'APPROACH') is wrong
    assert d._pick([wrong, real], 'APPROACH') is real and not d.camera.tracker.started


def test_restart_returns_to_where_the_victim_was():
    d = Approach(tracked=(50., 0.))
    d._restart()
    assert np.allclose(d.camera.initial_guess, 0.) and not d.camera.tracker.started
    d.danger_xy = np.array([2., 1.])
    d._restart()
    assert np.allclose(d.expected()[0], (2., 1.))


def test_tow_only_follows_people_beside_the_handle():
    victim, bather = solid((10., .5)), solid((25., 0.), 'DANGER')
    d = Approach(target=bather, tracked=(25., 0.))
    d.danger_xy = np.array([10., 0.])       # 견인 중 detect 가 손잡이 자리로 둔다
    assert d._pick([bather], 'TOW') is None           # 익수자가 화면 밖이어도 해변 사람으로 넘어가지 않는다
    assert d._pick([bather, victim], 'TOW') is victim


def test_tow_forgets_a_stale_track_and_keeps_the_handle_as_home():
    from types import SimpleNamespace as N
    d = Approach(tracked=(25., 0.))
    d.mission.stage.value = 'TOW'
    d.mission.grasp = N(target_site=0)
    d.mission.world = N(data=N(site_xpos=np.array([[10., 0., 0.]])))
    d.people, d.stats = pd.People(), dict(frames=0, people=0)
    d._predict = lambda image: ([], [])
    pose = camera()
    d.detect((None, None, None), pose, N(time=1.))
    assert d.camera.tracker.started                   # 잠깐 안 보이는 것은 그대로 둔다
    d.detect((None, None, None), pose, N(time=10.))
    assert not d.camera.tracker.started and np.allclose(d.camera.initial_guess, (10., 0.))
    d.mission.world.data.site_xpos[0, 0] = 12.        # 배가 움직이면 따라간다
    d.detect((None, None, None), pose, N(time=10.2))
    assert np.allclose(d.camera.initial_guess, (12., 0.))
    d.mission.stage.value = 'GRAB'                    # 손이 풀리면 마지막 손잡이 자리에서 다시 찾는다
    assert np.allclose(d.home(), (12., 0.))


def test_people_far_from_gps_are_ignored_until_the_gps_spot_was_searched():
    from types import SimpleNamespace as N
    d = Approach()
    d.sortie = N(mission=None, person_camera=d.mission.person_camera, gps_fix=np.array([100., 0.]), _search_since=None,
                 _search_center=np.array([100., 0.]), stage=N(value='TRANSIT'), settings=N(search_radius=60.))
    swimmer, victim = solid((75., 0.), 'DANGER'), solid((98., 0.))
    assert d._pick([swimmer], 'SAIL') is None and d._pick([swimmer, victim], 'SAIL') is victim
    d.sortie._search_since, d.sortie.stage.value = 30., 'SEARCH'      # GPS 자리에 없었다 → 넓게 찾는다
    assert d._pick([swimmer], 'SAIL') is swimmer
