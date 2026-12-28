"""장애물 분할 검출기·학습 라벨의 계산 부분 (모델·GPU 없이). 전체 동작은 run_sim --obstacle-model 로 확인한다."""
import math
from types import SimpleNamespace as N

import numpy as np
import pytest

from sim import config
from sim.robot import obstacle_detector as od
from sim.robot.obstacle import PERSON_MEMORY, AvoidSettings, ObstacleMemory, choose_heading

FORWARD_X = np.column_stack([[0., -1., 0.], [0., 0., 1.], [-1., 0., 0.]])   # +x 를 보는 카메라 (오른쪽·위·뒤)


def test_mask_points_give_the_nearest_world_point_of_each_column():
    depth, mask = np.full((360, 640), 50.), np.zeros((360, 640), bool)
    mask[170:190, 320:330] = True
    depth[180:190, 320:330] = 10.
    points = od.mask_points(mask, depth, 434., np.array([5., 0., 1.]), FORWARD_X)
    assert points.shape == (10, 3) and np.allclose(points[:, 0], 15.)
    assert (np.abs(points[:, 1]) < .3).all() and (points[:, 1] <= 0).all()      # 화면 오른쪽 = −y
    shifted = od.mask_points(mask, depth, 434., np.array([5., 0., 1.]), FORWARD_X, shift=-.02)
    assert np.allclose(shifted[:, 0], 5. + 12.5)
    depth[180:190, 320:325] = .16                              # 영역에 섞인 배 자신의 뱃머리
    assert (od.mask_points(mask, depth, 434., np.array([5., 0., 1.]), FORWARD_X)[:, 0] > 10.).all()


def test_far_objects_never_jump_next_to_the_boat_by_range_noise():
    depth, mask = np.full((360, 640), 80.), np.ones((360, 640), bool)
    for shift in (-.03, -.0144, .0144, .03):          # 약 3~6 σ
        points = od.mask_points(mask, depth, 434., np.zeros(3), FORWARD_X, shift=shift)
        assert len(points) == 0 or points[:, 0].min() > 20.


def _sensor(found, spots):
    shared = N(session=N(world=N(model=N(cam_fovy=[45.]))), noise=0., rng=np.random.default_rng(0),
               collector=N(shoot=lambda *a: (None, None, np.full((360, 640), 10.), None, 434.)),
               predict=lambda image: found, count=lambda *a: None, victim_spots=lambda: spots)
    return od.YoloObstacleSensor(shared, N(camera_id=0), AvoidSettings())


def test_sensor_separates_rocks_from_people_and_leaves_the_victim_out():
    left, right = np.zeros((360, 640), bool), np.zeros((360, 640), bool)
    left[175:185, 100:130] = right[175:185, 500:530] = True
    data = N(cam_xpos=np.array([[0., 0., config.WaterParams.SURFACE_Z + .3]]), cam_xmat=FORWARD_X.reshape(1, 9))
    (rocks, keep), (people, seconds) = _sensor([(od.ROCK, left), (od.PERSON, right)], []).look(data)
    assert len(rocks) == len(people) == 30 and keep is None and seconds == PERSON_MEMORY
    victim = people.mean(axis=0)
    (rocks, _), (people, _) = _sensor([(od.ROCK, left), (od.PERSON, right)], [victim]).look(data)
    assert len(rocks) == 30 and len(people) == 0


def test_moving_people_are_forgotten_sooner_than_rocks():
    memory = ObstacleMemory(8.)
    memory.add(0., [(1., 0.)])
    memory.add(0., [(2., 0.)], PERSON_MEMORY)
    memory.forget(1.)
    assert len(memory.points) == 2
    memory.forget(3.)
    assert np.allclose(memory.points, [(1., 0.)])


def test_a_narrow_gap_is_used_only_when_there_is_no_wide_way():
    wall = [(2., y) for y in np.arange(-30., 30.1, .5) if abs(y - 3.) > 2.]     # 바로 앞 벽, 폭 약 4 m 틈 하나
    wide = AvoidSettings(clearance=2.5, tight_clearance=2.5, lookahead=15.)
    tight = AvoidSettings(clearance=2.5, tight_clearance=1.2, lookahead=15.)
    assert abs(choose_heading((0., 0.), (40., 0.), wall, wide)[0]) > math.radians(90)      # 뒤로 돌아간다
    heading = choose_heading((0., 0.), (40., 0.), wall, tight)[0]
    assert math.radians(30) < heading < math.radians(75)                                   # 틈으로 지나간다


def test_labels_join_broken_pieces_and_drop_specks():
    pytest.importorskip('cv2')
    from sim.robot.obstacle_data import polygons, seg_line, tilted_frame
    mask = np.zeros((360, 640), bool)
    mask[100:120, 100:110] = mask[100:120, 112:122] = True     # 물결에 2 px 끊김
    mask[300, 300] = True
    found = polygons(mask)
    assert len(found) == 1 and found[0][:, 0].min() == 100 and found[0][:, 0].max() == 121
    values = np.array(seg_line(1, found[0]).split(), float)
    assert values[0] == 1 and (values[1:] <= 1).all()
    frame = tilted_frame(np.array([1., 0., 0.]), .2)
    assert np.allclose(frame.T @ frame, np.eye(3)) and np.allclose(-frame[:, 2], (1., 0., 0.))


def test_parking_the_camera_while_avoiding_ends_the_avoidance():
    from sim.world.hold_mission import HoldMission
    mission = object.__new__(HoldMission)
    camera, memory = object(), object()
    mission.controller, mission._parked_camera = N(camera=camera, memory=memory, avoiding=True), None
    mission._park_camera()
    assert mission.controller.camera is None and not mission.controller.avoiding
    assert mission._parked_camera == (camera, memory)
