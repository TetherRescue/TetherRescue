"""자세추정 학습 데이터 만들기 (sim/robot/vision_data.py): 카메라 수식·라벨 형식."""
import math

import numpy as np
import pytest

from sim.robot import vision_data as V
from sim.world import keypoints


def test_free_camera_points_from_eye_to_target():
    eye, target = np.array([1., 2., 3.]), np.array([4., 6., 3.])
    lookat, distance, azimuth, elevation = V.free_camera(eye, target)
    assert np.allclose(lookat, target)
    assert distance == pytest.approx(5.)
    assert azimuth == pytest.approx(math.degrees(math.atan2(4, 3)))
    assert elevation == pytest.approx(0.)
    # MuJoCo 자유 카메라: 눈 = lookat − distance × (cos el cos az, cos el sin az, sin el)
    _, d, az, el = V.free_camera(eye, [1., 2., 0.])
    assert el == pytest.approx(-90.)
    with pytest.raises(ValueError):
        V.free_camera(eye, eye)


def test_camera_frame_projects_target_to_image_center_and_up_is_up():
    eye, target = np.array([0., 0., 2.]), np.array([10., 3., 0.])
    rotation = V.camera_frame(eye, target)
    assert np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-12)
    uv, depth = keypoints.project(np.array([target, target + [0, 0, 1.]]), eye, rotation, 300., 640, 360)
    assert uv[0] == pytest.approx([320., 180.])
    assert depth[0] == pytest.approx(np.linalg.norm(target - eye))
    assert uv[1, 1] < uv[0, 1]            # 위쪽 점은 화면 위 (y 작음)
    assert rotation[2, 0] == pytest.approx(0.)   # 오른쪽 축은 수평 → 화면이 기울지 않음


def test_turn_keeps_distance_and_changes_direction():
    eye, target = np.zeros(3), np.array([10., 0., 0.])
    look = V.turn(eye, target, math.radians(10), math.radians(-5))
    assert np.linalg.norm(look - eye) == pytest.approx(10.)
    assert math.degrees(math.atan2(look[1], look[0])) == pytest.approx(10.)
    assert math.degrees(math.asin(look[2] / 10)) == pytest.approx(-5.)


def test_yolo_line_is_normalized_and_drops_unlabeled_points():
    uv = np.tile([[320., 90.]], (17, 1))
    flags = np.full(17, 2)
    flags[3], flags[4] = 0, 1
    parts = V.yolo_line((300., 60., 340., 120.), uv, flags, 640, 360).split()
    assert len(parts) == 5 + 17 * 3
    assert parts[0] == '0'
    assert [float(p) for p in parts[1:5]] == pytest.approx([320 / 640, 90 / 360, 40 / 640, 60 / 360], abs=1e-6)
    k = lambda i: parts[5 + 3 * i:8 + 3 * i]
    assert [float(x) for x in k(3)] == [0., 0., 0.]
    assert k(4)[2] == '1' and float(k(4)[0]) == pytest.approx(.5)
    assert k(0)[2] == '2'


def test_person_box_joins_mask_and_visible_points_and_clips():
    mask = np.zeros((360, 640), bool)
    mask[100:110, 200:205] = True
    uv = np.full((17, 2), np.nan)
    flags = np.zeros(17, int)
    uv[0], flags[0] = (220., 95.), 2      # 보이는 점은 상자에 넣는다
    uv[1], flags[1] = (500., 300.), 1     # 가려진 점은 상자에 안 넣는다
    x0, y0, x1, y1 = V.person_box(mask, np.nan_to_num(uv), flags, 640, 360)
    assert (x0, y0) == pytest.approx((200 - V.BOX_PAD, 95 - V.BOX_PAD))
    assert (x1, y1) == pytest.approx((220 + V.BOX_PAD, 110 + V.BOX_PAD))
    edge = np.zeros((360, 640), bool)
    edge[0:20, 630:640] = True
    assert V.person_box(edge, np.zeros((17, 2)), np.zeros(17, int), 640, 360)[2] == 640.
    tiny = np.zeros((360, 640), bool)
    tiny[5, 5] = True
    assert V.person_box(tiny, np.zeros((17, 2)), np.zeros(17, int), 640, 360) is None
    assert V.person_box(np.zeros((360, 640), bool), np.zeros((17, 2)), np.zeros(17, int), 640, 360) is None


def test_flip_index_swaps_left_and_right_coco_points():
    flip = V.KPT_FLIP
    assert sorted(flip) == list(range(17))
    assert [flip[i] for i in flip] == list(range(17))   # 두 번 뒤집으면 제자리
    left = [i for i, n in enumerate(keypoints.NAMES) if n.startswith('left')]
    assert left and all(keypoints.NAMES[flip[i]] == keypoints.NAMES[i].replace('left', 'right') for i in left)
    assert 'kpt_shape: [17, 3]' in V.data_yaml('.')


def test_roles():
    assert V.role_of('human') == 'victim'
    assert V.role_of('hanagae_bather_3') == 'bather'
    assert V.role_of('hanagae_route_swimmer_0') == 'swimmer'
    assert V.role_of('shore_caller') == 'shore'
