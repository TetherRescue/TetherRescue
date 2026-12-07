"""자세추정 표준 17점(COCO keypoints) 표시점과 항로 수영자를 검사한다 (담당: 태수)."""
import math

import numpy as np
import pytest

mujoco = pytest.importorskip('mujoco')

from sim import config
from sim.world import keypoints as K, mh_body
from sim.world.bathers import LAYOUT, Motions, ROUTE_SWIMMER_SPAN, route_swimmer_layout, skeleton, solve
from sim.world.coast_map import CoastalMap
from sim.world.human import Human
from sim.world.victim import make_victim
from sim.world.world import advance_world, build_world

SURFACE = config.WaterParams.SURFACE_Z
COCO = ('nose', 'left_eye', 'right_eye', 'left_ear', 'right_ear', 'left_shoulder', 'right_shoulder',
        'left_elbow', 'right_elbow', 'left_wrist', 'right_wrist', 'left_hip', 'right_hip',
        'left_knee', 'right_knee', 'left_ankle', 'right_ankle')


class _Camera:
    """시험용 카메라: 원점 위 4 m 에서 바로 아래(−z)를 본다. 화면 위쪽 = 월드 +y, 오른쪽 = 월드 +x."""
    REQUIRES = {}
    NAME = 'keypoint_test_camera'

    def build(self, spec):
        spec.worldbody.add_camera(name=self.NAME, pos=(0, 0, 4.), quat=(1, 0, 0, 0), fovy=60)

    def bind(self, model):
        pass

    def add_forces(self, model, data, acc):
        pass


def _rotate(quat, vector):
    out = np.zeros(3)
    mujoco.mju_rotVecQuat(out, np.asarray(vector, dtype=float), np.asarray(quat, dtype=float))
    return out


def test_names_and_skeleton_follow_the_coco_standard():
    assert K.NAMES == COCO
    assert len(K.SKELETON) == 19
    assert all(0 <= a < 17 and 0 <= b < 17 and a != b for a, b in K.SKELETON)
    # 모든 점이 뼈대로 이어진다
    assert {i for pair in K.SKELETON for i in pair} == set(range(17))


def test_rest_human_has_17_hidden_sites_on_its_face_and_joints():
    human = Human(position=(1., 2., 3.), yaw=.7)
    world = build_world(parts=[human], gravity=0)
    model, data = world.model, world.data
    assert K.people(model) == [config.Names.HUMAN_BODY]
    ids = K.site_ids(model, config.Names.HUMAN_BODY)
    # 사이트 그룹 5: 뷰어·카메라 기본 설정에서 안 보인다 (학습 영상에 점이 찍히지 않게)
    assert set(model.site_group[ids]) == {K.SITE_GROUP}
    assert not mujoco.MjvOption().sitegroup[K.SITE_GROUP]
    points = K.world_points(model, data, config.Names.HUMAN_BODY)
    np.testing.assert_allclose(points, data.site_xpos[ids], atol=1e-12)
    rest = K.rest_points_b(human.length_scale)
    for i, name in enumerate(K.NAMES):
        np.testing.assert_allclose(points[i], data.xpos[human.body_id] + data.xmat[human.body_id].reshape(3, 3)
                                   @ rest[name], atol=1e-12, err_msg=name)
    # 눈·귀 점은 얼굴 형상 자리, 사람 +y 가 왼쪽
    detail = config.Names.HUMAN_DETAIL_PREFIX
    for name, geom in (('left_eye', 'eye_1'), ('right_eye', 'eye_-1'), ('left_ear', 'ear_1'), ('right_ear', 'ear_-1')):
        np.testing.assert_allclose(points[K.NAMES.index(name)], data.geom_xpos[model.geom(f'{detail}_{geom}').id],
                                   atol=1e-12, err_msg=name)
    left = data.xmat[human.body_id].reshape(3, 3)[:, 1]
    for joint in K.LIMB_JOINTS:
        gap = points[K.NAMES.index(f'left_{joint}')] - points[K.NAMES.index(f'right_{joint}')]
        assert gap @ left > 0, joint


def test_keypoint_sites_do_not_change_the_human_physics():
    world = build_world(parts=[Human()])
    human = world.parts[0]
    assert world.model.body_mass[human.body_id] == pytest.approx(config.Human.MASS)
    assert world.model.nsite == 17 and world.model.nbody == 2


def test_articulated_arm_keypoints_ride_on_the_arm_bodies():
    human = Human(articulated_arms=True)
    world = build_world(parts=[human], gravity=0)
    model, data = world.model, world.data
    for joint in human.arm_joints['l']:
        data.qpos[model.jnt_qposadr[joint]] = .4
    mujoco.mj_forward(model, data)
    points = K.world_points(model, data, config.Names.HUMAN_BODY)
    prefix = config.Names.HUMAN_ARM_BODY_PREFIX
    for name, link in (('left_shoulder', 'upper'), ('left_elbow', 'forearm'), ('left_wrist', 'hand')):
        np.testing.assert_allclose(points[K.NAMES.index(name)], data.xpos[model.body(f'{prefix}_l_{link}').id],
                                   atol=1e-12, err_msg=name)


def test_struggling_victim_keypoints_follow_the_drawn_limbs():
    from sim.water.water import Water

    human, struggle = make_victim((0., 0.), 0.)
    water = Water(waves=config.WaterParams.WAVES_CALM, floating_bodies=[config.Names.HUMAN_BODY], include_boat=False)
    world = build_world(parts=(water, human, struggle))
    seen = []
    for _ in range(4):
        for _ in range(150):
            advance_world(world)
        points = K.all_world_points(world)[config.Names.HUMAN_BODY]
        segments = struggle.limb_segments(world.data, struggle.intensity(world.data))
        # limb_segments: 한쪽마다 [위팔, 아래팔, 손, 허벅지, 정강이, 발]
        for side, base in (('left', 0), ('right', 6)):
            for name, index in (('shoulder', 0), ('elbow', 1), ('wrist', 2), ('hip', 3), ('knee', 4), ('ankle', 5)):
                np.testing.assert_allclose(points[K.NAMES.index(f'{side}_{name}')], segments[base + index][0],
                                           atol=1e-9, err_msg=f'{side}_{name}')
        seen.append(points[K.NAMES.index('left_wrist')].copy())
    # 허우적대는 동안 손목 점이 실제로 움직인다
    assert max(np.linalg.norm(a - b) for a, b in zip(seen, seen[1:])) > .05


def test_bather_keypoints_match_the_solved_pose():
    world = build_world(parts=[CoastalMap()], gravity=0)
    coast = world.parts[0]
    model, data = world.model, world.data
    data.time = 3.3
    coast.bathers.animate(model, data, force=True)
    mujoco.mj_forward(model, data)
    for b in LAYOUT[:6]:
        person = coast.bathers.name(b['index'])
        points = K.world_points(model, data, person)
        (root, *_limbs), hands = solve(coast.bathers.motions.pose(b['index'], data.time))
        np.testing.assert_allclose(points[K.NAMES.index('left_wrist')], hands['l'], atol=1e-9)
        np.testing.assert_allclose(points[K.NAMES.index('right_wrist')], hands['r'], atol=1e-9)
        nose = np.asarray(root[0]) + _rotate(root[1], mh_body.skeleton(skeleton().s).face['nose'])   # MakeHuman 얼굴
        np.testing.assert_allclose(points[0], nose, atol=1e-9)


def test_route_swimmer_crosses_the_route_between_launch_and_victim():
    start, goal = (-20., 0.), (-200., 0.)
    layout = route_swimmer_layout(start, goal)
    assert len(layout) == 1
    swimmer = layout[0]
    assert -200 + 20 < swimmer['x'] < -20 - 20 and swimmer['y'] == pytest.approx(0.)
    motions = Motions(layout, lambda x, y, t: SURFACE)
    sides, depth = set(), []
    for t in np.linspace(0., 90., 901):
        pose = motions.pose(0, t)
        x, y, z = pose['pos']
        assert abs(y) <= ROUTE_SWIMMER_SPAN + 1e-9 and abs(x - swimmer['x']) <= 1.5 + 1e-9
        sides.add(np.sign(round(y, 3)))
        depth.append(z - SURFACE)
    assert {-1., 1.} <= sides                     # 항로 양쪽을 오간다 (항로를 가로지른다)
    assert max(abs(d) for d in depth) < .1         # 수면에 떠서 헤엄친다
    # 항로가 짧으면 출항 지점·익수자 근처에 두지 않는다
    assert route_swimmer_layout((-20., 0.), (-50., 0.)) == ()


def test_route_swimmer_is_visual_only_and_has_keypoints():
    world = build_world(parts=[CoastalMap(route=((-20., 0.), (-200., 0.)))], gravity=0)
    model = world.model
    person = 'hanagae_route_swimmer_0'
    assert person in K.people(model)
    swimmer_geoms = [i for i in range(model.ngeom)
                     if (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, i) or '').startswith(person)]
    assert swimmer_geoms
    assert all(model.geom_contype[i] == 0 and model.geom_conaffinity[i] == 0 for i in swimmer_geoms)
    assert all(model.geom_group[i] == config.Groups.VISUAL for i in swimmer_geoms)
    # 경로를 주지 않으면 수영자가 없다 (다른 맵·시험은 그대로)
    assert not any('route_swimmer' in p for p in K.people(build_world(parts=[CoastalMap()], gravity=0).model))


def test_projection_lands_on_the_rendered_person():
    human = Human(position=(0., 0., 1.), yaw=math.pi / 2)    # 누워서 머리가 +y, 얼굴이 위 (카메라 쪽)
    world = build_world(parts=[human, _Camera()], gravity=0)
    model, data = world.model, world.data
    width, height = 320, 240
    renderer = mujoco.Renderer(model, height, width)
    option = mujoco.MjvOption()       # 배 카메라처럼 몸통·팔다리(PHYSICS 그룹)도 그린다
    option.geomgroup[config.Groups.PHYSICS] = 1
    try:
        renderer.update_scene(data, _Camera.NAME, option)
        renderer.enable_segmentation_rendering()
        segment = renderer.render().copy()
        renderer.disable_segmentation_rendering()
        renderer.enable_depth_rendering()
        depth_image = renderer.render().copy()
        renderer.disable_depth_rendering()
    finally:
        renderer.close()
    position, rotation, focal = K.camera_pose(model, data, _Camera.NAME, height)
    points = K.world_points(model, data, config.Names.HUMAN_BODY)
    uv, depth = K.project(points, position, rotation, focal, width, height)
    human_geoms = set(human.geom_ids.values())
    for name in ('nose', 'left_shoulder', 'right_shoulder', 'left_hip', 'right_hip', 'left_knee', 'right_knee'):
        u, v = uv[K.NAMES.index(name)].astype(int)
        hit = segment[v, u]
        assert hit[1] == mujoco.mjtObj.mjOBJ_GEOM and hit[0] in human_geoms, name
    # 머리(+y)는 화면 위쪽, 사람 왼쪽(−x 월드)은 화면 왼쪽
    assert uv[0, 1] < uv[K.NAMES.index('left_hip'), 1]
    assert uv[K.NAMES.index('left_shoulder'), 0] < uv[K.NAMES.index('right_shoulder'), 0]
    flags = K.visibility(uv, depth, width, height, depth_image)
    assert flags[0] == 2                                   # 위를 보는 코는 보인다
    labels = K.label_camera(world, _Camera.NAME, width, height, depth_image)
    entry = labels[config.Names.HUMAN_BODY]
    assert len(entry['keypoints']) == 51 and entry['num_keypoints'] == 17


def test_visibility_marks_outside_behind_and_occluded_points():
    uv = np.array([[10., 10.], [500., 10.], [np.nan, np.nan], [20., 20.]])
    depth = np.array([2., 2., -1., 3.])
    image = np.full((100, 100), 10.)
    image[20, 20] = 1.     # 그 화소 앞(1 m)에 다른 물체
    flags = K.visibility(uv, depth, 100, 100, image)
    assert flags.tolist() == [2, 0, 0, 1]
    entry = K.coco_entry(uv, flags)
    assert entry['keypoints'][3:9] == [0., 0., 0, 0., 0., 0]
    assert entry['num_keypoints'] == 2
