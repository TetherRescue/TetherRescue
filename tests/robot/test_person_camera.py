"""카메라로 익수자 찾기 0단계: 회전대 카메라, 정답 검출, 스테레오 거리, 몸 비율로 손 추정, 추적, 잡기 구조."""
import math

import numpy as np
import pytest

mujoco = pytest.importorskip('mujoco')

from sim import config
from sim.robot.person_camera import (BodyPrior, PersonCamera, PersonCameraSettings, PersonTracker,
                                     StereoRange)
from sim.world.hold_mission import build_hold_mission


def _can_render():
    try:
        mujoco.Renderer(mujoco.MjModel.from_xml_string('<mujoco/>'), 8, 8).close()
        return True
    except Exception:   # 화면 장치(OpenGL)가 없는 환경
        return False


needs_camera = pytest.mark.skipif(not _can_render(), reason='카메라 영상을 그릴 OpenGL 이 없음')
EXACT = PersonCameraSettings(disparity_sigma_px=0.0)


def _camera_at(start, settings=EXACT, frames=20):
    """배를 start 에 두고 (물리는 돌리지 않고) 카메라만 frames 장 찍는다."""
    mission = build_hold_mission(start=start)
    world = mission.world
    camera = PersonCamera(world, mission.robot, settings=settings, initial_guess=(1., 1.))
    for _ in range(frames):
        camera.update(world.data)
        world.data.time += 1. / camera.settings.update_hz
    return mission, camera


def _hand(mission):
    return mission.world.data.site_xpos[mission.grasp.hand_site, :2]


def _true_yaw(world):
    """사람이 처음 자세(qpos0)에서 수직축으로 돈 각 = BodyPrior 의 yaw 정의. 몸 좌표 x 로 재면 선 사람(몸 x 가 하늘)은
    방향이 뒤집힌다 (2026-12-07 잡기 흐름으로 옮기며 확인: 누운 사람에서만 둘이 같았다)."""
    model, data = world.model, world.data
    start = mujoco.MjData(model)
    mujoco.mj_forward(model, start)
    body = model.body(config.Names.HUMAN_BODY).id
    turn = data.xmat[body].reshape(3, 3) @ start.xmat[body].reshape(3, 3).T
    return math.atan2(turn[1, 0], turn[0, 0])


@needs_camera
def test_gimbal_pose_matches_rendered_camera():
    mission, camera = _camera_at((10., 3.), frames=1)
    data = mission.world.data
    _, _, pose = camera.gimbal.render(data)
    rendered = camera.gimbal.renderer.scene.camera
    position = (np.asarray(rendered[0].pos) + np.asarray(rendered[1].pos)) / 2
    assert position == pytest.approx(pose.position, abs=1e-4)
    assert np.asarray(rendered[0].forward) == pytest.approx(pose.forward, abs=1e-4)
    # 회전대 자리 = 배 카메라 자리, 시야각은 그리는 동안만 바꾸고 되돌린다
    assert pose.position == pytest.approx(data.cam_xpos[mission.robot.camera_id])
    assert mission.world.model.vis.global_.fovy != pytest.approx(EXACT.fovy_deg)
    camera.close()


@needs_camera
def test_detector_finds_only_the_victim_and_its_head():
    mission, camera = _camera_at((10., 3.), frames=3)
    detection = camera.detection
    assert detection is not None and detection.pixels > 50
    u, v, visible = detection.keypoints['head']
    u0, v0, u1, v1 = detection.box
    assert visible and u0 <= u <= u1 and v0 <= v <= v1
    head = mission.world.data.geom_xpos[mission.world.model.geom(config.Names.HUMAN_HEAD_GEOM).id]
    pu, pv, _ = camera.pose.project(head)
    assert math.hypot(pu - u, pv - v) < 8
    camera.close()


@needs_camera
@pytest.mark.parametrize('start, tolerance', [((6., .5), .1), ((.5, 6.), .1), ((-5., -3.), .15), ((10., 3.), .1)])
def test_hand_found_within_ten_centimetres_without_stereo_noise(start, tolerance):
    """손이 보이든(그 화소 깊이) 안 보이든(머리 + 몸 방향 + 몸 비율) 0.1 m 안.

    MakeHuman 몸(2026-12-07)은 쉬는 자세 팔이 수면 아래라 머리만 보이고, 몸 방향은 머리카락 → 얼굴 방향으로 잡는다.
    비스듬히 뒤(-5, -3)에서는 얼굴이 조금만 보여 방향이 14° 틀어지고 0.45 m 앞 잡는 점이 옆으로 9 cm 밀린다
    (2026-12-10 측정: 24 방향 최대 15.5°) → 이 시점만 0.15 m.
    """
    mission, camera = _camera_at(start)
    assert np.linalg.norm(camera.hand_estimate('hand_l') - _hand(mission)) < tolerance
    camera.close()


def test_stereo_error_grows_with_distance_squared():
    stereo = StereoRange(PersonCameraSettings())
    near, far = stereo.sigma(3., 672.), stereo.sigma(30., 672.)
    assert far == pytest.approx(100 * near)
    assert near < .03            # 발사 거리(약 3 m) 에서 3 cm 미만
    assert StereoRange(EXACT).sigma(30., 672.) == 0


@needs_camera
def test_body_prior_places_hand_exactly_from_true_head_and_yaw():
    mission = build_hold_mission(start=(10., 3.))
    world = mission.world
    prior = BodyPrior(world)
    data = world.data
    yaw = _true_yaw(world)
    head = data.geom_xpos[world.model.geom(config.Names.HUMAN_HEAD_GEOM).id, :2]
    assert prior.place('hand_l', head, yaw) == pytest.approx(_hand(mission), abs=1e-6)


@needs_camera
def test_body_yaw_from_arms_when_torso_and_legs_are_under_water():
    """몸통·다리가 안 보여도 (하나개 서서 허우적대는 사람) 머리 → 왼팔·오른팔 방향으로 몸 yaw 를 찾는다."""
    from sim.robot.person_camera import _arm_geoms
    mission = build_hold_mission(start=(10., 3.))
    world = mission.world
    prior = BodyPrior(world)
    model, data = world.model, world.data
    body = model.body(config.Names.HUMAN_BODY).id
    yaw = _true_yaw(world)
    head = data.geom_xpos[model.geom(config.Names.HUMAN_HEAD_GEOM).id, :2]
    arms = {f'arm_{side}': data.geom_xpos[_arm_geoms(model, model.body_rootid[body], side)].mean(0)[:2]
            for side in ('l', 'r')}
    for turn in (0., 1.2, -2.5):   # 사람을 머리 둘레로 turn 만큼 더 돌린 것처럼
        c, s = math.cos(turn), math.sin(turn)
        turned = {name: head + np.array([[c, -s], [s, c]]) @ (point - head) for name, point in arms.items()}
        found = prior.yaw_from_arms(head, turned)
        assert math.cos(found - (yaw + turn)) == pytest.approx(1., abs=1e-6)
        # 한 팔만 보여도 같고, 좌우를 바꾸면 다른 방향 (뒤바뀌지 않는다)
        assert math.cos(prior.yaw_from_arms(head, {'arm_l': turned['arm_l']}) - (yaw + turn)) == pytest.approx(1., abs=1e-6)
    swapped = prior.yaw_from_arms(head, {'arm_l': arms['arm_r']})
    assert math.cos(swapped - yaw) < 0.
    assert prior.yaw_from_arms(head, {}) is None


def test_tracker_keeps_moving_estimate_when_measurements_stop():
    tracker = PersonTracker(PersonCameraSettings(measure_sigma=.01))
    for k in range(30):
        tracker.update(k * .1, (k * .1 * .5, 2.), 0.)
    assert tracker.state[2] == pytest.approx(.5, abs=.05)
    # 2 초 동안 못 봐도 같은 속도로 예측한다 (파도에 가려진 동안)
    assert tracker.position(4.9) == pytest.approx((4.9 * .5, 2.), abs=.05)


@needs_camera
def test_gimbal_keeps_looking_at_person_while_boat_turns_around():
    mission, camera = _camera_at((10., 3.), frames=5)
    data, model = mission.world.data, mission.world.model
    free = model.jnt_qposadr[model.body_jntadr[mission.robot.body_id]]
    for step in range(30):    # 3 초 동안 배를 180° 돌린다 (물리 없이 자세만)
        yaw = math.pi * (step + 1) / 30
        data.qpos[free + 3:free + 7] = (math.cos(yaw / 2), 0, 0, math.sin(yaw / 2))
        mujoco.mj_forward(model, data)
        camera.update(data)
        data.time += .1
        assert camera.detection is not None
    camera.close()


def test_settings_reject_bad_values():
    with pytest.raises(ValueError):
        PersonCameraSettings(fovy_deg=0)
    with pytest.raises(ValueError):
        PersonCameraSettings(tilt_min_deg=5.)
    with pytest.raises(ValueError):
        PersonCameraSettings(disparity_sigma_px=-1.)
    with pytest.raises(ValueError):
        PersonCameraSettings(yaw_smoothing=1.5)


def _run(mission, limit=120.):
    while mission.world.data.time < limit and not mission.arrived and not mission.failed:
        mission.step()
    return mission


@needs_camera
def test_hold_rescue_with_camera_only():
    """사람 위치를 정답 대신 카메라로: 신고 위치(3 m 어긋남)를 보고 출발해 찾고, 잡게 하고, 끌고 온다."""
    mission = _run(build_hold_mission(start=(15., 3.), camera=True), limit=200.)
    assert mission.arrived, mission.failure
    assert mission.readings()['held']
    assert mission.person_camera.seen_frames > 0.9 * mission.person_camera.frames

