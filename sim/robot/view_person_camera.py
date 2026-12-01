"""카메라로 익수자 찾기 시연 (담당: 동경): python -m sim.robot.view_person_camera [--env waves] [--struggle]

월미도 발사 구조를 사람 위치 정답 없이 카메라(person_camera.py)로만 한다.
오른쪽 아래 작은 화면 = 배 회전대 카메라가 본 영상:
  초록 상자 = 찾은 사람, 분홍 = 머리, 노랑 = 몸통, 하늘색 = 보인 손, 빨강 = 추정한 잡는 손 (물속이어도)
월미도 조립(build_wolmido, 가영)은 그대로 쓰고 카메라만 attach_person_camera 로 붙인다.

카메라 영상은 화면 창(GLFW)과 따로 EGL 로 그린다: 한 프로그램에서 둘이 같은 그래픽 장치를 쓰면
WSL 에서 멈춘 적이 있다 (2026-11-27 view_avoid). EGL 이 없으면 MUJOCO_GL 을 직접 정해서 실행한다.
"""
import os

os.environ.setdefault("MUJOCO_GL", "egl")

import argparse   # noqa: E402
import time   # noqa: E402

import mujoco   # noqa: E402
import numpy as np   # noqa: E402

from sim import config   # noqa: E402

GREEN, MAGENTA, YELLOW, CYAN, RED = (0, 255, 0), (255, 0, 255), (255, 255, 0), (0, 255, 255), (255, 40, 40)
CAMERA_INTERVAL = .2   # 작은 화면 갱신 간격 [실제 s]
INSET_STEP = 2         # 작은 화면은 카메라 영상을 2칸마다 1픽셀만 써서 절반 크기로 (큰 화면을 덜 가리게)


def _square(image, u, v, color, radius=4):
    height, width, _ = image.shape
    if not (np.isfinite(u) and np.isfinite(v)):
        return
    u, v = int(u), int(v)
    image[max(0, v - radius):min(height, v + radius + 1), max(0, u - radius):min(width, u + radius + 1)] = color


def _box(image, box, color):
    height, width, _ = image.shape
    u0, v0, u1, v1 = (int(x) for x in box)
    u0, v0, u1, v1 = max(0, u0 - 2), max(0, v0 - 2), min(width - 1, u1 + 1), min(height - 1, v1 + 1)
    # 두께 2픽셀: 작은 화면이 2칸마다 1픽셀만 써도 선이 남는다
    image[v0:v0 + 2, u0:u1 + 1] = image[v1 - 1:v1 + 1, u0:u1 + 1] = color
    image[v0:v1 + 1, u0:u0 + 2] = image[v0:v1 + 1, u1 - 1:u1 + 1] = color


def camera_image(mission):
    """회전대 카메라 색 영상에 찾은 사람·관절점·추정 손을 그린다 (H, W, 3)."""
    camera = mission.person_camera
    image, pose = camera.gimbal.render_color(mission.world.data)
    image = image.copy()
    detection = camera.detection
    if detection is not None:
        _box(image, detection.box, GREEN)
        colors = {"head": MAGENTA, "torso": YELLOW}
        for name, (u, v, visible) in detection.keypoints.items():
            if visible:
                _square(image, u, v, colors.get(name, CYAN))
    hand = camera.hand_estimate('hand_l' if mission.grasp.hand == 'left' else 'hand_r')
    if hand is not None:
        u, v, ahead = pose.project(np.array([hand[0], hand[1], config.WaterParams.SURFACE_Z]))
        if ahead:
            _square(image, u, v, RED, 6)
    return image   # 위쪽이 첫 줄 그대로 (viewer.set_images 가 화면 창 순서로 뒤집는다)


def run(env, struggle, speed):
    import mujoco.viewer

    from sim.robot.person_camera import PersonCamera
    from sim.world.rope_visual import draw_rope
    from sim.world.struggle import Struggle
    from sim.world.view_launch import FRAME, TEXT_INTERVAL, Playback
    from sim.world.view_wolmido import build_wolmido, upload_wave
    from sim.world.wave_visual import WaveSurface

    mission, _ = build_wolmido(env, struggle=struggle)
    world = mission.world
    # 신고 위치 = 사람 손 + (3, −2) m: 정답을 주지 않으려고 일부러 어긋나게
    report = world.data.site_xpos[mission.grasp.hand_site, :2] + np.array([3., -2.])
    mission.attach_person_camera(PersonCamera(world, mission.robot, initial_guess=report))
    wave = next((part for part in world.parts if isinstance(part, WaveSurface)), None)
    struggle_part = next((part for part in world.parts if isinstance(part, Struggle)), None)
    settings = mission.person_camera.settings
    inset_w, inset_h = -(-settings.image_width // INSET_STEP), -(-settings.image_height // INSET_STEP)

    def follow(camera):
        # 큰 화면은 배와 사람을 둘 다 보이게 따라간다. 바다 쪽에서 해변을 보는 방향이라 대관람차 같은 육지 물체가 앞을 가리지 않는다.
        # 방향(azimuth·elevation)은 처음에만 정하므로 마우스로 돌려 볼 수 있다.
        boat = world.data.xipos[mission.robot.body_id]
        person = world.data.site_xpos[mission.grasp.hand_site]
        camera.lookat[:] = (boat + person) / 2
        camera.lookat[2] = .5
        camera.distance = max(10., .9 * float(np.linalg.norm(boat[:2] - person[:2])) + 6.)

    with mujoco.viewer.launch_passive(world.model, world.data) as viewer:
        viewer.opt.geomgroup[config.Groups.PHYSICS] = 1
        viewer.cam.azimuth, viewer.cam.elevation = 20., -35.
        follow(viewer.cam)
        playback = Playback(speed, world.model.opt.timestep)
        text_due = camera_due = wave_due = 0.
        inset = None
        while viewer.is_running():
            started = time.monotonic()
            with viewer.lock():
                if not mission.failed and not mission.arrived:
                    playback.advance(mission.step)
                follow(viewer.cam)
                viewer.user_scn.ngeom = 0
                draw_rope(viewer.user_scn, world.model, world.data, mission.rope)
                if struggle_part is not None:
                    struggle_part.draw(viewer.user_scn, world.model, world.data)
                wave_now = wave is not None and started >= wave_due
                if wave_now:
                    wave.update(world.model, world.data.time)
                if started >= camera_due:
                    camera_due = started + CAMERA_INTERVAL
                    inset = np.ascontiguousarray(camera_image(mission)[::INSET_STEP, ::INSET_STEP])
            if wave_now:
                wave_due = upload_wave(viewer, wave, started)
            if inset is not None:
                viewport = viewer.viewport
                width = viewport.width if viewport is not None else 1280
                rect = mujoco.MjrRect(max(0, width - inset_w - 10), 10, inset_w, inset_h)
                viewer.set_images((rect, inset))
            if started >= text_due:
                text_due = started + TEXT_INTERVAL
                state = mission.readings()
                status = mission.failure.code.value if mission.failed else 'COMPLETE' if mission.arrived else state['phase']
                landing = state['landing']
                estimate = state['person_estimate']
                viewer.set_texts([(mujoco.mjtFontScale.mjFONTSCALE_150, mujoco.mjtGridPos.mjGRID_TOPLEFT,
                                   f'Camera rescue - {env} (x{speed:g})\nPhase\nTime\nPerson seen\nFrames seen\n'
                                   'Hand estimate error\nLanding miss\nHeld',
                                   f"\n{status}\n{world.data.time:.1f} s\n{state['person_seen']}\n"
                                   f"{state['person_frames']}\n"
                                   + ('-' if estimate is None else f"{state['hand_estimate_error']:.2f} m")
                                   + '\n' + (f"{landing['grip_to_hand']:.2f} m" if landing else '-')
                                   + f"\n{state['held']}")])
            viewer.sync()
            time.sleep(max(0., FRAME - (time.monotonic() - started)))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--env', choices=tuple(config.Wolmido.ENVIRONMENTS), default='waves')
    parser.add_argument('--struggle', action='store_true', help='사람이 허우적대고 손을 흔든다')
    parser.add_argument('--speed', type=float, default=1.)
    args = parser.parse_args()
    run(args.env, args.struggle, args.speed)


if __name__ == '__main__':
    main()
