"""카메라로 익수자 찾기 시연 (담당: 동경): python -m sim.robot.view_person_camera [--env waves] [--struggle]

월미도 발사 구조를 사람 위치 정답 없이 카메라(person_camera.py)로만 한다.
기본은 "기록 후 재생"이다 (recording.py): 화면 없이 끝까지 계산하며 장면을 기록하고, 다 되면 부드럽게 재생한다.
기록은 results/person_camera/replay_<env>.npz 에 남으므로 다시 볼 때는 --replay 로 계산 없이 바로 본다.
  --live   예전처럼 계산하면서 바로 본다 (물 힘 계산이 실시간을 겨우 따라가 끊겨 보인다)
  --replay results/person_camera/replay_waves.npz   기록만 재생
재생 키: Space 멈춤/계속, ←/→ 5초 앞뒤, ↑/↓ 배속 2배/절반, Home 처음부터, F9 파도 수면 움직임 켜기/끄기 (기본 끔:
WSL 에서는 수면을 올릴 때마다 창이 약 0.1초 멈춰 끊겨 보인다).

오른쪽 위 작은 화면 = 배 회전대 카메라가 본 영상:
  초록 상자 = 찾은 사람, 분홍 = 머리, 노랑 = 몸통, 하늘색 = 보인 손, 빨강 = 추정한 잡는 손 (물속이어도)
월미도 조립(build_wolmido, 가영)은 그대로 쓰고 카메라만 attach_person_camera 로 붙인다.

카메라 영상은 화면 창(GLFW)과 따로 EGL 로 그린다: 한 프로그램에서 둘이 같은 그래픽 장치를 쓰면
WSL 에서 멈춘 적이 있다 (2026-11-27 view_avoid). EGL 이 없으면 MUJOCO_GL 을 직접 정해서 실행한다.
"""
import os

os.environ.setdefault("MUJOCO_GL", "egl")

import argparse   # noqa: E402
import faulthandler   # noqa: E402
import pathlib   # noqa: E402
import time   # noqa: E402

import mujoco   # noqa: E402
import numpy as np   # noqa: E402

from sim import config   # noqa: E402

GREEN, MAGENTA, YELLOW, CYAN, RED = (0, 255, 0), (255, 0, 255), (255, 255, 0), (0, 255, 255), (255, 40, 40)
CAMERA_INTERVAL = .2   # (--live) 작은 화면 갱신 간격 [실제 s]
INSET_STEP = 2         # 작은 화면은 카메라 영상을 2칸마다 1픽셀만 써서 절반 크기로 (큰 화면을 덜 가리게)
RECORD_DT = .02        # 기록 간격 [시뮬 s] = 1초에 50장
MARK_DT = .1           # 카메라 방향·표시 기록 간격 [시뮬 s] (카메라 10 Hz 와 같게)
TEXT_DT = .2           # 글자 기록 간격 [시뮬 s]
TIME_LIMIT = 300.      # 기록 상한 [시뮬 s]
REPLAY_FRAME = 1 / 60  # 재생 화면 간격 [실제 s]
REPLAY_WAVE_INTERVAL = 1 / 30   # 재생 때 파도 수면 올리는 최소 간격 [실제 s] (계산이 없어 --live 의 0.2초보다 자주)
REPLAY_INSET_INTERVAL = 1 / 15  # 재생 때 작은 화면 다시 그리는 최소 간격 [실제 s]
KEY_SPACE, KEY_RIGHT, KEY_LEFT, KEY_DOWN, KEY_UP, KEY_HOME, KEY_F9 = 32, 262, 263, 264, 265, 268, 298   # GLFW 키 코드
UPLOAD_TIMEOUT = 3.   # 수면 올리기가 이보다 오래 걸리면 창이 닫힌 것 [실제 s] (평소 약 0.1초)
CLOSE_TIMEOUT = 3.    # 창을 닫은 뒤 정리를 기다리는 최대 시간 [실제 s]
RESULTS = pathlib.Path("results/person_camera")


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


def camera_marks(mission):
    """작은 화면에 그릴 것 = 회전대 방향 (pan, tilt) + 찾은 사람 상자·관절점 + 추정 손 (월드 x, y). 기록용 고정 모양 배열."""
    from sim.robot.person_camera import KEYPOINTS

    camera = mission.person_camera
    box = np.full(4, np.nan)
    keypoints = np.full((len(KEYPOINTS), 3), np.nan)   # u, v, 보임(1/0)
    detection = camera.detection
    if detection is not None:
        box[:] = detection.box
        for k, name in enumerate(KEYPOINTS):
            if name in detection.keypoints:
                keypoints[k] = detection.keypoints[name]
    hand = camera.hand_estimate('hand_l' if mission.grasp.hand == 'left' else 'hand_r')
    hand = np.full(2, np.nan) if hand is None else np.asarray(hand[:2], float)
    return dict(gimbal=np.array([camera.gimbal.pan, camera.gimbal.tilt]), box=box, keypoints=keypoints, hand=hand)


def draw_marks(image, marks, pose):
    from sim.robot.person_camera import KEYPOINTS

    if np.all(np.isfinite(marks['box'])):
        _box(image, marks['box'], GREEN)
        colors = {"head": MAGENTA, "torso": YELLOW}
        for name, (u, v, visible) in zip(KEYPOINTS, marks['keypoints']):
            if visible == 1:
                _square(image, u, v, colors.get(name, CYAN))
    hand = marks['hand']
    if np.all(np.isfinite(hand)):
        u, v, ahead = pose.project(np.array([hand[0], hand[1], config.WaterParams.SURFACE_Z]))
        if ahead:
            _square(image, u, v, RED, 6)
    return image   # 위쪽이 첫 줄 그대로 (viewer.set_images 가 화면 창 순서로 뒤집는다)


def camera_image(mission):
    """회전대 카메라 색 영상에 찾은 사람·관절점·추정 손을 그린다 (H, W, 3)."""
    image, pose = mission.person_camera.gimbal.render_color(mission.world.data)
    return draw_marks(image.copy(), camera_marks(mission), pose)


def _inset(image):
    return np.ascontiguousarray(image[::INSET_STEP, ::INSET_STEP])


def status_text(mission):
    """글자 판 오른쪽 열 (단계·시간·사람 봄·본 횟수·손 추정 오차·착수 거리·잡음)."""
    state = mission.readings()
    status = mission.failure.code.value if mission.failed else 'COMPLETE' if mission.arrived else state['phase']
    landing = state['landing']
    hand_error = '-' if state['person_estimate'] is None else f"{state['hand_estimate_error']:.2f} m"
    return (f"\n{status}\n{mission.world.data.time:.1f} s\n{state['person_seen']}\n{state['person_frames']}\n"
            f"{hand_error}\n" + (f"{landing['grip_to_hand']:.2f} m" if landing else '-') + f"\n{state['held']}")


LABELS = 'Phase\nTime\nPerson seen\nFrames seen\nHand estimate error\nLanding miss\nHeld'


def follow(camera, mission):
    # 큰 화면은 배와 사람을 둘 다 보이게 따라간다. 바다 쪽에서 해변을 보는 방향이라 대관람차 같은 육지 물체가 앞을 가리지 않는다.
    # 방향(azimuth·elevation)은 처음에만 정하므로 마우스로 돌려 볼 수 있다.
    data = mission.world.data
    boat = data.xipos[mission.robot.body_id]
    person = data.site_xpos[mission.grasp.hand_site]
    camera.lookat[:] = (boat + person) / 2
    camera.lookat[2] = .5
    camera.distance = max(10., .9 * float(np.linalg.norm(boat[:2] - person[:2])) + 6.)


def _parts(world):
    from sim.world.struggle import Struggle
    from sim.world.wave_visual import WaveSurface

    wave = next((part for part in world.parts if isinstance(part, WaveSurface)), None)
    struggle = next((part for part in world.parts if isinstance(part, Struggle)), None)
    return wave, struggle


def build(env, struggle):
    from sim.robot.person_camera import PersonCamera
    from sim.world.view_wolmido import build_wolmido

    mission, _ = build_wolmido(env, struggle=struggle)
    world = mission.world
    # 신고 위치 = 사람 손 + (3, −2) m: 정답을 주지 않으려고 일부러 어긋나게
    report = world.data.site_xpos[mission.grasp.hand_site, :2] + np.array([3., -2.])
    mission.attach_person_camera(PersonCamera(world, mission.robot, initial_guess=report))
    return mission


def record(env, struggle):
    """화면 없이 끝까지 계산하며 장면을 기록한다 → (Recording, mission)."""
    from sim.robot.recording import Recording
    from sim.world.rope_visual import draw_rope

    mission = build(env, struggle)
    world = mission.world
    model, data = world.model, world.data
    wave, struggle_part = _parts(world)
    recording = Recording(model, dict(env=env, struggle=bool(struggle)))

    def draw(scene):   # 화면에서 user_scn 에 그리는 것과 같게
        draw_rope(scene, model, data, mission.rope)
        if struggle_part is not None:
            struggle_part.draw(scene, model, data)

    started = time.monotonic()
    next_frame = next_mark = next_text = next_print = 0.
    while True:
        done = mission.failed or mission.arrived or data.time >= TIME_LIMIT
        if data.time >= next_frame or done:
            next_frame += RECORD_DT
            if wave is not None:   # 회전대 카메라도 파도 수면을 보도록 (--live 화면과 같게)
                wave.update(model, data.time)
            frame = len(recording)
            if data.time >= next_mark or done:
                next_mark += MARK_DT
                for name, value in camera_marks(mission).items():
                    recording.add_extra(name, value)
                recording.add_extra('marks_frame', frame)
            if data.time >= next_text or done:
                next_text += TEXT_DT
                recording.add_extra('text', status_text(mission))
                recording.add_extra('text_frame', frame)
            recording.capture(data, draw)
        if data.time >= next_print or done:
            next_print += 10.
            phase = mission.readings()['phase']
            print(f"  기록 중 {data.time:6.1f} s  {phase}  (실제 {time.monotonic() - started:.0f} s)", flush=True)
        if done:
            break
        mission.step()
    result = 'COMPLETE' if mission.arrived else mission.failure.code.value if mission.failed else 'TIME LIMIT'
    print(f"기록 끝: {result}, 시뮬 {data.time:.1f} s, {len(recording)}장, 실제 {time.monotonic() - started:.0f} s")
    return recording, mission


def _watchdog(seconds):
    """seconds 안에 cancel 안 하면 프로세스를 끝내는 감시 타이머 (파이썬 밖 C 스레드라 GIL 이 막혀도 동작)."""
    global _DEVNULL
    if _DEVNULL is None:
        _DEVNULL = open(os.devnull, 'w')
    faulthandler.dump_traceback_later(seconds, exit=True, file=_DEVNULL)


_DEVNULL = None


def upload_hfield(viewer, hfield_id):
    """파도 수면을 화면에 올린다. 창이 이미 닫혔으면 False.

    viewer.update_hfield 는 화면 스레드가 올릴 때까지 GIL 을 쥔 채 기다린다. WSL 에서는 화면을 CPU(llvmpipe)가 그려
    한 번에 약 0.1초 걸리는데 (2026-12-01 측정, 201×201 수면), 그 사이 X 버튼으로 창이 닫히면 영영 안 끝나서
    파이썬 전체가 멈췄다 (스레드·타이머도 못 돈다, 재현함). 그래서 파이썬 밖 감시 타이머를 걸어 두고,
    UPLOAD_TIMEOUT 안에 안 끝나면 프로세스를 끝낸다. 기록 파일은 이미 저장돼 있다.
    """
    if not viewer.is_running():
        return False
    _watchdog(UPLOAD_TIMEOUT)
    try:
        viewer.update_hfield(hfield_id)
    finally:
        faulthandler.cancel_dump_traceback_later()
    return True


def _closing():
    """창이 닫혀 루프를 나올 때: 창 정리(close)·파이썬 종료가 멈춰도 CLOSE_TIMEOUT 뒤에는 끝나게 한다."""
    _watchdog(CLOSE_TIMEOUT)


def _keys():
    pressed = []
    return pressed, pressed.append


def replay(recording, mission, speed):
    """기록을 재생한다. 물리 계산 없이 장면마다 상태만 되돌려 그린다."""
    import mujoco.viewer

    from sim.robot.person_camera import GimbalCamera, PersonCameraSettings

    world = mission.world
    model, data = world.model, world.data
    wave, _ = _parts(world)
    camera = mission.person_camera
    gimbal = camera.gimbal if camera is not None else GimbalCamera(world, mission.robot, PersonCameraSettings())
    settings = gimbal.settings
    inset_w, inset_h = -(-settings.image_width // INSET_STEP), -(-settings.image_height // INSET_STEP)
    env = recording.meta.get('env', '?')
    end = recording.duration
    pressed, on_key = _keys()

    with mujoco.viewer.launch_passive(model, data, key_callback=on_key) as viewer:
        viewer.opt.geomgroup[config.Groups.PHYSICS] = 1
        viewer.cam.azimuth, viewer.cam.elevation = 20., -35.
        play_time, paused = 0., False
        # 파도 수면 움직임: 기본 끔. 올릴 때마다 창이 약 0.1초 멈춰 (CPU 그리기) 0.2초마다 끊겨 보인다. F9 로 켠다.
        # 꺼도 배·사람이 파도에 흔들리는 움직임은 기록 그대로 보인다.
        waves_on = False
        last = time.monotonic()
        wave_due = inset_due = 0.
        shown_marks = inset = None
        while viewer.is_running():
            started = time.monotonic()
            for key in pressed[:]:
                pressed.remove(key)
                if key == KEY_SPACE:
                    paused = not paused
                    if play_time >= end:   # 끝에서 누르면 처음부터
                        play_time, paused = 0., False
                elif key in (KEY_LEFT, KEY_RIGHT):
                    play_time = float(np.clip(play_time + (5. if key == KEY_RIGHT else -5.), 0., end))
                elif key in (KEY_UP, KEY_DOWN):
                    speed = float(np.clip(speed * (2. if key == KEY_UP else .5), 1 / 8, 16.))
                elif key == KEY_HOME:
                    play_time, paused = 0., False
                elif key == KEY_F9:
                    waves_on, wave_due = not waves_on, 0.
            if not paused:
                play_time += (started - last) * speed
                if play_time >= end:
                    play_time, paused = end, True
            last = started
            frame = recording.frame_at(play_time)
            marks_index = recording.extra_index('marks_frame', frame)
            text_index = recording.extra_index('text_frame', frame)
            with viewer.lock():
                recording.apply(data, frame)   # 뷰어가 키(→ 등)로 data 를 바꿔도 매번 기록 상태로 되돌린다
                follow(viewer.cam, mission)
                recording.draw(viewer.user_scn, frame)
                wave_now = wave is not None and waves_on and started >= wave_due
                if wave_now:
                    wave.update(model, data.time)
                if marks_index is not None and marks_index != shown_marks and started >= inset_due:
                    inset_due, shown_marks = started + REPLAY_INSET_INTERVAL, marks_index
                    marks = {name: recording.extra[name][marks_index] for name in ('gimbal', 'box', 'keypoints', 'hand')}
                    gimbal.pan, gimbal.tilt = (float(x) for x in marks['gimbal'])
                    image, pose = gimbal.render_color(data)
                    inset = _inset(draw_marks(image.copy(), marks, pose))
            if wave_now:
                before = time.monotonic()
                if not upload_hfield(viewer, wave.hfield_id):
                    break
                wave_due = started + max(REPLAY_WAVE_INTERVAL, (time.monotonic() - before) / .5)
            if inset is not None:
                viewport = viewer.viewport
                width = viewport.width if viewport is not None else 1280
                viewer.set_images((mujoco.MjrRect(max(0, width - inset_w - 10), 10, inset_w, inset_h), inset))
            state = ' (paused)' if paused else ''
            viewer.set_texts([
                (mujoco.mjtFontScale.mjFONTSCALE_150, mujoco.mjtGridPos.mjGRID_TOPLEFT,
                 f'Replay - {env} (x{speed:g}){state}\n{LABELS}',
                 f"{play_time:.1f} / {end:.1f} s" + ('' if text_index is None else str(recording.extra['text'][text_index]))),
                (mujoco.mjtFontScale.mjFONTSCALE_100, mujoco.mjtGridPos.mjGRID_BOTTOMLEFT,
                 'Space pause   Left/Right 5 s   Up/Down speed   Home restart   '
                 f"F9 wave surface {'on (choppy)' if waves_on else 'off'}", '')])
            viewer.sync()
            time.sleep(max(0., REPLAY_FRAME - (time.monotonic() - started)))
        _closing()   # 창이 닫혀 루프를 나왔다


def run_live(env, struggle, speed):
    """--live: 계산하면서 바로 본다 (예전 방식)."""
    import mujoco.viewer

    from sim.world.rope_visual import draw_rope
    from sim.world.view_launch import FRAME, TEXT_INTERVAL, Playback
    from sim.world.view_wolmido import WAVE_INTERVAL, WAVE_SHARE

    mission = build(env, struggle)
    world = mission.world
    wave, struggle_part = _parts(world)
    settings = mission.person_camera.settings
    inset_w, inset_h = -(-settings.image_width // INSET_STEP), -(-settings.image_height // INSET_STEP)

    with mujoco.viewer.launch_passive(world.model, world.data) as viewer:
        viewer.opt.geomgroup[config.Groups.PHYSICS] = 1
        viewer.cam.azimuth, viewer.cam.elevation = 20., -35.
        follow(viewer.cam, mission)
        playback = Playback(speed, world.model.opt.timestep)
        text_due = camera_due = wave_due = 0.
        inset = None
        while viewer.is_running():
            started = time.monotonic()
            with viewer.lock():
                if not mission.failed and not mission.arrived:
                    playback.advance(mission.step)
                follow(viewer.cam, mission)
                viewer.user_scn.ngeom = 0
                draw_rope(viewer.user_scn, world.model, world.data, mission.rope)
                if struggle_part is not None:
                    struggle_part.draw(viewer.user_scn, world.model, world.data)
                wave_now = wave is not None and started >= wave_due
                if wave_now:
                    wave.update(world.model, world.data.time)
                if started >= camera_due:
                    camera_due = started + CAMERA_INTERVAL
                    inset = _inset(camera_image(mission))
            if wave_now:   # view_wolmido.upload_wave 와 같은 간격 계산, 올리기만 창 닫힘을 본다
                before = time.monotonic()
                if not upload_hfield(viewer, wave.hfield_id):
                    break
                wave_due = started + max(WAVE_INTERVAL, (time.monotonic() - before) / WAVE_SHARE)
            if inset is not None:
                viewport = viewer.viewport
                width = viewport.width if viewport is not None else 1280
                viewer.set_images((mujoco.MjrRect(max(0, width - inset_w - 10), 10, inset_w, inset_h), inset))
            if started >= text_due:
                text_due = started + TEXT_INTERVAL
                viewer.set_texts([(mujoco.mjtFontScale.mjFONTSCALE_150, mujoco.mjtGridPos.mjGRID_TOPLEFT,
                                   f'Camera rescue - {env} (x{speed:g})\n{LABELS}', status_text(mission))])
            viewer.sync()
            time.sleep(max(0., FRAME - (time.monotonic() - started)))
        _closing()   # 창이 닫혀 루프를 나왔다


def main():
    from sim.robot.recording import Recording

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--env', choices=tuple(config.Wolmido.ENVIRONMENTS), default='waves')
    parser.add_argument('--struggle', action='store_true', help='사람이 허우적대고 손을 흔든다')
    parser.add_argument('--speed', type=float, default=1.)
    parser.add_argument('--live', action='store_true', help='기록하지 않고 계산하면서 바로 본다 (끊겨 보임)')
    parser.add_argument('--replay', type=pathlib.Path, help='저장한 기록 파일만 재생한다 (계산 없음)')
    args = parser.parse_args()
    if args.live:
        run_live(args.env, args.struggle, args.speed)
        return None
    if args.replay is not None:
        meta = Recording.read_meta(args.replay)
        mission = build(meta['env'], meta['struggle'])
        recording = Recording.load(args.replay, mission.world.model)
        print(f"기록 재생: {args.replay} ({meta['env']}, {len(recording)}장, {recording.duration:.1f} s)")
    else:
        print(f"기록 시작: {args.env}{' + 허우적' if args.struggle else ''} (화면 없이 끝까지 계산)")
        recording, mission = record(args.env, args.struggle)
        RESULTS.mkdir(parents=True, exist_ok=True)
        path = RESULTS / f"replay_{args.env}{'_struggle' if args.struggle else ''}.npz"
        recording.save(path)
        print(f"저장: {path} ({path.stat().st_size / 1e6:.1f} MB) — 다시 볼 때: --replay {path}")
    replay(recording, mission, args.speed)


if __name__ == '__main__':
    import sys

    main()
    # 창을 닫으면 바로 끝낸다: 닫힐 때 수면 올리기를 기다리던 스레드가 남아 있으면 정리 단계에서 다시 멈출 수 있다
    sys.stdout.flush()
    os._exit(0)
