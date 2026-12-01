"""하나개 전체 구조 (담당: 동경): python -m sim.robot.hanagae_rescue [--victim -26 12] [--headless] [--replay 파일]

흐름 (2026-12-01 동경: 바다를 지켜보는 카메라는 없다. 비전 카메라에 들어오는 사람만 판단한다):
  1. GO      신고(지나가던 사람, 대략 위치 = 익수자 + REPORT_OFFSET)로 출동. 배는 신고 위치 STANDOFF m 앞까지 가서
             버티고, 회전대 카메라는 신고 위치 쪽을 보며 (도착 뒤에는 좌우로 훑으며) 보이는 사람만 판정한다.
  2. RESCUE  보이는 사람 중 DANGER 가 나오면 그 사람을 카메라로 쫓아 접근·발사 (LaunchMission + PersonCamera).
             잡으면 사람이 설 수 있는 얕은 물까지 끈다.
  3. 끝      COMPLETE / 실패 코드 / NO DANGER SEEN (제한 시간 안에 위험한 사람을 못 봄).
보임 판정: 카메라 분할 영상에서 사람마다 화소를 센다 (물속 부분은 수면에 가려 안 보인다).
  MIN_PIXELS 이상이면 보임 → 판정기에 관절점을 넣는다. 그 사람이 있던 자리가 화면 안인데 안 보이면 missing
  (물에 잠긴 증거), 화면 밖이면 아무것도 넣지 않는다 (모름).
맵(가영 coast_map·bathers)과 사람 동작(가영 struggle)은 그대로 쓰고, 조립만 이 파일에서 한다 (sortie.py 는 그대로).

지금 한계 (1단계):
  - 보이는지는 카메라로 정하지만, 보일 때 넣는 관절점 값은 정답이다 (학습 모델 전).
  - 카메라 조준(0단계 검출기)은 물리 사람(익수자) 1명만 쫓는다 → 물놀이 사람을 DANGER 로 보면 멈춘다.
  - 서서 허우적대는 사람은 머리만 보여 손 추정이 0.6 m 쯤 빗나간다 (잡기 조건은 가영과 정할 일, 2026-12-01).
  - 물놀이 사람·모래 경사는 화면 전용(충돌 없음). 물 깊이는 모래 높이 식으로 계산해 배 출발·견인 끝을 정한다.
기본은 기록 후 재생 (recording.py): 화면 없이 끝까지 계산하며 기록하고, 다 되면 부드럽게 재생한다.
"""
import os

os.environ.setdefault("MUJOCO_GL", "egl")

import argparse   # noqa: E402
import math   # noqa: E402
import pathlib   # noqa: E402
import time   # noqa: E402

import mujoco   # noqa: E402
import numpy as np   # noqa: E402

from sim import config   # noqa: E402
from sim.robot import distress as D   # noqa: E402

GO, RESCUE = 'GO', 'RESCUE'
START_DEPTH = .6        # 배 출발 지점 물 깊이 [m] (월미도 BEACH_START_DEPTH 와 같게)
TOW_END_DEPTH = 1.2     # 견인 끝: 사람 위치 물 깊이 [m] (월미도 BEACH_TOW_END_DEPTH 와 같게, 2026-11-29 팀 결정)
REPORT_OFFSET = (3., -2.)   # 신고 위치 오차 [m] (지나가던 사람이 알려 준 대략 위치, 월미도 시연과 같게)
STANDOFF = 10.          # 신고 위치에서 이만큼 [m] 앞에 멈춰 지켜본다
MIN_PIXELS = 30         # 사람이 이 화소보다 크게 보여야 판정한다 (머리 지름 약 6 화소)
SWEEP_DEG, SWEEP_PERIOD = 35., 8.   # 도착 뒤 신고 방향 ±SWEEP_DEG 를 SWEEP_PERIOD [s] 주기로 훑는다
TIME_LIMIT = 240.       # [s]
COLORS = {D.NORMAL: (.2, .95, .3, 1.), D.WATCH: (1., .85, .1, 1.), D.DANGER: (1., .15, .1, 1.)}
UNSEEN = (.6, .6, .6, .7)   # 아직 판정 못 한 사람 (카메라에 안 보였거나 판정할 만큼 못 봄)
RESULTS = pathlib.Path("results/hanagae_rescue")
# 익수자 기본 위치 [m]: 물놀이 사람들 바깥쪽 깊은 곳(수심 2.2 m), 선헤엄(−21, 8)·편히 뜸(−17, 14)·잠수(−23, 21) 근처.
# 해안에서 30 m·y=0 에 두었더니 물놀이 사람이 한 명도 카메라에 안 들어와 '수영하는 사람 사이에서 가리기'를 못 봤다.
VICTIM = (-26., 12.)


def x_at_depth(depth):
    """하나개 모래 경사에서 물 깊이가 depth [m] 인 x (모래 윗면은 x 에 대해 직선)."""
    from sim.world.coast_map import FLAT_WIDTH, SHORE_X, sand_toe_z, sand_top_xz

    x_top, z_top = sand_top_xz()
    x_toe, z_toe = SHORE_X - FLAT_WIDTH, sand_toe_z()
    z = config.WaterParams.SURFACE_Z - depth
    if not z_toe <= z <= z_top:
        raise ValueError(f'물 깊이 {depth} m 는 모래 경사 밖입니다.')
    return x_top + (z - z_top) / (z_toe - z_top) * (x_toe - x_top)


class HanagaeRescue:
    def __init__(self, victim=VICTIM, *, waves=None, report_offset=REPORT_OFFSET, launch=None, aim='camera'):
        """aim: 'camera' = 회전대 카메라 추정 손으로 조준, 'truth' = 손 site 정답으로 조준 (비교용)."""
        from sim.robot.launcher import Launcher
        from sim.robot.person_camera import GimbalCamera, PersonCameraSettings
        from sim.robot.phase_manager import ApproachSettings, PhaseManager
        from sim.robot.robot import Robot
        from sim.water.water import Water, wave_amplitude
        from sim.world.bathers import BEACH_KINDS
        from sim.world.coast_map import SEA_BOUNDS, SEA_RGBA, SHORE_X, CoastalMap
        from sim.world.grasp import GraspSettings, HumanGrasp
        from sim.world.launch_mission import LaunchSettings
        from sim.world.lifebuoy import Lifebuoy
        from sim.world.tether import Tether
        from sim.world.victim import make_victim
        from sim.world.world import build_world

        if aim not in ('camera', 'truth'):
            raise ValueError("aim 은 'camera' 또는 'truth' 입니다.")
        self.aim = aim
        waves = config.WaterParams.WAVES_CALM if waves is None else waves
        self.launch = LaunchSettings() if launch is None else launch
        victim_xy = np.asarray(victim, float)
        if victim_xy[0] >= SHORE_X:
            raise ValueError('익수자는 바다(x < 0)에 있어야 합니다.')
        start_x = x_at_depth(START_DEPTH)
        if start_x - victim_xy[0] < STANDOFF + 4.:
            raise ValueError('익수자가 배 출발 지점에 너무 가깝습니다.')
        self.tow_heading = 0.   # 해안(+x) 쪽으로 끈다
        self.tow_distance = float(x_at_depth(TOW_END_DEPTH) - victim_xy[0])
        surface = config.WaterParams.SURFACE_Z
        # 배는 익수자와 같은 y 의 물가에서 출발한다 (견인도 같은 줄을 따라 해안 쪽으로)
        self.robot = Robot(position=(start_x, victim_xy[1], surface + config.Hull.HEIGHT / 2 - config.Expect.DRAFT),
                           yaw=math.pi, winch=True)
        self.grasp = HumanGrasp(settings=GraspSettings(max_distance=self.launch.reach,
                                                       max_relative_speed=self.launch.grab_relative_speed))
        self.human, self.struggle = make_victim(victim_xy, self.tow_heading, grasp=self.grasp)
        self.water = Water(waves=waves, floating_bodies=[config.Names.HUMAN_BODY, config.Names.LIFEBUOY_BODY],
                           surface_visual=False, wave_visual=True, sea_bounds=SEA_BOUNDS, sea_rgba=SEA_RGBA)
        self.coast = CoastalMap(wave_amplitude=wave_amplitude(waves), surface_height=self.water.wave_height)
        self.rope = Tether(enabled=True, attached=True)
        self.launcher = Launcher(ring_site=self.grasp.ring_name)
        parts = [self.water, self.coast, self.robot, self.human, Lifebuoy(grip_sites=True), self.rope, self.grasp,
                 self.launcher, self.struggle]
        self.world = build_world(parts=parts)
        model, data = self.world.model, self.world.data
        mujoco.mj_forward(model, data)
        # 허우적 팔다리는 화면에만 그리고 몸에 붙은 고정 팔다리는 숨긴다 (Struggle.draw 가 처음 부를 때 숨김).
        # 화면 없이 돌릴 때도 똑같이 숨겨, 기록·화면 없는 실행에서 카메라가 같은 장면을 보게 한다.
        self.struggle.draw(mujoco.MjvScene(model, maxgeom=200), model, data)

        # 사람 목록: 0번 익수자(물리), 그 뒤 물놀이 사람 (모래사장 사람 제외). 관절점 함수와 몸 geom 번호.
        bathers = self.coast.bathers
        surface_height = self.water.wave_height
        root = model.body_rootid[self.human.body_id]
        self.crowd = [('victim', lambda d: D.human_observation(d, self.human, self.struggle, surface_height))]
        self.geom_owner = np.full(model.ngeom, -1)
        self.geom_owner[model.body_rootid[model.geom_bodyid] == root] = 0
        names = [model.geom(g).name for g in range(model.ngeom)]
        for b in bathers.layout:
            if b['kind'] in BEACH_KINDS:
                continue
            k = len(self.crowd)
            self.crowd.append((f"{b['kind']}{b['index']}", lambda d, i=b['index']:
                               D.bather_observation(bathers.motions, i, d.time, surface_height)))
            prefix = bathers.name(b['index']) + '_'
            for g, name in enumerate(names):
                if name.startswith(prefix) and '_tube' not in name:   # 튜브는 사람 몸이 아니다
                    self.geom_owner[g] = k
        self.judges = [D.DistressJudge() for _ in self.crowd]
        self.latest = [None] * len(self.crowd)      # 마지막으로 보였을 때 관절점 (시스템이 아는 것)
        self.pixels = np.zeros(len(self.crowd), int)  # 마지막 장에서 보인 화소
        self._last_frame = None

        # 신고 → 출동. 신고 위치 STANDOFF m 앞(배 쪽)에서 신고 위치를 보고 멈춘다.
        self.report = victim_xy + np.asarray(report_offset, float)
        boat = data.xipos[self.robot.body_id, :2]
        toward = self.report - boat
        bearing = math.atan2(toward[1], toward[0])
        self.watch_point = self.report - STANDOFF * toward / np.linalg.norm(toward)
        self.nav = PhaseManager(self.world, self.robot, self.watch_point, target_heading=bearing,
                                settings=ApproachSettings(max_speed=1.5, distance_gain=.25, capture_radius=1.,
                                                          position_tolerance=1.5, reapproach_radius=3.,
                                                          arrival_hold_seconds=1.))
        self.settings = PersonCameraSettings()
        self.scan = GimbalCamera(self.world, self.robot, self.settings)
        self.scan.reset(data, bearing)
        self._next_scan = 0.
        self.stage = GO
        self.mission = None
        self.target = self.detected_at = None

    # ── 진행 ──
    @property
    def done(self):
        data = self.world.data
        return data.time >= TIME_LIMIT or (self.mission is not None and (self.mission.failed or self.mission.arrived))

    @property
    def result(self):
        if self.mission is None:
            return 'NO DANGER SEEN'
        if self.mission.arrived:
            return 'COMPLETE'
        return self.mission.failure.code.value if self.mission.failed else 'TIME LIMIT'

    def step(self):
        data = self.world.data
        if self.mission is None:
            self.nav.step()   # 제어 + 물리 한 스텝
            self._aim_scan(data)
            if data.time >= self._next_scan - 1e-9:
                self._next_scan += 1. / self.settings.update_hz
                segment, _depth, pose = self.scan.render(data)
                self._observe(data, segment, pose)
                self._dispatch_if_danger()
        else:
            self.mission.step()
            render = self.mission.person_camera.last_render if self.mission.person_camera is not None else None
            if render is not None and render[0] != self._last_frame:
                self._last_frame = render[0]
                self._observe(data, render[1], render[2])
        return not self.done

    def _aim_scan(self, data):
        """출동 중엔 신고 위치를 보고, 도착 뒤에는 신고 방향 ±SWEEP_DEG 를 훑는다."""
        mount = self.scan.mount(data)
        toward = self.report - mount[:2]
        bearing = math.atan2(toward[1], toward[0])
        tilt = math.atan2(config.WaterParams.SURFACE_Z - mount[2], float(np.linalg.norm(toward)))
        if self.nav.arrived:
            bearing += math.radians(SWEEP_DEG) * math.sin(2 * math.pi * data.time / SWEEP_PERIOD)
        self.scan.turn_toward(data, bearing, tilt)

    def _observe(self, data, segment, pose):
        """카메라 한 장 → 사람마다 보임(화소)·화면 안인데 안 보임·화면 밖을 가려 판정기에 넣는다."""
        ids, kinds = segment[..., 0].ravel(), segment[..., 1].ravel()
        geom = (kinds == int(mujoco.mjtObj.mjOBJ_GEOM)) & (ids >= 0)
        owners = self.geom_owner[ids[geom]]
        self.pixels = np.bincount(owners[owners >= 0], minlength=len(self.crowd))
        for k, ((_name, observe), judge) in enumerate(zip(self.crowd, self.judges)):
            if self.pixels[k] >= MIN_PIXELS:
                self.latest[k] = observe(data)
                judge.update(self.latest[k])
            elif self.latest[k] is not None and self._in_view(pose, self.latest[k].head):
                judge.missing(float(data.time))

    def _in_view(self, pose, point):
        u, v, ahead = pose.project(np.asarray(point, float))
        near = np.linalg.norm(np.asarray(point) - pose.position) <= self.settings.max_range
        return bool(ahead and near and 0 <= u < pose.width and 0 <= v < pose.height)

    def _dispatch_if_danger(self):
        """보이는 사람 중 처음 DANGER 인 사람으로 구조를 시작한다. 카메라 첫 추정 = 그 사람이 마지막으로 보인 머리 위치."""
        from sim.robot.person_camera import PersonCamera
        from sim.world.launch_mission import LaunchMission
        from sim.world.rescue_mission import RescueMissionSettings

        k = next((k for k, judge in enumerate(self.judges) if judge.level == D.DANGER), None)
        if k is None:
            return
        self.target = self.crowd[k][0]
        self.detected_at = float(self.world.data.time)
        if self.target != 'victim':
            # 카메라 0단계 검출기는 물리 사람(익수자) 1명만 쫓는다 → 물놀이 사람을 위험으로 잘못 보면 여기서 멈춘다
            raise RuntimeError(f'물놀이 사람({self.target})을 DANGER 로 판정했습니다: {self.judges[k].reason}')
        self.mission = LaunchMission(self.world, self.robot, self.launcher, self.grasp, self.rope,
                                     tow_heading=self.tow_heading, launch=self.launch,
                                     settings=RescueMissionSettings(tow_distance=self.tow_distance, tow_speed=.7))
        if self.aim == 'camera':
            camera = PersonCamera(self.world, self.robot, initial_guess=self.latest[k].head[:2].copy())
            self.mission.attach_person_camera(camera)
            camera.gimbal.pan, camera.gimbal.tilt = self.scan.pan, self.scan.tilt   # 보던 방향 그대로 이어서
        self.stage = RESCUE

    def readings(self):
        state = dict(stage=self.stage, time=float(self.world.data.time), target=self.target,
                     detected_at=self.detected_at, result=self.result if self.done else None,
                     levels={name: judge.level for (name, _), judge in zip(self.crowd, self.judges)},
                     judged={name: judge.cues is not None for (name, _), judge in zip(self.crowd, self.judges)},
                     seen={name: int(p) for (name, _), p in zip(self.crowd, self.pixels)})
        if self.mission is not None:
            m = self.mission.readings()
            state.update(phase=m['phase'], shot=m['shot'], landing=m['landing'], held=m['held'])
        elif self.nav is not None:
            state.update(phase='WATCHING' if self.nav.arrived else 'GOING TO REPORT')
        return state

    def status_text(self):
        """화면 글자 판 (영어: MuJoCo 글꼴은 한글이 안 나온다)."""
        s = self.readings()
        counts = {level: sum(j.level == level and j.cues is not None for j in self.judges) for level in D.LEVELS}
        visible = int((self.pixels >= MIN_PIXELS).sum())
        phase = s.get('phase', '-') if not self.done else self.result
        landing = s.get('landing')
        return (f"\n{s['stage']}\n{phase}\n{s['time']:.1f} s\n"
                + ('-' if s['target'] is None else f"{s['target']} @ {s['detected_at']:.1f} s") + "\n"
                + f"{visible} / {len(self.crowd)}\n"
                + f"{counts[D.NORMAL]} / {counts[D.WATCH]} / {counts[D.DANGER]}\n"
                + ('-' if not landing else f"{landing['grip_to_hand']:.2f} m") + f"\n{s.get('held', False)}")

    def draw(self, scene):
        """줄·허우적 팔·사람마다 판정 표시를 scene 에 넣는다. 표시 위치는 정답(보는 사람용), 색·글자는 시스템 판정."""
        from sim.world.rope_visual import draw_rope

        model, data = self.world.model, self.world.data
        draw_rope(scene, model, data, self.rope)
        self.struggle.draw(scene, model, data)
        for k, ((name, observe), judge) in enumerate(zip(self.crowd, self.judges)):
            if scene.ngeom >= scene.maxgeom:
                break
            head = observe(data).head
            judged = judge.cues is not None
            seen = self.pixels[k] >= MIN_PIXELS
            color = COLORS[judge.level] if judged else UNSEEN
            geom = scene.geoms[scene.ngeom]
            mujoco.mjv_initGeom(geom, mujoco.mjtGeom.mjGEOM_SPHERE, np.full(3, .22 if seen else .14),
                                head + [0., 0., .9], np.eye(3).ravel(), np.array(color, np.float32))
            geom.label = f"{name} {judge.level if judged else '?'}{'' if seen else ' (not seen)'}"
            scene.ngeom += 1


LABELS = 'Stage\nPhase\nTime\nTarget (detected)\nVisible people\nNORMAL / WATCH / DANGER\nLanding miss\nHeld'


# ── 기록·재생 ──

def record(victim, waves=None, aim='camera'):
    from sim.robot.recording import Recording
    from sim.robot.view_person_camera import camera_marks
    from sim.world.wave_visual import WaveSurface

    rescue = HanagaeRescue(victim, waves=waves, aim=aim)
    world = rescue.world
    model, data = world.model, world.data
    wave = next((p for p in world.parts if isinstance(p, WaveSurface)), None)
    recording = Recording(model, dict(victim=[float(v) for v in victim], waves=bool(waves), aim=aim))
    started = time.monotonic()
    next_frame = next_mark = next_text = next_print = 0.
    while True:
        done = rescue.done
        if data.time >= next_frame or done:
            next_frame += .02
            frame = len(recording)
            if rescue.mission is not None and rescue.mission.person_camera is not None and (data.time >= next_mark or done):
                next_mark += .1
                for name, value in camera_marks(rescue.mission).items():
                    recording.add_extra(name, value)
                recording.add_extra('marks_frame', frame)
            if data.time >= next_text or done:
                next_text += .2
                recording.add_extra('text', rescue.status_text())
                recording.add_extra('text_frame', frame)
            if wave is not None:
                wave.update(model, data.time)
            recording.capture(data, rescue.draw)
        if data.time >= next_print or done:
            next_print += 10.
            s = rescue.readings()
            print(f"  기록 중 {data.time:6.1f} s  {s['stage']}  {s.get('phase', '')}  (실제 {time.monotonic() - started:.0f} s)",
                  flush=True)
        if done:
            break
        rescue.step()
    s = rescue.readings()
    print(f"기록 끝: {rescue.result}, 시뮬 {data.time:.1f} s, 판정 대상 {s['target']} ({s['detected_at']} s), "
          f"{len(recording)}장, 실제 {time.monotonic() - started:.0f} s")
    return recording, rescue


def replay(recording, rescue, speed):
    import mujoco.viewer

    from sim.robot.person_camera import GimbalCamera, PersonCameraSettings
    from sim.robot.view_person_camera import (INSET_STEP, KEY_DOWN, KEY_HOME, KEY_LEFT, KEY_RIGHT, KEY_SPACE, KEY_UP,
                                              REPLAY_FRAME, REPLAY_INSET_INTERVAL, _closing, _inset, draw_marks)

    world = rescue.world
    model, data = world.model, world.data
    gimbal = GimbalCamera(world, rescue.robot, PersonCameraSettings())
    settings = gimbal.settings
    inset_w, inset_h = -(-settings.image_width // INSET_STEP), -(-settings.image_height // INSET_STEP)
    end = recording.duration
    pressed = []
    crowd_center = np.array([-16., 6., 0.])

    with mujoco.viewer.launch_passive(model, data, key_callback=pressed.append) as viewer:
        viewer.opt.geomgroup[config.Groups.PHYSICS] = 1
        viewer.opt.geomgroup[config.Groups.VISUAL] = 1
        viewer.cam.azimuth, viewer.cam.elevation = 0., -32.
        play_time, paused, last = 0., False, time.monotonic()
        shown_marks = inset = None
        inset_due = 0.
        while viewer.is_running():
            started = time.monotonic()
            for key in pressed[:]:
                pressed.remove(key)
                if key == KEY_SPACE:
                    paused = not paused
                    if play_time >= end:
                        play_time, paused = 0., False
                elif key in (KEY_LEFT, KEY_RIGHT):
                    play_time = float(np.clip(play_time + (5. if key == KEY_RIGHT else -5.), 0., end))
                elif key in (KEY_UP, KEY_DOWN):
                    speed = float(np.clip(speed * (2. if key == KEY_UP else .5), 1 / 8, 16.))
                elif key == KEY_HOME:
                    play_time, paused = 0., False
            if not paused:
                play_time += (started - last) * speed
                if play_time >= end:
                    play_time, paused = end, True
            last = started
            frame = recording.frame_at(play_time)
            marks_index = recording.extra_index('marks_frame', frame) if 'marks_frame' in recording.extra else None
            text_index = recording.extra_index('text_frame', frame)
            with viewer.lock():
                recording.apply(data, frame)
                boat = data.xipos[rescue.robot.body_id]
                person = data.xpos[rescue.human.body_id]
                rescuing = marks_index is not None
                # 출동 전에는 물놀이 사람들 전체, 출동 뒤에는 배와 익수자를 따라간다
                center = (boat + person) / 2 if rescuing else (crowd_center + person) / 2
                viewer.cam.lookat[:] = (center[0], center[1], .5)
                viewer.cam.distance = (max(12., .9 * float(np.linalg.norm(boat[:2] - person[:2])) + 8.) if rescuing
                                       else 60.)
                recording.draw(viewer.user_scn, frame)
                if rescuing and marks_index != shown_marks and started >= inset_due:
                    inset_due, shown_marks = started + REPLAY_INSET_INTERVAL, marks_index
                    marks = {name: recording.extra[name][marks_index] for name in ('gimbal', 'box', 'keypoints', 'hand')}
                    gimbal.pan, gimbal.tilt = (float(x) for x in marks['gimbal'])
                    image, pose = gimbal.render_color(data)
                    inset = _inset(draw_marks(image.copy(), marks, pose))
            if inset is not None and rescuing:
                viewport = viewer.viewport
                width = viewport.width if viewport is not None else 1280
                viewer.set_images((mujoco.MjrRect(max(0, width - inset_w - 10), 10, inset_w, inset_h), inset))
            state = ' (paused)' if paused else ''
            viewer.set_texts([
                (mujoco.mjtFontScale.mjFONTSCALE_150, mujoco.mjtGridPos.mjGRID_TOPLEFT,
                 f'Hanagae rescue (x{speed:g}){state}\n{LABELS}',
                 f"{play_time:.1f} / {end:.1f} s" + ('' if text_index is None else str(recording.extra['text'][text_index]))),
                (mujoco.mjtFontScale.mjFONTSCALE_100, mujoco.mjtGridPos.mjGRID_BOTTOMLEFT,
                 'Space pause   Left/Right 5 s   Up/Down speed   Home restart', '')])
            viewer.sync()
            time.sleep(max(0., REPLAY_FRAME - (time.monotonic() - started)))
        _closing()


def run_headless(victim, waves=None, aim='camera'):
    rescue = HanagaeRescue(victim, waves=waves, aim=aim)
    while rescue.step():
        pass
    s = rescue.readings()
    landing = s.get('landing')
    judged = [name for name, ok in s['judged'].items() if ok]
    print(f"{rescue.result}: 시뮬 {s['time']:.1f} s, 위험 판정 {s['target']} "
          f"{'-' if s['detected_at'] is None else round(s['detected_at'], 1)} s, 착수 잡는 점-손 "
          + ('-' if not landing else f"{landing['grip_to_hand']:.2f} m"))
    print(f"  판정한 사람 {len(judged)}/{len(s['levels'])}: "
          + ', '.join(f"{n} {s['levels'][n]}" for n in judged))
    print(f"  한 번도 판정 못 함: {[n for n, ok in s['judged'].items() if not ok] or '없음'}")
    return rescue


def main():
    from sim.robot.recording import Recording

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--victim', type=float, nargs=2, default=VICTIM, metavar=('X', 'Y'),
                        help='익수자 위치 [m] (해안선 x=0, 바다는 −x)')
    parser.add_argument('--waves', action='store_true', help='기본 파도 (기본은 잔잔한 물)')
    parser.add_argument('--speed', type=float, default=1.)
    parser.add_argument('--headless', action='store_true', help='화면 없이 결과만')
    parser.add_argument('--replay', type=pathlib.Path, help='저장한 기록만 재생')
    parser.add_argument('--aim', choices=('camera', 'truth'), default='camera',
                        help='camera = 카메라 추정 손으로 조준, truth = 손 정답으로 조준 (비교용)')
    args = parser.parse_args()
    waves = config.WaterParams.WAVES_DEFAULT if args.waves else None
    if args.headless:
        run_headless(args.victim, waves, args.aim)
        return
    if args.replay is not None:
        meta = Recording.read_meta(args.replay)
        rescue = HanagaeRescue(meta['victim'], waves=config.WaterParams.WAVES_DEFAULT if meta['waves'] else None,
                               aim=meta.get('aim', 'camera'))
        recording = Recording.load(args.replay, rescue.world.model)
    else:
        print(f"기록 시작: 하나개, 익수자 {tuple(args.victim)} (화면 없이 끝까지 계산)")
        recording, rescue = record(args.victim, waves, args.aim)
        RESULTS.mkdir(parents=True, exist_ok=True)
        path = RESULTS / f"replay_{args.victim[0]:g}_{args.victim[1]:g}{'_waves' if waves else ''}_{args.aim}.npz"
        recording.save(path)
        print(f"저장: {path} ({path.stat().st_size / 1e6:.1f} MB) — 다시 볼 때: --replay {path}")
    replay(recording, rescue, args.speed)


if __name__ == '__main__':
    import sys

    main()
    sys.stdout.flush()
    os._exit(0)
