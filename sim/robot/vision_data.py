"""자세추정 학습 데이터 만들기 (담당: 동경, 2026-12-21 시작).

하나개 전체 장면(익수자·물놀이 사람·배·파도)을 돌리면서 사람 주변에 카메라를 무작위로 두고
영상 + YOLO-pose 라벨(사람 상자 + COCO 17점)을 자동으로 저장한다. 사람 손으로 라벨을 달지 않는다.

    python -m sim.robot.vision_data --episodes 4 --out results/vision_data/try1
    python -m sim.robot.vision_data --episodes 40 --workers 4 --out results/vision_data/v1
    (같은 명령을 다시 돌리면 다 찍은 장면은 건너뛰고 나머지만 만든다. 중간에 끊긴 장면은 처음부터 다시)

모델: YOLO11n-pose 미세조정 (2026-12-07 회의 결정). 그래서 저장 형식은 Ultralytics YOLO-pose 를 그대로 쓴다.
  images/{train,val}/*.jpg, labels/{train,val}/*.txt, data.yaml, meta.jsonl (프레임마다 사람별 역할·거리 등)
  라벨 한 줄 = 0 cx cy w h  x1 y1 v1 … x17 y17 v17 (모두 0~1 로 나눈 값, v: 0 라벨 없음 / 1 가려짐 / 2 보임)
  클래스는 사람 하나뿐이다. 빠진 사람 / 수영하는 사람 구분은 2단(관절점 흐름 분류기)에서 한다 → meta.jsonl 의 role.

라벨 정하는 법
  상자   구분 영상(segmentation)에서 그 사람 skin·geom 화소의 범위 ∪ 보이는 관절점. 물 위로 보이는 부분만이다.
  관절점 keypoints.label_camera 와 같은 투영. 다른 물체(배·다른 사람)에 가려지면 1.
         수면 아래로 UNDERWATER_DEPTH 넘게 잠긴 점은 0 (보이지 않는 곳을 맞히라고 가르치지 않는다).
  뺌     화면에 보이는 화소가 MIN_PIXELS 보다 적고 보이는 관절점도 없는 사람 (너무 멀거나 다 잠김).

카메라 두 종류 (배 카메라와 높은 감시 카메라)
  boat   수면 위 0.3~0.9 m, 3~45 m 떨어져서 (배 회전대 카메라: 640×360, 시야각 30°)
  high   수면 위 2~10 m, 8~60 m (해변 감시탑·드론. 경보·GPS 찍기용 감시 카메라)
  near   --near 일 때만: 배 추적 카메라 자리 그대로 (구조가 진행되는 동안) 또는 익수자 0.6~3 m 앞.
         위 두 종류는 3 m 보다 가까운 장면이 없어서 배가 붙은 뒤 검출이 무너졌다 (2026-12-23, run_sim --record)
  far    --far 일 때만: 배가 다가가는 동안의 추적 카메라 자리, 또는 위 boat·high 를 20~90 m 떨어져서.
         가까운 장면을 더한 뒤 25~50 m 익수자 검출이 83% → 75% 로 떨어져서 넣었다 (2026-12-23)
  보는 방향은 목표 사람 쪽에서 무작위로 조금 비튼다 → 사람이 화면 가운데에만 있지 않게.
  카메라는 땅(모래) 속에 두지 않는다.

장면에서 지운 것: 머리 위 HELP! 글자, GPS 화살표, 표시점(site, 잡기 점 초록 점) (실제 카메라에는 안 보이는 표시라 모델이 그걸 보고 배우면 안 된다).
아직 없는 것 (다음 단계): 생김새·옷 무작위, 익수자 여러 명, 월미도 (학습 안 한 맵으로 시험할 때 씀).
"""
import argparse
import dataclasses
import json
import math
from pathlib import Path

import numpy as np

KPT_FLIP = [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15]   # COCO 17점 좌우 바꾸기
UNDERWATER_DEPTH = .15   # 이만큼 [m] 넘게 수면 아래인 관절점은 라벨 없음 (v=0)
MIN_PIXELS = 12          # 이보다 적게 보이고 보이는 관절점도 없으면 그 사람은 뺀다
MIN_BOX = 3.0            # 상자 가로·세로 최소 [px]
BOX_PAD = 1.0            # 상자 여유 [px]
NEAR_CLIP = .1           # 촬영 때 가까운 자르기 거리 [m]


@dataclasses.dataclass
class DataSettings:
    width: int = 640
    height: int = 360
    warmup: float = 3.0               # 장면 시작 후 첫 촬영까지 [s]
    seconds: float = 30.0             # 한 장면 길이 [s]
    shot_every: tuple = (1.0, 3.0)    # 촬영 간격 [s] 무작위
    views: int = 6                    # 촬영 한 번에 카메라 수
    victim_range: tuple = (20., 200.)  # 해안–익수자 거리 [m]
    wave_height: tuple = (0., 1.5)    # 파도 높이 슬라이더 [m] (종료 기준 1.5 m)
    victim_share: float = .5          # 카메라 목표가 익수자일 확률 (익수자 상자가 적어서 늘림, 12/21 시험: .35 → 상자의 5%)
    empty_share: float = .08          # 사람 없는 바다를 볼 확률 (오탐 줄이기)
    high_share: float = .3            # 높은 감시 카메라 비율
    jpeg_quality: int = 92
    boat_distance: tuple = (3., 45.)  # boat 카메라: 목표까지 거리 [m]
    high_distance: tuple = (8., 60.)  # high 카메라: 목표까지 거리 [m]
    track_share: float = 0.           # 배 추적 카메라 자리에서 찍는 비율 (--far)
    track_min: float = 12.            # 추적 카메라가 익수자에 이보다 가까우면 안 찍는다 [m] (--far)
    unseen_keep: float = 1.           # train 에서 익수자가 안 보이는 장을 남기는 비율 (--far: 파도에 가린 장이 70%)
    near: bool = False                # 가까운 장면만 (배 추적 카메라 + 익수자 바로 앞)
    near_boat_share: float = .7       # near 중 배 추적 카메라 자리에서 찍는 비율
    near_range: tuple = (.6, 3.)      # near 나머지: 익수자까지 거리 [m]


def role_of(person):
    """사람 이름 → 역할 (2단 분류기 라벨). victim 만 빠진 사람이다."""
    if person == 'human':
        return 'victim'
    if 'route_swimmer' in person:
        return 'swimmer'
    if 'bather' in person:
        return 'bather'
    return 'shore'


# ── 카메라 ────────────────────────────────────────────

def free_camera(eye, target):
    """눈 위치·보는 점 → MuJoCo 자유 카메라 값 (lookat, distance, azimuth°, elevation°)."""
    eye, target = np.asarray(eye, float), np.asarray(target, float)
    v = target - eye
    d = float(np.linalg.norm(v))
    if d < 1e-6:
        raise ValueError('눈과 보는 점이 같습니다.')
    return target, d, math.degrees(math.atan2(v[1], v[0])), math.degrees(math.asin(np.clip(v[2] / d, -1, 1)))


def camera_frame(eye, target):
    """회전 행렬 (열 = 오른쪽·위·뒤, keypoints.project 와 같은 정의). 화면은 늘 수평."""
    forward = np.asarray(target, float) - np.asarray(eye, float)
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, [0., 0., 1.])
    right /= np.linalg.norm(right)
    up = np.cross(right, forward)
    return np.column_stack([right, up, -forward])


def turn(eye, target, yaw, pitch):
    """눈은 그대로 두고 보는 방향만 yaw·pitch [rad] 만큼 돌린 새 보는 점."""
    eye = np.asarray(eye, float)
    v = np.asarray(target, float) - eye
    d = np.linalg.norm(v)
    az = math.atan2(v[1], v[0]) + yaw
    el = float(np.clip(math.asin(np.clip(v[2] / d, -1, 1)) + pitch, -1.4, 1.4))
    return eye + d * np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)])


# ── 라벨 ──────────────────────────────────────────────

def yolo_line(box, uv, flags, width, height):
    """YOLO-pose 한 줄. box = (x0, y0, x1, y1) [px]."""
    x0, y0, x1, y1 = box
    parts = [0, (x0 + x1) / 2 / width, (y0 + y1) / 2 / height, (x1 - x0) / width, (y1 - y0) / height]
    for (x, y), v in zip(uv, flags):
        parts += [0., 0., 0] if v == 0 else [x / width, y / height, int(v)]
    return ' '.join(f'{p:.6f}' if isinstance(p, float) else str(p) for p in parts)


def person_box(mask, uv, flags, width, height):
    """보이는 화소 ∪ 보이는(v=2) 관절점의 상자 (x0, y0, x1, y1) [px], 화면 안으로 자름. 없으면 None."""
    xs, ys = [], []
    rows, cols = np.nonzero(mask)
    if len(rows):
        xs += [cols.min(), cols.max() + 1]
        ys += [rows.min(), rows.max() + 1]
    seen = uv[flags == 2]
    if len(seen):
        xs += [seen[:, 0].min(), seen[:, 0].max()]
        ys += [seen[:, 1].min(), seen[:, 1].max()]
    if not xs or max(xs) - min(xs) < MIN_BOX or max(ys) - min(ys) < MIN_BOX:   # 여유를 붙이기 전 크기로 본다
        return None
    x0 = max(0., min(xs) - BOX_PAD)
    y0 = max(0., min(ys) - BOX_PAD)
    x1 = min(float(width), max(xs) + BOX_PAD)
    y1 = min(float(height), max(ys) + BOX_PAD)
    return float(x0), float(y0), float(x1), float(y1)


def data_yaml(root):
    return (f'path: {Path(root).resolve()}\ntrain: images/train\nval: images/val\n'
            f'kpt_shape: [17, 3]\nflip_idx: {KPT_FLIP}\nnames:\n  0: person\n')


# ── 장면 ──────────────────────────────────────────────

class Collector:
    """하나개 세션 하나를 돌리며 촬영한다."""

    def __init__(self, settings, rng, victim_range, wave_height, session=None):
        """session 을 주면 그 세션을 그대로 찍는다 (run_sim --record). 없으면 새로 만든다."""
        import mujoco

        from sim import run_sim
        from sim.robot.camera_render import Renderer
        from sim.world import keypoints, sim_gui

        self.s, self.rng = settings, rng
        self.wave_height = wave_height
        if session is None:
            setup = run_sim.SceneSetup('hanagae', False, 'high', 'clear', True)
            args = argparse.Namespace(launch_delay=3, victim_range=victim_range, timeout=1e9)
            session = run_sim.open_session(setup, args)
            run_sim.apply_controls(session, dict(wave_height=wave_height))
        self.session = session
        self.world = self.session.world
        self.model, self.data = self.world.model, self.world.data
        from sim.water.water import Water
        self.water = next(part for part in self.world.parts if isinstance(part, Water))
        self.people = keypoints.people(self.model)
        self.keypoints, self.run_sim = keypoints, run_sim
        self.screen = sim_gui._Screen(self.model)
        self.screen.robot_camera = True   # 바람 줄 같은 화면 표시를 뺀다 (run_sim._draw_wind)
        self.screen.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        visual = self.model.vis.global_
        visual.offwidth = max(int(visual.offwidth), settings.width)
        visual.offheight = max(int(visual.offheight), settings.height)
        self.renderer = Renderer(self.model, settings.height, settings.width, max_geom=sim_gui.SCENE_GEOMS)
        self.option = mujoco.MjvOption()
        from sim import config
        self.option.geomgroup[config.Groups.PHYSICS] = 1
        self.option.geomgroup[config.Groups.VISUAL] = 1
        self.option.sitegroup[:] = 0   # 잡기 점 등 표시점(초록 점)은 실제 카메라에 안 보인다
        self._copy_geoms = sim_gui._copy_geoms
        self._geom_fields = sim_gui._GEOM_FIELDS
        self._person_tables()

    def _person_tables(self):
        """geom·skin 번호 → 사람 번호 (+1, 0 = 사람 아님)."""
        import mujoco

        m = self.model
        self.geom_person = np.zeros(m.ngeom, np.int32)
        self.skin_person = np.zeros(max(m.nskin, 1), np.int32)
        roots = {}
        for k, person in enumerate(self.people, start=1):
            body = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, person)
            if body >= 0:
                roots[int(m.body_rootid[body])] = k
        # 사람 몸이 다른 몸체(배 등)의 자식일 수는 없으니 뿌리로 고른다. 뿌리가 world(0) 인 mocap 은 이름으로
        for g in range(m.ngeom):
            root = int(m.body_rootid[m.geom_bodyid[g]])
            if root in roots and root != 0:
                self.geom_person[g] = roots[root]
            else:
                name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, int(m.geom_bodyid[g])) or ''
                self.geom_person[g] = self._prefix(name)
        for i in range(m.nskin):
            self.skin_person[i] = self._prefix(mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_SKIN, i) or '')

    def _prefix(self, name):
        best = 0
        for k, person in enumerate(self.people, start=1):
            if (name == person or name.startswith(person + '_')) and (
                    best == 0 or len(person) > len(self.people[best - 1])):
                best = k
        return best

    def step_to(self, t):
        while self.data.time < t and not self.session.step():
            pass

    def surface(self, x, y):
        return float(self.water.wave_height(x, y, float(self.data.time)))

    def _eye_ok(self, eye):
        from sim.world.coast_map import sand_height
        return eye[2] > sand_height(eye[0]) + .3 and eye[2] > self.surface(eye[0], eye[1]) + .2

    def sample_view(self, points):
        """(눈, 보는 점, 시야각, 종류, 목표 사람) 하나. 못 고르면 None."""
        rng, s = self.rng, self.s
        wet = [p for p in self.people if role_of(p) != 'shore']
        r = rng.random()
        if r < s.empty_share:
            target_person = None
            victim = points['human'].mean(axis=0)
            target = victim + np.array([rng.uniform(-60, 0), rng.uniform(-60, 60), 0.])
            target[2] = self.surface(target[0], target[1])
        else:
            if r < s.empty_share + s.victim_share or not wet:
                target_person = 'human'
            else:
                target_person = wet[rng.integers(len(wet))]
            target = points[target_person].mean(axis=0)
        high = rng.random() < s.high_share
        fovy = 30. if rng.random() < .6 else float(rng.uniform(30, 60))
        for _ in range(30):
            if high:
                dist, lift = math.exp(rng.uniform(*np.log(s.high_distance))), rng.uniform(2, 10)
            else:
                dist, lift = math.exp(rng.uniform(*np.log(s.boat_distance))), rng.uniform(.3, .9)
            az = rng.uniform(0, 2 * math.pi)
            eye = target + dist * np.array([math.cos(az), math.sin(az), 0.])
            eye[2] = self.surface(eye[0], eye[1]) + lift
            if not self._eye_ok(eye):
                continue
            half_v = math.radians(fovy) / 2
            half_h = math.atan(math.tan(half_v) * self.s.width / self.s.height)
            look = turn(eye, target, rng.uniform(-.8, .8) * half_h, rng.uniform(-.6, .6) * half_v)
            return eye, look, fovy, 'high' if high else 'boat', target_person
        return None

    def _track_view(self, camera, fovy, half_h, half_v, kind):
        """배 추적 카메라 자리·방향을 조금 흔든 시점."""
        rng, pose = self.rng, camera.gimbal.pose(self.data)
        eye = pose.position + rng.uniform(-.08, .08, 3)
        look = turn(eye, eye + pose.forward, rng.uniform(-.5, .5) * half_h, rng.uniform(-.5, .5) * half_v)
        return eye, look, fovy, kind, 'human'

    def sample_far_view(self, points):
        """먼 장면 하나: 다가가는 배의 추적 카메라, 아니면 거리만 늘린 sample_view."""
        s = self.s
        camera = self.session.sortie.person_camera
        if camera is not None and self.rng.random() < s.track_share:
            away = np.linalg.norm(camera.gimbal.mount(self.data) - points['human'].mean(axis=0))
            if away >= s.track_min:
                half_v = math.radians(30.) / 2
                return self._track_view(camera, 30., math.atan(math.tan(half_v) * s.width / s.height), half_v, 'far_boat')
        return self.sample_view(points)

    def sample_near_view(self, points):
        """가까운 장면 하나 (sample_view 와 같은 형식). 배에 가려진 장면도 그대로 쓴다 (실제로 그렇게 보인다)."""
        rng, s = self.rng, self.s
        fovy = 30. if rng.random() < .7 else float(rng.uniform(30, 60))
        half_v = math.radians(fovy) / 2
        half_h = math.atan(math.tan(half_v) * s.width / s.height)
        camera = self.session.sortie.person_camera
        if camera is not None and rng.random() < s.near_boat_share:
            return self._track_view(camera, fovy, half_h, half_v, 'near_boat')
        target = points['human'].mean(axis=0)
        for _ in range(30):
            az, dist = rng.uniform(0, 2 * math.pi), rng.uniform(*s.near_range)
            eye = target + dist * np.array([math.cos(az), math.sin(az), 0.])
            eye[2] = self.surface(eye[0], eye[1]) + rng.uniform(.2, .9)
            if self._eye_ok(eye):
                aim = np.array([target[0], target[1], self.surface(target[0], target[1])])
                return (eye, turn(eye, aim, rng.uniform(-.7, .7) * half_h, rng.uniform(-.5, .5) * half_v), fovy,
                        'near', 'human')
        return None

    def _clean_user_scene(self):
        """실제 카메라에 안 보이는 표시(HELP 글자, GPS 화살표)를 지운다."""
        import mujoco

        scn = self.screen.user_scn
        keep = 0
        for i in range(scn.ngeom):
            g = scn.geoms[i]
            label = bytes(g.label).split(b'\0')[0] if not isinstance(g.label, str) else g.label.encode()
            arrow = int(g.type) == int(mujoco.mjtGeom.mjGEOM_ARROW)
            if label or arrow:
                continue
            if keep != i:
                target = scn.geoms[keep]
                for field in self._geom_fields:
                    setattr(target, field, getattr(g, field))
            keep += 1
        scn.ngeom = keep

    def shoot(self, eye, look, fovy, rotation=None):
        """(RGB, 사람 번호 영상 (H, W) 0 = 없음, 깊이 [m], 회전, 초점). 구분 영상은 self.segment 에 남긴다.
        rotation: 배에 붙은 카메라처럼 기울어진 화면이면 회전 행렬 (3, 3) (열 = 오른쪽·위·뒤). 없으면 화면은 수평."""
        import mujoco

        from sim.robot.camera_render import render_segment_depth

        cam = self.screen.cam
        cam.lookat[:], cam.distance, cam.azimuth, cam.elevation = free_camera(eye, look)
        self.screen.user_scn.ngeom = 0
        idle = getattr(self.session, 'view_idle', None)   # GUI 가 뒤 스레드에서 수면 메시를 올리는 중이면 고쳐 쓰지 않는다
        mesh_id, hfield = self.session.sync_visuals(self.screen, surface=idle is None or idle())
        self._clean_user_scene()
        r = self.renderer
        r._gl_context.make_current()
        for mesh in self.run_sim._mesh_ids(mesh_id):
            mujoco.mjr_uploadMesh(self.model, r._mjr_context, mesh)
        if hfield is not None:
            mujoco.mjr_uploadHField(self.model, r._mjr_context, int(hfield))
        visual, clip = self.model.vis.global_, self.model.vis.map
        saved = float(visual.fovy), float(clip.znear)
        visual.fovy = fovy
        # 모델 기본 znear 는 맵 크기(약 420 m)의 1% = 4.2 m 라 가까운 수면·사람이 잘려 구멍이 난다 (person_camera 와 같은 이유)
        clip.znear = NEAR_CLIP / float(self.model.stat.extent)
        try:
            r.update_scene(self.data, camera=cam, scene_option=self.option)
            if rotation is not None:
                for eye_camera in r.scene.camera:
                    eye_camera.forward[:], eye_camera.up[:] = -rotation[:, 2], rotation[:, 1]
            first = r.scene.ngeom
            self._copy_geoms(self.screen.user_scn, r.scene)
            # 장식(물보라·거품 등)은 사람이 아니다. 일부는 segid 를 초기화하지 않고 만들어 쓰레기 값이 들어오고,
            #   render_segment_depth 가 그 값으로 표를 읽다 터졌다 (2026-12-21, 장면 4개째 IndexError) → -1 로 고정
            for i in range(first, r.scene.ngeom):
                r.scene.geoms[i].segid = -1
            r._gl_context.make_current()
            image = r.render().copy()
            segment, depth = render_segment_depth(r)
        finally:
            visual.fovy, clip.znear = saved
        image[(image == 0).all(axis=-1)] = self.run_sim.BowCameraInset.SKY
        self.segment = segment
        ids, kinds = segment[..., 0], segment[..., 1]
        who = np.zeros(ids.shape, np.int32)
        geom = (kinds == int(mujoco.mjtObj.mjOBJ_GEOM)) & (ids >= 0)
        who[geom] = self.geom_person[ids[geom]]
        skin = (kinds == int(mujoco.mjtObj.mjOBJ_SKIN)) & (ids >= 0)
        who[skin] = self.skin_person[np.minimum(ids[skin], len(self.skin_person) - 1)]
        focal = (self.s.height / 2) / math.tan(math.radians(fovy) / 2)
        return image, who, depth, camera_frame(eye, look) if rotation is None else rotation, focal

    def labels(self, points, eye, rotation, focal, who, depth):
        """[(사람, 상자, uv, flags)]."""
        kp, s = self.keypoints, self.s
        out = []
        for k, person in enumerate(self.people, start=1):
            pts = points[person]
            uv, z = kp.project(pts, eye, rotation, focal, s.width, s.height)
            flags = kp.visibility(uv, z, s.width, s.height, depth)
            for i, p in enumerate(pts):
                if flags[i] and p[2] < self.surface(p[0], p[1]) - UNDERWATER_DEPTH:
                    flags[i] = 0
            mask = who == k
            if mask.sum() < MIN_PIXELS and not (flags == 2).any():
                continue
            box = person_box(mask, uv, flags, s.width, s.height)
            if box is None:
                continue
            out.append((person, box, np.nan_to_num(uv), flags, int(mask.sum())))
        return out

    def close(self):
        self.renderer.close()


def run_episode(index, out, settings, seed, split):
    """장면 하나를 만들고 찍어 저장한다. 저장한 장 수를 돌려준다."""
    from PIL import Image

    rng = np.random.default_rng([seed, index])
    victim_range = float(rng.uniform(*settings.victim_range))
    wave = float(rng.uniform(*settings.wave_height))
    c = Collector(settings, rng, victim_range, wave)
    images, labels = out / 'images' / split, out / 'labels' / split
    images.mkdir(parents=True, exist_ok=True)
    labels.mkdir(parents=True, exist_ok=True)
    saved = 0
    t = settings.warmup
    try:
        partial = out / f'meta_{index:04d}.jsonl.part'   # 다 찍으면 이름에서 .part 를 뗀다 → 이어 만들 때 건너뜀
        with open(partial, 'w') as meta:
            while t <= settings.seconds:
                c.step_to(t)
                if c.data.time < t - 1e-6:   # 구조가 먼저 끝나 시간이 멈췄다: 같은 장면을 되풀이해 찍지 않는다
                    break
                points = c.keypoints.all_world_points(c.world)
                for v in range(settings.views):
                    view = (c.sample_near_view(points) if settings.near else
                            c.sample_far_view(points) if settings.track_share else c.sample_view(points))
                    if view is None:
                        continue
                    eye, look, fovy, kind, target = view
                    image, who, depth, rotation, focal = c.shoot(eye, look, fovy)
                    found = c.labels(points, eye, rotation, focal, who, depth)
                    if (split == 'train' and settings.unseen_keep < 1 and all(role_of(f[0]) != 'victim' for f in found)
                            and rng.random() >= settings.unseen_keep):
                        continue
                    name = f'e{index:04d}_t{int(round(t * 10)):04d}_v{v}'
                    Image.fromarray(image).save(images / f'{name}.jpg', quality=settings.jpeg_quality)
                    lines = [yolo_line(box, uv, flags, settings.width, settings.height)
                             for _, box, uv, flags, _ in found]
                    (labels / f'{name}.txt').write_text('\n'.join(lines) + ('\n' if lines else ''))
                    meta.write(json.dumps(dict(
                        image=f'images/{split}/{name}.jpg', episode=index, time=round(t, 2), split=split,
                        wave_height=round(wave, 3), victim_range=round(victim_range, 1), camera=kind,
                        fovy=round(fovy, 1), eye=np.round(eye, 2).tolist(),
                        eye_above_water=round(float(eye[2] - c.surface(eye[0], eye[1])), 2), target=target,
                        people=[dict(name=p, role=role_of(p), box=np.round(box, 1).tolist(),
                                     distance=round(float(np.linalg.norm(points[p].mean(axis=0) - eye)), 2),
                                     visible_keypoints=int((flags == 2).sum()), pixels=px)
                                for p, box, uv, flags, px in found]), ensure_ascii=False) + '\n')
                    saved += 1
                t += float(rng.uniform(*settings.shot_every))
        partial.rename(out / f'meta_{index:04d}.jsonl')
    finally:
        c.close()
    return saved


def _worker(job):
    """장면 하나. 실패해도 전체 수집은 멈추지 않는다 (그때까지 찍은 장은 영상·라벨·meta 가 짝으로 남는다)."""
    import traceback

    index, out, settings, seed, split = job
    try:
        return index, run_episode(index, Path(out), settings, seed, split), None
    except Exception:
        return index, 0, traceback.format_exc()   # 줄이지 않는다: 시뮬레이터 안쪽 어느 줄인지 봐야 한다 (12/22 장면 32·33·66·72)


def _report(index, n, error, failed):
    if error:
        failed.append(index)
        print(f'장면 {index}: 실패\n{error}', flush=True)
    else:
        print(f'장면 {index}: {n}장', flush=True)
    return n


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--out', required=True, help='저장 폴더 (results/ 아래 권장, git 에 올리지 않음)')
    p.add_argument('--episodes', type=int, default=4)
    p.add_argument('--start', type=int, default=0, help='장면 번호 시작 (이어서 만들 때)')
    p.add_argument('--workers', type=int, default=1)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--seconds', type=float, default=DataSettings.seconds)
    p.add_argument('--views', type=int, default=DataSettings.views)
    p.add_argument('--val-every', type=int, default=5, help='장면 번호가 이 수의 배수면 val (장면 단위로 나눔)')
    near_far = p.add_mutually_exclusive_group()
    near_far.add_argument('--far', action='store_true', help='먼 장면만 (익수자 20~90 m)')
    near_far.add_argument('--near', action='store_true', help='3 m 안쪽·배 추적 카메라 장면만 (익수자 20~60 m, --seconds 50 권장)')
    a = p.parse_args(argv)
    settings = DataSettings(seconds=a.seconds, views=a.views)
    if a.far:
        settings = dataclasses.replace(settings, track_share=.35, unseen_keep=.35, victim_range=(50., 150.), victim_share=.75,
                                       boat_distance=(20., 80.), high_distance=(25., 90.))
    if a.near:
        settings = dataclasses.replace(settings, near=True, victim_range=(20., 60.))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / 'data.yaml').write_text(data_yaml(out))
    jobs = [(i, str(out), settings, a.seed, 'val' if i % a.val_every == 0 else 'train')
            for i in range(a.start, a.start + a.episodes) if not (out / f'meta_{i:04d}.jsonl').exists()]
    if len(jobs) < a.episodes:
        print(f'이미 다 찍은 장면 {a.episodes - len(jobs)}개는 건너뜀', flush=True)
    total, failed = 0, []
    if a.workers <= 1:
        for job in jobs:
            total += _report(*_worker(job), failed)
    else:
        import multiprocessing as mp
        with mp.get_context('spawn').Pool(a.workers) as pool:
            for result in pool.imap_unordered(_worker, jobs):
                total += _report(*result, failed)
    print(f'모두 {total}장 → {out}' + (f' (실패한 장면 {sorted(failed)})' if failed else ''))


if __name__ == '__main__':
    main()
