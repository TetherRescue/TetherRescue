"""학습한 모델(YOLO 분할)로 뱃머리 카메라 영상에서 바위와 물놀이 사람 찾기 (담당: 동경).

    python -m sim.run_sim --headless --obstacle-model results/vision_models/yolo11n-seg-obstacle/weights/best.pt

CameraObstacleSensor (시뮬레이터 정답 영상) 자리에 끼운다. 나가는 형식(월드 xy 점 목록)이 같아 피하기는 그대로다.
  영상    뱃머리 카메라 자리·기울기 그대로 640×360, 화면 표시를 뺀 전체 장면 (학습 데이터 obstacle_data 와 같은 방법)
  찾기    YOLO 분할 → 물체마다 화소 영역. 클래스 0 = 바위, 1 = 사람
  거리    깊이 영상 + 스테레오 시차 오차 (사람 카메라와 같은 오차 크기, 물체마다 한 번씩 뽑는다)
  빼기    익수자 둘레 VICTIM_GAP 안의 사람은 장애물이 아니다. 익수자 자리는 정답이 아니라 추적·GPS 로 안다
정답은 stats 기록에만 쓴다.
"""
import math

import numpy as np

from sim import config
from sim.robot.obstacle import PERSON_MEMORY, SWIMMERS, AvoidSettings

ROCK, PERSON = 0, 1
CONF = .4               # 모델 확신도 하한 [시험값]
SCAN_HZ = 4.0           # 초당 최대 장 수 (한 장에 수면까지 그리므로 정답 센서의 10 번보다 줄인다)
VICTIM_GAP = 4.0        # 익수자(추적·GPS 자리)에서 이만큼 [m] + 거리 오차 안의 사람은 익수자로 본다
MIN_PIXELS = 20         # 이보다 작은 영역은 버린다
HULL_DEPTH = .3         # 카메라에서 이보다 [m] 가까운 화소는 화면 아래에 보이는 배 자신의 뱃머리로 보고 뺀다 (잰 값 0.15~0.17 m)
ROCKS = ('hanagae_reef_', 'hanagae_rock_')
WIDTH, HEIGHT = 640, 360


def mask_points(mask, depth, focal, position, rotation, shift=0.):
    """영역 화소의 월드 점 (N, 3): 세로줄마다 가장 가까운 화소 하나. 배 자신의 뱃머리는 뺀다.
    shift = 시차 오차 ÷ (초점 × 카메라 간격) [1/m]. 거리의 역수에 더한다: 1/z → 1/z + shift. 거리에 바로 더하면 (z + shift·z²)
    80 m 물체가 가끔 음수가 되어 배 바로 앞 장애물로 남았고, 갈 방향이 없어 바위에 걸렸다 (2026-12-28 하나개 100 m)."""
    near = np.where(mask & (depth >= HULL_DEPTH), depth, np.inf)
    rows, cols = np.argmin(near, axis=0), np.arange(mask.shape[1])
    z = near[rows, cols]
    keep = np.isfinite(z)
    z = np.where(keep, z, 1.)
    keep &= 1 / z + shift > 1e-3          # 오차로 무한히 멀어진 점은 버린다
    rows, cols, z = rows[keep], cols[keep], 1 / (1 / z[keep] + shift)
    height, width = mask.shape
    x, y = (cols + .5 - width / 2) / focal * z, -(rows + .5 - height / 2) / focal * z
    return position + np.stack([x, y, -z], -1) @ rotation.T


class YoloObstacles:
    """run_sim 이 world.obstacle_sensor 에 넣는 센서 공장. 모델·그리기 도구 하나를 항해·접근·견인 센서가 나눠 쓴다."""

    def __init__(self, session, weights):
        import torch
        from ultralytics import YOLO

        from sim.robot.person_camera import PersonCameraSettings
        from sim.robot.vision_data import Collector, DataSettings

        self.session = session
        self.model = YOLO(weights)
        self.device = 0 if torch.cuda.is_available() else 'cpu'
        pose = getattr(session, 'person_detector', None)
        self.collector = (pose.collector if pose is not None else
                          Collector(DataSettings(width=WIDTH, height=HEIGHT), None, None, None, session=session))
        s = PersonCameraSettings()
        self.noise, self.rng = s.disparity_sigma_px / s.stereo_baseline, np.random.default_rng(s.seed)
        self.truth = rock_geoms(session.world.model)
        self.stats = dict(frames=0, rocks=0, false_rocks=0, rock_frames=0, missed_rock_frames=0, people=0)
        self.predict(np.zeros((HEIGHT, WIDTH, 3), np.uint8))   # 첫 추론은 느리다

    def __call__(self, robot, settings=None):
        return YoloObstacleSensor(self, robot, AvoidSettings() if settings is None else settings)

    def predict(self, image):
        """[(클래스, 화소 영역 (H, W) bool)]."""
        import cv2

        result = self.model.predict(image[..., ::-1].copy(), imgsz=640, conf=CONF, device=self.device, verbose=False)[0]
        if result.masks is None:
            return []
        out = []
        for kind, polygon in zip(result.boxes.cls.cpu().numpy().astype(int), result.masks.xy):
            if len(polygon) < 3:
                continue
            mask = np.zeros(image.shape[:2], np.uint8)
            cv2.fillPoly(mask, [np.round(polygon).astype(np.int32)], 1)
            out.append((int(kind), mask.astype(bool)))
        return out

    def victim_spots(self):
        """익수자가 있다고 보는 자리들 (월드 xy): 카메라 추적, GPS, 견인 중이면 손잡이."""
        sortie = getattr(self.session, 'sortie', None)
        if sortie is None:
            return []
        spots = [] if sortie.gps_fix is None or sortie.mission is not None else [np.asarray(sortie.gps_fix, float)]
        camera = sortie.person_camera
        if camera is not None and camera.tracker.started:
            spots.append(np.asarray(camera.estimate(), float))
        if sortie.mission is not None:
            grasp = sortie.mission.grasp
            if grasp.is_held(sortie.world.data):
                spots.append(sortie.world.data.site_xpos[grasp.target_site][:2].copy())
        return spots

    def count(self, found, depth, reach):
        """기록용: 바위라고 한 영역에 정답 바위가 있는지, 가까운 바위를 놓친 장 수."""
        ids, kinds = self.collector.segment[..., 0], self.collector.segment[..., 1]
        import mujoco
        rock = (kinds == int(mujoco.mjtObj.mjOBJ_GEOM)) & (ids >= 0)
        rock[rock] = self.truth[ids[rock]]
        masks = [m for kind, m in found if kind == ROCK]
        s = self.stats
        s['frames'] += 1
        s['people'] += sum(int(kind) == PERSON for kind, _ in found)
        s['rocks'] += len(masks)
        s['false_rocks'] += sum(not (rock & m).any() for m in masks)
        near = rock & (depth <= reach)
        if near.sum() >= MIN_PIXELS:
            s['rock_frames'] += 1
            s['missed_rock_frames'] += not any((near & m).any() for m in masks)

    def report(self):
        s = self.stats
        return (f"장애물 모델: {s['frames']}장, 바위 {s['rocks']}개 (잘못 본 것 {s['false_rocks']}), "
                f"가까운 바위가 보인 {s['rock_frames']}장 중 놓침 {s['missed_rock_frames']}장, 사람 {s['people']}명")


class YoloObstacleSensor:
    def __init__(self, shared, robot, settings):
        self.shared, self.robot = shared, robot
        self.model = shared.session.world.model
        self.use(settings)

    def use(self, settings):
        from dataclasses import replace
        self.settings = replace(settings, scan_hz=min(settings.scan_hz, SCAN_HZ))

    def points(self, data):
        return self.look(data)[0][0]

    def look(self, data):
        """[(점 (N, 2), 기억할 시간 [s] 또는 None)]: 바위, 사람 (CameraObstacleSensor.look 과 같다)."""
        shared, s, camera = self.shared, self.settings, self.robot.camera_id
        position, rotation = data.cam_xpos[camera].copy(), data.cam_xmat[camera].reshape(3, 3).copy()
        image, _, depth, _, focal = shared.collector.shoot(position, position - rotation[:, 2],
                                                           float(self.model.cam_fovy[camera]), rotation)
        found = shared.predict(image)
        shared.count(found, depth, s.scan_range)
        rocks, people, spots = [], [], shared.victim_spots()
        for kind, mask in found:
            if mask.sum() < MIN_PIXELS:
                continue
            shift = float(shared.rng.normal()) * shared.noise / focal
            points = mask_points(mask, depth, focal, position, rotation, shift)
            points = points[points[:, 2] >= config.WaterParams.SURFACE_Z - s.min_height_below_surface][:, :2]
            distance = np.linalg.norm(points - position[:2], axis=1)
            points = points[distance <= s.scan_range]
            if not len(points):
                continue
            if kind == ROCK:
                rocks.append(points)
                continue
            center = np.median(points, axis=0)
            away = float(np.linalg.norm(center - position[:2]))
            gap = VICTIM_GAP + away * away * shared.noise / focal
            if all(np.linalg.norm(center - spot) > gap for spot in spots):
                people.append(points)
        join = lambda parts: np.concatenate(parts) if parts else np.zeros((0, 2))   # noqa: E731
        return [(join(rocks), None), (join(people), PERSON_MEMORY)]

    def close(self):
        """그리기 도구는 YoloObstacles 가 나눠 쓰므로 여기서 닫지 않는다."""


def rock_geoms(model):
    """geom 마다 바위인지 (정답 기록·학습 라벨용)."""
    import mujoco
    return np.array([(mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, i) or '').startswith(ROCKS)
                     for i in range(model.ngeom)], bool)
