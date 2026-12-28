"""학습한 자세추정 모델(YOLO)로 익수자 찾기 (담당: 동경). TruthPersonDetector 자리에 끼운다.

    python -m sim.run_sim --detector yolo --pose-model results/vision_models/yolo11s-pose-far/weights/best.pt

색 영상 → YOLO (사람 상자 + COCO 17점) → 사람 고르기 → PersonDetection. 그 뒤(거리·추적·접근)는 정답 검출기와 같다.
  영상      학습 데이터와 같은 방법으로 그린다 (vision_data.Collector.shoot: 출렁이는 수면·물보라·발버둥 팔다리 포함)
  거리      정답 검출기와 같은 깊이 영상 (스테레오 오차는 PersonCamera 가 더한다). 관절점 둘레 화소만 쓴다
  고르기    모델은 '사람' 하나만 안다 → 보이는 사람마다 따로 추적하며 익수자인지 판단한다 (camera_distress).
            정상으로 판단한 사람은 후보에서 뺀다. 남은 사람 중 추적 위치 (없으면 신고 위치·GPS) 에 가까운 사람.
            항해 중에는 한 장만 보여도 카메라를 멈춰 지켜보지만, 배는 confirmed 일 때만 그쪽으로 간다 (해변 사람을 보고
            익수자 앞을 떠났다, 2026-12-28 하나개 파도 1.5 m). 구조 접근 중에는 SOLID_FRAMES 장은 봐야 따라간다.
            GPS 자리를 수색하기 전에는 GPS 근처 사람만 후보다 (_away). 항로에서 튜브로 물장구치는 사람을 위험으로 보고
            GPS 에서 25 m 떨어진 그 사람을 구하러 갔다 (2026-12-28 하나개 100 m)
  되돌리기  항해 중 따라가던 사람이 정상이면 released 를 켜고, 항해 쪽(sortie)이 추적과 목표를 되돌린다.
            구조 접근 중에는 여기서 되돌린다: 정상이거나 LOST 초 넘게 못 보면 추적을 버리고 익수자가 있던 자리(home)로.
            (월미도 파도 1.5 m: 한 장 오검출을 쫓다 놓친 뒤 추정 자리가 50 m 넘게 흘러가, 다시 보인 익수자를 버렸다, 2026-12-28)
            잡기 대기 중에는 못 볼 때만 home 으로 되돌리고, 판정으로는 놓지 않는다 (배를 잡고 조용해진 익수자).
            견인 중에는 익수자가 손잡이를 잡고 있으므로 손잡이 둘레의 사람만 고르고, 못 보면 손잡이 자리를 home 으로 둔다
            (배 옆이 화면 밖일 때 해변 사람으로 넘어가, 손이 풀리자 그쪽으로 갔다, 2026-12-28 하나개 파도 1.5 m).
  몸 방향   얼굴 5점·어깨 2점을 평균 체형에 맞춰 돌려 본다 (fit_yaw)
정답(누구인지)은 stats 기록에만 쓰고 고르는 데는 쓰지 않는다.
"""
import math

import numpy as np

from sim.robot.camera_distress import DANGER, NORMAL, CameraJudge
from sim.robot.person_camera import PersonDetection

CONF = .25              # 모델 확신도 하한 [시험값]
KEYPOINT_CONF = .5      # 이보다 확신이 낮은 관절점은 안 쓴다
FACE, SHOULDERS = slice(0, 5), slice(5, 7)
UPPER = slice(0, 11)    # 물 위에 나올 수 있는 점: 얼굴·어깨·팔꿈치·손목
BODY_DEPTH = .5         # 한 사람으로 보는 깊이 차이 [m]
TRACK_GATE = 3.0        # 추적 위치에서 이만큼 [m] + 오차 3σ 안의 사람만 같은 사람으로 본다
GPS_GATE = 10.0         # 처음 찾을 때 GPS 에서 이만큼 [m] + 거리 오차 σ 안
SAME_PERSON = 2.0       # 앞 장의 사람과 이만큼 [m] + 거리 오차 2σ + 그동안 헤엄친 거리 안이면 같은 사람
SWIM = .8               # 헤엄치는 속력 [m/s]
SOLID_FRAMES, SOLID_SECONDS = 3, 3.0
LOST = 3.0              # 구조 접근 중 이만큼 [s] 못 보면 추적을 버린다
MOVED = 4.0             # 안 보이는 동안 헤엄쳤다고 보는 거리의 상한 [m] (크면 다른 사람과 이어진다)
TWIN = 1.0              # 이보다 [m] 가까운 두 기록은 한 사람으로 합친다
FORGET = 30.0           # 이만큼 [s] 안 보이면 그 사람 기록을 지운다
WATCH_SECONDS = 8.0     # GPS 에서 먼 사람은 위험 판정이 나거나, 정상이 아닌 채 이만큼 [s] 봤을 때 그쪽으로 간다
YAW_MIN_POINTS = 4      # 몸 방향을 맞추는 데 필요한 점 수 (7점 중)
YAW_MAX_ERROR = .06     # 맞춘 뒤 점 하나당 남은 오차 [m] 가 이보다 크면 방향을 버린다


def upper_body(world):
    """평균 체형: 처음 자세의 얼굴 5점·어깨 2점 (7, 3), 얼굴 가운데 기준 월드 축. BodyPrior 와 같은 뜻의 yaw = 0."""
    import mujoco

    from sim import config
    from sim.world import keypoints

    data = mujoco.MjData(world.model)
    mujoco.mj_forward(world.model, data)
    points = keypoints.world_points(world.model, data, config.Names.HUMAN_BODY)[:7]
    return points - points[FACE].mean(axis=0)


def fit_yaw(shape, uv, weight, depth, pose):
    """화소 점 uv (7, 2) 에 가장 잘 맞는 몸 yaw [rad]. 점이 적거나 안 맞으면 None.

    자리는 모른다고 보고 (가중 평균을 빼고) 모양만 비교한다. 왼쪽·오른쪽 점을 따로 알아서 앞뒤가 뒤집히지 않는다."""
    use = weight >= KEYPOINT_CONF
    if use.sum() < YAW_MIN_POINTS or not use[SHOULDERS].any():
        return None
    w = weight[use] / weight[use].sum()
    seen = (uv[use] - (pose.width / 2, pose.height / 2)) * depth / pose.focal   # 화소 → 그 거리에서의 자리 [m]
    middle = w @ seen                            # 화면 가장자리면 비스듬히 보인다 → 그 자리에 놓고 비춘다
    seen = seen - middle
    yaws = np.radians(np.arange(0., 360., 3.))
    c, s = np.cos(yaws)[:, None], np.sin(yaws)[:, None]
    p = shape[use]
    turned = np.stack([c * p[:, 0] - s * p[:, 1], s * p[:, 0] + c * p[:, 1], np.broadcast_to(p[:, 2], (len(yaws), len(p)))], -1)
    scale = depth / np.maximum(depth + turned @ pose.forward, .1)
    model = np.stack([(middle[0] + turned @ pose.right) * scale, (middle[1] - turned @ pose.up) * scale], -1)
    model = model - np.einsum('n,knd->kd', w, model)[:, None]
    error = np.sqrt((np.sum((model - seen) ** 2, -1) @ w))
    best = int(error.argmin())
    return float(yaws[best]) if error[best] <= YAW_MAX_ERROR else None


def body_pixels(depth, box, joints):
    """(깊이 [m], 사람 화소 rows, cols). 확신 있는 상체 관절점 둘레, 없으면 상자 안에서 가까운 쪽 화소."""
    height, width = depth.shape
    x0, y0 = max(int(box[0]), 0), max(int(box[1]), 0)
    x1, y1 = min(int(math.ceil(box[2])), width), min(int(math.ceil(box[3])), height)
    if x1 <= x0 or y1 <= y0:
        return None
    inside = np.zeros(depth.shape, bool)
    radius = max(1, int(round(.04 * max(x1 - x0, y1 - y0))))
    for u, v, conf in joints:
        if conf >= KEYPOINT_CONF:
            r, c = int(v), int(u)
            inside[max(r - radius, y0):max(min(r + radius + 1, y1), 0), max(c - radius, x0):max(min(c + radius + 1, x1), 0)] = True
    if not inside.any():
        inside[y0:y1, x0:x1] = True
        middle = float(np.percentile(depth[inside], 25))   # 뒤쪽 수면·하늘은 멀다
    else:
        middle = float(np.median(depth[inside]))
    rows, cols = np.nonzero(inside & (np.abs(depth - middle) <= BODY_DEPTH))
    return (float(np.median(depth[rows, cols])), rows, cols) if len(rows) else None


def choose(people, expected):
    """expected = (월드 xy, 허용 거리) 에 가장 가까운, 정상이 아닌 사람. 위험 판정이 난 사람이 먼저다. 없으면 None."""
    if expected is None:
        return None
    center, gate = expected
    near = [(p.level != DANGER, float(np.linalg.norm(p.xy - center)), p) for p in people if p.level != NORMAL]
    near = [item for item in near if item[1] <= gate + item[2].sigma]
    return min(near, key=lambda item: item[:2])[2] if near else None


class Person:
    """화면에서 이어서 본 한 사람."""

    def __init__(self, number):
        self.number = number
        self.judge = CameraJudge()
        self.xy = self.sigma = self.time = None
        self.watched = 0.0      # 이어서 본 시간 [s]
        self.times = []         # 최근 SOLID_SECONDS 안에 본 시각

    @property
    def level(self):
        return self.judge.level

    @property
    def solid(self):
        return len(self.times) >= SOLID_FRAMES

    def see(self, time, box, joints, z, focal, xy, sigma, right):
        if self.time is not None and time - self.time < 1.0:
            self.watched += time - self.time
        self.xy, self.sigma, self.time = np.asarray(xy, float), float(sigma), float(time)
        self.times = [t for t in self.times if time - t <= SOLID_SECONDS] + [time]
        self.judge.add(time, box, joints, z, focal, xy, right)


class People:
    """보이는 사람들을 장마다 이어 붙인다 (가까운 짝부터)."""

    def __init__(self):
        self.known, self.count = [], 0

    def match(self, time, seen):
        """seen = [(xy, 거리 오차 σ)] → 같은 순서의 Person 목록."""
        self.known = [p for p in self.known if time - p.time <= FORGET]
        pairs = sorted((float(np.linalg.norm(p.xy - xy)), i, k)
                       for i, (xy, sigma) in enumerate(seen) for k, p in enumerate(self.known)
                       if np.linalg.norm(p.xy - xy) <= SAME_PERSON + 2 * sigma + min(SWIM * (time - p.time), MOVED))
        owner, used = {}, set()
        for _, i, k in pairs:
            if i not in owner and k not in used:
                owner[i] = self.known[k]
                used.add(k)
        for i, person in list(owner.items()):   # 지금 안 보이는 기록이 같은 자리에 있으면 합친다 (오래 본 쪽을 남긴다)
            twins = [p for k, p in enumerate(self.known) if k not in used and np.linalg.norm(p.xy - seen[i][0]) < TWIN]
            if twins:
                keep = max([person, *twins], key=lambda p: (p.level == DANGER, p.watched))
                owner[i] = keep
                gone = [p for p in (person, *twins) if p is not keep]
                used = {self.known[k].number for k in used} | {keep.number}
                self.known = [p for p in self.known if p not in gone]
                used = {k for k, p in enumerate(self.known) if p.number in used}
        for i in range(len(seen)):
            if i not in owner:
                self.count += 1
                owner[i] = Person(self.count)
                self.known.append(owner[i])
        return [owner[i] for i in range(len(seen))]


class YoloPersonDetector:
    def __init__(self, session, weights):
        import torch
        from ultralytics import YOLO

        from sim.robot.vision_data import Collector, DataSettings

        self.session = session
        self.sortie = getattr(session, 'sortie', None)     # 월미도는 항해 없이 바로 구조 (HoldMission)
        self.mission = getattr(session, 'mission', None)
        self.model = YOLO(weights)
        self.device = 0 if torch.cuda.is_available() else 'cpu'
        s = self.settings = (self.mission.person_camera.settings if self.sortie is None
                             else self.sortie.settings.person_camera)
        self.collector = Collector(DataSettings(width=int(s.image_width), height=int(s.image_height)),
                                   None, None, None, session=session)
        self.shape = upper_body(session.world)
        self.people = People()
        self.target = None          # 지금 익수자로 고른 Person
        self.danger_xy = self.reported = None
        self.released = False       # 따라가던 사람이 정상이라 놓았다. 항해 쪽이 보고 끈다
        self.stats = dict(frames=0, people=0, picked=0, wrong=0, released=0, first=None, danger=None)
        self._predict(np.zeros((int(s.image_height), int(s.image_width), 3), np.uint8))   # 첫 추론은 느리다

    @property
    def camera(self):
        return self.mission.person_camera if self.sortie is None else self.sortie.person_camera

    @property
    def stage(self):
        """'SAIL' 항해·수색, 'APPROACH' 구조 접근, 'GRAB' 잡기 대기, 'TOW' 견인부터."""
        mission = self.mission if self.sortie is None else self.sortie.mission
        if mission is None:
            return 'SAIL'
        return mission.stage.value if mission.stage.value in ('APPROACH', 'GRAB') else 'TOW'

    def home(self):
        """추적이 없을 때 익수자가 있다고 볼 자리: 위험 판정이 난 사람을 마지막으로 본 곳, 없으면 신고 위치."""
        if self.danger_xy is not None:
            return self.danger_xy
        if self.reported is None:
            self.reported = np.array(self.camera.initial_guess if self.sortie is None else self.sortie.gps_fix, float)
        return self.reported

    def handle(self):
        """배 손잡이 자리 (월드 xy). 견인 중 익수자의 손이 있는 곳."""
        mission = self.mission if self.sortie is None else self.sortie.mission
        return np.array(mission.world.data.site_xpos[mission.grasp.target_site][:2])

    def _away(self, person):
        """GPS 자리를 아직 수색하지 않았는데 GPS 에서 먼 사람인지 (신고된 익수자가 아니라고 본다)."""
        return (self.stage == 'SAIL' and self.sortie._search_since is None
                and float(np.linalg.norm(person.xy - self.sortie.gps_fix)) > GPS_GATE + person.sigma)

    def _restart(self):
        """구조 접근 중 추적을 버리고 home 을 다시 본다 (HoldMission 은 추적이 없으면 initial_guess 로 간다)."""
        from sim.robot.person_camera import PersonTracker

        camera = self.camera
        camera.tracker, camera.keypoint_trackers = PersonTracker(camera.settings), {}
        self.target = None
        if self.stage != 'SAIL':
            camera.initial_guess = np.array(self.home())

    @property
    def confirmed(self):
        """고른 사람에게 가도 되는지: GPS 근처 사람이거나, 위험 판정이 났거나, 충분히 봤는데 정상이 아니거나."""
        p = self.target
        return p is not None and p.solid and (p.level == DANGER or p.watched >= WATCH_SECONDS or float(
            np.linalg.norm(p.xy - self.sortie.gps_fix)) <= GPS_GATE + p.sigma)

    def _predict(self, image):
        result = self.model.predict(image[..., ::-1].copy(), imgsz=640, conf=CONF, device=self.device, verbose=False)[0]
        boxes = result.boxes.xyxy.cpu().numpy()
        return boxes, result.keypoints.data.cpu().numpy() if len(boxes) else np.zeros((0, 17, 3))

    def capture(self, gimbal, data):
        """PersonCamera 가 정답 구분 영상 대신 부른다: ((색 영상, 깊이, 사람 번호), 깊이, 카메라 자세)."""
        pose = gimbal.pose(data)
        image, who, depth, _, _ = self.collector.shoot(pose.position, pose.position + pose.forward, gimbal.settings.fovy_deg)
        return (image, depth, who), depth, pose

    def expected(self):
        """익수자가 있을 곳 (월드 xy, 허용 거리 [m])."""
        sortie, camera = self.sortie, self.camera
        if camera.tracker.started:
            spread = math.sqrt(float(np.linalg.eigvalsh(camera.tracker.covariance[:2, :2])[-1]))
            return camera.estimate(), TRACK_GATE + 3 * spread
        if self.stage != 'SAIL':           # 하나개 구조 시작: 항해 때 추적한 자리를 넘겨받는다
            return camera.initial_guess, GPS_GATE
        if sortie.stage.value == 'SEARCH':
            return sortie._search_center, sortie.settings.search_radius
        return sortie.gps_fix, GPS_GATE

    def detect(self, frame, pose, data):
        image, depth, who = frame
        now, s = float(data.time), self.settings
        found = []
        for box, joints in zip(*self._predict(image)):
            body = body_pixels(depth, box, joints[UPPER])
            if body is None or body[0] > s.max_range:
                continue
            z, rows, cols = body
            xy = pose.point(float(cols.mean()) + .5, float(rows.mean()) + .5, z)[:2]
            found.append((box, joints, z, rows, cols, xy, z * z * s.disparity_sigma_px / (pose.focal * s.stereo_baseline)))
        people = self.people.match(now, [(f[5], f[6]) for f in found])
        for person, (box, joints, z, _, _, xy, sigma) in zip(people, found):
            person.see(now, box, joints, z, pose.focal, xy, sigma, pose.right[:2])
        self.stats['frames'] += 1
        self.stats['people'] += len(people)
        stage = self.stage
        if self.target is not None and (self.target.level == NORMAL and stage in ('SAIL', 'APPROACH') or self._away(self.target)):
            self.stats['released'] += 1
            self.danger_xy = None
            if stage == 'SAIL':
                self.target, self.released = None, True
                return None
            self._restart()
        if stage == 'TOW':
            self.danger_xy = self.handle()
        if stage != 'SAIL' and self.camera.tracker.started and now - self.camera.tracker.last_seen > LOST:
            self._restart()
        if stage == 'TOW' and not self.camera.tracker.started:
            self.camera.initial_guess = self.danger_xy.copy()
        pick = self._pick(people, stage)
        if pick is None:
            return None
        self.target = pick
        if pick.level == DANGER or stage == 'GRAB':
            self.danger_xy = pick.xy.copy()
        box, joints, z, rows, cols, _, _ = found[people.index(pick)]
        self._count(who, box, now)
        return self._detection(depth, pose, box, joints, z, rows, cols)

    def _pick(self, people, stage):
        near = []
        people = [p for p in people if not self._away(p)]
        if stage in ('GRAB', 'TOW'):
            near = [(float(np.linalg.norm(p.xy - self.home())), p.number, p) for p in people]
            near = [item for item in near if item[0] <= TRACK_GATE + item[2].sigma]
        if stage == 'TOW':
            people = [item[2] for item in near]
        if self.target in people and self.camera.tracker.started and (stage in ('GRAB', 'TOW') or self.target.level == DANGER):
            return self.target
        if stage in ('GRAB', 'TOW'):
            return min(near)[2] if near else None
        known = [p for p in people if p.solid or p is self.target or stage == 'SAIL']
        danger = [p for p in known if p.level == DANGER]
        if danger and self.target not in danger:   # 긴가민가한 사람을 따라가다 진짜를 봤다
            found = choose(danger, (self.home(), GPS_GATE if stage == 'APPROACH' else self.sortie.settings.search_radius))
            if found is not None:
                self._restart()
                return found
        return choose(known, self.expected())

    def _count(self, who, box, now):
        """기록용: 고른 상자 안에 정답 익수자 화소가 있는지, 처음 고른 시각·위험 판정 시각."""
        x0, y0, x1, y1 = (int(round(v)) for v in box)
        victim = self.collector.people.index('human') + 1
        right = bool((who[max(y0, 0):y1 + 1, max(x0, 0):x1 + 1] == victim).any())
        s = self.stats
        s['picked'] += 1
        s['wrong'] += not right
        if right and s['first'] is None:
            s['first'] = now
        if right and s['danger'] is None and self.target.level == DANGER:
            s['danger'] = now

    def _detection(self, depth, pose, box, kpts, z, rows, cols):
        keypoints, parts = {}, {}
        face = kpts[FACE][kpts[FACE][:, 2] >= KEYPOINT_CONF]
        head = body_pixels(depth, box, face) if len(face) else None
        if head is not None and abs(head[0] - z) <= BODY_DEPTH:
            keypoints['head'] = float(face[:, 0].mean()), float(face[:, 1].mean()), True
            parts['head'] = head[1], head[2]
        none = np.zeros(0, int)
        return PersonDetection(box=tuple(float(v) for v in box), pixels=len(rows), rows=rows, cols=cols,
                               keypoints=keypoints, body_rows=none, body_cols=none, parts=parts,
                               yaw=fit_yaw(self.shape, kpts[:7, :2], kpts[:7, 2], z, pose))

    def report(self):
        s = self.stats
        at = lambda t: '없음' if t is None else f'{t:.1f}초'   # noqa: E731
        return (f"YOLO 검출기: {s['frames']}장 중 {s['picked']}장에서 익수자를 골랐고, 그중 {s['wrong']}장은 익수자가 아니었습니다.\n"
                f"  익수자를 처음 고른 때 {at(s['first'])}, 위험 판정 {at(s['danger'])}, 정상이라 놓은 횟수 {s['released']}")

    def close(self):
        self.collector.close()
