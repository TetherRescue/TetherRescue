"""자세추정 모델 결과 영상 저장 (담당: 동경). run_sim 의 --record 가 쓴다.

    python -m sim.run_sim --headless --waves --victim-range 60 --timeout 60 \\
        --pose-model results/vision_models/yolo11s-pose-gpu/weights/best.pt --record results/videos/yolo11s.mp4

화면은 배의 사람 추적 카메라 (person_camera) 자리·방향이고, 그리는 방법은 학습 데이터와 같다 (vision_data.Collector).
모델은 '사람' 하나만 찾는다. 익수자 / 물놀이 사람 색 구분은 시뮬레이터 정답과 짝지은 것이다.
배 조종은 바꾸지 않는다: 미션은 지금처럼 정답 검출기를 쓰고, 모델 결과는 영상에만 그린다.
필요한 것: requirements-vision.txt, imageio-ffmpeg
"""
from pathlib import Path

import numpy as np

from sim.robot.pose_compare import CONF, MATCH_IOU, iou
from sim.robot.vision_data import Collector, DataSettings, role_of

FPS = 10
SCALE = 2
KEYPOINT_CONF = .5
LIMBS = ((5, 7), (7, 9), (6, 8), (8, 10), (5, 6), (5, 11), (6, 12), (11, 12), (11, 13), (13, 15), (12, 14), (14, 16),
         (0, 1), (0, 2), (1, 3), (2, 4))
RED, CYAN, YELLOW, GRAY = (255, 60, 60), (70, 210, 255), (255, 220, 0), (170, 170, 170)


def pair(truth, boxes):
    """검출마다 짝지은 정답 번호 (없으면 -1). IoU 큰 것부터."""
    owner = np.full(len(boxes), -1)
    if len(truth) and len(boxes):
        m = iou(truth, boxes)
        while m.max() >= MATCH_IOU:
            i, j = np.unravel_index(m.argmax(), m.shape)
            owner[j] = i
            m[i], m[:, j] = -1, -1
    return owner


class PoseRecorder:
    def __init__(self, session, weights, path):
        import imageio_ffmpeg
        import torch
        from ultralytics import YOLO

        self.session = session
        self.model, self.name = YOLO(weights), Path(weights).parent.parent.name
        self.device = 0 if torch.cuda.is_available() else 'cpu'
        self.settings = DataSettings()
        self.collector = Collector(self.settings, None, None, None, session=session)
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        size = self.settings.width * SCALE, self.settings.height * SCALE
        self.writer = imageio_ffmpeg.write_frames(str(path), size, fps=FPS, codec='libx264', quality=8)
        self.writer.send(None)
        self.path, self.next = path, 0.
        self.frames = self.seen = self.found = self.extra = 0

    def update(self):
        camera = getattr(self.session.sortie, 'person_camera', None)
        now = float(self.session.world.data.time)
        if camera is None or now + 1e-9 < self.next:
            return
        self.next = now + 1 / FPS
        c = self.collector
        pose = camera.gimbal.pose(c.data)
        points = c.keypoints.all_world_points(c.world)
        image, who, depth, rotation, focal = c.shoot(pose.position, pose.position + pose.forward, camera.settings.fovy_deg)
        truth = c.labels(points, pose.position, rotation, focal, who, depth)
        self.writer.send(self.draw(image, truth, now).tobytes())

    def draw(self, image, truth, now):
        import cv2

        result = self.model.predict(image[..., ::-1].copy(), imgsz=640, conf=CONF, device=self.device, verbose=False)[0]
        boxes, scores = result.boxes.xyxy.cpu().numpy(), result.boxes.conf.cpu().numpy()
        joints = result.keypoints.data.cpu().numpy() if len(boxes) else ()
        owner = pair(np.array([t[1] for t in truth], float).reshape(-1, 4), boxes)
        out = cv2.resize(image, None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_CUBIC)

        def put(text, xy, color, size=.55):
            cv2.putText(out, text, xy, cv2.FONT_HERSHEY_SIMPLEX, size, (0, 0, 0), 4, cv2.LINE_AA)
            cv2.putText(out, text, xy, cv2.FONT_HERSHEY_SIMPLEX, size, color, 1, cv2.LINE_AA)

        def rect(box, color, text, width=2):
            x0, y0, x1, y1 = (int(v * SCALE) for v in box)
            cv2.rectangle(out, (x0, y0), (x1, y1), color, width)
            put(text, (x0, max(y0 - 6, 14)), color)

        victim = 'not in view'
        for i, t in enumerate(truth):
            hit = i in owner
            if role_of(t[0]) == 'victim':
                self.seen += 1
                self.found += hit
                victim = 'DETECTED' if hit else 'MISSED'
            if not hit:
                rect(t[1], GRAY, 'missed', 1)
        for box, score, kpts, i in zip(boxes, scores, joints, owner):
            color = YELLOW if i < 0 else RED if role_of(truth[i][0]) == 'victim' else CYAN
            self.extra += i < 0
            rect(box, color, f'{score:.2f}')
            pts = [(int(x * SCALE), int(y * SCALE)) if v >= KEYPOINT_CONF else None for x, y, v in kpts]
            for a, b in LIMBS:
                if pts[a] and pts[b]:
                    cv2.line(out, pts[a], pts[b], color, 2, cv2.LINE_AA)
            for p in filter(None, pts):
                cv2.circle(out, p, 3, (255, 255, 255), -1, cv2.LINE_AA)
        self.frames += 1
        put(f'{self.name}  conf {CONF:g}   t {now:5.1f}s   victim: {victim}', (12, 26), (255, 255, 255), .65)
        for k, (text, color) in enumerate((('victim', RED), ('other person', CYAN), ('false alarm', YELLOW),
                                           ('missed', GRAY))):
            put(text, (12 + 150 * k, out.shape[0] - 14), color)
        return out

    def close(self):
        self.writer.close()
        self.collector.close()
        rate = f'{self.found}/{self.seen} ({self.found / self.seen:.0%})' if self.seen else '-'
        print(f'→ {self.path}  {self.frames}장, 익수자 검출 {rate}, 장당 오탐 {self.extra / max(self.frames, 1):.2f}')
