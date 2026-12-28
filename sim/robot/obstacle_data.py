"""장애물(바위·물 위 사람) 분할 학습 데이터 만들기 (담당: 동경, 2026-12-28).

    python -m sim.robot.obstacle_data --episodes 60 --workers 6 --out results/vision_data/obstacle1

뱃머리 카메라 높이·기울기에서 하나개 장면을 찍고, 구분 영상으로 라벨을 자동으로 만든다 (Ultralytics YOLO-seg 형식).
  클래스  0 rock 바위, 1 person 사람 (익수자 포함: 익수자를 빼는 것은 obstacle_detector 가 위치로 한다)
  train  작은 바위의 자리·크기·모양·기울기·색을 장마다 바꿔 하나개 바위만 외우지 않게 한다. 돌섬은 색만 바꾼다
         (자리를 옮기면 얕은 물 계산이 남긴 바위 모양 물 언덕이 드러난다)
  val    하나개 바위 그대로, 배 뱃머리 카메라 또는 항로 위 무작위 자리
바위는 찍는 순간에만 바꾸고 되돌린다 (물리·구조 진행은 원래 바위로 계산한다).
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np

from sim.robot.obstacle_detector import HEIGHT, MIN_PIXELS, PERSON, ROCK, WIDTH, rock_geoms

FOVY = 45.              # 뱃머리 카메라 시야각 (config.Sensors.CAMERA_FOVY 합의 전 기본값)
EMPTY = .15             # 작은 바위를 모두 치우는 비율 (오탐 줄이기)
BOAT_SHARE = .35        # 배의 실제 뱃머리 카메라 자리에서 찍는 비율


def polygons(mask, minimum=MIN_PIXELS):
    """화소 영역 → 외곽선들 [(N, 2) px]. 가까운 조각(물결에 끊긴 몸)은 하나로 잇는다."""
    import cv2
    joined = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    contours, _ = cv2.findContours(joined, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return [c[:, 0, :].astype(float) for c in contours if len(c) >= 3 and cv2.contourArea(c) >= minimum]


def seg_line(kind, polygon, width=WIDTH, height=HEIGHT):
    return f'{kind} ' + ' '.join(f'{x / width:.5f} {y / height:.5f}' for x, y in polygon)


def tilted_frame(forward, roll):
    """보는 방향 + 화면 기울기 [rad] → 회전 행렬 (열 = 오른쪽·위·뒤)."""
    right = np.cross(forward, [0., 0., 1.])
    right /= np.linalg.norm(right)
    up = np.cross(right, forward)
    c, s = math.cos(roll), math.sin(roll)
    return np.column_stack([c * right + s * up, c * up - s * right, -forward])


class Rocks:
    """모델 안 바위 geom 들을 잠깐 다른 모양으로 바꾼다."""

    FIELDS = ('geom_pos', 'geom_quat', 'geom_size', 'geom_rgba', 'geom_rbound')

    def __init__(self, model):
        self.model, self.ids = model, np.flatnonzero(rock_geoms(model))
        reef = [model.geom(int(i)).name.startswith('hanagae_reef_') for i in self.ids]
        self.reef, self.loose = self.ids[np.array(reef)], self.ids[~np.array(reef)]
        self.saved = {f: getattr(model, f)[self.ids].copy() for f in self.FIELDS}

    def restore(self):
        for field, value in self.saved.items():
            getattr(self.model, field)[self.ids] = value

    def scatter(self, rng, eye, heading, surface):
        """카메라 앞 부채꼴에 바위 무리 1~4 개. 남는 geom 은 물 밑으로 치운다."""
        m, ids = self.model, list(rng.permutation(self.loose))
        m.geom_pos[self.loose] = eye[0], eye[1], -60.
        tint = rng.uniform(.18, .7) * (1 + rng.uniform(-.18, .18, 3))
        for g in self.reef:
            m.geom_rgba[g] = (*np.clip(tint * rng.uniform(.8, 1.2), .05, .95), 1.)
        if rng.random() < EMPTY:
            return
        for _ in range(rng.integers(1, 5)):
            away, angle = math.exp(rng.uniform(math.log(3.), math.log(45.))), heading + rng.uniform(-.7, .7)
            center = np.array([eye[0] + away * math.cos(angle), eye[1] + away * math.sin(angle)])
            scale = rng.uniform(.4, 2.2)
            if away < 2.2 * scale + 1.:
                continue
            base = rng.uniform(.18, .7) * (1 + rng.uniform(-.18, .18, 3))   # 검은 갯바위 ~ 밝은 화강암
            for _ in range(rng.integers(1, 6)):
                if not ids:
                    return
                g = ids.pop()
                size = scale * rng.uniform(.4, 1.) * rng.uniform(.6, 1.2, 3)
                offset = rng.normal(0., .5 * scale, 2)
                m.geom_pos[g] = (*(center + offset), surface + rng.uniform(-.6, .35) * size[2])
                axis = rng.normal(size=4)
                m.geom_quat[g] = axis / np.linalg.norm(axis)
                m.geom_size[g], m.geom_rbound[g] = size, size.max()
                m.geom_rgba[g] = (*np.clip(base * rng.uniform(.8, 1.2), .05, .95), 1.)


def view(c, rng, points):
    """(눈, 회전, 보는 방향 yaw) 하나. 못 고르면 None."""
    from sim import config
    boat = c.session.sortie.robot
    if rng.random() < BOAT_SHARE:
        cam = boat.camera_id
        rotation = c.data.cam_xmat[cam].reshape(3, 3).copy()
        return c.data.cam_xpos[cam].copy(), rotation, math.atan2(-rotation[1, 2], -rotation[0, 2])
    wet = [p for p in c.people if p.startswith(('human', 'hanagae_bather', 'hanagae_route'))]
    for _ in range(30):
        if rng.random() < .5:                  # 사람 쪽을 보는 자리
            target = points[wet[rng.integers(len(wet))]].mean(axis=0)
            away, az = math.exp(rng.uniform(math.log(2.), math.log(35.))), rng.uniform(0, 2 * math.pi)
            eye = target[:2] + away * np.array([math.cos(az), math.sin(az)])
            yaw = az + math.pi + rng.uniform(-.5, .5)
        else:                                  # 항로 위 아무 데서나
            eye, yaw = np.array([rng.uniform(-190, -8), rng.uniform(-12, 12)]), rng.uniform(0, 2 * math.pi)
        eye = np.array([*eye, c.surface(*eye) + rng.uniform(.15, .8)])
        if c._eye_ok(eye) and eye[0] < -4.:
            pitch, roll = np.clip(rng.normal(0., .09, 2), -.3, .3)
            forward = np.array([math.cos(pitch) * math.cos(yaw), math.cos(pitch) * math.sin(yaw), math.sin(pitch)])
            return eye, tilted_frame(forward, roll), yaw
    return None


def run_episode(index, out, seed, split, seconds, views):
    import mujoco
    from PIL import Image

    from sim import config
    from sim.robot.vision_data import Collector, DataSettings

    rng = np.random.default_rng([seed, index])
    victim, wave = float(rng.uniform(40, 200)), float(rng.uniform(0, 1.5))
    c = Collector(DataSettings(width=WIDTH, height=HEIGHT), rng, victim, wave)
    rocks, is_rock = Rocks(c.model), rock_geoms(c.model)
    for kind in ('images', 'labels'):
        (out / kind / split).mkdir(parents=True, exist_ok=True)
    saved, t, part = 0, 2., out / f'meta_{index:04d}.jsonl.part'
    try:
        with open(part, 'w') as meta:
            while t <= seconds:
                c.step_to(t)
                if c.data.time < t - 1e-6:
                    break
                points = c.keypoints.all_world_points(c.world)
                for v in range(views):
                    chosen = view(c, rng, points)
                    if chosen is None:
                        continue
                    eye, rotation, yaw = chosen
                    try:
                        if split == 'train':
                            rocks.scatter(rng, eye, yaw, config.WaterParams.SURFACE_Z)
                        image, who, _, _, _ = c.shoot(eye, eye - rotation[:, 2], FOVY, rotation)
                    finally:
                        rocks.restore()
                    ids, kinds = c.segment[..., 0], c.segment[..., 1]
                    rock = (kinds == int(mujoco.mjtObj.mjOBJ_GEOM)) & (ids >= 0)
                    rock[rock] = is_rock[ids[rock]]
                    lines = [seg_line(ROCK, p) for p in polygons(rock)]
                    lines += [seg_line(PERSON, p) for k in np.unique(who[who > 0]) for p in polygons(who == k)]
                    name = f'e{index:04d}_t{int(round(t * 10)):04d}_v{v}'
                    if split == 'train':       # 밝기·색온도: 날씨와 카메라 차이
                        gain = rng.uniform(.6, 1.3) * rng.uniform(.92, 1.08, 3)
                        image = np.clip(image * gain + rng.normal(0, rng.uniform(0, 5), image.shape), 0, 255).astype(np.uint8)
                    Image.fromarray(image).save(out / 'images' / split / f'{name}.jpg', quality=92)
                    (out / 'labels' / split / f'{name}.txt').write_text('\n'.join(lines) + ('\n' if lines else ''))
                    meta.write(json.dumps(dict(image=f'images/{split}/{name}.jpg', wave=round(wave, 2), time=round(t, 1),
                                               rock_pixels=int(rock.sum()), people=int(len(np.unique(who[who > 0]))))) + '\n')
                    saved += 1
                mujoco.mj_forward(c.model, c.data)
                t += float(rng.uniform(1., 2.5))
        part.rename(out / f'meta_{index:04d}.jsonl')
    finally:
        c.close()
    return saved


def _worker(job):
    import traceback
    try:
        return job[0], run_episode(job[0], Path(job[1]), *job[2:]), None
    except Exception:
        return job[0], 0, traceback.format_exc()


def main(argv=None):
    import multiprocessing as mp

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--out', required=True)
    p.add_argument('--episodes', type=int, default=60)
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--seconds', type=float, default=30.)
    p.add_argument('--views', type=int, default=6)
    p.add_argument('--val-every', type=int, default=6)
    a = p.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / 'data.yaml').write_text(f'path: {out.resolve()}\ntrain: images/train\nval: images/val\nnames:\n  0: rock\n  1: person\n')
    jobs = [(i, str(out), a.seed, 'val' if i % a.val_every == 0 else 'train', a.seconds, a.views)
            for i in range(a.episodes) if not (out / f'meta_{i:04d}.jsonl').exists()]
    total, failed = 0, []
    with mp.get_context('spawn').Pool(a.workers, maxtasksperchild=4) as pool:
        for index, n, error in pool.imap_unordered(_worker, jobs):
            total += n
            print(f'장면 {index}: ' + (f'실패\n{error}' if error else f'{n}장'), flush=True)
            failed += [index] if error else []
    print(f'모두 {total}장 → {out}' + (f' (실패한 장면 {sorted(failed)})' if failed else ''))


if __name__ == '__main__':
    main()
