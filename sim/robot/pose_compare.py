"""자세추정 모델 미세조정·비교 (담당: 동경, 2026-12-22). 데이터는 sim/robot/vision_data.py 로 만든다.

    # 1) 미세조정 (CPU). 모델마다 results/vision_models/<이름>/weights/best.pt 가 생긴다
    python -m sim.robot.pose_compare train --data results/vision_data/v1 --model yolo11n-pose --epochs 10
    # 2) 비교 표 (같은 val 영상으로)
    python -m sim.robot.pose_compare eval --data results/vision_data/v1 \\
        results/vision_models/yolo11n-pose/weights/best.pt results/vision_models/yolo26n-pose/weights/best.pt ...

비교 후보 (2026-12-22 동경: 최소 3개 비교): YOLO11n-pose (12/07 선정), YOLO26n-pose, YOLO11s-pose.
  같은 Ultralytics 계열이라 같은 데이터·같은 설정으로 학습·평가한다.

평가 지표 (12/07 회의: 최종 지표는 관절점 정확도가 아니라 익수자 검출률·오경보)
  victim_recall  익수자 상자를 IoU ≥ MATCH_IOU 로 찾은 비율. 거리 구간별 (meta.jsonl 의 카메라–사람 거리)
  bather_recall  물놀이 사람(수영객) 검출률. 거리 구간별
  fp_per_image   어느 사람과도 안 맞는 검출 수 / 장 (오탐. 사람 없는 장면 포함)
  empty_fp_rate  사람이 하나도 없는 장면에서 하나라도 잡은 비율
  pose_map50     Ultralytics val 의 관절점 mAP50 (OKS)
  ms_per_image   CPU 1장 추론 시간 (배치 1, 640)
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

MATCH_IOU = .5
CONF = .25
DISTANCE_BINS = ((0, 10), (10, 25), (25, 50), (50, 1e9))


def bin_name(lo, hi):
    return f'{lo:g}m+' if hi >= 1e9 else f'{lo:g}-{hi:g}m'


def iou(a, b):
    """상자 (N, 4)·(M, 4) xyxy → (N, M) IoU."""
    a, b = np.asarray(a, float).reshape(-1, 4), np.asarray(b, float).reshape(-1, 4)
    x0 = np.maximum(a[:, None, 0], b[None, :, 0])
    y0 = np.maximum(a[:, None, 1], b[None, :, 1])
    x1 = np.minimum(a[:, None, 2], b[None, :, 2])
    y1 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x1 - x0, 0, None) * np.clip(y1 - y0, 0, None)
    area = lambda r: (r[:, 2] - r[:, 0]) * (r[:, 3] - r[:, 1])
    union = area(a)[:, None] + area(b)[None, :] - inter
    return np.where(union > 0, inter / np.where(union > 0, union, 1), 0.)


def match(truth, pred, threshold=MATCH_IOU):
    """욕심쟁이 짝짓기 (IoU 큰 것부터). (찾은 정답 표시 (N,), 짝 없는 검출 수)."""
    found = np.zeros(len(truth), bool)
    if not len(truth) or not len(pred):
        return found, len(pred)
    m = iou(truth, pred)
    used = np.zeros(len(pred), bool)
    for flat in np.argsort(m, axis=None)[::-1]:
        i, j = np.unravel_index(flat, m.shape)
        if m[i, j] < threshold:
            break
        if not found[i] and not used[j]:
            found[i] = used[j] = True
    return found, int((~used).sum())


def load_meta(root, split='val'):
    rows = []
    for f in sorted(Path(root).glob('meta_*.jsonl')):   # 다 찍은 장면만 (.part 는 뺀다)
        rows += [r for r in map(json.loads, f.read_text().splitlines()) if r['split'] == split]
    return rows


def summarize(rows, predictions):
    """rows: meta, predictions: {영상 경로: (K, 4) 상자}. 지표 dict."""
    hits = {}   # (역할, 구간) → [찾음, 전체]
    fp = empty = empty_hit = 0
    for r in rows:
        people = r['people']
        truth = np.array([p['box'] for p in people], float).reshape(-1, 4)
        found, extra = match(truth, predictions.get(r['image'], np.zeros((0, 4))))
        fp += extra
        if not people:
            empty += 1
            empty_hit += extra > 0
        for p, ok in zip(people, found):
            role = 'victim' if p['role'] == 'victim' else 'bather' if p['role'] in ('bather', 'swimmer') else None
            if role is None:
                continue
            for lo, hi in DISTANCE_BINS:
                if lo <= p['distance'] < hi:
                    for key in ((role, bin_name(lo, hi)), (role, 'all')):
                        h = hits.setdefault(key, [0, 0])
                        h[0] += int(ok)
                        h[1] += 1
    out = dict(images=len(rows), fp_per_image=fp / max(len(rows), 1),
               empty_fp_rate=empty_hit / empty if empty else None)
    for (role, name), (k, n) in sorted(hits.items()):
        out[f'{role}_recall_{name}'] = k / n
        out[f'{role}_count_{name}'] = n
    return out


def train(a):
    from ultralytics import YOLO

    # 이름이면 COCO 사전학습 가중치 (처음 한 번 내려받음), .pt 경로면 그 가중치에서 이어 학습 (예: CPU 에서 만든 best.pt)
    model = YOLO(a.model if a.model.endswith('.pt') else f'{a.model}.pt')
    model.train(data=str(Path(a.data) / 'data.yaml'), epochs=a.epochs, imgsz=a.imgsz, batch=a.batch, device=a.device,
                workers=a.workers, project=str(Path(a.project).resolve()), name=a.name or Path(a.model).stem, exist_ok=True,
                fliplr=.5, mosaic=1.0, seed=0, deterministic=True, plots=True, patience=max(a.epochs // 2, 3),
                fraction=a.fraction)


def evaluate(a):
    from ultralytics import YOLO

    rows = load_meta(a.data, 'val')
    root = Path(a.data)
    table = []
    for weights in a.weights:
        model = YOLO(weights)
        name = Path(weights).parent.parent.name if Path(weights).parent.name == 'weights' else Path(weights).stem
        val = model.val(data=str(root / 'data.yaml'), split='val', imgsz=a.imgsz, batch=8, device='cpu',
                        plots=False, verbose=False)
        confs = sorted(a.conf)
        boxes, scores, seconds = {}, {}, []
        for r in rows:   # 가장 낮은 기준으로 한 번만 추론하고, 높은 기준은 점수로 걸러 낸다
            start = time.perf_counter()
            result = model.predict(str(root / r['image']), imgsz=a.imgsz, conf=confs[0], device='cpu', verbose=False)[0]
            seconds.append(time.perf_counter() - start)
            boxes[r['image']] = result.boxes.xyxy.cpu().numpy()
            scores[r['image']] = result.boxes.conf.cpu().numpy()
        for conf in confs:
            predictions = {k: v[scores[k] >= conf] for k, v in boxes.items()}
            row = dict(model=name if len(confs) == 1 and conf == CONF else f'{name}@{conf:g}', conf=conf,
                       pose_map50=float(val.pose.map50), pose_map=float(val.pose.map), box_map50=float(val.box.map50),
                       ms_per_image=1000 * float(np.median(seconds[5:] or seconds)), **summarize(rows, predictions))
            table.append(row)
            print(json.dumps(row, ensure_ascii=False), flush=True)
    out = Path(a.out) if a.out else root / 'compare.json'
    out.write_text(json.dumps(table, ensure_ascii=False, indent=1))
    print(markdown(table))
    print(f'→ {out}')


def markdown(table):
    keys = ['victim_recall_all'] + [f'victim_recall_{bin_name(*b)}' for b in DISTANCE_BINS] + [
        'bather_recall_all', 'fp_per_image', 'empty_fp_rate', 'pose_map50', 'ms_per_image']
    lines = ['| 모델 | ' + ' | '.join(keys) + ' |', '|' + ' --- |' * (len(keys) + 1)]
    for row in table:
        cells = []
        for k in keys:
            v = row.get(k)
            cells.append('-' if v is None else f'{v:.0f}' if k == 'ms_per_image' else f'{v:.2f}')
        lines.append(f"| {row['model']} | " + ' | '.join(cells) + ' |')
    return '\n'.join(lines)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='command', required=True)
    t = sub.add_parser('train')
    t.add_argument('--data', required=True)
    t.add_argument('--model', default='yolo11n-pose')
    t.add_argument('--name')
    t.add_argument('--epochs', type=int, default=10)
    t.add_argument('--imgsz', type=int, default=640)
    t.add_argument('--batch', type=int, default=16)
    t.add_argument('--workers', type=int, default=4)
    t.add_argument('--fraction', type=float, default=1.0, help='train 영상 중 쓸 비율 (빠른 시험용)')
    t.add_argument('--project', default='results/vision_models')
    t.add_argument('--device', default='cpu', help="'cpu' 또는 GPU 번호 ('0', '0,1')")
    e = sub.add_parser('eval')
    e.add_argument('--data', required=True)
    e.add_argument('--imgsz', type=int, default=640)
    e.add_argument('--out')
    e.add_argument('--conf', type=float, nargs='+', default=[CONF], help='검출 확신도 기준 (여러 개면 각각 표 한 줄)')
    e.add_argument('weights', nargs='+')
    a = p.parse_args(argv)
    train(a) if a.command == 'train' else evaluate(a)


if __name__ == '__main__':
    main()
