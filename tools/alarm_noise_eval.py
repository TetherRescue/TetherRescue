"""경보 필터·판정기가 관측 끊김과 관절 오차에 얼마나 버티는지 재는 도구 (담당: 가영).

하나개 물놀이 사람 전원(정답 NORMAL)과 허우적 익수자의 정답 관절점에 끊김과 오차를 넣고, 같은 흐름을
  판정기 단독(DistressJudge)  →  판정기 + 경보 필터(AlarmFilter)
순서로 흘려 정상인에게 나는 경보 수와 익수자 감지 지연을 비교한다.

2026-12-05 결과 (파도, 60초, 설정마다 5번): 정상인 70번 실행 중 판정기 DANGER 가 나면 필터를 거친 익수 경보도 그대로 나고
(막은 횟수 0), 주의 경보도 같다. 이유는 판정기가 DANGER 를 한 번 내면 유지하고 시간 확인도 판정기 안에서 끝나서, 필터가 걸러 낼
'잠깐 튄 판정'이 입력에 없기 때문이다. 관절 오차 3cm 부터 입영(tread)이 '허우적'으로 오판된다 (손 오차가 속도로 부풀려짐).
오차 모델은 관절마다 독립인 가우시안 가정이라 실제 포즈 추정기의 흔들림과 같다고 말할 수는 없다.

사용: python tools/alarm_noise_eval.py [--seconds 60] [--runs 5] [--seed 0]
첫 실행은 물리 계산 때문에 몇 분 걸리고, 흐름은 results/alarm_noise/tracks.pkl 에 저장해 다음부터 재사용한다 (--refresh 로 다시 계산).
"""
import argparse
import dataclasses
import pathlib
import pickle
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from sim import config  # noqa: E402
from sim.robot.distress import DANGER, NORMAL, WATCH, DistressJudge, bathers_track, struggle_track  # noqa: E402
from sim.world.alarm import ALARM, CAUTION, AlarmFilter  # noqa: E402
from sim.world.bathers import BEACH_KINDS, LAYOUT  # noqa: E402

CACHE = pathlib.Path('results/alarm_noise/tracks.pkl')
# (끊김 비율, 끊김 평균 길이 [샘플], 관절 오차 σ [m])
CONFIGS = [(0, 1, 0), (.2, 3, 0), (.4, 5, 0), (0, 1, .01), (0, 1, .02), (0, 1, .03), (.2, 3, .03), (.4, 5, .05)]
VICTIM = 'VICTIM'


def load_tracks(seconds, refresh=False):
    if CACHE.exists() and not refresh:
        tracks = pickle.loads(CACHE.read_bytes())
        if tracks.get('seconds') == seconds:
            return tracks['tracks']
    waves = config.WaterParams.WAVES_DEFAULT
    tracks = {f"{b['index']} {b['kind']}": bathers_track(b['index'], seconds, waves=waves)
              for b in LAYOUT if b['kind'] not in BEACH_KINDS}
    tracks[VICTIM] = struggle_track(seconds, waves=waves)
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    CACHE.write_bytes(pickle.dumps(dict(seconds=seconds, tracks=tracks)))
    return tracks


def corrupt(track, rng, drop, burst, sigma):
    """관측을 끊고(평균 burst 샘플씩, 전체의 drop 비율) 관절 위치에 σ 오차를 더한다."""
    out, i = [], 0
    while i < len(track):
        if rng.random() < drop / burst:
            i += max(1, int(rng.exponential(burst)))
            continue
        o = track[i]
        i += 1
        jitter = lambda a: a + rng.normal(0, sigma, np.shape(a))   # noqa: E731
        out.append(dataclasses.replace(o, head=jitter(o.head), pelvis=jitter(o.pelvis), hands=jitter(o.hands),
                                       feet=jitter(o.feet)))
    return out


def run(track):
    """한 흐름을 판정기→필터에 흘린다. 판정기가 단독으로 낸 경보 수와 필터를 거친 경보 수를 센다."""
    judge, alarm, previous = DistressJudge(), AlarmFilter(), NORMAL
    raw_watch = raw_danger = 0
    for o in track:
        level = judge.update(o)
        alarm.update(o.time, level)
        if level != previous:
            raw_watch += level == WATCH and previous == NORMAL
            raw_danger += level == DANGER
        previous = level
    raises = [e for e in alarm.events if e.kind == 'raise']
    return dict(raw_watch=raw_watch, raw_danger=raw_danger, caution=sum(e.after == CAUTION for e in raises),
                alarm=sum(e.after == ALARM for e in raises), suppressed=alarm.suppressed,
                delay=next((e.time for e in raises if e.after == ALARM), None),
                code=judge.code if judge.level == DANGER else '')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--seconds', type=float, default=60.)
    parser.add_argument('--runs', type=int, default=5, help='설정마다 사람 한 명당 반복 횟수')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--refresh', action='store_true', help='저장된 관절점 흐름을 버리고 다시 계산')
    args = parser.parse_args()
    tracks = load_tracks(args.seconds, args.refresh)
    print('끊김  길이  오차[cm] | 정상인 실행 | 판정기 WATCH → 주의경보 | 판정기 DANGER → 익수경보 | 막은 수 | 익수자 놓침/평균 지연')
    for drop, burst, sigma in CONFIGS:
        rng = np.random.default_rng(args.seed)
        results = {k: [run(corrupt(t, rng, drop, burst, sigma)) for _ in range(args.runs)] for k, t in tracks.items()}
        normal = [r for k, rs in results.items() if k != VICTIM for r in rs]
        delays = [r['delay'] for r in results[VICTIM] if r['delay'] is not None]
        wrong = sorted({f"{k.split()[1]}: {r['code']}" for k, rs in results.items() if k != VICTIM for r in rs if r['code']})
        print(f"{drop:4.0%} {burst:5d} {sigma * 100:7.0f}  | {len(normal):7d}    | {sum(r['raw_watch'] for r in normal):4d} → "
              f"{sum(r['caution'] for r in normal):4d}        | {sum(r['raw_danger'] for r in normal):4d} → "
              f"{sum(r['alarm'] for r in normal):4d}          | {sum(r['suppressed'] for r in normal):5d}  | "
              f"{args.runs - len(delays)}/{args.runs} {np.mean(delays) if delays else float('nan'):.1f}s"
              + (f"   오판: {wrong}" if wrong else ''))


if __name__ == '__main__':
    main()
