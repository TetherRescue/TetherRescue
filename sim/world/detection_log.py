"""감지 기록 (담당: 가영). 경보가 언제·어디서·얼마 만에 울렸는지와 오탐 횟수를 모아 시스템이 잘 작동하는지 본다.

한 번의 실행(Session) = 한 파일. results/detections/*.json (results/ 는 git 에 올리지 않는다).
기록하는 것
  alarms           경보마다: 사람, 단계(CAUTION/ALARM), 시각 [s], 위치 (x, y) [m], 맞음/오탐
  detection_delay  익수 시작 → 익수 경보(ALARM)까지 걸린 시간 [s]. 못 잡았으면 null
  false_alarms     익수자가 아닌 사람에게 울린 익수 경보(ALARM) 횟수
  false_cautions   익수자가 아닌 사람에게 울린 주의 경보(CAUTION) 횟수 (편히 뜬 사람은 설계상 주의가 나므로 따로 센다)
  suppressed       경보가 되기 전에 사라져 막아 낸 판정 횟수 (AlarmFilter.suppressed 합)
시각은 익수 시작(onset)을 0 으로 센다. 시작 버튼이 없으면 시뮬 시작이 0 이다.

여러 실행을 합쳐 보기: python -m sim.world.detection_log results/detections/*.json
"""
import dataclasses
import json
import pathlib
import time as wallclock

from sim.world.alarm import ALARM, CAUTION

DEFAULT_DIR = pathlib.Path('results/detections')


@dataclasses.dataclass
class AlarmRecord:
    person: str
    label: str
    level: str          # CAUTION / ALARM
    time: float         # 시뮬 시각 [s] (저장할 때 onset 을 뺀다)
    x: float
    y: float
    victim: bool        # 그 사람이 정말 익수자인가 (시뮬 정답)
    condition_since: float   # 경보 조건이 처음 닿은 시각

    @property
    def false(self):
        return not self.victim


class DetectionLog:
    def __init__(self):
        self.onset = 0.0
        self.records = []
        self.suppressed = {}     # 사람 id → 막아 낸 횟수 (AlarmFilter 가 센 값의 최신)

    def reset(self, onset):
        """시작 버튼을 눌렀다: 그 전 기록은 지우고 이 시각을 익수 시작으로 삼는다."""
        self.onset, self.records, self.suppressed = float(onset), [], {}

    def alarm(self, person, label, level, time, pos, victim, condition_since):
        self.records.append(AlarmRecord(person, label, level, float(time), float(pos[0]), float(pos[1]), bool(victim),
                                        float(condition_since)))

    def summary(self):
        victim_alarm = next((r for r in self.records if r.victim and r.level == ALARM), None)
        return dict(
            detection_delay=None if victim_alarm is None else round(victim_alarm.time - self.onset, 2),
            detected=victim_alarm is not None,
            false_alarms=sum(r.false and r.level == ALARM for r in self.records),
            false_cautions=sum(r.false and r.level == CAUTION for r in self.records),
            suppressed=sum(self.suppressed.values()),
        )

    def to_dict(self, meta=None):
        return dict(meta=dict(meta or {}), onset=self.onset, summary=self.summary(),
                    alarms=[dict(person=r.person, label=r.label, level=r.level, time=round(r.time - self.onset, 2),
                                 x=round(r.x, 2), y=round(r.y, 2), correct=r.victim,
                                 delay=round(r.time - r.condition_since, 2)) for r in self.records])

    def save(self, meta=None, directory=DEFAULT_DIR):
        meta = dict(meta or {})
        directory = pathlib.Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        name = '_'.join(str(meta[k]) for k in ('map', 'env', 'weather') if meta.get(k)) or 'run'
        path = directory / f"{wallclock.strftime('%Y%m%d_%H%M%S')}_{name}.json"
        meta.setdefault('saved', wallclock.strftime('%Y-%m-%d %H:%M:%S'))
        path.write_text(json.dumps(self.to_dict(meta), ensure_ascii=False, indent=2), encoding='utf-8')
        return path


def combine(paths):
    """저장된 실행들을 합친 통계."""
    runs = [json.loads(pathlib.Path(p).read_text(encoding='utf-8')) for p in paths]
    delays = [r['summary']['detection_delay'] for r in runs if r['summary']['detection_delay'] is not None]
    return dict(runs=len(runs), detected=len(delays), missed=len(runs) - len(delays),
                mean_delay=round(sum(delays) / len(delays), 2) if delays else None,
                max_delay=max(delays) if delays else None,
                false_alarms=sum(r['summary']['false_alarms'] for r in runs),
                false_cautions=sum(r['summary']['false_cautions'] for r in runs),
                suppressed=sum(r['summary']['suppressed'] for r in runs))


def main():
    import sys

    paths = sys.argv[1:]
    if not paths:
        raise SystemExit('사용법: python -m sim.world.detection_log results/detections/*.json')
    total = combine(paths)
    print(f"실행 {total['runs']}번: 잡음 {total['detected']} · 놓침 {total['missed']}")
    print(f"감지까지 평균 {total['mean_delay']} s · 최대 {total['max_delay']} s")
    print(f"오탐 익수 경보 {total['false_alarms']} · 오탐 주의 경보 {total['false_cautions']} · 막아 낸 판정 {total['suppressed']}")


if __name__ == '__main__':
    main()
