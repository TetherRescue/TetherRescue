"""감지 기록 (sim/world/detection_log.py)."""
import json

from sim.robot.distress import bathers_track
from sim.world.alarm import ALARM, CAUTION
from sim.world.detection_log import DetectionLog, combine
from sim.world.monitor import PeopleWatch


def test_summary_delay_false_alarms_and_save(tmp_path):
    log = DetectionLog()
    log.reset(10.0)                                   # 시작 버튼 = 시뮬 10초
    log.alarm('victim', '익수자', CAUTION, 17.0, (-38., 4.), True, 12.0)
    log.alarm('victim', '익수자', ALARM, 19.5, (-37.5, 4.2), True, 17.5)
    log.alarm('b3', '물놀이 3', ALARM, 25.0, (-120., 60.), False, 23.0)
    log.alarm('b4', '물놀이 4', CAUTION, 26.0, (-90., 40.), False, 21.0)
    log.suppressed = {'b1': 2, 'b2': 1}
    s = log.summary()
    assert s == dict(detection_delay=9.5, detected=True, false_alarms=1, false_cautions=1, suppressed=3)
    path = log.save(dict(map='wolmido', env='calm'), directory=tmp_path)
    data = json.loads(path.read_text(encoding='utf-8'))
    assert data['alarms'][1] == dict(person='victim', label='익수자', level=ALARM, time=9.5, x=-37.5, y=4.2,
                                     correct=True, delay=2.0)
    assert path.name.endswith('_wolmido_calm.json')


def test_missed_victim_and_combine(tmp_path):
    hit, miss = DetectionLog(), DetectionLog()
    hit.alarm('victim', '익수자', ALARM, 9., (0., 0.), True, 7.)
    miss.alarm('b1', '물놀이 1', ALARM, 30., (0., 0.), False, 28.)
    assert miss.summary()['detected'] is False and miss.summary()['detection_delay'] is None
    paths = [hit.save(dict(map='a'), directory=tmp_path), miss.save(dict(map='b'), directory=tmp_path)]
    total = combine(paths)
    assert (total['runs'], total['detected'], total['missed'], total['mean_delay'], total['false_alarms']) == (2, 1, 1, 9.0, 1)


def test_people_watch_records_alarm_with_position():
    floater = next(b['index'] for b in __import__('sim.world.bathers', fromlist=['LAYOUT']).LAYOUT if b['kind'] == 'float')
    track = {round(o.time, 3): o for o in bathers_track(floater, 30.)}
    watch = PeopleWatch({'f': ('float', lambda t: track[round(t, 3)], False)})
    for t in sorted(track):
        watch.update(t)
    cautions = [r for r in watch.log.records if r.level == CAUTION]
    assert len(cautions) == 1 and cautions[0].false and cautions[0].time > 10
    assert watch.log.summary()['false_cautions'] == 1 and watch.log.summary()['false_alarms'] == 0
