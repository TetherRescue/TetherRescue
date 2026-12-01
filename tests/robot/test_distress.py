"""물에 빠진 사람 vs 수영하는 사람 판정 (distress.py, 1단계 = 정답 관절점 + 규칙)."""
import copy

import numpy as np
import pytest

from sim import config
from sim.robot import distress as D
from sim.world.bathers import BEACH_KINDS, LAYOUT

WATER_BATHERS = [b for b in LAYOUT if b['kind'] not in BEACH_KINDS]
WAVES = {'calm': None, 'waves': config.WaterParams.WAVES_DEFAULT}


@pytest.mark.parametrize('start', [0., 17., 53.])
@pytest.mark.parametrize('bather', WATER_BATHERS, ids=lambda b: f"{b['index']}_{b['kind']}")
def test_swimmers_are_never_danger(bather, start):
    levels, judge = D.judge_track(D.bathers_track(bather['index'], 60., start=start))
    assert D.DANGER not in levels, judge.reason
    if bather['kind'] != 'float':   # 편히 뜬 사람은 WATCH 가 맞다 (의식 잃고 뜬 사람과 가르지 않는다)
        assert set(levels) == {D.NORMAL}, judge.reason


def test_crawl_face_in_water_is_not_hidden():
    """자유형은 얼굴을 담가 머리 중심이 수면 아래지만 몸 전체가 물속은 아니다."""
    crawl = next(b for b in LAYOUT if b['kind'] == 'crawl')
    track = D.bathers_track(crawl['index'], 20.)
    c = D.cues(track)
    assert c.head_under > .9 and c.hidden_seconds == 0


@pytest.fixture(scope='module', params=list(WAVES))
def water(request):
    waves = WAVES[request.param]
    return dict(struggle=D.struggle_track(30., waves=waves), passive=D.passive_track(40., waves=waves))


def test_struggle_is_danger_within_ten_seconds(water):
    levels, judge = D.judge_track(water['struggle'])
    first = next(o.time for o, level in zip(water['struggle'], levels) if level == D.DANGER)
    assert first < 10., first
    assert levels[-1] == D.DANGER and '허우적' in judge.reason


def test_still_face_up_is_watch_not_danger(water):
    levels, judge = D.judge_track(water['passive'])
    assert D.DANGER not in levels
    assert levels[-1] == D.WATCH, judge.reason


def test_sinking_and_not_coming_up_is_danger(water):
    sunk = copy.deepcopy(water['passive'])
    for o in sunk:
        if o.time >= 10.:
            for name in ('head', 'pelvis', 'hands', 'feet'):
                setattr(o, name, getattr(o, name) - np.array([0., 0., 1.]))
    levels, judge = D.judge_track(sunk)
    first = next(o.time for o, level in zip(sunk, levels) if level == D.DANGER)
    assert 10. + D.SUBMERGED_ALARM - .5 <= first <= 10. + D.SUBMERGED_ALARM + .5
    assert '물속' in judge.reason


def test_face_down_still_is_danger(water):
    flipped = copy.deepcopy(water['passive'])
    for o in flipped:
        o.face_up = -o.face_up
    levels, judge = D.judge_track(flipped)
    assert levels[-1] == D.DANGER and '얼굴 묻고' in judge.reason


def test_danger_stays_after_struggle_stops(water):
    """허우적대다 조용해져도 DANGER 를 유지한다 (힘이 빠진 것일 수 있다)."""
    calm_after = water['struggle'] + [dataclass_copy(water['passive'][k], 30. + k * D.SAMPLE_DT)
                                       for k in range(len(water['passive']))]
    levels, _ = D.judge_track(calm_after)
    assert levels[-1] == D.DANGER


def dataclass_copy(observation, time):
    o = copy.deepcopy(observation)
    o.time = time
    return o


# ── 카메라에 보일 때만 관측이 들어올 때 (2026-12-01: 비전 카메라에 들어오는 사람만 판단) ──

def test_missing_while_looking_becomes_danger_after_submerged_alarm(water):
    judge = D.DistressJudge()
    for o in water['passive'][:50]:   # 5초 동안 보이다가
        judge.update(o)
    seen = water['passive'][49].time
    t = seen
    while judge.level != D.DANGER:
        t += D.SAMPLE_DT
        judge.missing(t)   # 그 자리를 보는데 안 보인다
        assert t < seen + D.SUBMERGED_ALARM + 1.
    assert t >= seen + D.SUBMERGED_ALARM - 1e-6 and '안 보임' in judge.reason


def test_never_seen_person_is_not_judged():
    judge = D.DistressJudge()
    for k in range(400):
        judge.missing(k * D.SAMPLE_DT)
    assert judge.level == D.NORMAL and judge.cues is None


def test_struggle_seen_in_pieces_is_still_danger(water):
    """카메라가 1초 보고 1초 못 보는 식으로 띄엄띄엄 봐도 허우적은 결국 DANGER (덜 보면 늦을 뿐)."""
    judge = D.DistressJudge()
    for o in water['struggle']:
        if int(o.time) % 2 == 0:
            judge.update(o)
    assert judge.level == D.DANGER


def test_swimmers_seen_in_pieces_are_never_danger():
    for b in WATER_BATHERS:
        judge = D.DistressJudge()
        for o in D.bathers_track(b['index'], 60.):
            if int(o.time) % 3 != 2:
                judge.update(o)
        assert judge.level != D.DANGER, (b['kind'], judge.reason)
