"""경보 로직 (sim/world/alarm.py): 판정이 일정 시간 이어질 때만 경보."""
from sim.robot.distress import DANGER, NORMAL, WATCH
from sim.world.alarm import ALARM, CAUTION, NONE, AlarmFilter


def run(sequence, **kw):
    """sequence: [(단계, 초)] 를 0.1초 간격으로 넣는다. → (필터, 시각별 경보)"""
    f, t, out = AlarmFilter(**kw), 0., []
    for level, seconds in sequence:
        for _ in range(round(seconds / .1)):
            out.append((round(t, 1), f.update(t, level)))
            t += .1
    return f, out


def first(out, level):
    return next((t for t, got in out if got == level), None)


def test_danger_alarm_only_after_hold():
    f, out = run([(NORMAL, 3), (DANGER, 5)])
    assert first(out, ALARM) == 3.0 + 2.0     # DANGER 시작 3.0 + ALARM_HOLD 2.0
    assert f.events[0].kind == 'raise' and abs(f.events[0].started - 3.0) < 1e-6


def test_short_blip_never_alarms_and_is_counted():
    f, out = run([(NORMAL, 2), (DANGER, 1.0), (NORMAL, 4), (WATCH, 2), (NORMAL, 4)])
    assert all(got == NONE for _t, got in out)
    assert f.suppressed == 2


def test_brief_dropout_inside_grace_keeps_the_run():
    f, out = run([(DANGER, 1.5), (NORMAL, .5), (DANGER, 1.5)])
    assert first(out, ALARM) is not None and f.suppressed == 0


def test_long_dropout_restarts_the_clock():
    f, out = run([(DANGER, 1.5), (NORMAL, 2.0), (DANGER, 1.5)])
    assert first(out, ALARM) is None and f.suppressed >= 1


def test_watch_gives_caution_then_danger_gives_alarm():
    f, out = run([(WATCH, 6), (DANGER, 3)])
    assert first(out, CAUTION) == 5.0
    assert first(out, ALARM) == 8.0
    assert [e.after for e in f.events if e.kind == 'raise'] == [CAUTION, ALARM]


def test_alarm_released_only_after_release_hold():
    f, out = run([(DANGER, 3), (NORMAL, 4)])
    assert out[-1][1] == ALARM                 # 4초 < RELEASE_HOLD 5초
    f, out = run([(DANGER, 3), (NORMAL, 8)])
    assert out[-1][1] == NONE and f.events[-1].kind == 'lower'
