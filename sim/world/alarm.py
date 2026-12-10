"""경보 로직 (담당: 가영). 판정 결과가 일정 시간 이어질 때만 경보를 울려 오탐을 줄인다.

DistressJudge(동경 distress.py)의 NORMAL/WATCH/DANGER 는 한 시각의 판정이다. 판정이 잠깐 튀었다 돌아오는 것까지
경보로 울리면 오탐이 늘어서, 그 위에 시간 조건을 한 겹 더 둔다. 판정기 안의 시간 규칙(허우적 3초 확인, 얼굴 묻고 10초 등)은
그대로 두고, 여기서는 '판정 단계가 얼마나 이어졌는가'만 본다.

  경보 단계   NONE     경보 없음
              CAUTION  주의 경보: WATCH 이상이 CAUTION_HOLD 초 이어짐
              ALARM    익수 경보: DANGER 가 ALARM_HOLD 초 이어짐
  끊김 허용   기준 아래로 떨어져도 DROP_GRACE 초 안에 돌아오면 이어진 것으로 본다 (관측 공백·파도에 의한 깜빡임)
  해제        기준 아래가 RELEASE_HOLD 초 이어지면 한 단계 내려간다
  오탐 후보   기준에 닿았다가 경보가 되기 전에 사라진 횟수 = suppressed (경보를 막아 낸 횟수, 감지 기록용)

한계 (2026-12-05 tools/alarm_noise_eval.py 로 잼): 이 필터는 판정기의 오판을 걸러 내지 못한다.
DistressJudge 는 시간 확인을 안에서 끝내고 DANGER 를 한 번 내면 유지하므로, 필터 입력에 '잠깐 튄 판정'이 없다.
관측 끊김 40%·관절 오차 5cm 에서도 판정기 DANGER 는 필터를 모두 통과했고 막은 횟수는 0 이었다.
이 필터가 하는 일은 경보를 ALARM_HOLD·CAUTION_HOLD 만큼 늦추고 경보 올림·해제를 기록하는 것까지다.
오탐을 줄이려면 판정기 쪽 (손 속도가 관절 오차로 부풀려지는 문제, DANGER 유지) 을 고쳐야 한다.
"""
import dataclasses

from sim.robot.distress import DANGER, NORMAL, WATCH

NONE, CAUTION, ALARM = 'NONE', 'CAUTION', 'ALARM'
ALARM_ORDER = {NONE: 0, CAUTION: 1, ALARM: 2}
ALARM_TEXT = {NONE: '경보 없음', CAUTION: '주의 경보', ALARM: '익수 경보'}

CAUTION_HOLD = 5.0    # WATCH 이상이 이만큼 [s] 이어지면 주의 경보
ALARM_HOLD = 2.0      # DANGER 가 이만큼 [s] 이어지면 익수 경보 (판정기가 이미 3~15초 확인한 뒤라 짧게)
DROP_GRACE = 1.0      # 기준 아래로 이만큼 [s] 까지 떨어져도 이어진 것으로 본다
RELEASE_HOLD = 5.0    # 기준 아래가 이만큼 [s] 이어지면 경보를 한 단계 내린다

_RANK = {NORMAL: 0, WATCH: 1, DANGER: 2}


@dataclasses.dataclass
class AlarmEvent:
    time: float
    kind: str          # 'raise' 경보 올림 / 'lower' 경보 내림 / 'suppress' 경보 전에 사라짐
    before: str
    after: str
    started: float     # 이 경보 조건이 처음 닿은 시각 (감지까지 걸린 시간 계산용)


class AlarmFilter:
    """한 사람의 판정 단계를 시간 순서로 받아 경보 단계를 낸다."""

    def __init__(self, *, caution_hold=CAUTION_HOLD, alarm_hold=ALARM_HOLD, drop_grace=DROP_GRACE,
                 release_hold=RELEASE_HOLD):
        self.hold = {CAUTION: caution_hold, ALARM: alarm_hold}
        self.drop_grace, self.release_hold = drop_grace, release_hold
        self.level = NONE
        self.suppressed = 0
        self.events = []
        self._reach = {CAUTION: None, ALARM: None}     # 조건에 처음 닿은 시각 (이어지는 동안)
        self._below = {CAUTION: None, ALARM: None}     # 조건 아래로 떨어지기 시작한 시각
        self._release_since = None
        self._counted = False

    def update(self, time, judged):
        """judged 는 NORMAL/WATCH/DANGER. 반환은 경보 단계."""
        rank = _RANK[judged]
        self._counted = False
        met = {CAUTION: rank >= 1, ALARM: rank >= 2}
        for stage in (CAUTION, ALARM):
            self._track(stage, time, met[stage])
        target = NONE
        for stage in (CAUTION, ALARM):
            start = self._reach[stage]
            # 끊김 허용 구간(지금은 기준 아래)에서는 올리지 않는다: 이어서 기준을 채워야 한다
            if start is not None and met[stage] and time - start >= self.hold[stage] - 1e-9:
                target = stage
        if ALARM_ORDER[target] > ALARM_ORDER[self.level]:
            self._set(time, 'raise', target)
            self._release_since = None
        elif ALARM_ORDER[target] < ALARM_ORDER[self.level]:
            self._release_since = time if self._release_since is None else self._release_since
            if time - self._release_since >= self.release_hold - 1e-9:
                self._set(time, 'lower', target)
                self._release_since = None
        else:
            self._release_since = None
        return self.level

    def _track(self, stage, time, met):
        if met:
            self._below[stage] = None
            if self._reach[stage] is None:
                self._reach[stage] = time
            return
        if self._reach[stage] is None:
            return
        if self._below[stage] is None:
            self._below[stage] = time
        if time - self._below[stage] > self.drop_grace + 1e-9:
            if ALARM_ORDER[self.level] < ALARM_ORDER[stage] and not self._counted:
                # 올라가기 전에 사라진 조건 = 막아 낸 오탐 후보 (한 번의 update 에서 한 번만 센다)
                self._counted = True
                self.suppressed += 1
                self.events.append(AlarmEvent(time, 'suppress', self.level, self.level, self._reach[stage]))
            self._reach[stage] = self._below[stage] = None

    def _set(self, time, kind, after):
        started = self._reach[after] if after in self._reach and self._reach[after] is not None else time
        self.events.append(AlarmEvent(time, kind, self.level, after, started))
        self.level = after
