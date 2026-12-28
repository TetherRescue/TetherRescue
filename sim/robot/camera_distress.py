"""카메라 관절점(YOLO 17점)만으로 익수자 / 물놀이하는 사람 가르기 (담당: 동경).

distress.py 는 시뮬레이터 정답 관절점(물속 몸까지)을 쓴다. 카메라에는 물 위만 보이므로 단서를 다시 만들었다.
최근 WINDOW 초의 중앙값으로 본다. 모두 한 장 안의 상대 크기라 파도 높이·스테레오 거리 오차를 거의 타지 않는다.
  머리 높이  얼굴 ~ 상자 아래 끝(물에 잠기는 선) [m]
  기울기     어깨 → 얼굴 방향이 세로에서 기운 각 [도]. 0 = 서 있음, 90 넘음 = 엎드려 헤엄
  손 속도    얼굴 기준 손목 속력 [m/s]
  이동       시선에 수직인 속력 [m/s]
판정
  DANGER   낮은 머리 + 선 자세 + 빠른 손 = 허우적. 한 번 나면 유지한다 (힘이 빠져 조용해질 수 있다).
           물 위로 높이 나온 것이 REVOKE 초 이어질 때만 취소한다: 파도에 하체가 가린 해변 사람을 위험으로 본 것
  NORMAL   물 위로 높이 나와 있음(서 있음·물 밖), 엎드려 나아감(수영), 손이 보이는데 느림(떠 있기·튜브)
  UNKNOWN  그 밖. 의식 없이 떠 있는 사람일 수도 있으므로 NORMAL 로 치지 않는다
기준값은 2026-12-28 하나개 물놀이 21명·항로 수영자·익수자를 10·25 m, 파도 0·1.5 m 에서 5 Hz 로 30초 본 값으로 정했다:
  손 속도 익수자 0.6~1.4, 떠 있기·튜브 0.07~0.4 / 기울기 익수자 6~25, 자유형·평영 92~135 / 머리 높이 서 있는 사람 0.5 이상
"""
from collections import deque
import math

import numpy as np

UNKNOWN, NORMAL, DANGER = 'UNKNOWN', 'NORMAL', 'DANGER'
KEYPOINT_CONF = .5
WINDOW = 4.0            # 단서를 모으는 시간 [s]
MIN_SPAN = 2.5          # 이만큼 [s] 은 이어서 봐야 판단한다
MIN_FRAMES = 8
MIN_SEEN = 5            # 중앙값을 믿는 데 필요한 관측 수
MIN_FAST = 8            # 허우적으로 보는 데 필요한 손 속도 관측 수
PAIR_GAP = .3           # 이보다 [s] 떨어진 두 장으로는 손 속도를 재지 않는다
CONFIRM = {NORMAL: 1.0, DANGER: 2.0}   # 같은 판정이 이만큼 [s] 이어져야 바꾼다
REVOKE = 2.0            # DANGER 를 취소하는 데 필요한 시간 [s]
LOW_HEAD, HIGH_HEAD = .40, .55       # [m]
HEIGHT_SHARE = 75       # 머리 높이는 중앙값 대신 이 백분위: 파도가 아래를 가리면 낮아 보이기만 한다
UPRIGHT, LYING = 50., 75.            # [도]
FAST_HANDS, SLOW_HANDS = .50, .35    # [m/s]
SWIM_SPEED = .30        # [m/s]


class CameraJudge:
    """한 사람. add(시각, 상자, 관절점, 거리, 초점, 월드 xy, 화면 오른쪽 방향 xy) 를 보일 때마다 부른다."""

    def __init__(self):
        self.frames = deque()
        self.level, self.reason = UNKNOWN, ''
        self.cues = None
        self._candidate, self._since = UNKNOWN, None
        self._high = False

    def add(self, time, box, joints, depth, focal, xy, right):
        scale = depth / focal
        good = joints[:, 2] >= KEYPOINT_CONF
        height = tilt = None
        wrists = {}
        if good[:5].any():
            face = joints[:5][good[:5], :2].mean(axis=0)
            height = (box[3] - face[1]) * scale
            if good[5:7].any():
                up = face - joints[5:7][good[5:7], :2].mean(axis=0)
                tilt = math.degrees(math.atan2(abs(up[0]), -up[1]))
            wrists = {j: (joints[j, :2] - face) * scale for j in (9, 10) if good[j]}
        self.frames.append((float(time), height, tilt, wrists, np.asarray(xy, float)))
        self._right = np.asarray(right, float)
        while self.frames[0][0] < time - WINDOW:
            self.frames.popleft()
        found = self._judge()
        if found != self._candidate:
            self._candidate, self._since = found, time
        if self.level == DANGER:
            if found == NORMAL and self._high and time - self._since >= REVOKE:
                self.level = NORMAL
        elif found != UNKNOWN and time - self._since >= CONFIRM[found]:
            self.level = found
        return self.level

    def _judge(self):
        f = self.frames
        times = np.array([x[0] for x in f])
        if len(f) < MIN_FRAMES or times[-1] - times[0] < MIN_SPAN:
            return UNKNOWN
        median = lambda values: float(np.median(values)) if len(values) >= MIN_SEEN else None   # noqa: E731
        heights = [x[1] for x in f if x[1] is not None]
        height = float(np.percentile(heights, HEIGHT_SHARE)) if len(heights) >= MIN_SEEN else None
        tilt = median([x[2] for x in f if x[2] is not None])
        speeds = [np.linalg.norm(b[3][j] - a[3][j]) / (b[0] - a[0])
                  for a, b in zip(list(f)[:-1], list(f)[1:]) if 0 < b[0] - a[0] < PAIR_GAP for j in b[3] if j in a[3]]
        hands = median(speeds)
        # 이동: 앞 1/3 과 뒤 1/3 의 가운데 자리 차이 (한두 장이 튀어도 버틴다)
        third = max(len(f) // 3, 1)
        place = np.array([x[4] for x in f])
        step = np.median(place[-third:], axis=0) - np.median(place[:third], axis=0)
        progress = float(abs(step @ self._right) / max(np.median(times[-third:]) - np.median(times[:third]), .5))
        self.cues = dict(height=height, tilt=tilt, hands=hands, progress=progress)
        self._high = height is not None and height > HIGH_HEAD
        if height is None:
            return UNKNOWN
        if self._high:
            self.reason = '물 위로 높이 나와 있음'
            return NORMAL
        if tilt is None:
            return UNKNOWN
        if tilt > LYING:
            self.reason = '엎드려 나아감'
            return NORMAL if progress > SWIM_SPEED else UNKNOWN
        if height < LOW_HEAD and tilt < UPRIGHT and len(speeds) >= MIN_FAST and hands > FAST_HANDS:
            self.reason = '허우적 (선 자세, 낮은 머리, 빠른 손)'
            return DANGER
        if hands is not None and hands < SLOW_HANDS:
            self.reason = '손이 보이는데 느림'
            return NORMAL
        return UNKNOWN
