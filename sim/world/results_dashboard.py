"""잡기 구조 결과 대시보드 (가영, 2026-12-07).

여러 시나리오(맵·출발 위치·잡은 뒤 자세·파도·물때)를 창 없이 돌려 결과를 모으고, 표와 그래프로 비교한다.
맵: 'test' = 잡기 구조 단독 시험 장면 (hold_mission.build_hold_mission, 빈 바다),
    'wolmido'·'hanagae' = 팀 메인 실행(run_sim)과 같은 맵 장면 (run_sim.open_session, 출항 연출 생략).

  python -m sim.world.results_dashboard                 # 창을 열고 [시나리오 실행] 또는 [결과 열기]
  python -m sim.world.results_dashboard --run           # 창 없이 기본 묶음을 돌려 results/dashboard/ 에 저장
  python -m sim.world.results_dashboard --run --group 맵  # 묶음 고르기 (전체·빈 바다·맵)
  python -m sim.world.results_dashboard 결과.json         # 저장한 결과를 창으로 보기
  python -m sim.world.results_dashboard --play          # 기본 묶음 0번(월미도 만조) 시연, --play 3 = 하나개
  python -m sim.world.results_dashboard --compare 이전.json  # 가장 최근 결과를 이전 결과와 비교 (창의 [이전 결과와 비교])

비교(2026-12-08): 같은 이름(없으면 같은 조건)의 시나리오끼리 맞춰, 표 칸에 변화(▲ 좋아짐 ▼ 나빠짐),
  막대에 이전 정속 견인 눈금, 시간별 그래프에 이전 기록 회색 점선을 겹친다.
바람(2026-12-08): '바람' 묶음 = 빈 바다 맞바람 5·10·15 m/s, 옆바람·뒷바람 10 m/s, 월미도 맞바람 10 m/s (태수 sim.water.wind).
  python -m sim.world.results_dashboard --run --group 바람   # 바람 묶음만 (약 5분)
몸집(2026-12-08): '몸집' 묶음 = 빈 바다·월미도의 작은 사람(152.5 cm)·큰 사람(187 cm). --run --group 몸집
파도(2026-12-08): '파도' 묶음 = 빈 바다 0.1·0.15·0.2·0.5 m, 큰 사람 0.15 m, 월미도 0.3·0.5 m (맵 '파도 높이' 슬라이더와 같은 뜻).
손 놓침(2026-12-10): '손 놓침' 묶음 = 견인 5 s 뒤 강제 놓침(빈 바다·월미도), 놓침 힘 한계 120 N, 파도 + 200 N.
  표에 놓침 횟수·다시 잡기까지 평균 시간, 시간별 그래프에 놓친 시각(빨간 점선). --run --group '손 놓침'
내보내기(2026-12-08): 창의 [내보내기] 또는 --export 폴더 → 대시보드-날짜-시각/ 에 요약.csv (엑셀용, 비교 중이면 이전 값 칸),
  시나리오별 그래프 PNG (화면과 같은 모습), 시간별/ 시나리오별 CSV.
  python -m sim.world.results_dashboard --export /mnt/c/Users/<이름>/Desktop   # 가장 최근 결과를 윈도우 바탕화면에

창 구성: 위 = 시나리오별 요약 표 (맵·결과·전체 시간·잡은 시각·평균/정속 견인 속도·최대 배 기울기·최저 머리 높이(잡은 뒤 / 잡기 전)·
최대·99% 잡기 힘),
[▶ 시연 보기] 버튼은 2026-12-08 가영 결정으로 뺐다: 대시보드는 맵 창 옆 GUI 창(python -m sim.world.live_panel)에서
  열고, 시연은 그 맵 창에서 본다. 창 없이 시연만 보려면 --play (빈 바다 재생 화면은 --play-spec).
아래 왼쪽 = 시나리오별 정속 견인 속도 막대 (색 = 결과, 점선 = 견인 목표), 아래 오른쪽 = 표에서 고른 시나리오의 시간별 그래프
(사람·배 속도 / 배 기울기 / 머리 높이 / 잡기 힘, 잡은 시각 세로선). 결과 파일은 results/ (git 에 안 올림).
"""

import contextlib
from dataclasses import asdict, dataclass, field
import json
import math
import os
import time

import numpy as np

from sim import config

RESULTS_DIR = os.path.join('results', 'dashboard')
SAMPLE_SECONDS = .1   # 시간별 기록 간격 [s]
STEADY_SECONDS = 3.  # 정속 견인 속도를 재는 이동 평균 폭 [s]
TIME_LIMIT = 150.     # 빈 바다 시나리오 최대 시뮬 시간 [s] (hold_mission 시험과 같음)
MAP_TIME_LIMIT = 400.  # 맵 시나리오 최대 시뮬 시간 [s] (run_sim --headless 기본과 같음)
MAPS = {'test': '빈 바다', 'wolmido': '월미도', 'hanagae': '하나개'}
WAVES = {'calm': 'WAVES_CALM', 'on': 'WAVES_DEFAULT'}   # 빈 바다: 이름 → config.WaterParams 값 이름
HANAGAE_VICTIM_RANGE = 200.   # 하나개 해안–익수자 거리 [m] (run_sim 기본과 같음)
WAVE_HEIGHT_MAX = 1.5         # 파도 높이 상한 [m] (run_sim.WAVE_HEIGHT_MAX 슬라이더 최대와 같음; 시험이 맞는지 확인)


@dataclass(frozen=True)
class RunSpec:
    """시나리오 하나.
    map: MAPS 중 하나. waves: 'calm' 잔잔 / 'on' 출렁임 (빈 바다 WAVES_DEFAULT, 맵은 run_sim '출렁임' 높이).
    빈 바다만: start = 배 출발 위치 [m] (사람은 원점), after_grab = 잡은 뒤 자세 (AFTER_GRAB, 기본 prone = 배를 보며
    끌려감, hold_mission.HoldSettings 기본과 같음). 맵은 늘 HoldSettings 기본 자세.
    월미도만: tide = 'high'·'low', weather = 'clear'·'rain'·'fog' (날씨는 화면만).
    바람 (2026-12-08): wind = 평균 풍속 [m/s] (0 = 없음, sim.water.wind.SPEED_MAX 까지), wind_dir = 불어 가는 방향
    [°, 월드 x 축에서 반시계]. 모든 장면이 +x(해안 쪽)로 견인하므로 180° = 맞바람, 0° = 뒷바람, 90° = 옆바람.
    태수 sim.water.wind.Wind 를 그대로 붙인다 (돌풍 켬, 맵 설정 창 바람 슬라이더와 같은 힘).
    몸집 (2026-12-08): size = config.Human.SIZES 중 하나 (small 152.5 cm·51.3 kg / medium / large 187 cm·110.7 kg).
    사람은 victim.make_victim → Human() 이 config.Human.SIZE 를 쓰므로 장면을 짓는 동안만 그 값을 바꾼다 (person_size).
    파도 높이 (2026-12-08): wave_height = 가장 큰 물결의 높이 [m] (0 = waves 값을 따름). 맵 설정 창 '파도 높이'
    슬라이더와 같은 뜻이다. 맵은 run_sim._apply_wave_height 를 그대로 부르고, 빈 바다는 WAVES_THREE(너울·풍랑·잔물결,
    미현)를 그 높이로 키운다. 하나개는 슬라이더 값이 유의파고라 뜻이 달라 이 묶음에 넣지 않는다.
    손 놓침 (2026-12-10): grip_drop = 견인 시작 뒤 이 시간 [s] 에 강제로 한 번 놓침 (HoldMission.request_grip_loss),
    grip_limit = 놓치는 잡기 힘 한계 [N] (HoldSettings.grip_break_force, None = 기본 250 N).
    해류 (2026-12-21 태수): current = 기본 해류 세기 [m/s] (0~CurrentParams.BASE_SPEED_MAX), current_dir = 흘러가는 방향
    [°, 월드 x 축에서 반시계]. 바람이 만든 흐름은 바람 값에서 계산한다 (sim.water.current). config.CurrentParams.ENABLED
    가 꺼져 있으면 해류를 붙이지 않고, current > 0 인 시나리오는 실행할 때 오류를 낸다."""
    # supine 은 예전 결과 파일을 읽으려고만 남김 (2026-12-07 동경: 홈 안까지 헤엄쳐 와 잡는 방식과 안 맞아 실행 묶음에서 뺌,
    #   hold_mission.HoldSettings 가 받지 않음)
    AFTER_GRAB = ('prone', 'supine', 'free', 'stand')
    name: str
    start: tuple = (8., 3.)
    after_grab: str = 'prone'
    waves: str = 'calm'
    map: str = 'test'
    tide: str = 'high'
    weather: str = 'clear'
    wind: float = 0.
    wind_dir: float = 180.
    size: str = 'medium'
    wave_height: float = 0.
    grip_drop: float = None
    grip_limit: float = None
    current: float = 0.
    current_dir: float = 0.

    def __post_init__(self):
        from sim.water.wind import SPEED_MAX

        if self.grip_drop is not None and not (math.isfinite(self.grip_drop) and self.grip_drop >= 0):
            raise ValueError('grip_drop 은 None 또는 0 이상 [s]')
        if self.grip_limit is not None and not (math.isfinite(self.grip_limit) and self.grip_limit > 0):
            raise ValueError('grip_limit 은 None 또는 0 보다 큰 힘 [N]')

        if not (math.isfinite(self.wave_height) and 0. <= self.wave_height <= WAVE_HEIGHT_MAX):
            raise ValueError(f'wave_height 는 0~{WAVE_HEIGHT_MAX:g} m')
        if self.size not in config.Human.SIZES:
            raise ValueError(f'size 는 {tuple(config.Human.SIZES)} 중 하나 (지금 {self.size!r})')
        if not (math.isfinite(self.wind) and 0. <= self.wind <= SPEED_MAX and math.isfinite(self.wind_dir)):
            raise ValueError(f'wind 는 0~{SPEED_MAX:g} m/s, wind_dir 는 유한한 각도 [°]')
        if not (math.isfinite(self.current) and 0. <= self.current <= config.CurrentParams.BASE_SPEED_MAX
                and math.isfinite(self.current_dir)):
            raise ValueError(f'current 는 0~{config.CurrentParams.BASE_SPEED_MAX:g} m/s, current_dir 는 유한한 각도 [°]')
        if self.map not in MAPS:
            raise ValueError(f'map 은 {tuple(MAPS)} 중 하나 (지금 {self.map!r})')
        if self.waves not in WAVES:
            raise ValueError(f'waves 는 {tuple(WAVES)} 중 하나 (지금 {self.waves!r})')
        if self.after_grab not in self.AFTER_GRAB:
            raise ValueError(f'after_grab 은 {self.AFTER_GRAB} 중 하나')
        if self.tide not in ('high', 'low') or self.weather not in ('clear', 'rain', 'fog'):
            raise ValueError("tide 는 high·low, weather 는 clear·rain·fog")

    @classmethod
    def from_dict(cls, raw):
        """저장한 결과(dict)에서 다시 만든다. 12-07 첫 버전 파일의 waves='default' 는 'on' 으로 읽는다."""
        raw = {**raw, 'start': tuple(raw.get('start', (8., 3.)))}
        if raw.get('waves') == 'default':
            raw['waves'] = 'on'
        return cls(**raw)

    def describe(self):
        """표·시연 화면에 쓰는 짧은 설명."""
        sea = f'파도 {self.wave_height:g} m' if self.wave_height > 0 else ('파도' if self.waves == 'on' else '잔잔')
        parts = [MAPS[self.map], sea]
        if self.map == 'test':
            parts += [f'출발 ({self.start[0]:g}, {self.start[1]:g})', self.after_grab]
        if self.map == 'wolmido':
            parts.append('간조' if self.tide == 'low' else '만조')
        if self.wind > 0:
            parts.append(f'바람 {self.wind:g} m/s {wind_name(self.wind_dir)}')
        if self.current > 0:
            parts.append(f'해류 {self.current:g} m/s {self.current_dir % 360:g}°')
        if self.size != 'medium':
            parts.append(SIZE_NAMES[self.size])
        if self.grip_drop is not None:
            parts.append(f'견인 {self.grip_drop:g} s 뒤 놓침')
        if self.grip_limit is not None:
            parts.append(f'놓침 힘 {self.grip_limit:g} N')
        return ' · '.join(parts)


SIZE_NAMES = {'small': '작은 사람 (152.5 cm·51.3 kg)', 'medium': '보통 사람', 'large': '큰 사람 (187 cm·110.7 kg)'}


def empty_sea_waves(spec):
    """빈 바다 파도 목록. wave_height 를 주면 WAVES_THREE 를 가장 큰 물결이 그 높이가 되게 키운다
    (run_sim._scale_part_waves 가 슬라이더로 하는 것과 같은 계산)."""
    if spec.wave_height <= 0:
        return tuple(getattr(config.WaterParams, WAVES[spec.waves]))
    base = config.WaterParams.WAVES_THREE
    scale = spec.wave_height / max(abs(amp) for amp, *_rest in base)
    return tuple((amp * scale, length, direction, phase) for amp, length, direction, phase in base)


@contextlib.contextmanager
def person_size(size):
    """장면을 짓는 동안만 사람 몸집 기본값(config.Human.SIZE)을 바꾼다. 다 지으면 되돌린다.
    make_victim(태수 victim.py)이 Human() 을 몸집 없이 부르므로, 다른 파일을 고치지 않고 몸집을 고르는 길이다."""
    before = config.Human.SIZE
    config.Human.SIZE = size
    try:
        yield
    finally:
        config.Human.SIZE = before


def attach_current(spec, world):
    """해류를 세계에 붙인다 (바람을 붙인 뒤에 부른다). 해류가 꺼져 있으면 None, current > 0 이면 오류."""
    if not config.CurrentParams.ENABLED:
        if spec.current > 0:
            raise ValueError(f'{spec.name}: 해류가 꺼져 있다 (config.CurrentParams.ENABLED = False)')
        return None
    from sim.water.current import Current, base_vector

    return Current(base_vector(spec.current, math.radians(spec.current_dir))).attach(world)


def wind_name(direction_deg):
    """불어 가는 방향 [°] → 견인(+x) 기준 이름. 맞바람 = 견인을 거슬러 붊."""
    angle = direction_deg % 360
    for name, center in (('뒷바람', 0.), ('옆바람', 90.), ('맞바람', 180.), ('옆바람', 270.), ('뒷바람', 360.)):
        if abs(angle - center) <= 22.5:
            return name
    return f'{angle:g}°'


# 기본 묶음 (그룹 이름 → 시나리오, 맵이 먼저). 빈 바다: 출발 위치·잡은 뒤 자세 비교(동경 12-07 측정과 같은 조건)·파도.
#   맵: 팀 메인 실행과 같은 장면. 하나개는 200 m 를 나가서 구조하므로 시나리오 하나에 실제 4분 넘게 걸린다.
GROUPS = {
    '맵': (
        RunSpec('월미도 만조', map='wolmido'),
        RunSpec('월미도 간조', map='wolmido', tide='low'),
        RunSpec('월미도 파도', map='wolmido', waves='on'),
        RunSpec('하나개 잔잔', map='hanagae'),
    ),
    '빈 바다': (
        RunSpec('빈 바다 기본 (8, 3)'),
        RunSpec('빈 바다 먼 출발 (15, 3)', start=(15., 3.)),
        RunSpec('빈 바다 자세 free', after_grab='free'),
        RunSpec('빈 바다 자세 stand', after_grab='stand'),
        RunSpec('빈 바다 파도', waves='on'),
    ),
    # 바람 (2026-12-08 가영): 풍속별 맞바람 + 같은 10 m/s 의 방향 비교 + 월미도 맞바람. 바람 없는 비교 기준은
    #   '빈 바다 기본 (8, 3)'·'월미도 만조'. 10 m/s ≈ 보퍼트 5 (흔들바람), 15 m/s ≈ 7 (센바람)
    '바람': (
        RunSpec('바람 맞바람 5', wind=5.),
        RunSpec('바람 맞바람 10', wind=10.),
        RunSpec('바람 맞바람 15', wind=15.),
        RunSpec('바람 옆바람 10', wind=10., wind_dir=90.),
        RunSpec('바람 뒷바람 10', wind=10., wind_dir=0.),
        RunSpec('월미도 맞바람 10', map='wolmido', wind=10.),
    ),
    # 몸집 (2026-12-08 가영): 작은·큰 사람. 보통 사람 비교 기준은 '빈 바다 기본 (8, 3)'·'월미도 만조'
    '몸집': (
        RunSpec('빈 바다 작은 사람', size='small'),
        RunSpec('빈 바다 큰 사람', size='large'),
        RunSpec('월미도 작은 사람', map='wolmido', size='small'),
        RunSpec('월미도 큰 사람', map='wolmido', size='large'),
    ),
    # 파도 높이 (2026-12-08 가영): 처음 0.2·0.5·1.0 m 로 돌리니 모두 접근 단계에서 실패해, 실패 경계 근처를 촘촘히 둔다.
    #   첫 측정: 빈 바다 0.1·0.15 m 완료, 0.2 m 부터 실패 / 월미도 0.2 m('월미도 파도') 완료, 0.3 m 부터 실패
    #   (CONTROL_ERROR 선체–사람 간격 너무 작음, 또는 APPROACH 150 s 초과). 1.0 m 는 다 실패라 뺐다.
    #   2026-12-22 다시 측정 (results/dashboard/20261222-231733.json): 7개 모두 완료, 지금은 실패 경계가 이 묶음 밖이다.
    #     빈 바다 0.1·0.15·0.2·0.5 m 39.2·39.3·37.5·41.8 s. 0.5 m 는 기울기 46°·머리 여유 0.00 m 라 완료여도 위험하다.
    #     월미도(불규칙 파도, Hs) 1.0·1.5 m 61.7·73.9 s, 기울기 27°·38° (잔잔 60.3 s).
    #   큰 사람은 머리 높이 여유가 가장 작아 같이 본다. 잔잔한 비교 기준은 '빈 바다 기본 (8, 3)'·'월미도 만조'
    '파도': (
        RunSpec('파도 0.1 m', wave_height=.1),
        RunSpec('파도 0.15 m', wave_height=.15),
        RunSpec('파도 0.2 m', wave_height=.2),
        RunSpec('파도 0.5 m', wave_height=.5),
        RunSpec('파도 0.15 m 큰 사람', wave_height=.15, size='large'),
        # 2026-12-22: 월미도 슬라이더가 진폭 → 유의파고로 바뀌어 같은 높이로 옮김 (진폭 0.3 → Hs 1.0, 0.5 → 최대 1.5)
        RunSpec('월미도 파도 1.0 m', map='wolmido', wave_height=1.),
        RunSpec('월미도 파도 1.5 m', map='wolmido', wave_height=1.5),
    ),
    # 손 놓침 (2026-12-10 가영): 놓친 뒤 배가 다시 와서 잡는지, 몇 초 걸리는지. 잡기 힘은 잔잔한 물 최대 약 140 N,
    #   기본 파도 최대 약 229 N (12-10 측정) 이라 힘 한계는 그 아래로 둔다. 놓치지 않는 비교 기준은 '빈 바다 기본 (8, 3)'·'월미도 만조'
    '손 놓침': (
        RunSpec('빈 바다 강제 놓침', grip_drop=5.),
        RunSpec('빈 바다 놓침 힘 120 N', grip_limit=120.),
        RunSpec('빈 바다 파도 놓침 힘 200 N', waves='on', grip_limit=200.),
        RunSpec('월미도 강제 놓침', map='wolmido', grip_drop=5.),
    ),
}
DEFAULT_RUNS = (GROUPS['맵'] + GROUPS['빈 바다'] + GROUPS['바람'] + GROUPS['몸집'] + GROUPS['파도']
                + GROUPS['손 놓침'])   # 맵이 기본 (2026-12-07 가영: 시연은 맵이 먼저)
GROUPS = {'전체': DEFAULT_RUNS, **GROUPS}


@dataclass
class RunResult:
    spec: dict
    result: str                 # COMPLETE · FAILED · TIMEOUT
    failure: str = ''
    total_time: float = 0.
    grab_time: float = None
    tow_speed: float = None     # 잡은 뒤 견인 방향 이동 거리 / 걸린 시간 [m/s] (출발·멈춤 포함 평균)
    steady_speed: float = None  # 잡은 뒤 사람 속도의 STEADY_SECONDS 이동 평균 최댓값 [m/s] (정속 견인 속도)
    max_tilt: float = None      # 잡은 뒤 배 최대 기울기 [deg]
    min_head: float = None      # 잡은 뒤 머리 중심 최저 높이: 그 자리 수면 위 [m] (2026-12-08 부터 파도 반영)
    min_head_before: float = None   # 잡기 전 머리 중심 최저 높이 [m] (2026-12-24, 못 잡았으면 전체 구간)
    # 잡은 뒤 최대 잡기 힘 [N] (끼임·충돌 순간값 포함): 매 스텝 최댓값 (series 'force_peak'). 2026-12-23 채연: 예전엔 0.1 s
    #   표본의 최댓값이라 몸통이 홈 다리에 끼이거나 부딪혀 짧게 튄 값을 잡기도 하고 놓치기도 했다 (파도 0.5 m: 12/21 표본
    #   857 N, 12/23 표본 158.4 N, 매 스텝 959 N). 'force_peak' 가 없는 예전 결과 파일은 표본 최댓값 그대로
    max_force: float = None
    force_p99: float = None     # 잡은 뒤 잡기 힘 99백분위 [N]: 순간값을 뺀 견인 부하 (2026-12-24)
    step_ms: float = None       # 물리 한 단계(session.step) 평균 실제 시간 [ms] — 렉 지표 (2026-12-08 가영).
                                # 화면 그리기는 빼고 잰 값. 동시 실행이면 CPU 를 나눠 써서 조금 크게 나온다 (비교는 같은 방식끼리)
    grip_losses: int = None     # 견인 중 손 놓친 횟수 (2026-12-10 가영, 12-10 전 결과 파일은 None)
    regrab_seconds: float = None   # 놓친 뒤 다시 잡기까지 평균 [s]
    loss_times: list = field(default_factory=list)   # 놓친 시각들 [s] (그래프 빨간 세로선)
    wall_seconds: float = 0.
    series: dict = field(default_factory=dict)   # 이름 → 값 목록 (time 과 길이 같음)

    SUMMARY = (('result', '결과'), ('total_time', '전체 [s]'), ('grab_time', '잡은 시각 [s]'),
               ('tow_speed', '평균 견인 [m/s]'), ('steady_speed', '정속 견인 [m/s]'), ('max_tilt', '최대 기울기 [°]'),
               ('min_head', '최저 머리 [m]'), ('min_head_before', '잡기 전 머리 [m]'), ('max_force', '최대 잡기 힘 [N]'),
               ('force_p99', '잡기 힘 99% [N]'), ('grip_losses', '놓침 [회]'), ('regrab_seconds', '다시 잡기 [s]'),
               ('step_ms', '물리 1단계 [ms]'))

    @property
    def run_spec(self):
        return RunSpec.from_dict(self.spec)


class _Scene:
    """시나리오 장면 하나를 한 스텝씩 돌리는 공통 겉모습: step() → 끝났는지, mission (HoldMission 또는 아직 None)."""

    def __init__(self, spec):
        from sim.world.struggle import Struggle

        self.spec = spec
        with person_size(spec.size):
            if spec.map == 'test':
                from sim.world.hold_mission import HoldSettings, build_hold_mission

                self._mission = build_hold_mission(start=tuple(spec.start), waves=empty_sea_waves(spec),
                                                   hold=HoldSettings(after_grab=spec.after_grab))
                self.world, self.session = self._mission.world, None
            else:
                self.session = open_map_session(spec)
                self.world, self._mission = self.session.world, None
                if spec.wave_height > 0:   # 맵 설정 창 '파도 높이' 슬라이더와 같은 함수
                    from sim.run_sim import _apply_wave_height

                    _apply_wave_height(self.session, spec.wave_height)
        self.struggle = next(part for part in self.world.parts if isinstance(part, Struggle))
        self.time_limit = TIME_LIMIT if spec.map == 'test' else MAP_TIME_LIMIT
        self.wind = None
        if spec.wind > 0:
            from sim.water.wind import Wind

            self.wind = Wind(spec.wind, math.radians(spec.wind_dir)).attach(self.world)
            if self.session is not None:
                self.session.wind = self.wind   # run_sim 화면·글자가 찾는 자리와 같게
        self.current = attach_current(spec, self.world)
        if self.session is not None:
            self.session.current = self.current   # run_sim._apply_wind 가 해류를 또 붙이지 않게
        self._grip_set = spec.grip_drop is None and spec.grip_limit is None
        self._set_grip()

    def _set_grip(self):
        """손 놓침 조건을 임무에 한 번 건다. 맵은 출항 뒤에야 임무가 생겨 스텝마다 확인한다."""
        mission = self.mission
        if self._grip_set or mission is None:
            return
        apply_grip(self.spec, mission)
        self._grip_set = True


    @property
    def mission(self):
        if self.session is None:
            return self._mission
        sortie = getattr(self.session, 'sortie', None)
        return sortie.mission if sortie is not None else self.session.mission

    def step(self):
        if self.session is None:
            self._mission.step()
            return self._mission.arrived or self._mission.failed
        done = bool(self.session.step())
        self._set_grip()
        return done

    def outcome(self):
        """(결과, 실패 이유)."""
        mission = self.mission
        sortie = getattr(self.session, 'sortie', None)
        if mission is not None and mission.arrived:
            return 'COMPLETE', ''
        if mission is not None and mission.failed:
            return 'FAILED', f'{mission.failure.code.value}: {mission.failure.message}'
        if sortie is not None and sortie.failure is not None:
            return 'FAILED', f'{sortie.failure.code.value}: {sortie.failure.message}'
        if sortie is not None and sortie.stage.value == 'FAILED':
            return 'FAILED', f"출항·항해 중 실패 ({sortie.readings().get('stage')})"
        phase = mission.stage.value if mission is not None else (sortie.stage.value if sortie else '-')
        return 'TIMEOUT', f'{self.time_limit:.0f} s 안에 끝나지 않음 (단계 {phase})'


def apply_grip(spec, mission):
    """spec 의 손 놓침 조건(grip_limit·grip_drop)을 HoldMission 에 건다."""
    from dataclasses import replace

    if spec.grip_limit is not None:
        mission.hold = replace(mission.hold, grip_break_force=spec.grip_limit)
    if spec.grip_drop is not None:
        mission.request_grip_loss(after=spec.grip_drop)


def open_map_session(spec):
    """월미도·하나개 장면을 팀 메인 실행(run_sim)과 같은 방법으로 조립한다 (출항 연출 생략)."""
    import argparse

    from sim.run_sim import SceneSetup, open_session

    setup = SceneSetup(spec.map, spec.waves == 'on', spec.tide, spec.weather, True)
    return open_session(setup, argparse.Namespace(launch_delay=3., victim_range=HANAGAE_VICTIM_RANGE))


def run_scenario(spec, *, time_limit=None, progress=None):
    """시나리오 하나를 창 없이 돌려 RunResult 를 돌려준다. progress(시뮬 시간) 를 주면 0.5초마다 부른다.
    time_limit 을 안 주면 빈 바다 TIME_LIMIT, 맵 MAP_TIME_LIMIT."""
    started = time.perf_counter()
    scene = _Scene(spec)
    if time_limit is not None:
        scene.time_limit = time_limit
    model, data = scene.world.model, scene.world.data
    boat = model.body(config.Names.BOAT_BODY).id
    human = model.body(config.Names.HUMAN_BODY).id
    head_b = np.asarray(config.Human.HEAD_POS_B) * scene.struggle.human.length_scale
    surface_at = local_surface(scene.world)
    series = {key: [] for key in ('time', 'boat_speed', 'human_speed', 'tilt', 'head', 'force', 'force_peak',
                                  'progress', 'held')}
    next_sample = next_progress = 0.
    force_peak = 0.   # 지난 표본 뒤 매 스텝 잡기 힘 최댓값 (짧게 튄 값을 놓치지 않게, 2026-12-23 채연)
    done = False
    step_seconds, steps = 0., 0
    while data.time < scene.time_limit and not done:
        tick = time.perf_counter()
        done = scene.step()
        step_seconds += time.perf_counter() - tick
        steps += 1
        mission = scene.mission
        if mission is not None:
            force_peak = max(force_peak, float(mission.grip_force()))
        if data.time >= next_sample:
            next_sample = data.time + SAMPLE_SECONDS
            mission = scene.mission
            state = mission.readings() if mission is not None else {}
            head = data.xpos[human] + data.xmat[human].reshape(3, 3) @ head_b
            series['time'].append(round(float(data.time), 3))
            series['boat_speed'].append(float(np.linalg.norm(_linear_velocity(model, data, boat)[:2])))
            series['human_speed'].append(float(np.linalg.norm(_linear_velocity(model, data, human)[:2])))
            series['tilt'].append(math.degrees(math.acos(float(np.clip(data.xmat[boat][8], -1., 1.)))))
            series['head'].append(float(head[2] - surface_at(head[0], head[1], float(data.time))))
            series['force'].append(float(state.get('tension', 0.)))
            series['force_peak'].append(force_peak)
            force_peak = 0.
            series['progress'].append(float(state.get('tow_progress', 0.)))
            series['held'].append(bool(state.get('held', False)))
        if progress is not None and data.time >= next_progress:
            next_progress = data.time + .5
            progress(float(data.time))
    result, failure = scene.outcome()
    mission = scene.mission
    out = RunResult(spec=asdict(spec), result=result, failure=failure, total_time=round(float(data.time), 2),
                    wall_seconds=round(time.perf_counter() - started, 1), series=series)
    out.step_ms = round(step_seconds / steps * 1000, 3) if steps else None
    grab = None if mission is None else mission.grab_time
    out.grab_time = None if grab is None else round(float(grab), 2)
    if mission is not None:
        losses = [loss['time'] for loss in mission.grip_losses]
        out.grip_losses = len(losses)
        out.loss_times = [round(t, 2) for t in losses]
        waits = [after - lost for lost, after in zip(losses, mission.regrab_times)]   # n 번째 놓침 → n 번째 다시 잡기
        out.regrab_seconds = round(sum(waits) / len(waits), 2) if waits else None
    _summarize(out)
    close = getattr(getattr(scene.session, 'sortie', None), 'close', None)
    if close is not None:
        close()   # 하나개 카메라 렌더러 정리
    return out


def local_surface(world):
    """(x, y, t) → 그 자리 수면 높이 [m]. 파도가 있으면 물 부품의 지금 파도로 (sim.water.water.wave_height).
    2026-12-08 가영: 예전엔 평균 수면(SURFACE_Z) 기준이라 파도 마루가 머리를 덮어도 머리 높이가 높게 나왔다."""
    from sim.water.water import Water, wave_height

    water = next((part for part in world.parts if isinstance(part, Water)), None)
    if water is None:
        return lambda x, y, t: config.WaterParams.SURFACE_Z
    return lambda x, y, t: float(wave_height(x, y, t, water.waves))   # 슬라이더처럼 나중에 바뀐 파도도 따라감


def _linear_velocity(model, data, body):
    import mujoco

    velocity = np.zeros(6)
    mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_BODY, body, velocity, 0)
    return velocity[3:]


def _summarize(result):
    """시간별 기록에서 요약값을 채운다 (잡기 전 머리 높이 말고는 모두 잡은 뒤)."""
    s = result.series
    held = [i for i, h in enumerate(s['held']) if h]
    before = s['head'][:held[0]] if held else s['head']
    if before:
        result.min_head_before = round(min(before), 3)
    if not held or result.grab_time is None:
        return result
    i0 = held[0]
    duration = s['time'][-1] - s['time'][i0]
    if duration > 0:
        result.tow_speed = round((s['progress'][-1] - s['progress'][i0]) / duration, 3)
    width = max(1, int(round(STEADY_SECONDS / SAMPLE_SECONDS)))
    speeds = np.asarray(s['human_speed'][i0:], dtype=float)
    if len(speeds) >= width:
        result.steady_speed = round(float(np.convolve(speeds, np.ones(width) / width, mode='valid').max()), 3)
    result.max_tilt = round(max(s['tilt'][i0:]), 1)
    result.min_head = round(min(s['head'][i0:]), 3)
    peaks = s.get('force_peak') or s['force']   # 예전 결과 파일엔 force_peak 가 없다
    result.max_force = round(max(peaks[i0:]), 1)
    result.force_p99 = round(float(np.percentile(s['force'][i0:], 99)), 1)
    return result


MAX_WORKERS = 6   # 동시에 돌리는 시나리오 수 상한 (하나개 하나 약 530 MB, 나머지 약 100 MB — 2026-12-08 측정)


def default_workers(count):
    """동시에 돌릴 수: CPU 하나는 창·다른 일에 남기고, MAX_WORKERS·시나리오 수를 넘지 않게."""
    return max(1, min((os.cpu_count() or 2) - 1, MAX_WORKERS, count))


def expected_seconds(spec):
    """대략 걸리는 실제 시간 [s] (긴 것을 먼저 시작해 전체 시간을 줄이려는 순서용, 2026-12-07~08 측정)."""
    return {'hanagae': 270., 'wolmido': 70.}.get(spec.map, 40.)


def run_batch(specs=DEFAULT_RUNS, *, time_limit=None, progress=None, on_done=None, workers=None):
    """여러 시나리오를 돌려 입력 순서대로 결과 목록을 돌려준다.
    progress(번호, 이름, 시뮬 시간): 진행 (0.5 시뮬 초마다). on_done(번호, 결과): 하나 끝날 때마다.
    workers: 동시에 돌릴 수 (생략 = default_workers). 1 이면 지금 프로세스에서 차례로 (예전 방식).
    2 이상이면 시나리오마다 따로 프로세스를 띄운다 (2026-12-08 가영: 19개를 차례로 돌리면 20분 가까이 걸렸다).
    시나리오끼리 아무것도 나누지 않으므로 결과는 차례로 돌릴 때와 같다."""
    specs = list(specs)
    workers = default_workers(len(specs)) if workers is None else max(1, int(workers))
    if workers == 1 or len(specs) <= 1:
        results = []
        for index, spec in enumerate(specs):
            callback = None if progress is None else (lambda t, i=index, n=spec.name: progress(i, n, t))
            results.append(run_scenario(spec, time_limit=time_limit, progress=callback))
            if on_done is not None:
                on_done(index, results[-1])
        return results
    return _run_parallel(specs, time_limit, progress, on_done, workers)


_PROGRESS = None   # 일꾼 프로세스 안: 진행을 알릴 큐 (_init_worker 가 넣음)


def _init_worker(queue):
    global _PROGRESS
    _PROGRESS = queue


def _run_in_worker(index, spec, time_limit):
    queue = _PROGRESS
    callback = None if queue is None else (lambda t: queue.put((index, t)))
    return index, run_scenario(spec, time_limit=time_limit, progress=callback)


def _run_parallel(specs, time_limit, progress, on_done, workers):
    import concurrent.futures as cf
    import multiprocessing
    import queue as queue_module

    # spawn: 창(tkinter)·MuJoCo 를 이미 연 프로세스를 fork 로 복사하지 않는다
    context = multiprocessing.get_context('spawn')
    updates = context.Queue()
    results = [None] * len(specs)
    order = sorted(range(len(specs)), key=lambda i: -expected_seconds(specs[i]))   # 긴 것 먼저

    def drain():
        while True:
            try:
                index, sim_time = updates.get_nowait()
            except queue_module.Empty:
                return
            if progress is not None:
                progress(index, specs[index].name, sim_time)

    with cf.ProcessPoolExecutor(max_workers=workers, mp_context=context, initializer=_init_worker,
                                initargs=(updates,)) as pool:
        pending = {pool.submit(_run_in_worker, i, specs[i], time_limit) for i in order}
        while pending:
            done, pending = cf.wait(pending, timeout=.3, return_when=cf.FIRST_COMPLETED)
            drain()
            for future in done:
                index, result = future.result()   # 일꾼에서 난 오류는 여기서 그대로 다시 난다
                results[index] = result
                if on_done is not None:
                    on_done(index, result)
    drain()
    return results


def save_results(results, path=None):
    """결과를 JSON 으로 저장하고 경로를 돌려준다. 경로를 안 주면 results/dashboard/날짜-시각.json."""
    if path is None:
        os.makedirs(RESULTS_DIR, exist_ok=True)
        path = os.path.join(RESULTS_DIR, time.strftime('%Y%m%d-%H%M%S') + '.json')
    with open(path, 'w', encoding='utf-8') as file:
        json.dump({'saved': time.strftime('%Y-%m-%d %H:%M:%S'), 'runs': [asdict(r) for r in results]},
                  file, ensure_ascii=False)
    return path


def load_results(path):
    with open(path, encoding='utf-8') as file:
        payload = json.load(file)
    return [_summarize(RunResult(**run)) for run in payload['runs']]   # 예전 파일에 없는 요약값도 기록에서 채움


def latest_results_path():
    """results/dashboard/ 에서 가장 최근 결과 파일 (없으면 None)."""
    if not os.path.isdir(RESULTS_DIR):
        return None
    files = sorted(f for f in os.listdir(RESULTS_DIR) if f.endswith('.json'))
    return os.path.join(RESULTS_DIR, files[-1]) if files else None


# ── 이전 결과와 비교 (2026-12-08 가영) ───────────────────────
# 요약값마다 어느 쪽이 나은지: +1 = 클수록 좋음, -1 = 작을수록 좋음, 0 = 좋고 나쁨 없음 (변화만 보임)
BETTER = {'total_time': -1, 'grab_time': -1, 'tow_speed': 1, 'steady_speed': 1, 'max_tilt': -1, 'min_head': 1,
          'min_head_before': 1, 'max_force': 0, 'force_p99': 0, 'grip_losses': -1, 'regrab_seconds': -1, 'step_ms': -1}


def _spec_key(spec):
    """이름 말고 조건만으로 시나리오를 맞출 때 쓰는 열쇠 (이름이 바뀐 예전 파일용).
    RunSpec 을 거쳐 기본값을 채운다: 바람 항목이 없는 12/07 파일 = 바람 없음."""
    try:
        spec = asdict(RunSpec.from_dict(spec))
    except (TypeError, ValueError):   # 모르는 항목이 있는 파일은 있는 그대로 비교
        pass
    return tuple(sorted((key, tuple(value) if isinstance(value, (list, tuple)) else value)
                        for key, value in spec.items() if key != 'name'))


def match_baseline(current, baseline):
    """current 의 각 결과에 맞는 이전 결과 목록 (같은 이름 먼저, 없으면 같은 조건, 없으면 None)."""
    by_name = {r.spec['name']: r for r in baseline}
    by_spec = {}
    for r in baseline:
        by_spec.setdefault(_spec_key(r.spec), r)
    return [by_name.get(r.spec['name']) or by_spec.get(_spec_key(r.spec)) for r in current]


def change(key, new, old):
    """요약값 하나의 변화: (차이, 판정). 판정 = 'better'·'worse'·'same'·None(값이 없어 비교 못 함)."""
    if new is None or old is None or key not in BETTER:
        return None, None
    delta = new - old
    if abs(delta) < 5e-3 or BETTER[key] == 0:
        return delta, 'same'
    return delta, 'better' if delta * BETTER[key] > 0 else 'worse'


def compare_summary(current, baseline):
    """비교 요약: 맞춘 시나리오 수, 정속 견인이 빨라진/느려진 수, 결과(COMPLETE 등)가 바뀐 이름 목록."""
    matched = match_baseline(current, baseline)
    pairs = [(r, old) for r, old in zip(current, matched) if old is not None]
    verdicts = [change('steady_speed', r.steady_speed, old.steady_speed)[1] for r, old in pairs]
    return {'matched': len(pairs), 'faster': verdicts.count('better'), 'slower': verdicts.count('worse'),
            'result_changed': [r.spec['name'] for r, old in pairs if r.result != old.result]}


# ── 내보내기 (2026-12-08 가영: 발표·보고서용) ───────────────────

SERIES_CSV = (('time', '시간 [s]'), ('human_speed', '사람 속도 [m/s]'), ('boat_speed', '배 속도 [m/s]'),
              ('tilt', '배 기울기 [°]'), ('head', '머리 높이 [m]'), ('force', '잡기 힘 [N]'),
              ('progress', '견인 진행 [m]'), ('held', '잡음'))


def safe_filename(text):
    """파일 이름에 못 쓰는 글자(Windows 포함)를 '_' 로."""
    cleaned = ''.join('_' if ch in '\\/:*?"<>|' or ord(ch) < 32 else ch for ch in text).strip(' .')
    return cleaned or '이름없음'


def export_summary_csv(results, path, baseline=()):
    """요약 표를 CSV 로 (엑셀에서 한글이 깨지지 않게 BOM 붙은 UTF-8). 비교 중이면 이전 값 칸도 붙인다."""
    import csv

    labels = [(key, label) for key, label in RunResult.SUMMARY if key != 'result']
    header = ['시나리오', '맵', '조건', '결과', '실패 이유'] + [label for _, label in labels]
    matched = match_baseline(results, baseline) if baseline else [None] * len(results)
    if baseline:
        header += ['이전 결과'] + [f'이전 {label}' for _, label in labels]
    with open(path, 'w', newline='', encoding='utf-8-sig') as file:
        writer = csv.writer(file)
        writer.writerow(header)
        for result, old in zip(results, matched):
            row = [result.spec['name'], MAPS.get(result.spec.get('map', 'test'), '-'), result.run_spec.describe(),
                   result.result, result.failure] + ['' if getattr(result, key) is None else getattr(result, key)
                                                     for key, _ in labels]
            if baseline:
                row += ([''] * (1 + len(labels)) if old is None else
                        [old.result] + ['' if getattr(old, key) is None else getattr(old, key) for key, _ in labels])
            writer.writerow(row)
    return path


def export_series_csv(result, path):
    """한 시나리오의 시간별 기록을 CSV 로."""
    import csv

    s = result.series
    keys = [(key, label) for key, label in SERIES_CSV if key in s]
    with open(path, 'w', newline='', encoding='utf-8-sig') as file:
        writer = csv.writer(file)
        writer.writerow([label for _, label in keys])
        for i in range(len(s.get('time', ()))):
            writer.writerow([int(s[key][i]) if key == 'held' else round(float(s[key][i]), 4) for key, _ in keys])
    return path


def _fmt_change(key, new, old):
    """표 칸: 값 뒤에 이전 대비 변화 (▲ 좋아짐 / ▼ 나빠짐, 좋고 나쁨 없는 값은 ±만)."""
    text = _fmt(new)
    delta, verdict = change(key, new, old)
    if verdict is None or verdict == 'same' and abs(delta) < 5e-3:
        return text
    mark = {'better': ' ▲', 'worse': ' ▼'}.get(verdict, '')
    return f'{text} ({delta:+.2f}{mark})'


# ── 시연 (MuJoCo 화면) ───────────────────────────────────────

def play_scenario(spec, *, speed=2., no_shadow=False):
    """시나리오 하나를 MuJoCo 화면으로 실시간 재생한다. 창을 닫으면 끝난다.
    빈 바다: view_hold 와 같은 화면 + 발버둥 팔 그리기 (끝난 뒤에도 마지막 장면을 보여 줌).
    월미도·하나개: 팀 메인 실행 화면(run_sim)을 같은 맵·파도·물때·날씨로 연다 (설정 창·카메라 작은 화면 포함)."""
    if spec.map != 'test':
        import subprocess
        import sys

        subprocess.call(map_player_command(spec, sys.executable))
        return
    import mujoco
    import mujoco.viewer

    from sim.world.hold_mission import HoldSettings, build_hold_mission
    from sim.world.struggle import Struggle
    from sim.world.view_approach import decorate_goal
    from sim.world.view_hold import FRAME, TEXT_INTERVAL, Playback

    with person_size(spec.size):
        mission = build_hold_mission(start=tuple(spec.start), waves=empty_sea_waves(spec),
                                     hold=HoldSettings(after_grab=spec.after_grab))
    apply_grip(spec, mission)
    world = mission.world
    struggle = next(part for part in world.parts if isinstance(part, Struggle))
    if no_shadow:
        world.model.light_castshadow[:] = 0
    wind = None
    if spec.wind > 0:
        from sim.water.wind import Wind

        wind = Wind(spec.wind, math.radians(spec.wind_dir)).attach(world)
    attach_current(spec, world)
    label = f'empty sea  start ({spec.start[0]:g}, {spec.start[1]:g})  pose {spec.after_grab}  waves {spec.waves}'

    with mujoco.viewer.launch_passive(world.model, world.data) as viewer:
        viewer.opt.geomgroup[config.Groups.PHYSICS] = 1
        viewer.cam.azimuth, viewer.cam.elevation = 100, -30
        playback = Playback(speed, world.model.opt.timestep)
        text_due = 0.
        while viewer.is_running():
            started = time.monotonic()
            with viewer.lock():
                if not mission.failed and not mission.arrived and world.data.time < TIME_LIMIT:
                    playback.advance(mission.step)
                if mission.failed and mission.display_data is not world.data:
                    mujoco.mj_copyData(world.data, world.model, mission.display_data)
                decorate_goal(mission, viewer.user_scn)
                struggle.draw(viewer.user_scn, world.model, world.data)   # 발버둥·잡은 뒤 팔
                if wind is not None:
                    wind.draw(viewer.user_scn, world.model, world.data, viewer.cam.lookat)   # 깃발·바람 줄
                boat, person = world.data.xpos[mission.robot.body_id], world.data.xpos[mission.human_body]
                viewer.cam.lookat[:] = (boat + person) / 2
                viewer.cam.distance = max(6., .9 * float(np.linalg.norm(boat[:2] - person[:2])) + 4.)
            if started >= text_due:
                text_due = started + TEXT_INTERVAL
                state = mission.readings()
                status = (mission.failure.code.value if mission.failed else 'COMPLETE' if mission.arrived
                          else 'TIMEOUT' if world.data.time >= TIME_LIMIT else state['phase'])
                viewer.set_texts([(mujoco.mjtFontScale.mjFONTSCALE_150, mujoco.mjtGridPos.mjGRID_TOPLEFT,
                                   f'RESCUE DEMO (x{speed:g})\n{label}\nPhase\nTime\nHeld\nPerson speed\nGrip force',
                                   f"\n\n{status}\n{world.data.time:.1f} s\n{state['held']}"
                                   f"\n{state['human_speed']:.2f} m/s\n{state['tension']:.0f} N")])
            viewer.sync()
            time.sleep(max(0., FRAME - (time.monotonic() - started)))


def map_player_command(spec, python):
    """월미도·하나개 시연 = 팀 메인 실행 명령 (출항 연출 생략은 run_sim 기본)."""
    command = [python, '-m', 'sim.run_sim', '--map', spec.map, '--victim-range', f'{HANAGAE_VICTIM_RANGE:g}']
    if spec.waves == 'on':
        command.append('--waves')
    if spec.map == 'wolmido':
        command += ['--tide', spec.tide, '--weather', spec.weather]
    return command


# ── 창 ──────────────────────────────────────────────────────

def _korean_font_path():
    for path in (os.path.join(os.path.expanduser('~'), '.local', 'share', 'fonts', 'malgun.ttf'),
                 '/mnt/c/Windows/Fonts/malgun.ttf'):
        if os.path.isfile(path):
            return path
    return None


def _setup_matplotlib_font():
    """그래프 한글: 맑은 고딕이 있으면 쓴다 (없으면 기본 글꼴, 한글이 네모로 나올 수 있음)."""
    from matplotlib import font_manager, rcParams

    path = _korean_font_path()
    if path is None:
        return None
    font_manager.fontManager.addfont(path)
    name = font_manager.FontProperties(fname=path).get_name()
    rcParams['font.family'] = name
    rcParams['axes.unicode_minus'] = False
    return name


def _fmt(value):
    if value is None:
        return '-'
    if isinstance(value, float):
        return f'{value:.2f}'
    return str(value)


# 색 (dataviz 기본 팔레트의 어두운 화면 단계: 계열 = 분류 1·2번, 결과 = 상태 색, 글자 = 글자 색)
THEME = {
    'page': '#0b1220', 'card': '#131c2e', 'line': '#24304a', 'stripe': '#162138', 'select': '#1f3a63',
    'text': '#efefef', 'text2': '#9c9c9c', 'grid': '#1e2940',
    'accent': '#338ced', 'accent_hover': '#519ced',
    'series1': '#338ced', 'series2': '#e76624',
}
STATUS = {   # 결과 → (막대 색, 글자 색, 표시 이름). 색만으로 구분하지 않게 이름을 늘 같이 쓴다
    'COMPLETE': ('#0aac23', '#3ccf55', '완료'),
    'FAILED': ('#dc3c3d', '#f06b6c', '실패'),
    'TIMEOUT': ('#fbb315', '#fbc54a', '시간 초과'),
}


class Dashboard:
    """결과 대시보드 창 (tkinter + matplotlib, 어두운 화면).
    위: 제목 + 요약 카드 4개(시나리오·완료·최고 정속 견인·평균 잡은 시각), 도구 줄(실행 중이면 진행 막대), 시나리오 표.
    아래: 정속 견인 막대 | 고른 시나리오의 시간별 그래프 (마우스를 올리면 그 시각 값). 맨 아래: 상태 줄."""

    COLORS = {key: bar for key, (bar, _, _) in STATUS.items()}

    def __init__(self, root, results=(), source='', baseline=(), baseline_source=''):
        import tkinter as tk
        from tkinter import ttk
        import matplotlib
        matplotlib.use('TkAgg')
        from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
        from matplotlib.figure import Figure

        _setup_matplotlib_font()
        family = None
        try:
            from sim.run_sim import _apply_korean_font, _ensure_korean_font
            _ensure_korean_font()
            font = _apply_korean_font(root)
            family = font.actual('family') if font is not None else None
        except Exception:   # 글꼴 준비가 안 돼도 창은 연다
            pass
        self.root, self.results, self.source = root, list(results), source
        self.baseline, self.baseline_source = list(baseline), baseline_source   # 비교할 이전 결과 (없으면 빈 목록)
        self._busy = False
        self._hover = None
        t = THEME
        root.title('TetherRescue 결과 대시보드')
        root.geometry('1320x960+40+10')
        root.minsize(1100, 760)
        root.configure(bg=t['page'])
        # WSLg 에서 창이 작업 표시줄에만 뜨고 화면 뒤에 숨는 일이 있어 처음에 잠깐 맨 앞으로 올린다
        root.lift()
        root.attributes('-topmost', True)
        root.after(800, lambda: root.attributes('-topmost', False))
        self._style(ttk, family)

        # ── 제목 ──
        header = tk.Frame(root, bg=t['page'], padx=22, pady=14)
        header.pack(fill='x')
        tk.Label(header, text='●', bg=t['page'], fg=t['accent'], font=self._font(family, 14)).pack(side='left')
        tk.Label(header, text=' TetherRescue', bg=t['page'], fg=t['text'],
                 font=self._font(family, 17, 'bold')).pack(side='left')
        tk.Label(header, text='   잡기 구조 결과 대시보드', bg=t['page'], fg=t['text2'],
                 font=self._font(family, 11)).pack(side='left', pady=(5, 0))
        self.source_text = tk.StringVar(value='')
        tk.Label(header, textvariable=self.source_text, bg=t['page'], fg=t['text2'],
                 font=self._font(family, 9)).pack(side='right', pady=(5, 0))

        # ── 요약 카드 ──
        tiles = tk.Frame(root, bg=t['page'], padx=16)
        tiles.pack(fill='x')
        self._kpis = {}
        for column, (key, label, strip) in enumerate((
                ('count', '시나리오', t['accent']), ('done', '완료', STATUS['COMPLETE'][0]),
                ('best', '최고 정속 견인', t['series2']), ('avg_grab', '평균 잡은 시각', '#9887ef'))):
            tiles.columnconfigure(column, weight=1, uniform='kpi')
            tile = tk.Frame(tiles, bg=t['card'], highlightthickness=1, highlightbackground=t['line'])
            tile.grid(row=0, column=column, sticky='nsew', padx=6)
            tk.Frame(tile, bg=strip, width=4).pack(side='left', fill='y')
            body = tk.Frame(tile, bg=t['card'], padx=16, pady=10)
            body.pack(side='left', fill='both', expand=True)
            tk.Label(body, text=label, bg=t['card'], fg=t['text2'], font=self._font(family, 9)).pack(anchor='w')
            value = tk.StringVar(value='-')
            tk.Label(body, textvariable=value, bg=t['card'], fg=t['text'],
                     font=self._font(family, 20, 'bold')).pack(anchor='w')
            self._kpis[key] = value

        # ── 도구 줄 ──
        bar = ttk.Frame(root, style='Page.TFrame', padding=(22, 14, 22, 8))
        bar.pack(fill='x')
        # 묶음 고르기는 없앰 (2026-12-07 가영): [시나리오 실행] = 기본 묶음 전체 (맵 먼저, 빈 바다 다음)
        self.run_button = ttk.Button(bar, text='시나리오 실행', command=self.run_default)
        self.run_button.pack(side='left')
        ttk.Button(bar, text='결과 열기', command=self.open_file).pack(side='left', padx=(8, 0))
        ttk.Button(bar, text='저장', command=self.save_file).pack(side='left', padx=(8, 0))
        self.compare_text = tk.StringVar(value='')
        self.compare_button = ttk.Button(bar, textvariable=self.compare_text, command=self.toggle_compare)
        self.compare_button.pack(side='left', padx=(8, 0))
        ttk.Button(bar, text='내보내기', command=self.export_dialog).pack(side='left', padx=(8, 0))
        self.progress = ttk.Progressbar(bar, style='Run.Horizontal.TProgressbar', length=220, maximum=1.)

        # ── 표 (카드) ──
        card = tk.Frame(root, bg=t['card'], highlightthickness=1, highlightbackground=t['line'])
        card.pack(fill='x', padx=22)
        columns = ('name', 'map') + tuple(key for key, _ in RunResult.SUMMARY)
        self.table = ttk.Treeview(card, columns=columns, show='headings', height=7, selectmode='browse')
        self.table.heading('name', text='  시나리오', anchor='w')
        self.table.column('name', width=190, anchor='w')
        self.table.heading('map', text='맵')
        self.table.column('map', width=64, anchor='center')
        for key, label in RunResult.SUMMARY:
            self.table.heading(key, text=label)
            self.table.column(key, width=124, anchor='center')   # 비교 중 '1.03 (+0.05 ▲)' 가 들어가게
        self.table.tag_configure('stripe', background=t['stripe'])
        for result, (_, ink, _) in STATUS.items():
            self.table.tag_configure(result, foreground=ink)
        scroll = ttk.Scrollbar(card, orient='vertical', command=self.table.yview)
        self.table.configure(yscrollcommand=scroll.set)
        scroll.pack(side='right', fill='y')
        across = ttk.Scrollbar(card, orient='horizontal', command=self.table.xview)   # 열 합계가 창보다 넓다
        self.table.configure(xscrollcommand=across.set)
        across.pack(side='bottom', fill='x')
        self.table.pack(fill='x', padx=1, pady=1)
        self.table.bind('<<TreeviewSelect>>', lambda _event: self.draw_selected())
        self.detail = tk.StringVar(value='')
        self.detail_label = ttk.Label(root, textvariable=self.detail, style='Detail.TLabel', padding=(24, 8, 24, 4))
        self.detail_label.pack(fill='x')

        # ── 상태 줄 (맨 아래) ──
        self.status = tk.StringVar(value='')
        ttk.Label(root, textvariable=self.status, style='Status.TLabel', padding=(22, 6)).pack(side='bottom', fill='x')

        # ── 그래프 (카드) ──
        chart = tk.Frame(root, bg=t['card'], highlightthickness=1, highlightbackground=t['line'])
        chart.pack(fill='both', expand=True, padx=22, pady=(4, 12))
        self.figure = Figure(figsize=(12, 5.2), dpi=100, facecolor=t['card'])
        self.canvas = FigureCanvasTkAgg(self.figure, master=chart)
        self.canvas.get_tk_widget().configure(bg=t['card'], highlightthickness=0)
        self.canvas.get_tk_widget().pack(fill='both', expand=True, padx=8, pady=8)
        self.canvas.mpl_connect('motion_notify_event', self._on_hover)
        self.canvas.mpl_connect('figure_leave_event', lambda _event: self._hide_hover())
        self.refresh()

    @staticmethod
    def _font(family, size, weight='normal'):
        return (family or 'TkDefaultFont', size, weight)

    def _style(self, ttk, family):
        style = ttk.Style(self.root)
        style.theme_use('clam')
        t = THEME
        style.configure('.', background=t['page'], foreground=t['text'], font=self._font(family, 10),
                        bordercolor=t['line'], troughcolor=t['card'])
        style.configure('Page.TFrame', background=t['page'])
        style.configure('Detail.TLabel', background=t['page'], foreground=t['text2'])
        style.configure('Failure.TLabel', background=t['page'], foreground=STATUS['FAILED'][1])
        style.configure('Status.TLabel', background=t['card'], foreground=t['text2'], font=self._font(family, 9))
        style.configure('TButton', background=t['card'], foreground=t['text'], bordercolor=t['line'],
                        lightcolor=t['card'], darkcolor=t['card'], focuscolor=t['card'], padding=(16, 7))
        style.map('TButton', background=[('disabled', t['page']), ('active', t['stripe'])],
                  foreground=[('disabled', '#5b667a')], bordercolor=[('active', '#3a4a6b')],
                  lightcolor=[('active', t['stripe'])], darkcolor=[('active', t['stripe'])])
        style.configure('Accent.TButton', background=t['accent'], foreground='#ffffff', bordercolor=t['accent'],
                        lightcolor=t['accent'], darkcolor=t['accent'], focuscolor=t['accent'],
                        font=self._font(family, 10, 'bold'), padding=(22, 7))
        style.map('Accent.TButton', background=[('active', t['accent_hover'])],
                  bordercolor=[('active', t['accent_hover'])], lightcolor=[('active', t['accent_hover'])],
                  darkcolor=[('active', t['accent_hover'])], foreground=[('active', '#ffffff')])
        style.configure('Treeview', background=t['card'], fieldbackground=t['card'], foreground=t['text'],
                        rowheight=28, bordercolor=t['card'], lightcolor=t['card'], darkcolor=t['card'], borderwidth=0)
        style.map('Treeview', background=[('selected', t['select'])])
        style.configure('Treeview.Heading', background=t['card'], foreground=t['text2'], relief='flat',
                        bordercolor=t['line'], lightcolor=t['card'], darkcolor=t['card'],
                        font=self._font(family, 9, 'bold'), padding=(6, 9))
        style.map('Treeview.Heading', background=[('active', t['stripe'])])
        style.configure('Vertical.TScrollbar', background=t['line'], troughcolor=t['card'], bordercolor=t['card'],
                        lightcolor=t['line'], darkcolor=t['line'], arrowcolor=t['text2'], gripcount=0)
        style.map('Vertical.TScrollbar', background=[('active', '#3a4a6b')])
        style.configure('Run.Horizontal.TProgressbar', background=t['accent'], troughcolor=t['card'],
                        bordercolor=t['line'], lightcolor=t['accent'], darkcolor=t['accent'], thickness=8)

    # ── 데이터 ──
    def set_results(self, results, source=''):
        self.results, self.source = list(results), source
        self.refresh()

    def set_baseline(self, baseline, source=''):
        """비교할 이전 결과를 정한다 (빈 목록이면 비교 끔)."""
        self.baseline, self.baseline_source = list(baseline), source if baseline else ''
        self.refresh()

    def previous(self, result):
        """result 와 맞는 이전 결과 (비교 중이 아니거나 없으면 None)."""
        if not self.baseline or result is None:
            return None
        index = next((i for i, r in enumerate(self.results) if r is result), None)
        return None if index is None else self._matched[index]

    def _cell(self, result, key):
        old = self.previous(result)
        if key == 'result':
            if old is None or old.result == result.result:
                return result.result
            return f'{result.result} (전 {old.result})'
        return _fmt_change(key, getattr(result, key), None if old is None else getattr(old, key))

    def refresh(self):
        self._matched = match_baseline(self.results, self.baseline) if self.baseline else []
        self.compare_text.set('비교 끄기' if self.baseline else '이전 결과와 비교')
        self.table.delete(*self.table.get_children())
        for index, result in enumerate(self.results):
            values = ((result.spec['name'], MAPS.get(result.spec.get('map', 'test'), '-'))
                      + tuple(self._cell(result, key) for key, _ in RunResult.SUMMARY))
            tags = (result.result,) + (('stripe',) if index % 2 else ())
            self.table.insert('', 'end', iid=str(index), values=values, tags=tags)
        if self.results:
            # 처음 고른 줄은 맵 시나리오 (있으면). 그래프가 빈 바다부터 나오지 않게 (2026-12-07 가영)
            first = next((i for i, r in enumerate(self.results) if r.spec.get('map', 'test') != 'test'), 0)
            self.table.selection_set(str(first))
            self.table.see(str(first))
        self._update_kpis()
        source = os.path.basename(self.source) if self.source else ''
        text = f'결과 파일 {source}' if source else ''
        if self.baseline:
            text += f'   ·   비교 {os.path.basename(self.baseline_source) or "이전 결과"}'
        self.source_text.set(text)
        if not self.results:
            self.status.set('결과 없음 — [시나리오 실행] 또는 [결과 열기]')
        elif self.baseline:
            summary = compare_summary(self.results, self.baseline)
            changed = summary['result_changed']
            self.status.set(f"이전 결과와 비교: {summary['matched']}/{len(self.results)}개 시나리오 맞춤 · "
                            f"정속 견인 빨라짐 {summary['faster']} · 느려짐 {summary['slower']}"
                            + (f" · 결과 바뀜: {', '.join(changed)}" if changed else ' · 결과 바뀐 것 없음')
                            + '   (▲ 좋아짐 ▼ 나빠짐, 그래프 회색 = 이전)')
        else:
            self.status.set(f'{len(self.results)}개 시나리오 · 표에서 고르면 아래 그래프가 바뀜 · '
                            '그래프에 마우스를 올리면 그 시각 값')
        self.draw_selected()

    def _update_kpis(self):
        runs = self.results
        done = sum(r.result == 'COMPLETE' for r in runs)
        speeds = [r.steady_speed for r in runs if r.steady_speed is not None]
        grabs = [r.grab_time for r in runs if r.grab_time is not None]
        self._kpis['count'].set(str(len(runs)) if runs else '-')
        self._kpis['done'].set(f'{done} / {len(runs)}' if runs else '-')
        self._kpis['best'].set(f'{max(speeds):.2f} m/s' if speeds else '-')
        self._kpis['avg_grab'].set(f'{sum(grabs) / len(grabs):.1f} s' if grabs else '-')

    def selected(self):
        chosen = self.table.selection()
        return self.results[int(chosen[0])] if chosen and self.results else None

    # ── 그래프 ──
    def draw_selected(self):
        self.figure.clear()
        self._hover = None
        grid = self.figure.add_gridspec(4, 2, width_ratios=(1, 1.7), hspace=.35, wspace=.22,
                                        left=.14, right=.985, top=.88, bottom=.1)
        self._draw_bars(self.figure.add_subplot(grid[:, 0]))
        result = self.selected()
        if result is None:
            self.detail.set('')
        else:
            text = result.run_spec.describe()
            self.detail.set(text if not result.failure else f'{text}    ⚠ 실패 이유: {result.failure}')
            self.detail_label.configure(style='Failure.TLabel' if result.failure else 'Detail.TLabel')
        if result is not None and result.series.get('time'):
            first = self.figure.add_subplot(grid[0, 1])
            axes = [first] + [self.figure.add_subplot(grid[i, 1], sharex=first) for i in range(1, 4)]
            self._draw_series(result, axes)
        self.canvas.draw_idle()

    @staticmethod
    def _tidy(ax, grid_axis='y'):
        """눈금·축을 옅게: 위·오른쪽 테두리 없애고 옅은 격자 한 방향만."""
        for side in ('top', 'right'):
            ax.spines[side].set_visible(False)
        for side in ('left', 'bottom'):
            ax.spines[side].set_color(THEME['line'])
        ax.set_facecolor(THEME['card'])
        ax.tick_params(colors=THEME['text2'], labelsize=8, length=0, pad=4)
        ax.grid(axis=grid_axis, color=THEME['grid'], linewidth=.8)
        ax.set_axisbelow(True)

    def _title(self, ax, text, sub=None):
        ax.set_title(text, loc='left', fontsize=11, fontweight='bold', color=THEME['text'], pad=14 if sub else 8)
        if sub:
            ax.text(0, 1.01, sub, transform=ax.transAxes, fontsize=8, color=THEME['text2'], va='bottom')

    def _draw_bars(self, ax):
        from sim.world.hold_mission import TOW_SPEED

        self._title(ax, '정속 견인 속도', f'시나리오별 [m/s] · 점선 = 목표 {TOW_SPEED:.1f}')
        if not self.results:
            ax.set_facecolor(THEME['card'])
            ax.text(.5, .5, '결과 없음', ha='center', va='center', transform=ax.transAxes, color=THEME['text2'])
            ax.set_axis_off()
            return
        self._tidy(ax, grid_axis='x')
        ax.spines['bottom'].set_visible(False)
        runs = self.results[::-1]
        chosen = self.selected()
        names = [r.spec['name'] for r in runs]
        speeds = [(r.steady_speed or 0.) for r in runs]
        colors = [self.COLORS.get(r.result, '#9c9c9c') for r in runs]
        alphas = [1. if chosen is None or r is chosen else .55 for r in runs]   # 고른 시나리오를 또렷하게
        for y, (speed, color, alpha) in enumerate(zip(speeds, colors, alphas)):
            ax.barh(y, speed, color=color, alpha=alpha, height=.56, edgecolor=THEME['card'], linewidth=2)
        ax.set_yticks(range(len(runs)), names)
        olds = [getattr(self.previous(r), 'steady_speed', None) for r in runs]
        for y, (speed, old, r) in enumerate(zip(speeds, olds, runs)):
            label = STATUS.get(r.result, ('', '', r.result))[2]
            text = f'  {speed:.2f}  · {label}' if r.steady_speed is not None else f'  {label}'
            # 글자는 막대 끝과 이전 눈금 중 더 오른쪽 뒤에 (눈금이 숫자를 가리지 않게)
            ax.text(max(speed, old or 0.), y, text, va='center', fontsize=8, color=THEME['text2'], zorder=3,
                    bbox=dict(facecolor=THEME['card'], edgecolor='none', pad=1))
        for tick, r in zip(ax.get_yticklabels(), runs):
            tick.set_color(THEME['text'] if r is chosen else THEME['text2'])
            if r is chosen:
                tick.set_fontweight('bold')
        ax.axvline(TOW_SPEED, color=THEME['text2'], linestyle=(0, (4, 3)), linewidth=1, zorder=1)
        if self.baseline:   # 이전 정속 견인 = 흰 세로 눈금 (막대 끝과 비교)
            marks = [(old, y) for y, old in enumerate(olds) if old is not None]
            if marks:
                ax.scatter([m[0] for m in marks], [m[1] for m in marks], marker='|', s=260, linewidths=2.2,
                           color=THEME['text'], zorder=4, label='이전')
                legend = ax.legend(loc='lower right', fontsize=8, frameon=False, handlelength=1)
                for text in legend.get_texts():
                    text.set_color(THEME['text2'])
        ax.set_xlim(0, max(max(speeds), max((o for o in olds if o is not None), default=0.), TOW_SPEED) * 1.45 + .05)
        ax.tick_params(axis='y', labelsize=9)

    SERIES = (('human_speed', '사람', 'm/s'), ('boat_speed', '배', 'm/s'), ('tilt', '기울기', '°'),
              ('head', '머리', 'm'), ('force', '잡기 힘', 'N'))

    def _draw_series(self, result, axes):
        s = result.series
        t = s['time']
        speed, tilt, head, force = axes
        label = STATUS.get(result.result, ('', '', result.result))[2]
        self._title(speed, result.spec['name'], f'{label} · 전체 {result.total_time:.1f} s'
                    + (f' · {result.grab_time:.1f} s 에 잡음 (세로 점선)' if result.grab_time is not None else ''))
        lines = ((speed, s['human_speed'], THEME['series1'], '사람'), (speed, s['boat_speed'], THEME['series2'], '배'),
                 (tilt, s['tilt'], THEME['series1'], None), (head, s['head'], THEME['series1'], None),
                 (force, s['force'], THEME['series1'], None))
        old = self.previous(result)
        if old is not None and old.series.get('time'):   # 이전 기록을 회색 선으로 먼저 (아래에 깔림)
            o = old.series
            for ax, key, name in ((speed, 'human_speed', '이전 사람'), (tilt, 'tilt', None), (head, 'head', None),
                                  (force, 'force', None)):
                ax.plot(o['time'], o[key], color=THEME['text2'], linewidth=1.1, alpha=.7, label=name,
                        linestyle=(0, (3, 2)))
        for ax, values, color, name in lines:
            ax.plot(t, values, color=color, linewidth=1.6, label=name, solid_capstyle='round')
        for ax, values in ((tilt, s['tilt']), (force, s['force'])):   # 크기 값은 아래를 옅게 채움
            ax.fill_between(t, values, 0, color=THEME['series1'], alpha=.12, linewidth=0)
        legend = speed.legend(loc='upper right', fontsize=8, ncol=3, frameon=False, handlelength=1.4)
        for text in legend.get_texts():
            text.set_color(THEME['text'])
        head.axhline(0, color=THEME['text2'], linewidth=.8, linestyle=(0, (2, 2)))
        head.text(1., 0, '수면 ', transform=head.get_yaxis_transform(), fontsize=7, color=THEME['text2'],
                  ha='right', va='bottom')
        for ax, unit in zip(axes, ('속도 m/s', '기울기 °', '머리 m', '잡기 힘 N')):
            self._tidy(ax)
            ax.set_ylabel(unit, fontsize=8, color=THEME['text2'])
            ax.yaxis.set_label_coords(-.075, .5)
            ax.margins(x=0)
            if result.grab_time is not None:
                ax.axvline(result.grab_time, color=THEME['text2'], linestyle=(0, (1, 2)), linewidth=1)
            for lost in result.loss_times:   # 손 놓친 시각
                ax.axvline(lost, color=STATUS['FAILED'][0], linestyle=(0, (1, 2)), linewidth=1)
        for ax in axes[:-1]:
            ax.tick_params(labelbottom=False)
        force.set_xlabel('시간 [s]', fontsize=8, color=THEME['text2'])
        # 마우스 따라가는 세로선 + 값 상자 (처음엔 숨김)
        guides = [ax.axvline(t[0], color=THEME['text'], linewidth=.8, alpha=.6, visible=False) for ax in axes]
        box = speed.text(1., 1.04, '', transform=speed.transAxes, fontsize=8, color=THEME['text'], va='bottom', ha='right',
                         visible=False, zorder=5,
                         bbox=dict(boxstyle='round,pad=.5', facecolor=THEME['page'], edgecolor=THEME['line']))
        self._hover = (result, axes, guides, box)

    def _on_hover(self, event):
        if self._hover is None:
            return
        result, axes, guides, box = self._hover
        if event.inaxes not in axes or event.xdata is None:
            self._hide_hover()
            return
        import bisect

        s = result.series
        i = min(bisect.bisect_left(s['time'], event.xdata), len(s['time']) - 1)
        x = s['time'][i]
        for guide in guides:
            guide.set_xdata([x, x])
            guide.set_visible(True)
        values = '   '.join(f'{name} {s[key][i]:.2f} {unit}' for key, name, unit in self.SERIES)
        box.set_text(f'{x:.1f} s   {values}')
        box.set_visible(True)
        self.canvas.draw_idle()

    def _hide_hover(self):
        if self._hover is None or not self._hover[3].get_visible():
            return
        for guide in self._hover[2]:
            guide.set_visible(False)
        self._hover[3].set_visible(False)
        self.canvas.draw_idle()

    # ── 버튼 ──
    def run_default(self, specs=None):
        """기본 묶음 전체(맵 먼저)를 별도 스레드에서 돌린다 (창은 계속 움직임). 끝나면 저장하고 표를 바꾼다."""
        import threading

        if self._busy:
            return
        specs = DEFAULT_RUNS if specs is None else specs
        self._busy = True
        self.run_button.state(['disabled'])
        self.progress['value'] = 0.
        self.progress.pack(side='left', padx=(16, 0))
        workers = default_workers(len(specs))
        box = {'parts': [0.] * len(specs), 'finished': 0, 'running': {}}
        started = time.monotonic()

        def progress(index, name, sim_time):
            # 여러 시나리오가 동시에 돈다: 시나리오마다 진행 비율을 따로 두고 평균을 낸다
            limit = TIME_LIMIT if specs[index].map == 'test' else MAP_TIME_LIMIT
            box['parts'][index] = max(box['parts'][index], min(sim_time / limit, .95))
            box['running'][index] = name

        def on_done(index, _result):
            box['parts'][index] = 1.
            box['finished'] += 1
            box['running'].pop(index, None)

        def work():
            try:
                results = run_batch(specs, progress=progress, on_done=on_done, workers=workers)
                box['done'] = (results, save_results(results))
            except Exception as error:   # 창에 알리고 계속
                box['error'] = repr(error)

        def poll():
            if box['finished'] or box['running']:
                running = list(box['running'].values())
                now = ', '.join(running[:3]) + (f' 외 {len(running) - 3}개' if len(running) > 3 else '')
                self.status.set(f"실행 중 {box['finished']}/{len(specs)} 완료 · 동시에 {workers}개 · "
                                f"{time.monotonic() - started:.0f} s 지남" + (f' · 지금: {now}' if now else ''))
                self.progress['value'] = sum(box['parts']) / len(specs)
            if 'done' in box or 'error' in box:
                self._busy = False
                self.progress.pack_forget()
                self.run_button.state(['!disabled'])
                if 'error' in box:
                    self.status.set(f'실행 실패: {box["error"]}')
                else:
                    results, path = box['done']
                    self.set_results(results, source=path)
                return
            self.root.after(300, poll)

        threading.Thread(target=work, daemon=True).start()
        poll()

    def open_file(self):
        from tkinter import filedialog

        path = filedialog.askopenfilename(initialdir=RESULTS_DIR if os.path.isdir(RESULTS_DIR) else '.',
                                          filetypes=[('결과 JSON', '*.json')])
        if path:
            self.set_results(load_results(path), source=path)

    def save_file(self):
        if self.results:
            self.status.set(f'저장함: {save_results(self.results)}')

    EXPORT_SIZE = (13., 5.6)   # 내보내는 그래프 크기 [inch] (창 크기와 상관없이 같게)
    EXPORT_DPI = 150

    def export_all(self, folder):
        """folder 안에 '대시보드-날짜-시각' 폴더를 만들고 요약.csv, 시나리오별 그래프 PNG(화면과 같은 모습),
        시간별/ 시나리오별 CSV 를 저장한다. 만든 폴더를 돌려준다."""
        out = os.path.join(folder, '대시보드-' + time.strftime('%Y%m%d-%H%M%S'))
        os.makedirs(os.path.join(out, '시간별'), exist_ok=True)
        export_summary_csv(self.results, os.path.join(out, '요약.csv'), self.baseline)
        chosen = self.table.selection()
        size = self.figure.get_size_inches().copy()
        try:
            self.figure.set_size_inches(*self.EXPORT_SIZE, forward=False)
            for index, result in enumerate(self.results):
                name = f'{index + 1:02d} {safe_filename(result.spec["name"])}'
                self.table.selection_set(str(index))
                self.draw_selected()
                self.figure.savefig(os.path.join(out, name + '.png'), dpi=self.EXPORT_DPI,
                                    facecolor=THEME['card'])
                export_series_csv(result, os.path.join(out, '시간별', name + '.csv'))
        finally:
            self.figure.set_size_inches(*size, forward=False)
            if chosen:
                self.table.selection_set(chosen)
            self.draw_selected()
        return out

    def export_dialog(self):
        """[내보내기]: 폴더를 골라 export_all."""
        if not self.results:
            self.status.set('내보낼 결과가 없습니다 — [시나리오 실행] 또는 [결과 열기]')
            return
        from tkinter import filedialog

        folder = filedialog.askdirectory(title='내보낼 폴더',
                                         initialdir=RESULTS_DIR if os.path.isdir(RESULTS_DIR) else '.')
        if folder:
            self.status.set(f'내보냄: {self.export_all(folder)}  (요약.csv · 그래프 PNG {len(self.results)}개 · 시간별 CSV)')

    def toggle_compare(self):
        """[이전 결과와 비교]: 결과 파일을 골라 지금 결과와 비교 / 비교 중이면 [비교 끄기]."""
        if self.baseline:
            self.set_baseline([])
            return
        from tkinter import filedialog

        path = filedialog.askopenfilename(title='비교할 이전 결과',
                                          initialdir=RESULTS_DIR if os.path.isdir(RESULTS_DIR) else '.',
                                          filetypes=[('결과 JSON', '*.json')])
        if path:
            self.set_baseline(load_results(path), source=path)


def main(argv=None):
    import argparse

    parser = argparse.ArgumentParser(description='잡기 구조 결과 대시보드')
    parser.add_argument('path', nargs='?', help='열 결과 JSON (생략하면 results/dashboard/ 의 가장 최근 파일)')
    parser.add_argument('--run', action='store_true', help='창 없이 기본 시나리오를 돌려 저장만 한다')
    parser.add_argument('--group', choices=tuple(GROUPS), default='전체', help='--run 으로 돌릴 묶음')
    parser.add_argument('--play', type=int, nargs='?', const=0, metavar='N',
                        help='기본 묶음 N번 시나리오 시연 (N 생략 = 0번 월미도 만조, 맵이 먼저)')
    parser.add_argument('--compare', metavar='이전.json', help='이 결과 파일과 비교해서 창을 연다')
    parser.add_argument('--export', metavar='폴더',
                        help='창을 띄우지 않고 결과(생략하면 가장 최근)를 이 폴더에 내보낸다 (요약 CSV·그래프 PNG·시간별 CSV)')
    parser.add_argument('--workers', type=int, metavar='N',
                        help=f'--run 에서 동시에 돌릴 시나리오 수 (생략 = CPU 수 − 1, 최대 {MAX_WORKERS}; 1 = 차례로)')
    parser.add_argument('--play-spec', help=argparse.SUPPRESS)   # RunSpec JSON 으로 빈 바다 재생 화면 열기 (손으로만)
    parser.add_argument('--speed', type=float, default=2., help='시연 배속')
    parser.add_argument('--no-shadow', action='store_true', help='시연 화면 그림자 끔 (화면이 끊길 때)')
    args = parser.parse_args(argv)
    if args.play is not None or args.play_spec:
        os.environ.setdefault('MUJOCO_GL', 'glfw')
        if args.play_spec:
            spec = RunSpec.from_dict(json.loads(args.play_spec))
        else:
            spec = DEFAULT_RUNS[args.play]
        play_scenario(spec, speed=args.speed, no_shadow=args.no_shadow)
        return
    if args.run:
        specs = GROUPS[args.group]

        workers = default_workers(len(specs)) if args.workers is None else max(1, args.workers)
        started = time.monotonic()
        print(f'{len(specs)}개 시나리오, 동시에 {workers}개', flush=True)

        def progress(index, name, sim_time):
            if workers == 1 and sim_time % 10 < .5:   # 차례로 돌 때만 10초마다 한 줄 (동시면 줄이 섞임)
                print(f'[{index + 1}/{len(specs)}] {name}  시뮬 {sim_time:5.1f} s', flush=True)

        def on_done(index, result):
            print(f'  끝 [{index + 1}/{len(specs)}] {result.spec["name"]} {result.result} '
                  f'({time.monotonic() - started:.0f} s 지남)', flush=True)

        results = run_batch(specs, progress=progress, on_done=on_done, workers=workers)
        for r in results:
            print(f"{r.spec['name']:18s} {r.result:8s} 전체 {r.total_time:6.1f} s  견인 평균 {_fmt(r.tow_speed)}·정속 {_fmt(r.steady_speed)} m/s  "
                  f"기울기 {_fmt(r.max_tilt)}°  머리 {_fmt(r.min_head)} m  1단계 {_fmt(r.step_ms)} ms  {r.failure}")
        print(f'저장: {save_results(results)}  (전체 {time.monotonic() - started:.0f} s)')
        return
    import tkinter as tk

    path = args.path or latest_results_path()
    results = load_results(path) if path else []
    baseline = load_results(args.compare) if args.compare else []
    root = tk.Tk()
    if args.export:
        if not results:
            parser.exit(1, '내보낼 결과가 없습니다 (results/dashboard/ 가 비었거나 파일을 못 찾음)\n')
        root.withdraw()   # 창은 띄우지 않고 그림만 그린다
        dashboard = Dashboard(root, results, source=path or '', baseline=baseline, baseline_source=args.compare or '')
        print('내보냄:', dashboard.export_all(args.export))
        root.destroy()
        return
    Dashboard(root, results, source=path or '', baseline=baseline, baseline_source=args.compare or '')
    root.mainloop()


if __name__ == '__main__':
    main()
