"""신고자가 알려 준 익수자 위치 (2026-12-28 미현).

익수자를 본 사람이 물가에서 휴대폰을 그쪽으로 겨누고 신고한다. 신고에 담기는 값은 셋이고 모두 조금씩 틀린다:
신고자 자리(휴대폰 GPS), 익수자 방향(나침반), 거리(눈대중). 배는 이 신고만 받는다.
익수자의 실제 좌표는 시뮬레이션이 신고를 만들 때만 쓴다 (sortie.SortieSettings.gps_mode='report').
"""

from dataclasses import dataclass
import math

import numpy as np

_EIGHT_WINDS = ('동', '북동', '북', '북서', '서', '남서', '남', '남동')   # 0° = +x(동), 반시계로 45° 씩


@dataclass(frozen=True)
class ReportSettings:
    """신고 오차. 크기는 모두 1σ 이고 재 본 값이 아니라 가정한 값이다 [시험값]."""
    gps_error: float = 5.0            # 휴대폰 GPS, 동서·남북 각각 [m]
    bearing_error_deg: float = 5.0    # 나침반 + 겨누는 손 [도]
    distance_error: float = 0.2       # 눈대중 거리, 실제 거리에 대한 비율
    distance_bias: float = 0.0        # 거리를 늘 짧게(−)·길게(+) 말하는 버릇, 실제 거리에 대한 비율
    seed: int | None = None           # 오차를 뽑는 난수 번호. None 이면 할 때마다 다른 신고

    def __post_init__(self):
        for name in ('gps_error', 'bearing_error_deg', 'distance_error'):
            if not math.isfinite(getattr(self, name)) or getattr(self, name) < 0:
                raise ValueError(f'{name}은 0 이상 유한한 값이어야 합니다.')
        if not math.isfinite(self.distance_bias) or self.distance_bias <= -1:
            raise ValueError('distance_bias는 -1보다 큰 유한한 값이어야 합니다.')


@dataclass(frozen=True)
class VictimReport:
    caller_xy: tuple    # 신고자 자리 (월드 [m])
    bearing: float      # 익수자 방향 [rad], +x(동) 에서 반시계
    distance: float     # 익수자까지 거리 [m]

    def point_within(self, southwest, northeast):
        """신고가 가리키는 자리 (월드 xy). 범위 밖이면 가리킨 방향은 두고 거리만 고쳐 범위 안으로 옮긴다."""
        caller, step = np.array(self.caller_xy), np.array([math.cos(self.bearing), math.sin(self.bearing)])
        # 가리킨 선이 동서·남북 범위에 들어가는 거리와 나가는 거리
        enter, leave = np.sort((np.array([southwest, northeast]) - caller) / step, axis=0)
        distance = min(max(self.distance, enter.max()), leave.min())
        return np.clip(caller + distance * step, southwest, northeast)   # 선이 범위를 비켜 가면 가까운 끝

    def text(self):
        wind = _EIGHT_WINDS[round(self.bearing / (math.pi / 4)) % 8]
        return f'{wind}쪽 약 {max(round(self.distance, -1), 10):.0f} m'


def make_report(caller_xy, victim_xy, settings):
    """caller_xy 에 선 사람이 victim_xy 의 익수자를 보고 하는 신고 (settings: ReportSettings)."""
    rng = np.random.default_rng(settings.seed)
    caller, offset = np.asarray(caller_xy, float), np.subtract(victim_xy, caller_xy)
    bearing = math.atan2(offset[1], offset[0]) + math.radians(settings.bearing_error_deg) * rng.standard_normal()
    share = 1 + settings.distance_bias + settings.distance_error * rng.standard_normal()
    distance = float(np.linalg.norm(offset)) * max(share, .1)   # 드물게 크게 틀려도 0 이하가 되지 않게
    phone = caller + settings.gps_error * rng.standard_normal(2)
    return VictimReport(caller_xy=(float(phone[0]), float(phone[1])), bearing=bearing, distance=distance)
