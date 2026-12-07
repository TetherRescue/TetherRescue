"""구명환 발사대 탄도 계산. 발사 구조(launch_mission)는 2026-12-07 튜브 정리 때 뺐다 → 발사대 자체는 2-4 단계에서 지운다."""
import math

import pytest

from sim import config
from sim.robot.launcher import ballistic_speed


def test_ballistic_speed_by_hand():
    # 같은 높이로 45° 면 R = v²/g → v = √(g·R). 2 m 면 √(9.81·2) ≈ 4.43 m/s
    assert ballistic_speed(2.0, 0.0, math.radians(45)) == pytest.approx(math.sqrt(config.Physics.GRAVITY * 2.0))
    # 닿을 수 없는 높이면 에러 (35° 로 1 m 앞, 1 m 위)
    with pytest.raises(ValueError):
        ballistic_speed(1.0, 1.0, math.radians(35))
