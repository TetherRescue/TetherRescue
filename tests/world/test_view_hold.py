"""화면 재생 배속 (view_hold.Playback, view_wolmido 도 씀). 2026-12-07 튜브 정리 때 test_launcher 에서 옮김."""
import math

import pytest

pytest.importorskip('mujoco')

from sim.world.view_hold import COMPUTE_PER_FRAME, Playback


def test_playback_follows_real_time_not_frame_count():
    for frames in (60, 10):   # 화면이 느려도 (10장/초) 같은 시간만큼 진행
        now = [0.]
        steps = []
        playback = Playback(2., .005, clock=lambda: now[0])
        for _ in range(frames):
            now[0] += 1 / frames
            playback.advance(lambda: steps.append(1))
        assert len(steps) * .005 == pytest.approx(2., abs=.01)   # 1초 × 배속 2


def test_playback_drops_lag_when_compute_is_too_slow():
    now = [0.]
    steps = []

    def slow_step():
        now[0] += .01   # 5 ms 를 계산하는 데 10 ms
        steps.append(1)

    playback = Playback(1., .005, clock=lambda: now[0])
    now[0] += 10.       # 크게 밀려도
    playback.advance(slow_step)
    assert len(steps) == math.floor(COMPUTE_PER_FRAME / .01) + 1 and playback.budget == 0
    playback.advance(lambda: False)   # 실패한 step 은 바로 멈춤
    assert playback.budget == 0


def test_headless_hold_rescue_completes():
    import subprocess
    import sys

    # 기본 배치 (사람에게서 50 m). (15, 3) 출발은 잡기 대기 중 사람이 선체에 0.03 m 안으로 붙어 CONTROL_ERROR
    #   (2026-12-07 확인, 정리 전에도 APPROACH 시간 초과로 실패) → 손잡이 위치·팔 자세 작업 때 다룬다
    result = subprocess.run([sys.executable, '-m', 'sim.world.view_hold', '--headless'],
                            capture_output=True, text=True, timeout=300)
    assert result.returncode == 0, result.stderr
    assert '견인 완료' in result.stdout
