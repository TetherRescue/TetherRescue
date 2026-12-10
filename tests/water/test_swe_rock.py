"""하나개 돌섬 둘레 얕은 물 계산 (swe_rock): 상자 밖은 해석식 바다 그대로, 바위 앞에 물이 쌓이고, 값이 유한하다."""
import numpy as np
import pytest

pytest.importorskip('mujoco')

from sim import config
from sim.world.coast_map import REEF_CENTER, hanagae_splash_sea, hanagae_swe_bounds, reef_top


def _run(sea, seconds, xs, ys, start=4.0, dt=0.002, every=10):
    """sea.advance 를 물리처럼 dt 마다 부르며 xs, ys 수위를 모은다."""
    out, times, t = [], [], 0.0
    for k in range(int(seconds / dt)):
        sea.advance(t)
        if k % every == 0 and t > start:
            out.append(np.asarray(sea.eta(xs, ys, t), float))
            times.append(t)
        t += dt
    return np.array(out), np.array(times)


def test_reef_piles_up_waves_in_front_and_leaves_the_sea_outside_alone():
    sea = hanagae_splash_sea()
    plain = hanagae_splash_sea()
    plain.swe = None                                   # 같은 바다, 바위 계산 없음
    x0, x1, y0, y1 = hanagae_swe_bounds()
    front = REEF_CENTER[0] - 4.0                       # 바위 바다 쪽 면 바로 앞
    xs = np.array([x0 - 4.0, front, x1 + 4.0])
    ys = np.zeros(3)
    got, times = _run(sea, 20.0, xs, ys)
    want = np.array([plain.eta(xs, ys, t) for t in times])
    assert np.isfinite(got).all() and np.isfinite(sea.swe.h).all()
    assert np.abs(got[:, [0, 2]] - want[:, [0, 2]]).max() < 1e-9          # 상자 밖은 그대로
    assert np.std(got[:, 1]) > 1.15 * np.std(want[:, 1])                  # 바위 앞에 물이 쌓인다
    assert sea.swe.steps > 0


def test_calm_slider_calms_the_box_and_rock_stays_dry():
    sea = hanagae_splash_sea()
    sea.scaled(0.0)
    xs = np.linspace(*hanagae_swe_bounds()[:2], 9)[1:-1]
    got, _ = _run(sea, 3.0, xs, np.zeros_like(xs), start=1.0)
    surface = config.WaterParams.SURFACE_Z
    dry = reef_top(xs, 0 * xs) > surface
    assert np.abs(got[:, ~dry] - surface).max() < 0.02
    assert sea.swe.wet_fraction() == pytest.approx(0.0, abs=0.01)


def test_bed_is_rock_inside_and_seabed_around():
    sea = hanagae_splash_sea()
    swe = sea.swe
    rock = reef_top(swe.X, swe.Y) > config.WaterParams.SURFACE_Z
    assert rock.any() and not rock[0].any() and not rock[-1].any()       # 바위는 상자 안쪽에만
    assert (swe.b[~rock] <= config.WaterParams.SURFACE_Z).all()


def test_single_point_query_inside_box_matches_array_query():
    # 회귀 (2026-12-10): 항적 효과(wake_fx)처럼 점 하나로 물으면 상자 안에서
    #   'numpy.bool_' object does not support item assignment 로 시뮬이 꺼졌다.
    sea = hanagae_splash_sea()
    _run(sea, 0.5, np.zeros(1), np.zeros(1), start=1.0)
    t = 0.5
    x0, x1, y0, y1 = hanagae_swe_bounds()
    points = [((x0 + x1) / 2, (y0 + y1) / 2),          # 상자 가운데
              (x0 + 1.0, (y0 + y1) / 2)]               # 가장자리 섞는 띠 (해석식 바다도 필요)
    for x, y in points:
        one = sea.eta(x, y, t)
        assert np.shape(one) == ()
        assert float(one) == pytest.approx(sea.eta(np.array([x]), np.array([y]), t)[0], abs=1e-9)
