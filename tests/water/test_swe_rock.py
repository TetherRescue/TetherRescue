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
