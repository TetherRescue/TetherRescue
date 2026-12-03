"""반사 바다(Sea)가 기존 사인파와 맞고, 벽·그늘·배율이 따로 동작하는지."""
import numpy as np
import pytest

from sim import config
from sim.water.sea import Sea
from sim.water.water import wave_height


def test_still_sea_is_flat_and_team_matches_wave_height():
    still = Sea('team').scaled(0)
    assert float(still.eta(3.0, -1.0, 1.5)) == 0.0
    sea = Sea('team')
    x = np.linspace(-4.0, 4.0, 5)
    y = np.linspace(-2.0, 2.0, 4)
    got = sea.eta(x[:, None], y[None, :], 1.7)
    assert got.shape == (5, 4)
    for i, px in enumerate(x):
        for j, py in enumerate(y):
            assert got[i, j] == pytest.approx(wave_height(px, py, 1.7, config.WaterParams.WAVES_DEFAULT))
    assert wave_height(1.2, -0.4, 0.8, sea) == pytest.approx(float(sea.eta(1.2, -0.4, 0.8)))


def test_wall_raises_the_crest_and_shadow_lowers_the_lee():
    open_sea = Sea('regular')
    walled = Sea('regular')
    walled.add_wall((0.0, 0.0), (-1.0, 0.0), 0.8)
    times = np.linspace(0.0, 6.0, 120)
    open_crest = max(abs(float(open_sea.eta(-0.05, 0.0, t))) for t in times)
    wall_crest = max(abs(float(walled.eta(-0.05, 0.0, t))) for t in times)
    assert wall_crest > open_crest

    shaded = Sea('regular')
    shaded.add_shadow((0.0, 0.0), 0.0, 0.5, 0.5)
    ahead = max(abs(float(shaded.eta(-3.0, 0.0, t))) for t in times)
    behind = max(abs(float(shaded.eta(2.0, 0.0, t))) for t in times)
    assert behind < ahead


def test_scale_replaces_instead_of_stacking():
    sea = Sea('three')
    sea.scaled(2)
    sea.scaled(2)
    assert float(np.max(np.abs(sea.groups[0][1]))) == pytest.approx(0.4)
    sea.scaled(1)
    assert float(np.max(np.abs(sea.groups[0][1]))) == pytest.approx(0.2)


def test_wave_height_ignores_objects_that_only_look_like_a_sea():
    class _Fake:
        def eta(self, x, y, t):
            raise AssertionError('Sea 가 아니면 eta 를 쓰면 안 됩니다.')

        def __iter__(self):
            yield (0.1, 8.0, 0.0, 0.0)

    assert wave_height(0.0, 0.0, 0.0, _Fake()) == pytest.approx(
        wave_height(0.0, 0.0, 0.0, ((0.1, 8.0, 0.0, 0.0),)))


def test_large_grid_cache_stays_bounded_and_still_hits():
    """매 스텝 자리가 바뀌는 큰 점 묶음(부력 복셀)이 캐시를 끝없이 늘리지 않는다 (2026-12-01 하나개 메모리 누수)."""
    from sim.water.sea import STATIC_CACHE_MAX

    sea = Sea('team')
    base = np.linspace(-5.0, 5.0, 2000)
    for step in range(STATIC_CACHE_MAX * 5):          # 배가 움직이듯 매번 다른 자리
        sea.eta(base + 0.01 * step, base, 0.1 * step)
    assert 0 < len(sea._cache) <= STATIC_CACHE_MAX * len(sea.groups)
    fixed = np.linspace(-3.0, 3.0, 1500)              # 화면 수면처럼 같은 격자 되풀이 → 캐시를 그대로 쓴다
    first = sea.eta(fixed, fixed, 0.0)
    kept = dict(sea._cache)
    again = sea.eta(fixed, fixed, 0.0)
    assert np.array_equal(first, again) and sea._cache.keys() == kept.keys()


def test_irregular_sea_remembers_its_significant_height():
    sea = Sea('irregular', hs=1.2, tp=4.0, n=16, seed=3)
    assert sea.hs == pytest.approx(1.2)
    assert 4 * np.sqrt(0.5 * np.sum(sea.groups[0][1] ** 2)) == pytest.approx(1.2)
    assert Sea('three').hs is None


def _shore_sea(cls):
    sea = cls('irregular', hs=1.0, tp=4.0, n=16, seed=1004)
    sea.add_shore((-3.0, 0.0), (-1.0, 0.0), 0.1)
    sea.add_wall((-3.0, 0.0), (-1.0, 0.0), 0.3, name='beach')
    sea.add_wall((-40.0, 0.0), (-1.0, 0.0), 0.8, half_len=2.0, name='rock', shadowed=False)
    sea.add_shadow((-38.0, 0.0), 0.0, 2.0, 2.0)
    return sea


def test_fast_sea_matches_sea_after_scaling_and_reuse():
    """진폭 격자·재사용은 속도만 바꾼다. 배율을 바꿔도 (해안 감쇠는 파고에 따라 달라도) 값이 같다."""
    from sim.water.sea import FastSea

    fast = _shore_sea(FastSea).set_amp_grid(-80.0, 5.0, -30.0, 30.0)
    exact = _shore_sea(Sea)
    rng = np.random.default_rng(0)
    x, y = rng.uniform(-79.0, 4.0, 1300), rng.uniform(-29.0, 29.0, 1300)
    outside_rock = np.hypot(x + 38.0, y) > 6.0     # 바위 둘레 반사 창·그늘 가장자리는 0.5 m 격자로 몇 cm 어긋남
    for factor in (1.0, 0.3, 1.5):
        fast.scaled(factor)
        exact.scaled(factor)
        for t in (2.0, 2.005):                       # 두 번째는 재사용(5 ms 뒤 같은 점)
            got, want = fast.eta(x, y, t), exact.eta(x, y, t)
            assert np.abs(got - want)[outside_rock].max() < 0.01
            assert np.percentile(np.abs(got - want)[outside_rock], 99) < 0.002
        assert np.abs(fast.rise(x, y, 2.0) - exact.rise(x, y, 2.0))[outside_rock].max() < 0.02
    fast.scaled(0.0)
    assert np.abs(fast.eta(x, y, 3.0)).max() == 0.0


def test_shore_damps_waves_near_the_waterline():
    sea = _shore_sea(Sea)
    times = np.linspace(0.0, 60.0, 400)

    def spread(x):
        return np.std([float(sea.eta(x, 20.0, t)) for t in times])

    assert spread(-5.0) < 0.85 * spread(-60.0)
