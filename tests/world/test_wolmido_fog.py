"""월미도 안개는 보는 곳 기준 (2026-12-22 가영): 화면 가운데(배·사람)는 옅고 그 뒤는 예전처럼 짙다."""
import math
from types import SimpleNamespace

import pytest

from sim.world.weather_wolmido import WolmidoWeather


def _cover(layers, distance):
    """distance [m] 앞에 있는 막들이 덮는 정도 0~1."""
    clear = 1.
    for d, alpha in layers:
        if d < distance:
            clear *= 1 - alpha
    return 1 - clear


@pytest.mark.parametrize('name, most', [('fog', .35), ('rain', .2)])
def test_fog_is_thin_at_what_the_camera_looks_at(name, most):
    sky = WolmidoWeather(name)
    visibility = sky.setting['visibility']
    for distance in (16., 72., 150.):
        layers = sky.fog_layers(SimpleNamespace(distance=distance))
        assert _cover(layers, distance) < most                                   # 보는 곳은 보인다
        assert _cover(layers, distance + visibility) > .9                        # 그 뒤 가시거리 너머는 덮인다


def test_close_camera_starts_fog_at_fog_near():
    sky = WolmidoWeather('fog')
    layers = sky.fog_layers(SimpleNamespace(distance=2.))
    assert layers[0][0] == pytest.approx(sky.FOG_NEAR)
    assert WolmidoWeather('clear').fog_layers(SimpleNamespace(distance=72.)) == []
