"""시험 공통 설정.

2026-12-07 동경: 기본 배를 튜브 없는 배(no_tube)로 바꿨다 (팀 결정: 튜브 있는 배는 빼고 튜브 없는 배로만 견인).
튜브 있는 배를 전제로 한 시험은 담당이 지우거나 고칠 때까지 TETHER_ROBOT=tube 일 때만 돈다.
지우거나 고친 시험은 아래 목록에서도 빼 주세요.
"""
import pytest

from sim import config as sim_config

# 구명환 발사·로프 견인 시험 (튜브 배 전용). 튜브 코드 정리 때 시험과 함께 지운다
TUBE_ONLY = (
    'tests/world/test_map_wolmido.py::test_lifebuoy_starts_on_the_robot_launcher_not_with_the_person',
    'tests/world/test_map_wolmido.py::test_robot_launches_lifebuoy_then_tows_without_touching_terrain',
    'tests/world/test_sortie.py::test_short_range_sortie_launches_ring_and_tows_to_shallow_water',
)
# 튜브 배 치수에 맞춰 판정값을 짠 시험. 물리 문제는 아니고 판정값을 no_tube 기준으로 고쳐야 한다
TUBE_SIZED = {
    # REEF_LENGTH = 5 × 배 길이인데 바위 크기는 고정 → no_tube(배 0.96 m)면 4.8 m 기대, 실제 바위 폭 7.25 m (태수)
    'tests/world/test_coast_map.py::test_coast_map_land_is_on_east_edge_and_victim_is_offshore':
        'REEF_LENGTH 를 배 길이와 떼거나 바위 크기에 맞추기 (태수)',
}


def pytest_collection_modifyitems(items):
    if sim_config.ROBOT_VARIANT == "tube":
        return
    for item in items:
        node = item.nodeid
        if node.startswith(TUBE_ONLY):
            item.add_marker(pytest.mark.skip(reason='튜브 있는 배 전용 (TETHER_ROBOT=tube 에서만, 정리 예정)'))
            continue
        for prefix, todo in TUBE_SIZED.items():
            if node.startswith(prefix):
                item.add_marker(pytest.mark.skip(reason=f'튜브 배 치수 기준 판정값 — no_tube 로 고칠 것: {todo}'))
