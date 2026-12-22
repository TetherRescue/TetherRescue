"""자세추정 모델 비교 (sim/robot/pose_compare.py): 상자 짝짓기·지표 계산. 모델·학습은 쓰지 않는다."""
import numpy as np
import pytest

from sim.robot import pose_compare as P


def test_iou():
    m = P.iou([[0, 0, 10, 10]], [[0, 0, 10, 10], [5, 0, 15, 10], [20, 20, 30, 30]])
    assert m[0] == pytest.approx([1., 50 / 150, 0.])


def test_match_is_one_to_one_and_counts_extra_detections():
    truth = [[0, 0, 10, 10], [100, 100, 110, 110]]
    pred = [[1, 1, 10, 10], [0, 0, 9, 10], [50, 50, 60, 60]]
    found, extra = P.match(truth, pred)
    assert found.tolist() == [True, False]
    assert extra == 2          # 같은 사람 두 번째 검출 + 엉뚱한 곳
    found, extra = P.match(np.zeros((0, 4)), pred)
    assert len(found) == 0 and extra == 3
    found, extra = P.match(truth, np.zeros((0, 4)))
    assert found.tolist() == [False, False] and extra == 0


def test_summarize_recall_by_role_and_distance_and_false_alarms():
    rows = [
        dict(image='a.jpg', people=[dict(role='victim', distance=5., box=[0, 0, 10, 10]),
                                    dict(role='bather', distance=30., box=[100, 100, 120, 130])]),
        dict(image='b.jpg', people=[dict(role='victim', distance=40., box=[0, 0, 10, 10]),
                                    dict(role='shore', distance=60., box=[200, 0, 210, 30])]),
        dict(image='c.jpg', people=[]),
        dict(image='d.jpg', people=[]),
    ]
    pred = {'a.jpg': np.array([[0, 0, 10, 10.]]),
            'b.jpg': np.array([[300, 300, 310, 310.]]),
            'c.jpg': np.array([[5, 5, 9, 9.]])}
    s = P.summarize(rows, pred)
    assert s['victim_recall_all'] == .5
    assert s['victim_recall_0-10m'] == 1. and s['victim_recall_25-50m'] == 0.
    assert s['bather_recall_all'] == 0. and s['bather_count_25-50m'] == 1
    assert s['fp_per_image'] == pytest.approx(2 / 4)
    assert s['empty_fp_rate'] == .5
    assert 'shore_recall_all' not in s      # 해변 사람은 검출률에 안 넣는다 (상자 짝짓기·오탐 계산에는 쓴다)
    assert '| 모델 |' in P.markdown([dict(model='m', **s, pose_map50=.1, ms_per_image=30.)])
