"""카메라 관절점 위험 판정. 기준값 근거는 sim/robot/camera_distress.py."""
import numpy as np
import pytest

from sim.robot.camera_distress import DANGER, NORMAL, UNKNOWN, CameraJudge

FOCAL, DEPTH = 670., 10.
PX = FOCAL / DEPTH      # 1 m 가 몇 화소


def watch(seconds=10., head=.05, lean=0., hands=0., swim=0., wrists=True, judge=None, start=0.):
    """물에 뜬 사람을 5 Hz 로 본다. head 물 위 얼굴 높이 [m], lean 1 = 엎드림, hands 손 속도 [m/s], swim 이동 [m/s]."""
    judge = CameraJudge() if judge is None else judge
    for k in range(int(seconds * 5)):
        t = start + k * .2
        joints = np.zeros((17, 3))
        joints[:5] = 300., 100., .9
        joints[5:7] = (300. + 40 * lean, 100. + 20 * (1 - 1.3 * lean), .9)
        if wrists:
            joints[9:11] = 300., 100. + (k % 2) * hands * .2 * PX, .9
        judge.add(t, (280., 80., 320., 100. + head * PX), joints, DEPTH, FOCAL, (0., swim * t), (0., 1.))
    return judge


@pytest.mark.parametrize('kind, expected', [
    (dict(hands=.9), DANGER),                       # 허우적
    (dict(hands=.8, head=.8), NORMAL),              # 얕은 물에서 물장구
    (dict(hands=.1, head=.15), NORMAL),             # 편히 떠 있기
    (dict(hands=.6, lean=1., swim=.7), NORMAL),     # 자유형
    (dict(lean=1.), UNKNOWN),                       # 엎드려 가만히 = 의식이 없을 수 있다
    (dict(wrists=False, head=.15), UNKNOWN),        # 손이 안 보임
    (dict(hands=.9, seconds=2.), UNKNOWN),          # 아직 짧게 봄
])
def test_levels(kind, expected):
    assert watch(**kind).level == expected


def test_danger_stays_when_the_person_goes_quiet():
    judge = watch(hands=.9)
    assert watch(hands=0., judge=judge, start=10.).level == DANGER


def test_danger_is_revoked_only_when_standing_high():
    judge = watch(hands=.9)
    assert watch(hands=.1, head=.8, judge=judge, start=10.).level == NORMAL
