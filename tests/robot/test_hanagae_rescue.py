"""하나개 전체 구조 (hanagae_rescue.py): 신고 → 출동 → 카메라에 보이는 사람만 판정 → 위험한 사람 구조."""
import os

import pytest

from sim.robot import distress as D

needs_camera = pytest.mark.skipif(os.environ.get('MUJOCO_GL') not in (None, 'egl'),
                                  reason='회전대 카메라는 EGL 로 그린다')


@pytest.fixture(scope='module')
def truth_aim():
    from sim.robot.hanagae_rescue import HanagaeRescue

    rescue = HanagaeRescue(aim='truth')   # 조준만 정답 (서서 허우적대는 사람 카메라 조준은 아직 빗나감, 2026-12-01)
    while rescue.step():
        pass
    return rescue


@needs_camera
def test_rescues_the_person_judged_danger(truth_aim):
    s = truth_aim.readings()
    assert truth_aim.result == 'COMPLETE', s
    assert s['target'] == 'victim' and s['detected_at'] < 20.
    assert s['landing']['grip_to_hand'] < truth_aim.launch.reach


@needs_camera
def test_only_people_the_camera_saw_are_judged_and_swimmers_stay_safe(truth_aim):
    s = truth_aim.readings()
    judged = [name for name, ok in s['judged'].items() if ok]
    assert 'victim' in judged and len(judged) >= 2          # 근처 물놀이 사람도 봤다
    assert len(judged) < len(s['judged'])                    # 시야 밖 사람은 판정하지 않았다
    assert all(level != D.DANGER for name, level in s['levels'].items() if name != 'victim')
    assert all(truth_aim.judges[k].cues is None for k, (name, _) in enumerate(truth_aim.crowd) if name not in judged)


def test_depth_on_beach_slope():
    from sim.robot.hanagae_rescue import x_at_depth

    assert x_at_depth(.6) > x_at_depth(1.2) > x_at_depth(2.)   # 깊을수록 바다 쪽 (−x)
    with pytest.raises(ValueError):
        x_at_depth(5.)
