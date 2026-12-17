"""튜브 없는 배: 사람이 배를 직접 잡는 구조 시나리오와 맵 조립 (담당: 태수, 2026-12-04).

긴 시나리오는 하위 프로세스에서 돌린다 (예전엔 배 종류 TETHER_ROBOT 을 고르려고 그랬다. 2026-12-07 배 종류 선택은 뺐다).
"""
import os
import subprocess
import sys
import textwrap

import numpy as np
import pytest

mujoco = pytest.importorskip('mujoco')

from sim import config
from sim.world.hold_mission import BOAT_GRIP_SITE, HOLD_GRIP_B, BoatHandle, HoldGrip, HoldSettings, hold_grasp

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _run_no_tube(code, timeout=900):
    env = dict(os.environ, PYTHONPATH=ROOT, MUJOCO_GL=os.environ.get('MUJOCO_GL', 'egl'))
    result = subprocess.run([sys.executable, '-c', textwrap.dedent(code)], cwd=ROOT, env=env,
                            capture_output=True, text=True, timeout=timeout)
    assert result.returncode == 0, result.stdout + result.stderr
    return result.stdout


def test_settings_reject_a_stop_point_out_of_reach():
    with pytest.raises(ValueError):
        HoldSettings(standoff=.5, reach=.45)
    with pytest.raises(ValueError):
        HoldSettings(staging=.2, standoff=.3)
    with pytest.raises(ValueError):
        HoldSettings(tow_max_force=0.)
    with pytest.raises(ValueError):
        HoldSettings(after_grab='sit')


def test_boat_handle_sits_at_the_slot_front_centre():
    """2026-12-07: 손잡이는 홈 앞끝 벽에서 7 cm 튀어나온 가운데, 선체 높이 가운데."""
    from sim.robot.robot import Robot
    from sim.world.world import build_world

    world = build_world(parts=[Robot(), BoatHandle()], gravity=0)
    site = world.model.site(BOAT_GRIP_SITE)
    assert site.bodyid[0] == world.model.body(config.Names.BOAT_BODY).id
    hull = config.Hull
    assert site.pos.tolist() == pytest.approx([-hull.LENGTH / 2 + hull.SLOT_DEPTH - .07, 0., 0.])


def test_hold_grip_moves_only_the_person_catch_point():
    """HoldGrip: 사람 잡는 점은 앞으로 뻗은 두 손 (HOLD_GRIP_B), 배 잡는 점은 손잡이 그대로 (2026-12-07)."""
    from sim.robot.robot import Robot
    from sim.world.human import Human
    from sim.world.world import build_world

    kit_grasp = hold_grasp()
    human = Human(position=(-3., 0., config.WaterParams.SURFACE_Z - .03), grip_sites=True)
    world = build_world(parts=[Robot(), human, BoatHandle(), kit_grasp, HoldGrip(kit_grasp.hand_name)], gravity=0)
    model = world.model
    np.testing.assert_allclose(model.site_pos[kit_grasp.target_site], config.Hull.GRIP_POINT_B)
    np.testing.assert_allclose(model.site_pos[kit_grasp.hand_site], HOLD_GRIP_B)


def test_boat_grasp_pins_only_the_handle_point():
    """배를 잡으면 손잡이 한 점만 손에 고정 (회전 자유): 고정점 = 손잡이, torque scale 0."""
    from sim.robot.robot import Robot
    from sim.world.human import Human
    from sim.world.world import build_world

    grasp = hold_grasp()
    human = Human(position=(0., 0., config.WaterParams.SURFACE_Z - .03), grip_sites=True)
    world = build_world(parts=[Robot(position=(.8, 0., .1)), human, BoatHandle(), grasp], gravity=0)
    model, data = world.model, world.data
    assert grasp.target_body_id == model.body(config.Names.BOAT_BODY).id
    assert model.eq_data[grasp.eq_id, 10] == 0
    mujoco.mj_forward(model, data)
    # 거리와 상관없이 고정점 계산만 확인하려고 잡기 허용 범위를 넓힌다
    grasp.settings = type(grasp.settings)(max_distance=10., max_relative_speed=10., max_relative_angular_speed=10.)
    assert grasp.try_grab(model, data, delivery_ready=True)
    np.testing.assert_allclose(model.eq_data[grasp.eq_id, :3], model.site_pos[grasp.target_site])
    rotation = data.xmat[grasp.grasp_body].reshape(3, 3)
    np.testing.assert_allclose(data.xpos[grasp.grasp_body] + rotation @ model.eq_data[grasp.eq_id, 3:6],
                               data.site_xpos[grasp.target_site], atol=1e-9)


@pytest.mark.parametrize('start', [(8., 3.), (15., 3.)])
def test_no_tube_boat_backs_in_person_grabs_and_is_towed(start):
    """(15, 3) 은 2026-12-07 전까지 잡기 대기 중 사람이 선체에 닿아 CONTROL_ERROR 로 끝나던 출발점."""
    out = _run_no_tube(f'''
        import math
        import numpy as np
        from sim import config
        from sim.world.hold_mission import build_hold_mission
        m = build_hold_mission(start={start}, tow_distance=10.)
        d = m.world.data
        inverted = False
        face_up, head = [], []
        while d.time < 150 and not m.arrived and not m.failed:
            m.step()
            inverted |= m.robot.inverted
            if m.grab_time is not None and d.time > m.grab_time + 6:
                rotation = d.xmat[m.human_body].reshape(3, 3)
                toward = d.site_xpos[m.grasp.target_site][:2] - d.xpos[m.human_body][:2]
                face_up.append(float(rotation[:2, 2] @ toward / np.linalg.norm(toward)))   # 얼굴이 배 쪽인 정도
                head.append((d.xpos[m.human_body] + rotation @ np.array(config.Human.HEAD_POS_B))[2])
        s = m.readings()
        print(m.arrived, m.failure, round(m.grab_time or -1, 1), round(s['tow_progress'], 2),
              s['held'], inverted, round(m.minimum_observed_clearance, 3),
              round(float(np.min(face_up)), 2), round(float(np.min(head)) - config.WaterParams.SURFACE_Z, 3))
    ''')
    arrived, failure, grab, progress, held, inverted, clearance, face_up, head = out.split()[-9:]
    assert arrived == 'True' and failure == 'None', out
    assert 0 < float(grab) < 60
    assert float(progress) >= 2. and held == 'True' and inverted == 'False'
    assert float(clearance) >= .03
    # 잡은 뒤 배를 본 채 60° 엎드려 끌려온다 (기본 after_grab 'prone'): 얼굴이 배 쪽, 머리 중심이 물 밖
    #   (2026-12-07 동경 측정, 홈 안까지 헤엄쳐 와 잡기: 얼굴이 배 쪽인 정도 최저 0.62, 머리 최저 0.28 m)
    assert float(face_up) > .3 and float(head) > .15, out


def test_bent_arm_grab_only_when_the_handle_is_between_torso_and_hand():
    """손끝이 손잡이를 지나쳤어도 몸이 홈 쪽에 있으면 팔을 굽혀 잡는다. 뱃머리 쪽 사람·먼 손끝·옆은 안 된다 (2026-12-11)."""
    from sim.world.hold_mission import build_hold_mission

    m = build_hold_mission(start=(8., 3.))
    data = m.world.data
    mujoco.mj_forward(m.world.model, data)
    boat = m.robot.body_id
    rotation = data.xmat[boat].reshape(3, 3).copy()
    handle = np.asarray(config.Hull.GRIP_POINT_B)

    def passed(hand, torso):
        """배 좌표로 손끝·몸통을 손잡이에서 hand·torso 만큼 떨어진 자리에 두었을 때."""
        m.grip_point_b = lambda: handle + hand
        data.xpos[m.human_body] = data.xpos[boat] + rotation @ (handle + torso)
        return m.past_handle()

    assert passed([.25, .05, .1], [-.5, -.05, -.2])          # 파도 1 m 에서 못 잡던 자리
    assert not passed([-.1, 0., 0.], [-.6, 0., -.2])         # 아직 손잡이 뒤 (in_slot 이 본다)
    assert not passed([m.hold.bent_arm_reach + .05, 0., 0.], [-.4, 0., -.2])   # 너무 지나침
    assert not passed([.25, 0., 0.], [.8, 0., -.2])          # 뱃머리 쪽에서 선체 너머로
    assert not passed([.1, .3, 0.], [-.5, .3, -.2])          # 옆으로 벗어남
    assert m.grasp.settings.max_distance >= m.hold.bent_arm_reach


def test_grab_only_inside_the_slot_near_the_handle():
    """잡는 점이 홈 안 손잡이 가까이일 때만 잡는다. 홈 입구 뒤·옆·뱃머리 앞이면 가까워도 잡지 않는다."""
    from sim.world.hold_mission import build_hold_mission, entrance_point_b

    m = build_hold_mission(start=(8., 3.))
    model, data = m.world.model, m.world.data
    boat = m.robot.body_id
    mujoco.mj_forward(model, data)
    rotation = data.xmat[boat].reshape(3, 3)
    hand = data.site_xpos[m.grasp.hand_site].copy()

    def place_boat(point_b):
        """배 몸체 좌표 point_b 가 지금 사람 잡는 점에 오도록 배를 옮긴다."""
        adr = m.robot.qpos_adr
        data.qpos[adr:adr + 3] += hand - (data.xpos[boat] + rotation @ np.asarray(point_b))
        mujoco.mj_forward(model, data)

    handle = np.asarray(config.Hull.GRIP_POINT_B)
    place_boat(handle + [-.1, 0., 0.])       # 손잡이 바로 뒤 (홈 안)
    assert m.in_slot()
    place_boat(entrance_point_b() + [-.3, 0., 0.])   # 홈 입구 0.3 m 뒤: 아직 손이 손잡이에 안 닿음
    assert not m.in_slot()
    place_boat(handle + [-.1, .3, 0.])       # 옆으로 벗어남
    assert not m.in_slot()
    place_boat(handle + [.3, 0., 0.])        # 손잡이 앞 (선체 너머)
    assert not m.in_slot()
    # 홈 통로 (잡기 대기 중 홈 벽에 닿아도 멈추지 않는 자리, 2026-12-09): 입구 0.3 m 뒤·손잡이 바로 뒤는 안,
    #   옆으로 0.5 m·입구 1 m 뒤·손잡이 앞은 밖
    place_boat(entrance_point_b() + [-.3, 0., 0.])
    assert m.in_slot_corridor()
    place_boat(handle + [-.1, 0., 0.])
    assert m.in_slot_corridor()
    for point in (entrance_point_b() + [-.3, .5, 0.], entrance_point_b() + [-1., 0., 0.], handle + [.3, 0., 0.]):
        place_boat(point)
        assert not m.in_slot_corridor()


def test_no_tube_maps_build_without_ring_launcher_or_winch():
    out = _run_no_tube('''
        from sim import config
        from sim.world.coast_map import build_hanagae_world
        from sim.world.hold_mission import BOAT_GRIP_SITE, HoldMission
        from sim.world.view_wolmido import build_wolmido

        world, robot, _water, _human = build_hanagae_world(boat_on_land=True, rescue=True)
        model = world.model
        names = {model.body(i).name for i in range(model.nbody)}
        print('hanagae', config.Names.LIFEBUOY_BODY in names, hasattr(robot, 'winch'), model.site(BOAT_GRIP_SITE).id >= 0)
        mission, _map = build_wolmido('calm', struggle=True)
        names = {mission.world.model.body(i).name for i in range(mission.world.model.nbody)}
        print('wolmido', type(mission) is HoldMission, config.Names.LIFEBUOY_BODY in names, mission.rope is None)
    ''')
    assert 'hanagae False False True' in out, out
    assert 'wolmido True False True' in out, out
