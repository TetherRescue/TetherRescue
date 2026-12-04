"""튜브 없는 배(no_tube): 사람이 배를 직접 잡는 구조 시나리오와 맵 조립 (담당: 태수, 2026-12-04).

배 종류는 import 때 TETHER_ROBOT 으로 한 번 정해지므로, no_tube 시험은 하위 프로세스에서 돌린다.
"""
import os
import subprocess
import sys
import textwrap

import numpy as np
import pytest

mujoco = pytest.importorskip('mujoco')

from sim import config
from sim.world.hold_mission import BOAT_GRIP_SITE, GRIP_ABOVE_BOTTOM, BoatHandle, HoldSettings, hold_grasp

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _run_no_tube(code, timeout=900):
    env = dict(os.environ, TETHER_ROBOT='no_tube', PYTHONPATH=ROOT, MUJOCO_GL=os.environ.get('MUJOCO_GL', 'egl'))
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


def test_boat_handle_sits_at_the_stern_mouth_near_the_bottom():
    from sim.robot.robot import Robot
    from sim.world.world import build_world

    world = build_world(parts=[Robot(), BoatHandle()], gravity=0)
    site = world.model.site(BOAT_GRIP_SITE)
    assert site.bodyid[0] == world.model.body(config.Names.BOAT_BODY).id
    hull = config.Hull
    assert site.pos.tolist() == pytest.approx([-hull.LENGTH / 2, 0., -hull.HEIGHT / 2 + GRIP_ABOVE_BOTTOM])


def test_lifebuoy_grasp_keeps_its_rotation_lock():
    """기본 HumanGrasp(구명환)는 그대로: 회전까지 고정(torque scale 1), 고정점 = 구명환 원점."""
    from sim.world.grasp import HumanGrasp
    from sim.world.human import Human
    from sim.world.lifebuoy import Lifebuoy
    from sim.world.world import build_world

    grasp = HumanGrasp()
    world = build_world(parts=[Human(grip_sites=True), Lifebuoy(attached=False, grip_sites=True), grasp], gravity=0)
    data = world.model.eq_data[grasp.eq_id]
    assert grasp.target_body == config.Names.LIFEBUOY_BODY and not grasp.free_rotation
    assert data[10] == 1 and data[:3].tolist() == [0, 0, 0]


def test_boat_grasp_pins_only_the_handle_point():
    """배를 잡으면 손잡이 한 점만 손에 고정 (회전 자유): 고정점 = 손잡이, torque scale 0."""
    from sim.robot.robot import Robot
    from sim.world.human import Human
    from sim.world.world import build_world

    grasp = hold_grasp()
    human = Human(position=(0., 0., config.WaterParams.SURFACE_Z - .03), grip_sites=True)
    world = build_world(parts=[Robot(position=(.8, 0., .1)), human, BoatHandle(), grasp], gravity=0)
    model, data = world.model, world.data
    assert grasp.ring_body == model.body(config.Names.BOAT_BODY).id
    assert model.eq_data[grasp.eq_id, 10] == 0
    mujoco.mj_forward(model, data)
    # 거리와 상관없이 고정점 계산만 확인하려고 잡기 허용 범위를 넓힌다
    grasp.settings = type(grasp.settings)(max_distance=10., max_relative_speed=10., max_relative_angular_speed=10.)
    assert grasp.try_grab(model, data, delivery_ready=True)
    np.testing.assert_allclose(model.eq_data[grasp.eq_id, :3], model.site_pos[grasp.ring_site])
    rotation = data.xmat[grasp.grasp_body].reshape(3, 3)
    np.testing.assert_allclose(data.xpos[grasp.grasp_body] + rotation @ model.eq_data[grasp.eq_id, 3:6],
                               data.site_xpos[grasp.ring_site], atol=1e-9)


def test_no_tube_boat_backs_in_person_grabs_and_is_towed():
    out = _run_no_tube('''
        from sim import config
        from sim.world.hold_mission import build_hold_mission
        assert config.ROBOT_VARIANT == 'no_tube'
        m = build_hold_mission(start=(8., 3.), tow_distance=10.)
        d = m.world.data
        inverted = False
        while d.time < 150 and not m.arrived and not m.failed:
            m.step()
            inverted |= m.robot.inverted
        s = m.readings()
        print(m.arrived, m.failure, round(m.grab_time or -1, 1), round(s['tow_progress'], 2),
              s['held'], inverted, round(m.minimum_observed_clearance, 3))
    ''')
    arrived, failure, grab, progress, held, inverted, clearance = out.split()[-7:]
    assert arrived == 'True' and failure == 'None', out
    assert 0 < float(grab) < 60
    assert float(progress) >= 2. and held == 'True' and inverted == 'False'
    assert float(clearance) >= .03


def test_no_tube_maps_build_without_ring_launcher_or_winch():
    out = _run_no_tube('''
        from sim import config
        from sim.world.coast_map import build_hanagae_world
        from sim.world.hold_mission import BOAT_GRIP_SITE, HoldMission
        from sim.world.launch_mission import LaunchSettings
        from sim.world.view_wolmido import build_wolmido

        world, robot, _water, _human = build_hanagae_world(boat_on_land=True, rescue_kit=LaunchSettings())
        model = world.model
        names = {model.body(i).name for i in range(model.nbody)}
        print('hanagae', config.Names.LIFEBUOY_BODY in names, robot.winch, model.site(BOAT_GRIP_SITE).id >= 0)
        mission, _map = build_wolmido('calm', struggle=True)
        names = {mission.world.model.body(i).name for i in range(mission.world.model.nbody)}
        print('wolmido', type(mission) is HoldMission, config.Names.LIFEBUOY_BODY in names, mission.rope is None)
    ''')
    assert 'hanagae False False True' in out, out
    assert 'wolmido True False True' in out, out
