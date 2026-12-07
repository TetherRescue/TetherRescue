"""사람 손으로 배 손잡이 잡기·놓기 (HumanGrasp). 무중력·물 없음.

2026-12-07 튜브 정리: 예전 구명환 장면(GraspDemo)을 배 손잡이로 바꿨다. 배는 사람 바깥쪽(손 쪽)을 향하게 돌려
손잡이(선미 홈 입구)를 손 바로 옆에 둔다 → 팔이 선체와 겹치지 않는다.
"""
import math

import numpy as np
import pytest

mujoco = pytest.importorskip('mujoco')

from sim import config
from sim.frames import body_velocity_w
from sim.world.grasp import GraspSettings, HumanGrasp
from sim.world.world import advance_world


def _scene(hand='left', offset=.02, settings=None):
    """무중력: 누운 사람 + 손 옆에 손잡이가 오게 둔 배. 반환 (world, robot, human, grasp)."""
    from sim.robot.robot import Robot
    from sim.world.hold_mission import BoatHandle, hold_grasp
    from sim.world.human import Human
    from sim.world.world import build_world

    side = 1. if hand == 'left' else -1.
    robot = Robot(position=(0., 3. * side, 0.), yaw=side * math.pi / 2)   # 앞 = 사람 바깥쪽
    human = Human(position=(0., 0., 0.), grip_sites=True)
    grasp = hold_grasp(hand=hand)
    if settings is not None:
        grasp.settings = settings
    world = build_world(parts=[robot, human, BoatHandle(), grasp], gravity=0)
    model, data = world.model, world.data
    mujoco.mj_forward(model, data)
    address = model.jnt_qposadr[robot.joint_id]
    data.qpos[address:address + 3] += (data.site_xpos[grasp.hand_site] + (0., offset * side, 0.)
                                       - data.site_xpos[grasp.target_site])
    mujoco.mj_forward(model, data)
    return world, robot, human, grasp


def test_starts_independent_and_not_held():
    world, robot, human, grasp = _scene()
    model, data = world.model, world.data
    assert model.body_parentid[robot.body_id] == 0 and model.body_parentid[human.body_id] == 0
    assert grasp.target_body_id == robot.body_id and grasp.free_rotation
    assert not grasp.is_held(data) and model.neq == 1
    assert grasp.metrics(model, data)['distance'] == pytest.approx(.02, abs=1e-9)


@pytest.mark.parametrize('condition', ['no_signal', 'far', 'fast', 'spinning', 'nonfinite'])
def test_grab_rejects_invalid_delivery_conditions(condition):
    world, robot, _, grasp = _scene()
    model, data = world.model, world.data
    qadr, dof = model.jnt_qposadr[robot.joint_id], model.jnt_dofadr[robot.joint_id]
    if condition == 'far':
        data.qpos[qadr + 1] += 1.
    elif condition == 'fast':
        data.qvel[dof] = 1.
    elif condition == 'spinning':
        # 손잡이 둘레로 빠르게 돈다: 손잡이 선속도는 0, 회전만 빠름 (몸 좌표 각속도, 원점 → 손잡이 축)
        offset = model.site_pos[grasp.target_site] - model.body_ipos[robot.body_id]
        data.qvel[dof + 3:dof + 6] = 2 * offset / np.linalg.norm(offset)
    mujoco.mj_forward(model, data)
    if condition == 'nonfinite':
        data.qvel[dof] = float('nan')
    assert not grasp.try_grab(model, data, delivery_ready=condition != 'no_signal')
    assert not grasp.is_held(data)


def test_grab_captures_current_pose_without_teleport_or_velocity_reset():
    world, _, _, grasp = _scene()
    model, data = world.model, world.data
    data.qvel[:] = .001
    mujoco.mj_forward(model, data)
    qpos, qvel, time = data.qpos.copy(), data.qvel.copy(), data.time
    assert grasp.try_grab(model, data, delivery_ready=True)
    np.testing.assert_array_equal(data.qpos, qpos)
    np.testing.assert_array_equal(data.qvel, qvel)
    assert data.time == time
    mujoco.mj_forward(model, data)
    rows = data.efc_type == int(mujoco.mjtConstraint.mjCNSTR_EQUALITY)
    np.testing.assert_allclose(data.efc_pos[rows][:3], 0, atol=1e-10)   # 잡는 순간 자리 그대로 (위치만 고정)
    # 중복 전달 신호로 제약이 중복 생성되지 않는다
    assert grasp.try_grab(model, data, delivery_ready=True)
    assert model.neq == 1


@pytest.mark.parametrize('grab', [True, False])
def test_boat_pulls_human_only_after_grabbing(grab):
    world, robot, human, grasp = _scene()
    model, data = world.model, world.data
    if grab:
        assert grasp.try_grab(model, data, delivery_ready=True)
    robot.set_command(.5)     # 배가 +y (사람 바깥쪽) 으로 간다 (물 없음 → 흡입구는 늘 물속으로 본다)
    start = data.xpos[human.body_id].copy()
    for _ in range(500):
        advance_world(world)
    moved = data.xpos[human.body_id, 1] - start[1]
    if grab:
        assert moved > .1 and grasp.is_held(data)
    else:
        assert abs(moved) < 1e-9 and not grasp.is_held(data)
    assert not data.warning.number.any()


def test_releasing_preserves_momentum_and_removes_the_pull():
    world, robot, human, grasp = _scene()
    model, data = world.model, world.data
    assert grasp.try_grab(model, data, delivery_ready=True)
    robot.set_command(.5)
    for _ in range(500):
        advance_world(world)
    qpos, qvel = data.qpos.copy(), data.qvel.copy()
    assert grasp.release(model, data)
    np.testing.assert_array_equal(data.qpos, qpos)
    np.testing.assert_array_equal(data.qvel, qvel)
    velocity, _ = body_velocity_w(model, data, human.body_id)
    assert np.linalg.norm(velocity) > .05
    mujoco.mj_subtreeVel(model, data)
    com_velocity = data.subtree_linvel[human.body_id].copy()
    robot.set_command(1.)          # 놓은 뒤에는 배가 세게 가도 사람 속도는 그대로
    for _ in range(200):
        advance_world(world)
    # 놓은 뒤 사람에게 걸리는 힘은 없다 (접촉·제약·외력 0). 무게중심 속도는 도는 몸의 적분 오차만큼만 바뀐다:
    #   2026-12-07 손잡이가 홈 앞끝으로 들어가 잡힌 동안 더 빨리 돌게 되어 2.5e-4 m/s / 0.4 초 (전에는 3.5e-6).
    #   아직 잡혀 있으면 배 추력 때문에 이보다 훨씬 크게(0.1 m/s 이상) 바뀐다
    mujoco.mj_subtreeVel(model, data)
    np.testing.assert_allclose(data.subtree_linvel[human.body_id], com_velocity, atol=1e-3)
    assert not grasp.is_held(data)


def test_right_hand_can_grab():
    world, _, _, grasp = _scene(hand='right')
    assert grasp.hand_name == config.Names.HUMAN_GRIP_R_SITE
    assert grasp.try_grab(world.model, world.data, delivery_ready=True)
    assert grasp.is_held(world.data)


def test_reset_releases_constraint_and_restores_its_reference():
    world, _, _, grasp = _scene()
    model, data = world.model, world.data
    reference = model.eq_data.copy()
    assert grasp.try_grab(model, data, delivery_ready=True)
    assert not np.array_equal(model.eq_data, reference)
    mujoco.mj_resetData(model, data)
    grasp.reset(model, data)
    assert not grasp.is_held(data)
    np.testing.assert_array_equal(model.eq_data, reference)


@pytest.mark.parametrize('options', [dict(max_distance=0), dict(max_relative_speed=-1),
                                     dict(max_relative_angular_speed=float('nan'))])
def test_invalid_grasp_settings_fail(options):
    with pytest.raises(ValueError):
        GraspSettings(**options)


def test_grasp_requires_target_and_explicit_sites():
    from sim.robot.robot import Robot
    from sim.world.hold_mission import BoatHandle, hold_grasp
    from sim.world.human import Human
    from sim.world.world import build_world

    with pytest.raises(TypeError):
        HumanGrasp()                     # 잡을 몸체·잡는 점을 꼭 줘야 한다 (구명환 기본값 없음)
    with pytest.raises(ValueError):
        HumanGrasp(target_body='', target_site=config.Names.BOAT_GRIP_SITE)
    with pytest.raises(ValueError, match='site'):   # 사람 손 잡기 site 가 없음
        build_world(parts=[Robot(), Human(), BoatHandle(), hold_grasp()])
