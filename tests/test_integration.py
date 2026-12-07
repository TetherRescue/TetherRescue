"""기본 세계 조립과 배·사람(손으로 배 손잡이를 잡음)의 무중력 힘 전달 시험.

2026-12-07 튜브 정리: 예전엔 배 ↔ 로프 ↔ 구명환 ↔ 사람이었다. 지금은 사람이 배 손잡이를 잡는 weld 하나.
수상 견인은 tests/world/test_hold_mission.py 에서 실행한다.
"""
import numpy as np
import pytest

mujoco = pytest.importorskip('mujoco')

from sim import config
from sim.world.world import advance_world as advance


def test_default_assembly_runs_thousand_steps_without_warning():
    from sim.world.world import build_world

    world = build_world()
    for _ in range(1000):
        advance(world)
        for state in (world.data.qpos, world.data.qvel, world.data.qacc):
            assert np.isfinite(state).all()
        assert not world.data.warning.number.any()
    assert world.data.time == pytest.approx(1000 * world.model.opt.timestep)


def _held_world():
    """무중력: 배(선미가 −x) 뒤에 누운 사람. 손이 배 손잡이를 잡은 상태로 시작."""
    from sim.robot.robot import Robot
    from sim.world.grasp import GraspSettings
    from sim.world.hold_mission import BoatHandle, hold_grasp
    from sim.world.human import Human
    from sim.world.world import build_world

    robot = Robot(position=(.8, 0., .1))
    human = Human(position=(0., 0., config.WaterParams.SURFACE_Z - .03), grip_sites=True)
    grasp = hold_grasp()
    world = build_world(parts=[robot, human, BoatHandle(), grasp], gravity=0)
    mujoco.mj_forward(world.model, world.data)
    # 시작 배치에서 바로 잡게 허용 범위를 넓힌다 (잡는 순간의 상대 위치를 그대로 유지)
    grasp.settings = GraspSettings(max_distance=10., max_relative_speed=10., max_relative_angular_speed=10.)
    assert grasp.try_grab(world.model, world.data, delivery_ready=True)
    return world, robot, human, grasp


def test_boat_tows_held_human_for_thousand_steps_without_reset():
    world, robot, human, _ = _held_world()
    robot.set_command(.2)
    start = world.data.xpos[human.body_id].copy()
    for _ in range(1000):
        advance(world)
        for state in (world.data.qpos, world.data.qvel, world.data.qacc):
            assert np.isfinite(state).all()
    assert world.data.time == pytest.approx(1000 * world.model.opt.timestep)
    assert world.data.xpos[human.body_id, 0] > start[0] + .1
    assert not world.data.warning.number.any()


def test_grip_reaction_preserves_total_linear_momentum_without_thrust():
    world, robot, human, _ = _held_world()
    # 잡기 weld 의 반작용이 같고 반대인지 본다. 회전 적분 오차가 작은 RK4 로 돌린다 (예전 로프 시험과 같은 이유)
    world.model.opt.integrator = mujoco.mjtIntegrator.mjINT_RK4
    robot.set_command(0)
    boat_v = world.model.jnt_dofadr[robot.joint_id]
    world.data.qvel[boat_v] = .5      # 배만 +x 로 0.5 m/s → 잡은 손이 사람을 끌어온다
    mujoco.mj_forward(world.model, world.data)
    mujoco.mj_subtreeVel(world.model, world.data)
    initial = world.model.body_subtreemass[0] * world.data.subtree_linvel[0].copy()
    start = world.data.xpos[human.body_id, 0]
    for _ in range(500):
        advance(world)
    mujoco.mj_subtreeVel(world.model, world.data)
    momentum = world.model.body_subtreemass[0] * world.data.subtree_linvel[0]
    np.testing.assert_allclose(momentum, initial, atol=1e-2)
    assert world.data.xpos[human.body_id, 0] > start + .05


def test_without_grip_thrust_does_not_move_human():
    from sim.robot.robot import Robot
    from sim.world.human import Human
    from sim.world.world import build_world

    robot, human = Robot(), Human()   # 기본 위치 (서로 떨어져 있음, 잡기 없음)
    world = build_world(parts=[robot, human], gravity=0)
    robot.set_command(.2)
    start = world.data.xpos[human.body_id].copy()
    boat_start = world.data.xpos[robot.body_id, 0]
    for _ in range(1000):
        advance(world)
    np.testing.assert_allclose(world.data.xpos[human.body_id], start, atol=1e-12)
    assert world.data.xpos[robot.body_id, 0] > boat_start + .1
