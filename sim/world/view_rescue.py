"""떠 있는 사람·구명환에 선미를 맞춰 다가가 정지 (접근만): python -m sim.world.view_rescue [--headless] [--no-ring].

2026-12-07 튜브 정리: 줄 연결·견인 전체 흐름(RescueMission)은 뺐다 → 잡기 구조는 view_hold. 이 접근 시연은
test_rescue_approach 가 쓰고, 2-4 단계에서 접근 기본 목표(구명환)를 바꿀 때 함께 정리한다."""

import argparse
import math
import time

import mujoco
import numpy as np

from sim import config
from sim.world.grasp import HumanGrasp
from sim.world.human import Human
from sim.world.lifebuoy import Lifebuoy
from sim.robot.rescue_approach import RescueApproach
from sim.robot.robot import Robot
from sim.world.tether import Tether
from sim.world.view_approach import decorate_goal
from sim.water.water import Water
from sim.world.world import build_world


HANDOFF_SITE = 'human_handoff_point'


class HandoffPoint:
    """구명환 없는 접근 시연용 목표점. 손에 쥐었다면 구명환 로프 연결점이 있을 사람 로컬 위치에 site만 둔다.

    물리 형상·질량·힘은 없다. 배가 구명환을 건네주러 멈출 자리를 표시하는 용도다.
    """
    REQUIRES = {}

    def __init__(self, human):
        self.human = human

    def build(self, spec):
        point = Lifebuoy.held_tow_point_b(length_scale=self.human.length_scale)
        spec.body(config.Names.HUMAN_BODY).add_site(name=HANDOFF_SITE, pos=point, size=[.02, 0, 0],
                                                    rgba=[.1, .3, 1., 1.])

    def bind(self, model):
        pass

    def add_forces(self, model, data, acc):
        pass


def _build_rescue_world(*, start, victim, yaw, tow_heading, rope, ring=True, waves=(), extra_parts=()):
    """같은 부유 장면을 접근 단독·전체 시나리오에서 사용한다. ring=False면 구명환 없이 사람만 띄운다.

    waves: 물 파도 설정 (기본 잔잔). extra_parts: 맵 같은 추가 세계 부품 (예: WolmidoMap).
    """
    start, victim = np.asarray(start, dtype=float), np.asarray(victim, dtype=float)
    if (start.shape != (2,) or victim.shape != (2,) or not np.isfinite(start).all()
            or not np.isfinite(victim).all() or not math.isfinite(yaw) or not math.isfinite(tow_heading)):
        raise ValueError('출발·사람 위치와 방향은 유한한 값이어야 합니다.')
    draft = config.Expect.DRAFT
    robot = Robot(position=(*start, config.WaterParams.SURFACE_Z + config.Hull.HEIGHT / 2 - draft),
                  tow_point_b=config.Hull.TOW_POINT_B)
    # 구명환을 쥔 왼손이 견인 방향을 보게 몸을 돌린다. 머리가 견인 방향이면 환이 몸 옆 1.35m에 있어
    # 줄이 옆으로 당겨 배가 목표 옆 22cm에 멈췄다 (차동 추진은 옆으로 못 감, 2026-11-19 측정).
    human = Human(position=(*victim, config.WaterParams.SURFACE_Z - .03), grip_sites=ring,
                  yaw=tow_heading - math.pi / 2 if ring else 0.)
    floating = [config.Names.HUMAN_BODY] + ([config.Names.LIFEBUOY_BODY] if ring else [])
    water = Water(waves=waves, floating_bodies=floating, surface_visual=True)
    # 구명환은 몸에 끼우지 않는다. 전체 시나리오는 사람이 이미 왼손에 쥔 상태로 시작하는 시험 흐름이다.
    victim_parts = ([human, Lifebuoy(held_by=human), HumanGrasp(held=True)] if ring
                    else [human, HandoffPoint(human)])
    world = build_world(parts=[water, robot, *victim_parts, rope, *extra_parts])
    address = world.model.jnt_qposadr[robot.joint_id]
    quaternion = [math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)]
    world.model.qpos0[address + 3:address + 7] = quaternion
    world.data.qpos[address + 3:address + 7] = quaternion
    mujoco.mj_forward(world.model, world.data)
    return world, robot


def build_rescue_demo(*, start=(6., 3.), victim=(0., 0.), yaw=0., tow_heading=0., ring=True, waves=(),
                      extra_parts=()):
    """기존 접근 단독 API: 로프를 생성하지 않는다. 각도 rad.

    ring=False: 구명환 없이 떠 있는 사람에게 접근해 건네줄 자리(HandoffPoint)에서 멈춘다.
    """
    world, robot = _build_rescue_world(start=start, victim=victim, yaw=yaw,
                                        tow_heading=tow_heading, rope=Tether(enabled=False), ring=ring,
                                        waves=waves, extra_parts=extra_parts)
    return RescueApproach(world, robot, tow_heading=tow_heading, target_site=None if ring else HANDOFF_SITE)


def run_headless(manager, timeout):
    ready_since = None
    while manager.world.data.time < timeout:
        manager.step()
        world = manager.world
        if world.data.warning.number.any() or not all(np.isfinite(state).all() for state in
                                                      (world.data.qpos, world.data.qvel, world.data.qacc)):
            raise RuntimeError('구조 접근 시험에 비정상 물리 상태가 발생했습니다.')
        if not manager.arrived:
            ready_since = None
        elif ready_since is None:
            ready_since = float(world.data.time)
        if ready_since is not None and world.data.time >= ready_since + 5:
            state = manager.readings()
            print(f"연결 대기 성공: {ready_since:.2f}초, 5초 추가 유지, "
                  f"연결점 간격 {state['endpoint_gap']:.3f}m, 상대속도 {state['relative_speed']:.3f}m/s, "
                  f"최소 표면 간격 {manager.minimum_observed_clearance:.3f}m")
            return
    raise RuntimeError(f'{timeout:g}초 안에 접근과 추가 정지 유지를 완료하지 못했습니다.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--headless', action='store_true')
    parser.add_argument('--no-ring', action='store_true',
                        help='구명환 없이 사람에게 접근만 (건네줄 자리에서 정지)')
    parser.add_argument('--start', type=float, nargs=2, default=(6, 3), metavar=('X', 'Y'))
    parser.add_argument('--victim', type=float, nargs=2, default=(0, 0), metavar=('X', 'Y'))
    parser.add_argument('--yaw', type=float, default=0, help='배의 출발 방향 [도]')
    parser.add_argument('--heading', type=float, default=0, help='연결 대기 시 견인 방향 [도]')
    parser.add_argument('--timeout', type=float, default=240, help='headless 제한 시뮬레이션 시간 [초]')
    args = parser.parse_args()
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error('--timeout은 유한한 양수여야 합니다.')
    manager = build_rescue_demo(start=args.start, victim=args.victim, yaw=math.radians(args.yaw),
                                tow_heading=math.radians(args.heading), ring=not args.no_ring)
    if args.headless:
        try:
            run_headless(manager, args.timeout)
        except RuntimeError as error:
            parser.exit(1, f'{error}\n')
        return
    run_viewer(manager, lookat=(np.asarray(args.start) + np.asarray(args.victim)) / 2,
               distance=max(10., np.linalg.norm(np.asarray(args.start) - np.asarray(args.victim)) + 4))


def run_viewer(manager, *, lookat, distance, title='RESCUE APPROACH'):
    import mujoco.viewer

    world = manager.world
    with mujoco.viewer.launch_passive(world.model, world.data) as viewer:
        viewer.opt.geomgroup[config.Groups.PHYSICS] = 1
        viewer.cam.lookat[:] = [*lookat, 0]
        viewer.cam.distance = distance
        viewer.cam.azimuth = 100
        viewer.cam.elevation = -35
        budget = 0.
        while viewer.is_running():
            started = time.monotonic()
            with viewer.lock():
                while budget < 1 / 60:
                    manager.step()
                    budget += world.model.opt.timestep
                budget = max(0., budget - 1 / 60)
                decorate_goal(manager, viewer.user_scn)
                viewer.cam.lookat[:] = (world.data.xpos[manager.robot.body_id]
                                        + world.data.site_xpos[manager.ring_site]) / 2
            state = manager.readings()
            viewer.set_texts([(mujoco.mjtFontScale.mjFONTSCALE_150, mujoco.mjtGridPos.mjGRID_TOPLEFT,
                               title + '\nPhase\nTime\nEndpoint gap\nRelative speed\nSurface clearance'
                               '\n\nGreen: current boat target',
                               f"\n{state['phase']}\n{world.data.time:.1f} s\n{state['endpoint_gap']:.3f} m\n"
                               f"{state['relative_speed']:.3f} m/s\n{state['clearance']:.3f} m")])
            viewer.sync()
            time.sleep(max(0., 1 / 60 - (time.monotonic() - started)))


if __name__ == '__main__':
    main()
