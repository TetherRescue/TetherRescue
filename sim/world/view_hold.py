"""잡기 구조 시연: python -m sim.world.view_hold [--headless] [--speed 3] [--failure-demo timeout].

접근 → 선미를 사람 쪽으로 정렬 → 후진 → 사람이 배 손잡이를 잡기 → 견인 → 정지.
2026-12-07 튜브 정리: 옛 view_launch (구명환 발사)·view_rescue (줄 연결) 를 이 화면 하나로 바꿨다.
Playback·FRAME·TEXT_INTERVAL 은 view_wolmido 도 쓴다.
"""
import argparse
from dataclasses import replace
import math
import time

import mujoco
import numpy as np

from sim import config
from sim.world.hold_mission import apply_failure_demo, build_hold_mission
from sim.world.view_approach import decorate_goal

FRAME = 1 / 60                # 화면 한 장의 목표 시간 [s]
COMPUTE_PER_FRAME = 1 / 30    # 한 장에서 물리 계산에 쓰는 최대 시간 [s]. 넘으면 밀린 시간을 버린다
# 글자 갱신 간격 [s]. viewer.set_texts 는 렌더 한 장이 끝날 때까지 기다린다 → 매 장 부르면
# 시간의 79 % 를 여기서 써서 x1 이 실제 0.3 배로 보였다 (2026-11-25 측정, WSL 소프트웨어 렌더)
TEXT_INTERVAL = .25


class Playback:
    """흐른 실제 시간 × 배속만큼 시뮬레이션을 진행시킨다 (프레임 수와 무관)."""

    def __init__(self, speed, timestep, clock=time.monotonic):
        self.speed, self.timestep, self.clock = speed, timestep, clock
        self.budget = 0.
        self.last = clock()

    def advance(self, step):
        """밀린 만큼 step() 을 부른다. step() 이 False 를 돌려주면 멈춘다."""
        started = self.clock()
        self.budget += (started - self.last) * self.speed
        self.last = started
        while self.budget >= self.timestep:
            if step() is False or self.clock() - started > COMPUTE_PER_FRAME:
                self.budget = 0.   # 계산이 배속을 못 따라감: 쌓아 두면 점점 더 밀린다
                break
            self.budget -= self.timestep


def run_headless(mission, timeout):
    """timeout [시뮬 초] 안에 끝내지 못하면 MISSION_TIMEOUT 실패로 멈추고 RuntimeError (멈춘 채 기다리지 않는다)."""
    mission.watchdog.settings = replace(mission.watchdog.settings,
                                        mission_timeout=min(timeout, mission.watchdog.settings.mission_timeout))
    data = mission.world.data
    while data.time < timeout:
        if mission.step() is False:
            failure = mission.failure
            raise RuntimeError(f'STOPPED: {failure.code.value} at {failure.time:.3f}s '
                               f'[{failure.stage}] - {failure.message}')
        if mission.arrived:
            state = mission.readings()
            print(f"잡음 {mission.grab_time:.2f}초 → 견인 완료 {data.time:.2f}초, 사람 진행 {state['tow_progress']:.2f} m, "
                  f"최소 표면 간격 {mission.minimum_observed_clearance:.2f} m")
            return
    raise RuntimeError(f'{timeout:g}초 안에 시나리오를 완료하지 못했습니다. ({mission.readings()["phase"]})')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--headless', action='store_true')
    parser.add_argument('--speed', type=float, default=1., help='화면 재생 배속 (headless 에는 영향 없음)')
    parser.add_argument('--no-shadow', action='store_true', help='그림자를 끔 (그래픽 카드가 없는 PC 에서 화면이 덜 끊김)')
    # 기본 = 사람에게서 50 m 떨어져 사람을 보고 출발 (2026-11-19 동경: 최소 50 m 에서 다가가는 장면)
    parser.add_argument('--start', type=float, nargs=2, default=(50, 0), metavar=('X', 'Y'))
    parser.add_argument('--victim', type=float, nargs=2, default=(0, 0), metavar=('X', 'Y'))
    parser.add_argument('--yaw', type=float, default=180, help='배의 출발 방향 [도]')
    parser.add_argument('--heading', type=float, default=0, help='견인 방향 [도]')
    parser.add_argument('--timeout', type=float, default=300, help='headless 제한 시뮬레이션 시간 [초]')
    parser.add_argument('--failure-demo', choices=('timeout', 'nonfinite', 'warning', 'inference', 'grip'),
                        help='Watchdog 중단 동작을 확인하는 오류 주입 시연 (grip: 견인 중 손 놓침 → 다시 잡기)')
    args = parser.parse_args()
    if not math.isfinite(args.speed) or args.speed <= 0:
        parser.error('--speed 는 양수여야 합니다.')
    mission = build_hold_mission(start=args.start, victim=args.victim, yaw=math.radians(args.yaw),
                                 tow_heading=math.radians(args.heading))
    if args.failure_demo:
        apply_failure_demo(mission, args.failure_demo)
    if args.headless:
        try:
            run_headless(mission, args.timeout)
        except RuntimeError as error:
            parser.exit(1, f'{error}\n')
        return
    import mujoco.viewer

    world = mission.world
    if args.no_shadow:
        world.model.light_castshadow[:] = 0   # 그리기에만 쓰는 값 (물리와 무관)
    with mujoco.viewer.launch_passive(world.model, world.data) as viewer:
        viewer.opt.geomgroup[config.Groups.PHYSICS] = 1
        viewer.cam.distance = 9.
        viewer.cam.azimuth = 100
        viewer.cam.elevation = -35
        playback = Playback(args.speed, world.model.opt.timestep)
        text_due, shown = 0., (time.monotonic(), world.data.time)
        while viewer.is_running():
            started = time.monotonic()
            with viewer.lock():
                if not mission.failed and not mission.arrived:
                    playback.advance(mission.step)
                if mission.failed and mission.display_data is not world.data:
                    # 수치 오류가 난 실제 data 대신 마지막 정상 자세를 그린다 (실패 뒤 물리는 더 진행하지 않음)
                    mujoco.mj_copyData(world.data, world.model, mission.display_data)
                decorate_goal(mission, viewer.user_scn)
                boat, person = world.data.xpos[mission.robot.body_id], world.data.xpos[mission.human_body]
                viewer.cam.lookat[:] = (boat + person) / 2
                viewer.cam.distance = max(9., .9 * float(np.linalg.norm(boat[:2] - person[:2])) + 5.)   # 둘 다 보이게
            if started >= text_due:
                actual = (world.data.time - shown[1]) / max(started - shown[0], 1e-9)   # 실제로 나온 배속
                text_due, shown = started + TEXT_INTERVAL, (started, world.data.time)
                state = mission.readings()
                status = (f"{mission.failure.code.value}" if mission.failed else
                          'COMPLETE' if mission.arrived else state['phase'])
                viewer.set_texts([(mujoco.mjtFontScale.mjFONTSCALE_150, mujoco.mjtGridPos.mjGRID_TOPLEFT,
                                   f'BOAT GRAB RESCUE (x{args.speed:g}, now x{actual:.1f})\n'
                                   'Phase\nTime\nHandle-hand gap\nHeld\nGrip force\nPerson progress\nUpside down',
                                   f"\n{status}\n{world.data.time:.1f} s\n{state['hand_gap']:.2f} m"
                                   f"\n{state['held']}\n{state['tension']:.1f} N\n{state['tow_progress']:.2f} m"
                                   f"\n{state['inverted']}")])
            viewer.sync()
            time.sleep(max(0., FRAME - (time.monotonic() - started)))


if __name__ == '__main__':
    main()
