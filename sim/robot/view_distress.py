"""물에 빠진 사람 vs 수영하는 사람 판정 시연 (담당: 동경): python -m sim.robot.view_distress [--range 25] [--speed 1]

하나개 해수욕장(가영 coast_map·bathers 그대로)에 허우적대는 익수자를 물놀이 사람들 사이에 두고,
사람마다 distress.py 판정을 머리 위에 띄운다. 초록 NORMAL, 노랑 WATCH, 빨강 DANGER.
지금은 1단계라 정답 관절점으로 판정한다 (카메라 아님).
"""
import argparse
import os
import time

import mujoco
import numpy as np

from sim import config
from sim.robot import distress as D

COLORS = {D.NORMAL: (.2, .95, .3, 1.), D.WATCH: (1., .85, .1, 1.), D.DANGER: (1., .15, .1, 1.)}


def build(victim_range):
    from sim.world.coast_map import CoastalMap, build_hanagae_world
    from sim.world.struggle import Struggle

    world, robot, water, human = build_hanagae_world(victim_range=victim_range)
    coast = next(part for part in world.parts if isinstance(part, CoastalMap))
    struggle = next(part for part in world.parts if isinstance(part, Struggle))
    return world, water, human, struggle, coast.bathers


def people(water, human, struggle, bathers):
    """[(이름, 관절점 함수(data) → Observation)]. 모래사장 사람은 뺀다."""
    from sim.world.bathers import BEACH_KINDS

    out = [('victim', lambda data: D.human_observation(data, human, struggle, water.wave_height))]
    for b in bathers.layout:
        if b['kind'] in BEACH_KINDS:
            continue
        out.append((b['kind'], lambda data, i=b['index']: D.bather_observation(bathers.motions, i, data.time,
                                                                               water.wave_height)))
    return out


def run(victim_range, speed):
    import mujoco.viewer

    from sim.world.view_launch import FRAME, TEXT_INTERVAL, Playback
    from sim.world.world import advance_world

    world, water, human, struggle, bathers = build(victim_range)
    model, data = world.model, world.data
    crowd = people(water, human, struggle, bathers)
    judges = [D.DistressJudge() for _ in crowd]
    latest = [None] * len(crowd)
    next_sample = 0.

    def step():
        nonlocal next_sample
        advance_world(world)
        if data.time >= next_sample - 1e-9:
            next_sample += D.SAMPLE_DT
            for k, (_name, observe) in enumerate(crowd):
                latest[k] = observe(data)
                judges[k].update(latest[k])
        return True

    with mujoco.viewer.launch_passive(model, data) as viewer:
        viewer.opt.geomgroup[config.Groups.PHYSICS] = 1
        viewer.opt.geomgroup[config.Groups.VISUAL] = 1
        viewer.cam.lookat[:] = (-16., 6., 0.)
        viewer.cam.distance, viewer.cam.azimuth, viewer.cam.elevation = 62., 0., -32.
        playback = Playback(speed, model.opt.timestep)
        text_due = 0.
        while viewer.is_running():
            started = time.monotonic()
            with viewer.lock():
                playback.advance(step)
                scene = viewer.user_scn
                scene.ngeom = 0
                struggle.draw(scene, model, data)
                for (name, _), judge, o in zip(crowd, judges, latest):
                    if o is None or scene.ngeom + 2 > scene.maxgeom:
                        continue
                    color = np.array(COLORS[judge.level], np.float32)
                    top = o.head + [0., 0., .9]
                    geom = scene.geoms[scene.ngeom]
                    mujoco.mjv_initGeom(geom, mujoco.mjtGeom.mjGEOM_SPHERE, np.full(3, .22), top, np.eye(3).ravel(),
                                        color)
                    geom.label = f'{name} {judge.level}'
                    scene.ngeom += 1
            if started >= text_due:
                text_due = started + TEXT_INTERVAL
                counts = {level: sum(j.level == level for j in judges) for level in D.LEVELS}
                danger = [f'{name} {j.level}: {j.code}' for (name, _), j in zip(crowd, judges) if j.level != D.NORMAL]
                viewer.set_texts([(mujoco.mjtFontScale.mjFONTSCALE_150, mujoco.mjtGridPos.mjGRID_TOPLEFT,
                                   f'Distress (truth keypoints)\nTime\nNORMAL\nWATCH\nDANGER',
                                   f"\n{data.time:.1f} s\n{counts[D.NORMAL]}\n{counts[D.WATCH]}\n{counts[D.DANGER]}"),
                                  (mujoco.mjtFontScale.mjFONTSCALE_100, mujoco.mjtGridPos.mjGRID_BOTTOMLEFT,
                                   '\n'.join(danger) or 'all NORMAL', '')])
            viewer.sync()
            time.sleep(max(0., FRAME - (time.monotonic() - started)))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--range', type=float, default=25., help='해안선에서 익수자까지 [m] (물놀이 사람들 x −8~−23)')
    parser.add_argument('--speed', type=float, default=1.)
    args = parser.parse_args()
    run(args.range, args.speed)


if __name__ == '__main__':
    main()
    os._exit(0)   # view_person_camera 와 같이: 창을 닫으면 정리 단계에서 멈추지 않고 바로 끝낸다
