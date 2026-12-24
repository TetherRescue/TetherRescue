"""정상 속도에서 배 저항을 항목별로 나눈다 (잔잔한 물, 배 단독). 담당: 채연.

추진 명령마다 정상 속도까지 달린 뒤, Water.add_forces 와 같은 함수(voxel_buoyancy, wetted_drag,
water_drag, planing_lift, bottom_friction)를 그 순간 상태로 다시 불러 진행 방향 성분을 나눠 본다.
항목 합계가 실제 추력과 같으면 빠진 힘이 없다는 뜻이다.

  선형   : DRAG_LINEAR surge 항  (5 N·s/m × 속도 × 잠김 배율)
  2차    : DRAG_CD surge 항     (½·ρ·Cd·폭·높이 × 잠긴 비율 × 속도²)
  마찰   : ITTC-1957 젖은 바닥 마찰
  활주x  : 활주 양력이 뒤로 기운 성분 (유도 저항)
  부력x  : 기울어진 부력의 진행 방향 성분

실행 (저장소 루트):
    python tools/drag_breakdown.py
    python tools/drag_breakdown.py --seconds 30 --json results/drag_breakdown.json
"""
import argparse
import json
import math
import os
import sys
from multiprocessing import Pool

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

THROTTLES = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)


def breakdown(throttle, seconds=30.0):
    import mujoco
    from sim import config, frames
    from sim.robot.robot import Robot
    from sim.water import water as W
    from sim.world.world import advance_world, build_world

    robot = Robot()
    water = W.Water(waves=())
    world = build_world(parts=[water, robot])
    m, d = world.model, world.data
    robot.set_command(throttle)
    for _ in range(round(seconds / m.opt.timestep)):
        advance_world(world)
    mujoco.mj_forward(m, d)

    b = robot.body_id
    target = next(t for t in water.targets if t['body_id'] == b)
    g = float(np.linalg.norm(m.opt.gravity))
    forces_w, _, volume = W.voxel_buoyancy(d, b, waves=(), voxels=target['voxels'], gravity=g)
    wet_ratio = volume / W.total_voxel_volume(target['voxels'])
    damping_scale = min(1.0, volume * config.Physics.RHO_WATER / m.body_subtreemass[b])
    coeffs = W.wetted_drag(target['coeffs'], wet_ratio, damping_scale, target.get('flat_axis', 2))

    R = d.xmat[b].reshape(3, 3)
    ahead = R[:, 0].copy()
    ahead[2] = 0.0
    ahead /= np.linalg.norm(ahead)                     # 수평 진행 방향
    vel_w, _ = frames.body_velocity_w(m, d, b)
    vel_b = frames.world_to_body(d, b, vel_w)
    u = float(vel_b[0])

    drag_w, _ = W.water_drag(m, d, b, coeffs, heave_world_only=True, flow_w=np.zeros(3))
    lift_w, _ = W.planing_lift(d, b, target['voxels'], forces_w, g, vel_b, ())
    fric_w, _ = W.bottom_friction(d, b, target['voxels'], forces_w, g, vel_b)
    wet = W.wet_bottom(target['voxels'], forces_w, g)
    weight = float(m.body_subtreemass[b]) * g
    parts = {
        "linear": float(coeffs['lin'][0] * u),
        "quad": float(coeffs['quad'][0] * u * abs(u)),
        "drag_other": float(-(drag_w @ ahead)) - float(coeffs['lin'][0] * u + coeffs['quad'][0] * u * abs(u)),
        "friction": 0.0 if fric_w is None else float(-(fric_w @ ahead)),
        "planing_induced": 0.0 if lift_w is None else float(-(lift_w @ ahead)),
        "buoyancy_x": float(-(forces_w.sum(axis=0) @ ahead)),
    }
    total = sum(parts.values())
    return {
        "throttle": throttle,
        "speed": u,
        "thrust_N": float(np.sum(robot.jet_thrust)),
        "resistance_N": total,
        "R_over_W": total / weight,
        "parts_N": parts,
        "planing_lift_N": 0.0 if lift_w is None else float(lift_w[2]),
        "wet_ratio": float(wet_ratio),
        "wet_area_m2": 0.0 if wet is None else float(wet['area']),
        "wet_length_m": 0.0 if wet is None else float(wet['length']),
        "pitch_deg": math.degrees(math.asin(float(np.clip(R[2, 0], -1, 1)))),
        "froude_L": u / math.sqrt(g * config.Hull.LENGTH),
        "froude_vol": u / math.sqrt(g * (volume ** (1 / 3))),
        "weight_N": weight,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--seconds", type=float, default=30.0)
    p.add_argument("--throttles", type=float, nargs="*", default=THROTTLES)
    p.add_argument("--json")
    p.add_argument("--jobs", type=int, default=os.cpu_count())
    a = p.parse_args()
    with Pool(min(a.jobs, len(a.throttles))) as pool:
        rows = pool.starmap(breakdown, [(th, a.seconds) for th in a.throttles])

    print(f"{'명령':>4} {'속도':>5} {'Fn_L':>5} {'추력':>6} {'선형':>6} {'2차':>6} {'마찰':>6} {'활주x':>6} "
          f"{'합계':>6} {'R/W':>5} {'2차비율':>6} {'활주양력':>7} {'잠긴비':>6} {'피치°':>5}")
    for r in rows:
        q = r['parts_N']
        print(f"{r['throttle']:>4} {r['speed']:>5.2f} {r['froude_L']:>5.2f} {r['thrust_N']:>6.1f} {q['linear']:>6.1f} "
              f"{q['quad']:>6.1f} {q['friction']:>6.1f} {q['planing_induced']:>6.1f} {r['resistance_N']:>6.1f} "
              f"{r['R_over_W']:>5.2f} {q['quad'] / r['resistance_N']:>6.0%} {r['planing_lift_N']:>7.1f} "
              f"{r['wet_ratio']:>6.4f} {r['pitch_deg']:>5.2f}")
    bad = [r for r in rows if abs(r['resistance_N'] - r['thrust_N']) > 0.01 * max(1.0, r['thrust_N'])]
    if bad:
        print("\n경고: 항목 합계가 추력과 1% 넘게 다른 명령이 있음 (빠진 힘이 있거나 정상 상태가 아님):",
              [r['throttle'] for r in bad])
    if a.json:
        os.makedirs(os.path.dirname(os.path.abspath(a.json)), exist_ok=True)
        with open(a.json, "w", encoding="utf-8") as f:
            json.dump(rows, f, ensure_ascii=False, indent=1)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
