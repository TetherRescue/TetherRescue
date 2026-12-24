"""추력별 배 속도 측정 (잔잔한 물, 배 단독). 담당: 채연.

추진 명령(throttle)을 단계별로 바꿔 가며 정상 속도를 잰다. 정상 상태에서는 가속이 0 이므로
그때의 실제 추력 합계 = 그 속도에서 배가 받는 전체 저항(물 저항·바닥 마찰·기울어진 부력 성분 합)이다.
그래서 결과는 "추력 → 속도" 표이면서 동시에 "속도 → 전체 저항" 곡선이기도 하다.

실행 (저장소 루트):
    python tools/thrust_speed_sweep.py                 # 기본: 전진 0.1~1.0, 후진 −0.25~−1.0
    python tools/thrust_speed_sweep.py --seconds 60 --json results/thrust_speed.json

조건: build_world(parts=[Water(waves=()), Robot()]), config 기본 dt·적분기, 해류·바람·사람 없음.
조향 0, 0 초부터 명령을 준다. 정상 속도 = 마지막 37.5% 구간(기본 25~40 초)의 뱃머리 방향 속도 평균.
정상 판정: 그 구간 앞쪽 절반과 뒤쪽 절반 평균 차이가 1% 미만 (그리고 0.005 m/s 미만이면 통과로 봄).
화면·제어기·사람·줄은 포함하지 않는다. 실물 최고 속도 검증이 아니라 현재 모델의 응답 기록이다.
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

FORWARD = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)
REVERSE = (-0.25, -0.5, -0.75, -1.0)


def measure(throttle, seconds=40.0, steady_from=25.0):
    import mujoco
    from sim import config
    from sim.robot.robot import Robot
    from sim.water.water import Water
    from sim.world.world import advance_world, build_world

    robot = Robot()
    world = build_world(parts=[Water(waves=()), robot])
    model, data = world.model, world.data
    robot.set_command(throttle)
    dt = model.opt.timestep
    steps = round(seconds / dt)
    every = max(1, round(0.05 / dt))   # 20 Hz 기록
    z0 = float(data.xpos[robot.body_id][2])

    t, u, v, pitch, roll, heave, vz, thrust, wet = ([] for _ in range(9))
    for k in range(steps):
        advance_world(world)
        if not (np.all(np.isfinite(data.qpos)) and np.all(np.isfinite(data.qvel))):
            return {"throttle": throttle, "finite": False, "time": float(data.time)}
        if k % every:
            continue
        R = data.xmat[robot.body_id].reshape(3, 3)
        res = np.zeros(6)
        mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_BODY, robot.body_id, res, 0)
        lin = res[3:]
        t.append(float(data.time))
        u.append(float(lin @ R[:, 0]))          # 뱃머리 방향 속도
        v.append(float(lin @ R[:, 1]))          # 옆(왼쪽 +) 속도
        pitch.append(math.degrees(math.asin(np.clip(R[2, 0], -1, 1))))   # + = 뱃머리 들림
        roll.append(math.degrees(math.asin(np.clip(R[2, 1], -1, 1))))
        heave.append(float(data.xpos[robot.body_id][2]) - z0)
        vz.append(float(lin[2]))
        thrust.append(float(np.sum(robot.jet_thrust)))
        wet.append(bool(np.all(robot.intakes_submerged(data))))

    t, u = np.array(t), np.array(u)
    win = t >= steady_from
    half = len(u[win]) // 2
    first, second = u[win][:half].mean(), u[win][half:].mean()
    u_ss = float(u[win].mean())
    drift = abs(second - first)
    steady = drift < max(0.01 * abs(u_ss), 0.005)
    reach = np.nonzero(np.abs(u) >= 0.9 * abs(u_ss))[0] if abs(u_ss) > 1e-6 else []
    warnings = int(sum(w.number for w in data.warning))
    return {
        "throttle": throttle,
        "command_thrust_N": float(sum(robot.thrusts())),
        "thrust_ss_N": float(np.mean(np.array(thrust)[win])),
        "speed_ss": u_ss,
        "speed_ss_kmh": u_ss * 3.6,
        "steady": bool(steady),
        "drift": float(drift),
        "t90": float(t[reach[0]]) if len(reach) else None,
        "sway_ss": float(np.mean(np.array(v)[win])),
        "pitch_ss_deg": float(np.mean(np.array(pitch)[win])),
        "pitch_max_deg": float(np.max(np.abs(pitch))),
        "roll_max_deg": float(np.max(np.abs(roll))),
        "heave_ss": float(np.mean(np.array(heave)[win])),
        "vz_max": float(np.max(np.abs(vz))),
        "intake_dry_frac": float(1 - np.mean(wet)),
        "warnings": warnings,
        "finite": True,
        "dt": dt,
        "seconds": seconds,
    }


def fit_power(rows):
    """전진 정상 상태에서 저항 = a · v^n 로그 맞춤."""
    pts = [(r["speed_ss"], r["thrust_ss_N"]) for r in rows
           if r.get("finite") and r["throttle"] > 0 and r["steady"] and r["speed_ss"] > 0]
    if len(pts) < 3:
        return None
    x, y = np.log([p[0] for p in pts]), np.log([p[1] for p in pts])
    n, loga = np.polyfit(x, y, 1)
    return {"a": float(math.exp(loga)), "n": float(n), "points": len(pts)}


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--seconds", type=float, default=40.0)
    p.add_argument("--steady-from", type=float, default=25.0)
    p.add_argument("--throttles", type=float, nargs="*", default=FORWARD + REVERSE)
    p.add_argument("--json", help="결과 JSON 저장 경로")
    p.add_argument("--jobs", type=int, default=os.cpu_count())
    a = p.parse_args()

    with Pool(min(a.jobs, len(a.throttles))) as pool:
        rows = pool.starmap(measure, [(th, a.seconds, a.steady_from) for th in a.throttles])

    print(f"{'명령':>6} {'추력N':>7} {'정상속도':>8} {'km/h':>6} {'정상':>4} {'90%도달s':>8} "
          f"{'피치°':>6} {'최대피치':>7} {'최대롤':>6} {'흘수변화m':>9} {'흡입구노출':>8} {'경고':>4}")
    bad = False
    for r in rows:
        if not r.get("finite"):
            print(f"{r['throttle']:>6.2f}  수치 발산 t={r['time']:.3f}s")
            bad = True
            continue
        bad |= r["warnings"] > 0
        print(f"{r['throttle']:>6.2f} {r['thrust_ss_N']:>7.1f} {r['speed_ss']:>8.3f} {r['speed_ss_kmh']:>6.2f} "
              f"{'O' if r['steady'] else 'X':>4} {r['t90'] if r['t90'] is not None else float('nan'):>8.2f} "
              f"{r['pitch_ss_deg']:>6.2f} {r['pitch_max_deg']:>7.2f} {r['roll_max_deg']:>6.2f} "
              f"{r['heave_ss']:>9.4f} {r['intake_dry_frac']:>8.1%} {r['warnings']:>4}")
    fit = fit_power(rows)
    if fit:
        print(f"\n전진 전체 저항 맞춤: F ≈ {fit['a']:.2f} · v^{fit['n']:.3f} N  ({fit['points']}점)")
    if a.json:
        os.makedirs(os.path.dirname(os.path.abspath(a.json)), exist_ok=True)
        with open(a.json, "w", encoding="utf-8") as f:
            json.dump({"rows": rows, "fit": fit}, f, ensure_ascii=False, indent=1)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
