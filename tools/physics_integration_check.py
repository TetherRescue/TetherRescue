"""최신 물리 모델 통합 점검: 팀 시나리오 장면에서 힘이 항목별로 어디에 얼마나 걸리는지 기록하고 판정한다.

결과 대시보드(sim.world.results_dashboard)와 같은 방법(_Scene)으로 장면을 조립해 끝까지 돌리면서
매 스텝 ForceAccumulator 에 들어가는 힘을 "누가 넣었나"로 나눠 센다. 코드·설정은 바꾸지 않는다.

  python tools/physics_integration_check.py                    # 기본 장면 (빈 바다 잔잔·파도·맞바람, 월미도 만조·파도)
  python tools/physics_integration_check.py --scenes empty_calm hanagae
  python tools/physics_integration_check.py --json 결과.json

판정 (장면마다):
  A 수치     : 매 스텝 qpos·qvel·qacc 유한, MuJoCo 경고 0
  B 배선     : 켜 둔 물 힘(부력·저항·부가질량·바닥 마찰)·추력·바람이 실제로 0 이 아닌 힘을 한 번 이상 냈다.
               활주 양력은 속도가 낮으면 0 이 정상이라 판정하지 않고 최대값만 적는다.
  C 수면     : 배 흡입구 차단이 쓰는 수면 함수가 물리(부력)의 Water.wave_height 와 같은 함수다.
  D 견인 힘  : 견인 정속 구간에서, 사람 운동량 변화 − (사람에 건 힘 + 중력) = 제약 힘(잡기 + 접촉).
               이 값(추정 잡기 힘)의 수평 크기가 HoldMission.grip_force() 와 10 % 안에서 같다.
               같은 구간 배·사람 두 몸의 제약 힘 합(수평)은 0 에 가깝다 (잡기 힘은 둘 사이의 내력).
결과 판정과 상관없이 견인 정속 구간의 힘 나눔(추력·배 물 저항·바람·잡기·사람 물 저항·발버둥)을 출력한다.
"""

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import mujoco
import numpy as np

from sim import config
from sim.water import water as water_module
from sim.water.water import Water
from sim.world import results_dashboard as rd

SCENES = {
    'empty_calm': rd.RunSpec('빈 바다 기본 (8, 3)'),
    'empty_waves': rd.RunSpec('빈 바다 파도', waves='on'),
    'empty_wind': rd.RunSpec('바람 맞바람 10', wind=10.),
    'wolmido': rd.RunSpec('월미도 만조', map='wolmido'),
    'wolmido_waves': rd.RunSpec('월미도 파도', map='wolmido', waves='on'),
    'hanagae': rd.RunSpec('하나개 잔잔', map='hanagae'),
}
DEFAULT_SCENES = ('empty_calm', 'empty_waves', 'empty_wind', 'wolmido', 'wolmido_waves')

# 물 모듈 안에서 acc.add 바로 앞에 부르는 함수 → 그 힘의 이름. Water.add_forces 는 이 순서로 계산·add 한다
WATER_TERMS = {
    'voxel_buoyancy': 'buoyancy',
    'water_drag': 'drag',
    'planing_lift': 'planing',
    'bottom_friction': 'friction',
    'added_mass_force_w': 'added_mass',
}
SAMPLE_SECONDS = .05
STEADY_SECONDS = 2.0
GRIP_TOLERANCE = .10


class ForceTap:
    """world.parts 의 add_forces 와 물 모듈 함수를 감싸, acc 에 들어가는 힘마다 (부품·항목) 이름을 붙인다."""

    def __init__(self, world):
        self.world = world
        self.label = None
        self.step_loads = []          # 이번 스텝: (이름, body, force_w)
        self._restore = []
        for name, term in WATER_TERMS.items():
            self._patch(water_module, name, term)
        self._patch_method(Water, '_rescue_added_mass_w', 'added_mass')
        acc = world.acc
        original_add = acc.add

        def add(body_id, force_w, torque_w=None, point_w=None):
            original_add(body_id, force_w, torque_w=torque_w, point_w=point_w)
            label = self.label
            force = np.array(force_w, dtype=float)
            # 사람: voxel_buoyancy → _rescue_added_mass_w → add(부가질량, 작용점 없음) → add(부력, 부력 중심) 순서라
            #   부력이 부가질량 이름을 받는다. 부력은 늘 작용점이 있고 위쪽 성분만 있다.
            if label == 'water.added_mass' and point_w is not None and not force[:2].any():
                label = 'water.buoyancy'
            self.step_loads.append((label, int(body_id), force))

        acc.add = add
        self._restore.append(lambda: delattr(acc, 'add'))
        for part in world.parts:
            self._wrap_part(part)

    def _patch(self, module, name, term):
        original = getattr(module, name)

        def wrapper(*args, **kwargs):
            out = original(*args, **kwargs)
            self.label = 'water.' + term
            return out

        setattr(module, name, wrapper)
        self._restore.append(lambda: setattr(module, name, original))

    def _patch_method(self, cls, name, term):
        original = getattr(cls, name)

        def wrapper(obj, *args, **kwargs):
            out = original(obj, *args, **kwargs)
            self.label = 'water.' + term
            return out

        setattr(cls, name, wrapper)
        self._restore.append(lambda: setattr(cls, name, original))

    def _wrap_part(self, part):
        original = part.add_forces
        base = type(part).__name__
        is_water = isinstance(part, Water)

        def add_forces(model, data, acc):
            self.label = 'water.other' if is_water else base
            try:
                return original(model, data, acc)
            finally:
                self.label = None

        part.add_forces = add_forces

    def begin_step(self):
        self.step_loads = []

    def close(self):
        for undo in reversed(self._restore):
            undo()


def _subtree_bodies(model, root):
    return [b for b in range(model.nbody) if model.body_rootid[b] == root]


def _momentum(model, data, root):
    mujoco.mj_subtreeVel(model, data)
    return model.body_subtreemass[root] * data.subtree_linvel[root].copy()


def check_scene(key, spec, time_limit=None, progress=False):
    started = time.perf_counter()
    scene = rd._Scene(spec)
    if time_limit is not None:
        scene.time_limit = time_limit
    world = scene.world
    model, data = world.model, world.data
    boat = model.body(config.Names.BOAT_BODY).id
    human = model.body(config.Names.HUMAN_BODY).id
    roots = {'boat': int(model.body_rootid[boat]), 'human': int(model.body_rootid[human])}
    system_of = {}
    for name, root in roots.items():
        for body in _subtree_bodies(model, root):
            system_of[body] = name
    gravity = np.asarray(model.opt.gravity, dtype=float)
    weight = {name: model.body_subtreemass[root] * gravity for name, root in roots.items()}

    waters = [p for p in world.parts if isinstance(p, Water)]
    robot = scene.mission.robot if scene.mission is not None else next(
        p for p in world.parts if type(p).__name__ == 'Robot')
    water = waters[0] if len(waters) == 1 else None
    surface_fn = getattr(robot, 'surface_height', None)
    surface_check = dict(
        water_parts=len(waters), water_class=type(water).__name__ if water else None,
        robot_cutoff_uses_water=bool(water is not None and getattr(surface_fn, '__self__', None) is water
                                     and getattr(surface_fn, '__func__', None) is type(water).wave_height),
        boat_target=bool(water is not None and water.body_id == boat),
        human_target=bool(water is not None and any(t['body_id'] == human for t in water.targets)),
        boat_added_mass=bool(water is not None and water.added_mass_b is not None),
        human_added_mass=bool(water is not None and any('added_mass_coef' in t for t in water.targets
                                                        if t['body_id'] == human)),
        waves=bool(water is not None and water.waves),
        orbital_flow=bool(config.WaterParams.WAVE_ORBITAL_FLOW),
        planing_enabled=bool(config.WaterParams.PLANING_ENABLED),
        friction_enabled=bool(config.WaterParams.FRICTION_ENABLED),
        wind=bool(scene.wind is not None))

    tap = ForceTap(world)
    peak = defaultdict(float)             # (system, 이름) → 최대 힘 크기 [N]
    samples = []                          # 견인 단계 표본
    failure = None
    max_boat_speed = 0.
    stage_times = []
    window = []                           # (time, sums dict, P_boat, P_human, grip) 를 SAMPLE 마다
    accum = defaultdict(lambda: np.zeros(3))
    accum_steps = 0
    next_sample = 0.
    try:
        while data.time < scene.time_limit:
            tap.begin_step()
            done = scene.step()
            for label, body, force in tap.step_loads:
                system = system_of.get(body)
                if system is None:
                    continue
                name = label or 'unknown'
                magnitude = float(np.linalg.norm(force))
                if magnitude > peak[(system, name)]:
                    peak[(system, name)] = magnitude
                accum[(system, name)] += force
            accum_steps += 1
            for state in (data.qpos, data.qvel, data.qacc):
                if not np.isfinite(state).all():
                    failure = 'NONFINITE'
            if data.warning.number.any():
                failure = 'ENGINE_WARNING ' + str(np.flatnonzero(data.warning.number).tolist())
            if failure:
                break
            vel = np.zeros(6)
            mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_BODY, boat, vel, 0)
            max_boat_speed = max(max_boat_speed, float(np.linalg.norm(vel[3:5])))
            mission = scene.mission
            stage = mission.stage.value if mission is not None else 'SORTIE'
            if not stage_times or stage_times[-1][0] != stage:
                stage_times.append((stage, round(float(data.time), 2)))
                if progress:
                    print(f'  {key}: {stage} @ {data.time:.1f} s', flush=True)
            if data.time >= next_sample:
                next_sample = data.time + SAMPLE_SECONDS
                if mission is not None and stage == 'TOW':
                    sums = {k: v / accum_steps for k, v in accum.items()}
                    window.append(dict(
                        t=float(data.time), sums=sums,
                        P=dict(boat=_momentum(model, data, roots['boat']), human=_momentum(model, data, roots['human'])),
                        grip=float(mission.grip_force()), direction=np.asarray(mission.approach.direction, float),
                        human_speed=float(np.linalg.norm(rd._linear_velocity(model, data, human)[:2]))))
                accum = defaultdict(lambda: np.zeros(3))
                accum_steps = 0
            if done:
                break
    except (ValueError, RuntimeError, FloatingPointError) as error:
        failure = f'{type(error).__name__}: {error}'
    finally:
        tap.close()

    outcome, reason = scene.outcome()
    result = dict(scene=key, name=spec.name, outcome=outcome, reason=reason, sim_time=round(float(data.time), 2),
                  wall_seconds=round(time.perf_counter() - started, 1), stages=stage_times,
                  max_boat_speed=round(max_boat_speed, 3), surface=surface_check,
                  peak={f'{s}.{n}': round(v, 2) for (s, n), v in sorted(peak.items())})
    checks = {}
    checks['A_numeric'] = failure is None
    required = [('boat', 'water.buoyancy'), ('boat', 'water.drag'), ('boat', 'Robot'),
                ('human', 'water.buoyancy'), ('human', 'water.drag')]
    if surface_check['friction_enabled']:
        required.append(('boat', 'water.friction'))
    if surface_check['boat_added_mass']:
        required.append(('boat', 'water.added_mass'))
    if surface_check['human_added_mass']:
        required.append(('human', 'water.added_mass'))
    if surface_check['wind']:
        required += [('boat', 'Wind'), ('human', 'Wind')]
    missing = [f'{s}.{n}' for s, n in required if peak.get((s, n), 0.) <= 0.]
    checks['B_wiring'] = not missing
    result['missing_forces'] = missing
    checks['C_surface'] = (surface_check['water_parts'] == 1 and surface_check['robot_cutoff_uses_water']
                           and surface_check['boat_target'] and surface_check['human_target'])
    result['tow'] = tow_balance(window, weight)
    if result['tow'] is None:
        checks['D_tow'] = None
    else:
        t = result['tow']
        checks['D_tow'] = (t['grip_read_N'] > 0 and abs(t['grip_inferred_N'] - t['grip_read_N']) <= GRIP_TOLERANCE * t['grip_read_N']
                           and t['internal_residual_N'] <= GRIP_TOLERANCE * t['grip_read_N'])
    result['checks'] = checks
    result['passed'] = failure is None and all(v is not False for v in checks.values())
    result['failure'] = failure
    return result


def tow_balance(window, weight):
    """견인 단계에서 사람 수평 속도의 STEADY_SECONDS 평균이 가장 큰 구간의 힘 나눔 (진행 방향 성분, N)."""
    if len(window) < 3:
        return None
    width = max(2, int(round(STEADY_SECONDS / SAMPLE_SECONDS)))
    if len(window) <= width:
        width = len(window) - 1
    speeds = np.array([w['human_speed'] for w in window])
    means = np.convolve(speeds, np.ones(width) / width, mode='valid')
    start = int(np.argmax(means))
    seg = window[start:start + width + 1]
    first, last = seg[0], seg[-1]
    duration = last['t'] - first['t']
    if duration <= 0:
        return None
    direction = np.array([*first['direction'], 0.])
    mean = defaultdict(lambda: np.zeros(3))
    for w in seg[1:]:          # 각 표본은 직전 표본 이후 스텝들의 평균
        for k, v in w['sums'].items():
            mean[k] += v / (len(seg) - 1)
    out = {'window_s': [round(first['t'], 2), round(last['t'], 2)],
           'human_speed_m_s': round(float(np.mean([w['human_speed'] for w in seg])), 3)}
    constraint = {}
    for system in ('boat', 'human'):
        applied = sum((v for (s, _), v in mean.items() if s == system), np.zeros(3))
        dP = (last['P'][system] - first['P'][system]) / duration
        constraint[system] = dP - applied - weight[system]
        out[system] = {name: round(float(v @ direction), 2) for (s, name), v in sorted(mean.items()) if s == system}
        out[system]['inertia(dP/dt)'] = round(float(dP @ direction), 2)
        out[system]['constraint'] = round(float(constraint[system] @ direction), 2)
    grip_read = float(np.mean([w['grip'] for w in seg]))
    out['grip_read_N'] = round(grip_read, 2)
    out['grip_inferred_N'] = round(float(np.linalg.norm(constraint['human'][:2])), 2)
    out['internal_residual_N'] = round(float(np.linalg.norm((constraint['human'] + constraint['boat'])[:2])), 2)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--scenes', nargs='+', choices=tuple(SCENES), default=DEFAULT_SCENES)
    parser.add_argument('--time-limit', type=float, default=None, help='장면 제한 시뮬 시간 [s] (기본 대시보드 값)')
    parser.add_argument('--json', help='결과를 이 파일에 저장')
    parser.add_argument('--progress', action='store_true')
    args = parser.parse_args()
    results = []
    for key in args.scenes:
        result = check_scene(key, SCENES[key], args.time_limit, args.progress)
        results.append(result)
        print(json.dumps(result, ensure_ascii=False, default=lambda v: v.tolist() if isinstance(v, np.ndarray) else str(v)),
              flush=True)
    if args.json:
        Path(args.json).write_text(json.dumps(results, ensure_ascii=False, indent=1,
                                              default=lambda v: v.tolist() if isinstance(v, np.ndarray) else str(v)),
                                   encoding='utf-8')
    return 0 if all(r['passed'] for r in results) else 1


if __name__ == '__main__':
    raise SystemExit(main())
