"""정답 검출기와 YOLO 검출기로 같은 구조를 여러 번 돌려 비교한다 (담당: 동경).

    python tools/detector_eval.py --pose-model results/vision_models/yolo11s-pose-far/weights/best.pt --seeds 5 --jobs 5
    python tools/detector_eval.py --report          # 지금까지 끝난 결과만 표로

run_sim --headless 와 같은 장면·같은 흐름이다 (run_sim.open_session). 번호(seed)마다 아래를 바꾸고, 두 검출기에 똑같이 준다.
  파도 모양(난수 씨앗), 발버둥 시작 박자, 스테레오 오차 씨앗, 바람 방향
  하나개만: 해안–익수자 거리 40~120 m, GPS 오차 0~10 m (월미도는 익수자 자리가 맵에 정해져 있고 GPS 단계가 없다)
날씨: calm 파도 0 / waves 파도 1.0 m / limit 파도 1.5 m + 바람 10 m/s (12/21 회의 종료 기준)
--obstacle-model 을 주면 YOLO 쪽은 장애물도 학습 모델로 찾는다 (정답 쪽은 정답 영상).
하나개는 바위에 닿은 시간과 물놀이 사람에게 가장 가까웠던 거리(배 가운데 ↔ 몸통)도 남긴다.
결과는 한 번마다 --out 폴더에 JSON 으로 남고, 이미 있는 것은 건너뛴다.
월미도의 정답 방식은 카메라 없이 익수자 실제 위치로 접근한다 → 감지 시각이 없다.
"""
import argparse
import json
import math
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

WEATHER = {'calm': (0., 0.), 'waves': (1., 0.), 'limit': (1.5, 10.)}
MAPS, DETECTORS = ('hanagae', 'wolmido'), ('truth', 'yolo')
TIMEOUT = {'hanagae': 600., 'wolmido': 400.}
PERSON_NEAR = 1.0   # 배 가운데가 사람 몸통에 이만큼 [m] 안이면 부딪힌 것으로 본다 (배 반폭 0.6 m). 사람은 화면 전용이라 접촉이 없다
WRONG_PLACE = 5.   # 구조를 시작할 때 목표가 익수자에서 이보다 [m] 멀면 엉뚱한 곳에서 시작한 것


def situation(map_name, weather, seed):
    """번호 → 바꾸는 값. 검출기와 상관없이 같다."""
    rng = np.random.default_rng([seed, MAPS.index(map_name), list(WEATHER).index(weather)])
    angle, error = rng.uniform(0, 2 * math.pi), 10. * math.sqrt(rng.uniform())
    return dict(victim_range=round(float(rng.uniform(40, 120)), 1), wind_dir=round(float(rng.uniform(0, 360))),
                gps=(error * math.cos(angle), error * math.sin(angle)), phase=float(rng.uniform(0, 2 * math.pi)),
                sea_seed=int(rng.integers(1, 10_000)), stereo_seed=int(rng.integers(1, 10_000)))


class Obstacles:
    """배가 바위에 닿은 시간 [s], 물놀이 사람 몸통까지 가장 가까웠던 거리 [m] 와 PERSON_NEAR 안에 든 횟수."""

    def __init__(self, session):
        from sim.robot.obstacle_detector import rock_geoms
        from sim.robot.obstacle import SWIMMERS
        model = session.world.model
        self.data, self.dt, self.boat = session.world.data, model.opt.timestep, session.sortie.robot.body_id
        self.root, self.rock = model.body_rootid[model.geom_bodyid], rock_geoms(model)
        self.people = [i for i in range(model.nbody) if model.body(i).name.startswith(SWIMMERS)
                       and model.body(i).name.rsplit('_', 1)[1].isdigit()]
        self.rock_seconds, self.nearest, self.passes, self.inside = 0., math.inf, 0, set()

    def step(self):
        d = self.data
        for a, b in d.contact.geom[:d.ncon]:
            if (self.rock[a] and self.root[b] == self.boat) or (self.rock[b] and self.root[a] == self.boat):
                self.rock_seconds += self.dt
                break
        away = np.linalg.norm(d.xpos[self.people, :2] - d.xpos[self.boat, :2], axis=1)
        self.nearest = min(self.nearest, float(away.min()))
        now = set(np.flatnonzero(away < PERSON_NEAR))
        self.passes += len(now - self.inside)
        self.inside = now


def open_run(map_name, weather, seed, detector, weights, obstacle_model=None):
    from dataclasses import replace

    from sim import run_sim
    from sim.water.sea import FastSea
    from sim.world import coast_map, view_wolmido
    from sim.world.struggle import Struggle

    case = situation(map_name, weather, seed)
    coast_map.HANAGAE_SEED = case['sea_seed']
    view_wolmido.wolmido_sea = lambda hs: FastSea('irregular', hs=hs, tp=coast_map.HANAGAE_TP,
                                                  spread_deg=coast_map.HANAGAE_SPREAD_DEG, seed=case['sea_seed'])
    args = argparse.Namespace(launch_delay=3., victim_range=case['victim_range'], detector=detector, pose_model=weights,
                              obstacle_model=obstacle_model if detector == 'yolo' and map_name == 'hanagae' else None)
    session = run_sim.open_session(run_sim.SceneSetup(map_name), args)
    wave, wind = WEATHER[weather]
    run_sim.apply_controls(session, dict(wave_height=wave, wind_speed=wind, wind_dir=float(case['wind_dir'])))
    next(part for part in session.world.parts if isinstance(part, Struggle)).phase = case['phase']
    if map_name == 'hanagae':
        sortie = session.sortie
        sortie.settings = replace(sortie.settings, person_camera=replace(sortie.settings.person_camera, seed=case['stereo_seed']))
        x, y = session.world.data.xpos[sortie.human.body_id, :2]
        sortie.set_gps(x + case['gps'][0], y + case['gps'][1])
    elif detector == 'yolo':
        camera = session.mission.person_camera
        camera.settings = replace(camera.settings, seed=case['stereo_seed'])
        camera.reset()
    return session, case


def run(job):
    map_name, weather, seed, detector, weights, obstacle_model, path = job
    started, row = time.time(), dict(map=map_name, weather=weather, seed=seed, detector=detector)
    try:
        session, case = open_run(map_name, weather, seed, detector, weights, obstacle_model)
        row.update(case)
        data, sortie = session.world.data, getattr(session, 'sortie', None)
        victim = session.world.model.body('human').id
        first_seen = rescue_at = wrong_start = None
        near = Obstacles(session) if map_name == 'hanagae' else None
        while data.time < TIMEOUT[map_name]:
            done = session.step()
            if near is not None:
                near.step()
            mission = session.mission if sortie is None else sortie.mission
            camera = mission.person_camera if sortie is None else sortie.person_camera
            if first_seen is None and detector == 'truth' and camera is not None and camera.detection is not None:
                first_seen = float(data.time)
            if rescue_at is None and mission is not None:
                rescue_at = float(data.time)
                if sortie is not None and sortie.settings.aim == 'camera':
                    wrong_start = bool(np.linalg.norm(camera.initial_guess - data.xpos[victim, :2]) > WRONG_PLACE)
            if not np.isfinite(data.qpos).all():
                raise RuntimeError('비정상 물리 상태')
            if done:
                break
        failure = (mission.failure if mission is not None else None) or (None if sortie is None else sortie.failure)
        ok = bool(mission is not None and mission.arrived and not mission.failed)
        row.update(ok=ok, time=float(data.time), rescue_at=rescue_at, wrong_start=wrong_start, first_seen=first_seen,
                   failure=None if ok else 'TIMEOUT' if failure is None else f'{failure.code.value} [{failure.stage}]')
        if near is not None:
            row.update(rock_seconds=round(near.rock_seconds, 2), person_nearest=round(near.nearest, 2), person_passes=near.passes)
        if hasattr(session.world, 'obstacle_sensor'):
            row['obstacles'] = session.world.obstacle_sensor.stats
        if detector == 'yolo':
            stats = session.person_detector.stats
            row.update(first_seen=stats['first'], danger_at=stats['danger'], frames=stats['frames'], picked=stats['picked'],
                       wrong=stats['wrong'], released=stats['released'])
    except Exception as error:   # 한 번이 죽어도 나머지는 계속한다. 실패로 세지 않고 ERROR 로 따로 보인다
        import traceback
        row.update(ok=None, failure=f'ERROR {error!r}', traceback=traceback.format_exc())
    row['wall'] = round(time.time() - started, 1)
    Path(path).write_text(json.dumps(row, ensure_ascii=False, indent=1, default=float))
    print(f"{map_name:8s} {weather:6s} #{seed} {detector:5s} {'성공' if row['ok'] else row['failure']} "
          f"{row.get('time', 0):.0f}초 (실제 {row['wall']:.0f}초)", flush=True)
    return row


def report(folder):
    rows = [json.loads(p.read_text()) for p in sorted(Path(folder).glob('*.json'))]
    middle = lambda values: '-' if not values else f'{np.median(values):.1f}'   # noqa: E731
    lines = ['| 맵 | 날씨 | 검출기 | 성공 | 완료 시간 중앙값 [초] | 첫 감지 중앙값 [초] | 잘못 고른 장 | 엉뚱한 곳에서 구조 시작 | 바위에 닿은 회 (총 초) | 사람과 부딪힌 횟수 | 실패 이유 |',
             '| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |']
    for m in MAPS:
        for w in WEATHER:
            for d in DETECTORS:
                group = [r for r in rows if (r['map'], r['weather'], r['detector']) == (m, w, d)]
                if not group:
                    continue
                good = [r for r in group if r['ok']]
                picked = sum(r.get('picked', 0) for r in group)
                touched = [r['rock_seconds'] for r in group if r.get('rock_seconds')]
                measured = any('rock_seconds' in r for r in group)
                rocks = f'{len(touched)} ({sum(touched):.0f})' if measured else '-'
                people = sum(r.get('person_passes', 0) for r in group) if measured else '-'
                reasons = {}
                for r in group:
                    if not r['ok']:
                        reasons.setdefault(r['failure'], []).append(f"#{r['seed']}")
                lines.append(f"| {m} | {w} | {d} | {len(good)}/{len(group)} | {middle([r['time'] for r in good])} | "
                             f"{middle([r['first_seen'] for r in group if r.get('first_seen') is not None])} | "
                             + (f"{sum(r['wrong'] for r in group if 'wrong' in r)}/{picked}" if picked else '-')
                             + f" | {sum(bool(r.get('wrong_start')) for r in group)} | {rocks} | {people} | "
                             + ('; '.join(f"{k} {' '.join(v)}" for k, v in reasons.items()) or '-') + ' |')
    return '\n'.join(lines)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--pose-model', help='YOLO 가중치 (.pt). 없으면 정답 방식만')
    p.add_argument('--obstacle-model', help='장애물 분할 가중치 (.pt)')
    p.add_argument('--seeds', type=int, default=5)
    p.add_argument('--first-seed', type=int, default=0)
    p.add_argument('--jobs', type=int, default=4)
    p.add_argument('--maps', nargs='+', choices=MAPS, default=MAPS)
    p.add_argument('--weather', nargs='+', choices=tuple(WEATHER), default=tuple(WEATHER))
    p.add_argument('--out', default='results/detector_eval')
    p.add_argument('--report', action='store_true', help='돌리지 않고 표만')
    a = p.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if not a.report:
        os.chdir(ROOT)
        jobs = [(m, w, s, d, a.pose_model, a.obstacle_model, str(out.resolve() / f'{m}_{w}_{s:02d}_{d}.json'))
                for s in range(a.first_seed, a.first_seed + a.seeds) for w in a.weather for m in a.maps
                for d in DETECTORS if d == 'truth' or a.pose_model]
        jobs = [job for job in jobs if not Path(job[-1]).exists()]
        with mp.get_context('spawn').Pool(a.jobs, maxtasksperchild=1) as pool:   # 한 번마다 새 프로세스 (GL·난수 섞이지 않게)
            for _ in pool.imap_unordered(run, jobs):
                pass
    print(report(out))


if __name__ == '__main__':
    main()
