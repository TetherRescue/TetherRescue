"""잡기 구조 결과 대시보드 (가영, 2026-12-07).

여러 시나리오(출발 위치·잡은 뒤 자세·파도)를 창 없이 돌려 결과를 모으고, 표와 그래프로 비교한다.

  python -m sim.world.results_dashboard              # 창을 열고 [시나리오 실행] 또는 [결과 열기]
  python -m sim.world.results_dashboard --run        # 창 없이 기본 시나리오를 돌려 results/dashboard/ 에 저장
  python -m sim.world.results_dashboard 결과.json      # 저장한 결과를 창으로 보기
  python -m sim.world.results_dashboard --play 0     # 기본 묶음 0번 시나리오를 MuJoCo 화면으로 시연 (--speed 2)

창 구성: 위 = 시나리오별 요약 표 (결과·전체 시간·잡은 시각·평균/정속 견인 속도·최대 배 기울기·최저 머리 높이·최대 잡기 힘),
[시연 보기] = 표에서 고른 시나리오를 MuJoCo 화면(따로 뜨는 창)으로 재생. 잡은 뒤 머리 위로 모인 팔까지 그린다.
아래 왼쪽 = 시나리오별 정속 견인 속도 막대 (색 = 결과, 점선 = 견인 목표), 아래 오른쪽 = 표에서 고른 시나리오의 시간별 그래프
(사람·배 속도 / 배 기울기 / 머리 높이 / 잡기 힘, 잡은 시각 세로선).
시나리오는 hold_mission.build_hold_mission (잡기 구조 단독 시험 장면)을 쓴다. 결과 파일은 results/ (git 에 안 올림).
"""

from dataclasses import asdict, dataclass, field
import json
import math
import os
import time

import numpy as np

from sim import config

RESULTS_DIR = os.path.join('results', 'dashboard')
SAMPLE_SECONDS = .1   # 시간별 기록 간격 [s]
STEADY_SECONDS = 3.  # 정속 견인 속도를 재는 이동 평균 폭 [s]
TIME_LIMIT = 150.     # 시나리오 하나 최대 시뮬 시간 [s] (hold_mission 시험과 같음)
WAVES = {'calm': 'WAVES_CALM', 'default': 'WAVES_DEFAULT'}   # 이름 → config.WaterParams 값 이름


@dataclass(frozen=True)
class RunSpec:
    """시나리오 하나. start: 배 출발 위치 [m] (사람은 원점), after_grab: 잡은 뒤 자세 (Struggle.AFTER_GRAB 중 stand·free·supine),
    waves: WAVES 의 이름."""
    name: str
    start: tuple = (8., 3.)
    after_grab: str = 'supine'
    waves: str = 'calm'

    def __post_init__(self):
        if self.waves not in WAVES:
            raise ValueError(f'waves 는 {tuple(WAVES)} 중 하나 (지금 {self.waves!r})')
        if self.after_grab not in ('stand', 'free', 'supine'):
            raise ValueError("after_grab 은 'stand'·'free'·'supine' 중 하나")


# 기본 묶음: 출발 위치 3곳 (supine, 지금 기본 자세) + 잡은 뒤 자세 비교 (동경 12-07 측정과 같은 조건) + 파도
DEFAULT_RUNS = (
    RunSpec('기본 (8, 3)'),
    RunSpec('먼 출발 (15, 3)', start=(15., 3.)),
    RunSpec('반대쪽 (5, -4)', start=(5., -4.)),
    RunSpec('자세 free', after_grab='free'),
    RunSpec('자세 stand', after_grab='stand'),
    RunSpec('파도 기본', waves='default'),
)


@dataclass
class RunResult:
    spec: dict
    result: str                 # COMPLETE · FAILED · TIMEOUT
    failure: str = ''
    total_time: float = 0.
    grab_time: float = None
    tow_speed: float = None     # 잡은 뒤 견인 방향 이동 거리 / 걸린 시간 [m/s] (출발·멈춤 포함 평균)
    steady_speed: float = None  # 잡은 뒤 사람 속도의 STEADY_SECONDS 이동 평균 최댓값 [m/s] (정속 견인 속도)
    max_tilt: float = None      # 잡은 뒤 배 최대 기울기 [deg]
    min_head: float = None      # 잡은 뒤 머리 중심 최저 높이: 수면 위 [m]
    max_force: float = None     # 잡은 뒤 최대 잡기 힘 [N]
    wall_seconds: float = 0.
    series: dict = field(default_factory=dict)   # 이름 → 값 목록 (time 과 길이 같음)

    SUMMARY = (('result', '결과'), ('total_time', '전체 [s]'), ('grab_time', '잡은 시각 [s]'),
               ('tow_speed', '평균 견인 [m/s]'), ('steady_speed', '정속 견인 [m/s]'), ('max_tilt', '최대 기울기 [°]'), ('min_head', '최저 머리 [m]'),
               ('max_force', '최대 잡기 힘 [N]'))


def run_scenario(spec, *, time_limit=TIME_LIMIT, progress=None):
    """시나리오 하나를 창 없이 돌려 RunResult 를 돌려준다. progress(시뮬 시간) 를 주면 0.5초마다 부른다."""
    from sim.world.hold_mission import HoldSettings, build_hold_mission
    from sim.world.struggle import Struggle

    started = time.perf_counter()
    waves = tuple(getattr(config.WaterParams, WAVES[spec.waves]))
    mission = build_hold_mission(start=tuple(spec.start), waves=waves, hold=HoldSettings(after_grab=spec.after_grab))
    model, data = mission.world.model, mission.world.data
    boat = model.body(config.Names.BOAT_BODY).id
    human = model.body(config.Names.HUMAN_BODY).id
    struggle = next(part for part in mission.world.parts if isinstance(part, Struggle))
    head_b = np.asarray(config.Human.HEAD_POS_B) * struggle.human.length_scale
    series = {key: [] for key in ('time', 'boat_speed', 'human_speed', 'tilt', 'head', 'force', 'progress', 'held')}
    next_sample = next_progress = 0.
    while data.time < time_limit and not mission.arrived and not mission.failed:
        mission.step()
        if data.time >= next_sample:
            next_sample = data.time + SAMPLE_SECONDS
            state = mission.readings()
            head = data.xpos[human] + data.xmat[human].reshape(3, 3) @ head_b
            series['time'].append(round(float(data.time), 3))
            series['boat_speed'].append(float(np.linalg.norm(_linear_velocity(model, data, boat)[:2])))
            series['human_speed'].append(float(state.get('human_speed', 0.)))
            series['tilt'].append(math.degrees(math.acos(float(np.clip(data.xmat[boat][8], -1., 1.)))))
            series['head'].append(float(head[2] - config.WaterParams.SURFACE_Z))
            series['force'].append(float(state.get('tension', 0.)))
            series['progress'].append(float(state.get('tow_progress', 0.)))
            series['held'].append(bool(state.get('held', False)))
        if progress is not None and data.time >= next_progress:
            next_progress = data.time + .5
            progress(float(data.time))
    if mission.arrived:
        result, failure = 'COMPLETE', ''
    elif mission.failed:
        result, failure = 'FAILED', f'{mission.failure.code.value}: {mission.failure.message}'
    else:
        result, failure = 'TIMEOUT', f'{time_limit:.0f} s 안에 끝나지 않음 (단계 {mission.stage.value})'
    out = RunResult(spec=asdict(spec), result=result, failure=failure, total_time=round(float(data.time), 2),
                    wall_seconds=round(time.perf_counter() - started, 1), series=series)
    out.grab_time = None if mission.grab_time is None else round(float(mission.grab_time), 2)
    _summarize(out)
    return out


def _linear_velocity(model, data, body):
    import mujoco

    velocity = np.zeros(6)
    mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_BODY, body, velocity, 0)
    return velocity[3:]


def _summarize(result):
    """시간별 기록에서 잡은 뒤 요약값을 채운다."""
    s = result.series
    held = [i for i, h in enumerate(s['held']) if h]
    if not held or result.grab_time is None:
        return result
    i0 = held[0]
    duration = s['time'][-1] - s['time'][i0]
    if duration > 0:
        result.tow_speed = round((s['progress'][-1] - s['progress'][i0]) / duration, 3)
    width = max(1, int(round(STEADY_SECONDS / SAMPLE_SECONDS)))
    speeds = np.asarray(s['human_speed'][i0:], dtype=float)
    if len(speeds) >= width:
        result.steady_speed = round(float(np.convolve(speeds, np.ones(width) / width, mode='valid').max()), 3)
    result.max_tilt = round(max(s['tilt'][i0:]), 1)
    result.min_head = round(min(s['head'][i0:]), 3)
    result.max_force = round(max(s['force'][i0:]), 1)
    return result


def run_batch(specs=DEFAULT_RUNS, *, time_limit=TIME_LIMIT, progress=None):
    """여러 시나리오를 차례로 돌린다. progress(번호, 이름, 시뮬 시간) 를 주면 진행을 알린다."""
    results = []
    for index, spec in enumerate(specs):
        callback = None if progress is None else (lambda t, i=index, n=spec.name: progress(i, n, t))
        results.append(run_scenario(spec, time_limit=time_limit, progress=callback))
    return results


def save_results(results, path=None):
    """결과를 JSON 으로 저장하고 경로를 돌려준다. 경로를 안 주면 results/dashboard/날짜-시각.json."""
    if path is None:
        os.makedirs(RESULTS_DIR, exist_ok=True)
        path = os.path.join(RESULTS_DIR, time.strftime('%Y%m%d-%H%M%S') + '.json')
    with open(path, 'w', encoding='utf-8') as file:
        json.dump({'saved': time.strftime('%Y-%m-%d %H:%M:%S'), 'runs': [asdict(r) for r in results]},
                  file, ensure_ascii=False)
    return path


def load_results(path):
    with open(path, encoding='utf-8') as file:
        payload = json.load(file)
    return [RunResult(**run) for run in payload['runs']]


def latest_results_path():
    """results/dashboard/ 에서 가장 최근 결과 파일 (없으면 None)."""
    if not os.path.isdir(RESULTS_DIR):
        return None
    files = sorted(f for f in os.listdir(RESULTS_DIR) if f.endswith('.json'))
    return os.path.join(RESULTS_DIR, files[-1]) if files else None


# ── 시연 (MuJoCo 화면) ───────────────────────────────────────

def play_scenario(spec, *, speed=2., no_shadow=False):
    """시나리오 하나를 MuJoCo 화면으로 실시간 재생한다 (view_hold 와 같은 화면 + 발버둥 팔 그리기).
    창을 닫으면 끝난다. 끝(COMPLETE·실패) 뒤에도 마지막 장면을 보여 준다."""
    import mujoco
    import mujoco.viewer

    from sim.world.hold_mission import HoldSettings, build_hold_mission
    from sim.world.struggle import Struggle
    from sim.world.view_approach import decorate_goal
    from sim.world.view_hold import FRAME, TEXT_INTERVAL, Playback

    waves = tuple(getattr(config.WaterParams, WAVES[spec.waves]))
    mission = build_hold_mission(start=tuple(spec.start), waves=waves, hold=HoldSettings(after_grab=spec.after_grab))
    world = mission.world
    struggle = next(part for part in world.parts if isinstance(part, Struggle))
    if no_shadow:
        world.model.light_castshadow[:] = 0
    label = (f'start ({spec.start[0]:g}, {spec.start[1]:g})  pose {spec.after_grab}  waves {spec.waves}')
    with mujoco.viewer.launch_passive(world.model, world.data) as viewer:
        viewer.opt.geomgroup[config.Groups.PHYSICS] = 1
        viewer.cam.azimuth, viewer.cam.elevation = 100, -30
        playback = Playback(speed, world.model.opt.timestep)
        text_due = 0.
        while viewer.is_running():
            started = time.monotonic()
            with viewer.lock():
                if not mission.failed and not mission.arrived and world.data.time < TIME_LIMIT:
                    playback.advance(mission.step)
                if mission.failed and mission.display_data is not world.data:
                    mujoco.mj_copyData(world.data, world.model, mission.display_data)
                decorate_goal(mission, viewer.user_scn)
                struggle.draw(viewer.user_scn, world.model, world.data)   # 발버둥·잡은 뒤 팔
                boat, person = world.data.xpos[mission.robot.body_id], world.data.xpos[mission.human_body]
                viewer.cam.lookat[:] = (boat + person) / 2
                viewer.cam.distance = max(6., .9 * float(np.linalg.norm(boat[:2] - person[:2])) + 4.)
            if started >= text_due:
                text_due = started + TEXT_INTERVAL
                state = mission.readings()
                status = (mission.failure.code.value if mission.failed else 'COMPLETE' if mission.arrived
                          else 'TIMEOUT' if world.data.time >= TIME_LIMIT else state['phase'])
                viewer.set_texts([(mujoco.mjtFontScale.mjFONTSCALE_150, mujoco.mjtGridPos.mjGRID_TOPLEFT,
                                   f'RESCUE DEMO (x{speed:g})\n{label}\nPhase\nTime\nHeld\nPerson speed\nGrip force',
                                   f"\n\n{status}\n{world.data.time:.1f} s\n{state['held']}"
                                   f"\n{state['human_speed']:.2f} m/s\n{state['tension']:.0f} N")])
            viewer.sync()
            time.sleep(max(0., FRAME - (time.monotonic() - started)))


def spawn_player(spec, speed=2.):
    """시연 화면을 따로 프로세스로 연다 (tkinter 창과 MuJoCo 창이 서로 막지 않게)."""
    import subprocess
    import sys

    env = dict(os.environ)
    env.setdefault('MUJOCO_GL', 'glfw')
    return subprocess.Popen([sys.executable, '-m', 'sim.world.results_dashboard', '--play-spec',
                             json.dumps(asdict(spec), ensure_ascii=False), '--speed', str(speed)], env=env)


# ── 창 ──────────────────────────────────────────────────────

def _korean_font_path():
    for path in (os.path.join(os.path.expanduser('~'), '.local', 'share', 'fonts', 'malgun.ttf'),
                 '/mnt/c/Windows/Fonts/malgun.ttf'):
        if os.path.isfile(path):
            return path
    return None


def _setup_matplotlib_font():
    """그래프 한글: 맑은 고딕이 있으면 쓴다 (없으면 기본 글꼴, 한글이 네모로 나올 수 있음)."""
    from matplotlib import font_manager, rcParams

    path = _korean_font_path()
    if path is None:
        return None
    font_manager.fontManager.addfont(path)
    name = font_manager.FontProperties(fname=path).get_name()
    rcParams['font.family'] = name
    rcParams['axes.unicode_minus'] = False
    return name


def _fmt(value):
    if value is None:
        return '-'
    if isinstance(value, float):
        return f'{value:.2f}'
    return str(value)


class Dashboard:
    """결과 대시보드 창 (tkinter + matplotlib)."""

    COLORS = {'COMPLETE': '#2a9d5c', 'FAILED': '#d1495b', 'TIMEOUT': '#e0a030'}

    def __init__(self, root, results=(), source=''):
        import tkinter as tk
        from tkinter import ttk
        import matplotlib
        matplotlib.use('TkAgg')
        from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
        from matplotlib.figure import Figure

        _setup_matplotlib_font()
        try:
            from sim.run_sim import _apply_korean_font, _ensure_korean_font
            _ensure_korean_font()
            _apply_korean_font(root)
        except Exception:   # 글꼴 준비가 안 돼도 창은 연다
            pass
        self.root, self.results, self.source = root, list(results), source
        self._busy = False
        root.title('TetherRescue 결과 대시보드')
        root.geometry('1280x820+60+40')
        # WSLg 에서 창이 작업 표시줄에만 뜨고 화면 뒤에 숨는 일이 있어 처음에 잠깐 맨 앞으로 올린다
        root.lift()
        root.attributes('-topmost', True)
        root.after(800, lambda: root.attributes('-topmost', False))

        bar = ttk.Frame(root, padding=6)
        bar.pack(fill='x')
        self.run_button = ttk.Button(bar, text='시나리오 실행', command=self.run_default)
        self.run_button.pack(side='left')
        ttk.Button(bar, text='결과 열기', command=self.open_file).pack(side='left', padx=4)
        ttk.Button(bar, text='저장', command=self.save_file).pack(side='left')
        ttk.Separator(bar, orient='vertical').pack(side='left', fill='y', padx=8)
        ttk.Button(bar, text='▶ 시연 보기', command=self.play_selected).pack(side='left')
        ttk.Label(bar, text=' 배속').pack(side='left')
        self.speed = tk.StringVar(value='2')
        ttk.Combobox(bar, textvariable=self.speed, values=('1', '2', '3', '5'), width=3,
                     state='readonly').pack(side='left')
        self.status = tk.StringVar(value='')
        ttk.Label(bar, textvariable=self.status).pack(side='left', padx=12)

        columns = ('name',) + tuple(key for key, _ in RunResult.SUMMARY)
        self.table = ttk.Treeview(root, columns=columns, show='headings', height=7, selectmode='browse')
        self.table.heading('name', text='시나리오')
        self.table.column('name', width=170, anchor='w')
        for key, label in RunResult.SUMMARY:
            self.table.heading(key, text=label)
            self.table.column(key, width=125, anchor='center')
        for result, color in self.COLORS.items():
            self.table.tag_configure(result, foreground=color)
        self.table.pack(fill='x', padx=6)
        self.table.bind('<<TreeviewSelect>>', lambda _event: self.draw_selected())
        self.detail = tk.StringVar(value='')
        ttk.Label(root, textvariable=self.detail, foreground='#d1495b', padding=(6, 2)).pack(fill='x')

        self.figure = Figure(figsize=(12, 5.6), dpi=100)
        self.canvas = FigureCanvasTkAgg(self.figure, master=root)
        self.canvas.get_tk_widget().pack(fill='both', expand=True)
        self.refresh()

    # ── 데이터 ──
    def set_results(self, results, source=''):
        self.results, self.source = list(results), source
        self.refresh()

    def refresh(self):
        self.table.delete(*self.table.get_children())
        for index, result in enumerate(self.results):
            values = (result.spec['name'],) + tuple(_fmt(getattr(result, key)) for key, _ in RunResult.SUMMARY)
            self.table.insert('', 'end', iid=str(index), values=values, tags=(result.result,))
        if self.results:
            self.table.selection_set('0')
        self.status.set(f'{len(self.results)}개 시나리오  {self.source}' if self.results
                        else '결과 없음 — [시나리오 실행] 또는 [결과 열기]')
        self.draw_selected()

    def selected(self):
        chosen = self.table.selection()
        return self.results[int(chosen[0])] if chosen and self.results else None

    # ── 그래프 ──
    def draw_selected(self):
        self.figure.clear()
        grid = self.figure.add_gridspec(4, 2, width_ratios=(1, 1.6), hspace=.55, wspace=.25)
        self._draw_bars(self.figure.add_subplot(grid[:, 0]))
        result = self.selected()
        self.detail.set('' if result is None or not result.failure else f'실패 이유: {result.failure}')
        if result is not None and result.series.get('time'):
            self._draw_series(result, [self.figure.add_subplot(grid[i, 1]) for i in range(4)])
        self.canvas.draw_idle()

    def _draw_bars(self, ax):
        ax.set_title('시나리오별 정속 견인 속도 (색: 결과)')
        if not self.results:
            ax.text(.5, .5, '결과 없음', ha='center', va='center', transform=ax.transAxes)
            ax.set_axis_off()
            return
        names = [r.spec['name'] for r in self.results][::-1]
        speeds = [(r.steady_speed or 0.) for r in self.results][::-1]
        colors = [self.COLORS.get(r.result, '#888') for r in self.results][::-1]
        ax.barh(names, speeds, color=colors)
        for y, (speed, r) in enumerate(zip(speeds, self.results[::-1])):
            ax.text(speed, y, f' {speed:.2f}' if r.steady_speed is not None else f' {r.result}', va='center', fontsize=9)
        from sim.world.hold_mission import TOW_SPEED
        ax.axvline(TOW_SPEED, color='#555', linestyle='--', linewidth=1)
        ax.text(TOW_SPEED, -.45, f' 목표 {TOW_SPEED:.1f}', fontsize=8, color='#555', va='bottom')
        ax.set_xlabel('m/s')
        ax.set_xlim(0, max(max(speeds), TOW_SPEED) * 1.25 + .05)

    def _draw_series(self, result, axes):
        s = result.series
        t = s['time']
        speed, tilt, head, force = axes
        speed.plot(t, s['human_speed'], label='사람', color='#2c7fb8')
        speed.plot(t, s['boat_speed'], label='배', color='#f28e2b', alpha=.8)
        speed.set_ylabel('속도 [m/s]')
        speed.legend(loc='upper left', fontsize=8, ncol=2)
        speed.set_title(f"{result.spec['name']} — {result.result}, {result.total_time:.1f} s")
        tilt.plot(t, s['tilt'], color='#7b4ea3')
        tilt.set_ylabel('배 기울기 [°]')
        head.plot(t, s['head'], color='#2a9d5c')
        head.axhline(0, color='#2c7fb8', linewidth=.8)
        head.set_ylabel('머리 [m]')
        force.plot(t, s['force'], color='#d1495b')
        force.set_ylabel('잡기 힘 [N]')
        force.set_xlabel('시간 [s]')
        for ax in axes:
            ax.grid(alpha=.3)
            ax.tick_params(labelsize=8)
            if result.grab_time is not None:
                ax.axvline(result.grab_time, color='#555', linestyle=':', linewidth=1)

    # ── 버튼 ──
    def run_default(self, specs=DEFAULT_RUNS):
        """기본 시나리오를 별도 스레드에서 돌린다 (창은 계속 움직임). 끝나면 저장하고 표를 바꾼다."""
        import threading

        if self._busy:
            return
        self._busy = True
        self.run_button.state(['disabled'])
        box = {}

        def progress(index, name, sim_time):
            box['text'] = f'실행 중 {index + 1}/{len(specs)}: {name}  (시뮬 {sim_time:.0f} s)'

        def work():
            try:
                results = run_batch(specs, progress=progress)
                box['done'] = (results, save_results(results))
            except Exception as error:   # 창에 알리고 계속
                box['error'] = repr(error)

        def poll():
            if 'text' in box:
                self.status.set(box['text'])
            if 'done' in box or 'error' in box:
                self._busy = False
                self.run_button.state(['!disabled'])
                if 'error' in box:
                    self.status.set(f'실행 실패: {box["error"]}')
                else:
                    results, path = box['done']
                    self.set_results(results, source=path)
                return
            self.root.after(300, poll)

        threading.Thread(target=work, daemon=True).start()
        poll()

    def play_selected(self):
        result = self.selected()
        if result is None:
            self.status.set('표에서 시연할 시나리오를 고르세요')
            return
        spec = RunSpec(**{**result.spec, 'start': tuple(result.spec['start'])})
        spawn_player(spec, float(self.speed.get()))
        self.status.set(f"시연 창 여는 중: {spec.name} (MuJoCo 창이 따로 뜹니다, 처음 몇 초 걸림)")

    def open_file(self):
        from tkinter import filedialog

        path = filedialog.askopenfilename(initialdir=RESULTS_DIR if os.path.isdir(RESULTS_DIR) else '.',
                                          filetypes=[('결과 JSON', '*.json')])
        if path:
            self.set_results(load_results(path), source=path)

    def save_file(self):
        if self.results:
            self.status.set(f'저장함: {save_results(self.results)}')


def main(argv=None):
    import argparse

    parser = argparse.ArgumentParser(description='잡기 구조 결과 대시보드')
    parser.add_argument('path', nargs='?', help='열 결과 JSON (생략하면 results/dashboard/ 의 가장 최근 파일)')
    parser.add_argument('--run', action='store_true', help='창 없이 기본 시나리오를 돌려 저장만 한다')
    parser.add_argument('--play', type=int, metavar='N', help='기본 묶음 N번 시나리오를 MuJoCo 화면으로 시연')
    parser.add_argument('--play-spec', help=argparse.SUPPRESS)   # [시연 보기] 버튼이 넘기는 RunSpec JSON
    parser.add_argument('--speed', type=float, default=2., help='시연 배속')
    parser.add_argument('--no-shadow', action='store_true', help='시연 화면 그림자 끔 (화면이 끊길 때)')
    args = parser.parse_args(argv)
    if args.play is not None or args.play_spec:
        os.environ.setdefault('MUJOCO_GL', 'glfw')
        if args.play_spec:
            raw = json.loads(args.play_spec)
            spec = RunSpec(**{**raw, 'start': tuple(raw['start'])})
        else:
            spec = DEFAULT_RUNS[args.play]
        play_scenario(spec, speed=args.speed, no_shadow=args.no_shadow)
        return
    if args.run:
        def progress(index, name, sim_time):
            if sim_time % 10 < .5:   # 10초마다 한 줄
                print(f'[{index + 1}/{len(DEFAULT_RUNS)}] {name}  시뮬 {sim_time:5.1f} s', flush=True)

        results = run_batch(progress=progress)
        for r in results:
            print(f"{r.spec['name']:14s} {r.result:8s} 전체 {r.total_time:6.1f} s  견인 평균 {_fmt(r.tow_speed)}·정속 {_fmt(r.steady_speed)} m/s  "
                  f"기울기 {_fmt(r.max_tilt)}°  머리 {_fmt(r.min_head)} m  {r.failure}")
        print('저장:', save_results(results))
        return
    import tkinter as tk

    path = args.path or latest_results_path()
    results = load_results(path) if path else []
    root = tk.Tk()
    Dashboard(root, results, source=path or '')
    root.mainloop()


if __name__ == '__main__':
    main()
