"""맵 설정 창 + 실시간 그래프·결과 대시보드 (2026-12-08 가영).

    python -m sim.world.live_panel              # run_sim 과 같은 옵션 (--map wolmido, --waves ...)

팀 메인 실행(run_sim)과 똑같은 설정 창·시뮬레이션 창을 열고, 설정 창 맨 위 한 줄에 버튼 두 개를 붙인다.
설정 창이 화면보다 길면(월미도) 아래가 잘리지 않게 마우스 휠·스크롤바로 내려 볼 수 있다.
  [실시간 그래프]  파도·바람·배 속도를 조절하면 그 값과 배·사람 속도, 머리 높이, 실제 배속이 바로 그래프에 그려진다.
                  값을 바꾼 순간은 세로 점선과 글자로 표시한다.
  [결과 대시보드]  results_dashboard 창을 같은 화면 안에서 연다 (가장 최근 결과).

run_sim.py(태수 담당)는 고치지 않는다. 설정 창을 만드는 run_sim._build_panel 과 프레임마다 부르는
run_sim.apply_controls 를 이 파일 안에서만 감싸서 쓴다 (install). run_sim 을 그냥 실행하면 예전 그대로다.
"""

import collections
import math

import numpy as np

from sim import config

SAMPLE_SECONDS = .1      # 시뮬 시간 몇 초마다 한 점 [s]
KEEP_SECONDS = 600.      # 그래프에 남기는 시뮬 시간 [s]
REDRAW_MS = 1000         # 그래프 다시 그리는 간격 [ms] (그리기도 시간을 써서 너무 자주 그리면 시뮬이 끊긴다)

# 조절값: state 열쇠 → (이름, 단위, 숫자 형식)
CONTROLS = {
    'wave_height': ('파도', 'm', '{:.2f}'),
    'wind_speed': ('바람', 'm/s', '{:.1f}'),
    'boat_speed': ('배 속도 설정', 'm/s', '{:.1f}'),
    'play_speed': ('재생 배속', 'x', '{:g}'),
    'weather': ('날씨', '', '{}'),
}
FIELDS = ('time', 'wave_height', 'wind_speed', 'boat_set', 'boat_speed', 'human_speed', 'head', 'rate')


def _control_value(state, key):
    from sim import run_sim

    defaults = {'wave_height': 0., 'wind_speed': 0., 'boat_speed': run_sim.BOAT_SPEED_DEFAULT,
                'play_speed': 1., 'weather': 'clear'}
    return state.get(key, defaults[key])


class LiveRecorder:
    """시뮬레이션이 도는 동안 조절값과 측정값을 모은다. 맵이 바뀌어 새 장면이 열리면 처음부터 다시 모은다."""

    def __init__(self):
        self.session = None
        self.title = ''
        self.data = {key: collections.deque() for key in FIELDS}
        self.events = collections.deque()      # (시뮬 시각, 글자): 조절값을 바꾼 순간
        self.version = 0                       # 새 점이 들어올 때마다 1씩 (그래프가 바뀐 게 있을 때만 다시 그리게)
        self._controls = None
        self._next = 0.

    def _start(self, session):
        from sim.world.results_dashboard import local_surface
        from sim.world.struggle import Struggle

        self.session = session
        self.title = getattr(session, 'title', '')
        for values in self.data.values():
            values.clear()
        self.events.clear()
        self._controls = None
        self._next = 0.
        world = session.world
        model = world.model
        self._boat = model.body(config.Names.BOAT_BODY).id
        self._human = model.body(config.Names.HUMAN_BODY).id
        struggle = next((part for part in world.parts if isinstance(part, Struggle)), None)
        scale = struggle.human.length_scale if struggle is not None else 1.
        self._head_b = np.asarray(config.Human.HEAD_POS_B) * scale
        self._surface_at = local_surface(world)
        self.version += 1

    def sample(self, session, state):
        """프레임마다 부른다. 새 장면이면 처음부터, 시뮬 시간이 SAMPLE_SECONDS 지났으면 한 점을 더한다."""
        if session is not self.session:
            self._start(session)
        data = session.world.data
        now = float(data.time)
        if now < self._next - 1.:   # 처음으로(reset) 되돌아갔으면 다시 모은다
            self._start(session)
        controls = {key: _control_value(state, key) for key in CONTROLS}
        if self._controls is not None:
            for key, value in controls.items():
                if value != self._controls[key]:
                    name, unit, form = CONTROLS[key]
                    self.events.append((now, f'{name} {form.format(value)}{unit and " " + unit}'))
        self._controls = controls
        if now < self._next:
            return
        self._next = now + SAMPLE_SECONDS
        model = session.world.model
        head = data.xpos[self._human] + data.xmat[self._human].reshape(3, 3) @ self._head_b
        point = {
            'time': now,
            'wave_height': float(controls['wave_height']),
            'wind_speed': float(controls['wind_speed']),
            'boat_set': float(controls['boat_speed']),
            'boat_speed': _horizontal_speed(model, data, self._boat),
            'human_speed': _horizontal_speed(model, data, self._human),
            'head': float(head[2] - self._surface_at(head[0], head[1], now)),
            'rate': float(state.get('_rate', float('nan'))),
        }
        for key, value in point.items():
            self.data[key].append(value)
        while self.data['time'] and self.data['time'][0] < now - KEEP_SECONDS:
            for values in self.data.values():
                values.popleft()
        while self.events and self.events[0][0] < now - KEEP_SECONDS:
            self.events.popleft()
        self.version += 1


def _horizontal_speed(model, data, body):
    import mujoco

    velocity = np.zeros(6)
    mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_BODY, body, velocity, 0)
    return float(math.hypot(velocity[3], velocity[4]))


class LiveGraph:
    """실시간 그래프 창 (설정 창의 Toplevel). 닫으면 다시 그리기를 멈춘다."""

    def __init__(self, root, recorder):
        import tkinter as tk
        import matplotlib
        matplotlib.use('TkAgg')
        from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
        from matplotlib.figure import Figure

        from sim.world.results_dashboard import THEME, _setup_matplotlib_font

        _setup_matplotlib_font()
        t = THEME
        self.recorder = recorder
        self.window = tk.Toplevel(root)
        self.window.title('TetherRescue 실시간 그래프')
        self.window.geometry('960x760+360+20')
        self.window.configure(bg=t['page'])
        self.window.protocol('WM_DELETE_WINDOW', self.close)
        self.status = tk.StringVar(value='시뮬레이션 창이 열리면 그려집니다')
        tk.Label(self.window, textvariable=self.status, bg=t['page'], fg=t['text2'], anchor='w',
                 padx=14, pady=6).pack(side='bottom', fill='x')
        self.figure = Figure(figsize=(9.6, 7.2), dpi=100, facecolor=t['page'])
        axes = self.figure.subplots(4, 1, sharex=True)
        self.axes = axes
        titles = ('내가 조절한 값', '실제 속도 [m/s]', '머리 높이: 그 자리 수면 위 [m]', '실제 배속 (x)  — 렉 지표')
        for ax, title in zip(axes, titles):
            ax.set_facecolor(t['card'])
            ax.set_title(title, color=t['text'], fontsize=10, loc='left')
            ax.tick_params(colors=t['text2'], labelsize=8)
            ax.grid(color=t['grid'], linewidth=.6)
            for spine in ax.spines.values():
                spine.set_color(t['line'])
        axes[-1].set_xlabel('시뮬레이션 시각 [s]', color=t['text2'], fontsize=9)
        orange, blue, green = t['series2'], t['series1'], '#3ccf55'
        wave_ax = axes[0].twinx()   # 파도 [m] 는 오른쪽 눈금 (바람·배 속도 m/s 와 크기가 달라서)
        wave_ax.tick_params(colors=orange, labelsize=8)
        wave_ax.set_ylabel('파도 [m]', color=orange, fontsize=9)
        self.wave_ax = wave_ax
        self.lines = {
            'wave_height': wave_ax.plot([], [], color=orange, lw=2, label='파도 높이 [m] (오른쪽)')[0],
            'wind_speed': axes[0].plot([], [], color=blue, lw=2, label='바람 [m/s]')[0],
            'boat_set': axes[0].plot([], [], color=green, lw=2, ls='--', label='배 속도 설정 [m/s]')[0],
            'boat_speed': axes[1].plot([], [], color=blue, lw=1.6, label='배')[0],
            'human_speed': axes[1].plot([], [], color=orange, lw=1.6, label='사람')[0],
            'head': axes[2].plot([], [], color=blue, lw=1.6)[0],
            'rate': axes[3].plot([], [], color=green, lw=1.6)[0],
        }
        axes[2].axhline(0, color=t['text2'], lw=.8, ls=':')
        handles = [self.lines[k] for k in ('wind_speed', 'boat_set', 'wave_height')]
        axes[0].legend(handles=handles, loc='upper left', fontsize=8, facecolor=t['card'], edgecolor=t['line'],
                       labelcolor=t['text'])
        axes[1].legend(loc='upper left', fontsize=8, facecolor=t['card'], edgecolor=t['line'], labelcolor=t['text'])
        self._markers = []
        self.figure.subplots_adjust(left=.07, right=.93, top=.96, bottom=.07, hspace=.42)
        self.canvas = FigureCanvasTkAgg(self.figure, master=self.window)
        self.canvas.get_tk_widget().pack(fill='both', expand=True)
        self._drawn = -1
        self._job = None
        self.alive = True
        self.window.lift()
        self.redraw()

    def close(self):
        self.alive = False
        if self._job is not None:
            try:
                self.window.after_cancel(self._job)
            except Exception:
                pass
        self.window.destroy()

    def redraw(self):
        """새 점이 있으면 선을 고쳐 그린다. REDRAW_MS 마다 스스로 다시 부른다."""
        if not self.alive:
            return
        rec = self.recorder
        if rec.version != self._drawn and rec.data['time']:
            self._drawn = rec.version
            times = np.fromiter(rec.data['time'], float)
            for key, line in self.lines.items():
                line.set_data(times, np.fromiter(rec.data[key], float))
            for ax in (*self.axes, self.wave_ax):
                ax.relim()
                ax.autoscale_view()
            self.wave_ax.set_ylim(bottom=0, top=max(.3, float(np.nanmax(np.fromiter(rec.data['wave_height'], float))) * 1.25))
            self.axes[0].set_ylim(bottom=0)
            self.axes[3].set_ylim(bottom=0)
            span = max(times[-1] - times[0], 10.)
            self.axes[0].set_xlim(times[-1] - span, times[-1] + span * .03)
            for marker in self._markers:
                marker.remove()
            self._markers = []
            for when, text in rec.events:
                for ax in self.axes:
                    self._markers.append(ax.axvline(when, color='#fbc54a', lw=1, ls='--', alpha=.8))
                self._markers.append(self.axes[0].annotate(
                    text, (when, 1), xycoords=('data', 'axes fraction'), xytext=(3, -12), textcoords='offset points',
                    color='#fbc54a', fontsize=8))
            self.canvas.draw_idle()
            last = {key: values[-1] for key, values in rec.data.items()}
            self.status.set(f"{rec.title}   시각 {last['time']:.1f} s   파도 {last['wave_height']:.2f} m   "
                            f"바람 {last['wind_speed']:.1f} m/s   배 {last['boat_speed']:.2f} m/s   "
                            f"머리 {last['head']:+.2f} m   실제 배속 x{last['rate']:.2f}")
        self._job = self.window.after(REDRAW_MS, self.redraw)


PANEL_BG = '#efeae2'   # run_sim 설정 창 배경색


def _add_buttons(panel, root, state, recorder):
    """설정 창(panel) 맨 위 한 줄에 [실시간 그래프]·[결과 대시보드] 버튼. 그래프·대시보드는 root 의 새 창으로 연다.
    2026-12-08 가영: 작은 GUI 창을 따로 띄웠다가, 설정 창이 스크롤되게 된 뒤 설정 창 맨 위로 옮겼다
    (창 하나에 다 있게, 넘치면 스크롤로 아래 물때까지 내려 본다)."""
    import tkinter as tk

    from sim import run_sim

    frame = tk.Frame(panel, bg=PANEL_BG)
    first = panel.pack_slaves()
    frame.pack(side='top', fill='x', pady=(8, 2), **({'before': first[0]} if first else {}))
    windows = {'graph': None, 'dashboard': None}

    def open_graph():
        graph = windows['graph']
        if graph is not None and graph.alive:
            graph.window.lift()
            return
        windows['graph'] = LiveGraph(root, recorder)

    def open_dashboard():
        from sim.world.results_dashboard import Dashboard, latest_results_path, load_results

        old = windows['dashboard']
        if old is not None and old.winfo_exists():
            old.lift()
            return
        path = latest_results_path()
        top = tk.Toplevel(root)
        Dashboard(top, load_results(path) if path else [], source=path or '')
        windows['dashboard'] = top

    for label, command, help_text in (
        ('실시간 그래프', open_graph, '파도·바람·배 속도를 바꾸면 그 값과 배·사람 속도, 머리 높이, 실제 배속이 바로 그려집니다.'),
        ('결과 대시보드', open_dashboard, '시나리오 결과 대시보드를 엽니다 (가장 최근 결과).'),
    ):
        button = tk.Button(frame, text=label, relief='flat', bd=0, command=command, cursor='hand2')
        button.pack(side='left', expand=True, fill='x', padx=(12, 4) if command is open_graph else (4, 12))
        run_sim._paint(button, '▶ ' + label, bg='#2f5f8f', fg='#ffffff')
        run_sim._hover(button, help_text)
    state['live_windows'] = windows
    return frame


def scroll_panel(root):
    """설정 창 내용을 담을 '스크롤되는 틀'을 root 안에 만들어 돌려준다 (2026-12-08 가영).

    run_sim 설정 창은 화면 높이(화면 − 80 px)까지만 커져서 월미도(슬라이더가 많음)는 아래 물때 등이 잘렸다.
    run_sim._build_panel 은 root 에 configure·geometry·winfo_reqheight 만 부르므로, geometry 만 진짜 창에 넘겨 주는
    틀을 root 대신 건네면 설정 창 코드는 그대로 쓰면서 넘치는 부분은 마우스 휠·스크롤바로 내려 볼 수 있다."""
    import tkinter as tk

    canvas = tk.Canvas(root, bg=PANEL_BG, highlightthickness=0, bd=0)
    bar = tk.Scrollbar(root, orient='vertical', command=canvas.yview)
    canvas.configure(yscrollcommand=bar.set)
    bar.pack(side='right', fill='y')
    canvas.pack(side='left', fill='both', expand=True)

    class Panel(tk.Frame):
        def geometry(self, spec=None):
            """'320x780' 처럼 내용 폭만 주면 스크롤바 폭을 더해 진짜 창 크기로."""
            if spec is None:
                return root.geometry()
            if 'x' in spec and not spec.startswith('+'):
                width, rest = spec.split('x', 1)
                spec = f'{int(width) + bar.winfo_reqwidth()}x{rest}'
            return root.geometry(spec)

    panel = Panel(canvas, bg=PANEL_BG)
    item = canvas.create_window((0, 0), window=panel, anchor='nw')
    panel.bind('<Configure>', lambda _e: canvas.configure(scrollregion=canvas.bbox('all')))
    canvas.bind('<Configure>', lambda e: canvas.itemconfigure(item, width=e.width))

    def wheel(event):
        if canvas.yview() == (0., 1.):   # 다 보이면 굴리지 않는다
            return
        step = -1 if getattr(event, 'num', 0) == 4 or getattr(event, 'delta', 0) > 0 else 1
        canvas.yview_scroll(step * 3, 'units')

    # root(설정 창) 안 위젯 모두에 걸린다. 그래프·대시보드 창은 다른 최상위 창이라 영향 없음
    for sequence in ('<Button-4>', '<Button-5>', '<MouseWheel>'):
        root.bind(sequence, wheel, add='+')
    panel.canvas = canvas
    return panel


def install(recorder=None):
    """run_sim 의 설정 창·조절 함수를 이 파일 것으로 감싼다 (run_sim.py 는 그대로). recorder 를 돌려준다."""
    from sim import run_sim

    recorder = recorder or LiveRecorder()
    if getattr(run_sim, '_live_panel_installed', None) is not None:
        return run_sim._live_panel_installed
    build_panel, apply_controls = run_sim._build_panel, run_sim.apply_controls

    def build_panel_with_buttons(root, state):
        panel = scroll_panel(root)   # 내용이 화면보다 길면 스크롤
        build_panel(panel, state)
        _add_buttons(panel, root, state, recorder)

    def apply_and_record(session, state):
        texture = apply_controls(session, state)
        try:
            recorder.sample(session, state)
        except Exception as error:   # 그래프 기록이 잘못돼도 시뮬레이션은 계속
            if not getattr(recorder, '_warned', False):
                recorder._warned = True
                print(f'실시간 그래프 기록 실패: {error!r}')
        return texture

    run_sim._build_panel = build_panel_with_buttons
    run_sim.apply_controls = apply_and_record
    run_sim._live_panel_installed = recorder
    return recorder


def main():
    import sys

    from sim import run_sim

    # 2026-12-10: run_sim 기본이 GUI 창 하나(sim_gui, 그래프·대시보드 버튼 포함)가 됐다. 이 파일은 예전 MuJoCo 창 +
    #   설정 창 방식에 버튼을 붙이는 것이라 --viewer 로 연다 (GUI 에 install 하면 버튼이 두 번 붙는다).
    if '--viewer' not in sys.argv[1:]:
        sys.argv.append('--viewer')
    install()
    run_sim.main()


if __name__ == '__main__':
    main()
