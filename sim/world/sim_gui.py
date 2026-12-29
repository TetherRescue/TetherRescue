"""전체 시뮬레이션 GUI: python -m sim.run_sim (= python -m sim.world.sim_gui) (2026-12-10 가영)

run_sim 과 같은 장면·설정을 창 하나에서 본다·조절한다. MuJoCo 창(viewer)은 띄우지 않는다: 물리는 뒤에서 돌고,
화면은 창 없는 렌더러(mujoco.Renderer)로 그려 이 창 안에 보여 준다 (팀 결정: "전체 시뮬레이션은 GUI 로").

    python -m sim.world.sim_gui                    # 하나개
    python -m sim.world.sim_gui --map wolmido --waves

창 구성
  왼쪽   설정: run_sim 설정 창 그대로 (맵·파도·물때·날씨·출항, 파도 높이·배 속도·바람 슬라이더, 재생 배속,
         카메라 화면, 일시정지·계속·처음부터·종료) + 맨 위 [실시간 그래프]·[결과 대시보드] (live_panel)
  가운데 3D 화면. 왼쪽 끌기 = 돌리기, 오른쪽 끌기 = 옮기기, 휠 = 확대·축소, 두 번 누르기 = 그 자리를 가운데로.
         아래 [처음 시점]·[GPS 찍기]·[배 따라가기]
         배는 익수자를 본 사람의 신고(방향 + 눈대중 거리)를 받고 스스로 출동한다 (2026-12-28 미현: victim_report).
         설정의 '익수자 위치'를 '직접 찍기'로 바꾸면 [GPS 찍기]를 켜고 익수자를 한 번 눌러야 출동한다 (시험용)
  오른쪽 카메라 화면 (앞 카메라 / 추적 카메라: 설정의 '카메라 화면'으로 고름), 상태 글자 (run_sim 화면 왼쪽 위 글자),
         구조 모니터링 (monitor.py 판정: 경보 줄·구조 진행·사람별 정상/의심/익수·이벤트 기록)

run_sim 의 장면 만들기(open_session)·조절 반영(apply_controls)·설정 창(_build_panel)·작은 카메라 화면
(BowCameraInset·TrackingInset)을 가져다 쓰고, viewer 대신 이 파일의 화면(_Screen·MainView)에 그린다.
run_sim.main 은 기본으로 이 창을 연다 (run_sim.py 는 태수 담당이라 main 의 분기만 고쳤다). 예전 MuJoCo 창은 run_sim --viewer.
"""

import argparse
import math
import threading
import time
import tkinter as tk

import numpy as np

from sim import config
from sim import run_sim

VIEW_WIDTH, VIEW_HEIGHT = 960, 540   # 3D 화면 [px]
# 3D 화면을 다시 그리는 최대 빈도 [Hz]. WSL 은 CPU 로 그려(llvmpipe) 하나개 한 장 + 수면 메시 올리기가 수십 ms 라
#   이보다 자주 그리면 물리가 실제 시간을 못 따라간다. 물리는 그리기와 상관없이 실제 흐른 시간만큼 진행한다
RENDER_HZ = 20.0
WHEEL_GAP_MS = 60   # 같은 방향 휠은 이 간격 [ms] 에 한 칸까지 (WSLg 가 한 칸에 이벤트를 여러 개 보냄)
USER_GEOMS = 10000    # 화면 장식(항적·바람·비·물보라 등) 최대 개수 = mujoco viewer user_scn 과 같은 크기
SCENE_GEOMS = 30000   # 모델 형상 + 장식
NOTICE_HEIGHT = 32   # 3D 화면 아래 GPS 안내 한 줄 [px]
CLICK_SLOP = 4   # GPS 찍기: 누른 자리에서 이만큼 [px] 안에서 떼면 클릭, 더 움직이면 끌기(화면 돌리기)
FOLLOW_HEIGHT = 1.0   # 배 따라가기: 화면 가운데를 수면 위 이 높이 [m] 에 둔다
PANEL_WIDTH = 320
WINDOW_HEIGHT = 860   # 창 높이 [px] (화면이 더 작으면 화면 − 80)


def _copy_geoms(source, target):
    """source(장식 장면)의 형상을 target(렌더러 장면) 끝에 붙인다. 넘치면 넣을 수 있는 만큼만."""
    count = min(source.ngeom, target.maxgeom - target.ngeom)
    start = target.ngeom
    for index in range(count):
        src, dst = source.geoms[index], target.geoms[start + index]
        for name in _GEOM_FIELDS:
            value = getattr(src, name)
            if isinstance(value, np.ndarray):
                getattr(dst, name)[...] = value
            else:
                setattr(dst, name, value)
    target.ngeom = start + count
    return count


# MjvGeom 의 값들 (mujoco 3.x). 파이썬 바인딩은 geoms[i] = ... 대입이 안 돼서 값을 하나씩 옮긴다.
# 하나라도 빠지면 렌더 장면의 그 칸에 예전(초기화 안 된) 값이 남는다. 2026-12-11: texid 가 빠져 쓰레기 텍스처 번호로
#   mjr_render 가 segfault 를 내며 창이 꺼졌다. MuJoCo 를 올리면 test_geom_fields_cover_every_mjvgeom_field 가 알려 준다
_GEOM_FIELDS = ('type', 'dataid', 'objtype', 'objid', 'category', 'matid', 'texid', 'texuniform', 'texcoord', 'segid',
                'size', 'pos', 'mat', 'rgba', 'emission', 'specular', 'shininess', 'reflectance', 'texrepeat', 'label',
                'transparent', 'camdist', 'modelrbound')


class _Screen:
    """session.sync_visuals 에 viewer 대신 넘긴다: 장식을 그릴 user_scn 과 시점 cam 만 있으면 된다."""

    def __init__(self, model):
        import mujoco

        self.user_scn = mujoco.MjvScene(model, maxgeom=USER_GEOMS)
        self.cam = mujoco.MjvCamera()


class MainView:
    """창 없이 3D 화면을 그린다. 수면 메시·높이맵·날씨 텍스처가 바뀌면 그릴 때 이 렌더러에도 올린다."""

    def __init__(self, model, width=VIEW_WIDTH, height=VIEW_HEIGHT):
        import mujoco

        offscreen = model.vis.global_
        offscreen.offwidth = max(int(offscreen.offwidth), width)
        offscreen.offheight = max(int(offscreen.offheight), height)
        self.model = model
        self.width, self.height = width, height
        from sim.robot.camera_render import Renderer
        self.renderer = Renderer(model, height, width, max_geom=SCENE_GEOMS)
        self.option = mujoco.MjvOption()
        self.option.geomgroup[config.Groups.PHYSICS] = 1
        self.option.geomgroup[config.Groups.VISUAL] = 1
        self._meshes, self._hfields, self._textures = set(), set(), set()

    @property
    def scene(self):
        return self.renderer.scene

    def changed(self, meshes=(), hfield=None, texture=None):
        self._meshes.update(meshes)
        if hfield is not None:
            self._hfields.add(int(hfield))
        if texture is not None:
            self._textures.add(int(texture))

    def render(self, data, screen, foggy=False, projection=None):
        """projection = (fovy [deg], znear [m], zfar [m]): 맡길 때 찍어 둔 시야. 주면 모델 값 대신 쓴다."""
        import mujoco

        renderer = self.renderer
        if self._meshes or self._hfields or self._textures:
            renderer._gl_context.make_current()
            context = renderer._mjr_context
            for mesh in sorted(self._meshes):
                mujoco.mjr_uploadMesh(self.model, context, mesh)
            for hfield in sorted(self._hfields):
                mujoco.mjr_uploadHField(self.model, context, hfield)
            for texture in sorted(self._textures):
                mujoco.mjr_uploadTexture(self.model, context, texture)
            self._meshes.clear()
            self._hfields.clear()
            self._textures.clear()
        renderer.update_scene(data, camera=screen.cam, scene_option=self.option)
        scene = renderer.scene
        if projection is not None:
            # 2026-12-10 "가만히 있어도 줌인·줌아웃이 빠르게 반복": 사람 카메라(person_camera._projection)가 그리는 동안
            #   model.vis 시야각을 30° 로 바꿨다 되돌리는데, 이 화면은 뒤 스레드에서 같은 모델을 읽어 그 값이 섞였다.
            #   mjv_updateScene 과 같은 식으로 시야를 다시 정한다 (자유 카메라, 원근 투영).
            fovy, znear, zfar = projection
            half = znear * math.tan(math.radians(fovy) / 2)
            for camera in scene.camera:
                camera.frustum_near, camera.frustum_far = znear, zfar
                camera.frustum_bottom, camera.frustum_top = -half, half
        scene.flags[mujoco.mjtRndFlag.mjRND_FOG] = bool(foggy)
        _copy_geoms(screen.user_scn, scene)
        # 다른 렌더러(작은 카메라 화면)가 그 사이에 GL 문맥을 바꿨을 수 있다 (camera_render 와 같은 이유)
        renderer._gl_context.make_current()
        image = renderer.render().copy()
        image[(image == 0).all(axis=-1)] = run_sim.BowCameraInset.SKY   # 하늘 배경이 없는 맵 (하나개)
        return image

    def close(self):
        self.renderer.close()


class RenderThread:
    """3D 화면을 뒤 스레드에서 그린다. 물리는 메인 스레드에서 그대로 돈다.

    한 스레드에서 물리·그리기를 번갈아 하면 하나개 물리가 실제 시간의 0.3배까지 느려졌다. 그리기(mjr_render 등)는
    GIL 을 놓아서, 뒤 스레드에서 그리는 동안 물리는 거의 그대로 돈다 (2026-12-10 측정: 물리만 0.97배 → 그리면서
    0.83배, 그리기 초당 21장). run_sim 은 MuJoCo 창의 화면 스레드가 같은 일을 한다.
    한 장을 다 그리기 전에는 다음 장을 받지 않는다 (idle). 그동안 메인 스레드는 장식(user_scn)·수면 메시를 새로
    만들지 않으므로, 그리는 중인 것을 고쳐 쓰지 않는다. 물리 상태는 넘길 때 사본(snapshot)을 만든다.
    GL 문맥은 만든 스레드에서만 쓰므로 렌더러도 이 스레드 안에서 만든다."""

    START_TIMEOUT = 30.0   # 렌더러를 만드는 데 기다리는 최대 시간 [s]

    def __init__(self, model):
        import mujoco

        self.model = model
        self.snapshot = mujoco.MjData(model)
        self.cam = mujoco.MjvCamera()
        self.user_scn = None
        self.foggy = False
        self.projection = None
        self.image, self.frame, self.error = None, 0, None
        self._job, self._ready, self._stop = threading.Event(), threading.Event(), False
        self._changes = ((), None, None)
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()
        if not self._ready.wait(self.START_TIMEOUT):
            raise RuntimeError('3D 화면 렌더러를 만들지 못했습니다 (시간 초과).')
        if self.error is not None:
            raise self.error

    def idle(self):
        return not self._job.is_set()

    def submit(self, data, screen, meshes=(), hfield=None, texture=None, foggy=False):
        """지금 상태로 한 장을 그리게 한다. idle 일 때만 부른다."""
        import mujoco

        if not self.idle():
            raise RuntimeError('앞 장을 그리는 중입니다.')
        mujoco.mj_copyData(self.snapshot, self.model, data)
        cam = screen.cam
        self.cam.lookat[:] = cam.lookat
        self.cam.distance, self.cam.azimuth, self.cam.elevation = cam.distance, cam.azimuth, cam.elevation
        self.user_scn = screen.user_scn
        self.foggy = foggy
        visual, extent = self.model.vis, float(self.model.stat.extent)   # 메인 스레드라 사람 카메라가 바꾼 중이 아님
        self.projection = (float(visual.global_.fovy), float(visual.map.znear) * extent, float(visual.map.zfar) * extent)
        self._changes = (tuple(meshes), hfield, texture)
        self._job.set()

    def _run(self):
        try:
            view = MainView(self.model)
        except Exception as error:
            self.error = error
            self._ready.set()
            return
        self._ready.set()
        try:
            while not self._stop:   # 그리는 중에 close 가 오면 아래 clear 가 그 신호를 지우므로 여기서도 본다
                self._job.wait()
                if self._stop:
                    return
                try:
                    view.changed(*self._changes)
                    self.image = view.render(self.snapshot, self, self.foggy, self.projection)
                    self.frame += 1
                except Exception as error:   # 메인 스레드가 다음 프레임에 꺼내 올린다
                    self.error = error
                self._job.clear()
        finally:
            view.close()

    def close(self):
        self._stop = True
        self._job.set()
        self.thread.join(run_sim.UPLOAD_TIMEOUT)


def pick(model, data, cam, scene, x, y, width=VIEW_WIDTH, height=VIEW_HEIGHT):
    """3D 화면 (x, y) [px] 에 보이는 물체 표면의 월드 좌표. 아무것도 없으면 None.
    scene 은 메인 스레드 전용 MjvScene (그리는 스레드의 장면은 건드리지 않는다)."""
    import mujoco

    option = mujoco.MjvOption()
    option.geomgroup[config.Groups.PHYSICS] = 1
    option.geomgroup[config.Groups.VISUAL] = 1
    mujoco.mjv_updateScene(model, data, option, None, cam, mujoco.mjtCatBit.mjCAT_ALL, scene)
    point = np.zeros(3)
    geom, flex, skin = (np.full(1, -1, np.int32) for _ in range(3))
    body = mujoco.mjv_select(model, data, option, width / height, x / width, (height - y) / height, scene,
                             point, geom, flex, skin)
    if body < 0 and geom[0] < 0 and skin[0] < 0:
        return None
    return point


def pick_sea(model, data, cam, scene, x, y):
    """3D 화면 (x, y) [px] 에서 누른 바다 위 자리의 월드 (x, y) [m]. 하늘을 눌렀으면 None.

    파도 수면은 꼭짓점이 계속 바뀌는 메시라 pick 의 광선이 수면을 지나쳐 바닥(z −2.2 m)에 맞을 때가 있다. 2026-12-24 측정
    (하나개 파도 1 m): 익수자를 정확히 눌러도 4~8 m 빗나갔다. 수면 아래에 맞으면 광선이 평균 수면을 지나는 자리로 되돌린다."""
    from sim.world.splash_fx import cam_position

    point = pick(model, data, cam, scene, x, y)
    if point is None:
        return None
    eye, surface = cam_position(cam), config.WaterParams.SURFACE_Z
    if point[2] < surface < eye[2]:
        point = eye + (point - eye) * (eye[2] - surface) / (eye[2] - point[2])
    return point[:2]


def _boat_body(model):
    try:
        return model.body(config.Names.BOAT_BODY).id
    except KeyError:
        return None


def _photo(image):
    from PIL import Image, ImageTk

    return ImageTk.PhotoImage(Image.fromarray(image))


class RescueMonitor:
    """구조 모니터링 (monitor.py 의 판정 부분, 가영): 경보 줄, 구조 진행, 사람별 상태(정상·의심·익수), 이벤트 기록.

    판정은 monitor.HanagaeSource·WolmidoSource 를 그대로 쓴다 (사람마다 DistressJudge + AlarmFilter, 시뮬은 읽기만).
    카메라 영상·지도는 GUI 가운데 3D 화면과 오른쪽 위 카메라 화면이 맡으므로 여기서는 그리지 않는다.
    """

    MAX_PEOPLE = 6
    MAX_EVENTS = 10
    BG, FG, DIM = '#1f2328', '#f0f0f0', '#8b949e'

    def __init__(self, parent):
        from sim.world import monitor

        self.colors = monitor.LEVEL_COLOR
        self.level_text = monitor.LEVEL_TEXT
        self.source = None
        frame = tk.Frame(parent, bg=self.BG)
        frame.pack(fill='both', expand=True, padx=6, pady=(0, 6))
        title = tk.Label(frame, text='구조 모니터링', bg=self.BG, fg=self.FG, anchor='w')
        title.pack(fill='x')
        self.banner = tk.Label(frame, text='경보 없음', bg='#30363d', fg=self.FG, anchor='w', padx=8, pady=4)
        self.banner.pack(fill='x', pady=(2, 4))
        self.progress = tk.Label(frame, text='', bg=self.BG, fg=self.FG, anchor='w')
        self.progress.pack(fill='x')
        self.people = self._text(frame, self.MAX_PEOPLE + 1)
        self.events = self._text(frame, self.MAX_EVENTS)
        for level, color in self.colors.items():
            for widget in (self.people, self.events):
                widget.tag_configure(level, foreground=color)
        self.events.tag_configure('time', foreground=self.DIM)
        self._shown = None

    def _text(self, parent, lines):
        widget = tk.Text(parent, height=lines, width=40, bg='#161b22', fg=self.FG, relief='flat', bd=0,
                         highlightthickness=0, wrap='none', padx=6, pady=4, cursor='arrow')
        widget.pack(fill='x', pady=(4, 0))
        widget.configure(state='disabled')
        return widget

    def attach(self, session):
        """새 장면의 판정기를 만든다 (맵을 바꾸거나 처음부터 할 때마다)."""
        from sim.world import monitor

        self.detach()
        if getattr(session, 'sortie', None) is not None:
            self.source = monitor.HanagaeSource(session.sortie)
        else:
            self.source = monitor.WolmidoSource(session.mission, shore=session.shore, camera=False)
        self._shown = None

    def detach(self):
        close = getattr(self.source, 'close', None)
        if close is not None:
            close()
        self.source = None

    def update(self):
        """물리 한 걸음마다 부른다 (판정기는 SAMPLE_DT 마다만 관측을 넣는다)."""
        if self.source is not None:
            self.source.update()

    def refresh(self, now):
        """화면 글자를 다시 쓴다 (바뀐 게 있을 때만). now: 지금 시뮬 시각 [s]."""
        from sim.world import alarm, monitor

        if self.source is None:
            return
        watch = self.source.watch
        people = watch.states()
        events = watch.events[-self.MAX_EVENTS:]
        progress = self.source._progress()
        key = (tuple((p.id, p.level, p.alarm, round(p.since, 1)) for p in people), len(watch.events), progress)
        if key == self._shown:
            return
        self._shown = key
        worst = max(people, key=lambda p: alarm.ALARM_ORDER[p.alarm], default=None)
        if worst is None or worst.alarm == alarm.NONE:
            self.banner.configure(text='경보 없음', bg='#30363d')
        else:
            color = self.colors[monitor.DANGER if worst.alarm == alarm.ALARM else monitor.WATCH]
            x, y = worst.pos
            self.banner.configure(text=f'{alarm.ALARM_TEXT[worst.alarm]}  {worst.label}  ({x:.0f}, {y:.0f}) m', bg=color)
        value, name, number = progress
        bar = '' if value is None else ' ' + '█' * int(round(10 * value)) + '░' * (10 - int(round(10 * value)))
        self.progress.configure(text=f'{name}{bar}  {number}'.strip())
        self._write(self.people, [(f'사람 {len(people)}명 (위험한 순)', None)] + [
            (f"● {p.label:<8} {self.level_text[p.level]:<3} {now - p.since:4.0f}s"
             + (f'  {alarm.ALARM_TEXT[p.alarm]}' if p.alarm != alarm.NONE else ''), p.level)
            for p in people[:self.MAX_PEOPLE]])
        self._write(self.events, [(f'{int(t // 60):02d}:{t % 60:04.1f}  {text}', _event_level(text))
                                  for t, text in reversed(events)])

    @staticmethod
    def _write(widget, rows):
        widget.configure(state='normal')
        widget.delete('1.0', 'end')
        for index, (text, tag) in enumerate(rows):
            widget.insert('end', ('\n' if index else '') + text, () if tag is None else (tag,))
        widget.configure(state='disabled')


def _event_level(text):
    """이벤트 글자 색: 익수·경보는 빨강, 의심·주의는 노랑."""
    from sim.world import monitor

    if '익수' in text and '해제' not in text:
        return monitor.DANGER
    if '의심' in text or '주의' in text:
        return monitor.WATCH
    return None


class SimWindow:
    """창 하나: 왼쪽 설정, 가운데 3D 화면, 오른쪽 카메라 화면·상태 글자."""

    def __init__(self, root, state, recorder=None):
        from sim.world import live_panel

        self.root, self.state = root, state
        self.recorder = recorder if recorder is not None else live_panel.LiveRecorder()
        root.title('TetherRescue')
        root.configure(bg=live_panel.PANEL_BG)
        # 창 높이: 설정이 길어도 화면 안에 (넘치는 설정은 스크롤). 3D 화면 + 아래 줄보다는 크게
        root.geometry(f'+40+20')
        root.minsize(PANEL_WIDTH + VIEW_WIDTH + 340, VIEW_HEIGHT + 60)
        height = max(VIEW_HEIGHT + 60, min(WINDOW_HEIGHT, root.winfo_screenheight() - 80))
        root.geometry(f'{PANEL_WIDTH + VIEW_WIDTH + 380}x{height}')
        run_sim._apply_korean_font(root)
        side = tk.Frame(root, bg=live_panel.PANEL_BG, width=PANEL_WIDTH + 20)
        side.pack(side='left', fill='y')
        self.panel = _scroll_column(side, root)
        run_sim._build_panel(self.panel, state, gps_choice=True)
        live_panel._add_buttons(self.panel, root, state, self.recorder)

        middle = tk.Frame(root, bg='#1f2328')
        middle.pack(side='left', fill='both', expand=True)
        # 그림이 들어오기 전에도 화면 크기를 잡아 두려고 빈 그림을 넣는다 (Label 의 width·height 는 글자 수 단위)
        self._blank_view = tk.PhotoImage(master=root, width=VIEW_WIDTH, height=VIEW_HEIGHT)
        self.view_label = tk.Label(middle, image=self._blank_view, bg='#1f2328', bd=0, cursor='fleur')
        self.view_label.pack(padx=6, pady=(6, 2))
        # 신고 내용·GPS 찍기 안내 한 줄. 크기를 고정해 글자가 바뀌어도 버튼 줄·오른쪽 칸이 밀리지 않는다
        line = tk.Frame(middle, bg='#1f2328', width=VIEW_WIDTH, height=NOTICE_HEIGHT)
        line.pack_propagate(False)
        line.pack(padx=6)
        self.notice = tk.Label(line, text='', bg='#1f2328', fg='#f2c14e', bd=0)
        self.notice.pack(side='left')
        bar = tk.Frame(middle, bg='#1f2328')
        bar.pack(fill='x', padx=6, pady=(0, 6))
        self.follow = tk.BooleanVar(value=False)
        for text, command, help_text in (
                ('처음 시점', self.home_view, '맵을 처음 열었을 때의 시점으로 돌아갑니다.'),
        ):
            button = tk.Button(bar, text=text, relief='flat', command=command)
            button.pack(side='left', padx=(0, 6))
            run_sim._paint(button, text, bg='#d9d3c7')
            run_sim._hover(button, help_text)
        self.gps_button = tk.Button(bar, text='GPS 찍기', relief='flat', state='disabled', command=self.toggle_marking)
        self.gps_button.pack(side='left', padx=(0, 6))
        run_sim._hover(self.gps_button, "설정의 '익수자 위치'가 '직접 찍기'일 때 씁니다. 켠 뒤 3D 화면에서 익수자를 "
                                        '한 번 누르면 배가 그쪽으로 출동합니다.')
        self._gps_error = ''
        self._set_marking(False)
        follow = tk.Checkbutton(bar, text='배 따라가기', variable=self.follow, bg='#1f2328', fg='#f0f0f0',
                                selectcolor='#245c94', activebackground='#1f2328', activeforeground='#ffffff')
        follow.pack(side='left')
        run_sim._hover(follow, '화면 가운데가 배를 따라갑니다. 돌리기·확대·축소는 그대로 됩니다.')
        hint = tk.Label(bar, text='왼쪽 끌기 돌리기 · 오른쪽 끌기 옮기기 · 휠 확대·축소 · 두 번 누르기 그 자리 보기',
                        bg='#1f2328', fg='#b8bec6', anchor='e')
        hint.pack(side='right')

        right = tk.Frame(root, bg='#1f2328')
        right.pack(side='left', fill='y')
        self.camera_caption = tk.Label(right, text='카메라', bg='#1f2328', fg='#f0f0f0', anchor='w')
        self.camera_caption.pack(fill='x', padx=6, pady=(6, 2))
        self._blank_camera = tk.PhotoImage(master=root, width=run_sim.BowCameraInset.WIDTH,
                                           height=run_sim.BowCameraInset.HEIGHT)
        self.camera_label = tk.Label(right, image=self._blank_camera, bg='#000000', bd=0)
        self.camera_label.pack(padx=6)
        self.status = tk.Label(right, text='', bg='#1f2328', fg='#f0f0f0', justify='left', anchor='nw',
                               font=('DejaVu Sans Mono', 10), wraplength=run_sim.BowCameraInset.WIDTH)
        self.status.pack(fill='x', padx=6, pady=6)
        self.monitor = RescueMonitor(right)
        self._bind_mouse()
        self.session = self.view = self.screen = self.model = self._pick_scene = None
        self._view_photo = self._camera_photo = None

    # ── 시점 ────────────────────────────────────────────────
    def home_view(self):
        if self.session is None:
            return
        cam = self.screen.cam
        cam.lookat[:] = self.session.look
        cam.distance = self.session.distance
        cam.azimuth = 125
        cam.elevation = -28
        self.follow.set(False)

    def _bind_mouse(self):
        label = self.view_label
        self._drag = self._click = None
        for button in (1, 3):
            label.bind(f'<ButtonPress-{button}>', lambda event, b=button: self._press(event, b))
            label.bind(f'<B{button}-Motion>', lambda event, b=button: self._move(event, b))
            label.bind(f'<ButtonRelease-{button}>', lambda _event, b=button: self._release(b))
        label.bind('<Double-Button-1>', self._recenter)
        self._last_wheel = None
        label.bind('<MouseWheel>', lambda event: self._wheel(event, 1 if event.delta > 0 else -1))
        label.bind('<Button-4>', lambda event: self._wheel(event, 1))
        label.bind('<Button-5>', lambda event: self._wheel(event, -1))

    def _wheel(self, event, notches):
        """WSLg 는 휠 한 칸·터치패드 한 번에 이벤트를 여러 개 몰아 보내 줌이 몇 배씩 튀었다 (2026-12-10).
        같은 방향이면 마지막으로 줌한 때부터 WHEEL_GAP_MS 가 지나야 한 칸 더 줌한다. event.time = X 서버 시각 [ms] 라
        시뮬이 느려 이벤트를 한꺼번에 처리해도 실제로 굴린 간격으로 판단한다."""
        stamp = (notches, int(getattr(event, 'time', 0) or 0))
        last = self._last_wheel
        if last is not None and last[0] == notches and 0 <= stamp[1] - last[1] < WHEEL_GAP_MS:
            return
        self._last_wheel = stamp
        self.zoom(notches)

    def _press(self, event, button):
        self._drag = (button, event.x, event.y)
        self._click = (event.x, event.y) if self.marking and button == 1 else None   # GPS 로 찍을 수도 있는 자리

    def _move(self, event, button):
        import mujoco

        if self._drag is None or self._drag[0] != button or self.screen is None:
            return
        if self._click is not None:
            if max(abs(event.x - self._click[0]), abs(event.y - self._click[1])) <= CLICK_SLOP:
                return   # 아직 클릭일 수 있다: 화면을 돌리면 누른 자리가 어긋난다
            self._click = None
        _button, x, y = self._drag
        self._drag = (button, event.x, event.y)
        action = mujoco.mjtMouse.mjMOUSE_ROTATE_V if button == 1 else mujoco.mjtMouse.mjMOUSE_MOVE_V
        if button == 3:
            self.follow.set(False)   # 옮기면 따라가기를 끈다 (가운데를 직접 정했으므로)
        mujoco.mjv_moveCamera(self.model, action, (event.x - x) / VIEW_HEIGHT, (event.y - y) / VIEW_HEIGHT,
                              self.screen.cam)

    def _release(self, button):
        self._drag = None
        click, self._click = self._click, None
        if button == 1 and click is not None:
            self.mark_gps(*click)

    def zoom(self, notches):
        """휠 한 칸에 run_sim.ZOOM_STEP 배 (run_sim 과 같은 범위)."""
        if self.screen is None:
            return
        cam, extent = self.screen.cam, float(self.model.stat.extent)
        cam.distance = min(max(float(cam.distance) / run_sim.ZOOM_STEP ** notches, .01 * extent), 100 * extent)

    def _picking(self):
        """pick·pick_sea 에 넘길 지금 장면 (모델, 상태, 시점, 메인 스레드 전용 MjvScene)."""
        import mujoco

        if self._pick_scene is None:
            self._pick_scene = mujoco.MjvScene(self.model, maxgeom=SCENE_GEOMS)
        return self.model, self.session.world.data, self.screen.cam, self._pick_scene

    def _recenter(self, event):
        if self.screen is None:
            return
        point = pick(*self._picking(), event.x, event.y)
        if point is not None:
            self.screen.cam.lookat[:] = point
            self.follow.set(False)

    # ── GPS 찍기 ───────────────────────────────────
    def toggle_marking(self):
        self._gps_error = ''
        self._set_marking(not self.marking)
        self._refresh_gps()

    def _set_marking(self, on):
        """켜면 3D 화면에서 끌지 않고 누른 자리가 GPS 가 된다. 끌기·휠은 그대로다."""
        self.marking = on
        self.view_label.configure(cursor='crosshair' if on else 'fleur')
        run_sim._paint(self.gps_button, 'GPS 찍기', bg='#245c94' if on else '#d9d3c7', fg='#ffffff' if on else '#1c1c1c')

    def mark_gps(self, x, y):
        """3D 화면 (x, y) [px] 를 익수자 GPS 로 넘긴다. 바다가 아니면 이유를 보여 주고 다시 누르게 켜 둔다."""
        sortie = getattr(self.session, 'sortie', None)
        if sortie is not None and sortie.can_set_gps:
            point = pick_sea(*self._picking(), x, y)
            try:
                if point is None:
                    raise ValueError('하늘을 눌렀습니다.')
                sortie.set_gps(*point)
            except ValueError as error:
                self._gps_error = f'{error} 바다에 있는 익수자를 다시 눌러 주세요.'
            else:
                self._gps_error = ''
                self._set_marking(False)
        self._refresh_gps()

    def _refresh_gps(self):
        """[GPS 찍기] 버튼과 안내 글자를 지금 장면에 맞춘다 (바뀐 것만)."""
        sortie = getattr(self.session, 'sortie', None)
        ready = sortie is not None and sortie.settings.gps_mode == 'manual' and sortie.can_set_gps
        if self.marking and not ready:
            self._set_marking(False)
        state, text = 'normal' if ready else 'disabled', '' if sortie is None else self._gps_text(sortie)
        if str(self.gps_button.cget('state')) != state:
            self.gps_button.configure(state=state)
        if self.notice.cget('text') != text:
            # 한글 글꼴이 없는 Tk(conda)에서도 읽히게 글자를 그림으로 그린다 (run_sim._paint 와 같은 이유)
            photo = run_sim._hangul_photo(self.notice, text, bg='#1f2328', fg='#f2c14e', max_width=VIEW_WIDTH) if text else None
            self.notice.configure(text=text, image='' if photo is None else photo)

    def _gps_text(self, sortie):
        if sortie.settings.gps_mode == 'report':
            return self._report_text(sortie)
        marked = '' if sortie.gps_fix is None else 'GPS ({:.0f}, {:.0f}) m 를 찍었습니다.'.format(*sortie.gps_fix)
        if sortie.stage.value == 'SEARCH':
            return f'{marked} 익수자가 안 보여 GPS 근처에서 둘러보는 중입니다.'
        if sortie.failure is not None:
            return f'{marked} 근처에서 익수자를 찾지 못했습니다. 다시 찍으려면 [처음부터]를 누르세요.'
        if not sortie.can_set_gps:
            return f'{marked} 다시 찍으려면 [처음부터]를 누르세요.'
        if self._gps_error:
            return self._gps_error
        if self.marking:
            return '익수자를 한 번 누르세요. HELP! 글자가 아니라 그 왼쪽 아래 사람입니다 (끌기 돌리기 · 휠 확대).'
        return marked or ('익수자 위치를 찍어 주세요: HELP! 글자 왼쪽 아래 사람 두 번 누르기 → 휠로 확대 → '
                          '[GPS 찍기] → 사람 한 번 누르기')

    @staticmethod
    def _report_text(sortie):
        if sortie.report is None:
            return '아직 신고가 없습니다. 지나가던 사람이 익수자를 발견하면 신고가 들어옵니다.'
        text, stage = f'신고: 신고자 자리에서 {sortie.report.text()}.', sortie.stage.value
        if sortie.failure is not None:
            return f'{text} 익수자를 찾지 못했습니다. [처음부터]를 누르면 신고를 새로 받습니다.'
        if stage == 'SEARCH':
            return (f'{text} 그 자리에 익수자가 안 보여 같은 방향으로 더 나아가며 찾는 중입니다.' if sortie.along_report
                    else f'{text} 익수자가 안 보여 근처를 둘러보는 중입니다.')
        return f'{text} 그쪽으로 가면서 카메라로 익수자를 찾습니다.' if stage == 'TRANSIT' else text

    # ── 장면 하나 돌리기 ────────────────────────────────────
    def open(self, session):
        """새 장면의 화면을 만든다 (맵을 바꾸거나 처음부터 할 때마다)."""
        model = session.world.model
        run_sim._set_view_range(model)
        self.session, self.model = session, model
        self.view = RenderThread(model)
        session.view_idle = self.view.idle   # 검출기가 수면 메시를 고쳐 써도 되는지 (vision_data.Collector.shoot)
        self.screen = _Screen(model)
        self._pick_scene = None
        self.inset = run_sim.BowCameraInset(model)
        self.tracking = run_sim.TrackingInset()
        self.boat = _boat_body(model)
        self.monitor.attach(session)
        self.home_view()
        self._gps_error = ''
        self._set_marking(False)
        self._refresh_gps()

    def close(self):
        self.monitor.detach()
        for part in (getattr(self, 'inset', None), self.view):
            if part is not None:
                part.close()
        self.inset = self.view = self.screen = self.session = self._pick_scene = None

    def drive(self, session):
        """장면을 돌린다. 설정이 바뀌면 새 설정을, 종료면 None 을 돌려준다 (run_sim._drive_loop 와 같은 흐름)."""
        state, world, root = self.state, session.world, self.root
        self.open(session)
        try:
            budget, dt = 0.0, world.model.opt.timestep
            frame = 1 / 60
            last_wall = time.monotonic()
            last_render = text_wall = None
            texture_pending = None
            shown_camera, shown_frame = None, 0
            while not state['quit']:
                try:
                    root.update()
                except tk.TclError:
                    state['quit'] = True
                if state['quit']:
                    return None
                if state.get('reset'):
                    state['reset'] = False
                    state['paused'] = False
                    return session.setup
                if run_sim._scene(state['setup']) != run_sim._scene(session.setup):
                    return state['setup']
                started = time.monotonic()
                wall_step = min(max(started - last_wall, 0.0), run_sim.CATCH_UP_MAX)
                last_wall = started
                texture = run_sim.apply_controls(session, state)
                if texture is not None:
                    texture_pending = texture
                self._record(session)
                play = float(state.get('play_speed', 1))
                sim_before = float(world.data.time)
                if state.get('paused'):
                    budget = 0.0
                else:
                    budget += wall_step * session.speed * play
                    while budget >= dt and not state['quit'] and not state.get('paused'):
                        session.step()
                        self.monitor.update()
                        budget -= dt
                if self.follow.get() and self.boat is not None:
                    position = world.data.xpos[self.boat]
                    self.screen.cam.lookat[:] = (position[0], position[1],
                                                 config.WaterParams.SURFACE_Z + FOLLOW_HEIGHT)
                wall = max(time.monotonic() - started, 1e-6)
                rate = (float(world.data.time) - sim_before) / max(wall, frame)
                state['_rate'] = .9 * state.get('_rate', rate) + .1 * rate
                if self.view.error is not None:
                    raise self.view.error
                if self.view.idle():
                    if self.view.frame != shown_frame:   # 뒤 스레드가 새로 그린 장을 올린다
                        shown_frame = self.view.frame
                        self._view_photo = _photo(self.view.image)
                        self.view_label.configure(image=self._view_photo)
                    if last_render is None or started - last_render >= 1.0 / RENDER_HZ:
                        last_render = started
                        shown_camera = self._render(session, texture_pending, shown_camera)
                        texture_pending = None
                if text_wall is None or started - text_wall >= run_sim.TEXT_PERIOD:
                    text_wall = started
                    self.status.configure(text=self._status_text(session))
                    self.monitor.refresh(float(world.data.time))
                    self._refresh_gps()
                time.sleep(max(0.0, frame - (time.monotonic() - started)))
            return None
        finally:
            self.close()

    def _record(self, session):
        try:
            self.recorder.sample(session, self.state)
        except Exception as error:   # 그래프 기록이 잘못돼도 시뮬레이션은 계속 (live_panel 과 같음)
            if not getattr(self.recorder, '_warned', False):
                self.recorder._warned = True
                print(f'실시간 그래프 기록 실패: {error!r}')

    def _render(self, session, texture, shown_camera):
        """장식·수면을 새로 만들어 3D 화면 한 장을 뒤 스레드에 맡기고, 작은 카메라 화면은 여기서 그린다."""
        world = session.world
        mesh_id, hfield_id = session.sync_visuals(self.screen, surface=True)
        self.view.submit(world.data, self.screen, run_sim._mesh_ids(mesh_id), hfield_id, texture, session.foggy)
        person_camera = getattr(getattr(session, 'sortie', None), 'person_camera', None)
        track = self.state.get('camera_view') == 'track' and person_camera is not None
        self.tracking.update(world.data, person_camera, mesh_id, render=track, hfield_id=hfield_id)
        self.inset.update(world.data, mesh_id, hfield_id, render=not track)
        image = self.tracking.image if track else self.inset.image
        if image is not None and image is not shown_camera:
            self._camera_photo = _photo(image)
            self.camera_label.configure(image=self._camera_photo)
            caption = self.tracking.label if track else (
                '앞 카메라  ' + ('  '.join(self.inset.labels) if self.inset.labels else '보이는 것 없음'))
            self.camera_caption.configure(text=caption)
        return image

    def _status_text(self, session):
        state, world = self.state, session.world
        boat = state.get('boat_speed', run_sim.BOAT_SPEED_DEFAULT)
        wind_sea = getattr(session, 'wind_sea', 0.0)
        wind = getattr(session, 'wind', None)
        lines = [
            session.title + ('' if session.setup.map == 'hanagae'
                             else f'   {session.setup.tide}   {session.setup.weather}'),
            f"wave {getattr(session, '_wave_height', 0.0):.2f} m"
            + (f' (wind sea {wind_sea:.2f} m)' if wind_sea > 0 else ''),
            f'boat {boat:.2f} m/s ({boat * 3.6:.0f} km/h)',
            f"x{float(state.get('play_speed', 1)):g} (now x{state.get('_rate', 0.0):.1f})"
            + ('   PAUSED' if state.get('paused') else ''),
            f"{state.get('weather', 'clear')}" + (f'   {wind.label(float(world.data.time))}' if wind else ''),
            '',
            session.lines(),
        ]
        return '\n'.join(lines)


def _scroll_column(parent, root):
    """설정 창 내용을 담는 스크롤 틀. run_sim._build_panel 은 받은 틀에 configure·geometry·winfo_reqheight 를
    부르는데, 여기서는 창 크기를 GUI 전체가 정하므로 geometry 는 아무것도 하지 않는다."""
    from sim.world import live_panel

    canvas = tk.Canvas(parent, bg=live_panel.PANEL_BG, highlightthickness=0, bd=0, width=PANEL_WIDTH)
    bar = tk.Scrollbar(parent, orient='vertical', command=canvas.yview)
    canvas.configure(yscrollcommand=bar.set)
    bar.pack(side='right', fill='y')
    canvas.pack(side='left', fill='both', expand=True)

    class Column(tk.Frame):
        def geometry(self, spec=None):
            return '' if spec is None else None

    column = Column(canvas, bg=live_panel.PANEL_BG)
    item = canvas.create_window((0, 0), window=column, anchor='nw')
    column.bind('<Configure>', lambda _e: canvas.configure(scrollregion=canvas.bbox('all')))
    canvas.bind('<Configure>', lambda e: canvas.itemconfigure(item, width=e.width))

    def inside(event):
        widget = event.widget
        while widget is not None:
            if widget is canvas:
                return True
            widget = getattr(widget, 'master', None)
        return False

    def wheel(event):
        if not inside(event) or canvas.yview() == (0., 1.):
            return
        step = -1 if getattr(event, 'num', 0) == 4 or getattr(event, 'delta', 0) > 0 else 1
        canvas.yview_scroll(step * 3, 'units')

    for sequence in ('<Button-4>', '<Button-5>', '<MouseWheel>'):
        root.bind_all(sequence, wheel, add='+')
    column.canvas = canvas
    return column


def run_gui(setup, args):
    """창 하나는 그대로 두고, 맵 등 다시 열어야 하는 설정이 바뀌면 장면만 새로 만든다."""
    state = {'setup': setup, 'quit': False, 'viewer': None}
    run_sim._ensure_korean_font()
    root = tk.Tk()
    state['root'] = root
    window = SimWindow(root, state)
    root.protocol('WM_DELETE_WINDOW', lambda: state.update(quit=True))
    run_sim._arm_interrupt()
    current = setup
    try:
        while not state['quit']:
            session = run_sim.open_session(current, args, gps_mode=current.gps)
            print(f'맵 {session.title}: 파도 {state.get("wave_height", 0.0):.2f} m')
            try:
                nxt = window.drive(session)
            finally:
                close = getattr(getattr(session, 'sortie', None), 'close', None)
                if close is not None:
                    close()
            if nxt is None:
                break
            current = nxt
    finally:
        try:
            root.destroy()
        except tk.TclError:
            pass


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--map', choices=run_sim.MAPS, default='hanagae')
    parser.add_argument('--waves', action='store_true', help='파도 켜고 시작')
    parser.add_argument('--tide', choices=run_sim.TIDES, default='high', help='월미도 물때')
    parser.add_argument('--weather', choices=run_sim.WEATHERS, default='clear', help='월미도 날씨')
    parser.add_argument('--skip-launch', action=argparse.BooleanOptionalAction, default=True,
                        help='발견 연출을 건너뛰고 배가 이미 바다에 떠 있는 상태에서 시작 (기본)')
    parser.add_argument('--launch-delay', type=float, default=3.0, help='하나개: 지상 대기 [초]')
    parser.add_argument('--victim-range', type=float, default=200.0, help='하나개: 해안–익수자 거리 [m]')
    parser.add_argument('--report-seed', type=int, default=None,
                        help='신고 오차를 뽑는 난수 번호. 같은 번호면 같은 신고 (기본: 할 때마다 다름)')
    args = parser.parse_args()
    for name in ('launch_delay', 'victim_range'):
        if not math.isfinite(getattr(args, name)) or getattr(args, name) < 0:
            parser.error(f'--{name.replace("_", "-")} 는 0 이상 유한한 값이어야 합니다.')
    setup = run_sim.SceneSetup(args.map, args.waves, args.tide, args.weather, args.skip_launch)
    try:
        run_gui(setup, args)
    except Exception as error:
        import os
        parser.exit(1, f'화면을 열지 못했습니다: {error}\n'
                       f'DISPLAY={os.environ.get("DISPLAY")!r}, MUJOCO_GL={os.environ.get("MUJOCO_GL")!r}\n')
    run_sim._flush_and_exit(0)   # WSLg 에서 파이썬 종료 정리(glfw)가 멈출 때가 있어 바로 끝낸다 (run_sim 과 같음)


if __name__ == '__main__':
    main()
