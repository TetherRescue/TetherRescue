"""구조 모니터링 화면 (담당: 가영). 2026-12-05 뼈대.

보여 주는 것: 카메라 영상, 사람별 상태(정상/의심/익수), 익수자·보트 위치, 상태가 바뀐 기록.

구조
  Snapshot       화면이 그리는 한 시각의 정보. 맵과 상관없이 같은 모양이다.
  PeopleWatch    사람마다 DistressJudge(동경 distress.py)를 하나씩 두고 SAMPLE_DT 마다 관절점을 넣는다.
                 상태가 바뀌면 이벤트 기록에 남긴다.
  HanagaeSource  하나개 RescueSortie 를 읽어 Snapshot 을 만든다 (시뮬 코드는 고치지 않고 읽기만).
  MonitorWindow  tkinter 창. 카메라 영상(사람 상자 = 상태 색)·지도·사람 목록·이벤트 기록.

월미도는 WolmidoSource 를 같은 모양으로 추가하면 MonitorWindow 는 그대로 쓴다.

판정 입력은 아직 시뮬레이터 정답 관절점이다 (distress.py 1단계와 같음). 화면에도 그렇게 표시한다.
카메라로 보이는 사람만 판정하도록 바뀌면 PeopleWatch 에 넣는 관측만 바꾸면 된다.

혼자 띄워 보기: python -m sim.world.monitor [--skip-intro] [--seconds 120]
"""

from dataclasses import dataclass, field

import numpy as np

from sim import config
from sim.robot.distress import (
    DANGER, NORMAL, SAMPLE_DT, WATCH, DistressJudge, bather_observation, human_observation,
)

# 화면 표시 이름과 색 (정상 / 의심 / 익수)
LEVEL_TEXT = {NORMAL: '정상', WATCH: '의심', DANGER: '익수'}
LEVEL_COLOR = {NORMAL: '#3a9d5d', WATCH: '#e0a800', DANGER: '#d64545'}
LEVEL_ORDER = {DANGER: 0, WATCH: 1, NORMAL: 2}
JUDGE_SOURCE = '판정 입력: 시뮬 정답 관절점'

STAGE_TEXT = {'STOWED': '신고·출동 준비', 'LAUNCHING': '입수', 'TRANSIT': '항해', 'ARRIVED': '도착',
              'RESCUE': '구조', 'COMPLETE': '구조 완료', 'FAILED': '구조 실패'}


@dataclass
class PersonState:
    id: str
    label: str
    pos: tuple            # 골반 수평 위치 (x, y) [m]
    level: str = NORMAL
    reason: str = ''
    since: float = 0.0    # 지금 상태가 시작된 시각 [s]
    is_victim: bool = False


@dataclass
class BoatState:
    pos: tuple
    heading: float        # [rad]
    speed: float          # 수평 속력 [m/s]


@dataclass
class CameraBox:
    box: tuple            # (u0, v0, u1, v1) 영상 화소
    label: str
    level: str
    distance: float       # 카메라에서 [m]


@dataclass
class Snapshot:
    time: float
    map: str
    stage: str            # 화면용 단계 이름
    boat: BoatState
    people: list
    gps: tuple = None     # 찍힌 익수자 GPS (x, y), 아직 없으면 None
    events: list = field(default_factory=list)   # (시각, 문장), 오래된 것부터
    camera: np.ndarray = None   # RGB 영상 (H, W, 3) uint8. 카메라가 아직 안 켜졌으면 None
    camera_boxes: list = field(default_factory=list)   # 영상 위 사람 상자 CameraBox 목록
    camera_note: str = ''       # 영상이 없을 때 이유
    source: str = JUDGE_SOURCE


class PeopleWatch:
    """사람마다 판정기를 두고 상태 변화를 기록한다.

    people: {id: (표시 이름, 관측 함수, 익수자 여부)}. 관측 함수는 시각 t 를 받아 distress.Observation 을 돌려준다.
    """

    def __init__(self, people):
        self.people = dict(people)
        self.judges = {pid: DistressJudge() for pid in self.people}
        self.since = {pid: 0.0 for pid in self.people}
        self.last_pos = {pid: (0.0, 0.0) for pid in self.people}
        self.last_observation = {}
        self.events = []
        self._next_sample = None

    def update(self, time):
        """SAMPLE_DT 마다 한 번만 관측을 넣는다. 시뮬 한 걸음마다 불러도 된다."""
        if self._next_sample is not None and time < self._next_sample - 1e-9:
            return
        self._next_sample = time + SAMPLE_DT
        for pid, (label, observe, _victim) in self.people.items():
            judge = self.judges[pid]
            before = judge.level
            observation = observe(time)
            self.last_pos[pid] = (float(observation.pelvis[0]), float(observation.pelvis[1]))
            self.last_observation[pid] = observation
            after = judge.update(observation)
            if after != before:
                self.since[pid] = time
                text = f'{label} {LEVEL_TEXT[before]} → {LEVEL_TEXT[after]}'
                if judge.reason:
                    text += f' — {judge.reason}'
                self.event(time, text)

    def event(self, time, text):
        self.events.append((float(time), text))

    def states(self):
        """위험한 사람부터, 같은 단계면 오래된 순서로."""
        rows = [PersonState(pid, label, self.last_pos[pid], self.judges[pid].level, self.judges[pid].reason,
                            self.since[pid], victim)
                for pid, (label, _observe, victim) in self.people.items()]
        return sorted(rows, key=lambda p: (LEVEL_ORDER[p.level], p.since))


class HanagaeSource:
    """하나개 RescueSortie 에서 Snapshot 을 만든다. 시뮬은 읽기만 한다."""

    def __init__(self, sortie):
        from sim.world.bathers import BEACH_KINDS
        from sim.world.coast_map import CoastalMap
        from sim.world.struggle import Struggle

        self.sortie = sortie
        world = sortie.world
        coast = next(part for part in world.parts if isinstance(part, CoastalMap))
        struggle = next((part for part in world.parts if isinstance(part, Struggle)), None)
        surface = getattr(sortie.water, 'wave_height', None) or (lambda x, y, t: config.WaterParams.SURFACE_Z)
        people = {}
        # 물에 있는 사람만 판정한다 (모래사장에 누운·앉은 사람은 빼기)
        for group, prefix in ((coast.bathers, '물놀이'), (coast.route_swimmers, '항로 수영')):
            for b in group.layout:
                if b['kind'] in BEACH_KINDS:
                    continue
                people[group.name(b['index'])] = (
                    f"{prefix} {b['index']}", self._bather(group.motions, b['index'], surface), False)
        grips = None
        if struggle is None:
            grips = [world.model.site(name).id
                     for name in (config.Names.HUMAN_GRIP_L_SITE, config.Names.HUMAN_GRIP_R_SITE)]
        people['victim'] = ('익수자', self._victim(surface, struggle, grips), True)
        self.watch = PeopleWatch(people)
        self._stage = None

    @staticmethod
    def _bather(motions, index, surface):
        return lambda t: bather_observation(motions, index, t, surface)

    def _victim(self, surface, struggle, grips):
        world, human = self.sortie.world, self.sortie.human
        return lambda _t: human_observation(world.data, human, struggle, surface, grips)

    def update(self):
        """시뮬 한 걸음 뒤에 부른다."""
        now = float(self.sortie.world.data.time)
        stage = self.sortie.stage.value
        if stage != self._stage:
            self.watch.event(now, f'단계: {STAGE_TEXT.get(stage, stage)}')
            self._stage = stage
        self.watch.update(now)

    def snapshot(self):
        sortie = self.sortie
        data = sortie.world.data
        body = sortie.robot.body_id
        rotation = data.xmat[body].reshape(3, 3)
        velocity = np.zeros(6)
        import mujoco
        mujoco.mj_objectVelocity(sortie.world.model, data, mujoco.mjtObj.mjOBJ_BODY, body, velocity, 0)
        boat = BoatState(pos=tuple(float(v) for v in data.xpos[body, :2]),
                         heading=float(np.arctan2(rotation[1, 0], rotation[0, 0])),
                         speed=float(np.linalg.norm(velocity[3:5])))
        stage = sortie.stage.value
        text = STAGE_TEXT.get(stage, stage)
        if sortie.mission is not None and stage == 'RESCUE':
            text += f" / {sortie.readings()['rescue_phase']}"
        gps = None if sortie.gps_fix is None else tuple(float(v) for v in sortie.gps_fix)
        snap = Snapshot(time=float(data.time), map='hanagae', stage=text, boat=boat,
                        people=self.watch.states(), gps=gps, events=list(self.watch.events))
        camera = sortie.person_camera
        if camera is None:
            snap.camera_note = '카메라는 항해를 시작하면 켜집니다'
        else:
            snap.camera, pose = camera.gimbal.render_color(data)
            snap.camera_boxes = camera_boxes(pose, self.watch)
        return snap


# 이보다 멀거나 작게 보이는 사람은 상자를 그리지 않는다 (화면이 점으로 어지러워진다)
BOX_MAX_RANGE = 150.0
BOX_MIN_SIZE = 3.0     # [화소]
BOX_PAD = 3.0          # 관절점 둘레 여유 [화소]


def camera_boxes(pose, watch):
    """사람마다 마지막 관절점(머리·골반·손·발)을 영상에 투영해 상자를 만든다. 가려짐은 따지지 않는다 (정답 관절점)."""
    boxes = []
    states = {p.id: p for p in watch.states()}
    for pid, o in watch.last_observation.items():
        distance = float(np.linalg.norm(o.pelvis - pose.position))
        if distance > BOX_MAX_RANGE:
            continue
        points = [pose.project(p) for p in (o.head, o.pelvis, *o.hands, *o.feet)]
        if not all(front for _u, _v, front in points):
            continue
        us, vs = [u for u, _v, _f in points], [v for _u, v, _f in points]
        u0, u1, v0, v1 = min(us) - BOX_PAD, max(us) + BOX_PAD, min(vs) - BOX_PAD, max(vs) + BOX_PAD
        if u1 < 0 or v1 < 0 or u0 > pose.width or v0 > pose.height:
            continue
        if max(u1 - u0, v1 - v0) < BOX_MIN_SIZE + 2 * BOX_PAD:
            continue
        state = states[pid]
        boxes.append(CameraBox((u0, v0, u1, v1), state.label, state.level, distance))
    return sorted(boxes, key=lambda b: -b.distance)   # 가까운 상자를 나중에 (위에) 그린다


def _ppm(image, width, height):
    """(H, W, 3) uint8 → 가장 가까운 화소로 줄인 PPM 바이트 (PIL 없이 tk.PhotoImage 로 읽는다)."""
    rows = np.linspace(0, image.shape[0] - 1, height).astype(int)
    cols = np.linspace(0, image.shape[1] - 1, width).astype(int)
    small = np.ascontiguousarray(image[rows][:, cols, :3], dtype=np.uint8)
    return f'P6 {width} {height} 255 '.encode() + small.tobytes()


class MonitorWindow:
    """모니터링 창 뼈대. root(tk.Tk) 아래 Toplevel 로 연다. show(snapshot) 로 다시 그린다.

    배치: 왼쪽 위 카메라, 오른쪽 위 지도, 아래 사람 목록·이벤트 기록.
    """

    MAP_SIZE = (420, 320)
    CAMERA_SIZE = (480, 320)   # 카메라 영상 640×360 을 비율 그대로 줄여 넣는다

    def __init__(self, root, *, bounds=(-260.0, 40.0, -120.0, 120.0)):
        import tkinter as tk
        from tkinter import ttk

        self.bounds = bounds   # 지도 범위 (x0, x1, y0, y1) [m]. 하나개: 앞바다(-x) ~ 해안
        self.win = tk.Toplevel(root)
        self.win.title('TetherRescue 모니터')
        self.header = tk.Label(self.win, anchor='w', font=('TkDefaultFont', 14, 'bold'))
        self.header.grid(row=0, column=0, columnspan=2, sticky='ew', padx=8, pady=4)
        self.camera = tk.Canvas(self.win, width=self.CAMERA_SIZE[0], height=self.CAMERA_SIZE[1], bg='#111')
        self.camera.grid(row=1, column=0, padx=8, pady=4)
        self.map = tk.Canvas(self.win, width=self.MAP_SIZE[0], height=self.MAP_SIZE[1], bg='#1d4e6b')
        self.map.grid(row=1, column=1, padx=8, pady=4)
        self.table = ttk.Treeview(self.win, columns=('level', 'held', 'reason'), height=7)
        for col, text, width in (('#0', '사람', 120), ('level', '상태', 60), ('held', '유지', 70),
                                 ('reason', '판정 근거', 580)):
            self.table.heading(col, text=text)
            self.table.column(col, width=width, stretch=col == 'reason')
        for level, color in LEVEL_COLOR.items():
            self.table.tag_configure(level, foreground=color)
        self.table.grid(row=2, column=0, columnspan=2, sticky='ew', padx=8, pady=4)
        self.log = tk.Listbox(self.win, height=6)
        self.log.grid(row=3, column=0, columnspan=2, sticky='ew', padx=8, pady=(0, 4))
        self.footer = tk.Label(self.win, anchor='e', fg='#777', text=JUDGE_SOURCE)
        self.footer.grid(row=4, column=0, columnspan=2, sticky='ew', padx=8, pady=(0, 6))
        self._logged = 0

    def _to_map(self, x, y):
        """월드 (x, y) → 지도 픽셀. 위가 앞바다(-x)가 아니라 오른쪽이 해안(+x)이 되게 그린다."""
        x0, x1, y0, y1 = self.bounds
        w, h = self.MAP_SIZE
        return (x - x0) / (x1 - x0) * w, (y1 - y) / (y1 - y0) * h

    def show(self, snap):
        minutes, seconds = divmod(int(snap.time), 60)
        danger = sum(p.level == DANGER for p in snap.people)
        self.header.config(text=f'{snap.map.upper()}  {minutes:02d}:{seconds:02d}   {snap.stage}'
                                + (f'   익수 {danger}명' if danger else ''),
                           fg=LEVEL_COLOR[DANGER] if danger else '#222')
        self._draw_map(snap)
        self._draw_camera(snap)
        self._fill_table(snap)
        for t, text in snap.events[self._logged:]:
            m, s = divmod(int(t), 60)
            self.log.insert('end', f'{m:02d}:{s:02d}  {text}')
            self.log.see('end')
        self._logged = len(snap.events)

    def _draw_map(self, snap):
        from sim.world.coast_map import SHORE_X
        c = self.map
        c.delete('all')
        sx, _ = self._to_map(SHORE_X, 0)
        c.create_rectangle(sx, 0, self.MAP_SIZE[0], self.MAP_SIZE[1], fill='#d8c79a', outline='')   # 모래사장
        if snap.gps is not None:
            gx, gy = self._to_map(*snap.gps)
            c.create_line(gx - 6, gy - 6, gx + 6, gy + 6, fill='white', width=2)
            c.create_line(gx - 6, gy + 6, gx + 6, gy - 6, fill='white', width=2)
        for p in snap.people:
            px, py = self._to_map(*p.pos)
            r = 6 if p.is_victim else 3
            c.create_oval(px - r, py - r, px + r, py + r, fill=LEVEL_COLOR[p.level], outline='white' if p.is_victim else '')
        bx, by = self._to_map(*snap.boat.pos)
        dx, dy = np.cos(snap.boat.heading), -np.sin(snap.boat.heading)   # 지도는 y 가 아래로
        c.create_polygon(bx + 9 * dx, by + 9 * dy, bx - 5 * dx + 5 * dy, by - 5 * dy - 5 * dx,
                         bx - 5 * dx - 5 * dy, by - 5 * dy + 5 * dx, fill='#ff8c1a', outline='black')
        c.create_text(6, 6, anchor='nw', fill='white', text=f'보트 {snap.boat.speed * 3.6:.1f} km/h')

    def _draw_camera(self, snap):
        import tkinter as tk

        c = self.camera
        c.delete('all')
        w, h = self.CAMERA_SIZE
        if snap.camera is None:
            c.create_text(w / 2, h / 2, fill='#888', text=snap.camera_note or '카메라 영상 없음')
            return
        src_h, src_w = snap.camera.shape[:2]
        scale = min(w / src_w, h / src_h)
        show_w, show_h = int(src_w * scale), int(src_h * scale)
        left, top = (w - show_w) / 2, (h - show_h) / 2
        self._photo = tk.PhotoImage(data=_ppm(snap.camera, show_w, show_h), master=c)   # 참조를 쥐고 있어야 보인다
        c.create_image(left, top, anchor='nw', image=self._photo)
        for b in snap.camera_boxes:
            u0, v0, u1, v1 = b.box
            x0, y0 = left + max(u0, 0) * scale, top + max(v0, 0) * scale
            x1, y1 = left + min(u1, src_w) * scale, top + min(v1, src_h) * scale
            color = LEVEL_COLOR[b.level]
            c.create_rectangle(x0, y0, x1, y1, outline=color, width=3 if b.level == DANGER else 2)
            c.create_text(x0, y0 - 2, anchor='sw', fill=color, font=('TkDefaultFont', 9, 'bold'),
                          text=f'{b.label} {LEVEL_TEXT[b.level]} {b.distance:.0f}m')
        c.create_text(6, 6, anchor='nw', fill='white', text='회전대 카메라')

    def _fill_table(self, snap):
        self.table.delete(*self.table.get_children())
        for p in snap.people:
            held = max(0.0, snap.time - p.since)
            self.table.insert('', 'end', text=p.label, tags=(p.level,),
                              values=(LEVEL_TEXT[p.level], f'{held:.0f} s', p.reason))


def main():
    """하나개 구조를 창 없이 돌리면서 모니터 창만 띄운다 (run_sim 연결 전 확인용)."""
    import argparse
    import tkinter as tk

    from sim.world.sortie import RescueSortie

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--skip-intro', action='store_true', help='발견 연출 없이 배가 물가에 뜬 상태에서 시작')
    parser.add_argument('--seconds', type=float, default=400.0, help='시뮬 제한 시간 [s]')
    parser.add_argument('--refresh', type=float, default=.25, help='화면 갱신 간격 (시뮬 시간) [s]')
    args = parser.parse_args()

    sortie = RescueSortie(skip_intro=args.skip_intro)
    source = HanagaeSource(sortie)
    root = tk.Tk()
    root.withdraw()
    window = MonitorWindow(root)
    window.win.protocol('WM_DELETE_WINDOW', root.quit)

    def tick():
        target = sortie.world.data.time + args.refresh
        while sortie.world.data.time < target and not sortie.done:
            sortie.step()
            source.update()
        window.show(source.snapshot())
        if not sortie.done and sortie.world.data.time < args.seconds:
            root.after(1, tick)

    root.after(1, tick)
    try:
        root.mainloop()
    finally:
        sortie.close()


if __name__ == '__main__':
    main()
