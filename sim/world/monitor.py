"""구조 모니터링 화면 (담당: 가영). 2026-12-05 뼈대.

보여 주는 것: 카메라 영상, 사람별 상태(정상/의심/익수), 익수자·보트 위치, 상태가 바뀐 기록.

구조
  Snapshot       화면이 그리는 한 시각의 정보. 맵과 상관없이 같은 모양이다.
  PeopleWatch    사람마다 DistressJudge(동경 distress.py)를 하나씩 두고 SAMPLE_DT 마다 관절점을 넣는다.
                 상태가 바뀌면 이벤트 기록에 남긴다.
  HanagaeSource  하나개 RescueSortie 를 읽어 Snapshot 을 만든다 (시뮬 코드는 고치지 않고 읽기만).
  WolmidoSource  월미도 미션(build_wolmido)을 읽어 같은 Snapshot 을 만든다.
  MonitorWindow  tkinter 창. 카메라 영상(사람 상자 = 상태 색)·지도·사람 목록·이벤트 기록.

판정 입력은 아직 시뮬레이터 정답 관절점이다 (distress.py 1단계와 같음). 화면에도 그렇게 표시한다.
카메라로 보이는 사람만 판정하도록 바뀌면 PeopleWatch 에 넣는 관측만 바꾸면 된다.

혼자 띄워 보기: python -m sim.world.monitor [--map hanagae|wolmido] [--env calm|waves|low_tide] [--skip-intro]
"""

from dataclasses import dataclass, field
import math
import time

import numpy as np

from sim import config
from sim.robot.distress import (
    DANGER, NORMAL, SAMPLE_DT, WATCH, DistressJudge, bather_observation, human_observation,
)
from sim.world.alarm import ALARM_TEXT, NONE, AlarmFilter
from sim.world.detection_log import DetectionLog

# 화면 표시 이름과 색 (정상 / 의심 / 익수)
LEVEL_TEXT = {NORMAL: '정상', WATCH: '의심', DANGER: '익수'}
LEVEL_COLOR = {NORMAL: '#3fb27f', WATCH: '#d9a441', DANGER: '#e5484d'}
LEVEL_ORDER = {DANGER: 0, WATCH: 1, NORMAL: 2}
JUDGE_SOURCE = '판정 입력: 시뮬 정답 관절점'

STAGE_TEXT = {'STOWED': '신고·출동 준비', 'LAUNCHING': '입수', 'TRANSIT': '항해', 'SEARCH': '수색', 'ARRIVED': '도착',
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
    alarm: str = NONE     # 경보 단계 (NONE / CAUTION / ALARM), alarm.py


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
    progress: float = None      # 구조 진행 0~1 (막대). 모르면 None
    progress_label: str = ''    # 막대 앞에 붙는 이름 (예: 견인 중)
    progress_value: str = ''    # 막대 옆 숫자 (예: 12.3 / 33.6 m)
    environment: list = field(default_factory=list)   # 환경 정보 [(이름, 값)] (예: ('물때', '만조'))
    source: str = JUDGE_SOURCE


class PeopleWatch:
    """사람마다 판정기를 두고 상태 변화를 기록한다.

    people: {id: (표시 이름, 관측 함수, 익수자 여부)}. 관측 함수는 시각 t 를 받아 distress.Observation 을 돌려준다.
    """

    def __init__(self, people):
        self.people = dict(people)
        self.judges = {pid: DistressJudge() for pid in self.people}
        self.alarms = {pid: AlarmFilter() for pid in self.people}
        self.log = DetectionLog()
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
            alarm = self.alarms[pid]
            mark = len(alarm.events)
            alarm.update(time, after)
            for ev in alarm.events[mark:]:
                self.log.suppressed[pid] = alarm.suppressed
                if ev.kind == 'raise':
                    self.log.alarm(pid, label, ev.after, time, self.last_pos[pid], self.people[pid][2], ev.started)
                    self.event(time, f'{label} {ALARM_TEXT[ev.after]} (조건 {time - ev.started:.0f}초 이어짐)')
                elif ev.kind == 'lower':
                    self.event(time, f'{label} {ALARM_TEXT[ev.before]} 해제')

    def event(self, time, text):
        self.events.append((float(time), text))

    def states(self):
        """위험한 사람부터, 같은 단계면 오래된 순서로."""
        rows = [PersonState(pid, label, self.last_pos[pid], self.judges[pid].level, self.judges[pid].reason,
                            self.since[pid], victim, self.alarms[pid].level)
                for pid, (label, _observe, victim) in self.people.items()]
        return sorted(rows, key=lambda p: (LEVEL_ORDER[p.level], p.since))


WEATHER_TEXT = {'clear': '맑음', 'rain': '비', 'fog': '안개'}


def wave_text(waves):
    """파도 크기를 글자로: 사인파는 가장 큰 진폭, 불규칙 바다(Sea, 월미도)는 유의파고. 없거나 아주 작으면 '잔잔'."""
    from sim.water.sea import Sea
    if isinstance(waves, Sea):
        hs = 2 * waves.a_ref   # 불규칙 바다의 a_ref = 지금 배율의 Hs / 2
        return '잔잔' if hs < .01 else f'유의파고 {hs:.2f} m'
    amplitude = max((abs(wave[0]) for wave in waves), default=0.0) if waves else 0.0
    return '잔잔' if amplitude < .005 else f'진폭 {amplitude:.2f} m'


def clip01(value):
    return float(min(1.0, max(0.0, value)))


def boat_state(model, data, robot):
    """보트 위치·방향·수평 속력."""
    import mujoco

    body = robot.body_id
    rotation = data.xmat[body].reshape(3, 3)
    velocity = np.zeros(6)
    mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_BODY, body, velocity, 0)
    return BoatState(pos=tuple(float(v) for v in data.xpos[body, :2]),
                     heading=float(np.arctan2(rotation[1, 0], rotation[0, 0])),
                     speed=float(np.linalg.norm(velocity[3:5])))


class CameraFeed:
    """카메라 영상 + 사람 상자. 영상을 그리는 일이 화면 한 장보다 오래 걸려서, 실제 시간으로 MIN_INTERVAL 마다만 새로 그린다.
    sky(WolmidoWeather) 가 있으면 비·안개를 영상에도 그린다 (날씨 부품은 뷰어 창에만 그려 주므로 여기서 직접 더한다)."""

    MIN_INTERVAL = .2   # [s, 실제 시간]. 영상 한 장이 40 ms 쯤 걸려서 5 fps 로 새로 그린다 (나머지 화면은 더 자주 갱신)
    RAIN_AHEAD = 12.    # 빗줄기 영역 중심을 카메라 앞 이만큼에 둔다 [m]

    def __init__(self, gimbal, watch, sky=None, struggle=None):
        self.gimbal, self.watch, self.sky, self.struggle = gimbal, watch, sky, struggle
        self._frame, self._at, self._cost = None, -1., 0.

    def frame(self, data):
        """(영상 (H, W, 3), 사람 상자 목록)."""
        now = time.monotonic()
        if self._frame is None or now - self._at >= max(self.MIN_INTERVAL, 2.5 * self._cost):   # 그리는 데 오래 걸리면 더 드물게
            image, pose = self._render(data)
            self._frame, self._at = (image, camera_boxes(pose, self.watch)), now
            self._cost = time.monotonic() - now
        return self._frame

    def _render(self, data):
        gimbal = self.gimbal
        pose = gimbal.pose(data)
        with gimbal._projection():
            gimbal._update_scene(data, pose)
            if self.struggle is not None:   # 허우적대는 팔다리·물보라는 뷰어 창에서만 그려 주므로 영상에도 직접 그린다
                self.struggle.draw(gimbal.renderer.scene, gimbal.model, data)
            if self.sky is not None:
                scene, t = gimbal.renderer.scene, float(data.time)
                self.sky.draw_fog(scene, gimbal._camera, t)
                self.sky.draw_rain(scene, pose.position + pose.forward * self.RAIN_AHEAD, t)
            image = gimbal.renderer.render().copy()
        return self._grade(image), pose

    _vignette = {}

    @classmethod
    def _grade(cls, image):
        """영상을 조금 선명하게 (대비·채도를 약간 올리고 가장자리를 살짝 어둡게). 화면 보기용이고 판정에는 쓰지 않는다."""
        height, width = image.shape[:2]
        mask = cls._vignette.get((height, width))
        if mask is None:
            ys, xs = np.mgrid[0:height, 0:width]
            radius = np.hypot((xs - width / 2) / (width / 2), (ys - height / 2) / (height / 2))
            mask = cls._vignette[(height, width)] = (1. - .22 * np.clip(radius - .55, 0., 1.) ** 1.5)[..., None].astype(np.float32)
        pic = image[..., :3].astype(np.float32)
        gray = pic.mean(axis=2, keepdims=True)
        pic = gray + (pic - gray) * 1.18           # 채도
        pic = (pic - 128.) * 1.08 + 128.           # 대비
        return np.clip(pic * mask, 0., 255.).astype(np.uint8)


class HanagaeSource:
    """GPS 출동(하나개 RescueSortie, 월미도 WolmidoSortie)에서 Snapshot 을 만든다. 시뮬은 읽기만 한다."""

    def __init__(self, sortie):
        from sim.world.bathers import BEACH_KINDS
        from sim.world.coast_map import CoastalMap
        from sim.world.struggle import Struggle

        self.sortie = sortie
        world = sortie.world
        coast = next((part for part in world.parts if isinstance(part, CoastalMap)), None)
        self.map = 'wolmido' if coast is None else 'hanagae'
        struggle = next((part for part in world.parts if isinstance(part, Struggle)), None)
        surface = getattr(sortie.water, 'wave_height', None) or (lambda x, y, t: config.WaterParams.SURFACE_Z)
        people = {}
        # 물에 있는 사람만 판정한다 (모래사장에 누운·앉은 사람은 빼기). 월미도에는 익수자 한 명뿐이다
        for group, prefix in () if coast is None else ((coast.bathers, '물놀이'), (coast.route_swimmers, '항로 수영')):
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
        self._feed = None
        self._struggle = struggle
        self._first_distance = None   # 항해 시작 때 목표까지 거리 (진행 막대 기준)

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
        boat = boat_state(sortie.world.model, data, sortie.robot)
        stage = sortie.stage.value
        text = STAGE_TEXT.get(stage, stage)
        if sortie.mission is not None and stage == 'RESCUE':
            text += f" / {sortie.readings()['rescue_phase']}"
        gps = None if sortie.gps_fix is None else tuple(float(v) for v in sortie.gps_fix)
        snap = Snapshot(time=float(data.time), map=self.map, stage=text, boat=boat,
                        people=self.watch.states(), gps=gps, events=list(self.watch.events))
        camera = sortie.person_camera
        if camera is None:
            snap.camera_note = '카메라는 항해를 시작하면 켜집니다'
        else:
            if self._feed is None or self._feed.gimbal is not camera.gimbal:
                self._feed = CameraFeed(camera.gimbal, self.watch, struggle=self._struggle)
            snap.camera, snap.camera_boxes = self._feed.frame(data)
        return self.snapshot_extras(snap)

    def _progress(self):
        """(진행 0~1 또는 None, 이름, 숫자). 항해는 목표까지 남은 거리, 구조는 견인 거리."""
        sortie = self.sortie
        reading, stage = sortie.readings(), sortie.stage.value
        tow, goal = reading.get('tow_progress', 0.0), reading.get('tow_goal')
        if stage == 'COMPLETE':
            return 1.0, '구조 완료', f'{tow:.1f} / {goal:.1f} m' if goal else ''
        if stage == 'FAILED':
            return clip01(tow / goal) if goal else None, '구조 실패', ''
        if goal and tow > .3:
            return clip01(tow / goal), '견인 중', f'{tow:.1f} / {goal:.1f} m'
        gps = reading.get('distance_to_gps')
        if stage == 'TRANSIT' and gps is not None:
            self._first_distance = self._first_distance or max(float(gps), 1.0)
            return clip01(1.0 - gps / self._first_distance), '항해 중', f'목표까지 {gps:.0f} m'
        if stage in ('RESCUE', 'ARRIVED'):
            gap = float(np.linalg.norm(reading['boat_xy'] - reading['victim_xy']))
            return None, '구조 접근', f'사람까지 {gap:.0f} m'
        return None, STAGE_TEXT.get(stage, stage), ''

    def _environment(self):
        waves = getattr(self.sortie.water, 'waves', None)
        return [('파도', wave_text(waves))] if isinstance(waves, (tuple, list)) else []

    def snapshot_extras(self, snap):
        snap.progress, snap.progress_label, snap.progress_value = self._progress()
        snap.environment = self._environment()
        return snap


# 월미도: 바다는 -x, 방파제·해변은 x = 0 쪽 (config.Wolmido.WALL_FACE_X). 배 출발 (-3, 15), 사람 (-38, 4)
HANAGAE_BOUNDS = (-260.0, 40.0, -120.0, 120.0)
WOLMIDO_BOUNDS = (-50.0, 8.0, -10.0, 30.0)
WOLMIDO_SHORE_X = 0.0
HOLD_STAGE_TEXT = {'APPROACH': '접근', 'GRAB': '잡기 대기', 'TOW': '견인', 'COMPLETE': '구조 완료', 'FAILED': '구조 실패'}


class WolmidoSource:
    """월미도 미션(build_wolmido 가 돌려준 HoldMission·LaunchMission)에서 Snapshot 을 만든다. 시뮬은 읽기만 한다.

    월미도에는 판정할 사람이 익수자 한 명뿐이다 (해안 신고자는 판정하지 않는다).
    월미도 조립에는 회전대 카메라가 없어서 여기서 따로 만들어 update() 마다 갱신한다 (하나개 RescueSortie 와 같은 방식).
    """

    def __init__(self, mission, *, shore=None, camera_hz=5.0, camera=True):
        """camera=False: 회전대 카메라를 만들지 않는다 (판정·경보·기록만). 전체 시뮬 GUI(sim_gui)는 자기 카메라 화면이
        따로 있어 같은 장면을 한 번 더 그리지 않으려고 끈다 (2026-12-10)."""
        from sim.robot.person_camera import PersonCamera, PersonCameraSettings
        from sim.water.water import Water
        from sim.world.human import Human
        from sim.world.struggle import Struggle

        self.mission, self.shore = mission, shore
        world = self.world = mission.world
        human = next(part for part in world.parts if isinstance(part, Human))
        struggle = next((part for part in world.parts if isinstance(part, Struggle)), None)
        water = next(part for part in world.parts if isinstance(part, Water))
        grips = None
        if struggle is None:
            grips = [world.model.site(name).id
                     for name in (config.Names.HUMAN_GRIP_L_SITE, config.Names.HUMAN_GRIP_R_SITE)]
        victim = lambda _t: human_observation(world.data, human, struggle, water.wave_height, grips)  # noqa: E731
        self.watch = PeopleWatch({'victim': ('익수자', victim, True)})
        self.camera = self.feed = None
        if camera:
            self.camera = PersonCamera(world, mission.robot, settings=PersonCameraSettings(update_hz=camera_hz),
                                       initial_guess=world.data.xpos[mission.human_body, :2].copy())
        self._stage = None
        from sim.world.map_wolmido import WolmidoMap
        from sim.world.weather_wolmido import WolmidoWeather

        if self.camera is not None:
            self.feed = CameraFeed(self.camera.gimbal, self.watch,
                                   next((part for part in world.parts if isinstance(part, WolmidoWeather)), None),
                                   struggle)

        tide = next((part.tide_drop for part in world.parts if isinstance(part, WolmidoMap)), 0.0)
        weather = next((part.name for part in world.parts if isinstance(part, WolmidoWeather)), 'clear')
        self.environment = [('물때', '간조' if tide > 0 else '만조'), ('날씨', WEATHER_TEXT.get(weather, weather)),
                            ('파도', wave_text(water.waves))]

    @staticmethod
    def skip_intro(mission, shore):
        """신고·출동 연출을 건너뛰고 배가 물가에 있는 상태로 시작 (run_sim 의 '건너뛰기'와 같은 방식)."""
        import mujoco

        if shore is None:
            return
        shore.elapsed, shore.done, shore.playing = shore.duration, True, False
        shore.write(mission.world.model, mission.world.data)
        mujoco.mj_forward(mission.world.model, mission.world.data)

    def intro_playing(self):
        return self.shore is not None and not self.shore.done

    def stage_text(self):
        mission = self.mission
        if self.intro_playing():
            return '신고·출동 (배를 물가로)'
        if mission.failed:
            return f'구조 실패 ({mission.failure.code.value})'
        if mission.arrived:
            return '구조 완료'
        stage = getattr(mission.stage, 'value', str(mission.stage))
        return HOLD_STAGE_TEXT.get(stage, stage)

    def _progress(self):
        """(진행 0~1 또는 None, 이름, 숫자). 견인은 견인한 거리 / 목표 거리, 그 전에는 사람까지 거리."""
        mission, data = self.mission, self.world.data
        goal = float(mission.settings.tow_distance)
        tow = float(mission.readings().get('tow_progress', 0.0))
        value = f'{tow:.1f} / {goal:.1f} m'
        if self.intro_playing():
            return None, '출동 준비', ''
        if mission.arrived:
            return 1.0, '견인 완료', value
        if mission.failed:
            return clip01(tow / goal), '구조 실패', value
        stage = getattr(mission.stage, 'value', str(mission.stage))
        if stage == 'TOW':
            return clip01(tow / goal), '견인 중', value
        gap = float(np.linalg.norm(data.xpos[mission.robot.body_id, :2] - data.xpos[mission.human_body, :2]))
        return None, HOLD_STAGE_TEXT.get(stage, stage), f'사람까지 {gap:.0f} m'

    def update(self):
        """시뮬 한 걸음 뒤에 부른다."""
        data = self.world.data
        now = float(data.time)
        text = self.stage_text()
        if text != self._stage:
            self.watch.event(now, f'단계: {text}')
            self._stage = text
        self.watch.update(now)
        if self.camera is not None and not self.intro_playing():
            self.camera.update(data)

    def snapshot(self):
        data = self.world.data
        snap = Snapshot(time=float(data.time), map='wolmido', stage=self.stage_text(),
                        boat=boat_state(self.world.model, data, self.mission.robot),
                        people=self.watch.states(), events=list(self.watch.events))
        if self.camera is None:
            snap.camera_note = '카메라 없음'
        elif self.intro_playing():
            snap.camera_note = '카메라는 출동하면 켜집니다'
        else:
            snap.camera, snap.camera_boxes = self.feed.frame(data)
        snap.progress, snap.progress_label, snap.progress_value = self._progress()
        snap.environment = list(self.environment)
        return snap

    def close(self):
        if self.camera is not None:
            self.camera.close()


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


# ── 모니터 창 ─────────────────────────────────────────────────────────
# 한 장의 캔버스에 매번 다시 그린다. 위에서부터: 상태 배너 → 경고 띠 → 카메라 | 지도 → 사람 카드 → 이벤트 기록.
# Tk 기본 글꼴은 한글이 빈칸으로 나와서 (run_sim._hangul_draw 주석) 한글 글자는 run_sim 의 글자 그림 함수로 그리고,
# 영문·숫자만 Tk 글꼴을 쓴다.

CANVAS_W = 1280
MARGIN = 12
BANNER_H, ALERT_H = 56, 46
CAM_W, CAM_H = 720, 405
MAP_W = CANVAS_W - 3 * MARGIN - CAM_W
STATUS_Y, STATUS_H = BANNER_H + ALERT_H + 6, 40   # 진행 줄: 견인 막대(왼쪽) + 환경 정보(오른쪽)
MAIN_Y = STATUS_Y + STATUS_H + 8
CARDS_Y = MAIN_Y + CAM_H + 12
CARD_W, CARD_H, CARD_GAP, CARD_SLOTS = 198, 150, 10, 6
LOG_Y = CARDS_Y + CARD_H + 12
LOG_LINES, LOG_PITCH = 4, 28   # 한글 글자 그림은 한 줄이 약 28 px
CANVAS_H = LOG_Y + 28 + LOG_LINES * LOG_PITCH + 6

BG, PANEL, PANEL_EDGE = '#0b0e13', '#12161d', '#222a35'
HEADER_BG, BAR_BG, ACCENT = '#0e1218', '#0e1218', '#4c8dff'
TEXT_DIM, TEXT, TEXT_STRONG = '#7b8796', '#c9d1db', '#f2f5f8'
WATER, SAND, GRID = '#0f2c40', '#2f2e27', '#17405a'


def mix(color, base, amount):
    """color 를 base 위에 amount(0~1) 만큼 섞은 색. 어두운 바탕에 깔 은은한 색조를 만든다."""
    c1 = tuple(int(color[i:i + 2], 16) for i in (1, 3, 5))
    c2 = tuple(int(base[i:i + 2], 16) for i in (1, 3, 5))
    return '#%02x%02x%02x' % tuple(round(a * amount + b * (1 - amount)) for a, b in zip(c1, c2))


PHASE_COLORS = (('실패', '#e5484d'), ('완료', '#3fb27f'), ('견인', '#e0933a'), ('잡기', '#e0933a'), ('구조', '#e0933a'),
                ('접근', '#4c8dff'), ('항해', '#4c8dff'), ('입수', '#4c8dff'))


def phase_color(stage):
    """상태 배너 색: 실패 빨강, 완료 초록, 잡기·견인·구조 주황, 접근·항해 파랑, 나머지 회청색."""
    return next((color for word, color in PHASE_COLORS if word in stage), '#4a5a6a')


def event_color(text):
    for word, color in (('경보', '#f08a8d'), ('익수', '#f08a8d'), ('실패', '#f08a8d'), ('의심', '#e6c47a'), ('완료', '#7fd1a9')):
        if word in text:
            return color
    return TEXT


class _Cairo:
    """맑은 고딕(보통·굵게)으로 투명 배경 글자 그림(PNG)을 만든다. 글꼴·라이브러리가 없으면 get() 이 None."""

    _instance, _tried = None, False
    FONTS = (('/mnt/c/Windows/Fonts/malgun.ttf', '~/.local/share/fonts/malgun.ttf'),
             ('/mnt/c/Windows/Fonts/malgunbd.ttf', '~/.local/share/fonts/malgunbd.ttf'))

    @classmethod
    def get(cls):
        if not cls._tried:
            cls._tried = True
            try:
                cls._instance = cls()
            except Exception:
                cls._instance = None
        return cls._instance

    def __init__(self):
        import ctypes
        import os

        self.ctypes = ctypes
        ft, cairo = ctypes.CDLL('libfreetype.so.6'), ctypes.CDLL('libcairo.so.2')
        ft.FT_Init_FreeType.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
        ft.FT_New_Face.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_long, ctypes.POINTER(ctypes.c_void_p)]
        library = ctypes.c_void_p()
        if ft.FT_Init_FreeType(ctypes.byref(library)) != 0:
            raise OSError('freetype')
        cairo.cairo_ft_font_face_create_for_ft_face.argtypes = [ctypes.c_void_p, ctypes.c_int]
        cairo.cairo_ft_font_face_create_for_ft_face.restype = ctypes.c_void_p
        self._faces = []   # FT 얼굴은 살려 둬야 한다
        self.fonts = []
        for options in self.FONTS:
            path = next((os.path.expanduser(p) for p in options if os.path.isfile(os.path.expanduser(p))), None)
            if path is None:
                self.fonts.append(None)
                continue
            face = ctypes.c_void_p()
            if ft.FT_New_Face(library, path.encode(), 0, ctypes.byref(face)) != 0:
                raise OSError(path)
            self._faces.append(face)
            self.fonts.append(cairo.cairo_ft_font_face_create_for_ft_face(face, 0))
        if self.fonts[0] is None:
            raise OSError('맑은 고딕 없음')
        if self.fonts[1] is None:
            self.fonts[1] = self.fonts[0]
        void, dbl = ctypes.c_void_p, ctypes.c_double

        class Ext(ctypes.Structure):
            _fields_ = [(name, dbl) for name in ('xb', 'yb', 'w', 'h', 'xa', 'ya')]

        class FontExt(ctypes.Structure):
            _fields_ = [(name, dbl) for name in ('ascent', 'descent', 'height', 'max_x', 'max_y')]

        for name, args, res in (
                ('cairo_image_surface_create', [ctypes.c_int, ctypes.c_int, ctypes.c_int], void),
                ('cairo_create', [void], void), ('cairo_destroy', [void], None), ('cairo_surface_destroy', [void], None),
                ('cairo_set_font_face', [void, void], None), ('cairo_set_font_size', [void, dbl], None),
                ('cairo_set_source_rgb', [void, dbl, dbl, dbl], None), ('cairo_move_to', [void, dbl, dbl], None),
                ('cairo_show_text', [void, ctypes.c_char_p], None),
                ('cairo_text_extents', [void, ctypes.c_char_p, ctypes.POINTER(Ext)], None),
                ('cairo_font_extents', [void, ctypes.POINTER(FontExt)], None),
                ('cairo_surface_write_to_png_stream', [void, void, void], ctypes.c_int)):
            func = getattr(cairo, name)
            func.argtypes, func.restype = args, res
        self.cairo, self.Ext, self.FontExt = cairo, Ext, FontExt
        self._measure = cairo.cairo_create(cairo.cairo_image_surface_create(0, 8, 8))

    def _face(self, context, size, bold):
        self.cairo.cairo_set_font_face(context, self.fonts[1 if bold else 0])
        self.cairo.cairo_set_font_size(context, size)

    def png(self, text, size, rgb, bold=False, max_width=None):
        """글자 그림 (PNG 바이트, 너비, 높이). 배경은 투명. max_width 를 넘으면 단어 단위로 줄을 나눈다."""
        cairo, ctypes = self.cairo, self.ctypes
        self._face(self._measure, size, bold)

        def extent(line):
            ext = self.Ext()
            cairo.cairo_text_extents(self._measure, line.encode(), ctypes.byref(ext))
            return ext

        fe = self.FontExt()
        cairo.cairo_font_extents(self._measure, ctypes.byref(fe))
        lines = []
        for paragraph in text.split('\n'):
            current = ''
            for word in paragraph.split(' '):
                trial = word if not current else f'{current} {word}'
                if not max_width or extent(trial).xa <= max_width or not current:
                    current = trial
                else:
                    lines.append(current)
                    current = word
            lines.append(current)
        exts = [extent(line) for line in lines]
        line_h = int(fe.ascent + fe.descent) + 2
        width = int(max(max(e.xa, e.xb + e.w) for e in exts)) + 4
        height = line_h * len(lines) + 2
        surface = cairo.cairo_image_surface_create(0, max(width, 1), max(height, 1))   # ARGB32: 처음엔 모두 투명
        context = cairo.cairo_create(surface)
        self._face(context, size, bold)
        cairo.cairo_set_source_rgb(context, *rgb)
        for index, (line, ext) in enumerate(zip(lines, exts)):
            cairo.cairo_move_to(context, 1 - ext.xb if ext.xb > 0 else 1, 1 + index * line_h + fe.ascent)
            cairo.cairo_show_text(context, line.encode())
        buf = bytearray()
        writer = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.POINTER(ctypes.c_ubyte), ctypes.c_uint)

        def write(_closure, data, length):
            buf.extend(ctypes.string_at(data, length))
            return 0

        callback = writer(write)
        cairo.cairo_surface_write_to_png_stream(surface, callback, None)
        cairo.cairo_destroy(context)
        cairo.cairo_surface_destroy(surface)
        return bytes(buf), width, height


def _rgb(color):
    color = str(color).strip()
    if color.startswith('#') and len(color) == 7:
        return tuple(int(color[i:i + 2], 16) / 255 for i in (1, 3, 5))
    return (1., 1., 1.)


class _Painter:
    """캔버스에 글자·둥근 상자를 그린다. 글자는 투명 배경 그림(캐시), 글꼴이 없으면 Tk 글자로 대신한다."""

    CACHE_LIMIT = 600

    def __init__(self, canvas):
        import tkinter.font as tkfont

        self.canvas = canvas
        self._tkfont = tkfont
        families = set(tkfont.families(canvas))
        self.family = next((name for name in ('Malgun Gothic', 'Noto Sans CJK KR', 'NanumGothic', 'DejaVu Sans')
                            if name in families), 'TkDefaultFont')
        self._fonts, self._images = {}, {}

    def font(self, size, bold=False):
        key = (size, bold)
        if key not in self._fonts:
            self._fonts[key] = self._tkfont.Font(root=self.canvas, family=self.family, size=-size,
                                                 weight='bold' if bold else 'normal')
        return self._fonts[key]

    def new_frame(self):
        """그림을 다 지운 직후에 부른다. 글자 그림이 너무 쌓이면 비운다."""
        if len(self._images) > self.CACHE_LIMIT:
            self._images.clear()

    def _photo(self, text, size, fg, bold, max_width):
        key = (text, size, fg, bold, max_width)
        if key not in self._images:
            import tkinter as tk

            engine, photo = _Cairo.get(), None
            if engine is not None:
                try:
                    data, _w, _h = engine.png(text, size, _rgb(fg), bold, max_width)
                    photo = tk.PhotoImage(data=data, master=self.canvas)
                except Exception:
                    photo = None
            self._images[key] = photo
        return self._images[key]

    def size(self, text, size=14, bold=False, max_width=None):
        """글자가 차지하는 (너비, 높이) [px]."""
        photo = self._photo(text, size, '#ffffff', bold, max_width)
        if photo is not None:
            return photo.width(), photo.height()
        font = self.font(size, bold)
        return font.measure(text), font.metrics('linespace')

    def text(self, x, y, text, *, size=14, fg=TEXT_STRONG, bg=None, anchor='nw', bold=False, tags=(), max_width=None):
        """글자 하나(또는 여러 줄). 돌려주는 값은 캔버스 항목 번호. bg 는 옛 호출과 맞추려고 받기만 한다 (배경은 투명)."""
        photo = self._photo(text, size, fg, bold, max_width)
        if photo is not None:
            return self.canvas.create_image(x, y, image=photo, anchor=anchor, tags=tags)
        return self.canvas.create_text(x, y, text=text, fill=fg, font=self.font(size, bold), anchor=anchor, tags=tags,
                                       width=max_width or 0)

    def rrect(self, x0, y0, x1, y1, r=10, *, fill='', outline='', width=1, tags=()):
        """둥근 모서리 상자."""
        r = max(0, min(r, (x1 - x0) / 2, (y1 - y0) / 2))
        points = [x0 + r, y0, x1 - r, y0, x1, y0, x1, y0 + r, x1, y1 - r, x1, y1, x1 - r, y1, x0 + r, y1, x0, y1,
                  x0, y1 - r, x0, y0 + r, x0, y0]
        return self.canvas.create_polygon(points, smooth=True, fill=fill, outline=outline, width=width, tags=tags)

    def chip(self, x, y, text, *, size=14, fg=TEXT_STRONG, fill=PANEL, outline='', bold=True, padx=10, pady=2,
             anchor='nw', tags=(), r=None, max_width=None):
        """글자를 담은 둥근 알약. 돌려주는 값은 (x0, y0, x1, y1)."""
        w, h = self.size(text, size, bold, max_width)
        cw, ch = w + 2 * padx, h + 2 * pady
        if anchor == 'center':
            x0, y0 = x - cw / 2, y - ch / 2
        else:
            x0 = x if 'w' in anchor else x - cw if 'e' in anchor else x - cw / 2
            y0 = y if 'n' in anchor else y - ch if 's' in anchor else y - ch / 2
        self.rrect(x0, y0, x0 + cw, y0 + ch, r if r is not None else ch / 2, fill=fill, outline=outline, tags=tags)
        self.text(x0 + padx, y0 + pady, text, size=size, fg=fg, bold=bold, tags=tags, max_width=max_width)
        return x0, y0, x0 + cw, y0 + ch


class ControlBar:
    """창 맨 위의 조작 줄: 맵(하나개·월미도)·월미도 환경(잔잔·파도·간조)·날씨(맑음·비·안개)와 시작 버튼.
    누르면 on_select(맵, 환경, 날씨) · on_start(명령). 시연 모드(title)에서는 선택 대신 지금 시나리오 제목을 보인다.
    Tk 위젯은 한글이 비어 보여서 캔버스에 직접 그린다."""

    HEIGHT = 46
    MAPS = (('hanagae', '하나개'), ('wolmido', '월미도'))
    ENVS = (('calm', '잔잔'), ('waves', '파도'), ('low_tide', '간조'))
    WEATHERS = (('clear', '맑음'), ('rain', '비'), ('fog', '안개'))

    def __init__(self, parent, on_select, *, map_name='hanagae', env='calm', weather='clear', on_start=None):
        import tkinter as tk

        self.canvas = tk.Canvas(parent, width=CANVAS_W, height=self.HEIGHT, bg=BAR_BG, highlightthickness=0)
        self.canvas.pack(side='top')
        self.paint = _Painter(self.canvas)
        self.on_select, self.on_start = on_select, on_start
        self.map, self.env, self.weather, self.note = map_name, env, weather, ''
        self.title, self.waiting = '', False   # waiting: 시작을 기다리는 중 (시작 버튼을 강조)
        self._hits = []
        self.canvas.bind('<Button-1>', self._click)
        self.draw()

    def draw(self):
        c, p = self.canvas, self.paint
        c.delete('all')
        p.new_frame()
        self._hits = []
        c.create_line(0, self.HEIGHT - 1, CANVAS_W, self.HEIGHT - 1, fill=PANEL_EDGE)
        right = CANVAS_W - MARGIN
        if self.on_start is not None:
            label, key = ('▶  시작', 'start') if self.waiting else ('↻  처음부터', 'restart')
            box = p.chip(right, self.HEIGHT // 2, label, size=14, bold=True, anchor='e', padx=18, pady=3, r=5,
                         fg=TEXT_STRONG if self.waiting else TEXT, fill=ACCENT if self.waiting else PANEL,
                         outline=ACCENT if self.waiting else '#2c3744')
            self._hits.append((box, ('cmd', key)))
            right = box[0] - 14
        if self.title:
            c.create_oval(MARGIN + 2, self.HEIGHT // 2 - 4, MARGIN + 10, self.HEIGHT // 2 + 4, fill=ACCENT, outline='')
            p.text(MARGIN + 20, self.HEIGHT // 2, self.title, size=16, bold=True, anchor='w', max_width=right - 300)
            p.text(right, self.HEIGHT // 2, self.note or 'Space 시작 · → 다음 · 1 2 3 배속', size=12, fg=TEXT_DIM, anchor='e')
            return
        wolmido = self.map == 'wolmido'
        x = MARGIN
        x = self._group(x, '맵', self.MAPS, 'map', self.map, True)
        x = self._group(x + 20, '환경', self.ENVS, 'env', self.env if wolmido else None, wolmido)
        x = self._group(x + 20, '날씨', self.WEATHERS, 'weather', self.weather if wolmido else None, wolmido)
        if not wolmido:
            p.text(x + 14, self.HEIGHT // 2, '환경·날씨는 월미도에서 선택', size=12, fg='#566273', anchor='w')
        if self.note:
            p.text(right, self.HEIGHT // 2, self.note, size=13, fg=TEXT_DIM, anchor='e')

    def _group(self, x, label, options, kind, current, enabled):
        item = self.paint.text(x, self.HEIGHT // 2, label, size=12, fg=TEXT_DIM if enabled else '#46525f', anchor='w')
        x = self.canvas.bbox(item)[2] + 8
        for key, text in options:
            x = self._button(x, text, key == current, (kind, key), enabled)
        return x

    def _button(self, x, label, active, action, enabled):
        fill = mix(ACCENT, BAR_BG, .22) if active else PANEL if enabled else BAR_BG
        edge = ACCENT if active else '#2c3744' if enabled else '#1a212b'
        fg = TEXT_STRONG if active else TEXT if enabled else '#46525f'
        box = self.paint.chip(x, self.HEIGHT // 2, label, size=13, fg=fg, fill=fill, outline=edge, bold=active, padx=14,
                              pady=3, anchor='w', r=5)
        if enabled:
            self._hits.append((box, action))
        return box[2] + 4

    def _click(self, event):
        for (x0, y0, x1, y1), (kind, key) in self._hits:
            if x0 <= event.x <= x1 and y0 <= event.y <= y1:
                if kind == 'cmd':
                    if self.on_start is not None:
                        self.on_start(key)
                    return
                pick = dict(map=self.map, env=self.env, weather=self.weather)
                pick[kind] = key
                if pick != dict(map=self.map, env=self.env, weather=self.weather):
                    self.map, self.env, self.weather = pick['map'], pick['env'], pick['weather']
                    self.on_select(self.map, self.env, self.weather)
                return

    def set_title(self, title):
        self.title = title
        self.draw()

    def set_note(self, text):
        self.note = text
        self.draw()

    def set_waiting(self, waiting):
        if waiting != self.waiting:
            self.waiting = waiting
            self.draw()


class MonitorWindow:
    """모니터링 창. root(tk.Tk) 아래 Toplevel 로 연다. show(snapshot) 로 다시 그린다.

    위에서부터: (조작 줄) → 상태 줄(단계·시계) → 경고 띠(익수 감지 시 깜박임) → 진행 줄(견인 막대·환경) →
    카메라(사람 상자 = 상태 색) | 지도(격자·지나온 길·익수자까지 거리) → 사람별 카드 → 이벤트 기록.
    """

    MAP_SIZE = (MAP_W, CAM_H)
    MAP_NAMES = {'hanagae': '하나개', 'wolmido': '월미도'}

    def __init__(self, root, *, bounds=(-260.0, 40.0, -120.0, 120.0), shore_x=None, on_select=None, map_name='hanagae',
                 env='calm', weather='clear', on_start=None):
        import tkinter as tk

        self.bounds = bounds   # 지도 범위 (x0, x1, y0, y1) [m]. 하나개: 앞바다(-x) ~ 해안
        self.shore_x = shore_x   # 해안선 x [m]. None 이면 하나개 SHORE_X
        self.win = tk.Toplevel(root)
        self.win.title('TetherRescue 모니터')
        self.win.configure(bg=BG)
        self.bar = (ControlBar(self.win, on_select, map_name=map_name, env=env, weather=weather, on_start=on_start)
                    if on_select else None)
        self.canvas = tk.Canvas(self.win, width=CANVAS_W, height=CANVAS_H, bg=BG, highlightthickness=0)
        self.canvas.pack()
        self.paint = _Painter(self.canvas)
        self._track, self._last_time, self._photo, self._photo_src = [], -1.0, None, None
        self._card_boxes = []

    def set_view(self, bounds, shore_x):
        """맵을 바꿀 때: 지도 범위·해안선을 바꾸고 보트 지나온 길을 지운다."""
        self.bounds, self.shore_x = bounds, shore_x
        self._track, self._last_time = [], -1.0

    # ── 좌표 ──
    def _to_map(self, x, y):
        """월드 (x, y) → 캔버스 픽셀. 오른쪽이 해안(+x), 위쪽이 +y."""
        x0, x1, y0, y1 = self.bounds
        return (MARGIN * 2 + CAM_W + (x - x0) / (x1 - x0) * MAP_W, MAIN_Y + (y1 - y) / (y1 - y0) * CAM_H)

    # ── 한 장 그리기 ──
    def show(self, snap):
        c = self.canvas
        c.delete('all')
        self.paint.new_frame()
        self._card_boxes = []
        if snap.time < self._last_time - 1.0:
            self._track = []   # 처음부터 다시 시작
        self._last_time = snap.time
        self._banner(snap)
        self._alert(snap)
        self._status(snap)
        self._camera(snap)
        self._map(snap)
        self._cards(snap)
        self._log(snap)

    def _header(self, title, right_text=None, right_tag=None, color=ACCENT):
        c, p = self.canvas, self.paint
        c.create_rectangle(0, 0, CANVAS_W, BANNER_H, fill=HEADER_BG, outline='')
        c.create_rectangle(0, BANNER_H - 1, CANVAS_W, BANNER_H, fill=PANEL_EDGE, outline='')
        c.create_rectangle(MARGIN + 2, BANNER_H // 2 - 6, MARGIN + 14, BANNER_H // 2 + 6, fill=color, outline='')
        item = p.text(MARGIN + 28, BANNER_H // 2, title, size=22, bold=True, anchor='w')
        return c.bbox(item)[2]

    def show_summary(self, rows):
        """시연이 다 끝난 뒤 시나리오별 결과 표. rows = [(제목, 결과 글, 성공 여부, 시간 [s], 거리 글)]"""
        c, p = self.canvas, self.paint
        c.delete('all')
        p.new_frame()
        end = self._header('시연 결과')
        ok = sum(1 for r in rows if r[2])
        color = LEVEL_COLOR[NORMAL] if ok == len(rows) else LEVEL_COLOR[WATCH]
        p.text(CANVAS_W - MARGIN, BANNER_H // 2, f'{ok} / {len(rows)} 완료', size=20, bold=True, fg=color, anchor='e')
        y = BANNER_H + 26
        for head, x in (('시나리오', 40), ('결과', 700), ('걸린 시간', 860), ('견인 거리', 1020)):
            p.text(x, y, head, size=12, fg=TEXT_DIM)
        y += 28
        c.create_line(MARGIN, y, CANVAS_W - MARGIN, y, fill=PANEL_EDGE)
        for i, (title, result, good, seconds, distance) in enumerate(rows, 1):
            color = LEVEL_COLOR[NORMAL] if good else LEVEL_COLOR[DANGER]
            mid = y + 30
            p.text(MARGIN + 14, mid, f'{i:02d}', size=15, fg=TEXT_DIM, anchor='w')
            p.text(70, mid, title, size=17, anchor='w')
            p.chip(700, mid, result, size=14, fg=mix(color, '#ffffff', .35), fill=mix(color, PANEL, .18), outline=mix(color, PANEL, .5),
                   padx=12, pady=2, anchor='w', r=4)
            p.text(860, mid, f'{int(seconds) // 60:02d}:{int(seconds) % 60:02d}', size=17, bold=True, anchor='w')
            p.text(1020, mid, distance or '-', size=17, anchor='w')
            y += 60
            c.create_line(MARGIN, y, CANVAS_W - MARGIN, y, fill=PANEL_EDGE)

    def _banner(self, snap):
        c, p = self.canvas, self.paint
        color = phase_color(snap.stage)
        end = self._header(snap.stage, color=color)
        p.text(end + 18, BANNER_H // 2 + 1, f'{self.MAP_NAMES.get(snap.map, snap.map)}  ·  구조 모니터링', size=13, fg=TEXT_DIM,
               anchor='w')
        minutes, seconds = divmod(int(snap.time), 60)
        clock = p.text(CANVAS_W - MARGIN, BANNER_H // 2, f'{minutes:02d}:{seconds:02d}', size=24, bold=True, anchor='e')
        p.text(c.bbox(clock)[0] - 22, BANNER_H // 2 + 1, f'로봇 {snap.boat.speed * 3.6:.1f} km/h', size=13, fg=TEXT_DIM, anchor='e')

    def _alert(self, snap):
        c, p = self.canvas, self.paint
        danger = [q for q in snap.people if q.level == DANGER]
        watch = [q for q in snap.people if q.level == WATCH]
        if danger:
            tone = LEVEL_COLOR[DANGER]
            edge = tone if int(snap.time * 2) % 2 == 0 else mix(tone, PANEL, .45)   # 0.5초마다 깜박임
            message = f'익수 감지 {len(danger)}명  —  {danger[0].label}: {danger[0].reason or "판정 중"}'
        elif watch:
            tone, edge = LEVEL_COLOR[WATCH], LEVEL_COLOR[WATCH]
            message = f'주의 {len(watch)}명  —  {watch[0].label}: {watch[0].reason}'
        else:
            tone, edge = LEVEL_COLOR[NORMAL], mix(LEVEL_COLOR[NORMAL], PANEL, .45)
            message = f'감시 중  —  이상 없음 (사람 {len(snap.people)}명 모두 정상)'
        y0, y1 = BANNER_H + 6, BANNER_H + ALERT_H - 2
        p.rrect(MARGIN, y0, CANVAS_W - MARGIN, y1, 6, fill=mix(tone, BG, .16), outline=edge)
        c.create_rectangle(MARGIN, y0 + 3, MARGIN + 4, y1 - 3, fill=tone, outline='')
        mid = (y0 + y1) / 2
        p.text(MARGIN + 22, mid, message, size=17, bold=True, fg=mix(tone, '#ffffff', .62), anchor='w',
               max_width=CANVAS_W - 2 * MARGIN - 40)

    def _status(self, snap):
        """진행 줄: 왼쪽에 구조 진행 막대(견인 거리 / 목표), 오른쪽에 환경 정보(물때·날씨·파도)."""
        c, p = self.canvas, self.paint
        y0 = STATUS_Y
        mid = y0 + STATUS_H / 2
        left_box = (MARGIN, y0, MARGIN + CAM_W, y0 + STATUS_H)
        right_box = (MARGIN * 2 + CAM_W, y0, CANVAS_W - MARGIN, y0 + STATUS_H)
        for box in (left_box, right_box):
            p.rrect(*box, 6, fill=PANEL, outline=PANEL_EDGE)
        L, R = ('statusL',), ('statusR',)
        label = p.text(MARGIN + 16, mid, snap.progress_label or '진행', size=15, bold=True, anchor='w', tags=L)
        bar_x0 = max(c.bbox(label)[2] + 16, MARGIN + 130)
        bar_x1 = MARGIN + CAM_W - 210
        failed = '실패' in snap.progress_label
        color = LEVEL_COLOR[DANGER] if failed else LEVEL_COLOR[NORMAL] if snap.progress_label.endswith('완료') else '#e0933a'
        c.create_line(bar_x0, mid, bar_x1, mid, fill='#0b0e13', width=8, capstyle='round', tags=L)
        if snap.progress is not None:
            fill_to = bar_x0 + (bar_x1 - bar_x0) * snap.progress
            if fill_to > bar_x0 + 1:
                c.create_line(bar_x0, mid, fill_to, mid, fill=color, width=8, capstyle='round', tags=L)
            pct = p.text(bar_x1 + 14, mid, f'{snap.progress * 100:.0f}%', size=15, bold=True, anchor='w', tags=L)
            value_x = c.bbox(pct)[2] + 10
        else:
            for x in range(int(bar_x0) + 8, int(bar_x1) - 6, 14):   # 아직 진행률을 모르면 점선 막대
                c.create_line(x, mid, x + 6, mid, fill='#2c3744', width=2, tags=L)
            value_x = bar_x1 + 14
        if snap.progress_value:
            p.text(value_x, mid, snap.progress_value, size=13, fg=TEXT, anchor='w', tags=L, max_width=MARGIN + CAM_W - value_x - 8)
        x = right_box[0] + 16
        for index, (name, value) in enumerate(snap.environment):
            if index:
                c.create_line(x - 12, y0 + 10, x - 12, y0 + STATUS_H - 10, fill=PANEL_EDGE, tags=R)
            label = p.text(x, mid, name, size=12, fg=TEXT_DIM, anchor='w', tags=R)
            val = p.text(c.bbox(label)[2] + 7, mid, value, size=15, bold=True, anchor='w', tags=R)
            x = c.bbox(val)[2] + 26
        self._card_boxes += [('statusL', left_box), ('statusR', right_box)]

    def _camera(self, snap):
        c, p = self.canvas, self.paint
        x0, y0 = MARGIN, MAIN_Y
        danger = any(b.level == DANGER for b in snap.camera_boxes)
        c.create_rectangle(x0, y0, x0 + CAM_W, y0 + CAM_H, fill='#05070a', outline='')
        if snap.camera is None:
            p.text(x0 + CAM_W // 2, y0 + CAM_H // 2, snap.camera_note or '카메라 영상 없음', size=16, fg=TEXT_DIM,
                   anchor='center')
        else:
            src_h, src_w = snap.camera.shape[:2]
            scale = min(CAM_W / src_w, CAM_H / src_h)
            width, height = int(src_w * scale), int(src_h * scale)
            left, top = x0 + (CAM_W - width) // 2, y0 + (CAM_H - height) // 2
            if self._photo is None or self._photo_src is not snap.camera:   # 같은 영상이면 다시 변환하지 않는다
                import tkinter as tk
                self._photo = tk.PhotoImage(data=_ppm(snap.camera, width, height), master=c)   # 참조를 쥐고 있어야 보인다
                self._photo_src = snap.camera
            c.create_image(left, top, anchor='nw', image=self._photo)
            for box in snap.camera_boxes:
                u0, v0, u1, v1 = box.box
                bx0, by0 = left + max(u0, 0) * scale, top + max(v0, 0) * scale
                bx1, by1 = left + min(u1, src_w) * scale, top + min(v1, src_h) * scale
                color = LEVEL_COLOR[box.level]
                arm = max(8, min(20, (bx1 - bx0) / 3, (by1 - by0) / 3))
                for cx, cy, sx, sy in ((bx0, by0, 1, 1), (bx1, by0, -1, 1), (bx0, by1, 1, -1), (bx1, by1, -1, -1)):   # 모서리 표시
                    c.create_line(cx, cy + sy * arm, cx, cy, cx + sx * arm, cy, fill=color, width=3, joinstyle='miter')
                c.create_rectangle(bx0, by0, bx1, by1, outline=mix(color, '#000000', .35), width=1)
                label = f'{box.label}  {LEVEL_TEXT[box.level]}  {box.distance:.0f} m'
                lw, lh = p.size(label, 13, True)
                cx0 = min(max(bx0, x0 + 4), x0 + CAM_W - lw - 24)
                cy0 = by0 - lh - 8 if by0 - lh - 8 >= y0 + 4 else min(by0 + 4, y0 + CAM_H - lh - 10)
                if cy0 < y0 + 44 and cx0 < x0 + 170:   # 왼쪽 위 '카메라' 표시와 겹치면 오른쪽으로 비킨다
                    cx0 = x0 + 170
                p.chip(cx0, cy0, label, size=13, fill=mix(color, '#05070a', .82), outline=color, padx=8, pady=1, r=3,
                       fg='#ffffff')
        edge = LEVEL_COLOR[DANGER] if danger else PANEL_EDGE
        c.create_rectangle(x0 + 1, y0 + 1, x0 + CAM_W - 1, y0 + CAM_H - 1, outline=edge, width=2 if danger else 1)
        live = p.chip(x0 + 12, y0 + 12, '회전대 카메라', size=12, fg=TEXT, fill='#05070a', outline='#222a35', bold=False,
                      padx=24, pady=2, r=3)
        if snap.camera is not None:
            c.create_oval(live[0] + 10, (live[1] + live[3]) / 2 - 3, live[0] + 16, (live[1] + live[3]) / 2 + 3,
                          fill='#e5484d' if int(snap.time * 2) % 2 == 0 else '#5b2527', outline='')

    def _map_step(self):
        span = self.bounds[1] - self.bounds[0]
        return 10 if span <= 80 else 20 if span <= 160 else 50

    def _map(self, snap):
        from sim.world.coast_map import SHORE_X

        c, p = self.canvas, self.paint
        x0, x1, y0, y1 = self.bounds
        left, top = MARGIN * 2 + CAM_W, MAIN_Y
        shore = SHORE_X if self.shore_x is None else self.shore_x
        c.create_rectangle(left, top, left + MAP_W, top + CAM_H, fill=WATER, outline='')
        sx, _ = self._to_map(shore, 0)
        sx = min(max(sx, left), left + MAP_W)
        c.create_rectangle(sx, top, left + MAP_W, top + CAM_H, fill=SAND, outline='')
        c.create_line(sx, top, sx, top + CAM_H, fill='#a89d78', width=2)   # 물가선
        step = self._map_step()
        for gx in range(int(x0 // step) * step, int(x1) + 1, step):    # 격자와 눈금 (x 는 아래, y 는 왼쪽)
            if x0 <= gx <= x1:
                px, _ = self._to_map(gx, 0)
                c.create_line(px, top, px, top + CAM_H, fill=GRID if gx < shore else '#4a4637')
                p.text(px + 3, top + CAM_H - 17, str(gx), size=10, fg='#6f8aa0' if gx < shore else '#8a8466')
        for gy in range(int(y0 // step) * step, int(y1) + 1, step):
            if y0 <= gy <= y1:
                _, py = self._to_map(0, gy)
                c.create_line(left, py, sx, py, fill=GRID)
                c.create_line(sx, py, left + MAP_W, py, fill='#4a4637')
                if py <= top + CAM_H - 34:   # x 눈금 글자와 겹치는 맨 아래 눈금은 글자를 뺀다
                    p.text(left + 4, py - 14, str(gy), size=10, fg='#6f8aa0')
        p.chip(left + 10, top + 10, '위에서 본 지도', size=12, fill='#05070a', outline='#222a35', bold=False, padx=10, pady=2,
               r=3, fg=TEXT)
        if sx < left + MAP_W - 60:
            p.text((sx + left + MAP_W) / 2, top + 16, '해안', size=13, fg='#9a936f', anchor='n')
        p.text(left + MAP_W - 10, top + CAM_H - 38, f'격자 {step} m', size=10, fg='#8a8466' if sx < left + MAP_W - 100 else '#6f8aa0',
               anchor='ne')
        legend_x = left + 142
        for level in (DANGER, WATCH, NORMAL):   # 범례
            c.create_oval(legend_x, top + 17, legend_x + 8, top + 25, fill=LEVEL_COLOR[level], outline='')
            item = p.text(legend_x + 13, top + 21, LEVEL_TEXT[level], size=11, fg='#a9bccb', anchor='w')
            legend_x = c.bbox(item)[2] + 12

        # 보트가 지나온 길
        bx, by = self._to_map(*snap.boat.pos)
        if not self._track or math.hypot(bx - self._track[-1][0], by - self._track[-1][1]) > 2:
            self._track.append((bx, by))
            del self._track[:-600]
        if len(self._track) >= 2:
            c.create_line(*[v for point in self._track for v in point], fill='#7fb2ff', width=2, capstyle='round',
                          joinstyle='round')
        if snap.gps is not None:
            gx_, gy_ = self._to_map(*snap.gps)
            c.create_line(gx_ - 6, gy_ - 6, gx_ + 6, gy_ + 6, fill='#cfe3ef', width=2)
            c.create_line(gx_ - 6, gy_ + 6, gx_ + 6, gy_ - 6, fill='#cfe3ef', width=2)

        # 사람 (위험한 사람을 위에 그린다), 보트 ↔ 익수자 거리
        victim = next((q for q in snap.people if q.is_victim), None)
        if victim is not None:
            vx, vy = self._to_map(*victim.pos)
            c.create_line(bx, by, vx, vy, fill='#cfe3ef', dash=(5, 5), width=1)
            meters = math.hypot(snap.boat.pos[0] - victim.pos[0], snap.boat.pos[1] - victim.pos[1])
            if meters >= 2:
                p.chip((bx + vx) / 2, (by + vy) / 2 - 14, f'{meters:.0f} m', size=12, fill='#05070a', outline='#2d4659',
                       padx=7, pady=0, anchor='center', bold=False, r=3, fg=TEXT)
        for person in reversed(snap.people):
            px, py = self._to_map(*person.pos)
            color = LEVEL_COLOR[person.level]
            r = 6 if person.level == DANGER else 5 if person.is_victim or person.level == WATCH else 3
            if person.level == DANGER:   # 퍼지는 고리
                ring = r + 3 + 12 * ((snap.time * 1.2) % 1.0)
                c.create_oval(px - ring, py - ring, px + ring, py + ring, outline=mix(color, WATER, .6), width=1)
            c.create_oval(px - r, py - r, px + r, py + r, fill=color, outline='#ffffff' if person.is_victim else '', width=1)
            if person.level != NORMAL or person.is_victim:
                p.chip(px + r + 6, py - 9, f'{person.label}  {LEVEL_TEXT[person.level]}', size=11, fill=mix(color, '#05070a', .75),
                       outline=color, padx=6, pady=0, r=3, bold=False, fg='#ffffff')
        cos_h, sin_h = math.cos(snap.boat.heading), math.sin(snap.boat.heading)
        hull = [(15, 0), (-9, 8), (-4, 0), (-9, -8)]   # 진행 방향 화살촉 (앞 +u, 왼쪽 +v)
        points = []
        for u, v in hull:
            points += [bx + u * cos_h - v * sin_h, by - u * sin_h - v * cos_h]
        c.create_polygon(points, fill='#f2f5f8', outline='#05070a', width=1, joinstyle='round')

    def _cards(self, snap):
        c, p = self.canvas, self.paint
        people = list(snap.people)   # 이미 위험한 순서
        shown = people if len(people) <= CARD_SLOTS else people[:CARD_SLOTS - 1]
        for index, person in enumerate(shown):
            x0 = MARGIN + index * (CARD_W + CARD_GAP)
            y0 = CARDS_Y
            tag = f'card{index}'
            color = LEVEL_COLOR[person.level]
            alert = person.level != NORMAL
            p.rrect(x0, y0, x0 + CARD_W, y0 + CARD_H, 6, fill=mix(color, PANEL, .1) if alert else PANEL,
                    outline=mix(color, PANEL, .55) if alert else PANEL_EDGE, tags=(tag,))
            if alert:
                c.create_rectangle(x0, y0 + 4, x0 + 4, y0 + CARD_H - 4, fill=color, outline='', tags=(tag,))
            p.text(x0 + 16, y0 + 12, person.label, size=15, bold=True, tags=(tag,), max_width=CARD_W - 30)
            tagbox = p.chip(x0 + 16, y0 + 42, LEVEL_TEXT[person.level], size=14, fg=mix(color, '#ffffff', .4),
                            fill=mix(color, PANEL, .2), outline=mix(color, PANEL, .55), padx=11, pady=1, r=4, tags=(tag,))
            held = p.text(tagbox[2] + 12, (tagbox[1] + tagbox[3]) / 2, '유지', size=12, fg=TEXT_DIM, anchor='w', tags=(tag,))
            p.text(c.bbox(held)[2] + 5, (tagbox[1] + tagbox[3]) / 2, f'{max(0.0, snap.time - person.since):.0f} s', size=14,
                   bold=True, anchor='w', tags=(tag,))
            c.create_line(x0 + 16, y0 + 78, x0 + CARD_W - 16, y0 + 78, fill=PANEL_EDGE, tags=(tag,))
            p.text(x0 + 16, y0 + 88, person.reason or '이상 징후 없음', size=12, fg=TEXT if person.reason else TEXT_DIM,
                   tags=(tag,), max_width=CARD_W - 30)
            self._card_boxes.append((tag, (x0, y0, x0 + CARD_W, y0 + CARD_H)))
        if len(people) > CARD_SLOTS:
            rest = people[CARD_SLOTS - 1:]
            x0, y0, tag = MARGIN + (CARD_SLOTS - 1) * (CARD_W + CARD_GAP), CARDS_Y, 'cardrest'
            p.rrect(x0, y0, x0 + CARD_W, y0 + CARD_H, 6, fill=PANEL, outline=PANEL_EDGE, tags=(tag,))
            p.text(x0 + 16, y0 + 12, f'외 {len(rest)}명', size=15, bold=True, tags=(tag,))
            for row, level in enumerate((DANGER, WATCH, NORMAL)):
                count = sum(q.level == level for q in rest)
                cy = y0 + 62 + row * 30
                c.create_oval(x0 + 18, cy - 4, x0 + 26, cy + 4, fill=LEVEL_COLOR[level], outline='', tags=(tag,))
                p.text(x0 + 38, cy, f'{LEVEL_TEXT[level]}  {count}명', size=14, fg=TEXT, anchor='w', tags=(tag,))
            self._card_boxes.append((tag, (x0, y0, x0 + CARD_W, y0 + CARD_H)))

    def _log(self, snap):
        c, p = self.canvas, self.paint
        p.text(MARGIN + 2, LOG_Y, '이벤트 기록', size=13, bold=True, fg=TEXT_DIM)
        p.text(CANVAS_W - MARGIN, LOG_Y + 2, JUDGE_SOURCE, size=11, fg='#566273', anchor='ne')
        c.create_line(MARGIN, LOG_Y + 26, CANVAS_W - MARGIN, LOG_Y + 26, fill=PANEL_EDGE)
        for row, (when, text) in enumerate(reversed(snap.events[-LOG_LINES:])):   # 새 것이 위
            y = LOG_Y + 32 + row * LOG_PITCH
            mid = y + 12
            minutes, seconds = divmod(int(when), 60)
            color = event_color(text)
            c.create_rectangle(MARGIN + 2, mid - 4, MARGIN + 6, mid + 4, fill=color if row == 0 else '#2c3744', outline='')
            p.text(MARGIN + 18, mid, f'{minutes:02d}:{seconds:02d}', size=13, fg=TEXT_DIM, anchor='w')
            p.text(MARGIN + 76, mid, text, size=14, fg=color if row else TEXT_STRONG, anchor='w', max_width=CANVAS_W - 110)

    def layout_problems(self):
        """화면 밖으로 나갔거나 카드 밖으로 넘친 항목을 찾는다. 창을 눈으로 못 볼 때 쓰는 검사 (시험에서 호출)."""
        problems = []
        for item in self.canvas.find_all():
            box = self.canvas.bbox(item)
            if box and (box[0] < -1 or box[1] < -1 or box[2] > CANVAS_W + 1 or box[3] > CANVAS_H + 1):
                problems.append(f'항목 {item} 가 캔버스 밖: {box}')
        for tag, (x0, y0, x1, y1) in self._card_boxes:
            for item in self.canvas.find_withtag(tag):
                box = self.canvas.bbox(item)
                if box and (box[0] < x0 - 3 or box[1] < y0 - 3 or box[2] > x1 + 3 or box[3] > y1 + 3):   # 테두리 두께 3 px
                    problems.append(f'{tag} 안의 항목 {item} 가 카드 밖: {box} (카드 {x0, y0, x1, y1})')
        return problems


# 시연 시나리오 (제목, 맵, 환경, 날씨). --demo 로 이 순서대로 자동 재생한다.
DEMO_SCENARIOS = (
    ('월미도 · 만조 · 맑음 (기본 구조)', 'wolmido', 'calm', 'clear'),
    ('월미도 · 파도', 'wolmido', 'waves', 'clear'),
    ('월미도 · 간조 (견인 거리 짧아짐)', 'wolmido', 'low_tide', 'clear'),
    ('월미도 · 비', 'wolmido', 'calm', 'rain'),
    ('월미도 · 안개', 'wolmido', 'calm', 'fog'),
    ('하나개 · 익수자 감지 → 출동 → 견인', 'hanagae', 'calm', 'clear'),
)
DEMO_HOLD_MS = 8000          # 시나리오가 끝난 화면을 보여 주는 시간 [ms]
DEMO_LIMIT = 900.0           # 시나리오 하나의 시뮬 제한 시간 [s]
DEMO_SPEEDS = {'1': 1, '2': 2, '3': 4}


class Session:
    """맵·환경 하나의 시뮬레이션. 모니터가 부르는 것만 모아 둔다: source / data / step / finished / close / view / snapshot.

    wait=True 면 시작 버튼 전까지 익수자가 허우적대지 않고 가만히 서 있고(정상), 배도 출동하지 않는다 (물리만 흐른다).
    start() 를 부르면 그때부터 허우적대고 구조가 시작된다. 화면 시계·기록은 start() 시점부터 센다."""

    def __init__(self, map_name, env, skip_intro, weather='clear', wait=False):
        self.started, self.t0 = not wait, 0.0
        self.meta, self._saved = dict(map=map_name, env=env, weather=weather), False
        if map_name == 'hanagae':
            from sim.world.sortie import RescueSortie

            sortie = RescueSortie(skip_intro=skip_intro)
            self.source, self.data, self.world = HanagaeSource(sortie), sortie.world.data, sortie.world
            self._step, self.finished, self.close = sortie.step, (lambda: sortie.done), sortie.close
            self.view = dict(bounds=HANAGAE_BOUNDS, shore_x=None)
        else:
            from sim.world.shore_call import ShoreCall
            from sim.world.view_wolmido import build_wolmido

            mission, _map = build_wolmido(env, weather=weather, struggle=True)
            shore = next((part for part in mission.world.parts if isinstance(part, ShoreCall)), None)
            if skip_intro:
                WolmidoSource.skip_intro(mission, shore)
            elif shore is not None:
                shore.arm(mission.world, mission.robot, mission)
            source = self.source = WolmidoSource(mission, shore=shore)
            self.data, self.world = mission.world.data, mission.world

            def step():
                if source.intro_playing():
                    shore.play_step(mission.world, mission.robot)
                elif not mission.failed and not mission.arrived:
                    mission.step()

            self._step, self.finished, self.close = step, (lambda: mission.failed or mission.arrived), source.close
            self.view = dict(bounds=WOLMIDO_BOUNDS, shore_x=WOLMIDO_SHORE_X)
        self._gate_struggle()

    def _gate_struggle(self):
        """시작 전에는 허우적 세기를 0 으로 (익수자 부품은 건드리지 않고, 이 세션의 사본 함수만 바꾼다)."""
        from sim.world.struggle import Struggle

        struggle = next((part for part in self.world.parts if isinstance(part, Struggle)), None)
        if struggle is not None:
            original = struggle.intensity
            struggle.intensity = lambda data: original(data) if self.started else 0.0

    def step(self):
        if self.started:
            return self._step()
        from sim.world.world import advance_world

        advance_world(self.world)   # 시작 전: 로봇 제어·구조 없이 물리만
        return True

    def start(self):
        if self.started:
            return
        self.started, self.t0 = True, float(self.data.time)
        watch = self.source.watch
        watch.events.clear()
        watch.log.reset(self.t0)
        if hasattr(self.source, '_stage'):
            self.source._stage = None   # 단계 기록을 시작 시점부터 다시 남긴다

    def save_log(self):
        """감지 기록을 한 번만 저장한다 (시작하지 않은 세션은 저장하지 않는다). 저장한 경로 또는 None."""
        if self._saved or not self.started:
            return None
        self._saved = True
        return self.source.watch.log.save(dict(self.meta, seconds=round(float(self.data.time) - self.t0, 1)))

    def snapshot(self):
        """모니터 화면용 Snapshot. 시계·기록 시각은 start() 시점부터 센다."""
        import dataclasses

        snap = self.source.snapshot()
        if not self.started:
            snap.stage = '시작 대기'
            snap.progress, snap.progress_label, snap.progress_value = None, '대기 중', '시작 버튼을 누르세요'
            snap.events = []
        shift = self.t0 if self.started else snap.time   # 대기 중에는 시계 00:00, 사람 유지 시간 0 초
        snap.time -= shift
        snap.events = [(t - shift, text) for t, text in snap.events]
        snap.people = [dataclasses.replace(person, since=person.since - shift) for person in snap.people]
        return snap


def main():
    """구조를 창 없이 돌리면서 모니터 창만 띄운다. 창 위의 맵·환경·날씨 버튼으로 바로 바꾸거나, --demo 로 자동 재생한다."""
    import argparse
    import tkinter as tk

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--map', choices=('hanagae', 'wolmido'), default='hanagae')
    parser.add_argument('--env', choices=tuple(config.Wolmido.ENVIRONMENTS), default='calm',
                        help='월미도 환경 (calm 잔잔·waves 파도·low_tide 간조)')
    parser.add_argument('--weather', choices=('clear', 'rain', 'fog'), default='clear', help='월미도 날씨 (clear 맑음·rain 비·fog 안개)')
    parser.add_argument('--skip-intro', action='store_true', help='출동 연출 없이 배가 물가에 뜬 상태에서 시작')
    parser.add_argument('--demo', action='store_true',
                        help='시연 모드: 시나리오 6개를 순서대로 자동 재생하고 마지막에 결과표를 보여 준다 (→ 건너뛰기, 1·2·3 = 1·2·4배속)')
    parser.add_argument('--no-wait', action='store_true', help='시작 버튼을 기다리지 않고 바로 시작한다 (익수자도 처음부터 허우적댄다)')
    parser.add_argument('--auto-start', type=float, default=None, metavar='SEC',
                        help='시작 버튼을 안 눌러도 SEC 초 뒤에 자동으로 시작한다 (시연 영상을 쉬지 않고 이어 찍을 때)')
    parser.add_argument('--seconds', type=float, default=400.0, help='시뮬 제한 시간 [s] (시연 모드에서는 시나리오마다 900 s)')
    parser.add_argument('--refresh', type=float, default=.25, help='첫 화면 갱신 간격 (시뮬 시간) [s]. 이후에는 실제 흐른 시간만큼 진행한다 (실시간)')
    args = parser.parse_args()

    root = tk.Tk()
    root.withdraw()
    state = {'session': None, 'after': None, 'speed': 1, 'last': None, 'demo': -1, 'results': [], 'recorded': False, 'auto': None}
    first = DEMO_SCENARIOS[0] if args.demo else None
    map_name, env, weather = (first[1:] if first else (args.map, args.env, args.weather))
    window = MonitorWindow(root, on_select=lambda m, e, w: None if args.demo else switch(m, e, w), map_name=map_name, env=env,
                           weather=weather, on_start=lambda command: command_start() if command == 'start' else command_restart(), **dict(bounds=WOLMIDO_BOUNDS, shore_x=WOLMIDO_SHORE_X) if map_name == 'wolmido' else {})
    window.win.protocol('WM_DELETE_WINDOW', root.quit)
    limit = DEMO_LIMIT if args.demo else args.seconds

    def command_start(_event=None):
        session = state['session']
        if session is None or session.started:
            return
        if state['auto'] is not None:
            root.after_cancel(state['auto'])
            state['auto'] = None
        session.start()
        window.bar.set_waiting(False)
        state['last'] = None

    def command_restart():
        if args.demo:
            if state['recorded'] and state['results']:
                state['results'].pop()
            state['demo'] -= 1
            next_scenario()
        else:
            session = state['session']
            switch(window.bar.map, window.bar.env, window.bar.weather) if session is not None else None

    def schedule(delay, func):
        if state['after'] is not None:
            root.after_cancel(state['after'])
        state['after'] = root.after(delay, func)

    def switch(map_name, env, weather):
        if state['after'] is not None:
            root.after_cancel(state['after'])
            state['after'] = None
        window.bar.set_note('불러오는 중…')
        window.win.update()
        if state['session'] is not None:
            state['session'].save_log()
            state['session'].close()
            state['session'] = None
        try:
            session = state['session'] = Session(map_name, env, args.skip_intro or args.demo, weather, wait=not args.no_wait)
        except Exception as error:   # 못 열면 창은 살려 둔다
            window.bar.set_note(f'열지 못했습니다: {error}')
            return
        window.set_view(**session.view)
        window.bar.set_note('')
        window.bar.set_waiting(not session.started)
        state['recorded'], state['last'] = False, None
        if state['auto'] is not None:
            root.after_cancel(state['auto'])
            state['auto'] = None
        if args.auto_start is not None and not session.started:
            state['auto'] = root.after(int(args.auto_start * 1000), command_start)
        schedule(1, tick)

    def record(snap, timed_out, started=True):
        done = '완료' in snap.stage
        text = '건너뜀' if not started else '시간 초과' if timed_out else ('완료' if done else '실패')
        value = snap.progress_value if snap.progress_label.endswith(('완료', '중')) else ''
        state['results'].append((DEMO_SCENARIOS[state['demo']][0], text, done and not timed_out, snap.time, value.split('  ')[-1]))

    def next_scenario():
        state['demo'] += 1
        if state['demo'] >= len(DEMO_SCENARIOS):
            if state['session'] is not None:
                state['session'].save_log()
                state['session'].close()
                state['session'] = None
            window.bar.set_title('시연 종료')
            window.bar.set_note('창을 닫으면 끝납니다')
            window.show_summary(state['results'])
            return
        title, m, e, w = DEMO_SCENARIOS[state['demo']]
        window.bar.set_title(f'시나리오 {state["demo"] + 1}/{len(DEMO_SCENARIOS)}  ·  {title}')
        switch(m, e, w)

    def skip(_event=None):
        if args.demo and 0 <= state['demo'] < len(DEMO_SCENARIOS) and state['session'] is not None:
            if not state['recorded']:
                snap = state['session'].snapshot()
                state['recorded'] = True
                record(snap, True, state['session'].started)
            next_scenario()

    def tick():
        session = state['session']
        now = time.monotonic()
        wall = min(max(now - state['last'], .02), .25) if state['last'] else args.refresh   # 실제 흐른 시간만큼 시뮬을 진행
        state['last'] = now
        target = session.data.time + wall * state['speed']
        while session.data.time < target and not session.finished():
            session.step()
            session.source.update()
        snap = session.snapshot()
        window.show(snap)
        over = session.finished() or session.data.time - session.t0 >= limit
        if over:
            session.save_log()
        if not over:
            schedule(1, tick)
        elif args.demo and not state['recorded']:
            state['recorded'] = True
            record(snap, not session.finished())
            schedule(DEMO_HOLD_MS, next_scenario)
        elif not args.demo:
            state['after'] = None

    window.win.bind('<space>', command_start)
    window.win.bind('<Return>', command_start)
    if args.demo:
        window.win.bind('<Right>', skip)
        for key, factor in DEMO_SPEEDS.items():
            window.win.bind(key, lambda _e, f=factor: state.update(speed=f))
        next_scenario()
    else:
        switch(map_name, env, weather)
    try:
        root.mainloop()
    finally:
        if state['session'] is not None:
            state['session'].save_log()
            state['session'].close()


if __name__ == '__main__':
    main()
