"""TetherRescue 전체 시나리오 실행: python -m sim.run_sim

기본은 GUI 창 하나(sim.world.sim_gui)를 엽니다: 설정·3D 화면·카메라·구조 모니터링이 한 창에 있고, MuJoCo 창은
띄우지 않습니다 (2026-12-10 팀 결정: 전체 시뮬레이션은 GUI 로). 예전처럼 MuJoCo 창 + 설정 창은 --viewer.
로그만 보려면 --headless.
설정 창은 맵과 파도만 먼저 보여 준다. 물때·날씨는 월미도를 고른 뒤에 나타난다.
모든 맵은 출렁이는 수면을 처음부터 만들어 둔다. '잔잔'은 파도 높이 0에서 시작할 뿐이라,
파도 높이 슬라이더를 올리면 어느 맵에서든 창을 다시 열지 않고 바로 출렁인다.
"""

import argparse
from dataclasses import dataclass, replace
import faulthandler
import math
import os
import signal
import time
import tkinter as tk

import numpy as np

# WSL/WSLg에서 창이 안 뜨면 EGL 대신 glfw를 쓴다.
os.environ.setdefault('MUJOCO_GL', 'glfw')

from sim import config
from sim.world.sortie import CRUISE_SPEED, RescueSortie, SortieSettings
from sim.world.victim_report import ReportSettings

MAPS = ('hanagae', 'wolmido')
TIDES = ('high', 'low')
WEATHERS = ('clear', 'rain', 'fog')
GPS_MODES = ('report', 'manual')   # GUI 가 익수자 위치를 받는 방법: 신고 / 직접 찍기 (sortie.SortieSettings.gps_mode)
# 파도 높이 슬라이더 [m]. '출렁임'을 고르면 0일 때 wave_height_on(맵)으로 올린다.
#   두 맵 모두 유의파고 Hs (미현 님 불규칙 파도).
#   하나개: coast_map.hanagae_splash_sea. 기본 1.0 = my_lab 하나개 실험 맵 --hs 1.0.
#   월미도: view_wolmido.wolmido_sea. 기본 1.0 = 하나개와 같다 (2026-12-22 가영, 시뮬을 보고 0.64·0.75·0.85·1.0 중 고름).
#     보트 튕김(선체 바닥 물 밖 시간)은 예전 WAVES_THREE 6.7%, 1.0 에서 7.0%로 비슷하다. 0.64 는 4.3% 지만 파도 느낌이 약했다.
WAVE_HEIGHT_MAX = 1.5
WAVE_HEIGHT_ON = 1.0
WAVE_HEIGHT_ON_HANAGAE = 1.0


def wave_height_on(map_name):
    """'출렁임'을 고르면 올라가는 유의파고 [m]."""
    return WAVE_HEIGHT_ON_HANAGAE if map_name == 'hanagae' else WAVE_HEIGHT_ON
# 배 속도 슬라이더 [m/s]. 최고 10 m/s (36 km/h) 는 정해진 상한이다 — 임의로 내리지 말 것.
#   2026-12-02 cc535fa 에서 4.17 m/s 로 내렸던 것을 2026-12-07 태수가 10 m/s 로 되돌림.
#   지금 추진기(config.Thruster)로는 잔잔한 물 약 4.2 m/s 가 실제 한계라 그 위는 추진기를 다 쓰는 것과 같다.
#   기본값은 U-Safe 공식 최고 속도 15 km/h (sortie.CRUISE_SPEED).
BOAT_SPEED_MIN = 0.2
BOAT_SPEED_MAX = 10.0
BOAT_SPEED_DEFAULT = round(CRUISE_SPEED, 2)
# 재생 배속. 물리 계산이 따라가는 만큼만 빨라진다 (화면에 실제 배속을 같이 표시).
PLAY_SPEEDS = (1, 2, 4, 8)
# 오른쪽 아래 카메라 화면 (하나만 보인다): (state 값, 버튼 글자, 설명)
CAMERA_VIEWS = (
    ('track', '추적 카메라', '사람 쪽으로 고개를 돌리는 회전대 카메라. 배가 어느 쪽을 보든 사람을 계속 비춥니다.'),
    ('bow', '앞 카메라', '배 앞에 고정된 카메라. 바위(주황)·사람(빨강) 박스로 암초 회피가 무엇을 보는지 보여줍니다.'),
)
# 창 닫힘 감시 [실제 s]. 화면 올리기는 평소 0.1초 안팎이라 이보다 오래 걸리면 창이 닫혀 영영 안 끝나는 것으로 본다.
UPLOAD_TIMEOUT = 3.0
CLOSE_TIMEOUT = 3.0    # 창을 닫은 뒤 정리를 기다리는 최대 시간


@dataclass(frozen=True)
class SceneSetup:
    map: str = 'hanagae'
    waves: bool = False
    tide: str = 'high'
    weather: str = 'clear'
    skip_launch: bool = True   # 기본은 출항 연출 생략 (2026-12-07)
    gps: str = 'report'   # GUI 만 쓴다. 화면 없는 실행·MuJoCo 창·결과 대시보드는 open_session 의 기본 'auto'

    def __post_init__(self):
        if self.map not in MAPS:
            raise ValueError(f'맵은 {MAPS} 중 하나여야 합니다.')
        if self.tide not in TIDES:
            raise ValueError(f'물때는 {TIDES} 중 하나여야 합니다.')
        if self.weather not in WEATHERS:
            raise ValueError(f'날씨는 {WEATHERS} 중 하나여야 합니다.')
        if self.gps not in GPS_MODES:
            raise ValueError(f'익수자 위치는 {GPS_MODES} 중 하나여야 합니다.')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--map', choices=MAPS, default='hanagae')
    parser.add_argument('--headless', action='store_true', help='창 없이 로그만 출력')
    parser.add_argument('--viewer', action='store_true',
                        help='예전 방식: MuJoCo 창 + 설정 창 (기본은 GUI 창 하나, sim.world.sim_gui)')
    parser.add_argument('--timeout', type=float, default=400, help='headless 제한 시간 [초]')
    parser.add_argument('--launch-delay', type=float, default=3.0, help='하나개: 지상 대기 [초]')
    parser.add_argument('--victim-range', type=float, default=200.0, help='하나개: 해안–익수자 거리 [m]')
    parser.add_argument('--waves', action='store_true',
                        help='파도 켜고 시작 (철썩 시험의 --sea three: 너울·풍랑·잔물결)')
    parser.add_argument('--tide', choices=TIDES, default='high', help='월미도 물때')
    parser.add_argument('--weather', choices=WEATHERS, default='clear', help='월미도 날씨')
    parser.add_argument('--skip-launch', action=argparse.BooleanOptionalAction, default=True,
                        help='발견 연출을 건너뛰고 배가 이미 바다에 떠 있는 상태에서 시작 (기본). '
                             '연출을 보려면 --no-skip-launch')
    parser.add_argument('--record', metavar='MP4', help='하나개 headless: 추적 카메라 화면에 자세추정 결과를 그려 영상으로 저장')
    parser.add_argument('--detector', choices=('truth', 'yolo'), default='truth',
                        help='익수자를 찾는 방법. truth = 시뮬레이터 정답 (기본), yolo = --pose-model 자세추정 모델')
    parser.add_argument('--obstacle-model', metavar='PT',
                        help='하나개: 바위·물놀이 사람을 뱃머리 카메라와 이 학습 모델(.pt)로 찾아 피한다. 없으면 시뮬레이터 정답')
    parser.add_argument('--pose-model', metavar='PT', help='--record·--detector yolo 에 쓸 자세추정 가중치 (.pt)')
    parser.add_argument('--report-seed', type=int, default=None,
                        help='GUI: 신고 오차를 뽑는 난수 번호. 같은 번호면 같은 신고 (기본: 할 때마다 다름)')
    args = parser.parse_args()
    if args.record and (not args.headless or args.map != 'hanagae'):
        parser.error('--record 는 --headless --map hanagae 와 함께 써야 합니다.')
    if bool(args.pose_model) != (bool(args.record) or args.detector == 'yolo'):
        parser.error('--pose-model 은 --record 또는 --detector yolo 와 함께 주어야 합니다.')
    if args.obstacle_model and args.map != 'hanagae':
        parser.error('--obstacle-model 은 하나개에서만 씁니다 (월미도는 장애물 피하기를 쓰지 않습니다).')
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error('--timeout은 유한한 양수여야 합니다.')
    setup = SceneSetup(args.map, args.waves, args.tide, args.weather, args.skip_launch)
    if args.headless:
        try:
            session, recorder = open_session(setup, args), None
            if args.record:
                from sim.robot.pose_record import PoseRecorder
                recorder = PoseRecorder(session, args.pose_model, args.record)
            try:
                run_headless(session, args.timeout, recorder)
            finally:
                if recorder is not None:
                    recorder.close()
                if args.detector == 'yolo':
                    print(session.person_detector.report())
        except RuntimeError as error:
            parser.exit(1, f'{error}\n')
        return
    try:
        if args.viewer:
            run_with_panel(setup, args)
        else:
            from sim.world.sim_gui import run_gui
            run_gui(setup, args)
    except Exception as error:
        parser.exit(1, f'화면을 열지 못했습니다: {error}\n'
                       f'DISPLAY={os.environ.get("DISPLAY")!r}, MUJOCO_GL={os.environ.get("MUJOCO_GL")!r}\n')
    # 정상 종료. 파이썬 종료 정리(glfw.terminate)가 WSLg 에서 GLX 오류로 죽거나 멈출 때가 있어 바로 끝낸다.
    _flush_and_exit(0)


def open_session(setup, args, gps_mode='auto'):
    """맵을 조립한다. 파도는 항상 넣고, 처음 높이만 setup.waves로 정한다 (잔잔 0, 출렁임 wave_height_on).

    gps_mode: 익수자 GPS (SortieSettings.gps_mode). GUI 는 신고('report') 또는 클릭('manual')으로 부른다 (setup.gps).
      월미도는 그 둘이면 하나개처럼 GPS 로 가서 카메라로 찾는다 (wolmido_sortie). 'auto' 는 예전처럼 익수자의
      실제 좌표로 바로 구조한다 (결과 대시보드·화면 없는 실행의 측정 기준을 그대로 두려고).

    파도가 없는 세계는 출렁이는 수면 형상이 아예 없어서, 나중에 슬라이더를 올려도 배만 흔들리고 화면은 평평했다.
    """
    yolo = getattr(args, 'detector', 'truth') == 'yolo'
    report = ReportSettings(seed=getattr(args, 'report_seed', None))
    if setup.map == 'hanagae':
        settings = SortieSettings(launch_delay=args.launch_delay, victim_range=args.victim_range, gps_mode=gps_mode,
                                  report=report)
        session = HanagaeSession(setup, RescueSortie(
            waves=(), settings=settings, splash_sea=True, skip_intro=setup.skip_launch))
    else:
        from sim.world.view_wolmido import build_wolmido, wolmido_sea
        tide = 0.0 if setup.tide == 'high' else config.Wolmido.LOW_TIDE_DROP
        sea = wolmido_sea(WAVE_HEIGHT_MAX)
        if gps_mode != 'auto':
            from sim.world.wolmido_sortie import WolmidoSortie
            session = WolmidoSession(setup, sortie=WolmidoSortie(
                weather=setup.weather, waves=sea, tide_drop=tide, gps_mode=gps_mode, report=report,
                skip_intro=setup.skip_launch))
        else:
            mission, _map = build_wolmido('calm', weather=setup.weather, struggle=True, wave_set=sea, tide_drop=tide,
                                          camera=yolo)
            session = WolmidoSession(setup, mission)
    _apply_wave_height(session, wave_height_on(setup.map) if setup.waves else 0.0)
    if yolo:
        from sim.robot.pose_detector import YoloPersonDetector
        detector = session.person_detector = YoloPersonDetector(session, args.pose_model)
        if getattr(session, 'sortie', None) is not None:   # 하나개, 월미도 GPS 출동: 출동이 카메라를 만들 때 넣는다
            session.sortie.person_detector = detector
        else:   # 월미도 실제 좌표로 바로 구조
            session.mission.person_camera.detector = detector
    if getattr(args, 'obstacle_model', None):
        from sim.robot.obstacle_detector import YoloObstacles
        session.world.obstacle_sensor = YoloObstacles(session, args.obstacle_model)
    return session


class HanagaeSession:
    speed = 1.0
    foggy = False

    def __init__(self, setup, sortie):
        self.setup = setup
        self.title = 'HANAGAE'
        self.sortie = sortie
        self.world = sortie.world
        self.shore = sortie.shore
        # 해안과 앞바다가 같이 들어오는 고정 시점. 이후에는 마우스가 바꾼 값을 덮어쓰지 않는다.
        self.look = np.array([-40.0, 0.0, 1.0])
        self.distance = 150.0

    def step(self):
        self.sortie.step()
        return self.sortie.done

    def sync_visuals(self, viewer, surface=True):
        """화면 장식을 그리고 올릴 메시 번호들을 돌려준다. surface=False 면 수면 메시는 그대로 둔다
        (앞 프레임 메시를 아직 화면에 올리는 중: 그동안 꼭짓점을 고쳐 쓰지 않는다)."""
        import mujoco
        from sim.world.coast_map import CoastalMap
        coast = next(part for part in self.world.parts if isinstance(part, CoastalMap))
        from sim.world.struggle import Struggle
        coast.animate(self.world.model, self.world.data)
        mujoco.mj_forward(self.world.model, self.world.data)
        water = self.sortie.water
        now = float(self.world.data.time)
        impact = getattr(water, 'impact', None)
        if impact is not None:
            impact.update(now)
        _draw_gps(viewer.user_scn, self.sortie.gps_fix)
        struggle = next((part for part in self.world.parts if isinstance(part, Struggle)), None)
        if struggle is not None:
            struggle.draw(viewer.user_scn, self.world.model, self.world.data)
        # 수면을 먼저 채운다: 물보라·해변 거품이 이번 프레임 수면 높이 위에 놓인다
        meshes = ()
        if surface:
            mesh_id = water.update_surface_visual(self.world.model, self.world.data)
            meshes = () if mesh_id is None else (mesh_id, *getattr(water, 'extra_meshes', ()))
        from sim.world.splash_fx import cam_forward, cam_position
        eye, forward = cam_position(viewer.cam), cam_forward(viewer.cam)
        if impact is not None:
            impact.draw(viewer.user_scn, now, eye, forward)
        _draw_wake(self, viewer, water, self.sortie.robot)
        beach = getattr(water, 'beach', None)
        if beach is not None and beach.mesh is not None:
            beach.draw(viewer.user_scn, now, eye, forward)
        self.sortie.shore.draw(viewer.user_scn)
        box = getattr(self, '_weather_box', None)
        if box is not None:
            box.draw_fog(viewer.user_scn, viewer.cam, self.world.data.time)
            box.draw_rain(viewer.user_scn, viewer.cam.lookat, self.world.data.time)
        _draw_wind(self, viewer)
        return meshes, None

    def lines(self):
        from sim.world.coast_map import SHORE_X
        return _sortie_lines(self.sortie, SHORE_X, 'with the passerby')


def _sortie_lines(sortie, shore_x, intro_place):
    """GPS 출동(RescueSortie)의 상태 글자. shore_x: 앞바다 거리를 재는 물가 x, intro_place: 발견 연출 동안 배가 있는 곳."""
    state = sortie.readings()
    if not sortie.shore.done:
        return (f"Now    {sortie.shore.label()}\n"
                f"Time   {state['time']:.1f} s\n"
                f"Boat   {intro_place}")
    stage = {'STOWED': 'on the beach', 'LAUNCHING': 'entering water',
             'TRANSIT': 'heading out', 'SEARCH': 'searching', 'ARRIVED': 'at the person', 'RESCUE': 'rescue',
             'COMPLETE': 'COMPLETE', 'FAILED': 'FAILED'}.get(state['stage'], state['stage'])
    boat = state['boat_xy'][0]
    place = f'{shore_x - boat:.0f} m offshore' if boat < shore_x else f'{boat - shore_x:.0f} m inland'
    if 'rescue_phase' in state:
        return (f"Stage  {stage} / {state['rescue_phase']}\nTime   {state['time']:.1f} s\nBoat   {place}\n"
                f"Tow    {state['tow_progress']:.0f} / {state['tow_goal']:.0f} m")
    goal = 'not set yet' if state['distance_to_gps'] is None else f"{state['distance_to_gps']:.0f} m left"
    if sortie.failure is not None:   # 구조를 시작하기 전에 실패: 지금은 익수자를 못 찾은 경우뿐
        goal = 'person not found'
    return f"Stage  {stage}\nTime   {state['time']:.1f} s\nBoat   {place}\nGoal   {goal}"


def _draw_gps(scene, gps):
    """장식 장면을 비우고, 신고받거나 찍은 GPS 자리에 초록 화살표를 그린다."""
    import mujoco
    scene.ngeom = 0
    if gps is None:
        return
    start = np.array([*gps, config.WaterParams.SURFACE_Z + .4])
    end = start + np.array([0, 0, 1.2])
    geom = scene.geoms[0]
    mujoco.mjv_initGeom(geom, mujoco.mjtGeom.mjGEOM_ARROW, np.zeros(3), np.zeros(3),
                        np.eye(3).ravel(), [.2, 1., .3, 1.])
    mujoco.mjv_connector(geom, mujoco.mjtGeom.mjGEOM_ARROW, .08, start, end)
    scene.ngeom = 1


class WolmidoSession:
    """sortie 를 주면 GPS 로 찾아가는 출동 (wolmido_sortie), mission 을 주면 익수자의 실제 좌표로 바로 구조."""

    def __init__(self, setup, mission=None, sortie=None):
        from sim.world.shore_call import ShoreCall
        from sim.world.weather_wolmido import WolmidoWeather
        self.setup = setup
        self.title = 'WOLMIDO'
        self.sortie = sortie
        self._mission = mission
        self.world = (mission if sortie is None else sortie).world
        self.robot = (mission if sortie is None else sortie).robot
        self.cruise = 2.0
        self.sky = next((part for part in self.world.parts if isinstance(part, WolmidoWeather)), None)
        self.foggy = bool(self.sky and self.sky.foggy)
        self.shore = next((part for part in self.world.parts if isinstance(part, ShoreCall)), None)
        if sortie is not None:
            pass   # 발견 연출은 sortie 가 스스로 켜거나 건너뛴다
        elif self.shore is not None and setup.skip_launch:
            import mujoco
            self.shore.elapsed = self.shore.duration
            self.shore.done = True
            self.shore.playing = False
            self.shore.write(self.world.model, self.world.data)
            mujoco.mj_forward(self.world.model, self.world.data)
        elif self.shore is not None:
            self.shore.arm(self.world, self.robot, mission)
        # 방파제·해변·앞바다가 같이 들어오는 고정 시점.
        self.look = np.array([-16.0, 8.0, 1.5])
        self.distance = 72.0

    @property
    def mission(self):
        """잡기 구조 (HoldMission). GPS 출동은 익수자를 찾은 뒤에 생기고 그전에는 None."""
        return self._mission if self.sortie is None else self.sortie.mission

    @property
    def speed(self):
        if self.shore is not None and not self.shore.done:
            return 1.0
        return self.cruise

    def step(self):
        if self.sortie is not None:
            self.sortie.step()
            return self.sortie.done
        if self.shore is not None and not self.shore.done:
            self.shore.play_step(self.world, self.mission.robot)
            return False
        if not self.mission.failed and not self.mission.arrived:
            self.mission.step()
        else:
            # 완료·실패 뒤: 하나개(RescueSortie)처럼 배는 멈추고 물리만 흐른다.
            # 예전엔 시간이 멈춰 파도도 멈췄고, 파도 높이 슬라이더를 움직여도 출렁이지 않았다 (2026-12-23 가영).
            from sim.world.world import advance_world
            self.mission.robot.set_command(0, 0)
            advance_world(self.world)
        return self.mission.arrived or self.mission.failed

    def sync_visuals(self, viewer, surface=True):
        from sim.world.struggle import Struggle
        from sim.world.wave_visual import WaveSurface
        world = self.world
        _draw_gps(viewer.user_scn, None if self.sortie is None else self.sortie.gps_fix)
        struggle = next((part for part in world.parts if isinstance(part, Struggle)), None)
        wave = next((part for part in world.parts if isinstance(part, WaveSurface)), None)
        if struggle is not None:
            struggle.draw(viewer.user_scn, world.model, world.data)
        if self.shore is not None:
            self.shore.draw(viewer.user_scn)
        from sim.water.water import Water
        water = next((part for part in world.parts if isinstance(part, Water)), None)
        if water is not None:
            _draw_wake(self, viewer, water, self.robot)
        if self.sky is not None:
            self.sky.draw_fog(viewer.user_scn, viewer.cam, world.data.time)
            self.sky.draw_rain(viewer.user_scn, viewer.cam.lookat, world.data.time)
        _draw_wind(self, viewer)
        if wave is not None and surface:
            wave.update(world.model, world.data.time)
            return None, wave.hfield_id
        return None, None

    def lines(self):
        if self.sortie is not None:
            return _sortie_lines(self.sortie, config.Wolmido.WALL_FACE_X, 'on the sand')
        if self.shore is not None and not self.shore.done:
            return (f"Now    {self.shore.label()}\n"
                    f"Time   {self.world.data.time:.1f} s\n"
                    f"Boat   on the sand")
        state = self.mission.readings()
        status = (self.mission.failure.code.value if self.mission.failed
                  else 'COMPLETE' if self.mission.arrived else state['phase'])
        return (f"Phase  {status}\nTime   {self.world.data.time:.1f} s\n"
                f"Tow    {state['tow_progress']:.1f} m")


def apply_controls(session, state):
    """파도 높이·배 속도·바람·날씨를 지금 시뮬레이션에 바로 반영한다. 창을 다시 열지 않는다.

    실제 파도 = 슬라이더 파도(너울)에 바람이 키운 풍랑을 더한 것 (_sea_height).
    """
    wind = _apply_wind(session, state.get('wind_speed', 0.0), state.get('wind_dir', 0.0))
    _apply_wave_height(session, _sea_height(session, state.get('wave_height', 0.0), wind))
    _apply_boat_speed(session, state.get('boat_speed', BOAT_SPEED_DEFAULT))
    return _apply_weather(session, state.get('weather', session.setup.weather))


def _sea_height(session, swell, wind):
    """슬라이더 파도(너울) + 바람 풍랑 [슬라이더 단위]. 두 파도는 에너지가 더해진다: √(너울² + 풍랑²).

    슬라이더도 풍랑도 유의파고 [m] 다.
    더한 값은 _apply_wave_height 가 WAVE_HEIGHT_MAX 로 자른다.
    """
    windsea = wind.wave_hs(session.world.data.time)
    session.wind_sea = windsea
    return math.hypot(float(swell), windsea)


def _apply_wave_height(session, meters):
    """가장 큰 물결의 평균 대비 높이 [m]. 0이면 수면이 평평하다."""
    meters = float(np.clip(meters, 0.0, WAVE_HEIGHT_MAX))
    # 매 프레임 불린다. 값이 같으면 건너뛴다 (Sea는 배율을 바꿀 때마다 진폭 캐시를 비워 느려진다).
    if getattr(session, '_wave_height', None) == meters:
        return
    session._wave_height = meters
    for part in session.world.parts:
        if getattr(part, 'waves', None) is None:
            continue
        _scale_part_waves(part, meters)


def _scale_part_waves(part, meters):
    base = getattr(part, '_wave_base', None)
    if base is None:
        from sim.water.sea import Sea
        waves = part.waves
        if isinstance(waves, Sea):
            if waves.hs is not None:
                peak = waves.hs   # 불규칙 파도 (하나개): 슬라이더 값 = 유의파고
            else:
                peak = float(np.max(np.abs(waves.groups[0][1]))) if waves.groups[0][1].size else 0.2
            part._wave_base = ('sea', waves, peak or 0.2)
        elif waves:
            peak = max(abs(amp) for amp, *_rest in waves) or 0.2
            part._wave_base = ('tuple', tuple(waves), peak)
        else:
            base_waves = config.WaterParams.WAVES_THREE
            peak = max(abs(amp) for amp, *_rest in base_waves)
            part._wave_base = ('tuple', base_waves, peak)
        base = part._wave_base
    kind, data, peak = base
    scale = 0.0 if peak <= 0 else meters / peak
    if scale <= 0:
        # 높이 0이면 파도 계산 자체를 뺀다. 진폭 0인 바다도 부력 복셀마다 반사파까지 계산해 하나개가 두 배 느렸다.
        # 해안 물보라(WaveImpact)는 바다 객체를 따로 들고 있으므로 진폭을 0으로 맞춰 둔다.
        if kind == 'sea':
            data.scaled(0.0)
        part.waves = ()
    elif kind == 'sea':
        part.waves = data.scaled(scale)
    else:
        part.waves = scale_wave_components(data, scale)


def scale_wave_components(base, scale):
    """사인파 성분 (진폭, 파장, 방향, 위상) 들을 scale 배 높이로. 기준보다 높이면 파장도 같은 배율로 늘린다.

    진폭만 키우면 가파름(파고/파장)이 같이 커져, 가장 큰 물결 1 m 부터 깨지는 한계(약 1/7)를 넘는
    실제로 없는 벽 같은 파도가 됐다 (2026-12-09 동경: 1·2·3 m 빈 바다 접근 실패의 주원인).
    실제 높은 파도는 파장(주기)도 길다 → 파장을 같은 배율로 늘려 기준 바다와 가파름을 같게 둔다.
    기준보다 낮게 줄일 때는 파장을 그대로 둔다 (더 완만해질 뿐).
    """
    stretch = max(1.0, float(scale))
    return tuple((amp * scale, length * stretch, direction, phase) for amp, length, direction, phase in base)


def _apply_boat_speed(session, speed):
    """슬라이더 배 속도 [m/s]. GPS 로 가는 동안(하나개, GUI 월미도)은 항해 속도, 사람을 끌고 오는 동안은 견인 속도다.

    실제 속도는 추진기 힘이 정한다. 하나개 잔잔한 물에서 약 4 m/s가 한계이고(config.Thruster),
    월미도 견인은 사람을 끄는 저항 때문에 그보다 훨씬 느리다.
    """
    speed = float(np.clip(speed, BOAT_SPEED_MIN, BOAT_SPEED_MAX))
    sortie = getattr(session, 'sortie', None)
    if sortie is not None and sortie.mission is not None:
        _apply_tow_speed(sortie.mission, speed)   # 하나개 구조 단계: 월미도와 같이 견인 속도
        return
    if sortie is not None:
        # 기본 제어 힘(60 N)으로는 슬라이더를 올려도 약 2.4 m/s에서 멈췄다 → 항해 중에는 추진기 두 대의 힘을 다 쓴다.
        # 목표 속도에 가까우면 힘이 작아지므로 느린 설정에서는 전과 같이 움직인다.
        approach = replace(sortie.settings.approach, max_speed=speed,
                           max_force=max(sortie.settings.approach.max_force, 2 * config.Thruster.MAX_FORWARD))
        sortie.settings = replace(sortie.settings, approach=approach)
        if sortie.controller is not None:
            sortie.controller.settings = replace(sortie.controller.settings, max_speed=speed,
                                                 max_force=approach.max_force)
        return
    mission = getattr(session, 'mission', None)
    if mission is not None:
        _apply_tow_speed(mission, speed)


def _apply_tow_speed(mission, speed):
    if mission.settings.tow_speed == speed:
        return
    mission.settings = replace(mission.settings, tow_speed=speed)
    # 견인 단계에서만 바꾼다. 접근·후진 정렬 같은 정밀 단계까지 덮어쓰면 슬라이더를 올렸을 때 배를 대는 동작이 흔들린다.
    from sim.world.hold_mission import HoldStage
    controller = getattr(mission, 'controller', None)
    if (getattr(mission, 'stage', None) == HoldStage.TOW and controller is not None
            and getattr(controller, 'settings', None) is not None):
        controller.settings = replace(controller.settings, max_speed=speed)


def _apply_wind(session, speed, direction_deg):
    """바람 세기 [m/s]·불어 가는 방향 [°, 월드 x 축에서 반시계]. 처음 부를 때 바람을 세계에 붙인다 (sim.water.wind)."""
    from sim.water.wind import SPEED_MAX, Wind
    wind = getattr(session, 'wind', None)
    if wind is None:
        wind = session.wind = Wind().attach(session.world)
    wind.speed = float(np.clip(speed, 0.0, SPEED_MAX))
    wind.direction = math.radians(float(direction_deg))
    return wind


def _draw_wake(session, viewer, water, robot):
    """배 항적 (화면 전용). 세션마다 하나를 만들어 두고 프레임마다 이어 그린다."""
    from sim.world.wake_fx import WakeFX
    wake = getattr(session, 'wake', None)
    if wake is None:
        wake = session.wake = WakeFX(water, robot)
    wake.update(session.world.data)
    wake.draw(viewer.user_scn, session.world.data)


def _draw_wind(session, viewer):
    if getattr(viewer, 'robot_camera', False):   # 바람 줄은 사람이 보라고 그린 표시라 배 카메라에는 안 보인다
        return
    wind = getattr(session, 'wind', None)
    if wind is not None:
        wind.draw(viewer.user_scn, session.world.model, session.world.data, viewer.cam.lookat,
                  float(viewer.cam.distance))


def _apply_weather(session, name):
    """날씨 표시를 바꾼다. 월미도는 하늘·조명까지, 하나개는 비·안개만 그린다."""
    sky = getattr(session, 'sky', None)
    if sky is not None and getattr(sky, '_base', None) is not None:
        if sky.name != name:
            return sky.apply(session.world.model, name)
        return None
    from sim.world.weather_wolmido import WolmidoWeather
    box = getattr(session, '_weather_box', None)
    if box is None or box.name != name:
        session._weather_box = WolmidoWeather(name)
    return None


def run_headless(session, timeout, recorder=None):
    world = session.world
    while world.data.time < timeout:
        done = session.step()
        if recorder is not None:
            recorder.update()
        if world.data.warning.number.any() or not all(
                np.isfinite(s).all() for s in (world.data.qpos, world.data.qvel, world.data.qacc)):
            raise RuntimeError(f'{session.title}: 비정상 물리 상태가 발생했습니다.')
        if done:
            print(f'{session.title}: {world.data.time:.1f}s\n{session.lines()}')
            return
    raise RuntimeError(f'{timeout:g}초 안에 {session.title}을 끝내지 못했습니다.')


def _arm_interrupt():
    """Ctrl+C는 프로세스를 바로 죽인다. 파이썬에서 받으면 화면 잠금 중에 처리가 밀려 창이 남는다.

    Ctrl+Z는 무시한다. 일시정지로 두면 창만 얼어 있다.
    """
    signal.signal(signal.SIGINT, signal.SIG_DFL)
    signal.signal(signal.SIGTERM, signal.SIG_DFL)
    if hasattr(signal, 'SIGTSTP'):
        signal.signal(signal.SIGTSTP, signal.SIG_IGN)


def _request_stop(state, signum, _frame):
    """창의 종료 버튼이 루프를 빠져나오게 표시한다. 터미널 Ctrl+C는 이 함수를 쓰지 않는다."""
    state['quit'] = True
    if signum == getattr(signal, 'SIGTSTP', None):
        return


def run_with_panel(setup, args):
    """설정 창은 유지하고, 고른 값이 바뀌면 시뮬레이션 창만 다시 연다."""
    state = {'setup': setup, 'quit': False, 'viewer': None}
    _ensure_korean_font()
    root = tk.Tk()
    state['root'] = root
    root.title('TetherRescue')
    _build_panel(root, state)

    def on_close():
        state['quit'] = True

    root.protocol('WM_DELETE_WINDOW', on_close)
    _arm_interrupt()
    current = setup
    try:
        while not state['quit']:
            _arm_interrupt()
            session = open_session(current, args)
            print(f'맵 {session.title}: 파도 {state.get("wave_height", 0.0):.2f} m')
            try:
                nxt = run_viewer(session, root, state)
            finally:
                close = getattr(getattr(session, 'sortie', None), 'close', None)
                if close is not None:
                    close()   # 다음 창을 열기 전에 카메라 렌더러를 닫는다
            if nxt is None:
                break
            current = nxt
    finally:
        state['viewer'] = None
        try:
            root.destroy()
        except tk.TclError:
            pass


_HOVER_DELAY_MS = 1000
_HOVER = {'win': None, 'owner': None, 'job': None, 'job_owner': None}
_HANGUL = None


def _hangul_draw():
    """맑은 고딕으로 글자 그림을 만든다. Tk 기본 글꼴은 한글이 빈칸으로 나온다."""
    global _HANGUL
    if _HANGUL is not None:
        return _HANGUL
    import ctypes
    ft = ctypes.CDLL('libfreetype.so.6')
    cairo = ctypes.CDLL('libcairo.so.2')
    ft.FT_Init_FreeType.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
    ft.FT_Init_FreeType.restype = ctypes.c_int
    ft.FT_New_Face.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_long, ctypes.POINTER(ctypes.c_void_p)]
    ft.FT_New_Face.restype = ctypes.c_int
    library, face = ctypes.c_void_p(), ctypes.c_void_p()
    if ft.FT_Init_FreeType(ctypes.byref(library)) != 0:
        return None
    path = '/mnt/c/Windows/Fonts/malgun.ttf'
    if not os.path.isfile(path):
        path = os.path.join(os.path.expanduser('~'), '.local', 'share', 'fonts', 'malgun.ttf')
    if ft.FT_New_Face(library, path.encode(), 0, ctypes.byref(face)) != 0:
        return None
    cairo.cairo_ft_font_face_create_for_ft_face.argtypes = [ctypes.c_void_p, ctypes.c_int]
    cairo.cairo_ft_font_face_create_for_ft_face.restype = ctypes.c_void_p
    font = cairo.cairo_ft_font_face_create_for_ft_face(face, 0)
    if not font:
        return None
    cairo.cairo_image_surface_create.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int]
    cairo.cairo_image_surface_create.restype = ctypes.c_void_p
    cairo.cairo_create.argtypes = [ctypes.c_void_p]
    cairo.cairo_create.restype = ctypes.c_void_p
    cairo.cairo_destroy.argtypes = [ctypes.c_void_p]
    cairo.cairo_surface_destroy.argtypes = [ctypes.c_void_p]
    cairo.cairo_set_font_face.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    cairo.cairo_set_font_size.argtypes = [ctypes.c_void_p, ctypes.c_double]
    cairo.cairo_set_source_rgb.argtypes = [ctypes.c_void_p, ctypes.c_double, ctypes.c_double, ctypes.c_double]
    cairo.cairo_rectangle.argtypes = [ctypes.c_void_p, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double]
    cairo.cairo_fill.argtypes = [ctypes.c_void_p]
    cairo.cairo_move_to.argtypes = [ctypes.c_void_p, ctypes.c_double, ctypes.c_double]
    cairo.cairo_show_text.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    cairo.cairo_surface_write_to_png_stream.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
    cairo.cairo_surface_write_to_png_stream.restype = ctypes.c_int

    class Ext(ctypes.Structure):
        _fields_ = [('xb', ctypes.c_double), ('yb', ctypes.c_double), ('w', ctypes.c_double),
                    ('h', ctypes.c_double), ('xa', ctypes.c_double), ('ya', ctypes.c_double)]

    cairo.cairo_text_extents.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.POINTER(Ext)]
    measure_surface = cairo.cairo_image_surface_create(0, 8, 8)
    measure = cairo.cairo_create(measure_surface)
    cairo.cairo_set_font_face(measure, font)
    cairo.cairo_set_font_size(measure, 15)
    _HANGUL = {'cairo': cairo, 'font': font, 'measure': measure, 'Ext': Ext, 'ctypes': ctypes}
    return _HANGUL


def _hangul_photo(widget, text, *, bg='#d9d9d9', fg='#1c1c1c', max_width=280, pad_width=None, size=15):
    """한글이 포함된 문자열을 그림으로 만든다. 없으면 None."""
    import ctypes
    draw = _hangul_draw()
    if draw is None or text.isascii():
        return None
    cairo, measure, Ext = draw['cairo'], draw['measure'], draw['Ext']
    cairo.cairo_set_font_size(measure, size)

    def width(line):
        ext = Ext()
        cairo.cairo_text_extents(measure, line.encode(), ctypes.byref(ext))
        return ext.w, ext

    lines, current = [], ''
    for word in text.split(' '):
        trial = word if not current else f'{current} {word}'
        if width(trial)[0] <= max_width or not current:
            current = trial
        else:
            lines.append(current)
            current = word
    if current:
        lines.append(current)
    extents = [width(line)[1] for line in lines]
    line_h = max(int(item.h) + 6 for item in extents)
    width_px = pad_width or min(max_width, max(int(item.w) for item in extents) + 16)
    height = line_h * len(lines) + 10
    surface = cairo.cairo_image_surface_create(0, max(width_px, 1), max(height, 1))
    context = cairo.cairo_create(surface)
    red, green, blue = _rgb(bg)
    cairo.cairo_set_source_rgb(context, red, green, blue)
    cairo.cairo_rectangle(context, 0, 0, width_px, height)
    cairo.cairo_fill(context)
    cairo.cairo_set_font_face(context, draw['font'])
    cairo.cairo_set_font_size(context, size)
    fred, fgreen, fblue = _rgb(fg)
    cairo.cairo_set_source_rgb(context, fred, fgreen, fblue)
    for index, (line, ext) in enumerate(zip(lines, extents)):
        cairo.cairo_move_to(context, 2 - ext.xb, 2 + index * line_h - ext.yb)
        cairo.cairo_show_text(context, line.encode())
    buf = bytearray()
    writer = draw['ctypes'].CFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.POINTER(ctypes.c_ubyte), ctypes.c_uint)

    def write(_closure, data, length):
        buf.extend(ctypes.string_at(data, length))
        return 0

    callback = writer(write)
    cairo.cairo_surface_write_to_png_stream(surface, callback, None)
    cairo.cairo_destroy(context)
    cairo.cairo_surface_destroy(surface)
    photo = tk.PhotoImage(data=bytes(buf), master=widget.winfo_toplevel())
    images = getattr(widget.winfo_toplevel(), '_hangul_images', None)
    if images is None:
        widget.winfo_toplevel()._hangul_images = images = []
    images.append(photo)
    return photo


def _rgb(color):
    color = str(color).strip()
    if color.startswith('#') and len(color) == 7:
        return tuple(int(color[i:i + 2], 16) / 255 for i in (1, 3, 5))
    return (0.85, 0.85, 0.85)


def _paint(widget, shown, bg=None, fg='#1c1c1c', pad_width=None):
    """한글 문자열이면 그림으로 바꿔 붙인다. 위젯 text 값은 그대로 둔다."""
    if shown.isascii():
        return
    if bg is None:
        try:
            bg = widget.cget('background')
        except tk.TclError:
            bg = '#f6f3ee'
    photo = _hangul_photo(widget, shown, bg=bg, fg=fg, pad_width=pad_width)
    if photo is not None:
        widget.configure(image=photo, bg=bg, activebackground=bg)


def _ensure_korean_font():
    """창을 만들기 전에 맑은 고딕을 쓸 수 있게 해 둔다. 없으면 그냥 넘어간다."""
    src = os.path.join('/mnt/c/Windows/Fonts', 'malgun.ttf')
    dest_dir = os.path.join(os.path.expanduser('~'), '.local', 'share', 'fonts')
    dest = os.path.join(dest_dir, 'malgun.ttf')
    if os.path.exists(dest) or not os.path.isfile(src):
        return
    os.makedirs(dest_dir, exist_ok=True)
    os.symlink(src, dest)
    import subprocess
    subprocess.run(['fc-cache', '-f', dest_dir], check=False)


def _apply_korean_font(root):
    import tkinter.font as tkfont
    families = set(tkfont.families(root))
    family = next((name for name in ('Malgun Gothic', '맑은 고딕', 'Noto Sans CJK KR', 'NanumGothic')
                   if name in families), None)
    if family is None:
        return None
    root.option_add('*Font', f'{{{family}}} 10')
    font = tkfont.Font(root=root, family=family, size=10)
    root._korean_font = font
    return font


def _hover(widget, text):
    """마우스를 약 1초 올려 두면 설명 하나를 보여 준다. 지나가면 만들지 않는다."""

    def cancel():
        if _HOVER['job_owner'] is not widget:
            return
        job = _HOVER['job']
        _HOVER['job'] = None
        _HOVER['job_owner'] = None
        if job is not None:
            try:
                widget.after_cancel(job)
            except tk.TclError:
                pass

    def close_tip():
        if _HOVER['owner'] is not widget:
            return
        win = _HOVER['win']
        _HOVER['win'] = None
        _HOVER['owner'] = None
        if win is not None:
            try:
                win.destroy()
            except tk.TclError:
                pass

    def show():
        _HOVER['job'] = None
        _HOVER['job_owner'] = None
        if _HOVER['win'] is not None and _HOVER['owner'] is not widget:
            old = _HOVER['win']
            _HOVER['win'] = None
            _HOVER['owner'] = None
            try:
                old.destroy()
            except tk.TclError:
                pass
        if _HOVER['win'] is not None:
            return
        win = tk.Toplevel(widget)
        win.overrideredirect(True)
        win.geometry(f'+{widget.winfo_rootx() + 16}+{widget.winfo_rooty() + widget.winfo_height() + 2}')
        font = getattr(widget.winfo_toplevel(), '_korean_font', None)
        label = tk.Label(win, text=text, justify='left', background='#fffde7', relief='solid',
                         borderwidth=1, padx=4, pady=4)
        if font is not None:
            label.configure(font=font)
        _paint(label, text, bg='#fffde7')
        label.pack()
        _HOVER['win'] = win
        _HOVER['owner'] = widget

    def enter(_event):
        cancel_other()
        _HOVER['job_owner'] = widget
        _HOVER['job'] = widget.after(_HOVER_DELAY_MS, show)

    def cancel_other():
        job = _HOVER['job']
        owner = _HOVER['job_owner']
        _HOVER['job'] = None
        _HOVER['job_owner'] = None
        if job is not None and owner is not None:
            try:
                owner.after_cancel(job)
            except tk.TclError:
                pass

    def leave(_event):
        cancel()
        close_tip()

    widget.bind('<Enter>', enter)
    widget.bind('<Leave>', leave)


def _build_panel(root, state, gps_choice=False):
    """설정 창을 만든다. gps_choice: 익수자 위치 받는 방법(신고·직접 찍기)도 고르게 한다 (클릭할 수 있는 GUI 만)."""
    _apply_korean_font(root)
    root.configure(bg='#efeae2')
    root.geometry('320x780')
    setup = state['setup']
    picks = {
        'map': tk.StringVar(value=setup.map),
        'waves': tk.StringVar(value='on' if setup.waves else 'off'),
        'tide': tk.StringVar(value=setup.tide),
        'weather': tk.StringVar(value=setup.weather),
        'skip_launch': tk.StringVar(value='skip' if setup.skip_launch else 'play'),
        'gps': tk.StringVar(value=setup.gps),
    }
    choices = []

    def chosen():
        return SceneSetup(picks['map'].get(), picks['waves'].get() == 'on',
                          picks['tide'].get(), picks['weather'].get(),
                          picks['skip_launch'].get() == 'skip', picks['gps'].get())

    def group(title, key, options, on_pick=None):
        frame = tk.Frame(root, bg='#efeae2')
        caption = tk.Label(frame, text=title, anchor='w', bg='#efeae2')
        caption.pack(fill='x', padx=12, pady=(8, 2))
        _paint(caption, title, bg='#efeae2')
        for value, label, help_text in options:
            def command(k=key, v=value):
                picks[k].set(v)
                if on_pick is not None:
                    on_pick(v)
                refresh()
            button = tk.Button(frame, text=label, anchor='w', relief='flat', bd=0, command=command)
            button.pack(fill='x', padx=12, pady=2)
            _hover(button, help_text)
            choices.append((key, value, button, label))
        return frame

    def refresh(*_):
        if picks['map'].get() == 'wolmido':
            for frame in extra:
                frame.pack(fill='x')
        else:
            for frame in extra:
                frame.pack_forget()
        for key, value, button, label in choices:
            selected = picks[key].get() == value
            bg = '#245c94' if selected else '#f7f4ef'
            fg = '#ffffff' if selected else '#1c1c1c'
            mark = '●  ' if selected else '○  '
            _paint(button, mark + label, bg=bg, fg=fg, pad_width=280)
        names = {'hanagae': '하나개', 'wolmido': '월미도', 'off': '잔잔', 'on': '출렁임',
                 'high': '만조', 'low': '간조', 'clear': '맑음', 'rain': '비', 'fog': '안개',
                 'play': '연출', 'skip': '생략'}
        now = f"지금  {names[picks['map'].get()]}  ·  {names[picks['waves'].get()]}  ·  {names[picks['skip_launch'].get()]}"
        if picks['map'].get() == 'wolmido':
            now += f"  ·  {names[picks['tide'].get()]}  ·  {names[picks['weather'].get()]}"
        _paint(status, now, bg='#efeae2', pad_width=280)
        state['setup'] = chosen()
        # 창 높이를 내용에 맞춘다 (고정 780 px 이면 슬라이더가 늘었을 때 아래 맵·파도 버튼이 잘려 안 보였다, 2026-12-07)
        root.update_idletasks()
        height = min(max(780, root.winfo_reqheight()), root.winfo_screenheight() - 80)
        root.geometry(f'320x{height}')

    state.setdefault('paused', False)
    state.setdefault('reset', False)
    state.setdefault('wave_height', wave_height_on(setup.map) if setup.waves else 0.0)
    state.setdefault('boat_speed', BOAT_SPEED_DEFAULT)
    state.setdefault('wind_speed', 0.0)
    state.setdefault('wind_dir', 0.0)
    state.setdefault('play_speed', 1)
    state.setdefault('camera_view', CAMERA_VIEWS[0][0])
    state.setdefault('weather', setup.weather)
    status = tk.Label(root, text='지금', anchor='w', bg='#efeae2')
    status.pack(fill='x', padx=12, pady=(10, 0))
    run = tk.Frame(root, bg='#efeae2')
    run.pack(fill='x', padx=10, pady=(8, 0))
    controls = (
        ('Pause', '일시정지', lambda: state.update(paused=True)),
        ('Run', '계속', lambda: state.update(paused=False)),
        ('Reset', '처음부터', lambda: state.update(paused=False, reset=True)),
        ('Quit', '종료', lambda: state.update(quit=True)),
    )
    for key, shown, command in controls:
        button = tk.Button(run, text=key, command=command, relief='flat')
        button.pack(side='left', padx=2)
        _paint(button, shown, bg='#d9d3c7')
    def slider(caption, key, low, high, step, help_text):
        label = tk.Label(root, text=caption, anchor='w', bg='#efeae2')
        label.pack(fill='x', padx=12, pady=(10, 0))
        _paint(label, caption, bg='#efeae2', pad_width=280)
        variable = tk.DoubleVar(value=state[key])
        variable.trace_add('write', lambda *_args, name=key, var=variable: state.__setitem__(name, float(var.get())))
        scale = tk.Scale(root, from_=low, to=high, resolution=step, orient='horizontal',
                         variable=variable, bg='#efeae2', highlightthickness=0, length=280)
        scale.pack(padx=12)
        _hover(scale, help_text)
        return variable

    wave_height = slider(f'파도 높이  0–{WAVE_HEIGHT_MAX:g} m', 'wave_height', 0.0, WAVE_HEIGHT_MAX, 0.05,
                         '유의파고(큰 물결 1/3 의 마루~골 높이)입니다. '
                         '0이면 잔잔하고, 올릴수록 물결이 커집니다. 바람이 불면 바람 파도(풍랑)가 그 위에 더해집니다. '
                         '모든 맵에 바로 반영되고, 창을 다시 열지 않습니다.')
    slider(f'배 속도  {BOAT_SPEED_MIN:g}–{BOAT_SPEED_MAX:g} m/s (최고 {BOAT_SPEED_MAX * 3.6:.0f} km/h)', 'boat_speed',
           BOAT_SPEED_MIN, BOAT_SPEED_MAX, 0.01,
           '배가 사람 쪽으로 가는 최고 속도입니다(월미도는 견인 속도). 바로 반영되고, 창을 다시 열지 않습니다. '
           '기본값이 U-Safe 최고 속도 15 km/h이고, 암초를 돌아갈 때도 이 속도를 유지합니다. '
           '지금 추진기로는 약 4.2 m/s 위로 더 빨라지지 않습니다.')
    # 바람: 세기·방향을 한 줄에 (조종창이 화면 높이를 넘지 않게)
    from sim.water.wind import SPEED_MAX as WIND_MAX
    wind_caption = f'바람  세기 0–{WIND_MAX:g} m/s  ·  방향 0–355°'
    wind_label = tk.Label(root, text=wind_caption, anchor='w', bg='#efeae2')
    wind_label.pack(fill='x', padx=12, pady=(10, 0))
    _paint(wind_label, wind_caption, bg='#efeae2', pad_width=280)
    wind_row = tk.Frame(root, bg='#efeae2')
    wind_row.pack(fill='x', padx=12)
    for key, low, high, step, help_text in (
            ('wind_speed', 0.0, WIND_MAX, 0.5,
             '바람 세기 [m/s]. 물 위로 나온 배·사람·구명환을 바람이 밉니다 (공기 저항, 돌풍으로 ±15% 흔들림). '
             '바로 반영됩니다. 배 위 깃발과 파란 화살표, 공중을 흘러가는 흰 줄로 세기와 방향이 보입니다. '
             '바다에서 육지로 부는 바람은 20초쯤에 걸쳐 파도를 키웁니다 (20 m/s 면 약 1.4 m, 육지에서 바다로 불면 안 큼). '
             '아직 바람으로 물이 흘러가지는 않습니다.'),
            ('wind_dir', 0.0, 355.0, 5.0,
             '바람이 불어 가는 쪽 [°]. 0° = 월드 x 축(하나개는 바다 → 육지 쪽), 반시계로 돕니다. '
             '배 위 파란 화살표가 가리키는 쪽입니다.')):
        variable = tk.DoubleVar(value=state[key])
        variable.trace_add('write', lambda *_args, name=key, var=variable: state.__setitem__(name, float(var.get())))
        scale = tk.Scale(wind_row, from_=low, to=high, resolution=step, orient='horizontal',
                         variable=variable, bg='#efeae2', highlightthickness=0, length=136)
        scale.pack(side='left', padx=(0, 8))
        _hover(scale, help_text)
    play_row = tk.Frame(root, bg='#efeae2')
    play_caption = tk.Label(play_row, text='재생 배속', anchor='w', bg='#efeae2')
    play_caption.pack(fill='x', padx=12, pady=(8, 2))
    _paint(play_caption, '재생 배속', bg='#efeae2')
    play_buttons = []

    def paint_play():
        for value, button in play_buttons:
            selected = state.get('play_speed') == value
            _paint(button, f'x{value}', bg='#245c94' if selected else '#f7f4ef',
                   fg='#ffffff' if selected else '#1c1c1c', pad_width=56)

    def pick_play(value):
        state['play_speed'] = value
        paint_play()

    for value in PLAY_SPEEDS:
        button = tk.Button(play_row, text=f'x{value}', relief='flat', bd=0, command=lambda v=value: pick_play(v))
        button.pack(side='left', padx=4)
        _hover(button, f'시뮬레이션을 실제 시간의 {value}배로 돌립니다. 컴퓨터가 못 따라가면 화면 왼쪽 위 실제 배속이 더 낮게 나옵니다.')
        play_buttons.append((value, button))
    play_row.pack(fill='x')
    paint_play()
    camera_row = tk.Frame(root, bg='#efeae2')
    camera_caption = tk.Label(camera_row, text='카메라 화면', anchor='w', bg='#efeae2')
    camera_caption.pack(fill='x', padx=12, pady=(8, 2))
    _paint(camera_caption, '카메라 화면', bg='#efeae2')
    camera_buttons = []

    def paint_camera():
        for value, button, label in camera_buttons:
            selected = state.get('camera_view') == value
            _paint(button, label, bg='#245c94' if selected else '#f7f4ef',
                   fg='#ffffff' if selected else '#1c1c1c', pad_width=120)

    def pick_camera(value):
        state['camera_view'] = value
        paint_camera()

    for value, label, help_text in CAMERA_VIEWS:
        button = tk.Button(camera_row, text=label, relief='flat', bd=0, command=lambda v=value: pick_camera(v))
        button.pack(side='left', padx=4)
        _hover(button, help_text)
        camera_buttons.append((value, button, label))
    camera_row.pack(fill='x')
    paint_camera()

    def sync_wave_choice(*_args):
        """슬라이더를 움직이면 잔잔·출렁임 표시도 따라간다."""
        # trace는 나중에 단 것부터 불리므로 state가 아니라 슬라이더 변수에서 읽는다
        shown = 'on' if wave_height.get() > 0 else 'off'
        if picks['waves'].get() != shown:
            picks['waves'].set(shown)
            refresh()

    def pick_waves(value):
        """잔잔이면 파도 높이 0, 출렁임이면 0일 때만 기본 높이로 올린다. 창은 다시 열지 않는다."""
        if value == 'off':
            wave_height.set(0.0)
        elif wave_height.get() <= 0:
            wave_height.set(wave_height_on(picks['map'].get()))

    wave_height.trace_add('write', sync_wave_choice)
    weather_row = tk.Frame(root, bg='#efeae2')
    weather_caption = tk.Label(weather_row, text='날씨', anchor='w', bg='#efeae2')
    weather_caption.pack(fill='x', padx=12, pady=(8, 2))
    _paint(weather_caption, '날씨', bg='#efeae2')
    weather_buttons = []

    def paint_weather():
        for value, button, label in weather_buttons:
            selected = state.get('weather') == value
            bg = '#245c94' if selected else '#f7f4ef'
            fg = '#ffffff' if selected else '#1c1c1c'
            mark = '●  ' if selected else '○  '
            _paint(button, mark + label, bg=bg, fg=fg, pad_width=84)

    def pick_weather(name):
        state['weather'] = name
        paint_weather()

    for value, label, help_text in (
        ('clear', '맑음', '비와 안개가 없습니다.'),
        ('rain', '비', '비가 내립니다. 화면만 바뀌고 배의 움직임은 같습니다.'),
        ('fog', '안개', '먼 곳이 흐려집니다. 화면만 바뀝니다.'),
    ):
        button = tk.Button(weather_row, text=label, relief='flat', bd=0,
                           command=lambda name=value: pick_weather(name))
        button.pack(side='left', padx=4)
        _hover(button, help_text)
        weather_buttons.append((value, button, label))
    weather_row.pack(fill='x')
    paint_weather()
    group('출항', 'skip_launch', (
        ('play', '연출', '지나가던 사람이 익수자를 보고 배를 찾아 물가에 밀어 띄웁니다.'),
        ('skip', '생략', '그 동작을 건너뛰고, 배가 이미 바다에 떠 있는 상태에서 시작합니다.'),
    )).pack(fill='x')
    group('맵', 'map', (
        ('hanagae', '하나개', '동쪽 모래사장입니다. 지나가던 사람이 익수자를 보고 배를 물에 띄운 뒤, 배가 약 200 m 밖 사람에게 갑니다.'),
        ('wolmido', '월미도', '산책로의 사람이 익수자를 보고 모래 위 배를 물에 띄운 뒤 구조를 시작합니다. 물때는 이 맵을 고른 뒤에 아래에 나옵니다.'),
    )).pack(fill='x')
    group('파도', 'waves', (
        ('off', '잔잔', '파도 높이를 0으로 둡니다. 수면이 평평하고 해안이나 바위에 철썩이지 않습니다.'),
        ('on', '출렁임', f'파도 높이를 올립니다 (하나개 유의파고 {WAVE_HEIGHT_ON_HANAGAE:g} m, 월미도 {WAVE_HEIGHT_ON:g} m). '
                       '하나개에서는 모래와 돌섬에 닿으면 물보라가 납니다.'),
    ), on_pick=pick_waves).pack(fill='x')
    if gps_choice:
        group('익수자 위치', 'gps', (
            ('report', '신고', '익수자를 본 사람이 방향과 눈대중 거리를 알려 줍니다. 조금씩 틀려서 배가 가며 카메라로 찾습니다.'),
            ('manual', '직접 찍기 (시험용)', '3D 화면 아래 [GPS 찍기]로 익수자 위치를 직접 찍습니다. 찍을 때까지 배가 기다립니다.'),
        )).pack(fill='x')
    extra = [
        group('물때', 'tide', (
            ('high', '만조', '월미도만. 물이 방파제 높이까지 차 있습니다.'),
            ('low', '간조', '월미도만. 물이 빠져 해안이 더 드러납니다.'),
        )),
    ]
    state['extra'] = extra
    refresh()


def _scene(setup):
    """창을 다시 열어야 하는 설정만. 파도(잔잔·출렁임)는 슬라이더로 바로 바뀌므로 뺀다."""
    return replace(setup, waves=False)


# 마우스 줌 범위. MuJoCo 휠 줌은 거리를 맵 크기(stat.extent)의 0.01~100배로 자른다.
#   하나개 맵은 약 400 m라 그대로면 4 m보다 가까이 못 가고, 너무 줄이면 드래그가 거의 안 움직인다.
#   40 m면 가장 가까이 0.4 m, 가장 멀리 4 km.
VIEW_EXTENT = 40.0
# 자르기 거리 (stat.extent 배수): 0.04 m ~ 4.8 km. 가장 멀리 물러나도(4 km) 맵 반대편까지 그린다.
#   MuJoCo 3.17 깊이 버퍼는 4 km 에서도 오차가 없어서(2026-12-07 측정) 가까운 쪽을 이만큼 줄여도 먼 곳이 깜빡이지 않는다.
VIEW_ZNEAR = 0.001
VIEW_ZFAR = 120.0
# 휠 한 칸에 바뀌는 거리 비율. MuJoCo 기본은 한 칸에 거리의 약 6%(1 km 넘으면 1%도 안 됨)라
#   150 m 에서 0.4 m 까지 휠을 약 100칸 굴려야 했다 (2026-12-07 "줌인이 잘 안 된다"). 20%면 약 33칸.
ZOOM_STEP = 1.2


def _set_view_range(model):
    """줌·자르기 범위. 반드시 launch_passive 전에 부른다.

    2026-12-07: 창을 연 뒤에 바꾸면 viewer.sync() 가 창이 열릴 때의 값(extent 약 400 m)으로 되돌려서
    줌인이 4 m 에서 멈췄다 (MuJoCo 3.17 에서 확인).
    그림자 범위·안개 거리도 extent 배수라, 실제 거리(m)는 그대로 두도록 같이 바꾼다 (월미도 그림자가 40 m 밖에서 사라지지 않게).
    """
    scale = float(model.stat.extent) / VIEW_EXTENT
    model.stat.extent = VIEW_EXTENT
    model.vis.map.znear = VIEW_ZNEAR
    model.vis.map.zfar = VIEW_ZFAR
    model.vis.map.shadowclip *= scale
    model.vis.map.fogstart *= scale
    model.vis.map.fogend *= scale


class _WheelZoom:
    """휠·가운데 드래그 줌을 한 칸에 ZOOM_STEP 배로 바꾼다.

    MuJoCo 뷰어는 휠 한 칸에 거리를 0.18 × extent × ln(1 + 거리 / (3 × extent)) 만큼 바꾼다 (mjv_moveCamera).
    프레임마다 뷰어가 바꾼 거리를 칸 수로 되돌려, 그 칸 수만큼 ZOOM_STEP 배씩 다시 정한다. 줌 중심은 그대로 화면 가운데(lookat)
    — 다른 곳으로 다가가려면 그 물체를 두 번 누르면(더블클릭) 중심이 옮겨진다.
    """

    def __init__(self, cam, extent):
        self.cam = cam
        self.extent = float(extent)
        self.last = float(cam.distance)

    def notch(self, distance):
        """그 거리에서 MuJoCo 휠 한 칸이 바꾸는 거리 [m]."""
        return .18 * self.extent * math.log1p(distance / (3 * self.extent))

    def apply(self):
        distance = float(self.cam.distance)
        if distance != self.last and self.last > 0:
            notches = (distance - self.last) / self.notch(self.last)
            distance = min(max(self.last * ZOOM_STEP ** notches, .01 * self.extent), 100 * self.extent)
            self.cam.distance = distance
        self.last = distance


def run_viewer(session, root, state):
    """시뮬레이션 창. 설정이 바뀌면 그 설정을, 창을 닫으면 None을 돌려준다."""
    import mujoco
    import mujoco.viewer

    world = session.world
    _set_view_range(world.model)
    try:
        with mujoco.viewer.launch_passive(world.model, world.data) as viewer:
            state['viewer'] = viewer
            inset = BowCameraInset(world.model)
            try:
                return _drive_viewer(viewer, session, root, state, world, inset)
            finally:
                # 다음 창의 렌더러가 쓰이기 전에 닫는다 (늦게 지워지면 그때 쓰이던 다른 렌더러의 GL 자원을 지운다)
                inset.close()
                state['viewer'] = None
                _watchdog(CLOSE_TIMEOUT)   # 창 정리(close)가 멈춰도 CLOSE_TIMEOUT 뒤에는 끝나게
    finally:
        faulthandler.cancel_dump_traceback_later()   # 정리가 끝났다 (설정 변경이면 새 창을 연다)


_DEVNULL = None


def _watchdog(seconds):
    """seconds 안에 취소하지 않으면 프로세스를 끝내는 감시 타이머.

    faulthandler 타이머는 파이썬 밖 C 스레드라, 메인 스레드가 GIL 을 쥔 채 멈춰도 동작한다.
    (sim/robot/view_person_camera.py 와 같은 방식, e2c68d2)
    """
    global _DEVNULL
    if _DEVNULL is None:
        _DEVNULL = open(os.devnull, 'w')
    faulthandler.dump_traceback_later(seconds, exit=True, file=_DEVNULL)


def _guarded(viewer, upload, *args):
    """화면 스레드를 기다리는 호출(update_mesh·update_hfield·update_texture·set_texts)을 안전하게 부른다.

    이 호출들은 화면 스레드가 처리할 때까지 GIL 을 쥔 채 기다린다. WSL 은 화면을 CPU(llvmpipe)로 그려
    한 번에 0.1초쯤 걸리는데, 그 사이 X 버튼으로 창이 닫히면 영영 안 끝나 설정 창까지 프로그램 전체가 멈췄다
    (2026-12-01 재현: _drive_viewer 의 update_mesh 에서 멈춤). 창이 이미 닫혔으면 부르지 않고 False.
    UPLOAD_TIMEOUT 안에 안 끝나면 감시 타이머가 프로세스를 끝낸다.
    """
    if not viewer.is_running():
        return False
    _watchdog(UPLOAD_TIMEOUT)
    try:
        upload(*args)
    finally:
        faulthandler.cancel_dump_traceback_later()
    return True


class _ViewerCalls:
    """화면 스레드를 기다리는 호출 (update_mesh·update_hfield·update_texture·set_images·set_texts) 을 뒤 스레드에서
    차례로 부른다. 메인 루프 (물리) 는 기다리지 않는다.

    이 호출들은 화면 스레드가 한 장을 그리고 처리할 때까지 기다린다. CPU 렌더링 (llvmpipe) 에서 하나개 한 장은
    약 60 ms 라, 메인 루프에서 하나개 메시 3개 + 이미지 + 글자를 차례로 부르면 프레임마다 수백 ms 를 멈출 수 있었다.
    기다리는 동안 GIL 은 놓인다 (2026-12-03 확인: 뒤 스레드에서 올리는 동안 메인 스레드가 그대로 돌았다).
    한 묶음을 다 처리하기 전에는 다음 묶음을 받지 않는다 (idle). 그동안 메인 루프는 수면 메시를 새로 계산하지 않아,
    올리는 중인 꼭짓점을 고쳐 쓰지 않는다 (my_lab irregular_lab._MeshUploader 와 같은 방식).
    """

    def __init__(self, viewer):
        self.viewer = viewer
        self.thread = None
        self.closed = False          # 창이 닫혀 호출을 못 했다 → 메인 루프도 끝낸다

    def idle(self):
        return self.thread is None or not self.thread.is_alive()

    def submit(self, calls):
        import threading
        if not calls or not self.idle():
            return
        self.thread = threading.Thread(target=self._run, args=(list(calls),), daemon=True)
        self.thread.start()

    def _run(self, calls):
        try:
            for call, args in calls:
                if not _guarded(self.viewer, call, *args):
                    self.closed = True
                    return
        except Exception:            # 창이 닫히는 중이면 호출이 실패할 수 있다 → 창 닫힘과 같게
            self.closed = True

    def finish(self):
        """창을 닫기 전에 남은 호출이 끝나길 기다린다. UPLOAD_TIMEOUT 안에 안 끝나면 감시 타이머처럼 끝낸다."""
        if self.thread is not None:
            self.thread.join(UPLOAD_TIMEOUT)
            if self.thread.is_alive():
                _flush_and_exit(0)


def _flush_and_exit(code):
    import sys
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code)


def _mesh_ids(mesh_id):
    """sync_visuals 가 돌려준 메시 번호 (없음, 하나, 여러 개) → 튜플."""
    if mesh_id is None:
        return ()
    if isinstance(mesh_id, (tuple, list)):
        return tuple(int(mesh) for mesh in mesh_id)
    return (int(mesh_id),)


class BowCameraInset:
    """배 앞 카메라(cam_bow)가 보는 장면을 시뮬 창 오른쪽 아래 작은 화면으로 띄운다. 표시만 한다.

    검출 박스: 시뮬레이터 구분 영상(정답)으로 찾은 바위(주황)·익수자(빨강)를 박스로 그린다.
      장애물 카메라(obstacle.py)·사람 검출기(person_camera.TruthPersonDetector)와 같은 "완벽한 검출기" 기준이다.
      학습한 검출기(YOLO 등)가 아니다. 이름표·거리는 화면 왼쪽 위 글자에 나온다 (labels).
    바위 = 움직이지 않는 충돌 geom 중 작은 것 (경계 반지름 ROCK_MAX_RADIUS 미만). 모래·땅 같은 큰 지형은 뺀다.
    """

    WIDTH, HEIGHT = 320, 180   # 모델 offscreen 버퍼(640×480) 안
    # 다시 그리는 빈도 [Hz]. 한 번에 영상 두 장(색·구분)을 그린다. WSL 은 CPU 로 그려(llvmpipe) 한 장 약 19 ms
    HZ = 5.0
    MARGIN = 12
    SKY = (150, 190, 225)
    ROCK_MAX_RADIUS = 10.0     # [m]
    MIN_PIXELS = 4             # 이보다 작게 보이면 박스를 안 그린다
    COLORS = {'PERSON': (230, 30, 30), 'ROCK': (255, 150, 0)}

    def __init__(self, model):
        import mujoco
        self.model = model
        self.camera_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, config.Names.CAMERA_BOW)
        self.renderer = None
        self.image = None
        self.labels = []
        self._last_time = 0.0
        self._pending_meshes, self._pending_hfields = set(), set()   # 아직 이 렌더러에 안 올린 형상
        if self.camera_id < 0:
            return
        from sim.robot.camera_render import Renderer
        self.renderer = Renderer(model, self.HEIGHT, self.WIDTH)
        self.option = mujoco.MjvOption()
        self.option.geomgroup[:] = 0
        self.option.geomgroup[config.Groups.PHYSICS] = 1
        self.option.geomgroup[config.Groups.VISUAL] = 1
        root = model.body_rootid[model.geom_bodyid]
        static = root == 0
        self._rock = static & (model.geom_contype != 0) & (model.geom_rbound < self.ROCK_MAX_RADIUS)
        human = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, config.Names.HUMAN_BODY)
        self.human_body = human
        self._person = (root == model.body_rootid[human]) if human >= 0 else np.zeros(model.ngeom, bool)
        # 익수자 MakeHuman 몸 skin (2026-12-07: 물리 형상은 숨기고 skin 으로 그린다)
        from sim.robot.person_camera import _person_skins
        self._person_skin = np.zeros(model.nskin, bool)
        for ids in _person_skins(model).values():
            self._person_skin[ids] = True

    def update(self, data, mesh_id=None, hfield_id=None, render=True):
        """수면 형상이 바뀌었으면 이 렌더러에도 올리고, HZ 마다 다시 그린다 (render=False 면 올리기만).

        mesh_id: 메시 번호 하나 또는 여러 개 (하나개: 바다 + 해변 물결).
        """
        import mujoco
        if self.renderer is None:
            return
        renderer = self.renderer
        # 바뀐 수면은 모아 두었다가 그릴 때만 올린다 (초당 HZ 번). 매 프레임 올리면 하나개 메시 3개에
        # 렌더러 하나당 약 16 ms 씩 들었다 (CPU 렌더링 llvmpipe, 2026-12-03 측정)
        self._pending_meshes.update(_mesh_ids(mesh_id))
        if hfield_id is not None:
            self._pending_hfields.add(int(hfield_id))
        if not render:   # 화면에 안 보이는 동안은 그리지 않는다 (다시 고르면 바로 그린다)
            self.image = None
            return
        now = float(data.time)
        # 마지막으로 그린 뒤 1/HZ 가 안 지났으면 건너뛴다 (시간이 되돌아가면 = 처음부터, 바로 그린다)
        if self.image is not None and 0.0 <= now - self._last_time < 1.0 / self.HZ:
            return
        if self._pending_meshes or self._pending_hfields:
            renderer._gl_context.make_current()
            for mesh in sorted(self._pending_meshes):
                mujoco.mjr_uploadMesh(self.model, renderer._mjr_context, mesh)
            for hfield in sorted(self._pending_hfields):
                mujoco.mjr_uploadHField(self.model, renderer._mjr_context, hfield)
            self._pending_meshes.clear()
            self._pending_hfields.clear()
        renderer.update_scene(data, self.camera_id, self.option)
        image = renderer.render().copy()
        # 하나개 맵은 하늘 배경이 없어 수평선 위가 검다 → 아무것도 안 그려진 화소만 하늘색으로
        image[(image == 0).all(axis=-1)] = self.SKY
        renderer.enable_segmentation_rendering()
        segment = renderer.render()
        renderer.disable_segmentation_rendering()
        boxes = self.detect(segment, data)
        for kind, (top, bottom, left, right), _distance in boxes:
            _draw_box(image, top, bottom, left, right, self.COLORS[kind])
        self.labels = [f'{kind} {distance:.0f}m' for kind, _box, distance in boxes]
        self.image = image
        self._last_time = now

    def detect(self, segment, data):
        """구분 영상 → [(종류, (위, 아래, 왼, 오른) 화소, 카메라에서 거리 m)]. 가까운 것부터."""
        import mujoco
        ids, kinds = segment[..., 0], segment[..., 1]
        geom = (kinds == mujoco.mjtObj.mjOBJ_GEOM) & (ids >= 0) & (ids < self.model.ngeom)
        safe = np.where(geom, ids, 0)
        camera = data.cam_xpos[self.camera_id]
        found = []
        person = geom & self._person[safe]
        skin = (kinds == mujoco.mjtObj.mjOBJ_SKIN) & (ids >= 0) & (ids < self.model.nskin)
        person |= skin & self._person_skin[np.where(skin, ids, 0)]
        if person.sum() >= self.MIN_PIXELS:
            found.append(('PERSON', _bounds(person),
                          float(np.linalg.norm(data.xpos[self.human_body] - camera))))
        rock = geom & self._rock[safe]
        boxes = []
        for gid in np.unique(ids[rock]):
            mask = rock & (ids == gid)
            if mask.sum() >= self.MIN_PIXELS:
                boxes.append((_bounds(mask), float(np.linalg.norm(data.geom_xpos[gid] - camera))))
        for box, distance in _merge_boxes(boxes):
            found.append(('ROCK', box, distance))
        return sorted(found, key=lambda item: item[2])

    def show(self, viewer, image):
        """오른쪽 아래에 영상 하나 (앞 카메라 또는 추적 카메라, 크기는 같다)."""
        import mujoco
        if image is None:
            return
        port = viewer.viewport
        if port is None or port.width < self.WIDTH + 2 * self.MARGIN or port.height < self.HEIGHT + 2 * self.MARGIN:
            return
        left = port.width - self.WIDTH - self.MARGIN
        viewer.set_images([(mujoco.MjrRect(left, self.MARGIN, self.WIDTH, self.HEIGHT), image)])

    def close(self):
        if self.renderer is not None:
            self.renderer.close()
            self.renderer = None


class TrackingInset:
    """사람 추적 회전대 카메라(person_camera.PersonCamera)가 보는 장면. 검출한 사람에 빨간 박스.

    카메라는 사람을 따라 고개를 돌리므로 배가 선미를 사람 쪽으로 돌려도 사람이 화면에 남는다.
    회전대 렌더러(640×360)로 색 영상을 따로 한 장 그려 절반으로 줄인다. 박스는 그 카메라의 마지막 검출 결과다.
    """

    HZ = BowCameraInset.HZ
    SCALE = 2
    COLOR = BowCameraInset.COLORS['PERSON']

    def __init__(self):
        self.image = None
        self.label = ''
        self._camera = None
        self._last_time = 0.0
        self._pending = set()          # 아직 회전대 렌더러에 안 올린 수면 메시 (하나개)
        self._pending_hfields = set()  # 아직 안 올린 수면 높이맵 (월미도)
        self._uploaded_time = None

    def update(self, data, camera, mesh_id=None, render=True, hfield_id=None):
        import mujoco
        now = float(data.time)
        if camera is None:
            self._pending.clear()
            self._pending_hfields.clear()
            self.image, self.label, self._camera = None, '', None
            return
        # 회전대 렌더러에도 출렁이는 수면을 올린다 (검출 영상도 같은 수면을 보게). 매 프레임이 아니라
        # 이 작은 화면을 그릴 때와 사람 검출 주기 (settings.update_hz) 마다만: 검출 영상의 수면은 그 주기만큼 늦을 수 있다
        self._pending.update(_mesh_ids(mesh_id))
        if hfield_id is not None:
            self._pending_hfields.add(int(hfield_id))
        render_due = render and not (camera is self._camera and self.image is not None
                                     and 0.0 <= now - self._last_time < 1.0 / self.HZ)
        detect_due = (self._uploaded_time is None
                      or not 0.0 <= now - self._uploaded_time < 1.0 / camera.settings.update_hz)
        if (self._pending or self._pending_hfields) and (render_due or detect_due):
            renderer = camera.gimbal.renderer
            renderer._gl_context.make_current()
            for mesh in sorted(self._pending):
                mujoco.mjr_uploadMesh(camera.world.model, renderer._mjr_context, mesh)
            for hfield in sorted(self._pending_hfields):
                mujoco.mjr_uploadHField(camera.world.model, renderer._mjr_context, hfield)
            self._pending.clear()
            self._pending_hfields.clear()
            self._uploaded_time = now
        if not render:
            self.image, self.label, self._camera = None, '', None
            return
        if not render_due:
            return
        self._camera, self._last_time = camera, now
        color, _pose = camera.gimbal.render_color(data)
        image = np.ascontiguousarray(color[::self.SCALE, ::self.SCALE])
        image[(image == 0).all(axis=-1)] = BowCameraInset.SKY
        detection = camera.detection
        estimate = camera.estimate()
        if detection is not None:
            u0, v0, u1, v1 = (int(value) // self.SCALE for value in detection.box)
            _draw_box(image, v0, v1, u0, u1, self.COLOR)
        if estimate is None:
            self.label = 'TRACK searching'
        else:
            mount = camera.gimbal.mount(data)
            distance = float(np.linalg.norm(np.asarray(estimate) - mount[:2]))
            self.label = f"TRACK PERSON {distance:.0f}m" + ('' if detection is not None else ' (lost)')
        self.image = image


def _bounds(mask):
    rows, cols = np.nonzero(mask)
    return int(rows.min()), int(rows.max()), int(cols.min()), int(cols.max())


def _merge_boxes(boxes, gap=3):
    """겹치거나 gap 화소 안으로 붙은 박스를 하나로 (바위 덩어리 여러 geom → 바위 하나). 거리는 가까운 쪽."""
    merged = [list(item) for item in boxes]
    changed = True
    while changed:
        changed = False
        for i in range(len(merged)):
            for j in range(i + 1, len(merged)):
                (t1, b1, l1, r1), d1 = merged[i]
                (t2, b2, l2, r2), d2 = merged[j]
                if t1 - gap <= b2 and t2 - gap <= b1 and l1 - gap <= r2 and l2 - gap <= r1:
                    merged[i] = [(min(t1, t2), max(b1, b2), min(l1, l2), max(r1, r2)), min(d1, d2)]
                    del merged[j]
                    changed = True
                    break
            if changed:
                break
    return [tuple(item) for item in merged]


def _draw_box(image, top, bottom, left, right, color, width=2):
    height, wide = image.shape[:2]
    top, left = max(0, top - 1), max(0, left - 1)
    bottom, right = min(height - 1, bottom + 1), min(wide - 1, right + 1)
    image[top:top + width, left:right + 1] = color
    image[max(top, bottom - width + 1):bottom + 1, left:right + 1] = color
    image[top:bottom + 1, left:left + width] = color
    image[top:bottom + 1, max(left, right - width + 1):right + 1] = color


# 한 프레임에 따라잡는 실제 시간의 상한 [s]. 시뮬 시간은 실제로 흐른 시간만큼 진행한다 (한 프레임 최대 이만큼).
# 예전에는 프레임마다 1/60 s 씩만 진행해, 프레임이 늦으면 그만큼 슬로모션이 됐다 (my_lab irregular_lab 과 같은 방식)
CATCH_UP_MAX = 1 / 30
# 왼쪽 위 상태 글자를 다시 올리는 간격 [실제 s]. set_texts 도 화면 스레드가 한 장 그릴 때까지 기다리는 호출이라,
# 매 묶음마다 올리면 수면 메시가 그만큼 늦게 바뀌었다 (CPU 렌더링에서 한 장 약 60 ms, 2026-12-03)
TEXT_PERIOD = 0.5


def _drive_viewer(viewer, session, root, state, world, inset=None):
    calls = _ViewerCalls(viewer)
    try:
        return _drive_loop(viewer, session, root, state, world, inset, calls)
    finally:
        calls.finish()


def _drive_loop(viewer, session, root, state, world, inset, calls):
    import mujoco

    tracking = TrackingInset()

    viewer.opt.geomgroup[config.Groups.PHYSICS] = 1
    viewer.opt.geomgroup[config.Groups.VISUAL] = 1
    viewer.user_scn.flags[mujoco.mjtRndFlag.mjRND_FOG] = session.foggy
    # 처음 시점만 둔다. 이후 lookat·distance·azimuth는 마우스가 바꾼 값을 덮어쓰지 않는다.
    viewer.cam.lookat[:] = session.look
    viewer.cam.distance = session.distance
    viewer.cam.azimuth = 125
    viewer.cam.elevation = -28
    zoom = _WheelZoom(viewer.cam, world.model.stat.extent)
    budget = 0.0
    frame = 1 / 60
    dt = world.model.opt.timestep
    last_wall = time.monotonic()
    texture_pending = None      # 날씨 텍스처: 앞 묶음을 올리는 중이면 다음 묶음에 싣는다
    shown_image = None          # 마지막으로 올린 작은 화면 이미지 (같은 이미지는 다시 올리지 않는다)
    text_wall = None            # 마지막으로 상태 글자를 올린 실제 시각
    while viewer.is_running() and not state['quit']:
        _arm_interrupt()
        try:
            root.update()
        except tk.TclError:
            state['quit'] = True
            return None
        if state['quit']:
            return None
        if state.get('reset'):
            state['reset'] = False
            state['paused'] = False
            return session.setup
        if _scene(state['setup']) != _scene(session.setup):
            return state['setup']
        started = time.monotonic()
        # 이번 프레임에 따라잡을 실제 시간 (멈춤·창 조작으로 오래 걸렸어도 CATCH_UP_MAX 까지만)
        wall_step = min(max(started - last_wall, 0.0), CATCH_UP_MAX)
        last_wall = started
        if calls.closed:
            return None
        # 물리와 화면 갱신을 나눠 잠가서, 그 사이에 휠·드래그가 들어온다.
        with viewer.lock():
            zoom.apply()
        texture = apply_controls(session, state)
        if texture is not None:
            texture_pending = texture
        play = float(state.get('play_speed', 1))
        sim_before = float(world.data.time)
        if state.get('paused'):
            budget = 0.0
        else:
            budget += wall_step * session.speed * play
            with viewer.lock():
                while budget >= dt and not state['quit'] and not state.get('paused'):
                    session.step()
                    budget -= dt
        if state['quit']:
            return None
        # 앞 묶음을 아직 화면에 올리는 중이면 수면은 새로 계산하지 않는다 (올리는 중인 꼭짓점을 고쳐 쓰지 않게)
        ready = calls.idle()
        with viewer.lock():
            mesh_id, hfield_id = session.sync_visuals(viewer, surface=ready)
        if state['quit']:
            return None
        image = None
        if inset is not None:
            # 화면은 하나: 고른 카메라만 그린다. 추적 카메라가 없으면(월미도 등) 앞 카메라
            person_camera = getattr(getattr(session, 'sortie', None), 'person_camera', None)
            track = state.get('camera_view') == 'track' and person_camera is not None
            tracking.update(world.data, person_camera, mesh_id, render=track)
            inset.update(world.data, mesh_id, hfield_id, render=not track)
            image = tracking.image if track else inset.image
        boat = state.get('boat_speed', BOAT_SPEED_DEFAULT)
        # 실제 배속 = 이번 화면 동안 흐른 시뮬 시간 / 실제 시간 (부드럽게)
        wall = max(time.monotonic() - started, 1e-6)
        rate = (float(world.data.time) - sim_before) / max(wall, frame)
        state['_rate'] = .9 * state.get('_rate', rate) + .1 * rate
        wind_sea = getattr(session, 'wind_sea', 0.0)
        waves = (f"wave {getattr(session, '_wave_height', 0.0):.2f}m"
                 f"{f' (wind sea {wind_sea:.2f}m)' if wind_sea > 0 else ''}  boat {boat:.2f}m/s ({boat * 3.6:.0f}km/h)"
                 f"  x{play:g} (now x{state['_rate']:.1f})  {state.get('weather', 'clear')}"
                 f"  {session.wind.label(float(world.data.time)) if getattr(session, 'wind', None) else ''}")
        sky = '' if session.setup.map == 'hanagae' else f'   {session.setup.tide}   {session.setup.weather}'
        seen = ''
        if inset is not None and tracking.image is not None:
            seen = f'\nCamera {tracking.label}'
        elif inset is not None and inset.image is not None:
            seen = '\nCamera BOW ' + ('  '.join(inset.labels) if inset.labels else 'nothing')
        if ready:
            # 화면 스레드를 기다리는 호출은 뒤 스레드가 차례로 (_ViewerCalls). 창이 닫혔으면 다음 프레임에 끝낸다
            batch = [(viewer.update_mesh, (mesh,)) for mesh in _mesh_ids(mesh_id)]
            if hfield_id is not None:
                batch.append((viewer.update_hfield, (hfield_id,)))
            if texture_pending is not None:
                batch.append((viewer.update_texture, (texture_pending,)))
                texture_pending = None
            if inset is not None and image is not None and image is not shown_image:   # set_images 는 새 영상일 때만
                batch.append((inset.show, (viewer, image)))
                shown_image = image
            if text_wall is None or started - text_wall >= TEXT_PERIOD:
                batch.append((viewer.set_texts, ([(mujoco.mjtFontScale.mjFONTSCALE_150, mujoco.mjtGridPos.mjGRID_TOPLEFT,
                                                   f'{session.title}   {waves}{sky}\n{session.lines()}{seen}', '')],)))
                text_wall = started
            calls.submit(batch)
        viewer.sync()
        time.sleep(max(0.0, frame - (time.monotonic() - started)))
    return None


if __name__ == '__main__':
    main()
