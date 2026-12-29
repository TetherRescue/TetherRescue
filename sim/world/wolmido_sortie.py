"""월미도 GPS 출동: 발견·신고 → 배를 물가에 띄움 → 이동 → 카메라로 찾기 → 사람이 배를 잡음 → 견인.

2026-12-28 미현: 월미도 배는 익수자의 실제 좌표를 읽어 바로 갔다. 하나개(sortie.RescueSortie)처럼 신고받거나 찍은
GPS 로 가면서 배 카메라로 익수자를 찾게 한다. 흐름은 그대로 물려받고 맵마다 다른 것(조립·바다 범위·견인 방향)만 바꾼다.
화면 없는 실행·결과 대시보드·view_wolmido 는 예전처럼 build_wolmido 를 쓴다 (팀 측정 기준을 바꾸지 않으려고).
"""

from sim import config
from sim.world.sortie import RescueSortie, SortieSettings, SortieStage
from sim.world.victim_report import ReportSettings

SEA_WEST, SEA_HALF_WIDTH = -50.0, 40.0   # 화면에 그려진 바다의 서쪽 끝 x, 남북 반폭 [m]
SEARCH_EAST = -16.0      # 둘레 수색은 이 x [m] 보다 바다 쪽에서만 (선착장 서쪽 끝 −13, 사석 끝 −5)
SEARCH_MARGIN = 5.0      # 바다 끝에서 이만큼 [m] 안쪽으로만 돈다
SEARCH_RADIUS = 20.0     # 둘레 수색 반지름 [m]. 바다가 34 m × 80 m 쯤이라 하나개(60)보다 작게 [시험값]


class WolmidoSortie(RescueSortie):
    def __init__(self, *, weather=None, waves=None, tide_drop=None, gps_mode='manual', report=None, skip_intro=False):
        self._scene_options = dict(weather=weather, tide_drop=tide_drop)
        super().__init__(waves=waves, skip_intro=skip_intro, settings=SortieSettings(
            launch_delay=0., gps_mode=gps_mode, report=report or ReportSettings(), search_radius=SEARCH_RADIUS,
            search_along_report=False))   # 바다가 좁아 신고가 빗나가도 26 m 이내다 (기본 오차로 4000번 계산) → 둘레만 돈다
        if not skip_intro:
            self.shore.arm(self.world, self.robot, None)   # 배를 모래 위로 옮겨 두고 발견 연출을 시작한다

    def step(self):
        super().step()
        if self.stage == SortieStage.LAUNCHING:
            self._hold_boat()
        return True

    def _hold_boat(self):
        """GPS 를 받을 때까지 배를 띄운 사람이 배를 붙잡고 있다: 수평으로는 제자리, 출렁임·기울기는 그대로.

        물 깊이 0.6 m 에서 기다리므로 안 잡으면 파도에 밀려 모래에 얹힌다 (2026-12-28 측정, 파도 1 m: 60초에 약 4 m)."""
        model, data = self.world.model, self.world.data
        position, velocity = model.jnt_qposadr[self.robot.joint_id], model.jnt_dofadr[self.robot.joint_id]
        data.qpos[position:position + 2] = self.shore.route.boat_end[:2]
        data.qvel[velocity:velocity + 2] = 0.
        data.qvel[velocity + 5] = 0.   # 좌우로 도는 속도

    def _assemble(self, waves, splash_sea):
        from sim.world.view_wolmido import assemble_wolmido

        scene = assemble_wolmido('calm', struggle=True, wave_set=waves, **self._scene_options)
        self.world, self.robot, self.water, self.human = scene.world, scene.robot, scene.water, scene.human
        self.map = scene.map
        self._launch_pos = self.world.data.xpos[self.robot.body_id].copy()

    def _in_sea(self, x, y):
        return SEA_WEST <= x < self._waterline_x(y) and abs(y) <= SEA_HALF_WIDTH

    def _waterline_x(self, y):
        """그 y 에서 뭍이 시작되는 x [m]: 해변 구간은 모래 물가선, 나머지는 방파제 앞 경사 사석."""
        cfg = config.Wolmido
        if cfg.BEACH_Y[0] <= y <= cfg.BEACH_Y[1]:
            return self.map.beach_x_at_depth(0.)
        (top_x, top_z), (toe_x, toe_z) = cfg.RIPRAP_TOP, cfg.RIPRAP_TOE
        surface = config.WaterParams.SURFACE_Z - self.map.tide_drop   # 만조 기준 높이
        share = min(max((surface - top_z) / (toe_z - top_z), 0.), 1.)
        return cfg.WALL_FACE_X + top_x + share * (toe_x - top_x)

    def _search_limits(self):
        east = min(SEARCH_EAST, float(self._launch_pos[0]))   # 간조에는 물가가 바다 쪽으로 내려온다
        side = SEA_HALF_WIDTH - SEARCH_MARGIN
        return (SEA_WEST + SEARCH_MARGIN, -side), (east, side)

    def _tow_plan(self):
        """해변 출발 지점 쪽으로, 사람이 서 있을 수 있는 물까지. 사람 자리는 카메라로 찾은 자리를 쓴다."""
        from sim.world.view_wolmido import beach_start

        _start, _yaw, heading, distance = beach_start(self.map, self.person_camera.estimate())
        return heading, distance

    def _start_transit(self):
        from sim.world.wave_visual import WaveSurface

        # 카메라는 켜질 때의 수면 높이맵을 본다. 화면을 안 그리면 조립 때 파도(가장 높음)가 남아 사람을 가린다
        for part in self.world.parts:
            if isinstance(part, WaveSurface):
                part.update(self.world.model, float(self.world.data.time))
        super()._start_transit()
