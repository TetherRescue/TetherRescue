"""하나개 해수욕장 참고 해안 맵 (담당: 가영).

동쪽 끝에 육지를 붙이고, 서쪽 넓은 바다에 익수자·배를 둔다.
실측 GIS·밀물 수면 변화·바닥 충돌은 포함하지 않는다.
맵 형상은 Groups.VISUAL·비접촉이다. 물은 Water의 부력만 쓰고 수면 표시는 맵이 맡는다.
"""

import math

import mujoco
import numpy as np

from sim import config


# 시연용 배치 (m). ENU: +x 동(육지), −x 서(바다), +y 북.
SHORE_X = 0.0                 # 해안선
LAND_EAST = 80.0              # 육지 동쪽 끝
LAND_DEPTH = 8.0              # 지면이 수면 아래로 내려가는 두께 (떠 보이지 않게)
LAND_TOP = 1.5                # 내륙 지면 높이
BEACH_WIDTH = 12.0
FLAT_WIDTH = 25.0             # 해안 앞 갯벌
SEA_WEST = -260.0             # 바다 서쪽 끝 (익수자 200m + 여유)
SEA_HALF_Y = 80.0
VICTIM_RANGE = 200.0          # 해안선에서 익수자까지 거리
SEA_BOUNDS = (SEA_WEST, SHORE_X, -SEA_HALF_Y, SEA_HALF_Y)   # 수면을 그리는 범위 (x0, x1, y0, y1)
SEA_RGBA = (.06, .32, .45, .45)
# 파도 바다 (hanagae_splash_sea) 화면 색: 불투명. 해변 물색 띠(beach_fx)가 이 색으로 끝나고 불투명이라
# 반투명 바다와 붙이면 해변 띠 경계가 드러난다 (my_lab 하나개 실험 맵과 같은 색, 2026-12-03)
SPLASH_SEA_RGBA = (.06, .32, .45, 1.0)


def _visual_box(spec, *, name, pos, size, rgba):
    spec.worldbody.add_geom(
        name=name,
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=pos,
        size=size,
        rgba=rgba,
        contype=0,
        conaffinity=0,
        group=config.Groups.VISUAL,
    )


def _box_from_bounds(spec, *, name, x0, x1, y0, y1, z0, z1, rgba):
    """모서리 좌표로 상자 중심·반크기를 잡아 지면이 끊기지 않게 붙인다."""
    pos = ((x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2)
    size = ((x1 - x0) / 2, (y1 - y0) / 2, (z1 - z0) / 2)
    _visual_box(spec, name=name, pos=pos, size=size, rgba=rgba)


class CoastalMap:
    """해안 풍경 조립 부품. Water(surface_visual=False)·Robot·Human과 함께 쓴다."""

    REQUIRES = {}

    def __init__(self, *, scene='hanagae', wave_amplitude=0.0, surface_height=None, route=None):
        """wave_amplitude: 파도 진폭 합 [m]. 0 보다 크면 맵은 바다 판을 그리지 않고 갯벌을 파도 골 아래로 내린다.
        파도가 있을 때 수면은 Water(wave_visual=True, sea_bounds=SEA_BOUNDS) 가 한 겹으로 그린다
        (배 주변 파도 패치 + 둘레 평평한 바다를 메시 하나로). 맵 판까지 겹치면 "물 위에 물"처럼 보였다.
        surface_height(x, y, t): 헤엄치는 사람이 따라 뜨는 수면 높이. 생략하면 잔잔한 SURFACE_Z.
        route: (출항 지점 xy, 익수자 xy). 주면 그 항로를 가로지르며 헤엄치는 사람을 두고 (화면 전용, bathers._lap),
        물놀이 사람 일부를 항로 위로 옮긴다 (bathers.bathers_on_route). 익수자 바로 옆 작은 바위는 뺀다.
        """
        if scene != 'hanagae':
            raise ValueError('지원하는 장면은 hanagae뿐입니다.')
        self.scene = scene
        self.wave_amplitude = float(wave_amplitude)
        from sim.world.bathers import LAYOUT, Bathers, bathers_on_route, route_swimmer_layout
        self.rocks = route_rocks(None if route is None else route[1])
        people = LAYOUT if route is None else bathers_on_route(
            *route, rocks=[(*REEF_CENTER, REEF_LENGTH / 2), *((x, y, ROUTE_ROCK_RADIUS) for x, y, _ in self.rocks)])
        self.bathers = Bathers(people, surface_height=surface_height)
        layout = () if route is None else route_swimmer_layout(*route)
        self.route_swimmers = Bathers(layout, surface_height=surface_height, prefix='hanagae_route_swimmer')

    def build(self, spec):
        surface = config.WaterParams.SURFACE_Z
        y0, y1 = -SEA_HALF_Y, SEA_HALF_Y

        # 넓은 수면 (Water 기본 50m 평면 대신 맵이 표시). 파도가 있으면 Water 가 그린다
        if self.wave_amplitude <= 0:
            _visual_box(spec, name='hanagae_water_surface',
                        pos=((SEA_WEST + SHORE_X) / 2, 0, surface),
                        size=((SHORE_X - SEA_WEST) / 2, SEA_HALF_Y, .05),
                        rgba=SEA_RGBA)
        # 햇빛처럼 평행광, 그림자 끔 (2026-11-23 렌더 확인):
        #   - 스포트라이트는 꼭짓점마다 밝기를 계산해서, 꼭짓점이 멀리 있는 큰 상자(바다 판)는 거의 안 비추고
        #     꼭짓점이 촘촘한 파도 높이맵만 밝게 비춰 → 배 주변 50 m 네모가 밝게 튀어 보였다.
        #   - 그림자를 켜면 파도 높이맵에 자잘한 줄무늬(shadow acne)가 생긴다.
        spec.worldbody.add_light(pos=(SHORE_X - 40, 0, 40), dir=(0, 0, -1), diffuse=(.75, .75, .75),
                                 type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL, castshadow=False)

        # 해저: 모래 경사 서쪽 끝에서 이어진다. 파도가 있으면 모래 경사 끝 깊이까지 내린다:
        # 불규칙 파도 (Hs 1 m) 의 골이 −0.4 m 보다 깊어 어두운 해저가 수면 위로 검은 띠처럼 비쳤다 (2026-12-03)
        _box_from_bounds(spec, name='hanagae_seabed',
                         x0=SEA_WEST, x1=SHORE_X - FLAT_WIDTH, y0=y0, y1=y1,
                         z0=surface - 4.0, z1=sand_toe_z() if self.wave_amplitude > 0 else surface - .4,
                         rgba=(.04, .14, .22, 1))

        # 모래는 한 층. 육지 쪽 끝에서 바다 쪽으로 직선으로 내려간다.
        _sand_slope(spec, y0=y0, y1=y1)

        # 내륙: 맵 동쪽 끝까지 한 덩어리
        _box_from_bounds(spec, name='hanagae_land',
                         x0=SHORE_X + BEACH_WIDTH, x1=LAND_EAST, y0=y0, y1=y1,
                         z0=surface - LAND_DEPTH, z1=surface + LAND_TOP,
                         rgba=(.28, .42, .24, 1))

        # 하나개로 (육지 위)
        road_x = SHORE_X + BEACH_WIDTH + 4.0
        _box_from_bounds(spec, name='hanagae_road',
                         x0=road_x - 1.2, x1=road_x + 1.2, y0=y0 + 5, y1=y1 - 5,
                         z0=surface + LAND_TOP, z1=surface + LAND_TOP + .08,
                         rgba=(.22, .22, .24, 1))
        _box_from_bounds(spec, name='hanagae_road_curve',
                         x0=road_x, x1=min(LAND_EAST - 2, road_x + 20),
                         y0=y1 - 10, y1=y1 - 7.5,
                         z0=surface + LAND_TOP, z1=surface + LAND_TOP + .08,
                         rgba=(.22, .22, .24, 1))

        buildings = (
            ('hanagae_shop_a', road_x + 5, 20, 1.4, 2.0, 1.5, .7, (.55, .58, .62, 1)),
            ('hanagae_shop_b', road_x + 6, -15, 1.2, 2.2, 1.6, .6, (.5, .55, .6, 1)),
            ('hanagae_art_center', road_x + 18, 45, 2.2, 3.0, 2.5, 1.1, (.62, .64, .7, 1)),
            ('hanagae_zipline', road_x + 10, -50, 3.0, 1.2, 1.2, 1.5, (.7, .45, .2, 1)),
        )
        for name, x, y, h, sx, sy, sz, rgba in buildings:
            _visual_box(spec, name=name,
                        pos=(x, y, surface + LAND_TOP + h),
                        size=(sx, sy, sz), rgba=rgba)

        # 해안 앞 고립 구간 표시
        spec.worldbody.add_site(name='hanagae_hazard',
                                pos=(SHORE_X - 8.0, 5.0, surface + .5),
                                size=(.5, .5, .5), rgba=(.95, .75, .1, 1),
                                type=mujoco.mjtGeom.mjGEOM_SPHERE)
        self.bathers.build(spec)
        self.route_swimmers.build(spec)
        _add_reef(spec, surface)
        _add_route_rocks(spec, surface, self.rocks)

    def bind(self, model):
        self.bathers.bind(model)
        self.route_swimmers.bind(model)

    def add_forces(self, model, data, acc):
        self.animate(model, data)

    def animate(self, model, data):
        """data.time 기준으로 물놀이 사람들·항로 수영자 자세를 갱신한다. 힘과 익수자 물리는 바꾸지 않는다."""
        self.bathers.animate(model, data)
        self.route_swimmers.animate(model, data)


# 암초: 바닥은 수면 아래, 꼭대기는 수면 위라 배가 타고 넘지 못한다.
REEF_CENTER = (-110.0, 0.0)
# 수평 길이 [m] = 아래 REEF_ROCKS 바위들의 실제 x 폭. 2026-12-07 동경: 예전엔 5 × 선체 길이(튜브 배 1.15 m → 5.75 m)로
#   계산했는데 바위 크기는 고정이라, 배를 0.96 m 로 바꾸자 4.8 m 로 줄어 실제 폭(7.25 m)과 어긋났다 → 바위 폭으로 고정
REEF_LENGTH = 7.25
REEF_WIDTH = 4.0
REEF_BOTTOM = -2.2
REEF_TOP = 1.3


# 돌섬 바위: (dx, dy, z, rx, ry, rz, 기울기 rad, 색). z는 수면 기준. 전체 x 폭 7.25 m (= REEF_LENGTH).
REEF_ROCKS = (
    (0.0, 0.0, .15, 2.1, 1.5, 1.7, .35, (.45, .42, .38, 1)),
    (-2.3, .7, -.35, 1.5, 1.1, 1.15, -.5, (.38, .36, .33, 1)),
    (2.1, -.6, -.2, 1.35, 1.15, 1.05, .6, (.52, .48, .43, 1)),
    (.4, 1.5, -.55, 1.1, .9, .85, .2, (.34, .33, .31, 1)),
    (-.9, -1.35, -.7, 1.25, .85, .7, -.25, (.4, .38, .35, 1)),
    (.8, .2, .85, .7, .55, .55, .4, (.58, .55, .5, 1)),
)
REEF_TILT_AXIS = (.2, 1, .15)


def reef_parts(surface=None):
    """돌섬 타원체들 [(가운데, 반지름, 쿼터니언, 색)]. 바위 형상과 바위 주변 얕은 물 계산이 같은 값을 쓴다."""
    surface = config.WaterParams.SURFACE_Z if surface is None else surface
    cx, cy = REEF_CENTER
    return [((cx + dx, cy + dy, surface + z), (rx, ry, rz), _axis_quat(REEF_TILT_AXIS, tilt), rgba)
            for dx, dy, z, rx, ry, rz, tilt, rgba in REEF_ROCKS]


def reef_top(x, y, surface=None):
    """(x, y) 위 돌섬 바위 면 높이. 바위가 없으면 −inf."""
    from sim.water.swe_rock import ellipsoid_top
    x, y = np.asarray(x, float), np.asarray(y, float)
    top = np.full(np.broadcast(x, y).shape, -np.inf)
    for center, size, quat, _ in reef_parts(surface):
        top = np.maximum(top, ellipsoid_top(center, size, quat, x, y))
    return top


def _add_reef(spec, surface):
    """항로 한가운데 돌섬. 기울어진 바위가 겹친 모양이고, 배·사람은 통과하지 못한다."""
    contacts = config.Contacts
    solid = dict(group=config.Groups.PHYSICS, contype=contacts.ENV, conaffinity=contacts.ENV_AFFINITY,
                 solref=[.006, 1], solimp=[.95, .99, .001, .5, 2], priority=1)
    for index, (center, size, quat, rgba) in enumerate(reef_parts(surface)):
        spec.worldbody.add_geom(
            name=f'hanagae_reef_{index}', type=mujoco.mjtGeom.mjGEOM_ELLIPSOID,
            pos=center, size=size, quat=quat, rgba=rgba, **solid,
        )


# 항로의 작은 바위들 (2026-12-28 동경): (x, y, 돌리는 각 rad). 배가 여러 번 비켜 가도록 항로 좌우에 번갈아 둔다.
#   돌섬처럼 부딪히는 바위지만, 파도가 바위에 부딪혀 바뀌는 것(swe_rock)은 돌섬만 계산한다
ROUTE_ROCKS = ((-36.0, -2.5, .3), (-56.0, 2.5, 1.9), (-80.0, -2.0, 4.0), (-138.0, 2.5, 2.8), (-165.0, -2.5, 5.2))
ROUTE_ROCK_PARTS = (   # (dx, dy, z, rx, ry, rz, 기울기, 색). z는 수면 기준
    (0.0, 0.0, .1, 1.3, 1.0, 1.15, .3, (.44, .41, .37, 1)),
    (-.9, .6, -.25, .9, .7, .75, -.45, (.37, .35, .32, 1)),
    (.8, -.55, -.15, .85, .75, .7, .5, (.52, .48, .43, 1)),
)
ROUTE_ROCK_RADIUS = 1.9       # 바위 하나의 수평 반지름 [m] (배치 여유 계산용)
ROUTE_ROCK_CLEAR = 9.0        # 익수자에서 이보다 [m] 가까운 작은 바위는 두지 않는다 (구조 접근 경로 반지름 4.5 m)


def route_rocks(victim_xy=None):
    """이 익수자 위치에서 두는 작은 바위들."""
    if victim_xy is None:
        return ROUTE_ROCKS
    return tuple(rock for rock in ROUTE_ROCKS
                 if math.hypot(rock[0] - victim_xy[0], rock[1] - victim_xy[1]) >= ROUTE_ROCK_CLEAR)


def _add_route_rocks(spec, surface, rocks):
    contacts = config.Contacts
    for index, (x, y, yaw) in enumerate(rocks):
        c, s = math.cos(yaw), math.sin(yaw)
        for part, (dx, dy, z, rx, ry, rz, tilt, rgba) in enumerate(ROUTE_ROCK_PARTS):
            spec.worldbody.add_geom(
                name=f'hanagae_rock_{index}_{part}', type=mujoco.mjtGeom.mjGEOM_ELLIPSOID,
                pos=(x + c * dx - s * dy, y + s * dx + c * dy, surface + z), size=(rx, ry, rz),
                quat=_quat_mul(_axis_quat((0, 0, 1), yaw), _axis_quat(REEF_TILT_AXIS, tilt)), rgba=rgba,
                group=config.Groups.PHYSICS, contype=contacts.ENV, conaffinity=contacts.ENV_AFFINITY,
                solref=[.006, 1], solimp=[.95, .99, .001, .5, 2], priority=1)


def _axis_quat(axis, angle):
    quat = np.zeros(4)
    mujoco.mju_axisAngle2Quat(quat, np.asarray(axis, dtype=float), float(angle))
    return quat


def _quat_mul(left, right):
    out = np.zeros(4)
    mujoco.mju_mulQuat(out, np.asarray(left, dtype=float), np.asarray(right, dtype=float))
    return out


def sand_top_xz():
    """모래 경사의 육지 쪽 끝 (x, z). 잔디 윗면과 같은 높이에서 시작한다."""
    return (SHORE_X + BEACH_WIDTH, config.WaterParams.SURFACE_Z + LAND_TOP)


def sand_toe_z():
    """모래 경사의 바다 쪽 끝 높이. 해저보다 깊게 들어가 사선이 이어진다."""
    return config.WaterParams.SURFACE_Z - 2.2


def sand_height(x):
    """모래 윗면 높이. 동쪽 끝에서 서쪽 끝까지 한 직선이다."""
    x_top, z_top = sand_top_xz()
    x_toe = SHORE_X - FLAT_WIDTH
    z_toe = sand_toe_z()
    return z_top + (float(x) - x_top) / (x_toe - x_top) * (z_toe - z_top)


def _sand_slope(spec, *, y0, y1):
    """모래 한 덩어리. 윗면만 육지에서 바다로 곧게 내려가고, 속은 바닥까지 채운다."""
    import mujoco

    x_top, z_top = sand_top_xz()
    x_toe, z_toe = SHORE_X - FLAT_WIDTH, sand_toe_z()
    z_bot = config.WaterParams.SURFACE_Z - LAND_DEPTH
    # 남쪽(y0) 0~3, 북쪽(y1) 4~7. 각 끝: 위·육지, 위·바다, 아래·바다, 아래·육지.
    verts = []
    for y in (y0, y1):
        verts += [(x_top, y, z_top), (x_toe, y, z_toe), (x_toe, y, z_bot), (x_top, y, z_bot)]
    # 위에서 보면 반시계. 윗면 법선이 하늘을 본다.
    faces = [
        (0, 4, 5), (0, 5, 1),   # 경사 윗면
        (0, 3, 7), (0, 7, 4),   # 육지 쪽
        (1, 5, 6), (1, 6, 2),   # 바다 쪽
        (3, 2, 6), (3, 6, 7),   # 바닥
        (0, 1, 2), (0, 2, 3),   # 남쪽 단면
        (4, 7, 6), (4, 6, 5),   # 북쪽 단면
    ]
    spec.add_mesh(name='hanagae_beach_mesh', uservert=np.asarray(verts, dtype=float).ravel().tolist(),
                  userface=np.asarray(faces, dtype=int).ravel().tolist(),
                  inertia=mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL)
    spec.worldbody.add_geom(
        name='hanagae_beach', type=mujoco.mjtGeom.mjGEOM_MESH, meshname='hanagae_beach_mesh',
        rgba=(.86, .78, .55, 1), contype=0, conaffinity=0, group=config.Groups.VISUAL,
    )


def victim_spawn_position(*, range_m=VICTIM_RANGE):
    """해안선에서 서쪽으로 range_m만큼 떨어진 수면 근처."""
    if not math.isfinite(range_m) or range_m <= 0:
        raise ValueError('익수자 거리는 유한한 양수여야 합니다.')
    return (SHORE_X - float(range_m), 0.0, config.WaterParams.SURFACE_Z - .03)


def land_boat_pose():
    """모래 경사 위 대기 위치. 바다(−x)를 본다. 육지 충돌이 없어 시나리오가 자세를 붙잡는다."""
    x = SHORE_X + BEACH_WIDTH * .45
    z = sand_height(x) + config.Hull.HEIGHT / 2 + .05
    return (x, 0.0, z), math.pi


def water_launch_pose():
    """출항 직후 해안 앞 수면 위치. 익수자(−x)를 본다."""
    draft = config.Expect.DRAFT or 0.0
    z = config.WaterParams.SURFACE_Z + config.Hull.HEIGHT / 2 - draft
    return (SHORE_X - 20.0, 0.0, z), math.pi


def boat_spawn_pose():
    """맵 미리보기용: 해안 앞 바다 기본 배치."""
    return water_launch_pose()


def _set_boat_pose(world, robot, position, yaw):
    address = world.model.jnt_qposadr[robot.joint_id]
    quat = (math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2))
    world.model.qpos0[address:address + 3] = position
    world.model.qpos0[address + 3:address + 7] = quat
    world.data.qpos[address:address + 3] = position
    world.data.qpos[address + 3:address + 7] = quat
    world.data.qvel[:] = 0
    mujoco.mj_forward(world.model, world.data)


# 하나개 바다: 불규칙 파도 (tools/my_lab/hanagae_irregular_lab.py --hs 1.0 과 같은 바다, 2026-12-03 옮김).
# 파도 높이 슬라이더는 하나개에서 유의파고 Hs 를 뜻한다 (run_sim). 여기 HS 는 처음 만들 때 값 = 배율 1.
HANAGAE_HS = 1.0              # 유의파고 [m]
HANAGAE_TP = 4.0              # 첨두 주기 [s]
HANAGAE_SPREAD_DEG = 30.0     # 파도 방향 퍼짐 [deg]
HANAGAE_COMPONENTS = 16       # 파도 성분 수
HANAGAE_SEED = 1004           # 시드가 같으면 같은 바다
HANAGAE_BEACH_REFLECT = 0.3   # 모래 경사면 반사율 (sea.R_BEACH. 예전 해안 턱 0.6 대신)
# 바위 주변 얕은 물 계산 상자: 돌섬 박스 (REEF_LENGTH x REEF_WIDTH) 둘레로 SWE_MARGIN 여유.
# 실험실 (바위 반폭 2 m, 상자 ±9 m) 과 같은 여유. 일부러 작게: 얕은 물 파도는 분산이 없어 상자 안에서 멀리 갈수록
# 해석식 바다에서 벗어난다
SWE_MARGIN = 7.0


def hanagae_swe_bounds():
    """돌섬 둘레 얕은 물 계산 상자 (x0, x1, y0, y1)."""
    cx, cy = REEF_CENTER
    hx, hy = REEF_LENGTH / 2 + SWE_MARGIN, REEF_WIDTH / 2 + SWE_MARGIN
    return (cx - hx, cx + hx, cy - hy, cy + hy)


def hanagae_bed(x, y):
    """하나개 바닥 + 돌섬 높이 (얕은 물 계산용): 모래 경사가 sand_toe_z 깊이까지, 그 서쪽은 평평."""
    from sim.world.splash_fx import hanagae_terrain_z
    x = np.asarray(x, float)
    bed = np.maximum(hanagae_terrain_z(x), sand_toe_z()) + 0.0 * np.asarray(y, float)
    return np.maximum(bed, reef_top(x, y))


def sand_waterline_x():
    """모래 경사가 평균 수면과 만나는 x (해안선 SHORE_X 보다 바다 쪽, 약 −3 m)."""
    x_top, z_top = sand_top_xz()
    x_toe, z_toe = SHORE_X - FLAT_WIDTH, sand_toe_z()
    return x_top + (config.WaterParams.SURFACE_Z - z_top) * (x_toe - x_top) / (z_toe - z_top)


def sand_slope():
    """모래 경사 [m/m] (약 0.1). 해안 감쇠가 이 경사로 수심을 잰다."""
    x_top, z_top = sand_top_xz()
    return (z_top - sand_toe_z()) / (x_top - (SHORE_X - FLAT_WIDTH))


def hanagae_splash_sea():
    """하나개 바다: 불규칙 파도 + 모래 경사 해안 감쇠·반사 + 돌섬 둘레 얕은 물 계산. 물보라도 이 바다를 쓴다.

    성분이 많아(입사 16 + 해변 반사) 빠른 바다로 만들고, 시간 무관 진폭은 바다 전체 격자에 한 번 계산해 둔다.
    돌섬의 반사·그늘·넘침은 흉내(반사 벽·그늘 상자)가 아니라 상자 안에서 계산한다 (swe_rock, 부력에도 반영).
    상자는 물리 스텝마다 진행해야 한다 (HanagaeWater.add_forces).
    """
    from sim.water.swe_rock import SweSea

    sea = SweSea('irregular', hs=HANAGAE_HS, tp=HANAGAE_TP, spread_deg=HANAGAE_SPREAD_DEG,
                 n=HANAGAE_COMPONENTS, seed=HANAGAE_SEED)
    waterline = (sand_waterline_x(), 0.0)
    sea.add_shore(waterline, (-1.0, 0.0), sand_slope())
    sea.add_wall(waterline, (-1.0, 0.0), HANAGAE_BEACH_REFLECT, name='beach')
    margin = 2.0
    sea.set_amp_grid(SEA_WEST - margin, SHORE_X + BEACH_WIDTH + margin, -SEA_HALF_Y - margin, SEA_HALF_Y + margin)
    sea.attach_swe(hanagae_swe_bounds(), hanagae_bed, surface=config.WaterParams.SURFACE_Z)
    return sea


def _hanagae_splash_water(sea, floating):
    """파도 바다용 물 + 화면 효과 부품 (my_lab 하나개 실험 맵의 화면, 2026-12-03 옮김).

    HanagaeWater: 바다 전체 파도 + 배 주변 촘촘한 수면 (메시 하나), 배 안으로 물 안 비침.
    SplashFX    : 해변 물 오르내림, 쇄파 거품, 돌섬 타고 오름, 물보라 조각 (Water.impact).
    BeachFX     : 해변 물색·젖은 모래·레이스 거품.
    """
    from sim.world.beach_fx import BeachFX
    from sim.world.hanagae_water import HanagaeWater
    from sim.world.splash_fx import BREAK_DEPTH, SplashFX

    water = HanagaeWater(sea, sea_bounds=SEA_BOUNDS, sea_rgba=SPLASH_SEA_RGBA, floating_bodies=floating,
                         rock_top=reef_top, rock_box=hanagae_swe_bounds())
    shore = sand_waterline_x()
    splash = SplashFX(sea, shore_x=shore, rock_center=REEF_CENTER, rock_half=(REEF_LENGTH / 2, REEF_WIDTH / 2),
                      half_y=SEA_HALF_Y, break_x=shore - BREAK_DEPTH / sand_slope(), seed=HANAGAE_SEED)
    beach = BeachFX(splash, half_y=SEA_HALF_Y, seed=HANAGAE_SEED)
    water.impact, water.beach = splash, beach
    return water, [splash, beach]


def build_hanagae_world(*, waves=None, boat_on_land=False, victim_range=VICTIM_RANGE, splash_sea=False,
                        rescue=False):
    """동쪽 육지 + 서쪽 바다에 배·익수자를 조립한다.

    rescue: True 면 구조 장비(배 손잡이 확인 부품과 배를 잡는 HumanGrasp, sim/world/hold_mission.py)를 함께 싣는다.
      world.parts 에서 HumanGrasp 로 찾는다. 사람은 잡은 뒤 눕지 않는다 (2026-12-04 태수).
    2026-12-07 동경: 튜브 있는 배(구명환·발사대·윈치·줄) 조립을 뺐다 (팀 결정: 튜브 없는 배로만 견인).
    """
    from sim.robot.robot import Robot
    from sim.water.water import Water, wave_amplitude
    from sim.world.victim import make_victim
    from sim.world.world import build_world

    if waves is None:
        waves = config.WaterParams.WAVES_CALM
    if splash_sea:
        waves = hanagae_splash_sea()
    position, yaw = land_boat_pose() if boat_on_land else water_launch_pose()
    # Water의 50m 기본 평면은 끈다. 잔잔하면 맵이 넓은 수면 판을, 파도가 있으면 Water가 배 주변 패치와 평평한 둘레를 한 겹으로 그린다.
    floating = [config.Names.HUMAN_BODY]
    fx_parts = []
    if splash_sea:
        water, fx_parts = _hanagae_splash_water(waves, floating)
    else:
        water = Water(waves=waves, surface_visual=False, wave_visual=True, sea_bounds=SEA_BOUNDS, sea_rgba=SEA_RGBA,
                      floating_bodies=floating)
    robot = Robot(surface_height=water.wave_height, position=position)
    # 익수자는 해안(동쪽)을 본다. 구조 장비가 없으면 발버둥만 켠다.
    victim_xy = victim_spawn_position(range_m=victim_range)
    kit = []
    grasp = None
    if rescue:
        from sim.world.hold_mission import hold_parts
        kit = hold_parts()
        grasp = kit[1]
    human, victim = make_victim(victim_xy[:2], 0.0, grasp=grasp, lay_back=not rescue)
    # 항로 수영자: 물에서 출발하는 자리(water_launch_pose) → 익수자 사이. 육지 출항도 같은 자리로 띄워 나간다
    coast = CoastalMap(wave_amplitude=wave_amplitude(waves), surface_height=water.wave_height,
                       route=(water_launch_pose()[0][:2], victim_xy[:2]))
    parts = [water, *fx_parts, coast, robot, human, *kit, victim]
    if boat_on_land:
        from sim.world.shore_call import hanagae_shore_call
        parts.append(hanagae_shore_call(victim_xy[:2]))
    world = build_world(parts=parts)
    _set_boat_pose(world, robot, position, yaw)
    return world, robot, water, human
