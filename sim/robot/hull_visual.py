"""U-Safe 모양 선체 겉모습 (그림 전용, 담당: 동경).

2026-11-30 결정: 기술은 EMILY, 모양은 U-Safe(말발굽 모양 무인 구명 부이)를 따른다.
여기서 만드는 geom 은 전부 VISUAL 그룹·충돌 없음·질량 없음이다 (그림 전용).
  물리 형상: robot.py U_SAFE_GEOMS (곧은 다리 + 아치 조각, 투명), 물: config.hull_contains
  둘 다 겉모습과 같은 외곽 config.hull_u_pairs 를 쓴다 (물리는 아치를 덜 촘촘한 꺾은선으로)
  겉모습: 둥근 말발굽 몸통, 반사띠, 워터젯 흡입구 덮개·노즐, 손잡이 4개, 로고 원판, 카메라 상자

다른 점: 겉모습 단면은 모서리가 둥글고 물리는 벽이 곧다 (흘수 약 2 cm 라 차이 작음).
손잡이는 옆으로 5 cm 나오지만 부딪히지 않는다.
"""
import math

import mujoco
import numpy as np

from sim import config
from sim.config import Hull, Thruster

ORANGE = (1.0, 0.42, 0.05, 1.0)
HANDLE_ORANGE = (0.95, 0.38, 0.04, 1.0)
SILVER = (0.86, 0.88, 0.9, 1.0)
BLACK = (0.05, 0.05, 0.06, 1.0)
DARK = (0.16, 0.16, 0.18, 1.0)
WHITE = (0.97, 0.97, 0.97, 1.0)
RED = (0.85, 0.08, 0.08, 1.0)

PREFIX = "hull_visual_"
# 단면 둥글기 (초타원 지수). 2 = 타원, 클수록 네모
PROFILE_POWER = 4.0


def _profile(count, power=PROFILE_POWER):
    """둥근 사각 단면 위의 점 (가로 u, 세로 v), 각각 −1~1."""
    angles = np.linspace(0, 2 * math.pi, count, endpoint=False)
    c, s = np.cos(angles), np.sin(angles)
    return np.sign(c) * np.abs(c) ** (2 / power), np.sign(s) * np.abs(s) ** (2 / power)


def sweep(pairs, z_center, half_height, *, scale=1.0, sides=24):
    """(바깥 xy, 안쪽 xy) 쌍을 따라 둥근 단면을 이어 닫힌 메시를 만든다 → (꼭짓점 (N,3), 삼각형 (M,3))."""
    u, v = _profile(sides)
    verts = []
    for outer, inner in pairs:
        outer, inner = np.asarray(outer, float), np.asarray(inner, float)
        mid, half = (outer + inner) / 2, (outer - inner) / 2 * scale
        for a, b in zip(u, v):
            verts.append((*(mid + a * half), z_center + b * half_height * scale))
    verts = np.asarray(verts)
    faces, n = [], len(pairs)
    for i in range(n - 1):
        for k in range(sides):
            a, b = i * sides + k, i * sides + (k + 1) % sides
            c, d = b + sides, a + sides
            faces += [(a, b, c), (a, c, d)]
    # 양 끝 막기: 단면 가운데 점에서 부채꼴
    for i, flip in ((0, True), (n - 1, False)):
        center = len(verts)
        verts = np.vstack([verts, verts[i * sides:(i + 1) * sides].mean(0)])
        for k in range(sides):
            a, b = i * sides + k, i * sides + (k + 1) % sides
            faces.append((center, b, a) if flip else (center, a, b))
    faces = np.asarray(faces)
    # 바깥을 향하도록: 부피가 음수면 뒤집는다
    tri = verts[faces]
    if np.einsum('ij,ij->i', tri[:, 0], np.cross(tri[:, 1], tri[:, 2])).sum() < 0:
        faces = faces[:, ::-1]
    return verts, faces


def outline_pairs(arch_samples=49):
    """말발굽 몸통의 (바깥, 안쪽) 외곽 점 쌍. 물리와 같은 config.hull_u_pairs 를 더 촘촘히."""
    return config.hull_u_pairs(arch_samples)


def _add_mesh(spec, body, name, verts, faces, rgba):
    mesh = spec.add_mesh()
    mesh.name = PREFIX + name + "_mesh"
    mesh.uservert = verts.ravel().tolist()
    mesh.userface = faces.ravel().astype(int).tolist()
    mesh.inertia = mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL
    body.add_geom(name=PREFIX + name, type=mujoco.mjtGeom.mjGEOM_MESH, meshname=mesh.name, rgba=rgba, **_visual())


def _visual():
    return dict(group=config.Groups.VISUAL, contype=0, conaffinity=0, mass=0.0)


def _box(body, name, pos, size, rgba, quat=None):
    extra = {} if quat is None else dict(quat=quat)
    body.add_geom(name=PREFIX + name, type=mujoco.mjtGeom.mjGEOM_BOX, pos=pos, size=size, rgba=rgba,
                  **extra, **_visual())


def _capsule(body, name, start, end, radius, rgba):
    body.add_geom(name=PREFIX + name, type=mujoco.mjtGeom.mjGEOM_CAPSULE, fromto=(*start, *end),
                  size=(radius, 0, 0), rgba=rgba, **_visual())


def add_usafe_visual(spec, body, camera_arm=None):
    """배 몸체(body)에 U-Safe 겉모습을 붙인다. camera_arm 이 있으면 카메라 상자를 팔에 붙인다."""
    half_h, top = Hull.HEIGHT / 2, Hull.HEIGHT / 2
    stern = -Hull.LENGTH / 2
    outer_y = Hull.BEAM / 2
    leg_y = Hull.LEG_Y                                   # 다리 가운데 y
    leg_half = (Hull.BEAM - Hull.SLOT_WIDTH) / 4         # 다리 반폭
    slot_front = stern + Hull.SLOT_DEPTH                 # 홈 앞끝 = 바깥 아치 시작
    arch_start = slot_front - Hull.U_INNER_ARCH_DEPTH    # 다리 곧은 구간 끝 = 안쪽 반원 시작
    front_depth = Hull.LENGTH / 2 - slot_front           # 바깥 아치 깊이
    # 크기가 바뀌어도 자리가 따라가도록 선미·아치 기준으로 둔다
    band_x = (arch_start - .07, arch_start)
    cover_x0, cover_x1 = stern + .04, min(Thruster.INTAKE_L_B[0], band_x[0]) - .02
    handle_xs = (slot_front - .07, stern + .2)
    logo_x = slot_front + .75 * front_depth
    scale = min(1.0, Hull.BEAM / 1.2)                     # 손잡이·로고 크기 (A형 폭 1.2 m 기준)

    # 1) 말발굽 몸통
    verts, faces = sweep(outline_pairs(), 0.0, half_h)
    _add_mesh(spec, body, "shell", verts, faces, ORANGE)

    for side, sign in (("l", 1), ("r", -1)):
        y = sign * leg_y
        # 2) 반사띠: 다리 가운데쯤 살짝 굵은 은색 고리
        band = [((x, sign * outer_y), (x, sign * (outer_y - 2 * leg_half))) for x in band_x]
        bv, bf = sweep(band, 0.0, half_h, scale=1.06)
        _add_mesh(spec, body, f"band_{side}", bv, bf, SILVER)

        # 3) 워터젯: 다리 끝 윗면 흡입구 덮개(검정) + 가로 격자, 선미 노즐
        cx, hx = (cover_x0 + cover_x1) / 2, (cover_x1 - cover_x0) / 2
        _box(body, f"jet_cover_{side}", (cx, y, top + .004), (hx, leg_half * .75, .006), BLACK)
        for k, gx in enumerate(np.linspace(cover_x1 - .03, cover_x1 - .03 - .5 * (cover_x1 - cover_x0), 6)):
            _box(body, f"jet_grille_{side}_{k}", (gx, y, top + .011), (.004, leg_half * .55, .003), DARK)
        nozzle_z = Thruster.POS_L_B[2] + .05
        body.add_geom(name=PREFIX + f"nozzle_{side}", type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                      fromto=(stern + .01, y, nozzle_z, stern - .03, y, nozzle_z), size=(.035, 0, 0),
                      rgba=BLACK, **_visual())
        # 4) 손잡이 2개씩: 옆면에서 튀어나온 고리 (앞: 아치 어깨, 뒤: 워터젯 앞)
        for k, hx_center in enumerate(handle_xs):
            out = sign * (outer_y + .055 * scale)
            base = sign * (outer_y - .01)
            for j, dx in enumerate((-.06 * scale, .06 * scale)):
                _capsule(body, f"handle_{side}{k}_post{j}", (hx_center + dx, base, .02),
                         (hx_center + dx, out, .02), .013, HANDLE_ORANGE)
            _capsule(body, f"handle_{side}{k}_bar", (hx_center - .06 * scale, out, .02), (hx_center + .06 * scale, out, .02),
                     .013, HANDLE_ORANGE)

    # 5) 로고 원판: 아치 윗면 (은색 테 + 흰 바탕 + 빨간 U 자리)
    body.add_geom(name=PREFIX + "logo_rim", type=mujoco.mjtGeom.mjGEOM_CYLINDER, pos=(logo_x, 0, top + .003),
                  size=(.07 * scale, .003, 0), rgba=SILVER, **_visual())
    body.add_geom(name=PREFIX + "logo_face", type=mujoco.mjtGeom.mjGEOM_CYLINDER, pos=(logo_x, 0, top + .005),
                  size=(.058 * scale, .002, 0), rgba=WHITE, **_visual())
    _box(body, "logo_mark", (logo_x + .022 * scale, 0, top + .008), (.018 * scale, .016 * scale, .002), RED)

    # 6) 카메라 상자: 회전 팔에 붙여 뒤집히면 같이 돈다. 카메라 렌즈(앞면)보다 뒤에 둬서 시야를 가리지 않음
    if camera_arm is not None:
        cam = np.asarray(config.Sensors.CAMERA_POS_B, float)
        _box(camera_arm, "camera_box", (cam[0] - .04, 0, cam[2] - .005), (.035, .045, .03), DARK)
        _capsule(camera_arm, "camera_mast", (cam[0] - .04, 0, top), (cam[0] - .04, 0, cam[2] - .035), .012, DARK)
