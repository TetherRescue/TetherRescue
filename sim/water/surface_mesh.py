"""파도 수면 표시 (화면 전용): 배를 따라다니는 격자 메시 패치 (담당: 미현).

2026-12-15 water.py 에서 분리. 물리(부력·저항)와 무관한 그리기 계산만 둔다.
water.py 가 이 이름들을 다시 내보내므로 sim.water.water.wave_surface_grid 같은 기존 경로도 그대로 쓴다.
단 값을 바꿔 끼우는(monkeypatch) 쪽은 이 모듈(sim.water.surface_mesh)을 바꿔야 함수에 반영된다.
"""

import numpy as np

from sim import config


# 파도는 부력·흡입구 판정에는 들어가지만, 예전 수면 표시는 평평한 판 하나라 "배만 출렁이고 물은 가만히" 보였다
# (2026-11-23 팀원 피드백). 파도가 있으면 격자 메시를 깔고, 화면 프레임마다 wave_height 로 꼭짓점 높이를 채운다.
#   - 물리에는 영향 없음: 접촉 끔(contype 0), worldbody 고정 geom 이라 질량도 없다.
#   - 바다 전체(수백 m)를 촘촘히 깔면 프레임마다 계산이 무거워서 배 주변 50 m 만 깔고 배를 따라 옮긴다
#     (2026-11-23 측정: 50 m 패치 14 ms/프레임, 바다 전체 240 ms/프레임).
#     옮길 때 격자 간격 단위로 끊어 옮겨야 물결이 미끄러져 보이지 않는다.
#   - 가장자리 FADE 구간에서 파도를 평균 수면으로 줄여, 바깥 평평한 바다와 이어지게 한다.
#   - 넓은 바다(sea_bounds)를 줄 때: 바깥 평평한 바다를 패치 둘레의 띠(액자 틀)로 같은 메시에 넣어 함께 옮긴다.
#     바다 판 한 장 위에 패치를 겹쳐 그리면 반투명 두 겹이 비쳐 "물 위에 물"처럼 보였다 (2026-11-23 실행 확인).
#   - 높이맵(hfield) 대신 메시: 높이맵은 가장자리 옆면 벽을 항상 그려서, 반투명 물 너머로 패치 테두리가 선으로 보였다.
#     메시는 윗면만 그린다. 꼭짓점은 월드 좌표로 계산한 뒤 메시 좌표로 바꿔 넣는다
#     (MuJoCo 가 컴파일 때 메시를 무게중심 기준으로 옮기고 돌리므로, bind 에서 그 변환을 한 번 읽어 둔다).
WAVE_SURFACE_HALF = 25.0                    # 패치 반폭 [m] → 50 m × 50 m
WAVE_SURFACE_STEP = 0.5                     # 격자 간격 [m]. 가장 짧은 기본 파장 2 m 를 4칸으로. 0.25 m 는 메시
                                            # 갱신·업로드·그리기가 프레임당 약 26 ms 라 느렸다 (2026-11-23 측정).
                                            # 성긴 격자로도 물결 음영이 살도록 법선은 파도 식을 미분해 구한다
WAVE_SURFACE_FADE = 5.0                     # 가장자리에서 파도가 0 으로 줄어드는 폭 [m]
WAVE_SURFACE_RGBA = (.06, .32, .45, .6)     # sea_rgba 를 주지 않을 때 패치 색
SEA_RING_CORNERS = 4                        # 바깥 바다 모서리 꼭짓점 수 (남서, 남동, 북동, 북서). 패치 꼭짓점 뒤에 붙는다


def wave_surface_grid():
    """패치 한 변의 칸 중심 좌표 (패치 가운데 기준) [m] 배열."""
    n = int(round(2 * WAVE_SURFACE_HALF / WAVE_SURFACE_STEP)) + 1
    return np.linspace(-WAVE_SURFACE_HALF, WAVE_SURFACE_HALF, n)


def _wave_surface_fade():
    """패치 격자의 줄임 비율 (가운데 1 → 가장자리 0) 과 그 기울기 (∂/∂x, ∂/∂y). 행 = y, 열 = x."""
    axis = wave_surface_grid()
    ax, ay = np.abs(axis)[None, :], np.abs(axis)[:, None]
    edge = WAVE_SURFACE_HALF - np.maximum(ax, ay)
    fade = np.clip(edge / WAVE_SURFACE_FADE, 0.0, 1.0)
    ramp = (edge > 0) & (edge < WAVE_SURFACE_FADE)          # 줄어드는 띠 안에서만 기울기가 있다
    x_side = ax >= ay                                        # 가장 가까운 가장자리가 동·서쪽
    dfade_dx = np.where(ramp & x_side, -np.sign(axis)[None, :] / WAVE_SURFACE_FADE, 0.0)
    dfade_dy = np.where(ramp & ~x_side, -np.sign(axis)[:, None] / WAVE_SURFACE_FADE, 0.0)
    return fade, dfade_dx, dfade_dy


def wave_surface_heights(center_xy, t, waves):
    """패치 격자의 수면 높이 (행 = y, 열 = x) [m]. 가장자리 FADE 구간은 평균 수면 쪽으로 줄인다."""
    from sim.water.water import wave_height   # water 가 이 모듈을 import 하므로 함수 안에서 (순환 import 방지)
    axis = wave_surface_grid()
    gx, gy = np.meshgrid(center_xy[0] + axis, center_xy[1] + axis)   # 행 = y, 열 = x
    fade, _, _ = _wave_surface_fade()
    surface = config.WaterParams.SURFACE_Z
    return surface + fade * (wave_height(gx, gy, t, waves) - surface)


def _sea_ring_sides():
    """바깥 바다 띠를 이루는 네 변: (패치 테두리 꼭짓점 번호 목록, 시작 쪽 모서리, 끝 쪽 모서리).

    모서리 번호는 패치 꼭짓점(n²) 뒤의 0 남서, 1 남동, 2 북동, 3 북서. 테두리는 서→동, 남→북 순서.
    """
    n = len(wave_surface_grid())
    cols, rows = np.arange(n), np.arange(n)
    return ((cols, 0, 1),                      # 남쪽 변 (행 0)
            (rows * n + n - 1, 1, 2),          # 동쪽 변 (열 n−1)
            ((n - 1) * n + cols, 3, 2),        # 북쪽 변 (행 n−1)
            (rows * n, 0, 3))                  # 서쪽 변 (열 0)


def wave_surface_faces(sea_ring=False):
    """격자 메시 삼각형 (꼭짓점 번호 3개씩). 꼭짓점 번호 = 행(y) × 한 변 개수 + 열(x). 위에서 보면 반시계 → 법선이 위.

    sea_ring=True: 패치 둘레의 평평한 바다도 같은 메시에 넣는다. 변마다 테두리 꼭짓점을 바다 모서리 두 개에
    부채꼴로 잇는다 (앞 절반은 시작 모서리, 뒤 절반은 끝 모서리, 가운데 한 장이 두 모서리를 잇는다).
    테두리 꼭짓점을 같이 쓰므로 패치와 바깥 바다 사이에 틈·겹침이 없다.
    """
    n = len(wave_surface_grid())
    a = (np.arange(n - 1)[:, None] * n + np.arange(n - 1)[None, :]).ravel()   # 칸의 남서 꼭짓점
    faces = [np.stack([a, a + 1, a + n, a + 1, a + n + 1, a + n], axis=1).reshape(-1, 3)]
    if sea_ring:
        corner = n * n
        mid = (n - 1) // 2
        # 감김 방향(위에서 반시계)은 패치가 바다 한가운데 있는 모양으로 한 번 정해 둔다
        probe = np.zeros((n * n + SEA_RING_CORNERS, 2))
        axis = wave_surface_grid()
        probe[:n * n] = np.stack(np.meshgrid(axis, axis), axis=-1).reshape(-1, 2)
        probe[corner:] = [(-100, -100), (100, -100), (100, 100), (-100, 100)]
        for edge, start, end in _sea_ring_sides():
            tris = [(corner + start, edge[i], edge[i + 1]) for i in range(mid)]
            tris += [(corner + end, edge[i], edge[i + 1]) for i in range(mid, n - 1)]
            tris.append((corner + start, edge[mid], corner + end))
            tris = np.array(tris)
            p = probe[tris]
            ccw = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]) > 0
            tris[~ccw] = tris[~ccw][:, [0, 2, 1]]
            faces.append(tris)
    return np.concatenate(faces)


def sea_ring_corners(sea_bounds, center_xy):
    """바깥 바다 모서리 4개 (남서, 남동, 북동, 북서) 의 (x, y).

    sea_bounds = (x0, x1, y0, y1). 패치가 바다 밖으로 나가면 그쪽 모서리를 패치 테두리까지 넓힌다
    → 그 변의 띠는 폭 0 이 되어 패치 위로 뒤집혀 겹치지 않는다 (맵의 육지가 패치를 가린다).
    """
    x0, x1, y0, y1 = sea_bounds
    x0 = min(x0, center_xy[0] - WAVE_SURFACE_HALF)
    x1 = max(x1, center_xy[0] + WAVE_SURFACE_HALF)
    y0 = min(y0, center_xy[1] - WAVE_SURFACE_HALF)
    y1 = max(y1, center_xy[1] + WAVE_SURFACE_HALF)
    return np.array([(x0, y0), (x1, y0), (x1, y1), (x0, y1)], dtype=float)


def wave_surface_mesh(center_xy, t, waves, sea_bounds=None):
    """패치 격자 메시의 월드 꼭짓점 (N, 3) 과 꼭짓점 법선 (N, 3).

    높이 = s + f·(h − s) 이므로 기울기 = f·∇h + (h − s)·∇f (s: 평균 수면, f: 가장자리 줄임 비율).
    sea_bounds 를 주면 뒤에 바깥 바다 모서리 4개 (평균 수면 높이, 법선 위) 를 붙인다.
    """
    from sim.water.water import _sea, wave_height, wave_slope   # 순환 import 방지 (wave_surface_heights 참고)
    axis = wave_surface_grid()
    gx, gy = np.meshgrid(center_xy[0] + axis, center_xy[1] + axis)
    fade, dfade_dx, dfade_dy = _wave_surface_fade()
    surface = config.WaterParams.SURFACE_Z
    rise = wave_height(gx, gy, t, waves) - surface
    heights = surface + fade * rise
    if _sea(waves) is not None:
        # 바다(Sea)는 격자 높이 차이로 기울기를 구한다 (같은 0.5 m 간격, 가운데 차분). wave_slope 는 파도를
        # 두 번 더 계산해서, 성분이 많은 불규칙 파도에서 메시 시간이 세 배가 됐다 (my_lab 2026-11-28 과 같은 방법)
        dh_dy, dh_dx = np.gradient(rise, WAVE_SURFACE_STEP)
    else:
        dh_dx, dh_dy = wave_slope(gx, gy, t, waves)
    dz_dx = fade * dh_dx + rise * dfade_dx
    dz_dy = fade * dh_dy + rise * dfade_dy
    normals = np.stack([-dz_dx, -dz_dy, np.ones_like(heights)], axis=-1).reshape(-1, 3)
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    verts = np.stack([gx, gy, heights], axis=-1).reshape(-1, 3)
    if sea_bounds is not None:
        corners = sea_ring_corners(sea_bounds, center_xy)
        verts = np.vstack([verts, np.column_stack([corners, np.full(len(corners), surface)])])
        normals = np.vstack([normals, np.tile([0.0, 0.0, 1.0], (len(corners), 1))])
    return verts, normals
