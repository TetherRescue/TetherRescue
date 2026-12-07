"""사람 몸의 자세추정 표준 17점 (COCO keypoints, 담당: 태수, 2026-12-04).

자세추정 모델(COCO 형식)은 사람마다 아래 17점을 이 순서로 쓴다. 왼쪽·오른쪽은 그 사람 자신의 왼쪽·오른쪽이다
(사람 몸 좌표 +y = 왼쪽).
  0 코  1·2 왼·오른 눈  3·4 왼·오른 귀  5·6 어깨  7·8 팔꿈치  9·10 손목  11·12 엉덩이  13·14 무릎  15·16 발목

물리 관절이 아니라 표시점(MuJoCo site)이다. 익수자 물리(한 덩어리 강체 + 부력)는 그대로 두고,
화면에 실제로 보이는 자세를 따라간다.
  익수자(Human)      몸에 붙인다. 발버둥(Struggle) 중에는 그려지는 팔다리 위치로 옮긴다 (Struggle.sync_keypoints).
  물놀이 사람·행인   움직이는 팔다리 mocap 몸체에 붙인다 (add_segment_sites).
2026-12-07: 익수자(Struggle)·물놀이 사람·행인은 MakeHuman 몸(sim.world.mh_body)으로 그리므로 얼굴·관절 점도
  MakeHuman 뼈대 자리다. 발버둥 없는 Human 만 예전 형상(config.Human)으로 그려지고 아래 rest_points_b 를 쓴다.
표시점 이름은 f'{사람 이름}_kp_{점 이름}' (익수자는 'human_kp_left_wrist').
사이트 그룹 SITE_GROUP(5)은 뷰어·카메라 기본 설정에서 안 보인다 → 학습 영상에 점이 찍히지 않는다.
뷰어 왼쪽 메뉴 Rendering → Site groups 에서 5번을 켜면 분홍 점으로 확인할 수 있다.

학습 라벨: label_camera(world, 카메라, 너비, 높이) → 사람마다 COCO 형식 keypoints [x, y, v] × 17.
"""

import math

import numpy as np

from sim import config

NAMES = (
    'nose', 'left_eye', 'right_eye', 'left_ear', 'right_ear',
    'left_shoulder', 'right_shoulder', 'left_elbow', 'right_elbow', 'left_wrist', 'right_wrist',
    'left_hip', 'right_hip', 'left_knee', 'right_knee', 'left_ankle', 'right_ankle',
)
# COCO 뼈대 연결 (0부터 센 번호). COCO 원본은 1부터 센다.
SKELETON = (
    (15, 13), (13, 11), (16, 14), (14, 12), (11, 12), (5, 11), (6, 12), (5, 6), (5, 7), (6, 8),
    (7, 9), (8, 10), (1, 2), (0, 1), (0, 2), (1, 3), (2, 4), (3, 5), (4, 6),
)
LIMB_JOINTS = ('shoulder', 'elbow', 'wrist', 'hip', 'knee', 'ankle')
SITE_GROUP = 5            # 뷰어·카메라 기본 sitegroup(0~2)에 없다
SITE_SIZE = .025          # [m] 그룹 5를 켰을 때 보이는 점 반지름
SITE_RGBA = (1., .1, .8, 1.)
# 얼굴 점 = 머리 중심(config.Human.HEAD_POS_B)에서 떨어진 거리 [m, 길이 비율 s 곱하기 전].
#   human.py 얼굴 형상과 같은 자리: 눈·귀는 그 타원 중심, 코는 코 타원의 앞 끝 근처.
FACE_FROM_HEAD = {
    'nose': (-.005, 0., .125),
    'left_eye': (.024, .036, .091), 'right_eye': (.024, -.036, .091),
    'left_ear': (-.006, .084, .005), 'right_ear': (-.006, -.084, .005),
}


def site_name(person, keypoint):
    return f'{person}_kp_{keypoint}'


def joint_name(side, joint):
    """('l', 'elbow') → 'left_elbow'."""
    return f"{'left' if side == 'l' else 'right'}_{joint}"


def face_points_b(s):
    """얼굴 5점 {이름: 몸 좌표}. s = 길이 비율."""
    head = np.asarray(config.Human.HEAD_POS_B, dtype=float)
    return {name: (head + np.asarray(offset)) * s for name, offset in FACE_FROM_HEAD.items()}


def rest_points_b(s):
    """누운 기준 자세(config.Human 형상)의 17점 {이름: 몸 좌표}. 고정 팔다리 Human 이 이 자리다."""
    cfg = config.Human
    points = face_points_b(s)
    for side in ('l', 'r'):
        S = side.upper()
        arm, leg = getattr(cfg, f'ARM_{S}_FROMTO_B'), getattr(cfg, f'LEG_{S}_FROMTO_B')
        for joint, value in (('shoulder', arm[0]), ('elbow', getattr(cfg, f'ELBOW_{S}_B')), ('wrist', arm[1]),
                             ('hip', leg[0]), ('knee', getattr(cfg, f'KNEE_{S}_B')), ('ankle', leg[1])):
            points[joint_name(side, joint)] = np.asarray(value, dtype=float) * s
    return points


def add_site(body, person, keypoint, pos):
    body.add_site(name=site_name(person, keypoint), pos=np.asarray(pos, dtype=float), size=[SITE_SIZE, 0, 0],
                  rgba=SITE_RGBA, group=SITE_GROUP)


def add_segment_sites(spec, person):
    """bathers.solve 몸체 구조(몸통 `person` + `person_upper_l` 등 SEGMENTS)인 화면용 사람에 17점을 붙인다.

    몸체 원점이 관절이다: 위팔 = 어깨, 아래팔 = 팔꿈치, 허벅지 = 엉덩이, 정강이 = 무릎.
    손목·발목은 아래팔·정강이 끝 (bathers.skeleton 의 lower·shin).
    """
    from sim.world import mh_body
    from sim.world.bathers import skeleton

    sk = skeleton()
    torso = spec.body(person)
    for name, pos in mh_body.skeleton(sk.s).face.items():   # MakeHuman 몸 얼굴 (2026-12-07)
        add_site(torso, person, name, pos)
    for side in ('l', 'r'):
        part = sk.sides[side]
        for segment, joint, pos in (('upper', 'shoulder', (0, 0, 0)), ('lower', 'elbow', (0, 0, 0)),
                                    ('lower', 'wrist', part['lower']), ('thigh', 'hip', (0, 0, 0)),
                                    ('shin', 'knee', (0, 0, 0)), ('shin', 'ankle', part['shin'])):
            add_site(spec.body(f'{person}_{segment}_{side}'), person, joint_name(side, joint), pos)


# ── 읽기 ──────────────────────────────────────────────

def people(model):
    """17점이 모두 있는 사람 이름 목록 (모델에 있는 순서)."""
    import mujoco

    suffix = '_kp_' + NAMES[0]
    found = []
    for i in range(model.nsite):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_SITE, i) or ''
        if name.endswith(suffix):
            person = name[:-len(suffix)]
            if all(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, site_name(person, k)) >= 0 for k in NAMES):
                found.append(person)
    return found


def site_ids(model, person):
    """사람 한 명의 17점 site 번호 (NAMES 순서)."""
    import mujoco

    ids = np.array([mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, site_name(person, k)) for k in NAMES])
    if np.any(ids < 0):
        raise ValueError(f'{person}: 17점 표시점이 없습니다.')
    return ids


def world_points(model, data, person):
    """(17, 3) 월드 좌표. 몸체 위치(data.xpos·xmat)에서 바로 계산한다 → mj_forward 뒤에 부른다.

    data.site_xpos 를 쓰지 않는 이유: 발버둥 팔다리는 화면 시각에 model.site_pos 를 옮기는데,
    site_xpos 는 다음 mj_forward 때에야 따라오기 때문이다.
    """
    ids = site_ids(model, person)
    bodies = model.site_bodyid[ids]
    rotation = data.xmat[bodies].reshape(-1, 3, 3)
    return data.xpos[bodies] + np.einsum('nij,nj->ni', rotation, model.site_pos[ids])


def sync(world):
    """발버둥처럼 표시점을 직접 옮기는 부품의 점을 지금 자세로 맞춘다."""
    for part in world.parts:
        update = getattr(part, 'sync_keypoints', None)
        if update is not None:
            update(world.model, world.data)


def all_world_points(world):
    """{사람 이름: (17, 3) 월드 좌표}. 발버둥 자세까지 반영한다."""
    sync(world)
    return {person: world_points(world.model, world.data, person) for person in people(world.model)}


# ── 카메라 ────────────────────────────────────────────

def camera_pose(model, data, camera, height):
    """MuJoCo 카메라 → (위치, 회전 행렬(열 = 오른쪽·위·뒤), 초점거리 [화소]). camera: 번호 또는 이름."""
    import mujoco

    if isinstance(camera, str):
        camera = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, camera)
    if camera < 0:
        raise ValueError('카메라가 없습니다.')
    focal = (height / 2) / math.tan(math.radians(float(model.cam_fovy[camera])) / 2)
    return data.cam_xpos[camera].copy(), data.cam_xmat[camera].reshape(3, 3).copy(), focal


def project(points, position, rotation, focal, width, height):
    """월드 점 (N, 3) → 화소 좌표 (N, 2) [x 오른쪽, y 아래, 왼쪽 위 화소 모서리가 (0, 0)]와 깊이 (N,) [m].

    rotation 열 = 카메라 오른쪽·위·뒤 (MuJoCo 카메라는 −z 를 본다). 깊이 = 보는 방향 거리 (MuJoCo 깊이 영상과 같은 정의).
    카메라 뒤 점은 깊이가 0 이하이고 화소 좌표는 nan.
    """
    local = (np.asarray(points, dtype=float) - position) @ rotation
    depth = -local[:, 2]
    with np.errstate(divide='ignore', invalid='ignore'):
        u = width / 2 + focal * local[:, 0] / depth
        v = height / 2 - focal * local[:, 1] / depth
    uv = np.column_stack([u, v])
    uv[depth <= 0] = np.nan
    return uv, depth


def visibility(uv, depth, width, height, depth_image=None, tolerance=.08):
    """COCO 보임 값 (N,): 0 화면 밖·카메라 뒤, 1 화면 안이지만 가려짐, 2 보임.

    depth_image (높이, 너비) [m] 를 주면 그 화소에 더 가까운 물체(수면·배·다른 사람)가 있을 때 가려짐(1).
    주지 않으면 화면 안은 모두 2.
    """
    inside = (depth > 0) & np.isfinite(uv).all(axis=1)
    inside &= (uv[:, 0] >= 0) & (uv[:, 0] < width) & (uv[:, 1] >= 0) & (uv[:, 1] < height)
    flags = np.where(inside, 2, 0)
    if depth_image is not None:
        for i in np.nonzero(inside)[0]:
            seen = float(depth_image[int(uv[i, 1]), int(uv[i, 0])])
            if seen < depth[i] - tolerance:
                flags[i] = 1
    return flags


def coco_entry(uv, flags):
    """COCO annotation 의 keypoints·num_keypoints·bbox. v=0 인 점은 COCO 규칙대로 (0, 0, 0)."""
    keypoints = []
    for (x, y), v in zip(uv, flags):
        keypoints += [0., 0., 0] if v == 0 else [round(float(x), 2), round(float(y), 2), int(v)]
    shown = uv[flags > 0]
    if len(shown):
        x0, y0 = shown.min(axis=0)
        x1, y1 = shown.max(axis=0)
        bbox = [round(float(x0), 2), round(float(y0), 2), round(float(x1 - x0), 2), round(float(y1 - y0), 2)]
    else:
        bbox = [0., 0., 0., 0.]
    return dict(keypoints=keypoints, num_keypoints=int(np.count_nonzero(flags)), bbox=bbox)


def label_camera(world, camera, width, height, depth_image=None):
    """MuJoCo 카메라 한 대로 본 사람마다의 COCO 라벨 {사람 이름: coco_entry}. 화면에 한 점도 없는 사람은 뺀다.

    depth_image 는 같은 카메라·크기로 그린 깊이 영상 (mujoco.Renderer 깊이 그리기). 주면 가려진 점을 v=1 로 표시한다.
    주의: 발버둥 팔다리는 화면 장면(user_scn)에만 그려진다. 카메라 영상에도 팔다리가 보이게 하려면
    renderer.update_scene 다음에 Struggle.draw(renderer.scene, model, data) 를 불러야 라벨과 영상이 맞는다.
    """
    position, rotation, focal = camera_pose(world.model, world.data, camera, height)
    labels = {}
    for person, points in all_world_points(world).items():
        uv, depth = project(points, position, rotation, focal, width, height)
        flags = visibility(uv, depth, width, height, depth_image)
        if flags.any():
            labels[person] = coco_entry(uv, flags)
    return labels
