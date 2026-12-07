"""MakeHuman 사람 몸 (화면 전용 skin, 담당: 태수, 2026-12-07).

모든 사람(익수자·물놀이 사람·항로 수영자·해변 발견자)의 겉모습을 MakeHuman 몸 메시로 그린다.
자료: sim/world/assets/makehuman_bodies.npz (tools/makehuman/convert.py 가 만든다, MakeHuman 자산 CC0).

뼈대 (화면용): 몸통 + 팔다리 8토막 (bathers.SEGMENTS 와 같다). 토막 몸체의 원점이 관절이다.
  관절 자리는 MakeHuman 남성 몸의 비율을 쓴다. 키(config.Human.REFERENCE_HEIGHT × s)와 머리끝 높이는
  예전 사람 모양(config.Human)과 같게 맞췄다 → 발바닥 높이도 거의 같다 (예전 −0.97 m, 지금 약 −0.98 m).
  예전 형상은 물리용 근사라 몸통이 길고 다리가 짧았다 (엉덩이~어깨 0.70 m, MakeHuman 0.46 m).
  쉬는 자세(모든 토막 회전 0)의 팔다리 방향은 예전과 같다 (팔을 옆으로 거의 수평, 다리는 아래로).
익수자 물리(부력·접촉·잡기 점)는 config.Human 형상 그대로다. 이 모듈은 그리기와 자세추정 17점만 바꾼다.

skin 은 부위·색마다 따로 만든다 (MuJoCo skin 은 색 하나). 이름 f'{사람}_skin_{부위}_{번호}',
부위 = head·torso·arm_l·arm_r·hand_l·hand_r·leg_l·leg_r (사람 카메라 검출이 부위를 이름으로 안다).
"""

import functools
import math
import os

import numpy as np

from sim import config

ASSET = os.path.join(os.path.dirname(__file__), 'assets', 'makehuman_bodies.npz')
REFERENCE = 'male'          # 뼈대 비율을 가져오는 몸
BONES = ('torso', 'upper_l', 'lower_l', 'thigh_l', 'shin_l', 'upper_r', 'lower_r', 'thigh_r', 'shin_r')
# 토막: (이름, 시작 관절, 끝 관절, MakeHuman 시작 관절, MakeHuman 끝 관절)
LIMBS = (('upper', 'shoulder', 'elbow', 'shoulder', 'elbow'), ('lower', 'elbow', 'wrist', 'elbow', 'hand'),
         ('thigh', 'hip', 'knee', 'upper-leg', 'knee'), ('shin', 'knee', 'ankle', 'knee', 'ankle'))
REGIONS = ('head', 'hair', 'chest', 'pelvis', 'upper_arm', 'forearm', 'hand', 'thigh', 'shin', 'foot')
# 부위 (사람 카메라 검출용): 색 영역 → 부위. 팔다리는 쪽(_l, _r)이 붙는다.
PART_OF = {'head': 'head', 'hair': 'head', 'chest': 'torso', 'pelvis': 'torso', 'upper_arm': 'arm',
           'forearm': 'arm', 'hand': 'hand', 'thigh': 'leg', 'shin': 'leg', 'foot': 'leg'}
MIN_WEIGHT = .02            # 이보다 작은 뼈 가중치는 버린다 (skin 계산량)

SKIN = (.72, .48, .32, 1)
HAIR = (.07, .05, .035, 1)
EYE = (.05, .04, .035, 1)
EYE_RADIUS = .0115          # [m] 눈알 반지름 (길이 비율 s 곱하기 전). MakeHuman 몸에는 눈알이 없다


@functools.lru_cache(maxsize=None)
def _asset():
    with np.load(ASSET) as data:
        return {key: data[key] for key in data.files}


def variants():
    return tuple(str(v) for v in _asset()['variants'])


def _side_sign(side):
    """config 의 l·r 이 몸 좌표 y 어느 쪽인지 (+1 / −1)."""
    return 1.0 if float(getattr(config.Human, f'ARM_{side.upper()}_FROMTO_B')[0][1]) > 0 else -1.0


def _mh_tag(side):
    """config 쪽(l·r) → 같은 y 쪽의 MakeHuman 관절 접두사 ('l' 또는 'r')."""
    mh_left = 1.0 if str(_asset()['left_sign']) == '+' else -1.0
    return 'l' if _side_sign(side) == mh_left else 'r'


def _column(seg, side):
    """converter SEGMENTS 의 열 이름 ('upper+' 등)."""
    return seg + ('+' if _side_sign(side) > 0 else '-')


def _joints(variant):
    data = _asset()
    return {key.rsplit('/', 1)[1]: data[key].astype(float) for key in data if key.startswith(f'{variant}/joint/')}


def _placement(variant, s):
    """MakeHuman 몸 좌표 → 시뮬레이터 몸 좌표 (배율, 평행 이동). 키와 머리끝 높이를 예전 사람과 같게."""
    data = _asset()
    top, sole = float(data[f'{variant}/top']), float(data[f'{variant}/sole'])
    scale = float(config.Human.REFERENCE_HEIGHT) * s / (top - sole)
    head_top = (float(config.Human.HEAD_POS_B[0]) + float(config.Human.HEAD_RADII[0])) * s
    return scale, np.array([head_top - top * scale, 0., 0.])


def _rest_dir(seg, side):
    """쉬는 자세 토막 방향 (몸 좌표 단위 벡터) = 예전 config.Human 형상의 방향."""
    cfg, S = config.Human, side.upper()
    arm, leg = getattr(cfg, f'ARM_{S}_FROMTO_B'), getattr(cfg, f'LEG_{S}_FROMTO_B')
    elbow, knee = getattr(cfg, f'ELBOW_{S}_B'), getattr(cfg, f'KNEE_{S}_B')
    start, end = {'upper': (arm[0], elbow), 'lower': (elbow, arm[1]),
                  'thigh': (leg[0], knee), 'shin': (knee, leg[1])}[seg]
    d = np.asarray(end, float) - np.asarray(start, float)
    return d / np.linalg.norm(d)


class Skeleton:
    """화면용 뼈대 (쉬는 자세, 몸 좌표 [m]). s = 길이 비율 (config.Human 크기)."""

    def __init__(self, s=1.0):
        self.s = float(s)
        scale, shift = _placement(REFERENCE, self.s)
        mh = _joints(REFERENCE)

        def place(p):
            return np.asarray(p, float) * scale + shift

        self.joints = {}
        self.lengths = {}
        for side in ('l', 'r'):
            tag = _mh_tag(side)
            for seg, start, end, mh_start, mh_end in LIMBS:
                if start in ('shoulder', 'hip'):
                    self.joints[f'{start}_{side}'] = place(mh[f'{tag}-{mh_start}'])
                length = float(np.linalg.norm(mh[f'{tag}-{mh_end}'] - mh[f'{tag}-{mh_start}'])) * scale
                self.lengths[f'{seg}_{side}'] = length
                self.joints[f'{end}_{side}'] = self.joints[f'{start}_{side}'] + length * _rest_dir(seg, side)
        self.sole = float(_asset()[f'{REFERENCE}/sole']) * scale + shift[0]   # 발바닥 높이 (몸 좌표 x)
        self.head = np.asarray(config.Human.HEAD_POS_B, float) * self.s  # 머리 중심은 예전과 같은 자리
        eyes = {side: place(mh[f'{_mh_tag(side)}-eye']) for side in ('l', 'r')}
        ears = {side: place(mh['ear+' if _side_sign(side) > 0 else 'ear-']) for side in ('l', 'r')}
        # 자세추정 얼굴 5점 (COCO). 눈 = 눈알 앞면, 귀 = 귀 바깥, 코 = 코끝
        front = np.array([0., 0., EYE_RADIUS * self.s])
        self.face = {'nose': place(mh['nose']),
                     'left_eye': eyes['l'] + front, 'right_eye': eyes['r'] + front,
                     'left_ear': ears['l'], 'right_ear': ears['r']}
        self.eyes = eyes

    def bind(self, bone):
        """bone 의 쉬는 자세 몸체 원점 (몸 좌표). 회전은 모두 0 (단위 사원수)."""
        if bone == 'torso':
            return np.zeros(3)
        seg, side = bone.split('_')
        start = {seg: start for seg, start, *_ in LIMBS}[seg]
        return self.joints[f'{start}_{side}']

    def segment(self, seg, side):
        """(시작 관절, 끝 관절) 몸 좌표."""
        start, end = next((a, b) for name, a, b, *_ in LIMBS if name == seg)
        return self.joints[f'{start}_{side}'], self.joints[f'{end}_{side}']


@functools.lru_cache(maxsize=None)
def skeleton(s=1.0):
    return Skeleton(round(float(s), 6))


def _align(a, b):
    """단위 벡터 a 를 b 로 돌리는 가장 작은 회전 행렬."""
    v, c = np.cross(a, b), float(np.dot(a, b))
    if c < -1 + 1e-9:
        axis = np.cross(a, [1., 0., 0.])
        if np.linalg.norm(axis) < 1e-6:
            axis = np.cross(a, [0., 1., 0.])
        axis /= np.linalg.norm(axis)
        return 2 * np.outer(axis, axis) - np.eye(3)
    k = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + k + k @ k / (1 + c)


class Mesh:
    """쉬는 자세 뼈대에 맞춘 몸 메시 (몸 좌표). weights 열 순서 = BONES."""

    def __init__(self, variant, s, g, lod):
        data = _asset()
        sk = skeleton(s)
        verts, mh = data[f'{lod}/{variant}/verts'].astype(float), _joints(variant)
        scale, shift = _placement(variant, s)
        k = g / s                                   # 굵기 비율 (몸통·팔다리만, 머리는 길이 비율만)
        placed = verts * scale + shift
        joints = {key: p * scale + shift for key, p in mh.items()}
        cols = ('torso', 'head', 'upper+', 'lower+', 'thigh+', 'shin+', 'upper-', 'lower-', 'thigh-', 'shin-')
        w = data[f'{lod}/weights'].astype(float)
        moved = np.zeros((len(cols),) + placed.shape)
        moved[cols.index('torso')] = placed * [1., k, k]
        moved[cols.index('head')] = placed
        for side in ('l', 'r'):
            tag = _mh_tag(side)
            for seg, _start, _end, mh_start, mh_end in LIMBS:
                a, b = joints[f'{tag}-{mh_start}'], joints[f'{tag}-{mh_end}']
                A, B = sk.segment(seg, side)
                u = (b - a) / np.linalg.norm(b - a)
                length, target = float(np.linalg.norm(b - a)), float(np.linalg.norm(B - A))
                d = placed - a
                t = d @ u
                perp = d - np.outer(t, u)
                t2 = np.where(t <= length, t * target / length, target + (t - length))
                local = np.outer(t2, u) + k * perp
                moved[cols.index(_column(seg, side))] = A + local @ _align(u, (B - A) / target).T
        self.verts = np.einsum('bn,bnj->nj', w.T, moved)
        self.faces = data[f'{lod}/faces'].astype(np.int32)
        # 뼈 가중치 (머리는 몸통 뼈에 붙는다)
        bw = np.zeros((len(placed), len(BONES)))
        bw[:, 0] = w[:, cols.index('torso')] + w[:, cols.index('head')]
        for side in ('l', 'r'):
            for seg, *_ in LIMBS:
                bw[:, BONES.index(f'{seg}_{side}')] = w[:, cols.index(_column(seg, side))]
        bw[bw < MIN_WEIGHT] = 0.
        bw /= bw.sum(axis=1, keepdims=True)
        self.weights = bw
        self.eyes = {side: (joints[f'{_mh_tag(side)}-eye'], EYE_RADIUS * s) for side in ('l', 'r')}
        self.regions, self.sides = self._regions(w, cols, joints, sk, s)

    def _regions(self, w, cols, joints, sk, s):
        """삼각형마다 (색 영역 번호, 쪽 'l'·'r'·''). 꼭짓점이 아니라 삼각형 가운데로 나눠 경계가 덜 들쭉날쭉하다."""
        f = self.faces
        center = self.verts[f].mean(axis=1)
        dominant = np.array(cols)[w[f].sum(axis=1).argmax(axis=1)]
        eye = (joints['l-eye'] + joints['r-eye']) / 2
        rx, rz = (center[:, 0] - eye[0]) / s, (center[:, 2] - eye[2]) / s
        # 머리카락: 이마 위 + 뒤통수 (귀 뒤). 짧은 머리 가정 [화면용 값]
        hair = (rx > .035) | ((rx > -.06) & (rz < -.1)) | ((rx > 0.) & (rz < -.05))
        shoulder_x = (sk.joints['shoulder_l'][0] + sk.joints['shoulder_r'][0]) / 2
        hip_x = (sk.joints['hip_l'][0] + sk.joints['hip_r'][0]) / 2
        waist_x = hip_x + .4 * (shoulder_x - hip_x)
        neck_x = shoulder_x + .045 * s
        label = np.empty(len(f), dtype=object)
        side = np.full(len(f), '', dtype=object)
        for i, d in enumerate(dominant):
            if d == 'head':
                label[i] = 'hair' if hair[i] else 'head'
            elif d == 'torso':
                x = center[i, 0]
                label[i] = 'head' if x > neck_x else ('chest' if x > waist_x else 'pelvis')
            else:
                seg, sign = d[:-1], d[-1]
                sd = 'l' if (1.0 if sign == '+' else -1.0) == _side_sign('l') else 'r'
                side[i] = sd
                start, end = sk.segment(seg, sd)
                along = float(np.dot(center[i] - start, (end - start) / np.linalg.norm(end - start)))
                beyond = along > float(np.linalg.norm(end - start)) - .01 * s
                label[i] = {'upper': 'upper_arm', 'lower': 'hand' if beyond else 'forearm', 'thigh': 'thigh',
                            'shin': 'foot' if beyond else 'shin'}[seg]
        return np.array([REGIONS.index(x) for x in label]), side


@functools.lru_cache(maxsize=None)
def mesh(variant, s=1.0, g=1.0, lod='high'):
    """lod: 'high' 가까이 보는 사람 (익수자), 'low' 멀리 보는 사람 (물놀이·행인). tools/makehuman/convert.py LODS."""
    return Mesh(variant, round(float(s), 6), round(float(g), 6), lod)


def palette(top=None, bottom=None, *, skin=SKIN, hair=HAIR, shoes=None, legs='full', sleeves=True):
    """색 영역 → rgba. top 상의(None = 맨몸), bottom 하의, legs 'full' 긴 바지 / 'short' 반바지·수영복.
    sleeves=False 면 위팔도 맨살. shoes=None 이면 맨발."""
    skin = tuple(skin)
    top = skin if top is None else tuple(top)
    bottom = skin if bottom is None else tuple(bottom)
    return {'head': skin, 'hair': tuple(hair), 'chest': top, 'pelvis': bottom,
            'upper_arm': top if sleeves else skin, 'forearm': skin, 'hand': skin,
            'thigh': bottom, 'shin': bottom if legs == 'full' else skin,
            'foot': skin if shoes is None else tuple(shoes)}


def add_person(spec, name, bones, colors, *, variant=REFERENCE, s=1.0, g=1.0, lod='high', eyes_on=None):
    """사람 한 명의 skin 들과 눈알을 만든다. 반환: 만든 skin 이름 목록.

    bones: BONES → 몸체 이름. 몸체는 쉬는 자세에서 skeleton(s).bind(뼈) 자리·회전 0 이어야 한다
           (bathers.solve 몸체, 또는 Struggle 이 옮기는 mocap 몸체).
    colors: palette() 결과. eyes_on: 눈알을 붙일 몸체 (기본 = 몸통 뼈).
    """
    import mujoco

    m = mesh(variant, s, g, lod)
    sk = skeleton(s)
    names = []
    groups = {}
    for f, (region, side) in enumerate(zip(m.regions, m.sides)):
        part = PART_OF[REGIONS[region]]
        if part in ('arm', 'hand', 'leg'):
            part = f'{part}_{side or "l"}'
        color = tuple(colors[REGIONS[region]])
        groups.setdefault((part, color), []).append(f)
    for k, ((part, color), faces) in enumerate(sorted(groups.items(), key=lambda item: (item[0][0], item[0][1]))):
        tri = m.faces[faces]
        used, local = np.unique(tri, return_inverse=True)
        skin = spec.add_skin()
        skin.name = f'{name}_skin_{part}_{k}'
        skin.vert = m.verts[used].ravel().tolist()
        skin.face = local.reshape(-1).astype(int).tolist()
        skin.rgba = list(color)
        skin.group = int(config.Groups.VISUAL)
        bodyname, bindpos, bindquat, vertid, vertweight = [], [], [], [], []
        for b, bone in enumerate(BONES):
            weight = m.weights[used, b]
            nz = np.nonzero(weight > 0)[0]
            if not len(nz):
                continue
            bodyname.append(bones[bone])
            bindpos += list(sk.bind(bone))
            bindquat += [1., 0., 0., 0.]
            vertid.append(nz.astype(int).tolist())
            vertweight.append(weight[nz].tolist())
        skin.bodyname, skin.bindpos, skin.bindquat = bodyname, bindpos, bindquat
        skin.vertid, skin.vertweight = vertid, vertweight
        names.append(skin.name)
    torso = spec.body(eyes_on or bones['torso'])
    for side, (center, radius) in m.eyes.items():
        torso.add_geom(name=f'{name}_mh_eye_{side}', type=mujoco.mjtGeom.mjGEOM_SPHERE, pos=center,
                       size=(radius, 0, 0), rgba=EYE, group=config.Groups.VISUAL, contype=0, conaffinity=0, mass=0.)
    return names


def segment_frame(start, end, seg, side, body_rotation):
    """그려진 토막 (시작점, 끝점) → 몸체 (위치, 사원수). 쉬는 방향에서 가장 작은 회전으로 돌린다.

    body_rotation: 사람 몸통 회전 행렬 (점들의 좌표 ← 몸). 쉬는 자세 토막 회전 = 몸통 회전.
    점이 몸 좌표면 단위 행렬을 준다 (Struggle: 사람 몸체의 자식 몸체).
    """
    d = np.asarray(end, float) - np.asarray(start, float)
    n = float(np.linalg.norm(d))
    rest = body_rotation @ _rest_dir(seg, side)
    rotation = _align(rest, d / n) @ body_rotation if n > 1e-9 else body_rotation
    import mujoco

    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, rotation.ravel())
    return np.asarray(start, float), quat


def body_size():
    """config.Human.SIZE 의 (길이 비율 s, 굵기 비율 g)."""
    from sim.world.human import Human
    _h, _m, s, g = Human._size_scales(config.Human.SIZE)
    return s, g
