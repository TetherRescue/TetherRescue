"""MakeHuman 몸 메시를 시뮬레이터용 npz 로 바꾼다 (담당: 태수, 2026-12-07).

MakeHuman 1.x 저장소(makehumancommunity/makehuman)의 자료만 쓴다. 자산 라이선스는 CC0 (LICENSE.ASSETS.md).
  data/3dobjs/base.obj               기본 몸 (데시미터, +Y 위, +Z 얼굴 쪽)
  data/rigs/default.mhskel·_weights  뼈대 163개와 꼭짓점 가중치
  data/targets/macrodetails/*.target 성별·인종·체중 모양 (기본 몸 + 가중합)

결과 (sim/world/assets/makehuman_bodies.npz) 는 사람 몸 좌표다: +x 머리, +z 얼굴, +y = z × x, 단위 m.
뼈 163개는 시뮬레이터 사람 뼈대 12토막(몸통·머리·팔다리 8·손가락 2)으로 묶는다. 실제 치수 맞추기(리타깃)는
실행할 때 sim/world/mh_body.py 가 한다 (사람 크기 small·medium·large 마다 다르므로).

쓰는 법 (한 번만, 결과 npz 는 저장소에 있다):
    git clone --depth 1 --filter=blob:none --sparse https://github.com/makehumancommunity/makehuman.git mh
    (cd mh && git sparse-checkout set makehuman/data/3dobjs makehuman/data/rigs makehuman/data/targets/macrodetails)
    python -m tools.makehuman.convert mh/makehuman/data
"""

import argparse
import json
import os

import numpy as np

# 해상도 (묶음 크기 [m]): 머리(얼굴)는 작게, 아래팔(손 포함)·정강이(발 포함)는 중간, 나머지는 크게.
#   high = 가까이 보는 익수자 (약 2,800개), low = 멀리 보는 물놀이 사람·행인 (약 1,200개).
#   2026-12-07 측정 (하나개, 640×480, CPU 렌더링): 모두 high 면 사람 skin 때문에 한 번 그리는 시간 +17 ms
LODS = {
    'high': {'head': .012, 'lower+': .02, 'lower-': .02, 'shin+': .024, 'shin-': .024, 'finger+': .01, 'finger-': .01,
             'default': .034},
    'low': {'head': .02, 'lower+': .032, 'lower-': .032, 'shin+': .036, 'shin-': .036, 'finger+': .032, 'finger-': .032,
            'default': .05},
}
OUT = os.path.join(os.path.dirname(__file__), '..', '..', 'sim', 'world', 'assets', 'makehuman_bodies.npz')

# 시뮬레이터 뼈대 토막. '+'·'-' 는 몸 좌표 y 부호 (어느 쪽이 config 의 l 인지는 mh_body 가 정한다).
#   finger: 검지~새끼 네 손가락 (2026-12-22 가영: 잡은 손을 쥐게 함께 굽힌다). 엄지(finger1)·손바닥은 아래팔에 남는다.
#   열을 끝에 붙여 예전 열 번호는 그대로다.
SEGMENTS = ('torso', 'head', 'upper+', 'lower+', 'thigh+', 'shin+', 'upper-', 'lower-', 'thigh-', 'shin-',
            'finger+', 'finger-')
# 손가락 관절 (리그 뼈 머리·꼬리 평균): knuckle = 네 손가락 첫 마디 시작, fingertip = 마지막 마디 끝
FINGER_JOINTS = {'knuckle': [f'finger{k}-1.{{side}}____head' for k in range(2, 6)],
                 'fingertip': [f'finger{k}-3.{{side}}____tail' for k in range(2, 6)]}

# 몸 종류: (이름, 성별, 인종 가중치(asian, caucasian, african), 체중 대상과 그 가중치)
#   하나개(한국 해변)라 아시아 비중을 크게 둔다. 체중: universal-{성별}-young-averagemuscle-{min|max}weight.
VARIANTS = (
    ('male', 'male', (.8, .1, .1), None, 0.),
    ('male_heavy', 'male', (.7, .2, .1), 'maxweight', .6),
    ('male_slim', 'male', (.8, .1, .1), 'minweight', .6),
    ('female', 'female', (.8, .1, .1), None, 0.),
    ('female_heavy', 'female', (.7, .2, .1), 'maxweight', .5),
    ('female_slim', 'female', (.8, .1, .1), 'minweight', .6),
)

# 얼굴 부위 뼈 (머리 토막). 나머지 몸통 뼈는 몸통 토막.
HEAD_PREFIXES = ('head', 'jaw', 'eye', 'levator', 'oris', 'orbicularis', 'temporalis', 'risorius', 'special',
                 'tongue', 'neck03')


def _segment_of(bone):
    side = ''
    if bone.endswith('.L') or bone.endswith('.R'):
        side = bone[-1]
    base = bone.split('.')[0]
    if base.startswith('upperarm'):
        return 'upper', side
    if base.startswith('finger') and not base.startswith('finger1'):
        return 'finger', side
    if base.startswith(('lowerarm', 'wrist', 'finger', 'metacarpal', 'thumb')):
        return 'lower', side
    if base.startswith('upperleg'):
        return 'thigh', side
    if base.startswith(('lowerleg', 'foot', 'toe')):
        return 'shin', side
    if base.startswith(HEAD_PREFIXES):
        return 'head', ''
    return 'torso', ''


def read_obj(path):
    verts, faces, groups = [], [], []
    group = None
    with open(path) as f:
        for line in f:
            if line.startswith('v '):
                verts.append([float(v) for v in line.split()[1:4]])
            elif line.startswith('g '):
                group = line.split()[1]
            elif line.startswith('f '):
                faces.append([int(token.split('/')[0]) - 1 for token in line.split()[1:]])
                groups.append(group)
    return np.array(verts), faces, groups


def read_target(path, count):
    delta = np.zeros((count, 3))
    with open(path) as f:
        for line in f:
            if line.startswith('#') or not line.strip():
                continue
            index, *xyz = line.split()
            delta[int(index)] = [float(v) for v in xyz]
    return delta


def shaped(data, base, gender, ethnic, weight_target, weight_amount):
    macro = os.path.join(data, 'targets', 'macrodetails')
    verts = base.copy()
    for race, amount in zip(('asian', 'caucasian', 'african'), ethnic):
        verts += amount * read_target(os.path.join(macro, f'{race}-{gender}-young.target'), len(base))
    if weight_target:
        name = f'universal-{gender}-young-averagemuscle-{weight_target}.target'
        verts += weight_amount * read_target(os.path.join(macro, name), len(base))
    return verts


def decimate(verts, weights, tris, cells):
    """꼭짓점 묶기(vertex clustering)로 꼭짓점 수를 줄인다 → (묶음 번호 (N,), 새 삼각형).

    MuJoCo skin 은 그릴 때마다 꼭짓점을 CPU 에서 옮기고 GPU 로 다시 올린다. 2026-12-07 측정 (320×240, 사람 30명):
    13,380개면 한 번 그리는 데 60 ms, 3,000개면 12 ms, 1,500개면 6 ms → 사람당 약 2,000개로 줄인다.
    묶음 크기는 토막마다 다르다 (cells: 머리·손·발은 작게). 다른 토막끼리는 묶지 않는다 (팔과 몸통이 붙지 않게).
    """
    dominant = weights.argmax(axis=1)
    size = np.array([cells.get(SEGMENTS[d], cells['default']) for d in dominant])
    cell = np.floor(verts / size[:, None]).astype(np.int64)
    keys = np.column_stack([(size * 1e4).astype(np.int64), cell])
    _, cluster = np.unique(keys, axis=0, return_inverse=True)
    cluster = cluster.ravel()
    t = cluster[tris]
    keep = (t[:, 0] != t[:, 1]) & (t[:, 1] != t[:, 2]) & (t[:, 0] != t[:, 2])
    t = t[keep]
    _, first = np.unique(np.sort(t, axis=1), axis=0, return_index=True)
    return cluster, t[np.sort(first)].astype(np.int32)


def to_body_frame(points):
    """MakeHuman (X, Y 위, Z 얼굴 쪽, 데시미터) → 몸 좌표 (+x 머리, +y = z × x, +z 얼굴, m). 회전만 (거울상 아님)."""
    p = np.asarray(points) * .1
    return np.stack([p[..., 1], -p[..., 0], p[..., 2]], axis=-1)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('data', help='MakeHuman 저장소의 makehuman/data 폴더')
    parser.add_argument('--out', default=OUT)
    args = parser.parse_args()

    base, faces, groups = read_obj(os.path.join(args.data, '3dobjs', 'base.obj'))
    # 몸 겉면만 남긴다 (helper-* 는 옷 맞춤용, joint-* 는 관절 위치용 상자)
    body_faces = [f for f, g in zip(faces, groups) if g == 'body']
    used = np.unique(np.concatenate(body_faces))
    remap = -np.ones(len(base), dtype=np.int64)
    remap[used] = np.arange(len(used))
    tris = []
    for f in body_faces:
        idx = remap[f]
        tris += [(idx[0], idx[k], idx[k + 1]) for k in range(1, len(idx) - 1)]
    tris = np.array(tris, dtype=np.int32)

    skel = json.load(open(os.path.join(args.data, 'rigs', 'default.mhskel')))
    mhw = json.load(open(os.path.join(args.data, 'rigs', skel['weights_file'])))['weights']

    joint_groups = {}
    for f, g in zip(faces, groups):
        if g and g.startswith('joint-'):
            joint_groups.setdefault(g[len('joint-'):], set()).update(f)

    bodies = {}
    for name, gender, ethnic, weight_target, weight_amount in VARIANTS:
        full = shaped(args.data, base, gender, ethnic, weight_target, weight_amount)
        joints = {key: to_body_frame(full[sorted(ids)].mean(axis=0)) for key, ids in joint_groups.items()}
        for key, names in FINGER_JOINTS.items():
            for tag, side in (('l', 'L'), ('r', 'R')):
                ids = sorted({i for n in names for i in skel['joints'][n.format(side=side)]})
                joints[f'{tag}-{key}'] = to_body_frame(full[ids].mean(axis=0))
        bodies[name] = to_body_frame(full[used]), joints

    # MakeHuman 의 .L 이 몸 좌표 y 어느 쪽인지 (회전만 했으므로 거울상 아님)
    left_sign = '+' if bodies[VARIANTS[0][0]][1]['l-shoulder'][1] > 0 else '-'
    right_sign = '-' if left_sign == '+' else '+'
    weights = np.zeros((len(used), len(SEGMENTS)))
    for bone, pairs in mhw.items():
        seg, side = _segment_of(bone)
        if side:
            seg += left_sign if side == 'L' else right_sign
        col = SEGMENTS.index(seg)
        for vid, w in pairs:
            if remap[vid] >= 0:
                weights[remap[vid], col] += w
    total = weights.sum(axis=1, keepdims=True)
    weights = np.where(total > 0, weights / np.maximum(total, 1e-9), np.eye(len(SEGMENTS))[0])

    out = {'variants': np.array([v[0] for v in VARIANTS]), 'left_sign': np.array(left_sign),
           'lods': np.array(list(LODS))}
    report = []
    # 꼭짓점 줄이기: 묶음은 첫 몸(male)으로 정하고 모든 몸에 같게 쓴다 (삼각형·가중치를 같이 쓰려고)
    for lod, cells in LODS.items():
        cluster, small = decimate(bodies[VARIANTS[0][0]][0], weights, tris, cells)
        count = np.bincount(cluster).astype(float)[:, None]

        def pooled(values, cluster=cluster, count=count):
            return np.stack([np.bincount(cluster, weights=values[:, k]) for k in range(values.shape[1])], 1) / count

        out[f'{lod}/faces'] = small
        out[f'{lod}/weights'] = pooled(weights).astype(np.float32)
        for name, (verts, _joints) in bodies.items():
            out[f'{lod}/{name}/verts'] = pooled(verts).astype(np.float32)
        report.append(f'{lod} 꼭짓점 {int(cluster.max()) + 1}·삼각형 {len(small)}')
    for name, (verts, joints) in bodies.items():
        for key in ('l-shoulder', 'l-elbow', 'l-hand', 'l-upper-leg', 'l-knee', 'l-ankle', 'l-eye',
                    'r-shoulder', 'r-elbow', 'r-hand', 'r-upper-leg', 'r-knee', 'r-ankle', 'r-eye',
                    'head', 'head-2', 'neck', 'pelvis', 'ground', 'mouth',
                    'l-knuckle', 'l-fingertip', 'r-knuckle', 'r-fingertip'):
            out[f'{name}/joint/{key}'] = joints[key].astype(np.float32)
        out[f'{name}/top'] = np.float32(verts[:, 0].max())     # 원래 메시의 머리끝·발바닥 (몸 좌표 x)
        out[f'{name}/sole'] = np.float32(verts[:, 0].min())
        # 얼굴 표시점용: 코끝 = 머리 토막에서 가장 앞(+z) 꼭짓점, 귀 = 눈 높이 근처에서 가장 옆 꼭짓점
        head = weights.argmax(axis=1) == SEGMENTS.index('head')
        eye_x = (joints['l-eye'][0] + joints['r-eye'][0]) / 2
        out[f'{name}/joint/nose'] = verts[head][verts[head][:, 2].argmax()].astype(np.float32)
        band = head & (np.abs(verts[:, 0] - eye_x + .02) < .025)
        for tag, sign in (('ear+', 1), ('ear-', -1)):
            out[f'{name}/joint/{tag}'] = verts[band][(sign * verts[band][:, 1]).argmax()].astype(np.float32)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    np.savez_compressed(args.out, **out)
    print(f'{args.out}: 원래 꼭짓점 {len(used)}·삼각형 {len(tris)} → {", ".join(report)}, '
          f'몸 {len(VARIANTS)}종, MakeHuman .L = y{left_sign}')


if __name__ == '__main__':
    main()
