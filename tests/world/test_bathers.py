"""하나개 물놀이 사람들의 자세 계산과 화면 갱신을 검사한다."""
import math

import numpy as np
import pytest

mujoco = pytest.importorskip('mujoco')

from sim import config
from sim.world.bathers import (
    BEACH_KINDS, LAYOUT, SEGMENTS, Bathers, Motions, prone, skeleton, solve, supine, upright,
)
from sim.world.coast_map import SHORE_X, build_hanagae_world, sand_height
from sim.world.human import lying_quat, upright_quat
from sim.world.world import advance_world

SURFACE = config.WaterParams.SURFACE_Z
STANDING = ('splash', 'wave', 'ball', 'jump', 'wade')
SWIMMING = ('crawl', 'breast', 'float')
TIMES = np.linspace(0.0, 24.0, 241)


def _calm(x, y, t):
    return SURFACE


def _same_rotation(a, b):
    return abs(abs(float(np.dot(a, b))) - 1.0) < 1e-9


def test_root_rotations_match_the_shared_human_helpers():
    for facing in (0.0, .7, math.pi, -2.0):
        assert _same_rotation(upright(facing, .3), upright_quat(facing, -.3))
        # lean>0이면 얼굴이 아래를 보도록 숙인다
        face = np.zeros(3)
        mujoco.mju_rotVecQuat(face, np.array([0.0, 0, 1]), np.array(upright(facing, .3)))
        assert face[2] < -.25
        assert _same_rotation(supine(facing), lying_quat(facing))
    # 엎드리면 얼굴(+z)이 물 아래, 머리(+x)는 heading 쪽
    face = np.zeros(3)
    mujoco.mju_rotVecQuat(face, np.array([0.0, 0, 1]), np.array(prone(.5)))
    assert face[2] == pytest.approx(-1.0)
    head = np.zeros(3)
    mujoco.mju_rotVecQuat(head, np.array([1.0, 0, 0]), np.array(prone(.5, math.pi / 2)))
    assert head[2] == pytest.approx(-1.0)


def test_rest_pose_puts_limbs_on_the_makehuman_skeleton():
    from sim.world import mh_body

    sk = skeleton()
    rest = dict(pos=(1.0, 2.0, 3.0), quat=upright(.4),
                arms={side: (*(np.array(sk.sides[side]['upper_dir']) * [1, sk.sides[side]['sign'], 1]), 0.0)
                      for side in 'lr'},
                legs={side: (*(np.array(sk.sides[side]['thigh_dir']) * [-1, sk.sides[side]['sign'], 1]), 0.0)
                      for side in 'lr'})
    segments, hands = solve(rest)
    root_q = np.array(rest['quat'])
    for (pos, quat), name in zip(segments[1:], SEGMENTS):
        kind, side = name.split('_')
        assert _same_rotation(quat, root_q), name
        part = sk.sides[side]
        local = {'upper': part['shoulder'], 'thigh': part['hip'],
                 'lower': np.add(part['shoulder'], part['upper']),
                 'shin': np.add(part['hip'], part['thigh'])}[kind]
        expect = np.zeros(3)
        mujoco.mju_rotVecQuat(expect, np.asarray(local, float), root_q)
        assert np.allclose(pos, np.add(rest['pos'], expect)), name
    wrist = mh_body.skeleton(sk.s).joints['wrist_l']   # 쉬는 자세 = MakeHuman 뼈대 (2026-12-07)
    expect = np.zeros(3)
    mujoco.mju_rotVecQuat(expect, wrist, root_q)
    assert np.allclose(hands['l'], np.add(rest['pos'], expect))


def test_bathers_stay_in_shallow_sea_away_from_the_boat_lane():
    motions = Motions(LAYOUT, _calm)
    for b in LAYOUT:
        if b['kind'] in BEACH_KINDS:
            continue
        for t in TIMES:
            (root, *_), _ = solve(motions.pose(b['index'], t))
            assert -26.0 < root[0][0] < SHORE_X - 5.0, b['kind']
            assert abs(root[0][1]) > 5.0, b['kind']


def test_every_pose_is_finite_with_unit_rotations():
    motions = Motions(LAYOUT, _calm)
    for b in LAYOUT:
        for t in TIMES:
            segments, hands = solve(motions.pose(b['index'], t))
            for pos, quat in segments:
                assert np.isfinite(pos).all() and np.isfinite(quat).all()
                assert np.linalg.norm(quat) == pytest.approx(1.0, abs=1e-9)
            assert all(np.isfinite(h).all() for h in hands.values())


def test_standing_bathers_keep_feet_on_the_sand_and_head_above_water():
    motions = Motions(LAYOUT, _calm)
    sk = skeleton()
    for b in LAYOUT:
        if b['kind'] not in STANDING:
            continue
        floor = sand_height(b['x'])
        lowest = []
        for t in TIMES:
            segments, _ = solve(motions.pose(b['index'], t))
            (root, quat), shins = segments[0], (segments[4], segments[8])
            head = np.zeros(3)
            mujoco.mju_rotVecQuat(head, np.array(config.Human.HEAD_POS_B) * sk.s, np.array(quat))
            assert root[2] + head[2] > SURFACE + .3, b['kind']
            for (pos, q), side in zip(shins, 'lr'):
                ankle = np.zeros(3)
                mujoco.mju_rotVecQuat(ankle, np.asarray(sk.sides[side]['shin'], float), np.array(q))
                lowest.append(pos[2] + ankle[2])
        # 발목이 모래 위 근처에 있고 (뛰어오르면 떨어짐), 모래 속으로 깊이 박히지 않는다
        assert min(lowest) > floor - .1, b['kind']
        assert np.median(lowest) < floor + .35, b['kind']


def test_swimmers_ride_the_wave_surface():
    def swell(x, y, t):
        return SURFACE + .4 * math.sin(t)

    calm, wavy = Motions(LAYOUT, _calm), Motions(LAYOUT, swell)
    for b in LAYOUT:
        if b['kind'] not in SWIMMING + ('tread', 'tube'):
            continue
        for t in (.5, 2.0, 4.0):
            dz = wavy.pose(b['index'], t)['pos'][2] - calm.pose(b['index'], t)['pos'][2]
            assert dz == pytest.approx(.4 * math.sin(t), abs=1e-9), b['kind']


def test_diver_goes_under_and_comes_back_up():
    motions = Motions(LAYOUT, _calm)
    diver = next(b for b in LAYOUT if b['kind'] == 'dive')
    depths = [motions.pose(diver['index'], t)['pos'][2] for t in np.linspace(0, 10, 101)]
    assert min(depths) < SURFACE - .9
    assert depths[0] == pytest.approx(depths[-1], abs=1e-6)
    # 바닥에 머리를 박지 않는다
    sk = skeleton()
    for t in np.linspace(0, 10, 101):
        pose = motions.pose(diver['index'], t)
        head = np.zeros(3)
        mujoco.mju_rotVecQuat(head, np.array(config.Human.HEAD_POS_B) * sk.s, np.array(pose['quat']))
        assert pose['pos'][2] + head[2] > sand_height(diver['x']) + .2


def test_beach_ball_flies_between_partners_hands():
    motions = Motions(LAYOUT, _calm)
    lead = next(b['index'] for b in LAYOUT if b['kind'] == 'ball' and b.get('lead'))
    partner = LAYOUT[lead]['partner']
    a, b = np.array(motions.ball_hands(lead)), np.array(motions.ball_hands(partner))
    assert np.allclose(motions.ball_position(lead, 0.0), a)
    assert np.allclose(motions.ball_position(lead, Motions.BALL_FLIGHT), b)
    middle = motions.ball_position(lead, Motions.BALL_FLIGHT / 2)
    assert middle[2] > max(a[2], b[2]) + 1.5
    half = Motions.BALL_FLIGHT + Motions.BALL_HOLD
    assert np.allclose(motions.ball_position(lead, half), b)          # 이번엔 상대가 던진다
    assert np.allclose(motions.ball_position(lead, half + Motions.BALL_FLIGHT), a)
    # 공이 도착할 때 받는 사람은 팔을 들고 있다
    arriving = motions.pose(partner, Motions.BALL_FLIGHT)['arms']['l']
    waiting = motions.pose(partner, .2)['arms']['l']
    assert arriving[0] > .5 > waiting[0]


def test_world_adds_no_physics_dofs_and_animation_is_throttled():
    world, *_ = build_hanagae_world()
    names = [world.model.joint(i).name for i in range(world.model.njnt)]
    assert not any(name.startswith('hanagae_bather') for name in names)
    coast = world.parts[1]
    bathers = coast.bathers
    assert isinstance(bathers, Bathers)
    assert world.model.nmocap >= len(LAYOUT) * (1 + len(SEGMENTS))
    geoms = [world.model.geom(i) for i in range(world.model.ngeom)
             if world.model.geom(i).name.startswith(('hanagae_bather', Bathers.BALL))]
    assert all(int(np.asarray(g.contype).item()) == 0 and int(np.asarray(g.conaffinity).item()) == 0 for g in geoms)
    assert all(int(np.asarray(g.group).item()) == config.Groups.VISUAL for g in geoms)

    bathers.animate(world.model, world.data, force=True)
    before = world.data.mocap_pos.copy()
    world.data.time += bathers.interval / 2
    bathers.animate(world.model, world.data)
    assert np.array_equal(world.data.mocap_pos, before)
    world.data.time += bathers.interval
    bathers.animate(world.model, world.data)
    assert not np.array_equal(world.data.mocap_pos, before)


def test_bathers_follow_hanagae_waves_when_waves_are_on():
    world, _robot, water, _human = build_hanagae_world(waves=config.WaterParams.WAVES_DEFAULT)
    coast = world.parts[1]
    for _ in range(50):
        advance_world(world)
    crawl = next(b for b in LAYOUT if b['kind'] == 'crawl')
    root = world.data.mocap_pos[coast.bathers.mocap_ids(crawl['index'])[0]]
    t = coast.bathers._last
    assert root[2] == pytest.approx(water.wave_height(root[0], root[1], t) - .06, abs=1e-6)


def test_tube_riders_sit_inside_a_ring_that_floats_on_the_waves():
    def swell(x, y, t):
        return SURFACE + .3 * math.sin(1.3 * t + .1 * x)

    motions = Motions(LAYOUT, swell)
    riders = [b for b in LAYOUT if b['kind'] == 'tube']
    assert {bool(b.get('seat')) for b in riders} == {True, False}
    for b in riders:
        radius, thick = Motions.RING_SEAT if b.get('seat') else Motions.RING_UPRIGHT
        for t in TIMES:
            pose = motions.pose(b['index'], t)
            (ring, quat), root = pose['ring'], pose['pos']
            # 사람 골반이 튜브 구멍 한가운데, 튜브는 수면에 떠 있다
            assert math.hypot(ring[0] - root[0], ring[1] - root[1]) < radius - thick
            assert ring[2] == pytest.approx(swell(ring[0], ring[1], t), abs=.05)
            assert root[2] < ring[2]
            axis = np.zeros(3)
            mujoco.mju_rotVecQuat(axis, np.array([0.0, 0, 1]), np.array(quat))
            assert axis[2] > .99                    # 튜브는 거의 수평


def test_tube_bodies_are_built_and_animated():
    world, *_ = build_hanagae_world()
    bathers = world.parts[1].bathers
    for b in LAYOUT:
        if b['kind'] != 'tube':
            continue
        ids = bathers.mocap_ids(b['index'])
        assert len(ids) == 2 + len(SEGMENTS)
        tube = world.model.body(f"{bathers.name(b['index'])}_tube")
        assert int(tube.mocapid[0]) == ids[-1]
        before = world.data.mocap_pos[ids[-1]].copy()
        world.data.time += 3.0
        bathers.animate(world.model, world.data, force=True)
        assert not np.allclose(world.data.mocap_pos[ids[-1]], before)


def test_beach_resters_lie_on_the_sand_away_from_the_shore_caller_path():
    from sim.world.coast_map import BEACH_WIDTH

    motions = Motions(LAYOUT, _calm)
    sk = skeleton()
    resters = [b for b in LAYOUT if b['kind'] in BEACH_KINDS]
    assert {b['kind'] for b in resters} == set(BEACH_KINDS)
    for b in resters:
        assert SHORE_X + .5 < b['x'] < SHORE_X + BEACH_WIDTH - .5
        assert sand_height(b['x']) > SURFACE + .3                 # 마른 모래 위
        assert not (-3.0 < b['y'] < 17.0)                         # 해안 행인 동선·배 대기 자리
        floor = sand_height(b['x'])
        for t in TIMES:
            pose = motions.pose(b['index'], t)
            segments, hands = solve(pose)
            assert pose['pos'][2] > floor, b['kind']
            for (pos, q), seg in zip(segments[1:], SEGMENTS):
                kind, side = seg.split('_')
                tip = _qrot_np(q, {'upper': sk.sides[side]['upper'], 'lower': sk.sides[side]['lower'],
                                   'thigh': sk.sides[side]['thigh'], 'shin': sk.sides[side]['shin']}[kind])
                end = np.add(pos, tip)
                # 팔다리 끝이 모래 속으로 깊이 들어가지 않는다 (경사 때문에 0.25 m 여유)
                assert end[2] > sand_height(end[0]) - .25, (b['kind'], seg)


def test_beach_props_are_built_on_the_sand():
    world, *_ = build_hanagae_world()
    bathers = world.parts[1].bathers
    names = {world.model.geom(i).name for i in range(world.model.ngeom)}
    for b in LAYOUT:
        name = bathers.name(b['index'])
        if 'towel' in b:
            assert f'{name}_towel' in names
        if 'parasol' in b:
            assert f'{name}_parasol_top' in names
        if b.get('chair'):
            assert f'{name}_chair_seat' in names
        if b.get('castle'):
            assert f'{name}_castle_keep' in names
    towel = world.model.geom(f"{bathers.name(next(b['index'] for b in LAYOUT if 'towel' in b))}_towel")
    assert towel.pos[2] == pytest.approx(sand_height(towel.pos[0]) + .012, abs=.01)


def _qrot_np(q, v):
    out = np.zeros(3)
    mujoco.mju_rotVecQuat(out, np.asarray(v, float), np.asarray(q, float))
    return out


@pytest.mark.parametrize('distance', (40., 60., 120., 200.))
def test_swimmers_move_onto_the_route_without_blocking_it(distance):
    from sim.world.bathers import ON_ROUTE, ON_ROUTE_CLEAR, bathers_on_route
    from sim.world.coast_map import ROUTE_ROCK_CLEAR, ROUTE_ROCK_RADIUS, route_rocks
    goal = (-distance, 0.)
    rocks = [(x, y, ROUTE_ROCK_RADIUS) for x, y, _ in route_rocks(goal)]
    assert all(math.dist(rock[:2], goal) >= ROUTE_ROCK_CLEAR for rock in rocks)
    layout = bathers_on_route((-20., 0.), goal, rocks)
    moved = [b for b, old in zip(layout, LAYOUT) if (b['x'], b['y']) != (old['x'], old['y'])]
    assert len(layout) == len(LAYOUT) and all(b['kind'] not in STANDING + BEACH_KINDS for b in moved)
    assert len(moved) == 0 if distance == 40. else len(moved) >= (3 if distance == 60. else 5)
    assert len(moved) <= len(ON_ROUTE)
    for b in moved:
        assert -distance + 10. < b['x'] < -26. and abs(b['y']) < 5.
        assert all(math.dist((b['x'], b['y']), (x, y)) >= r + ON_ROUTE_CLEAR for x, y, r in rocks)
