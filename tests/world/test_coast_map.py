"""하나개 해안 맵 조립과 배·익수자·물 결합을 검사한다."""
import re

import numpy as np
import pytest

mujoco = pytest.importorskip('mujoco')

from sim import config
from sim.world.coast_map import (
    REEF_CENTER, REEF_LENGTH, CoastalMap, LAND_EAST, SHORE_X, VICTIM_RANGE, build_hanagae_world,
)
from sim.world.bathers import BEACH_KINDS, LAYOUT
from sim.world.world import advance_world, check_geom_table


def test_coast_map_land_is_on_east_edge_and_victim_is_offshore():
    world, robot, water, human = build_hanagae_world()
    check_geom_table(world.model)
    names = {world.model.geom(i).name for i in range(world.model.ngeom)}
    for required in ('hanagae_seabed', 'hanagae_beach',
                     'hanagae_land', 'hanagae_road', 'hanagae_water_surface',
                     config.Names.HULL_GEOM):
        assert required in names
    assert 'hanagae_tidal_flat' not in names  # 모래는 갯벌·해변이 아니라 한 경사
    assert config.Names.WATER_SURFACE_GEOM not in names  # Water 기본 50m 평면은 끔

    from sim.world.coast_map import BEACH_WIDTH, FLAT_WIDTH, sand_height
    land = world.model.geom('hanagae_land').id
    beach = world.model.geom('hanagae_beach').id
    # 육지는 모래보다 동쪽, 맵 동쪽 끝까지 닿는다.
    assert world.model.geom_pos[land, 0] > SHORE_X
    assert world.model.geom_pos[land, 0] > world.model.geom_pos[beach, 0]
    # 모래 윗면은 육지 쪽이 높고 바다 쪽이 낮은 한 직선이다.
    east = sand_height(SHORE_X + BEACH_WIDTH)
    shore = sand_height(SHORE_X)
    west = sand_height(SHORE_X - FLAT_WIDTH)
    assert east > shore > west
    assert shore == pytest.approx(east + (west - east) * BEACH_WIDTH / (BEACH_WIDTH + FLAT_WIDTH))
    assert int(world.model.geom_type[beach]) == int(mujoco.mjtGeom.mjGEOM_MESH)
    land_east = world.model.geom_pos[land, 0] + world.model.geom_size[land, 0]
    assert land_east == pytest.approx(LAND_EAST)
    # 지면 바닥이 수면 아래라 떠 보이지 않는다
    land_bottom = world.model.geom_pos[land, 2] - world.model.geom_size[land, 2]
    assert land_bottom < config.WaterParams.SURFACE_Z - 1.0

    boat_x = float(world.data.xpos[robot.body_id, 0])
    victim_x = float(world.data.xpos[human.body_id, 0])
    assert boat_x < SHORE_X
    assert victim_x == pytest.approx(SHORE_X - VICTIM_RANGE, abs=.05)
    assert abs(victim_x - SHORE_X) == pytest.approx(VICTIM_RANGE, abs=.05)
    assert water.body_id == robot.body_id
    bathers = [world.model.body(i).name for i in range(world.model.nbody)
               if re.fullmatch(r'hanagae_bather_\d+', world.model.body(i).name)]
    assert len(bathers) == len(LAYOUT)
    for b in LAYOUT:
        x = world.model.body(f"hanagae_bather_{b['index']}").pos[0]
        assert (x > SHORE_X) == (b['kind'] in BEACH_KINDS), b['kind']
    reefs = [world.model.geom(i) for i in range(world.model.ngeom)
             if world.model.geom(i).name.startswith('hanagae_reef_')]
    assert len(reefs) >= 5
    assert all(int(np.asarray(rock.type).item()) == int(mujoco.mjtGeom.mjGEOM_ELLIPSOID) for rock in reefs)
    surface = config.WaterParams.SURFACE_Z
    assert min(rock.pos[2] - rock.size[2] for rock in reefs) < surface
    assert max(rock.pos[2] + rock.size[2] for rock in reefs) > surface + .5
    span = max(rock.pos[0] + rock.size[0] for rock in reefs) - min(rock.pos[0] - rock.size[0] for rock in reefs)
    assert span == pytest.approx(REEF_LENGTH, abs=1.5)
    assert all((rock.contype, rock.conaffinity) == (config.Contacts.ENV, config.Contacts.ENV_AFFINITY)
               for rock in reefs)


def test_rising_wave_splashes_instead_of_passing_through_land():
    from sim.world.wave_impact import WaveImpact

    class _Rising:
        def eta(self, x, y, t):
            return np.full(np.broadcast(np.asarray(x, float), np.asarray(y, float)).shape, 0.2)

        def rise(self, x, y, t):
            return np.full(np.broadcast(np.asarray(x, float), np.asarray(y, float)).shape, 1.0)

    impact = WaveImpact(_Rising())
    impact.update(1.0)
    assert len(impact.drops) >= 4
    assert len(impact.bumps) >= 1
    surface = config.WaterParams.SURFACE_Z
    verts = np.array([
        [SHORE_X + 6.0, 2.0, surface + 0.25],
        [REEF_CENTER[0], REEF_CENTER[1], surface + 0.3],
        [-30.0, 8.0, surface + 0.1],
    ])
    out = impact.dress(verts, 1.0)
    assert out[0, 0] < SHORE_X
    assert out[0, 2] <= surface + 0.4
    rx, ry = REEF_LENGTH / 2, 2.0
    nx = (out[1, 0] - REEF_CENTER[0]) / rx
    ny = (out[1, 1] - REEF_CENTER[1]) / ry
    assert nx * nx + ny * ny == pytest.approx(1.0, abs=0.08)
    assert out[2, 0] == pytest.approx(-30.0)
    assert out[2, 2] == pytest.approx(surface + 0.1)


def test_splash_sea_three_changes_height_near_the_reef():
    from sim.water.water import wave_height
    world, *_ = build_hanagae_world(splash_sea=True)
    water = next(part for part in world.parts if hasattr(part, 'waves') and hasattr(part.waves, 'eta'))
    assert water.impact is not None
    plain = config.WaterParams.WAVES_THREE
    x, y = REEF_CENTER[0] + 3.0, 0.0
    assert wave_height(x, y, 1.2, water.waves) != pytest.approx(wave_height(x, y, 1.2, plain))


def test_hanagae_sea_is_the_irregular_lab_sea_with_sand_shore():
    """하나개 바다 = my_lab 하나개 실험 맵 --hs 1.0 (불규칙 파도, 모래 경사 감쇠·반사 0.3)."""
    from sim.water.sea import FastSea
    from sim.world.coast_map import (HANAGAE_BEACH_REFLECT, HANAGAE_HS, hanagae_splash_sea, sand_height,
                                     sand_slope, sand_waterline_x)
    sea = hanagae_splash_sea()
    assert isinstance(sea, FastSea) and sea.kind == 'irregular' and sea.hs == pytest.approx(HANAGAE_HS)
    assert len(sea.groups[0][1]) == 16
    assert sand_height(sand_waterline_x()) == pytest.approx(config.WaterParams.SURFACE_Z)
    assert sand_slope() == pytest.approx(0.1)
    assert ('beach', HANAGAE_BEACH_REFLECT) in sea.walls and not any(name == 'seawall' for name, _ in sea.walls)
    assert sea.shores and sea._amp is not None


def test_beachgoers_move_while_the_simulation_runs():
    world, *_ = build_hanagae_world()
    coast = next(part for part in world.parts if isinstance(part, CoastalMap))
    before = world.data.mocap_pos.copy()
    turned_from = world.data.mocap_quat.copy()
    for _ in range(600):          # 1.2 s
        advance_world(world)
    # 위치가 움직이거나 (팔다리 끝이 따라 움직이도록) 회전이 바뀌면 움직인 것으로 본다
    turned = np.linalg.norm(world.data.mocap_quat - turned_from, axis=1)
    moved = np.maximum(np.linalg.norm(world.data.mocap_pos - before, axis=1), turned)
    for index in range(len(LAYOUT)):
        ids = coast.bathers.mocap_ids(index)
        # 모래사장에서 쉬는 사람은 숨쉬기 정도로만 움직인다
        least = .003 if LAYOUT[index]['kind'] in BEACH_KINDS else .02
        assert moved[ids].max() > least, LAYOUT[index]['kind']


def test_boat_and_victim_stay_finite_on_hanagae_water():
    world, robot, _, human = build_hanagae_world()
    for _ in range(500):
        advance_world(world)
    assert np.isfinite(world.data.qpos).all()
    assert np.isfinite(world.data.qvel).all()
    assert not world.data.warning.number.any()
    assert world.data.xpos[robot.body_id, 2] > config.WaterParams.SURFACE_Z - 1.0
    assert world.data.xpos[human.body_id, 2] > config.WaterParams.SURFACE_Z - 2.0


def test_unknown_coast_scene_is_rejected():
    with pytest.raises(ValueError, match='hanagae'):
        CoastalMap(scene='other')


def _splash_world(wave_height=1.0):
    from sim.run_sim import SceneSetup, _apply_wave_height, open_session
    import argparse
    session = open_session(SceneSetup('hanagae', waves=False, skip_launch=True),
                           argparse.Namespace(launch_delay=.05, victim_range=200.))
    _apply_wave_height(session, wave_height)
    for _ in range(50):
        advance_world(session.world)
    return session.world, session.sortie.water


def test_hanagae_sea_and_patch_are_one_mesh_that_meets_at_the_patch_edge():
    """바깥 격자와 패치는 메시 하나 (따로 올리면 경계가 깜빡였다). 테두리에서 두 면 높이가 같다."""
    from sim.world.hanagae_water import HanagaeWater
    world, water = _splash_world()
    assert isinstance(water, HanagaeWater)
    model, data = world.model, world.data
    mesh_id = water.update_surface_visual(model, data)
    assert mesh_id == model.mesh('hanagae_sea').id
    assert water.extra_meshes == ()                       # 바위 물막·해변 물결도 이 메시 안 (한 번에 올린다)
    assert water.beach.mesh[0] == mesh_id and water._film[0] == mesh_id
    assert model.mesh_texcoordnum[mesh_id] == model.mesh_vertnum[mesh_id]
    gx, gy = water.patch_xy
    z = water.patch_z
    edge = np.zeros(gx.shape, bool)
    edge[0, :] = edge[-1, :] = edge[:, 0] = edge[:, -1] = True
    edge &= gx < water.beach.x0                      # 해변 띠는 해변 물결이 그린다
    far = water._far_heights(float(data.time))
    far_z, covered = water._far_at(far, gx, gy)
    assert (edge & covered).sum() > 100
    assert np.abs(z - far_z)[edge & covered].max() < 1e-6
    assert np.isfinite(model.mesh_vert).all()


def test_wave_mesh_stays_under_the_deck():
    from sim.world.hanagae_water import BOAT_GAP
    world, water = _splash_world(1.5)
    model, data = world.model, world.data
    robot = next(part for part in world.parts if hasattr(part, 'joint_id'))
    hull = config.Hull
    for _ in range(5):
        for _ in range(40):
            advance_world(world)
        water.update_surface_visual(model, data)
        p, R = data.xpos[robot.body_id], data.xmat[robot.body_id].reshape(3, 3)
        gx, gy = water.patch_xy
        local = np.stack([gx - p[0], gy - p[1]], -1) @ R[:2, :2]
        over = (np.abs(local[..., 0]) <= hull.LENGTH / 2) & (np.abs(local[..., 1]) <= hull.BEAM / 2)
        top = p + R[:, 2] * hull.HEIGHT / 2
        n = R[:, 2]
        deck = top[2] - (n[0] * (gx - top[0]) + n[1] * (gy - top[1])) / max(n[2], .2)
        assert over.any()
        assert (water.patch_z[over] <= deck[over] - BOAT_GAP + 1e-9).all()


def test_flat_sea_when_the_wave_slider_is_zero():
    world, water = _splash_world(0.0)
    model, data = world.model, world.data
    assert water.waves == ()
    water.update_surface_visual(model, data)
    sea = water.patch_xy[0] < water.beach.x0
    assert np.abs(water.patch_z[sea] - config.WaterParams.SURFACE_Z).max() < 1e-9
    assert np.isfinite(model.mesh_vert).all() and np.isfinite(model.mesh_texcoord).all()


def test_splash_effects_run_and_draw():
    """물보라·해변 거품이 몇 초 동안 생기고 장면에 그려진다 (화면 전용, 힘 없음)."""
    world, water = _splash_world(1.5)
    model, data = world.model, world.data
    scene = mujoco.MjvScene(model, maxgeom=2000)
    drawn = 0
    for _ in range(90):
        for _ in range(16):
            advance_world(world)
        water.update_surface_visual(model, data)
        water.impact.update(data.time)
        scene.ngeom = 0
        cam = np.array([-30.0, -20.0, 12.0])
        water.impact.draw(scene, data.time, cam, None)
        water.beach.draw(scene, data.time, cam, None)
        drawn = max(drawn, scene.ngeom)
    assert len(water.impact.foam) > 0
    assert drawn > 0
    assert np.isfinite(water.beach.front[np.isfinite(water.beach.front)]).all()


def test_beach_swash_grid_matches_point_by_point():
    world, water = _splash_world()
    fx, beach = water.impact, water.beach
    t = float(world.data.time)
    grid = fx._swash_level(beach.X, beach.Y, t)
    points = fx._swash_level(beach.X.ravel(), beach.Y.ravel(), t).reshape(beach.X.shape)
    assert np.abs(grid - points).max() < 1e-12


def test_rock_film_is_drawn_and_water_mesh_hides_inside_the_rock():
    from sim.world.coast_map import reef_top
    from sim.world.hanagae_water import FILM_HIDE, ROCK_NEAR
    world, water = _splash_world()
    model, data = world.model, world.data
    assert water.impact.rock_runup is False               # 바위 앞 물은 계산이 한다 (흉내 끔)
    water.update_surface_visual(model, data)
    assert water.extra_meshes == () and water._film is not None
    # 패치를 돌섬 위로 옮겨 그리면 바위 안 꼭짓점은 바위 면 아래
    water.update_surface_visual(model, data, center_xy=REEF_CENTER)
    gx, gy = water.patch_xy
    top = reef_top(gx, gy)
    rock = top > config.WaterParams.SURFACE_Z - ROCK_NEAR
    assert rock.any()
    assert (water.patch_z[rock] <= top[rock] - FILM_HIDE + 1e-9).all()
    assert np.isfinite(model.mesh_vert).all()
