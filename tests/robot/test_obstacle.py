"""장애물 피하기: 카메라 장애물 인식, 방향 고르기, 접근 중 돌아가기·갇힘 복구."""
import math
from dataclasses import replace

import numpy as np
import pytest

mujoco = pytest.importorskip('mujoco')

from sim import config
from sim.robot.obstacle import AvoidSettings, CameraObstacleSensor, ObstacleMemory, choose_heading
from sim.robot.phase_manager import ApproachSettings, PhaseManager
from sim.robot.robot import Robot
from sim.water.water import Water
from sim.world.world import build_world


def _can_render():
    try:
        mujoco.Renderer(mujoco.MjModel.from_xml_string('<mujoco/>'), 8, 8).close()
        return True
    except Exception:   # 화면 장치(OpenGL)가 없는 환경
        return False


needs_camera = pytest.mark.skipif(not _can_render(), reason='카메라 영상을 그릴 OpenGL 이 없음')


class Rocks:
    """시험용 고정 바위(세로 원기둥)와 움직이는 상자. 하나개 암초처럼 PHYSICS 그룹·ENV 충돌."""

    REQUIRES = {}

    def __init__(self, rocks=(), floating=()):
        self.rocks, self.floating = rocks, floating

    def build(self, spec):
        contacts = config.Contacts
        solid = dict(group=config.Groups.PHYSICS, contype=contacts.ENV, conaffinity=contacts.ENV_AFFINITY)
        for index, (x, y, radius) in enumerate(self.rocks):
            spec.worldbody.add_geom(name=f'test_rock_{index}', type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                                    pos=(x, y, config.WaterParams.SURFACE_Z), size=(radius, 1.0, 0), **solid)
        for index, (x, y) in enumerate(self.floating):
            body = spec.worldbody.add_body(name=f'test_float_{index}', pos=(x, y, config.WaterParams.SURFACE_Z + .3))
            body.add_freejoint()
            body.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=(.5, .5, .5), mass=1., **solid)

    def bind(self, model):
        pass

    def add_forces(self, model, data, acc):
        pass


def _manager(rocks=(), floating=(), target=(30., 0.), avoid=True, gravity=None):
    height = config.WaterParams.SURFACE_Z + config.Hull.HEIGHT / 2 - config.Expect.DRAFT
    robot = Robot(position=(-config.Hull.COM[0], 0, height))
    world = build_world(parts=[Water(waves=()), robot, Rocks(rocks, floating)], gravity=gravity)
    # 하나개 출항과 같은 먼 거리 접근 설정 (sim/world/sortie.py _long_range_approach)
    settings = ApproachSettings(max_speed=1.5, distance_gain=.25, capture_radius=3., position_tolerance=5.,
                                reapproach_radius=8., avoid_obstacles=avoid)
    return PhaseManager(world, robot, target, settings=settings), robot


def test_avoidance_is_off_by_default():
    manager, _ = _manager(avoid=False)
    assert manager.camera is None and not ApproachSettings().avoid_obstacles
    with pytest.raises(ValueError):
        ApproachSettings(avoid_obstacles=1)


@needs_camera
def test_camera_sees_fixed_rock_and_ignores_moving_bodies():
    # 2 m 옆에 떠 있는 상자(움직이는 물체)는 장애물이 아니고, 10 m 앞 바위(반지름 1 m)만 점이 된다
    manager, _ = _manager(rocks=[(10., 0., 1.)], floating=[(6., 2.)], gravity=0.)
    camera = manager.camera
    assert math.degrees(camera.horizontal_fov) == pytest.approx(72, abs=2)   # 16:9, 세로 45°
    points = camera.points(manager.world.data)
    assert len(points) > 5
    assert np.all(np.linalg.norm(points - (10., 0.), axis=1) < 1. + .1)    # 전부 바위 표면
    assert points[:, 0].min() == pytest.approx(9., abs=.1)                 # 앞면은 9 m


def test_choose_heading_keeps_goal_when_clear_and_turns_when_blocked():
    settings = AvoidSettings()
    heading, ahead, side = choose_heading((0, 0), (30, 0), np.zeros((0, 2)), settings)
    assert heading == pytest.approx(0) and side == 0 and math.isinf(ahead)
    wall = np.stack([np.full(9, 8.), np.linspace(-2, 2, 9)], 1)
    heading, ahead, side = choose_heading((0, 0), (30, 0), wall, settings)
    assert side != 0 and ahead == pytest.approx(8.)
    # 고른 방향은 벽 끝 + 옆 간격을 지난다
    assert abs(8. * math.tan(heading)) > 2. + settings.clearance * .9
    # 지난번에 돈 쪽을 유지한다 (좌우 오락가락 방지)
    assert choose_heading((0, 0), (30, 0), wall, settings, preferred_side=-1)[2] == -1
    # 목표 바로 근처 점은 무시 (목표가 벽 앞이어도 다가감)
    assert choose_heading((0, 0), (8.5, 0), wall, settings)[2] == 0


def test_memory_forgets_old_points():
    memory = ObstacleMemory(2.)
    memory.add(0., [[1, 1]])
    memory.add(1.5, [[2, 2]])
    memory.forget(2.5)
    assert memory.points.tolist() == [[2., 2.]]


def _run(manager, seconds, rock_names=('test_rock_',)):
    world = manager.world
    rock_ids = {i for i in range(world.model.ngeom) if world.model.geom(i).name.startswith(rock_names)}
    touched = False
    while world.data.time < seconds and not manager.arrived:
        manager.step()
        touched |= any(c.geom1 in rock_ids or c.geom2 in rock_ids for c in world.data.contact[:world.data.ncon])
    return touched


@needs_camera
def test_goes_around_rock_on_the_way_and_arrives():
    manager, _ = _manager(rocks=[(15., 0., 1.5)])
    touched = _run(manager, 90.)
    assert manager.arrived and not touched
    assert manager.readings()['stuck_count'] == 0


def test_full_speed_must_be_bool():
    assert AvoidSettings().full_speed is False
    with pytest.raises(ValueError):
        AvoidSettings(full_speed=1)


@needs_camera
def test_full_speed_goes_around_rock_without_slowing_down():
    # 하나개 출항처럼 15 km/h·추진기 최대 힘. full_speed 면 돌아가는 동안에도 감속하지 않는다
    def avoiding_speeds(full_speed):
        manager, _ = _manager(rocks=[(15., 0., 1.5)], target=(40., 0.))
        manager.settings = replace(manager.settings, max_speed=15 / 3.6, max_force=2 * config.Thruster.MAX_FORWARD)
        manager.camera.settings = AvoidSettings(full_speed=full_speed)
        speeds, world = [], manager.world
        rock_ids = {i for i in range(world.model.ngeom) if world.model.geom(i).name.startswith('test_rock_')}
        touched = False
        while world.data.time < 60. and not manager.arrived:
            manager.step()
            touched |= any(c.geom1 in rock_ids or c.geom2 in rock_ids for c in world.data.contact[:world.data.ncon])
            if manager.avoiding:
                speeds.append(manager.readings()['speed'])
        assert manager.arrived and not touched
        return np.mean(speeds)

    assert avoiding_speeds(True) > 1.5 * avoiding_speeds(False)


def test_without_avoidance_boat_hits_the_rock():
    manager, _ = _manager(rocks=[(15., 0., 1.5)], avoid=False)
    assert _run(manager, 40.) and not manager.arrived


@needs_camera
def test_trapped_boat_backs_off_instead_of_pushing_forever():
    # 목표를 바위 고리 안에 두면 도착할 수 없다 → 진척이 없으면 뒤로 뺀다
    ring = [(20 + 4 * math.cos(a), 4 * math.sin(a), 1.2) for a in np.linspace(0, 2 * math.pi, 12, endpoint=False)]
    manager, _ = _manager(rocks=ring, target=(20., 0.))
    manager.camera.close()
    manager.camera = CameraObstacleSensor(manager.world, manager.robot, replace(AvoidSettings(), ignore_near_goal=.5))
    _run(manager, 60.)
    assert not manager.arrived and manager.readings()['stuck_count'] >= 1
