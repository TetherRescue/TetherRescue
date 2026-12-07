"""배 손잡이를 잡은 뒤 사람 팔 (담당: 가영, 2026-12-07 동경 요청).

잡은 뒤 두 손을 가슴 앞 가운데(Struggle.HOLD_GRIP_B)로 모아 손잡이를 쥐고, 옆으로 뻗은 부력용 팔 형상은
배와 부딪히지 않는다 (홈 안으로 끌려 들어갈 때 홈 다리에 걸리지 않게). 놓으면 원래 접촉으로 돌아온다.
"""
import numpy as np
import pytest

mujoco = pytest.importorskip('mujoco')

from sim import config

pytestmark = pytest.mark.skipif(config.ROBOT_VARIANT != 'no_tube',
                                reason='배 손잡이 잡기는 튜브 없는 배(TETHER_ROBOT=no_tube)만')


@pytest.fixture(scope='module')
def held():
    from sim.world.hold_mission import HoldStage, build_hold_mission
    from sim.world.struggle import Struggle

    mission = build_hold_mission(start=(8., 3.), tow_distance=10.)
    data = mission.world.data
    struggle = next(part for part in mission.world.parts if isinstance(part, Struggle))
    while data.time < 60 and mission.stage != HoldStage.TOW and not mission.failed:
        mission.step()
    assert mission.stage == HoldStage.TOW, mission.readings()
    grabbed = float(data.time)
    while data.time < grabbed + Struggle.HOLD_PULL_SECONDS + 1.:
        mission.step()
    return mission, struggle


def _arm_geoms(model):
    names = config.Names
    ids = [model.geom(names.HUMAN_ARM_L_GEOM).id, model.geom(names.HUMAN_ARM_R_GEOM).id]
    return ids + [model.geom(f'{names.HUMAN_DETAIL_PREFIX}_{part}_{side}').id
                  for part in ('forearm', 'hand') for side in 'lr']


def test_held_arms_do_not_touch_the_boat_but_keep_terrain_contact(held):
    mission, _ = held
    model, data = mission.world.model, mission.world.data
    arms = _arm_geoms(model)
    for gid in arms:
        assert (model.geom_contype[gid], model.geom_conaffinity[gid]) == config.Contacts.HELD_ARM
        assert model.geom_conaffinity[gid] & config.Contacts.ENV
    boat = model.body(config.Names.BOAT_BODY).id
    for contact in data.contact[:data.ncon]:
        pair = {int(contact.geom1), int(contact.geom2)}
        bodies = {int(model.geom_bodyid[g]) for g in pair}
        assert not (pair & set(arms) and boat in bodies)


def test_handle_is_pulled_to_the_chest_front_centre(held):
    mission, struggle = held
    model, data = mission.world.model, mission.world.data
    human = struggle.human.body_id
    rotation = data.xmat[human].reshape(3, 3)
    handle_b = rotation.T @ (data.site_xpos[mission.grasp.target_site] - data.xpos[human])
    np.testing.assert_allclose(handle_b, struggle.hold_grip_point(), atol=.08)
    # 손잡이가 몸 가운데에 오므로 사람은 배 가운데 선 위에 있다 (예전엔 옆 손끝 때문에 0.64 m 비켜남)
    boat = model.body(config.Names.BOAT_BODY).id
    offset = data.xmat[boat].reshape(3, 3).T @ (data.xipos[human] - data.xpos[boat])
    assert abs(offset[1]) < .15


def test_drawn_hands_meet_at_the_handle(held):
    mission, struggle = held
    data = mission.world.data
    grip = struggle.hold_grip_point()
    s = struggle.human.length_scale
    for point in struggle.limb_points(data, struggle.intensity(data)):
        hand_tip = point['wrist'] + .06 * s * point['d_fore']
        assert np.linalg.norm(hand_tip - grip) < .1
        upper = np.linalg.norm(point['elbow'] - point['shoulder'])
        assert upper == pytest.approx(np.linalg.norm(np.asarray(config.Human.ELBOW_L_B)
                                                     - np.asarray(config.Human.ARM_L_FROMTO_B[0])) * s, rel=1e-6)


def test_release_restores_arm_contacts(held):
    mission, struggle = held
    model, data = mission.world.model, mission.world.data
    mission.grasp.release(model, data)
    struggle.pose_schedule(data)
    try:
        for gid in _arm_geoms(model):
            assert (model.geom_contype[gid], model.geom_conaffinity[gid]) == (
                config.Contacts.HUMAN, config.Contacts.HUMAN_AFFINITY)
        assert struggle.hold_weight(data) == 0.
    finally:
        data.eq_active[mission.grasp.eq_id] = True
