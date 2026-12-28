"""배 손잡이를 잡은 뒤 사람 팔 (담당: 가영, 2026-12-07 동경 요청).

잡은 뒤 두 손이 배 바깥 옆면 앞쪽 주황 손잡이를 하나씩 쥔 모습으로 그리고 (2026-12-22, 물리 잡는 점은 그대로), 옆으로 뻗은 부력용 팔
형상은 배와 부딪히지 않는다 (홈 안으로 끌려 들어갈 때 홈 다리에 걸리지 않게). 놓으면 원래 접촉으로 돌아온다.
"""
import numpy as np
import pytest

from sim.world import mh_body

mujoco = pytest.importorskip('mujoco')

from sim import config
from sim.robot.hull_visual import PREFIX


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
    while data.time < grabbed + mission.hold.pull_seconds + 1.:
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


def test_person_is_pulled_in_on_the_slot_centre_line(held):
    mission, struggle = held
    model, data = mission.world.model, mission.world.data
    human = struggle.human.body_id
    rotation = data.xmat[human].reshape(3, 3)
    handle_b = rotation.T @ (data.site_xpos[mission.grasp.target_site] - data.xpos[human])
    np.testing.assert_allclose(handle_b, struggle.hold_grip_point(), atol=.08)
    # 손 잡기 점이 몸 가운데라 사람은 배 가운데 선 위에 있다 (옆 손끝으로 잡으면 0.64 m 비켜남)
    boat = model.body(config.Names.BOAT_BODY).id
    offset = data.xmat[boat].reshape(3, 3).T @ (data.xipos[human] - data.xpos[boat])
    assert abs(offset[1]) < .15


def test_drawn_hands_reach_for_the_handle(held):
    """화면 두 손은 배 바깥 옆면 앞쪽 주황 고리 손잡이로 하나씩 뻗는다 (2026-12-22 회의: 가운데 빈 곳이 아니라 손잡이를 쥔다).
    닿으면 손바닥 가운데가 막대 바깥(HOLD_PALM_GAP)에 닿고, 못 닿으면 그쪽으로 팔을 끝까지 편다.
    MakeHuman 뼈는 길이가 고정이라 늘이지 않는다 (예전 HOLD_STRETCH 로 늘인 팔은 화면에 반영되지 않아 손이 막대에 못 미쳤다)."""
    mission, struggle = held
    model, data = mission.world.model, mission.world.data
    human = struggle.human.body_id
    rotation, origin = data.xmat[human].reshape(3, 3), data.xpos[human]
    s = struggle.human.length_scale
    for point in struggle.limb_points(data, struggle.intensity(data)):
        bar = model.geom(f"{PREFIX}handle_{point['side']}0_bar").id
        others = model.geom(f"{PREFIX}handle_{'r' if point['side'] == 'l' else 'l'}0_bar").id
        handles = sorted((rotation.T @ (data.geom_xpos[g] - origin) for g in (bar, others)), key=lambda p: p[1])
        grip = handles[1] if point['side'] == 'l' else handles[0]   # 몸 왼쪽 손잡이를 왼손이 쥔다
        palm = point['wrist'] + struggle.HOLD_PALM * s * point['d_fore']   # 그려지는 손바닥 가운데
        upper = np.linalg.norm(point['elbow'] - point['shoulder'])
        fore = np.linalg.norm(point['wrist'] - point['elbow'])
        # 화면 MakeHuman 뼈는 길이가 고정이라 옆면 손잡이를 쥘 때는 팔을 늘이지 않는다
        bones = mh_body.skeleton(s).lengths
        assert upper == pytest.approx(bones[f"upper_{point['side']}"], abs=1e-6)
        assert fore == pytest.approx(bones[f"lower_{point['side']}"], abs=1e-6)
        reach = upper + fore + struggle.HOLD_PALM * s
        need = np.linalg.norm(grip - point['shoulder'])
        if need <= reach - .01:
            # 손바닥 가운데가 막대 바깥에 닿아 있다 (막대 가운데에서 HOLD_PALM_GAP)
            assert np.linalg.norm(palm - grip) == pytest.approx(struggle.HOLD_PALM_GAP * s, abs=.015)
        else:
            # 팔을 편 채 손잡이 쪽을 가리킨다
            assert np.linalg.norm(palm - point['shoulder']) == pytest.approx(reach, abs=.01)
            aim = (grip - point['shoulder']) / need
            assert np.dot((palm - point['shoulder']) / np.linalg.norm(palm - point['shoulder']), aim) > .98
        # 손은 몸 가운데가 아니라 자기 쪽 옆면 손잡이에 있다
        assert np.sign(palm[1]) == (1 if point['side'] == 'l' else -1)


def test_fingers_curl_around_the_handle(held):
    """2026-12-22: 쥔 손은 손바닥이 배 쪽을 보고, 네 손가락(한 토막)이 손바닥 쪽으로 HOLD_CURL 만큼 굽어 막대를 감싼다."""
    from sim.world import mh_body

    mission, struggle = held
    model, data = mission.world.model, mission.world.data
    struggle.sync_skin(data)
    for point in struggle.limb_points(data, struggle.intensity(data)):
        side = point['side']
        assert point['curl'] == pytest.approx(struggle.HOLD_CURL)
        lower, finger = (np.empty(9), np.empty(9))
        mujoco.mju_quat2Mat(lower, model.body_quat[struggle._skin_bodies[f'lower_{side}']])
        mujoco.mju_quat2Mat(finger, model.body_quat[struggle._skin_bodies[f'finger_{side}']])
        rest_dir = mh_body._rest_dir('lower', side)
        fore, tip = lower.reshape(3, 3) @ rest_dir, finger.reshape(3, 3) @ rest_dir
        np.testing.assert_allclose(fore, point['d_fore'], atol=1e-6)
        assert np.degrees(np.arccos(np.clip(fore @ tip, -1, 1))) == pytest.approx(np.degrees(struggle.HOLD_CURL), abs=.1)
        # 손바닥은 배 쪽: 굽은 손가락 끝이 막대보다 배 가운데에 가깝다
        palm = lower.reshape(3, 3) @ mh_body.palm_normal(side, struggle.human.length_scale)
        np.testing.assert_allclose(palm, point['palm'] - (point['palm'] @ fore) * fore, atol=1e-6)


def test_release_restores_arm_contacts_once_away_from_the_handle(held):
    """2026-12-10 견인 중 손 놓침: 홈 안에서 놓치자마자 팔 접촉을 켜면 홈 다리와 겹친 팔이 튕겨 나간다 →
    손이 손잡이에서 ARM_RESTORE_GAP 넘게 멀어진 뒤에 되돌린다."""
    mission, struggle = held
    model, data = mission.world.model, mission.world.data
    mission.grasp.release(model, data)
    try:
        struggle.pose_schedule(data)
        assert struggle._grip_gap(data) < struggle.ARM_RESTORE_GAP
        for gid in _arm_geoms(model):
            assert (model.geom_contype[gid], model.geom_conaffinity[gid]) == config.Contacts.HELD_ARM
        assert struggle.hold_weight(data) == 0.
        struggle.ARM_RESTORE_GAP = -1.   # 멀어진 것으로 친다
        struggle.pose_schedule(data)
        for gid in _arm_geoms(model):
            assert (model.geom_contype[gid], model.geom_conaffinity[gid]) == (
                config.Contacts.HUMAN, config.Contacts.HUMAN_AFFINITY)
    finally:
        del struggle.ARM_RESTORE_GAP
        data.eq_active[mission.grasp.eq_id] = True


# ── 잡은 뒤 자세 선택지 (Struggle.after_grab, 2026-12-07 가영: 동경 hold_mission 덮어쓰기를 옮김) ──

def _struggle(**kwargs):
    from sim.world.human import Human
    from sim.world.struggle import Struggle

    return Struggle(Human(grip_sites=True), None, facing=.3, **kwargs)


def test_after_grab_defaults_follow_lay_back_and_rejects_unknown_modes():
    assert _struggle().after_grab == 'lay_back'
    assert _struggle(lay_back=False).after_grab == 'stand'
    assert _struggle(lay_back=True, after_grab='supine').after_grab == 'supine'
    with pytest.raises(ValueError):
        _struggle(after_grab='sit')
    struggle = _struggle()
    with pytest.raises(ValueError):
        struggle.after_grab = 'sit'


def test_supine_never_turns_its_back():
    """2026-12-07 가영: 기다리는 동안에도 등을 돌리지 않는다 (배를 보며 헤엄쳐 와 잡음)."""
    struggle = _struggle(after_grab='supine')
    data = None   # 잡기(grasp) 없음 → 배 방향을 모름 → facing 그대로
    struggle.set_waiting(True)
    assert struggle.current_facing(data) == pytest.approx(.3)
    stand = _struggle(after_grab='stand')
    stand.set_waiting(True)
    assert stand.current_facing(data) == pytest.approx(.3)


def _grab_and_tow(after_grab, seconds=6.):
    """잡기 전엔 늘 손잡이 쪽을 보는지 확인하며 잡고, 잡은 뒤 seconds 동안 끈다. (mission, struggle)."""
    import math

    from sim.world.hold_mission import HoldSettings, HoldStage, build_hold_mission
    from sim.world.struggle import Struggle

    mission = build_hold_mission(start=(8., 3.), tow_distance=10., hold=HoldSettings(after_grab=after_grab))
    data = mission.world.data
    struggle = next(part for part in mission.world.parts if isinstance(part, Struggle))
    body = struggle.human.body_id
    while data.time < 60 and mission.stage != HoldStage.TOW and not mission.failed:
        mission.step()
        handle = data.site_xpos[mission.grasp.target_site] - data.xpos[body]
        if not struggle._held(data) and np.linalg.norm(handle[:2]) > .3:
            want = math.atan2(handle[1], handle[0])
            assert abs(math.remainder(struggle.current_facing(data) - want, 2 * math.pi)) < 1e-6
    assert mission.stage == HoldStage.TOW, mission.readings()
    grabbed = float(data.time)
    while data.time < grabbed + seconds:
        mission.step()
    return mission, struggle


def test_prone_faces_slot_axis_after_grab():
    """2026-12-21 채연: prone 은 잡은 뒤 배 앞 방향(홈 축)을 본다. 손잡이 쪽을 보면 비스듬한 채 남아
    파도에 몸통이 홈 다리 모서리에 부딪히거나 끼어 잡기 힘이 튄다 (파도 0.5 m 959 N, 12/21 월미도 파도 5157 N)."""
    import math

    mission, struggle = _grab_and_tow('prone', seconds=1.)
    data = mission.world.data
    rotation = data.xmat[mission.grasp.target_body_id].reshape(3, 3)
    want = math.atan2(rotation[1, 0], rotation[0, 0])
    assert struggle._held(data)
    assert abs(math.remainder(struggle.current_facing(data) - want, 2 * math.pi)) < 1e-6


def test_hold_mission_rejects_supine():
    """2026-12-07 동경: 잡기 구조는 홈 안까지 헤엄쳐 와 앞으로 뻗은 손으로 잡는다. supine(머리 위로 잡고 굴러 눕기)은
    머리가 홈 안쪽 아치에 걸려 잡기 전에 CONTROL_ERROR 라 잡기 구조 선택지에서 뺐다 (Struggle 자세는 그대로)."""
    from sim.world.hold_mission import HoldSettings

    with pytest.raises(ValueError):
        HoldSettings(after_grab='supine')


def test_prone_keeps_facing_the_boat_while_towed():
    """기본 (2026-12-07 가영): 잡은 뒤에도 배 쪽을 보며 엎드려 기울인 채 끌려간다. 머리는 물 위."""
    mission, struggle = _grab_and_tow('prone')
    data = mission.world.data
    body = struggle.human.body_id
    rotation = data.xmat[body].reshape(3, 3)
    handle = data.site_xpos[mission.grasp.target_site] - data.xpos[body]
    toward = handle[:2] / np.linalg.norm(handle[:2])
    assert rotation[:2, 2] @ toward > .3    # 얼굴이 배 쪽 (등이 아님)
    assert rotation[:2, 0] @ toward > .5    # 머리가 배 쪽으로 기울어짐
    head = data.xpos[body] + rotation @ np.asarray(config.Human.HEAD_POS_B)
    assert head[2] - config.WaterParams.SURFACE_Z > .05


def test_hold_mission_hands_its_after_grab_to_the_struggle(held):
    mission, struggle = held
    assert struggle.after_grab == mission.hold.after_grab
    assert 'pose_schedule' not in vars(struggle)   # 인스턴스에서 덮어쓰지 않는다
