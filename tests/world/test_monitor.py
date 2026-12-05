"""모니터링 화면 데이터 (sim/world/monitor.py). 창은 띄우지 않는다."""

from sim.robot.distress import DANGER, NORMAL, WATCH, bathers_track
from sim.world.bathers import LAYOUT
from sim.world.monitor import HanagaeSource, PeopleWatch


def test_people_watch_logs_level_change_and_sorts_risky_first():
    floater = next(b['index'] for b in LAYOUT if b['kind'] == 'float')
    swimmer = next(b['index'] for b in LAYOUT if b['kind'] == 'crawl')
    tracks = {name: {round(o.time, 3): o for o in bathers_track(index, 20.)}
              for name, index in (('float', floater), ('crawl', swimmer))}
    watch = PeopleWatch({name: (name, lambda t, n=name: tracks[n][round(t, 3)], False) for name in tracks})
    for t in sorted(tracks['float']):
        watch.update(t)
    rows = watch.states()
    assert [r.id for r in rows] == ['float', 'crawl']
    assert rows[0].level == WATCH and rows[0].reason and rows[0].since > 0
    assert rows[1].level == NORMAL
    assert any('float 정상 → 의심' in text for _t, text in watch.events)


def test_hanagae_snapshot_has_boat_victim_and_bathers():
    from sim.world.sortie import RescueSortie

    sortie = RescueSortie(skip_intro=True)
    try:
        source = HanagaeSource(sortie)
        while sortie.world.data.time < 8.:
            sortie.step()
            source.update()
        snap = source.snapshot()
    finally:
        sortie.close()
    victim = next(p for p in snap.people if p.is_victim)
    assert victim.level == DANGER and snap.people[0] is victim
    assert len(snap.people) > 5
    assert snap.gps is not None and snap.boat.speed > 0
    assert snap.stage == '항해'
    assert [text for _t, text in snap.events[:2]] == ['단계: 입수', '단계: 항해']
    # 항해 중이면 회전대 카메라 영상이 들어온다
    assert snap.camera is not None and snap.camera.ndim == 3 and snap.camera.shape[2] == 3
    for box in snap.camera_boxes:
        u0, v0, u1, v1 = box.box
        assert u0 < u1 and v0 < v1


def test_camera_boxes_project_person_inside_image():
    import numpy as np

    from sim.robot.distress import Observation
    from sim.robot.person_camera import CameraPose
    from sim.world.monitor import camera_boxes

    pose = CameraPose(np.zeros(3), np.array([1., 0, 0]), np.array([0, 0, 1.]), np.array([0, -1., 0]),
                      focal=600., width=640, height=360)
    person = Observation(0., head=np.array([20., 0, .5]), pelvis=np.array([20., 0, 0]),
                         hands=np.array([[20., .3, .3], [20., -.3, .3]]), feet=np.array([[20., .1, -.8], [20., -.1, -.8]]),
                         face_up=0., surface=0.)
    behind = Observation(0., head=np.array([-20., 0, .5]), pelvis=np.array([-20., 0, 0]),
                         hands=np.zeros((2, 3)) - 20, feet=np.zeros((2, 3)) - 20, face_up=0., surface=0.)
    watch = PeopleWatch({'a': ('A', None, False), 'b': ('B', None, False)})
    watch.last_observation = {'a': person, 'b': behind}
    boxes = camera_boxes(pose, watch)
    assert [b.label for b in boxes] == ['A']
    u0, v0, u1, v1 = boxes[0].box
    assert u0 < 320 < u1 and v0 < 180 < v1 and boxes[0].distance == 20.
