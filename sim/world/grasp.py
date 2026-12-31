"""사람 손으로 자유 강체(배 손잡이)를 잡기·놓기.

사람이 배를 직접 잡는다 → target_body=Names.BOAT_BODY, target_site=배 손잡이 site (sim/world/hold_mission.py).
free_rotation=True 면 잡는 점 한 곳만 손에 묶고 회전은 풀어 둔다 (weld torque scale 0, 고정점 = 잡는 점).
배를 회전까지 고정하면 잡은 뒤 뒤로 눕는 사람(70 kg)을 따라 배(13.7 kg)가 물 밖으로 들려 뒤집혔다.
2026-12-07 튜브 정리: 구명환 기본값·처음부터 쥔 시험(held=True)을 뺐고, ring_* 이름을 target_* 으로 바꿨다.
"""

from dataclasses import dataclass
import math

import numpy as np

from sim import config


@dataclass(frozen=True)
class GraspSettings:
    max_distance: float = .08  # m, 손과 잡는 점 site 간격
    max_relative_speed: float = .1  # m/s, 잡는 점의 상대 속도
    max_relative_angular_speed: float = .5  # rad/s, 급회전 중 강제 결합 방지
    # 잡은 직후 soften_seconds 동안 weld 시간 상수를 soften_timeconst → HumanGrasp.TIMECONST 로 기하급수로 줄인다
    #   (2026-12-24 채연). 팔이 늘어나며 충격을 받는 몫. 단단한 weld 는 잡는 순간 상대 속도를 약 0.01 s 만에 없애
    #   잡기 힘이 상대 속도 1 m/s 당 약 1000~1450 N 튀었다 (파도 속 잡기 0.7 m/s 허용 뒤: 월미도 파도 1.5 m
    #   0.65 m/s → 625 N, 월미도 파도 467 N, 파도 0.15 m 367 N). 이 값으로 193·191·190 N, 대시보드 30개 장면 결과·
    #   완료 시간·놓침 같음. 대가: 부드러운 동안 밀린 자리를 되돌려 잔잔한 물 최대 약 140 → 166 N (99% 값은 거의 같음).
    #   0 이면 끈다
    soften_seconds: float = .2  # s
    soften_timeconst: float = .1  # s, 잡는 순간의 weld 시간 상수

    def __post_init__(self):
        for key, value in vars(self).items():
            if not math.isfinite(value) or value < 0 or (value == 0 and key != 'soften_seconds'):
                raise ValueError('잡기 허용 오차는 유한한 양수여야 합니다 (soften_seconds 만 0 가능).')


class HumanGrasp:
    """전달 신호와 거리·상대 속도를 확인해 비활성 weld를 켠다.

    손가락·팔 관절·접촉의 실제 잡기 동작이 아닌 고정 잡기 근사다.
    build 순서: Human(grip_sites=True) → 잡을 몸체(예: Robot, 손잡이 site 포함) → HumanGrasp.
    """
    REQUIRES = {'max_dt': .002}
    TIMECONST = .02   # s, 잡고 있는 동안 weld 시간 상수 (solref[0])

    def __init__(self, *, target_body, target_site, hand='left', settings=None, free_rotation=False):
        """target_body: 손이 잡을 자유 강체 이름. target_site: 그 몸체의 잡는 점 site 이름.
        free_rotation: 잡는 점 위치만 고정하고 서로 돌 수 있게 둔다 (기본 False = 회전도 고정)."""
        if hand not in ('left', 'right'):
            raise ValueError("hand는 left 또는 right여야 합니다.")
        if not target_body or not target_site:
            raise ValueError('잡을 몸체(target_body)와 잡는 점(target_site) 이름이 필요합니다.')
        self.hand = hand
        self.settings = GraspSettings() if settings is None else settings
        self.hand_name = config.Names.HUMAN_GRIP_L_SITE if hand == 'left' else config.Names.HUMAN_GRIP_R_SITE
        self.target_name = target_site
        self.target_body = target_body
        self.free_rotation = bool(free_rotation)
        self.eq_id = None
        self._model = None
        self._grabbed_at = None   # 마지막으로 잡은 시각 (weld 를 부드럽게 시작한 시각)

    def build(self, spec):
        import mujoco

        for name in (self.hand_name, self.target_name):
            if spec.site(name) is None:
                raise ValueError(f'잡기 제약 생성 전에 {name} site가 필요합니다.')
        equality = spec.add_equality(name=config.Names.HUMAN_GRASP_EQ,
                                     type=mujoco.mjtEq.mjEQ_WELD, objtype=mujoco.mjtObj.mjOBJ_BODY,
                                     name1=spec.site(self.hand_name).parent.name, name2=self.target_body,
                                     active=False)
        equality.data[:] = 0  # 상대 자세 quaternion 0 → MuJoCo가 초기 배치(qpos0)에서 계산
        equality.data[10] = 0 if self.free_rotation else 1  # weld torque scale: 1 = 회전도 고정, 0 = 위치만
        equality.solref[:] = [self.TIMECONST, 1]

    def bind(self, model):
        import mujoco

        self.human_body = model.body(config.Names.HUMAN_BODY).id
        self.target_body_id = model.body(self.target_body).id
        for body in (self.human_body, self.target_body_id):
            joint = int(model.body_jntadr[body])
            if (model.body_parentid[body] != 0 or model.body_jntnum[body] != 1 or joint < 0
                    or int(model.jnt_type[joint]) != int(mujoco.mjtJoint.mjJNT_FREE)):
                raise ValueError('사람과 잡을 몸체는 각각 독립된 자유 강체여야 합니다.')
        self.hand_site = model.site(self.hand_name).id
        self.target_site = model.site(self.target_name).id
        self.grasp_body = int(model.site_bodyid[self.hand_site])
        ancestor = self.grasp_body
        while ancestor != 0 and ancestor != self.human_body:
            ancestor = int(model.body_parentid[ancestor])
        if (ancestor != self.human_body or model.site_bodyid[self.target_site] != self.target_body_id):
            raise ValueError('손·잡는 점 site의 소유 몸체를 확인하세요.')
        self.eq_id = model.equality(config.Names.HUMAN_GRASP_EQ).id
        self._initial_data = model.eq_data[self.eq_id].copy()
        self._model = model

    def _check(self, model):
        if model is not self._model or self.eq_id is None:
            raise ValueError('이 모델에 build·bind된 잡기 제약이 필요합니다.')

    def is_held(self, data):
        if self.eq_id is None:
            raise RuntimeError('HumanGrasp.bind를 먼저 호출하세요.')
        return bool(data.eq_active[self.eq_id])

    def metrics(self, model, data):
        """호출 전 mj_forward로 현재 위치·속도를 갱신한다."""
        import mujoco

        self._check(model)
        velocities = []
        for site in (self.hand_site, self.target_site):
            velocity = np.empty(6)
            mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_SITE, site, velocity, 0)
            velocities.append(velocity)
        return dict(held=self.is_held(data),
                    distance=float(np.linalg.norm(data.site_xpos[self.hand_site] - data.site_xpos[self.target_site])),
                    relative_speed=float(np.linalg.norm(velocities[0][3:] - velocities[1][3:])),
                    relative_angular_speed=float(np.linalg.norm(velocities[0][:3] - velocities[1][:3])))

    def try_grab(self, model, data, *, delivery_ready=False):
        """전달 완료 신호가 있어도 손 근처·저속일 때만 연결한다. 위치·속도는 변경하지 않는다.

        호출 전 mj_forward, 호출 후 힘을 읽기 전 다시 mj_forward가 필요하다.
        """
        self._check(model)
        if not isinstance(delivery_ready, bool):
            raise ValueError('delivery_ready는 bool 신호여야 합니다.')
        if self.is_held(data):
            return True
        if not delivery_ready:
            return False
        if not np.isfinite(data.qpos).all() or not np.isfinite(data.qvel).all():
            return False
        state = self.metrics(model, data)
        if not all(math.isfinite(state[key]) for key in ('distance', 'relative_speed', 'relative_angular_speed')):
            return False
        if (state['distance'] > self.settings.max_distance
                or state['relative_speed'] > self.settings.max_relative_speed
                or state['relative_angular_speed'] > self.settings.max_relative_angular_speed):
            return False
        # 초기 배치가 아니라 실제 받은 순간의 상대 자세를 유지한다.
        rotation = data.xmat[self.grasp_body].reshape(3, 3)
        relative_position = rotation.T @ (data.xpos[self.target_body_id] - data.xpos[self.grasp_body])
        inverse = data.xquat[self.grasp_body] * np.array([1, -1, -1, -1])
        import mujoco
        relative_quaternion = np.empty(4)
        mujoco.mju_mulQuat(relative_quaternion, inverse, data.xquat[self.target_body_id])
        model.eq_data[self.eq_id, :3] = 0
        if self.free_rotation:
            # 고정점(anchor) = 잡는 점 (대상 몸체 좌표). 손 몸체 좌표에서는 지금 잡는 점이 있는 자리
            model.eq_data[self.eq_id, :3] = model.site_pos[self.target_site]
            relative_position = rotation.T @ (data.site_xpos[self.target_site] - data.xpos[self.grasp_body])
        model.eq_data[self.eq_id, 3:6] = relative_position
        model.eq_data[self.eq_id, 6:10] = relative_quaternion
        data.eq_active[self.eq_id] = True
        self._grabbed_at = float(data.time)
        self._soften(model, data)
        return True

    def _soften(self, model, data):
        """잡은 뒤 soften_seconds 동안 weld 시간 상수를 soften_timeconst → TIMECONST 로 줄인다 (GraspSettings 주석)."""
        settings, timeconst = self.settings, self.TIMECONST
        if self._grabbed_at is not None and settings.soften_seconds > 0 and self.is_held(data):
            x = min(1., max(0., (data.time - self._grabbed_at) / settings.soften_seconds))
            timeconst = settings.soften_timeconst * (self.TIMECONST / settings.soften_timeconst) ** x
            if x >= 1:
                self._grabbed_at = None
        else:
            self._grabbed_at = None   # 다 줄였거나, 다른 곳에서 eq_active 로 놓았다
        model.eq_solref[self.eq_id, 0] = timeconst

    def release(self, model, data):
        """놓기. 힘을 읽기 전 mj_forward로 제약 상태를 갱신한다."""
        self._check(model)
        was_held = self.is_held(data)
        data.eq_active[self.eq_id] = False
        self._grabbed_at = None
        model.eq_solref[self.eq_id, 0] = self.TIMECONST
        return was_held

    def reset(self, model, data):
        self.release(model, data)
        model.eq_data[self.eq_id] = self._initial_data
        data.eq_active[self.eq_id] = False

    def add_forces(self, model, data, acc):
        """잡기 제약 힘은 엔진이 계산한다. 외력에 중복 합산하지 않는다. 매 스텝 잡은 직후 weld 강도만 고친다."""
        if self._grabbed_at is not None:
            self._check(model)
            self._soften(model, data)
