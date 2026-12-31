"""[시험용] 물에 빠진 사람의 발버둥: 선 자세로 허우적대기 (가영, 2026-11-20, 브랜치 dev/kayoung-weather).

사람은 누워 떠 있지 않고 물속에 선 자세(머리·어깨만 물 밖)로 발버둥 친다.
  자세: 시작할 때 몸을 세워 놓고 (몸 긴 축 = 위), 선헤엄으로 버티는 토크로 세운 채 유지한다. 얼굴은 facing 방향
        (배가 오는 쪽)을 본다. 구명환을 잡으면 LAY_SECONDS 동안 뒤로 눕고, 견인 내내 누운 자세를 유지한 채 끌려간다.
  물리: 선헤엄으로 머리를 물 위로 받치는 힘, 몸통에 위아래로 출렁이는 힘(머리가 물 위아래로 오르내림)과 좌우·앞뒤로 흔들리는 기울기를 더한다.
  화면: 팔은 수면에서 물을 휘저으며 내리치고, 다리는 물속에서 번갈아 찬다. 팔다리 고정 형상(누운 자세용)은
        그대로 두고(부력·접촉 유지) 화면에서만 숨긴 뒤 움직이는 팔다리를 그린다. 관절 팔(articulated_arms)은
        쓰지 않는다: buoyancy.body_voxels가 관절로 붙은 팔 몸체를 사람 부피에서 빼서 사람이 가라앉기 때문.
  잡는 손: 손 잡기 점(grip site)을 선 자세에서 손이 있는 곳(수면 근처, 몸 옆)으로 옮긴다. 배는 이 점을 겨눈다.
제자리: 발버둥 치는 동안 처음 자리로 되돌리는 약한 수평 힘(선헤엄으로 버티기)을 더해 떠밀려 가지 않는다.
공황 주기: PANIC_PERIOD마다 허우적대다 힘이 빠져 머리까지 잠기고(두 팔을 위로 뻗음) 헐떡이며 치고 올라온다. 좌우로 두리번거린다.
살려달라는 손짓: HELP_PERIOD마다 HELP_SECONDS 동안 오른팔을 머리 위로 높이 들어 좌우로 흔들고, 머리 위에 HELP! 글자를
  띄운다 (MuJoCo 화면 글꼴이 한글을 지원하지 않아 영어). 나머지 시간은 두 팔로 물을 휘젓는다.
잡을 곳(배 손잡이)이 손 가까이 오면 잦아들고 (잡기 상대 속도 조건을 지키려고), 손으로 잡으면 멈춘다.
2026-12-07 태수 MakeHuman 몸: 화면의 익수자는 MakeHuman 몸 skin 이다 (sim/world/mh_body.py). 몸통 뼈 = 물리 사람 몸체,
  팔다리 8토막 = 사람 몸체에 관절 없이 붙인 화면 전용 몸체 (f'human_skin_{토막}', 질량·접촉·자유도 없음)이고
  limb_points 자세로 model.body_pos·body_quat 를 옮긴다 (표시점 site_pos 와 같은 방식). 몸에 붙어 있으므로
  물리를 돌리지 않아도(카메라 시험 등) 팔다리가 몸을 따라온다.
  물리 사람 형상(부력·접촉·손 잡기 점)은 그대로 두고 화면에서만 숨긴다. 팔다리 자리는 MakeHuman 뼈대 비율이다
  (limb_points·자세추정 점). 손 잡기 점(물리)은 예전 형상(config.Human) 손끝 그대로.
2026-12-07 튜브 정리: 구명환 발사대 확인(_mount_eq)을 뺐고 grasp.ring_site → grasp.target_site. 아래 주석의 '구명환'은
만들 때 기준이고, 지금 잡는 곳은 배 손잡이 (hold_mission).

몸 좌표 (Human과 같음): +x 머리 쪽, +y 왼쪽, +z 얼굴 쪽. 선 자세에서는 +x가 위, +z가 앞이다.
"""

import math

import numpy as np

from sim import config


class Struggle:
    REQUIRES = {}
    FREQUENCY = 2.0         # 발버둥 빠르기 [Hz]. .9 → 1.5 → 2.0 (2026-11-23: 다급해 보이게, 팔 한 번 내리치는 주기 약 0.5초)
    LEG_FREQUENCY = 1.1     # 다리 페달 빠르기 [Hz]. 팔과 따로, 더 느리게 (다리는 무겁다, 시험용 가정값)
    # 2026-11-23 가영: 걸어 나오는 것처럼 보여서 더 허우적대게 — 더 낮게 잠기고, 불규칙하게 크게 출렁이고, 더 흔들린다.
    HEAVE_FORCE = 160.0     # 위아래 출렁임 힘 진폭 [N]. 110 → 160: 머리가 수면에 잠겼다 나왔다 한다 (시험용 가정값)
    SWAY = .22              # 좌우·앞뒤로 흔들리는 기울기 [rad]. .12 → .22 (시험용 가정값)
    POSE_STIFFNESS = 400.0  # 자세 유지 [N·m/rad] (선헤엄으로 버티기, 시험용 가정값)
    POSE_DAMPING = 120.0    # [N·m/(rad/s)]
    POSE_MAX = 250.0        # 자세 유지 토크 상한 [N·m]
    TREAD_HEAD_Z = .10      # 선헤엄으로 받치는 머리 중심 높이: 수면 위 [m]. .18 → .10: 얼굴이 겨우 물 밖, 어깨는 물속
    TREAD_STIFFNESS = 400.0 # 선헤엄 받침 [N/m] (시험용 가정값)
    TREAD_DAMPING = 120.0   # [N/(m/s)]
    TREAD_MAX = 160.0       # 선헤엄 받침 힘 상한 [N] (위로만)
    # 구명환을 잡은 뒤 뒤로 눕는 시간 [s] (선 채로 끌리면 물 저항이 커 견인이 느려진다). 2.5 → 1.5 (2026-11-25)
    # 2026-11-25 가영 '허우적 사람 견인이 느림': 예전엔 누운 뒤 2초에 걸쳐 자세 유지 토크를 풀었는데, 그러면 다리가 가라앉아
    #   몸이 다시 반쯤 섰다 (견인 중 세로에서 평균 57°, 가만히 있는 사람은 89°). 선 몸이 물을 정면으로 받아 견인이 29.1초
    #   (가만히 있는 사람 21.5초, calm). 견인 내내 누운 자세를 유지하고 눕는 시간을 줄이면 82° · 24.6초, 머리는 물 밖 그대로.
    LAY_SECONDS = 1.5
    START_DEPTH = .53       # 선 자세 시작 높이: 몸 원점(허리)이 수면 아래 이만큼 [m]. 머리 중심이 TREAD_HEAD_Z 근처
    HOLD_STIFFNESS = 40.0   # 제자리 유지 [N/m]: 처음 자리에서 떨어진 거리만큼 되돌리는 힘 (시험용 가정값)
    HOLD_DAMPING = 60.0     # 제자리 유지 감쇠 [N/(m/s)]
    HOLD_MAX = 25.0         # 제자리 유지 힘 상한 [N]: 사람이 헤엄쳐 낼 만한 정도. 파도·줄에 끌리는 것까지 막지는 않는다
    HELP_PERIOD = 4.0       # 살려달라는 손짓 주기 [s]. 6 → 4 (2026-11-23: 더 자주 구조 요청)
    HELP_SECONDS = 2.5      # 그중 손을 들고 흔드는 시간 [s]
    HELP_WAVE = 1.4         # 들어 올린 손을 흔드는 빠르기 [Hz]
    # 공황 주기 (2026-11-23, 긴박해 보이게): PANIC_PERIOD마다 허우적대다(FRANTIC) → 힘이 빠져 가라앉고(SINK, 머리가 물에 잠김)
    #   → 헐떡이며 세게 치고 올라온다(GASP). 시험용 가정값.
    PANIC_PERIOD = 7.0      # [s]
    SINK_START = 5.0        # 주기 안에서 가라앉기 시작하는 때 [s]
    SINK_SECONDS = 1.3      # 가라앉는 시간 [s]: 선헤엄 받침이 SINK_LIFT 배로 줄어 머리가 수면 아래로
    SINK_LIFT = .1          # 가라앉는 동안 남는 선헤엄 받침 비율
    SINK_PUSH = 60.0       # 가라앉는 동안 아래로 잠기는 힘 [N] (힘이 빠져 물에 빨려 들어가는 것을 흉내, 시험용 가정값)
    GASP_BOOST = 1.5        # 올라오며 헐떡일 때 동작 크기 배율
    # 구명환을 잡은 뒤 (2026-11-23 가영: 잡은 뒤 물에 잠기지 않게): 사람이 구명환에 매달려 머리를 물 밖에 유지하는 힘.
    #   머리 점에 위로만 건다 (뒤로 누워도 머리 쪽이 들림). 견인이 끝날 때까지 유지. 시험용 가정값.
    HELD_HEAD_Z = .14       # 잡은 뒤 유지할 머리 중심 높이: 수면 위 [m]
    HELD_STIFFNESS = 1200.0 # [N/m]
    HELD_DAMPING = 250.0    # [N/(m/s)]
    HELD_MAX = 450.0        # 위로 받치는 힘 상한 [N]
    LEAN = math.radians(20)  # 발버둥 중 몸을 앞으로 기울이는 각 (헤엄치려는 자세, 시험용 가정값)
    LOOK = .45              # 도움을 찾아 좌우로 두리번거리는 몸 돌림 [rad]
    CALM_DISTANCE = (.6, 1.8)   # 구명환-손 거리가 이 범위 [m] 안으로 들어오면 발버둥이 1 → 0으로 잦아든다
    # 팔 뻗기 (2026-12-01 가영: 하나개에서 카메라 조준이 0.58 m 빗나가 잡는 거리 0.45 m 밖에 떨어져 STAGE_TIMEOUT).
    #   물에 떨어진 구명환이 손에서 REACH_RANGE [m] 안이면 그쪽으로 잡는 팔을 뻗고, 몸을 천천히 헤엄쳐 다가간다.
    #   다가가는 속도는 가까울수록 줄인다 (잡기 상대 속도 조건 0.25 m/s 를 지키려고). 시험용 가정값.
    REACH_RANGE = 2.0       # [m] 이 거리 안에 떨어진 구명환에 손을 뻗는다
    REACH_FADE = .3         # [m] REACH_RANGE 바깥쪽 끝에서 뻗는 정도가 0 → 1로 바뀌는 폭
    REACH_SPEED = .3        # 다가가는 최대 수평 속도 [m/s] (지친 사람의 헤엄)
    REACH_SLOW = .4         # 다가가는 속도 = min(REACH_SPEED, REACH_SLOW × 거리) [1/s]
    REACH_DAMPING = 150.0   # 목표 속도를 따라가는 힘 [N/(m/s)]
    REACH_MAX = 60.0        # 헤엄치는 힘 상한 [N]
    LANDED_HEIGHT = .15     # 구명환 중심이 수면 위 이 높이 [m] 아래면 물에 떨어졌다고 본다 (날아오는 중엔 안 뻗음)
    # 손으로 쥐기 (2026-12-01 가영: "자석처럼 얼굴에 탁 붙는다"). HumanGrasp 는 손에서 0.45 m 안이면 그 순간 자리
    #   그대로 몸에 고정한다 → 하나개에서 구명환 잡는 점이 얼굴 앞 0.24 m, 손에서 0.45 m 떨어진 채 끌려갔다.
    #   잡은 뒤 GRIP_PULL_SECONDS 동안 고정 위치(weld 상대 위치)를 옮겨 구명환 잡는 점을 손 잡기 점으로 끌어온다.
    #   구명환 기울기는 잡은 순간 그대로. grasp.py(공용)는 고치지 않고 여기서 weld 값만 옮긴다.
    GRIP_PULL_SECONDS = .5
    # 놓친 뒤(견인 중 손 놓침, hold_mission 2026-12-10) 팔 고정 형상 ↔ 배 접촉을 되돌리는 손 ↔ 잡는 점 거리 [m].
    #   홈 안에서 놓치자마자 옆으로 뻗은 팔이 홈 다리와 겹친 채 접촉이 켜지면 크게 튕겨 나간다 → 홈 밖으로 멀어진 뒤에
    #   되돌린다. 그 전에 다시 잡으면 그대로 둔다 [시험값]
    ARM_RESTORE_GAP = 1.0
    # 배 손잡이를 잡은 뒤 팔 (2026-12-07 가영, 동경 요청): 두 손을 손 잡기 점(HoldGrip 이 머리 위로 옮긴 자리)에 모아
    #   손잡이를 쥔 모습으로 그린다. 옆으로 뻗은 부력용 팔 형상은 잡은 동안 배와 부딪히지 않는다 (Contacts.HELD_ARM,
    #   홈 안으로 끌려 들어갈 때 홈 다리에 걸리던 문제). 손이 모이는 시간은 GRIP_PULL_SECONDS.
    # 두 손 사이 간격의 절반 [m] (손잡이를 두 손으로 나란히 쥠, 화면 표시만). 배 옆면 손잡이가 있으면 안 쓴다
    HOLD_HAND_GAP = .05
    # 2026-12-22 가영 (회의): 화면의 두 손은 홈 앞끝 가운데 빈 곳이 아니라 배 바깥 옆면 앞쪽 주황 고리 손잡이를 하나씩 쥔다.
    #   물리 잡는 점(Hull.GRIP_POINT_B)은 그대로 — 두 앞 손잡이의 가운데와 같은 x·y 라 견인 힘은 같다.
    # 손목 → 손바닥 가운데 [m] (MakeHuman 손바닥 메시 평균, 손가락 빼고, 아래팔 방향, 2026-12-22 측정)
    HOLD_PALM = .060
    # 옆면 손잡이를 쥘 때: 손바닥 가운데를 막대 가운데에서 바깥으로 이만큼 둔다 [m] (막대 반지름 0.013 + 손바닥 반 두께)
    HOLD_PALM_GAP = .028
    # 쥔 손가락 각 [rad]: 네 손가락(한 토막)을 손바닥 쪽으로 굽혀 막대를 감싼다. 손가락 뿌리가 막대보다 4.8 cm 앞이라
    #   90° 면 손가락이 막대를 뚫고, 120° 면 막대 너머 2.7 cm 로 지나가며 손끝이 배 옆면에 닿지 않는다 (2026-12-22 계산)
    HOLD_CURL = math.radians(120)
    # 잡은 뒤 화면 팔을 늘일 수 있는 최대 배수 (MakeHuman 팔이 손잡이에 못 미칠 때만)
    HOLD_STRETCH = 1.15
    # 팔 쉬는 자세 (선 자세 몸 좌표 각도 [rad]): 옆으로 뻗어 수면 근처에서 약간 앞으로. 손 잡기 점이 여기 손끝에 온다.
    ARM_REST = dict(lift=.05, swing=.35, bend=.35)
    LIMBS = ('arm_l', 'arm_r', 'forearm_l', 'forearm_r', 'hand_l', 'hand_r',
             'leg_l', 'leg_r', 'shin_l', 'shin_r', 'foot_l', 'foot_r')
    SKIN, SHIRT, TROUSERS, SHOES = (.78, .55, .40, 1), (.95, .74, .12, 1), (.10, .14, .26, 1), (.055, .065, .075, 1)   # human.py 와 같은 색

    # 잡은 뒤 자세 (2026-12-07 가영: 동경 hold_mission 이 pose_schedule 을 덮어쓰던 것을 여기 선택지로 옮김)
    #   'stand'    선 자세 유지 토크·선헤엄 받침 그대로 끌려간다 (2026-12-04 태수 no_tube 구조)
    #   'lay_back' LAY_SECONDS 동안 뒤로 눕히고 누운 자세를 붙잡는다 (구명환 견인 때 쓰던 것)
    #   'free'     잡은 뒤 자세를 붙잡지 않는다: 자세 유지·선헤엄이 빠지고 머리 받침(_hold_head_up)만 남는다
    #   'supine'   잡기 전에는 배(손잡이)를 보며 헤엄쳐 와 머리 위로 잡고, 잡은 뒤엔 free 처럼 자세를 풀되 몸 긴 축으로만
    #              굴러(ROLL_*) 등을 대고 눕는다 (머리가 배 쪽, 얼굴이 하늘). 잡는 점이 머리 위 몸 축 가까이(z −0.15)라
    #              굴러도 잡는 점이 조금만 움직여 배가 덜 휘둘린다. (2026-12-07 가영: 예전엔 기다리는 동안 등을 배 쪽으로
    #              돌렸다. 잡은 뒤 몸 전체를 돌리면 잡는 점이 1 m 휘둘러 배가 1초에 180° 돌았다 — 동경 측정)
    #              스크래치 측정 (빈 바다 (8, 3), 잔잔): 등 돌림 41.2 s·배 기울기 32° → 배 보며 잡기 40.0 s·29°,
    #              얼굴 위 0.91, 잡고 6초 뒤 머리 수면 위 0.065 m (z 값별 측정은 hold_mission.HOLD_GRIP_B 주석) [시험값]
    #   'prone'    (2026-12-07 가영, 기본) 배를 보며 헤엄쳐 와 얼굴 앞·머리 위(z +0.3)로 잡고, 잡은 뒤에도 배(손잡이)를
    #              보며 끌려간다: 몸을 배 쪽으로 PRONE_LEAN 만큼 엎드려 기울인 자세를 붙잡는다 (선 자세는 배를 들어
    #              올리고, 다 엎드리면 머리가 낮아짐). 이 몸 모델은 목이 없어 얼굴이 몸과 함께 아래(약 60°)를 본다.
    #              스크래치 측정 (빈 바다 (8, 3), 잔잔, 잡고 6초 뒤부터): 기울기 45° 머리 수면 위 0.073 m·배 8° /
    #              60° 0.104 m·12°·36.9 s / 30° 0.052 m·12° / z +0.15·30° 견인 0 m/s (배 33°) [시험값]
    #   동경 측정(홈 앞끝 손잡이, 잔잔한 물, 견인 목표 1.2 m/s): stand 0 m/s(배를 41° 들어 올림) · free 1.04 m/s(엎드려
    #   얼굴이 물속) · supine 1.02 m/s(얼굴 위, 머리 수면 위 0.14 m). 어느 것을 쓸지는 HoldSettings.after_grab 이 정한다.
    AFTER_GRAB = ('stand', 'lay_back', 'free', 'supine', 'prone')
    PRONE_LEAN = math.radians(60)   # prone 잡은 뒤 몸을 배 쪽으로 기울이는 각 (0 = 선 자세, 90° = 다 엎드림) [시험값]
    ROLL_STIFFNESS = 150.0  # supine 잡은 뒤 얼굴을 위로 굴리는 토크 [N·m/rad] (몸 긴 축으로만, 시험값)
    ROLL_DAMPING = 40.0     # [N·m/(rad/s)]
    ROLL_MAX = 200.0        # [N·m]

    def __init__(self, human, grasp, *, facing=0.0, seed=0, lay_back=True, after_grab=None):
        """facing: 선 자세에서 얼굴이 보는 수평 방향 [rad] (월드).
        after_grab: 잡은 뒤 자세 (AFTER_GRAB 중 하나). 생략하면 lay_back 으로 정한다 (True → 'lay_back', False → 'stand').
        lay_back: 예전 인자 (after_grab 을 주면 무시)."""
        if human.articulated_arms:
            raise ValueError("발버둥은 고정 팔 사람 모델에 쓴다 (관절 팔은 부력에서 빠짐).")
        self.human, self.grasp = human, grasp
        self.facing = float(facing)
        self.after_grab = after_grab if after_grab is not None else ('lay_back' if lay_back else 'stand')
        self._waiting = False       # 배가 가까이 와 잡기를 기다리는 중 (set_waiting)
        self.phase = np.random.default_rng(seed).uniform(0, 2 * math.pi)
        self.limb_geoms = {}
        self._hidden = False
        self._home = None
        self._home_time = None
        # 떠 있는 사람이 흘러가는 속도 함수 (위치 [월드], 시각) -> 월드 속도 [m/s]. 해류가 켜지면 Current.attach 가 넣는다
        #   (sim.water.current). None 이면 예전처럼 제자리 = 처음 자리 (땅 기준).
        self.drift = None
        self._held_since = None
        self._grip_from = None
        self._model = None
        self._keypoint_sites = {}   # 팔다리 12점 이름 → site 번호 (sync_keypoints)
        self._skin_bodies = {}      # MakeHuman 팔다리 뼈 → 몸체 번호 (sync_skin)
        self._skin_time = None      # 마지막으로 팔다리 뼈를 옮긴 시뮬 시각
        self._arm_contacts = {}     # 팔 고정 형상 geom → 원래 (contype, conaffinity)
        self._arms_free = False     # 잡은 뒤 팔 ↔ 배 접촉을 껐는지
        self._handle_bars = ()      # 잡은 뒤 두 손이 쥐는 배 옆면 손잡이 geom (bind 때 찾음)

    @property
    def after_grab(self):
        return self._after_grab

    @after_grab.setter
    def after_grab(self, mode):
        if mode not in self.AFTER_GRAB:
            raise ValueError(f"after_grab 은 {self.AFTER_GRAB} 중 하나여야 합니다 (지금 {mode!r}).")
        self._after_grab = mode

    @property
    def lay_back(self):
        """잡은 뒤 눕히는지 (예전 이름, after_grab == 'lay_back')."""
        return self._after_grab == 'lay_back'

    def set_waiting(self, waiting):
        """배가 가까이 와 잡기를 기다리는지 알려 준다 (hold_mission 이 잡기 대기 중 자리를 고정할 때 True).
        자세는 바꾸지 않는다 (2026-12-07 가영: supine 도 등을 돌리지 않고 배를 보며 잡음). 기록용으로만 남김."""
        self._waiting = bool(waiting)

    def current_facing(self, data):
        """지금 얼굴이 보는 수평 방향 [rad]. supine·prone 이면 잡기 전엔 배 손잡이(잡는 점) 쪽, prone 은 잡은 뒤
        배 앞 방향(홈 축), 그 밖엔 facing."""
        if self.grasp is None or data is None:
            return self.facing
        if self._after_grab == 'prone' and self._held(data):
            # 잡은 뒤엔 홈 축을 본다 (2026-12-21 채연). 손잡이 쪽을 보면 손잡이를 축으로 비스듬한 채 남아,
            #   파도에 배가 돌면 몸통이 홈 입구 다리 모서리에 부딪히거나 끼어 잡기 힘이 튄다 (홈 폭 0.50 m, 몸통 폭 0.38 m)
            #   (빈 바다 파도 0.5 m: 왼쪽 다리에 0.07 s 부딪혀 959 N → 이 값 다리에 안 닿고 281 N. 12/21 사인파 월미도는 배와
            #   14° 틀어진 채 오른쪽 다리에 0.14 s 끼어 4700 N대(최대 4790 N) 였고 이 값으로 430 N. #73 불규칙 파도 뒤 월미도는 둘 다
            #   다리에 안 닿고 약 470 N). 몇 도부터 걸리는지는 배와의 거리·파도에 따라 달라 정해진 각도가 없다
            rotation = data.xmat[self.grasp.target_body_id].reshape(3, 3)
            return math.atan2(rotation[1, 0], rotation[0, 0])
        if not (self._after_grab == 'prone' or (self._after_grab == 'supine' and not self._held(data))):
            return self.facing
        body, target = data.xpos[self.human.body_id], data.site_xpos[self.grasp.target_site]
        dx, dy = target[0] - body[0], target[1] - body[1]
        if dx * dx + dy * dy < 1e-6:
            return self.facing
        return math.atan2(dy, dx)

    # ── 조립 ──────────────────────────────────────────────
    def build(self, spec):
        """사람 시작 자세를 세우고, 손 잡기 점을 선 자세의 손끝으로 옮긴다 (Human 부품 다음에 조립)."""
        body = spec.body(config.Names.HUMAN_BODY)
        if body is None or self.human.length_scale is None:
            raise ValueError("Struggle은 Human 다음에 조립해야 합니다.")
        # 월드 회전 = 수평 회전(yaw) · y축 -90° (몸 +x → 위, 몸 +z(얼굴) → 수평). 얼굴이 facing을 보려면 yaw = facing + π.
        yaw = self.facing + math.pi
        q_yaw = np.array([math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)])
        q_up = np.array([math.cos(-math.pi / 4), 0, math.sin(-math.pi / 4), 0])
        body.quat[:] = self._quat_mul(q_yaw, q_up)
        body.pos[2] = config.WaterParams.SURFACE_Z - self.START_DEPTH
        s = self.human.length_scale
        for side, name in (('l', config.Names.HUMAN_GRIP_L_SITE), ('r', config.Names.HUMAN_GRIP_R_SITE)):
            site = spec.site(name)
            if site is not None:
                _, _, wrist, direction = self._arm_points(side, s, **self.ARM_REST, physics=True)
                site.pos[:] = wrist + .04 * s * direction
        self._build_skin(spec)

    SKIN_BODY = 'human_skin'    # 화면용 팔다리 뼈 몸체 이름 앞부분 (사람 몸체의 자식, 관절 없음)

    def _build_skin(self, spec):
        """MakeHuman 몸 skin: 몸통 뼈 = 물리 사람 몸체, 팔다리 = 그 몸체에 관절 없이 붙인 화면 전용 몸체
        (geom 이 없어 질량·접촉·부력이 없다). 처음 자리는 쉬는 자세."""
        from sim.world import mh_body

        human = self.human
        torso = spec.body(config.Names.HUMAN_BODY)
        skeleton = mh_body.skeleton(human.length_scale)
        bones = {'torso': config.Names.HUMAN_BODY}
        for bone in mh_body.BONES[1:]:
            bones[bone] = torso.add_body(name=f'{self.SKIN_BODY}_{bone}', pos=skeleton.bind(bone)).name
        variant = 'female' if human.size == 'small' else 'male'
        colors = mh_body.palette(self.SHIRT, self.TROUSERS, skin=self.SKIN, shoes=self.SHOES, legs='full')
        mh_body.add_person(spec, config.Names.HUMAN_BODY, bones, colors, variant=variant,
                           s=human.length_scale, g=human.girth_scale)

    @staticmethod
    def _quat_mul(a, b):
        w1, x1, y1, z1 = a
        w2, x2, y2, z2 = b
        return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                         w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])

    def bind(self, model):
        names = config.Names
        detail = names.HUMAN_DETAIL_PREFIX
        full = {'arm_l': names.HUMAN_ARM_L_GEOM, 'arm_r': names.HUMAN_ARM_R_GEOM,
                'leg_l': names.HUMAN_LEG_L_GEOM, 'leg_r': names.HUMAN_LEG_R_GEOM}
        self.limb_geoms = {limb: model.geom(full.get(limb, f"{detail}_{limb}")).id for limb in self.LIMBS}
        self._arm_contacts = {self.limb_geoms[limb]: (int(model.geom_contype[self.limb_geoms[limb]]),
                                                      int(model.geom_conaffinity[self.limb_geoms[limb]]))
                              for limb in self.LIMBS if limb.startswith(('arm', 'forearm', 'hand'))}
        self._arms_free = False
        import mujoco
        self._model = model
        # 배 앞쪽 양옆 주황 고리 손잡이 막대 (hull_visual 이 그린 것). 없으면 () → 두 손을 잡는 점에 모은다
        from sim.robot.hull_visual import PREFIX
        bars = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f'{PREFIX}handle_{side}0_bar') for side in 'lr']
        self._handle_bars = tuple(bars) if min(bars) >= 0 else ()
        from sim.world import keypoints, mh_body
        # 물리 사람 형상은 화면에서 숨긴다 (MakeHuman skin 이 그린다). 눈알(mh_eye)만 남긴다
        human = model.body(names.HUMAN_BODY).id
        for gid in np.nonzero(model.geom_bodyid == human)[0]:
            if '_mh_eye_' not in (model.geom(gid).name or ''):
                model.geom_rgba[gid, 3] = 0.
        self._hidden = True
        self._skin_bodies = {}
        for bone in mh_body.BONES[1:]:
            body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f'{self.SKIN_BODY}_{bone}')
            if body >= 0:
                self._skin_bodies[bone] = body
        self._skin_time = None
        # 얼굴 5점을 MakeHuman 얼굴 자리로
        for name, pos in mh_body.skeleton(self.human.length_scale).face.items():
            site = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, keypoints.site_name(names.HUMAN_BODY, name))
            if site >= 0:
                model.site_pos[site] = pos
        self._keypoint_sites = {}
        for side in ('l', 'r'):
            for joint in keypoints.LIMB_JOINTS:
                name = keypoints.joint_name(side, joint)
                site = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, keypoints.site_name(names.HUMAN_BODY, name))
                if site >= 0:
                    self._keypoint_sites[name] = site

    def reach(self, data):
        """(뻗는 정도 0~1, 손 → 잡는 점 벡터 [월드]). 잡는 점이 수면 근처이고 손에서 REACH_RANGE 안일 때만 뻗는다.
        잡았거나 잡는 점이 수면 위로 높이 있으면 0."""
        if self.grasp is None or self._model is None or self._held(data):
            return 0., None
        ring = data.site_xpos[self.grasp.target_site]
        if ring[2] > config.WaterParams.SURFACE_Z + self.LANDED_HEIGHT:
            return 0., None
        gap = ring - data.site_xpos[self.grasp.hand_site]
        distance = float(np.linalg.norm(gap[:2]))
        x = float(np.clip((self.REACH_RANGE - distance) / self.REACH_FADE, 0., 1.))
        return x * x * (3 - 2 * x), gap

    # ── 물리 ──────────────────────────────────────────────
    def panic(self, t):
        """(동작 크기 배율, 가라앉는 정도 0~1). t = 위상이 더해진 시간 [s]."""
        x = t % self.PANIC_PERIOD
        end = self.SINK_START + self.SINK_SECONDS
        if x < self.SINK_START:
            return 1.0, 0.0
        if x < end:
            u = (x - self.SINK_START) / self.SINK_SECONDS
            sink = math.sin(math.pi * min(u * 1.6, 1.) / 2)          # 빠르게 힘이 빠지고 그대로 잠김
            return 1. - .6 * sink, sink
        u = (x - end) / (self.PANIC_PERIOD - end)                   # 헐떡이며 치고 올라옴 → 다시 허우적
        return 1. + (self.GASP_BOOST - 1.) * math.sin(math.pi * u), 0.0

    def _held(self, data):
        return self.grasp is not None and self.grasp.is_held(data)

    def _set_arms_free(self, free):
        """잡은 동안 팔 고정 형상(옆으로 뻗은 부력용 팔)이 배와 부딪히지 않게 한다. 지형 접촉·부력은 그대로.
        화면의 팔은 두 손을 손 잡기 점에 모아 손잡이를 쥔 모습으로 따로 그린다. 놓으면 원래 접촉으로 되돌린다."""
        if free == self._arms_free or self._model is None:
            return
        model = self._model
        for gid, (contype, conaffinity) in self._arm_contacts.items():
            if free:
                model.geom_contype[gid], model.geom_conaffinity[gid] = config.Contacts.HELD_ARM
            else:
                model.geom_contype[gid], model.geom_conaffinity[gid] = contype, conaffinity
        self._arms_free = free

    def _grip_gap(self, data):
        """손 잡기 점 ↔ 잡는 점 거리 [m]."""
        return float(np.linalg.norm(data.site_xpos[self.grasp.hand_site] - data.site_xpos[self.grasp.target_site]))

    def hold_weight(self, data):
        """잡은 뒤 두 손을 손 잡기 점으로 모은 정도 0~1 (GRIP_PULL_SECONDS 동안 부드럽게 0 → 1). 안 잡았으면 0."""
        if not self._held(data) or self._held_since is None:
            return 0.
        x = float(np.clip((data.time - self._held_since) / self.GRIP_PULL_SECONDS, 0., 1.))
        return x * x * (3 - 2 * x)

    def hold_grip_point(self):
        """잡은 뒤 두 손이 손잡이를 쥐는 자리 = 잡는 손 잡기 site [몸 좌표]."""
        return np.array(self._model.site_pos[self.grasp.hand_site], dtype=float)

    def intensity(self, data):
        """발버둥 세기 0~1. 잡았으면 0, 잡는 점이 손 가까이 오면 줄어든다. 잡기(grasp)가 없으면 계속 1."""
        if self.grasp is None:
            return 1.
        if self.grasp.is_held(data):
            return 0.
        gap = float(np.linalg.norm(data.site_xpos[self.grasp.hand_site] - data.site_xpos[self.grasp.target_site]))
        near, far = self.CALM_DISTANCE
        return float(np.clip((gap - near) / (far - near), 0., 1.))

    def pose_schedule(self, data):
        """(눕는 정도 0~1, 자세 유지 세기 0~1). 잡기 전 (0, 1). 잡은 뒤 LAY_SECONDS 동안 뒤로 눕고, 그 뒤로도 자세 유지
        토크를 그대로 두어 누운 채 끌려간다 (풀면 다리가 가라앉아 몸이 다시 서고 견인이 느려진다)."""
        if not self._held(data):
            if self._held_since is not None:   # 막 놓쳤다: 처음 자리로 헤엄쳐 돌아가지 않고 놓친 자리에서 버틴다
                self._home = None
            self._held_since = None
            self._grip_from = None
            if self._arms_free and self._grip_gap(data) > self.ARM_RESTORE_GAP:
                self._set_arms_free(False)
            return 0., 1.
        if self._held_since is None:
            self._held_since = data.time
        self._set_arms_free(True)
        after = data.time - self._held_since
        if self._after_grab in ('free', 'supine'):
            return 0., 0.
        if self._after_grab == 'stand':
            return 0., 1.
        if self._after_grab == 'prone':
            # target_rotation 의 theta = lay·π/2 − (1 − lay)·LEAN 이 −PRONE_LEAN (배 쪽으로 엎드려 기울임)이 되는 lay
            return (self.LEAN - self.PRONE_LEAN) / (math.pi / 2 + self.LEAN), 1.
        x = float(np.clip(after / self.LAY_SECONDS, 0., 1.))
        lay = x * x * (3 - 2 * x)
        return lay, 1.

    def target_rotation(self, lay, sway=(0., 0.), look=0., facing=None):
        """목표 자세 회전 행렬 (열 = 몸 x·y·z 축, 월드 좌표). lay=0 선 자세(얼굴 facing), lay=1 뒤로 누움(얼굴 위).
        facing: 얼굴 방향 [rad] (생략하면 self.facing)."""
        facing = self.facing if facing is None else facing
        # 발버둥 중엔 앞으로 LEAN만큼 기울인다 (꼿꼿이 서면 바닥을 딛고 선 것처럼 보임, 2026-11-23). 잡은 뒤엔 뒤로 눕는다.
        theta = lay * math.pi / 2 - (1 - lay) * self.LEAN
        front = np.array([math.cos(facing), math.sin(facing), 0.])
        up = np.array([0., 0., 1.])
        x = math.cos(theta) * up - math.sin(theta) * front     # 머리 쪽: 위 → 뒤로 넘어감
        z = math.cos(theta) * front + math.sin(theta) * up     # 얼굴: 앞 → 하늘
        target = np.column_stack([x, np.cross(z, x), z])
        a, b = sway
        tilt_x = np.array([[1, 0, 0], [0, math.cos(a), -math.sin(a)], [0, math.sin(a), math.cos(a)]])
        tilt_y = np.array([[math.cos(b), 0, math.sin(b)], [0, 1, 0], [-math.sin(b), 0, math.cos(b)]])
        turn = np.array([[math.cos(look), -math.sin(look), 0], [math.sin(look), math.cos(look), 0], [0, 0, 1]])
        return turn @ tilt_x @ tilt_y @ target

    SKIN_INTERVAL = 1 / 30      # 화면용 팔다리 뼈를 옮기는 간격 [s] (카메라·화면 없이도 자세가 따라오게)

    def add_forces(self, model, data, acc):
        import mujoco

        if self._skin_time is None or not 0. <= data.time - self._skin_time < self.SKIN_INTERVAL:
            self.sync_skin(data)
        drift = self._drift_home(data)
        k = self.intensity(data)
        lay, u = self.pose_schedule(data)
        held = self._held(data)
        if held:
            self._pull_target_to_hand(model, data)
            self._hold_head_up(model, data, acc)
            if self._after_grab == 'supine':
                self._roll_face_up(model, data, acc)
        if k <= 0 and u <= 0:
            return
        w = 2 * math.pi * self.FREQUENCY
        t = data.time + self.phase / w
        body = self.human.body_id
        rotation = data.xmat[body].reshape(3, 3)
        velocity = np.zeros(6)
        mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_BODY, body, velocity, 0)
        spin, linear = velocity[:3], velocity[3:]
        force, torque = np.zeros(3), np.zeros(3)
        amp, sink = self.panic(t)
        sink *= k   # 구명환이 가까우면 가라앉지 않는다 (잡을 수 있게)
        if k > 0:
            # 박자가 다른 두 출렁임을 섞어 일정한 걸음 박자처럼 보이지 않게 한다 (합 진폭 최대 HEAVE_FORCE × 배율)
            force[2] = k * amp * self.HEAVE_FORCE * (.65 * math.sin(w * t) + .35 * math.sin(1.73 * w * t + 2.))
            # 제자리 유지: 처음 자리(발버둥 시작 위치)로 되돌리는 수평 스프링·감쇠, 크기 상한 HOLD_MAX.
            position = data.xpos[body, :2]
            if self._home is None:
                self._home = position.copy()
                self._home_time = float(data.time)
            # 해류가 있으면 물에 대해 버틴다: 기준점은 물과 함께 흘러가고(_drift_home) 감쇠도 물에 대한 속도로
            relative = linear[:2] if drift is None else linear[:2] - drift
            hold = -self.HOLD_STIFFNESS * (position - self._home) - self.HOLD_DAMPING * relative
            size = np.linalg.norm(hold)
            if size > self.HOLD_MAX:
                hold *= self.HOLD_MAX / size
            force[:2] = k * hold
        if u > 0:
            # 선헤엄: 머리가 물 위에 있도록 위로 받치는 힘 (위로만, 상한 TREAD_MAX). 누우면 구명환이 받치므로 뺀다.
            head = data.xpos[body] + rotation @ (np.asarray(config.Human.HEAD_POS_B) * self.human.length_scale)
            lift = (self.TREAD_STIFFNESS * (config.WaterParams.SURFACE_Z + self.TREAD_HEAD_Z - head[2])
                    - self.TREAD_DAMPING * linear[2])
            force[2] += (1 - lay) * (1 - (1 - self.SINK_LIFT) * sink) * float(np.clip(lift, 0., self.TREAD_MAX))
            force[2] -= (1 - lay) * self.SINK_PUSH * sink
            # 자세 유지: 목표 자세(선 자세, 발버둥 중엔 좌우·앞뒤로 조금 흔들림 → 잡은 뒤 뒤로 누움)로 돌리는 토크.
            sway = (k * self.SWAY * (.7 * math.sin(.5 * w * t) + .3 * math.sin(1.3 * w * t + .4)),
                    k * self.SWAY * (.7 * math.sin(.37 * w * t + 1) + .3 * math.sin(1.1 * w * t + 2.2)))
            look = k * self.LOOK * (.7 * math.sin(.21 * w * t + .3) + .3 * math.sin(.53 * w * t + 1.7))
            error = self.target_rotation(lay, sway, look, self.current_facing(data)) @ rotation.T
            angle = math.acos(float(np.clip((np.trace(error) - 1) / 2, -1., 1.)))
            axis = np.array([error[2, 1] - error[1, 2], error[0, 2] - error[2, 0], error[1, 0] - error[0, 1]])
            size = np.linalg.norm(axis)
            if size > 1e-9:
                axis /= size
            elif angle > 1.:   # 정확히 반대(180°) 자세: 몸 y축으로 돌린다
                axis = rotation[:, 1]
            pose = self.POSE_STIFFNESS * angle * axis - self.POSE_DAMPING * spin
            size = np.linalg.norm(pose)
            if size > self.POSE_MAX:
                pose *= self.POSE_MAX / size
            torque = u * pose
        r, gap = self.reach(data)
        if r > 0:
            # 팔 뻗기: 손이 구명환 잡는 점에 가까워지도록 수평으로 천천히 헤엄친다 (가까울수록 느리게).
            distance = float(np.linalg.norm(gap[:2]))
            ring_velocity = np.zeros(6)
            mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_SITE, self.grasp.target_site, ring_velocity, 0)
            want = ring_velocity[3:5].copy()
            if distance > 1e-6:
                want += min(self.REACH_SPEED, self.REACH_SLOW * distance) * gap[:2] / distance
            swim = self.REACH_DAMPING * (want - linear[:2])
            size = np.linalg.norm(swim)
            if size > self.REACH_MAX:
                swim *= self.REACH_MAX / size
            force[:2] = (1 - r) * force[:2] + r * swim
        acc.add(body, force, torque_w=torque)

    def _drift_home(self, data):
        """제자리 기준점을 떠 있는 사람이 흘러가는 속도로 옮기고 그 수평 속도를 돌려준다. drift 가 없으면 None (예전 그대로).
        선헤엄은 물에 대해 버티는 것이라 해류를 거슬러 땅의 한 점에 머물지 못한다 (2026-12-21 태수, 해류)."""
        if self.drift is None:
            return None
        body = self.human.body_id
        drift = np.asarray(self.drift(data.xpos[body], data.time), dtype=float)[:2]
        if self._home is not None:
            dt = float(data.time) - self._home_time
            if dt > 0:
                self._home = self._home + drift * dt
            self._home_time = float(data.time)
        return drift

    def _pull_target_to_hand(self, model, data):
        """잡은 뒤 GRIP_PULL_SECONDS 동안 잡기 weld 의 상대 위치를 옮겨 잡는 점이 손 잡기 점에 오게 한다."""
        import mujoco

        grasp = self.grasp
        if self._held_since is None or grasp.grasp_body != self.human.body_id:
            return   # 관절 팔 등 손이 다른 몸체에 붙은 모델은 그대로 둔다
        eq = grasp.eq_id
        if self._grip_from is None:   # 잡은 순간의 상대 위치 (HumanGrasp.try_grab 이 넣은 값)
            self._grip_from = model.eq_data[eq, 3:6].copy()
        x = float(np.clip((data.time - self._held_since) / self.GRIP_PULL_SECONDS, 0., 1.))
        u = x * x * (3 - 2 * x)
        rotation = np.empty(9)
        mujoco.mju_quat2Mat(rotation, model.eq_data[eq, 6:10])
        # 고정점 자리 = 손 잡기 점 − (구명환 기울기 × (구명환 안의 잡는 점 − 고정점)), 사람 몸 좌표.
        #   고정점(eq_data 0:3)은 구명환 weld 는 원점(0), 배를 잡는 HumanGrasp(free_rotation) 은 잡는 점 (2026-12-04 태수)
        anchor = model.eq_data[eq, :3]
        target = model.site_pos[grasp.hand_site] - rotation.reshape(3, 3) @ (model.site_pos[grasp.target_site] - anchor)
        model.eq_data[eq, 3:6] = (1 - u) * self._grip_from + u * target

    def _roll_face_up(self, model, data, acc):
        """supine 잡은 뒤: 몸 긴 축(머리–발)으로만 굴려 얼굴이 하늘을 보게 한다 (배 보며 잡은 뒤 엎드리지 않게).
        잡는 점이 이 축 위라 배는 휘둘리지 않는다."""
        import mujoco

        body = self.human.body_id
        rotation = data.xmat[body].reshape(3, 3)
        axis, face = rotation[:, 0], rotation[:, 2]
        roll = float(np.cross(face, (0., 0., 1.)) @ axis)
        if face[2] < 0 and abs(roll) < 1e-3:   # 정확히 엎드림: 아무 쪽으로나 굴린다
            roll = 1.
        velocity = np.zeros(6)
        mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_BODY, body, velocity, 0)
        size = float(np.clip(self.ROLL_STIFFNESS * roll - self.ROLL_DAMPING * float(velocity[:3] @ axis),
                             -self.ROLL_MAX, self.ROLL_MAX))
        acc.add(body, np.zeros(3), torque_w=size * axis)

    def _hold_head_up(self, model, data, acc):
        """구명환을 잡은 뒤: 머리 중심이 HELD_HEAD_Z 아래로 내려가면 머리 점을 위로 받친다 (위로만, 상한 HELD_MAX)."""
        import mujoco

        body = self.human.body_id
        rotation = data.xmat[body].reshape(3, 3)
        head = data.xpos[body] + rotation @ (np.asarray(config.Human.HEAD_POS_B) * self.human.length_scale)
        velocity = np.zeros(6)
        mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_BODY, body, velocity, 0)
        spin, linear = velocity[:3], velocity[3:]
        head_vz = linear[2] + np.cross(spin, head - data.xipos[body])[2]
        up = (self.HELD_STIFFNESS * (config.WaterParams.SURFACE_Z + self.HELD_HEAD_Z - head[2])
              - self.HELD_DAMPING * head_vz)
        up = float(np.clip(up, 0., self.HELD_MAX))
        if up > 0:
            acc.add(body, np.array([0., 0., up]), point_w=head)

    def help_weight(self, t):
        """손 드는 정도 0~1. 주기마다 HELP_SECONDS 동안 1, 앞뒤 0.4초에 걸쳐 부드럽게 오르내린다."""
        x = (t % self.HELP_PERIOD)
        ramp = .4
        up = np.clip(x / ramp, 0, 1) * np.clip((self.HELP_SECONDS - x) / ramp, 0, 1)
        return float(up * up * (3 - 2 * up))

    # ── 화면 ──────────────────────────────────────────────
    @staticmethod
    def _direction(sign, lift, swing):
        """옆(±y)으로 뻗은 방향을 위(+x)로 lift, 앞(+z, 얼굴 쪽)으로 swing만큼 돌린 단위 방향 (몸 좌표)."""
        return np.array([math.sin(lift), sign * math.cos(lift) * math.cos(swing), math.cos(lift) * math.sin(swing)])

    @classmethod
    def _arm_points(cls, side, s, lift, swing, bend, *, physics=False):
        """선 자세 팔 (어깨, 팔꿈치, 손목, 아래팔 방향) [몸 좌표]. bend: 팔꿈치에서 앞으로 더 굽히는 각.
        physics=True 면 물리 형상(config.Human) 팔, 아니면 화면 MakeHuman 뼈대 팔."""
        sign = 1 if side == 'l' else -1
        if physics:
            cfg = config.Human
            shoulder = np.asarray(getattr(cfg, f"ARM_{side.upper()}_FROMTO_B")[0]) * s
            elbow0 = np.asarray(getattr(cfg, f"ELBOW_{side.upper()}_B")) * s
            wrist0 = np.asarray(getattr(cfg, f"ARM_{side.upper()}_FROMTO_B")[1]) * s
            upper, fore = np.linalg.norm(elbow0 - shoulder), np.linalg.norm(wrist0 - elbow0)
        else:
            from sim.world import mh_body
            sk = mh_body.skeleton(s)
            shoulder = sk.joints[f'shoulder_{side}']
            upper, fore = sk.lengths[f'upper_{side}'], sk.lengths[f'lower_{side}']
        elbow = shoulder + upper * cls._direction(sign, lift, swing)
        d_fore = cls._direction(sign, lift - .3 * bend, swing + bend)
        return shoulder, elbow, elbow + fore * d_fore, d_fore

    def _hold_arm(self, shoulder, sign, upper, fore, hand, pole=None, palm=None):
        """손잡이를 쥔 팔 (팔꿈치, 손목, 아래팔 방향) [몸 좌표]. 손끝(손목 + 손 길이)이 hand 에 오도록
        두 마디 팔을 푼다. 팔꿈치는 pole 쪽(기본 바깥·아래, 발 쪽)으로 굽힌다. 닿지 않으면 그쪽으로 곧게 편다.
        palm 을 주면 손을 아래팔의 연장(손목 + palm·아래팔 방향)으로 보고 그 점을 hand 에 정확히 맞춘다."""
        s = self.human.length_scale
        reach = hand - shoulder
        distance = float(np.linalg.norm(reach))
        direction = reach / max(distance, 1e-9)
        if palm is None:
            wrist_distance = min(max(distance - .06 * s, 1e-6), (upper + fore) * .999)
            link = fore
        else:   # 손이 아래팔과 한 몸: 아래팔 + 손바닥을 한 마디로 풀어 손바닥 가운데를 hand 에 둔다
            link = fore + palm
            wrist_distance = min(max(distance, 1e-6), (upper + link) * .999)
        wrist = shoulder + wrist_distance * direction
        # 팔꿈치 자리: 어깨-손목 선에서 바깥·아래(pole) 쪽으로 (두 마디 길이로 정해지는 만큼) 비켜남
        along = (upper ** 2 - link ** 2 + wrist_distance ** 2) / (2 * wrist_distance)
        side = math.sqrt(max(upper ** 2 - along ** 2, 0.))
        pole = np.array([-.5, sign * 1., 0.]) if pole is None else np.array(pole, dtype=float)
        pole -= np.dot(pole, direction) * direction
        pole /= max(np.linalg.norm(pole), 1e-9)
        elbow = shoulder + along * direction + side * pole
        d_fore = wrist - elbow
        d_fore /= max(np.linalg.norm(d_fore), 1e-9)
        if palm is not None:
            wrist = elbow + fore * d_fore
        return elbow, wrist, d_fore

    def limb_segments(self, data, k):
        """(시작점, 끝점, 반지름, 색) 목록 [월드 좌표]. k = 발버둥 세기 (0이면 쉬는 자세).

        순서: 한쪽마다 [위팔, 아래팔, 손, 허벅지, 정강이, 발] (왼쪽, 오른쪽).
        """
        cfg = config.Human
        s, g = self.human.length_scale, self.human.girth_scale
        rotation, origin = data.xmat[self.human.body_id].reshape(3, 3), data.xpos[self.human.body_id]

        def world(point):
            return origin + rotation @ point

        segments = []
        for p in self.limb_points(data, k):
            segments += [(world(p['shoulder']), world(p['elbow']), cfg.ARM_RADIUS * g, self.SHIRT),
                         (world(p['elbow']), world(p['wrist']), cfg.ARM_RADIUS * .78 * g, self.SKIN),
                         (world(p['wrist']), world(p['wrist'] + .06 * s * p['d_fore']), .045 * s, self.SKIN),
                         (world(p['hip']), world(p['knee']), cfg.LEG_RADIUS * g, self.TROUSERS),
                         (world(p['knee']), world(p['ankle']), cfg.LEG_RADIUS * .7 * g, self.TROUSERS),
                         (world(p['ankle']), world(p['ankle'] + .13 * s * p['d_foot']), .05 * s, self.SHOES)]
        return segments

    def sync_skin(self, data):
        """MakeHuman 팔다리 뼈를 지금 그리는 팔다리 자세로 옮긴다 (몸 좌표 model.body_pos·body_quat).
        월드 자리는 다음 mj_forward·mj_step 때 따라온다."""
        from sim.world import mh_body

        self._skin_time = float(data.time)
        if not self._skin_bodies:
            return
        import mujoco

        model = self._model
        skeleton = mh_body.skeleton(self.human.length_scale)
        for p in self.limb_points(data, self.intensity(data)):
            side = p['side']
            for seg, a, b in (('upper', 'shoulder', 'elbow'), ('lower', 'elbow', 'wrist'),
                              ('thigh', 'hip', 'knee'), ('shin', 'knee', 'ankle')):
                pos, quat = mh_body.segment_frame(p[a], p[b], seg, side, np.eye(3))
                body = self._skin_bodies[f'{seg}_{side}']
                model.body_pos[body] = pos
                model.body_quat[body] = quat
            finger = self._skin_bodies.get(f'finger_{side}')
            if finger is None:
                continue
            # 손가락: 아래팔과 함께 돌고, 쥘 때는 손목을 돌려 손바닥이 p['palm'] 을 보게 한 뒤 손가락 뿌리에서 굽힌다
            lower = self._skin_bodies[f'lower_{side}']
            rest_dir = mh_body._rest_dir('lower', side)
            rest_palm = mh_body.palm_normal(side, self.human.length_scale)
            if p['palm'] is None:
                turn = np.empty(9)
                mujoco.mju_quat2Mat(turn, model.body_quat[lower])
                turn = turn.reshape(3, 3)
            else:
                d = (p['wrist'] - p['elbow']) / max(np.linalg.norm(p['wrist'] - p['elbow']), 1e-9)
                n = p['palm'] - (p['palm'] @ d) * d
                n /= max(np.linalg.norm(n), 1e-9)
                turn = (np.column_stack([d, n, np.cross(d, n)])
                        @ np.column_stack([rest_dir, rest_palm, np.cross(rest_dir, rest_palm)]).T)
                mujoco.mju_mat2Quat(model.body_quat[lower], turn.ravel())
            axis = np.cross(rest_dir, rest_palm)   # 이 축으로 + 돌리면 손가락 끝이 손바닥 쪽으로 간다
            c, s_ = math.cos(p['curl']), math.sin(p['curl'])
            k = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
            bend = np.eye(3) + s_ * k + (1 - c) * k @ k
            model.body_pos[finger] = p['elbow'] + turn @ (skeleton.bind(f'finger_{side}') - skeleton.bind(f'lower_{side}'))
            mujoco.mju_mat2Quat(model.body_quat[finger], (turn @ bend).ravel())

    def sync_keypoints(self, model, data):
        """자세추정 17점 중 팔다리 12점(sim.world.keypoints)을 지금 그려지는 팔다리 관절 자리로 옮긴다.
        얼굴 5점은 몸에 붙어 있어 그대로다. 사람 모델에 표시점이 없으면(box) 아무것도 안 한다."""
        if not self._keypoint_sites:
            return
        for p in self.limb_points(data, self.intensity(data)):
            for joint in ('shoulder', 'elbow', 'wrist', 'hip', 'knee', 'ankle'):
                name = f"{'left' if p['side'] == 'l' else 'right'}_{joint}"
                model.site_pos[self._keypoint_sites[name]] = p[joint]

    def limb_points(self, data, k):
        """발버둥 팔다리 관절 [몸 좌표]: 한쪽마다 dict(side, shoulder, elbow, wrist, hip, knee, ankle,
        d_fore = 아래팔 방향, d_foot = 발끝 방향, palm = 손바닥이 볼 방향 (옆면 손잡이를 쥘 때만, 아니면 None),
        curl = 손가락 굽힘 [rad]). 왼쪽, 오른쪽 순서. k = 발버둥 세기.
        뼈대는 화면 MakeHuman 뼈대 (mh_body)."""
        from sim.world import mh_body

        s = self.human.length_scale
        skeleton = mh_body.skeleton(s)
        rotation, origin = data.xmat[self.human.body_id].reshape(3, 3), data.xpos[self.human.body_id]
        w = 2 * math.pi * self.FREQUENCY
        t = data.time + self.phase / w
        rest = self.ARM_REST
        amp, sink = self.panic(t)
        sink *= k
        calm = k            # 손짓(HELP)은 원래 세기로
        k = k * amp         # 공황 주기: 허우적 → 가라앉으며 작아짐 → 헐떡이며 크게

        def world(point):
            return origin + rotation @ point

        reach_weight, _ = self.reach(data)
        reach_side = None
        if reach_weight > 0:
            reach_side = 'l' if self.grasp.hand == 'left' else 'r'
            ring = data.site_xpos[self.grasp.target_site]
        held_weight = self.hold_weight(data)
        hands, up = None, None
        if held_weight > 0:
            grip = self.hold_grip_point()
            hands = {sign: grip + np.array([0., sign * self.HOLD_HAND_GAP * s, 0.]) for sign in (1, -1)}
            if self._handle_bars:
                # 손잡이 막대 가운데 [몸 좌표]. 몸 왼쪽(+y)에 가까운 손잡이를 왼손이 쥔다
                bars = sorted((rotation.T @ (data.geom_xpos[g] - origin) for g in self._handle_bars), key=lambda p: p[1])
                hands = {1: bars[1], -1: bars[0]}
                up = rotation.T @ np.array([0., 0., 1.])   # 팔꿈치를 위·바깥으로: 팔이 배 다리를 넘어 바깥에서 내려온다
                boat = self.grasp.target_body_id
                bar_axis = rotation.T @ data.xmat[boat].reshape(3, 3)[:, 0]   # 손잡이 막대는 배 앞뒤 방향
                boat_centre = rotation.T @ (data.xpos[boat] - origin)

        points = []
        for side, sign, offset in (('l', 1, 0.), ('r', -1, math.pi)):
            palm, curl = None, 0.
            # 팔: 위로 높이 들었다가 수면을 세게 내리친다(lift). 박자가 다른 사인을 섞어 불규칙하게, 두 팔은 어긋나게.
            #   (2026-11-23: 앞뒤로 일정하게 휘저으면 걷는 팔처럼 보여서 위아래 내리치기 위주로 바꿈)
            phase = w * t + offset
            slap = .6 * math.sin(phase) + .4 * math.sin(1.9 * phase + (1.1 if side == 'l' else 2.6))
            lift = rest['lift'] + k * (.45 + .75 * slap)
            swing = rest['swing'] + k * (.25 * math.cos(.7 * phase + .5) + .15)
            bend = rest['bend'] + k * .5 * (1 + math.sin(1.3 * phase + 1.2)) / 2
            if side == 'r':
                # 살려달라는 손짓: 오른팔을 머리 위로 곧게 들고 좌우로 흔든다.
                h = calm * self.help_weight(t) * (1 - sink)   # 가라앉는 동안은 손 흔들기 대신 위로 뻗기
                wave = .35 * math.sin(2 * math.pi * self.HELP_WAVE * t)
                lift = (1 - h) * lift + h * (1.3 + wave)
                swing = (1 - h) * swing + h * .1
                bend = (1 - h) * bend + h * .05
            # 가라앉을 때: 두 팔을 머리 위로 뻗어 허공을 잡으려 한다 (물에 잠기는 사람의 몸짓)
            reach = 1.15 + .15 * math.sin(3.1 * phase)
            lift = (1 - sink) * lift + sink * reach
            swing = (1 - sink) * swing + sink * .25
            bend = (1 - sink) * bend + sink * .3
            shoulder, elbow, wrist, d_fore = self._arm_points(side, s, lift, swing, bend)
            if side == reach_side and reach_weight > 0:
                # 팔 뻗기: 잡는 팔을 구명환 쪽으로 곧게 편다 (어깨 → 구명환 방향, 몸 좌표)
                aim = rotation.T @ (ring - world(shoulder))
                aim /= max(np.linalg.norm(aim), 1e-9)
                upper, fore = np.linalg.norm(elbow - shoulder), np.linalg.norm(wrist - elbow)
                elbow = (1 - reach_weight) * elbow + reach_weight * (shoulder + upper * aim)
                wrist = (1 - reach_weight) * wrist + reach_weight * (shoulder + (upper + fore) * aim)
                d_fore = (1 - reach_weight) * d_fore + reach_weight * aim
                d_fore /= max(np.linalg.norm(d_fore), 1e-9)
            if held_weight > 0:
                # 잡은 뒤: 두 손을 손 잡기 점에 나란히 모아 손잡이를 쥔다.
                #   2026-12-07: 화면 MakeHuman 어깨는 물리 어깨보다 약 11 cm 낮고 팔도 짧아, 머리 위 손잡이에 손이
                #   18 cm 못 미쳤다. 잡는 동안은 어깨를 물리 어깨 자리까지 올리고(팔을 머리 위로 뻗으면 어깨도 올라간다),
                #   그래도 모자라면 팔을 HOLD_STRETCH 배까지 늘인다.
                upper, fore = np.linalg.norm(elbow - shoulder), np.linalg.norm(wrist - elbow)
                g_shoulder = self._arm_points(side, s, lift, swing, bend, physics=True)[0]
                shoulder = (1 - held_weight) * shoulder + held_weight * g_shoulder
                if up is None:
                    need = np.linalg.norm(hands[sign] - shoulder) - .06 * s
                    stretch = 1 + held_weight * (min(max(need / (upper + fore), 1.), self.HOLD_STRETCH) - 1)
                    g_elbow, g_wrist, g_fore = self._hold_arm(shoulder, sign, upper * stretch, fore * stretch,
                                                              hands[sign])
                else:
                    # 화면 MakeHuman 뼈는 길이가 고정이라 늘이지 않는다. 손바닥이 배 쪽(막대 축과 아래팔에 수직)을 보고
                    #   막대 바깥에 닿게 손바닥 가운데 자리를 정한다 (손바닥 방향이 아래팔 방향에 달려 두 번 푼다)
                    bar, target = hands[sign], hands[sign]
                    inward = boat_centre - bar
                    for _ in range(2):
                        g_elbow, g_wrist, g_fore = self._hold_arm(shoulder, sign, upper, fore, target,
                                                                  up + np.array([0., sign, 0.]), self.HOLD_PALM * s)
                        palm = np.cross(bar_axis, g_fore)
                        palm /= max(np.linalg.norm(palm), 1e-9)
                        if palm @ inward < 0:
                            palm = -palm
                        target = bar - self.HOLD_PALM_GAP * s * palm
                elbow = (1 - held_weight) * elbow + held_weight * g_elbow
                wrist = (1 - held_weight) * wrist + held_weight * g_wrist
                d_fore = (1 - held_weight) * d_fore + held_weight * g_fore
                d_fore /= max(np.linalg.norm(d_fore), 1e-9)
                if palm is not None:
                    curl = held_weight * self.HOLD_CURL
            # 다리: 두 다리를 반 박자 어긋나게 자전거 페달 밟듯 부드럽게 돌린다 (물에서 버티는 발차기).
            #   2026-11-23: 팔 박자에 묶여 너무 빠르고(초당 2.8번) 들쭉날쭉해 부자연스러웠음 → 다리는 팔과 따로
            #   LEG_FREQUENCY로 느리게, 사인 하나로 매끄럽게. 허벅지가 앞으로 올라올 때 무릎이 더 굽는다.
            hip = skeleton.joints[f'hip_{side}']     # 화면 MakeHuman 뼈대
            thigh, shin = skeleton.lengths[f'thigh_{side}'], skeleton.lengths[f'shin_{side}']
            pedal = 2 * math.pi * self.LEG_FREQUENCY * data.time + self.phase + (0. if side == 'l' else math.pi)
            leg = min(k, 1.2)
            # 2026-11-23: 다리를 아래로 쭉 뻗으면 바닥에 선 것처럼 보여서, 무릎을 크게 접어 발이 엉덩이 뒤로 올라오게 한다.
            kick = -.05 + leg * .3 * (1 + math.sin(pedal)) / 2             # 허벅지를 앞으로 든 각 [rad] (음수면 뒤로)
            knee_bend = 1.05 + leg * .45 * (1 + math.sin(pedal + .9)) / 2  # 무릎 굽힘 [rad]: 발이 뒤로 올라옴
            spread = .1                                                     # 옆으로 살짝 벌림
            d_thigh = np.array([-math.cos(kick), sign * math.sin(spread), math.sin(kick)])
            d_thigh /= np.linalg.norm(d_thigh)
            d_shin = np.array([-math.cos(kick - knee_bend), sign * .5 * math.sin(spread), math.sin(kick - knee_bend)])
            d_shin /= np.linalg.norm(d_shin)
            knee = hip + thigh * d_thigh
            ankle = knee + shin * d_shin
            # 발: 정강이에 수직인 앞쪽(+z) 방향과 정강이 방향을 섞어 발끝이 살짝 펴지게 (정강이를 따라 함께 돈다)
            forward = np.array([0., 0., 1.]) - d_shin[2] * d_shin
            forward /= np.linalg.norm(forward)
            d_foot = .75 * forward + .66 * d_shin
            d_foot /= np.linalg.norm(d_foot)
            points.append(dict(side=side, shoulder=shoulder, elbow=elbow, wrist=wrist, d_fore=d_fore,
                               hip=hip, knee=knee, ankle=ankle, d_foot=d_foot, palm=palm, curl=curl))
        return points

    SPLASH_DROPS = 18       # 손 하나당 물보라 방울 수 (화면 표시만). 10 → 18

    def splash_drops(self, data, k):
        """손이 수면 근처에 있을 때 튀는 물보라 방울 [(중심, 반지름)] (월드). 화면 표시만, 물리 없음."""
        if k <= 0:
            return []
        surface = config.WaterParams.SURFACE_Z
        drops = []
        segments = self.limb_segments(data, k)
        # limb_segments 순서: 한쪽마다 [위팔, 아래팔, 손, 허벅지, 정강이, 발] → 손은 2번, 8번
        for side, index in ((0, 2), (1, 8)):
            hand = segments[index][1]
            near = 1 - abs(hand[2] - surface) / .15   # 수면 ±15 cm 안에서만, 가까울수록 크게
            if near <= 0:
                continue
            seed = int(data.time * 12) * 2 + side   # 1/12초마다 방울 모양이 바뀐다
            rng = np.random.default_rng(seed)
            for _ in range(self.SPLASH_DROPS):
                offset = rng.uniform([-.35, -.35, 0.], [.35, .35, .6]) * near
                drops.append((np.array([hand[0], hand[1], surface]) + offset, .018 + .02 * rng.random() * near))
        return drops

    def draw(self, scene, model, data):
        """선 자세로 움직이는 팔다리(MakeHuman skin 뼈)·물보라·HELP 글자를 그린다. 잡은 뒤에는 쉬는 자세로 그린다."""
        import mujoco

        k = self.intensity(data)
        self.sync_keypoints(model, data)   # 뷰어에서 사이트 그룹 5를 켜면 17점이 팔다리를 따라 보인다
        self.sync_skin(data)               # 팔다리는 MakeHuman skin 이 그린다 (2026-12-07)
        if k > 0:   # 몸 둘레에 퍼지는 물결 (표시만): 허우적댈 때 수면에 번지는 하얀 원 두 개
            surface = config.WaterParams.SURFACE_Z
            center = data.xpos[self.human.body_id]
            for offset in (0., .5):
                phase = (data.time * .9 + offset) % 1.
                if scene.ngeom >= scene.maxgeom:
                    return
                geom = scene.geoms[scene.ngeom]
                mujoco.mjv_initGeom(geom, mujoco.mjtGeom.mjGEOM_CYLINDER, np.array([.3 + .65 * phase, .004, 0.]),
                                    np.array([center[0], center[1], surface + .006]), np.eye(3).ravel(),
                                    np.array([.92, .96, 1., .32 * (1. - phase) * min(k, 1.)], dtype=np.float32))
                scene.ngeom += 1
        for center, radius in self.splash_drops(data, k):
            if scene.ngeom >= scene.maxgeom:
                return
            geom = scene.geoms[scene.ngeom]
            mujoco.mjv_initGeom(geom, mujoco.mjtGeom.mjGEOM_SPHERE, np.full(3, radius), center, np.eye(3).ravel(),
                                np.array([.92, .96, 1., .8], dtype=np.float32))
            scene.ngeom += 1
        w = 2 * math.pi * self.FREQUENCY
        t = data.time + self.phase / w
        sinking = k * self.panic(t)[1] > .3
        if (k * self.help_weight(t) > .5 or sinking) and scene.ngeom < scene.maxgeom:
            # 손 흔드는 동안·가라앉는 동안 머리 위에 HELP! 글자. 빨강·노랑으로 초당 3번 깜빡인다 (2026-11-23: 긴박하게)
            blink = (1, .15, .1, 1) if int(data.time * 6) % 2 == 0 else (1, .9, .1, 1)
            head = data.xpos[self.human.body_id] + data.xmat[self.human.body_id].reshape(3, 3) @ (
                np.asarray(config.Human.HEAD_POS_B) * self.human.length_scale)
            geom = scene.geoms[scene.ngeom]
            mujoco.mjv_initGeom(geom, mujoco.mjtGeom.mjGEOM_LABEL, np.full(3, .1), head + [0, 0, .6],
                                np.eye(3).ravel(), np.array(blink, dtype=np.float32))
            geom.label = 'HELP!!' if sinking else 'HELP!'
            scene.ngeom += 1
