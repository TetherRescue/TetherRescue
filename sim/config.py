"""🔒 계약: 이름·좌표계·단위·dt·geom 그룹 상수.

담당: 섹션마다 그 값에 걸린 담당자가 정하고 씁니다 (물·로봇 섹션: 동경·미현).
      가영은 통합 충돌 확인 — 이름 겹침, 공통 값(timestep·그룹)이 모든 모듈과 맞는지.
모든 모듈은 이름·번호를 여기 상수로만 씁니다. 문자열을 코드에 직접 쓰지 않습니다.
수정 PR에는 가영 + 그 섹션 담당자를 태그합니다. 규칙은 노션 06 문서 참고.

현재 상태: 물(미현) ↔ 로봇(동경) 계약 회의(2026-11-12) 진행 중.
값이 None 인 칸은 아직 합의 전입니다. 주석의 "PoC" 값은 tether_rescue_test 저장소에서
쓰던 값으로, 이 저장소에서 검증된 값이 아닙니다.
단위는 SI 고정 (m, kg, s, N, rad).

주석 읽는 법
  무엇: 이 상수가 뜻하는 것
  사용: 이 값을 읽는 코드 (누구 파일)
  이유: 이 값을 고른 근거. 실험으로 확인한 값인지, 관례·PoC 에서 가져온 값인지 구분
"""

import math


# ─────────────────────────────────────────────────────────────
# 1. 이름 — MuJoCo 모델 안 부품의 이름표
# ─────────────────────────────────────────────────────────────
# 합의: 2026-11-12 물↔로봇 계약 회의 (동경·미현). 이름은 PoC 와 같게 함 (검증 대상 아님, 이름일 뿐).
# 코드에서는 mj_name2id(model, ..., Names.XXX) 로 한 번만 id 를 찾아 두고 쓴다 (bind 단계).
class Names:
    # 무엇: 배(선체) 부품의 이름표.
    # 사용: 물(부력·저항을 이 배에 걸고, 배 무게 body_subtreemass 를 읽음), 로봇(추력을 이 배에 걸음)
    WATER_SURFACE_GEOM = "water_surface"
    # 무엇: 파도가 있을 때 화면에 그리는 출렁이는 수면 (geom 과 메시가 같은 이름). 화면 전용, 접촉·질량 없음.
    #       파도가 없으면 위의 WATER_SURFACE_GEOM(평평한 판)을 대신 그린다.
    # 사용: 물 — build 에서 만들고 bind 에서 id 를 찾아 화면 프레임마다 꼭짓점을 바꾼다. 테스트가 이 이름으로 찾는다
    WAVE_SURFACE_GEOM = "water_wave_surface"
    APPROACH_TARGET_SITE = "approach_target"
    BOAT_BODY = "boat"
    # 무엇: 배에 붙은 자유 관절(freejoint)의 이름. free = 이동 3방향 + 회전 3방향이 모두 자유롭다는 뜻.
    #       이 관절이 없으면 배가 세상에 고정돼 움직이지 않는다.
    # 사용: 배를 특정 위치·방향에 놓거나 리셋할 때 (로봇 방향 테스트, 태수 reset, 채연 표류 테스트)
    BOAT_FREE = "boat_free"
    # 무엇: 부력 계산에 쓰는 선체 상자 모양의 이름. 화면에 보이는 겉모양 geom 과는 별개.
    # 사용: 물 — 이 상자 크기를 읽어 복셀(WaterParams.VOXEL_RES 칸)로 자르고 잠긴 부피를 더한다
    HULL_GEOM = "hull"
    # 무엇: 좌·우 추진기(프로펠러) 위치를 표시한 점(site).
    # 사용: 로봇 — 추력을 거는 작용점
    THRUSTER_L_SITE = "thr_l"
    THRUSTER_R_SITE = "thr_r"
    # 무엇: 선외기(배 뒤 바깥에 달린 엔진+프로펠러) 부품의 이름.
    # 사용: Hull.OUTBOARD_SEPARATE = True 일 때만 (선외기를 별도 부품으로 둘 때).
    #       2026-11-12 회의에서 False 로 정해서 지금은 쓰지 않음 (이름 자리만 남겨 둠)
    OUTBOARD_BODY = "outboard"
    # 무엇: 줄(tether)을 배에 묶는 점. PoC 에서는 선미(배 뒤쪽).
    # 사용: 가영 tether.py — 줄의 한쪽 끝을 이 점에 연결
    TOW_POINT_SITE = "tow_point"
    # 무엇: 사람이 직접 잡는 배 손잡이 점 (튜브 없는 배 no_tube 구조에서 씀). 위치는 Hull.GRIP_POINT_B
    # 사용: 로봇 build(site 생성), 태수 hold_mission.py(잡기·후진 기준점)
    # 변경: 2026-12-04 동경 — hold_mission.BoatHandle 이 세계 조립 때 붙이던 같은 이름의 site 를 배(로봇) 쪽으로 옮김
    BOAT_GRIP_SITE = "boat_grip"
    # 무엇: 앞을 보는 듀얼 카메라(일반 + 열화상)의 이름표 (MuJoCo camera). 선수 윗면에 붙는다.
    # 사용: 로봇 build(카메라 생성), 비전(영상 읽기). 열화상은 Sensors.THERMAL_ENABLED 로 켬
    CAMERA_BOW = "cam_bow"
    CAMERA_ARM_BODY = "camera_arm"        # 카메라 회전 팔 (배 몸체의 자식, 뒤집히면 반 바퀴 돌아 카메라를 위로)
    CAMERA_ARM_JOINT = "camera_arm_hinge"  # 몸체 x 축(앞) 둘레 경첩
    # 무엇: 소나 위치를 표시한 점(site). 선체 바닥 앞쪽.
    # 사용: 로봇 build. 1주차는 자리만 (Sensors.SONAR_ENABLED = False)
    SONAR_SITE = "sonar"

    # 가영 담당 이름 초안 — 기존 이름과 겹치지 않게 정함. 팀에 공유할 이름이며,
    # 아래 상수를 추가하는 것만으로 실제 몸체·관절·줄이 생성되지는 않는다.
    HUMAN_BODY = "human"                 # 사람의 움직임·질량을 갖는 body
    HUMAN_FREE = "human_free"            # 사람이 자유롭게 이동·회전하는 관절
    HUMAN_GEOM = "human_geom"            # 사람 몸의 모양
    HUMAN_DETAIL_PREFIX = "human_detail"
    HUMAN_HEAD_GEOM = "human_head"
    HUMAN_ARM_L_GEOM = "human_arm_l"
    HUMAN_ARM_R_GEOM = "human_arm_r"
    HUMAN_LEG_L_GEOM = "human_leg_l"
    HUMAN_LEG_R_GEOM = "human_leg_r"
    HUMAN_GRIP_L_SITE = "human_grip_l"
    HUMAN_GRIP_R_SITE = "human_grip_r"
    LIFEBUOY_GRIP_L_SITE = "lifebuoy_grip_l"
    LIFEBUOY_GRIP_R_SITE = "lifebuoy_grip_r"
    HUMAN_RING_GRASP_EQ = "human_ring_grasp"
    # 착용 weld 이름. 손으로 잡은 뒤 스스로 착용(SelfWear)할 때 켜진다. 동경 launcher.py도 "착용 weld가 없는지" 검사할 때 쓴다.
    HUMAN_RING_WORN_EQ = "human_ring_worn"
    HUMAN_ARM_BODY_PREFIX = "human_arm_body"
    HUMAN_ARM_JOINT_PREFIX = "human_arm_joint"
    HUMAN_ARM_ACTUATOR_PREFIX = "human_arm_drive"
    TEST_TOW_BODY = "test_tow_driver"
    HUMAN_TOW_SITE = "human_tow_point"    # 이전 초안의 예약 이름. 실제 로프는 구명환에 연결
    TETHER_TENDON = "tow_tendon"          # 배와 구명환을 연결할 tendon
    WOLMIDO_PREFIX = "wolmido"            # 월미도 맵 형상 이름 앞부분 (가영)
    WOLMIDO_WALL_GEOM = "wolmido_wall"
    WOLMIDO_RIPRAP_GEOM = "wolmido_riprap"
    LAUNCHER_MOUNT_EQ = "launcher_mount"  # 발사 전 구명환을 배 발사대에 고정하는 weld (로봇 launcher.py)
    LIFEBUOY_BODY = "lifebuoy"
    LIFEBUOY_FREE = "lifebuoy_free"       # 구명환 단독 시험 때만 사용하는 자유 관절
    LIFEBUOY_GEOM_PREFIX = "lifebuoy_segment"
    LIFEBUOY_TOW_SITE = "lifebuoy_tow_point"


# ─────────────────────────────────────────────────────────────
# 2. 좌표계와 기준점 — "방향"과 "기준점"을 모두 같은 뜻으로 쓰기 위한 약속
# ─────────────────────────────────────────────────────────────
# 합의: 2026-11-12 물↔로봇 계약 회의 (동경·미현).
class Frames:
    # 무엇: 세상(월드)의 축 방향 = 지도의 동서남북. x 동, y 북, z 위(하늘). 수면은 z=0.
    # 사용: 전원 (물: 수면 높이·파도 진행 방향 기준, 로봇: 배 위치)
    # 이유: MuJoCo 와 ROS 모두 z 가 위라 변환이 필요 없음 (관례)
    WORLD = "ENU"
    # 무엇: 배 기준 축 방향 = 배에 탄 사람 기준 앞·왼쪽·위. x 앞(선수), y 왼쪽, z 위.
    # 사용: 로봇("앞으로" 추력 = 몸체 +x), 물(저항 계수 순서 앞뒤·좌우·위아래가 이 축 기준)
    # 이유: ROS 표준(REP-103)과 같음 (관례)
    BODY = "FLU"
    # 무엇: 배 위치를 말할 때 찍는 기준점 = 선체 상자의 정가운데.
    # 사용: 물 — "선체 바닥 = 원점 − Hull.HEIGHT/2" 로 복셀을 배치. 무게중심은 Hull.COM 으로 따로 둔다
    # 이유: PoC 와 같음. MuJoCo box 모양도 중심 기준이라 추가 계산이 없음
    BODY_ORIGIN = "hull_center"
    # 무엇: 힘을 거는 위치 = 실제로 미는 점. acc.add(body_id, force_w, point_w=작용점_w)
    #       같은 힘도 미는 위치에 따라 배가 기우는 정도가 달라진다 (뒤쪽 아래를 밀면 앞이 들림).
    # 사용: 물(복셀마다 그 상자 중심에 부력), 로봇(추진기 site 에 추력). 토크 변환은 ForceAccumulator(가영)
    # 이유: PoC 도 추진기는 site 에, 부력은 기둥마다 작용점 기준 토크를 계산했음 (효과 같음)
    FORCE_REFERENCE = "point"
    # 무엇: 배 속도를 구하는 공용 함수 = 둘이 같은 속도계를 쓰기.
    # 사용: 물(저항 계산용 "물에 대한 배 속도"), 로봇(상태 확인). 구현 담당은 회의 ③에서 정함
    # 이유: 각자 만들면 한쪽만 틀려도 서로 다른 속도를 봄.
    # ⚠️ mj_objectVelocity(..., flg_local=1) 결과는 몸체 좌표가 아님 (PoC 발산 원인).
    #    월드 속도를 받아 회전행렬로 직접 몸체 좌표로 돌린다.
    VELOCITY_HELPER = "frames.body_velocity_w"


# ─────────────────────────────────────────────────────────────
# 3. 선체 — 값은 로봇이 정해서 물에 넘김
# ─────────────────────────────────────────────────────────────
def _mass_properties(shell_mass, shell_size, parts, shell_center=(0.0, 0.0, 0.0)):
    """선체 껍데기(균일 상자) + 부품(점 질량) → (총무게, 무게중심, 관성 대각).

    shell_center: 껍데기 무게중심 (몸체 좌표). A형처럼 상자 일부가 비면 상자 중심과 다르다.
      껍데기 관성은 그 점을 중심으로 한 상자(shell_size)로 근사한다.

    관성은 무게중심 기준. 부품은 평행축 정리 m·d² 로 더한다.
    곱관성(xy·xz·yz)은 버린다 — robot.py 가 대각 관성만 넣음 (부품이 거의 좌우 대칭이라 작음).
    """
    items = [(shell_mass, tuple(shell_center))] + list(parts.values())
    mass = sum(m for m, _ in items)
    com = tuple(sum(m * p[i] for m, p in items) / mass for i in range(3))
    a, b, c = shell_size
    inertia = [shell_mass / 12 * (b * b + c * c), shell_mass / 12 * (a * a + c * c), shell_mass / 12 * (a * a + b * b)]
    for m, p in items:
        dx, dy, dz = (p[i] - com[i] for i in range(3))
        inertia[0] += m * (dy * dy + dz * dz)
        inertia[1] += m * (dx * dx + dz * dz)
        inertia[2] += m * (dx * dx + dy * dy)
    return mass, com, tuple(inertia)


# 합의: 2026-11-13 회의. 250 kg PoC 보트는 무인 로봇에 너무 무거워서,
# EMILY(Hydronalix, emilyrobot.com) 공식 스펙을 참고해 더 넓고 낮게 만든 무인 구조정으로 바꿈.
# 변경: 2026-11-19 동경 — 직육면체 → A형 (구명환을 싣는 홈 + 가운데 카메라). 실험 근거는 PR 설명.
# 변경: 2026-11-30 동경 — U-Safe(말발굽 무인 구명 부이, usaferescue.com: 960 × 780 × 255 mm, 13.7 kg, 15 km/h)
#   크기 기준 배 2종. 기술은 EMILY, 모양·크기는 U-Safe. 목격자가 들고 던질 수 있게 가볍게.
#   "tube"    = 구명환 있는 배. 구명환(바깥지름 0.8 m)을 홈 안 높이 가운데에 눕혀 싣고 쏜다 → 뒤집혀도 같음.
#               홈 0.87 m(환 0.8 + 양쪽 3.5 cm)가 필요해 U-Safe 보다 큼: 1.15 × 1.16 × 0.19 m
#   "no_tube" = 구명환 없는 배 (기본). U-Safe 크기 그대로 0.96 × 0.78 × 0.255 m, 사람이 배를 직접 잡는다 (윈치·발사대 없음)
#   고르기: 환경변수 TETHER_ROBOT=tube|no_tube (import 때 한 번 읽음). 발사 구조 시나리오는 tube 만.
#   다리 폭·홈 깊이는 공식 스펙에 없어 사진에서 잰 어림값. 부품 무게는 전부 추정값 (실측 아님)
ROBOT_VARIANTS = ("tube", "no_tube")
# 변경: 2026-12-07 동경 — 기본값 tube → no_tube. 팀 결정: 튜브 있는 배는 빼고 튜브 없는 배로만 견인한다.
#   tube 관련 코드는 담당별로 정리 중 (그동안 TETHER_ROBOT=tube 로 예전 배를 고를 수 있음)
ROBOT_VARIANT = __import__("os").environ.get("TETHER_ROBOT", "no_tube")
if ROBOT_VARIANT not in ROBOT_VARIANTS:
    raise ValueError(f"TETHER_ROBOT 은 {ROBOT_VARIANTS} 중 하나 (지금 {ROBOT_VARIANT!r})")
_HULL_VARIANT = {
    # 길이, 폭, 높이, 홈 폭, 홈 깊이, 안쪽 반원 깊이, 껍데기 무게
    # tube 높이 0.19 m: 환 두께 0.15 + 위아래 2 cm. 0.255 면 12 kg 으로는 흘수가 높이의 10% 미만 (너무 얕음)
    # tube 폭 1.16 = 홈 0.87(환 0.8 + 양쪽 3.5 cm) + 다리 0.145 × 2. 다리 폭 = 폭/8 이라 물 복셀 칸(폭 8칸)과 맞아
    #   수면 넓이 오차 0.2 % (폭 1.10·다리 0.12 이면 칸보다 좁아 4.5 % 크게 잡힘)
    "tube":    dict(LENGTH=1.15, BEAM=1.16, HEIGHT=0.19, SLOT_WIDTH=0.87, SLOT_DEPTH=0.835,
                    U_INNER_ARCH_DEPTH=0.435, SHELL_MASS=5.0),
    "no_tube": dict(LENGTH=0.96, BEAM=0.78, HEIGHT=0.255, SLOT_WIDTH=0.50, SLOT_DEPTH=0.55,
                    U_INNER_ARCH_DEPTH=0.25, SHELL_MASS=5.0),
}[ROBOT_VARIANT]


class Hull:
    # 무엇: 선체를 감싸는 상자의 길이(x, 앞뒤)·폭(y, 좌우)·높이(z, 위아래) [m].
    #   실제 모양(SHAPE)은 이 상자에서 홈·문풀·뱃머리 양옆을 뺀 것. 원점 = 상자 중심
    # 사용: 로봇(부력 기준 상자 geom 크기), 물(복셀을 이 상자 기준으로 만든 뒤 모양 밖 칸을 버림)
    # 이유: 폭 1.2 m = 홈 0.9 m(구명환 바깥지름 0.8 + 여유 0.1) + 양쪽 다리 0.15 m.
    #       길이 1.5 m = 홈 깊이 0.9 + 연결부 0.3 + 뱃머리 0.3.
    #       다리를 0.3 → 0.15 m, 길이를 1.7 → 1.5 m 로 줄인 이유: 넓으면 같은 무게에 흘수가 1.4 cm 로 얕아져
    #       노즐(바닥)이 파도에 물 밖으로 나옴. 이 치수면 흘수 약 2.2 cm (직육면체 때 2.5 cm)
    #   2026-11-30 부터 값은 위 _HULL_VARIANT (U-Safe 크기 2종). 아래 이유는 A형(1.5 × 1.2 × 0.2) 때 기록
    LENGTH = _HULL_VARIANT["LENGTH"]
    BEAM = _HULL_VARIANT["BEAM"]
    HEIGHT = _HULL_VARIANT["HEIGHT"]
    # 무엇: 선체 모양. "u_safe" = 말발굽(지금), "a_frame" = A형(11/19~11/30), "box" = 상자 전체 (손 계산 시험용)
    #
    #   위에서 본 모양 (x 앞 = 위쪽, 단위 m)
    #       x=+0.75        ╱▔▔▔╲          뱃머리: 반폭 0.6 → 0.2 로 좁아짐 (x 0.45 ~ 0.75)
    #                    ╱       ╲
    #       x=+0.45     ├─────────┤
    #                   │  연결부  │       연결부 x 0.15 ~ 0.45. 카메라·전자장비·윈치가 여기
    #       x=+0.15     ├─┐     ┌─┤ ← 줄 묶는 점 (홈 앞끝 가운데)
    #                   │왼│ 홈 │오│       홈 0.9 × 0.9, 다리 폭 0.15, 다리 끝에 워터젯
    #       x=-0.75     └─┘     └─┘
    # 사용: 물(hull_contains 로 복셀 거르기), 로봇(충돌 형상), 아래 WATERPLANE_* 계산
    # 이유: 2026-11-19 실험 — 카메라를 가운데(연결부)에 두면 뱃머리보다 상하 가속도가 정지 0.82 vs 1.12,
    #       주행 1.66 vs 2.79 m/s² 로 덜 흔들림. 홈은 구명환을 싣고 뒤로 내보내는 자리
    #
    # 변경: 2026-11-30 동경 — "a_frame" → "u_safe". 기술은 EMILY, 모양은 U-Safe(말발굽 무인 구명 부이)를 따름
    #   (견인·추진 안정성). 바깥 길이·폭·높이·홈 폭·홈 앞끝·다리 폭은 A형과 같고, 앞과 홈 안쪽이 둥글다.
    #
    #   위에서 본 모양 "u_safe" (x 앞 = 위쪽, 단위 m)
    #       x=+0.75          ▁▁▁▁            바깥 아치: 홈 앞끝(x 0.15)에서 반폭 0.6 → 끝 0 (반타원, 깊이 0.6)
    #                    ╱        ╲
    #       x=+0.15     │  ╭────╮  │ ← 줄 묶는 점 (홈 앞끝 가운데)
    #                   │ ╱  홈  ╲ │       안쪽 아치: 반지름 0.45 반원 (x −0.30 ~ 0.15)
    #       x=-0.30     │ │      │ │
    #                   │왼│    │오│       다리 폭 0.15, 다리 끝에 워터젯
    #       x=-0.75     └─┘      └─┘
    #   곡선은 꺾은선(U_ARCH_SAMPLES 점)으로 근사한다. 물·충돌·겉모습이 같은 꺾은선(hull_u_pairs)을 쓴다
    SHAPE = "u_safe"
    SLOT_DEPTH = _HULL_VARIANT["SLOT_DEPTH"]    # 홈 깊이 [m] (선미부터 앞으로. A형 0.9)
    SLOT_WIDTH = _HULL_VARIANT["SLOT_WIDTH"]    # 홈 폭 [m] (A형 0.9)
    BOW_START_X = 0.45          # 뱃머리가 좁아지기 시작하는 x [m]
    BOW_TIP_HALF_BEAM = 0.2     # 뱃머리 끝 반폭 [m]
    # u_safe: 홈 안쪽 반원 깊이 [m] (= 홈 반폭이면 반원), 바깥·안쪽 아치를 나누는 점 수
    U_INNER_ARCH_DEPTH = _HULL_VARIANT["U_INNER_ARCH_DEPTH"]
    # 다리 가운데 y [m] (워터젯·흡입구가 놓이는 곳)
    LEG_Y = (_HULL_VARIANT["BEAM"] + _HULL_VARIANT["SLOT_WIDTH"]) / 4
    U_ARCH_SAMPLES = 25
    # 무엇: 연결부 가운데 구멍(문풀) (x 시작, x 끝, 반폭) [m]. None = 없음
    # 이유: 실험 때는 A 글자처럼 구멍을 뚫었지만 연결부가 0.3 m 라 부품 자리가 없어져서 뺌
    MOON_POOL = None
    # 무엇: 선체 껍데기(복합재 + 폼) 무게 [kg]. 관성 계산에서는 상자 전체에 고르게 퍼져 있다고 봄 (근사)
    # 이유: 추정값. EMILY 전체 11.8 kg 에서 추진기·배터리를 뺀 크기를 폭에 맞춰 키움 (실측 아님)
    SHELL_MASS = _HULL_VARIANT["SHELL_MASS"]   # A형 8.0 kg. U-Safe 크기는 면적에 맞춰 줄임 (추정)
    # 무엇: 배에 싣는 부품 = 이름: (무게 kg, 위치 (x, y, z) m). 몸체 좌표(FLU), 원점 = 상자 중심
    #   상자 범위: x ±0.75, y ±0.6, z ±0.1 (바닥 −0.1, 윗면 +0.1). 다리 가운데 y = ±0.525
    # 사용: 아래 MASS·COM·INERTIA 계산, Sensors 위치. 로봇 build 는 부품을 따로 만들지 않고 합친 값만 넣음
    # 이유: 무게는 전부 추정값 (직육면체 때와 같은 무게, 자리만 A형에 맞춤).
    #       뒤쪽이 홈으로 비어 부력 중심이 앞(U자 x 약 +0.167, A형 때 +0.19)에 있음 → 무게중심도 거기 오도록
    #       가장 무거운 배터리를 뱃머리에 둠 (어긋나면 뱃머리가 들린 채 뜸). 카메라는 연결부 가운데 (위 SHAPE 이유)
    # 2026-11-30: U-Safe 크기 2종. x 는 선미(−LENGTH/2)·홈 앞끝 기준으로 잡아 크기가 바뀌어도 자리가 따라감.
    #   소나는 팀 결정(11/27, 소나·열화상 안 씀)으로 무게 0, 자리(site)만 남김. 카메라는 일반 카메라 하나.
    #   배터리 x 는 무게중심이 부력 중심(WATERPLANE_CENTER_X)에 오도록 맞춘 값
    BATTERY_X_TUBE = 0.415     # 무게중심 x = 부력 중심 x 가 되도록 맞춘 값 (tube)
    BATTERY_X_NO_TUBE = 0.223  # (no_tube). 0.266 → 0.223 (2026-12-01): 미현 부분 복셀로 부력 중심 0.094 → 0.069
    PARTS = {
        "tube": {
            "battery_l":   (1.3, (BATTERY_X_TUBE, 0.25, -0.07)),   # 배터리 둘로 나눠 앞 아치 바닥 좌우
            "battery_r":   (1.3, (BATTERY_X_TUBE, -0.25, -0.07)),
            "jet_l":       (1.0, (-0.425, LEG_Y, -0.07)),  # 워터젯 (다리 끝)
            "jet_r":       (1.0, (-0.425, -LEG_Y, -0.07)),
            "electronics": (0.8, (0.33, 0.0, -0.05)),      # 통신·GPS·IMU. 앞 아치 가운데
            "winch":       (1.2, (0.30, 0.0, 0.03)),       # 줄 감는 장치. 줄 묶는 점(홈 앞끝) 바로 앞
            "sonar":       (0.0, (0.45, 0.0, -0.09)),      # 자리만 (무게 0)
            "camera":      (0.4, (0.40, 0.0, 0.17)),       # 일반 카메라. 앞 아치 윗면 위 7 cm
        },
        "no_tube": {
            "battery_l":   (2.5, (BATTERY_X_NO_TUBE, 0.15, -0.09)),   # U-Safe 13.7 kg 에 맞춤 (큰 배터리)
            "battery_r":   (2.5, (BATTERY_X_NO_TUBE, -0.15, -0.09)),
            "jet_l":       (1.2, (-0.33, LEG_Y, -0.09)),
            "jet_r":       (1.2, (-0.33, -LEG_Y, -0.09)),
            "electronics": (0.9, (0.20, 0.0, -0.05)),
            "sonar":       (0.0, (0.30, 0.0, -0.11)),
            "camera":      (0.4, (0.25, 0.0, 0.1975)),
        },
    }[ROBOT_VARIANT]
    # 무엇: 배 전체 무게 [kg], 무게중심 (몸체 좌표) [m], 관성 = 돌리기 어려운 정도 [kg·m²]
    #   관성 순서 (롤 좌우 기울기, 피치 앞뒤 기울기, 요 방향 돌기). 소유자 = 로봇. 물은 질량을 건드리지 않는다.
    # 사용: 로봇(xml inertial), 물(흘수·감쇠 — 단 물은 MuJoCo 모델에서 직접 읽음)
    # 이유: PARTS 에서 계산 (≈ 19.6 kg). 껍데기는 상자로 근사해 관성이 실제보다 조금 큼
    #       부품만 옮기면 셋이 같이 바뀜 → 따로 적다가 하나만 고치는 사고 방지
    #   계산은 클래스 아래 (껍데기 무게중심 = 모양 중심이 hull_contains 로 구해져야 해서)
    # 무엇: 선외기 무게를 별도 부품으로 둘지 (True / False).
    #   False = 선외기 무게를 MASS 에 포함, 선외기는 그림으로만 (PoC 방식)
    #   True  = 선외기 부품(Names.OUTBOARD_BODY)에 OUTBOARD_MASS 를 주고, 그만큼 MASS 에서 뺀다
    # 사용: 로봇(xml), 물(Expect.DRAFT 계산식 — True 면 선외기 무게도 더해야 함)
    # 합의: 2026-11-12 회의 — False (선외기를 별도 부품으로 두지 않음).
    # 이유: 1주차 조향은 좌우 추력 차이라 선외기가 따로 움직일 필요가 없고, 무게를 두 번 셀 위험이 없음.
    #       엔진 각도 조향 등이 필요해지면 그때 True 로 바꾸고 MASS·Expect.DRAFT 를 같이 고칠 것.
    OUTBOARD_SEPARATE = False
    # 무엇: 선외기 1대(또는 전체) 무게 [kg]. OUTBOARD_SEPARATE = True 일 때만 사용 (지금은 안 씀)
    OUTBOARD_MASS = None
    # 무엇: 줄(tether)을 묶는 점 위치 [m], 몸체 좌표(FLU). Names.TOW_POINT_SITE 가 이 자리에 놓인다.
    #   x +0.15 = 홈 앞끝(연결부 뒷면) 가운데, z +0.1 = 선체 윗면 (물 밖이라 줄이 워터젯에 빨려 들어가지 않음)
    # 사용: 로봇 build(site 위치), 가영 tether.py(줄 한쪽 끝)
    # 이유: 구명환이 홈 가운데를 지나 뒤로 끌려 나가도록 홈 앞끝 가운데에 묶음 (양쪽 다리에 줄이 걸리지 않음)
    #   2026-11-30: 홈 앞끝 가운데, 높이 가운데(z 0) → 뒤집혀도 같은 자리 (A형 때 (0.15, 0, 0.1) 윗면)
    TOW_POINT_B = (-_HULL_VARIANT["LENGTH"] / 2 + _HULL_VARIANT["SLOT_DEPTH"], 0.0, 0.0)
    # 무엇: 사람이 잡는 손잡이 점 위치 [m], 몸체 좌표(FLU). Names.BOAT_GRIP_SITE 가 이 자리에 놓인다.
    #   잡기 구조는 튜브 없는 배(no_tube)만 쓰지만, 예전 BoatHandle 처럼 두 배 모두 같은 규칙으로 둔다 (질량·접촉 없음).
    #   None 이면 site 를 만들지 않는다.
    #   지금 값 = 선미 홈 입구 가운데, 선체 바닥 위 3 cm (2026-12-04 태수 hold_mission.BoatHandle 값 그대로)
    # 사용: 로봇 build(site 위치), 태수 hold_mission.py
    # 변경: 2026-12-04 동경 — 위치를 세계 조립(BoatHandle)에서 배 계약으로 옮김. 값은 그대로.
    #   위치 변경(홈 앞끝 가운데·선체 높이 가운데, 사람이 눕게)은 태수 님과 합의 후 따로 바꾼다
    GRIP_POINT_B = (-_HULL_VARIANT["LENGTH"] / 2, 0.0, -_HULL_VARIANT["HEIGHT"] / 2 + 0.03)


def hull_contains(points_b):
    """몸체 좌표 점들(..., 3) 이 선체 모양(Hull.SHAPE) 안인지 → bool 배열 (z 는 보지 않음, 위에서 본 모양만).

    물은 상자 복셀 중 이 값이 True 인 칸만 부력에 쓰고, 아래 WATERPLANE_* 도 이 함수로 계산한다
    → 물·로봇·흘수 정답값이 같은 모양을 본다.
    """
    import numpy as np
    p = np.asarray(points_b, dtype=float)
    x, y = p[..., 0], np.abs(p[..., 1])
    inside = (np.abs(x) <= Hull.LENGTH / 2) & (y <= Hull.BEAM / 2)
    if Hull.SHAPE == "box":
        return inside
    if Hull.SHAPE == "u_safe":
        return _inside_polygon(x, p[..., 1], hull_u_polygon())
    if Hull.SHAPE != "a_frame":
        raise ValueError(f"Hull.SHAPE 는 'u_safe', 'a_frame', 'box' 중 하나 (지금 {Hull.SHAPE!r})")
    stern = -Hull.LENGTH / 2
    t = np.clip((x - Hull.BOW_START_X) / (Hull.LENGTH / 2 - Hull.BOW_START_X), 0, 1)
    half = Hull.BEAM / 2 - t * (Hull.BEAM / 2 - Hull.BOW_TIP_HALF_BEAM)
    in_slot = (x < stern + Hull.SLOT_DEPTH) & (y < Hull.SLOT_WIDTH / 2)
    in_pool = np.zeros(x.shape, dtype=bool)
    if Hull.MOON_POOL is not None:
        x0, x1, half_w = Hull.MOON_POOL
        in_pool = (x > x0) & (x < x1) & (y < half_w)
    return inside & (y < half) & ~in_slot & ~in_pool


def hull_u_pairs(arch_samples=None):
    """u_safe 외곽을 (바깥 xy, 안쪽 xy) 짝으로: 왼쪽 다리 선미 → 아치 → 오른쪽 다리 선미.

    이웃한 두 짝이 만드는 사각형(또는 삼각형)은 볼록하고, 전부 합치면 선체 모양이 된다
    → 로봇 충돌 형상은 이 조각들, 물은 이 외곽 다각형(hull_u_polygon), 겉모습은 이 짝을 따라 둥근 단면을 만든다.
    """
    import math
    n = Hull.U_ARCH_SAMPLES if arch_samples is None else int(arch_samples)
    stern = -Hull.LENGTH / 2
    outer_y, inner_y = Hull.BEAM / 2, Hull.SLOT_WIDTH / 2
    outer_x0 = stern + Hull.SLOT_DEPTH                 # 바깥 아치 시작 = 홈 앞끝
    outer_depth = Hull.LENGTH / 2 - outer_x0
    inner_depth = Hull.U_INNER_ARCH_DEPTH
    inner_x0 = outer_x0 - inner_depth                  # 안쪽 아치 시작 (다리가 곧은 구간의 끝)
    pairs = [((stern, outer_y), (stern, inner_y)), ((inner_x0, outer_y), (inner_x0, inner_y))]
    for k in range(n):
        theta = math.pi / 2 - math.pi * k / (n - 1)
        c, s = math.cos(theta), math.sin(theta)
        if abs(c) < 1e-12:
            c = 0.0
        pairs.append(((outer_x0 + outer_depth * c, outer_y * s), (inner_x0 + inner_depth * c, inner_y * s)))
    pairs += [((inner_x0, -outer_y), (inner_x0, -inner_y)), ((stern, -outer_y), (stern, -inner_y))]
    return pairs


def hull_u_polygon(arch_samples=None):
    """u_safe 외곽 다각형 (N, 2): 바깥 둘레를 따라간 뒤 안쪽 둘레를 거꾸로."""
    import numpy as np
    pairs = hull_u_pairs(arch_samples)
    outer = [o for o, _ in pairs]
    # 첫 아치 점(θ=90°)의 바깥은 곧은 다리 끝 → 바깥 둘레에 (outer_x0, outer_y) 가 들어감
    return np.array(outer + [i for _, i in pairs][::-1], dtype=float)


def _inside_polygon(x, y, polygon):
    """점(x, y)이 다각형 안인지 (짝홀 규칙). x, y 는 같은 모양 배열."""
    import numpy as np
    inside = np.zeros(np.shape(x), dtype=bool)
    xj, yj = polygon[-1]
    for xi, yi in polygon:
        crosses = (yi > y) != (yj > y)
        with np.errstate(divide="ignore", invalid="ignore"):
            x_cross = (xj - xi) * (y - yi) / (yj - yi) + xi
        inside ^= crosses & (x < x_cross)
        xj, yj = xi, yi
    return inside


def hull_cell_cover(size_xy, cells_xy, sub=None):
    """선체 상자 (길이, 폭)를 cells_xy = (nx, ny) 칸으로 나눠, 칸마다 위에서 본 선체가 덮는 비율과 덮인 부분의 중심.

    부분 복셀(2026-12-01): 칸 중심 하나로 "안/밖"을 정하면 칸보다 좁거나 칸 경계와 안 맞는 다리가
    통째로 빠지거나 더해진다 (no_tube 다리 0.14 m vs 칸 0.0975 m → 수면 넓이 6% 작음).
    그래서 칸 하나를 sub × sub 점으로 나눠 선체 안 점의 비율(0~1)과 그 점들의 가운데를 센다.
    물(make_hull_voxels)과 WATERPLANE_* 계산이 같은 점을 세므로 흘수 정답값과 물 부력이 정확히 같다.

    돌려주는 값 (모두 (nx, ny) 배열, 몸체 좌표, 원점 = 상자 중심)
      cx, cy : 덮인 부분의 가운데 (안 덮인 칸은 칸 중심)
      cover  : 덮는 비율 0 ~ 1
    """
    import numpy as np
    if sub is None:
        sub = WaterParams.VOXEL_COVER_SUBSAMPLES
    (length, beam), (nx, ny) = size_xy, cells_xy
    dx, dy = length / nx, beam / ny
    xs = (np.arange(nx) + 0.5) * dx - length / 2
    ys = (np.arange(ny) + 0.5) * dy - beam / 2
    offsets = (np.arange(sub) + 0.5) / sub - 0.5          # 칸 안 점 위치 (칸 크기에 대한 비율)
    px = xs[:, None, None, None] + offsets[None, None, :, None] * dx
    py = ys[None, :, None, None] + offsets[None, None, None, :] * dy
    px, py = np.broadcast_arrays(px, py)                   # (nx, ny, sub, sub)
    inside = hull_contains(np.stack([px, py, np.zeros_like(px)], axis=-1))
    count = inside.sum(axis=(2, 3))
    cover = count / sub ** 2
    safe = np.maximum(count, 1)
    gx, gy = np.meshgrid(xs, ys, indexing="ij")
    cx = np.where(count > 0, (px * inside).sum(axis=(2, 3)) / safe, gx)
    cy = np.where(count > 0, (py * inside).sum(axis=(2, 3)) / safe, gy)
    return cx, cy, cover


def _waterplane(step=0.005, cells=None):
    """수면에 닿는 넓이 [m²], 그 중심 x̄ [m], 2차 모멘트 (roll: ∫y², pitch: ∫(x−x̄)²) [m⁴].

    hull_contains 를 촘촘한 격자(step)로 세어 구한다. 상자면 L·B, L·B³/12, B·L³/12 와 같다.
    물의 흘수·복원력 손 계산에 쓴다 (직육면체 공식 L·B 대신).
    cells=(nx, ny) 면 넓이·중심만 물 부분 복셀과 같은 방식(hull_cell_cover: 칸마다 덮는 비율)으로 센다.
    2차 모멘트는 늘 촘촘한 격자.
    """
    import numpy as np

    nx, ny = round(Hull.LENGTH / step), round(Hull.BEAM / step)
    xs = (np.arange(nx) + 0.5) * (Hull.LENGTH / nx) - Hull.LENGTH / 2
    ys = (np.arange(ny) + 0.5) * (Hull.BEAM / ny) - Hull.BEAM / 2
    gx, gy = np.meshgrid(xs, ys, indexing="ij")
    mask = hull_contains(np.stack([gx, gy, np.zeros_like(gx)], axis=-1))
    da = (Hull.LENGTH / nx) * (Hull.BEAM / ny)
    if cells is None:
        area = float(mask.sum() * da)
        xc = float((gx * mask).sum() * da / area)
    else:
        cx, _, cover = hull_cell_cover((Hull.LENGTH, Hull.BEAM), cells)
        cda = (Hull.LENGTH / cells[0]) * (Hull.BEAM / cells[1])
        area = float(cover.sum() * cda)
        xc = float((cx * cover).sum() / cover.sum())
    i_roll = float((gy ** 2 * mask).sum() * da)
    i_pitch = float(((gx - xc) ** 2 * mask).sum() * da)
    return area, xc, (i_roll, i_pitch)




# ─────────────────────────────────────────────────────────────
# 4. 추진기 — 로봇
# ─────────────────────────────────────────────────────────────
# 결정: 2026-11-12 동경 (로봇 내부 값이라 물과 합의 불필요. 명령 형식 CMD_RANGE 만 태수와 맞춤)
class Thruster:
    # 선택지 (METHOD)
    ACC = "acc"             # ForceAccumulator.add(..., point_w=추진기 위치)
    ACTUATOR = "actuator"   # MuJoCo motor → data.ctrl (PoC 방식). 쓰면 계약의 예외로 적어 둬야 함
    # 무엇: 추력을 시뮬레이터에 넣는 방법.
    # 사용: 로봇
    # 이유: 노션 06 계약 "모든 힘은 ForceAccumulator" 와 같고, 힘 장부에 추력도 출처별로 기록돼 디버깅이 쉬움
    METHOD = ACC
    # 무엇: 추진 명령의 범위 = 리모컨 스틱. (−1 최대 후진, 0 정지, +1 최대 전진)
    # 사용: 로봇(명령 → 힘 변환), 태수 PhaseManager(명령을 보내는 쪽)
    # 이유: PoC 방식. 강화학습 라이브러리(SB3)도 −1~+1 을 기본으로 씀. 보내는 쪽은 힘 단위(N)를 몰라도 됨
    CMD_RANGE = (-1.0, 1.0)
    # 무엇: 워터젯 1대의 최대 전진 / 최대 후진 추력 [N]. 명령 +1 / −1 일 때의 힘 (2대 합쳐 전진 156 N)
    # 사용: 로봇
    # 이유: 추정값 (2026-11-13 회의). 선체 저항 어림 2 m/s 에 28 N, 3.5 m/s 에 73 N
    #       (DRAG_CD 0.6 × 잠긴 단면적 BEAM·흘수, 계산만) + 사람 끌기 약 20 N → 2대 100 N 이면 여유.
    #       후진이 약한 건 워터젯 후진 버킷 방식 가정 (Sonar EMILY 옵션). 미현 님 저항 구현 후 최고 속도로 다시 맞출 것
    # 변경: 2026-11-19 동경 — 50/20 → 100/40 N [테스트값 — 11/23 회의에서 확정]
    #   A형 잔잔한 물 최고 속도 3.3 → 4.9 m/s (9.6 노트). 참고: EMILY 최고 약 23 mph ≈ 20 노트 ≈ 10 m/s (보도 자료).
    #   주의 (같은 날 측정): 100 N 은 기본 파도에서 49° 까지 기울고, 125 N 이상은 파도에서 뒤집힘.
    #   300 N 은 잔잔한 물에서도 1 초 안에 16 m/s 로 떠올라 뒤집힘 — 물 모델에 고속 활주(떠서 미끄러짐)가 없고
    #   저항을 잠긴 비율만큼 줄여, 떠오르면 저항이 사라지기 때문. 10 m/s 급은 물 모델 보완 후 다시 정할 것
    # 변경: 2026-11-30 동경 — 100/40 → 78/31.2 N. U-Safe 최고 속도 15 km/h (4.17 m/s, 공식 스펙)에 맞춤.
    #   측정 (U-Safe 크기 배, 전진 명령 1 로 40 초, 25~40 초 평균 뱃머리 방향 속도. 1대 추력 → 잔잔한 물):
    #     tube    (12.0 kg): 60 N 3.59, 80 N 4.23 m/s → 78 N ≈ 4.17
    #     no_tube (13.7 kg): 60 N 3.54, 80 N 4.31 m/s → 78 N ≈ 4.24
    #   기본 파도에서도 80 N 까지 뒤집히지 않고 잔잔한 물 이상으로 나아감 (앞뒤로 파도 4.65·4.77, 옆 파도 5.06·5.44 m/s,
    #   최대 기울기 피치 9~15°·롤 5~13°). 후진은 같은 비율(0.4)
    MAX_FORWARD = 78.0
    MAX_REVERSE = 31.2
    # 무엇: 방향을 바꾸는 방식. "differential" = 좌우 추력 차이 (탱크처럼, 별도 키 없음)
    #   왼쪽 = 전진 − 조향, 오른쪽 = 전진 + 조향  (조향 > 0 → 왼쪽으로 돎)
    # 사용: 로봇
    # 이유: PoC 방식. 러더·선외기 회전이 필요 없어 단순 (그래서 Hull.OUTBOARD_SEPARATE = False)
    STEERING = "differential"
    # 무엇: 좌·우 워터젯 노즐 위치 [m], 몸체 좌표(FLU, 선체 중심 기준). Names.THRUSTER_L/R_SITE 가 이 자리에 놓인다.
    #   x −0.70 = 선미(다리 끝 −0.75)에서 5 cm 안쪽, y ±0.525 = 좌(+)·우(−) 다리 가운데, z −0.10 = 선체 바닥
    #   수면이 약 z −0.075 라 노즐은 약 2.5 cm 잠김 (바닥보다 더 내릴 수는 없음)
    # 사용: 로봇 build(site 위치), add_forces(추력 작용점)
    # 이유: 워터젯 본체(Hull.PARTS jet_l/r) 바로 뒤. 좌우 간격(1.05 m, A형 다리 사이)이 넓을수록 같은 추력 차이로 더 잘 돈다.
    #       z 는 2026-11-13 검증(임시 물 모델)으로 −0.09 → −0.10. −0.09(1.5 cm 잠김)는 파도에 한쪽 노즐이 자주
    #       물 밖에 나와 60 초에 99° 옆으로 돌았고, −0.10 은 33° 로 줄었음
    #   2026-11-30: 선미에서 5 cm 앞, 다리 가운데, 바닥 (A형 때 (−0.70, ±0.525, −0.10))
    POS_L_B = (-Hull.LENGTH / 2 + 0.05, Hull.LEG_Y, -Hull.HEIGHT / 2)
    POS_R_B = (-Hull.LENGTH / 2 + 0.05, -Hull.LEG_Y, -Hull.HEIGHT / 2)
    # 무엇: 좌·우 워터젯 흡입구 위치 [m], 몸체 좌표. z = 선체 바닥(−0.10) 아래 6 cm
    #   흡입구가 수면 위로 나온 스텝에는 그쪽 추력이 0 (노즐이 아니라 흡입구가 공기를 빨면 추력을 잃으므로).
    #   추력을 거는 점은 위 노즐(POS_*_B) 그대로이고 질량·부력도 그대로라 흘수는 변하지 않는다.
    #   뒤집히면 몸체 z 를 뒤집은 자리(갑판 위 6 cm)의 흡입구로 본다 (양면 워터젯 가정, Inversion)
    # 사용: 로봇 intakes_submerged (추력 차단 판정)
    # 이유: 2026-11-24 팀 제안 → 측정 (기본 파도 직진 30 초, 방향 6 가지 평균, 이때 heave 저항은 수정 전).
    #   노출 = 판정 점이 수면 위인 시간 비율: 노즐 기준 27 %, 흡입구 바닥 높이 28 %, 3 cm 아래 5 %, 6 cm 아래 1 %, 10 cm 아래 0 %
    #   → 기준점만 옮기면 효과가 없고 내려야 함. 최대 전진 속도 3.7 → 4.9 m/s (6 cm)
    # 아직 안 넣은 것: 튀어나온 흡입구의 저항·무게, 줄·바닥에 걸림 (충돌 형상 없음). x 는 다리 안쪽 임의 위치 [테스트값]
    #   2026-11-30: 선미에서 0.30 m 앞 (다리 곧은 구간 안), 바닥 아래 6 cm (A형 때 (−0.30, ±0.525, −0.16))
    INTAKE_L_B = (-Hull.LENGTH / 2 + 0.30, Hull.LEG_Y, -Hull.HEIGHT / 2 - 0.06)
    INTAKE_R_B = (-Hull.LENGTH / 2 + 0.30, -Hull.LEG_Y, -Hull.HEIGHT / 2 - 0.06)
    # 무엇: 프로펠러가 이 깊이 [m] 이상 잠겨야 추력 100%. 파도로 물 밖에 나오면 추력이 줄어든다.
    # 사용: 로봇. 물의 수면 높이 함수가 필요함 (WaterAPI 참고)
    # 결정: 비워 둠 (PoC: 0.08 m). 파도-로봇 연동(WaterAPI.LINKED = True)은 되어 있지만 깊이에 따라 줄이지는 않고,
    #   로봇은 수면 함수가 있을 때(build_world 가 Water 와 자동 연결) "흡입구가 수면 위면 추력 0" (켜고 끄기만) 으로 처리.
    #   이유: 물 밖에서도 추력이 걸리면 짧은 파도에서 공중에서 밀리다 뒤집히는 가짜 결과가 나옴 (2026-11-13 검증)
    FULL_THRUST_DEPTH = None


# ─────────────────────────────────────────────────────────────
# 9. Geom 그룹·충돌 — 가영 (통합 충돌 확인)
# ─────────────────────────────────────────────────────────────
# 번호는 9절이지만 4-1 센서(SONAR_GEOM_GROUPS)가 참조하므로 센서보다 먼저 정의한다.
# world.py build_world()가 compile 직후 모든 geom이 이 표를 따르는지 검사하고, 어긋나면 조립을 멈춘다.
# 바꿀 때는 PR에 가영 + 해당 형상을 만드는 담당(배: 동경, 수면 표시: 미현)을 태그한다.
class Groups:
    # 무엇: geom 분류 번호 (MuJoCo geom group). 뷰어 표시 토글·소나·부력 대상 필터에 쓴다.
    #       충돌 여부는 그룹이 아니라 아래 Contacts 비트로 정한다.
    VISUAL = 0      # 장식·수면 표시·시험 장치 표시. 접촉은 반드시 끈다(contype=conaffinity=0).
    PHYSICS = 3     # 선체·사람 신체·구명환의 실제 형상. 부력(buoyancy.py)·소나가 이 그룹만 본다.
    SENSOR = 4      # 센서 전용 대역 형상 예약. 현재 생성하지 않는다. 생성하더라도 접촉은 끈다.


class Contacts:
    # 무엇: 충돌 비트. MuJoCo는 (A.contype & B.conaffinity) 또는 (B.contype & A.conaffinity)가
    #       0이 아니면 두 geom의 접촉을 계산한다.
    # 규칙: 서로 다른 물체(배·사람·구명환)끼리만 부딪히고, 같은 종류끼리는 부딪히지 않는다.
    #       → 관절 팔 모드에서 사람 부위끼리 서로 밀어내는 자기 충돌이 생기지 않는다.
    # 이유: 손에 쥔 구명환과 배 접근 때 관통을 막기 위해 필요. 1주차엔 바다 바닥·수면
    #       접촉이 없으므로 월드 쪽 비트는 두지 않는다.
    BOAT = 1
    HUMAN = 2
    LIFEBUOY = 4
    # 고정 지형(방파제·바위·육지). 2026-11-19 가영: 월미도 해안 맵용. 지형끼리는 같은 world body라 충돌하지 않는다.
    # 지형 쪽 conaffinity만 배·사람·구명환 비트를 가지면 MuJoCo 규칙상 충돌하므로 다른 물체의 값은 바꾸지 않는다.
    ENV = 8
    BOAT_AFFINITY = HUMAN | LIFEBUOY
    HUMAN_AFFINITY = BOAT | LIFEBUOY
    LIFEBUOY_AFFINITY = BOAT | HUMAN
    ENV_AFFINITY = BOAT | HUMAN | LIFEBUOY
    # 배 손잡이를 잡은 동안의 사람 팔 고정 형상 (contype, conaffinity). 2026-12-07 가영 (동경 요청):
    #   부력용 팔은 옆으로 뻗은 고정 형상이라 사람이 홈(폭 0.50 m) 안으로 끌려 들어가면 홈 다리에 걸린다.
    #   잡은 동안(struggle.py)만 배와는 부딪히지 않고 지형과는 그대로 부딪힌다. 놓으면 원래 (HUMAN, HUMAN_AFFINITY).
    #   화면의 팔은 두 손을 모아 손잡이를 쥔 모습으로 따로 그린다.
    HELD_ARM = (0, ENV | LIFEBUOY)
    # PHYSICS geom이 쓸 수 있는 (contype, conaffinity) 조합. (0, 0)은 시험용으로 접촉을 끈 형상.
    ALLOWED_PHYSICS = {
        (0, 0),
        HELD_ARM,
        (BOAT, BOAT_AFFINITY),
        (HUMAN, HUMAN_AFFINITY),
        (LIFEBUOY, LIFEBUOY_AFFINITY),
        (ENV, ENV_AFFINITY),
    }


# ─────────────────────────────────────────────────────────────
# 4-0. 상하 뒤바뀜 — 로봇 (동경). 2026-11-19 결정: 전복 판정 대신 뒤바뀜을 알아채고 계속 추진한다.
#   양면 워터젯 가정: 위아래 어느 쪽으로 떠도 물속 쪽 노즐 자리(몸체 z 를 뒤집은 점)에서 물을 민다.
#   뒤집히면 몸체 왼쪽이 세상 오른쪽이 되므로 좌우 추력을 바꿔 조향 방향을 그대로 유지한다.
#   카메라는 회전 팔에 달려 있어 뒤집히면 반 바퀴 돌아 다시 위로 올라온다 (팔 무게 이동은 무시).
# ─────────────────────────────────────────────────────────────
class Inversion:
    # 무엇: 몸체 위쪽(z_b)의 세상 위쪽 성분(= cos 기울기)이 이 값보다 작아지면 "뒤집힘", 다시 이 값보다 커지면 "바로".
    # 이유: 90° 근처에서 판정이 오락가락하지 않게 사이를 둠 (약 102° 에서 뒤집힘, 78° 에서 바로) [테스트값]
    ENTER_UP_Z = -0.2
    EXIT_UP_Z = 0.2
    # 무엇: 카메라가 반 바퀴 도는 데 걸리는 시간 [s] [테스트값]
    CAMERA_FLIP_SECONDS = 1.0
    # 무엇: 카메라 팔 모터의 최대 돌림힘 [N·m]. 팔(0.6 kg, 반지름 약 0.17 m)이 옆으로 누우면 무게 돌림힘 약 1 N·m [테스트값]
    CAMERA_ARM_MAX_TORQUE = 3.0


# ─────────────────────────────────────────────────────────────
# 4-1. 센서 — 로봇
# ─────────────────────────────────────────────────────────────
# 합의: 2026-11-13 회의. 위치는 Hull.PARTS 값을 그대로 씀 (두 곳에 적지 않음)
class Sensors:
    # 무엇: 듀얼 카메라 위치 [m] (몸체 좌표). 일반 + 열화상 센서 2개가 한 상자에 들어 있는 모듈
    # 사용: 로봇 build(Names.CAMERA_BOW 생성), 비전
    # 이유: 일반 카메라로는 체온이 안 보여 열화상 센서가 따로 필요. 실제 제품도 한 상자에 둘을 넣는 경우가 많음
    CAMERA_POS_B = Hull.PARTS["camera"][1]
    # 무엇: 카메라가 아래로 숙인 각도 [rad]. 수면 근처 익수자를 화면 가운데에 두려고
    CAMERA_PITCH_DOWN = None   # 비전 담당과 합의 (후보 10°)
    # 무엇: 카메라 세로 시야각 [도] (MuJoCo fovy)
    CAMERA_FOVY = None         # 합의 전 (MuJoCo 기본 45°)
    # 무엇: 열화상 영상을 만들지 (True / False)
    # 이유: MuJoCo 에는 열화상 센서가 없어 "사람 몸만 밝게" 렌더링으로 흉내 내야 함 → 1주차는 일반 영상만
    THERMAL_ENABLED = False
    # 무엇: 소나 위치 [m] (몸체 좌표). Names.SONAR_SITE 가 이 자리에 놓인다
    SONAR_POS_B = Hull.PARTS["sonar"][1]
    # 무엇: 소나를 쓸지 (True / False)
    # 이유: 물에 뜬 익수자 찾기엔 거의 쓸모없음 (Sonar EMILY 는 가라앉은 사람·차 수색용).
    #       무게·자리만 미리 잡아 둬서 나중에 켜도 선체 계산이 안 바뀜
    SONAR_ENABLED = False
    # 광선 구현 시 사용할 그룹 필터. 0·4는 감지 대상에서 제외한다.
    SONAR_GEOM_GROUPS = (Groups.PHYSICS,)


# ─────────────────────────────────────────────────────────────
# 5. 물리 상수 — 물과 로봇이 같은 값을 써야 함
# ─────────────────────────────────────────────────────────────
class Physics:
    # 무엇: 물 밀도 [kg/m³] = 물 1 m³ 의 무게. 바닷물은 민물(1000)보다 조금 무겁다.
    # 사용: 물(부력 = 밀도 × 잠긴 부피 × g, 저항), 테스트(Expect.DRAFT)
    # 합의: 2026-11-12 회의. 이유: 바닷물 표준값 (구조 현장이 바다). 민물이면 1000
    RHO_WATER = 1025.0
    # 무엇: 중력 가속도의 크기 [m/s²].
    # 사용: 물(부력), world.py(MuJoCo option gravity). 둘이 반드시 같아야 함 → 이 값 하나만 사용
    # ⚠️ 크기만 양수로 적는다. 아래 방향(−z) 부호는 코드에서 처리 (MuJoCo 에는 (0, 0, −GRAVITY)).
    #    아래 자동 검사도 양수를 전제로 함.
    # 합의: 2026-11-12 회의. 이유: 지구 표준 중력값
    GRAVITY = 9.81


# ─────────────────────────────────────────────────────────────
# 5-1. 물 모듈 내부 설정 (미현) — 합의 안건 아님, 제안값을 채워 둠
# ─────────────────────────────────────────────────────────────
# 물 밀도와 중력은 여기서 따로 만들지 않고 Physics.RHO_WATER, Physics.GRAVITY 를 쓴다.
# (같은 값을 두 곳에 적으면 한쪽만 바뀌는 사고가 나기 쉬움)
# 이름이 WaterParams 인 이유: sim/water/water.py 의 Water(물 모듈 본체)와 헷갈리지 않게.
#   config.WaterParams = 물의 "설정값 묶음", water.Water = 그 값을 읽어 실제로 힘을 계산하는 모듈.
class WaterParams:
    # 파도가 없을 때 수면의 높이 [m]. 월드 z=0 이 수면.                     [미현 / 제안]
    SURFACE_Z = 0.0

    # 파도 = 여러 개의 사인파(물결)를 겹친 것.
    # 성분 하나 = (진폭 m, 파장 m, 진행 방향 rad, 위상 rad)
    #   진폭: 물결이 수면에서 위아래로 움직이는 높이
    #   파장: 물결 마루에서 다음 마루까지의 거리
    #   진행 방향: 물결이 나아가는 방향 (0 = 월드 +x 쪽)
    #   위상: 물결의 시작 위치를 살짝 어긋나게 해서 성분끼리 마루가 겹치지 않게 함
    # 물결이 얼마나 빨리 오르내리는지(각진동수)는 따로 적지 않는다.
    # water.py 가 "깊은 물" 공식 omega = sqrt(g · 2π / 파장) 으로 계산한다.
    WAVES_CALM = ()                                                         # [미현 / 제안] 잔잔한 물 (테스트용)
    WAVES_DEFAULT = (                                                       # [미현 / 제안] 기본 파도: 사인파 3개 합
        (0.10, 8.0, 0.0, 0.0),
        (0.05, 4.0, math.radians(30), 1.3),
        (0.02, 2.0, math.radians(-45), 2.1),
    )
    # 너울·풍랑·잔물결. sim/water/sea.py 의 Sea('three') 가 이 값만 읽는다.
    # 전체 실행(run_sim)에서 파도를 켜면 이 값을 쓴다. WAVES_DEFAULT(team)와는 별개다.
    WAVES_THREE = (
        (0.20, 12.0, 0.0, 0.0),
        (0.10, 5.0, math.radians(25), 1.3),
        (0.04, 2.0, math.radians(-40), 2.1),
    )

    # 부력 계산용 복셀(작은 상자) 개수: 선체를 몸체 x·y·z 방향으로 각각 몇 칸으로 자를지.
    # 각 상자가 물에 얼마나 잠겼는지 더해서 부력을 구한다. 칸이 많을수록 정확하지만 느려진다.
    # water.py 가 시작(bind) 때 Names.HULL_GEOM 의 크기를 읽어 상자를 직접 만들고, 선체 모양 밖 칸은 버린다.
    # 2026-11-19 A형으로 바꾸며 (8, 4, 4) → (30, 8, 4): 칸 0.05 × 0.15 m 라 홈(x +0.15, y ±0.45)·
    #   뱃머리 시작(x +0.45) 경계가 칸 경계와 맞음. 남는 칸 약 460개 (상자 전체 960개 중)
    VOXEL_RES = (30, 8, 4)
    # 부분 복셀: 칸 하나를 위에서 보고 이 수 × 이 수 점으로 나눠 선체가 덮는 비율을 센다 (config.hull_cell_cover).
    # 2026-12-01 미현: 칸 중심 하나로 안/밖을 정하면 no_tube 다리(0.14 m, 칸 0.0975 m)가 70%만 잡혀
    #   수면 넓이 −6%, 부력 중심 +25 mm, 앞뒤 복원력 −18%. 16 이면 넓이 오차 0.1% 안 (시작 때 한 번만 계산)
    VOXEL_COVER_SUBSAMPLES = 16
    # 선체를 속이 꽉 찬 덩어리로 본다 (갑판 위로 물이 들어차는 침수는 계산하지 않음).  [미현 / 제안]
    HULL_IS_SOLID = True

    # 물 자체가 흐르는 속도 (월드 좌표) [m/s].
    # 1주차는 해류 없음. 해류를 누가 넣을지는 Owner.CURRENT 합의 후 결정.          [미현 / 제안]
    WATER_VELOCITY_W = (0.0, 0.0, 0.0)

    # ── 물 저항 (배가 물을 헤치고 움직일 때 받는 브레이크 힘) ──
    # 순서: (surge 앞뒤, sway 좌우, heave 위아래)
    # 속도 제곱에 비례하는 저항 계수: F = -0.5 · rho · Cd · A · |v| · v
    #   (A = 그 방향에서 본 선체 단면적, v = 물에 대한 상대속도)           [미현 / 제안]
    DRAG_CD = (0.6, 1.2, 1.5)
    # 속도에 그냥 비례하는 저항 계수 [N·s/m]: 느리게 움직일 때 배를 멈추게 해 줌.
    # heave(위아래)는 아래 HEAVE_DAMPING_RATIO 로 자동 계산하므로 None.  [미현 / 제안]
    DRAG_LINEAR = (5.0, 15.0, None)
    # 위아래 출렁임을 얼마나 빨리 가라앉힐지 (감쇠비, 0~1 사이).
    #   0 에 가까우면 오래 출렁이고, 1 에 가까우면 바로 멈춘다.
    # water.py 계산식: c = 2 · zeta · sqrt(m · k),  k = rho · g · L · B
    #   (m 은 MuJoCo 의 model.body_subtreemass 에서 읽음 → 질량이 바뀌어도 자동 반영)
    # PoC 에서는 이 값을 작게 잡았다가 파도와 박자가 맞아 출렁임이 계속 커졌음(공진). [미현 / 제안]
    HEAVE_DAMPING_RATIO = 0.3
    # 회전 저항: 배가 기울거나 도는 것을 막는 힘. 순서: (roll 좌우 기울기, pitch 앞뒤 기울기, yaw 방향 돌기)
    # 좌우·앞뒤 기울기(roll·pitch)는 위아래 출렁임처럼 "감쇠비"로 정하고, 계수는 water.py 가 계산한다.
    #   계산식: c = 2 · zeta · sqrt(k · I)
    #     I = 돌리기 어려운 정도(관성), k = 기울였을 때 되돌아오려는 힘의 세기(복원 강성)
    #     k = m · g · GM   (GM = 메타센터 높이: 클수록 오뚝이처럼 잘 일어남. 직육면체 공식으로 계산)
    #   → 배 무게·크기·무게중심이 바뀌어도 "얼마나 빨리 흔들림이 멎는지"는 그대로 유지된다.
    # 이유: 처음 제안한 숫자(8, 8)는 이 배 기준 감쇠비 약 0.02·0.003 이라 기울면 거의 안 멈췄음
    #       (동경 님 지적, PoC 롤 300·피치 600). PoC heave 공진과 같은 종류의 문제.  [미현 / 제안]
    ROT_DAMPING_RATIO = (0.3, 0.3)                                          # [미현 / 제안] (roll, pitch) 감쇠비
    # 회전 속도에 비례하는 계수 [N·m·s/rad]. roll·pitch 는 위 감쇠비로 자동 계산하므로 None.
    # yaw(방향 돌기)는 되돌아오려는 힘이 없어 감쇠비를 정의할 수 없음 → 숫자로 둠.  [미현 / 제안]
    ROT_DRAG_LINEAR = (None, None, 6.0)
    ROT_DRAG_QUAD = (2.0, 2.0, 4.0)                                         # [미현 / 제안] 회전 속도 제곱에 비례

    # 부가질량: 배가 속도를 바꿀 때 주변 물도 같이 밀어야 해서 실제보다 무겁게 느껴지는 효과.
    #   속도가 일정하면 0 (저항과 다름). water.py 가 F = −(계수 × 배 질량) × 가속도 를 몸체 축마다 건다.
    #
    # 왜 기본값이 꺼져 있나 (False)
    #   1) 아래 계수가 아직 확정값이 아니다 (surge 는 근거 미확인, sway 는 자료 범위 밖으로 추정한 값).
    #   2) 켜면 모든 시뮬레이션의 배 가속이 바뀐다 → 로봇(동경)·견인(가영) 테스트 결과가 달라질 수 있다.
    #   → 구현과 테스트(tests/water/test_water.py 7번, 켠 상태로 검사)는 되어 있다.
    #     켤지는 계수 근거를 확인한 뒤 팀 회의에서 정한다. 켤 때는 동경·가영 태그.            [미현 / 제안]
    # 2026-12-04 켬 (미현): 사람·구명환 부가질량(RescueWater)을 넣으면서 배도 함께 켬. 계수는 아래 그대로
    #   (surge 임시, sway 자료 기반 추정). 동경·가영 확인 필요.
    ADDED_MASS_ENABLED = True
    # 계수 = 배 질량 대비 비율 (떠 있는 배는 배 질량 = 밀어낸 물 질량). 순서 (surge 앞뒤, sway 좌우, heave 위아래)
    #   surge 0.05: 앞으로 가속할 때 5% 더 무거움 (좁은 앞면이라 같이 밀리는 물이 적음)
    #               [근거 미확인 임시값]
    #   sway  0.3 : 옆으로 밀릴 때 30% 더 무거움 (넓은 옆면이라 같이 밀리는 물이 많음)
    #     왜 0.3 인가 (2026-11-15, 이전 임시값 0.5 에서 변경)
    #       - 실험 자료: 상자 모양 단면을 옆으로 흔든 실험(Vugts 1968)에서,
    #         배가 납작할수록(폭 ÷ 흘수 = B/T 가 클수록) 이 값이 작아진다.
    #           B/T = 2 → 약 1.4,  B/T = 4 → 약 0.85,  B/T = 8 → 약 0.5   (느린 움직임 기준)
    #         출처: GHS SeaKeeping 검증 문서 Figure 2 (https://www.ghsport.com/SK_Validation.pdf)
    #       - 우리 배는 B/T ≈ 0.6 ÷ 0.025 ≈ 24 로 훨씬 납작하다.
    #         자료는 B/T = 8 까지만 있어서, 같은 경향으로 이어 보면 약 0.2~0.3 → 위쪽 끝 0.3 을 고름.
    #       - 주의: 표 범위 밖으로 추정한 값이다. 또 자료는 "무한히 긴 단면" 기준이라,
    #         짧은 우리 배(길이 ÷ 폭 ≈ 2.2)는 실제로 이보다 더 작을 수 있다.
    #   두 값 모두 1 미만이어야 한다: 직전 스텝 가속도로 힘을 거는 방식이라 1 이상이면 계산이 발산할 수 있음.
    #   heave None = 아직 미지원. 납작한 선체라 배 질량보다 클 가능성이 커서(위 조건 위반) 다른 방식이 필요.
    #     숫자를 넣으면 water.py 가 바로 에러를 낸다 (조용히 무시하지 않음).
    #                                                             [미현 / surge 임시, sway 자료 기반 추정]
    ADDED_MASS_COEF = (0.05, 0.3, None)

    # ── 고속 활주 양력 (2026-11-21, 동경 님 요청 1 "고속 활주를 반영해 주세요") ──
    # 빠른 배는 뱃머리를 살짝 든 채 물을 아래로 밀어내고, 그 반작용으로 떠오른다 (수상스키와 같은 원리).
    #   부력(잠긴 부피)과는 다른 힘이라 복셀 부력만으로는 생기지 않는다.
    # water.py planing_lift() 계산식 (Savitsky 1964 평판 활주 양력 중 "속도로 생기는 항"만 사용):
    #   양력 L = ½ · ρ · V² · b² · C · λ^0.5 · τ^1.1
    #     V = 앞으로 가는 속도, τ = 뱃머리 들린 각도(트림) [도], b = 젖은 바닥 평균 폭,
    #     λ = 젖은 바닥 길이 ÷ b, C = PLANING_LIFT_COEF
    #   Savitsky 식의 나머지 항(정지 부력 몫)은 빼고 쓴다 → 복셀 부력과 두 번 세지 않기 위해.
    #   힘 방향은 바닥에 수직(몸체 +z). 그래서 배가 기울면 일부가 뒤로 향해 "유도 저항"이 저절로 생긴다.
    #   작용점도 Savitsky 압력 중심 식으로 정한다 (젖은 바닥 뒤끝에서 앞으로 lp).
    #   τ 자리에는 받음각 α = τ − atan(위아래 속도 ÷ V) 를 쓴다 (2026-11-21 보완). 내려앉는 중이면 세게,
    #   떠오르는 중이면 약하게 받쳐서 위아래 출렁임을 멈추게 한다 (없을 때 300 N 에서 계속 출렁였음).
    # 출처: Savitsky, D. (1964) "Hydrodynamic Design of Planing Hulls", Marine Technology 1(1).
    #   이 식은 바닥이 평평한(데드라이즈 0°) 판 기준이고, 검증 범위는 대략 τ 2~15°, λ ≤ 4.
    #   우리 A형 선체(홈이 있는 판)에 맞는지는 아직 검증 전 → 채연 님 추력-속도 측정 후 조정.  [미현 / 제안]
    PLANING_ENABLED = True
    PLANING_LIFT_COEF = 0.012       # Savitsky 식의 계수 그대로                              [미현 / 문헌값]
    PLANING_MAX_TRIM_DEG = 15.0     # 트림이 이보다 커도 이 각도로 계산 (식의 검증 범위 끝)        [미현 / 제안]
    # 속도 계수 Cv = V / √(g·b) 가 이 범위 아래쪽 끝보다 작으면 양력 0, 위쪽 끝 이상이면 그대로, 사이는 부드럽게.
    #   Savitsky 식의 검증 범위는 Cv 0.6 ~ 13 (위 출처). 그보다 느리면 배는 활주가 아니라 배수량 상태다.
    #   우리 배(젖은 폭 약 1.06 m)는 Cv 0.6 ≈ 1.9 m/s. 2026-12-04 파도 측정: 이 범위 밖(1.2 m/s)에서도
    #   양력이 무게의 14 % 였다.                                                         [미현 / 문헌 범위]
    PLANING_CV_FADE = (0.3, 0.6)
    # ⚠️ 2026-12-04: 트림·위아래 속도는 "수평선"이 아니라 "배 아래 수면" 기준으로 잰다 (water.planing_lift).
    #   수평 기준이면 파도 비탈을 따라 기울거나 수면과 같이 오르내리는 배를 "바닥이 물을 친다"로 세어,
    #   파도에서 배가 떠올라 잔잔한 물보다 빨랐다 (최대 명령 4.19 → 5.96 m/s).
    # 바닥 칸이 이 깊이 [m] 이상 잠겨야 "완전히 젖은 칸"으로 센다. 그보다 얕으면 비율만큼만.
    #   살짝 닿는 순간 젖은 넓이가 0 → 전체로 튀면서 힘이 갑자기 생기는 것을 막는다.        [미현 / 제안]
    PLANING_WET_DEPTH = 0.005       # 아래 바닥 마찰도 같은 기준으로 "젖은 넓이"를 센다

    # ── 젖은 바닥 마찰 (2026-11-21, 동경 님 요청 2 "떠올라도 저항이 사라지지 않게") ──
    # 위 DRAG_CD 2차 저항은 잠긴 비율(앞면 넓이 = 폭 × 흘수)만큼 줄어서, 활주로 떠오르면 거의 0 이 된다.
    # 그런데 실제 배는 떠올라도 물에 닿은 바닥이 물에 쓸리며 마찰 저항을 받는다.
    # water.py bottom_friction(): F = ½ · ρ · V² · S · Cf
    #   S  = 물에 닿은 바닥 넓이 (잠긴 부피가 아니라 닿은 넓이 → 닿아 있는 한 사라지지 않음)
    #   Cf = ITTC-1957 마찰선 0.075 / (log10 Re − 2)²,  Re = V · 젖은 길이 / ν
    # 출처: ITTC (1957) 모형선-실선 상관 마찰선. 매끈한 판 기준이라 실제 선체 거칠기는 반영 안 함.
    # 주의: 지금 DRAG_CD 의 surge 0.6 은 마찰이 따로 없던 때 정한 값이라, 마찰과 일부 겹칠 수 있다.
    #   → 요청 3(고속 계수 검증)에서 채연 님 측정과 같이 다시 맞출 것.                    [미현 / 제안]
    FRICTION_ENABLED = True
    # 바닷물 동점성계수 [m²/s], 15 °C 기준 약 1.19e-6 (ITTC 권고 물성표 7.5-02-01-03)      [미현 / 문헌값]
    WATER_KINEMATIC_VISCOSITY = 1.19e-6
    # 마찰 식을 쓰는 가장 작은 레이놀즈 수. 이보다 느리면 이 값으로 계산 (식이 log10 Re → 2 에서 터짐).
    #   아주 느릴 때는 힘이 속도² 라 거의 0 이어서 결과에 영향이 작다.                        [미현 / 제안]
    FRICTION_RE_MIN = 1.0e5

    # 물 모듈이 제대로 돌기 위한 조건. max_dt = 허용하는 가장 긴 시뮬레이션 한 칸 시간 [s].
    # Sim.TIMESTEP 합의 결과에 맞춰 바꿀 것.                                 [미현 / 제안]
    # 추천: 0.002 s로 시작하고, 채연 님 속도 측정(bench_speed.py) 결과를 보고 0.004 s로 올려도 안정적인지 나중에 확인. 
    REQUIRES = {"max_dt": 0.002}


# 무엇: 수면에 닿는 넓이 [m²], 2차 모멘트 (roll, pitch) [m⁴]. 모양(SHAPE)에서 계산 (pitch 는 넓이 중심 기준)
# 사용: 물(흘수·위아래 출렁임 세기·복원력), Expect.DRAFT
# 무엇: 수면에 닿는 넓이 중심 x [m] = 똑바로 뜬 배의 부력 중심 x. 무게중심 x 가 여기와 같아야 수평으로 뜸
# 넓이·중심은 물 부분 복셀과 같은 방식(VOXEL_RES 칸마다 덮는 비율, hull_cell_cover)으로 센다:
#   물 부력이 실제로 보는 넓이와 흘수 정답값이 같아짐. 2026-12-01 부분 복셀로 바꿔 실제 모양 넓이와 0.1 % 안
#   (전에는 칸 중심만 봐서 no_tube 는 다리가 칸과 안 맞아 6% 작게 잡혔음)
Hull.WATERPLANE_AREA, Hull.WATERPLANE_CENTER_X, Hull.WATERPLANE_INERTIA = _waterplane(cells=WaterParams.VOXEL_RES[:2])
# 껍데기는 모양 전체에 고르게 퍼져 있다고 봄 → 껍데기 무게중심 = 모양 중심 (z 는 상자 가운데)
Hull.MASS, Hull.COM, Hull.INERTIA = _mass_properties(
    Hull.SHELL_MASS, (Hull.LENGTH, Hull.BEAM, Hull.HEIGHT), Hull.PARTS,
    shell_center=(Hull.WATERPLANE_CENTER_X, 0.0, 0.0))


# 사람·고정 구명환의 실험용 물성. 실측·인체 타당성 검증 전 가정값.
# 물 부피는 외형 합집합의 복셀로 계산하며 체중에 맞춰 강제로 부풀리지 않는다.
class RescueWater:
    VOXEL_SIZE = 0.04  # m; 부력 형상 샘플 간격
    DRAG_LINEAR = (30.0, 40.0, 120.0)  # N·s/m, 사람 로컬 축
    # 2차 저항 Cd. 2026-12-04(미현)부터 몸체 상자 면적이 아니라 복셀 그림자 넓이(water 의 projected_areas)에 곱한다.
    #   팔 벌린 기본 사람: 상자 대비 실제 면적 x 0.39 · y 0.68 · z 0.21 → 같은 Cd 여도 저항이 그만큼 줄었다.
    #   (이전 상자 면적 기준 1.7 m/s 머리 방향 약 490 N → 약 220 N, 선형 항 51 N 포함)
    DRAG_CD = (0.8, 1.0, 1.0)
    ROT_DRAG_LINEAR = (15.0, 20.0, 15.0)  # N·m·s/rad
    ROT_DRAG_QUAD = (2.0, 2.0, 2.0)
    # ── 부가질량 (2026-12-04, 미현) ── 사람·구명환이 속도를 바꿀 때 주변 물도 같이 밀어야 하는 효과.
    #   부가질량 [kg] = 계수 × 지금 잠긴 부피 × ρ  (몸체 축마다). 물 밖이면 0 → 공중의 환에는 걸리지 않음.
    #   배(WaterParams.ADDED_MASS_*)와 달리 부가질량이 자기 질량보다 커도 된다 (환은 질량 2.5 kg, 잠기면 물 36 kg).
    #     water.py 가 "부가질량이 없을 때의 가속도"를 한 스텝 늦게 추정해 m/(m+m_a) 비율만 덜 가속되게 한다.
    #   사람 계수: 몸을 가늘고 긴 회전타원체(길이 ÷ 지름 약 6)로 본 Lamb 계수 — 길이 방향 k1 ≈ 0.045,
    #     옆 방향 k2 ≈ 0.94 (Newman, "Marine Hydrodynamics" 1977, 4.13 표). 위아래(z)도 옆과 같게 둠.
    #     팔다리·수면 효과는 빠진 근사값.                                                  [미현 / 문헌 근사]
    ADDED_MASS_ENABLED = True
    ADDED_MASS_COEF = (0.05, 0.9, 0.9)   # (x 머리 방향, y 옆, z 배·등 방향), 잠긴 물 질량 대비


# 구명환 전용 물 계수 (2026-12-04, 미현). 전에는 사람 값(RescueWater)을 그대로 썼다.
#   몸체 축: x = 고리 면에 수직 (환의 축), y·z = 고리 면 안. 물에 누우면 x 가 위아래.
#   2차 저항 면적은 복셀 그림자 넓이(water 의 projected_areas)라서 가운데 빈 곳이 이미 빠진다
#   (x: 상자 0.69 m² → 실제 0.29 m²). → DRAG_CD 에는 문헌 Cd 를 그대로 넣는다.
class LifebuoyWater:
    # x: 고리 면을 정면으로 미는 방향. 얇은 고리 Cd 약 1.2 (Hoerner, "Fluid-Dynamic Drag" 1965, 3장)
    # y·z: 고리 면을 따라 움직이는 방향. 원기둥 가로 흐름 Cd 약 1.0                      [미현 / 문헌 근사]
    DRAG_CD = (1.2, 1.0, 1.0)
    # 느린 속도에서 멈추게 하는 선형 항 [N·s/m]. 2차 항은 속도² 라 느리면 거의 0 이 되기 때문.
    #   잠긴 물 질량이 사람의 약 절반(36 kg vs 74 kg)이라 사람 값의 절반 수준, 면에 수직(x)이 가장 큼.  [미현 / 가정값]
    DRAG_LINEAR = (20.0, 10.0, 10.0)
    # 회전 2차 [N·m·s²/rad²]: 면 안 축(y·z)으로 뒤집힐 때 = ½ ρ Cd ∫|d|³ dA (고리 넓이 적분, Cd 1.2) ≈ 3.0.
    #   x 축 둘레로 돌 때(고리가 제자리에서 돎)는 표면 마찰뿐이라 작게.                       [미현 / 계산 + 가정값]
    ROT_DRAG_QUAD = (0.1, 3.0, 3.0)
    ROT_DRAG_LINEAR = (0.2, 1.0, 1.0)     # N·m·s/rad, 느린 회전 멈춤용                     [미현 / 가정값]
    # 부가질량 계수 (잠긴 물 질량 대비). 가는 원형 튜브(굵기 ≪ 고리 지름)는 튜브에 수직인 흐름에서 원기둥과 같은
    #   단위 길이 부가질량 ρπr² 를 갖는다 → 고리 면에 수직(x)은 튜브 전체가 수직이라 1.0,
    #   면 안(y·z)은 튜브의 절반 정도만 수직이라(cos² 평균) 0.5.                            [미현 / 세장체 근사]
    ADDED_MASS_COEF = (1.0, 0.5, 0.5)
    # 잠긴 비율로 2차 저항 면적을 줄이지 않는 축 (물에 누운 환은 x 가 위아래 → 바닥 넓이는 잠긴 정도와 무관).
    #   배·사람은 2 (z). water.wetted_drag 의 flat_axis.
    FLAT_AXIS = 0


# ─────────────────────────────────────────────────────────────
# 6. 소유권 — 같은 힘을 두 번 넣지 않기 위한 약속
# ─────────────────────────────────────────────────────────────
# 확정 (노션 06):
#   선체 질량·관성 → 로봇      부력 → 물        선체 물 저항 → 물
#   추력           → 로봇      부가질량 → 물    (로봇 질량에 미리 더하지 않음)
#   로봇은 추진 모델에 저항 항을 넣지 않고, 물은 프로펠러 효과를 넣지 않는다.
# 아래는 노션 표에 없는 회색 지대. 값은 Owner.WATER 또는 Owner.ROBOT 만 쓴다 (문자열 직접 쓰지 않음).
# 코드에서는 "if config.Owner.WIND == config.Owner.WATER: 바람을 넣는다" 처럼 담당일 때만 넣는다.
# 합의: 2026-11-12 회의 — 원칙 "배가 스스로 내는 힘은 로봇, 바깥 환경이 배에 주는 힘은 물".
class Owner:
    # 선택지 (담당 모듈 이름표)
    WATER = "water"   # 미현 water.py
    ROBOT = "robot"   # 동경 robot.py
    # 무엇: 바람 힘(물 위로 나온 선체·콘솔이 받는 힘)을 누가 넣나. PoC 는 로봇(boat.py)이 넣었음
    # 이유: 파도·해류와 같은 환경 힘이라 한 파일에 모음. 바람 받는 면적은 Hull 값에서 읽음. 1주차는 바람 0
    WIND = WATER
    # 무엇: 해류(물 자체의 흐름)를 누가 넣나. 미현 님 WaterParams.WATER_VELOCITY_W 가 이 자리 (1주차는 0)
    # 이유: 저항 계산("물에 대한 배 속도") 안에 들어가는 값. PoC 도 물(hull.py)이 처리
    CURRENT = WATER
    # 무엇: 저항 계수 값(WaterParams.DRAG_* 등)을 누가 정하나
    # 이유: 계산식이 물 코드에 있으니 계수도 같은 곳에서 관리.
    # ⚠️ 회전 저항(ROT_DRAG_*)이 PoC 보다 수십 배 작음 (PoC 롤 300·피치 600 vs 8·8) — 흔들림 테스트로 확인할 것
    #    → 반영: roll·pitch 를 감쇠비(WaterParams.ROT_DAMPING_RATIO = 0.3)로 바꿈. 계산값 롤 약 124·피치 약 708.
    #      흔들림이 멎는지는 tests/water/test_water.py 에서 확인 (미현)
    DRAG_COEFFS = WATER


# ─────────────────────────────────────────────────────────────
# 7. 물 ↔ 로봇 주고받는 함수 — 형태만 합의, 구현은 water.py
# ─────────────────────────────────────────────────────────────
class WaterAPI:
    # 무엇: 수면 높이 함수 wave_height(x, y, t) -> z 가 여러 점을 한 번에(배열로) 받을지 (True / False).
    # 사용: 로봇(흡입구 위치의 수면 높이), 물(복셀 위치의 수면 높이)
    # 이유: PoC 에서 점 개수보다 함수 호출 횟수가 더 비쌌음 → 한 번에 받는 쪽이 빠름.
    #       물 복셀(8×4×4 = 128칸)도 한 번에 물어야 함.
    # 합의: 2026-11-12 회의 — True. 미현은 1주차에 wave_height 의 x, y 를 numpy 배열로도 받게 만들어 둔다
    #       (연동은 안 해도 함수 모양만 맞춰 두면 나중에 로봇이 바로 씀).
    WAVE_HEIGHT_VECTORIZED = True
    # 무엇: 로봇이 워터젯 흡입구(Thruster.INTAKE_*_B) 위치의 수면 높이를 어떻게 얻나.
    #       "function" = 물 객체의 wave_height 함수를 로봇에 넘겨, 로봇이 필요할 때 직접 부른다 (공유 dict 없음).
    # 사용: world.py _connect_surface — 조립 때 세계에 Water 가 하나면 surface_height 가 비어 있는 Robot 에 넘긴다.
    #       모듈끼리 서로 import 하지 않도록 조립하는 world.py 에서 연결한다.
    # 합의: 2026-11-12 회의 — 그땐 정하지 않음 (후보: Water 객체 속성 / 공유 dict).
    #       2026-11-20 연동 구현(미현, 1fde467)에서 함수 전달로 정함.
    SHARED_STATE = "function"
    # 무엇: 파도-로봇 연동이 켜져 있는지 (True / False). True 면 흡입구가 수면 위로 나온 스텝에 그쪽 추력이 0.
    #       수면 함수가 연결되지 않은 로봇(세계에 Water 가 없거나 둘 이상)은 지금도 "항상 물속" 으로 가정한다.
    # 합의: 2026-11-12 회의 — 1주차엔 안 넣음 (옛 이름 USE_IN_WEEK1 = False).
    #       1주차 완료 기준(잔잔한 물에서 뜨기·앞으로 가기)에 파도가 필요 없었음.
    #       2026-11-20 연동 구현(1fde467)으로 True. 이 값은 기록용이며 코드가 읽어 켜고 끄지는 않는다.
    LINKED = True


# ─────────────────────────────────────────────────────────────
# 8. 시뮬레이션 설정 — world.py 에서만 적용
# ─────────────────────────────────────────────────────────────
class Sim:
    # 무엇: 시뮬레이션 한 칸의 시간 [s]. 작을수록 정확하지만 느리다. (0.002 s = 1초에 500칸 = 500 Hz)
    # 사용: world.py(MuJoCo option timestep). world.py 는 시작 시 모든 모듈의
    #       REQUIRES["max_dt"] ≥ TIMESTEP 인지 검사하고 아니면 멈춘다 (가영, 노션 06 문제 5)
    # 합의: 2026-11-12 회의 — 0.002 s (500 Hz).
    # 이유: PoC 에서 실제로 돌려 안정적이었던 값. 노션 초안 0.004 s(250 Hz)는 이 배 모델로 돌려 본 적 없음.
    #       채연 속도 측정(bench_speed.py) 후 0.004 s 로 올려도 안정적인지 확인하면 그때 올린다
    #       (올릴 때는 WaterParams.REQUIRES["max_dt"] 도 같이 올려야 world.py 검사를 통과).
    # 결정은 가영(world.py)·태수(단계 전환)에게 공유할 것.
    TIMESTEP = 0.002
    # 무엇: 시뮬레이터가 다음 칸을 계산하는 방법.
    # 이유: PoC·노션 초안과 같음. 저항·감쇠 힘이 큰 모델에서 빠르고 안정적인 편 (MuJoCo 권장 관례)
    INTEGRATOR = "implicitfast"
    # 무엇: 제어 명령을 바꾸고 기록을 남기는 주기 [Hz]. 50 Hz = 1초에 50번 = 물리 10칸(0.002 s × 10)마다 한 번.
    # 이유: 노션 초안 값. 사람이 조종하는 배의 반응 속도로 충분 (실험으로 정한 값 아님)
    CONTROL_HZ = 50
    # 무엇: MuJoCo 내장 유체 모델(option density/viscosity)을 끈다 (True 고정).
    # 이유: 미현 님 물 모델과 같이 켜면 저항이 두 번 들어감. world.py 시작 시 assert (노션 06 확정 규칙)
    BUILTIN_FLUID_OFF = True


# ─────────────────────────────────────────────────────────────
# 9. Geom 그룹·충돌 — 정의는 4-1 센서 바로 위 (Groups·Contacts)
# ─────────────────────────────────────────────────────────────
# geom = MuJoCo 의 모양 하나. 그룹 번호로 "보이기만 하는 것 / 부딪히는 것 / 센서용"을 나눈다.


# ─────────────────────────────────────────────────────────────
# 9-1. 사람 모델 내부 설정 — 가영의 독립 구현용 시험 초안
# ─────────────────────────────────────────────────────────────
# 아래 수치는 실측·논문·팀 회의에서 확정한 값이 아니다. 단순 모델 구현을 시작하기 위해
# 가영 작업 브랜치에 둔 가정값이며, 실제 사람을 정확히 재현한다는 뜻이 아니다.
# human.py가 이 값을 읽는다. 부력은 Water의 명시적 시험 대상으로 선택하고 줄은 구명환에 연결한다.
class Human:
    # humanoid: mesh 몸통·타원형 머리·분절 팔다리를 한 body에 고정한 시험용 모델.
    # 관절 운동·기도·접촉 지지는 후속 작업. 기존 box도 Human(shape='box')로 시험 가능.
    SHAPE = "humanoid"
    # 아래 세 값은 기존 상자 시험 모드의 전체 길이·폭·두께 [m].
    # MuJoCo box의 size는 반길이이므로
    # 구현할 때 (LENGTH/2, WIDTH/2, HEIGHT/2)를 전달해야 한다.
    # 사람 로컬 축 제안: +x 머리 쪽, +y 왼쪽, +z 몸의 앞면 쪽.
    # 월드에서 눕거나 서 있는 자세는 배치 시 회전으로 정한다 (아직 미정).
    LENGTH = 1.7
    WIDTH = 0.4
    HEIGHT = 0.2
    # 무엇: 사람 모델 전체 질량 [kg]. 단순 구현용 가정값이며 검증된 대표값이 아니다.
    # 질량은 human.py에서만 설정하고, 물 모듈이 이를 다시 추가하지 않는다.
    MASS = 70.0
    # 무엇: 몸집 단계. Human(size=...)로 고르며 생략하면 SIZE를 쓴다.
    # 값: (키 [m], 몸무게 [kg]). medium은 아래 기준 형상 그대로(머리끝~발끝 약 1.74m, MASS 70kg).
    # 근거(2026-11-19 가영): ANSUR II 공개 자료(미 육군 2012, 남 4,082·여 1,986명) 실측 stature·weightkg에서 직접 계산.
    #   small = 여성 하위 5% (152.5cm, 51.3kg), large = 남성 상위 5% (187.0cm, 110.7kg).
    #   "여성 5% ~ 남성 95%"는 인체 설계에서 성인 90%를 포괄하는 관례 범위다. 참고: 한국 8차 인체치수조사
    #   (2020~21) 평균 키 남 172.5cm·여 159.6cm.
    #   https://www.openlab.psu.edu/ansur2/
    # 크기 바꾸는 법(human.py): 길이는 키 비율 s로 늘이고, 몸통·팔다리 굵기는 추가로 k = √(질량비 / s³)배 한다.
    #   부피 ∝ s³k² = 질량비 → 평균 밀도가 medium과 거의 같아 물에 뜨는 정도가 유지된다.
    #   머리·손·발·얼굴은 길이 비율 s만 적용한다.
    SIZE = "medium"
    SIZES = {"small": (1.525, 51.3), "medium": (None, None), "large": (1.870, 110.7)}
    # medium 형상의 키 [m] (머리끝~발끝, 2026-11-19 측정 1.736m). 길이 비율 s = 키 / REFERENCE_HEIGHT.
    REFERENCE_HEIGHT = 1.736
    # 기존 box 모드에서만 지정하는 무게중심 [m].
    # humanoid 모드의 무게중심·관성은 아래 부위별 형상·질량에서 MuJoCo가 계산한다.
    COM = (0.0, 0.0, 0.0)

    # 아래 형상·질량 비율도 모두 검증 전 가정값이다. +x 머리, +y 왼쪽, +z 몸 앞면.
    # 캡슐 좌표는 양 끝 구 중심 두 점이다 (튜브 반지름만큼 더 뻗어 나옴).
    # 이전 캡슐 몸통의 참조값. 실제 몸통은 TORSO_SECTIONS_B로 생성한다.
    TORSO_FROMTO_B = ((-0.12, 0.0, 0.0), (0.40, 0.0, 0.0))
    TORSO_RADIUS = 0.14
    HEAD_POS_B = (0.63, 0.0, 0.0)
    HEAD_RADIUS = 0.12  # 이전 구형 머리의 참조값
    HEAD_RADII = (0.125, 0.085, 0.10)
    # x 위치별 (반폭, 반두께): 골반 → 허리 → 가슴 → 어깨 → 목 아래.
    # 2026-11-16 가영: 사람 부피가 53.7L(밀도 1,303kg/m³)로 실제(약 70L)보다 작아 구명환 없이는 초당 약 1m씩
    #   가라앉았다. 몸통 두께(가슴 20 → 25cm, 실제 약 22~24cm)·폭을 키우고 허벅지 반지름을 0.085m로,
    #   질량 비율을 de Leva로 바꿔 부피 71.9L·밀도 973kg/m³ (숨을 들이쉰 사람 약 985)로 맞췄다.
    #   잔잔한 바다에서 혼자 거의 수평(약 3°)으로 누운 자세, 얼굴 앞면이 수면 위 약 4cm로 약 5초 안에 자리 잡는다
    #   (팔·다리 안쪽 비율까지 de Leva로 바꾼 뒤 측정).
    TORSO_SECTIONS_B = ((-.20, .14, .10), (-.08, .13, .105),
                        (.15, .17, .125), (.36, .19, .115), (.44, .10, .07))
    ELBOW_L_B = (.55, .40, -.015)
    ELBOW_R_B = (.55, -.40, -.015)
    KNEE_L_B = (-.51, .105, .015)
    KNEE_R_B = (-.51, -.105, .015)
    # 팔은 환보다 머리 쪽(+x)에 두고 양옆으로 뻗어 환의 바깥으로 나온다.
    ARM_L_FROMTO_B = ((0.50, 0.14, 0.0), (0.46, 0.66, 0.02))
    ARM_R_FROMTO_B = ((0.50, -0.14, 0.0), (0.46, -0.66, 0.02))
    # 독립 전달 시험에서 사용하는 손 표면의 잡기 기준점 (검증 전 형상값).
    GRIP_L_POINT_B = (ARM_L_FROMTO_B[1][0] + .022, ARM_L_FROMTO_B[1][1] + .035, ARM_L_FROMTO_B[1][2])
    GRIP_R_POINT_B = (ARM_R_FROMTO_B[1][0] + .022, ARM_R_FROMTO_B[1][1] - .035, ARM_R_FROMTO_B[1][2])
    ARM_RADIUS = 0.043
    LEG_L_FROMTO_B = ((-0.20, 0.08, 0.0), (-0.85, 0.11, 0.0))
    LEG_R_FROMTO_B = ((-0.20, -0.08, 0.0), (-0.85, -0.11, 0.0))
    LEG_RADIUS = 0.085   # 허벅지 지름 17cm (실제 허벅지 중간 약 16~18cm). 정강이는 0.7배
    # 순서: 몸통·머리·왼팔·오른팔·왼다리·오른다리. 합은 1, 총질량은 MASS 그대로.
    # 팔·다리 안쪽 분배는 아래 ARM_SEGMENT_FRACTIONS·LEG_SEGMENT_FRACTIONS.
    # 근거(2026-11-16 조사): de Leva (1996, J. Biomech. 29(9):1223-1230) 관절 중심 기준 분절 질량 비율, 남성.
    #   몸통 43.5% · 머리+목 6.9% · 팔 각 4.9% (위팔 2.7 / 아래팔 1.6 / 손 0.6)
    #   · 다리 각 19.9% (허벅지 14.2 / 정강이 4.3 / 발 1.4). 여성: 몸통 42.6 · 머리 6.7 · 팔 4.5 · 다리 20.9.
    #   2026-11-16 가영: 이전 값 (0.50, 0.08, 0.06, 0.06, 0.15, 0.15)에서 남성 값으로 변경.
    #   이전 값은 다리가 가벼워, 부피를 키우면 다리가 뜨고 머리가 가라앉는 뒤집힌 자세가 됐다.
    MASS_FRACTIONS = (0.435, 0.069, 0.049, 0.049, 0.199, 0.199)
    # 팔 하나 안에서 위팔·아래팔·손 비율 (합 1). de Leva 남성 2.71 / 1.62 / 0.61% → 54.9 / 32.8 / 12.3%.
    #   2026-11-16 가영: 이전 시험값 (0.55, 0.40, 0.05)에서 변경.
    ARM_SEGMENT_FRACTIONS = (0.549, 0.328, 0.123)
    # 다리 하나 안에서 허벅지·정강이·발 비율 (합 1). de Leva 남성 14.16 / 4.33 / 1.37% → 71.3 / 21.8 / 6.9%.
    #   2026-11-16 가영: 이전 시험값 (0.57, 0.38, 0.05)에서 변경.
    LEG_SEGMENT_FRACTIONS = (0.713, 0.218, 0.069)
    # 이전 직접 연결 초안의 예약 항목. 실제 로프는 구명환에 연결하므로 사용하지 않는다.
    TOW_POINT_B = None


# 구명환 — 가영의 형상·연결 시험용 가정값. 실제 제품 사양·부력 검증값이 아니다.
class Lifebuoy:
    # 원형 중심선 반지름과 튜브 반지름 [m]. 바깥 지름 약 0.8m, 안쪽 약 0.5m.
    # 실제 형상은 정다각형의 변을 캡슐로 둘러 근사하므로 안쪽 폭은 조금 작아진다.
    CENTERLINE_RADIUS = 0.325
    TUBE_RADIUS = 0.075
    SEGMENTS = 12
    # 손이 환의 가까운 테두리를 잡는 시험용 site. 로프 site와 별개다.
    GRIP_L_POINT_B = (-TUBE_RADIUS, -CENTERLINE_RADIUS, 0.)
    GRIP_R_POINT_B = (-TUBE_RADIUS, CENTERLINE_RADIUS, 0.)
    # 근거(2026-11-16 조사): IMO LSA Code 2.1.1 구명환 — 바깥 지름 ≤800mm, 안 지름 ≥400mm, 질량 ≥2.5kg
    #   (자동 발연신호·등 연결용은 ≥4kg), 민물에서 철 14.5kg을 24시간 지지.
    #   현재 바깥 0.8m(상한과 같음)·안 약 0.478m(다각형 근사)는 범위 안.
    # 전체 질량 [kg]. 캡슐 12개에 나눠 주며 12배로 증가시키지 않는다.
    # 2026-11-16 가영: 2.0 → 2.5kg (LSA Code 최소 질량). 사람 70kg + 환 2.5kg = 72.5kg.
    MASS = 2.5
    # 2026-11-19 가영: 처음부터 몸에 끼운 상태(Lifebuoy(attached=True))로는 시작하지 않는다.
    # 2026-11-23 가영 정정: 손으로 잡은 뒤 사람이 스스로 착용하는 흐름(wear.py SelfWear)은 유지한다.
    #   착용이 끝나면 SelfWear가 착용 weld(Names.HUMAN_RING_WORN_EQ)를 켠다.
    INDEPENDENT_POSITION_W = (1.2, 0.0, 1.0)  # 독립 시험의 정면 전달 위치
    # 착용 목표 위치: 사람 좌표에서 머리 쪽(+x)으로 0.35m인 상체 부근 (SelfWear·WearApproachFixture가 씀).
    # 환은 사람의 x축에 수직인 yz 평면에 놓여 상자 몸통을 둘러싼다.
    POSITION_IN_HUMAN_B = (0.35, 0.0, 0.0)
    # 환 로컬 좌표의 로프 연결점 [m]. 현재는 환 표면의 시험 위치이며 정확한 묶음 위치는 조정 대상.
    # 배를 +x 방향에 둔 시험을 가정: +x 쪽 튜브 표면, y가 양수인 테두리.
    TOW_POINT_B = (TUBE_RADIUS, CENTERLINE_RADIUS, 0.0)


# ─────────────────────────────────────────────────────────────
# 9-1. 구명환 윈치 — 로봇 (동경). 2026-11-16 가영과 합의: 배가 구명환을 짧은 로프로 끌고 가다가
#      사람 근처에서 줄을 풀어 건네준다. 줄은 끊지 않고 그대로 견인에 쓴다.
#      어떻게 다가가 건넬지(접근 경로)는 시나리오에서 정함 — 선미를 대고 후진해 환을 미는 방식은
#      2026-11-16 시험에서 환이 옆으로 미끄러져 실패 → 사람 옆을 지나가며 건네는 방식 시험 예정
# ─────────────────────────────────────────────────────────────
class Winch:
    # 무엇: 끌고 갈 때 감아 둔 로프 기준 길이 [m] (tendon 스프링 기준 길이. 이보다 늘어나야 장력).
    # 사용: 로봇 bind·reset_winch (Robot(winch=True)). 빌드 때 Tether.REST_LENGTH 값을 이 값으로 바꾼다
    # 이유: 짧아야 이동 중 환이 덜 휘둘림. 0.3 m 이하는 환이 선미에 걸려 배가 못 돌았음 (2026-11-16 시험).
    #       시험값 [동경 / 제안] — 길이는 11/23 회의에서 정함
    STOW_LENGTH = 1.0
    # 무엇: 건네줄 때 풀어 주는 최종 길이 [m]. 다 풀면 delivery_ready = True. 견인도 이 길이로 한다
    # 이유: 배가 사람에게서 떨어진 채 끌 수 있는 여유. 시험값 [동경 / 제안]
    PAYOUT_LENGTH = 3.0
    # 무엇: 줄을 푸는 속도 [m/s]. (3 − 1) / 0.5 = 4 초에 다 풀림
    # 이유: 시험값 [동경 / 제안]. 너무 빠르면 의미 없고, 느리면 사람이 기다림
    PAYOUT_SPEED = 0.5


# ─────────────────────────────────────────────────────────────
# 9-1-1. 구명환 발사대 — 로봇 (동경). 2026-11-19 결정: 줄을 풀어 건네는 대신 구명환을 쏜다.
#   실험 근거 (2026-11-19, 실험 폴더 launch.py): 줄 풀기 방식은 잔잔한 물에서 환이 손까지 안 감 (1.16 m 떨어짐).
#   발사는 3 m 앞에서 손 0.04 m 옆에 떨어짐. 방향 ±10°·세기 ±10% 오차까지 잡을 수 있었고 ±20% 는 실패.
# ─────────────────────────────────────────────────────────────
class Launcher:
    # 무엇: 발사 전 구명환 중심 위치 [m], 배 몸체 좌표. 홈 가운데 위, 환 아래면이 갑판 2 cm 위
    # 이유: 홈(0.9 × 0.9)에 바깥지름 0.8 m 환이 다리에 닿지 않고 들어감
    # 변경 2026-11-30: 갑판 위 → 홈 안, 배 높이 가운데 (z 0). 환 중심 = 안쪽 반원 중심, 둘레와 홈 벽 사이 3.5 cm.
    #   홈은 위아래가 뚫려 있어 배가 뒤집혀도 같은 자리에서 같은 방향(월드 위·뒤)으로 쏠 수 있다.
    #   환 두께 0.15 m < 배 높이 0.255 m 라 환이 배 안에 들어감
    MOUNT_B = (-Hull.LENGTH / 2 + Hull.SLOT_DEPTH - Hull.U_INNER_ARCH_DEPTH, 0.0, 0.0)
    # 무엇: 발사 전 구명환 자세 (배 기준 쿼터니언 w x y z). 환 로컬 축 (x 구멍 축, y, z) → 배 (z, x, y)
    #   환이 누워 있고, 로프 점(Lifebuoy.TOW_POINT_B)은 배 앞쪽(줄 묶는 점 쪽), 잡는 점(GRIP_L)은 뒤쪽(사람 쪽)
    MOUNT_QUAT_B = (0.5, -0.5, -0.5, -0.5)
    # 무엇: 발사 앙각 [도]. 35° 와 50° 모두 손 0.04 m 옆에 떨어짐 (실험). 낮을수록 빨리 도착
    ANGLE_DEG = 35.0
    # 무엇: 발사 때 줄 묶는 점 ↔ 사람 손 거리 [m] = 대략 발사 거리. 접근은 선미를 사람 쪽으로 두고 여기서 멈춤
    # 이유: 실험값. 배 다리 끝이 사람에게서 약 2 m 떨어져 추진기가 사람 옆에 오지 않음 [동경 / 제안]
    STAGING_GAP = 3.0
    # 무엇: 구명환을 미는 시간 [s]. 이 동안 일정한 힘으로 밀고 같은 힘의 반동을 배가 받는다
    # 이유: 힘은 ForceAccumulator 로만 (계약). 2.5 kg 을 약 4.8 m/s 로 → 약 240 N · 0.05 s. 실제 장치 미정
    PUSH_SECONDS = 0.05
    # 무엇: 겨누는 높이 = 환 중심이 이 높이 [m] (수면 기준)로 내려올 때 잡는 점이 손에 오도록
    AIM_HEIGHT = 0.03
    # 무엇: 발사할 때 윈치를 풀어 두는 길이 = 발사 거리 + 이 값 [m]. 날아가는 동안 줄이 환을 당기지 않게
    ROPE_SLACK = 2.0


# ─────────────────────────────────────────────────────────────
# 9-2. 줄 모델 내부 설정 — 가영의 독립 구현용 시험 초안
# ─────────────────────────────────────────────────────────────
# 아래 값은 tendon 스프링·인장 감쇠 실험의 출발점일 뿐,
# 합의·검증된 로프 사양이나 안정성을 보장하는 값이 아니다.
class Tether:
    # 무엇: 줄이 늘어나지 않은 기준 길이 [m].
    # 로봇과 사람의 처음 배치 거리와는 별개이며, 배치할 때 함께 확인해야 한다.
    REST_LENGTH = 2.0
    # 무엇: 늘어남에 대한 스프링 강성 [N/m].
    # 인장 스프링 예시: 0.1m 늘어나면 이 항의 크기는 100×0.1=10N.
    # tendon의 springlength=(0, REST_LENGTH)로 짧을 때 스프링 압축력을 없앤다.
    # 근거(2026-11-16 조사): NFPA 1983 수상 구조 투척줄(throwline) 최소 파단 강도 13kN.
    #   정적 로프 업계 관례 "파단 강도 10%에서 늘어남 ≤6%"를 적용하면 2m 줄은
    #   k ≈ 1,300N / (0.06×2m) ≈ 1.1만 N/m 이상. 현재 100 N/m는 실제 로프보다 약 100배 무르다 (고무줄 수준).
    # 실험(2026-11-16, 값은 바꾸지 않고 실행 중에만 교체): k=1만·5만 N/m에서 구조 미션·수상 견인·착용·잡기
    #   시나리오는 정상. 가영 줄 테스트는 기대값을 이 값들에서 계산하므로 바꿔도 그대로 통과한다.
    #   남은 문제였던 무중력 견인의 운동량 오차(≈0.2kg·m/s)는 빠른 회전(20 rad/s 이상)의 적분 오차였다
    #   (시간 간격 1/4 → 오차 1/4, RK4 → 0.002). test_integration 운동량 검사는 RK4 로 돌린다.
    # 변경(2026-11-17 동경): 100 → 1만. 100 이면 배가 전진할 때 0.2 m 로 감은 줄이 약 0.6 m 늘어났다.
    STIFFNESS = 10000.0   # [가영 / 검토 중]
    # 무엇: 줄 길이가 변하는 속도를 억제하는 감쇠 계수 [N·s/m].
    # 스프링의 출렁임을 줄이는 실험용 값. 감쇠는 강성과 다른 항이다.
    # 감쇠비 ζ = c / (2√(k·μ)), μ = 배 19.6kg와 사람+환 72kg의 환산 질량 ≈ 15.4kg.
    #   현재 ζ ≈ 0.13. 강성을 바꿀 때 같은 ζ를 유지하려면 c ≈ 0.26√(k·μ) (k=1만 → 약 100).
    DAMPING = 100.0   # [가영 / 검토 중]  변경(2026-11-17 동경): 10 → 100, 강성과 함께 ζ ≈ 0.13 유지
    # 무엇: 시작부터 줄이 배(tow_point) ↔ 구명환(lifebuoy_tow_point)에 묶여 있는지.
    # 프로젝트 흐름 (2026-11-16 가영): 배에 구명환을 싣고 줄로 묶은 채 출발 → 사람에게 닿지 않고 가까이 정지
    #   → 배가 줄+구명환을 건네줌 → 사람이 손으로 잡음 → 견인. 사람 ↔ 구명환 연결은 이 값이 아니라
    #   HumanGrasp(잡기)가 맡는다 (2026-11-19 착용 기능 삭제). 배의 탑재·전달 장치는 동경, 단계 연결은 태수 범위.
    # 현재 전체 시나리오(rescue_mission)는 구명환을 처음부터 손에 쥔 사람에 접근 후 줄을 연결하는 시험 흐름이다.
    ATTACH_ON_START = True   # [가영 / 제안] 동경·태수 확인 필요
    # 무엇: 줄이 끊어지는 장력 [N].
    # 근거: NFPA 1983 수상 구조 투척줄(throwline) 최소 파단 강도 13kN. 매듭이 있으면 약 30~40% 낮아진다.
    # 측정(2026-11-16): 배 최대 추력 합 100N, 구조 시나리오 최대 장력 16N, 최대 추력 10초 견인 133N.
    #   → 이 배로는 파단 강도의 1~2%만 걸리므로 1주차는 끊김 기능을 구현하지 않는다 (tether.py가 읽지 않음).
    #   큰 배·파도·충격 하중을 넣을 때 다시 검토.
    BREAK_FORCE = 13000.0   # [가영 / 제안]


# ─────────────────────────────────────────────────────────────
# 9-3. 월미도 해안 맵·환경 — 가영 (2026-11-19, 시험용 가정값)
# ─────────────────────────────────────────────────────────────
# 장소: 인천 월미도 해안 산책로 앞 바다. 산책로에서 사람이 떨어진 상황을 가정한다.
# 맵 좌표: 방파제 바다 쪽 면이 월드 x = WALL_FACE_X, 바다는 -x 쪽, 방파제는 y 방향으로 뻗는다.
# 높이는 만조 수면(z = WaterParams.SURFACE_Z) 기준. 간조는 수면을 내리는 대신 지형 전체를 올려서 표현한다
#   (수면 높이는 물 담당 config 값이라 맵이 바꾸지 않는다).
# 아래 치수는 실측 도면이 아니라 시험용 가정값이다. 실제 호안 단면·수심은 확인 필요.
class Wolmido:
    WALL_FACE_X = 0.0
    WALL_LENGTH = 80.0          # 방파제가 맵에서 보이는 길이 [m] (y 방향)
    LAND_DEPTH = 25.0           # 방파제 뒤 육지(산책로·도로) 깊이 [m] (x 방향)
    WALL_TOP_Z = 2.5            # 만조 때 산책로 높이 [m] (수면 위)
    WALL_BOTTOM_Z = -8.0        # 방파제 아래 끝 [m]
    # 경사 사석(바위 둑): 방파제 발치에서 바다 쪽으로 내려가는 경사. (바다 쪽 거리 m, 높이 m)
    RIPRAP_TOP = (0.0, -2.0)    # 방파제 면에 붙은 위 끝
    RIPRAP_TOE = (-5.0, -6.0)   # 바다 쪽 아래 끝
    RIPRAP_THICKNESS = 1.5
    # 사석 끝 근처의 큰 바위: (바다 쪽 거리 x, y, 반지름) [m]. 만조에는 물속, 간조에는 수면 근처로 드러난다.
    BOULDERS = ((-4.6, -6.0, .9), (-5.4, -2.5, .7), (-4.9, 1.5, 1.0),
                (-5.8, 4.5, .8), (-5.0, -24.0, .7), (-5.2, -9.5, .9))
    BOULDER_Z = -3.6            # 만조 기준 바위 중심 높이 [m]
    RAILING_HEIGHT = 1.1        # 산책로 난간 높이 [m] (표시용, 접촉 없음)
    LADDER_Y = 0.0              # 방파제 사다리 위치 [m] (표시용)
    # ── 모래 해변 (2026-11-19 추가): 방파제 사이 y 구간을 끊고 완만한 모래 경사를 둔다. 구조 배는 여기서 출발한다.
    #   (방파제 기준 x, 높이 z) 위 끝·바다 쪽 끝. 기울기 약 1:4.5. 해변 뒤 육지 높이는 BEACH_TOP의 z.
    BEACH_Y = (6.0, 24.0)
    BEACH_TOP = (4.0, 1.0)
    BEACH_TOE = (-30.0, -6.5)
    BEACH_THICKNESS = 1.5
    BEACH_START_Y = 15.0        # 배 출발 y [m]
    BEACH_START_DEPTH = .6      # 배 출발 지점의 물 깊이 [m] (선체 바닥 약 0.1m 아래로 0.5m 여유)
    # 견인 끝: 사람이 서 있을 수 있는 얕은 물. 사람 위치의 물 깊이가 이 값 [m]인 해변 경사 지점까지 끈다.
    # 결정 (팀 합의, 2026-11-29 가영 전달): "서 있을 수 있는 얕은 물까지"와 "모래 위까지" 중 얕은 물까지로 정함.
    #   1.2m는 small(152.5cm) 사람의 어깨 높이쯤, medium(173.6cm)의 가슴 높이쯤이다. 배는 사람보다 약 3m 해변 쪽에서 멈추므로 물 깊이가 약 0.5m다.
    #   1.0m는 배가 물 깊이 약 0.3m까지 들어가 파도 골에서 바닥 여유가 적어서 1.2m로 정함.
    #   측정(2026-11-29, 견인 0.7m/s): 만조 견인 33.6m에 79초(파도 86초), 간조 16.7m에 43초.
    #   공용 Watchdog 견인 제한 100초 안이다. 예전 8m 상한(2026-11-19 측정에서 26m가 100초 초과)은
    #   동경 견인 속도 이득 수정(1d93103) 뒤로 필요 없어져 지움.
    BEACH_TOW_END_DEPTH = 1.2
    # ── 세부 지형 (2026-11-19 추가). 구조 경로(사람 y≈0, 배 출발 y≈8)와 겹치지 않는 곳에 둔다 ──
    # 테트라포드 구간: 방파제 끝 쪽 파도막이. (x, y) 중심 목록, 다리 길이·반지름 [m], 만조 기준 중심 높이
    TETRAPODS = tuple((x, y) for y in (-38.0, -35.5, -33.0, -30.5) for x in (-1.6, -3.6))
    TETRAPOD_LEG = 1.1
    TETRAPOD_RADIUS = .32
    TETRAPOD_Z = -.6
    # 계단식 친수 호안: 방파제 앞으로 내려가는 계단. y 범위, 단 수, 단 높이·너비 [m]
    STEPS_Y = (-20.0, -13.0)
    STEP_COUNT = 6
    STEP_RISE = .5
    STEP_RUN = .6
    # 여객선 선착장(영종도 구읍뱃터 항로): 물에 뜬 폰툰과 고정 말뚝, 산책로에서 내려가는 연결 다리.
    #   폰툰은 물에 떠 있으므로 간조에도 수면 높이에 남고, 말뚝·지형만 올라간다.
    PONTOON_CENTER = (-8.0, 28.0)   # (x, y) [m]
    PONTOON_SIZE = (10.0, 4.0, .8)  # 길이(x)·폭(y)·높이 [m]
    PONTOON_FREEBOARD = .4          # 수면 위로 나온 높이 [m]
    PILES = ((-3.5, 25.5), (-3.5, 30.5), (-12.5, 25.5), (-12.5, 30.5))
    PILE_RADIUS = .3
    PILE_TOP_Z = 4.0                # 만조 기준 말뚝 윗끝 [m]
    MOORED_BOAT = dict(center=(-8.0, 32.4), size=(6.0, 2.0, 1.2))  # 폰툰 옆에 묶인 작은 배 (고정 형상)
    # 항로 표지 부표: 물에 떠 있는 고정 형상. (x, y)
    #   2026-11-24 가영: 노란 부표가 화면에서 "넘지 말라는 선"처럼 보여 뺐다. 다시 넣으려면 ((-38.0, -18.0), (-40.0, 22.0)).
    BUOYS = ()
    BUOY_RADIUS = .6
    # 산책로 시설 (표시용): 가로등 간격, 벤치·구명환 보관함 y 위치, 대관람차 위치(육지 쪽 랜드마크)
    LAMP_SPACING = 10.0
    BENCH_Y = (-26.0, -6.0, 2.0, 32.0)
    LIFEBUOY_BOX_Y = (-10.0, 4.0)
    FERRIS_WHEEL = dict(center=(18.0, -8.0), radius=9.0)
    SEABED_Z = -6.5                 # 만조 기준 바다 바닥 (표시용, 접촉 없음). 해변 경사 아래 끝과 같은 높이
    # 간조 때 수면이 내려가는 양 [m]. 인천은 조차가 큰 곳(대조 때 8m 이상)이라 가정값으로 중간 수준을 둔다.
    LOW_TIDE_DROP = 4.0
    # 환경 3개: 같은 맵, 조건만 다르게. 배는 해변 물가에서 출발하고 사람은 바다 한가운데에 떠 있다.
    #   waves: WaterParams의 파도 설정 이름, tide_drop: 간조로 내려간 수면 [m], victim: 사람 초기 위치 (x, y) [m].
    #   배 출발 위치는 해변 경사에서 물 깊이 BEACH_START_DEPTH인 곳으로 계산하고, 사람 쪽을 보고 출발한다.
    #   견인은 사람을 해변 출발 지점 쪽으로 끌고 와, 사람 위치의 물 깊이가 BEACH_TOW_END_DEPTH인 곳에서 멈춘다.
    ENVIRONMENTS = {
        # 1. 만조·잔잔
        "calm": dict(waves="WAVES_CALM", tide_drop=0.0, victim=(-38.0, 4.0)),
        # 2. 만조·파도 (미현 기본 파도)
        "waves": dict(waves="WAVES_DEFAULT", tide_drop=0.0, victim=(-38.0, 4.0)),
        # 3. 간조·잔잔: 물이 빠져 해변이 넓게 드러나고 방파제 앞 바위가 수면 위로 나온다. 물가가 사람 쪽으로 다가온다.
        "low_tide": dict(waves="WAVES_CALM", tide_drop=LOW_TIDE_DROP, victim=(-38.0, 4.0)),
    }
    # 해류(썰물 흐름) 환경은 물 담당(Owner.CURRENT)의 해류 지원이 생기면 추가한다.


# ─────────────────────────────────────────────────────────────
# 10. 테스트 정답값 — 물·로봇이 둘 다 있어야 의미 있는 테스트
# ─────────────────────────────────────────────────────────────
def _divide_or_none(numerator, *denominators):
    """나눗셈 도우미: 값 중 하나라도 아직 None(합의 전)이면 계산하지 않고 None 을 돌려준다.
    그냥 나누면 None 때문에 import 하는 순간 에러가 나기 때문."""
    if numerator is None or any(d is None for d in denominators):
        return None
    result = numerator
    for d in denominators:
        result /= d
    return result


class Expect:
    # 정수 흘수 [m] = MASS / (RHO_WATER · WATERPLANE_AREA)  (벽이 곧은 선체 손 계산. 상자면 L·B)
    # 흘수 = 가만히 떠 있을 때 배가 물에 잠기는 깊이.
    # 숫자를 직접 적지 않고 계산식으로 둔다 → 선체 질량·크기가 바뀌어도 정답값이 자동으로 따라감.
    # 필요한 값이 하나라도 아직 None 이면 DRAFT 도 None.
    DRAFT = _divide_or_none(Hull.MASS, Physics.RHO_WATER, Hull.WATERPLANE_AREA)
    # 무엇: 시뮬레이션 흘수가 DRAFT 와 이만큼 [m] 차이 나도 "맞다"고 본다. 채연과 합의
    DRAFT_TOL = None
    # 무엇: 가만히 떠 있을 때 롤·피치(기울기)가 이 각도 [rad] 안이면 "평형"으로 본다
    EQUILIBRIUM_TILT_TOL = None
    # 무엇: 잔잔한 물 표류 테스트 — 파도·추력 0 으로 DRIFT_SECONDS [s] 동안 두었을 때
    #       수평으로 DRIFT_MAX [m] 미만만 움직여야 통과. 노션 초안: 60 s / 0.1 m
    DRIFT_SECONDS = None
    DRIFT_MAX = None
    # 무엇: 총질량 테스트 — MuJoCo 가 계산한 배 무게(body_subtreemass)가 Hull.MASS 와
    #       이 비율 안에서 같아야 함 (무게를 두 번 셌는지 잡음). 노션 초안: 1% (0.01)
    MASS_TOL = None
    # 방향 테스트: 몸체를 90° 돌리고 "앞으로" → 월드 +y 가속 (로봇 1주차 완료 기준, 상수 없음)


# ─────────────────────────────────────────────────────────────
# 11. 로봇 ↔ 다른 담당 — 미현 님과는 아니지만 로봇이 걸친 것
# ─────────────────────────────────────────────────────────────
# 전복 판정(Capsize)은 2026-11-19 동경 결정으로 없앴다. 기울어도 임무를 멈추지 않는다.
# 참고로 남기는 측정값: 복원력 소실각(GZ = 0) A형 roll 약 92.5°, pitch 약 92.9° (tests/water/test_water.py 에서 계속 확인).


# ─────────────────────────────────────────────────────────────
# 12. 자동 검사 — import 할 때 숫자가 말이 되는지 바로 확인
# ─────────────────────────────────────────────────────────────
# 잘못된 숫자로 시뮬레이션이 "조용히 틀리게" 도는 대신, 시작하자마자 에러를 낸다.
# 아직 None(합의 전)인 값은 그 검사만 건너뛴다 → 합의 전에도 import 는 된다.
def _check_water_robot():
    # 흘수 vs 선체 높이
    if Expect.DRAFT is not None and Hull.HEIGHT is not None:
        if Expect.DRAFT >= Hull.HEIGHT:
            raise ValueError(
                f"흘수({Expect.DRAFT:.3f} m)가 선체 높이({Hull.HEIGHT} m) 이상 → 배가 가라앉음. "
                "Hull.MASS 를 줄이거나 선체 크기를 키울 것."
            )
        if Expect.DRAFT <= 0.1 * Hull.HEIGHT:
            raise ValueError(
                f"흘수({Expect.DRAFT:.3f} m)가 선체 높이의 10% 이하 → 너무 얕게 떠서 불안정. "
                "Hull.MASS·크기를 확인할 것."
            )

    # 저항 계수는 (앞뒤, 좌우, 위아래) 또는 (roll, pitch, yaw) 세 개씩
    for name in ("DRAG_CD", "DRAG_LINEAR", "ROT_DRAG_LINEAR", "ROT_DRAG_QUAD"):
        value = getattr(WaterParams, name)
        if len(value) != 3:
            raise ValueError(f"WaterParams.{name} 은 값이 3개여야 함 (지금 {len(value)}개).")

    # 복셀은 각 방향 최소 1칸
    if any(n < 1 for n in WaterParams.VOXEL_RES):
        raise ValueError(f"WaterParams.VOXEL_RES 의 각 값은 1 이상이어야 함 (지금 {WaterParams.VOXEL_RES}).")

    # 감쇠비는 0 과 1 사이
    if not 0 < WaterParams.HEAVE_DAMPING_RATIO < 1:
        raise ValueError(
            f"WaterParams.HEAVE_DAMPING_RATIO 는 0 과 1 사이여야 함 (지금 {WaterParams.HEAVE_DAMPING_RATIO})."
        )
    if len(WaterParams.ROT_DAMPING_RATIO) != 2 or not all(0 < z < 1 for z in WaterParams.ROT_DAMPING_RATIO):
        raise ValueError(
            f"WaterParams.ROT_DAMPING_RATIO 는 (roll, pitch) 2개, 각각 0 과 1 사이여야 함 "
            f"(지금 {WaterParams.ROT_DAMPING_RATIO})."
        )

    # 파도 성분: 진폭·파장은 양수, 너무 가파르면(진폭/파장 ≥ 1/7) 파도가 부서짐(쇄파)
    # → 매끈한 사인파로 계산하는 이 모델이 맞지 않는 범위
    for waves_name in ("WAVES_CALM", "WAVES_DEFAULT"):
        for i, (amp, length, _direction, _phase) in enumerate(getattr(WaterParams, waves_name)):
            where = f"WaterParams.{waves_name}[{i}]"
            if amp <= 0:
                raise ValueError(f"{where}: 진폭은 0 보다 커야 함 (지금 {amp}).")
            if length <= 0:
                raise ValueError(f"{where}: 파장은 0 보다 커야 함 (지금 {length}).")
            if amp / length >= 1 / 7:
                raise ValueError(
                    f"{where}: 진폭/파장 = {amp / length:.3f} ≥ 1/7 → 파도가 부서지는 범위라 "
                    "사인파 모델로 계산할 수 없음."
                )

    # 담당자 이름표는 정해진 선택지만 (오타가 나면 아무도 그 힘을 안 넣는 사고가 남)
    for name in ("WIND", "CURRENT", "DRAG_COEFFS"):
        owner = getattr(Owner, name)
        if owner is not None and owner not in (Owner.WATER, Owner.ROBOT):
            raise ValueError(f"Owner.{name} 은 Owner.WATER 또는 Owner.ROBOT 이어야 함 (지금 {owner!r}).")

    # 추진기: 넣는 방법은 정해진 선택지만, 명령 범위는 (작은 값, 큰 값), 최대 추력은 양수
    if Thruster.METHOD is not None and Thruster.METHOD not in (Thruster.ACC, Thruster.ACTUATOR):
        raise ValueError(
            f"Thruster.METHOD 는 Thruster.ACC 또는 Thruster.ACTUATOR 여야 함 (지금 {Thruster.METHOD!r})."
        )
    if Thruster.CMD_RANGE is not None and not Thruster.CMD_RANGE[0] < Thruster.CMD_RANGE[1]:
        raise ValueError(f"Thruster.CMD_RANGE 는 (작은 값, 큰 값) 이어야 함 (지금 {Thruster.CMD_RANGE}).")
    for name in ("MAX_FORWARD", "MAX_REVERSE"):
        value = getattr(Thruster, name)
        if value is not None and value <= 0:
            raise ValueError(f"Thruster.{name} 은 0 보다 커야 함 (지금 {value}). 후진도 크기만 양수로 적음.")
    # 추진기 위치: 선체 상자 안(표면 포함), 왼쪽은 y>0 · 오른쪽은 y<0 (FLU 에서 왼쪽이 +y)
    # 줄 묶는 점도 같은 검사
    half = None if None in (Hull.LENGTH, Hull.BEAM, Hull.HEIGHT) else (Hull.LENGTH / 2, Hull.BEAM / 2, Hull.HEIGHT / 2)
    for owner, name in ((Thruster, "POS_L_B"), (Thruster, "POS_R_B"), (Hull, "TOW_POINT_B"), (Hull, "GRIP_POINT_B")):
        pos = getattr(owner, name)
        if pos is None:
            continue
        if len(pos) != 3:
            raise ValueError(f"{owner.__name__}.{name} 은 (x, y, z) 3개여야 함 (지금 {pos}).")
        if half is not None and any(abs(p) > h for p, h in zip(pos, half)):
            raise ValueError(f"{owner.__name__}.{name} {pos} 가 선체 상자(±{half}) 밖에 있음.")
    if Thruster.POS_L_B is not None and Thruster.POS_L_B[1] <= 0:
        raise ValueError(f"왼쪽 추진기 y 는 양수여야 함 (FLU, 지금 {Thruster.POS_L_B[1]}).")
    if Thruster.POS_R_B is not None and Thruster.POS_R_B[1] >= 0:
        raise ValueError(f"오른쪽 추진기 y 는 음수여야 함 (FLU, 지금 {Thruster.POS_R_B[1]}).")
    # 흡입구: 선체 바닥이거나 그 아래, 위에서 봤을 때 선체 길이·폭 안, 왼쪽은 y>0 · 오른쪽은 y<0
    for name, side in (("INTAKE_L_B", 1), ("INTAKE_R_B", -1)):
        pos = getattr(Thruster, name)
        if len(pos) != 3 or pos[1] * side <= 0:
            raise ValueError(f"Thruster.{name} 은 (x, y, z) 3개이고 왼쪽 y>0 · 오른쪽 y<0 여야 함 (지금 {pos}).")
        if half is not None and (abs(pos[0]) > half[0] or abs(pos[1]) > half[1] or pos[2] > -half[2]):
            raise ValueError(f"Thruster.{name} {pos} 는 선체 길이·폭 안, 바닥(z {-half[2]}) 아래여야 함.")

    # 중력은 채워졌다면 양수 (부호는 아래 방향으로 water.py 가 처리)
    if Physics.GRAVITY is not None and Physics.GRAVITY <= 0:
        raise ValueError(f"Physics.GRAVITY 는 0 보다 커야 함 (지금 {Physics.GRAVITY}).")

    # 윈치: 감은 길이 < 푼 길이, 푸는 속도 양수
    if not 0 < Winch.STOW_LENGTH < Winch.PAYOUT_LENGTH:
        raise ValueError(f"Winch: 0 < STOW_LENGTH < PAYOUT_LENGTH 여야 함 "
                         f"(지금 {Winch.STOW_LENGTH}, {Winch.PAYOUT_LENGTH}).")
    if Winch.PAYOUT_SPEED <= 0:
        raise ValueError(f"Winch.PAYOUT_SPEED 는 0 보다 커야 함 (지금 {Winch.PAYOUT_SPEED}).")


_check_water_robot()
