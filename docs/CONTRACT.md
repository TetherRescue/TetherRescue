# 🔒 계약 (CONTRACT)

노션 "06. 모듈 통합 규칙 (계약)"의 확정본입니다.

- 담당: 섹션마다 그 값에 걸린 담당자가 정하고 씁니다 (물·로봇 섹션: 동경·미현).
- 통합 충돌 확인: 가영 — 이름 겹침, 공통 값(timestep·그룹)이 모든 모듈과 맞는지.
- 바꿀 때는 PR에 가영 + 그 섹션 담당자를 태그합니다.

<!-- TODO(섹션 담당): 이름 · 좌표계 · 단위 · 물리량 소유권 · 외력 주입 · 전역 설정 · Geom 그룹 -->

## 외력 주입 — ForceAccumulator 구현 규칙 (가영, 팀 리뷰용)

- 각 모듈은 `acc.add(body_id, force_w, torque_w=None, point_w=None)`로 외력을 전달합니다.
- 힘은 N, 토크는 N·m, 작용점은 m이며 모두 월드 좌표입니다. 몸체 ID는 월드(0)를 제외합니다.
- `point_w`가 없으면 힘은 몸체 무게중심에 작용합니다. 있으면
  `토크 = torque_w + (point_w - data.xipos[body_id]) × force_w`로 합산합니다.
- 한 스텝 순서: `reset → 모듈별 add → apply → mj_step`.
- 첫 스텝 및 자세를 직접 바꾼 뒤에는 `mj_forward` 등으로 현재 무게중심 위치를 갱신합니다.
  모듈이 위치 기반 힘을 계산하기 전에도 파생 위치가 현재 `qpos`와 일치해야 합니다.
  조립 테스트 루프는 매 스텝 시작에 `mj_forward`를 호출해 이를 보장합니다.
- `reset()`은 누적 기록만 비웁니다. `apply()`가 `xfrc_applied`를 현재 합산값으로 교체하고
  `qfrc_applied`를 0으로 비웁니다. 힘이 없으면 두 배열 모두 0이 됩니다.
- 두 외력 배열에는 `sim/forces.py`만 씁니다. 반복 `apply()`는 힘을 중복 누적하지 않습니다.
- MuJoCo 내장 중력·접촉·tendon 스프링 힘은 엔진이 처리하므로 같은 힘을 다시 `add()`하지 않습니다.

## 세계 조립 — 구현 규칙 (가영, 팀 리뷰용)

- `build_world()`는 모든 모듈의 `build(spec)` → `spec.compile()` → 모든 모듈의
  `bind(model)` 순서로 조립합니다. 이후 `MjData`를 만들고 `mj_forward`로 초기 상태를 갱신합니다.
- 반환된 `World`의 `model`, `data`, `parts`, `acc`를 단계 연결 담당자가 사용합니다.
  스텝 순서와 단계 전환 구현은 `phase_manager.py`의 담당 범위입니다.
- 기본 조립 순서는 물 → 로봇 → 사람 → 구명환 → 줄입니다. 고정 연결 구명환은 사람의 build 뒤에 생성합니다.
  연결된 줄을 조립할 때는 양쪽 site가 먼저 생성되어 있어야 합니다. 이는 단계 담당의 스텝 순서와 별개입니다.
  조립 테스트는 `parts` 인자로 대체 모듈을 넣을 수 있습니다.
- timestep·중력·integrator·내장 유체 옵션은 `world.py`에서만 설정합니다.
  모듈이 이를 변경하거나 timestep이 모듈의 `REQUIRES['max_dt']`보다 크면 조립을 중단합니다.
- 미확정 config 값은 자동으로 채우지 않습니다. 실험용 인자를 명시해서 실행하며 계약 확정값과 구분합니다.
- MjSpec 사용법: [MuJoCo 공식 Python 문서](https://mujoco.readthedocs.io/en/stable/python.html#model-editing).

## Geom 그룹·충돌 — 통합 충돌 확인 규칙 (가영, 팀 리뷰용)

- 값은 `config.Groups`·`config.Contacts` 한 곳에만 둡니다. 모듈은 숫자를 직접 쓰지 않고 이 이름을 사용합니다.
- 그룹은 분류용이며 충돌은 비트로 정합니다.

| 그룹 | 번호 | 대상 | 접촉 |
| --- | --- | --- | --- |
| `Groups.VISUAL` | 0 | 장식·수면 표시·시험 장치 표시 | 반드시 끔 (`contype=conaffinity=0`) |
| `Groups.PHYSICS` | 3 | 선체·사람 신체·구명환의 실제 형상 (부력·소나 대상) | 아래 비트 표 또는 끔 |
| `Groups.SENSOR` | 4 | 센서 전용 형상 예약 (현재 없음) | 반드시 끔 |

| 물체 | contype | conaffinity | 부딪히는 상대 |
| --- | --- | --- | --- |
| 배 | `BOAT=1` | `HUMAN\|LIFEBUOY=6` | 사람·구명환 |
| 사람 | `HUMAN=2` | `BOAT\|LIFEBUOY=5` | 배·구명환 |
| 구명환 | `LIFEBUOY=4` | `BOAT\|HUMAN=3` | 배·사람 |
| 고정 지형 (맵) | `ENV=8` | `BOAT\|HUMAN\|LIFEBUOY=7` | 배·사람·구명환 (2026-11-19 추가, 다른 물체 값은 그대로) |

- 같은 종류끼리는 부딪히지 않습니다. 관절 팔 모드에서 몸통·팔 사이 자기 충돌이 없습니다.
- 바다 바닥·수면은 접촉 형상이 아닙니다. 월드 쪽 비트는 두지 않습니다.
- `build_world()`는 compile 직후 `check_geom_table(model)`로 모든 geom을 검사합니다.
  표에 없는 그룹, 접촉이 켜진 VISUAL·SENSOR geom, 표에 없는 (contype, conaffinity) 조합이 있으면 조립을 중단합니다.
  MjSpec 기본값(group 0, contype 1, conaffinity 1)을 그대로 둔 geom도 여기서 걸리므로 새 형상은 반드시 지정합니다.
- 이 표를 바꾸는 PR에는 가영 + 해당 형상 담당(배: 동경, 수면 표시: 미현)을 태그합니다.
- 실제 충돌 시험(`tests/world/test_contact.py`, 2026-11-16): 구명환 없이 물에 자리 잡은 사람에 배가 발·옆·머리 쪽에서
  1 m/s로 부딪히면 겹침 최대 3.0mm, 사람 속도 변화는 완전 탄성 한계 이내(0.22 / 0.44 m/s)입니다.
  최대 추력으로 5초 밀어도 겹침 4mm 이하이며 경고·NaN이 없습니다. 옆에서 밀면 배가 마찰로 회전할 수 있는데,
  이는 관통이 아닌 정상 물리입니다. 현재 solref·solimp는 조정하지 않습니다.
  관통은 배 원점 위치가 아니라 형상 사이 부호 있는 거리(`mj_geomDistance`)로 판정합니다.

## 사람·줄 설정 — 가영의 독립 구현용 초안 (팀 합의 전)

이 절은 위 문서의 확정 규칙과 구분되는 제안입니다. `human.py`에는 부위별 형상을 가진 사람 강체를 구현했고,
`tether.py`에는 tendon 스프링과 인장 감쇠 보정을 구현했습니다. 이름은 공유 예정이며 수치는 실측·문헌 근거 없이
단순 모델 구현을 시작하기 위해 정한 시험값입니다. 사람 강체의 크기·질량·자유낙하는 검사했으며,
실제 인체의 물리적 타당성과 물·로봇·줄 통합 안정성은 아직 검증하지 않았습니다.

| 구분 | 설정 | 초안과 의미 |
| --- | --- | --- |
| 사람 이름 | `Names.HUMAN_BODY/FREE/GEOM/TOW_SITE` | `human` / `human_free` / `human_geom` / `human_tow_point` |
| 줄 이름 | `Names.TETHER_TENDON` | `tow_tendon` |
| 사람 형태 | `Human.SHAPE` | 기본 `humanoid`: mesh 몸통·타원형 머리·분절 팔다리·얼굴을 한 body에 고정 |
| 기존 상자 크기 | `Human.LENGTH/WIDTH/HEIGHT` | `Human(shape='box')`에서만 사용하는 1.7 × 0.4 × 0.2 m |
| 질량·무게중심 | `Human.MASS` | 총 70kg을 부위별 배분, 기본 모드의 무게중심·관성은 MuJoCo가 형상으로 계산 |
| 사람 로컬 축 | 구현 제안 | +x 머리 쪽, +y 왼쪽, +z 몸의 앞면. 초기 월드 자세는 미정 |
| 줄 기준 길이 | `Tether.REST_LENGTH` | 2 m, 초기 두 연결점 거리와는 별개 |
| 강성·감쇠 | `Tether.STIFFNESS/DAMPING` | 100 N/m, 10 N·s/m, 검증 전 시험값 |

미확정 값은 `None`으로 유지합니다. 후속 구현에서 필요한 값은 명시적으로 검사하며,
0이나 False로 자동 해석하지 않습니다.

- `Human.TOW_POINT_B`와 `Names.HUMAN_TOW_SITE`: 이전 직접 연결 초안의 예약 항목으로 사용하지 않습니다.
  실제 로프 끝은 구명환의 `Names.LIFEBUOY_TOW_SITE`에 연결합니다.
- `Tether.ATTACH_ON_START = True` (가영 제안, 동경·태수 확인 필요): 줄은 시작부터 배 ↔ 구명환에 묶여 있습니다.
  프로젝트 흐름은 배에 구명환을 싣고 출발 → 사람에게 닿지 않고 가까이 정지 → 줄+구명환 전달 → 사람이 받거나 착용 → 견인입니다.
  사람 ↔ 구명환 연결은 `HumanGrasp`·`SelfWear`가 맡습니다. 배의 탑재·전달 장치는 로봇(동경), 단계 연결은 태수 범위입니다.
- `Tether.BREAK_FORCE = 13000.0` (가영 제안): NFPA 1983 투척줄 최소 파단 강도입니다. 이 배의 최대 추력 합은 100N이고
  측정한 최대 장력은 133N이라 도달할 수 없으므로, 1주차는 끊김 기능을 구현하지 않습니다(`tether.py`가 읽지 않음).
- 사람의 부력·물 저항은 `Water(floating_bodies=[Names.HUMAN_BODY])`로 시험 적용하며, 물성·인계 방식은 미현과 확인.
- `Groups` 번호 및 `contype`·`conaffinity` 충돌 규칙 — 아래 'Geom 그룹·충돌' 절에서 정리했습니다.
- 로봇 쪽 연결점은 기존 합의 이름 `Names.TOW_POINT_SITE` (`tow_point`)를 사용하며 위치는 로봇 담당과 확인.

기본 사람 구현은 자유 관절 하나와 단면 mesh 몸통·타원형 머리·분절 팔다리·손발·얼굴로 구성합니다.
각 geom의 질량은 `Human.MASS_FRACTIONS` 비율로 나누며 body에 질량을 중복 지정하지 않습니다.
관절이 없는 한 body의 형상이므로 팔다리는 서로 움직이지 않습니다.
기존 box 모드만 body에 질량·관성을 지정하고 `Human.COM`을 사용합니다.
`Human(position=(0, 0, 1))`의 기본 배치는 독립 시험용이며 실제 구조 장면의 배치 확정이 아닙니다.
사람 형상 geom은 `Groups.PHYSICS`와 `Contacts.HUMAN` 비트를 사용하며 접촉이 기본으로 켜져 있습니다.
얼굴·목 장식은 `Groups.VISUAL`이고 접촉이 꺼져 있습니다. `Human(ring_contact=False)`로 접촉만 끌 수 있습니다.
`bind()`는 몸체·자유 관절·geom의 ID를 저장하고, `add_forces()`는 현재 아무 외력도 추가하지 않습니다.
사람의 부력·저항은 Water에서 명시적으로 선택하며, 실제 로프는 구명환 연결점을 사용합니다.

## 월미도 해안 맵·환경 3개 (2026-11-19, 가영)

- `sim/world/map_wolmido.py`의 `WolmidoMap(tide_drop=...)`은 방파제·육지(한 상자), 경사 사석, 바위 6개를 월드 고정 형상으로 만듭니다.
  세부 지형(충돌): 테트라포드 8개(다리 4개씩), 계단식 친수 호안 6단, 여객선 선착장(폰툰·말뚝 4개·연결 다리·묶인 배), 항로 표지 부표 2개.
  폰툰·부표·묶인 배는 물에 떠 있으므로 간조에도 수면 높이에 남고, 말뚝·계단·테트라포드는 지형과 함께 올라갑니다.
  표시용: 난간·사다리(항상 수면까지)·산책로 포장·가로등·벤치·구명환 보관함·대관람차·바다 바닥·하늘·해 방향 조명.
  치수는 `config.Wolmido`의 시험용 가정값이며 실측 도면이 아닙니다. 세부 지형은 구조 경로(사람 y≈0)에서 떨어진 곳에 둡니다.
- 지형 형상은 `Contacts.ENV`이고 `priority=1`, `solref=(.006, 1)`이라 지형 접촉 값이 그대로 쓰입니다.
  선체 기본값과 섞이면 최대 추력으로 방파제를 밀 때 7.5mm 파고들었고, 지금은 5mm 미만입니다.
- 간조는 수면(물 담당 `SURFACE_Z`)을 바꾸지 않고 지형을 `tide_drop`만큼 올립니다. 기본 간조 4m는 가정값입니다.
- 방파제는 해변 구간(y 6~24m)에서 끊기고, 그 사이에 완만한 모래 해변(기울기 약 1:4.5)이 있습니다.
- 환경(`config.Wolmido.ENVIRONMENTS`): `calm` 만조·잔잔, `waves` 만조·기본 파도, `low_tide` 간조·잔잔(해변·바위 노출).
- 구조 흐름: 동경 구명환 발사 시나리오(`LaunchMission`·`Launcher`)를 그대로 쓰고, `view_wolmido.build_wolmido`가
  월미도 맵과 환경의 파도만 더해 조립한다 (동경 파일은 바꾸지 않음). 구조 로봇(A형 선체)은 구명환을 발사대에 싣고
  해변 물가에서 출발, 사람(바다 한가운데 (−38, 4)m, 구명환 없음) 둘레를 돌아 멈춘 뒤 쏜다. 사람이 잡으면 해변 쪽으로
  사람이 서 있을 수 있는 얕은 물(사람 위치 물 깊이 `Wolmido.BEACH_TOW_END_DEPTH` 1.2m)까지 견인한다 (2026-11-29 팀 결정,
  "모래 위까지"가 아니라 얕은 물까지). 만조 33.6m·간조 16.7m이며 배는 사람보다 약 3m 해변 쪽(물 깊이 약 0.5m)에서 멈춘다.
  예전 최대 8m 상한은 동경 견인 수정(1d93103) 뒤 공용 Watchdog 견인 제한 100초 안에 들어와 지웠다.
- 결과(2026-11-29, 물 깊이 기준 견인): `calm` 견인 79초·완료 98.5초, `waves` 견인 86초·완료 110.2초, `low_tide` 견인 43초·완료 57.7초.
- 결과(2026-11-19): `calm` 발사 49.2초·완료 85.3초, `waves` 발사 49.0초·완료 94.6초, `low_tide` 발사 29.1초·완료 64.8초.
  착수 잡는 점–손 거리 0.05m(파도 0.21m), 사람 진행 약 6.1m. 이전의 '끌고 가서 줄 풀기' 방식(`wolmido_mission.py`)은 삭제.
- 해류(썰물 흐름) 환경은 물 담당(`Owner.CURRENT`)의 해류 지원 후 추가합니다.

## 구명환 착용 — 처음부터 끼운 상태 삭제, 스스로 착용은 유지 (2026-11-19 · 11/23 정정, 가영)

- 처음부터 몸에 끼운 상태(`Lifebuoy(attached=True)`)로는 시작하지 않습니다 (2026-11-19 삭제).
- **2026-11-23 정정**: 11/19에 양팔 착용(`SelfWear`·`wear.py`·`view_wear.py`·`WearDemo`·`WearApproachFixture`)과
  `POSITION_IN_HUMAN_B`까지 지웠는데, 시나리오 5-1 "익수자가 구명환을 잡거나 몸에 끼운다"에 맞게 **11/19 이전 코드 그대로 되살렸습니다**
  (파일 위치만 `sim/world/`, `tests/world/`). 손으로 잡은 뒤 스스로 착용하면 착용 weld(`human_ring_worn`)가 켜집니다.
- 사람↔구명환 연결은 손 잡기(`HumanGrasp`)만 씁니다. 처음부터 쥔 시험은 `Human(grip_sites=True)` →
  `Lifebuoy(held_by=human)` → `HumanGrasp(held=True)`로 조립합니다. 환은 왼손 잡기점 옆 2cm에 놓이고,
  잡기 weld는 켜진 채 시작해 `mj_resetData` 뒤에도 켜진 상태로 돌아옵니다. 손 기준 로프 연결점은 `Lifebuoy.held_tow_point_b()`.
- `Lifebuoy(attached=False)`는 기존 호출 호환용으로만 받고, `attached=True`는 오류입니다. 독립 배치 자세는 `Lifebuoy(quat=...)`.
- `view_tether`·`view_towing`·`view_rescue` 전체 시나리오는 환을 왼손에 쥔 사람을 견인합니다. 전체 시나리오는
  왼손이 견인 방향을 보도록 사람을 `Human(yaw=견인 방향 − 90°)`로 돌립니다. 머리가 견인 방향이면 환이 몸 옆 1.35m에 있어
  줄이 옆으로 당기고, 차동 추진 배가 목표 옆 22.6cm에서 멈춰 완료되지 못했습니다.
- `view_rescue --no-ring`은 구명환 없이 접근만 하고, 손에 쥐었다면 로프 연결점이 있을 자리(`human_handoff_point`)에서 멈춥니다.
  이를 위해 `RescueApproach(target_site=...)` 선택 인자를 추가했습니다 (생략 시 기존 동작).

## 구명환 — 형상·로프 연결점 시험 구현 (가영)

- 구조 요구: 배 선미의 `tow_point` → 로프 → 구명환. 사람은 몸통을 환 안에 넣고 팔을 밖으로 둡니다.
- `sim/world/lifebuoy.py`는 yz 평면의 원을 캡슐 12개로 근사한 하나의 강체를 만듭니다.
  가운데 구멍은 실제로 열려 있으며, 물리 형상도 하나의 볼록 덩어리로 합치지 않습니다.
- `config.Lifebuoy`의 시험값: 중심선 반지름 0.325m, 튜브 반지름 0.075m, 총질량 2.5kg (IMO LSA Code 구명환 최소 질량).
  바깥 지름 약 0.8m, 내부 개구 폭은 다각형 근사로 약 0.478m입니다. 실측 제품 사양은 아닙니다.
- 고정 연결(`attached=True`)은 구명환을 자기 자유 관절을 가진 별도 body로 만들고, 착용 weld(`Names.HUMAN_RING_WORN_EQ`)로
  사람에 붙입니다. 사람·환 각각 자유도 6이며, 질량은 사람 70kg + 환 2.5kg = 총 72.5kg입니다.
  상태를 옮기거나 저장할 때는 사람과 구명환의 qpos를 함께 다뤄야 합니다.
- 환 중심은 사람 로컬 좌표 `(0.35, 0, 0)`에 둡니다. 로프 site 이름은 `lifebuoy_tow_point`,
  환 로컬 좌표는 `(0.075, 0.325, 0)`인 임시 표면 위치입니다. 실제 묶음 위치는 조정 대상입니다.
- `Lifebuoy(attached=False)`로 구명환만의 자유 관절 시험도 가능합니다.
- 환은 `Contacts.LIFEBUOY` 비트로 배·사람과 접촉합니다(`Lifebuoy(human_contact=False)`로 끌 수 있음). 부력은 Water의 명시적 시험 대상으로 선택하고, 로프는 실제 움직이는 배 연결 시험까지 수행합니다.
  양팔이 환 밖에 나오는 형상을 만들었으나 팔로 걸쳐 지지되는 물리는 미구현입니다.
  고정 연결은 기하·힘 전달 시험을 위한 근사입니다.
- 형상 참고: [MuJoCo geom 공식 문서](https://mujoco.readthedocs.io/en/stable/XMLreference.html#body-geom).

사람 형상 상세값은 시험용 가정값입니다. 몸통/머리/양팔/양다리의 질량 비율은
43.5% / 6.9% / 각 4.9% / 각 19.9%로 de Leva(1996) 남성 값입니다 (2026-11-16 변경).
팔(위팔/아래팔/손 54.9/32.8/12.3%)·다리(허벅지/정강이/발 71.3/21.8/6.9%) 안쪽 비율도 de Leva 값이며 config에서 읽습니다.
사람 부피는 약 71.9L, 평균 밀도 약 973kg/m³로 구명환 없이도 잔잔한 바다에 뜹니다(거의 수평으로 누운 자세, 얼굴 앞면이 수면 위 약 4cm).
몸집은 `Human(size='small'|'medium'|'large')`로 고릅니다 (2026-11-19, 기본 medium = 위 70kg 형상).
small은 ANSUR II 여성 하위 5%(152.5cm·51.3kg), large는 남성 상위 5%(187.0cm·110.7kg)이며 공개 원자료에서 계산했습니다.
길이는 키 비율 s, 몸통·팔다리 굵기는 추가로 √(질량비/s³)배라 평균 밀도가 유지됩니다(1cm 복셀: 993 / 985 / 1002kg/m³).
잔잔한 물에서 세 몸집 모두 얼굴을 위로 하고 10초 안에 정지합니다. 손에 쥔 구명환은 세 몸집 모두 몸과 겹치지 않고, 물에서 10초 동안 손 기준 위치 변화가 0.2mm 이하입니다.
기본 배치에서 몸통은 구명환의 구멍 안에, 양팔은 환보다 머리 쪽에 두며 모든 사람 geom과 환 사이의
비침투를 거리 검사로 확인합니다. 기존 사람 이름 `human_geom`은 기본 모드에서 몸통 geom을 가리킵니다.
`Human.geom_ids`는 사람 body에 속한 모든 형상 이름→ID를 저장하고, `geom_id`는 기존처럼 대표 몸통 ID를 제공합니다.

## 줄 — 인장 전용 tendon 시험 구현 (가영)

- 실제 연결 대상은 `Names.TOW_POINT_SITE` → `Names.LIFEBUOY_TOW_SITE`입니다.
  `build` 전에 두 site를 생성하고, `bind`에서 tendon·site·몸체 ID를 저장합니다.
- 실제 연결 단계가 미완성이므로 기본 세계는 `Tether(enabled=False)`로 명시합니다.
  `ATTACH_ON_START=True`는 프로젝트 흐름의 결정이며, 배 탑재·전달 장치가 생기면 기본 세계에도 반영합니다. 시험에서는 `enabled=True`를 명시합니다.
  `enabled`는 조립 여부이고 `attached`는 실행 중 연결 여부입니다. 자동 연결은 아래 전체 시나리오에서 시험합니다.
- MuJoCo의 `springlength=(0, REST_LENGTH)`로 기준 길이 이하의 스프링 힘을 없앱니다.
  엔진이 스프링을 계산하며 같은 스프링 힘을 ForceAccumulator에 중복 추가하지 않습니다.
- 내장 tendon damping은 0입니다. `add_forces`에서 감쇠 보정만 계산합니다.
  늘어난 줄의 총장력은 `T=max(0, k*(L-L0)+c*Ldot)`, 느슨한 줄은 `T=0`입니다.
  `Ldot>0`은 늘어남이며, 엔진 스프링 장력 `Ts`에 대한 차이 `T-Ts`만 양 끝 작용점에 전달합니다.
  빠르게 줄어들 때 보정은 스프링을 상쇄할 수 있으나 전체 로프는 밀어내지 않습니다.
- `tension(model, data)`는 현재 총장력[N]을 제공합니다. 위치·속도 정보를 갱신한 후 읽습니다.
- 월드 고정점에는 외력을 쓰지 않고 움직이는 양쪽 몸체에는 작용·반작용을 전달합니다.
- 끊김, 로프 자체 질량, 중간 장애물 감김, 실제 느슨한 줄의 처짐 물리는 미구현입니다.
  비교 뷰어는 아래 표시용 곡선으로 남는 길이를 표현합니다.
- [MuJoCo springlength·감쇠 설명](https://mujoco.readthedocs.io/en/stable/XMLreference.html#tendon-spatial-springlength)을 참고했습니다.

`view_tether`의 기본 화면은 중력을 끈 비교 실험이며 실험값은 `build_world(gravity=0)`으로 명시합니다.
공통 `Physics.GRAVITY`와 로프 강성·감쇠는 바꾸지 않습니다. 느슨한 배치에서 정지하는 장면과,
1m 늘어난 배치로 리셋·일시정지한 뒤 놓았을 때 당겨지는 장면을 비교합니다.
길이·늘어남·장력·이동 거리 HUD, 상태별 색상, 힘 방향 화살표와 시작 위치 선은 시연용 표시입니다.
이 데모의 배치 리셋·일시정지·반복은 실제 단계 전환 정책이 아닙니다.

`rope_visual.rope_curve()`는 끝점 거리 d가 기준 길이 L0보다 짧으면, 구간 길이의 합이 L0가 되는
표시용 S 곡선을 만듭니다. d>=L0이면 표시 길이는 d인 직선입니다. 따라서 표시 길이는 항상
`max(d, L0)`이며 느슨함을 로프 자체의 단축으로 표현하지 않습니다.
끝점이 일치하는 경우에는 길이를 가진 닫힌 고리를 표시합니다.
곡선은 기본 64개 구간이고 양 끝점은 실제 site 위치와 일치합니다. 기본 tendon 직선은 뷰어에서
투명하게 처리하여 중복 표시하지 않습니다. 모델의 기준 길이·강성·장력 계산은 변경하지 않습니다.
장력 색상과 별도로 곡선 여부는 남는 길이로 정합니다. 장력이 0이어도 감쇠 보정으로 아직 늘어난
상태일 수 있으므로 '장력 0이면 무조건 곡선'으로 처리하지 않습니다.

## 배·구명환 통합 시험 (2026-11-13)

- `Robot`은 `Hull` 계약의 box·질량·COM·관성과 `Thruster`의 좌우 site를 생성합니다.
  질량은 body inertial에 한 번만 지정합니다. 선체는 `Contacts.BOAT` 비트로 사람·구명환과 접촉합니다.
- `set_command(forward, steering)`은 각각 계약 범위의 유한한 입력을 받으며,
  좌=전진−조향 / 우=전진+조향을 혼합 후 포화합니다. 전진·후진 최대값은 각각의 계약값을 사용합니다.
- 추력은 몸체 +x에서 월드로 변환하고 실제 추진기 site에 `acc.add`합니다.
  당시 `WaterAPI.USE_IN_WEEK1=False`에 따라 수면 연동은 하지 않았습니다.
  2026-11-20부터 `build_world`가 물의 `wave_height`를 로봇에 넘겨 연동합니다 (`WaterAPI.LINKED=True`, `SHARED_STATE="function"`).
- 최신 main의 선체·추진기·질량 속성을 유지합니다. 기본 선미 연결점은 합의된 Hull.TOW_POINT_B입니다.
  Robot(position=..., tow_point_b=...)는 기존 독립 시험의 명시적 배치를 위한 호환 옵션입니다.
- `view_towing --dry`는 중력 0에서 실제 움직이는 배와 구명환을 tendon으로 연결합니다.
  초기 로프는 늘어나 있고 추력도 가해집니다. 1,000스텝 동안 견인·유한 상태를 검사합니다.
  추력 0일 때 양쪽 이동 및 총 선운동량 보존, 줄이 없을 때 사람 정지를 별도로 검사합니다.
- 기본 `view_towing`은 처음부터 로프가 연결된 수상 견인 시험입니다. 접근·자동 연결·견인 전환은 아래 전체 시나리오에서 실행합니다.

## 사람 자세추정 17점 표시점 (2026-12-04, 태수)

자세추정 학습(익수자/일반인 구별, 동경)용으로 사람마다 COCO 17점 site를 둔다. 코드는 `sim/world/keypoints.py`.

- 이름: `{사람 이름}_kp_{COCO 점 이름}`. 익수자는 `human_kp_left_wrist`, 물놀이 사람은 `hanagae_bather_3_kp_nose` 식이다.
- 순서는 `keypoints.NAMES`(COCO 표준), 뼈대 연결은 `keypoints.SKELETON`. 왼·오른은 사람 자신 기준 (몸 좌표 +y = 왼쪽).
- 사이트 그룹 5 (`keypoints.SITE_GROUP`): 뷰어·카메라 기본 설정에서 안 보인다. 학습 영상에 점이 찍히면 안 되므로 이 그룹을 바꾸지 않는다.
- 물리 관절이 아니다. 질량·접촉이 없어 사람 질량·부력·잡기에 영향이 없다. humanoid 형상에만 있고 box 형상에는 없다.
- 발버둥(`Struggle`) 중 팔다리 12점은 `Struggle.sync_keypoints`가 그려지는 팔다리 관절 자리로 `model.site_pos`를 옮긴다.
  그래서 월드 좌표는 `data.site_xpos` 대신 `keypoints.all_world_points(world)`로 읽는다 (옮긴 값을 바로 반영).

## 튜브 없는 배 구조: 사람이 배를 직접 잡음 (2026-12-04, 태수)

`TETHER_ROBOT=no_tube` 이면 하나개·월미도(`run_sim`)가 구명환·발사대·줄·윈치 없이 조립되고, 구조는
`sim/world/hold_mission.py`의 `HoldMission`이 맡는다 (전에는 맵이 늘 발사 구조를 조립해 tube 만 제대로 돌았다).

- 흐름: 접근(`RescueApproach`: 바깥 경로 → 선미 정렬 → 저속 후진) → 사람이 배 손잡이를 잡음 → 견인 → 완료.
  겉모습(step·readings·failed·arrived·stage·settings·controller·approach·watchdog)은 `LaunchMission`과 같고 `rope`는 `None`.
- 배 손잡이 site `boat_grip`: 선미 홈 입구 가운데, 선체 바닥 위 3cm. 질량·접촉 없음.
  2026-12-04 부터 `Robot`이 `Hull.GRIP_POINT_B`에 만들고 `BoatHandle`은 확인만 합니다 (아래 U-Safe 선체 "손잡이 점").
  선미 정렬의 기준점만 줄 묶는 점 대신 이 손잡이를 쓴다 (`HandleApproach`).
- 잡기는 `HumanGrasp(target_body=Names.BOAT_BODY, ring_site='boat_grip', free_rotation=True)`.
  `target_body`·`free_rotation`은 새 인자이고 기본값(구명환, 회전 고정)이면 예전과 같다.
  `free_rotation`은 weld 고정점을 손잡이로 두고 torque scale 0 → 손잡이 한 점만 손에 묶이고 서로 돌 수 있다.
  회전까지 묶으면 사람(70kg)을 따라 배(13.7kg)가 들려 뒤집혔다.
- 사람은 잡은 뒤 눕지 않는다 (`make_victim(..., lay_back=False)` → `Struggle(lay_back=False)`). 누우면 앞으로 뻗은 손이
  수면 위 0.25m로 올라가 배 꼬리를 들고 흡입구가 물 밖으로 나와 추력이 끊긴다. 구명환 구조는 그대로 눕는다.
- 후진하며 잡기를 기다릴 때, 손 ↔ 손잡이가 `freeze_range`(2.5m) 안이면 멈출 자리를 고정한다 (사람이 헤엄쳐 오는 만큼
  배가 물러나 서로 쫓던 문제). 선체 ↔ 사람 간격 하한은 0.1 → 0.03m (잡을 때 몸이 선체에 닿을 수 있음).
- 견인 힘: 추진기 둘 다(156N), 속도 이득 600. 선 자세 사람은 저항이 커서 발사 구조 값(100N, 200)이면 0.27m/s 였다
  (잔잔한 물 측정, 600·156N → 0.43m/s, 머리 수면 위 0.22m). `tension` 값은 잡기 제약의 수평 힘이다.
- 발사 구조 단독 실행(`build_launch_mission`, `view_launch`)은 지금처럼 tube 만 된다.

## 사람 외형 개선 (2026-11-13)

몸통은 어깨·허리·골반 단면으로 만든 mesh, 머리는 타원체를 사용합니다.
팔다리는 팔꿈치·무릎에서 나누고 손발과 피부·상의·바지·신발 색을 구분합니다.
얼굴·목 장식은 질량 0이며, 팔·다리 분절에 기존 부위 질량을 분배해 총 70kg을 유지합니다.
형상에서 계산하는 COM·관성은 변경됩니다. 고정 팔 모드의 사람 자유도는 여전히 6이며 관절 운동은 없습니다.
구명환과 사람의 모든 geom 조합에 대한 비침투 검사 및 견인 통합 검사를 수행합니다.

## 부력·물 저항·수상 견인 시험 (2026-11-13)

- `Water.bind`는 boat의 hull 크기를 모델에서 읽고 `VOXEL_RES`로 복셀화한 뒤,
  칸마다 `config.hull_contains`가 덮는 비율만큼만 부피를 주고 중심을 덮인 부분 가운데로 옮깁니다 (부분 복셀, 2026-12-01).
  하나도 안 덮는 칸은 버립니다. 그래서 선체 복셀의 칸 부피(`voxels[2]`)는 숫자 하나가 아니라 칸마다 다른 배열입니다.
  선체 질량·관성을 수정하지 않습니다. 부가질량은 surge·sway만 구현되어 있고 기본값은 꺼져 있습니다
  (`WaterParams.ADDED_MASS_ENABLED = False`, 켤지는 계수 근거 확인 후 팀 회의에서 결정).
- 부력은 `rho * |model.opt.gravity| * 잠긴 부피`입니다. 각 복셀의 부분 침수와
  잠긴 부분의 평균 중심을 사용합니다. 직립 box는 해석적 부력·부력 중심과 일치합니다.
  회전한 복셀은 수직 투영 높이를 사용한 근사이므로 유체 표면을 정확히 절단하는 해법은 아닙니다.
- 부력·이동 저항·회전 저항은 모두 ForceAccumulator를 통해 주입합니다.
  물 밖에서는 세 항 모두 0입니다. 이동 저항은 월드 해류를 뺀 뒤 body 좌표에서 계산합니다.
  저항은 선형+속도제곱 항이고, 선체 heave·roll·pitch 선형 감쇠는 기존 계약 감쇠비를 사용합니다.
- 기본 Water는 선체만 처리합니다. 사람은 `floating_bodies=[Names.HUMAN_BODY]`로 선택합니다.
  `buoyancy.body_voxels`는 대상 body와 관절 없는 자식 body의 형상 합집합을 적분해 겹친 부피를 한 번만 셉니다.
  몸통 mesh는 볼록 외피, 타원체·캡슐은 해당 형상 내부를 샘플링합니다. 얼굴 외형도 부피에 포함합니다.
  부모·자식을 중복 부력 대상으로 지정하면 조립 오류로 알립니다.
- 사람 물성은 `RescueWater`의 검증 전 시험값입니다. 인체 밀도·의복·호흡·침수·유체 상호작용은
  재현하지 않습니다. 사람과 환은 계속 고정 연결이고, 물속 자세는 강체 회전 결과입니다.
- 수면 표시는 선택적 반투명 평면이고 접촉력이 없습니다. 파도는 수면 높이만 변경하며
  수면 표시 변형·물 입자 속도는 미구현입니다. 이번 검증 범위는 잔잔한 물입니다.
- `view_towing`은 줄이 느슨한 상태에서 시작하고 전진 0.2로 연속 견인합니다.
  선미 연결점 `(-Hull.LENGTH/2, 0, -0.08)`은 시험 인자이며 공유 합의값은 아닙니다.
  GUI는 연속 실행, headless는 리셋 없이 10초(5,000스텝)를 확인합니다.
- 검증: 해석적 box 부력·흘수, 물 밖 외력 0, 중력 override, 실제 roll/pitch 복원,
  해류 상대 저항·방향 변환·에너지 소산, 부피 합집합·자세 독립성, 사람 정지 부유·10초 수상 견인.

## 목표 접근·정지 제어 첫 단계 (2026-11-13)

- `PhaseManager(world, robot, target_xy, target_heading=...)`는 배 무게중심(`data.xipos`)의 월드 xy와 yaw를
  목표로 합니다 (2026-11-19 변경: 원점 → 무게중심. 제자리 회전 중심이라 정착 중 원을 그리지 않음).
  `step()`은 현재 상태 갱신 → 명령 갱신 → acc.reset → parts 순서 add_forces → apply → mj_step →
  상태 갱신을 수행합니다. parts 순서는 world 조립 순서를 따르며 시험은 Water → Robot입니다.
- 제어 갱신은 Sim.CONTROL_HZ, 물리 스텝은 Sim.TIMESTEP을 유지합니다.
  월드 리셋으로 시각이 뒤로 가면 제어 타이머·도착 판정을 초기화합니다.
- 접근은 목표 수평 속도와 현재 수평 속도 차이로 힘을 구합니다. 필요한 힘의 방향으로 조향하며
  제동에 역추력도 사용합니다. 정·역추력 최대값이 다르므로, 필요한 힘·yaw 토크를 좌우 힘으로
  분배한 뒤 정규화 명령으로 변환합니다. 추가 힘을 직접 주입하지 않고 Robot.set_command만 호출합니다.
- APPROACH → SETTLE → ARRIVED를 구현했습니다. 5cm 안에서 방향 정렬을 시작하며,
  위치 20cm·속도 0.05m/s·방향 8도·yaw 속도 0.03rad/s 조건을 1초 유지해야 도착입니다.
  모든 계수·허용 오차는 ApproachSettings의 시험값이며 확정 구조 시나리오 계약은 아닙니다.
- ARRIVED에서도 정지 보정을 계속합니다. 조건을 벗어나면 SETTLE, 거리 21cm를 넘으면
  APPROACH로 돌아갑니다. 현재 차동 추진으로 임의 방향 해류에서 정밀 위치 유지를 보장하지 않습니다.
- `view_approach`는 사람·로프 없이 배만 접근시키는 독립 시연입니다.
  출발 위치·방향, 목표 위치·도착 방향을 지정할 수 있습니다. CLI 각도는 도, Python API는 rad입니다.
- 검증: 대각선·반대 방향 출발·뒤쪽 목표·초기 속도가 있는 접근, 역추력 제동,
  도착 후 정지 유지, 도착 시 제자리 회전의 질량 이동 방지, 도착 체류 시간, 월드 리셋과 재접근,
  제어 갱신 주기, 잘못된 목표·설정 거부를 확인합니다.
- PhaseManager 단독은 배의 위치·방향 제어를 담당합니다. 사람 접근과 로프 연결·견인 전환은
  아래 RescueApproach·RescueMission에서 이를 조합합니다. 실제 접촉 판정은 후속 작업이며 전체 시나리오 Watchdog는 아래 절에서 적용합니다.

## 구명환 연결 위치 접근 (2026-11-13)

- `RescueApproach`는 기존 PhaseManager를 사용하며 TRANSIT → ALIGN_STERN → BACK_IN → READY를 관리합니다.
  물리 스텝은 PhaseManager.step에서 한 번만 실행합니다. 사람·배 위치를 직접 보정하거나 리셋하지 않습니다.
- 목표는 현재 `lifebuoy_tow_point`의 월드 xy와 지정한 견인 방향입니다.
  선미 site의 무게중심 기준 오프셋과 현재 roll/pitch를 반영해 배 무게중심의 목표를 계산합니다.
  큰 기울기·전복 상황에서의 연결은 이번 범위에 포함하지 않습니다.
- 현재 형상의 시험용 원호 경유점(반지름 4.5m, 최대 각 간격 30도)을 따라 이동하고,
  선미 간격 3m에서 최종 방향을 정렬한 뒤 최대 목표 속도 0.2m/s로 후진 접근합니다.
  초기 배 무게중심과 구명환 site 거리는 경로 반지름 이상이어야 합니다.
- READY에는 PhaseManager의 도착 조건, 실제 3D site 간격 1.6m±0.15m(A형: 다리 끝에서 0.7m),
  site 상대속도 0.06m/s 이하가 필요합니다. 추가로 1초 동안 조건을 유지합니다.
  조건이 깨지면 BACK_IN으로 돌아가며, 대기 중에도 작은 위치·속도 보정을 계속합니다.
- 배 충돌 형상(`Robot.collision_geom_ids`)과 사람·구명환의 모든 geom 사이 거리를 제어 주기로 검사합니다.
  0.1m보다 작으면 추진 명령을 0으로 바꾸고 오류로 시험을 중단합니다.
  접촉 반응·연속 충돌 검출을 대신하는 기능은 아닙니다.
- `view_rescue --approach-only`는 부력·물 저항이 켜진 잔잔한 물에서 실행하며 tendon은 생성하지 않습니다.
  READY 뒤 5초 대기 유지, 정면·반대편 출발·다른 견인 방향의 최소 형상 간격을 검사합니다.
  로프 미연결 상태에서 사람 운동이 독립 부유 계산과 일치하는지도 확인합니다.
- 월드가 초기 출발 배치로 리셋되면 경로·준비 판정을 초기화합니다.
  임의의 근접 위치에서 새 경로를 계획하는 기능은 아직 없습니다.
- 실제 접촉 판정은 후속 작업입니다. 동적 연결·견인 전환·Watchdog는 아래 전체 시나리오에서 시험합니다.

## 실행 중 로프 연결·견인 전환 (2026-11-13)

- `Tether(enabled=True, attached=False)`는 tendon을 조립하되 초기 스프링 계수를 0으로 둡니다.
  `enabled=False`는 기존처럼 tendon을 생성하지 않습니다. enabled=True의 attached 생략 기본값은 True로
  기존 독립 시험의 처음부터 연결된 동작을 유지합니다. 이 흐름(착용한 사람에 접근 후 줄 연결)은 `ATTACH_ON_START=True` 결정 이전의 시험 흐름입니다.
- `attach(model)`/`detach(model)`는 해당 모델에 bind된 tendon의 스프링 계수를 복원/0으로 바꿉니다.
  감쇠 보정도 detached에서는 0입니다. 위치·속도·기준 길이·질량은 변경하지 않습니다.
  연결/해제 뒤 파생 힘을 읽기 전에는 mj_forward가 필요하며 정상 스텝 루프에서 이를 수행합니다.
- `mj_resetData`는 모델의 스프링 계수를 복원하지 않으므로 `Tether.reset(model)`을 함께 호출합니다.
  `RescueMission.reset`은 이를 처리하고 접근 경로·연결 시간·완료 체류 시간을 초기화합니다.
- `RescueMission`은 APPROACH → ATTACH → TOW → COMPLETE를 관리합니다.
  READY 이후에도 현재 위치·방향·속도·3D 연결점 간격·상대속도를 다시 검사해 연결하며,
  조건이 깨졌으면 미연결 상태를 유지하고 접근 제어로 돌아갑니다.
- 연결은 기준 길이 2m보다 짧은 약 0.7m 간격에서 수행합니다. 따라서 초기 장력은 0이며
  배가 전진해 느슨함을 해소한 뒤 실제 힘이 사람·구명환에 전달됩니다. 공간 배치를 리셋하지 않습니다.
- 견인 목적지는 연결 순간 선체 원점에서 견인 방향으로 6m, 목표 속도 상한은 0.4m/s인 시험값입니다.
  기존 PhaseManager를 재사용하되 목표 위치 오차 20cm에서 정렬을 시작하고 재접근 기준은 50cm로 둡니다.
  로프가 연결된 상태에서 마지막 수 cm를 추적하며 선미가 크게 회전하는 상황을 줄입니다.
- COMPLETE 조건은 배 도착, 사람 진행 2m 이상, 사람 수평 속도 0.05m/s 이하, 장력 10N 이하를
  1초 동안 만족하는 것입니다. 이후에도 정지 보정을 수행하고 조건이 깨지면 TOW로 돌아갑니다.
  headless는 5초 추가 유지를 검사합니다. 모든 값은 RescueMissionSettings의 시험값입니다.
- 기존 `build_rescue_demo`는 로프 없는 접근 단독 API로 유지합니다. `build_rescue_mission`이
  처음에는 미연결인 로프를 포함한 세계와 전체 제어를 생성합니다. CLI 기본은 전체 시나리오이고
  --approach-only로 기존 시험을 선택합니다.
- GUI는 연결 여부·장력·사람 진행 거리를 표시합니다. 미연결 로프는 숨기고 연결 후에는
  기존 길이 보존 곡선을 사용하며 이는 물리적 처짐·접촉 모델이 아닙니다.
- 검증은 초기 미연결 native 스프링·감쇠 힘 0, 연결/해제의 실제 가속도, 위치·속도·기준 길이 보존,
  재연결의 비중복, 모델 리셋 복원, 오래된 도착 플래그만으로 연결하지 않는 조건 검사,
  두 견인 방향의 연속 접근·연결·견인·완료 후 정지 유지와 형상 간격을 포함합니다.
- 실제 접촉·후크와 로프 끊김은 후속 작업입니다. 수치 오류·시뮬레이션 시간 감시는 아래 Watchdog에서,
  추론 응답의 실제 시간 지연은 InferenceWatchdog에서 처리합니다.

## 실패 감지와 중단 (2026-11-13)

- `MissionWatchdog`는 전체 RescueMission에 기본 적용하며 추론 응답의 wall-clock 지연은 감시하지 않습니다.
  그 지연은 별도 `InferenceWatchdog`가 감시합니다.
  WatchdogSettings의 시험 기본값은 접근 150초·연결 5초·견인 100초·전체 240초입니다.
  시간은 `data.time` 기준입니다. 완료 후에는 전체 제한을 적용하지 않지만 수치·경고 검사는 계속합니다.
  전복 판정(`CAPSIZE`, roll/pitch 제한, `config.Capsize`)은 2026-11-19 동경 결정으로 없앴습니다.
- 단계 변경 시 단계 제한 시각은 갱신하지만 전체 제한 시작 시각은 유지합니다.
  실패 기록은 코드·원래 단계·발생 시각·메시지이며 최초 기록을 명시적 reset 전까지 유지합니다.
- 미분 상태·힘·파생 위치 등에 NaN/무한대, 잘못된 선체 quaternion, MuJoCo warning,
  시각 역행 또는 제한 시간 초과를 검사합니다. 선체 quaternion은 mj_forward 전에 qpos에서 확인합니다.
  정상 초기 배치로의 mj_resetData는 건강한 실행에서 기존처럼 감지해 제어·감시 시계를 초기화합니다.
- RescueMission.step은 물리 실행 전후 검사합니다. 실패 시 FAILED로 전환하고 Robot 명령을 0으로,
  ForceAccumulator.reset/apply로 외력을 0으로 만듭니다. 이후 step은 False이며 추가 물리를 진행하지 않습니다.
  로프를 자동 해제하거나 실제 qpos/qvel을 초기화하지 않습니다. 기존 RuntimeError도 CONTROL_ERROR로 기록합니다.
- GUI는 별도 MjData에 정상 상태를 복사해 표시합니다. 수치 실패는 마지막 유효 자세를 표시하고,
  시간 초과처럼 자세가 유효한 실패는 그 시점 자세를 표시합니다. 실패 후 HUD 수치는 마지막 정상 기록이며
  중단 코드·원래 단계·발생 시각을 함께 표시합니다. 실제 오류 상태는 원인 확인을 위해 유지합니다.
- FAILED는 mj_resetData만으로 해제되지 않습니다. mj_resetData 후 mission.reset을 명시적으로 호출해야 합니다.
  이때 실패·단계 시계·경로·tendon 초기 연결 상태를 함께 복원합니다.
- headless는 실패 코드·단계·시각·메시지를 출력하고 종료 코드 1을 반환합니다.
  --failure-demo timeout/nonfinite/warning/inference는 명시적 오류 주입 시험입니다.
  --approach-only 독립 시험에는 이 Watchdog를 적용하지 않습니다.
- `InferenceWatchdog`는 추론 요청 시각과 응답 시각의 실제 시간 차이를 봅니다. 기본 제한은 0.5초인 시연값이며
  대기 중인 요청이 없으면 시계를 읽지 않습니다.
  제한 시간에 도달하거나 응답이 더 늦으면 `INFERENCE_TIMEOUT`으로 고정하고 추진 명령을 (0, 0)으로 둡니다.
  이미 기다리는 요청이 있으면 재요청은 최초 시각을 유지합니다. 요청 없는 응답은 오류입니다.
  RescueMission.step은 물리 진행 전에 이를 검사하고, 실패 시 기존 중단과 같이 외력을 0으로 만든 뒤
  물리를 더 진행하지 않습니다. 로프를 끊거나 다른 복구 동작을 하지 않습니다.
  실패 시각의 임무 기록은 data.time이고, 감시 객체 자신의 기록은 실제 시각입니다.
  reset은 추론 대기와 안전 모드를 함께 해제합니다.
- 검증: 단계·전체 제한 시계, 크게 기울거나 뒤집힌 자세에서도 멈추지 않음(전복 판정 없음),
  NaN/무한대·무효 quaternion, 전후 검사, MuJoCo 경고, 실패 후 시간·자세 동결과 외력/명령 0,
  유효한 실패 렌더 데이터, 명시적 재시작, CLI 비정상 종료, 정상 전체 구조 시나리오 회귀를 포함합니다.

## 담당 범위 정정: 사람·구명환 받기 연결 (2026-11-13)

- 배의 구명환 탑재·전달·운항은 배 담당 범위입니다. 가영의 구현은 로프 → 독립 구명환 → 손의
  잡기 연결 → 사람의 힘 전달과 잡기·놓기 조건입니다. 이번 변경은 Robot과 배 시나리오 제어를 수정하지 않습니다.
- 기존 고정 연결 구명환과 전체 배 시연은 초기 견인 근사로 남겨 둡니다. 새 전달 흐름은
  `Human(grip_sites=True)`, `Lifebuoy(attached=False, grip_sites=True)`, `HumanGrasp`로 조립합니다.
  사람과 환은 각각 자유 관절을 갖고 별도 월드 자식이며 질량은 70kg·2.5kg을 유지합니다.
- 로프는 처음부터 배 쪽 `tow_point`와 환의 `lifebuoy_tow_point`에 연결된 상태입니다.
  받기·놓기는 Tether 연결 상태를 바꾸지 않고 사람과 환의 equality만 켜고 끕니다.

| 인터페이스 | 소유·역할 |
| --- | --- |
| Names.TOW_POINT_SITE | 배 담당이 만드는 로프 연결점. 독립 시험은 외력 제어 질점으로 대체 |
| Names.LIFEBUOY_TOW_SITE | 구명환의 로프 연결점 |
| Names.HUMAN_GRIP_L_SITE / HUMAN_GRIP_R_SITE | 사람 손 표면의 잡기 기준점 |
| Names.LIFEBUOY_GRIP_L_SITE / LIFEBUOY_GRIP_R_SITE | 손이 잡는 환 테두리의 기준점; 로프 연결점과 별개 |
| delivery_ready: bool | 배/단계 담당이 탑재 고정을 해제하고 수령 가능 상태로 전달했다는 신호; True만으로 강제 연결하지 않음 |
| HumanGrasp.try_grab(model, data, delivery_ready=...) | 실제 거리·속도 조건 확인 후 연결 성공 여부 반환 |
| HumanGrasp.release(model, data) | 손↔환 연결만 해제; 위치·속도·로프 상태는 유지 |

- try_grab 성공 반환을 받으면 배 담당이 전달 장치의 환 위치 제어를 끝내고 로프 견인으로 넘깁니다.
  잡기 모듈은 배의 탑재 제약·전달 장치를 직접 조작하지 않습니다.
- 잡기 조건은 site 간격 ≤0.08m, 상대 선속도 ≤0.1m/s, 상대 각속도 ≤0.5rad/s인 시험값입니다.
  현재는 한 손(left/right)을 선택하며 양손·손가락·접촉 동작은 구현하지 않습니다.
- 비활성 body weld를 조립하고 잡는 순간 `eq_data`의 상대 위치·quaternion을 갱신한 뒤
  `data.eq_active`를 켭니다. 초기 자세로 강제 복원하지 않으며 qpos/qvel/시간을 직접 바꾸지 않습니다.
  연결은 엔진의 부드러운 고정 제약 근사라 하중 아래 작은 상대 오차가 발생할 수 있습니다.
  제약력은 엔진이 처리하므로 ForceAccumulator에 같은 힘을 추가하지 않습니다.
- try_grab 전과 연결/해제 후 힘을 읽기 전에는 mj_forward로 파생 상태를 갱신합니다.
  mj_resetData 뒤 HumanGrasp.reset은 활성 상태와 모델의 기준 상대 자세를 함께 초기화합니다.
- `view_grasp`는 배 없이 전달 입력·잡기·견인·놓기를 확인하는 기본 중력 0 시험입니다.
  환은 몸통에 끼지 않고 손 옆에 배치합니다. 배에서 운반하는 동작 대신 초기 배치와 전달 신호를 입력합니다.
  `--no-grab`은 사람은 그대로인 채 구명환만 로프에 끌려가는 비교입니다.
- 물 통합 시험은 Water(include_boat=False, floating_bodies=[human, lifebuoy])로 두 독립 부력 대상을 지정합니다.
  선체 포함 기본값 True와 기존 부력 계약은 유지합니다. 이 시험은 연결 안정성이며 인체 부유 성능 검증은 아닙니다.
- 검증: 초기 분리·비침투·질량, 미수령 시 사람 가속도 0/환 가속도 발생, 전달 신호·거리·선속도·각속도 거부,
  회전된 수령 자세의 무점프 연결, 수령 후 사람으로 힘 전달, 놓은 뒤 추가 직접 견인력 제거와 관성 유지,
  오른손 수령, 제약 리셋과 부력·저항 아래 안정성을 확인합니다.

## 양팔을 곧게 펴서 구명환 착용 (2026-11-13)

- `view_wear`는 배와 분리된 중력 0 시험입니다. 로프는 처음부터 구명환에 연결되어 있습니다.
- Human(articulated_arms=True)은 좌우 각각 어깨 3·팔꿈치 1·손목 3 hinge를 생성합니다.
  이 모드의 팔꿈치 0도 형상은 실제 위팔·아래팔이 일직선입니다. 고정 팔 모드의 형상은 유지합니다.
  팔 질량을 분배해 인체 총질량 70kg을 유지하며, 관절 범위와 팔꿈치 역꺾임 제한을 적용합니다.
- actuator prefix는 HUMAN_ARM_ACTUATOR_PREFIX입니다. 시험 토크는 어깨·팔꿈치 ±40N·m,
  손목 ±22N·m입니다. 내부 힘을 ForceAccumulator에 중복 추가하지 않습니다.
- SelfWear는 WAITING → ALIGN_ARMS → INSERT_BOTH → WORN을 제어합니다.
  `start(data, delivery_ready=True)` 뒤 양어깨를 함께 회전하며 팔꿈치·손목 목표는 계속 0도입니다.
  목표 관절 각도 변화는 50Hz에서 회당 최대 0.025rad입니다. 실제 qpos/qvel은 덮어쓰지 않습니다.
- 양팔 정렬을 확인한 뒤 접근 진행률 `progress`(0..1)를 출력합니다.
  시연의 WearApproachFixture는 이 진행률에 따라 사람을 앞으로 이동시키고 환의 전달 위치를 지지합니다.
  실제 이동은 제한된 외력·토크와 물리 적분으로 계산합니다. 이는 접근 시험 장치이며 배 제어·수영 모델이 아닙니다.
  실제 통합에서는 전달부/사람 이동 제어로 이 장치를 대체해야 합니다.
- 이 경로는 손 잡기 weld를 사용하지 않습니다. HumanGrasp의 기존 잡기 인터페이스는 다른 시험용으로 유지합니다.
  양팔은 환 구멍을 동시에 통과하며, 몸통에 도달한 실제 상대 자세를 캡처해 착용 지지 weld를 켭니다.
  중심 오차 < 0.015m, 축 오차 < 0.03rad, 실제 양팔 각도 오차 < 0.025rad 조건을 확인합니다.
- ready_to_tow는 WORN과 몸통 지지가 유효할 때만 True입니다. WORN에서는 접근 장치의 모든 힘·토크를 해제해
  로프 견인으로 자유롭게 움직입니다. 팔은 완료 뒤에도 곧게 뻗은 상태를 유지합니다.
- ring_contact/human_contact는 `Contacts.HUMAN`·`Contacts.LIFEBUOY` 비트로 접촉을 켜며 기본값은 켜짐입니다.
  자기 몸 부위 간 접촉은 미구현입니다. 몸통 지지는 실제 겨드랑이 접촉·마찰 대신 weld로 근사합니다.
- 검증: 질량·14개 actuator·토크 제한, 실제 위팔/아래팔 직선성, 양손 동시 통과와 좌우 대칭,
  관절 범위·목표 각도 속도, 실제 pose/velocity 직접 변경 없음, 머리·소재 관통 없음,
  착용 후 접근 지지 해제·로프 견인, 전달 신호 거부와 리셋 복원을 확인합니다.
- 해부학적 관절 범위·근력·수상 착용과 임의 초기 자세의 충돌 회피는 검증하지 않았습니다.

## 시연과 시험 장면의 분리

- 잡기·착용의 조립/진행/초기화와 시험용 외력 장치는 `sim/world/scenarios.py`에 둡니다.
  `view_grasp.py`·`view_wear.py`는 CLI와 표시를 담당하고 테스트는 scenarios의 장면을 직접 사용합니다.
- `world.advance_world(world)`는 forward → acc.reset → 각 part.add_forces → acc.apply → step → forward를 실행합니다.
  제어 갱신·반복 리셋은 호출 측의 책임입니다. 기존 PhaseManager/Watchdog의 단계별 검사 순서는 유지합니다.
- `rope_visual.draw_rope`는 물리 상태를 변경하지 않고 현재 장력을 이용해 로프를 표시합니다.
  `clear=True`면 기존 표시를 비우며, 미연결 로프는 표시하지 않습니다.

## A형 선체 (2026-11-19)

- `Hull.SHAPE = "a_frame"`: 감싸는 상자 1.5 × 1.2 × 0.2m에서 선미 홈 0.9 × 0.9m와 뱃머리 양옆을 뺀 모양.
  다리 폭 0.15m, 뱃머리 x 0.45~0.75m에서 반폭 0.6 → 0.2m. 모양 판정은 `config.hull_contains` 한 곳.
- `Hull.WATERPLANE_AREA`(0.87m²)·`WATERPLANE_CENTER_X`·`WATERPLANE_INERTIA`를 모양에서 계산하며,
  흘수(`Expect.DRAFT` ≈ 0.022m)·heave 세기·복원력은 L·B 대신 이 값을 씁니다. 상자면 예전 식과 같습니다.
- `Robot`은 `hull` geom을 투명·접촉 없음(VISUAL 그룹)의 부력 기준 상자로 두고, 실제 충돌 형상
  `hull_leg_l/r`·`hull_bridge`·`hull_bow`를 PHYSICS 그룹·`Contacts.BOAT`로 만듭니다.
- 껍데기 무게중심은 모양 중심(x ≈ +0.19m)이며, 부품 배치로 배 무게중심도 x ≈ +0.19m에 맞춰 수평으로 뜹니다.
- 줄 묶는 점 `Hull.TOW_POINT_B = (0.15, 0, 0.1)` = 홈 앞끝 가운데. 추진기 y ±0.525m(다리 가운데).
- 구명환은 아래 발사 시나리오에서 홈 위 발사대에 실립니다. 기존 `RescueMission`은 착용 구명환 그대로입니다.

## U-Safe 선체 (2026-11-30)

- 기술은 EMILY, 모양·크기는 U-Safe(말발굽 무인 구명 부이, 공식 960 × 780 × 255mm·13.7kg·15km/h)를 따릅니다.
  `Hull.SHAPE = "u_safe"`(말발굽)이 기본이고 `"a_frame"`·`"box"`도 남아 있습니다 (예전 치수 기준 코드라 지금 크기에선 시험용).
- 배 2종, 환경변수 `TETHER_ROBOT`(import 때 한 번)으로 고릅니다. 값은 `config._HULL_VARIANT`·`Hull.PARTS`.
  2026-12-07 팀 결정: 튜브 있는 배는 빼고 튜브 없는 배로만 견인 → 기본값 `no_tube`. tube 관련 코드는 담당별로 정리 중이고,
  그동안 tube 전제 시험은 `tests/conftest.py` 목록으로 `TETHER_ROBOT=tube` 에서만 돕니다.

  | | `tube` (구명환 있는 배, 정리 예정) | `no_tube` (기본, 구명환 없는 배) |
  | --- | --- | --- |
  | 길이 × 폭 × 높이 | 1.15 × 1.16 × 0.19m | 0.96 × 0.78 × 0.255m (U-Safe 그대로) |
  | 홈 폭·깊이, 다리 폭 | 0.87 · 0.835, 0.145m | 0.50 · 0.55, 0.14m |
  | 무게 | 12.0kg (+ 구명환 2.5kg) | 13.7kg (U-Safe 와 같음) |
  | 흘수 | 0.0195m | 0.033m |
  | 잔잔한 물 최고 속도 | 4.17m/s (15.0km/h) | 4.23m/s (15.2km/h) |
  | 구조 방식 | 홈 안 구명환을 쏘고 줄로 견인 | 사람이 선미 손잡이를 직접 잡음 (`HoldMission`, 2026-12-04) |

- 외곽은 `config.hull_u_pairs()` 한 곳(바깥 반타원 아치 + 안쪽 반타원, 아치 `Hull.U_ARCH_SAMPLES`=25점 꺾은선).
  물 `config.hull_contains`는 그 다각형, 로봇 충돌 형상은 곧은 다리 상자 `hull_leg_l/r` + 볼록 기둥 `hull_arch_00`~`25`
  (투명, PHYSICS·`Contacts.BOAT`), 겉모습은 `sim/robot/hull_visual.py`(VISUAL, 충돌·질량 없음)입니다.
- `WATERPLANE_AREA`·`WATERPLANE_CENTER_X`는 물 부분 복셀과 같은 방식(`config.hull_cell_cover`: `VOXEL_RES` 칸마다
  `WaterParams.VOXEL_COVER_SUBSAMPLES`² 점으로 덮는 비율)으로 셉니다 (`config._waterplane(cells=...)`)
  → 물 부력이 실제로 보는 넓이와 `Expect.DRAFT`가 같고, 실제 모양 넓이·중심과도 0.1%·1 mm 안입니다 (2026-12-01).
  전에는 칸 중심만 봐서 no_tube 는 다리(0.14 m)가 칸(0.0975 m)과 안 맞아 넓이 −6%, 부력 중심 +25 mm 였습니다.
- 배터리 x 를 무게중심 = 부력 중심이 되게 맞춥니다 (`BATTERY_X_TUBE`·`BATTERY_X_NO_TUBE`). 소나는 팀 결정(11/27)으로 무게 0, 자리만.
- 손잡이 점 (2026-12-04 동경): `Names.BOAT_GRIP_SITE`(`boat_grip`)를 `Robot`이 `Hull.GRIP_POINT_B`에 만듭니다.
  두 배 모두 같은 규칙(선미 홈 입구 가운데)으로 있고 잡기 구조는 no_tube 만 씁니다. 질량·접촉 없는 점입니다. 값은 `hold_mission.BoatHandle`이 붙이던 자리 그대로
  (선미 홈 입구 가운데, 선체 바닥 위 3cm) → `hold_mission.BoatHandle`은 site 를 만들지 않고 확인만 합니다 (같은 이름을 또 만들면 MuJoCo 이름 중복 오류).
- 자리: 줄 묶는 점 `TOW_POINT_B` = 홈 앞끝 가운데 **높이 가운데(z 0)**, 추진기 = 선미 5cm 앞·다리 가운데·바닥,
  흡입구 = 선미 0.30m 앞·바닥 아래 6cm, 카메라 = 앞 아치 윗면 위 7cm.
- 구명환(tube): `Launcher.MOUNT_B` = 홈 안 **높이 가운데**(안쪽 반원 중심), 환 둘레와 홈 벽 사이 3.5cm, 환 두께 0.15 < 배 높이 0.19.
  홈이 위아래로 뚫려 있어 배가 뒤집혀도 같은 자리에서 월드 위·뒤로 쏩니다. 홈 안 레일로 보고 배 몸체 ↔ 환 접촉을 뺍니다
  (`spec.add_exclude`). 측정(잔잔, 8m 앞 정지 발사): 바로 선 배 착수 오차 0.05m, 뒤집힌 배 0.17m (잡기 범위 0.45m).
- 발사 구조(`LaunchSettings`): `stop_tolerance` 0.4 → 0.7m, 다시 다가가는 간격 0.3 → 0.1m(`stop_reapproach_margin`).
  가벼운 배가 월미도 기본 파도에서 발사 자리 0.5~0.65m 에 정착한 채 150초 시간 초과 → 넓힘 (발사대가 손을 다시 겨눔).
  환이 홈 안 낮은 자리라 파도 마루에 잠기면 물을 헤치며 느려져(4.85 → 1.98m/s) 손 1.37m 앞에 떨어졌음 →
  환 아래면이 수면 아래로 `fire_max_submerge` 0.008m 넘게 잠겨 있으면 기다리고, `fire_wait_seconds` 5초를 넘기면 그냥 쏩니다.
  (고침 2026-11-30: 처음 기준 "수면보다 0.02m 위" 는 잔잔한 물에서도 맞지 않아(환 아래면이 수면 아래 0.005m) 늘 5초를 기다렸음.)
  월미도(tube): calm 46.2초, waves 51.4초, low_tide 41.4초에 완료 (고치기 전 51.2 / 55.9 / 46.4초).
  waves 착수 오차 0.39m 로 잡기 범위 0.45m 에 가깝습니다.
- 추진기 `MAX_FORWARD/MAX_REVERSE` 100/40 → 78/31.2N (U-Safe 15km/h). 기본 파도 앞뒤·옆에서도 뒤집히지 않고
  잔잔한 물 이상으로 나아감 (tube 4.56~5.06, no_tube 4.77~5.44m/s, 최대 피치 9~15°·롤 5~13°).
- 50m 발사 구조(tube, 잔잔): 56.3초 (발사 27.8초, 잡음 28.9초, 견인 27.4초, 사람과 최소 간격 2.18m).
  A형·100N 때 51.6초보다 느린 건 추력을 15km/h 에 맞춰 낮춰서입니다 (먼 거리 접근 상한 4.5m/s 에 못 미침).

## 구명환 발사 (2026-11-19)

- `sim/robot/launcher.py` `Launcher`(로봇): build 때 구명환 시작 자리를 배 기준 `Launcher.MOUNT_B`·`MOUNT_QUAT_B`로
  바꾸고, 배 ↔ 구명환 weld `Names.LAUNCHER_MOUNT_EQ`(처음 켜짐)를 만듭니다. `Lifebuoy(attached=False)`가 필요합니다.
- `aim(data, target_w)`: 공기 저항 없는 포물선(앙각 `Launcher.ANGLE_DEG`)으로, 구명환 잡는 점이 목표에 떨어지는
  환 중심 속도를 구합니다. `fire()`: weld를 끄고 `PUSH_SECONDS` 동안 일정한 힘을 `acc`로 환에, 반동을 배의
  발사대 점에 겁니다. qpos·qvel을 직접 바꾸지 않습니다.
- `Robot(winch=True).release_winch(length)`: 줄 기준 길이를 바로 늘리고 `delivery_ready`를 켭니다. 감지는 않습니다.
- `Robot(yaw=...)`: 처음 방향. 배 기준으로 놓이는 부품(발사대)을 위해 build 때 몸체 자세로 넣습니다.
- `RescueApproach(target_site=..., victim_bodies=...)`: 다가갈 기준 site와 간격 검사 대상을 바꿀 수 있습니다.
  기본값은 이전과 같습니다(구명환 로프 점, 사람·구명환).
- `sim/world/launch_mission.py` `LaunchMission`: APPROACH → LAUNCH → GRAB → TOW → COMPLETE.
  LAUNCH·GRAB은 Watchdog의 `ATTACH` 시간 제한(기본 20초)을 씁니다. 빗나가 못 잡으면 시간 초과로 멈춥니다(재발사 없음).
  잡기는 `HumanGrasp`(reach 0.45m, 상대 속력 0.25m/s) 고정 잡기 근사입니다.

## 접근 빠르게·견인 안전 속도 (2026-11-19, 실험값 — 11/23 회의에서 확정)

- `RescueApproachSettings.transit_speed` 3.0m/s·`transit_gain` 2.0: 바깥 경로 중간 경유점에서는 멈추지 않고 지나갑니다.
  사람 둘레 각도로 경유점을 이미 지났으면 다음으로 넘어갑니다(빠르면 회전 반경이 허용 반경보다 커서 맴돌았음).
  마지막 경유점·대기 위치는 기존 정밀 정지 설정을 씁니다.
- `ApproachSettings.max_yaw_torque` 10 → 25N·m, `max_yaw_speed` 0.8 → 1.5rad/s: A형 추진기 간격(1.05m)에 맞춤.
- `LaunchSettings.stop_*`: 발사 자리는 0.3m·15°·0.2초 유지로 멈춥니다. 발사대가 손을 향해 다시 겨눕니다.
- 발사 시나리오 견인 속도 상한 0.7m/s (기존 착용 시나리오는 0.4m/s 그대로).
- 발사 시나리오 견인 속도 이득 `LaunchSettings.tow_speed_gain` 200N/(m/s), 힘 상한 60N 그대로 (2026-11-25, 시험값):
  이전 60이면 힘이 최대 42N이라 사람이 0.23m/s로만 끌려왔습니다. 50m 잔잔한 물에서 견인 46 → 28초, 최대 장력 155 → 175N.
- 견인 끝 재접근 반경 0.8 → 0.45m (`tow_reapproach_margin`): 0.4~0.8m에 멈춘 배가 완료도 재접근도 못 하던 빈틈을 좁혔습니다.
- 측정 (잔잔한 물): 발사 시각 25.7~63.0초 → 12.5~26.4초, 착수 오차 0.04~0.05m 그대로.

## 상하 뒤바뀜 (2026-11-19, 전복 판정 대체)

- 전복 판정(Watchdog `CAPSIZE`, `config.Capsize`, `--failure-demo capsize`)을 없앴습니다. 기울거나 뒤집혀도 멈추지 않습니다.
- `Robot.inverted`: 몸체 위쪽의 세상 z 성분이 `Inversion.ENTER_UP_Z`(−0.2)보다 작으면 뒤집힘, `EXIT_UP_Z`(0.2)보다 크면 바로.
  `add_forces`가 매 스텝 `update_inversion`으로 갱신합니다.
- 뒤집히면 양면 워터젯을 가정해 노즐 자리의 몸체 z를 뒤집은 점(물속 쪽)에서 밀고, 좌우 추력을 바꿔
  조향 + = 세상 왼쪽을 유지합니다. `thrusts()`는 명령 기준 값 그대로입니다.
- 추력 차단 기준은 노즐이 아니라 흡입구입니다 (2026-11-24, 팀 제안). `Thruster.INTAKE_L_B/R_B` = 다리 바닥 아래 6cm,
  뒤집히면 갑판 쪽 6cm. 흡입구가 수면 위인 스텝에는 그쪽 추력이 0입니다(`Robot.intakes_submerged`, 이전 `nozzles_submerged`).
  추력 작용점은 노즐(`POS_L_B/R_B`) 그대로이고 질량·부력·충돌 형상은 바뀌지 않습니다(흘수 유지). 흡입구 저항·줄 걸림은 없습니다.
- 카메라(`Names.CAMERA_BOW`)는 회전 팔 몸체 `Names.CAMERA_ARM_BODY`(배의 자식, 몸체 x축 경첩 `CAMERA_ARM_JOINT`)에
  달려 있고 카메라 무게(0.6kg)도 이 팔 몸체에 있습니다. 배 몸체 질량은 카메라를 뺀 19.0kg이며
  배 + 팔(`body_subtreemass`, `subtree_com`)이 `Hull.MASS`·`Hull.COM`과 같습니다. 물은 `body_subtreemass`를 읽습니다.
- 뒤집히면 팔 모터가 돌림힘(최대 `CAMERA_ARM_MAX_TORQUE` 3N·m, 반작용은 배, `acc`로만)으로 약 1초 동안 반 바퀴 돌려
  카메라를 다시 위로 올리고 화면도 똑바로 섭니다. 반 바퀴면 전체 무게중심이 약 1cm 움직입니다.
  팔 각도는 qpos라 `mj_resetData`가 되돌리고, `Robot.reset_inversion()`은 판정만 초기화합니다(임무 reset에 포함).
- 배에 관절(팔 경첩)이 하나 늘어 qvel이 7칸입니다. 배 자유 관절은 여전히 앞 6칸(`Robot.qvel_adr`)입니다.
- 발사대·윈치는 뒤집힌 상태를 고려하지 않습니다 (뒤집힌 채 발사하면 환이 물속에서 나감).

## 추진기 100N·먼 거리 접근 (2026-11-19, 테스트값 — 11/23 회의에서 확정)

- `Thruster.MAX_FORWARD/MAX_REVERSE` 50/20 → 100/40N. A형 잔잔한 물 최고 4.9m/s(9.6노트). 기본 파도에서 최대 49° 기울고,
  125N 이상은 파도에서 뒤집힘. 물 모델에 고속 활주가 없어 10m/s(EMILY 약 20노트)급은 물 모델 보완 뒤 정함.
- `RescueApproach` 바깥 경로: 사람에게서 `route_radius + near_margin`(6.5m) 밖에서는 최대 `transit_speed` 4.5m/s
  (전진 힘 상한 = 추진기 2대 합, 속도 이득 300N/(m/s)), 안에서는 `near_speed` 1.2m/s.
  멀리서 들어오는 중에는 첫 경유점과 같은 방향이어도 지난 것으로 보지 않습니다.
- `view_launch` 기본 출발은 사람에게서 50m. 측정: 최고 4.0m/s, 22.2초에 발사, 착수 오차 0.05m.

## 하나개 해안 맵 시연 (2026-11-19)

- `CoastalMap`은 세계 조립 담당의 시각용 해안 맵이다. `Water`의 부력은 재사용하고, 넓은 수면 표시는
  맵이 그린다(`Water(surface_visual=False, wave_visual=True)`). 맵 geom은 `Groups.VISUAL`·비접촉만 사용한다.
- 파도가 켜져 있으면(`--waves`) 배 주변 50 m 출렁이는 수면은 `Water`가 높이맵으로 그린다 (2026-11-23).
  화면 루프에서 `Water.update_surface_visual()`을 불러야 움직이며(`run_sim`에 연결), 접촉이 없어 물리에는
  영향이 없다. 이때 맵은 평평한 바다 판·갯벌 윗면을 가장 낮은 파도 골 아래로 내려 파도 수면을 가리지 않는다
  (`CoastalMap(wave_amplitude=...)`). 파도가 없으면 맵의 평평한 바다 판만 보인다.
- 육지는 맵 동쪽 끝에 붙이고 수면 아래까지 내려 띄우지 않는다. 익수자는 해안에서 약 200m 서쪽,
  배는 해안 근처에서 익수자 쪽을 본다. 실측 좌표·밀물 수면 상승·배·육지 충돌은 후속 작업이다.
- 실행: `python -m sim.world.view_hanagae`. 조립 검사는 `tests/world/test_coast_map.py`.
- 전체 틀 실행은 `python -m sim.run_sim`이다. 배는 모래사장에서 시작하고, 출항 후 익수자
  수평 좌표를 GPS 목표로 자동 표기한 뒤 `PhaseManager`로 항해한다. 육지 충돌이 없어 대기 중
  배 자세는 시나리오가 붙잡는다. GPS 기기 입력·운반 연출은 후속이다.

## 최신 main 선체 통합 (2026-11-13)

- Hull·Thruster·Sensors 및 Robot의 기본 흘수 배치·노즐 수면 판정은 main을 유지합니다.
  수상 견인/구조 시연은 기본 합의 선미 연결점을 사용합니다.
- Robot은 main의 throttle/steer 호출과 기존 시연의 forward/steering 키워드를 모두 받습니다.
  유한한 명령은 CMD_RANGE로 포화하며 NaN/Inf는 거부합니다. 모델 ID 호환 별칭은 같은 객체를 가리킵니다.
- ApproachSettings는 19.6kg 선체 기준 시험값으로 조정합니다. 속도/위치/요 속도 이득은 60/30/12,
  합력 전진/후진 제한은 60/30N, 요 토크 제한은 6N·m입니다. 추력 포화 시 목표 요 토크를 먼저 보존합니다.
- 새 COM_x에 따른 부력 pitch 토크를 해석식 r×F로 검사합니다. 회전·정착 중 선체 원점의 작은 이동은
  물리적으로 가능하며, 추력의 순수 회전과 도착·속도·정지 유지를 별도로 검사합니다.
