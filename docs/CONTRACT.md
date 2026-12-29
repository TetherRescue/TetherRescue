# 🔒 계약 (CONTRACT)

노션 "06. 모듈 통합 규칙 (계약)"의 확정본입니다.

- 담당: 섹션마다 그 값에 걸린 담당자가 정하고 씁니다 (물·로봇 섹션: 동경·미현).
- 통합 충돌 확인: 가영 — 이름 겹침, 공통 값(timestep·그룹)이 모든 모듈과 맞는지.
- 바꿀 때는 PR에 가영 + 그 섹션 담당자를 태그합니다.

<!-- TODO(섹션 담당): 이름 · 좌표계 · 단위 · 물리량 소유권 · 외력 주입 · 전역 설정 · Geom 그룹 -->

## 튜브 정리 — 튜브 없는 배로만 구조 (2026-12-07, 동경)

12/07 팀 결정: 구명환(튜브)을 싣고 쏘는 배는 빼고, 사람이 배 손잡이를 잡아 끌려오는 구조 하나만 둔다.
아래 섹션 가운데 구명환·줄·발사·윈치·착용만 다루던 것은 지웠다 (예전 내용은 git 기록에).

- 배는 한 종류: U-Safe 크기 0.96 × 0.78 × 0.255m, 13.7kg (예전 이름 `no_tube`). 배 종류 선택(`TETHER_ROBOT`,
  `config.ROBOT_VARIANT`)과 튜브 배 치수는 없앴다. 치수는 `config._HULL_SIZE`.
- `config`에서 지운 것: `Lifebuoy`·`Tether`·`Winch`·`Launcher` 클래스, `Hull.PARTS["winch"]`(튜브 배에만 있었음),
  이름 `LIFEBUOY_GRIP_L/R_SITE`·`LIFEBUOY_FREE`·`LIFEBUOY_GEOM_PREFIX`·`LIFEBUOY_TOW_SITE`·`TETHER_TENDON`·
  `HUMAN_TOW_SITE`·`TEST_TOW_BODY`·`LAUNCHER_MOUNT_EQ`·`HUMAN_RING_WORN_EQ`.
- 이름 바뀜: `Names.HUMAN_RING_GRASP_EQ`(`human_ring_grasp`) → `Names.HUMAN_GRASP_EQ`(`human_grasp`).
- 손잡이 자리 변경 (`Hull.GRIP_POINT_B`, 같은 날 손잡이 작업): 아래 튜브 없는 배 구조 절.
- 12/09 지움 (미현, PR #56): `config.LifebuoyWater`와 물(`water.py`)의 구명환 저항 분기. 사람·구조 대상은 `RescueWater` 하나만 쓴다.
- 아직 남김: `Names.LIFEBUOY_BODY` — `sim/water/wind.py` 바람 계수 표와 world 시험의 "구명환 없음" 확인이 읽는다. 그쪽을 정리한 뒤 지운다.
  `Contacts.LIFEBUOY` 비트도 접촉 표 번호를 바꾸지 않으려고 그대로 둔다.
- 지운 코드: `lifebuoy`·`tether`·`rope_visual`·`wear`·`scenarios`·`launch_mission`·`rescue_mission`·`launcher`,
  `view_launch`·`view_tether`·`view_towing`·`view_grasp`·`view_wear`·`view_weather`. `Robot(winch=...)`도 없다.
- 구조 흐름은 `sim/world/hold_mission.py`의 `HoldMission` 하나 (하나개 `sortie`·월미도 `view_wolmido`·단독 `view_hold`).
- 잡기 `HumanGrasp(target_body=..., target_site=..., hand='left', settings=None, free_rotation=False)`:
  잡을 몸체와 잡는 점을 꼭 넘긴다 (구명환 기본값·`held=True` 없음). 속성 `ring_site`·`ring_body` → `target_site`·`target_body_id`.
- `RescueApproach(target_site=...)`: 다가갈 기준 site 를 꼭 넘긴다. 속성 `ring_site` → `target_site`.
- `Names.TOW_POINT_SITE`·`Hull.TOW_POINT_B`(홈 앞끝 가운데)는 줄 대신 선미 정렬 기준점으로 남긴다.
- 배 충돌 시연 `ContactDemo`는 `sim/world/contact.py`로 옮겼다 (`view_contact`·`test_contact`).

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
- 기본 조립 순서는 물 → 로봇 → 사람입니다 (구명환·줄은 2026-12-07 삭제). 이는 단계 담당의 스텝 순서와 별개입니다.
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
| 구명환 | `LIFEBUOY=4` | `BOAT\|HUMAN=3` | 배·사람 (2026-12-07 구명환 삭제, 다른 값이 안 바뀌게 비트만 남김) |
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

## 사람 설정 — 가영의 독립 구현용 초안 (팀 합의 전)

이 절은 위 문서의 확정 규칙과 구분되는 제안입니다. `human.py`에는 부위별 형상을 가진 사람 강체를 구현했습니다.
이름은 공유 예정이며 수치는 실측·문헌 근거 없이 단순 모델 구현을 시작하기 위해 정한 시험값입니다.
사람 강체의 크기·질량·자유낙하는 검사했으며, 실제 인체의 물리적 타당성은 아직 검증하지 않았습니다.
(줄 `tether.py` 설정은 2026-12-07 튜브 정리로 지웠습니다.)

| 구분 | 설정 | 초안과 의미 |
| --- | --- | --- |
| 사람 이름 | `Names.HUMAN_BODY/FREE/GEOM` | `human` / `human_free` / `human_geom` |
| 사람 형태 | `Human.SHAPE` | 기본 `humanoid`: mesh 몸통·타원형 머리·분절 팔다리·얼굴을 한 body에 고정 |
| 기존 상자 크기 | `Human.LENGTH/WIDTH/HEIGHT` | `Human(shape='box')`에서만 사용하는 1.7 × 0.4 × 0.2 m |
| 질량·무게중심 | `Human.MASS` | 총 70kg을 부위별 배분, 기본 모드의 무게중심·관성은 MuJoCo가 형상으로 계산 |
| 사람 로컬 축 | 구현 제안 | +x 머리 쪽, +y 왼쪽, +z 몸의 앞면. 초기 월드 자세는 미정 |

미확정 값은 `None`으로 유지합니다. 후속 구현에서 필요한 값은 명시적으로 검사하며,
0이나 False로 자동 해석하지 않습니다.

- `Human.TOW_POINT_B`: 이전 직접 연결 초안의 예약 항목으로 사용하지 않습니다.
- 사람의 부력·물 저항은 `Water(floating_bodies=[Names.HUMAN_BODY])`로 시험 적용하며, 물성·인계 방식은 미현과 확인.
- `Groups` 번호 및 `contype`·`conaffinity` 충돌 규칙 — 아래 'Geom 그룹·충돌' 절에서 정리했습니다.

기본 사람 구현은 자유 관절 하나와 단면 mesh 몸통·타원형 머리·분절 팔다리·손발·얼굴로 구성합니다.
각 geom의 질량은 `Human.MASS_FRACTIONS` 비율로 나누며 body에 질량을 중복 지정하지 않습니다.
관절이 없는 한 body의 형상이므로 팔다리는 서로 움직이지 않습니다.
기존 box 모드만 body에 질량·관성을 지정하고 `Human.COM`을 사용합니다.
`Human(position=(0, 0, 1))`의 기본 배치는 독립 시험용이며 실제 구조 장면의 배치 확정이 아닙니다.
사람 형상 geom은 `Groups.PHYSICS`와 `Contacts.HUMAN` 비트를 사용하며 접촉이 기본으로 켜져 있습니다.
얼굴·목 장식은 `Groups.VISUAL`이고 접촉이 꺼져 있습니다. `Human(ring_contact=False)`로 접촉만 끌 수 있습니다.
`bind()`는 몸체·자유 관절·geom의 ID를 저장하고, `add_forces()`는 현재 아무 외력도 추가하지 않습니다.
사람의 부력·저항은 Water에서 명시적으로 선택합니다.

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
- 구조 흐름: 잡기 구조(`HoldMission`, 2026-12-07부터. 그전에는 구명환 발사 `LaunchMission`)를 `view_wolmido.build_wolmido`가
  월미도 맵과 환경의 파도와 함께 조립한다. 구조 로봇은 해변 물가에서 출발, 사람(바다 한가운데 (−38, 4)m) 둘레를 돌아
  선미를 사람 쪽으로 두고 후진한다. 사람이 배 손잡이를 잡으면 해변 쪽으로
  사람이 서 있을 수 있는 얕은 물(사람 위치 물 깊이 `Wolmido.BEACH_TOW_END_DEPTH` 1.2m)까지 견인한다 (2026-11-29 팀 결정,
  "모래 위까지"가 아니라 얕은 물까지). 만조 33.6m·간조 16.7m이며 배는 사람보다 약 3m 해변 쪽(물 깊이 약 0.5m)에서 멈춘다.
  예전 최대 8m 상한은 동경 견인 수정(1d93103) 뒤 공용 Watchdog 견인 제한 100초 안에 들어와 지웠다.
- 결과(구명환 발사 방식 때 기록, 2026-11-29, 물 깊이 기준 견인): `calm` 견인 79초·완료 98.5초, `waves` 견인 86초·완료 110.2초, `low_tide` 견인 43초·완료 57.7초.
- 결과(2026-11-19): `calm` 발사 49.2초·완료 85.3초, `waves` 발사 49.0초·완료 94.6초, `low_tide` 발사 29.1초·완료 64.8초.
  착수 잡는 점–손 거리 0.05m(파도 0.21m), 사람 진행 약 6.1m. 이전의 '끌고 가서 줄 풀기' 방식(`wolmido_mission.py`)은 삭제.
- 해류 값·모양은 태수 담당(2026-12-10), 힘은 물 모듈 안에서 들어가므로
  `Owner.CURRENT` 값은 `Owner.WATER` 그대로입니다 (바람 `Owner.WIND`과 같은 방식).
- 해류 모델(2026-12-21, 태수): `sim/water/current.py`, 설정 `config.CurrentParams` (기본 켬. 기본 해류 0·바람 0 이면 해류 0 → 예전 결과 그대로).
  바람을 붙이는 곳(run_sim 맵 설정 창, results_dashboard 시나리오)에서 해류도 같이 붙습니다.
  해류 = 기본 해류(시나리오별 `RunSpec.current`·`current_dir`, 0~1 m/s) + 바람이 만든 흐름(바람 × 0.02 를 오른쪽 20° 돌린 목표를
  τ 3600 s 로 따라감). 전 영역 같은 값이며 `Current.get_current(position, t)` 로만 조회합니다.
  배는 물 저항을 (배 속도 − 해류)로 받는 동역학 방식만 씁니다. 조난자는 물 저항 기준 속도가 해류 + 바람 × 0.02 이고,
  해류를 켜면 사람 몸의 바람 힘(`wind.WINDAGE`)은 빼며 발버둥 제자리 유지 기준점이 같은 속도로 흘러갑니다.

## 사람 자세추정 17점 표시점 (2026-12-04, 태수)

자세추정 학습(익수자/일반인 구별, 동경)용으로 사람마다 COCO 17점 site를 둔다. 코드는 `sim/world/keypoints.py`.

- 이름: `{사람 이름}_kp_{COCO 점 이름}`. 익수자는 `human_kp_left_wrist`, 물놀이 사람은 `hanagae_bather_3_kp_nose` 식이다.
- 순서는 `keypoints.NAMES`(COCO 표준), 뼈대 연결은 `keypoints.SKELETON`. 왼·오른은 사람 자신 기준 (몸 좌표 +y = 왼쪽).
- 사이트 그룹 5 (`keypoints.SITE_GROUP`): 뷰어·카메라 기본 설정에서 안 보인다. 학습 영상에 점이 찍히면 안 되므로 이 그룹을 바꾸지 않는다.
- 물리 관절이 아니다. 질량·접촉이 없어 사람 질량·부력·잡기에 영향이 없다. humanoid 형상에만 있고 box 형상에는 없다.
- 발버둥(`Struggle`) 중 팔다리 12점은 `Struggle.sync_keypoints`가 그려지는 팔다리 관절 자리로 `model.site_pos`를 옮긴다.
  그래서 월드 좌표는 `data.site_xpos` 대신 `keypoints.all_world_points(world)`로 읽는다 (옮긴 값을 바로 반영).
- 2026-12-07부터 점은 **보이는 몸(MakeHuman)** 자리다 (아래 절). 발버둥 없는 `Human`만 예전 형상(`keypoints.rest_points_b`) 자리.

## 사람 겉모습: MakeHuman 몸 (2026-12-07, 태수)

모든 사람(익수자·물놀이 사람·항로 수영자·해변 발견자)을 MakeHuman 몸 메시(MuJoCo skin)로 그린다. 코드는 `sim/world/mh_body.py`.

- 자료: `sim/world/assets/makehuman_bodies.npz` (MakeHuman 1.x 기본 몸·뼈 가중치·성별/체형 모양, 자산 라이선스 CC0).
  `tools/makehuman/convert.py`가 만든다 (만드는 법은 그 파일 맨 위). 몸 6종(남·여 × 보통·통통·마름), 해상도 2종
  (`high` 약 2,800 꼭짓점 = 익수자, `low` 약 1,400 = 나머지).
- 화면 전용이다. 질량·접촉이 없고, 익수자 물리 형상(부력·접촉·손 잡기 점)은 `config.Human` 그대로다.
  익수자는 물리 형상을 화면에서 숨기고(`geom_rgba` 알파 0) skin 만 보인다. 부력은 PHYSICS 그룹만 보므로 영향 없다.
- 뼈대: 몸통 + 팔다리 8토막(`bathers.SEGMENTS`). 몸통 뼈 = 몸 원점, 팔다리 뼈 원점 = 어깨·팔꿈치·엉덩이·무릎.
  관절 자리는 MakeHuman 비율이고, 키와 머리끝 높이는 예전 형상과 같다. 쉬는 자세의 팔다리 방향도 예전과 같다.
  익수자 팔다리 뼈는 사람 몸체에 관절 없이 붙인 화면 전용 몸체 `human_skin_{토막}`(geom·질량·자유도 없음)이고
  `Struggle.sync_skin`이 `model.body_pos·body_quat`를 옮긴다 (1/30초마다, 화면 그릴 때도).
- skin 이름 `{사람}_skin_{부위}_{번호}`, 부위 = head·torso·arm_l·arm_r·hand_l·hand_r·leg_l·leg_r.
  구분 영상에서 skin 화소는 (skin 번호, `mjOBJ_SKIN`)이다. 사람 카메라 정답 검출(`TruthPersonDetector`)과
  앞 카메라 박스는 익수자 skin 을 이 이름으로 찾는다.
- 하나개 사람 약 25명 skin 을 그리는 데 걸리는 시간은 CPU 렌더링(llvmpipe)에서 화면 한 번에 수 ms~십수 ms 늘어난다.

## 튜브 없는 배 구조: 사람이 배를 직접 잡음 (2026-12-04 태수 · 2026-12-07 동경 손잡이 작업)

하나개·월미도(`run_sim`)·단독 시연(`view_hold`)의 구조는 `sim/world/hold_mission.py`의 `HoldMission`이 맡는다.

- 흐름: 접근(`RescueApproach`: 바깥 경로 → 선미 정렬 → 저속 후진) → 사람이 배를 본 채 헤엄쳐 홈 안으로 들어와
  손잡이를 잡음 → 배 쪽으로 엎드린 자세(킥판 자세)로 견인 → 완료. 겉모습: step·readings·failed·failure·arrived·stage·settings·controller·approach·watchdog·
  display_data, `request_inference`·`receive_inference`. `rope`는 `None`.
- 손잡이 site `boat_grip` (2026-12-07): 홈 앞끝 벽에서 7cm 튀어나온 가운데, 선체 높이 가운데 = 배 몸체 (0, 0, 0)
  (`Hull.GRIP_POINT_B`, 예전 홈 입구·바닥 위 3cm). 배 무게중심(x 0.07) 가까이라 사람이 배를 비트는 힘이 작다.
  `Robot`이 만들고 `BoatHandle`은 확인만 한다.
- 조립 부품 `hold_parts()` = `[BoatHandle, HumanGrasp, HoldGrip]` (`HoldGrip`은 2026-12-07 추가, 목록 끝이라 `kit[1]`로
  grasp 를 꺼내는 곳은 그대로). `HoldGrip.bind`는 사람 손 잡기 site 만 두 손을 앞으로 뻗어 모아 쥐는 자리
  `HOLD_GRIP_B = (0.75, 0, 0.45)` (사람 몸 좌표, +x 머리·+z 얼굴 쪽)로 옮긴다. 배 쪽 `boat_grip` 은 손잡이 자리 그대로.
  그려지는 두 손은 가영 님 팔 작업으로 이 점에 모인다.
- 접근 기준점은 손잡이가 아니라 홈 입구 가운데 (`entrance_point_b()`, `HandleApproach.use_entrance`).
- 잡기 (`HoldMission.in_slot`): 사람 잡는 점이 홈 안(배 좌표 x 가 입구 − 0.05 ~ 손잡이 + 0.05, |y| ≤ 0.15)이고
  손잡이에서 `grab_reach` 0.15m 안, 상대 속도 0.25m/s 이하. 사람은 발버둥(`Struggle`)으로 헤엄쳐 들어와 잡는다.
  몸통은 홈에 있고 손끝만 손잡이를 지나쳤으면(`past_handle`) 팔을 굽힌 것으로 보고 `bent_arm_reach` 0.35m 안에서도 잡는다 (2026-12-11 동경).
  거리만 보면 뱃머리 쪽에서 선체 너머로 잡았다. 끌어 들이기(`pull_seconds`)는 뺐다 (값 0 고정, `test_hold_arms`가 읽음).
- 잡은 뒤 자세 `HoldSettings.after_grab` → `Struggle.after_grab` (선택지 `Struggle.AFTER_GRAB`, 가영 님). 사람은 뒤로
  돌지 않고 배를 본 채 잡는다. 기본 `prone` (가영 님 `Struggle`): 잡은 뒤에도 배를 보며 60° 엎드린 자세(킥판 잡은 자세,
  머리가 배 쪽, 얼굴은 앞·아래, 머리는 물 밖). 측정 (2026-12-07 동경, MakeHuman 몸체 반영 후, 잔잔한 물, 견인 목표
  1.2m/s, `prone`은 출발 6곳, `free`는 3곳):

  | `after_grab` | 견인 속도 | 견인 중 배 기울기 | 최대 | 사람 |
  | --- | --- | --- | --- | --- |
  | `stand` (12-04 구조) | 0 m/s | 41° | 47° | 선 몸이 홈 안에서 배를 들어 올림 |
  | `free` | 0.98~0.99 m/s | 13° | 13° | 배를 봄, 머리 중심 수면 위 최저 약 0.1m |
  | **`prone` 60° (기본)** | **1.00 m/s** | **6°** | 9° | 배를 봄, 머리 중심 수면 위 0.32m, 몸 수평에서 38° |

  엎드린 각 30° 0.87m/s(머리 0.27m) / 50° 0.98 / 70° 1.02. 기본 파도에서 배 기울기 15~16°, 머리 최저 0.16m.
  잡는 점을 (0.55, 0, 0.55)로 더 가까이 두면 잡기 전 머리가 선체에 닿아 `CONTROL_ERROR`.
  가영 님 방식(입구에서 머리 위 (1.05, 0, 0.3)로 잡고 2초 끌어 들이기)은 머리 0.104m·배 12°였다.
  `supine`(머리 위로 잡고 굴러 눕기)은 홈 안까지 헤엄쳐 들어오면 머리가 홈 안쪽 아치에 걸려 잡기 전에 `CONTROL_ERROR`
  → 잡기 구조 선택지에서 뺐다 (`Struggle`의 supine 동작은 남아 있음, 결과 대시보드는 예전 파일 읽기용으로만 받음).
- 잡기 대기: 손 ↔ 잡는 점이 `freeze_range`(2.5m) 안이면 멈출 자리를 고정하고, 정착 범위를 넓혀 위치·방향을 붙잡는다
  (2026-12-07: 접근 모드는 선미를 목표 쪽으로 돌려 고정한 자리 가까이서 배가 13°/s 로 돌았다). 선미 정렬 중 지름길로
  잡기 대기에 들어가는 것은 배 방향 오차 25° 안일 때만. 자리를 고정한 동안(사람이 홈 안으로 헤엄쳐 들어오는 중)
  선체 ↔ 사람 간격 하한은 `wait_clearance` 0.001m (닿을 때만 멈춤, 월미도 파도에서 잡기 직전 0.005m까지 줄어듦).
  사람 잡는 점이 홈 통로(선미 뒤 0.6m ~ 손잡이, 좌우 0.3m, `in_slot_corridor`) 안이면 닿아도 멈추지 않는다 (2026-12-09).
- 파도 대응 (2026-12-09): 잡기 상대 속도·회전 속도 상한 `grab_relative_speed` 0.7m/s·`grab_relative_angular_speed`
  1.5rad/s (예전 0.25·0.5). 파도에 배가 출렁여 손이 손잡이 앞에 와도 못 잡고 홈에 닿아 멈추던 문제. 빈 바다 파도 0.2m,
  월미도 파도 0.3m 완료 (예전 실패). 파도 0.5m는 잡기까지는 되지만 워터젯 추력 지연(아래) 뒤로 견인 완료 판정이
  나지 않음 (빈 바다 TIMEOUT, 월미도 TOW 시간 초과) → 큰 파도 완료 판정·잡기 상태 작업에서 다룰 예정. → (15, 3) 출발 `CONTROL_ERROR` 해결 (6곳 출발 모두 잡음).
- 잡기는 `hold_grasp()` = `HumanGrasp(target_body=Names.BOAT_BODY, target_site='boat_grip', free_rotation=True)`.
  `free_rotation`은 weld 고정점을 잡는 점으로 두고 torque scale 0 → 한 점만 손에 묶이고 서로 돌 수 있다.
- 견인 힘: 추진기 둘 다(156N), 속도 이득 600. `tension` 값은 잡기 제약의 수평 힘이다. 선체 ↔ 사람 간격 하한 0.03m.
- 견인·완료 판정 설정 `RescueMissionSettings`는 `hold_mission.py`에 있다 (옛 `rescue_mission.py`에서 옮김).

## 사람 외형 개선 (2026-11-13)

몸통은 어깨·허리·골반 단면으로 만든 mesh, 머리는 타원체를 사용합니다.
팔다리는 팔꿈치·무릎에서 나누고 손발과 피부·상의·바지·신발 색을 구분합니다.
얼굴·목 장식은 질량 0이며, 팔·다리 분절에 기존 부위 질량을 분배해 총 70kg을 유지합니다.
형상에서 계산하는 COM·관성은 변경됩니다. 고정 팔 모드의 사람 자유도는 여전히 6이며 관절 운동은 없습니다.
(구명환과의 비침투·견인 통합 검사는 2026-12-07 구명환과 함께 삭제.)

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
  재현하지 않습니다. 물속 자세는 강체 회전 결과입니다.
- 수면 표시는 선택적 반투명 평면이고 접촉력이 없습니다. 이번 검증 범위는 잔잔한 물입니다.
  (이후 추가) 파도가 있으면 배 주변 50 m 격자 메시가 파도 높이를 따라 출렁입니다
  (2026-11-23, 화면 전용·접촉 없음, 2026-12-15 `sim/water/surface_mesh.py`로 분리).
  파도 물 입자 속도는 `water.wave_orbital_velocity`로 계산해 물 저항·활주 양력·바닥 마찰에 반영합니다
  (2026-12-10, `WaterParams.WAVE_ORBITAL_FLOW = True`).
- 검증: 해석적 box 부력·흘수, 물 밖 외력 0, 중력 override, 실제 roll/pitch 복원,
  해류 상대 저항·방향 변환·에너지 소산, 부피 합집합·자세 독립성, 사람 정지 부유 (로프 수상 견인 시험은 2026-12-07 삭제).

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
- PhaseManager 단독은 배의 위치·방향 제어를 담당합니다. 사람 접근과 잡기·견인 전환은
  아래 RescueApproach·HoldMission에서 이를 조합합니다. 실제 접촉 판정은 후속 작업이며 전체 시나리오 Watchdog는 아래 절에서 적용합니다.

## 사람 쪽 기준점 접근 (2026-11-13, 2026-12-07 구명환 → 기준 site)

- `RescueApproach`는 기존 PhaseManager를 사용하며 TRANSIT → ALIGN_STERN → BACK_IN → READY를 관리합니다.
  물리 스텝은 PhaseManager.step에서 한 번만 실행합니다. 사람·배 위치를 직접 보정하거나 리셋하지 않습니다.
- 목표는 `RescueApproach(target_site=...)`로 넘긴 site(잡기 구조는 사람 손, `view_rescue`는 사람 옆 기준점)의
  현재 월드 xy와 지정한 견인 방향입니다 (2026-12-07 전에는 구명환 `lifebuoy_tow_point`).
  선미 site의 무게중심 기준 오프셋과 현재 roll/pitch를 반영해 배 무게중심의 목표를 계산합니다.
  큰 기울기·전복 상황에서의 연결은 이번 범위에 포함하지 않습니다.
- 현재 형상의 시험용 원호 경유점(반지름 4.5m, 최대 각 간격 30도)을 따라 이동하고,
  선미 간격 3m에서 최종 방향을 정렬한 뒤 최대 목표 속도 0.2m/s로 후진 접근합니다.
  초기 배 무게중심과 기준 site 거리는 경로 반지름 이상이어야 합니다.
- READY에는 PhaseManager의 도착 조건, 실제 3D site 간격 1.6m±0.15m(A형: 다리 끝에서 0.7m),
  site 상대속도 0.06m/s 이하가 필요합니다. 추가로 1초 동안 조건을 유지합니다.
  조건이 깨지면 BACK_IN으로 돌아가며, 대기 중에도 작은 위치·속도 보정을 계속합니다.
- 배 충돌 형상(`Robot.collision_geom_ids`)과 사람의 모든 geom 사이 거리를 제어 주기로 검사합니다.
  0.1m(잡기 구조는 0.03m)보다 작으면 추진 명령을 0으로 바꾸고 오류로 시험을 중단합니다.
  접촉 반응·연속 충돌 검출을 대신하는 기능은 아닙니다.
- `view_rescue`는 접근만 보여 주는 시연입니다 (부력·물 저항이 켜진 잔잔한 물, 사람 옆 기준점 `HandoffPoint`).
  READY 뒤 5초 대기 유지, 정면·반대편 출발·다른 견인 방향의 최소 형상 간격을 검사합니다.
  사람 운동이 독립 부유 계산과 일치하는지도 확인합니다.
- 월드가 초기 출발 배치로 리셋되면 경로·준비 판정을 초기화합니다.
  임의의 근접 위치에서 새 경로를 계획하는 기능은 아직 없습니다.
- 잡기·견인 전환·Watchdog는 `HoldMission`(위 튜브 없는 배 구조 절)에서 시험합니다.

## 실패 감지와 중단 (2026-11-13)

- `MissionWatchdog`는 전체 구조 임무(2026-12-07부터 `HoldMission`, 그전 `RescueMission`)에 기본 적용하며 추론 응답의 wall-clock 지연은 감시하지 않습니다.
  그 지연은 별도 `InferenceWatchdog`가 감시합니다.
  WatchdogSettings의 시험 기본값은 접근 150초·연결 5초·견인 100초·전체 240초입니다.
  시간은 `data.time` 기준입니다. 완료 후에는 전체 제한을 적용하지 않지만 수치·경고 검사는 계속합니다.
  전복 판정(`CAPSIZE`, roll/pitch 제한, `config.Capsize`)은 2026-11-19 동경 결정으로 없앴습니다.
- 단계 변경 시 단계 제한 시각은 갱신하지만 전체 제한 시작 시각은 유지합니다.
  실패 기록은 코드·원래 단계·발생 시각·메시지이며 최초 기록을 명시적 reset 전까지 유지합니다.
- 미분 상태·힘·파생 위치 등에 NaN/무한대, 잘못된 선체 quaternion, MuJoCo warning,
  시각 역행 또는 제한 시간 초과를 검사합니다. 선체 quaternion은 mj_forward 전에 qpos에서 확인합니다.
  정상 초기 배치로의 mj_resetData는 건강한 실행에서 기존처럼 감지해 제어·감시 시계를 초기화합니다.
- HoldMission.step은 물리 실행 전후 검사합니다. 실패 시 FAILED로 전환하고 Robot 명령을 0으로,
  ForceAccumulator.reset/apply로 외력을 0으로 만듭니다. 이후 step은 False이며 추가 물리를 진행하지 않습니다.
  잡기를 자동 해제하거나 실제 qpos/qvel을 초기화하지 않습니다. 기존 RuntimeError도 CONTROL_ERROR로 기록합니다.
- 견인 중 손 놓침(2026-12-10 가영): 견인 중 잡기 힘(`grip_force`, 수평)이 `HoldSettings.grip_break_force`(250 N)를
  `grip_break_seconds`(0.5초) 넘게 받거나, 시험·시연에서 `request_grip_loss(after)`로 강제하면 사람이 손을 놓습니다.
  이건 실패가 아니라 복구 동작입니다: 손이 `freeze_range` 안이면 GRAB, 멀면 APPROACH부터 다시 하고,
  놓친 뒤 `regrab_delay`(3초)가 지나야 다시 잡습니다. 견인 목표·진행 기준점·`grab_time`(처음 잡은 시각)은 그대로입니다.
  놓친 횟수가 `max_regrabs`(3)를 넘으면 `GRIP_LOST`로 멈추며, 시간 초과처럼 그 시점 자세를 표시합니다.
  기록: `grip_losses`(시각·이유 force/forced/released·힘·진행 거리), `regrab_times`, readings의 `grip_losses`(횟수).
  기본값에서는 측정한 견인(잔잔한 물 최대 140 N, 기본 파도 최대 229 N 순간)에서 놓치지 않습니다 [시험값].
- GUI(`view_hold`)는 `HoldMission.display_data`(별도 MjData)에 정상 상태를 복사해 표시합니다. 수치 실패는 마지막 유효 자세를 표시하고,
  시간 초과처럼 자세가 유효한 실패는 그 시점 자세를 표시합니다. 실패 후 HUD 수치는 마지막 정상 기록이며
  중단 코드·원래 단계·발생 시각을 함께 표시합니다. 실제 오류 상태는 원인 확인을 위해 유지합니다.
- FAILED는 mj_resetData만으로 해제되지 않습니다. mj_resetData 후 mission.reset을 명시적으로 호출해야 합니다.
  이때 실패·단계 시계·경로를 함께 복원합니다.
- `view_hold --headless`는 실패 코드·단계·시각·메시지를 출력하고 종료 코드 1을 반환합니다.
  --failure-demo timeout/nonfinite/warning/inference는 명시적 오류 주입 시험입니다.
  --failure-demo grip은 견인 5초 뒤 손 놓침 → 다시 잡기 시연입니다 (멈추지 않음).
  접근만 하는 `view_rescue`에는 이 Watchdog를 적용하지 않습니다.
- `InferenceWatchdog`는 추론 요청 시각과 응답 시각의 실제 시간 차이를 봅니다. 기본 제한은 0.5초인 시연값이며
  대기 중인 요청이 없으면 시계를 읽지 않습니다.
  제한 시간에 도달하거나 응답이 더 늦으면 `INFERENCE_TIMEOUT`으로 고정하고 추진 명령을 (0, 0)으로 둡니다.
  이미 기다리는 요청이 있으면 재요청은 최초 시각을 유지합니다. 요청 없는 응답은 오류입니다.
  HoldMission.step은 물리 진행 전에 이를 검사하고, 실패 시 기존 중단과 같이 외력을 0으로 만든 뒤
  물리를 더 진행하지 않습니다. 잡기를 풀거나 다른 복구 동작을 하지 않습니다.
  실패 시각의 임무 기록은 data.time이고, 감시 객체 자신의 기록은 실제 시각입니다.
  reset은 추론 대기와 안전 모드를 함께 해제합니다.
- 검증: 단계·전체 제한 시계, 크게 기울거나 뒤집힌 자세에서도 멈추지 않음(전복 판정 없음),
  NaN/무한대·무효 quaternion, 전후 검사, MuJoCo 경고, 실패 후 시간·자세 동결과 외력/명령 0,
  유효한 실패 렌더 데이터, 명시적 재시작, CLI 비정상 종료, 정상 전체 구조 시나리오 회귀를 포함합니다.

## 시연과 시험 장면의 분리

- 배 충돌 시연 장면 `ContactDemo`는 `sim/world/contact.py`에 둡니다. `view_contact.py`는 CLI와 표시를 담당하고
  테스트는 그 장면을 직접 사용합니다 (잡기·착용 장면 `scenarios.py`·`view_grasp`·`view_wear`는 2026-12-07 삭제).
- `world.advance_world(world)`는 forward → acc.reset → 각 part.add_forces → acc.apply → step → forward를 실행합니다.
  제어 갱신·반복 리셋은 호출 측의 책임입니다. 기존 PhaseManager/Watchdog의 단계별 검사 순서는 유지합니다.

## A형 선체 (2026-11-19)

- `Hull.SHAPE = "a_frame"`: 감싸는 상자 1.5 × 1.2 × 0.2m에서 선미 홈 0.9 × 0.9m와 뱃머리 양옆을 뺀 모양.
  다리 폭 0.15m, 뱃머리 x 0.45~0.75m에서 반폭 0.6 → 0.2m. 모양 판정은 `config.hull_contains` 한 곳.
- `Hull.WATERPLANE_AREA`(0.87m²)·`WATERPLANE_CENTER_X`·`WATERPLANE_INERTIA`를 모양에서 계산하며,
  흘수(`Expect.DRAFT` ≈ 0.022m)·heave 세기·복원력은 L·B 대신 이 값을 씁니다. 상자면 예전 식과 같습니다.
- `Robot`은 `hull` geom을 투명·접촉 없음(VISUAL 그룹)의 부력 기준 상자로 두고, 실제 충돌 형상
  `hull_leg_l/r`·`hull_bridge`·`hull_bow`를 PHYSICS 그룹·`Contacts.BOAT`로 만듭니다.
- 껍데기 무게중심은 모양 중심(x ≈ +0.19m)이며, 부품 배치로 배 무게중심도 x ≈ +0.19m에 맞춰 수평으로 뜹니다.
- 줄 묶는 점 `Hull.TOW_POINT_B = (0.15, 0, 0.1)` = 홈 앞끝 가운데. 추진기 y ±0.525m(다리 가운데).

## U-Safe 선체 (2026-11-30)

- 기술은 EMILY, 모양·크기는 U-Safe(말발굽 무인 구명 부이, 공식 960 × 780 × 255mm·13.7kg·15km/h)를 따릅니다.
  `Hull.SHAPE = "u_safe"`(말발굽)이 기본이고 `"a_frame"`·`"box"`도 남아 있습니다 (예전 치수 기준 코드라 지금 크기에선 시험용).
- 배는 한 종류 (2026-12-07 튜브 정리, 예전 `no_tube`): 0.96 × 0.78 × 0.255m (U-Safe 그대로), 홈 폭 0.50·깊이 0.55m,
  다리 폭 0.14m, 13.7kg, 흘수 0.033m, 잔잔한 물 최고 속도 4.23m/s (15.2km/h). 치수는 `config._HULL_SIZE`.
  구조 방식은 사람이 선미 손잡이를 직접 잡음 (`HoldMission`). 예전 `tube` 배(1.15 × 1.16 × 0.19m, 구명환 발사)와
  환경변수 `TETHER_ROBOT`은 지웠습니다.

- 외곽은 `config.hull_u_pairs()` 한 곳(바깥 반타원 아치 + 안쪽 반타원, 아치 `Hull.U_ARCH_SAMPLES`=25점 꺾은선).
  물 `config.hull_contains`는 그 다각형, 로봇 충돌 형상은 곧은 다리 상자 `hull_leg_l/r` + 볼록 기둥 `hull_arch_00`~`25`
  (투명, PHYSICS·`Contacts.BOAT`), 겉모습은 `sim/robot/hull_visual.py`(VISUAL, 충돌·질량 없음)입니다.
- `WATERPLANE_AREA`·`WATERPLANE_CENTER_X`는 물 부분 복셀과 같은 방식(`config.hull_cell_cover`: `VOXEL_RES` 칸마다
  `WaterParams.VOXEL_COVER_SUBSAMPLES`² 점으로 덮는 비율)으로 셉니다 (`config._waterplane(cells=...)`)
  → 물 부력이 실제로 보는 넓이와 `Expect.DRAFT`가 같고, 실제 모양 넓이·중심과도 0.1%·1 mm 안입니다 (2026-12-01).
  전에는 칸 중심만 봐서 다리(0.14 m)가 칸(0.0975 m)과 안 맞아 넓이 −6%, 부력 중심 +25 mm 였습니다.
- 배터리 x 를 무게중심 = 부력 중심이 되게 맞춥니다 (`Hull.BATTERY_X` 0.223m). 소나는 팀 결정(11/27)으로 무게 0, 자리만.
- 손잡이 점 (2026-12-04 동경): `Names.BOAT_GRIP_SITE`(`boat_grip`)를 `Robot`이 `Hull.GRIP_POINT_B`에 만듭니다.
  질량·접촉 없는 점입니다. 2026-12-07부터 홈 앞끝 가운데·선체 높이 가운데 (0, 0, 0) (그전 선미 홈 입구·바닥 위 3cm,
  위 튜브 없는 배 구조 절). `hold_mission.BoatHandle`은 site 를 만들지 않고 확인만 합니다 (같은 이름을 또 만들면 MuJoCo 이름 중복 오류).
- 자리: 선미 정렬 기준점 `TOW_POINT_B` = 홈 앞끝 가운데 **높이 가운데(z 0)**, 추진기 = 선미 5cm 앞·다리 가운데·바닥,
  흡입구 = 선미 0.30m 앞·바닥 아래 6cm, 카메라 = 앞 아치 윗면 위 7cm.
- 추진기 `MAX_FORWARD/MAX_REVERSE` 100/40 → 78/31.2N (U-Safe 15km/h). 기본 파도 앞뒤·옆에서도 뒤집히지 않고
  잔잔한 물 이상으로 나아감 (4.77~5.44m/s, 최대 피치 9~15°·롤 5~13°).

## 접근 빠르게·견인 안전 속도 (2026-11-19, 실험값 — 11/23 회의에서 확정)

- `RescueApproachSettings.transit_speed` 3.0m/s·`transit_gain` 2.0: 바깥 경로 중간 경유점에서는 멈추지 않고 지나갑니다.
  사람 둘레 각도로 경유점을 이미 지났으면 다음으로 넘어갑니다(빠르면 회전 반경이 허용 반경보다 커서 맴돌았음).
  마지막 경유점·대기 위치는 기존 정밀 정지 설정을 씁니다.
- `ApproachSettings.max_yaw_torque` 10 → 25N·m, `max_yaw_speed` 0.8 → 1.5rad/s: A형 추진기 간격(1.05m)에 맞춤.
- 발사 구조(`LaunchSettings`)의 정지·견인 속도 값은 2026-12-07 발사 구조와 함께 지웠습니다. 잡기 구조 견인은 위 튜브 없는 배 구조 절.

## 상하 뒤바뀜 (2026-11-19, 전복 판정 대체)

- 전복 판정(Watchdog `CAPSIZE`, `config.Capsize`, `--failure-demo capsize`)을 없앴습니다. 기울거나 뒤집혀도 멈추지 않습니다.
- `Robot.inverted`: 몸체 위쪽의 세상 z 성분이 `Inversion.ENTER_UP_Z`(−0.2)보다 작으면 뒤집힘, `EXIT_UP_Z`(0.2)보다 크면 바로.
  `add_forces`가 매 스텝 `update_inversion`으로 갱신합니다.
- 뒤집히면 양면 워터젯을 가정해 노즐 자리의 몸체 z를 뒤집은 점(물속 쪽)에서 밀고, 좌우 추력을 바꿔
  조향 + = 세상 왼쪽을 유지합니다. `thrusts()`는 명령 기준 값 그대로입니다.
- 추력 차단 기준은 노즐이 아니라 흡입구입니다 (2026-11-24, 팀 제안). `Thruster.INTAKE_L_B/R_B` = 다리 바닥 아래 6cm,
  뒤집히면 갑판 쪽 6cm. 흡입구가 수면 위인지는 `Robot.intakes_submerged`(이전 `nozzles_submerged`)로 봅니다.
- 워터젯 추력 지연 (2026-12-09 동경): 켜고 끄기 대신 1차 지연입니다 (`Robot.actual_thrusts`). 흡입구가 물 밖이면
  빨려 든 공기가 임펠러에 닿으며 약 0.04s에 걸쳐 줄고, 다시 잠기면 공기를 밀어내며 약 0.15s에 걸쳐 돌아오고, 명령 변화는 약 0.07s
  늦게 따라갑니다. 시간 상수는 `config.Thruster.JET_*` 치수(노즐 40mm·관 56mm×0.4m·임펠러 52mm, 가정값)로
  `config._jet_time_constants()`가 계산합니다. 첫 스텝·리셋(시간이 되돌아가거나 0.05s 넘게 건너뜀)은 지연 없이 맞춥니다.
  추력 작용점은 노즐(`POS_L_B/R_B`) 그대로이고 질량·부력·충돌 형상은 바뀌지 않습니다(흘수 유지). 흡입구 저항·줄 걸림은 없습니다.
- 카메라(`Names.CAMERA_BOW`)는 회전 팔 몸체 `Names.CAMERA_ARM_BODY`(배의 자식, 몸체 x축 경첩 `CAMERA_ARM_JOINT`)에
  달려 있고 카메라 무게(0.6kg)도 이 팔 몸체에 있습니다. 배 몸체 질량은 카메라를 뺀 19.0kg이며
  배 + 팔(`body_subtreemass`, `subtree_com`)이 `Hull.MASS`·`Hull.COM`과 같습니다. 물은 `body_subtreemass`를 읽습니다.
- 뒤집히면 팔 모터가 돌림힘(최대 `CAMERA_ARM_MAX_TORQUE` 3N·m, 반작용은 배, `acc`로만)으로 약 1초 동안 반 바퀴 돌려
  카메라를 다시 위로 올리고 화면도 똑바로 섭니다. 반 바퀴면 전체 무게중심이 약 1cm 움직입니다.
  팔 각도는 qpos라 `mj_resetData`가 되돌리고, `Robot.reset_inversion()`은 판정만 초기화합니다(임무 reset에 포함).
- 배에 관절(팔 경첩)이 하나 늘어 qvel이 7칸입니다. 배 자유 관절은 여전히 앞 6칸(`Robot.qvel_adr`)입니다.

## 추진기 100N·먼 거리 접근 (2026-11-19, 테스트값 — 11/23 회의에서 확정)

- `Thruster.MAX_FORWARD/MAX_REVERSE` 50/20 → 100/40N. A형 잔잔한 물 최고 4.9m/s(9.6노트). 기본 파도에서 최대 49° 기울고,
  125N 이상은 파도에서 뒤집힘. 물 모델에 고속 활주가 없어 10m/s(EMILY 약 20노트)급은 물 모델 보완 뒤 정함.
- `RescueApproach` 바깥 경로: 사람에게서 `route_radius + near_margin`(6.5m) 밖에서는 최대 `transit_speed` 4.5m/s
  (전진 힘 상한 = 추진기 2대 합, 속도 이득 300N/(m/s)), 안에서는 `near_speed` 1.2m/s.
  멀리서 들어오는 중에는 첫 경유점과 같은 방향이어도 지난 것으로 보지 않습니다.
- `view_hold` 기본 출발은 사람에게서 50m (예전 `view_launch` 측정: 최고 4.0m/s).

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
  GPS를 목표로 `PhaseManager`가 항해한다. 육지 충돌이 없어 대기 중
  배 자세는 시나리오가 붙잡는다. GPS 기기 입력·운반 연출은 후속이다.
- 익수자 GPS는 `RescueSortie.set_gps(x, y)`로 넣는다 (월드 좌표 [m], +x 해안·+y 북, 2026-12-24).
  항해를 시작하기 전(`can_set_gps`)까지 다시 넣을 수 있고, 그 뒤에는 `RuntimeError`, 바다 밖이거나 유한하지 않은 값은
  `ValueError`다. `SortieSettings.gps_mode`가 `'auto'`(기본)면 넣지 않았을 때 익수자 수평 좌표를 쓰고, `'manual'`이면
  넣을 때까지 물 위에서 기다린다. `'report'`면 익수자를 본 사람의 신고(방향과 눈대중 거리, `sim/world/victim_report.py`)가
  가리킨 자리를 쓴다. GUI(`sim_gui`)는 두 맵 모두 기본이 `'report'`이고, 설정의 '익수자 위치'에서 `'manual'`(3D 화면 클릭)로
  바꿀 수 있다 (2026-12-28).
  월미도는 `WolmidoSortie`(`sim/world/wolmido_sortie.py`, 2026-12-28)가 같은 흐름을 쓴다. `'auto'`로 연 월미도
  (`--headless`·`--viewer`·결과 대시보드)는 GPS·카메라 없이 익수자 실제 좌표로 바로 구조한다.

## 최신 main 선체 통합 (2026-11-13)

- Hull·Thruster·Sensors 및 Robot의 기본 흘수 배치·노즐 수면 판정은 main을 유지합니다.
- Robot은 main의 throttle/steer 호출과 기존 시연의 forward/steering 키워드를 모두 받습니다.
  유한한 명령은 CMD_RANGE로 포화하며 NaN/Inf는 거부합니다. 모델 ID 호환 별칭은 같은 객체를 가리킵니다.
- ApproachSettings는 19.6kg 선체 기준 시험값으로 조정합니다. 속도/위치/요 속도 이득은 60/30/12,
  합력 전진/후진 제한은 60/30N, 요 토크 제한은 6N·m입니다. 추력 포화 시 목표 요 토크를 먼저 보존합니다.
- 새 COM_x에 따른 부력 pitch 토크를 해석식 r×F로 검사합니다. 회전·정착 중 선체 원점의 작은 이동은
  물리적으로 가능하며, 추력의 순수 회전과 도착·속도·정지 유지를 별도로 검사합니다.
