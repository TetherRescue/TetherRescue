# 실행 방법

2026-12-07 팀 결정으로 구명환(튜브)·로프·발사대·윈치는 모두 뺐습니다. 구조는 튜브 없는 배로만 합니다:
배가 선미를 사람 쪽으로 돌려 후진하고, 사람이 배 손잡이를 잡으면 끌고 옵니다 (**사람이 배 손잡이를 잡는 구조 시나리오**).

자세한 내용은 노션 "03. 개발 환경 & 실행 가이드"를 기준으로 합니다.

## 전체 시나리오 (메인 실행)

지나가던 사람이 익수자를 발견하고, 배를 찾아, 물가에 밀어 띄운 뒤 출항합니다.
하나개·월미도 둘 다 같은 네 박자(걷기, 발견, 배로 달리기, 밀어 띄우기)입니다.
설정 창의 출항을 '생략'으로 두면 그 동작을 건너뛰고, 배가 이미 바다에 떠 있는 상태에서 시작합니다.
GUI 창에서는 두 맵 모두 익수자를 본 사람의 신고를 받고 배가 스스로 출동합니다 (아래 "신고로 출동하기").
`--viewer`·`--headless`는 예전처럼 익수자 좌표를 자동으로 씁니다. 이때 월미도는 카메라로 찾지 않고 그 좌표로 바로 구조합니다.

```bash
conda activate rescue
python -m sim.run_sim                 # GUI 창 하나 (설정 + 3D 화면 + 카메라 + 구조 모니터링)
python -m sim.run_sim --map wolmido --waves --tide low --weather rain
# 예전처럼 MuJoCo 창 + 설정 창: python -m sim.run_sim --viewer
# 창 없이 로그만: python -m sim.run_sim --headless
```

GUI 창 (2026-12-10, `sim/world/sim_gui.py`): MuJoCo 창을 띄우지 않고 물리는 뒤에서 돌며, 화면은 뒤 스레드가 그려 창 안에 보여 줍니다.
왼쪽은 설정(맨 위 [실시간 그래프]·[결과 대시보드] 포함), 가운데는 3D 화면, 오른쪽은 카메라 화면·상태 글자·구조 모니터링
(경보 줄, 구조 진행, 사람별 정상/의심/익수, 이벤트 기록)입니다.
3D 화면은 왼쪽 끌기로 돌리고, 오른쪽 끌기로 옮기고, 휠로 확대·축소하며, 두 번 누르면 그 자리를 가운데로 봅니다.
아래 [처음 시점]으로 돌아가고, [배 따라가기]를 켜면 화면 가운데가 배를 따라갑니다.

신고로 출동하기 (2026-12-28, `sim/world/victim_report.py`):

익수자를 본 사람이 물가에서 휴대폰을 그쪽으로 겨누고 신고합니다. 배가 받는 것은 신고자 자리(휴대폰 GPS)·방향(나침반)·눈대중 거리뿐이고,
셋 다 조금씩 틀립니다. 배는 신고가 가리킨 자리(초록 화살표)로 가면서 카메라로 익수자를 찾습니다.
3D 화면 아래에 "신고: 신고자 자리에서 서쪽 약 180 m."처럼 받은 내용이 나옵니다. 출항 연출을 켜면 그 사람이 익수자를 가리킨 뒤에 신고가 들어옵니다.

- 오차는 재 본 값이 아니라 가정한 값입니다 (1σ: GPS 5 m, 방향 5°, 거리 20%). `ReportSettings`에서 바꿉니다.
- [처음부터]를 누를 때마다 다른 신고가 들어옵니다. 같은 신고를 되풀이하려면 `python -m sim.run_sim --report-seed 3`처럼 번호를 줍니다.
- 신고 거리가 맵의 바다 밖이면 방향은 그대로 두고 바다 안쪽으로 당깁니다.

GPS 찍기 (시험용. 하나개 2026-12-24, 월미도 2026-12-28):

설정 창 아래쪽의 '익수자 위치'를 '직접 찍기'로 바꾸면 신고 대신 클릭으로 위치를 넣습니다. 찍을 때까지 배가 기다립니다.

1. 'HELP!' 글자 왼쪽 아래에 있는 익수자를 두 번 눌러 가운데로 옮기고, 휠로 확대합니다.
2. 3D 화면 아래 [GPS 찍기]를 켜고 익수자를 한 번 누릅니다. 켜 둔 동안에도 끌기와 휠은 그대로 됩니다.
3. 배가 물에 떠 있으면 바로 출동합니다. 출항 연출 중에 찍으면 배가 뜬 뒤 출동합니다.

출동한 뒤에는 바꿀 수 없으니, 잘못 찍었으면 [처음부터]를 누릅니다.

신고나 클릭이 빗나가도 배가 카메라로 익수자를 찾습니다.

- 가는 길: 카메라가 좌우를 훑고, 익수자를 찾으면 배가 바로 그쪽으로 방향을 바꿉니다.
- 하나개에서 신고한 자리에 왔는데 안 보이면, 멈추지 않고 신고 방향을 따라 바다 끝까지 가며 찾습니다. 그래도 없으면 옆으로 60 m 비켜 돌아오고, 반대쪽으로 60 m 비켜 다시 나갑니다.
- 월미도이거나 클릭으로 찍은 자리에서 안 보이면, 제자리에서 카메라를 두 바퀴 돌리고 둘레(반지름 하나개 60 m, 월미도 20 m)를 한 바퀴 돕니다.
- 다 돌아도 없으면 '익수자를 찾지 못했습니다'로 끝납니다. [처음부터]를 누르면 다시 합니다.

신고 방향을 따라 찾는 방식은 거리를 짧게 말한 신고에 강합니다 (2026-12-28 측정, 하나개 200 m, 파도 1 m).
오차를 크게 둔 신고 10개(1σ 방향 10°·거리 30%, 평균 20% 짧게 말함)에서 둘레만 돌 때는 7번, 신고 방향을 따라갈 때는 10번 모두 찾았습니다.

클릭으로 찍었을 때 하나개에서 찾을 수 있는 거리는 파도에 따라 다릅니다 (2026-12-25 측정, GUI처럼 출렁이는 수면이 카메라를 가리는 조건).
파도 1 m에서는 GPS가 61 m까지 빗나간 8번을 모두 찾았고, 100 m 넘게 빗나간 5번은 모두 못 찾았습니다. 잔잔한 물에서는 112 m 빗나가도 찾았습니다.
확대하지 않고 'HELP!' 글자를 누르면 약 20 m 빗나갑니다.

설정 창 위쪽 슬라이더로 파도 높이(0–1.5 m)와 배 속도(0.2–10 m/s)를 바꿉니다. 날씨(맑음·비·안개)도 그 창에서 고르며, 이 세 가지는 시뮬 창을 다시 열지 않습니다.
파도는 두 맵 모두 처음부터 출렁이는 수면으로 만들어 두므로, '잔잔'으로 시작해도 슬라이더를 올리면 바로 출렁입니다.
'잔잔'·'출렁임' 버튼은 파도 높이를 0 / 0.2 m로 맞추는 단축 버튼입니다. 하나개는 배 주변 50 m만 출렁이게 그립니다.
배 속도는 익수자에게 갈 때는 항해 속도, 사람을 끌고 올 때는 견인 속도입니다. 추진기 힘의 한계 때문에 하나개의 잔잔한 물에서 실제 최고 속도는 약 4.2 m/s이고,
월미도 견인은 사람을 끄는 저항 때문에 약 0.6 m/s에서 더 오르지 않습니다.
이름에 마우스를 약 1초 올려 두면 한글 설명이 나옵니다.
물때·날씨는 월미도를 고른 뒤에만 나타납니다. 시뮬레이션 창 왼쪽 메뉴는 엔진 설정입니다.
값을 바꾸면 시뮬레이션 창만 다시 열립니다.

## 설치 (처음 한 번)

```bash
sudo apt install python3.12-venv -y
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -U pip
# torch 는 CPU 빌드를 먼저 (그냥 설치하면 GPU 용 CUDA 패키지를 수 GB 받음)
python -m pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m pip check
```

ROS2와 같이 쓸 때:

```bash
source /opt/ros/jazzy/setup.bash
source .venv/bin/activate
python -c "import rclpy, mujoco; print('ok')"
```

## 실행

| 무엇 | 명령 |
| --- | --- |
| 전체 테스트 | `pytest -q` |
| 통합 테스트 | `pytest tests/test_integration.py -q` |
| 속도 측정 | `python tests/bench_speed.py` |
| 화면 없이 렌더 | 명령 앞에 `MUJOCO_GL=egl` |

## 세계 조립 뼈대 확인 (가영)

MuJoCo가 설치된 가상환경에서 실행합니다. 화면을 띄우지 않으므로 렌더러 설정은 필요 없습니다.

```bash
source .venv/bin/activate
python -m pytest tests/world/test_world.py tests/test_forces.py -q
```

조립 함수만 사용하려면:

```python
from sim.world.world import build_world

# 회의에서 확정한 config 값(dt=0.002초, 중력=9.81, implicitfast)을 사용합니다.
world = build_world()
print(world.model.nbody, world.data.time)
```

현재 기본 조립에는 물·배·몸통·머리·양팔·양다리를 고정한 사람이 포함됩니다 (구명환·로프 없음).
물 모듈은 선체 복셀 부력·이동/회전 저항을 적용하고, 로봇은 계약 선체·좌우 추진기를 조립합니다.
사람의 부력은 `Water(floating_bodies=[...])` 로 명시적으로 켭니다 (잡기 구조 시나리오가 켬).
테스트는 빈 세계, 움직이는 시험용 몸체, 사람의 자유낙하에서 각각 1,000스텝을 확인합니다.
인체·줄·부력 모델의 실제 구조 상황에 대한 물리 정확성은 후속 검증 대상입니다.
설정 인자를 생략하면 `config.py`의 값을 사용하고, 미확정(`None`)이면 오류로 알립니다.

기존 상자 시험 모드로 크기·질량을 확인하려면:

```python
from sim.world.human import Human
from sim.world.world import build_world

human = Human(position=(0, 0, 1), shape="box")  # 기본 형상은 humanoid
world = build_world(parts=[human])
print(world.model.body_mass[human.body_id])  # 70kg
print(world.model.geom_size[human.geom_id])  # 반길이: [0.85, 0.2, 0.1]
```

위 사람 단독 예제에서는 자유 관절로 이동·회전하며, 충돌과 추가 외력은 없습니다.
스텝을 진행하면 중력으로 떨어집니다. 줄 연결점은 위치 합의 전이라 생성하지 않습니다.

## 사람 움직임 보기

데스크톱 또는 WSLg처럼 GUI 창을 열 수 있는 환경에서 실행합니다.

```bash
source .venv/bin/activate
python -m sim.world.view_human
```

어깨·허리 윤곽이 있는 몸통, 타원형 머리와 얼굴, 팔꿈치·무릎·손발을 가진 사람이 떨어집니다.
약 1초마다 시작 위치로 돌아와 반복합니다. 모든 부위는 고정 연결되어 있습니다.
이 자유낙하 데모에서는 부력을 적용하지 않습니다. 팔 관절 운동과 접촉으로 몸을 지지하는 기능은 아직 없습니다.
창을 닫으면 종료합니다. 이는 독립 데모의 반복 동작이며 실제 구조 시나리오의 리셋 정책이 아닙니다.
렌더러가 EGL로 설정되어 창이 열리지 않으면 `MUJOCO_GL=glfw python -m sim.world.view_human`을 사용합니다.
화면이 없는 환경에서는 `python -m sim.world.view_human --headless`로 데모의 계산만 확인할 수 있습니다.
몸집은 `--size small|medium|large`로 고릅니다 (기본 medium). 예: `python -m sim.world.view_human --size large`.

## 목표 위치에 접근하고 멈추기

```bash
python -m sim.world.view_approach
python -m sim.world.view_approach --headless
python -m sim.world.view_approach --start 6 3 --yaw 180 --target 0 0 --heading 90
python -m pytest tests/robot/test_phase.py -q
```

기본 목표는 월드 `(4, 2)`m, 도착 방향은 +x(0도)입니다.
초록 표시가 목표 좌표이고 초록 화살표가 도착 방향입니다.
`--yaw`는 출발 방향, `--heading`은 도착 방향이며 CLI 단위는 도입니다.
코드의 `PhaseManager`와 `build_approach_demo` 각도 인자는 rad입니다.
이번 시험에는 배·잔잔한 물·목표 표시만 있고 사람·로프는 포함하지 않습니다.

`APPROACH`에서 위치와 수평 속도 오차로 필요한 힘을 구하고 방향을 맞춥니다.
뒤쪽 힘이 필요하면 역추력으로 제동하거나 후진합니다.
목표 5cm 안에 들어오면 `SETTLE`에서 목표 방향 정렬과 저속 제동을 수행합니다.
위치 오차 20cm, 속도 0.05m/s, 방향 오차 8도, yaw 속도 0.03rad/s 이하를
1초 동안 모두 만족하면 `ARRIVED`로 판정합니다.
도착 뒤에도 작은 제동·위치 보정을 계속합니다. 허용 범위를 벗어나면 정렬 또는 재접근합니다.
이 시험의 도착은 정지 유지 상태이며, 모든 추진을 영구적으로 끄는 단계는 아닙니다.

명령은 `Sim.CONTROL_HZ`(기본 50Hz), 물리는 `Sim.TIMESTEP`(0.002초)로 갱신합니다.
`ApproachSettings`의 계수·허용 오차는 현재 선체의 잔잔한 물 시험값입니다.
headless는 기본 60초 안에 도착하고 추가 8초 연속 정지 유지를 확인해야 성공합니다.
필요하면 `--timeout 90`으로 시뮬레이션 제한 시간을 늘릴 수 있습니다.
GUI는 리셋 없이 계속 실행하며 창을 닫으면 종료합니다.
이 단독 데모는 사람을 포함하지 않습니다. 사람 접근·잡기·견인은 아래 잡기 구조 시나리오에서 실행합니다.
일반 장애물 회피·해류에서의 정밀 위치 유지는 후속 범위입니다.

## 떠 있는 사람의 건네줄 자리로 접근하기 (접근만)

```bash
python -m sim.world.view_rescue
python -m sim.world.view_rescue --headless
python -m sim.world.view_rescue --start -6 0 --yaw 0
python -m sim.world.view_rescue --start 5 6 --yaw 180 --heading 90
python -m pytest tests/robot/test_rescue_approach.py -q
```

배와 실제 부유하는 사람을 함께 조립하고 사람 왼손 바깥 옆의 건네줄 자리(`HandoffPoint`)에 선미를 맞춰 접근합니다.
2026-12-07 튜브 정리로 구명환은 뺐습니다 (건네줄 자리는 예전에 쥔 구명환의 로프 점이 있던 곳 그대로).
기본 배 출발은 `(6, 3)`m, 사람 초기 위치는 `(0, 0)`m, 최종 견인 방향은 +x입니다.
`--victim X Y`는 사람 몸체의 초기 위치이며 건네줄 자리 위치와는 다릅니다.
CLI 각도는 도, `build_rescue_demo`·`RescueApproach` API 각도는 rad입니다.

1. `TRANSIT`: 건네줄 자리 주위 반지름 4.5m의 바깥 경로를 거쳐 대기 위치로 이동합니다.
   반대편 출발도 사람을 가로지르는 직선 대신 바깥 원호의 경유점을 사용합니다.
2. `ALIGN_STERN`: 선미 연결점이 건네줄 자리에서 약 3m 떨어진 위치에서 견인 방향을 맞추고 정지합니다.
3. `BACK_IN`: 최대 목표 속도 0.2m/s로 접근해 연결점 간격 약 0.7m를 맞춥니다.
4. `READY`: 위치·방향·속도 조건과 연결점 간격·상대속도 조건을 만족하면 연결 대기합니다.

목표는 건네줄 자리 site 의 현재 위치를 따라 갱신합니다. 사람 위치를 고정하거나 옮기지 않습니다.
초록 화살표는 현재 배의 목표 위치·방향이며, 카메라는 배와 건네줄 자리를 따라갑니다.
선미 연결점 위치는 `(-Hull.LENGTH/2, 0, -0.08)`인 시험값입니다.
최종 연결점 간격 오차 0.15m, 상대속도 0.06m/s 이하를 도착 판정과 함께 확인합니다.
추가로 1초를 유지해야 `READY`가 됩니다. headless는 그 뒤 5초 연속 대기를 확인합니다.
기본 headless 제한 시간은 240초이며 `--timeout`으로 바꿀 수 있습니다.

이 시험은 배를 건네줄 자리에서 4.5m 이상 떨어뜨려 출발해야 합니다.
선체와 사람의 실제 형상 간격을 50Hz로 확인하고 0.1m 미만이면 명령을 0으로 바꿔 시험을 중단합니다.
충돌 반응·실제 접촉 판정은 아직 꺼져 있습니다. 이 경로는 현재 형상의 잔잔한 물 시험용이며
일반 장애물 회피 계획기가 아닙니다.
줄 연결·견인 전체 시나리오는 12/07에 뺐습니다. 구조 흐름은 아래 잡기 구조 시나리오(`view_hold`)입니다.

## 사람이 배 손잡이를 잡는 구조 시나리오 (튜브 없는 배, 2026-12-07부터 유일한 구조 방식)

```bash
python -m sim.world.view_hold --speed 3
python -m sim.world.view_hold --no-shadow     # 화면이 끊길 때
python -m sim.world.view_hold --headless
python -m sim.world.view_hold --start 5 6 --yaw 180 --heading 90
python -m pytest tests/world/test_hold_mission.py tests/world/test_view_hold.py -q
```

12/07 팀 결정으로 구명환 발사·줄 연결 구조(옛 `view_launch`·`view_rescue` 전체 시나리오)는 뺐습니다.
`APPROACH`에서 바깥 경로를 돌아 선미를 사람 쪽으로 두고 저속 후진합니다. `GRAB`에서 사람이 헤엄쳐 옵니다.
배가 홈 입구를 사람 쪽으로 대고 기다리면, 사람은 배를 본 채 헤엄쳐 홈 안으로 들어와 두 손을 앞으로 뻗어 홈 앞끝 가운데
손잡이(`config.Hull.GRIP_POINT_B`)를 잡습니다. 잡은 뒤에도 배를 보며 몸을 배 쪽으로 60° 엎드려 기울인 채(킥판 잡은 자세,
머리는 물 밖) `TOW`로 끌려가 `COMPLETE`로 멈춥니다. 잡는 동작은 한 점 고정(weld, 회전 자유) 근사이고, 잡은 뒤 화면의
두 손은 손 잡기 점에 모입니다 (옆으로 뻗은 부력용 팔 형상은 잡은 동안 배와 부딪히지 않음). 잡은 뒤 자세는
`HoldSettings.after_grab` (`Struggle.AFTER_GRAB`: prone·supine·free·stand, 기본 prone = 배 보며 끌려감, supine = 굴러서
등 대고 누움). 코드는 `sim/world/hold_mission.py`·`sim/world/struggle.py`.
`--speed`는 화면 배속이며, 실제 배속은 화면 왼쪽 위 `now x`에 나옵니다.

### 결과 대시보드 (가영)

여러 시나리오를 창 없이 돌려 표와 그래프로 비교하고, 고른 시나리오의 시연 화면을 엽니다.
묶음: `빈 바다`(잡기 구조 단독 장면: 출발 위치·잡은 뒤 자세·파도, 시나리오 하나에 약 30초),
`맵`(월미도 만조·간조·파도와 하나개, 팀 메인 실행과 같은 장면 · 하나개는 하나에 약 4분 반), `전체`.

```bash
source .venv/bin/activate                              # WSL 을 다시 켰으면 먼저
python -m sim.world.results_dashboard                  # 가장 최근 결과로 창 열기
python -m sim.world.results_dashboard --run --group 맵  # 창 없이 묶음을 돌려 results/dashboard/날짜-시각.json 저장
python -m sim.world.results_dashboard --play            # 월미도 만조 시연만 바로 (--play 3 = 하나개)
python -m pytest tests/world/test_results_dashboard.py -q
```

창 위쪽: [시나리오 실행](기본 묶음 전체: 맵 먼저, 빈 바다 다음)·[결과 열기]·[저장]·[▶ 시연 보기]. 묶음 고르기는 창 없이 `--run --group` 으로만.
[▶ 시연 보기]는 표에서 고른 시나리오의 맵 화면(팀 메인 실행 `python -m sim.run_sim --map ...`)을 같은 맵·파도·물때로
바로 엽니다. 빈 바다 줄을 고르면 월미도로 엽니다. 창을 열면 첫 맵 줄이 골라져 있습니다.
표: 맵·결과(COMPLETE·FAILED·TIMEOUT)·전체 시간·잡은 시각·평균/정속 견인 속도·최대 배 기울기·최저 머리 높이(잡은 뒤 / 잡기 전)·최대·99% 잡기 힘.
잡기 힘 99%는 몸이 배에 끼이거나 부딪힌 순간값을 뺀 견인 부하를 볼 때 씁니다 (최대값은 순간값까지 포함).
정속 견인 속도는 잡은 뒤 사람 속도의 3초 이동 평균 최댓값입니다 (평균은 출발·멈춤까지 포함).
왼쪽 막대는 시나리오별 정속 견인 속도(색 = 결과, 점선 = 견인 목표), 오른쪽은 고른 시나리오의 시간별
속도·배 기울기·머리 높이·잡기 힘입니다 (점선 = 잡은 시각). 결과 파일은 `results/`라 git에 올라가지 않습니다.

## 실패 감지와 물리 중단 (Watchdog)

잡기 구조(`HoldMission`)에는 Watchdog가 기본 적용됩니다.

```bash
python -m sim.world.view_hold --headless
# 명시적으로 오류를 주입해 중단을 확인하는 시연
python -m sim.world.view_hold --headless --failure-demo timeout
python -m sim.world.view_hold --headless --failure-demo nonfinite
python -m sim.world.view_hold --headless --failure-demo warning
python -m sim.world.view_hold --headless --failure-demo inference
python -m pytest tests/world/test_watchdog.py -q
```

`--failure-demo`는 시험을 위해 오류를 만드는 옵션입니다. 정상 실행에서는 오류를 주입하지 않습니다.
headless 실패 시 `STOPPED: 코드 at 시각 [단계] - 이유`를 출력하고 종료 코드 1을 반환합니다.
GUI는 `FAILED`와 중단 코드·단계·시각을 표시하며 창을 닫을 때까지 실패 장면을 유지합니다.
시간 초과는 실제 대기 시간이 아닌 **시뮬레이션 시간** 기준입니다.
headless의 `--timeout`은 추가 상한입니다. 더 크게 지정해도 Watchdog의 단계·전체 제한을 완화하지 않습니다.
긴 시나리오는 Python API의 `WatchdogSettings`도 함께 조정해야 합니다.

| 조건 | 기본 시험값 / 동작 |
| --- | --- |
| 접근 단계 제한 | 150초 (경유점·선미 정렬·후진 접근 포함) |
| 잡기 단계 제한 | 30초 (`HoldMission` 기본, `WatchdogSettings` 기본은 5초) |
| 견인 단계 제한 | 200초 (`WatchdogSettings` 기본은 100초) |
| 전체 실행 제한 | 400초 (`WatchdogSettings` 기본은 240초); 완료 뒤 정지 유지에는 적용하지 않음 |
| 비정상 수치 | 위치·속도·가속도·외력 등에 NaN/무한대가 있거나 선체 quaternion이 무효 |
| MuJoCo 경고 | 누적 warning이 하나라도 있으면 중단 |
| 추론 무응답 | 실제 시간 0.5초 안에 응답이 없으면 안전 모드. 시뮬레이션 시간과 별개 |

이 값들은 `WatchdogSettings`의 시연용 기준입니다. 배가 크게 기울거나 뒤집혀도 자세만으로는 멈추지 않습니다.
필요하면 Python API로 기준을 전달할 수 있습니다.

```python
from sim.world.hold_mission import build_hold_mission
from sim.world.watchdog import WatchdogSettings

mission = build_hold_mission(
    watchdog_settings=WatchdogSettings(approach_timeout=180, tow_timeout=120),
)
```

Watchdog는 물리 진행 전후에 검사합니다. 스텝 시작 시 이미 존재하는 NaN은 MuJoCo에 넘기기 전에 감지합니다.
계산 도중 발생한 수치 오류·경고는 스텝 직후 검사해 추가 진행을 중단합니다.
실패하면 추진 명령과 누적·적용 외력을 0으로 만들고 이후 `step()`은 `False`를 반환하며
물리 시각·위치·속도를 더 진행시키지 않습니다. 이는 추진을 끈 뒤 관성으로 흘러가는 시뮬레이션과 다릅니다.
잡은 상태는 유지하고, 실패 원인과 단계·시각도 최초 기록을 유지합니다.
기존 형상 간격 검사에서 발생한 중단도 `CONTROL_ERROR`로 같은 실패 상태에 연결합니다.

수치 오류가 난 실제 물리 상태는 렌더러에 전달하지 않습니다.
GUI는 유효한 별도 표시 데이터를 사용하고, 실패 후 수치 표시는 마지막 정상 기록을 유지합니다.
시간 초과처럼 자세가 유효한 실패는 그 시점 자세를 표시합니다.
실패 상태는 월드 리셋만으로 자동 해제하지 않습니다. 재실행하려면 `mission.reset()`을 부르세요
(출발 배치로 되돌리고 잡기도 풉니다). 고장 복구 정책은 아직 구현하지 않았습니다.

추론 감시만 실제 시간을 봅니다. 요청이 없으면 시계를 읽지 않으므로 기존 규칙 제어는 그대로 진행합니다.
응답이 제한 시간(기본 0.5초, `InferenceWatchdogSettings`의 시연값)을 넘기거나 오지 않으면
`INFERENCE_TIMEOUT`으로 고정하고 추진 명령과 외력을 0으로 둡니다.
재요청은 처음 요청 시각을 연장하지 않으며, 해제는 명시적 `reset`만 가능합니다.

```python
mission.request_inference()          # 정책에 추론을 보낸 시각
accepted = mission.receive_inference()  # 제시간이면 True. 늦으면 안전 모드로 멈추고 False
```

## 월미도 해안 구조 시나리오 (환경 3개)

```bash
source .venv/bin/activate
python -m sim.world.view_wolmido                    # calm: 만조·잔잔
python -m sim.world.view_wolmido --env waves        # 만조·파도
python -m sim.world.view_wolmido --env low_tide     # 간조: 해변·바위가 드러남
python -m sim.world.view_wolmido --env calm --headless
python -m pytest tests/world/test_map_wolmido.py -q
```

맵에는 방파제·산책로(가로등·벤치·구명환 보관함·대관람차), 경사 사석과 바위, 테트라포드 구간, 계단식 친수 호안,
여객선 선착장(폰툰·말뚝·연결 다리·묶인 배)이 있습니다.
인천 월미도 앞바다에서 사람이 떠내려간 상황입니다. 사람은 바다 한가운데(−38, 4)m에 구명환 없이 떠 있습니다.
구조 로봇(튜브 없는 배)은 해변 물가에서 출발해, 사람 둘레를 돌아 선미를 사람 쪽으로 두고 후진합니다.
사람이 배 손잡이를 잡으면 해변 쪽으로 끌고 와 멈춥니다(잡기 구조, `hold_mission`). 세 환경 모두 완료됩니다.
화면은 기본 1.5배속입니다. 계산이 못 따라가면 실제 배속은 더 낮고, 화면 왼쪽 위 `now x`에 나옵니다. `--speed 1`로 실제 속도, `--speed 4`로 더 빠르게 볼 수 있습니다.

## 배가 물에 뜬 사람에 부딪히는 충돌 시험

> 접근 단계처럼 사람은 구명환이 없습니다. 실제 흐름에서는 배가 닿지 않고 멈춰야 하며, 이 장면은 그 제어가 실패한 최악 상황입니다.

```bash
source .venv/bin/activate
python -m sim.world.view_contact                     # 발 쪽에서 1 m/s로 충돌
python -m sim.world.view_contact --side side         # 옆(구명환 쪽)에서 충돌. head는 머리 쪽
python -m sim.world.view_contact --speed 0.3         # 충돌 속도 바꾸기
python -m sim.world.view_contact --side side --push  # 정지 상태에서 최대 추력으로 계속 밀기
```

시작할 때 사람이 물에 자리 잡는 계산(약 5초)을 먼저 합니다. 자리 잡은 사람은 거의 수평으로 누워
얼굴 앞면이 수면 위로 조금 나온 자세라, 배는 수면 근처의 머리·몸통·다리에 닿습니다.
빨간 화살표는 접촉력, 작은 표시는 접촉점입니다. HUD에서 접촉 수, 현재/최대 겹침(mm),
사람 속도 변화와 완전 탄성 한계, 사람이 밀린 거리를 확인합니다. 3초(밀기는 6초) 뒤 잠시 멈췄다가 반복합니다.
옆에서 밀면 배가 마찰로 회전해 사람 둘레를 닿은 채 돌아가는데, 이는 관통이 아닌 정상 물리입니다.
화면 없이 확인하려면 `--headless`를 붙입니다. 같은 장면의 자동 검사는 `python -m pytest tests/world/test_contact.py -v`입니다.

## 하나개 해수욕장 참고 맵 (육지·바다·배)

육지는 맵 **동쪽 끝**에 붙이고, 익수자는 해안에서 약 **200m** 서쪽 바다에 둡니다.
배는 해안 근처에서 익수자 쪽을 봅니다. 물은 `Water` 부력·저항을 쓰고, 넓은 수면 표시는 맵이 그립니다.

```bash
source .venv/bin/activate
python -m sim.world.view_hanagae
python -m sim.world.view_hanagae --headless
python -m sim.world.view_hanagae --waves
python -m pytest tests/world/test_coast_map.py -q
```

지면은 수면 아래까지 내려 붙여 떠 보이지 않게 했습니다. 얕은 바다에 물장구·개헤엄·배영·다이빙·공놀이를 하는 사람 10명을 표시합니다. 출항 직선 한가운데에는 선체 길이의 약 5배인 돌섬이 수면 아래부터 위까지 솟아 배의 직진을 막습니다. 바위 여러 개가 겹친 모양입니다. 육지 충돌 비트·밀물 수면 상승·실측 GIS는 없습니다.

전체 시나리오(`python -m sim.run_sim`)의 하나개 맵에는 **항로 수영자**가 한 명 있습니다 (2026-12-04, 태수).
배가 물에 뜨는 자리(해안 앞 20 m)에서 익수자까지 거리의 1/4 지점(익수자 200 m면 해안 앞 약 65 m)에서
항로를 가로질러 양옆 8 m를 자유형으로 오갑니다. 화면 전용이라 배와 부딪히지 않고, 배의 장애물 카메라도 장애물로 보지 않습니다.
배가 이 사람을 피하는 동작은 나중에 카메라 영상 학습으로 만듭니다.
항로가 짧아 출항 지점이나 익수자에서 20 m를 띄울 수 없으면(`--victim-range` 약 60 m 미만) 두지 않습니다.

## 사람 자세추정 17점 (COCO keypoints)

익수자·물놀이 사람·해안 행인·항로 수영자 모두 자세추정 표준 17점을 표시점(MuJoCo site)으로 가집니다 (2026-12-04, 태수).
순서는 COCO와 같습니다: 코, 왼·오른 눈, 왼·오른 귀, 어깨, 팔꿈치, 손목, 엉덩이, 무릎, 발목 (왼·오른은 그 사람 기준).
물리 관절이 아니라서 익수자의 부력·잡기·견인은 그대로이고, 점은 화면에 보이는 자세(발버둥 팔다리, 헤엄 동작)를 따라갑니다.
사이트 그룹 5라 평소 화면과 배 카메라 영상에는 안 보입니다. 시뮬 창 왼쪽 메뉴 Rendering → Site groups에서 5번을 켜면 분홍 점으로 보입니다.

```python
from sim.world import keypoints
points = keypoints.all_world_points(world)          # {사람 이름: (17, 3) 월드 좌표}, 익수자는 'human'
labels = keypoints.label_camera(world, 'cam_bow', 640, 480, depth_image)   # 사람마다 COCO keypoints [x, y, v] × 17
```

```bash
python -m pytest tests/world/test_keypoints.py -q
```

`depth_image`(같은 카메라·크기의 깊이 영상)를 주면 수면·배 뒤로 가려진 점은 v=1, 화면 밖은 v=0, 보이는 점은 v=2입니다.
발버둥 팔다리는 시뮬 창 장면에만 그려집니다. 학습용 카메라 영상에도 팔다리가 나오게 하려면 `renderer.update_scene` 다음에
`Struggle.draw(renderer.scene, model, data)`를 불러야 영상과 라벨이 맞습니다 (이때 머리 위 HELP! 글자도 같이 그려지니 주의).

## 최신 main 배 모델 통합

EMILY 기반 선체·부품 질량/COM/관성·50N/20N 추진기·흡입구 판정 유지합니다.
`Robot(surface_height=None, *, position=None, tow_point_b=None)`에서 기본 배치는 정수 흘수이며
`position`·`tow_point_b`는 독립 시험에만 명시적으로 바꿉니다. 명령은 기존 `throttle/steer`와
시연의 `forward/steering` 키워드를 모두 지원하고, 유한한 범위 밖 명령은 main 계약대로 포화합니다.

접근 제어의 새 선체 시험 기본값은 속도 이득 60N/(m/s), 위치 이득 30N/m, 요 속도 이득 12N·m/(rad/s),
전진/후진 합력 제한 60/30N, 요 토크 제한 6N·m입니다. 추진기별 한계 안에서 회전 토크를 먼저 배분합니다.
새 COM은 앞뒤 중심에서 벗어나므로 정지·회전 시험은 정확한 영변위 대신 작은 정착 이동과 실제 힘·최종 속도를 검사합니다.
