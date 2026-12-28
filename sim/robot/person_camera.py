"""카메라로 익수자 찾기 0단계 (담당: 동경).

2026-11-30 결정 (동경): 시뮬레이터 안에서만 쓴다. 선미 카메라를 더 달지 않고, 카메라가 사람을 따라
고개를 돌려 계속 바라본다 (수평 유지 회전대 = 짐벌). 자세 추정은 빠진 사람 / 수영하는 사람 구분에 쓴다 (다음 단계).

흐름:  영상 → ① 사람 찾기 → ② 월드 위치 → ③ 추적 (칼만) → 고개 돌리기 / 접근·발사 목표

0단계는 ① 을 시뮬레이터 정답(구분 영상)으로 한다 = "완벽한 검출기". 나중에 학습한 모델로 바꿀 때
`TruthPersonDetector.detect` 와 같은 `PersonDetection` 을 돌려주면 ②③ 과 미션은 그대로 쓴다.

정답을 쓰는 곳은 ① 의 구분 영상뿐이다. ② 거리는 스테레오 카메라 깊이로 잰다 (두 렌즈 시차 → 거리).
MuJoCo 깊이 영상에 실제 스테레오 오차를 더한다: 시차 오차 σ_d 화소 → 거리 오차 σ_z = z² σ_d / (초점 × 기선).
③ 은 ② 의 결과만 쓴다.

왜 스테레오 (2026-11-30 측정): 한 카메라로 "사람 아래 끝 광선 ∩ 수면" 으로 거리를 재면 카메라가 수면 위
0.25 m 라 높이가 5 cm 만 틀려도 거리가 (거리 ÷ 0.25) 배로 틀린다. 6 m 에서 0.67 m 오차 → 쓸 수 없다.

카메라: 배 카메라(cam_bow) 자리에 붙은 회전대. 좌우(pan)·위아래(tilt)는 월드 기준이라 배가 돌거나 흔들려도
보는 방향이 그대로고, 화면은 늘 수평이다 (실제 짐벌처럼 기울기 보정). MuJoCo 자유 카메라(MjvCamera)로 그린다.
회전대는 질량·관성이 없는 그림용이다 (배 물리에 영향 없음). 회전 속도 상한은 있다.
장애물 카메라(obstacle.py)는 지금처럼 cam_bow 를 그대로 쓴다.
"""

from dataclasses import dataclass, fields
import contextlib
import math

import numpy as np

from sim import config

KEYPOINTS = ("head", "torso", "hand_l", "hand_r", "arm_l", "arm_r", "face", "hair")
# 몸 방향을 맞출 때 쓰는 부위 (몸통·목·다리). 팔은 벌리거나 휘저어 방향을 흐리므로 뺀다
AXIS_PART_WORDS = ("neck", "leg", "shin", "foot")


def _axis_geoms(model, root):
    """몸 방향용 geom 번호 (사람 몸통 + 이름에 AXIS_PART_WORDS 가 든 사람 geom)."""
    torso = model.geom(config.Names.HUMAN_GEOM).id
    keep = []
    for g in range(model.ngeom):
        if model.body_rootid[model.geom_bodyid[g]] != root:
            continue
        name = model.geom(g).name or ""
        if g == torso or any(word in name for word in AXIS_PART_WORDS):
            keep.append(g)
    return np.asarray(keep, int)


def _arm_geoms(model, root, side):
    """팔 관절점으로 보는 geom 번호 (그 쪽 위팔·아래팔: 이름이 arm_{side} 로 끝나는 사람 geom)."""
    keep = [g for g in range(model.ngeom)
            if model.body_rootid[model.geom_bodyid[g]] == root and (model.geom(g).name or "").endswith(f"arm_{side}")]
    return np.asarray(keep, int)


def _person_skins(model):
    """익수자 MakeHuman 몸 skin 번호 {부위: 번호 배열}. 이름 f'human_skin_{부위}_{n}' (sim/world/mh_body.py).

    2026-12-07: 익수자는 물리 형상을 숨기고 MakeHuman skin 으로 그린다. 구분 영상에서 skin 화소는
    (skin 번호, mjOBJ_SKIN) 이다. 부위 = head·torso·arm_l·arm_r·hand_l·hand_r·leg_l·leg_r.
    """
    prefix = f"{config.Names.HUMAN_BODY}_skin_"
    parts = {}
    for i in range(model.nskin):
        name = model.skin(i).name or ""
        if name.startswith(prefix):
            parts.setdefault(name[len(prefix):].rsplit("_", 1)[0], []).append(i)
    return {part: np.asarray(ids, int) for part, ids in parts.items()}


def _face_hair_skins(model, head_skins):
    """머리 skin 을 (얼굴, 머리카락) 번호 배열로 가른다. mh_body 는 skin 을 (부위, 색) 으로 묶으므로
    머리카락 색(mh_body.HAIR) skin = 머리카락, 나머지 = 얼굴. 둘 중 하나라도 없으면 None."""
    from sim.world.mh_body import HAIR

    hair = np.array([i for i in head_skins if np.allclose(model.skin_rgba[i][:3], HAIR[:3], atol=1e-3)], int)
    face = np.setdiff1d(np.asarray(head_skins, int), hair)
    return (face, hair) if len(face) and len(hair) else None


def _hand_geoms(model, side):
    """손 관절점으로 보는 geom 번호 (손 모양, 없으면 아래팔)."""
    prefix = config.Names.HUMAN_DETAIL_PREFIX
    for name in (f"{prefix}_hand_{side}", f"{prefix}_forearm_{side}"):
        try:
            return model.geom(name).id
        except KeyError:
            continue
    return None


@dataclass(frozen=True)
class PersonCameraSettings:
    """0단계 시험값 (2026-11-30). 거리 m, 각도 도, 시간 s."""

    # 영상 크기 [화소] 와 세로 시야각. 50 m 에서 머리(약 0.25 m)가 몇 화소는 되도록 좁게 (가로 약 52°)
    image_width: int = 640
    image_height: int = 360
    fovy_deg: float = 30.0
    update_hz: float = 10.0
    # 회전대 회전 속도 상한 [도/s], 위아래 범위 [도] (아래가 음수)
    pan_rate_deg: float = 180.0
    tilt_rate_deg: float = 90.0
    tilt_min_deg: float = -40.0
    tilt_max_deg: float = 15.0
    # 스테레오 카메라: 두 렌즈 사이 거리 [m], 시차 오차 [화소] (작은 스테레오 카메라 수준). 0 이면 오차 없음
    stereo_baseline: float = 0.12
    disparity_sigma_px: float = 0.25
    # 이 거리 [m] 보다 멀면 거리를 믿지 않는다 (방향만 보고 고개를 돌린다)
    max_range: float = 80.0
    # 그리는 가까운·먼 자르기 거리 [m]. MuJoCo 기본은 모델 크기 비율(znear 0.01 × extent)이라 넓은 맵일수록 가까운 것이
    # 안 보였다: 하나개(extent 418 m)는 4.2 m 안의 사람이 통째로 사라져 발사 전에 놓쳤다 (2026-12-01). 월미도 1.2 m.
    clip_near: float = 0.05
    clip_far: float = 200.0
    # 이 화소 수보다 작게 보이면 못 찾은 것으로 본다
    min_pixels: int = 4
    # 이 시간 동안 못 찾으면 마지막 추정 주변을 좌우로 훑는다
    search_after_seconds: float = 2.0
    search_half_width_deg: float = 40.0
    search_rate_deg: float = 40.0
    # 칼만 필터: 사람 가속 크기 [m/s²], 측정 오차 [m] = 이 기본값 + 스테레오 거리 오차
    process_accel: float = 0.5
    measure_sigma: float = 0.05
    # 몸 방향 평균: 새로 맞춘 방향의 비중 (0~1)
    yaw_smoothing: float = 0.3
    # 스테레오 오차 난수 씨앗 (같은 실행은 같은 결과)
    seed: int = 0

    def __post_init__(self):
        for field in fields(self):
            value = getattr(self, field.name)
            if field.name in ("tilt_min_deg", "disparity_sigma_px", "seed"):
                continue
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{field.name}은 유한한 양수여야 합니다.")
        if self.yaw_smoothing > 1:
            raise ValueError("yaw_smoothing은 0~1 이어야 합니다.")
        if not math.isfinite(self.disparity_sigma_px) or self.disparity_sigma_px < 0:
            raise ValueError("disparity_sigma_px는 0 이상이어야 합니다.")
        if not self.tilt_min_deg < 0 < self.tilt_max_deg:
            raise ValueError("tilt_min_deg < 0 < tilt_max_deg 가 필요합니다.")
        if not self.clip_near < self.max_range < self.clip_far:
            raise ValueError("clip_near < max_range < clip_far 가 필요합니다.")


@dataclass
class PersonDetection:
    """한 장에서 찾은 사람 (영상 안 정보만). 화소 좌표는 (가로 u, 세로 v), 왼쪽 위가 (0, 0).

    학습 모델로 바꾸면 rows·cols 대신 상자 안 화소를 쓰면 된다 (StereoRange 는 둘 다 받는다).
    """

    box: tuple            # (u0, v0, u1, v1)
    pixels: int
    rows: np.ndarray      # 사람 화소의 세로 위치들
    cols: np.ndarray      # 사람 화소의 가로 위치들
    keypoints: dict       # 이름 → (u, v, 보임 여부)
    mask: np.ndarray = None   # (H, W) 사람 화소 (없으면 rows·cols 로 만든다)
    body_rows: np.ndarray = None   # 머리를 뺀 사람 화소 (몸 방향 맞추기용). 없으면 사람 화소 전체
    body_cols: np.ndarray = None
    yaw: float = None              # 검출기가 관절점으로 구한 몸 방향 [rad] (pose_detector). 있으면 이 값을 쓴다
    parts: dict = None             # 관절점 이름 → 그 부위 화소 (rows, cols). 있으면 거리를 그 화소들로 잰다

    def person_mask(self, height, width):
        if self.mask is None:
            self.mask = np.zeros((height, width), bool)
            self.mask[self.rows, self.cols] = True
        return self.mask

    @property
    def center(self):
        return float(self.cols.mean()) + .5, float(self.rows.mean()) + .5


@dataclass
class CameraPose:
    """그린 순간 카메라 위치·방향 (월드). forward·up·right 는 단위 벡터."""

    position: np.ndarray
    forward: np.ndarray
    up: np.ndarray
    right: np.ndarray
    focal: float          # 화소 단위 초점거리
    width: int
    height: int

    def axis_ray(self, u, v):
        """화소 (u, v) 방향, 앞쪽 성분이 1 인 벡터 (월드). 깊이 영상 값을 곱하면 그 점."""
        x = (u - self.width / 2) / self.focal
        y = (self.height / 2 - v) / self.focal
        return self.forward + x * self.right + y * self.up

    def point(self, u, v, depth):
        return self.position + depth * self.axis_ray(u, v)

    def project(self, point):
        """월드 점 → (u, v, 앞에 있는지)."""
        offset = np.asarray(point, float) - self.position
        depth = float(offset @ self.forward)
        if depth <= 1e-6:
            return math.nan, math.nan, False
        return (self.width / 2 + self.focal * float(offset @ self.right) / depth,
                self.height / 2 - self.focal * float(offset @ self.up) / depth, True)


class GimbalCamera:
    """배 카메라 자리에 붙은 수평 유지 회전대 카메라. pan·tilt 는 월드 기준 각도 [rad]."""

    def __init__(self, world, robot, settings):
        import mujoco

        self.model, self.robot, self.settings = world.model, robot, settings
        s = settings
        from sim.robot.camera_render import Renderer
        self.renderer = Renderer(self.model, int(s.image_height), int(s.image_width))
        self._option = mujoco.MjvOption()
        self._option.geomgroup[:] = 0
        self._option.geomgroup[config.Groups.VISUAL] = 1
        self._option.geomgroup[config.Groups.PHYSICS] = 1
        self._camera = mujoco.MjvCamera()
        self._camera.type = mujoco.mjtCamera.mjCAMERA_FREE
        self.focal = (s.image_height / 2) / math.tan(math.radians(s.fovy_deg) / 2)
        self.horizontal_fov = 2 * math.atan(s.image_width / 2 / self.focal)
        self.pan = self.tilt = 0.0
        self._last_time = None

    def mount(self, data):
        """회전대 위치 = 배 카메라(cam_bow) 위치. 배가 뒤집히면 카메라 팔이 돌아 늘 위쪽에 있다."""
        return data.cam_xpos[self.robot.camera_id].copy()

    def reset(self, data, heading=None):
        if heading is None:
            rotation = data.xmat[self.robot.body_id].reshape(3, 3)
            heading = math.atan2(rotation[1, 0], rotation[0, 0])
        self.pan, self.tilt = float(heading), 0.0
        self._last_time = float(data.time)

    def turn_toward(self, data, pan, tilt):
        """속도 상한 안에서 (pan, tilt) 쪽으로 돌린다. 지난 호출 이후 시간만큼만 움직인다."""
        s = self.settings
        now = float(data.time)
        dt = 0.0 if self._last_time is None else max(0.0, now - self._last_time)
        self._last_time = now
        tilt = float(np.clip(tilt, math.radians(s.tilt_min_deg), math.radians(s.tilt_max_deg)))
        pan_error = math.atan2(math.sin(pan - self.pan), math.cos(pan - self.pan))
        step = math.radians(s.pan_rate_deg) * dt
        self.pan += float(np.clip(pan_error, -step, step))
        self.pan = math.atan2(math.sin(self.pan), math.cos(self.pan))
        step = math.radians(s.tilt_rate_deg) * dt
        self.tilt += float(np.clip(tilt - self.tilt, -step, step))

    def look_at(self, data, point):
        offset = np.asarray(point, float) - self.mount(data)
        pan = math.atan2(offset[1], offset[0])
        tilt = math.atan2(offset[2], math.hypot(offset[0], offset[1]))
        self.turn_toward(data, pan, tilt)

    def pose(self, data):
        mount = self.mount(data)
        c, s = math.cos(self.tilt), math.sin(self.tilt)
        forward = np.array([c * math.cos(self.pan), c * math.sin(self.pan), s])
        right = np.array([math.sin(self.pan), -math.cos(self.pan), 0.0])
        up = np.cross(right, forward)
        st = self.settings
        return CameraPose(mount, forward, up, right, self.focal, int(st.image_width), int(st.image_height))

    @contextlib.contextmanager
    def _projection(self):
        """그리는 동안만 시야각·자르기 거리를 이 카메라 값으로 바꾸고 되돌린다 (모델 전체 설정이라 화면 창과 같이 쓴다).
        깊이 영상을 m 로 바꿀 때도 자르기 거리를 쓰므로 update_scene 과 render 를 모두 이 안에서 한다."""
        visual, extent = self.model.vis, float(self.model.stat.extent)
        saved = float(visual.global_.fovy), float(visual.map.znear), float(visual.map.zfar)
        visual.global_.fovy = self.settings.fovy_deg
        visual.map.znear = self.settings.clip_near / extent
        visual.map.zfar = self.settings.clip_far / extent
        try:
            yield
        finally:
            visual.global_.fovy, visual.map.znear, visual.map.zfar = saved

    def _update_scene(self, data, pose):
        cam = self._camera
        cam.lookat[:] = pose.position + pose.forward
        cam.distance = 1.0
        cam.azimuth = math.degrees(self.pan)
        cam.elevation = math.degrees(self.tilt)
        self.renderer.update_scene(data, cam, self._option)

    def render(self, data):
        """(구분 영상 (H, W, 2), 깊이 영상 (H, W) [m, 카메라 축 방향], 카메라 자세)."""
        from sim.robot.camera_render import render_segment_depth

        pose = self.pose(data)
        with self._projection():
            self._update_scene(data, pose)
            segment, depth = render_segment_depth(self.renderer)   # 한 번 그려 둘 다 읽는다
        return segment, depth, pose

    def render_color(self, data):
        """사람이 보는 색 영상 (H, W, 3). 그림 확인·학습 데이터용."""
        pose = self.pose(data)
        with self._projection():
            self._update_scene(data, pose)
            image = self.renderer.render().copy()
        return image, pose

    def close(self):
        self.renderer.close()


class TruthPersonDetector:
    """시뮬레이터 정답 검출기: 구분 영상에서 익수자 몸(Names.HUMAN_BODY 에 딸린 geom) 화소를 찾는다.

    실제 검출보다 완벽하다 (가려진 부분은 못 보지만, 보이면 1 화소라도 정확히 안다).
    물놀이 사람(하나개 bathers)은 익수자가 아니므로 찾지 않는다. 학습 모델로 바꾸면 이들도 사람으로 잡히므로
    빠진 사람 / 수영하는 사람 구분(자세 추정)이 필요해진다.

    관절점 (화소, 보임 여부): 그 부위 geom 의 보이는 화소 가운데. 안 보이면 보임 = False
      head 머리, torso 몸통, hand_l/_r 손 모양 geom, arm_l/_r 그 쪽 위팔·아래팔
      (물에 뜬 사람은 손이 수면 아래라 보통 안 보인다 → PersonCamera 가 머리와 몸 방향으로 추정)
      좌우 팔을 따로 아는 것은 학습한 자세 추정(어깨·팔꿈치 관절점)과 같은 수준이다.
    몸 방향용 화소(body_rows/cols): 몸통·목·다리 (팔 뺌).
    """

    def __init__(self, world, settings):
        import mujoco

        model = world.model
        self.model, self.settings = model, settings
        human = model.body(config.Names.HUMAN_BODY).id
        root = model.body_rootid[human]
        self._person_geom = model.body_rootid[model.geom_bodyid] == root
        self._geom_kind = int(mujoco.mjtObj.mjOBJ_GEOM)
        self._skin_kind = int(mujoco.mjtObj.mjOBJ_SKIN)
        none = np.zeros(0, int)
        # 부위 → (geom 번호들, skin 번호들). 숨긴 geom 은 그려지지 않으므로 MakeHuman skin 이 있으면 skin 으로 본다
        self._parts = {"head": (np.array([model.geom(config.Names.HUMAN_HEAD_GEOM).id]), none),
                       "torso": (np.array([model.geom(config.Names.HUMAN_GEOM).id]), none)}
        for side in ("l", "r"):
            geom = _hand_geoms(model, side)
            if geom is not None:
                self._parts[f"hand_{side}"] = (np.array([geom]), none)
            arm = _arm_geoms(model, root, side)
            if len(arm):
                self._parts[f"arm_{side}"] = (arm, none)
        skins = _person_skins(model)
        # 손 skin 은 사람 화소로만 쓰고 손 관절점으로는 쓰지 않는다: 화면의 손은 허우적대며 움직이는데
        #   배가 겨누는 잡는 점(물리 손 잡기 site)은 몸에 붙은 자리라, 보이는 손으로 잡는 점을 고치면 크게 빗나간다
        #   (2026-12-07 측정: 0.95 m). 예전 카메라 영상에는 움직이는 팔이 없었다 (뷰어에만 그렸음).
        #   팔은 쓴다: 몸통이 물에 잠기면 머리 → 양팔 방향이 몸 방향(yaw)의 유일한 단서다.
        for name in ("head", "torso", "arm_l", "arm_r"):
            if name in skins:
                geoms = self._parts.get(name, (none, none))[0]
                self._parts[name] = (geoms, skins[name])
        # 얼굴·머리카락: 팔·몸통이 다 물에 잠긴 사람(쉬는 자세의 MakeHuman 팔은 수면 아래)은 머리만 보인다.
        #   머리카락 → 얼굴 방향이 몸 방향의 마지막 단서 (2026-12-10 측정: 6 방향 모두 10° 안)
        split = _face_hair_skins(model, skins["head"]) if "head" in skins else None
        if split is not None:
            self._parts["face"], self._parts["hair"] = (none, split[0]), (none, split[1])
        self._axis = np.zeros(model.ngeom, bool)
        self._axis[_axis_geoms(model, root)] = True
        self._person_skin = np.zeros(model.nskin, bool)
        self._axis_skin = np.zeros(model.nskin, bool)
        for part, ids in skins.items():
            self._person_skin[ids] = True
            if part == "torso" or part.startswith("leg"):
                self._axis_skin[ids] = True

    def _kind_mask(self, segment, kind, table):
        """구분 영상에서 kind(geom·skin) 화소 중 table[번호] 가 참인 곳."""
        ids, kinds = segment[..., 0], segment[..., 1]
        mask = (kinds == kind) & (ids >= 0)
        if len(table):
            mask[mask] = table[np.minimum(ids[mask], len(table) - 1)]
        else:
            mask[:] = False
        return mask

    def mask(self, segment):
        return (self._kind_mask(segment, self._geom_kind, self._person_geom)
                | self._kind_mask(segment, self._skin_kind, self._person_skin))

    def detect(self, segment, pose, data):
        mask = self.mask(segment)
        pixels = int(mask.sum())
        if pixels < self.settings.min_pixels:
            return None
        rows, cols = np.nonzero(mask)
        ids, kinds = segment[..., 0], segment[..., 1]
        geoms = (kinds == self._geom_kind) & (ids >= 0)
        skins = (kinds == self._skin_kind) & (ids >= 0)
        body = (self._kind_mask(segment, self._geom_kind, self._axis)
                | self._kind_mask(segment, self._skin_kind, self._axis_skin))
        body_rows, body_cols = np.nonzero(body)
        keypoints, parts = {}, {}
        for name, (geom, skin) in self._parts.items():
            part = (geoms & np.isin(ids, geom)) | (skins & np.isin(ids, skin))
            r, c = np.nonzero(part)
            if len(r):
                keypoints[name] = (float(c.mean()) + .5, float(r.mean()) + .5, True)
            else:
                keypoints[name] = (math.nan, math.nan, False)
            parts[name] = (r, c)
        return PersonDetection(box=(float(cols.min()), float(rows.min()), float(cols.max() + 1), float(rows.max() + 1)),
                               pixels=pixels, rows=rows, cols=cols, keypoints=keypoints, mask=mask,
                               body_rows=body_rows, body_cols=body_cols, parts=parts)


class BodyPrior:
    """사람 몸 비율 사전 지식: 몸 좌표계에서 머리·손 위치와 몸 길이 (사람 모델의 기본 자세에서 한 번 잰다).

    상태(위치·방향)가 아니라 체형만 쓴다 = 평균 체형을 아는 것과 같다. 팔을 휘저으면 손이 이 자리에서 벗어난다.
    손 = 머리 가운데 + 몸 방향(yaw)으로 돌린 "머리 → 손" 간격.
      머리 가운데: 보이는 머리 면은 카메라 쪽이므로 머리 반지름만큼 카메라 반대쪽으로 민다.
      몸 방향: 머리 가운데에 맞춘 몸 틀(몸통·양다리)을 돌려, 보이는 몸통·다리 점들과 가장 잘 겹치는 방향.
    몸통 가운데를 기준으로 쓰지 않는 이유 (2026-11-30 측정): 몸이 길어서 머리 쪽에서 보면 보이는 부분 가운데가
    6 m 에서 0.5 m 카메라 쪽으로 치우친다 (머리는 0.09 m). 머리·몸통 두 점으로 방향을 잡으면 손 오차 0.31 m.
    간격은 사람 모델의 처음 자세 그대로 월드 수평면에서 잰다. yaw = 처음 자세에서 수직축으로 돈 각.
    → 누워 뜬 사람이든 서서 허우적대는 사람이든 처음 자세를 유지하면 맞다. 예전엔 몸 좌표 xy 를 수평면으로 봐서
    서 있는 사람(몸 x 가 하늘)에서 손 추정이 어긋나 하나개 발사가 손에서 0.63 m 빗나갔다 (2026-12-01).
    """

    def __init__(self, world, yaw_step_deg=10.0):
        import mujoco

        model = world.model
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        body = model.body(config.Names.HUMAN_BODY).id
        origin = data.xpos[body].copy()

        def local(point):   # 처음 자세의 월드 축 그대로 (몸 원점 기준)
            return np.asarray(point) - origin

        head = model.geom(config.Names.HUMAN_HEAD_GEOM).id
        self.points = {"head": local(data.geom_xpos[head]),
                       "torso": local(data.geom_xpos[model.geom(config.Names.HUMAN_GEOM).id])}
        for name, site in (("hand_l", config.Names.HUMAN_GRIP_L_SITE), ("hand_r", config.Names.HUMAN_GRIP_R_SITE)):
            try:
                self.points[name] = local(data.site_xpos[model.site(site).id])
            except KeyError:
                pass
        axis_geoms = _axis_geoms(model, model.body_rootid[body])
        # 몸 틀: 몸통·다리 geom 의 경계 상자를 몸 좌표 xy 의 직사각형으로 (머리 가운데 기준). 한쪽 다리만 보여도 맞게
        centers, axes, halves = [], [], []
        for g in axis_geoms:
            center, half = model.geom_aabb[g][:3], model.geom_aabb[g][3:]
            rotation_g = data.geom_xmat[g].reshape(3, 3)
            centers.append(local(data.geom_xpos[g] + rotation_g @ center)[:2] - self.points["head"][:2])
            # geom 경계 상자의 세 축을 수평면에 투영 → 가장 긴 쪽을 길이 방향으로 하는 직사각형
            in_body = rotation_g
            vectors = [in_body[:2, i] * half[i] for i in range(3)]
            main = max(vectors, key=np.linalg.norm)
            axis_xy = main / max(np.linalg.norm(main), 1e-9)
            normal = np.array([-axis_xy[1], axis_xy[0]])
            axes.append(axis_xy)
            halves.append((sum(abs(v @ axis_xy) for v in vectors), sum(abs(v @ normal) for v in vectors)))
        self.box_centers, self.box_axes, self.box_halves = np.asarray(centers), np.asarray(axes), np.asarray(halves)
        self.head_radius = float(np.mean(model.geom_size[head][:2]))
        # 보이는 손 모양 → 잡는 점: 손 반지름만큼 카메라 반대쪽 + (손 모양 가운데 → 잡는 점) 간격 (몸 좌표)
        self.hand_radius, self.grip_offsets = {}, {}
        for side in ("l", "r"):
            geom = _hand_geoms(model, side)
            name = f"hand_{side}"
            if geom is None or name not in self.points:
                continue
            self.hand_radius[name] = float(np.mean(model.geom_size[geom][:2]))
            self.grip_offsets[name] = self.points[name][:2] - local(data.geom_xpos[geom])[:2]
        # 팔 방향: 머리 가운데 → 그 쪽 팔 geom 들 가운데의 수평 각 (몸통·다리가 물에 잠겨 안 보일 때 몸 방향)
        self.arm_angles = {}
        for side in ("l", "r"):
            arm = _arm_geoms(model, model.body_rootid[body], side)
            if len(arm):
                offset = local(data.geom_xpos[arm].mean(0))[:2] - self.points["head"][:2]
                self.arm_angles[f"arm_{side}"] = math.atan2(offset[1], offset[0])
        # 얼굴 방향: 머리카락 skin 가운데 → 얼굴 skin 가운데의 수평 각 (처음 자세의 skin 꼭짓점으로)
        self.face_angle = None
        skins = _person_skins(model)
        split = _face_hair_skins(model, skins["head"]) if "head" in skins else None
        if split is not None:
            # skin 도 장면에서 한 칸씩 차지한다 (geom 만 세면 "buffer is full" 경고)
            scene = mujoco.MjvScene(model, maxgeom=model.ngeom + model.nskin + 100)
            mujoco.mjv_updateScene(model, data, mujoco.MjvOption(), None, mujoco.MjvCamera(),
                                   mujoco.mjtCatBit.mjCAT_ALL, scene)
            verts = np.asarray(scene.skinvert).reshape(-1, 3)

            def center(ids):
                return np.concatenate([verts[model.skin_vertadr[i]:model.skin_vertadr[i] + model.skin_vertnum[i]]
                                       for i in ids]).mean(0)

            offset = center(split[0])[:2] - center(split[1])[:2]
            if np.linalg.norm(offset) > 1e-3:
                self.face_angle = math.atan2(offset[1], offset[0])
        self._yaws = np.radians(np.arange(0.0, 360.0, yaw_step_deg))

    @staticmethod
    def _push(point_xy, camera_xy, radius):
        point_xy = np.asarray(point_xy, float)
        away = point_xy - np.asarray(camera_xy, float)[:2]
        norm = np.linalg.norm(away)
        return point_xy if norm < 1e-6 else point_xy + radius * away / norm

    def head_center(self, head_xy, camera_xy):
        return self._push(head_xy, camera_xy, self.head_radius)

    def grip_from_seen_hand(self, name, hand_xy, camera_xy, yaw=None):
        """보이는 손 면 (월드 xy) → 잡는 점 (월드 xy). 몸 방향을 모르면 손 가운데까지만 고친다."""
        center = self._push(hand_xy, camera_xy, self.hand_radius.get(name, 0.0))
        if yaw is None or name not in self.grip_offsets:
            return center
        c, s = math.cos(yaw), math.sin(yaw)
        offset = self.grip_offsets[name]
        return center + np.array([c * offset[0] - s * offset[1], s * offset[0] + c * offset[1]])

    def _score(self, rel, yaws):
        """yaw 마다 몸 점 → 가장 가까운 몸 틀 직사각형 거리의 평균 (멀면 0.3 m 에서 자름)."""
        c, s = np.cos(yaws)[:, None], np.sin(yaws)[:, None]
        # 점을 몸 좌표로 (−yaw 회전): (K, N)
        bx = c * rel[:, 0] + s * rel[:, 1]
        by = -s * rel[:, 0] + c * rel[:, 1]
        dx = bx[..., None] - self.box_centers[:, 0]                      # (K, N, G)
        dy = by[..., None] - self.box_centers[:, 1]
        ax, ay = self.box_axes[:, 0], self.box_axes[:, 1]
        along, across = dx * ax + dy * ay, -dx * ay + dy * ax
        out_a = np.maximum(np.abs(along) - self.box_halves[:, 0], 0.0)
        out_c = np.maximum(np.abs(across) - self.box_halves[:, 1], 0.0)
        distance = np.hypot(out_a, out_c).min(-1)
        return np.minimum(distance, .3).mean(-1)

    def fit_yaw(self, head_xy, body_xy, min_points=8):
        """머리 가운데에 맞춘 몸 틀을 돌려 몸 점들(N, 2)과 가장 잘 겹치는 몸 yaw [rad]. 점이 적으면 None.
        한 줄 선분으로 맞추면 카메라 쪽 다리만 보여 10° 쯤 틀어졌다 (2026-11-30) → 양다리가 있는 틀로 맞춘다."""
        body_xy = np.asarray(body_xy, float)
        if len(body_xy) < min_points:
            return None
        rel = body_xy - np.asarray(head_xy, float)
        coarse = self._yaws
        best = coarse[int(np.argmin(self._score(rel, coarse)))]
        fine = best + np.radians(np.arange(-10.0, 10.5, 1.0))
        return float(fine[int(np.argmin(self._score(rel, fine)))])

    def yaw_from_arms(self, head_center_xy, arms, min_offset=0.1):
        """보이는 팔 점들 {arm_l/arm_r: 월드 xy} 과 머리 가운데로 몸 yaw [rad]. 쓸 팔이 없으면 None.

        서서 허우적대는 사람(하나개)은 몸통·다리가 물에 잠겨 fit_yaw 할 점이 없고 머리·팔만 보인다 (2026-12-02 측정:
        보이는 사람 화소의 약 10 % 가 팔). 왼팔·오른팔을 따로 알아서 좌우가 뒤바뀌지 않는다.
        팔 점이 머리에서 min_offset [m] 보다 가까우면 방향이 흔들려 안 쓴다. 두 팔이면 단위 벡터로 평균.
        """
        vectors = []
        for name, point in arms.items():
            if name not in self.arm_angles:
                continue
            offset = np.asarray(point, float)[:2] - np.asarray(head_center_xy, float)
            if np.linalg.norm(offset) < min_offset:
                continue
            yaw = math.atan2(offset[1], offset[0]) - self.arm_angles[name]
            vectors.append((math.cos(yaw), math.sin(yaw)))
        if not vectors:
            return None
        x, y = np.mean(vectors, axis=0)
        return math.atan2(y, x)

    def yaw_from_face(self, face_xy, hair_xy, min_offset=0.01):
        """보이는 얼굴·머리카락 점 (월드 xy) 으로 몸 yaw [rad]. 둘이 min_offset [m] 보다 가까우면 None.

        팔·몸통이 다 잠기고 머리만 보일 때 쓴다. 보이는 면 가운데끼리라 간격은 2 ~ 5 cm 로 작지만
        스테레오 오차는 한 장에 같은 비율이라 방향은 크게 흔들리지 않는다 (2026-12-10 측정: 10° 안).
        """
        if self.face_angle is None:
            return None
        offset = np.asarray(face_xy, float)[:2] - np.asarray(hair_xy, float)[:2]
        if np.linalg.norm(offset) < min_offset:
            return None
        return math.atan2(offset[1], offset[0]) - self.face_angle

    def place(self, name, head_center_xy, yaw):
        """머리 가운데 (월드 xy) 와 몸 yaw 로 관절점 name 의 월드 xy."""
        c, s = math.cos(yaw), math.sin(yaw)
        offset = self.points[name][:2] - self.points["head"][:2]
        return np.asarray(head_center_xy, float) + np.array([c * offset[0] - s * offset[1], s * offset[0] + c * offset[1]])


class StereoRange:
    """스테레오 카메라 거리: 깊이 영상 + 시차 오차.

    한 장에서 한 사람에게는 표준 정규 난수 하나를 뽑아 모든 점(머리·몸·손)에 같이 쓴다 (거리 × 같은 비율 오차).
    점마다 따로 뽑으면 머리와 몸이 서로 어긋나 몸 방향이 10 m 에서 40° 까지 틀어졌다 (2026-11-30).
    """

    def __init__(self, settings):
        self.settings = settings
        self.rng = np.random.default_rng(settings.seed)
        self._normal = 0.0

    def begin_frame(self):
        self._normal = float(self.rng.normal()) if self.settings.disparity_sigma_px > 0 else 0.0

    def sigma(self, depth, focal):
        s = self.settings
        return depth * depth * s.disparity_sigma_px / (focal * s.stereo_baseline)

    def _noisy(self, depth, focal):
        sigma = self.sigma(depth, focal)
        return max(.05, depth + self._normal * sigma), sigma

    def person(self, depth, pose, detection):
        """사람 보이는 면의 가운데 월드 점, 거리 오차 σ [m]. 거리가 max_range 보다 멀면 (None, σ)."""
        values = depth[detection.rows, detection.cols]
        z, sigma = self._noisy(float(np.median(values)), pose.focal)
        if z > self.settings.max_range:
            return None, sigma
        return pose.point(*detection.center, z), sigma

    def cloud(self, depth, pose, rows, cols, limit=400):
        """화소들의 월드 점 (N, 3). 많으면 고르게 limit 개만."""
        if len(rows) == 0:
            return np.zeros((0, 3))
        if len(rows) > limit:
            pick = np.linspace(0, len(rows) - 1, limit).astype(int)
            rows, cols = rows[pick], cols[pick]
        values = depth[rows, cols].astype(float)
        z = np.array([self._noisy(value, pose.focal)[0] for value in values])
        rays = np.stack([pose.axis_ray(c + .5, r + .5) for r, c in zip(rows, cols)])
        return pose.position + z[:, None] * rays

    def keypoint(self, depth, pose, detection, u, v, name=None):
        """관절점 월드 점. 부위 화소가 있으면 그 깊이 중앙값, 없으면 그 화소 둘레(3×3)의 사람 화소 깊이
        (뒤의 물·하늘 깊이를 섞지 않게). 없으면 None."""
        part = None if detection.parts is None else detection.parts.get(name)
        if part is not None and len(part[0]):
            z, _ = self._noisy(float(np.median(depth[part])), pose.focal)
            return pose.point(u, v, z)
        r = int(np.clip(v, 0, pose.height - 1))
        c = int(np.clip(u, 0, pose.width - 1))
        rows, cols = slice(max(0, r - 1), r + 2), slice(max(0, c - 1), c + 2)
        person = detection.person_mask(pose.height, pose.width)[rows, cols]
        if not person.any():
            return None
        z, _ = self._noisy(float(np.median(depth[rows, cols][person])), pose.focal)
        return pose.point(u, v, z)


class PersonTracker:
    """수평 위치·속도 칼만 필터 (등속 모델). 측정 = 월드 xy 와 그 오차 σ [m]."""

    def __init__(self, settings):
        self.settings = settings
        self.state = None            # (x, y, vx, vy)
        self.covariance = None
        self.time = None
        self.last_seen = None

    @property
    def started(self):
        return self.state is not None

    def position(self, time=None):
        if self.state is None:
            return None
        if time is None or self.time is None:
            return self.state[:2].copy()
        return self.state[:2] + self.state[2:] * max(0.0, time - self.time)

    def predict(self, time):
        if self.state is None:
            return
        dt = max(0.0, time - self.time)
        if dt == 0:
            return
        F = np.eye(4)
        F[0, 2] = F[1, 3] = dt
        G = np.array([[dt * dt / 2, 0], [0, dt * dt / 2], [dt, 0], [0, dt]])
        self.state = F @ self.state
        self.covariance = F @ self.covariance @ F.T + self.settings.process_accel ** 2 * G @ G.T
        self.time = time

    def update(self, time, measured_xy, sigma):
        sigma = self.settings.measure_sigma + sigma
        z = np.asarray(measured_xy, float)
        if self.state is None:
            self.state = np.array([z[0], z[1], 0.0, 0.0])
            self.covariance = np.diag([sigma ** 2, sigma ** 2, 1.0, 1.0])
            self.time = self.last_seen = time
            return
        self.predict(time)
        H = np.zeros((2, 4))
        H[0, 0] = H[1, 1] = 1
        S = H @ self.covariance @ H.T + np.eye(2) * sigma ** 2
        K = self.covariance @ H.T @ np.linalg.inv(S)
        self.state = self.state + K @ (z - H @ self.state)
        self.covariance = (np.eye(4) - K @ H) @ self.covariance
        self.last_seen = time


class PersonCamera:
    """회전대 카메라 + 정답 검출 + 스테레오 거리 + 추적. update(data) 를 매 스텝 불러도 update_hz 로만 그린다.

    initial_guess: 처음 볼 방향을 정할 대략의 사람 위치 (월드 xy, 예: 신고 위치). 정답 위치가 아니어도 된다.
    estimate(): 추적한 사람 위치 (월드 xy) / hand_estimate(name): 손 위치 (월드 xy).
    손 추정 순서: 최근에 손이 보였으면 그 추적값 → 머리와 몸 방향을 알면 몸 비율(BodyPrior)로 → 사람 위치.
    몸 방향은 장마다 맞춘 값을 단위 벡터로 평균 낸다 (yaw_smoothing).
    """

    def __init__(self, world, robot, *, settings=None, initial_guess=None, detector=None):
        self.world, self.robot = world, robot
        self.settings = PersonCameraSettings() if settings is None else settings
        self.gimbal = GimbalCamera(world, robot, self.settings)
        self.detector = TruthPersonDetector(world, self.settings) if detector is None else detector
        self.prior = BodyPrior(world)
        self.initial_guess = None if initial_guess is None else np.asarray(initial_guess, float)[:2]
        self.reset()

    def reset(self):
        data = self.world.data
        self.tracker = PersonTracker(self.settings)
        self.stereo = StereoRange(self.settings)
        self.detection = self.pose = None
        self.seen_points = {}
        self.keypoint_trackers = {}
        self.body_yaw = None
        self._yaw_vector = None
        self._yaw_time = None
        self.frames = self.seen_frames = 0
        self._next_time = float(data.time)
        heading = None
        if self.initial_guess is not None:
            offset = self.initial_guess - self.gimbal.mount(data)[:2]
            heading = math.atan2(offset[1], offset[0])
        self.gimbal.reset(data, heading)
        self._search_center = self.gimbal.pan
        self._search_phase = 0.0
        self._last_point = float(data.time)

    @property
    def seen(self):
        return self.tracker.started

    def estimate(self):
        return self.tracker.position(float(self.world.data.time))

    def keypoint_estimate(self, name):
        """최근(search_after_seconds 안)에 본 관절점의 추적 위치 (월드 xy), 없으면 None."""
        now = float(self.world.data.time)
        tracker = self.keypoint_trackers.get(name)
        if tracker is None or now - tracker.last_seen > self.settings.search_after_seconds:
            return None
        return tracker.position(now)

    def hand_estimate(self, name):
        """잡는 점(손 site) 추정 (월드 xy)."""
        now = float(self.world.data.time)
        recent = self._yaw_time is not None and now - self._yaw_time <= self.settings.search_after_seconds
        hand = self.keypoint_estimate(name)
        if hand is not None and self.pose is not None:
            return self.prior.grip_from_seen_hand(name, hand, self.pose.position, self.body_yaw if recent else None)
        head = self.keypoint_estimate("head")
        if head is not None and recent and name in self.prior.points and self.pose is not None:
            return self.prior.place(name, self.prior.head_center(head, self.pose.position), self.body_yaw)
        return self.estimate()

    def update(self, data):
        """때가 되면 한 장 그려 찾고, 추적을 갱신한다. 매번 고개를 돌린다. 이번에 그렸으면 True."""
        now = float(data.time)
        self.tracker.predict(now)
        for tracker in self.keypoint_trackers.values():
            tracker.predict(now)
        self._point(data, now)
        if now + 1e-12 < self._next_time:
            return False
        self._next_time = now + 1.0 / self.settings.update_hz
        capture = getattr(self.detector, 'capture', None)   # 색 영상을 쓰는 검출기는 스스로 그린다 (pose_detector)
        segment, depth, pose = self.gimbal.render(data) if capture is None else capture(self.gimbal, data)
        self.pose, self.frames = pose, self.frames + 1
        self.stereo.begin_frame()
        detection = self.detector.detect(segment, pose, data)
        self.detection = detection
        if detection is None:
            return True
        point, sigma = self.stereo.person(depth, pose, detection)
        if point is None:
            return True
        self.tracker.update(now, point[:2], sigma)
        self.seen_frames += 1
        self.seen_points = {}   # 이번 장에서 본 관절점 월드 점
        for name, (u, v, visible) in detection.keypoints.items():
            if not visible:
                continue
            point = self.stereo.keypoint(depth, pose, detection, u, v, name)
            if point is None:
                continue
            self.seen_points[name] = point
            distance = float(np.linalg.norm(point - pose.position))
            tracker = self.keypoint_trackers.setdefault(name, PersonTracker(self.settings))
            tracker.update(now, point[:2], self.stereo.sigma(distance, pose.focal))
        self._update_yaw(depth, pose, detection, now)
        return True

    def _update_yaw(self, depth, pose, detection, now):
        head = self.seen_points.get("head")
        if head is None:
            return
        rows = detection.rows if detection.body_rows is None else detection.body_rows
        cols = detection.cols if detection.body_cols is None else detection.body_cols
        body = self.stereo.cloud(depth, pose, rows, cols)
        head_center = self.prior.head_center(head[:2], pose.position)
        yaw = self.prior.fit_yaw(head_center, body[:, :2]) if detection.yaw is None else detection.yaw
        if yaw is None:   # 몸통·다리가 안 보이면 (물에 잠김) 머리 → 왼팔·오른팔 방향으로
            arms = {name: point[:2] for name, point in self.seen_points.items() if name.startswith("arm_")}
            yaw = self.prior.yaw_from_arms(head_center, arms)
        if yaw is None and "face" in self.seen_points and "hair" in self.seen_points:   # 머리만 보이면 얼굴 방향
            yaw = self.prior.yaw_from_face(self.seen_points["face"], self.seen_points["hair"])
        if yaw is None:
            return
        vector = np.array([math.cos(yaw), math.sin(yaw)])
        if self._yaw_vector is None:
            self._yaw_vector = vector
        else:
            a = self.settings.yaw_smoothing
            self._yaw_vector = (1 - a) * self._yaw_vector + a * vector
        self.body_yaw = math.atan2(self._yaw_vector[1], self._yaw_vector[0])
        self._yaw_time = now

    def _point(self, data, now):
        """추적 중이면 추정 위치를, 오래 못 봤으면 마지막 방향 둘레를 좌우로 훑고, 처음엔 initial_guess 쪽을 본다."""
        s = self.settings
        dt, self._last_point = max(0.0, now - self._last_point), now
        target = self.tracker.position(now)
        if target is None:
            target = self.initial_guess
        lost = self.tracker.started and now - self.tracker.last_seen > s.search_after_seconds
        if target is not None and not lost:
            point = np.array([target[0], target[1], config.WaterParams.SURFACE_Z])
            self.gimbal.look_at(data, point)
            mount = self.gimbal.mount(data)
            self._search_center = math.atan2(point[1] - mount[1], point[0] - mount[0])
            self._search_phase = 0.0
            return
        # 훑기: 중심 ± search_half_width, 가장 빠를 때 search_rate
        width = math.radians(s.search_half_width_deg)
        self._search_phase += math.radians(s.search_rate_deg) / width * dt
        self.gimbal.turn_toward(data, self._search_center + width * math.sin(self._search_phase), 0.0)

    def readings(self):
        estimate = self.estimate()
        return dict(person_seen=self.detection is not None, person_frames=self.seen_frames,
                    person_estimate=None if estimate is None else estimate.tolist(),
                    gimbal_pan=self.gimbal.pan, gimbal_tilt=self.gimbal.tilt)

    def close(self):
        self.gimbal.close()
        if hasattr(self.detector, 'close'):
            self.detector.close()
