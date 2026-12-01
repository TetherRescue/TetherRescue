"""기록 후 재생 (담당: 동경): 계산과 화면 그리기를 떼어 시연을 부드럽게 본다.

계산하면서 바로 그리면 물 힘 계산(파이썬)이 실시간을 겨우 따라가서 화면이 끊긴다 (2026-12-01 측정: 월미도
waves 정답 조준 실시간 x1.3, 카메라 조준 x0.84). 그래서 먼저 화면 없이 끝까지 계산하며 장면을 기록하고,
재생할 때는 기록한 상태만 되돌려 그린다.

한 장면에 기록하는 것 (화면에 보이는 것은 이것뿐이다):
  - data.qpos (배·사람·구명환 위치)와 data.time (파도 수면은 시각만으로 다시 계산한다)
  - data.mocap_pos·mocap_quat (물리 없이 움직이는 몸체: 하나개 물놀이 사람 등. 있을 때만)
  - 장면마다 따로 그리는 그림 조각 (줄·허우적대는 팔·글자 등, user_scn 에 넣는 형상과 글자)
  - 실행 중 바뀌는 색 (geom_rgba·tendon_rgba: 줄 숨기기, 허우적댈 때 팔 숨기기). 바뀐 장면에서만 저장
"""
import json

import mujoco
import numpy as np

MAX_DRAWN = 2000   # 한 장면에 그리는 그림 조각 상한 (줄 64개 + 팔·물방울 수십 개)


class Recording:
    """장면 목록. capture() 로 쌓고 save()/load() 로 파일에 쓰고 읽고, apply()/draw() 로 되돌린다."""

    def __init__(self, model, meta=None):
        self.model = model
        self.meta = dict(meta or {})
        self.times, self.qpos = [], []
        self.mocap_pos, self.mocap_quat = [], []
        self.labels = []         # 장면마다 그림 조각 글자 목록 (빈 글자 포함, drawn 과 같은 순서)
        self.drawn = []          # 장면마다 (n, 20) float32 = type, size 3, pos 3, mat 9, rgba 4
        self.color_frames, self.colors = [], []   # 색이 바뀐 장면 번호, 그때의 색 전체
        self.extra = {}          # 쓰는 쪽이 붙이는 배열 (카메라 표시 등): 이름 → 목록
        self._scene = mujoco.MjvScene(model, maxgeom=MAX_DRAWN)
        self._color = None
        self._shown_color = None

    def __len__(self):
        return len(self.times)

    @property
    def duration(self):
        return float(self.times[-1]) if len(self) else 0.

    # ── 기록 ──
    def _colors_now(self):
        return np.concatenate([self.model.geom_rgba.ravel(), self.model.tendon_rgba.ravel()]).astype(np.float32)

    def capture(self, data, draw=None):
        """지금 장면을 기록한다. draw(scene) 는 화면에서 user_scn 에 그리는 것과 같은 그림을 scene 에 넣는다."""
        scene = self._scene
        scene.ngeom = 0
        if draw is not None:
            draw(scene)
        rows = np.empty((scene.ngeom, 20), np.float32)
        labels = []
        for k in range(scene.ngeom):
            g = scene.geoms[k]
            rows[k, 0] = g.type
            rows[k, 1:4], rows[k, 4:7], rows[k, 7:16], rows[k, 16:20] = g.size, g.pos, g.mat.ravel(), g.rgba
            labels.append(g.label)
        self.drawn.append(rows)
        self.labels.append(labels)
        color = self._colors_now()   # 그림 함수가 색을 바꿀 수 있어 그린 뒤에 본다
        if self._color is None or not np.array_equal(color, self._color):
            self.color_frames.append(len(self.times))
            self.colors.append(color)
            self._color = color
        self.times.append(float(data.time))
        self.qpos.append(data.qpos.astype(np.float64).copy())
        if self.model.nmocap:
            self.mocap_pos.append(data.mocap_pos.astype(np.float32).copy())
            self.mocap_quat.append(data.mocap_quat.astype(np.float32).copy())

    def add_extra(self, name, value):
        self.extra.setdefault(name, []).append(value)

    # ── 파일 ──
    def save(self, path):
        counts = np.array([len(rows) for rows in self.drawn], np.int32)
        drawn = np.concatenate(self.drawn) if counts.sum() else np.zeros((0, 20), np.float32)
        extra = {f"extra_{name}": np.asarray(values) for name, values in self.extra.items()}
        if self.mocap_pos:
            extra.update(mocap_pos=np.asarray(self.mocap_pos), mocap_quat=np.asarray(self.mocap_quat))
        labels = [label for frame in self.labels for label in frame]
        extra['labels'] = np.asarray(labels if labels else [''], dtype=str)
        np.savez_compressed(path, times=np.asarray(self.times), qpos=np.asarray(self.qpos), drawn=drawn,
                            drawn_counts=counts, color_frames=np.asarray(self.color_frames, np.int32),
                            colors=np.asarray(self.colors, np.float32), meta=np.array(json.dumps(self.meta)), **extra)

    @staticmethod
    def read_meta(path):
        with np.load(path) as file:
            return json.loads(str(file["meta"]))

    @classmethod
    def load(cls, path, model):
        with np.load(path) as file:
            recording = cls(model, json.loads(str(file["meta"])))
            if file["qpos"].shape[1] != model.nq:
                raise ValueError(f"기록의 qpos 크기 {file['qpos'].shape[1]} 가 모델 nq {model.nq} 와 다릅니다 (다른 장면 기록?)")
            recording.times = list(file["times"])
            recording.qpos = list(file["qpos"])
            ends = np.cumsum(file["drawn_counts"])
            recording.drawn = np.split(file["drawn"], ends[:-1]) if len(ends) else []
            if "labels" in file.files and ends.size and ends[-1]:
                flat = list(file["labels"])
                recording.labels = [flat[a:b] for a, b in zip(np.r_[0, ends[:-1]], ends)]
            else:
                recording.labels = [[''] * len(rows) for rows in recording.drawn]
            if "mocap_pos" in file.files:
                recording.mocap_pos, recording.mocap_quat = list(file["mocap_pos"]), list(file["mocap_quat"])
            recording.color_frames = list(file["color_frames"])
            recording.colors = list(file["colors"])
            recording.extra = {key[len("extra_"):]: list(file[key]) for key in file.files if key.startswith("extra_")}
        return recording

    # ── 재생 ──
    def frame_at(self, time):
        """시각 time [s] 에 보여 줄 장면 번호 (그 시각 이전의 마지막 장면)."""
        return int(np.clip(np.searchsorted(self.times, time, side="right") - 1, 0, len(self) - 1))

    def apply(self, data, frame):
        """기록한 장면 frame 의 상태로 data(와 바뀐 색)를 되돌린다. 물리 계산은 하지 않는다."""
        model = self.model
        data.qpos[:] = self.qpos[frame]
        data.qvel[:] = 0
        if self.mocap_pos:
            data.mocap_pos[:] = self.mocap_pos[frame]
            data.mocap_quat[:] = self.mocap_quat[frame]
        data.time = self.times[frame]
        mujoco.mj_forward(model, data)
        change = int(np.searchsorted(self.color_frames, frame, side="right") - 1)
        if change >= 0 and change != self._shown_color:
            color = self.colors[change]
            n = model.ngeom * 4
            model.geom_rgba[:] = color[:n].reshape(-1, 4)
            model.tendon_rgba[:] = color[n:].reshape(-1, 4)
            self._shown_color = change

    def draw(self, scene, frame):
        """장면 frame 의 그림 조각을 scene(user_scn) 에 넣는다."""
        rows = self.drawn[frame][:scene.maxgeom]
        labels = self.labels[frame] if frame < len(self.labels) else []
        for k, row in enumerate(rows):
            mujoco.mjv_initGeom(scene.geoms[k], int(row[0]), row[1:4].astype(np.float64), row[4:7].astype(np.float64),
                                row[7:16].astype(np.float64), row[16:20])
            scene.geoms[k].label = str(labels[k]) if k < len(labels) else ''
        scene.ngeom = len(rows)

    def extra_index(self, frames_name, frame):
        """extra 기록 중 장면 frame 이전의 마지막 번호. frames_name = 기록한 장면 번호 목록의 이름 (없으면 None)."""
        index = int(np.searchsorted(self.extra[frames_name], frame, side="right") - 1)
        return None if index < 0 else index
