"""한 번 그려 구분·깊이 영상을 같이 읽어도 따로 두 번 그린 것과 같은지 (camera_render.py)."""
import numpy as np
import pytest

mujoco = pytest.importorskip('mujoco')

from sim.robot.camera_render import render_segment_depth

SCENE = """
<mujoco>
  <worldbody>
    <light pos="0 0 5"/>
    <geom type="plane" size="5 5 .1"/>
    <geom type="box" pos="1 0 .5" size=".3 .3 .5"/>
    <geom type="sphere" pos="-.5 .8 .4" size=".4"/>
    <body pos="0 -1 .3"><freejoint/><geom type="capsule" size=".1 .3"/></body>
    <camera name="eye" pos="0 -4 2" xyaxes="1 0 0 0 .45 .9"/>
  </worldbody>
</mujoco>
"""


def _renderer(model):
    try:
        return mujoco.Renderer(model, 60, 80)
    except Exception:   # 화면 장치(OpenGL)가 없는 환경
        pytest.skip('카메라 영상을 그릴 OpenGL 이 없음')


def test_one_pass_equals_two_passes():
    model = mujoco.MjModel.from_xml_string(SCENE)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    renderer = _renderer(model)
    try:
        renderer.update_scene(data, 'eye')
        renderer.enable_segmentation_rendering()
        segment = renderer.render().copy()
        renderer.disable_segmentation_rendering()
        renderer.enable_depth_rendering()
        depth = renderer.render().copy()
        renderer.disable_depth_rendering()
        one_segment, one_depth = render_segment_depth(renderer)
        assert np.array_equal(one_segment, segment)
        assert np.array_equal(one_depth, depth)
        assert len(np.unique(segment[..., 0])) >= 4   # 바닥·상자·공·캡슐이 실제로 보인다
        # 다음 render() 는 다시 색 영상 (켜 둔 모드가 남지 않는다)
        assert renderer.render().shape == (60, 80, 3)
    finally:
        renderer.close()
