"""카메라 영상 그리기 도우미 (담당: 동경). 장애물 카메라·사람 카메라가 같이 쓴다.

MuJoCo Renderer 로 구분 영상과 깊이 영상을 따로 render() 하면 같은 장면을 두 번 그린다.
그런데 깊이 그리기는 이미 구분 색(mjRND_SEGMENT·IDCOLOR)으로 그려지므로, 한 번 그린 뒤
색 버퍼까지 읽으면 두 영상이 다 나온다. 결과는 따로 그린 것과 같고 그리는 시간은 절반 (2026-12-03 측정:
장애물 카메라 20 → 11 ms, 사람 카메라 26 → 17 ms, 하나개).
"""
import mujoco
import numpy as np


def _current_context(context):
    """지금 잡혀 있는 GL 문맥을 되돌리는 함수. context 자신이거나 잡힌 것이 없으면 None."""
    if type(context).__module__.endswith('egl'):
        from mujoco import egl

        gl = egl.EGL
        gl.eglBindAPI(gl.EGL_OPENGL_API)   # GLContext.free() 의 eglReleaseThread 가 기본값(ES)으로 되돌려 놓는다
        current = gl.eglGetCurrentContext()
        if not current or current.address == context._context.address:
            return None

        def restore():
            gl.eglBindAPI(gl.EGL_OPENGL_API)
            gl.eglMakeCurrent(egl.EGL_DISPLAY, gl.EGL_NO_SURFACE, gl.EGL_NO_SURFACE, current)
        return restore
    if type(context).__module__.endswith('glfw'):
        import ctypes
        import glfw

        address = lambda window: ctypes.cast(window, ctypes.c_void_p).value
        current = glfw.get_current_context()
        if not current or address(current) == address(context._context):
            return None
        return lambda: glfw.make_context_current(current)
    return None


class Renderer(mujoco.Renderer):
    """닫을 때 다른 Renderer 를 망가뜨리지 않는 mujoco.Renderer. 프로젝트에서는 이것을 쓴다.

    mujoco.Renderer.close() 는 자기 GL 문맥을 잡지 않고 버퍼를 지운다. 버퍼 번호는 문맥마다 1 부터 매겨져서,
    그때 잡혀 있던 다른 Renderer 의 같은 번호 버퍼가 지워진다. 그 Renderer 는 이후 엉뚱한 화소를 읽어
    render_segment_depth 의 table[ids] 에서 IndexError 가 난다 (2026-12-23 재현: 60번 중 60번, 문맥을 잡고 닫으면 0번).
    close() 를 부르지 않고 버린 Renderer 도 가비지 수거 때 (__del__) 아무 때나 닫히므로, 닫은 뒤 원래 문맥을 되돌린다.
    """

    def close(self):
        context = getattr(self, '_gl_context', None)
        if not context:
            super().close()
            return
        restore = _current_context(context)
        context.make_current()
        try:
            super().close()
        finally:
            if restore is not None:
                restore()


def render_segment_depth(renderer):
    """update_scene 을 마친 renderer 로 한 번 그려 (구분 영상 (H, W, 2) = 물체 번호·종류, 깊이 (H, W) [m])."""
    renderer.enable_depth_rendering()
    try:
        depth = renderer.render()
    finally:
        renderer.disable_depth_rendering()
    color = np.empty((renderer.height, renderer.width, 3), np.uint8)
    # 읽기 직전에 이 renderer 의 GL 문맥을 다시 잡는다: render() 와 읽기 사이에 다른 Renderer 가 가비지 수거되면
    #   close() 가 그 문맥을 current 로 바꿔 놓아, 엉뚱한 버퍼(실제 색)를 읽고 table[ids] 가 터진다
    #   (2026-12-10: 전체 테스트에서만 IndexError 4278912 = 피부색 0x414A80)
    if renderer._gl_context:
        renderer._gl_context.make_current()
    mujoco.mjr_readPixels(color, None, renderer._rect, renderer._mjr_context)   # 방금 그린 구분 색
    color = np.flipud(color)   # OpenGL 은 아래 줄부터 읽는다 (Renderer.render 와 같게 뒤집기)
    ids = color.astype(np.uint32)
    ids = ids[..., 0] + ids[..., 1] * (1 << 8) + ids[..., 2] * (1 << 16)
    # 구분 번호(segid + 1) → (물체 번호, 종류). 0 = 배경 → (-1, -1). Renderer.render 의 구분 영상과 같은 표
    scene = renderer.scene
    table = np.full((scene.ngeom + 1, 2), -1, np.int32)
    for geom in scene.geoms[:scene.ngeom]:
        if geom.segid != -1:
            table[geom.segid + 1] = geom.objid, geom.objtype
    return table[ids], depth
