"""하나개 물 화면 효과의 텍스처를 코드로 만든다 (파일 없이 메모리에서 바로 모델에 넣음).

tools/splash_lab/sprites.py (물보라 조각) 와 tools/my_lab/beach_fx.py (해변 물색 띠·레이스 거품) 의 그림을
옮겼다 (2026-12-03). 시드와 그림 순서가 같아 실험실과 같은 그림이 나온다.
그림은 한 번 만들면 프로세스 안에서 다시 쓴다 (처음부터 다시 하기마다 새로 그리지 않게).

  물보라 (splash_fx)  : foam (수면 거품), drop0~2 (물방울 무리), sheet0~1 (물막 조각), mist0~1 (물안개)
  해변 (beach_fx)     : beach_ramp (수심 → 색 띠), beach_lace0~2 (레이스 거품)
"""

import functools
import struct
import zlib

import mujoco
import numpy as np

SPRITE_SIZE = 256
# tools/splash_lab/sprites.NAMES 순서 그대로 (그림마다 시드 = 1000 + 이 순서 번호). puff·burst 는 쓰지 않지만
# 순서 번호를 맞추려고 남겨 둔다.
_SPLASH_ORDER = ('puff', 'burst', 'foam', 'drop0', 'drop1', 'drop2', 'sheet0', 'sheet1', 'mist0', 'mist1')
SPRITE_NAMES = ('foam', 'drop0', 'drop1', 'drop2', 'sheet0', 'sheet1', 'mist0', 'mist1')

# 해변 물색 띠 (u, rgb): u = 0 마른 모래, U_WET 물가 (물이 막 얇아진 곳), 1 = 바다 색 (coast_map 모래·바다 색에 맞춤)
U_WET = 0.12
# 젖은 모래 색은 쓰지 않는다 (2026-12-03): 0 ~ U_WET 은 마른 모래 색 그대로 → 물가 칸에 어두운 선이 생기지 않는다
RAMP = ((0.00, (.86, .78, .55)), (U_WET - .005, (.86, .78, .55)), (U_WET + .01, (.76, .70, .54)),
        (0.30, (.58, .66, .56)), (0.50, (.30, .60, .57)), (0.72, (.14, .47, .49)), (1.00, (.06, .32, .45)))
BEACH_NAMES = ('beach_ramp', 'beach_lace0', 'beach_lace1', 'beach_lace2')
_LACE_SEEDS = {'beach_lace0': 11, 'beach_lace1': 23, 'beach_lace2': 37}


# ── PNG ───────────────────────────────────────────────────────
def _png(img):
    """uint8 (h, w, 3|4) → PNG 바이트."""
    h, w, c = img.shape
    raw = b''.join(b'\x00' + img[i].tobytes() for i in range(h))

    def chunk(tag, data):
        return struct.pack('>I', len(data)) + tag + data + struct.pack('>I', zlib.crc32(tag + data) & 0xffffffff)
    color = {3: 2, 4: 6}[c]
    return (b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', struct.pack('>IIBBBBB', w, h, 8, color, 0, 0, 0))
            + chunk(b'IDAT', zlib.compress(raw, 6)) + chunk(b'IEND', b''))


def _rgba(alpha, shade):
    rgb = np.clip(np.stack([shade * 0.97, shade * 0.99, shade], -1) * 255, 0, 255)
    return np.concatenate([rgb, (alpha * 255)[..., None]], -1).astype(np.uint8)


# ── 물보라 조각 (tools/splash_lab/sprites.py) ──────────────────
def _value_noise(n, cells, rng):
    g = rng.random((cells + 1, cells + 1))
    t = np.linspace(0, cells, n, endpoint=False)
    i = t.astype(int)
    f = t - i
    f = f * f * (3 - 2 * f)
    a, b = g[np.ix_(i, i)], g[np.ix_(i, i + 1)]
    c, d = g[np.ix_(i + 1, i)], g[np.ix_(i + 1, i + 1)]
    fx, fy = f[None, :], f[:, None]
    return (a * (1 - fx) + b * fx) * (1 - fy) + (c * (1 - fx) + d * fx) * fy


def _fbm(n, rng, octaves=(4, 8, 16, 32)):
    out = sum(_value_noise(n, c, rng) / (k + 1) for k, c in enumerate(octaves))
    return (out - out.min()) / (out.max() - out.min())


def _smooth(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0, 1)
    return t * t * (3 - 2 * t)


def _grid(n):
    v = np.linspace(-1, 1, n)
    return np.meshgrid(v, v)          # x: 왼→오, y: 위→아래 (이미지 행 방향)


def _make_foam(rng, n=SPRITE_SIZE):
    x, y = _grid(n)
    r = np.hypot(x, y)
    n1 = _fbm(n, rng, (8, 16, 32, 64))
    n2 = _fbm(n, rng, (5, 10, 20, 40))
    veins = 1 - _smooth(0.0, 0.07, np.abs(n2 - 0.5))        # 거품 사이 그물 무늬
    blobs = _smooth(0.55, 0.75, n1)
    edge = np.clip(1 - r ** 3, 0, 1)
    alpha = np.clip(0.75 * veins + 0.6 * blobs, 0, 1) * edge
    return alpha, 0.92 + 0.08 * n1


def _dots(alpha, rng, n_dots, spread, rad_range, center=(0.0, 0.0), squash=1.0):
    """alpha 위에 부드러운 물방울 점들을 찍는다. 좌표는 -1..1."""
    n = alpha.shape[0]
    px = np.arange(n)
    for _ in range(n_dots):
        r = abs(rng.normal(0, spread))
        a = rng.uniform(0, 2 * np.pi)
        cx, cy = center[0] + r * np.cos(a), center[1] + r * np.sin(a) * squash
        rad = rng.uniform(*rad_range)
        col, row = (cx + 1) / 2 * (n - 1), (1 - cy) / 2 * (n - 1)
        rp = rad * n / 2 + 2
        r0, r1 = int(max(row - rp, 0)), int(min(row + rp + 1, n))
        c0, c1 = int(max(col - rp, 0)), int(min(col + rp + 1, n))
        if r0 >= r1 or c0 >= c1:
            continue
        dd = np.hypot(px[c0:c1][None, :] - col, px[r0:r1][:, None] - row) / (rad * n / 2)
        alpha[r0:r1, c0:c1] = np.maximum(alpha[r0:r1, c0:c1], np.clip(1.25 - dd, 0, 1) * rng.uniform(.65, 1))
    return alpha


def _make_drops(rng, n=128):
    """물방울 무리: 가운데 몇 개 크고, 바깥으로 작은 방울이 흩어짐."""
    alpha = np.zeros((n, n))
    _dots(alpha, rng, 6, 0.18, (0.10, 0.18))
    _dots(alpha, rng, 40, 0.45, (0.03, 0.08))
    edge = np.clip(1 - np.hypot(*_grid(n)) ** 4, 0, 1)
    return alpha * edge, 0.92 + 0.08 * _fbm(n, rng, (4, 8))


def _make_sheet(rng, n=128):
    """물막 조각: 위아래로 긴 덩어리 + 위쪽 끝에서 떨어져 나가는 방울 (진행 방향 = 그림 위쪽)."""
    x, y = _grid(n)
    noise = _fbm(n, rng, (4, 8, 16, 32))
    body = np.clip(1 - np.hypot(x / 0.32, (y + 0.15) / 0.75), 0, 1)
    alpha = _smooth(0.15, 0.55, body * (0.55 + 0.9 * noise))
    _dots(alpha, rng, 18, 0.22, (0.03, 0.08), center=(0.0, 0.62), squash=0.6)
    return np.clip(alpha, 0, 1), 0.9 + 0.1 * noise


def _make_mist(rng, n=128):
    """옅은 물안개: 성기고 가장자리가 부드러움."""
    x, y = _grid(n)
    noise = _fbm(n, rng, (3, 6, 12, 24))
    base = np.clip(1 - np.hypot(x, y) / 0.95, 0, 1)
    alpha = _smooth(0.1, 0.7, base * (0.5 + 0.9 * noise)) * base ** 0.6 * 0.8
    return alpha, 0.9 + 0.1 * noise


_SPRITE_MAKERS = {'foam': _make_foam, 'drop': _make_drops, 'sheet': _make_sheet, 'mist': _make_mist}


# ── 해변 (tools/my_lab/beach_fx.py) ────────────────────────────
def _ramp(width=256, height=4):
    u = np.linspace(0, 1, width)
    us = np.array([p[0] for p in RAMP])
    rgb = np.stack([np.interp(u, us, [p[1][k] for p in RAMP]) for k in range(3)], -1)
    return np.repeat((rgb * 255).round().astype(np.uint8)[None], height, axis=0)


def _worley(n, cells, rng):
    """F1, F2 거리 (이어 붙여도 이음새 없음). n x n 그림에 cells x cells 개의 흔들린 점."""
    pts = (np.stack(np.meshgrid(np.arange(cells), np.arange(cells)), -1).reshape(-1, 2)
           + rng.uniform(0.1, 0.9, (cells * cells, 2))) / cells
    yy, xx = (np.mgrid[0:n, 0:n] + 0.5) / n
    best1 = np.full((n, n), 9.0)
    best2 = np.full((n, n), 9.0)
    for ox in (-1, 0, 1):
        for oy in (-1, 0, 1):
            for px, py in pts + (ox, oy):
                d = np.hypot(xx - px, yy - py)
                best2 = np.where(d < best1, best1, np.minimum(best2, d))
                best1 = np.minimum(best1, d)
    return best1 * cells, best2 * cells


def _lace(seed, n=192):
    """흰 레이스 거품: 어두운 구멍 둘레의 굵은 거품 띠, 둥글고 들쭉날쭉한 윤곽 (모양은 alpha)."""
    rng = np.random.default_rng(seed)
    f1, f2 = _worley(n, 7, rng)
    g1, g2 = _worley(n, 15, rng)
    h1, h2 = _worley(n, 3, rng)
    width = 0.42 + 0.30 * (h1 / h1.max())
    rim = np.clip(1 - (f2 - f1) / width, 0, 1) ** 0.7
    fine = np.clip(1 - (g2 - g1) / 0.35, 0, 1)                # 띠 안의 작은 거품 구멍
    lace = np.clip(1.15 * rim - 0.35 * (1 - fine) * rim, 0, 1)
    lace *= np.clip(rng.normal(1.0, 0.12, (n, n)), 0.6, 1.2)
    yy, xx = (np.mgrid[0:n, 0:n] + 0.5) / n * 2 - 1
    r = np.hypot(xx, yy * 1.05) + 0.12 * (f1 / 1.0 - 0.5)    # 들쭉날쭉한 윤곽
    mask = np.clip((1.0 - r) / 0.35, 0, 1) ** 1.5
    alpha = np.clip(lace * mask * 1.25, 0, 1)
    img = np.zeros((n, n, 4), np.uint8)
    img[..., :3] = (np.clip(0.93 + 0.07 * lace, 0, 1) * 255).astype(np.uint8)[..., None]
    img[..., 3] = (alpha * 255).astype(np.uint8)
    return img


@functools.lru_cache(maxsize=None)
def png_bytes(name):
    """그림 이름 → PNG 바이트 (프로세스 안에서 한 번만 만든다)."""
    if name in _SPLASH_ORDER:
        rng = np.random.default_rng(1000 + _SPLASH_ORDER.index(name))
        return _png(_rgba(*_SPRITE_MAKERS[name.rstrip('0123456789')](rng)))
    if name == 'beach_ramp':
        return _png(_ramp())
    if name in _LACE_SEEDS:
        return _png(_lace(_LACE_SEEDS[name]))
    raise KeyError(name)


def add_textures(spec, names, *, prefix=''):
    """이름마다 2D 텍스처 + 같은 이름 재질을 spec 에 넣는다. 재질 이름 = prefix + name. 재질 객체 dict 를 돌려준다."""
    assets = dict(spec.assets)
    mats = {}
    for name in names:
        key = prefix + name
        file = f'{key}.png'
        data = png_bytes(name)
        assets[file] = data
        rgba = data[25] == 6                            # IHDR 색 형식 6 = RGBA
        spec.add_texture(name=key, type=mujoco.mjtTexture.mjTEXTURE_2D, file=file, nchannel=4 if rgba else 3)
        mat = spec.add_material(name=key)
        mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = key
        mats[name] = mat
    spec.assets = assets
    return mats
