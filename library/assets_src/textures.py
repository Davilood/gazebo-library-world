# SPDX-FileCopyrightText: 2026 David Martín Fortea
# SPDX-License-Identifier: Apache-2.0
"""Procedural, seamless (tileable) PBR textures for the library models.

Pure NumPy, so it runs inside Blender's bundled Python. Every texture returns a dict with
  albedo    (H, W, 3) float32 in [0, 1], sRGB
  roughness (H, W)    float32 in [0, 1]
  height    (H, W)    float32, used to derive the normal map
and normal_from_height() turns the height into an OpenGL-style (glTF) tangent-space normal map.
All noise is built in the frequency domain, so every texture tiles perfectly.
"""
import numpy as np


# --------------------------------------------------------------------------
# Noise helpers (all periodic)
# --------------------------------------------------------------------------
def _freqs(h, w):
    fy = np.fft.fftfreq(h)[:, None] * h
    fx = np.fft.fftfreq(w)[None, :] * w
    return fx, fy


def noise(h, w, seed, scale=8.0, sx=1.0, sy=1.0, octaves_falloff=1.6):
    """Tileable fractal noise in [0, 1]. scale = feature count across the tile;
    sx/sy stretch the features (sx > sy gives streaks along x)."""
    rng = np.random.default_rng(seed)
    white = rng.standard_normal((h, w))
    fx, fy = _freqs(h, w)
    f = np.sqrt((fx / sx) ** 2 + (fy / sy) ** 2)
    f[0, 0] = 1.0
    spectrum = 1.0 / (1.0 + (f / scale) ** 2) ** (octaves_falloff / 2 + 0.5)
    spectrum[0, 0] = 0.0
    n = np.real(np.fft.ifft2(np.fft.fft2(white) * spectrum))
    n -= n.min()
    return (n / max(n.max(), 1e-9)).astype(np.float32)


def normal_from_height(height, strength=2.0):
    """Tangent-space normal map (OpenGL / glTF convention), periodic gradients."""
    h, w = height.shape
    dx = (np.roll(height, -1, axis=1) - np.roll(height, 1, axis=1)) * 0.5 * w / 256.0
    dy = (np.roll(height, -1, axis=0) - np.roll(height, 1, axis=0)) * 0.5 * h / 256.0
    nx, ny, nz = -dx * strength, dy * strength, np.ones_like(height)
    ln = np.sqrt(nx * nx + ny * ny + nz * nz)
    n = np.stack([nx / ln, ny / ln, nz / ln], axis=-1)
    return (n * 0.5 + 0.5).astype(np.float32)


def _tint(base, color, amount):
    """base: (H, W) in [0,1] variation -> RGB around `color` (+/- amount)."""
    c = np.asarray(color, np.float32)[None, None, :]
    return np.clip(c * (1.0 + (base[..., None] - 0.5) * 2.0 * amount), 0.0, 1.0)


def _lerp(a, b, t):
    return a + (b - a) * t


# --------------------------------------------------------------------------
# Materials. `color` is the mean linear-ish RGB colour (0-1) the model asks for.
# Texture u (columns) runs along the length of the part (wood grain follows u).
# --------------------------------------------------------------------------
def wood(color, n=512, seed=1, rings=9.0):
    """Quarter-sawn wood: nearly straight growth lines across v, fine fibres along u."""
    warp = noise(n, n, seed, scale=1.5, sx=8.0, sy=1.0)
    fibres = noise(n, n, seed + 1, scale=110, sx=40.0, sy=0.5)
    v = np.linspace(0, 1, n, endpoint=False, dtype=np.float32)[:, None]
    ring = 0.5 + 0.5 * np.sin(2 * np.pi * (v * rings + warp * 0.35))
    ring = ring ** 6
    base = 0.55 + 0.16 * ring - 0.22 * (fibres - 0.5) + 0.08 * (noise(n, n, seed + 2, scale=3) - 0.5)
    albedo = _tint(np.clip(base, 0, 1), color, 0.38)
    rough = np.clip(0.55 + 0.25 * fibres - 0.1 * ring, 0, 1)
    height = 0.6 * fibres + 0.4 * ring
    return dict(albedo=albedo, roughness=rough, height=height, normal_strength=1.2)


def planks(color, n=1024, seed=3, rows=8, cols=2):
    """Wooden floor planks along u (tile = 4 m x 1.44 m when mapped by the builders)."""
    out = np.zeros((n, n), np.float32)
    rng = np.random.default_rng(seed)
    w = wood((1, 1, 1), n=n, seed=seed + 10, rings=14.0)
    grain = w["albedo"][..., 0]
    grain = 0.5 + (grain - grain.mean()) / (4 * grain.std() + 1e-6)
    row_h = n // rows
    tone = np.zeros((n, n), np.float32)
    gaps = np.ones((n, n), np.float32)
    for r in range(rows):
        y0 = r * row_h
        offset = rng.integers(0, n)
        seg = n // cols
        for c in range(cols):
            x0 = (offset + c * seg) % n
            xs = (np.arange(seg) + x0) % n
            t = rng.uniform(-0.12, 0.12)
            tone[y0:y0 + row_h][:, xs] = t
            gaps[y0:y0 + row_h][:, xs[:3]] = 0.35                         # butt joint
        gaps[y0:y0 + 2, :] = 0.3                                            # long joint
    out = np.clip((grain + tone) * gaps + 0.5 * (1 - gaps) * 0, 0, 1)
    albedo = _tint(out, color, 0.35)
    rough = np.clip(0.45 + 0.2 * (1 - gaps) + 0.1 * noise(n, n, seed + 4, scale=30), 0, 1)
    height = 0.7 * gaps + 0.3 * grain
    return dict(albedo=albedo, roughness=rough, height=height, normal_strength=2.5)


def fabric(color, n=512, seed=5, threads=96):
    """Woven upholstery: fine weave plus soft mottling."""
    x = np.linspace(0, 1, n, endpoint=False, dtype=np.float32)
    X, Y = np.meshgrid(x, x)
    warp = 0.5 + 0.5 * np.sin(2 * np.pi * X * threads)
    weft = 0.5 + 0.5 * np.sin(2 * np.pi * Y * threads)
    checker = (np.floor(X * threads) + np.floor(Y * threads)) % 2
    weave = np.where(checker > 0, warp, weft)
    mottle = noise(n, n, seed, scale=5)
    base = 0.55 + 0.3 * weave + 0.25 * (mottle - 0.5)
    albedo = _tint(np.clip(base, 0, 1), color, 0.22)
    rough = np.clip(0.85 + 0.1 * weave, 0, 1)
    return dict(albedo=albedo, roughness=rough, height=weave, normal_strength=0.8)


def leather(color, n=512, seed=6):
    grain = noise(n, n, seed, scale=80)
    cells = noise(n, n, seed + 1, scale=25)
    base = 0.6 + 0.25 * (cells - 0.5) - 0.2 * (grain > 0.7)
    albedo = _tint(np.clip(base, 0, 1), color, 0.3)
    rough = np.clip(0.45 + 0.25 * grain, 0, 1)
    return dict(albedo=albedo, roughness=rough, height=0.5 * grain + 0.5 * cells, normal_strength=1.0)


def carpet(color, n=512, seed=7):
    loops = noise(n, n, seed, scale=140)
    patches = noise(n, n, seed + 1, scale=4)
    base = 0.55 + 0.45 * loops * 0.7 + 0.2 * (patches - 0.5)
    albedo = _tint(np.clip(base, 0, 1), color, 0.35)
    rough = np.full((n, n), 0.97, np.float32)
    return dict(albedo=albedo, roughness=rough, height=loops, normal_strength=1.5)


def plaster(color, n=512, seed=8):
    a = noise(n, n, seed, scale=10)
    b = noise(n, n, seed + 1, scale=90)
    base = 0.5 + 0.2 * (a - 0.5) + 0.15 * (b - 0.5)
    albedo = _tint(base, color, 0.08)
    rough = np.clip(0.88 + 0.08 * b, 0, 1)
    return dict(albedo=albedo, roughness=rough, height=0.3 * a + 0.7 * b, normal_strength=0.4)


def brushed_metal(color, n=512, seed=9):
    streaks = noise(n, n, seed, scale=200, sx=40.0, sy=0.5)
    blotch = noise(n, n, seed + 1, scale=4)
    base = 0.5 + 0.35 * (streaks - 0.5) + 0.1 * (blotch - 0.5)
    albedo = _tint(base, color, 0.12)
    rough = np.clip(0.28 + 0.2 * streaks, 0, 1)
    return dict(albedo=albedo, roughness=rough, height=streaks, normal_strength=0.3, metallic=0.9)


def painted(color, n=256, seed=10, rough=0.5):
    """Powder-coated / painted surface: almost flat, faint orange-peel."""
    peel = noise(n, n, seed, scale=60)
    albedo = _tint(0.5 + 0.1 * (peel - 0.5), color, 0.05)
    r = np.clip(rough + 0.08 * (peel - 0.5), 0, 1)
    return dict(albedo=albedo, roughness=r, height=peel, normal_strength=0.25)


def plastic(color, n=256, seed=11, rough=0.45):
    return painted(color, n, seed, rough)


def terracotta(color, n=512, seed=12):
    a = noise(n, n, seed, scale=12)
    speck = (noise(n, n, seed + 1, scale=200) > 0.78).astype(np.float32)
    base = 0.55 + 0.25 * (a - 0.5) - 0.25 * speck
    albedo = _tint(np.clip(base, 0, 1), color, 0.3)
    rough = np.full((n, n), 0.9, np.float32)
    return dict(albedo=albedo, roughness=rough, height=a + 0.3 * speck, normal_strength=0.8)


def soil(color=(0.2, 0.14, 0.09), n=256, seed=13):
    a = noise(n, n, seed, scale=60)
    albedo = _tint(a, color, 0.5)
    return dict(albedo=albedo, roughness=np.full((n, n), 1.0, np.float32), height=a, normal_strength=2.0)


def bark(color, n=512, seed=14):
    """Bark with ridges along v (texture v runs up the trunk)."""
    ridges = noise(n, n, seed, scale=30, sx=0.25, sy=6.0)
    fine = noise(n, n, seed + 1, scale=120)
    base = 0.35 + 0.5 * ridges + 0.15 * fine
    albedo = _tint(np.clip(base, 0, 1), color, 0.5)
    return dict(albedo=albedo, roughness=np.full((n, n), 0.95, np.float32),
                height=ridges + 0.3 * fine, normal_strength=3.0)


def leaf(color, n=256, seed=15):
    """One leaf: u along the leaf, v across it. Midrib and side veins."""
    x = np.linspace(0, 1, n, dtype=np.float32)
    U, V = np.meshgrid(x, x)
    mid = np.exp(-((V - 0.5) / 0.012) ** 2)
    side = np.exp(-(np.sin(2 * np.pi * (U * 7 - np.abs(V - 0.5) * 3.0)) ** 2) / 0.01) * (np.abs(V - 0.5) < 0.45)
    edge = np.clip((0.5 - np.abs(V - 0.5)) * 8, 0, 1)
    mott = noise(n, n, seed, scale=10)
    base = 0.55 + 0.25 * (mott - 0.5) + 0.25 * mid + 0.1 * side - 0.15 * (1 - edge) + 0.1 * (U - 0.5)
    albedo = _tint(np.clip(base, 0, 1), color, 0.45)
    rough = np.clip(0.55 - 0.15 * mid, 0, 1)
    return dict(albedo=albedo, roughness=rough, height=mid + 0.4 * side, normal_strength=1.5)


def foliage(color, n=512, seed=16):
    """Clumps of leaves seen from afar (tree crowns)."""
    a = noise(n, n, seed, scale=50)
    b = noise(n, n, seed + 1, scale=12)
    base = 0.3 + 0.6 * (a > 0.45) * a + 0.25 * b
    albedo = _tint(np.clip(base, 0, 1), color, 0.5)
    return dict(albedo=albedo, roughness=np.full((n, n), 0.75, np.float32), height=a, normal_strength=2.5)


def paving(color, n=1024, seed=17, tiles=5):
    """Square paving slabs (tile = 2 m, so 0.4 m slabs) with mortar joints and tone variation."""
    rng = np.random.default_rng(seed)
    cell = n // tiles
    tone = rng.uniform(-0.1, 0.1, (tiles, tiles)).astype(np.float32)
    idx = np.arange(n) // cell
    T = tone[idx[:, None] % tiles, idx[None, :] % tiles]
    p = np.arange(n) % cell
    joint = ((p < 4) | (p > cell - 4))
    J = (joint[:, None] | joint[None, :]).astype(np.float32)
    grit = noise(n, n, seed + 1, scale=150)
    base = 0.55 + T + 0.15 * (grit - 0.5) - 0.3 * J
    albedo = _tint(np.clip(base, 0, 1), color, 0.4)
    rough = np.clip(0.85 + 0.1 * J, 0, 1)
    return dict(albedo=albedo, roughness=rough, height=(1 - J) + 0.2 * grit, normal_strength=3.0)


def grass(color, n=1024, seed=18):
    blades = noise(n, n, seed, scale=300)
    patches = noise(n, n, seed + 1, scale=5)
    base = 0.5 + 0.35 * (blades - 0.5) + 0.25 * (patches - 0.5)
    albedo = _tint(np.clip(base, 0, 1), color, 0.45)
    return dict(albedo=albedo, roughness=np.full((n, n), 0.95, np.float32), height=blades, normal_strength=1.5)


def glass(color, n=64, seed=19):
    return dict(albedo=_tint(np.full((n, n), 0.5, np.float32), color, 0.0),
                roughness=np.full((n, n), 0.05, np.float32), height=np.zeros((n, n), np.float32),
                normal_strength=0.0, alpha=0.28)


def paper(color=(0.93, 0.9, 0.82), n=256, seed=20):
    """Page edges of a closed book: fine lines along u."""
    x = np.linspace(0, 1, n, endpoint=False, dtype=np.float32)
    lines = 0.5 + 0.5 * np.sin(2 * np.pi * x * 90)[:, None] * np.ones((1, n), np.float32)
    base = 0.75 + 0.15 * lines + 0.1 * noise(n, n, seed, scale=20)
    albedo = _tint(np.clip(base, 0, 1), color, 0.15)
    return dict(albedo=albedo, roughness=np.full((n, n), 0.9, np.float32), height=lines, normal_strength=0.6)


def book_spines(color, n=512, seed=21, designs=8):
    """Atlas of `designs` spine layouts side by side along u (each column is one spine,
    v runs from the bottom to the top of the book): coloured cloth with lighter bands
    and a label block, tinted with the cover colour."""
    rng = np.random.default_rng(seed)
    cloth = noise(n, n, seed, scale=120)
    img = np.full((n, n), 0.55, np.float32) + 0.12 * (cloth - 0.5)
    v = np.linspace(0, 1, n, endpoint=False)
    colw = n // designs
    for d in range(designs):
        c0, c1 = d * colw, (d + 1) * colw
        kind = rng.integers(0, 4)
        def band(a, b, val):
            m = (v >= a) & (v < b)
            img[m, c0:c1] = val
        if kind in (0, 2):
            band(0.06, 0.09, 0.95); band(0.91, 0.94, 0.95)
        if kind in (1, 2):
            band(0.12, 0.16, 0.85); band(0.84, 0.88, 0.85)
        if kind in (0, 1, 3):                                               # title label
            a = rng.uniform(0.45, 0.6)
            band(a, a + rng.uniform(0.12, 0.25), 0.92 if kind != 3 else 0.35)
        lines = rng.integers(2, 5)
        for k in range(lines):                                              # small text marks
            a = rng.uniform(0.25, 0.8)
            m = (v >= a) & (v < a + 0.012)
            img[m, c0 + colw // 4:c1 - colw // 4] = 0.98
        img[:, c0:c0 + 2] = 0.35                                            # spine edges
        img[:, c1 - 2:c1] = 0.35
    albedo = _tint(np.clip(img, 0, 1), color, 0.6)
    rough = np.clip(0.75 - 0.35 * (img > 0.8), 0, 1)
    return dict(albedo=albedo, roughness=rough, height=img, normal_strength=0.8)


def screen(color=(0.06, 0.08, 0.12), n=256, seed=22, windows=3):
    """Monitor showing a desktop: dark background with a few lighter windows (emissive)."""
    rng = np.random.default_rng(seed)
    img = np.zeros((n, n, 3), np.float32) + np.asarray(color, np.float32)
    if windows == 0:                       # wallpaper: soft vertical gradient
        img *= (0.7 + 0.6 * np.linspace(0, 1, n, dtype=np.float32))[:, None, None]
    for _ in range(windows):
        x0, y0 = rng.integers(10, n // 2, 2)
        w, h = rng.integers(n // 4, n // 2, 2)
        img[y0:y0 + h, x0:x0 + w] = rng.uniform(0.5, 0.9, 3) * 0.6
        img[y0:y0 + 10, x0:x0 + w] = (0.2, 0.35, 0.6)
    img[n - 14:, :] = (0.15, 0.17, 0.22)
    return dict(albedo=img, roughness=np.full((n, n), 0.1, np.float32), height=np.zeros((n, n), np.float32),
                normal_strength=0.0, emissive=True)


def keyboard(color=(0.08, 0.08, 0.09), n=256, seed=23):
    """Key grid seen from above (u along the keyboard)."""
    img = np.full((n, n), 0.25, np.float32)
    rows, cols = 5, 15
    for r in range(rows):
        for c in range(cols):
            y0 = int(n * (0.08 + r * 0.17)); x0 = int(n * (0.02 + c * 0.0647))
            img[y0:y0 + int(n * 0.13), x0:x0 + int(n * 0.055)] = 0.6
    albedo = _tint(img, color, 0.9)
    return dict(albedo=albedo, roughness=np.full((n, n), 0.6, np.float32), height=img, normal_strength=2.0)


def magazine_covers(n=512, seed=24, count=6):
    """Atlas of magazine covers side by side along u."""
    rng = np.random.default_rng(seed)
    img = np.zeros((n, n, 3), np.float32)
    w = n // count
    for k in range(count):
        base = rng.uniform(0.2, 0.9, 3)
        img[:, k * w:(k + 1) * w] = base
        img[int(n * 0.8):int(n * 0.92), k * w + 6:(k + 1) * w - 6] = 0.95            # masthead
        y0 = rng.integers(int(n * 0.2), int(n * 0.5))
        img[y0:y0 + int(n * 0.3), k * w + 10:(k + 1) * w - 10] = rng.uniform(0.1, 0.9, 3)
    return dict(albedo=img, roughness=np.full((n, n), 0.35, np.float32), height=np.zeros((n, n), np.float32),
                normal_strength=0.0)
