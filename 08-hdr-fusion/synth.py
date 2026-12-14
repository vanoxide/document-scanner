"""Synthetic high-dynamic-range scenes with known radiance, shot as a hand-held bracket.

A dim room with a bright window (sky, sun, clouds) and a lamp: about 15 stops between the darkest
shadow and the sun. A simulated camera with a non-linear (filmic S-shaped) response, shot noise,
read noise and 8-bit quantisation takes 5 exposures 2 stops apart, moving a few pixels between shots.
"""
import cv2
import numpy as np

W, H = 640, 440
TIMES = [1 / 1000, 1 / 250, 1 / 60, 1 / 15, 1 / 4]


def camera_curve(x):
    """Scene exposure (linear, any scale) -> pixel value 0..1. A smooth filmic S-curve."""
    x = np.maximum(x, 0)
    y = x / (x + 0.18)                 # highlight roll-off
    return np.clip(y ** (1 / 1.9) * 1.04 - 0.02, 0, 1)


def scene(seed):
    rng = np.random.default_rng(seed)
    M = 24  # margin for hand-held shifts
    h, w = H + 2 * M, W + 2 * M
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    # room: warm walls, dim, with large-scale shading and texture
    base = np.array(rng.uniform([0.5, 0.6, 0.8], [0.8, 0.9, 1.0]), np.float32)
    shade = 0.6 + 0.4 * np.exp(-((xx - w * 0.6) ** 2 + (yy - h * 0.3) ** 2) / (2 * (w * 0.5) ** 2))
    noise = cv2.GaussianBlur(rng.normal(0, 1, (h, w)).astype(np.float32), (0, 0), 3)
    rad = (base[None, None] * (shade * (1 + 0.15 * noise))[..., None] * 1.5).astype(np.float32)
    # floor
    floor = yy > h * 0.72
    rad[floor] = rad[floor] * 0.45 * (1 + 0.25 * np.sin(xx[floor] / 9))[..., None]
    # bookshelf with coloured books in the darkest corner
    x0, y0 = int(w * 0.05), int(h * 0.18)
    rad[y0:y0 + int(h * 0.5), x0:x0 + int(w * 0.22)] *= 0.25
    for r in range(4):
        x = x0 + 4
        while x < x0 + int(w * 0.22) - 10:
            bw = int(rng.integers(6, 16))
            col = rng.uniform(0.2, 1.0, 3) * 0.25
            yt = y0 + r * int(h * 0.125)
            rad[yt + int(rng.integers(5, 20)):yt + int(h * 0.12), x:x + bw - 2] = col
            x += bw
    # window: sky gradient, clouds, the sun
    wx0, wy0, wx1, wy1 = int(w * 0.42), int(h * 0.12), int(w * 0.9), int(h * 0.6)
    sy = (yy[wy0:wy1, wx0:wx1] - wy0) / (wy1 - wy0)
    sky = np.stack([200 - 80 * sy, 120 - 30 * sy, 60 + 10 * sy], -1).astype(np.float32)
    cl = cv2.GaussianBlur(rng.normal(0, 1, (wy1 - wy0, wx1 - wx0)).astype(np.float32), (0, 0), 14)
    cl = np.clip((cl - 0.02) * 30, 0, 1)[..., None]
    sky = sky * (1 - cl) + 450 * cl
    sx, ssy = rng.uniform(0.2, 0.8) * (wx1 - wx0), rng.uniform(0.15, 0.5) * (wy1 - wy0)
    d = np.hypot(xx[wy0:wy1, wx0:wx1] - wx0 - sx, yy[wy0:wy1, wx0:wx1] - wy0 - ssy)
    sky += (30000 * np.exp(-(d / 9) ** 2) + 1500 * np.exp(-(d / 40) ** 2))[..., None]
    # buildings silhouette outside
    for _ in range(5):
        bx = int(rng.integers(0, wx1 - wx0 - 40))
        bh = int(rng.uniform(0.2, 0.5) * (wy1 - wy0))
        sky[-bh:, bx:bx + int(rng.integers(30, 80))] = rng.uniform(25, 60) * np.array([1, 1, 1.1])
    rad[wy0:wy1, wx0:wx1] = sky
    # window frame (cross bars)
    rad[wy0 - 6:wy1 + 6, wx0 - 6:wx0] = rad[wy0 - 6:wy1 + 6, wx1:wx1 + 6] = 0.6
    rad[(wy0 + wy1) // 2 - 3:(wy0 + wy1) // 2 + 3, wx0:wx1] = 0.5
    rad[wy0:wy1, (wx0 + wx1) // 2 - 3:(wx0 + wx1) // 2 + 3] = 0.5
    # lamp with glowing shade
    lx, ly = int(w * rng.uniform(0.3, 0.38)), int(h * 0.5)
    dl = np.hypot(xx - lx, (yy - ly) * 1.4)
    rad += (60 * np.exp(-(dl / 14) ** 2) + 3 * np.exp(-(dl / 90) ** 2))[..., None] * np.array([0.5, 0.85, 1.0])
    return rad.astype(np.float32)  # BGR radiance, relative units


def bracket(seed, shift=6):
    """Return (8-bit frames, times, true radiance of the reference (middle) frame, shifts)."""
    rng = np.random.default_rng(seed + 1000)
    rad = scene(seed)
    M = 24
    frames, shifts = [], []
    mid = len(TIMES) // 2
    for i, t in enumerate(TIMES):
        dx, dy = (0, 0) if i == mid else tuple(int(v) for v in rng.integers(-shift, shift + 1, 2))
        shifts.append((dx, dy))
        crop = rad[M + dy:M + dy + H, M + dx:M + dx + W]
        e = crop * t * 3.0
        e = e + rng.normal(0, 1, e.shape) * np.sqrt(e * 2e-4) + rng.normal(0, 3e-4, e.shape)  # shot + read noise
        frames.append(np.clip(np.round(camera_curve(e) * 255), 0, 255).astype(np.uint8))
    return frames, TIMES, rad[M:M + H, M:M + W], shifts
