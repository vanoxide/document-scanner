"""Procedural wide 'skyline' scene + overlapping photos of it with exact ground-truth homographies.

Each photo sees a window of the scene through its own homography (small rotation, perspective
tilt and zoom) and has its own exposure, like handheld phone shots. photo(p) = scene(H_i p).
"""
import cv2
import numpy as np

PW, PH = 720, 540  # photo size


def make_scene(rng, w=3600, h=900):
    yy = np.linspace(0, 1, h)[:, None, None]
    sky = (np.array([235, 200, 150]) * (1 - yy) + np.array([180, 140, 90]) * yy)
    img = np.repeat(sky, w, axis=1).astype(np.uint8)
    # distant hills
    xs = np.arange(w)
    hill = (0.55 * h + 40 * np.sin(xs / 210.0 + rng.uniform(0, 6)) + 25 * np.sin(xs / 77.0)).astype(int)
    for x in range(w):
        img[hill[x]:, x] = (90, 130, 100)
    # buildings with irregular windows, signs and texture
    x = 0
    while x < w:
        bw, bh = int(rng.uniform(80, 240)), int(rng.uniform(0.25, 0.7) * h)
        col = rng.uniform(60, 210, 3)
        cv2.rectangle(img, (x, h - bh), (x + bw, h), col.tolist(), -1)
        for wy in range(h - bh + 15, h - 20, int(rng.uniform(22, 40))):
            for wx in range(x + 10, x + bw - 15, int(rng.uniform(18, 34))):
                if rng.random() < 0.75:
                    c = (rng.uniform(30, 255, 3)).tolist()
                    cv2.rectangle(img, (wx, wy), (wx + int(rng.uniform(6, 14)), wy + int(rng.uniform(8, 16))), c, -1)
        if rng.random() < 0.5:
            cv2.putText(img, "".join(rng.choice(list("ABCDEFGHKMNPRSTUVWXYZ0123456789"), 4)),
                        (x + 8, h - bh - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.9, rng.uniform(0, 255, 3).tolist(), 2)
        x += bw + int(rng.uniform(0, 40))
    # trees / clutter in the foreground
    for _ in range(140):
        cx, cy = int(rng.uniform(0, w)), int(rng.uniform(0.8 * h, h))
        cv2.circle(img, (cx, cy), int(rng.uniform(8, 30)), rng.uniform(20, 120, 3).tolist(), -1)
    # natural multi-scale texture (brick, foliage, haze) instead of per-pixel noise,
    # which would not survive resampling and gives no repeatable features
    tex = np.zeros(img.shape[:2], np.float32)
    for sigma, amp in [(1.5, 10), (4, 14), (12, 18)]:
        n = cv2.GaussianBlur(rng.normal(0, 1, img.shape[:2]).astype(np.float32), (0, 0), sigma)
        tex += amp * n / (n.std() + 1e-6)
    img = img.astype(np.float32) + tex[..., None]
    return np.clip(img, 0, 255).astype(np.uint8)


def photo_homography(cx, cy, rng):
    """Maps photo pixel -> scene pixel, centred on (cx, cy)."""
    a = np.deg2rad(rng.uniform(-4, 4))
    s = rng.uniform(0.95, 1.08)
    R = np.array([[s * np.cos(a), -s * np.sin(a), 0], [s * np.sin(a), s * np.cos(a), 0], [0, 0, 1]])
    P = np.array([[1, 0, 0], [0, 1, 0], [rng.uniform(-1.5e-4, 1.5e-4), rng.uniform(-1.5e-4, 1.5e-4), 1]])
    C = np.array([[1, 0, -PW / 2], [0, 1, -PH / 2], [0, 0, 1]])
    Tc = np.array([[1, 0, cx], [0, 1, cy], [0, 0, 1]])
    return Tc @ R @ P @ C


def make_set(seed, n=5, overlap=0.4):
    rng = np.random.default_rng(seed)
    scene = make_scene(rng)
    step = PW * (1 - overlap)
    photos, Hs = [], []
    x0 = PW / 2 + 40
    for i in range(n):
        H = photo_homography(x0 + i * step, scene.shape[0] / 2 + rng.uniform(-30, 30), rng)
        ph = cv2.warpPerspective(scene, H, (PW, PH), flags=cv2.WARP_INVERSE_MAP | cv2.INTER_LINEAR)
        gain = rng.uniform(0.78, 1.22)  # auto-exposure differs per shot
        ph = np.clip(ph.astype(np.float32) * gain + rng.normal(0, 2, ph.shape), 0, 255).astype(np.uint8)
        photos.append(ph)
        Hs.append(H)
    return scene, photos, Hs
