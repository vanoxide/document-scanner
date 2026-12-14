"""Physically exact synthetic photos: a ray tracer for a table with 3D ellipsoid produce.

Every pixel's ray goes through a real lens model (K + radial/tangential distortion), and is
intersected analytically with each fruit (an ellipsoid resting on the table) and with the table
plane. So the true size of every fruit is known exactly and the camera has real distortion that
calibration must recover.
"""
import cv2
import numpy as np

from sizer import CALIB, CALIB_SQ, CARD, CARD_SQ

W, H = 1280, 960
K_TRUE = np.array([[1050.0, 0, 652.0], [0, 1050.0, 471.0], [0, 0, 1]])
DIST_TRUE = np.array([-0.14, 0.08, 0.0008, -0.0005, 0.0])
TEX = 4  # px per mm of table textures

_rays = None


def rays():
    """Undistorted normalised ray direction for every pixel (computed once)."""
    global _rays
    if _rays is None:
        u, v = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
        und = cv2.undistortPoints(np.stack([u, v], -1).reshape(-1, 1, 2), K_TRUE, DIST_TRUE).reshape(H, W, 2)
        _rays = np.dstack([und, np.ones((H, W))])
    return _rays


def look_at(cam_pos, target):
    f = target - cam_pos
    f /= np.linalg.norm(f)
    right = np.cross(f, [0, 0, 1.0])
    if np.linalg.norm(right) < 1e-6:
        right = np.array([1.0, 0, 0])
    right /= np.linalg.norm(right)
    down = np.cross(f, right)
    R = np.stack([right, down, f])  # rows: camera axes in world coords (world->cam)
    return R, -R @ cam_pos


def board_texture(cols, rows, sq, margin):
    """Chessboard with (cols x rows) inner corners, square size sq mm, white margin, at TEX px/mm.
    Returns texture and the world (mm) position of its top-left corner relative to the first inner corner."""
    nx, ny = cols + 1, rows + 1
    w, h = int((nx * sq + 2 * margin) * TEX), int((ny * sq + 2 * margin) * TEX)
    t = np.full((h, w), 245, np.uint8)
    for j in range(ny):
        for i in range(nx):
            if (i + j) % 2 == 0:
                x0, y0 = int((margin + i * sq) * TEX), int((margin + j * sq) * TEX)
                t[y0:y0 + int(sq * TEX), x0:x0 + int(sq * TEX)] = 20
    origin = -np.array([margin + sq, margin + sq])
    return cv2.cvtColor(t, cv2.COLOR_GRAY2BGR), origin


def render(R, t, table_fn, fruits=(), light=np.array([0.3, -0.4, 0.86]), rng=None):
    """table_fn(X, Y) -> BGR colours of the table at world mm coordinates."""
    d_cam = rays().reshape(-1, 3)
    C = -R.T @ t
    d = d_cam @ R  # world ray directions
    s_plane = -C[2] / d[:, 2]
    P = C + s_plane[:, None] * d
    img = table_fn(P[:, 0], P[:, 1]).astype(np.float32)
    # soft contact shadows
    for f in fruits:
        dx, dy = P[:, 0] - f["x"] - 0.25 * f["c"], P[:, 1] - f["y"] + 0.35 * f["c"]
        ca, sa = np.cos(f["yaw"]), np.sin(f["yaw"])
        u, v = ca * dx + sa * dy, -sa * dx + ca * dy
        r = (u / (f["a"] * 1.05)) ** 2 + (v / (f["b"] * 1.05)) ** 2
        img *= (1 - 0.45 * np.clip(1.4 - r, 0, 1))[:, None]
    best = np.full(len(d), np.inf)
    for f in fruits:
        ca, sa = np.cos(f["yaw"]), np.sin(f["yaw"])
        Rz = np.array([[ca, sa, 0], [-sa, ca, 0], [0, 0, 1]])  # world -> fruit local
        ctr = np.array([f["x"], f["y"], f["c"]])
        o = Rz @ (C - ctr)
        dl = d @ Rz.T
        sc = np.array([f["a"], f["b"], f["c"]])
        o2, d2 = o / sc, dl / sc
        A = (d2 ** 2).sum(1)
        B = 2 * d2 @ o2
        Cq = o2 @ o2 - 1
        disc = B ** 2 - 4 * A * Cq
        hit = disc > 0
        s = np.where(hit, (-B - np.sqrt(np.maximum(disc, 0))) / (2 * A), np.inf)
        closer = hit & (s > 0) & (s < best) & (s < s_plane)
        if not closer.any():
            continue
        best[closer] = s[closer]
        pl = o2 + s[closer, None] * d2[closer]                 # point on unit sphere (local)
        n = (pl / sc) @ Rz                                     # normal back to world
        n /= np.linalg.norm(n, axis=1, keepdims=True)
        lam = np.clip(n @ (light / np.linalg.norm(light)), 0, 1)
        view = -d[closer] / np.linalg.norm(d[closer], axis=1, keepdims=True)
        half = (light / np.linalg.norm(light)) + view
        half /= np.linalg.norm(half, axis=1, keepdims=True)
        spec = np.clip((n * half).sum(1), 0, 1) ** 40 * f.get("gloss", 0.5)
        col = np.array(f["col"], np.float32)
        # mottled skin texture
        tex = 1 + 0.06 * np.sin(pl[:, 0] * 23 + pl[:, 1] * 17) * np.sin(pl[:, 2] * 19)
        img[closer] = col * (0.28 + 0.72 * lam)[:, None] * tex[:, None] + 255 * spec[:, None]
    img = img.reshape(H, W, 3)
    if rng is not None:
        img += rng.normal(0, 2.5, img.shape)
    return np.clip(img, 0, 255).astype(np.uint8)


def texture_lookup(tex, origin, background):
    """Return table_fn: a texture placed at world origin (mm) over a uniform background colour."""
    rgba = np.dstack([tex.astype(np.float32), np.ones(tex.shape[:2], np.float32)])

    def fn(X, Y):
        n = len(X)
        cols = 1024  # cv2.remap needs maps under 32767 rows: lay the points out as a 2-D grid
        pad = (-n) % cols
        u = np.r_[(X - origin[0]) * TEX, np.full(pad, -10)].astype(np.float32).reshape(-1, cols)
        v = np.r_[(Y - origin[1]) * TEX, np.full(pad, -10)].astype(np.float32).reshape(-1, cols)
        samp = cv2.remap(rgba, u, v, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        samp = samp.reshape(-1, 4)[:n]
        a = samp[:, 3:4]
        return samp[:, :3] * a + np.array(background, np.float32) * (1 - a)
    return fn


# ------------------------------------------------------------------ datasets
def calibration_views(n=14, seed=0):
    rng = np.random.default_rng(seed)
    tex, origin = board_texture(*CALIB, CALIB_SQ, 15)
    fn = texture_lookup(tex, origin, (90, 100, 110))
    centre = np.array([(CALIB[0] - 1) * CALIB_SQ / 2, (CALIB[1] - 1) * CALIB_SQ / 2, 0])
    views = []
    while len(views) < n:
        az, el = rng.uniform(0, 2 * np.pi), np.deg2rad(rng.uniform(45, 88))
        dist = rng.uniform(380, 560)
        cam = centre + dist * np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
        R, t = look_at(cam, centre + np.r_[rng.normal(0, 35, 2), 0])
        img = render(R, t, fn, rng=rng)
        if cv2.findChessboardCorners(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), CALIB)[0]:
            views.append(img)
    return views


PRODUCE = {
    "date": dict(a=(17, 23), ratio=(0.5, 0.6), col=(25, 55, 95), gloss=0.6),
    "lemon": dict(a=(28, 37), ratio=(0.75, 0.85), col=(30, 200, 235), gloss=0.3),
    "tomato": dict(a=(24, 38), ratio=(0.9, 1.0), col=None, gloss=0.8),
}
TOMATO_COL = {"green (unripe)": (60, 170, 110), "orange (turning)": (25, 120, 235), "red (ripe)": (35, 35, 200)}


def produce_photo(seed):
    rng = np.random.default_rng(seed)
    tex, origin = board_texture(*CARD, CARD_SQ, 6)
    paper = tuple(rng.uniform(150, 235, 3))
    fn = texture_lookup(tex, origin, paper)
    fruits = []
    for _ in range(200):
        if len(fruits) >= int(rng.integers(4, 8)):
            break
        kind = rng.choice(list(PRODUCE))
        p = PRODUCE[kind]
        a = rng.uniform(*p["a"])
        b = a * rng.uniform(*p["ratio"])
        c = b * rng.uniform(0.85, 1.0)
        x, y = rng.uniform(-70, 190), rng.uniform(-110, 150)
        r = max(a, b) + 10
        if -16 - r < x < 66 + r and -16 - r < y < 46 + r:
            continue  # keep the reference card (and its white border) clear
        if any(np.hypot(x - f["x"], y - f["y"]) < a + max(f["a"], f["b"]) + 6 for f in fruits):
            continue
        ripe = rng.choice(list(TOMATO_COL)) if kind == "tomato" else None
        col = TOMATO_COL[ripe] if ripe else p["col"]
        fruits.append(dict(kind=str(kind), ripeness=ripe, x=x, y=y, a=a, b=b, c=c, yaw=rng.uniform(0, np.pi),
                           col=tuple(np.clip(np.array(col) * rng.uniform(0.9, 1.1, 3), 0, 255)), gloss=p["gloss"]))
    target = np.array([60.0, 20.0, 0])
    az, el = rng.uniform(0, 2 * np.pi), np.deg2rad(rng.uniform(55, 89))
    d = rng.uniform(330, 420)
    cam = target + d * np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
    R, t = look_at(cam, target)
    return render(R, t, fn, fruits, rng=rng), fruits, (R, t)
