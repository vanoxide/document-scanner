"""Synthetic overhead-ish photos of coins on a table, with an ArUco marker and exact ground truth.

The table is drawn top-down in millimetres, then 'photographed' through a homography with up to
~30 deg of camera tilt, plus lighting gradient, shadows and noise.
"""
import cv2
import numpy as np

from coins import ARUCO, COINS, MARKER_MM

TABLE_MM = (300, 220)
RES = 6  # px per mm for the top-down drawing

GOLD = np.array([60, 165, 215], np.float32)    # BGR brass
SILVER = np.array([190, 190, 185], np.float32)


def draw_coin(canvas, cx, cy, kind, rng):
    spec = COINS[kind]
    r = spec["mm"] / 2 * RES
    h, w = canvas.shape[:2]
    yy, xx = np.ogrid[:h, :w]
    d = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
    # shadow
    sh = np.sqrt((xx - cx - 6) ** 2 + (yy - cy - 8) ** 2) < r
    canvas[sh] *= 0.6
    ring_c = GOLD if spec["ring"] == "gold" else SILVER
    cen_c = GOLD if spec["centre"] == "gold" else SILVER
    inside = d < r
    col = np.where((d < 0.62 * r)[..., None], cen_c, ring_c)
    # metallic shading: brighter towards the top-left, darker rim
    shade = 1.0 + 0.25 * (-(xx - cx) - (yy - cy)) / (2 * r) - 0.25 * (d > 0.9 * r)
    coin = col * shade[..., None] * rng.uniform(0.9, 1.1)
    canvas[inside] = coin[inside]
    # emboss: a numeral and a few arcs (drawn on a uint8 mask; OpenCV text needs 8-bit images)
    emb = np.zeros((h, w), np.uint8)
    txt = {"1 pound": "1", "50 piastres": "50", "25 piastres": "25"}[kind]
    cv2.putText(emb, txt, (int(cx - 0.35 * r * len(txt)), int(cy + 0.3 * r)),
                cv2.FONT_HERSHEY_SIMPLEX, r / 40, 255, 2)
    for _ in range(3):
        a0 = rng.uniform(0, 360)
        cv2.ellipse(emb, (int(cx), int(cy)), (int(0.8 * r), int(0.8 * r)), 0, a0, a0 + 40, 255, 2)
    sel = (emb > 0) & inside
    canvas[sel] *= 0.65


def make_photo(seed):
    rng = np.random.default_rng(seed)
    W, H = TABLE_MM[0] * RES, TABLE_MM[1] * RES
    base = rng.uniform(60, 140, 3)
    table = np.ones((H, W, 3), np.float32) * base
    grain = cv2.GaussianBlur(rng.normal(0, 1, (H, W)).astype(np.float32), (0, 0), 3)
    table += 10 * grain[..., None]
    # marker (white border) in a corner area
    mpx = int(MARKER_MM * RES)
    m = cv2.aruco.generateImageMarker(ARUCO, 0, mpx).astype(np.float32)
    mx, my = int(rng.uniform(10, 40) * RES), int(rng.uniform(10, 40) * RES)
    table[my - 30:my + mpx + 30, mx - 30:mx + mpx + 30] = 250
    table[my:my + mpx, mx:mx + mpx] = m[..., None]
    marker_mm = np.float32([[mx, my], [mx + mpx, my], [mx + mpx, my + mpx], [mx, my + mpx]]) / RES

    coins = []
    n = int(rng.integers(5, 13))
    kinds = list(COINS)
    tries = 0
    while len(coins) < n and tries < 2000:
        tries += 1
        kind = kinds[int(rng.integers(0, 3))]
        r = COINS[kind]["mm"] / 2
        x, y = rng.uniform(r + 5, TABLE_MM[0] - r - 5), rng.uniform(r + 5, TABLE_MM[1] - r - 5)
        if x < marker_mm[1, 0] + 12 + r and y < marker_mm[2, 1] + 12 + r:
            continue  # keep clear of the marker
        if any(np.hypot(x - c[0], y - c[1]) < r + COINS[c[2]]["mm"] / 2 + 1.0 for c in coins):
            continue  # coins may touch but not overlap
        coins.append((x, y, kind))
    for x, y, kind in coins:
        draw_coin(table, x * RES, y * RES, kind, rng)

    # camera: homography from table (px) to photo with random tilt
    PWd, PHd = 1600, 1200
    tilt = rng.uniform(0, 0.30)
    src = np.float32([[0, 0], [W, 0], [W, H], [0, H]])
    cx, cy = PWd / 2, PHd / 2
    sx, sy = 0.42 * PWd, 0.42 * PHd
    k = tilt * 0.5
    side = int(rng.integers(0, 4))
    dst = np.float32([[cx - sx, cy - sy], [cx + sx, cy - sy], [cx + sx, cy + sy], [cx - sx, cy + sy]])
    if side == 0:
        dst[0, 0] += k * sx; dst[1, 0] -= k * sx  # noqa: E702  far edge at top
    elif side == 1:
        dst[2, 0] -= k * sx; dst[3, 0] += k * sx  # noqa: E702
    elif side == 2:
        dst[0, 1] += k * sy; dst[3, 1] -= k * sy  # noqa: E702
    else:
        dst[1, 1] += k * sy; dst[2, 1] -= k * sy  # noqa: E702
    ang = np.deg2rad(rng.uniform(-15, 15))
    R = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]])
    dst = ((dst - [cx, cy]) @ R.T + [cx, cy]).astype(np.float32)
    Hm = cv2.getPerspectiveTransform(src, dst)
    photo = cv2.warpPerspective(np.clip(table, 0, 255).astype(np.uint8), Hm, (PWd, PHd),
                                borderValue=tuple(int(v) for v in base * 0.8))
    yy, xx = np.mgrid[0:PHd, 0:PWd]
    light = 0.75 + 0.35 * (xx / PWd * np.cos(seed) + yy / PHd * np.sin(seed) + 1) / 2
    photo = np.clip(photo * light[..., None] + rng.normal(0, 3, photo.shape), 0, 255).astype(np.uint8)
    # ground-truth coin centres in the photo
    pts = np.float32([[x * RES, y * RES] for x, y, _ in coins]).reshape(-1, 1, 2)
    centres = cv2.perspectiveTransform(pts, Hm).reshape(-1, 2)
    gt = [{"xy": centres[i].tolist(), "mm_xy": (coins[i][0], coins[i][1]), "kind": coins[i][2]} for i in range(len(coins))]
    return photo, gt, tilt
