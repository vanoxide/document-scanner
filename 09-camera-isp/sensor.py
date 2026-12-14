"""Test scenes with known true colours, and a simulated camera sensor that turns them into RAW mosaics.

The sensor has everything a real one does that the ISP must undo: colour crosstalk between channels
(its own primaries, not sRGB), the light source's colour cast, an RGGB colour filter array, shot and read
noise, a black-level offset, 10-bit quantisation and a few hot/dead pixels.
"""
import cv2
import numpy as np

from isp import BLACK, WHITE, srgb_decode

# 24-patch colour chart, standard published sRGB values (approximate), RGB order
CHART_RGB = [(115, 82, 68), (194, 150, 130), (98, 122, 157), (87, 108, 67), (133, 128, 177), (103, 189, 170),
             (214, 126, 44), (80, 91, 166), (193, 90, 99), (94, 60, 108), (157, 188, 64), (224, 163, 46),
             (56, 61, 150), (70, 148, 73), (175, 54, 60), (231, 199, 31), (187, 86, 149), (8, 133, 161),
             (243, 243, 242), (200, 200, 200), (160, 160, 160), (122, 122, 121), (85, 85, 85), (52, 52, 52)]

# the sensor's channel crosstalk (rows: camera B,G,R from true linear B,G,R)
SENSOR = np.array([[0.70, 0.24, 0.06],
                   [0.10, 0.76, 0.14],
                   [0.05, 0.27, 0.68]], np.float32)

ILLUMINANTS = {"daylight": (0.95, 1.0, 0.92), "tungsten": (0.42, 0.80, 1.0),
               "shade": (1.0, 0.92, 0.70), "fluorescent": (0.80, 1.0, 0.78)}  # BGR multipliers

H, W = 360, 540


def chart():
    img = np.full((H, W, 3), 40, np.uint8)
    pw, ph, gap = 78, 74, 10
    x0, y0 = (W - 6 * pw - 5 * gap) // 2, (H - 4 * ph - 3 * gap) // 2
    boxes = []
    for i, (r, g, b) in enumerate(CHART_RGB):
        x, y = x0 + (i % 6) * (pw + gap), y0 + (i // 6) * (ph + gap)
        img[y:y + ph, x:x + pw] = (b, g, r)
        boxes.append((x + 12, y + 12, x + pw - 12, y + ph - 12))
    return img, boxes


def zone_plate():
    """Concentric rings of rising frequency (the classic moire / false-colour test) plus fine text."""
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    r2 = (xx - W / 2) ** 2 + (yy - H / 2) ** 2
    z = 0.5 + 0.45 * np.cos(r2 * np.pi / 900)
    img = np.repeat((z * 255)[..., None], 3, axis=2).astype(np.uint8)
    for k, s in enumerate([0.4, 0.55, 0.75]):
        cv2.putText(img, "THE QUICK BROWN FOX 0123456789", (8, 30 + 26 * k), cv2.FONT_HERSHEY_SIMPLEX, s, (0, 0, 0), 1,
                    cv2.LINE_AA)
    return img


def landscape(seed=0):
    """A colourful procedural scene: sky, hills, flowers, a red house with sharp edges."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    img = np.zeros((H, W, 3), np.float32)
    sky = yy / H
    img[:] = np.dstack([235 - 60 * sky, 200 - 50 * sky, 130 - 20 * sky])
    for i, (col, base) in enumerate([((60, 140, 90), 0.45), ((40, 120, 60), 0.6), ((30, 90, 50), 0.75)]):
        ph = rng.uniform(0, 6)
        hill = H * base + 25 * np.sin(xx / rng.uniform(50, 90) + ph)
        tex = cv2.GaussianBlur(rng.normal(0, 1, (H, W)).astype(np.float32), (0, 0), 2)
        m = yy > hill
        img[m] = (np.array(col, np.float32) * (1 + 0.2 * tex[m, None]))
    for _ in range(140):
        x, y = int(rng.integers(0, W)), int(rng.integers(int(H * 0.7), H))
        c = [(60, 60, 230), (40, 200, 240), (220, 120, 200), (250, 250, 250)][int(rng.integers(4))]
        cv2.circle(img, (x, y), int(rng.integers(2, 5)), c, -1)
    hx = int(rng.integers(80, W - 200))
    cv2.rectangle(img, (hx, 150), (hx + 120, 240), (50, 60, 190), -1)
    pts = np.array([[hx - 10, 150], [hx + 60, 100], [hx + 130, 150]], np.int32)
    cv2.fillPoly(img, [pts], (40, 40, 90))
    cv2.rectangle(img, (hx + 20, 175), (hx + 45, 200), (230, 220, 200), -1)
    cv2.rectangle(img, (hx + 75, 190), (hx + 100, 240), (30, 60, 110), -1)
    return np.clip(img, 0, 255).astype(np.uint8)


def capture(srgb8, illuminant="daylight", exposure=0.85, seed=0, defects=60, return_defects=False):
    """True sRGB image -> RAW 10-bit RGGB mosaic (uint16)."""
    rng = np.random.default_rng(seed)
    lin = srgb_decode(srgb8.astype(np.float32) / 255)
    cam = lin.reshape(-1, 3) @ SENSOR.T
    cam = cam.reshape(lin.shape) * np.float32(ILLUMINANTS[illuminant]) * exposure
    from isp import cfa_masks
    r, gr, gb, b = cfa_masks(cam.shape[:2])
    cfa = np.where(r, cam[..., 2], np.where(b, cam[..., 0], cam[..., 1]))
    e = cfa * (WHITE - BLACK)
    e = e + rng.normal(0, 1, e.shape) * np.sqrt(np.maximum(e, 0) * 0.15) + rng.normal(0, 1.5, e.shape)
    raw = np.clip(np.round(e + BLACK), 0, WHITE).astype(np.uint16)
    idx = rng.choice(raw.size, defects, replace=False)
    raw.flat[idx[: defects // 2]] = WHITE           # hot pixels
    raw.flat[idx[defects // 2:]] = BLACK            # dead pixels
    return (raw, np.unravel_index(idx, raw.shape)) if return_defects else raw
