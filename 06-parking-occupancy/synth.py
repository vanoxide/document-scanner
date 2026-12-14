"""Synthetic fixed-camera car-park clip covering one working day, with per-bay ground truth.

One frame = one minute (600 frames = 10 h). Cars arrive mostly in the morning and leave in the
afternoon; daylight rises and falls; cloud shadows drift across; pedestrians cut through bays.
The lot is drawn top-down and viewed through a camera homography, so bays appear as trapezoids.
"""
import cv2
import numpy as np

TW, TH = 760, 430           # top-down lot size
W, H = 760, 480             # camera image size
ROWS, COLS = 2, 8
BAY_W, BAY_H = 70, 120


def bay_rects():
    rects = []
    for r in range(ROWS):
        y0 = 60 + r * (BAY_H + 70)
        for c in range(COLS):
            x0 = 100 + c * BAY_W
            rects.append((x0, y0, x0 + BAY_W, y0 + BAY_H))
    return rects


def camera_h():
    src = np.float32([[0, 0], [TW, 0], [TW, TH], [0, TH]])
    dst = np.float32([[150, 60], [W - 150, 60], [W + 40, H], [-40, H]])  # elevated, angled view
    return cv2.getPerspectiveTransform(src, dst)


def bays_in_image():
    Hc = camera_h()
    out = []
    for x0, y0, x1, y1 in bay_rects():
        pts = np.float32([[x0, y0], [x1, y0], [x1, y1], [x0, y1]]).reshape(-1, 1, 2)
        out.append(cv2.perspectiveTransform(pts, Hc).reshape(-1, 2).tolist())
    return out


def base_lot(rng):
    lot = np.full((TH, TW, 3), 95, np.float32)
    tex = cv2.GaussianBlur(rng.normal(0, 1, (TH, TW)).astype(np.float32), (0, 0), 1.2)
    lot += 6 * tex[..., None]
    for x0, y0, x1, y1 in bay_rects():
        cv2.line(lot, (x0, y0), (x0, y1), (225, 225, 225), 3)
        cv2.line(lot, (x1, y0), (x1, y1), (225, 225, 225), 3)
        cv2.line(lot, (x0, y0 if y0 < TH / 2 else y1), (x1, y0 if y0 < TH / 2 else y1), (225, 225, 225), 3)
    for _ in range(6):  # oil stains (should NOT look like cars)
        cv2.ellipse(lot, (int(rng.uniform(0, TW)), int(rng.uniform(0, TH))), (int(rng.uniform(8, 20)),) * 2, 0, 0, 360, (70, 70, 72), -1)
    return lot


def draw_car(img, rect, car):
    x0, y0, x1, y1 = rect
    cx, cy = (x0 + x1) / 2 + car["dx"], (y0 + y1) / 2 + car["dy"]
    w, h = 50, 96
    box = cv2.boxPoints(((cx, cy), (w, h), car["ang"])).astype(np.int32)
    cv2.fillConvexPoly(img, box + [4, 5], (40, 40, 40))  # shadow
    cv2.fillConvexPoly(img, box, car["col"])
    for fy, fh in ((-0.28, 0.16), (0.22, 0.12)):  # windscreens
        win = cv2.boxPoints(((cx, cy + fy * h), (w * 0.8, h * fh), car["ang"])).astype(np.int32)
        cv2.fillConvexPoly(img, win, (45, 50, 60))
    roof = cv2.boxPoints(((cx, cy - 0.02 * h), (w * 0.7, h * 0.3), car["ang"])).astype(np.int32)
    cv2.fillConvexPoly(img, roof, [min(255, c * 1.15) for c in car["col"]])


def make_day(seed, n=600):
    rng = np.random.default_rng(seed)
    lot = base_lot(rng)
    rects = bay_rects()
    Hc = camera_h()
    occ = rng.random(len(rects)) < 0.15
    cars = [None] * len(rects)
    palette = [(200, 200, 205), (40, 40, 45), (30, 30, 160), (150, 90, 30), (95, 95, 100), (100, 100, 98),
               (230, 230, 230), (60, 120, 60), (20, 150, 220)]

    def new_car():
        return {"col": palette[int(rng.integers(0, len(palette)))], "dx": rng.normal(0, 4), "dy": rng.normal(0, 6),
                "ang": rng.normal(0, 2.5)}
    for i in range(len(rects)):
        if occ[i]:
            cars[i] = new_car()
    peds = []
    frames, truth = [], []
    cloud = cv2.GaussianBlur(rng.normal(0, 1, (TH * 2, TW * 3)).astype(np.float32), (0, 0), 40)
    cloud = (cloud - cloud.min()) / (cloud.max() - cloud.min())
    for t in range(n):
        tod = t / n
        p_arrive = 0.02 * np.exp(-((tod - 0.2) / 0.12) ** 2) + 0.004
        p_leave = 0.02 * np.exp(-((tod - 0.8) / 0.12) ** 2) + 0.002
        for i in range(len(rects)):
            if not occ[i] and rng.random() < p_arrive:
                occ[i], cars[i] = True, new_car()
            elif occ[i] and rng.random() < p_leave:
                occ[i], cars[i] = False, None
        img = lot.copy()
        for i, r in enumerate(rects):
            if occ[i]:
                draw_car(img, r, cars[i])
        # pedestrians walking along random lines
        if rng.random() < 0.08:
            peds.append({"p": np.array([rng.uniform(0, TW), rng.uniform(0, TH)]), "v": rng.normal(0, 12, 2), "life": 6})
        for p in peds:
            cv2.circle(img, tuple(p["p"].astype(int)), 9, (60, 60, 160), -1)
            cv2.circle(img, tuple((p["p"] + [3, 4]).astype(int)), 9, (50, 50, 50), -1)
            p["p"] += p["v"]
            p["life"] -= 1
        peds = [p for p in peds if p["life"] > 0]
        # daylight + drifting cloud shadow
        sun = 0.35 + 0.65 * np.sin(np.pi * (0.08 + 0.84 * tod))
        ox = int((t * 2) % (TW * 2))
        shade = 1 - 0.35 * cloud[TH // 2:TH // 2 + TH, ox:ox + TW]
        img = img * sun * shade[..., None]
        cam = cv2.warpPerspective(np.clip(img, 0, 255).astype(np.uint8), Hc, (W, H), borderValue=(60, 90, 60))
        cam = np.clip(cam + rng.normal(0, 3 + 4 * (1 - sun), cam.shape), 0, 255).astype(np.uint8)
        frames.append(cam)
        truth.append(occ.copy())
    return frames, np.array(truth)
