"""Photogrammetric fruit & produce sizer.

Pipeline:
  1. one-time camera calibration from chessboard photos  -> K, lens distortion   (calibrate)
  2. per photo: printed reference card (6x4 inner corners, 10 mm squares) -> solvePnP -> camera pose
  3. segment produce: colour distance from the background (Lab) + Otsu, card region removed
  4. back-project every outline pixel: undistort -> 3D ray -> intersect with a horizontal plane
  5. 3D FIT: the outline rays are tangent to the fruit. Fit an ellipsoid resting on the table so every
     ray just grazes it (least squares). Projecting the outline onto one plane instead stretches it along
     the viewing direction, because the far edge of a round fruit's outline is higher than the near edge.
  6. length & width = the ellipsoid's horizontal axes; hue -> produce type and tomato ripeness

    python sizer.py --calib calib_photos/ --image fruit.jpg
"""
import argparse
from pathlib import Path

import cv2
import numpy as np

CARD = (6, 4)        # inner corners of the reference card
CARD_SQ = 10.0       # mm
CALIB = (9, 6)       # inner corners of the calibration board
CALIB_SQ = 25.0      # mm


HEIGHT_RATIO = 0.92  # assumed vertical semi-axis / horizontal minor semi-axis (fruit ~round in section)


def card_object_points():
    obj = np.zeros((CARD[0] * CARD[1], 3), np.float32)
    obj[:, :2] = np.mgrid[0:CARD[0], 0:CARD[1]].T.reshape(-1, 2) * CARD_SQ
    return obj


# ------------------------------------------------------------------ calibration
def calibrate(images):
    obj = np.zeros((CALIB[0] * CALIB[1], 3), np.float32)
    obj[:, :2] = np.mgrid[0:CALIB[0], 0:CALIB[1]].T.reshape(-1, 2) * CALIB_SQ
    objs, imgs = [], []
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-3)
    for im in images:
        g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
        ok, c = cv2.findChessboardCorners(g, CALIB, None)
        if ok:
            objs.append(obj)
            imgs.append(cv2.cornerSubPix(g, c, (11, 11), (-1, -1), crit))
    rms, K, dist, _, _ = cv2.calibrateCamera(objs, imgs, images[0].shape[1::-1], None, None)
    return K, dist, rms, len(objs)


# ------------------------------------------------------------------ pose & geometry
def card_pose(img, K, dist):
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    ok, c = cv2.findChessboardCorners(g, CARD, cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE)
    if not ok:
        return None
    c = cv2.cornerSubPix(g, c, (7, 7), (-1, -1), (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-3))
    ok, rvec, tvec = cv2.solvePnP(card_object_points(), c, K, dist)
    return rvec, tvec, c


def backproject(px, K, dist, rvec, tvec, z=0.0):
    """Image pixels -> points on the horizontal plane at height z (mm), in card coordinates."""
    und = cv2.undistortPoints(np.float32(px).reshape(-1, 1, 2), K, dist).reshape(-1, 2)
    d_cam = np.hstack([und, np.ones((len(und), 1))])
    R, _ = cv2.Rodrigues(rvec)
    C = (-R.T @ tvec).ravel()
    d = d_cam @ R  # = (R.T @ d_cam.T).T
    # OpenCV's board frame has z pointing INTO the table, so "above the table" is the camera's side
    z = z * np.sign(C[2])
    s = (z - C[2]) / d[:, 2]
    return C[None, :2] + s[:, None] * d[:, :2]


def rays_up(px, K, dist, rvec, tvec):
    """Camera centre and ray directions in card coordinates with z pointing UP from the table."""
    und = cv2.undistortPoints(np.float32(px).reshape(-1, 1, 2), K, dist).reshape(-1, 2)
    d_cam = np.hstack([und, np.ones((len(und), 1))])
    R, _ = cv2.Rodrigues(rvec)
    C = (-R.T @ tvec).ravel()
    d = d_cam @ R
    flip = np.array([1, 1, np.sign(C[2])])
    return C * flip, d * flip


def fit_ellipsoid(px, K, dist, rvec, tvec, init):
    """Fit an ellipsoid resting on the table so that every outline ray is TANGENT to it.

    For a ray o + s*d (in the ellipsoid's unit-sphere coordinates) the minimum of |o + s d|^2 is
    |o|^2 - (o.d)^2/|d|^2; tangency means that minimum is exactly 1. Parameters: centre x, y,
    semi-axes a, b and yaw; the vertical semi-axis is HEIGHT_RATIO * b.
    """
    from scipy.optimize import least_squares
    pts = np.float32(px)[:: max(1, len(px) // 120)]
    C, D = rays_up(pts, K, dist, rvec, tvec)

    def resid(p):
        x, y, a, b, yaw = p
        c = HEIGHT_RATIO * b
        ca, sa = np.cos(yaw), np.sin(yaw)
        Rz = np.array([[ca, sa, 0], [-sa, ca, 0], [0, 0, 1]])
        sc = np.array([a, b, c])
        o = (Rz @ (C - [x, y, c])) / sc
        d = (D @ Rz.T) / sc
        od = d @ o
        fmin = o @ o - od ** 2 / (d * d).sum(1)
        return np.sqrt(np.maximum(fmin, 1e-9)) - 1

    x0, y0, a0, b0, yaw0 = init
    lo = [x0 - a0, y0 - a0, 0.4 * b0, 0.4 * b0, yaw0 - np.pi]
    hi = [x0 + a0, y0 + a0, 1.3 * a0, 1.3 * a0, yaw0 + np.pi]
    r = least_squares(resid, np.clip(init, lo, hi), bounds=(lo, hi), x_scale=[10, 10, 5, 5, 0.3],
                      loss="soft_l1", f_scale=0.02)
    if not r.success or np.median(np.abs(r.fun)) > 0.03:  # poor fit: let the caller fall back
        return None
    x, y, a, b, yaw = r.x
    return abs(a), abs(b)


# ------------------------------------------------------------------ segmentation
def segment(img, card_outline):
    """Produce mask. Uses CHROMATICITY (colour with brightness divided out) instead of plain colour
    distance: a cast shadow keeps the table's chromaticity and only gets darker, so it is excluded,
    while fruit differs in hue."""
    f = cv2.GaussianBlur(img, (5, 5), 0).astype(np.float32) + 1
    chroma = f / f.sum(2, keepdims=True)
    bright = f.sum(2)
    bg_c = np.median(chroma.reshape(-1, 3), axis=0)
    bg_b = np.median(bright)
    diff = np.linalg.norm(chroma - bg_c, axis=2)
    diff = np.clip(diff * 255 / max(np.percentile(diff, 99.9), 1e-6), 0, 255).astype(np.uint8)
    _, m = cv2.threshold(diff, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    m[(bright < 0.35 * bg_b)] = 255          # very dark produce (e.g. dates) even if hue is close
    cv2.fillConvexPoly(m, card_outline.astype(np.int32), 0)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    filled = np.zeros_like(m)
    cv2.drawContours(filled, cnts, -1, 255, -1)  # fill specular highlights inside fruit
    return [c for c in cnts if cv2.contourArea(c) > 800], filled


def classify(img, cnt):
    """Produce type + tomato ripeness from the median hue/saturation inside the outline."""
    mask = np.zeros(img.shape[:2], np.uint8)
    cv2.drawContours(mask, [cnt], -1, 255, -1)
    mask = cv2.erode(mask, np.ones((7, 7), np.uint8))
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)[mask > 0]
    h, s, v = np.median(hsv, axis=0)
    if v < 110 and h < 25:
        return "date", None
    if 22 <= h <= 34 and s > 120:
        return "lemon", None
    ripe = "red (ripe)" if (h < 9 or h > 170) else ("orange (turning)" if h < 21 else "green (unripe)")
    return "tomato", ripe


# ------------------------------------------------------------------ measuring
def measure(img, K, dist, mode="fit3d"):
    """mode: 'naive' (one px/mm scale from the card), 'plane' (z=0 back-projection),
    'height' (back-project at half height), 'fit3d' (final: ellipsoid tangent to all outline rays)."""
    pose = card_pose(img, K, dist)
    if pose is None:
        return None
    rvec, tvec, corners = pose
    # the whole printed card (squares + white border), projected with the estimated pose
    m = 8.0
    card = np.float32([[-CARD_SQ - m, -CARD_SQ - m, 0], [CARD[0] * CARD_SQ + m, -CARD_SQ - m, 0],
                       [CARD[0] * CARD_SQ + m, CARD[1] * CARD_SQ + m, 0], [-CARD_SQ - m, CARD[1] * CARD_SQ + m, 0]])
    outline, _ = cv2.projectPoints(card, rvec, tvec, K, dist)
    cnts, mask = segment(img, outline.reshape(-1, 2))
    items = []
    if mode == "naive":
        c = corners.reshape(CARD[1], CARD[0], 2)
        px_per_mm = (np.linalg.norm(c[0, -1] - c[0, 0]) / ((CARD[0] - 1) * CARD_SQ) +
                     np.linalg.norm(c[-1, 0] - c[0, 0]) / ((CARD[1] - 1) * CARD_SQ)) / 2
    for cnt in cnts:
        pts = cnt.reshape(-1, 2).astype(np.float32)
        if mode == "naive":
            (_, _), (w, h), _ = cv2.minAreaRect(pts)
            L, Wd = max(w, h) / px_per_mm, min(w, h) / px_per_mm
            plane = None
        else:
            z = 0.0
            for _ in range(4 if mode in ("height", "fit3d") else 1):
                plane = backproject(pts, K, dist, rvec, tvec, z)
                (cx, cy), (w, h), ang = cv2.minAreaRect(plane.astype(np.float32))
                L, Wd = max(w, h), min(w, h)
                z = Wd / 2 * HEIGHT_RATIO if mode != "plane" else 0.0  # widest girth ~ half the height
            if mode == "fit3d":
                yaw = np.deg2rad(ang) + (0 if w >= h else np.pi / 2)
                fit = fit_ellipsoid(pts, K, dist, rvec, tvec, [cx, cy, L / 2, Wd / 2, yaw])
                if fit is not None:
                    L, Wd = 2 * max(fit), 2 * min(fit)
        kind, ripe = classify(img, cnt)
        M = cv2.moments(cnt)
        items.append({"px": (M["m10"] / M["m00"], M["m01"] / M["m00"]), "length": L, "width": Wd,
                      "kind": kind, "ripeness": ripe, "contour": cnt})
    return {"items": items, "mask": mask, "corners": corners}


def draw(img, res):
    out = img.copy()
    cv2.drawChessboardCorners(out, CARD, res["corners"], True)
    for it in res["items"]:
        cv2.drawContours(out, [it["contour"]], -1, (255, 255, 0), 2)
        x, y = int(it["px"][0]), int(it["px"][1])
        t1 = f"{it['length']:.0f}x{it['width']:.0f}mm"
        t2 = it["kind"] if not it["ripeness"] else it["ripeness"].split()[0]
        for t, dy in ((t1, -6), (t2, 18)):
            cv2.putText(out, t, (x - 50, y + dy), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 4)
            cv2.putText(out, t, (x - 50, y + dy), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
    return out


def main():
    ap = argparse.ArgumentParser(description="Measure produce in mm from one calibrated photo.")
    ap.add_argument("--calib", required=True, help="folder of 9x6 chessboard photos (25 mm squares)")
    ap.add_argument("--image", required=True)
    ap.add_argument("--out", default="sized.jpg")
    a = ap.parse_args()
    calib = [cv2.imread(str(p)) for p in sorted(Path(a.calib).glob("*.*"))]
    K, dist, rms, n = calibrate(calib)
    print(f"calibrated from {n} views, RMS reprojection error {rms:.3f} px")
    img = cv2.imread(a.image)
    res = measure(img, K, dist)
    if res is None:
        print("reference card not found")
        return
    for it in res["items"]:
        print(f"{it['kind']:7s} {it['length']:5.1f} x {it['width']:5.1f} mm  {it['ripeness'] or ''}")
    cv2.imwrite(a.out, draw(img, res))


if __name__ == "__main__":
    main()
