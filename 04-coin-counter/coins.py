"""Egyptian coin counter: count coins in one photo, classify by real size + colour, total the value.

Pipeline:
  ArUco marker of known size (40 mm) -> homography to a top-down, metric view (6 px per mm)
  -> Gaussian blur -> HoughCircles -> diameter in mm -> denomination
  -> colour check (gold ring / silver centre pattern) to separate similar sizes -> total value

The marker solves two problems at once: it gives the scale (px per mm) AND removes perspective, so a
coin far from the camera is not mistaken for a smaller denomination.

    python coins.py --image my_coins.jpg
Print the marker with:  python coins.py --make-marker marker.png   (print it at exactly 40 mm wide)
"""
import argparse

import cv2
import numpy as np

# Denominations. Diameters are approximate: measure your own coins with a ruler and edit if needed.
# ring/centre = dominant colour of the outer ring and the centre ("gold" or "silver").
COINS = {
    "1 pound": {"mm": 25.0, "value": 1.00, "ring": "gold", "centre": "silver"},
    "50 piastres": {"mm": 23.0, "value": 0.50, "ring": "gold", "centre": "gold"},
    "25 piastres": {"mm": 21.0, "value": 0.25, "ring": "silver", "centre": "silver"},
}
MARKER_MM = 40.0
PX_PER_MM = 6.0
ARUCO = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)


def find_marker(img):
    det = cv2.aruco.ArucoDetector(ARUCO, cv2.aruco.DetectorParameters())
    corners, ids, _ = det.detectMarkers(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
    if ids is None:
        return None
    return corners[0].reshape(4, 2)  # TL, TR, BR, BL


def rectify(img, marker, margin_mm=(150, 110)):
    """Warp the table plane to a top-down metric image centred on the marker."""
    s = MARKER_MM * PX_PER_MM
    mx, my = margin_mm[0] * PX_PER_MM, margin_mm[1] * PX_PER_MM
    dst = np.float32([[mx, my], [mx + s, my], [mx + s, my + s], [mx, my + s]])
    H = cv2.getPerspectiveTransform(np.float32(marker), dst)
    # size the output to cover the whole photo
    h, w = img.shape[:2]
    pts = cv2.perspectiveTransform(np.float32([[0, 0], [w, 0], [w, h], [0, h]]).reshape(-1, 1, 2), H).reshape(-1, 2)
    x0, y0 = np.minimum(pts.min(0), 0)
    x1, y1 = pts.max(0)
    T = np.array([[1, 0, -x0], [0, 1, -y0], [0, 0, 1]])
    size = (int(min(x1 - x0, 4000)), int(min(y1 - y0, 4000)))
    return cv2.warpPerspective(img, T @ H, size), T @ H


def colour_of(hsv, cx, cy, r0, r1):
    """'gold' or 'silver' from the mean saturation/hue of an annulus r0..r1 (fractions of radius)."""
    h, w = hsv.shape[:2]
    yy, xx = np.ogrid[:h, :w]
    d = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
    sel = hsv[(d >= r0) & (d <= r1)]
    if len(sel) == 0:
        return "silver"
    sat, hue = np.median(sel[:, 1]), np.median(sel[:, 0])
    return "gold" if sat > 70 and 8 <= hue <= 35 else "silver"


def classify(diam_mm, ring=None, centre=None, use_colour=True):
    by_size = sorted(COINS, key=lambda k: abs(COINS[k]["mm"] - diam_mm))
    if not use_colour or ring is None:
        return by_size[0]
    match = [k for k in by_size if COINS[k]["ring"] == ring and COINS[k]["centre"] == centre]
    return match[0] if match else by_size[0]


def foreground_map(img):
    """How different each pixel is from the local table colour (in Lab).

    A plain grayscale image fails here: a gold coin on a green table can have almost the same
    brightness as the table. The table colour is estimated with a large median filter on a
    downsampled image, which removes the coins but keeps lighting gradients.
    """
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)
    small = cv2.resize(img, None, fx=1 / 6, fy=1 / 6, interpolation=cv2.INTER_AREA)
    bg = cv2.resize(cv2.medianBlur(small, 41), img.shape[1::-1], interpolation=cv2.INTER_LINEAR)
    bg = cv2.cvtColor(bg, cv2.COLOR_BGR2LAB).astype(np.float32)
    diff = np.linalg.norm(lab - bg, axis=2)
    return np.clip(diff * 3, 0, 255).astype(np.uint8)


def detect_circles(img, px_per_mm):
    gray = cv2.GaussianBlur(foreground_map(img), (0, 0), 2)
    rmin = int(0.5 * 18 * px_per_mm)
    rmax = int(0.5 * 28 * px_per_mm)
    c = cv2.HoughCircles(gray, cv2.HOUGH_GRADIENT, dp=1.2, minDist=int(0.9 * 2 * rmin),
                         param1=110, param2=32, minRadius=rmin, maxRadius=rmax)
    return [] if c is None else c.reshape(-1, 3)


def count_coins(img, rectify_view=True, use_colour=True):
    """Returns dict with coins [(x, y, diam_mm, label)] in the analysed image, total, and views."""
    marker = find_marker(img)
    if marker is None:
        return None
    if rectify_view:
        view, H = rectify(img, marker)
        ppm = PX_PER_MM
    else:  # naive: one global scale from the marker's side length, no perspective fix
        view, H = img, None
        ppm = np.mean([np.linalg.norm(marker[i] - marker[(i + 1) % 4]) for i in range(4)]) / MARKER_MM
    hsv = cv2.cvtColor(view, cv2.COLOR_BGR2HSV)
    # ignore circles on the marker itself
    if H is not None:
        mk = cv2.perspectiveTransform(marker.reshape(-1, 1, 2).astype(np.float32), H).reshape(-1, 2)
    else:
        mk = marker
    coins = []
    for x, y, r in detect_circles(view, ppm):
        if cv2.pointPolygonTest(mk.astype(np.float32), (float(x), float(y)), True) > -r:
            continue
        ring = colour_of(hsv, x, y, 0.72 * r, 0.9 * r)
        centre = colour_of(hsv, x, y, 0.0, 0.45 * r)
        d_mm = 2 * r / ppm
        coins.append((float(x), float(y), d_mm, classify(d_mm, ring, centre, use_colour)))
    total = sum(COINS[c[3]]["value"] for c in coins)
    return {"coins": coins, "total": total, "view": view, "H": H, "ppm": ppm}


def draw(res):
    out = res["view"].copy()
    colours = {"1 pound": (0, 200, 255), "50 piastres": (0, 140, 255), "25 piastres": (255, 120, 0)}
    for x, y, d, lab in res["coins"]:
        r = d * res["ppm"] / 2
        cv2.circle(out, (int(x), int(y)), int(r), colours[lab], 4)
        cv2.putText(out, f"{lab.split()[0]}{'' if lab == '1 pound' else 'pt'}", (int(x - r * 0.6), int(y + 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 5)
        cv2.putText(out, f"{lab.split()[0]}{'' if lab == '1 pound' else 'pt'}", (int(x - r * 0.6), int(y + 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
    txt = f"{len(res['coins'])} coins = {res['total']:.2f} EGP"
    cv2.rectangle(out, (0, 0), (out.shape[1], 60), (30, 30, 30), -1)
    cv2.putText(out, txt, (15, 43), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (255, 255, 255), 3)
    return out


def main():
    ap = argparse.ArgumentParser(description="Count Egyptian coins and total their value.")
    ap.add_argument("--image")
    ap.add_argument("--out", default="coins_out.jpg")
    ap.add_argument("--make-marker", help="write a printable ArUco marker PNG and exit")
    args = ap.parse_args()
    if args.make_marker:
        m = cv2.aruco.generateImageMarker(ARUCO, 0, 400)
        cv2.imwrite(args.make_marker, cv2.copyMakeBorder(m, 50, 50, 50, 50, cv2.BORDER_CONSTANT, value=255))
        print("print the black square at exactly 40 mm wide")
        return
    res = count_coins(cv2.imread(args.image))
    if res is None:
        print("no marker found - place the printed 40 mm ArUco marker in the photo")
        return
    for x, y, d, lab in res["coins"]:
        print(f"{lab:12s} {d:5.1f} mm")
    print(f"TOTAL: {len(res['coins'])} coins = {res['total']:.2f} EGP")
    cv2.imwrite(args.out, draw(res))


if __name__ == "__main__":
    main()
