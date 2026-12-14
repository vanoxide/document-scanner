"""Generate a synthetic test set of angled document photos WITH ground-truth corners.

Because we know exactly where each page's corners were placed, the scanner can be
scored objectively (corner error in pixels) - something real photos can't give
without hand-labelling.

Each image varies: page type (A4 page / ID card / receipt), perspective tilt, rotation,
background texture and colour, lighting gradient, a cast shadow, sensor noise and blur.

    python make_dataset.py --n 40 --out data/synthetic
Writes <out>/img_XX.jpg and <out>/ground_truth.json.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

WORDS = ("vision camera homography edge contour corner warp threshold pixel kernel "
         "gradient feature matrix image scan page document lecture notes exam").split()


def make_page(rng, kind):
    if kind == "a4":
        w, h, bg = 850, 1100, (245, 245, 242)
    elif kind == "receipt":
        w, h, bg = 420, 1100, (238, 240, 240)
    else:  # id card
        w, h, bg = 856, 540, tuple(int(v) for v in rng.integers(200, 250, 3))
    page = np.full((h, w, 3), bg, np.uint8)
    if kind == "id":
        cv2.rectangle(page, (40, 120), (260, 420), (150, 140, 130), -1)  # photo box
        cv2.putText(page, "STUDENT ID", (40, 80), cv2.FONT_HERSHEY_SIMPLEX, 1.6, (90, 40, 30), 4)
        x0, ys = 300, range(170, 460, 60)
    else:
        cv2.putText(page, "Lecture Notes" if kind == "a4" else "RECEIPT", (50, 110),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.3, (20, 20, 20), 3)
        x0, ys = 50, range(200, h - 60, 48)
    for y in ys:
        line = " ".join(rng.choice(WORDS, 6 if kind == "a4" else 3))
        cv2.putText(page, line, (x0, y), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (35, 35, 35), 2)
    return page


def make_background(rng, H, W):
    base = rng.integers(20, 140, 3)
    yy, xx = np.mgrid[0:H, 0:W]
    style = rng.integers(0, 3)
    if style == 0:   # wood-grain stripes
        tex = 18 * np.sin(xx / rng.uniform(6, 20) + 3 * np.sin(yy / 90.0))
    elif style == 1:  # fabric / checker
        tex = 12 * np.sign(np.sin(xx / 9.0) * np.sin(yy / 9.0))
    else:            # plain table
        tex = np.zeros((H, W))
    bg = base[None, None, :] + tex[..., None] + rng.normal(0, 6, (H, W, 3))
    return np.clip(bg, 0, 255).astype(np.uint8)


def random_quad(rng, pw, ph, W, H):
    """Place the page with random scale, rotation and perspective tilt, fully in frame."""
    for _ in range(100):
        scale = rng.uniform(0.45, 0.8) * min(W / pw, H / ph)
        cw, ch = pw * scale, ph * scale
        ang = np.deg2rad(rng.uniform(-30, 30))
        R = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]])
        rect = np.array([[-cw / 2, -ch / 2], [cw / 2, -ch / 2], [cw / 2, ch / 2], [-cw / 2, ch / 2]])
        tilt = rng.uniform(0, 0.12) * min(cw, ch)  # perspective: shrink one side
        side = rng.integers(0, 4)
        rect[side] += np.sign(-rect[side]) * [tilt, 0]
        rect[(side + 1) % 4] += np.sign(-rect[(side + 1) % 4]) * [tilt, 0]
        centre = np.array([rng.uniform(0.35, 0.65) * W, rng.uniform(0.35, 0.65) * H])
        quad = rect @ R.T + centre
        if quad[:, 0].min() > 30 and quad[:, 0].max() < W - 30 and \
           quad[:, 1].min() > 30 and quad[:, 1].max() < H - 30:
            return quad.astype(np.float32)
    raise RuntimeError("could not place page")


def make_photo(rng, kind, W=1600, H=1200):
    page = make_page(rng, kind)
    ph, pw = page.shape[:2]
    quad = random_quad(rng, pw, ph, W, H)
    src = np.float32([[0, 0], [pw - 1, 0], [pw - 1, ph - 1], [0, ph - 1]])
    M = cv2.getPerspectiveTransform(src, quad)
    photo = make_background(rng, H, W)
    warped = cv2.warpPerspective(page, M, (W, H))
    mask = cv2.warpPerspective(np.full((ph, pw), 255, np.uint8), M, (W, H))
    photo[mask > 0] = warped[mask > 0]

    # lighting: linear gradient in a random direction
    yy, xx = np.mgrid[0:H, 0:W]
    a = rng.uniform(0, 2 * np.pi)
    g = (np.cos(a) * xx / W + np.sin(a) * yy / H)
    g = (g - g.min()) / (g.max() - g.min())
    light = rng.uniform(0.55, 0.8) + rng.uniform(0.2, 0.45) * g
    photo = photo * light[..., None]

    # soft cast shadow (e.g. the phone/hand) on half of the images
    if rng.random() < 0.5:
        sh = np.zeros((H, W), np.float32)
        pts = (rng.random((4, 2)) * [W, H]).astype(np.int32)
        cv2.fillConvexPoly(sh, cv2.convexHull(pts), 1.0)
        sh = cv2.GaussianBlur(sh, (0, 0), 40)
        photo = photo * (1 - rng.uniform(0.25, 0.45) * sh[..., None])

    photo = photo + rng.normal(0, rng.uniform(2, 7), photo.shape)  # sensor noise
    photo = np.clip(photo, 0, 255).astype(np.uint8)
    if rng.random() < 0.4:  # slight focus blur
        photo = cv2.GaussianBlur(photo, (0, 0), rng.uniform(0.8, 1.8))
    return photo, quad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--out", default="data/synthetic")
    ap.add_argument("--seed", type=int, default=381)
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    kinds = ["a4", "a4", "id", "receipt"]
    gt = {}
    for i in range(args.n):
        kind = kinds[i % len(kinds)]
        photo, quad = make_photo(rng, kind)
        name = f"img_{i:02d}_{kind}.jpg"
        cv2.imwrite(str(out / name), photo, [cv2.IMWRITE_JPEG_QUALITY, 90])
        gt[name] = {"kind": kind, "corners": quad.tolist()}
    (out / "ground_truth.json").write_text(json.dumps(gt, indent=1))
    print(f"wrote {args.n} images + ground_truth.json to {out}")


if __name__ == "__main__":
    main()
