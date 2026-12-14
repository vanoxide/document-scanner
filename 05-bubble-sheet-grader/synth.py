"""Synthetic 'filled-in and photographed' bubble sheets with known answers.

Students have an ability; questions have a difficulty, so item analysis has something real to find.
Marks are imperfect pencil fills; some answers are erased and re-marked (leaving residue), some are
left blank, some have two bubbles filled. The page is then photographed on a table with perspective,
rotation, uneven lighting, a cast shadow, blur and noise.
"""
import cv2
import numpy as np

from template import BUBBLE_R_MM, N_Q, OPTIONS, PAGE_MM, bubble_centres, render

S = 10  # px/mm of the rendered page


def pencil(img, x, y, rng, light=False):
    r = BUBBLE_R_MM * S
    val = int(rng.uniform(115, 140)) if light else int(rng.uniform(35, 85))
    cover = rng.uniform(0.75, 1.0)
    cv2.ellipse(img, (int(x * S + rng.normal(0, 3)), int(y * S + rng.normal(0, 3))),
                (int(r * cover), int(r * rng.uniform(0.7, 1.0))), rng.uniform(0, 180), 0, 360, val, -1)
    for _ in range(4):  # scribble strokes
        a = rng.uniform(0, np.pi)
        dx, dy = np.cos(a) * r, np.sin(a) * r
        cv2.line(img, (int(x * S - dx), int(y * S - dy)), (int(x * S + dx), int(y * S + dy)), val, 3)


def fill_sheet(rng, key, ability, difficulty):
    img = render(S)
    truth = []
    centres = bubble_centres()
    for q in range(N_Q):
        p_correct = 1 / (1 + np.exp(-(ability - difficulty[q]) * 1.7))
        u = rng.random()
        if u < 0.04:
            truth.append("BLANK")
            if rng.random() < 0.5:  # erased mark left behind
                x, y = centres[(q, int(rng.integers(0, 5)))]
                cv2.circle(img, (int(x * S), int(y * S)), int(BUBBLE_R_MM * S * 0.8), int(rng.uniform(195, 220)), -1)
            continue
        if u < 0.07:
            ks = rng.choice(5, 2, replace=False)
            for k in ks:
                pencil(img, *centres[(q, int(k))], rng)
            truth.append("MULTIPLE")
            continue
        k = OPTIONS.index(key[q]) if rng.random() < p_correct else int(rng.integers(0, 5))
        if rng.random() < 0.10:  # changed mind: erased another bubble first
            e = int(rng.integers(0, 5))
            if e != k:
                x, y = centres[(q, e)]
                cv2.circle(img, (int(x * S), int(y * S)), int(BUBBLE_R_MM * S * 0.85), int(rng.uniform(190, 215)), -1)
        pencil(img, *centres[(q, k)], rng, light=rng.random() < 0.08)
        truth.append(OPTIONS[k])
    # stray pencil marks in the margins
    for _ in range(int(rng.integers(0, 4))):
        p1 = (int(rng.uniform(0, PAGE_MM[0] * S)), int(rng.uniform(60 * S, PAGE_MM[1] * S)))
        cv2.line(img, p1, (p1[0] + int(rng.normal(0, 80)), p1[1] + int(rng.normal(0, 80))), int(rng.uniform(60, 140)), 3)
    return img, truth


def photograph(page, rng, out=(1500, 2000)):
    h, w = page.shape
    table = np.full((out[1], out[0], 3), rng.uniform(40, 120, 3), np.float32)
    s = rng.uniform(0.78, 0.92) * min(out[0] / w, out[1] / h)
    cw, ch = w * s, h * s
    a = np.deg2rad(rng.uniform(-10, 10))
    R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    quad = np.array([[-cw / 2, -ch / 2], [cw / 2, -ch / 2], [cw / 2, ch / 2], [-cw / 2, ch / 2]])
    t = rng.uniform(0, 0.08) * cw
    quad[0, 0] += t
    quad[1, 0] -= t  # perspective: top edge further away
    quad = quad @ R.T + [out[0] / 2 + rng.normal(0, 20), out[1] / 2 + rng.normal(0, 20)]
    H = cv2.getPerspectiveTransform(np.float32([[0, 0], [w, 0], [w, h], [0, h]]), np.float32(quad))
    pg = cv2.warpPerspective(cv2.cvtColor(page, cv2.COLOR_GRAY2BGR), H, out).astype(np.float32)
    mask = cv2.warpPerspective(np.ones((h, w), np.float32), H, out)
    img = table * (1 - mask[..., None]) + pg * np.array([0.97, 0.99, 1.0]) * mask[..., None]
    yy, xx = np.mgrid[0:out[1], 0:out[0]]
    ang = rng.uniform(0, 2 * np.pi)
    light = 0.7 + 0.35 * ((np.cos(ang) * xx / out[0] + np.sin(ang) * yy / out[1]) % 1.0)
    img *= light[..., None]
    if rng.random() < 0.6:  # shadow of the phone / hand
        sh = np.zeros(img.shape[:2], np.float32)
        pts = (rng.random((3, 2)) * out).astype(np.int32)
        cv2.fillConvexPoly(sh, cv2.convexHull(pts), 1.0)
        img *= (1 - 0.4 * cv2.GaussianBlur(sh, (0, 0), 30))[..., None]
    img = cv2.GaussianBlur(img, (0, 0), rng.uniform(0.5, 1.3)) + rng.normal(0, 3, img.shape)
    return np.clip(img, 0, 255).astype(np.uint8)


def make_class(n_students=40, seed=0):
    rng = np.random.default_rng(seed)
    key = "".join(rng.choice(list(OPTIONS), N_Q))
    difficulty = rng.normal(0, 1.1, N_Q)
    sheets = []
    for _ in range(n_students):
        page, truth = fill_sheet(rng, key, rng.normal(0.3, 1.0), difficulty)
        sheets.append((photograph(page, rng), truth))
    return key, difficulty, sheets
