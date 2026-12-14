"""Grade photographed bubble sheets.

Pipeline: find the 4 corner markers -> homography to the template (5 px/mm) -> illumination
normalisation (divide by a blurred background) -> dark-pixel fill ratio inside each bubble ->
answer / BLANK / MULTIPLE decision -> score against the key -> item analysis for the class.

Ambiguous sheets are FLAGGED for manual review instead of silently mis-graded.

    python grader.py --photos scans/ --key ABCDEABCDE... --out results.csv
"""
import argparse
import csv
from pathlib import Path

import cv2
import numpy as np

from template import BUBBLE_R_MM, MARKER_CENTRES, N_Q, OPTIONS, PAGE_MM, bubble_centres

PPM = 5  # px per mm of the rectified sheet
FILLED, AMBIG_RATIO = 0.38, 0.65


def order(pts):
    pts = np.asarray(pts, np.float32)
    s, d = pts.sum(1), np.diff(pts, axis=1).ravel()
    return np.float32([pts[s.argmin()], pts[d.argmin()], pts[s.argmax()], pts[d.argmax()]])


def find_markers(gray):
    """The four corner markers are the largest solid, square, dark blobs."""
    th = cv2.adaptiveThreshold(cv2.GaussianBlur(gray, (5, 5), 0), 255, cv2.ADAPTIVE_THRESH_MEAN_C,
                               cv2.THRESH_BINARY_INV, 51, 15)
    cnts, _ = cv2.findContours(th, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)  # markers sit inside the page outline
    cands = []
    img_area = gray.shape[0] * gray.shape[1]
    for c in cnts:
        a = cv2.contourArea(c)
        if a < 1e-4 * img_area or a > 0.02 * img_area:  # too small, or the page outline itself
            continue
        x, y, w, h = cv2.boundingRect(c)
        hull = cv2.contourArea(cv2.convexHull(c))
        approx = cv2.approxPolyDP(c, 0.06 * cv2.arcLength(c, True), True)
        if len(approx) == 4 and 0.6 < w / h < 1.6 and a / max(hull, 1) > 0.9:
            M = cv2.moments(c)
            cands.append((a, (M["m10"] / M["m00"], M["m01"] / M["m00"])))
    if len(cands) < 4:
        return None
    cands.sort(key=lambda t: -t[0])
    big = [c for a, c in cands if a > 0.35 * cands[0][0]]  # markers are similar in size
    if len(big) < 4:
        return None
    return order(big)  # extreme points: TL, TR, BR, BL


def rectify(photo):
    gray = cv2.cvtColor(photo, cv2.COLOR_BGR2GRAY) if photo.ndim == 3 else photo
    m = find_markers(gray)
    if m is None:
        return None
    dst = np.float32(MARKER_CENTRES) * PPM
    H = cv2.getPerspectiveTransform(m, dst)
    return cv2.warpPerspective(gray, H, (PAGE_MM[0] * PPM, PAGE_MM[1] * PPM), borderValue=255)


def fill_ratios(sheet, normalise=True):
    """Fraction of 'pencil-dark' pixels inside each bubble (inner 75%, so the printed ring is ignored)."""
    g = sheet.astype(np.float32)
    if normalise:  # remove shadows / lighting gradient: divide by the local paper brightness
        bg = cv2.dilate(sheet, np.ones((15, 15), np.uint8))
        bg = cv2.GaussianBlur(bg, (0, 0), 15).astype(np.float32)
        rel = g / np.maximum(bg, 1)
        dark = rel < 0.62
    else:  # naive: one global Otsu threshold
        _, t = cv2.threshold(sheet, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        dark = t == 0
    r = BUBBLE_R_MM * PPM * 0.75
    yy, xx = np.mgrid[-int(r):int(r) + 1, -int(r):int(r) + 1]
    disk = xx ** 2 + yy ** 2 <= r ** 2
    fills = np.zeros((N_Q, len(OPTIONS)))
    for (q, k), (x, y) in bubble_centres().items():
        cx, cy = int(round(x * PPM)), int(round(y * PPM))
        patch = dark[cy - int(r):cy + int(r) + 1, cx - int(r):cx + int(r) + 1]
        fills[q, k] = patch[disk].mean()
    return fills


def decide(fills, flag_ambiguous=True):
    """Return per-question answers: a letter, 'BLANK' or 'MULTIPLE'."""
    answers = []
    for f in fills:
        order_ = np.argsort(-f)
        best, second = f[order_[0]], f[order_[1]]
        if best < FILLED:
            answers.append("BLANK")
        elif flag_ambiguous and second >= FILLED * 0.8 and second > AMBIG_RATIO * best:
            answers.append("MULTIPLE")
        else:
            answers.append(OPTIONS[order_[0]])
    return answers


def grade(photo, key, normalise=True, flag_ambiguous=True):
    sheet = rectify(photo)
    if sheet is None:
        return None
    fills = fill_ratios(sheet, normalise)
    ans = decide(fills, flag_ambiguous)
    score = sum(a == k for a, k in zip(ans, key))
    flags = [i + 1 for i, a in enumerate(ans) if a in ("BLANK", "MULTIPLE")]
    return {"answers": ans, "score": score, "flags": flags, "sheet": sheet, "fills": fills}


def item_analysis(all_answers, key):
    """Facility (fraction correct) and discrimination (top 27% minus bottom 27%) per question."""
    A = np.array([[a == k for a, k in zip(ans, key)] for ans in all_answers], float)
    totals = A.sum(1)
    n = max(1, int(round(0.27 * len(A))))
    idx = np.argsort(totals)
    low, high = A[idx[:n]], A[idx[-n:]]
    return A.mean(0), high.mean(0) - low.mean(0)


def draw(res, key):
    out = cv2.cvtColor(res["sheet"], cv2.COLOR_GRAY2BGR)
    for q, a in enumerate(res["answers"]):
        for k in range(len(OPTIONS)):
            x, y = bubble_centres()[(q, k)]
            c = (int(x * PPM), int(y * PPM))
            if OPTIONS[k] == key[q]:
                cv2.circle(out, c, int(BUBBLE_R_MM * PPM) + 3, (0, 170, 0), 2)
            if a == OPTIONS[k] and a != key[q]:
                cv2.circle(out, c, int(BUBBLE_R_MM * PPM) + 3, (0, 0, 230), 3)
        if a in ("BLANK", "MULTIPLE"):
            x, y = bubble_centres()[(q, 4)]
            cv2.putText(out, a, (int((x + 6) * PPM), int((y + 1.5) * PPM)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 120, 255), 2)
    cv2.rectangle(out, (0, 0), (out.shape[1], 45), (30, 30, 30), -1)
    cv2.putText(out, f"score {res['score']}/{N_Q}   review: {res['flags'] or 'none'}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2)
    return out


def main():
    ap = argparse.ArgumentParser(description="Grade a folder of photographed bubble sheets.")
    ap.add_argument("--photos", required=True)
    ap.add_argument("--key", required=True, help=f"{N_Q} letters, e.g. ABCDE...")
    ap.add_argument("--out", default="grades.csv")
    a = ap.parse_args()
    key = a.key.upper()
    rows, answers = [], []
    for p in sorted(Path(a.photos).glob("*.*")):
        res = grade(cv2.imread(str(p)), key)
        if res is None:
            print(f"{p.name}: corner markers not found")
            continue
        answers.append(res["answers"])
        rows.append([p.name, res["score"], " ".join(map(str, res["flags"]))])
        print(f"{p.name}: {res['score']}/{N_Q}  review questions: {res['flags'] or '-'}")
    with open(a.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["sheet", "score", "questions_to_review"])
        w.writerows(rows)
    if answers:
        fac, disc = item_analysis(answers, key)
        for q in range(N_Q):
            print(f"Q{q + 1:2d}: facility {fac[q]:.2f}  discrimination {disc[q]:+.2f}")


if __name__ == "__main__":
    main()
