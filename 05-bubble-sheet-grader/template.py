"""Bubble-sheet layout (single source of truth) and a printable template.

Coordinates are in millimetres on an A4 page. 30 questions x 5 options in two columns, with four
solid square corner markers used to rectify the photo.

    python template.py --out sheet.png      # print at 100% scale on A4
"""
import argparse

import cv2
import numpy as np

PAGE_MM = (210, 297)
MARKER_MM = 15
MARKER_CENTRES = [(17.5, 17.5), (192.5, 17.5), (192.5, 279.5), (17.5, 279.5)]  # TL, TR, BR, BL
N_Q, OPTIONS = 30, "ABCDE"
BUBBLE_R_MM = 3.5


def bubble_centres():
    """Return {(q, option_index): (x_mm, y_mm)} for every bubble."""
    out = {}
    for q in range(N_Q):
        col, row = divmod(q, 15)
        x0 = 45 + col * 85
        y = 75 + row * 13.5
        for k in range(len(OPTIONS)):
            out[(q, k)] = (x0 + k * 12, y)
    return out


def render(px_per_mm=10):
    """Render the blank sheet as a grayscale image."""
    W, H = int(PAGE_MM[0] * px_per_mm), int(PAGE_MM[1] * px_per_mm)
    img = np.full((H, W), 255, np.uint8)
    s = px_per_mm
    for cx, cy in MARKER_CENTRES:
        h = MARKER_MM / 2
        cv2.rectangle(img, (int((cx - h) * s), int((cy - h) * s)), (int((cx + h) * s), int((cy + h) * s)), 0, -1)
    cv2.putText(img, "CSE381 QUIZ - ANSWER SHEET", (int(40 * s), int(30 * s)), cv2.FONT_HERSHEY_SIMPLEX, 0.13 * s, 0, max(1, s // 4))
    cv2.putText(img, "Student ID: ______________   Version: __", (int(40 * s), int(45 * s)), cv2.FONT_HERSHEY_SIMPLEX, 0.09 * s, 0, max(1, s // 5))
    cv2.putText(img, "Fill ONE bubble per question completely. Erase cleanly.", (int(40 * s), int(56 * s)), cv2.FONT_HERSHEY_SIMPLEX, 0.065 * s, 80, 1)
    for (q, k), (x, y) in bubble_centres().items():
        cv2.circle(img, (int(x * s), int(y * s)), int(BUBBLE_R_MM * s), 0, max(1, s // 5), cv2.LINE_AA)
        cv2.putText(img, OPTIONS[k], (int((x - 1.3) * s), int((y + 1.3) * s)), cv2.FONT_HERSHEY_SIMPLEX, 0.035 * s, 170, 1, cv2.LINE_AA)
        if k == 0:
            cv2.putText(img, f"{q + 1:2d}", (int((x - 14) * s), int((y + 1.5) * s)), cv2.FONT_HERSHEY_SIMPLEX, 0.05 * s, 0, max(1, s // 5))
    return img


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="sheet.png")
    a = ap.parse_args()
    cv2.imwrite(a.out, render(12))
    print("wrote", a.out, "- print on A4 at 100% scale")
