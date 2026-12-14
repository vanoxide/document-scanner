"""Benchmark the coin counter on 60 synthetic photos with known coins.

    python evaluate.py

Metrics: coin detection recall/precision, denomination accuracy (on matched coins),
photos whose TOTAL VALUE is exactly right. Ablation: perspective correction and colour check.
"""
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cvkit import hstack, label, save_gif, write_results  # noqa: E402
from coins import COINS, count_coins, draw  # noqa: E402
from synth import make_photo  # noqa: E402

N = 60


def score(res, gt, photo_shape):
    if res is None:
        return 0, 0, len(gt), 0, False, []
    # map detections back to photo coordinates for matching
    pts = np.float32([[c[0], c[1]] for c in res["coins"]]).reshape(-1, 1, 2)
    if res["H"] is not None and len(pts):
        pts = cv2.perspectiveTransform(pts, np.linalg.inv(res["H"]))
    pts = pts.reshape(-1, 2)
    used, tp, correct, derr = set(), 0, 0, []
    for g in gt:
        if len(pts) == 0:
            break
        d = np.linalg.norm(pts - g["xy"], axis=1)
        j = int(d.argmin())
        if d[j] < 40 and j not in used:
            used.add(j)
            tp += 1
            correct += res["coins"][j][3] == g["kind"]
            derr.append(abs(res["coins"][j][2] - COINS[g["kind"]]["mm"]))
    fp = len(pts) - tp
    true_total = sum(COINS[g["kind"]]["value"] for g in gt)
    return tp, fp, len(gt), correct, abs(res["total"] - true_total) < 1e-6, derr


def main():
    here = Path(__file__).parent
    data = [make_photo(s) for s in range(N)]
    variants = {"final: rectify + size + colour": dict(),
                "size only (no colour check)": dict(use_colour=False),
                "no perspective correction": dict(rectify_view=False),
                "neither": dict(rectify_view=False, use_colour=False)}
    rows, per_tilt = [], {"low": [], "high": []}
    for name, kw in variants.items():
        TP = FP = NG = COR = EX = 0
        DERR = []
        for photo, gt, tilt in data:
            tp, fp, ng, cor, exact, derr = score(count_coins(photo, **kw), gt, photo.shape)
            TP, FP, NG, COR, EX = TP + tp, FP + fp, NG + ng, COR + cor, EX + exact
            DERR += derr
            if name.startswith("final"):
                per_tilt["high" if tilt > 0.15 else "low"].append(exact)
        rows.append([name, f"{100 * TP / NG:.1f}%", f"{100 * TP / max(TP + FP, 1):.1f}%",
                     f"{np.mean(DERR):.2f} (max {np.max(DERR):.1f})", f"{100 * COR / max(TP, 1):.1f}%", f"{EX}/{N}"])
    total_coins = sum(len(g) for _, g, _ in data)
    write_results(here / "results" / "results.md", f"Coin counter ({N} photos, {total_coins} coins)",
                  ["Variant", "Coins found (recall)", "Precision", "Diameter error (mm)", "Denomination correct", "Exact total value"],
                  rows, f"Final pipeline, exact total: camera tilt < 15%: {sum(per_tilt['low'])}/{len(per_tilt['low'])}, "
                        f"tilt > 15%: {sum(per_tilt['high'])}/{len(per_tilt['high'])}")

    frames = []
    for s in range(6):
        photo, gt, tilt = data[s]
        res = count_coins(photo)
        true_total = sum(COINS[g["kind"]]["value"] for g in gt)
        frames.append(label(photo, f"photo {s + 1}: tilted camera, true total {true_total:.2f} EGP"))
        frames.append(label(draw(res), "rectified with the marker + counted"))
    save_gif(frames, here / "docs" / "demo.gif", duration=1100, width=720)
    photo, gt, _ = data[1]
    res = count_coins(photo)
    cv2.imwrite(str(here / "docs" / "pipeline.png"),
                hstack([label(photo, "1. phone photo (tilted)", 380), label(res["view"], "2. marker homography: top-down mm", 380),
                        label(draw(res), "3. HoughCircles + size + colour", 380)]))


if __name__ == "__main__":
    main()
