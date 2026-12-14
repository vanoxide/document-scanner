"""Calibrate the (synthetic) camera, then measure produce in 40 ray-traced photos.

    python evaluate.py
"""
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cvkit import hstack, label, save_gif, write_results  # noqa: E402
from render import DIST_TRUE, K_TRUE, calibration_views, produce_photo  # noqa: E402
from sizer import calibrate, draw, measure  # noqa: E402

N = 40


def match(res, fruits, R, t):
    """Pair each detected item with the true fruit whose centre projects nearest to it."""
    pairs = []
    for f in fruits:
        p, _ = cv2.projectPoints(np.float32([[f["x"], f["y"], f["c"]]]), cv2.Rodrigues(R)[0], t, K_TRUE, DIST_TRUE)
        p = p.ravel()
        best = min(res["items"], key=lambda it: np.hypot(it["px"][0] - p[0], it["px"][1] - p[1]), default=None)
        if best is not None and np.hypot(best["px"][0] - p[0], best["px"][1] - p[1]) < 40:
            pairs.append((f, best))
    return pairs


def main():
    here = Path(__file__).parent
    views = calibration_views(14)
    K, dist, rms, n_used = calibrate(views)
    f_err = abs(K[0, 0] - K_TRUE[0, 0]) / K_TRUE[0, 0] * 100
    c_err = np.hypot(K[0, 2] - K_TRUE[0, 2], K[1, 2] - K_TRUE[1, 2])

    data = [produce_photo(1000 + s) for s in range(N)]
    variants = {"final: 3D ellipsoid fitted to the outline rays": dict(K=K, dist=dist, mode="fit3d"),
                "outline projected to a plane at half height": dict(K=K, dist=dist, mode="height"),
                "no height correction (outline projected onto the table)": dict(K=K, dist=dist, mode="plane"),
                "3D fit without the lens-distortion model": dict(K=K, dist=np.zeros(5), mode="fit3d"),
                "naive: one px-per-mm scale from the card": dict(K=K, dist=dist, mode="naive")}
    rows, kinds_ok, ripe_ok, ripe_n, found, total = [], 0, 0, 0, 0, 0
    for name, kw in variants.items():
        errL, errW, rel = [], [], []
        for img, fruits, (R, t) in data:
            res = measure(img, kw["K"], kw["dist"], kw["mode"])
            if res is None:
                continue
            pairs = match(res, fruits, R, t)
            if name.startswith("final"):
                found += len(pairs)
                total += len(fruits)
            for f, it in pairs:
                L, Wd = 2 * max(f["a"], f["b"]), 2 * min(f["a"], f["b"])
                errL.append(abs(it["length"] - L))
                errW.append(abs(it["width"] - Wd))
                rel.append(abs(it["length"] - L) / L)
                if name.startswith("final"):
                    kinds_ok += it["kind"] == f["kind"]
                    if f["kind"] == "tomato":
                        ripe_n += 1
                        ripe_ok += it["ripeness"] == f["ripeness"]
        rows.append([name, f"{np.mean(errL):.2f}", f"{np.mean(errW):.2f}", f"{100 * np.mean(rel):.1f}%",
                     f"{100 * np.mean(np.array(rel) < 0.05):.0f}%"])
    write_results(here / "results" / "results.md", f"Produce sizing ({N} photos)",
                  ["Method", "Length error (mm)", "Width error (mm)", "Length error (%)", "Within 5%"], rows,
                  f"Calibration: {n_used} views, RMS reprojection {rms:.3f} px, fx error {f_err:.2f}%, "
                  f"principal point error {c_err:.1f} px.\n\nDetected {found}/{total} items; produce type correct "
                  f"{100 * kinds_ok / max(found, 1):.1f}%; tomato ripeness correct {ripe_ok}/{ripe_n}.")

    frames = []
    for img, fruits, _ in data[:8]:
        res = measure(img, K, dist)
        frames += [label(img, "ray-traced photo (true sizes known)"), label(draw(img, res), "measured in mm + type / ripeness")]
    save_gif(frames, here / "docs" / "demo.gif", duration=1100, width=720)
    img, fruits, _ = data[2]
    res = measure(img, K, dist)
    cv2.imwrite(str(here / "docs" / "pipeline.png"),
                hstack([label(views[0], "1. calibration view (1 of 14)", 300), label(res["mask"], "2. segmentation", 300),
                        label(draw(img, res), "3. card pose + 3D ellipsoid fit", 300)]))


if __name__ == "__main__":
    main()
