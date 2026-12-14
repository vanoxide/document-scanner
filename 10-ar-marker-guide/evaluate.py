"""Benchmark marker-based pose estimation against exact ground truth.

    python evaluate.py
"""
import sys
from pathlib import Path

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ar import SIDE, PoseTracker, draw_guide, rot_angle  # noqa: E402
from cvkit import hstack, label, save_gif, write_results  # noqa: E402
from synth import K, look_at_pose, random_pose, render  # noqa: E402

N = 300


def errors(res, R, t):
    if res is None:
        return None
    Re = cv2.Rodrigues(res[0])[0]
    return rot_angle(R, Re), np.linalg.norm(res[1].ravel() - t)


def box_corner_px(rv, tv):
    p, _ = cv2.projectPoints(np.float32([[SIDE / 2 + 35, SIDE / 2 + 35, -55]]), rv, tv, K, np.zeros(5))
    return p.ravel()


def main():
    here = Path(__file__).parent
    rng = np.random.default_rng(3)
    views = []
    for _ in range(N):
        R, t = random_pose(rng)
        img, _ = render(R, t, rng, noise=rng.uniform(2, 6), blur=rng.uniform(0, 1.2))
        views.append((img, R, t))
    variants = {"final: whole board + sub-pixel corners + IPPE + refinement": dict(),
                "no sub-pixel corner refinement": dict(refine=False),
                "iterative solvePnP instead of IPPE": dict(method="iterative"),
                "single marker (IPPE + sub-pixel)": dict(board=False),
                "textbook: single marker, iterative, no refinement": dict(board=False, method="iterative", refine=False)}
    rows, per_dist = [], {}
    dists = np.array([np.linalg.norm(t) for _, _, t in views])
    for name, kw in variants.items():
        er, et, rel, det = [], [], [], 0
        flags = np.zeros(N, bool)
        for k, (img, R, t) in enumerate(views):
            e = errors(PoseTracker(K, smooth=False, **kw).update(img), R, t)
            if e is None:
                continue
            det += 1
            er.append(e[0]); et.append(e[1]); rel.append(e[1] / dists[k]); flags[k] = True
        er, et = np.array(er), np.array(et)
        per_dist[name] = (dists[flags], et)
        rows.append([name, f"{100 * det / N:.1f}%", f"{np.median(er):.2f}", f"{np.median(et):.2f}",
                     f"{100 * np.median(rel):.2f}%", f"{100 * np.mean(er > 10):.1f}%"])
    write_results(here / "results" / "results.md", f"Pose accuracy, {N} random views (25-110 cm, tilt 0-65 deg, noise + blur)",
                  ["Method", "Detected", "Rotation error (deg, median)", "Position error (mm, median)",
                   "Position error (% of distance)", "Flipped poses (>10 deg)"], rows)

    # --- sequences: jitter on a still camera, ambiguity flips on a far, nearly head-on camera
    def sequence(poses, seed, **kw):
        r = np.random.default_rng(seed)
        trk, out, bg = PoseTracker(K, **kw), [], None
        for R, t in poses:
            img, bg = render(R, t, r, noise=5, blur=0.8, background=bg)
            out.append((trk.update(img), R, t, img))
        return out

    still = [look_at_pose([SIDE / 2 + 120, SIDE / 2 + 80, -650])] * 120
    far = [look_at_pose([SIDE / 2 + 60 * np.sin(i / 15), SIDE / 2 + 40 * np.cos(i / 23), -2100]) for i in range(150)]
    seq_rows = []
    for name, kw in {"final: whole board + adaptive smoothing": dict(),
                     "no smoothing": dict(smooth=False),
                     "single marker, no smoothing": dict(board=False, smooth=False)}.items():
        s = sequence(still, 1, **kw)
        px = np.array([box_corner_px(r[0], r[1]) for r, *_ in s if r is not None])
        f = sequence(far, 2, **kw)
        flips = sum(1 for r, R, t, _ in f if r is not None and errors(r, R, t)[0] > 10)
        seq_rows.append([name, f"{np.linalg.norm(np.diff(px, axis=0), axis=1).mean():.2f}", f"{flips}/{len(far)}"])
    write_results(here / "results" / "sequences.md", "Video behaviour",
                  ["Method", "Jitter of the virtual box on a still camera (px / frame)",
                   "Flipped poses, head-on camera at 2.1 m"], seq_rows)

    # --- error vs distance chart
    fig, ax = plt.subplots(figsize=(7.5, 3.6), dpi=110)
    bins = np.arange(250, 1201, 150)
    for name, col in [("final: whole board + sub-pixel corners + IPPE + refinement", "#1f6feb"),
                      ("textbook: single marker, iterative, no refinement", "#d1495b")]:
        d, e = per_dist[name]
        mids, med = [], []
        for a, b in zip(bins[:-1], bins[1:]):
            m = (d >= a) & (d < b)
            if m.sum() > 3:
                mids.append((a + b) / 20); med.append(np.median(e[m]))
        ax.plot(mids, med, "o-", color=col, lw=2, label={"final": "final (whole board, sub-pixel, IPPE)",
                                                          "textbook": "textbook (single marker, no refinement)"}[name.split(":")[0]])
    ax.set_xlabel("camera distance (cm)"); ax.set_ylabel("median position error (mm)")
    ax.spines[["top", "right"]].set_visible(False); ax.legend(frameon=False); ax.grid(alpha=0.25)
    fig.tight_layout(); fig.savefig(here / "docs" / "error_vs_distance.png"); plt.close(fig)

    # --- demo: orbit with AR guide
    orbit = []
    for i in range(48):
        a = 2 * np.pi * i / 48
        orbit.append(look_at_pose([SIDE / 2 + 380 * np.cos(a), SIDE / 2 + 380 * np.sin(a), -420 - 120 * np.sin(2 * a)]))
    s = sequence(orbit, 5)
    frames = [label(draw_guide(img, r[0], r[1], K, t=i / 12) if r else img, "AR assembly guide: box + arrow anchored to the board")
              for i, (r, R, t, img) in enumerate(s)]
    save_gif(frames[::2], here / "docs" / "demo.gif", duration=120, width=560)
    r, R, t, img = s[6]
    det = img.copy()
    trk = PoseTracker(K, smooth=False)
    rr = trk.update(img)
    cv2.aruco.drawDetectedMarkers(det, rr[2], rr[3])
    ax_img = img.copy()
    cv2.drawFrameAxes(ax_img, K, np.zeros(5), rr[0], rr[1], 60, 3)
    cx, cy = box_corner_px(rr[0], rr[1]).astype(int)
    y0, x0 = int(np.clip(cy - 190, 0, 720 - 380)), int(np.clip(cx - 250, 0, 1280 - 500))
    crop = lambda im: im[y0:y0 + 380, x0:x0 + 500]
    cv2.imwrite(str(here / "docs" / "pipeline.png"),
                hstack([label(crop(det), "1. markers + sub-pixel corners", 300), label(crop(ax_img), "2. camera pose (board axes)", 300),
                        label(crop(draw_guide(img, rr[0], rr[1], K)), "3. 3D content rendered", 300)]))


if __name__ == "__main__":
    main()
