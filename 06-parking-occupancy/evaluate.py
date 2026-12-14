"""Calibrate on one simulated day, test on two other days.

    python evaluate.py
Writes results/*.md, results/bays.json (the bay polygons), docs/occupancy.png, docs/demo.gif
"""
import json
import sys
from pathlib import Path

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cvkit import label, save_gif, write_results  # noqa: E402
from parking import BayMonitor, draw  # noqa: E402
from synth import bays_in_image, make_day  # noqa: E402


def run(frames, bays, **kw):
    smooth = kw.pop("smooth", True)
    mon = BayMonitor(bays, frames[0].shape, **kw)
    preds, feats = [], []
    for f in frames:
        p, x = mon.update(f, smooth)
        preds.append(p)
        feats.append(x)
    return np.array(preds), np.array(feats)


def metrics(pred, truth):
    acc = (pred == truth).mean()
    tp = (pred & truth).sum()
    prec, rec = tp / max(pred.sum(), 1), tp / max(truth.sum(), 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-9)
    flips = np.abs(np.diff(pred.astype(int), axis=0)).sum() - np.abs(np.diff(truth.astype(int), axis=0)).sum()
    count_err = np.abs(pred.sum(1) - truth.sum(1)).mean()
    return acc, f1, flips, count_err


def main():
    here = Path(__file__).parent
    bays = bays_in_image()
    (here / "results").mkdir(exist_ok=True)
    json.dump([[[round(x, 1), round(y, 1)] for x, y in b] for b in bays], open(here / "results" / "bays.json", "w"))

    # 1) calibration day: pick the edge-density threshold that best separates empty / occupied
    cal_frames, cal_truth = make_day(seed=1)
    _, feats = run(cal_frames, bays, smooth=False)
    cands = np.linspace(0.005, 0.2, 80)
    accs = [((feats > c) == cal_truth).mean() for c in cands]
    thr = float(cands[int(np.argmax(accs))])
    _, feats_raw = run(cal_frames, bays, smooth=False, normalise=False)
    thr_raw = float(cands[int(np.argmax([((feats_raw > c) == cal_truth).mean() for c in cands]))])

    # 2) test days
    rows = []
    test = [make_day(seed=s) for s in (2, 3)]
    variants = {"final: normalised edges + 3-frame majority": dict(threshold=thr),
                "7-frame majority (smoother, slower)": dict(threshold=thr, window=7),
                "edge density, no smoothing": dict(threshold=thr, smooth=False),
                "no brightness normalisation": dict(threshold=thr_raw, normalise=False),
                "MOG2 background subtraction": dict(method="mog2")}
    keep = {}
    for name, kw in variants.items():
        ms = []
        for frames, truth in test:
            pred, _ = run(frames, bays, **dict(kw))
            ms.append(metrics(pred, truth))
            keep.setdefault(name, []).append(pred)
        m = np.mean(ms, axis=0)
        rows.append([name, f"{100 * m[0]:.1f}%", f"{m[1]:.3f}", f"{m[2]:+.0f}", f"{m[3]:.2f}"])
    write_results(here / "results" / "results.md", "Bay occupancy, 2 test days x 600 frames x 16 bays (19,200 bay-frames)",
                  ["Method", "Bay accuracy", "F1 (occupied)", "Extra state flips / day", "Free-count error (bays)"], rows,
                  f"Edge-density thresholds calibrated on a separate day: {thr:.3f} (normalised), {thr_raw:.3f} (raw)")

    # occupancy-rate chart for test day 1 (stretch goal)
    frames, truth = test[0]
    pred = keep["final: normalised edges + 3-frame majority"][0]
    mog = keep["MOG2 background subtraction"][0]
    hours = 8 + np.arange(len(frames)) / 60
    fig, ax = plt.subplots(figsize=(8, 3.2), dpi=110)
    ax.plot(hours, 100 * truth.mean(1), color="#888", lw=3, label="ground truth")
    ax.plot(hours, 100 * pred.mean(1), color="#1f6feb", lw=1.6, label="edge density + smoothing")
    ax.plot(hours, 100 * mog.mean(1), color="#d1495b", lw=1.2, ls="--", label="MOG2")
    ax.set_xlabel("time of day (h)")
    ax.set_ylabel("occupancy (%)")
    ax.set_ylim(0, 105)
    ax.legend(frameon=False, loc="upper right", fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(here / "docs" / "occupancy.png")

    gif = []
    for t in range(0, len(frames), 25):
        h = 8 + t / 60
        gif.append(label(draw(frames[t], bays, pred[t], f"{int(h):02d}:{int(60 * (h % 1)):02d}"), f"frame {t}  |  true occupied {truth[t].sum()}"))
    save_gif(gif, here / "docs" / "demo.gif", duration=300, width=640)
    cv2.imwrite(str(here / "docs" / "frame.png"), draw(frames[200], bays, pred[200], "11:20"))


if __name__ == "__main__":
    main()
