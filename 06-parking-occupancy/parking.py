"""Smart parking occupancy monitor for one fixed camera.

Pipeline: bay polygons defined once (bays.json) -> local brightness normalisation -> per bay, edge density inside the (shrunk) bay
polygon -> occupied if above a threshold calibrated on a separate clip -> temporal smoothing
(majority vote over the last 3 frames) so a pedestrian walking through a bay doesn't flip it.

Edges are used instead of colour/brightness because they ignore the time of day: a parked car has
outlines, windows and mirrors; an empty bay is mostly smooth asphalt in sun or shade.

    python parking.py --video carpark.mp4 --bays bays.json --threshold 0.06
"""
import argparse
import json
from collections import deque

import cv2
import numpy as np


class BayMonitor:
    def __init__(self, bays, shape, threshold=0.06, window=3, method="edges", normalise=True):
        self.normalise = normalise
        self.bays = [np.asarray(b, np.float32) for b in bays]
        self.threshold, self.window, self.method = threshold, window, method
        self.masks = []
        for b in self.bays:
            m = np.zeros(shape[:2], np.uint8)
            c = b.mean(0)
            shrunk = (c + 0.8 * (b - c)).astype(np.int32)  # stay clear of the painted lines
            cv2.fillPoly(m, [shrunk], 1)
            self.masks.append(m.astype(bool))
        self.history = [deque(maxlen=window) for _ in bays]
        self.mog = cv2.createBackgroundSubtractorMOG2(history=200, varThreshold=25, detectShadows=False)

    def features(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if self.method == "mog2":
            fg = self.mog.apply(frame) > 0
            return np.array([fg[m].mean() for m in self.masks])
        if self.normalise:
            # divide by local brightness: the same car gives the same edges at 8 am, noon,
            # dusk or under a cloud shadow (Canny thresholds are absolute, light is not)
            g = gray.astype(np.float32)
            local = cv2.GaussianBlur(g, (0, 0), 21) + 1
            gray = np.clip(g / local * 110, 0, 255).astype(np.uint8)
        blur = cv2.GaussianBlur(gray, (5, 5), 0)
        edges = cv2.Canny(blur, 40, 110) > 0
        return np.array([edges[m].mean() for m in self.masks])

    def update(self, frame, smooth=True):
        f = self.features(frame)
        thr = 0.3 if self.method == "mog2" else self.threshold
        raw = f > thr
        if not smooth:
            return raw, f
        out = []
        for h, r in zip(self.history, raw):
            h.append(bool(r))
            out.append(sum(h) * 2 > len(h))
        return np.array(out), f


def draw(frame, bays, occ, t_label=""):
    out = frame.copy()
    overlay = out.copy()
    for b, o in zip(bays, occ):
        cv2.fillPoly(overlay, [np.asarray(b, np.int32)], (0, 0, 220) if o else (0, 200, 0))
    out = cv2.addWeighted(overlay, 0.35, out, 0.65, 0)
    free = int(len(occ) - np.sum(occ))
    cv2.rectangle(out, (0, 0), (out.shape[1], 34), (30, 30, 30), -1)
    cv2.putText(out, f"{free}/{len(occ)} bays free   {t_label}", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    return out


def main():
    ap = argparse.ArgumentParser(description="Count free parking bays in a fixed-camera video.")
    ap.add_argument("--video", required=True)
    ap.add_argument("--bays", required=True, help="JSON list of bay polygons [[x,y]x4] in image pixels")
    ap.add_argument("--threshold", type=float, default=0.06)
    ap.add_argument("--out", default="parking_out.mp4")
    a = ap.parse_args()
    bays = json.load(open(a.bays))
    cap = cv2.VideoCapture(a.video)
    ok, frame = cap.read()
    mon = BayMonitor(bays, frame.shape, a.threshold)
    wr = cv2.VideoWriter(a.out, cv2.VideoWriter_fourcc(*"mp4v"), cap.get(cv2.CAP_PROP_FPS) or 10, frame.shape[1::-1])
    log = []
    while ok:
        occ, _ = mon.update(frame)
        log.append(int(occ.sum()))
        wr.write(draw(frame, bays, occ))
        ok, frame = cap.read()
    wr.release()
    print(f"frames: {len(log)}, mean occupancy {np.mean(log) / len(bays):.0%}, saved {a.out}")


if __name__ == "__main__":
    main()
