"""Classical, explainable lane detector with lane-departure warning.

Pipeline (every step can be audited, unlike a CNN):
  grayscale -> Gaussian blur (CLAHE optional: it was tested and hurt at night) -> Canny -> trapezoid ROI mask
  -> HoughLinesP -> slope-based left/right separation -> length-weighted line fit
  -> temporal smoothing (EMA + hold-last-good) -> lane-centre offset in metres -> warning

    python lane.py --video my_dashcam.mp4 --out lanes.mp4
"""
import argparse

import cv2
import numpy as np

LANE_WIDTH_M = 3.5  # standard lane width, used to convert pixels to metres


class LaneDetector:
    def __init__(self, width, height, use_clahe=False, smooth=True, alpha=0.5,
                 hold_frames=8, warn_m=0.6):
        self.W, self.H = width, height
        self.use_clahe, self.smooth, self.alpha = use_clahe, smooth, alpha
        self.hold_frames, self.warn_m = hold_frames, warn_m
        self.clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        self.y_top = int(0.62 * height)  # lanes are fitted from here down to the bottom
        # trapezoid; bottom corners extend past the frame so a lane line that drifts
        # off the side of the image (car close to the line) is still kept
        self.roi = np.array([[(-0.6 * width, height), (0.42 * width, self.y_top),
                              (0.58 * width, self.y_top), (1.6 * width, height)]], np.int32)
        self.state = {"left": None, "right": None}
        self.missing = {"left": 0, "right": 0}

    # --- individual stages (kept separate so the demo can show each one) ---
    def edges(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if self.use_clahe:
            gray = self.clahe.apply(gray)
        blur = cv2.GaussianBlur(gray, (5, 5), 0)
        med = np.median(blur[self.y_top:])
        return cv2.Canny(blur, int(max(10, 0.66 * med)), int(min(255, 1.33 * med + 40)))

    def mask_roi(self, edges):
        mask = np.zeros_like(edges)
        cv2.fillPoly(mask, self.roi, 255)
        return cv2.bitwise_and(edges, mask)

    def hough(self, roi_edges):
        lines = cv2.HoughLinesP(roi_edges, 1, np.pi / 180, threshold=20,
                                minLineLength=15, maxLineGap=60)
        return [] if lines is None else lines.reshape(-1, 4)

    def fit_sides(self, segments):
        """Split segments by slope sign and fit x = a*y + b for each side."""
        sides = {"left": [], "right": []}
        for x1, y1, x2, y2 in segments:
            if x1 == x2:
                continue
            slope = (y2 - y1) / (x2 - x1)
            if abs(slope) < 0.4:  # near-horizontal: shadows, crossings
                continue
            length = np.hypot(x2 - x1, y2 - y1)
            mid_x = (x1 + x2) / 2
            if slope < 0 and mid_x < 0.55 * self.W:
                sides["left"].append((x1, y1, x2, y2, length))
            elif slope > 0 and mid_x > 0.45 * self.W:
                sides["right"].append((x1, y1, x2, y2, length))
        fits = {}
        for side, segs in sides.items():
            segs = self._innermost(segs, side)
            if not segs:
                fits[side] = None
                continue
            ys = np.array([[s[1], s[3]] for s in segs]).ravel()
            xs = np.array([[s[0], s[2]] for s in segs]).ravel()
            w = np.repeat([s[4] for s in segs], 2)
            fits[side] = np.polyfit(ys, xs, 1, w=w)  # (a, b)
        return fits

    def _innermost(self, segs, side):
        """Keep only the lane line closest to the car on this side.

        Each segment is extended to the bottom row; segments whose bottom intercepts
        agree form one physical line. The road edge / next lane's line lies further out
        and would otherwise be averaged into the fit.
        """
        if not segs:
            return segs
        y = self.H - 1
        icpt = []
        for x1, y1, x2, y2, length in segs:
            icpt.append(x1 + (x2 - x1) * (y - y1) / (y2 - y1))
        icpt = np.array(icpt)
        lengths = np.array([s[4] for s in segs])
        tol = 0.07 * self.W
        order = np.argsort(-icpt) if side == "left" else np.argsort(icpt)  # inner first
        for i in order:
            group = np.abs(icpt - icpt[i]) < tol
            if lengths[group].sum() > 40:  # ignore tiny noise blobs
                return [s for s, g in zip(segs, group) if g]
        return []

    def update(self, fits):
        for side in ("left", "right"):
            new = fits[side]
            old = self.state[side]
            if new is None:
                self.missing[side] += 1
                if not self.smooth or self.missing[side] > self.hold_frames:
                    self.state[side] = None
                continue
            self.missing[side] = 0
            if self.smooth and old is not None:
                self.state[side] = (1 - self.alpha) * old + self.alpha * new
            else:
                self.state[side] = new
        return self.state

    # --- full step ---
    def process(self, frame):
        e = self.edges(frame)
        r = self.mask_roi(e)
        segs = self.hough(r)
        fits = self.update(self.fit_sides(segs))
        out = {"edges": e, "roi_edges": r, "segments": segs, "left": fits["left"],
               "right": fits["right"], "offset_m": None, "warning": False}
        if fits["left"] is not None and fits["right"] is not None:
            xl = np.polyval(fits["left"], self.H - 1)
            xr = np.polyval(fits["right"], self.H - 1)
            if xr - xl > 50:
                centre = (xl + xr) / 2
                out["offset_m"] = (self.W / 2 - centre) * LANE_WIDTH_M / (xr - xl)
                out["warning"] = abs(out["offset_m"]) > self.warn_m
        return out

    def x_at(self, side, y):
        fit = self.state[side]
        return None if fit is None else float(np.polyval(fit, y))


def draw(frame, det, res):
    out = frame.copy()
    for x1, y1, x2, y2 in res["segments"]:
        cv2.line(out, (int(x1), int(y1)), (int(x2), int(y2)), (0, 200, 255), 2)
    if res["left"] is not None and res["right"] is not None:
        ys = np.array([det.y_top, det.H - 1])
        pts = np.array([[np.polyval(res["left"], y), y] for y in ys] +
                       [[np.polyval(res["right"], y), y] for y in ys[::-1]], np.int32)
        overlay = out.copy()
        cv2.fillPoly(overlay, [pts], (0, 0, 255) if res["warning"] else (0, 180, 0))
        out = cv2.addWeighted(overlay, 0.35, out, 0.65, 0)
    for side in ("left", "right"):
        fit = res[side]
        if fit is not None:
            p1 = (int(np.polyval(fit, det.H - 1)), det.H - 1)
            p2 = (int(np.polyval(fit, det.y_top)), det.y_top)
            cv2.line(out, p1, p2, (255, 80, 0), 5)
    if res["offset_m"] is not None:
        txt = f"offset {res['offset_m']:+.2f} m"
        cv2.putText(out, txt, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 3)
    if res["warning"]:
        cv2.rectangle(out, (0, 55), (out.shape[1], 105), (0, 0, 220), -1)
        cv2.putText(out, "LANE DEPARTURE WARNING", (20, 92), cv2.FONT_HERSHEY_SIMPLEX, 1.1,
                    (255, 255, 255), 3)
    return out


def main():
    ap = argparse.ArgumentParser(description="Detect lanes in a dashcam video.")
    ap.add_argument("--video", required=True)
    ap.add_argument("--out", default="lanes_out.mp4")
    args = ap.parse_args()
    cap = cv2.VideoCapture(args.video)
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    writer = cv2.VideoWriter(args.out, cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    det = LaneDetector(W, H)
    n = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        writer.write(draw(frame, det, det.process(frame)))
        n += 1
    writer.release()
    print(f"processed {n} frames -> {args.out}")


if __name__ == "__main__":
    main()
