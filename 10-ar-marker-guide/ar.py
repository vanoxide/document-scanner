"""Marker-based augmented reality: find a printed ArUco board, estimate the camera pose, draw 3D content.

  1. detect ArUco markers (adaptive threshold -> quads -> decode bits), sub-pixel corner refinement
  2. pose from ALL visible markers' corners jointly (solvePnP), not marker-by-marker
  3. IPPE (analytic planar PnP) + Levenberg-Marquardt refinement. A single small marker seen far away
     and head-on has two almost equally good poses and flips between them; using the whole board fixes it
  4. temporal smoothing of the pose (only when the camera is nearly still) to remove jitter
  5. render a 3D object (a wireframe "assembly guide" cube + arrow) with projectPoints

    python ar.py --video in.mp4 --fx 900 --out out.mp4        (or --camera 0)
    python ar.py --make-board board.png                       (print at 100%: markers are 50 mm)
"""
import argparse

import cv2
import numpy as np

DICT = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
MARKER, GAP = 50.0, 10.0  # mm
BOARD = cv2.aruco.GridBoard((2, 2), MARKER, GAP, DICT)
SIDE = 2 * MARKER + GAP


def detector(refine=True):
    p = cv2.aruco.DetectorParameters()
    p.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX if refine else cv2.aruco.CORNER_REFINE_NONE
    p.cornerRefinementWinSize = 4
    return cv2.aruco.ArucoDetector(DICT, p)


def rot_angle(R1, R2):
    c = (np.trace(R1.T @ R2) - 1) / 2
    return np.degrees(np.arccos(np.clip(c, -1, 1)))


class PoseTracker:
    """method: 'iterative' or 'ippe'; board: use all markers jointly (else only marker id 0)."""

    def __init__(self, K, dist=None, refine=True, method="ippe", board=True, smooth=True):
        self.K, self.dist = K, np.zeros(5) if dist is None else dist
        self.det, self.method, self.board, self.smooth = detector(refine), method, board, smooth
        self.prev = None

    def object_image_points(self, corners, ids):
        if self.board:
            obj, img = BOARD.matchImagePoints(corners, ids)
            return (None, None) if obj is None or len(obj) < 4 else (obj.reshape(-1, 3), img.reshape(-1, 2))
        for c, i in zip(corners, ids.ravel()):
            if i == 0:
                return BOARD.getObjPoints()[0].reshape(-1, 3), c.reshape(-1, 2)
        return None, None

    def solve(self, obj, img):
        if self.method == "iterative":
            ok, rv, tv = cv2.solvePnP(obj, img, self.K, self.dist, flags=cv2.SOLVEPNP_ITERATIVE)
            return [(rv, tv)] if ok else []
        # IPPE: analytic solution for planar targets, returns BOTH candidate poses, best first
        n, rvs, tvs, errs = cv2.solvePnPGeneric(obj, img, self.K, self.dist, flags=cv2.SOLVEPNP_IPPE)
        sols = list(zip(rvs, tvs))
        if self.board:
            sols = [cv2.solvePnPRefineLM(obj, img, self.K, self.dist, rv.copy(), tv.copy()) for rv, tv in sols]
        return [(np.asarray(rv), np.asarray(tv)) for rv, tv in sols]

    def update(self, frame):
        gray = frame if frame.ndim == 2 else cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        corners, ids, _ = self.det.detectMarkers(gray)
        if ids is None:
            self.prev = None
            return None
        obj, img = self.object_image_points(corners, ids)
        if obj is None:
            self.prev = None
            return None
        sols = self.solve(obj, img)
        if not sols:
            return None
        rv, tv = sols[0]
        if self.smooth and self.prev is not None:
            # move less when the change is tiny (jitter), follow fully when the camera really moves
            d_t = np.linalg.norm(tv - self.prev[1])
            d_r = rot_angle(cv2.Rodrigues(self.prev[0])[0], cv2.Rodrigues(rv)[0])
            a = np.clip(max(d_t / 6.0, d_r / 1.5), 0.25, 1.0)
            tv = self.prev[1] + a * (tv - self.prev[1])
            R = slerp(cv2.Rodrigues(self.prev[0])[0], cv2.Rodrigues(rv)[0], a)
            rv = cv2.Rodrigues(R)[0]
        self.prev = (rv, tv)
        return rv, tv, corners, ids


def slerp(R0, R1, a):
    dr = cv2.Rodrigues(R0.T @ R1)[0]
    return R0 @ cv2.Rodrigues(dr * a)[0]


# ------------------------------------------------------------------ AR rendering
def draw_guide(frame, rv, tv, K, dist=None, t=0.0):
    """A wireframe box sitting on the board and an animated arrow pointing at the place to put it."""
    dist = np.zeros(5) if dist is None else dist
    out = frame.copy()
    s, h = 70.0, 55.0
    c = np.array([SIDE / 2, SIDE / 2])
    base = np.array([[c[0] - s / 2, c[1] - s / 2, 0], [c[0] + s / 2, c[1] - s / 2, 0],
                     [c[0] + s / 2, c[1] + s / 2, 0], [c[0] - s / 2, c[1] + s / 2, 0]])
    top = base - [0, 0, h]  # board z axis points away from the camera side, so "up" is -z
    pts, _ = cv2.projectPoints(np.vstack([base, top]).astype(np.float32), rv, tv, K, dist)
    p = pts.reshape(-1, 2).astype(int)
    overlay = out.copy()
    cv2.fillConvexPoly(overlay, p[4:8], (60, 200, 255))
    out = cv2.addWeighted(overlay, 0.35, out, 0.65, 0)
    for i in range(4):
        cv2.line(out, tuple(p[i]), tuple(p[(i + 1) % 4]), (0, 170, 255), 2, cv2.LINE_AA)
        cv2.line(out, tuple(p[i + 4]), tuple(p[(i + 1) % 4 + 4]), (0, 220, 255), 2, cv2.LINE_AA)
        cv2.line(out, tuple(p[i]), tuple(p[i + 4]), (0, 200, 255), 2, cv2.LINE_AA)
    bob = 10 * np.sin(t * 2 * np.pi)
    arrow = np.float32([[c[0], c[1], -h - 70 - bob], [c[0], c[1], -h - 10 - bob]])
    a2, _ = cv2.projectPoints(arrow, rv, tv, K, dist)
    a2 = a2.reshape(-1, 2).astype(int)
    cv2.arrowedLine(out, tuple(a2[0]), tuple(a2[1]), (80, 255, 80), 4, cv2.LINE_AA, tipLength=0.3)
    cv2.drawFrameAxes(out, K, dist, rv, tv, 30, 2)
    return out


def main():
    ap = argparse.ArgumentParser(description="ArUco AR guide.")
    ap.add_argument("--video")
    ap.add_argument("--camera", type=int)
    ap.add_argument("--fx", type=float, default=900, help="focal length in px (use your calibration)")
    ap.add_argument("--out", default="ar_out.mp4")
    ap.add_argument("--make-board")
    a = ap.parse_args()
    if a.make_board:
        px_per_mm = 300 / 25.4  # 300 dpi
        img = BOARD.generateImage((int(SIDE * px_per_mm) + 120, int(SIDE * px_per_mm) + 120), marginSize=60)
        cv2.imwrite(a.make_board, img)
        print(f"wrote {a.make_board}: print at 300 dpi (100% scale), markers {MARKER:.0f} mm")
        return
    cap = cv2.VideoCapture(a.camera if a.camera is not None else a.video)
    ok, frame = cap.read()
    if not ok:
        raise SystemExit("cannot read input")
    h, w = frame.shape[:2]
    K = np.array([[a.fx, 0, w / 2], [0, a.fx, h / 2], [0, 0, 1]])
    trk = PoseTracker(K)
    vw = cv2.VideoWriter(a.out, cv2.VideoWriter_fourcc(*"mp4v"), 30, (w, h))
    i = 0
    while ok:
        r = trk.update(frame)
        vw.write(draw_guide(frame, r[0], r[1], K, t=i / 30) if r else frame)
        ok, frame = cap.read()
        i += 1
    vw.release()
    print("wrote", a.out)


if __name__ == "__main__":
    main()
