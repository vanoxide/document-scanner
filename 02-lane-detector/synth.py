"""Render synthetic dashcam clips from an exact pinhole-camera model of a road.

Because the scene is generated, the true image position of each lane line and the
car's true lateral offset are known for every frame - so the detector can be scored.

Camera: height 1.3 m, focal 560 px, looking along the road. A ground point at lateral
position X (m) and distance Z (m) projects to  u = cx + f*(X - d)/Z,  v = horizon + f*h/Z,
where d is the car's lateral offset from the lane centre.
"""
import numpy as np
import cv2

W, H = 960, 540
F, CAM_H, HORIZON = 560.0, 1.3, 270
LANE_HALF = 1.75
Z_NEAR, Z_FAR = 3.0, 80.0


def project(X, Z, d):
    return np.stack([W / 2 + F * (X - d) / Z, HORIZON + F * CAM_H / Z], axis=-1)


def ground_quad(x0, x1, z0, z1, d, curve):
    zs = np.linspace(z0, z1, 12)
    left = project(x0 + curve * zs ** 2, zs, d)
    right = project(x1 + curve * zs ** 2, zs, d)
    return np.vstack([left, right[::-1]]).astype(np.int32)


def gt_line_x(side, v, d, curve):
    """True image x of a lane line at image row v."""
    Z = F * CAM_H / (v - HORIZON)
    X = (-LANE_HALF if side == "left" else LANE_HALF) + curve * Z ** 2
    return W / 2 + F * (X - d) / Z


def render(t, d, cond, rng, curve=0.0):
    img = np.zeros((H, W, 3), np.float32)
    img[:HORIZON] = (200, 170, 130) if cond != "night" else (40, 20, 15)  # sky (BGR)
    img[HORIZON:] = (60, 120, 70)                                          # grass
    cv2.fillPoly(img, [ground_quad(-7, 7, Z_NEAR - 1, Z_FAR, d, curve)], (85, 85, 88))

    line_val = 150 if cond == "worn" else 235
    speed_phase = (t * 1.2) % 9.0
    for X, dashed in ((-LANE_HALF, True), (LANE_HALF, False), (-5.25, False), (5.25, True)):
        if dashed:
            for z0 in np.arange(Z_NEAR - speed_phase, Z_FAR, 9.0):
                z0c, z1c = max(z0, Z_NEAR - 1), min(z0 + 3.0, Z_FAR)
                if z1c > z0c:
                    cv2.fillPoly(img, [ground_quad(X - 0.08, X + 0.08, z0c, z1c, d, curve)],
                                 (line_val,) * 3)
        else:
            cv2.fillPoly(img, [ground_quad(X - 0.08, X + 0.08, Z_NEAR - 1, Z_FAR, d, curve)],
                         (line_val,) * 3)
    if cond == "worn":  # paint wear: random gaps
        for _ in range(25):
            x, y = int(rng.uniform(0, W)), int(rng.uniform(HORIZON + 20, H))
            cv2.circle(img, (x, y), int(rng.uniform(6, 22)), (85, 85, 88), -1)

    if cond == "shadow":  # tree shadows that move with the car
        sh = np.ones((H, W), np.float32)
        r = np.random.default_rng(int(t * 3) // 4)
        for _ in range(6):
            cx, cy = r.uniform(0, W), r.uniform(HORIZON + 30, H)
            axes = (int(r.uniform(60, 220)), int(r.uniform(15, 50)))
            cv2.ellipse(sh, (int(cx), int(cy)), axes, r.uniform(-20, 20), 0, 360, 0.45, -1)
        sh = cv2.GaussianBlur(sh, (0, 0), 6)
        img *= sh[..., None]

    if cond == "night":  # headlights: only the near road is lit
        vv = np.arange(H, dtype=np.float32)[:, None]
        uu = np.arange(W, dtype=np.float32)[None, :]
        beam = np.clip((vv - HORIZON) / (H - HORIZON), 0, 1) ** 1.3
        beam = beam * np.exp(-((uu - W / 2) / (0.6 * W)) ** 2)
        img[HORIZON:] *= (0.12 + 0.75 * beam[HORIZON:])[..., None]

    noise = 10 if cond == "night" else 4
    img += rng.normal(0, noise, img.shape)
    return np.clip(img, 0, 255).astype(np.uint8)


def make_clip(cond, n=150, seed=0):
    """Car weaves within (and sometimes out of) its lane: d(t) = 0.85 sin(2 pi t / 150)."""
    rng = np.random.default_rng(seed)
    curve = {"day": 0.0005, "night": -0.0004, "shadow": 0.0, "worn": 0.0003}[cond]
    frames, gts = [], []
    for i in range(n):
        d = 0.85 * np.sin(2 * np.pi * i / 150)
        frames.append(render(i, d, cond, rng, curve))
        gts.append({"offset": d, "curve": curve})
    return frames, gts
