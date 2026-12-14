"""Render the printed ArUco board from any known camera pose, with realistic imaging defects.

The board is a plane, so each view is an exact homography of the printed texture: H = K [r1 r2 t] S.
The true pose of every frame is therefore known to machine precision.
"""
import cv2
import numpy as np

from ar import BOARD, SIDE

W, H = 1280, 720
K = np.array([[900.0, 0, 640.0], [0, 900.0, 360.0], [0, 0, 1]])
TEX = 8  # px per mm on the printed texture
MARGIN = 12  # white paper around the board, mm


def board_texture():
    n = int((SIDE + 2 * MARGIN) * TEX)
    return BOARD.generateImage((n, n), marginSize=int(MARGIN * TEX))


TEXTURE = board_texture()


def look_at_pose(cam_pos, target=(SIDE / 2, SIDE / 2, 0.0), roll=0.0):
    """Board frame: x right, y down the page, z INTO the table (OpenCV convention); camera above (z < 0)."""
    cam_pos, target = np.asarray(cam_pos, float), np.asarray(target, float)
    f = target - cam_pos
    f /= np.linalg.norm(f)
    up = np.array([0, -1.0, 0]) if abs(f[1]) < 0.95 else np.array([1.0, 0, 0])
    right = np.cross(f, up)
    right /= np.linalg.norm(right)
    down = np.cross(f, right)
    R = np.stack([right, down, f])
    Rr = cv2.Rodrigues(np.array([0, 0, roll]))[0]
    R = Rr @ R
    t = -R @ cam_pos
    return R, t


def random_pose(rng, dist_range=(250, 1100), max_tilt=65):
    d = rng.uniform(*dist_range)
    tilt = np.radians(rng.uniform(0, max_tilt))
    az = rng.uniform(0, 2 * np.pi)
    target = np.array([SIDE / 2, SIDE / 2, 0]) + np.r_[rng.normal(0, 25, 2), 0]
    cam = target + d * np.array([np.sin(tilt) * np.cos(az), np.sin(tilt) * np.sin(az), -np.cos(tilt)])
    return look_at_pose(cam, target + np.r_[rng.normal(0, 0.08 * d, 2), 0], roll=rng.uniform(-np.pi, np.pi))


def render(R, t, rng, noise=3.0, blur=0.0, background=None):
    S = np.array([[1 / TEX, 0, -MARGIN], [0, 1 / TEX, -MARGIN], [0, 0, 1]])  # texture px -> board mm
    Hm = K @ np.column_stack([R[:, 0], R[:, 1], t]) @ S
    if background is None:
        bg = cv2.GaussianBlur(rng.uniform(60, 200, (H // 8, W // 8, 3)).astype(np.uint8), (0, 0), 1.5)
        background = cv2.resize(bg, (W, H), interpolation=cv2.INTER_CUBIC)
    tex = cv2.cvtColor(TEXTURE, cv2.COLOR_GRAY2BGR)
    tex = (tex.astype(np.float32) * 0.82 + 30).astype(np.uint8)  # paper isn't pure white, ink isn't pure black
    warped = cv2.warpPerspective(tex, Hm, (W, H), flags=cv2.INTER_AREA)
    mask = cv2.warpPerspective(np.full(tex.shape[:2], 255, np.uint8), Hm, (W, H))
    img = np.where(mask[..., None] > 127, warped, background).astype(np.float32)
    # uneven lighting
    yy, xx = np.mgrid[0:H, 0:W]
    gx, gy = rng.uniform(-1, 1, 2)
    img *= (0.75 + 0.25 * (1 + gx * (xx / W - 0.5) + gy * (yy / H - 0.5)))[..., None]
    if blur > 0:
        img = cv2.GaussianBlur(img, (0, 0), blur)
    img += rng.normal(0, noise, img.shape)
    return np.clip(img, 0, 255).astype(np.uint8), background
