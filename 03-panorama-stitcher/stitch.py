"""N-image panorama stitcher with automatic ordering and multi-band blending.

Pipeline: SIFT (or ORB) features -> kNN matching + Lowe ratio test -> RANSAC homography for every
pair -> pick the best-connected image as reference and chain homographies along the strongest
matches (maximum spanning tree) -> warp all images -> feather or multi-band (Laplacian pyramid) blend.

Images can be given in ANY order; the stitcher works out which overlaps which.

    python stitch.py --images photos/ --out panorama.jpg
"""
import argparse
from pathlib import Path

import cv2
import numpy as np


# ---------------------------------------------------------------- features & matching
def detect(img, method="sift"):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    det = cv2.SIFT_create(nfeatures=3000) if method == "sift" else cv2.ORB_create(nfeatures=3000)
    return det.detectAndCompute(gray, None)


def match(f1, f2, method="sift", ratio=0.75):
    (k1, d1), (k2, d2) = f1, f2
    if d1 is None or d2 is None or len(k1) < 4 or len(k2) < 4:
        return None, 0, 0
    norm = cv2.NORM_L2 if method == "sift" else cv2.NORM_HAMMING
    knn = cv2.BFMatcher(norm).knnMatch(d1, d2, k=2)
    good = [m[0] for m in knn if len(m) == 2 and (ratio is None or m[0].distance < ratio * m[1].distance)]
    if len(good) < 8:
        return None, 0, len(good)
    src = np.float32([k1[m.queryIdx].pt for m in good])
    dst = np.float32([k2[m.trainIdx].pt for m in good])
    H, mask = cv2.findHomography(src, dst, cv2.RANSAC, 4.0)
    if H is None:
        return None, 0, len(good)
    return H, int(mask.sum()), len(good)


# ---------------------------------------------------------------- global alignment
def align(images, method="sift", ratio=0.75, min_inliers=25):
    """Return homographies mapping every image into the reference image's frame.

    Builds a pairwise match graph, picks the image with the most total inliers as reference,
    then grows a maximum spanning tree (Prim) so every image is linked via its strongest overlap.
    """
    n = len(images)
    feats = [detect(im, method) for im in images]
    Hs, inl = {}, np.zeros((n, n), int)
    stats = {"pairs": []}
    for i in range(n):
        for j in range(i + 1, n):
            H, k, g = match(feats[i], feats[j], method, ratio)
            if H is not None and k >= min_inliers:
                Hs[(i, j)], Hs[(j, i)] = H, np.linalg.inv(H)  # maps i -> j and j -> i
                inl[i, j] = inl[j, i] = k
                stats["pairs"].append((i, j, k, g))
    ref = int(inl.sum(1).argmax())
    to_ref = {ref: np.eye(3)}
    while len(to_ref) < n:
        best = max(((inl[a, b], a, b) for a in to_ref for b in range(n) if b not in to_ref),
                   default=(0, None, None))
        if best[0] == 0:
            break  # remaining images don't overlap anything
        _, a, b = best
        to_ref[b] = to_ref[a] @ Hs[(b, a)]
    stats["ref"] = ref
    return to_ref, stats


def left_to_right(to_ref, shapes):
    """Order images by the x position of their centre in the panorama (auto-ordering)."""
    xs = {}
    for i, H in to_ref.items():
        h, w = shapes[i][:2]
        c = H @ np.array([w / 2, h / 2, 1.0])
        xs[i] = c[0] / c[2]
    return sorted(xs, key=xs.get)


# ---------------------------------------------------------------- warping & blending
def warp_all(images, to_ref):
    corners = []
    for i, H in to_ref.items():
        h, w = images[i].shape[:2]
        pts = np.float32([[0, 0], [w, 0], [w, h], [0, h]]).reshape(-1, 1, 2)
        corners.append(cv2.perspectiveTransform(pts, H))
    corners = np.vstack(corners).reshape(-1, 2)
    x0, y0 = np.floor(corners.min(0)).astype(int)
    x1, y1 = np.ceil(corners.max(0)).astype(int)
    T = np.array([[1, 0, -x0], [0, 1, -y0], [0, 0, 1]], float)
    size = (x1 - x0, y1 - y0)
    warped, weights = {}, {}
    for i, H in to_ref.items():
        h, w = images[i].shape[:2]
        warped[i] = cv2.warpPerspective(images[i], T @ H, size).astype(np.float32)
        # feather weight: distance to the image border (1 in the middle, 0 at the edge)
        m = np.zeros((h, w), np.uint8)
        m[1:-1, 1:-1] = 1
        d = cv2.distanceTransform(m, cv2.DIST_L2, 3).astype(np.float32)
        weights[i] = cv2.warpPerspective(d / (d.max() + 1e-6), T @ H, size)
    return warped, weights, T


def blend_none(warped, weights):
    """Each pixel taken from the image where it is most 'central' - hard seams."""
    keys = list(warped)
    W = np.stack([weights[k] for k in keys])
    owner = W.argmax(0)
    out = np.zeros_like(warped[keys[0]])
    for n, k in enumerate(keys):
        sel = (owner == n) & (W[n] > 0)
        out[sel] = warped[k][sel]
    return out, owner


def blend_feather(warped, weights):
    num = sum(warped[k] * weights[k][..., None] for k in warped)
    den = sum(weights[k] for k in warped)[..., None]
    return num / np.maximum(den, 1e-6)


def blend_multiband(warped, weights, levels=5):
    """Burt & Adelson multi-band blending: blend low frequencies over a wide region and
    high frequencies over a narrow one, which hides exposure steps without ghosting."""
    keys = list(warped)
    W = np.stack([weights[k] for k in keys])
    owner = W.argmax(0)
    valid = W.max(0) > 0
    acc = None
    for n, k in enumerate(keys):
        mask = ((owner == n) & valid).astype(np.float32)
        gp = [mask]
        lp_img = [warped[k]]
        for _ in range(levels):
            gp.append(cv2.pyrDown(gp[-1]))
            lp_img.append(cv2.pyrDown(lp_img[-1]))
        lap = []
        for l in range(levels):
            up = cv2.pyrUp(lp_img[l + 1], dstsize=lp_img[l].shape[1::-1])
            lap.append(lp_img[l] - up)
        lap.append(lp_img[levels])
        contrib = [lap[l] * gp[l][..., None] for l in range(levels + 1)]
        acc = contrib if acc is None else [a + c for a, c in zip(acc, contrib)]
    out = acc[levels]
    for l in range(levels - 1, -1, -1):
        out = cv2.pyrUp(out, dstsize=acc[l].shape[1::-1]) + acc[l]
    out[~valid] = 0
    return out


def stitch(images, method="sift", blend="multiband"):
    to_ref, stats = align(images, method)
    warped, weights, T = warp_all(images, to_ref)
    if blend == "none":
        pano, _ = blend_none(warped, weights)
    elif blend == "feather":
        pano = blend_feather(warped, weights)
    else:
        pano = blend_multiband(warped, weights)
    return np.clip(pano, 0, 255).astype(np.uint8), to_ref, stats


def main():
    ap = argparse.ArgumentParser(description="Stitch overlapping photos (any order) into a panorama.")
    ap.add_argument("--images", required=True, help="folder of overlapping photos")
    ap.add_argument("--out", default="panorama.jpg")
    ap.add_argument("--method", choices=["sift", "orb"], default="sift")
    ap.add_argument("--blend", choices=["none", "feather", "multiband"], default="multiband")
    args = ap.parse_args()
    paths = sorted(p for p in Path(args.images).iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    images = [cv2.imread(str(p)) for p in paths]
    pano, to_ref, stats = stitch(images, args.method, args.blend)
    order = left_to_right(to_ref, [im.shape for im in images])
    print("left-to-right order:", [paths[i].name for i in order])
    print(f"used {len(to_ref)}/{len(images)} images, reference = {paths[stats['ref']].name}")
    cv2.imwrite(args.out, pano)
    print("saved", args.out, pano.shape[1], "x", pano.shape[0])


if __name__ == "__main__":
    main()
