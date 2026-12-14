"""A camera image signal processor (ISP) written from scratch: RAW Bayer mosaic -> finished sRGB photo.

Stages (each is a plain function, so they can be swapped and ablated):
  black level -> defective-pixel correction -> demosaic -> white balance -> auto exposure -> colour matrix
  -> denoise -> sRGB gamma -> sharpen

    python isp.py raw.npy --out photo.png          (raw.npy: 2-D uint16 RGGB mosaic)
"""
import argparse

import cv2
import numpy as np

BLACK, WHITE = 64, 1023  # 10-bit sensor


# ------------------------------------------------------------------ helpers
def cfa_masks(shape):
    """Boolean masks for an RGGB pattern: R, G-in-red-row, G-in-blue-row, B."""
    yy, xx = np.mgrid[0:shape[0], 0:shape[1]]
    r = (yy % 2 == 0) & (xx % 2 == 0)
    gr = (yy % 2 == 0) & (xx % 2 == 1)
    gb = (yy % 2 == 1) & (xx % 2 == 0)
    b = (yy % 2 == 1) & (xx % 2 == 1)
    return r, gr, gb, b


def conv(x, k):
    return cv2.filter2D(x, -1, np.float32(k), borderType=cv2.BORDER_REFLECT)


def srgb_encode(lin):
    lin = np.clip(lin, 0, 1)
    return np.where(lin <= 0.0031308, 12.92 * lin, 1.055 * np.power(lin, 1 / 2.4) - 0.055)


def srgb_decode(s):
    s = np.clip(s, 0, 1)
    return np.where(s <= 0.04045, s / 12.92, np.power((s + 0.055) / 1.055, 2.4))


# ------------------------------------------------------------------ stages
def black_level(raw):
    return np.clip((raw.astype(np.float32) - BLACK) / (WHITE - BLACK), 0, 1)


def fix_defects(cfa, thresh=0.25):
    """Hot/dead pixels: compare each pixel with the median of its 8 same-colour neighbours (2 px apart)."""
    pad = np.pad(cfa, 2, mode="reflect")
    H, W = cfa.shape
    neigh = np.stack([pad[2 + dy:2 + dy + H, 2 + dx:2 + dx + W]
                      for dy in (-2, 0, 2) for dx in (-2, 0, 2) if (dy, dx) != (0, 0)])
    med = np.median(neigh, axis=0)
    spread = neigh.max(0) - neigh.min(0)
    bad = np.abs(cfa - med) > thresh + spread  # far outside what its neighbourhood does
    out = cfa.copy()
    out[bad] = med[bad]
    return out, bad


def demosaic_bilinear(cfa):
    r, gr, gb, b = cfa_masks(cfa.shape)
    g = gr | gb
    kg = np.array([[0, 1, 0], [1, 4, 1], [0, 1, 0]]) / 4
    krb = np.array([[1, 2, 1], [2, 4, 2], [1, 2, 1]]) / 4
    R = conv(cfa * r, krb)
    G = conv(cfa * g, kg)
    B = conv(cfa * b, krb)
    return np.dstack([B, G, R])  # BGR, OpenCV order


def demosaic_malvar(cfa):
    """Malvar-He-Cutler gradient-corrected linear interpolation: bilinear plus a Laplacian correction
    from the channel that IS sampled at the pixel, which cancels most colour fringing at edges."""
    r, gr, gb, b = cfa_masks(cfa.shape)
    k_g = np.array([[0, 0, -1, 0, 0], [0, 0, 2, 0, 0], [-1, 2, 4, 2, -1], [0, 0, 2, 0, 0], [0, 0, -1, 0, 0]]) / 8
    k_row = np.array([[0, 0, .5, 0, 0], [0, -1, 0, -1, 0], [-1, 4, 5, 4, -1], [0, -1, 0, -1, 0], [0, 0, .5, 0, 0]]) / 8
    k_col = k_row.T
    k_diag = np.array([[0, 0, -1.5, 0, 0], [0, 2, 0, 2, 0], [-1.5, 0, 6, 0, -1.5], [0, 2, 0, 2, 0], [0, 0, -1.5, 0, 0]]) / 8
    fg, frow, fcol, fdiag = conv(cfa, k_g), conv(cfa, k_row), conv(cfa, k_col), conv(cfa, k_diag)
    R = np.where(r, cfa, np.where(gr, frow, np.where(gb, fcol, fdiag)))
    G = np.where(gr | gb, cfa, fg)
    B = np.where(b, cfa, np.where(gb, frow, np.where(gr, fcol, fdiag)))
    return np.clip(np.dstack([B, G, R]), 0, 1)


def demosaic_opencv(cfa, variant="EA"):
    """OpenCV's built-in demosaic (edge-aware), for comparison. Needs 8/16-bit input."""
    raw16 = np.round(np.clip(cfa, 0, 1) * 65535).astype(np.uint16)
    code = {"EA": cv2.COLOR_BayerRGGB2BGR_EA, "bilinear": cv2.COLOR_BayerRGGB2BGR}[variant]
    return cv2.cvtColor(raw16, code).astype(np.float32) / 65535


DEMOSAIC = {"malvar": demosaic_malvar, "bilinear": demosaic_bilinear, "opencv-EA": demosaic_opencv}


def wb_gains(rgb, method="white-patch", locus=None):
    """Per-channel gains (BGR) that make the illuminant neutral."""
    flat = rgb.reshape(-1, 3)
    if method == "gray-world":
        m = flat.mean(0)
    elif method == "white-patch":
        lum = flat.mean(1)
        bright = flat[(lum > np.percentile(lum, 97)) & (flat.max(1) < 0.98)]  # brightest unclipped pixels
        m = bright.mean(0) if len(bright) > 20 else flat.mean(0)
    elif method == "gray-edge":
        gx = np.abs(cv2.Sobel(rgb, cv2.CV_32F, 1, 0)) + np.abs(cv2.Sobel(rgb, cv2.CV_32F, 0, 1))
        m = gx.reshape(-1, 3).mean(0)
    elif method == "consensus":
        return consensus_gains(rgb, locus)
    else:
        raise ValueError(method)
    return m[1] / np.maximum(m, 1e-6)


def _logchroma(g):
    return np.array([np.log(g[0] / g[1]), np.log(g[2] / g[1])])


def consensus_gains(rgb, locus=None):
    """Average three estimators in log-chromaticity (each fails on different scenes), then snap the
    result to the nearest light a real scene could have: the segments between light sources measured
    during calibration (like a camera constraining AWB to the Planckian locus)."""
    c = np.mean([_logchroma(wb_gains(rgb, m)) for m in ("white-patch", "gray-world", "gray-edge")], axis=0)
    if locus is not None and len(locus) > 1:
        pts = [_logchroma(g) for g in locus]
        cands = np.vstack([np.linspace(a, b, 40) for i, a in enumerate(pts) for b in pts[i + 1:]])
        c = cands[np.argmin(np.linalg.norm(cands - c, axis=1))]
    return np.array([np.exp(c[0]), 1.0, np.exp(c[1])], np.float32)


def auto_exposure(rgb, target=0.92):
    """Digital gain so the bright end of the image (99.5th percentile of green, ignoring clipped pixels)
    lands just below white. Real cameras do this with ISO gain; without it a dim light source
    (tungsten) gives a dark, muddy photo."""
    g = rgb[..., 1][rgb.max(2) < 0.98]
    p = np.percentile(g, 99.5) if g.size else 1.0
    return np.clip(rgb * (target / max(p, 1e-3)), 0, 1)


def apply_ccm(rgb, ccm):
    return np.clip(rgb.reshape(-1, 3) @ ccm.T, 0, 1).reshape(rgb.shape)


def fit_ccm(measured, target):
    """3x3 matrix (rows sum to 1, so neutrals stay neutral) mapping white-balanced camera BGR -> linear sRGB BGR."""
    # least squares with the row-sum constraint: eliminate one column per row
    M = np.zeros((3, 3))
    for i in range(3):
        A = measured[:, :2] - measured[:, 2:3]
        y = target[:, i] - measured[:, 2]
        c, *_ = np.linalg.lstsq(A, y, rcond=None)
        M[i] = [c[0], c[1], 1 - c.sum()]
    return M.astype(np.float32)


def denoise(rgb, strength=0.04):
    """Edge-preserving: bilateral filter on luminance only, chroma smoothed more (eyes are less sensitive)."""
    if strength <= 0:
        return rgb
    ycc = cv2.cvtColor(rgb.astype(np.float32), cv2.COLOR_BGR2YCrCb)
    ycc[..., 0] = cv2.bilateralFilter(ycc[..., 0], 5, strength, 3)
    for c in (1, 2):
        ycc[..., c] = cv2.bilateralFilter(ycc[..., c], 9, strength * 2, 5)
    return np.clip(cv2.cvtColor(ycc, cv2.COLOR_YCrCb2BGR), 0, 1)


def sharpen(img, amount=0.35, sigma=1.0):
    blur = cv2.GaussianBlur(img, (0, 0), sigma)
    return np.clip(img + amount * (img - blur), 0, 1)


def run(raw, ccm=None, demosaic="malvar", wb="consensus", dpc=True, nr=0.04, sharp=0.35, gains=None,
        ae=True, locus=None, keep_stages=False):
    stages = {}
    cfa = black_level(raw)
    stages["1 black level"] = cfa
    if dpc:
        cfa, _ = fix_defects(cfa)
    stages["2 defect fix"] = cfa
    rgb = DEMOSAIC[demosaic](cfa)
    stages["3 demosaic"] = rgb
    g = gains if gains is not None else wb_gains(rgb, wb, locus)
    rgb = np.clip(rgb * g, 0, 1)
    if ae:
        rgb = auto_exposure(rgb)
    stages["4 white balance + exposure"] = rgb
    if ccm is not None:
        rgb = apply_ccm(rgb, ccm)
    stages["5 colour matrix"] = rgb
    rgb = denoise(rgb, nr)
    out = sharpen(srgb_encode(rgb).astype(np.float32), sharp)
    stages["6 denoise + gamma + sharpen"] = out
    out8 = np.round(out * 255).astype(np.uint8)
    return (out8, stages) if keep_stages else out8


def main():
    ap = argparse.ArgumentParser(description="Develop a RAW RGGB mosaic (.npy, 10-bit) into an sRGB image.")
    ap.add_argument("raw")
    ap.add_argument("--ccm", help=".npy 3x3 colour matrix (from evaluate.py: results/ccm.npy)")
    ap.add_argument("--demosaic", default="malvar", choices=list(DEMOSAIC))
    ap.add_argument("--wb", default="consensus", choices=["consensus", "white-patch", "gray-world", "gray-edge"])
    ap.add_argument("--locus", help=".npy list of calibrated light-source gains (results/locus.npy)")
    ap.add_argument("--out", default="photo.png")
    a = ap.parse_args()
    ccm = np.load(a.ccm) if a.ccm else None
    locus = np.load(a.locus) if a.locus else None
    cv2.imwrite(a.out, run(np.load(a.raw), ccm, a.demosaic, a.wb, locus=locus))
    print("wrote", a.out)


if __name__ == "__main__":
    main()
