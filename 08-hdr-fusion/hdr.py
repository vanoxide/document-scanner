"""HDR imaging from a hand-held exposure bracket.

  1. align the bracket (median-threshold bitmaps: invariant to exposure, so dark and bright frames align)
  2. recover the camera's response curve from the bracket itself (Debevec & Malik)
  3. merge into a radiance map: per pixel, a weighted average of (inverse response / exposure time),
     trusting mid-tones and ignoring clipped or noisy pixels
  4. tone-map the radiance map for an ordinary screen
  Alternative: exposure fusion (Mertens) blends the frames directly, with no radiance map.

    python hdr.py dark.jpg mid.jpg bright.jpg --times 0.004 0.016 0.064 --out hdr.jpg
"""
import argparse

import cv2
import numpy as np


def align(images):
    out = [im.copy() for im in images]
    cv2.createAlignMTB(max_bits=6).process(images, out)
    return out


def response(images, times, method="debevec"):
    t = np.float32(times)
    cal = cv2.createCalibrateDebevec(samples=120, lambda_=12.0) if method == "debevec" \
        else cv2.createCalibrateRobertson()
    return cal.process(images, t)


def gamma_response(g=2.2):
    """The 'assume sRGB-ish gamma' shortcut instead of measuring the camera."""
    x = (np.arange(256, dtype=np.float32) + 0.5) / 256
    return np.repeat((x ** g)[:, None, None], 3, axis=2).astype(np.float32)


def merge(images, times, crf, method="debevec", fill_clipped=True):
    t = np.float32(times)
    m = cv2.createMergeDebevec() if method == "debevec" else cv2.createMergeRobertson()
    rad = m.process(images, t, crf)
    if fill_clipped:
        # pixels clipped even in the shortest exposure (e.g. the sun) get no weight in any frame and
        # come out as garbage; the best we can say is "at least as bright as white in the shortest frame"
        k = int(np.argmin(t))
        clipped = (images[k] >= 250).any(axis=2, keepdims=True)
        floor = np.float32(crf[255, 0].max() / t[k])
        rad = np.where(clipped, np.maximum(rad.max(axis=2, keepdims=True), floor), rad)  # neutral white
    return rad.astype(np.float32)


def tonemap(radiance, gamma=2.2):
    ldr = cv2.createTonemapDrago(gamma=gamma, saturation=1.0, bias=0.85).process(radiance.astype(np.float32))
    return np.clip(np.nan_to_num(ldr) * 255, 0, 255).astype(np.uint8)


def fuse(images):
    out = cv2.createMergeMertens().process(images)
    return np.clip(out * 255, 0, 255).astype(np.uint8)


def hdr(images, times, aligned=True):
    if aligned:
        images = align(images)
    crf = response(images, times)
    rad = merge(images, times, crf)
    return rad, crf, images


def main():
    ap = argparse.ArgumentParser(description="Merge an exposure bracket into HDR.")
    ap.add_argument("images", nargs="+")
    ap.add_argument("--times", nargs="+", type=float, required=True, help="exposure times in seconds")
    ap.add_argument("--out", default="hdr.jpg")
    ap.add_argument("--fusion", action="store_true", help="exposure fusion instead of a radiance map")
    a = ap.parse_args()
    imgs = [cv2.imread(p) for p in a.images]
    if a.fusion:
        cv2.imwrite(a.out, fuse(align(imgs)))
    else:
        rad, _, _ = hdr(imgs, a.times)
        cv2.imwrite(a.out.rsplit(".", 1)[0] + ".hdr", rad)
        cv2.imwrite(a.out, tonemap(rad))
    print("wrote", a.out)


if __name__ == "__main__":
    main()
