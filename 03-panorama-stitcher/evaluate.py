"""Benchmark the stitcher on 10 synthetic panoramas (5 photos each, shuffled order).

    python evaluate.py

Metrics
  alignment error  mean distance (px) between each photo's corners mapped by the estimated vs the
                   true homography into the reference frame
  order correct    the shuffled photos were put back in the right left-to-right order
  seam artefacts   |mean gradient on seam pixels - same in the true scene|: a hard exposure step
                   raises it, over-blurring (ghosting) lowers the gradient - both count
"""
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cvkit import hstack, label, save_gif, write_results  # noqa: E402
from stitch import (align, blend_feather, blend_multiband, blend_none, left_to_right,  # noqa: E402
                    warp_all)
from synth import PH, PW, make_set  # noqa: E402

SEEDS = range(10)


def corner_error(to_ref, gt_H, ref):
    pts = np.float32([[0, 0], [PW, 0], [PW, PH], [0, PH]]).reshape(-1, 1, 2)
    errs = []
    for i, H in to_ref.items():
        H_true = np.linalg.inv(gt_H[ref]) @ gt_H[i]  # photo i -> photo ref
        errs.append(np.linalg.norm(cv2.perspectiveTransform(pts, H) - cv2.perspectiveTransform(pts, H_true), axis=2).mean())
    return float(np.mean(errs))


def grad(img):
    g = cv2.cvtColor(np.clip(img, 0, 255).astype(np.uint8), cv2.COLOR_BGR2GRAY).astype(np.float32)
    return np.abs(cv2.Sobel(g, cv2.CV_32F, 1, 0)) + np.abs(cv2.Sobel(g, cv2.CV_32F, 0, 1))


def main():
    here = Path(__file__).parent
    abl = {k: {"err": [], "ok": [], "inl": []} for k in ["SIFT + ratio test", "SIFT, no ratio test", "ORB + ratio test"]}
    seam = {"none (hard seam)": [], "feather": [], "multi-band": []}
    order_ok = []
    demo = None
    for seed in SEEDS:
        scene, photos, gtH = make_set(seed)
        perm = np.random.default_rng(100 + seed).permutation(len(photos))
        shuffled = [photos[i] for i in perm]
        shuffled_H = [gtH[i] for i in perm]

        for name, (method, ratio) in {"SIFT + ratio test": ("sift", 0.75), "SIFT, no ratio test": ("sift", None),
                                      "ORB + ratio test": ("orb", 0.75)}.items():
            to_ref, st = align(shuffled, method, ratio)
            ok = len(to_ref) == len(shuffled)
            abl[name]["ok"].append(ok)
            if ok:
                abl[name]["err"].append(corner_error(to_ref, shuffled_H, st["ref"]))
            abl[name]["inl"].append(np.mean([k / g for _, _, k, g in st["pairs"]]) if st["pairs"] else 0)

            if name == "SIFT + ratio test":
                order = left_to_right(to_ref, [p.shape for p in shuffled])
                order_ok.append([int(perm[i]) for i in order] == sorted(perm.tolist()))
                warped, weights, T = warp_all(shuffled, to_ref)
                none, owner = blend_none(warped, weights)
                valid = np.stack(list(weights.values())).max(0) > 0
                seam_mask = (cv2.dilate(owner.astype(np.uint8), np.ones((3, 3))) != cv2.erode(owner.astype(np.uint8), np.ones((3, 3)))) & valid
                seam_mask = cv2.erode(valid.astype(np.uint8), np.ones((9, 9))).astype(bool) & seam_mask
                # true scene seen from the reference photo frame (exposure 1.0)
                Href = shuffled_H[st["ref"]]
                truth = cv2.warpPerspective(scene, Href @ np.linalg.inv(T), none.shape[1::-1],
                                            flags=cv2.WARP_INVERSE_MAP).astype(np.float32)
                gt_g = grad(truth)[seam_mask].mean()
                feather = blend_feather(warped, weights)
                mb = blend_multiband(warped, weights)
                for k, img in [("none (hard seam)", none), ("feather", feather), ("multi-band", mb)]:
                    seam[k].append(abs(grad(img)[seam_mask].mean() - gt_g))
                if seed == 0:
                    demo = (shuffled, none, feather, mb, seam_mask)

    rows = [[k, f"{sum(v['ok'])}/{len(v['ok'])}", f"{np.mean(v['err']):.2f}" if v["err"] else "-",
             f"{100 * np.mean(v['inl']):.0f}%"] for k, v in abl.items()]
    write_results(here / "results" / "results.md",
                  "Alignment (10 panoramas x 5 shuffled photos)",
                  ["Variant", "Panoramas fully aligned", "Corner error (px)", "RANSAC inlier ratio"], rows,
                  f"Automatic left-to-right ordering correct: {sum(order_ok)}/{len(order_ok)}")
    write_results(here / "results" / "blending.md", "Seam artefacts (|seam gradient - true gradient|, lower is better)",
                  ["Blending", "Seam artefact score"], [[k, f"{np.mean(v):.1f}"] for k, v in seam.items()])

    shuffled, none, feather, mb, seam_mask = demo
    thumbs = hstack([label(p, f"input {i + 1}", 160) for i, p in enumerate(shuffled)], gap=6)
    cv2.imwrite(str(here / "docs" / "inputs.png"), thumbs)
    cv2.imwrite(str(here / "docs" / "panorama.jpg"), np.clip(mb, 0, 255).astype(np.uint8))
    # zoom on one seam to show the difference blending makes
    ys, xs = np.nonzero(seam_mask)
    cy, cx = int(np.median(ys)), int(np.median(xs))
    crop = lambda im: np.clip(im[cy - 120:cy + 120, cx - 160:cx + 160], 0, 255).astype(np.uint8)  # noqa: E731
    cv2.imwrite(str(here / "docs" / "seams.png"),
                hstack([label(crop(none), "no blending", 240), label(crop(feather), "feather", 240),
                        label(crop(mb), "multi-band", 240)]))
    frames = [label(p, f"input photo {i + 1} (shuffled order)") for i, p in enumerate(shuffled)]
    frames += [label(np.clip(none, 0, 255).astype(np.uint8), "aligned, no blending: exposure seams"),
               label(np.clip(mb, 0, 255).astype(np.uint8), "multi-band blended panorama")] * 2
    save_gif(frames, here / "docs" / "demo.gif", duration=900, width=900)


if __name__ == "__main__":
    main()
