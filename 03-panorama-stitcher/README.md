# 03 · Landmark & Campus Panorama Stitcher

[← all projects](../README.md)

Stitches **any number** of overlapping photos, given **in any order**, into one seamless panorama. It
works out by itself which photos overlap and how they line up left to right, then hides the exposure
differences between shots with multi-band (Laplacian pyramid) blending.

![demo](docs/demo.gif)

![panorama](docs/panorama.jpg)

## Result

**10/10 panoramas (5 shuffled photos each) fully aligned with 0.29 px mean corner error, photo order
recovered 10/10, and seam artefacts cut from 45.7 to 5.9 by multi-band blending.**

| Variant | Panoramas fully aligned | Corner error (px) | RANSAC inlier ratio |
|---|---|---|---|
| **SIFT + ratio test (final)** | **10/10** | **0.29** | **98%** |
| SIFT, no ratio test | 10/10 | 0.35 | 25% |
| ORB + ratio test | 10/10 | 4.56 | 96% |

| Blending | Seam artefact score (lower is better) |
|---|---|
| none (hard seam) | 45.7 |
| feather (distance-weighted average) | 6.2 |
| **multi-band (Laplacian pyramid)** | **5.9** |

![seams](docs/seams.png)

- The **ratio test** barely changes the final accuracy, because RANSAC rejects bad matches anyway. But
  without it only 25% of matches are inliers instead of 98%, so RANSAC has to work 4× harder and is one
  unlucky sample away from failing.
- **ORB** is much faster but 15× less precise than SIFT here.

### How it was measured

`synth.py` builds a wide procedural skyline scene and "photographs" it 5 times with ~40% overlap.
Each photo has its own small rotation (±4°), zoom, perspective tilt and **auto-exposure gain
(0.78–1.22×)**, like handheld phone shots. The true homography of every photo is known, so alignment
is scored as the distance between each photo's corners mapped by the estimated and the true homography.
Photos are **shuffled** before stitching.

Seam score = |mean image gradient on the seam lines − the same in the true scene|. A visible exposure
step raises it, and over-blurring or ghosting lowers it, so both count as errors.

## Pipeline

1. SIFT keypoints + descriptors for every photo
2. Every pair: kNN matching → Lowe ratio test (0.75) → RANSAC homography (4 px threshold)
3. **Automatic ordering:** pick the photo with the most inliers overall as the reference, then grow a
   *maximum spanning tree* over the match graph, chaining homographies along the strongest overlaps
4. Warp all photos into the reference frame
5. Blend: hard seam / feather (weights = distance to image border) / **multi-band**: Laplacian pyramid
   of each image × Gaussian pyramid of its mask, summed and collapsed (Burt & Adelson)

## How to run

```bash
cd 03-panorama-stitcher
python evaluate.py                                    # benchmark + regenerates docs/ and results/
python stitch.py --images my_photos/ --out panorama.jpg  # your own photos, any order
```

Options: `--method orb`, `--blend none|feather|multiband`.

## Files

```
stitch.py     matching, global alignment + auto-ordering, warping, 3 blending methods, CLI
synth.py      procedural scene + photos with ground-truth homographies
evaluate.py   alignment ablation, seam scores, demo images
results/      results.md, blending.md
```

## What I learned

My first synthetic scene used pixel noise for texture, and SIFT only aligned 7 of 10 panoramas. The
noise produced thousands of keypoints that didn't survive resampling between photos. Once the scene had
natural multi-scale texture, alignment went to 10/10 with sub-pixel error, which taught me that
*repeatable* features matter more than *many* features.

## Limitations

A homography is only exact for a flat scene or a camera rotating about its centre. With real
handheld photos of nearby objects, parallax causes some ghosting that blending can only soften.
