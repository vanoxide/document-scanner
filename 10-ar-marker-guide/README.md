# 10 · AR Marker Guide

[← all projects](../README.md)

An augmented-reality **assembly guide**. Point a camera at a printed ArUco board and a virtual box plus an
animated arrow appear anchored to the table, showing where a part goes. Underneath it is camera pose
estimation, and this project measures that pose against **exact ground truth** and finds what makes it
accurate and stable.

![demo](docs/demo.gif)

![pipeline](docs/pipeline.png)

## Result

**Camera position within 1.17 mm (0.18% of distance) and orientation within 0.17° (median) over 300
random views from 25 to 110 cm. All views detected, no flipped poses, and the virtual object jitters
only 0.03 px per frame on a still camera.**

| Method | Detected | Rotation error (deg) | Position error (mm) | Position error (% of distance) | Flipped poses |
|---|---|---|---|---|---|
| **final: whole board + sub-pixel corners + IPPE + refinement** | **100%** | **0.17** | **1.17** | **0.18%** | **0%** |
| no sub-pixel corner refinement | 100% | 0.31 | 3.68 | 0.55% | 0% |
| iterative solvePnP instead of IPPE | 100% | 0.17 | 1.17 | 0.18% | 0% |
| single marker (IPPE + sub-pixel) | 99.3% | 0.49 | 2.70 | 0.40% | 3.0% |
| textbook: single marker, iterative, no refinement | 99.3% | 0.99 | 8.55 | 1.25% | 5.0% |

| Video behaviour | Jitter of the virtual box, still camera (px / frame) | Flipped poses, head-on at 2.1 m |
|---|---|---|
| **final: whole board + adaptive smoothing** | **0.03** | **0/150** |
| no smoothing | 0.15 | 0/150 |
| single marker, no smoothing | 0.47 | 7/150 |

![error vs distance](docs/error_vs_distance.png)

- **Sub-pixel corners** cut the position error 3×. At 1 m a marker is only ~45 px wide, so a quarter-pixel
  matters.
- **Use the whole board.** Sixteen corners spread over 11 cm constrain the pose far better than one marker's
  four. A single small marker seen head-on from far away has two near-identical solutions (the planar
  ambiguity) and flips between them; the board never flips.
- **Smoothing that adapts:** it averages strongly when the pose barely changes (jitter) and follows fully
  when the camera really moves, so it removes 80% of jitter without lag.
- IPPE and iterative PnP end up identical once refined. IPPE's real benefit is that it is analytic and
  returns both ambiguous solutions.
- I also tried an "ambiguity guard" that picks the candidate closest to the previous frame. It didn't
  reduce flips (once wrong, it stays wrong), so I removed it.

### How it was measured

The board is a plane, so `synth.py` renders every view as an exact homography of the printed board,
H = K [r₁ r₂ t] S. The true camera pose is known exactly. Views get random distance, tilt up to 65°,
roll, uneven lighting, blur and sensor noise over a textured background.

## Pipeline

1. ArUco detection: adaptive threshold → quadrilaterals → decode 4×4 bit pattern; sub-pixel corner refinement
2. Match all detected corners to the board's known 3D layout (2×2 markers, 50 mm, 10 mm gap)
3. `solvePnP` (IPPE planar solution + Levenberg-Marquardt refinement) → rotation and translation
4. Adaptive temporal smoothing (translation lerp + rotation slerp)
5. Render 3D content with `projectPoints`: wireframe box, animated arrow, axes

## How to run

```bash
cd 10-ar-marker-guide
python evaluate.py                              # benchmark + figures + demo
python ar.py --make-board board.png             # print at 300 dpi, 100% scale
python ar.py --camera 0 --fx 900                # live (use your calibrated focal length)
python ar.py --video clip.mp4 --fx 900 --out ar.mp4
```

## Files

```
ar.py         detection, board PnP, smoothing, AR rendering, CLI, printable board
synth.py      exact-homography renderer for any camera pose
evaluate.py   pose accuracy ablation, error vs distance, jitter and flip tests, demo
```

## What I learned

Lab 8 taught me what K means. Here I saw how small image errors turn into pose errors that grow with
distance, and that the cheapest fixes (sub-pixel corners, more points spread wider) beat a cleverer
solver. Measuring jitter in pixels of the *rendered* object, not in mm, was the right way to judge what
a user would notice.

## Limitations

The camera must be calibrated (focal length known). Occluding part of the board reduces accuracy,
though the pose still works with any one marker visible. Motion blur from fast movement isn't modelled.
