# Milestone 2 · Features, Geometry & the Camera (Labs 5–9)

[← all labs](../README.md)

From corners to features to homographies, then into the camera itself: calibration (what K and the lens
distortion really are) and the RAW-to-RGB pipeline.

![Lens distortion removed after calibration: the red line bows, the green one is straight](docs/undistort.png)

| Lab | Notebook | What it does | Key result |
|---|---|---|---|
| 5 | [lab05-harris-corners](lab05-harris-corners.ipynb) | Image gradients, the structure matrix, Harris response by hand, non-maximum suppression, check against OpenCV | All **64** checkerboard corners found |
| 6 | [lab06-sift-matching](lab06-sift-matching.ipynb) | SIFT keypoints, ratio-test ablation, invariance to rotation/scale/brightness, SIFT vs ORB | Ratio test keeps **247 of 4,666** raw matches; matches survive 45° rotation (11,216) and brightness +60 (20,075 of 20,097) |
| 7 | [lab07-homography](lab07-homography.ipynb) | Matching, homography with RANSAC, inlier analysis, warping and compositing | Mapped point lands within **0.8 px** of its match |
| 8 | [lab08-camera-calibration](lab08-camera-calibration.ipynb) | Chessboard corners, `calibrateCamera` with a quality gate, undistortion, measuring real distances from one photo | RMS **0.41 px**, fx = 536.07 px; a 100 mm span measured as **100.02 mm (0.02% error)** |
| 9 | [lab09-raw-to-rgb](lab09-raw-to-rgb.ipynb) | RAW Bayer data: black level, demosaicing, gray-world white balance, gamma | Gray-world white balance brings the channel means to R 0.52 / G 0.53 / B 0.51 |

Lab 8 downloads OpenCV's public calibration images, so it runs anywhere and its outputs were re-executed
locally (they match the original Colab run exactly).

## How to run

```bash
pip install -r ../../requirements.txt jupyter
jupyter notebook lab08-camera-calibration.ipynb      # fully self-contained
```

Labs 5, 6, 7 and 9 read photos from `/content/` (Colab); point them at your own images. Their original outputs are saved in the notebooks.

## What I learned

- Harris is the structure matrix plus a Gaussian window. Writing it by hand showed why corners need gradients in *two* directions.
- The ratio test matters more than the descriptor: without it, 95% of the "matches" are noise.
- RANSAC can find the right homography even when 90% of the matches are outliers (Lab 7: 9 inliers of 86).
- Calibration turns pixels into millimetres. Once K and the distortion are known, a single photo of a plane measures
  real lengths to 0.02%. My earlier rough fx estimate from an A4 sheet (Lab 7) was off by 2.6%.
- A camera's "photo" is a long chain of decisions (black level, demosaic, white balance, gamma).
  [Project 09](../../09-camera-isp) extends this lab into a full ISP measured against ground truth.
