# 07 · Photogrammetric Fruit & Produce Sizer

[← all projects](../README.md)

Measures the real size of fruit and produce (dates, lemons, tomatoes) **in millimetres from a single
photo**, plus produce type and tomato ripeness. This is an agricultural quality-grading tool built on a
calibrated camera, a small printed reference card, and a 3D model of each fruit fitted to its outline.

![demo](docs/demo.gif)

![pipeline](docs/pipeline.png)

## Result

**Length within 0.93 mm (1.8%) and width within 1.09 mm on average; 97% of 176 fruits measured within 5%.**
All fruits were detected, produce type was 98.3% correct and tomato ripeness 62/62 correct. The camera
calibration reaches 0.078 px RMS reprojection error, with focal length within 0.17%.

| Method | Length error (mm) | Width error (mm) | Length error (%) | Within 5% |
|---|---|---|---|---|
| **final: 3D ellipsoid fitted to the outline rays** | **0.93** | **1.09** | **1.8%** | **97%** |
| outline projected to a plane at half height | 3.40 | 1.91 | 5.6% | 73% |
| outline projected onto the table (textbook method) | 6.62 | 4.83 | 10.7% | 37% |
| 3D fit without the lens-distortion model | 2.11 | 2.16 | 4.0% | 77% |
| naive: one px-per-mm scale from the card | 5.35 | 4.30 | 9.5% | 41% |

**Why the textbook method fails:** a fruit is 3D. Its outline in the photo is where the camera's rays just
graze its surface, and on an oblique photo the far edge of that outline is *higher* than the near edge.
Projecting the whole outline onto the table stretches it along the viewing direction: one 72 mm tomato
measured 107 mm. The final method treats every outline pixel as a 3D ray and fits an ellipsoid resting on
the table that all the rays are tangent to.

### How it was measured

`render.py` is a small **ray tracer**. Every pixel's ray passes through a real lens model (focal 1050 px,
barrel distortion k1 = −0.14) and is intersected analytically with ellipsoid fruit lying on a table, with
shading, specular highlights and soft contact shadows. Because the scene is generated, every fruit's
true size is exact. The same renderer produces the 14 chessboard views used for calibration, so the
calibration has to recover the lens it was never told about.

## Pipeline

1. **Calibration (once):** 9×6 chessboard, 25 mm squares → `calibrateCamera` → K and distortion
2. **Pose:** a printed 6×4-corner card (10 mm squares) beside the fruit → `solvePnP`
3. **Segmentation:** chromaticity distance from the background (brightness divided out, so cast shadows
   are excluded) + Otsu; the card is masked using its projected outline
4. **3D fit:** undistort each outline pixel → 3D ray. Initial guess from projecting the outline to a plane at
   half the fruit's height, then least squares so each ray is tangent to an ellipsoid (centre, 2 horizontal
   semi-axes, yaw; height = 0.92 × the minor semi-axis)
5. Length/width = the ellipsoid's horizontal axes; median hue → date / lemon / tomato and green / turning / ripe

## How to run

```bash
cd 07-fruit-sizer
python evaluate.py                                        # calibration + benchmark + demo
python sizer.py --calib my_chessboard_photos/ --image fruit_photo.jpg
```

## Files

```
sizer.py      calibration, card pose, ray back-projection, segmentation, ellipsoid fit, ripeness, CLI
render.py     ray tracer: lens distortion, ellipsoid fruit, shadows, calibration views
evaluate.py   calibration accuracy, sizing ablation, demo
```

## What I learned

Projecting the outline onto the table is the method I would have written from the lecture, and the
ground truth showed it overestimates by over 10%. The outline of a 3D object isn't a flat curve at any
single height. Thinking of each outline pixel as a ray tangent to the fruit turned a 2D measurement
problem into a small 3D fitting problem, and cut the error by a factor of 7. I also had to debug OpenCV's
board coordinate frame, where z points *into* the table.

## Limitations

It assumes fruit is roughly round in cross-section (height ≈ width) and resting on a flat surface.
Irregular produce, or fruit touching each other, needs a better shape model and separation.
