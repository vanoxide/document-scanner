# 02 · Ring-Road Lane Detector & Departure Warning

[← all projects](../README.md)

A classical, fully explainable lane-marking detector for dashcam footage, the kind of system a
regulator could audit line by line, unlike a black-box CNN. It finds both lane lines, estimates how
far the car is from the lane centre **in metres**, and raises a lane-departure warning.

![demo](docs/demo.gif)

![pipeline](docs/pipeline.png)

## Result

**Both lanes found in 100% of 600 frames, mean line-position error 4.0 px, car offset error 2.3 cm,
departure warning correct 97% of the time**, across day, night, tree-shadow and worn-paint clips.

| Condition | Both lanes detected | Line error (px) | Offset error (cm) | Warning accuracy |
|---|---|---|---|---|
| day | 100% | 3.8 | 2.1 | 99% |
| night (headlights only) | 100% | 3.9 | 2.3 | 97% |
| tree shadows | 100% | 4.0 | 2.4 | 96% |
| worn paint | 100% | 4.3 | 2.5 | 97% |

### Ablation: what each design choice is worth

| Variant | Detection (all) | Detection (night) | Line error night (px) | Offset error (cm) |
|---|---|---|---|---|
| **final: blur + Canny + smoothing** | **100%** | **100%** | **3.9** | 2.3 |
| + CLAHE contrast boost | 100% | 100% | 9.0 | 2.9 |
| − temporal smoothing | 95% | 95% | 3.0 | 1.4 |

- **Temporal smoothing** fills the 5% of frames where a dashed line has a gap in view. The cost is a
  little lag (offset error 1.4 → 2.3 cm), which is a good trade for a warning system that must not flicker.
- **CLAHE made night driving worse** (3.9 → 9.0 px). It amplifies the sensor noise in dark regions,
  and Canny then picks that noise up. I expected the opposite, so it is disabled by default.

### How it was measured

`synth.py` renders dashcam frames from an exact **pinhole camera model** (camera height 1.3 m,
focal 560 px). A road point at lateral position X and distance Z appears at
`u = cx + f·(X − d)/Z, v = horizon + f·h/Z`, so the true image position of every lane line and the car's
true offset `d` are known for every frame. The car weaves ±0.85 m, crossing the 0.6 m warning
threshold, on gently curved roads with dashed and solid markings.

## Pipeline

1. Grayscale → Gaussian blur → Canny (thresholds from the road's median brightness)
2. Trapezoid region-of-interest mask (bottom corners extend past the frame, so a line the car is
   drifting over is not cut off)
3. `HoughLinesP` → keep segments with |slope| > 0.4 → left (negative slope) / right (positive)
4. **Innermost-line selection:** extend each segment to the bottom row and group by intercept; keep
   the group nearest the car, so the road edge is not averaged into the lane line
5. Length-weighted least-squares fit `x = a·y + b` per side
6. Temporal smoothing: exponential moving average, holding the last good fit for up to 8 frames
7. Offset = (image centre − lane centre) × 3.5 m / lane width in pixels → warning if |offset| > 0.6 m

## How to run

```bash
cd 02-lane-detector
python evaluate.py                                   # benchmark + regenerates docs/ and results/
python lane.py --video my_dashcam.mp4 --out lanes.mp4   # run on your own footage
```

## Files

```
lane.py       LaneDetector class (every stage separate) + video CLI
synth.py      pinhole-camera road renderer with exact ground truth
evaluate.py   benchmark, ablation, demo GIF
results/      results.md, ablation.md
```

## What I learned

My first version found both lanes in only 50% of frames. The ground truth showed why: whenever the
car drifted, the near lane line slid off the side of the image and my region-of-interest mask cut
it off, which is exactly the moment a departure warning is needed. The ablation also proved me wrong
about CLAHE: boosting contrast at night amplified noise and doubled the error.

## Limitations

Straight-line fits are less accurate on sharp curves, and real footage brings things the renderer does
not: cars ahead covering the lines, rain, and glare from oncoming headlights.
