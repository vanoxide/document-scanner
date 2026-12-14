# Pose accuracy, 300 random views (25-110 cm, tilt 0-65 deg, noise + blur)

| Method | Detected | Rotation error (deg, median) | Position error (mm, median) | Position error (% of distance) | Flipped poses (>10 deg) |
|---|---|---|---|---|---|
| final: whole board + sub-pixel corners + IPPE + refinement | 100.0% | 0.17 | 1.17 | 0.18% | 0.0% |
| no sub-pixel corner refinement | 100.0% | 0.31 | 3.68 | 0.55% | 0.0% |
| iterative solvePnP instead of IPPE | 100.0% | 0.17 | 1.17 | 0.18% | 0.0% |
| single marker (IPPE + sub-pixel) | 99.3% | 0.49 | 2.70 | 0.40% | 3.0% |
| textbook: single marker, iterative, no refinement | 99.3% | 0.99 | 8.55 | 1.25% | 5.0% |
