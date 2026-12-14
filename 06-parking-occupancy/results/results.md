# Bay occupancy, 2 test days x 600 frames x 16 bays (19,200 bay-frames)

| Method | Bay accuracy | F1 (occupied) | Extra state flips / day | Free-count error (bays) |
|---|---|---|---|---|
| final: normalised edges + 3-frame majority | 97.7% | 0.981 | +28 | 0.33 |
| 7-frame majority (smoother, slower) | 96.7% | 0.973 | +18 | 0.43 |
| edge density, no smoothing | 98.2% | 0.985 | +80 | 0.29 |
| no brightness normalisation | 91.8% | 0.929 | +60 | 1.28 |
| MOG2 background subtraction | 39.3% | 0.073 | +10 | 9.17 |

Edge-density thresholds calibrated on a separate day: 0.012 (normalised), 0.012 (raw)
