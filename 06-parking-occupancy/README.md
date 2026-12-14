# 06 · Smart Parking Occupancy Counter

[← all projects](../README.md)

Watches a car park from **one fixed camera** and reports which marked bays are occupied, all day,
through changing daylight, drifting cloud shadows and pedestrians walking through empty bays. It also
logs occupancy over the day as a chart (the stretch goal).

![demo](docs/demo.gif)

![occupancy over a day](docs/occupancy.png)

## Result

**97.7% of 19,200 bay-frames classified correctly (F1 0.981), free-bay count off by 0.33 bays on
average**, on two test days, with the threshold calibrated on a separate day.

| Method | Bay accuracy | F1 (occupied) | Extra state flips / day | Free-count error (bays) |
|---|---|---|---|---|
| **final: normalised edges + 3-frame majority** | **97.7%** | **0.981** | **+28** | **0.33** |
| 7-frame majority (smoother, slower) | 96.7% | 0.973 | +18 | 0.43 |
| edge density, no smoothing | 98.2% | 0.985 | +80 | 0.29 |
| no brightness normalisation | 91.8% | 0.929 | +60 | 1.28 |
| MOG2 background subtraction | 39.3% | 0.073 | +10 | 9.17 |

- **MOG2 is the wrong tool for parking.** Background subtraction learns anything that stops moving, so a
  car parked for 20 minutes *becomes background* and its bay reads as free. The orange line in the chart
  stays near zero all day.
- **Brightness normalisation** (+6 points) makes the same car produce the same edges at 8 am, noon and
  dusk, and under a cloud.
- **Smoothing is a trade-off.** Without it the raw accuracy is slightly higher, but the display flickers
  80 extra times a day as pedestrians cross bays. A 3-frame majority vote removes most of that flicker for
  0.5 points of accuracy (a short delay when a car arrives). 7 frames is smoother but slower.

### How it was measured

`synth.py` simulates a working day (1 frame = 1 minute, 08:00–18:00) seen from an elevated, angled
camera. Cars of many colours arrive mostly in the morning and leave in the afternoon, including grey cars
almost the colour of the asphalt. Daylight rises and falls, cloud shadows drift across, pedestrians walk
through bays, and the lot has oil stains. Every bay's true state is known for every minute.

## Pipeline

1. Bay polygons defined once for the camera (`results/bays.json`), shrunk 20% to avoid the painted lines
2. Divide each frame by its local brightness (large Gaussian blur) → lighting-invariant image
3. Canny → **edge density** inside each bay (a car has outlines, windows and mirrors; asphalt is smooth)
4. Occupied if density > threshold, calibrated automatically on a *different* day
5. Majority vote over the last 3 frames per bay → free-bay count and occupancy log

## How to run

```bash
cd 06-parking-occupancy
python evaluate.py                                   # benchmark + chart + demo
python parking.py --video carpark.mp4 --bays my_bays.json --threshold 0.012
```

`my_bays.json` is a list of 4-point polygons in image pixels, one per bay (see `results/bays.json`).

## What I learned

I expected background subtraction from the lectures to be the obvious answer. Measuring it showed it
fails completely, because a parked car stops being "foreground" within minutes. The fix that mattered
most was not a cleverer detector: it was making the input lighting-invariant before measuring anything.

## Limitations

At dusk the camera noise rises and occasionally keeps an empty bay marked occupied (visible after 16:00
in the chart). A car parked badly across two bays counts in both.
