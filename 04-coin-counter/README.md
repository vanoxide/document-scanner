# 04 · Egyptian Coin Counter & Sorter

[← all projects](../README.md)

Counts the Egyptian coins scattered in **one photo**, tells the denominations apart, and adds up the
total in EGP. A printed 40 mm ArUco marker in the frame provides the real-world scale **and** removes
camera tilt, so coins are measured in millimetres, not pixels.

![demo](docs/demo.gif)

![pipeline](docs/pipeline.png)

## Result

**All 499 coins in 60 photos found (100% recall, 100% precision), every denomination correct, and the
exact total value right in 60/60 photos**, with camera tilt up to 30%.

| Variant | Coins found | Precision | Diameter error (mm) | Denomination correct | Exact total |
|---|---|---|---|---|---|
| **final: marker rectification + size + colour** | **100%** | **100%** | **0.86 (max 3.2)** | **100%** | **60/60** |
| size only (no colour check) | 100% | 100% | 0.86 (max 3.2) | 76.4% | 15/60 |
| no perspective correction | 100% | 100% | 1.29 (max 6.5) | 100% | 60/60 |
| neither | 100% | 100% | 1.29 (max 6.5) | 67.1% | 12/60 |

- **Size alone is not enough.** The three coins differ by only 2 mm (25 / 23 / 21 mm), so a 1 mm
  measurement error is enough to confuse them, and 1 wrong coin spoils the total.
- **The marker homography** halves the worst-case diameter error (6.5 → 3.2 mm), because coins far from
  the camera look smaller in a tilted photo.
- **The colour check** (the stretch goal) uses each coin's *pattern*: the 1-pound coin is bimetallic
  (gold ring, silver centre), 50 pt is all gold and 25 pt is all silver. This removes the remaining
  ambiguity.

### How it was measured

`synth.py` draws a table top-down **in millimetres** (coins at their real diameters, metallic shading,
embossed numerals, shadows, touching coins), adds the marker, then "photographs" it through a homography
with random tilt and rotation, a lighting gradient and noise. The true position and denomination of
every coin are known.

## Pipeline

1. Detect the ArUco marker → homography from its corners to a **top-down metric view (6 px/mm)**
2. **Foreground map:** colour distance (Lab) from the local table colour, which is estimated by a large
   median filter. This is needed because a gold coin on a green table has almost the same *brightness*
   as the table, so plain grayscale edges missed 45% of coins.
3. Gaussian blur → `HoughCircles` (radius range 9–14 mm)
4. Diameter (mm) → nearest denomination; colour of ring and centre (HSV saturation/hue) → pattern check
5. Sum the values

| Coin | Diameter* | Pattern |
|---|---|---|
| 1 pound | 25 mm | gold ring, silver centre |
| 50 piastres | 23 mm | gold |
| 25 piastres | 21 mm | silver |

*Approximate. Measure your own coins and edit `COINS` in `coins.py` if they differ.

## How to run

```bash
cd 04-coin-counter
python evaluate.py                          # benchmark + regenerates docs/ and results/
python coins.py --make-marker marker.png    # print it so the black square is exactly 40 mm wide
python coins.py --image my_coins.jpg        # photo of coins with the marker in view
```

## Files

```
coins.py      marker rectification, foreground map, HoughCircles, size + colour classifier, CLI
synth.py      millimetre-accurate synthetic coin photos with ground truth
evaluate.py   benchmark, ablation, demo
```

## What I learned

My first version found only 55% of coins, and it was always the gold ones. Converting to grayscale had
thrown away the one thing that separated them from the table: their colour. Measuring against the
background colour instead of using raw brightness fixed detection completely. The ablation then showed
that size and colour each fail alone but are reliable together.

## Limitations

Real coins vary with wear and lighting. Very worn or dirty coins may fail the colour check, and coins
stacked on top of each other are not supported.
