# 08 · HDR Imaging & Exposure Fusion

[← all projects](../README.md)

A room with a sunny window spans about **19 stops** of brightness, far more than any single photo can hold:
expose for the books and the window is blank white, expose for the sky and the room is black. This
project takes a **hand-held** bracket of 5 photos, aligns them, measures the camera's own response curve
from the photos themselves, merges a true radiance map, and tone-maps it for a screen. It also compares
the result with exposure fusion.

![demo](docs/demo.gif)

![pipeline](docs/pipeline.png)

## Result

**Recovered scene radiance within 0.053 stops (median), with 98.9% of pixels within 1/4 stop of the truth.**
The tone-mapped result shows detail in 100% of the image, against 73.7% for the best single photo (26.3% of it is crushed or blown).

| Method | Median error (stops) | Mean error (stops) | Pixels within 1/4 stop |
|---|---|---|---|
| **final: align + Debevec response + merge** | **0.053** | **0.075** | **98.9%** |
| no alignment (hand-held shake left in) | 0.159 | 0.462 | 60.6% |
| Robertson response instead of Debevec | 0.098 | 0.173 | 85.1% |
| assume gamma 2.2 (no response recovery) | 0.073 | 0.341 | 71.8% |
| best single exposure (1/60 s) | 0.114 | 0.293 | 73.8% |

| What a viewer sees | Pixels crushed to black or blown to white |
|---|---|
| best single exposure (1/60 s) | 26.3% |
| exposure fusion (Mertens) | 8.0% |
| **HDR merge + tone-map** | **0.0%** |

- **Alignment matters most.** A few pixels of hand shake turns every edge into a double image; median
  threshold bitmaps recovered 37/40 shifts exactly, even between frames 8 stops apart.
- **Measure, don't assume, the response curve.** "Assume gamma 2.2" looks fine in the mid-tones (low median
  error) but is badly wrong in the highlights and shadows, where the real camera curve rolls off.
- **Exposure fusion** is simpler and looks natural, but it never builds a radiance map, and its brightest
  sky still clips.
- The sun's core (2% of pixels) is clipped even at 1/1000 s. No method can recover it, so it is excluded
  from scoring and drawn as neutral white instead of the coloured artefacts the plain merge produces.

### How it was measured

`synth.py` builds a scene with known radiance in every pixel (dark bookshelf, lamp, window with sky,
clouds, buildings and the sun) and a camera with a filmic S-shaped response, shot noise, read noise and
8-bit output. It shoots 1/1000 to 1/4 s, two stops apart, moving up to ±6 px between shots. Errors are in
stops (log2) after removing the unknown global scale, which any HDR method has.

## Pipeline

1. **Align** with median threshold bitmaps (each frame thresholded at its own median, so exposure doesn't matter)
2. **Recover the response curve** g(pixel) = log exposure (Debevec & Malik: smooth curve, least squares over sampled pixels)
3. **Merge:** radiance = weighted average of exp(g(Z)) / t over frames, with a hat weight that ignores
   clipped and noisy values; pixels clipped in every frame are set to a neutral lower bound
4. **Tone-map** (Drago, logarithmic) for display; or **fuse** directly (Mertens: contrast × saturation × well-exposedness weights)

## How to run

```bash
cd 08-hdr-fusion
python evaluate.py
python hdr.py dark.jpg mid.jpg bright.jpg --times 0.004 0.016 0.064 --out hdr.jpg
python hdr.py dark.jpg mid.jpg bright.jpg --times 0.004 0.016 0.064 --fusion --out fused.jpg
```

## Files

```
hdr.py        align, response recovery, merge, tone-map, fusion, CLI
synth.py      HDR scene with known radiance + camera simulation (response curve, noise, hand shake)
evaluate.py   radiance error vs truth, ablation, display clipping, demo
```

## What I learned

A camera pixel value is not brightness. Before you can add photos together you have to undo the camera's
curve, and the curve can be recovered from the bracket itself. Having the true radiance let me see that
"assume gamma" errors hide in exactly the shadows and highlights HDR is meant to fix.

## Limitations

Only global translation is aligned, so rotation or moving people would ghost. Tone-mapping is a single
global operator; local operators would add more contrast in the room.
