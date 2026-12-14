# 09 · Build-Your-Own Camera ISP

[← all projects](../README.md)

Every phone photo starts as a grey **RAW mosaic**: one colour per pixel, an offset black level, hot
pixels, noise, the light source's colour cast, and the sensor's own idea of "red". The image signal
processor (ISP) turns that into a photo. This project writes the whole ISP from scratch in numpy, with each
stage a swappable function, and measures every stage against the **true scene colours**. An interactive
app lets you switch stages on and off.

![demo](docs/demo.gif)

![pipeline](docs/pipeline.png)

## Result

**PSNR 25.2 dB and colour error 8.5 dE across 4 scenes × 4 light sources, with false colour on fine
detail 2.5× lower than bilinear and 3× lower than OpenCV's demosaic.** With the true light colour, the
same pipeline reaches 27.3 dB / 3.9 dE, so automatic white balance is the remaining bottleneck.

| Pipeline | PSNR (dB) | Colour error (mean dE) | False colour on zone plate | Hot/dead pixels still visible |
|---|---|---|---|---|
| **final: defect fix + Malvar demosaic + consensus WB + colour matrix + denoise** | **25.17** | **8.52** | **12.76** | **33%** |
| consensus WB without the light-source constraint | 24.70 | 9.55 | 12.58 | 33% |
| white-patch white balance | 23.54 | 10.69 | 15.16 | 35% |
| gray-world white balance | 21.64 | 13.14 | 10.59 | 34% |
| gray-edge white balance | 21.12 | 14.80 | 13.00 | 35% |
| bilinear demosaic | 24.49 | 7.74 | 31.78 | 29% |
| OpenCV edge-aware demosaic | 24.68 | 7.56 | 38.34 | 29% |
| no colour matrix | 20.96 | 17.25 | 7.32 | 34% |
| no defective-pixel correction | 24.88 | 8.78 | 11.92 | 78% |
| no denoise | 23.94 | 9.65 | 19.34 | 45% |
| (upper bound) true white balance | 27.33 | 3.89 | 10.17 | 31% |

- **White balance is the hardest stage.** Each classic estimator fails on different scenes: white-patch
  is perfect on the chart but picks the blue sky in a landscape; gray-world assumes the average scene is
  grey. Averaging all three in log-chromaticity, then snapping to the nearest *plausible* light source
  measured during calibration (what cameras do with the Planckian locus), beats every single method.
- **The colour matrix** is fitted from one chart photo and is worth 8.7 dE: without it, colours are washed
  out because the sensor's channels overlap. (It also amplifies chroma noise, hence the zone-plate column.)
- **Demosaicing:** Malvar's gradient correction cuts the rainbow false colour on fine detail 2.5×. Bilinear
  scores slightly better on average colour because it is blurrier, which hides noise. That's a real
  sharpness/noise trade-off.
- **Defect correction** drops visible hot/dead pixels from 78% to 33%. The rest sit on text and edges, where
  they are hard to tell from detail.

### How it was measured

`sensor.py` simulates a 10-bit camera: sensor crosstalk (its own primaries), four light sources
(daylight, tungsten, shade, fluorescent), an RGGB mosaic, shot and read noise, black level 64, and 60
hot/dead pixels. Test scenes are a 24-patch colour chart, a zone plate with fine text, and two landscapes.
The colour matrix and the light-source locus are calibrated on *separate* chart shots. Scores are taken
after matching overall brightness, since exposure is a choice and has no single true answer.

## Pipeline

1. **Black level** subtract and normalise (10-bit → 0..1)
2. **Defective pixels:** compare each pixel with its 8 same-colour neighbours; replace if far outside their range
3. **Demosaic:** Malvar-He-Cutler (bilinear + Laplacian correction from the sampled channel)
4. **White balance:** consensus of white-patch, gray-world and gray-edge, constrained to calibrated light sources
5. **Auto exposure:** digital gain so the bright end lands just below white
6. **Colour matrix:** 3×3, rows summing to 1 (neutrals stay neutral), least-squares fit to the chart
7. **Denoise** (bilateral on luma, stronger on chroma) → **sRGB gamma** → **unsharp mask**

## How to run

```bash
cd 09-camera-isp
python evaluate.py                                      # calibration + benchmark + figures
python isp.py my_raw.npy --ccm results/ccm.npy --locus results/locus.npy --out photo.png
pip install gradio==6.2.0 && python app.py              # optional interactive playground
```

## Files

```
isp.py        every ISP stage as a function + run() + CLI
sensor.py     test scenes and RAW camera simulation
evaluate.py   colour-matrix and light-source calibration, ablation benchmark, figures
app.py        Gradio playground: toggle stages, compare with the truth
```

## What I learned

Lab 9 did these stages once on one image. Building them as an end-to-end system with ground truth
showed which ones matter: the colour matrix and white balance dominate colour accuracy, while
demosaicing mainly decides false colour on fine detail. I also found a calibration bug through the numbers:
my first colour matrix silently absorbed the exposure level of the calibration photo.

## Limitations

The sensor model is linear with a 3×3 crosstalk, so real lenses (vignetting, chromatic aberration) and
non-linear sensors are not modelled. Automatic white balance still fails on scenes dominated by one
colour (e.g. a green landscape under tungsten light).
