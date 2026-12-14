# Milestone 1 · Image Processing Foundations (Labs 1–4)

[← all labs](../README.md)

Images as arrays, filtering, the frequency domain, edges and the Hough transform: the toolkit every later
lab builds on. Labs 2 and 4 contain my own implementations next to OpenCV's, to check that they agree.

![Lane lines found with Canny + Hough on three road photos](docs/lanes.png)

| Lab | Notebook | What it does | Key result |
|---|---|---|---|
| 1 | [lab01-image-basics](lab01-image-basics.ipynb) | Loading, shape/dtype, BGR channels, HSV thresholding to isolate an object, slicing, uint8 overflow | Hue mask isolates a blue cup; `img + 50` wraps around, `convertScaleAbs` saturates |
| 2 | [lab02-filtering-and-convolution](lab02-filtering-and-convolution.ipynb) | 2D convolution written by hand, box vs Gaussian blur, unsharp masking, Gaussian vs median denoising | My convolution matches `cv2.filter2D` to **5.7 × 10⁻¹⁴**; median wins on salt-and-pepper noise |
| 3 | [lab03-pyramids-and-frequency](lab03-pyramids-and-frequency.ipynb) | Gaussian and Laplacian pyramids, reconstruction, Fourier spectra, frequency-domain filtering | Laplacian pyramid reconstructs the image with **0.0** max error |
| 4 | [lab04-hybrid-images-edges-hough](lab04-hybrid-images-edges-hough.ipynb) | Hybrid images, Canny threshold study, Hough lines on a triangle, HoughCircles on coins, lane detection on 3 roads | Lane lines found on all 3 road photos; 58 coins counted |

## How to run

The notebooks ran on Google Colab. To re-run locally:

```bash
pip install -r ../../requirements.txt jupyter
jupyter notebook
```

Each notebook reads its photos from `/content/`; replace those paths with your own images. The input photos
are not redistributed here, but the outputs of the original run are saved in the notebooks.

## What I learned

- An image is just a `uint8` array, so `img + 50` silently wraps around. Use saturating operations or floats.
- `cv2.filter2D` computes *correlation*, not convolution. For symmetric kernels the two are identical, which is
  why my flipped-kernel implementation matched it exactly.
- A median filter rejects outliers instead of averaging them, so it removes salt-and-pepper noise where a Gaussian smears it.
- Low frequencies carry the overall shape and high frequencies the detail, which is exactly what makes a hybrid image work.
- Canny and Hough parameters trade missed edges against clutter; there is no single setting that works for every road photo.
  [Project 02](../../02-lane-detector) turns this lab into a full lane detector.
