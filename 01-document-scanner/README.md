# 01 · Automatic Document Scanner

[← all projects](../README.md)

Turns a phone photo of a page, ID card or receipt taken at an angle into a flat, clean "scanned" image
(the CamScanner problem), using classical computer vision only. It finds the document's four corners
automatically (no clicking), straightens it with a homography, and applies adaptive thresholding for a
crisp black-and-white result. A whole folder of photos can be batch-scanned into one PDF.

Useful for students digitizing notes, and for digitizing Arabic textbook material in the department.

![demo](docs/demo.gif)

![pipeline](docs/pipeline.png)

## Result

**98% of unseen test photos scanned correctly (59/60), median corner error 1.8 px** on 1600×1200 images.

| Test set | Images | Success | Median corner error |
|---|---|---|---|
| A4 pages | 30 | 30/30 | 1.8 px |
| ID cards | 15 | 14/15 | 1.9 px |
| Receipts | 15 | 15/15 | 2.0 px |
| **All (held-out)** | **60** | **59/60 (98%)** | **1.8 px** |

*Success = page found and mean distance from the true corners < 1% of the image diagonal (20 px).*

### How it was measured

Hand-labelling corners on real photos is slow and imprecise, so `make_dataset.py` generates
realistic synthetic phone photos where the true corner positions are **known exactly**. Each photo
randomly varies the document type, perspective tilt (up to 12%), rotation (±30°), background
(plain table, wood grain, checkered cloth), lighting gradient, cast shadow, sensor noise and focus blur.
`evaluate.py` runs the scanner on every image and compares detected corners to ground truth.

### Improving the pipeline (development set, 40 images)

| Version | Success |
|---|---|
| Baseline: Canny → largest 4-sided contour, minimum page size 15% of photo | 23/40 (57%) |
| + minimum page size lowered to 3% (small receipts / far-away pages were ignored) | 39/40 (98%) |
| + fallback chain (median blur → brightness mask) and reject contours hugging the photo border | **40/40 (100%)** |

The final version was then tested on the separate 60-image held-out set above (different random seed),
so the headline number is not tuned to the images it was developed on.

### Limitations

- The one held-out failure is an ID card under a strong cast shadow on a checkered tablecloth: no clean
  4-sided outline survives, so the last-resort bounding box is ~20 px off.
- Synthetic photos can't capture everything in real ones (curled pages, fingers over a corner,
  a white page on a white desk). The page must be noticeably brighter than the surface behind it.

## Pipeline

1. Resize to 800 px height (for speed) → grayscale → Gaussian blur
2. Canny edge detection (thresholds set automatically from the median intensity) + dilation
3. Contours → `approxPolyDP` → largest convex 4-sided polygon = the page.
   If none is found, retry with a strong **median blur** (erases background texture), then with an
   **Otsu brightness mask** (paper is the brightest large region); finally fall back to the
   minimum-area rectangle around the largest region. Contours that hug the photo's own border are rejected.
4. Order corners (TL, TR, BR, BL) → `getPerspectiveTransform` → `warpPerspective` at full resolution
5. Adaptive Gaussian threshold → "scanned" look (or keep colour with `--color`)

## How to run

```bash
git clone https://github.com/vanoxide/document-scanner
cd document-scanner/01-document-scanner
pip install -r ../requirements.txt
python scan.py --input samples/ --output output/ --pdf output/scans.pdf
```

Options: `--color` keeps colour instead of black-and-white; `--debug` also saves every pipeline stage
(edges, detected outline, warped page). Works on your own phone photos: point `--input` at a folder.

Reproduce the evaluation and the demo:

```bash
python make_dataset.py --n 40 --seed 381 --out data/synthetic
python evaluate.py --data data/synthetic
python make_dataset.py --n 60 --seed 2026 --out data/heldout
python evaluate.py --data data/heldout --out results/heldout
python make_demo.py samples/notes_tilted.jpg samples/id_card.jpg samples/receipt.jpg samples/notes_checkered_cloth.jpg
```

## Project structure

```
scan.py            command-line scanner (single image or whole folder, optional PDF)
scanner/utils.py   the pipeline: edges, corner detection + fallbacks, homography, threshold
make_dataset.py    synthetic test photos with ground-truth corners
evaluate.py        scores the scanner (success rate, corner error) -> results/*.csv
make_demo.py       builds docs/demo.gif and docs/pipeline.png
samples/           example input photos
results/           per-image evaluation results
```

## What I learned

Measuring the scanner against known corners showed it failing on 43% of photos, which I would never
have noticed by testing it on a few photos of my own: a hard-coded "page must cover 15% of the photo"
rule silently threw away every receipt. Textured backgrounds taught me that no single edge map works
everywhere, so a chain of simple fallbacks (median blur, then a brightness mask) beat tuning one
set of Canny thresholds.

## Built with

Python · OpenCV · NumPy · Pillow
