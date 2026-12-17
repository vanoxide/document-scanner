# Computer Vision Portfolio

Ten computer-vision projects and my lab work, built with Python, OpenCV and NumPy.
This repository collects everything in one place; each project and each lab milestone also has **its own
repository** (linked below) that can be cloned and run on its own.

**What makes this portfolio different:** every project comes with its own *simulator* that generates
realistic test images with **exact ground truth** (page corners, lane positions, coin sizes, fruit
dimensions, scene radiance, camera poses...). So every project reports a measured accuracy number and an
**ablation table** showing which part of the pipeline earns it, not just a demo that looks right.

## Projects

| # | Project | Own repository | What it does | Headline result |
|---|---|---|---|---|
| 01 | [Automatic Document Scanner](01-document-scanner) | [cv-document-scanner](https://github.com/vanoxide/cv-document-scanner) | Finds a page in a phone photo, flattens it, cleans it into a black-and-white scan / PDF | **98%** of unseen photos scanned correctly, median corner error 1.8 px |
| 02 | [Lane Detector & Departure Warning](02-lane-detector) | [cv-lane-detector](https://github.com/vanoxide/cv-lane-detector) | Finds both lane lines in dashcam video, estimates the car's offset, warns before drifting | **100%** of frames, 4.0 px line error, 2.3 cm offset error |
| 03 | [Panorama Stitcher](03-panorama-stitcher) | [cv-panorama-stitcher](https://github.com/vanoxide/cv-panorama-stitcher) | Orders shuffled photos, aligns them (SIFT + RANSAC) and blends seamlessly (multi-band) | **10/10** panoramas, 0.29 px alignment error |
| 04 | [Coin Counter & Sorter](04-coin-counter) | [cv-coin-counter](https://github.com/vanoxide/cv-coin-counter) | Counts coins, measures them in mm with an ArUco marker, identifies each and totals the money | **100%** recall/precision, 60/60 exact totals |
| 05 | [Bubble-Sheet Exam Grader](05-bubble-sheet-grader) | [cv-bubble-sheet-grader](https://github.com/vanoxide/cv-bubble-sheet-grader) | Grades photographed answer sheets, flags blank / double answers, item analysis | **1200/1200** answers, 0 false flags |
| 06 | [Parking Occupancy Counter](06-parking-occupancy) | [cv-parking-occupancy](https://github.com/vanoxide/cv-parking-occupancy) | Tracks which bays are free all day from one camera, through changing light | **97.7%** of 19,200 bay-frames, F1 0.981 |
| 07 | [Photogrammetric Fruit Sizer](07-fruit-sizer) | [cv-fruit-sizer](https://github.com/vanoxide/cv-fruit-sizer) | Measures fruit in mm from one calibrated photo via a 3D ellipsoid fit; type & ripeness | **0.93 mm** length error, 97% within 5% |
| 08 | [HDR Imaging & Exposure Fusion](08-hdr-fusion) | [cv-hdr-fusion](https://github.com/vanoxide/cv-hdr-fusion) | Hand-held bracket → aligned, response-calibrated radiance map → tone-mapped photo | Radiance within **0.053 stops**, 98.9% within ¼ stop |
| 09 | [Build-Your-Own Camera ISP](09-camera-isp) | [cv-camera-isp](https://github.com/vanoxide/cv-camera-isp) | RAW Bayer mosaic → finished photo, every stage from scratch, plus an interactive app | **25.2 dB**, false colour 2.5× lower than bilinear |
| 10 | [AR Marker Guide](10-ar-marker-guide) | [cv-ar-marker-guide](https://github.com/vanoxide/cv-ar-marker-guide) | ArUco pose estimation + 3D assembly guide overlay, with jitter and flip tests | **1.17 mm / 0.17°** pose error, 0.03 px jitter |

<p>
<img src="01-document-scanner/docs/demo.gif" width="32%"> <img src="02-lane-detector/docs/demo.gif" width="32%"> <img src="03-panorama-stitcher/docs/demo.gif" width="32%">
<img src="04-coin-counter/docs/demo.gif" width="32%"> <img src="05-bubble-sheet-grader/docs/demo.gif" width="32%"> <img src="06-parking-occupancy/docs/demo.gif" width="32%">
<img src="07-fruit-sizer/docs/demo.gif" width="32%"> <img src="08-hdr-fusion/docs/demo.gif" width="32%"> <img src="09-camera-isp/docs/demo.gif" width="32%">
<img src="10-ar-marker-guide/docs/demo.gif" width="32%">
</p>

## Lab work

My course labs, organised by milestone (also collected in [`labs/`](labs)):

| Milestone | Labs | Repository |
|---|---|---|
| 1 · Image processing foundations | 1–4 | [cv-lab-milestone-1-image-processing](https://github.com/vanoxide/cv-lab-milestone-1-image-processing) |
| 2 · Features, geometry & the camera | 5–9 | [cv-lab-milestone-2-features-and-camera](https://github.com/vanoxide/cv-lab-milestone-2-features-and-camera) |
| 3 · Learning-based vision | 10–11 | [cv-lab-milestone-3-learning-vision](https://github.com/vanoxide/cv-lab-milestone-3-learning-vision) |

## How to run

```bash
git clone https://github.com/vanoxide/document-scanner
cd document-scanner
pip install -r requirements.txt
cd 04-coin-counter && python evaluate.py          # any project: regenerates its results/ and docs/
python run_all.py                                 # (from the repo root) every project's benchmark
```

Each project README has its own usage, including running it on your own photos or video.
Tested with Python 3.11 on Windows.

## Repository layout

```
NN-project-name/      one folder per project: core module + CLI, simulator, evaluate.py,
                      results/ (measured tables), docs/ (demo GIF, figures), README
cvkit/                small shared helpers for figures, GIFs and result tables
labs/                 lab notebooks by milestone
run_all.py            re-runs every benchmark
```

## License

[MIT](LICENSE)
