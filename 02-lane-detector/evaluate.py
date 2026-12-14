"""Benchmark the lane detector on synthetic clips with exact ground truth.

    python evaluate.py

Metrics (per condition):
  detection rate   frames where both lanes are reported
  line error (px)  mean |x_pred - x_true| at the bottom row and at 3/4 height
  offset error     mean |offset_pred - offset_true| in centimetres
  warning accuracy lane-departure warning correct (|true offset| > 0.6 m)
Also an ablation: no CLAHE / no temporal smoothing.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cvkit import label, hstack, save_gif, write_results  # noqa: E402
from lane import LaneDetector, draw  # noqa: E402
from synth import H, W, gt_line_x, make_clip  # noqa: E402

CONDS = ["day", "night", "shadow", "worn"]
ROWS = [H - 1, int(0.75 * H)]


def run(frames, gts, **kw):
    det = LaneDetector(W, H, **kw)
    det_ok, errs, off_errs, warn_ok, outs = 0, [], [], 0, []
    for frame, gt in zip(frames, gts):
        res = det.process(frame)
        outs.append((frame, res, det))
        both = res["left"] is not None and res["right"] is not None
        det_ok += both
        if both:
            for side in ("left", "right"):
                for v in ROWS:
                    errs.append(abs(det.x_at(side, v) - gt_line_x(side, v, gt["offset"], gt["curve"])))
        if res["offset_m"] is not None:
            off_errs.append(abs(res["offset_m"] - gt["offset"]) * 100)
        warn_ok += res["warning"] == (abs(gt["offset"]) > det.warn_m)
    n = len(frames)
    return {"det": det_ok / n, "err": np.mean(errs) if errs else float("nan"),
            "off": np.mean(off_errs) if off_errs else float("nan"), "warn": warn_ok / n,
            "outs": outs}


def main():
    here = Path(__file__).parent
    clips = {c: make_clip(c, seed=i) for i, c in enumerate(CONDS)}

    rows, demo = [], []
    full = {}
    for c in CONDS:
        r = run(*clips[c])
        full[c] = r
        rows.append([c, f"{100 * r['det']:.0f}%", f"{r['err']:.1f}", f"{r['off']:.1f}",
                     f"{100 * r['warn']:.0f}%"])
    allr = [full[c] for c in CONDS]
    rows.append(["**all**", f"**{100 * np.mean([r['det'] for r in allr]):.0f}%**",
                 f"**{np.mean([r['err'] for r in allr]):.1f}**",
                 f"**{np.mean([r['off'] for r in allr]):.1f}**",
                 f"**{100 * np.mean([r['warn'] for r in allr]):.0f}%**"])

    abl = []
    for name, kw in [("final: blur + Canny + smoothing", {}), ("+ CLAHE contrast boost", {"use_clahe": True}),
                     ("- temporal smoothing", {"smooth": False}),
                     ("+ CLAHE - smoothing", {"use_clahe": True, "smooth": False})]:
        rs = [run(*clips[c], **kw) for c in CONDS]
        abl.append([name, f"{100 * np.mean([r['det'] for r in rs]):.0f}%",
                    f"{100 * rs[1]['det']:.0f}%", f"{rs[1]['err']:.1f}",
                    f"{np.mean([r['off'] for r in rs]):.1f}"])

    write_results(here / "results" / "results.md", "Lane detector results (150 frames per condition)",
                  ["Condition", "Both lanes detected", "Line error (px)", "Offset error (cm)",
                   "Warning accuracy"], rows)
    write_results(here / "results" / "ablation.md", "Ablation (all 600 frames)",
                  ["Variant", "Detection (all)", "Detection (night)", "Line error night (px)", "Offset error (cm)"], abl)

    # demo GIF: a few frames from each condition, with stage strip on the first
    for c in CONDS:
        for k in range(0, 150, 15):
            frame, res, det = full[c]["outs"][k]
            demo.append(label(draw(frame, det, res), f"{c}  |  frame {k}"))
    save_gif(demo, here / "docs" / "demo.gif", duration=350)
    frame, res, det = full["day"]["outs"][30]
    strip = hstack([label(frame, "1. dashcam frame", 220), label(res["edges"], "2. blur + Canny", 220),
                    label(res["roi_edges"], "3. ROI mask", 220), label(draw(frame, det, res), "4. Hough + fit", 220)])
    import cv2
    cv2.imwrite(str(here / "docs" / "pipeline.png"), strip)


if __name__ == "__main__":
    main()
