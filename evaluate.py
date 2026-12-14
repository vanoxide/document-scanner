"""Score the scanner against ground-truth corners.

    python make_dataset.py            # once, creates data/synthetic
    python evaluate.py --data data/synthetic

Metrics per image:
  * corner error = mean distance (px, full resolution) between detected and true corners
  * success      = page found AND mean corner error < 1% of the image diagonal
Writes results/results.csv and prints a summary table.
"""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from scanner.utils import order_corners, scan_document


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/synthetic")
    ap.add_argument("--out", default="results")
    ap.add_argument("--tol", type=float, default=0.01, help="success threshold, fraction of diagonal")
    args = ap.parse_args()

    data = Path(args.data)
    gt = json.loads((data / "ground_truth.json").read_text())
    out = Path(args.out)
    out.mkdir(exist_ok=True)

    rows, by_kind = [], defaultdict(list)
    for name, info in sorted(gt.items()):
        img = cv2.imread(str(data / name))
        diag = float(np.hypot(*img.shape[:2]))
        true = order_corners(np.array(info["corners"]))
        res = scan_document(img)
        if res is None:
            err, ok = float("nan"), False
        else:
            err = float(np.linalg.norm(res["corners"] - true, axis=1).mean())
            ok = err < args.tol * diag
        rows.append({"image": name, "kind": info["kind"], "found": res is not None,
                     "corner_error_px": round(err, 2), "success": ok})
        by_kind[info["kind"]].append((ok, err))
        print(f"{'OK  ' if ok else 'FAIL'} {name:24s} error = {err:7.2f} px")

    with open(out / "results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)

    print("\n| Document type | Images | Success | Median corner error (px) |")
    print("|---|---|---|---|")
    all_ok, all_err = [], []
    for kind, vals in sorted(by_kind.items()):
        oks = [v[0] for v in vals]
        errs = [v[1] for v in vals if not np.isnan(v[1])]
        all_ok += oks
        all_err += errs
        print(f"| {kind} | {len(vals)} | {sum(oks)}/{len(oks)} | {np.median(errs):.1f} |")
    print(f"| **All** | {len(all_ok)} | **{sum(all_ok)}/{len(all_ok)} "
          f"({100 * np.mean(all_ok):.0f}%)** | {np.median(all_err):.1f} |")


if __name__ == "__main__":
    main()
