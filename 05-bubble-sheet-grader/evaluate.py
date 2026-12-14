"""Benchmark the grader on a synthetic class of 40 photographed sheets (1200 answers).

    python evaluate.py
"""
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cvkit import hstack, label, save_gif, write_results  # noqa: E402
from grader import draw, grade, item_analysis  # noqa: E402
from synth import make_class  # noqa: E402
from template import N_Q  # noqa: E402


def evaluate(sheets, key, **kw):
    ok = total = score_exact = flagged_right = n_flag_truth = false_flags = silent_wrong = 0
    preds = []
    for photo, truth in sheets:
        res = grade(photo, key, **kw)
        if res is None:
            total += N_Q
            continue
        preds.append(res["answers"])
        true_score = sum(t == k for t, k in zip(truth, key))
        score_exact += res["score"] == true_score
        for a, t in zip(res["answers"], truth):
            total += 1
            ok += a == t
            if t in ("BLANK", "MULTIPLE"):
                n_flag_truth += 1
                flagged_right += a == t
            elif a in ("BLANK", "MULTIPLE"):
                false_flags += 1
            if a != t and a not in ("BLANK", "MULTIPLE"):
                silent_wrong += 1
    return {"acc": ok / total, "exact": score_exact, "flag_recall": flagged_right / max(n_flag_truth, 1),
            "false_flags": false_flags, "silent": silent_wrong, "preds": preds}


def main():
    here = Path(__file__).parent
    key, difficulty, sheets = make_class(40, seed=7)
    rows = []
    variants = {"final: normalised fill + ambiguity flags": {},
                "no ambiguity flags (always pick darkest)": {"flag_ambiguous": False},
                "global Otsu threshold (no lighting fix)": {"normalise": False}}
    results = {}
    for name, kw in variants.items():
        r = evaluate(sheets, key, **kw)
        results[name] = r
        rows.append([name, f"{100 * r['acc']:.2f}%", f"{r['exact']}/{len(sheets)}",
                     f"{100 * r['flag_recall']:.0f}%", r["false_flags"], r["silent"]])
    write_results(here / "results" / "results.md", f"Grader accuracy (40 sheets x {N_Q} questions = {40 * N_Q} answers)",
                  ["Variant", "Answers read correctly", "Student score exact", "Blank/multiple caught",
                   "False review flags", "Silent mis-reads"], rows)

    # item analysis: does the grader recover which questions were hard?
    fac_pred, disc = item_analysis(results["final: normalised fill + ambiguity flags"]["preds"], key)
    fac_true, _ = item_analysis([t for _, t in sheets], key)
    corr = np.corrcoef(fac_pred, -difficulty)[0, 1]
    item_rows = [[q + 1, f"{fac_true[q]:.2f}", f"{fac_pred[q]:.2f}", f"{disc[q]:+.2f}"] for q in np.argsort(fac_pred)[:8]]
    write_results(here / "results" / "item_analysis.md", "Item analysis: 8 hardest questions",
                  ["Question", "True facility", "Measured facility", "Discrimination"], item_rows,
                  f"Max facility error vs. true answers: {np.abs(fac_pred - fac_true).max():.3f}. "
                  f"Correlation of measured facility with the simulated question easiness: {corr:.2f}")

    frames = []
    for i in range(4):
        photo, truth = sheets[i]
        res = grade(photo, key)
        frames += [label(photo, f"sheet {i + 1}: phone photo"), label(draw(res, key), "rectified + graded (green = key, red = wrong)")]
    save_gif(frames, here / "docs" / "demo.gif", duration=1200, width=600)
    photo, _ = sheets[0]
    res = grade(photo, key)
    cv2.imwrite(str(here / "docs" / "pipeline.png"),
                hstack([label(photo, "1. photo", 520), label(res["sheet"], "2. marker homography", 520),
                        label(draw(res, key), "3. graded", 520)]))


if __name__ == "__main__":
    main()
