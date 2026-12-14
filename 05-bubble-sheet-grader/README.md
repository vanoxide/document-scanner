# 05 · Automated Bubble-Sheet Exam Grader

[← all projects](../README.md)

Grades multiple-choice answer sheets from **phone photos**: rectifies the sheet using its four corner
markers, reads every bubble, scores it against the answer key, and produces **item analysis** (which
questions were too hard or failed to separate strong from weak students). Sheets with blank or
double-marked answers are **flagged for manual review** instead of being silently mis-graded.

![demo](docs/demo.gif)

![pipeline](docs/pipeline.png)

## Result

**1200/1200 answers read correctly (40 photographed sheets × 30 questions), every student's score exact,
every blank and double mark flagged, zero false flags.** Confirmed on two further unseen classes (another
2400 answers, also 100%).

| Variant | Answers read correctly | Student score exact | Blank/multiple caught | False review flags | Silent mis-reads |
|---|---|---|---|---|---|
| **final: normalised fill + ambiguity flags** | **100.00%** | **40/40** | **100%** | **0** | **0** |
| no ambiguity flags (always pick darkest) | 96.08% | 29/40 | 52% | 0 | 47 |
| global Otsu threshold (no lighting fix) | 84.00% | 22/40 | 89% | 181 | 6 |

- **Lighting normalisation is essential.** With one global threshold, a phone's shadow across the sheet
  turns empty bubbles "dark", giving 181 false flags and only 22/40 correct scores.
- **The ambiguity rule is what makes it safe.** Without it, 47 answers are silently given to whichever
  bubble happened to be darker: wrong marks, and nobody would know.

### Item analysis (from the graded sheets)

| Question | True facility | Measured facility | Discrimination |
|---|---|---|---|
| 30 | 0.15 | 0.15 | +0.45 |
| 20 | 0.30 | 0.30 | +0.45 |
| 23 | 0.45 | 0.45 | +0.82 |
| 1 | 0.50 | 0.50 | +0.36 |

*Facility* = fraction of students who got it right. *Discrimination* = facility among the top 27% of
students minus the bottom 27%; a question near 0 doesn't separate strong from weak students and should
be reviewed. The measured facility matches the true answers exactly and correlates 0.93 with the
simulated question difficulty.

### How it was measured

`synth.py` simulates a class. Each student has an ability and each question a difficulty, so the
answers have realistic structure. Marks are imperfect pencil scribbles. 8% are light marks, some answers
were **erased and re-marked** (leaving grey residue), about 4% are left blank and 3% have two bubbles
filled, and there are stray pencil lines. Each page is then "photographed" on a table with perspective,
±10° rotation, uneven lighting, a cast shadow, blur and noise.

## Pipeline

1. Adaptive threshold → contours → the four largest solid, square blobs = corner markers
2. Homography from the markers to the template → top-down sheet at 5 px/mm
3. **Illumination normalisation:** divide by the local paper brightness (dilate + large blur), so a
   shadow doesn't make paper look like pencil
4. Fill ratio = fraction of dark pixels in the inner 75% of each bubble (the printed ring is ignored)
5. Decision per question: darkest < 0.38 → **BLANK**; second darkest also filled and > 65% of the darkest
   → **MULTIPLE**; otherwise the darkest bubble
6. Score against the key → CSV of scores and questions to review → facility and discrimination per question

## How to run

```bash
cd 05-bubble-sheet-grader
python evaluate.py                                       # benchmark + regenerates docs/ and results/
python template.py --out sheet.png                       # printable A4 answer sheet
python grader.py --photos my_scans/ --key ABCDEABCDEABCDEABCDEABCDEABCDE --out grades.csv
```

## Files

```
template.py   sheet layout (single source of truth) + printable template
grader.py     marker detection, rectification, fill ratios, decisions, item analysis, CLI
synth.py      simulated class: abilities, difficulties, pencil marks, erasures, photos
evaluate.py   benchmark, ablation, item-analysis check, demo
```

## What I learned

The first version found no sheets at all: the page outline formed one big contour that hid the corner
markers inside it, so I had to search nested contours too. The ablation showed that the safest grader is
not the one that always answers. Refusing to guess on ambiguous marks turned 47 silent errors into
flags a person can check in seconds.

## Limitations

Assumes the sheet is printed from `template.py` (the bubble positions come from it). Very faint marks
made with a hard pencil (lighter than about 60% of the paper's brightness) are read as blank.
