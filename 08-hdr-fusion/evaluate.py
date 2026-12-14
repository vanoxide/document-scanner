"""Benchmark HDR reconstruction against the true scene radiance.

    python evaluate.py
"""
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cvkit import hstack, label, save_gif, write_results  # noqa: E402
from hdr import align, fuse, gamma_response, merge, response, tonemap  # noqa: E402
from synth import TIMES, bracket  # noqa: E402

SCENES = 10
B = 30  # border excluded (hand-held shifts leave invalid edges)


def stops_error(est, truth, valid):
    """Error in photographic stops (log2), after removing the unknown global scale."""
    e, t = est.mean(2)[valid], truth.mean(2)[valid]
    ok = np.isfinite(e) & (e > 0)
    e = np.where(ok, e, 1e-6)
    scale = np.median(t[ok] / e[ok])
    return np.abs(np.log2(e * scale) - np.log2(t))


def clipped_pct(img):
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)[B:-B, B:-B]
    return 100 * np.mean((g <= 3) | (g >= 252))


def main():
    here = Path(__file__).parent
    names = ["final: align + Debevec response + merge", "no alignment (hand-held shake left in)",
             "Robertson response instead of Debevec", "assume gamma 2.2 (no response recovery)",
             "best single exposure (1/60 s)"]
    errs = {n: [] for n in names}
    disp = {"best single exposure (1/60 s)": [], "HDR merge + Drago tone-map": [], "exposure fusion (Mertens)": []}
    shift_ok, shift_n, unrec = 0, 0, []
    for s in range(SCENES):
        frames, times, truth, shifts = bracket(100 + s)
        al = align(frames)
        # alignment accuracy: did MTB recover each frame's true shift?
        mtb = cv2.createAlignMTB(max_bits=6)
        ref = cv2.cvtColor(frames[2], cv2.COLOR_BGR2GRAY)
        for i, (dx, dy) in enumerate(shifts):
            if i == 2:
                continue
            est = mtb.calculateShift(ref, cv2.cvtColor(frames[i], cv2.COLOR_BGR2GRAY))
            shift_ok += (int(est[0]) == dx and int(est[1]) == dy)
            shift_n += 1
        valid = np.zeros(truth.shape[:2], bool)
        valid[B:-B, B:-B] = True
        never = (al[0] >= 250).any(2)  # clipped even in the shortest frame: no information exists
        unrec.append(100 * never[valid].mean())
        valid &= ~never
        crf = response(al, times)
        outs = {names[0]: merge(al, times, crf),
                names[1]: merge(frames, times, response(frames, times)),
                names[2]: merge(al, times, response(al, times, "robertson"), "robertson"),
                names[3]: merge(al, times, gamma_response()),
                names[4]: merge([al[2]], [times[2]], crf)}
        for n, r in outs.items():
            errs[n].append(stops_error(r, truth, valid))
        hdr_img = tonemap(outs[names[0]])
        fus = fuse(al)
        disp["best single exposure (1/60 s)"].append(clipped_pct(frames[2]))
        disp["HDR merge + Drago tone-map"].append(clipped_pct(hdr_img))
        disp["exposure fusion (Mertens)"].append(clipped_pct(fus))
        if s == 0:
            demo = (frames, hdr_img, fus)
    rows = []
    for n in names:
        e = np.concatenate(errs[n])
        rows.append([n, f"{np.median(e):.3f}", f"{e.mean():.3f}", f"{100 * np.mean(e < 0.25):.1f}%"])
    write_results(here / "results" / "results.md", f"Radiance recovery, {SCENES} hand-held brackets x 5 exposures",
                  ["Method", "Median error (stops)", "Mean error (stops)", "Pixels within 1/4 stop"], rows,
                  f"Scene dynamic range about 19 stops. {np.mean(unrec):.2f}% of pixels (the sun's core) are clipped "
                  f"even at 1/1000 s and are excluded. Alignment: MTB recovered {shift_ok}/{shift_n} hand-held shifts exactly.")
    write_results(here / "results" / "display.md", "What a viewer sees (pixels crushed to black or blown to white)",
                  ["Output", "Clipped pixels"], [[k, f"{np.mean(v):.1f}%"] for k, v in disp.items()])

    frames, hdr_img, fus = demo
    c = lambda im: im[B:-B, B:-B]
    gif = [label(c(f), f"exposure {['1/1000', '1/250', '1/60', '1/15', '1/4'][i]} s") for i, f in enumerate(frames)]
    gif += [label(c(hdr_img), "HDR merge + tone-map"), label(c(fus), "exposure fusion")]
    save_gif(gif, here / "docs" / "demo.gif", duration=900, width=560)
    small = [label(c(f), ["1/1000", "1/250", "1/60", "1/15", "1/4"][i] + " s", 170) for i, f in enumerate(frames)]
    cv2.imwrite(str(here / "docs" / "pipeline.png"), np.vstack([
        hstack(small),
        np.full((10, hstack(small).shape[1], 3), 255, np.uint8),
        cv2.resize(hstack([label(c(frames[2]), "best single exposure", 360), label(c(hdr_img), "HDR merge + tone-map", 360),
                           label(c(fus), "exposure fusion", 360)]), (hstack(small).shape[1], None) if False else None,
                   fx=hstack(small).shape[1] / hstack([label(c(frames[2]), "x", 360)] * 3).shape[1],
                   fy=hstack(small).shape[1] / hstack([label(c(frames[2]), "x", 360)] * 3).shape[1])]))


if __name__ == "__main__":
    main()
