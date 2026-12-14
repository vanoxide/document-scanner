"""Calibrate a colour matrix from a chart shot, then benchmark the ISP and its ablations against the
true scene colours (4 scenes x 4 light sources).

    python evaluate.py
"""
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cvkit import hstack, label, save_gif, write_results  # noqa: E402
from isp import black_level, demosaic_malvar, fit_ccm, run, srgb_decode, srgb_encode  # noqa: E402
from sensor import CHART_RGB, ILLUMINANTS, capture, chart, landscape, zone_plate  # noqa: E402


def calibrate_ccm():
    """Shoot the chart once (daylight), white-balance on its grey patches, fit a 3x3 matrix."""
    img, boxes = chart()
    rgb = demosaic_malvar(black_level(capture(img, "daylight", seed=999, defects=0)))
    meas = np.array([rgb[y0:y1, x0:x1].reshape(-1, 3).mean(0) for x0, y0, x1, y1 in boxes])
    greys = meas[18:23]  # white .. dark grey (skip black: noisiest)
    gains = greys[:, 1].sum() / greys.sum(0)
    meas = meas * gains
    target = srgb_decode(np.array([(b, g, r) for r, g, b in CHART_RGB], np.float32) / 255)
    meas *= target[18:23, 1].sum() / meas[18:23, 1].sum()  # exposure: the matrix must not absorb brightness
    return fit_ccm(meas, target)


def calibrate_locus():
    """Shoot the chart under each known light source (calibration, separate noise) -> grey-patch gains."""
    img, boxes = chart()
    out = []
    for ill in ILLUMINANTS:
        rgb = demosaic_malvar(black_level(capture(img, ill, seed=777, defects=0)))
        greys = np.array([rgb[y0:y1, x0:x1].reshape(-1, 3).mean(0) for x0, y0, x1, y1 in boxes[18:23]])
        out.append(greys[:, 1].sum() / greys.sum(0))
    return np.array(out, np.float32)


def lab(img8):
    return cv2.cvtColor(img8.astype(np.float32) / 255, cv2.COLOR_BGR2LAB)


def match_exposure(out, truth):
    """Brightness is a choice (auto exposure has no 'true' answer), so remove one global gain first."""
    lo, lt = srgb_decode(out / 255.0), srgb_decode(truth / 255.0)
    ok = (lo.max(2) < 0.97) & (lo[..., 1] > 0.02)
    k = np.median(lt[..., 1][ok] / lo[..., 1][ok])
    return np.round(srgb_encode(lo * k) * 255).astype(np.uint8)


def metrics(out, truth, defects, grey=False):
    out = match_exposure(out, truth)
    d = np.linalg.norm(lab(out) - lab(truth), axis=2)
    err = np.abs(out.astype(int) - truth).max(2)
    vis = sum(err[max(0, y - 1):y + 2, max(0, x - 1):x + 2].max() > 60 for y, x in zip(*defects))
    m = {"psnr": cv2.PSNR(out, truth), "de": d.mean(), "defects": vis / len(defects[0]) * 100}
    if grey:
        L = lab(out)
        m["false"] = np.hypot(L[..., 1], L[..., 2]).mean()
    return m


def main():
    here = Path(__file__).parent
    ccm = calibrate_ccm()
    (here / "results").mkdir(exist_ok=True)
    np.save(here / "results" / "ccm.npy", ccm)
    locus = calibrate_locus()
    np.save(here / "results" / "locus.npy", locus)
    scenes = {"chart": chart()[0], "zone plate": zone_plate(), "landscape A": landscape(0), "landscape B": landscape(1)}
    variants = {"final: defect fix + Malvar demosaic + consensus WB + colour matrix + denoise": {},
                "consensus WB without the light-source constraint": dict(locus=None),
                "white-patch white balance": dict(wb="white-patch"),
                "bilinear demosaic": dict(demosaic="bilinear"),
                "OpenCV edge-aware demosaic": dict(demosaic="opencv-EA"),
                "gray-world white balance": dict(wb="gray-world"),
                "gray-edge white balance": dict(wb="gray-edge"),
                "no colour matrix": dict(ccm=None),
                "no defective-pixel correction": dict(dpc=False),
                "no denoise": dict(nr=0),
                "(upper bound) true white balance": "oracle"}
    rows, captures = [], []
    for si, (sname, truth) in enumerate(scenes.items()):
        for li, ill in enumerate(ILLUMINANTS):
            captures.append((sname, ill, truth, *capture(truth, ill, seed=10 * si + li, return_defects=True)))
    for vname, kw in variants.items():
        res = []
        for sname, ill, truth, raw, defects in captures:
            if kw == "oracle":
                g = np.float32(ILLUMINANTS[ill])
                out = run(raw, ccm, gains=g[1] / g)
            else:
                k = dict(ccm=ccm, locus=locus)
                k.update(kw)
                out = run(raw, **k)
            res.append(metrics(out, truth, defects, grey=sname == "zone plate"))
        nat = [r for r in res if "false" not in r]  # colour/PSNR on the real-world scenes; zone plate only for false colour
        rows.append([vname, f"{np.mean([r['psnr'] for r in nat]):.2f}", f"{np.mean([r['de'] for r in nat]):.2f}",
                     f"{np.mean([r['false'] for r in res if 'false' in r]):.2f}",
                     f"{np.mean([r['defects'] for r in res]):.0f}%"])
    write_results(here / "results" / "results.md", "ISP quality vs true scene, 4 scenes x 4 light sources",
                  ["Pipeline", "PSNR (dB)", "Colour error (mean dE)", "False colour on zone plate", "Hot/dead pixels still visible"],
                  rows, "PSNR and colour error on chart + 2 landscapes after matching overall exposure; false colour = mean "
                  "chroma on the (grey) zone plate. Colour matrix fitted once from a separate daylight shot of the chart; light sources: "
                  + ", ".join(ILLUMINANTS) + ". dE = CIE76 in Lab; a just-noticeable difference is about 2.3.")

    # visuals: one tungsten landscape through every stage
    truth = scenes["landscape A"]
    raw = capture(truth, "tungsten", seed=5)
    out, st = run(raw, ccm, locus=locus, keep_stages=True)
    vis = []
    for name, im in st.items():
        if im.ndim == 2:
            mosaic = np.dstack([im, im, im])
            v = np.clip(srgb_encode(mosaic) * 255, 0, 255).astype(np.uint8)
        else:
            v = np.clip((im if name.startswith("6") else srgb_encode(im)) * 255, 0, 255).astype(np.uint8)
        vis.append(label(v, name))
    vis.append(label(truth, "true scene"))
    save_gif(vis, here / "docs" / "demo.gif", duration=900, width=540)
    crop = lambda im: cv2.resize(im[60:200, 220:420], None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)
    zt = scenes["zone plate"]
    zr = capture(zt, "daylight", seed=3)
    gd = np.float32(ILLUMINANTS["daylight"])
    z = [run(zr, ccm, demosaic=d, gains=gd[1] / gd) for d in ("bilinear", "opencv-EA", "malvar")]  # same WB for all
    cv2.imwrite(str(here / "docs" / "pipeline.png"), np.vstack([
        hstack([label(v, n, 200) for v, n in zip([vis[0][34:], vis[2][34:], vis[3][34:], vis[5][34:], truth],
                                                ["RAW mosaic", "demosaiced", "white-balanced", "final", "true scene"])]),
        np.full((10, 5 * 300 + 40, 3), 255, np.uint8)[:, :hstack([label(v, "x", 200) for v in [truth] * 5]).shape[1]],
        hstack([label(crop(v), n, 200) for v, n in zip(z + [zt], ["bilinear", "OpenCV edge-aware", "Malvar (mine)", "truth"])]
               + [np.full((234, hstack([label(v, "x", 200) for v in [truth] * 5]).shape[1]
                           - hstack([label(crop(v), "x", 200) for v in z + [zt]]).shape[1] - 10, 3), 255, np.uint8)])]))


if __name__ == "__main__":
    main()
