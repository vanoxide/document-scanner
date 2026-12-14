"""Interactive ISP playground: pick a scene and a light source, switch stages on and off, see every stage.

    pip install gradio==6.2.0
    python app.py            # opens http://127.0.0.1:7860
"""
from pathlib import Path

import cv2
import numpy as np

from isp import run, srgb_encode
from sensor import ILLUMINANTS, capture, chart, landscape, zone_plate

HERE = Path(__file__).parent
SCENES = {"colour chart": lambda: chart()[0], "zone plate": zone_plate, "landscape": lambda: landscape(0)}


def develop(scene, light, demosaic, wb, dpc, nr, sharp, use_ccm):
    truth = SCENES[scene]()
    raw = capture(truth, light, seed=1)
    ccm = np.load(HERE / "results" / "ccm.npy") if use_ccm else None
    locus_p = HERE / "results" / "locus.npy"
    locus = np.load(locus_p) if locus_p.exists() else None
    out, st = run(raw, ccm, demosaic=demosaic, wb=wb, dpc=dpc, nr=nr, sharp=sharp, locus=locus, keep_stages=True)
    rgb = lambda im: cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
    gallery = []
    for name, im in st.items():
        if im.ndim == 2:
            im = np.dstack([im] * 3)
        v = im if name.startswith("6") else srgb_encode(im)
        gallery.append((rgb(np.clip(v * 255, 0, 255).astype(np.uint8)), name))
    return rgb(out), rgb(truth), gallery


def main():
    import gradio as gr
    with gr.Blocks(title="Build-your-own ISP") as demo:
        gr.Markdown("## Build-your-own camera ISP\nRAW sensor mosaic → finished photo. Toggle stages and compare with the true scene.")
        with gr.Row():
            scene = gr.Dropdown(list(SCENES), value="landscape", label="Scene")
            light = gr.Dropdown(list(ILLUMINANTS), value="tungsten", label="Light source")
            dem = gr.Radio(["malvar", "bilinear", "opencv-EA"], value="malvar", label="Demosaic")
            wb = gr.Radio(["consensus", "white-patch", "gray-world", "gray-edge"], value="consensus", label="White balance")
        with gr.Row():
            dpc = gr.Checkbox(True, label="Defective-pixel correction")
            ccm = gr.Checkbox(True, label="Colour matrix")
            nr = gr.Slider(0, 0.15, 0.04, label="Denoise strength")
            sh = gr.Slider(0, 1.5, 0.35, label="Sharpen amount")
        with gr.Row():
            out = gr.Image(label="ISP output")
            truth = gr.Image(label="True scene")
        stages = gr.Gallery(label="Stages", columns=6)
        inputs = [scene, light, dem, wb, dpc, nr, sh, ccm]
        for c in inputs:
            c.change(develop, inputs, [out, truth, stages])
        demo.load(develop, inputs, [out, truth, stages])
    demo.launch()


if __name__ == "__main__":
    main()
