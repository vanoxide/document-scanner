"""Build docs/demo.gif and docs/pipeline.png showing each pipeline stage.

    python make_demo.py samples/*.jpg
"""
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from scanner.utils import resize_to_height, scan_document

H = 360  # height of each panel


def panel(img, label):
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    img = cv2.resize(img, (int(img.shape[1] * H / img.shape[0]), H))
    bar = np.full((36, img.shape[1], 3), 30, np.uint8)
    cv2.putText(bar, label, (8, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
    return np.vstack([bar, img])


def stages(path):
    img = cv2.imread(str(path))
    res = scan_document(img)
    small, _ = resize_to_height(img)
    return [panel(small, "1. Phone photo"), panel(res["edges"], "2. Canny edges"),
            panel(res["outline"], "3. Page corners"), panel(res["warped"], "4. Homography warp"),
            panel(res["final"], "5. Adaptive threshold")]


def to_pil(bgr):
    return Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))


def main(paths):
    Path("docs").mkdir(exist_ok=True)
    frames = []
    for i, p in enumerate(paths):
        st = stages(p)
        if i == 0:  # static overview: original -> corners -> final scan
            gap = np.full((H + 36, 12, 3), 255, np.uint8)
            cv2.imwrite("docs/pipeline.png", np.hstack([st[0], gap, st[2], gap, st[4]]))
        # GIF: each stage shown in turn, on a fixed-size canvas
        for s in st:
            canvas = np.full((H + 36, 640, 3), 255, np.uint8)
            s = s[:, :640]
            x = (640 - s.shape[1]) // 2
            canvas[:, x:x + s.shape[1]] = s
            frames.append(to_pil(canvas))
    frames[0].save("docs/demo.gif", save_all=True, append_images=frames[1:],
                   duration=900, loop=0, optimize=True)
    print(f"wrote docs/demo.gif ({len(frames)} frames) and docs/pipeline.png")


if __name__ == "__main__":
    main(sys.argv[1:] or sorted(Path("samples").glob("*.jpg")))
