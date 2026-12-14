from pathlib import Path

import cv2
import numpy as np
from PIL import Image


def _bgr(img):
    if img.ndim == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    return img


def fit_height(img, h):
    img = _bgr(img)
    return cv2.resize(img, (max(1, int(img.shape[1] * h / img.shape[0])), h),
                      interpolation=cv2.INTER_AREA)


def label(img, text, h=None, bar=34):
    """Resize (optionally) and put a dark caption bar above an image."""
    img = fit_height(img, h) if h else _bgr(img)
    top = np.full((bar, img.shape[1], 3), 30, np.uint8)
    cv2.putText(top, text, (8, bar - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2,
                cv2.LINE_AA)
    return np.vstack([top, img])


def hstack(imgs, gap=10):
    h = max(i.shape[0] for i in imgs)
    out = []
    for k, i in enumerate(imgs):
        i = _bgr(i)
        if i.shape[0] != h:
            i = np.vstack([i, np.full((h - i.shape[0], i.shape[1], 3), 255, np.uint8)])
        out.append(i)
        if k < len(imgs) - 1:
            out.append(np.full((h, gap, 3), 255, np.uint8))
    return np.hstack(out)


def save_gif(frames, path, duration=700, width=640):
    """Save BGR frames as a looping GIF, letterboxed onto a fixed-size white canvas."""
    frames = [_bgr(f) for f in frames]
    scaled = []
    for f in frames:
        s = width / f.shape[1]
        scaled.append(cv2.resize(f, (width, int(f.shape[0] * s)), interpolation=cv2.INTER_AREA))
    H = max(f.shape[0] for f in scaled)
    pil = []
    for f in scaled:
        canvas = np.full((H, width, 3), 255, np.uint8)
        y = (H - f.shape[0]) // 2
        canvas[y:y + f.shape[0]] = f
        pil.append(Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)))
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    pil[0].save(path, save_all=True, append_images=pil[1:], duration=duration, loop=0,
                optimize=True)


def write_results(path, title, headers, rows, notes=""):
    """Write a markdown results table (also printed) so READMEs can quote real numbers."""
    lines = [f"# {title}", "", "| " + " | ".join(headers) + " |",
             "|" + "---|" * len(headers)]
    lines += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    if notes:
        lines += ["", notes]
    text = "\n".join(lines) + "\n"
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(text, encoding="utf-8")
    print(text)
