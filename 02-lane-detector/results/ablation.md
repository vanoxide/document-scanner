# Ablation (all 600 frames)

| Variant | Detection (all) | Detection (night) | Line error night (px) | Offset error (cm) |
|---|---|---|---|---|
| final: blur + Canny + smoothing | 100% | 100% | 3.9 | 2.3 |
| + CLAHE contrast boost | 100% | 100% | 9.0 | 2.9 |
| - temporal smoothing | 95% | 95% | 3.0 | 1.4 |
| + CLAHE - smoothing | 96% | 95% | 7.6 | 2.2 |
