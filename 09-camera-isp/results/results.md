# ISP quality vs true scene, 4 scenes x 4 light sources

| Pipeline | PSNR (dB) | Colour error (mean dE) | False colour on zone plate | Hot/dead pixels still visible |
|---|---|---|---|---|
| final: defect fix + Malvar demosaic + consensus WB + colour matrix + denoise | 25.17 | 8.52 | 12.76 | 33% |
| consensus WB without the light-source constraint | 24.70 | 9.55 | 12.58 | 33% |
| white-patch white balance | 23.54 | 10.69 | 15.16 | 35% |
| bilinear demosaic | 24.49 | 7.74 | 31.78 | 29% |
| OpenCV edge-aware demosaic | 24.68 | 7.56 | 38.34 | 29% |
| gray-world white balance | 21.64 | 13.14 | 10.59 | 34% |
| gray-edge white balance | 21.12 | 14.80 | 13.00 | 35% |
| no colour matrix | 20.96 | 17.25 | 7.32 | 34% |
| no defective-pixel correction | 24.88 | 8.78 | 11.92 | 78% |
| no denoise | 23.94 | 9.65 | 19.34 | 45% |
| (upper bound) true white balance | 27.33 | 3.89 | 10.17 | 31% |

PSNR and colour error on chart + 2 landscapes after matching overall exposure; false colour = mean chroma on the (grey) zone plate. Colour matrix fitted once from a separate daylight shot of the chart; light sources: daylight, tungsten, shade, fluorescent. dE = CIE76 in Lab; a just-noticeable difference is about 2.3.
