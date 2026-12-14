# Radiance recovery, 10 hand-held brackets x 5 exposures

| Method | Median error (stops) | Mean error (stops) | Pixels within 1/4 stop |
|---|---|---|---|
| final: align + Debevec response + merge | 0.053 | 0.075 | 98.9% |
| no alignment (hand-held shake left in) | 0.159 | 0.462 | 60.6% |
| Robertson response instead of Debevec | 0.098 | 0.173 | 85.1% |
| assume gamma 2.2 (no response recovery) | 0.073 | 0.341 | 71.8% |
| best single exposure (1/60 s) | 0.114 | 0.293 | 73.8% |

Scene dynamic range about 19 stops. 2.07% of pixels (the sun's core) are clipped even at 1/1000 s and are excluded. Alignment: MTB recovered 37/40 hand-held shifts exactly.
