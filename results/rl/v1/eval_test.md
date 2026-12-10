Split `test`. Pick on predicted futures, graded on true futures.

| Arm | multi: collision | multi: ep | multi: STOP | multi: =oracle | drive2: collision | drive2: ep | all: collision | all: ep |
|---|---|---|---|---|---|---|---|---|
| random weights | 0.069 | 0.904 | 0.026 | 0.863 | 0.098 | 0.862 | 0.068 | 0.907 |
| NAVSIM fixed [5,5,2,2] | 0.076 | 0.918 | 0.005 | 0.888 | 0.111 | 0.880 | 0.074 | 0.921 |
| CMA-ES fixed [1.7157, 5.0, 5.0, 0.2756] | 0.056 | 0.877 | 0.074 | 0.827 | 0.077 | 0.817 | 0.055 | 0.881 |
| SAC policy | 0.053 | 0.907 | 0.048 | 0.859 | 0.071 | 0.853 | 0.052 | 0.910 |
| weight oracle (hindsight best weights) | 0.041 | 0.955 | 0.027 | 0.926 | 0.061 | 0.927 | 0.040 | 0.956 |
| weight + STOP oracle (hindsight; ceiling with a STOP bias) | 0.001 | 0.982 | 0.066 | 0.952 | 0.001 | 0.953 | 0.003 | 0.982 |
| oracle (true futures) | 0.002 | 0.991 | 0.054 | 1.000 | 0.001 | 0.987 | 0.004 | 0.990 |

multi = >= 2 options, STOP counted (n = 3716); drive2 = >= 2 driving options (n = 1238); all n = 3903.
