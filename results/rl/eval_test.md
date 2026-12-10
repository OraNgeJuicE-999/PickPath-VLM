Split `test`. Pick on predicted futures, graded on true futures.

| Arm | multi: collision | multi: ep | multi: STOP | multi: =oracle | drive2: collision | drive2: ep | all: collision | all: ep |
|---|---|---|---|---|---|---|---|---|
| random weights | 0.054 | 0.920 | 0.022 | 0.873 | 0.107 | 0.847 | 0.051 | 0.924 |
| NAVSIM fixed [5,5,2,2] | 0.056 | 0.937 | 0.005 | 0.902 | 0.107 | 0.886 | 0.053 | 0.940 |
| CMA-ES fixed [0.7557, 5.0, 5.0, 5.0] | 0.046 | 0.857 | 0.090 | 0.795 | 0.087 | 0.774 | 0.044 | 0.864 |
| SAC policy | 0.054 | 0.935 | 0.010 | 0.888 | 0.107 | 0.880 | 0.051 | 0.938 |
| weight oracle (hindsight best weights) | 0.037 | 0.960 | 0.010 | 0.917 | 0.067 | 0.924 | 0.035 | 0.962 |
| oracle (true futures) | 0.000 | 0.992 | 0.039 | 1.000 | 0.000 | 0.984 | 0.000 | 0.992 |

multi = >= 2 options, STOP counted (n = 409); drive2 = >= 2 driving options (n = 150); all n = 431.
