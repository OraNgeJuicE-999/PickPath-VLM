Split `val`. Pick on predicted futures, graded on true futures.

| Arm | multi: collision | multi: ep | multi: STOP | multi: =oracle | drive2: collision | drive2: ep | all: collision | all: ep |
|---|---|---|---|---|---|---|---|---|
| random weights | 0.064 | 0.906 | 0.032 | 0.861 | 0.096 | 0.864 | 0.061 | 0.910 |
| NAVSIM fixed [5,5,2,2] | 0.068 | 0.923 | 0.008 | 0.892 | 0.095 | 0.898 | 0.065 | 0.927 |
| CMA-ES fixed [1.7157, 5.0, 5.0, 0.2756] | 0.055 | 0.865 | 0.085 | 0.814 | 0.078 | 0.813 | 0.054 | 0.871 |
| SAC policy | 0.047 | 0.914 | 0.046 | 0.861 | 0.056 | 0.860 | 0.046 | 0.917 |
| weight oracle (hindsight best weights) | 0.041 | 0.955 | 0.024 | 0.918 | 0.066 | 0.921 | 0.040 | 0.956 |
| weight + STOP oracle (hindsight; ceiling with a STOP bias) | 0.000 | 0.981 | 0.065 | 0.942 | 0.001 | 0.943 | 0.002 | 0.980 |
| oracle (true futures) | 0.001 | 0.989 | 0.054 | 1.000 | 0.001 | 0.990 | 0.003 | 0.988 |

multi = >= 2 options, STOP counted (n = 2259); drive2 = >= 2 driving options (n = 727); all n = 2408.
