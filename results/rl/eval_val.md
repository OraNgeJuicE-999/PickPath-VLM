Split `val`. Pick on predicted futures, graded on true futures.

| Arm | multi: collision | multi: ep | multi: STOP | multi: =oracle | drive2: collision | drive2: ep | all: collision | all: ep |
|---|---|---|---|---|---|---|---|---|
| random weights | 0.072 | 0.894 | 0.043 | 0.867 | 0.126 | 0.831 | 0.073 | 0.895 |
| NAVSIM fixed [5,5,2,2] | 0.078 | 0.909 | 0.017 | 0.887 | 0.126 | 0.864 | 0.078 | 0.909 |
| CMA-ES fixed [0.7557, 5.0, 5.0, 5.0] | 0.057 | 0.808 | 0.159 | 0.783 | 0.110 | 0.711 | 0.059 | 0.813 |
| SAC policy | 0.076 | 0.899 | 0.031 | 0.872 | 0.120 | 0.856 | 0.076 | 0.899 |
| weight oracle (hindsight best weights) | 0.050 | 0.943 | 0.031 | 0.911 | 0.094 | 0.885 | 0.051 | 0.942 |
| oracle (true futures) | 0.002 | 0.985 | 0.059 | 1.000 | 0.005 | 0.978 | 0.005 | 0.982 |

multi = >= 2 options, STOP counted (n = 540); drive2 = >= 2 driving options (n = 191); all n = 564.
