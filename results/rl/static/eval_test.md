Split `test`. Pick on predicted futures, graded on true futures.

| Arm | multi: collision | multi: ep | multi: STOP | multi: =oracle | drive2: collision | drive2: ep | all: collision | all: ep |
|---|---|---|---|---|---|---|---|---|
| random weights | 0.000 | 1.000 | 0.000 | 1.000 | 0.000 | 1.000 | 0.000 | 1.000 |
| NAVSIM fixed [5,5,2,2] | 0.000 | 1.000 | 0.000 | 1.000 | 0.000 | 1.000 | 0.000 | 1.000 |
| CMA-ES fixed [5.0, 5.0, 2.0, 2.0] | 0.000 | 1.000 | 0.000 | 1.000 | 0.000 | 1.000 | 0.000 | 1.000 |
| weight oracle (hindsight best weights) | 0.000 | 1.000 | 0.000 | 1.000 | 0.000 | 1.000 | 0.000 | 1.000 |
| oracle (true futures) | 0.000 | 1.000 | 0.000 | 1.000 | 0.000 | 1.000 | 0.000 | 1.000 |

multi = >= 2 options, STOP counted (n = 256); drive2 = >= 2 driving options (n = 148); all n = 262.
