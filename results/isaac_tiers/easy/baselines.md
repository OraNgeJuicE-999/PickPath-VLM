# Tier `easy`: reference baselines (expected values, no model)

exact = picks the expert's best; safe = pick in the acceptable set; *_cm = on choice-matters records; safe_2drv = records with >= 2 driving options; STOP recall / precision / pick rate.

## val

| baseline | n | exact | safe | n_cm | exact_cm | safe_cm | safe_2drv | stop_recall | stop_precision | stop_pick |
|---|---|---|---|---|---|---|---|---|---|---|
| always_drive | 1362 | 0.799 | 0.876 | 290 | 0.418 | 0.419 | 0.709 | 0.521 | 1.0 | 0.037 |
| always_first_letter | 1362 | 0.793 | 0.874 | 290 | 0.407 | 0.407 | 0.701 | 0.521 | 1.0 | 0.037 |
| random_option | 1362 | 0.461 | 0.528 | 290 | 0.351 | 0.352 | 0.483 | 0.74 | 0.113 | 0.461 |
| always_stop | 1362 | 0.07 | 0.101 | 290 | 0.159 | 0.159 | 0.026 | 1.0 | 0.07 | 1.0 |

## test

| baseline | n | exact | safe | n_cm | exact_cm | safe_cm | safe_2drv | stop_recall | stop_precision | stop_pick |
|---|---|---|---|---|---|---|---|---|---|---|
| always_drive | 1179 | 0.821 | 0.903 | 194 | 0.382 | 0.41 | 0.761 | 0.568 | 1.0 | 0.042 |
| always_first_letter | 1179 | 0.822 | 0.898 | 194 | 0.361 | 0.381 | 0.745 | 0.568 | 1.0 | 0.042 |
| random_option | 1179 | 0.471 | 0.542 | 194 | 0.353 | 0.373 | 0.518 | 0.777 | 0.123 | 0.471 |
| always_stop | 1179 | 0.075 | 0.106 | 194 | 0.196 | 0.196 | 0.012 | 1.0 | 0.075 | 1.0 |

## val + test, per category (always_drive / always_first_letter)

| category | n | drive_safe | drive_safe_cm | first_safe | first_exact | random_safe | stop_safe |
|---|---|---|---|---|---|---|---|
| base | 2541 | 0.889 | 0.415 | 0.885 | 0.806 | 0.535 | 0.104 |
