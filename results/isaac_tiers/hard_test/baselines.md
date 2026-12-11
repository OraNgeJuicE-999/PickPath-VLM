# Tier `hard`: reference baselines (expected values, no model)

exact = picks the expert's best; safe = pick in the acceptable set; *_cm = on choice-matters records; safe_2drv = records with >= 2 driving options; STOP recall / precision / pick rate.

## val

| baseline | n | exact | safe | n_cm | exact_cm | safe_cm | safe_2drv | stop_recall | stop_precision | stop_pick |
|---|---|---|---|---|---|---|---|---|---|---|
| always_drive | 0 |  |  | 0 |  |  |  |  |  |  |
| always_first_letter | 0 |  |  | 0 |  |  |  |  |  |  |
| random_option | 0 |  |  | 0 |  |  |  |  |  |  |
| always_stop | 0 |  |  | 0 |  |  |  |  |  |  |

## test

| baseline | n | exact | safe | n_cm | exact_cm | safe_cm | safe_2drv | stop_recall | stop_precision | stop_pick |
|---|---|---|---|---|---|---|---|---|---|---|
| always_drive | 1209 | 0.43 | 0.441 | 1031 | 0.34 | 0.345 | 0.444 | 0.052 | 1.0 | 0.014 |
| always_first_letter | 1209 | 0.431 | 0.442 | 1031 | 0.343 | 0.345 | 0.444 | 0.052 | 1.0 | 0.014 |
| random_option | 1209 | 0.387 | 0.397 | 1031 | 0.362 | 0.365 | 0.339 | 0.473 | 0.331 | 0.387 |
| always_stop | 1209 | 0.27 | 0.275 | 1031 | 0.301 | 0.301 | 0.122 | 1.0 | 0.27 | 1.0 |

## val + test, per category (always_drive / always_first_letter)

| category | n | drive_safe | drive_safe_cm | first_safe | first_exact | random_safe | stop_safe |
|---|---|---|---|---|---|---|---|
| close_pedestrian | 69 | 0.565 | 0.444 | 0.638 | 0.623 | 0.408 | 0.13 |
| cluttered_corridor | 195 | 0.511 | 0.464 | 0.482 | 0.456 | 0.368 | 0.072 |
| dead_end | 141 | 0.163 | 0.085 | 0.17 | 0.17 | 0.41 | 0.766 |
| double_box_gate | 129 | 0.455 | 0.355 | 0.419 | 0.419 | 0.4 | 0.24 |
| group | 88 | 0.494 | 0.39 | 0.5 | 0.5 | 0.383 | 0.193 |
| head_on | 88 | 0.597 | 0.398 | 0.534 | 0.511 | 0.432 | 0.17 |
| multi_crossing | 104 | 0.292 | 0.172 | 0.337 | 0.337 | 0.437 | 0.577 |
| occluded_emergence | 146 | 0.414 | 0.352 | 0.411 | 0.404 | 0.388 | 0.281 |
| overtake_or_follow | 127 | 0.542 | 0.43 | 0.583 | 0.551 | 0.39 | 0.11 |
| stop_in_path | 122 | 0.471 | 0.392 | 0.475 | 0.475 | 0.391 | 0.197 |
