# Tier `hard`: reference baselines (expected values, no model)

exact = picks the expert's best; safe = pick in the acceptable set; *_cm = on choice-matters records; safe_2drv = records with >= 2 driving options; STOP recall / precision / pick rate.

## val

| baseline | n | exact | safe | n_cm | exact_cm | safe_cm | safe_2drv | stop_recall | stop_precision | stop_pick |
|---|---|---|---|---|---|---|---|---|---|---|
| always_drive | 150 | 0.542 | 0.563 | 82 | 0.193 | 0.201 | 0.358 | 0.155 | 1.0 | 0.06 |
| always_first_letter | 150 | 0.507 | 0.54 | 82 | 0.134 | 0.159 | 0.3 | 0.155 | 1.0 | 0.06 |
| random_option | 150 | 0.461 | 0.479 | 82 | 0.384 | 0.39 | 0.364 | 0.514 | 0.431 | 0.461 |
| always_stop | 150 | 0.387 | 0.393 | 82 | 0.598 | 0.598 | 0.367 | 1.0 | 0.387 | 1.0 |

## test

| baseline | n | exact | safe | n_cm | exact_cm | safe_cm | safe_2drv | stop_recall | stop_precision | stop_pick |
|---|---|---|---|---|---|---|---|---|---|---|
| always_drive | 0 |  |  | 0 |  |  |  |  |  |  |
| always_first_letter | 0 |  |  | 0 |  |  |  |  |  |  |
| random_option | 0 |  |  | 0 |  |  |  |  |  |  |
| always_stop | 0 |  |  | 0 |  |  |  |  |  |  |

## val + test, per category (always_drive / always_first_letter)

| category | n | drive_safe | drive_safe_cm | first_safe | first_exact | random_safe | stop_safe |
|---|---|---|---|---|---|---|---|
| close_pedestrian | 6 | 0.5 | 0.25 | 0.333 | 0.333 | 0.444 | 0.333 |
| cluttered_corridor | 17 | 0.686 | 0.515 | 0.647 | 0.412 | 0.446 | 0.0 |
| dead_end | 32 | 0.312 | 0.0 | 0.312 | 0.312 | 0.469 | 0.781 |
| double_box_gate | 17 | 0.902 | 0.444 | 1.0 | 1.0 | 0.583 | 0.235 |
| group | 12 | 0.833 | 0.0 | 0.833 | 0.833 | 0.472 | 0.167 |
| head_on | 11 | 0.909 | 0.5 | 0.818 | 0.818 | 0.515 | 0.091 |
| multi_crossing | 15 | 0.467 | 0.2 | 0.4 | 0.4 | 0.456 | 0.4 |
| occluded_emergence | 17 | 0.0 | 0.0 | 0.0 | 0.0 | 0.451 | 1.0 |
| overtake_or_follow | 9 | 0.722 | 0.5 | 0.667 | 0.556 | 0.426 | 0.0 |
| stop_in_path | 14 | 0.786 | 0.5 | 0.714 | 0.714 | 0.5 | 0.143 |
