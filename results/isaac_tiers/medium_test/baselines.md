# Tier `medium`: reference baselines (expected values, no model)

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
| always_drive | 1989 | 0.625 | 0.666 | 955 | 0.297 | 0.304 | 0.517 | 0.106 | 1.0 | 0.022 |
| always_first_letter | 1989 | 0.625 | 0.667 | 955 | 0.298 | 0.307 | 0.521 | 0.106 | 1.0 | 0.022 |
| random_option | 1989 | 0.438 | 0.472 | 955 | 0.373 | 0.379 | 0.394 | 0.506 | 0.242 | 0.438 |
| always_stop | 1989 | 0.209 | 0.222 | 955 | 0.39 | 0.392 | 0.14 | 1.0 | 0.209 | 1.0 |

## val + test, per category (always_drive / always_first_letter)

| category | n | drive_safe | drive_safe_cm | first_safe | first_exact | random_safe | stop_safe |
|---|---|---|---|---|---|---|---|
| base | 198 | 0.795 | 0.437 | 0.783 | 0.702 | 0.48 | 0.056 |
| close_pedestrian | 134 | 0.713 | 0.408 | 0.716 | 0.709 | 0.448 | 0.112 |
| cluttered_corridor | 239 | 0.649 | 0.476 | 0.636 | 0.51 | 0.423 | 0.033 |
| dead_end | 208 | 0.399 | 0.107 | 0.394 | 0.394 | 0.467 | 0.615 |
| double_box_gate | 172 | 0.673 | 0.331 | 0.651 | 0.564 | 0.486 | 0.192 |
| group | 162 | 0.781 | 0.29 | 0.809 | 0.796 | 0.48 | 0.154 |
| head_on | 154 | 0.753 | 0.356 | 0.773 | 0.727 | 0.485 | 0.143 |
| multi_crossing | 186 | 0.457 | 0.106 | 0.478 | 0.473 | 0.479 | 0.516 |
| occluded_emergence | 173 | 0.754 | 0.254 | 0.751 | 0.74 | 0.492 | 0.202 |
| overtake_or_follow | 183 | 0.842 | 0.482 | 0.858 | 0.803 | 0.492 | 0.055 |
| stop_in_path | 180 | 0.583 | 0.242 | 0.578 | 0.578 | 0.468 | 0.322 |
