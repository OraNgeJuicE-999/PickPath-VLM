# Tier `medium`: reference baselines (expected values, no model)

exact = picks the expert's best; safe = pick in the acceptable set; *_cm = on choice-matters records; safe_2drv = records with >= 2 driving options; STOP recall / precision / pick rate.

## val

| baseline | n | exact | safe | n_cm | exact_cm | safe_cm | safe_2drv | stop_recall | stop_precision | stop_pick |
|---|---|---|---|---|---|---|---|---|---|---|
| always_drive | 483 | 0.634 | 0.673 | 220 | 0.278 | 0.283 | 0.531 | 0.103 | 1.0 | 0.023 |
| always_first_letter | 483 | 0.621 | 0.663 | 220 | 0.259 | 0.259 | 0.503 | 0.103 | 1.0 | 0.023 |
| random_option | 483 | 0.447 | 0.479 | 220 | 0.385 | 0.389 | 0.4 | 0.512 | 0.254 | 0.447 |
| always_stop | 483 | 0.222 | 0.234 | 220 | 0.436 | 0.436 | 0.135 | 1.0 | 0.222 | 1.0 |

## test

| baseline | n | exact | safe | n_cm | exact_cm | safe_cm | safe_2drv | stop_recall | stop_precision | stop_pick |
|---|---|---|---|---|---|---|---|---|---|---|
| always_drive | 593 | 0.671 | 0.718 | 262 | 0.358 | 0.363 | 0.565 | 0.141 | 1.0 | 0.02 |
| always_first_letter | 593 | 0.68 | 0.715 | 262 | 0.355 | 0.355 | 0.557 | 0.141 | 1.0 | 0.02 |
| random_option | 593 | 0.437 | 0.478 | 262 | 0.365 | 0.369 | 0.398 | 0.541 | 0.178 | 0.437 |
| always_stop | 593 | 0.143 | 0.164 | 262 | 0.271 | 0.271 | 0.059 | 1.0 | 0.143 | 1.0 |

## val + test, per category (always_drive / always_first_letter)

| category | n | drive_safe | drive_safe_cm | first_safe | first_exact | random_safe | stop_safe |
|---|---|---|---|---|---|---|---|
| base | 197 | 0.788 | 0.349 | 0.792 | 0.772 | 0.483 | 0.122 |
| close_pedestrian | 69 | 0.659 | 0.365 | 0.681 | 0.667 | 0.454 | 0.174 |
| cluttered_corridor | 98 | 0.626 | 0.444 | 0.592 | 0.48 | 0.436 | 0.092 |
| dead_end | 73 | 0.39 | 0.127 | 0.37 | 0.37 | 0.495 | 0.644 |
| double_box_gate | 74 | 0.802 | 0.389 | 0.784 | 0.676 | 0.539 | 0.149 |
| group | 117 | 0.799 | 0.347 | 0.803 | 0.769 | 0.49 | 0.128 |
| head_on | 127 | 0.777 | 0.41 | 0.787 | 0.748 | 0.471 | 0.087 |
| multi_crossing | 59 | 0.432 | 0.069 | 0.441 | 0.441 | 0.472 | 0.542 |
| occluded_emergence | 69 | 0.739 | 0.379 | 0.725 | 0.71 | 0.459 | 0.13 |
| overtake_or_follow | 100 | 0.79 | 0.417 | 0.78 | 0.71 | 0.498 | 0.13 |
| stop_in_path | 93 | 0.575 | 0.282 | 0.538 | 0.538 | 0.464 | 0.29 |
