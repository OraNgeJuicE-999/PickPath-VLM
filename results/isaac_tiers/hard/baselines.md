# Tier `hard`: reference baselines (expected values, no model)

exact = picks the expert's best; safe = pick in the acceptable set; *_cm = on choice-matters records; safe_2drv = records with >= 2 driving options; STOP recall / precision / pick rate.

## val

| baseline | n | exact | safe | n_cm | exact_cm | safe_cm | safe_2drv | stop_recall | stop_precision | stop_pick |
|---|---|---|---|---|---|---|---|---|---|---|
| always_drive | 506 | 0.486 | 0.503 | 407 | 0.375 | 0.382 | 0.458 | 0.115 | 1.0 | 0.024 |
| always_first_letter | 506 | 0.494 | 0.51 | 407 | 0.383 | 0.391 | 0.468 | 0.115 | 1.0 | 0.024 |
| random_option | 506 | 0.388 | 0.402 | 407 | 0.35 | 0.355 | 0.341 | 0.502 | 0.266 | 0.388 |
| always_stop | 506 | 0.206 | 0.211 | 407 | 0.224 | 0.224 | 0.097 | 1.0 | 0.206 | 1.0 |

## test

| baseline | n | exact | safe | n_cm | exact_cm | safe_cm | safe_2drv | stop_recall | stop_precision | stop_pick |
|---|---|---|---|---|---|---|---|---|---|---|
| always_drive | 432 | 0.465 | 0.485 | 347 | 0.354 | 0.359 | 0.462 | 0.049 | 1.0 | 0.012 |
| always_first_letter | 432 | 0.481 | 0.502 | 347 | 0.375 | 0.38 | 0.486 | 0.049 | 1.0 | 0.012 |
| random_option | 432 | 0.388 | 0.405 | 347 | 0.359 | 0.364 | 0.347 | 0.47 | 0.286 | 0.388 |
| always_stop | 432 | 0.236 | 0.243 | 347 | 0.277 | 0.277 | 0.111 | 1.0 | 0.236 | 1.0 |

## val + test, per category (always_drive / always_first_letter)

| category | n | drive_safe | drive_safe_cm | first_safe | first_exact | random_safe | stop_safe |
|---|---|---|---|---|---|---|---|
| close_pedestrian | 89 | 0.59 | 0.43 | 0.64 | 0.64 | 0.41 | 0.124 |
| cluttered_corridor | 109 | 0.532 | 0.485 | 0.468 | 0.404 | 0.362 | 0.009 |
| dead_end | 109 | 0.229 | 0.16 | 0.275 | 0.275 | 0.399 | 0.633 |
| double_box_gate | 150 | 0.494 | 0.408 | 0.48 | 0.48 | 0.406 | 0.2 |
| group | 100 | 0.635 | 0.421 | 0.69 | 0.68 | 0.438 | 0.16 |
| head_on | 89 | 0.579 | 0.414 | 0.528 | 0.517 | 0.408 | 0.135 |
| multi_crossing | 56 | 0.286 | 0.149 | 0.25 | 0.25 | 0.414 | 0.589 |
| occluded_emergence | 90 | 0.422 | 0.325 | 0.456 | 0.456 | 0.407 | 0.322 |
| overtake_or_follow | 106 | 0.593 | 0.467 | 0.67 | 0.604 | 0.395 | 0.047 |
| stop_in_path | 40 | 0.562 | 0.435 | 0.575 | 0.55 | 0.408 | 0.15 |
