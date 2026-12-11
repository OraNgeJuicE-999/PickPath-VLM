# Tier `medium`: difficulty stats

samples: `data/isaac_medium_v0/vlm`

choice_matters = some offered driving option is not in the expert's acceptable set; always_drive_safe = expected safe-pick of a uniformly random driving option; hazard_visible_of_cm = share of choice-matters records whose hazard is visible in the frame (actor hazards: the actor; static: the unsafe path).

## Per split

| split | records | scenes | choice_matters | always_drive_safe | best_stop | best_stop_with_drive_option | only_stop_offered | ge2_driving | hazard_visible_of_cm | hazard_actor_visible_of_actor_hazard | answer_path_hidden | mean_sample_weight |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| train | 3439 | 703 | 0.451 | 0.688 | 0.198 | 0.171 | 0.027 | 0.401 | 0.763 | 0.756 | 0.044 | 2.224 |
| val | 483 | 99 | 0.455 | 0.673 | 0.222 | 0.199 | 0.023 | 0.383 | 0.777 | 0.772 | 0.041 | 2.291 |
| test | 593 | 119 | 0.442 | 0.718 | 0.143 | 0.123 | 0.02 | 0.43 | 0.744 | 0.716 | 0.049 | 2.115 |
| final_test | 363 | 81 | 0.471 | 0.634 | 0.292 | 0.259 | 0.033 | 0.366 | 0.737 | 0.726 | 0.052 | 2.435 |
| **all** | 4878 | 1002 | 0.452 | 0.687 | 0.201 | 0.174 | 0.026 | 0.4 | 0.76 | 0.751 | 0.045 | 2.233 |

## Per category (all splits)

| category | records | scenes | choice_matters | always_drive_safe | best_stop | best_stop_with_drive_option | only_stop_offered | ge2_driving | hazard_visible_of_cm | hazard_actor_visible_of_actor_hazard | answer_path_hidden | mean_sample_weight |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| base | 965 | 207 | 0.324 | 0.795 | 0.107 | 0.088 | 0.019 | 0.355 | 0.709 | 0.665 | 0.044 | 1.811 |
| close_pedestrian | 400 | 112 | 0.555 | 0.638 | 0.203 | 0.17 | 0.033 | 0.41 | 0.847 | 0.844 | 0.04 | 2.426 |
| cluttered_corridor | 383 | 56 | 0.642 | 0.638 | 0.078 | 0.068 | 0.01 | 0.773 | 0.545 | 0.488 | 0.047 | 2.413 |
| dead_end | 397 | 68 | 0.708 | 0.387 | 0.592 | 0.521 | 0.071 | 0.481 | 0.801 | 0.815 | 0.078 | 3.406 |
| double_box_gate | 344 | 71 | 0.474 | 0.696 | 0.174 | 0.125 | 0.049 | 0.488 | 0.865 | 0.857 | 0.035 | 2.161 |
| group | 471 | 96 | 0.289 | 0.816 | 0.106 | 0.081 | 0.025 | 0.257 | 0.779 | 0.767 | 0.032 | 1.72 |
| head_on | 492 | 112 | 0.337 | 0.794 | 0.096 | 0.073 | 0.022 | 0.354 | 0.88 | 0.879 | 0.039 | 1.804 |
| multi_crossing | 346 | 68 | 0.604 | 0.436 | 0.552 | 0.523 | 0.029 | 0.231 | 0.67 | 0.67 | 0.072 | 3.233 |
| occluded_emergence | 333 | 68 | 0.456 | 0.673 | 0.198 | 0.198 | 0.0 | 0.333 | 0.855 | 0.852 | 0.036 | 2.309 |
| overtake_or_follow | 430 | 76 | 0.342 | 0.811 | 0.06 | 0.04 | 0.021 | 0.472 | 0.803 | 0.786 | 0.047 | 1.747 |
| stop_in_path | 317 | 68 | 0.533 | 0.601 | 0.284 | 0.265 | 0.019 | 0.319 | 0.746 | 0.744 | 0.035 | 2.582 |
