# Tier `medium`: difficulty stats

samples: `data/isaac_medium_test/vlm`

choice_matters = some offered driving option is not in the expert's acceptable set; always_drive_safe = expected safe-pick of a uniformly random driving option; hazard_visible_of_cm = share of choice-matters records whose hazard is visible in the frame (actor hazards: the actor; static: the unsafe path).

## Per split

| split | records | scenes | choice_matters | always_drive_safe | best_stop | best_stop_with_drive_option | only_stop_offered | ge2_driving | hazard_visible_of_cm | hazard_actor_visible_of_actor_hazard | answer_path_hidden | mean_sample_weight |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| train | 0 |  |  |  |  |  |  |  |  |  |  |  |
| val | 0 |  |  |  |  |  |  |  |  |  |  |  |
| test | 1989 | 400 | 0.48 | 0.666 | 0.209 | 0.187 | 0.022 | 0.427 | 0.721 | 0.707 | 0.042 | 2.318 |
| final_test | 0 |  |  |  |  |  |  |  |  |  |  |  |
| **all** | 1989 | 400 | 0.48 | 0.666 | 0.209 | 0.187 | 0.022 | 0.427 | 0.721 | 0.707 | 0.042 | 2.318 |

## Per category (all splits)

| category | records | scenes | choice_matters | always_drive_safe | best_stop | best_stop_with_drive_option | only_stop_offered | ge2_driving | hazard_visible_of_cm | hazard_actor_visible_of_actor_hazard | answer_path_hidden | mean_sample_weight |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| base | 198 | 40 | 0.364 | 0.795 | 0.051 | 0.045 | 0.005 | 0.52 | 0.625 | 0.534 | 0.02 | 1.814 |
| close_pedestrian | 134 | 36 | 0.485 | 0.713 | 0.097 | 0.09 | 0.007 | 0.41 | 0.846 | 0.844 | 0.03 | 2.144 |
| cluttered_corridor | 239 | 36 | 0.669 | 0.649 | 0.029 | 0.025 | 0.004 | 0.82 | 0.5 | 0.397 | 0.033 | 2.386 |
| dead_end | 208 | 36 | 0.673 | 0.399 | 0.601 | 0.529 | 0.072 | 0.457 | 0.786 | 0.786 | 0.067 | 3.35 |
| double_box_gate | 172 | 36 | 0.488 | 0.673 | 0.18 | 0.157 | 0.023 | 0.488 | 0.881 | 0.875 | 0.041 | 2.273 |
| group | 162 | 36 | 0.309 | 0.781 | 0.148 | 0.13 | 0.019 | 0.241 | 0.82 | 0.812 | 0.031 | 1.863 |
| head_on | 154 | 36 | 0.383 | 0.753 | 0.136 | 0.11 | 0.026 | 0.37 | 0.915 | 0.915 | 0.026 | 1.968 |
| multi_crossing | 186 | 36 | 0.608 | 0.457 | 0.489 | 0.478 | 0.011 | 0.269 | 0.619 | 0.619 | 0.059 | 3.164 |
| occluded_emergence | 173 | 36 | 0.329 | 0.754 | 0.173 | 0.162 | 0.012 | 0.225 | 0.842 | 0.842 | 0.046 | 1.974 |
| overtake_or_follow | 183 | 36 | 0.306 | 0.842 | 0.038 | 0.011 | 0.027 | 0.415 | 0.696 | 0.688 | 0.071 | 1.613 |
| stop_in_path | 180 | 36 | 0.55 | 0.583 | 0.317 | 0.283 | 0.033 | 0.306 | 0.737 | 0.737 | 0.028 | 2.642 |
