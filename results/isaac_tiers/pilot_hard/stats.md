# Tier `hard`: difficulty stats

samples: `data/isaac_tier_pilot/hard/vlm`

choice_matters = some offered driving option is not in the expert's acceptable set; always_drive_safe = expected safe-pick of a uniformly random driving option; hazard_visible_of_cm = share of choice-matters records whose hazard is visible in the frame (actor hazards: the actor; static: the unsafe path).

## Per split

| split | records | scenes | choice_matters | always_drive_safe | best_stop | best_stop_with_drive_option | only_stop_offered | ge2_driving | hazard_visible_of_cm | hazard_actor_visible_of_actor_hazard | answer_path_hidden | mean_sample_weight |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| train | 0 |  |  |  |  |  |  |  |  |  |  |  |
| val | 150 | 20 | 0.547 | 0.563 | 0.387 | 0.327 | 0.06 | 0.4 | 0.695 | 0.691 | 0.047 | 2.702 |
| test | 0 |  |  |  |  |  |  |  |  |  |  |  |
| final_test | 0 |  |  |  |  |  |  |  |  |  |  |  |
| **all** | 150 | 20 | 0.547 | 0.563 | 0.387 | 0.327 | 0.06 | 0.4 | 0.695 | 0.691 | 0.047 | 2.702 |

## Per category (all splits)

| category | records | scenes | choice_matters | always_drive_safe | best_stop | best_stop_with_drive_option | only_stop_offered | ge2_driving | hazard_visible_of_cm | hazard_actor_visible_of_actor_hazard | answer_path_hidden | mean_sample_weight |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| close_pedestrian | 6 | 2 | 0.667 | 0.5 | 0.333 | 0.333 | 0.0 | 0.333 | 1.0 | 1.0 | 0.0 | 3.0 |
| cluttered_corridor | 17 | 2 | 0.647 | 0.686 | 0.0 | 0.0 | 0.0 | 0.882 | 0.273 | 0.2 | 0.0 | 2.294 |
| dead_end | 32 | 3 | 0.688 | 0.312 | 0.781 | 0.688 | 0.094 | 0.469 | 1.0 | 1.0 | 0.094 | 3.68 |
| double_box_gate | 17 | 2 | 0.176 | 0.902 | 0.235 | 0.0 | 0.235 | 0.176 | 1.0 | 1.0 | 0.059 | 1.176 |
| group | 12 | 2 | 0.167 | 0.833 | 0.167 | 0.167 | 0.0 | 0.167 | 0.5 | 0.5 | 0.083 | 1.667 |
| head_on | 11 | 2 | 0.182 | 0.909 | 0.0 | 0.0 | 0.0 | 0.182 | 0.5 | 0.5 | 0.091 | 1.364 |
| multi_crossing | 15 | 2 | 0.667 | 0.467 | 0.4 | 0.4 | 0.0 | 0.267 | 0.9 | 0.9 | 0.0 | 3.133 |
| occluded_emergence | 17 | 2 | 1.0 | 0.0 | 1.0 | 1.0 | 0.0 | 0.294 | 0.471 | 0.471 | 0.0 | 5.0 |
| overtake_or_follow | 9 | 1 | 0.556 | 0.722 | 0.0 | 0.0 | 0.0 | 0.667 | 0.6 | 0.6 | 0.0 | 2.111 |
| stop_in_path | 14 | 2 | 0.429 | 0.786 | 0.143 | 0.0 | 0.143 | 0.429 | 0.5 | 0.5 | 0.071 | 1.75 |
