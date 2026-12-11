# Tier `hard`: difficulty stats

samples: `data/isaac_hard_test/vlm`

choice_matters = some offered driving option is not in the expert's acceptable set; always_drive_safe = expected safe-pick of a uniformly random driving option; hazard_visible_of_cm = share of choice-matters records whose hazard is visible in the frame (actor hazards: the actor; static: the unsafe path).

## Per split

| split | records | scenes | choice_matters | always_drive_safe | best_stop | best_stop_with_drive_option | only_stop_offered | ge2_driving | hazard_visible_of_cm | hazard_actor_visible_of_actor_hazard | answer_path_hidden | mean_sample_weight |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| train | 0 |  |  |  |  |  |  |  |  |  |  |  |
| val | 0 |  |  |  |  |  |  |  |  |  |  |  |
| test | 1209 | 375 | 0.853 | 0.441 | 0.27 | 0.256 | 0.014 | 0.696 | 0.775 | 0.769 | 0.033 | 3.208 |
| final_test | 0 |  |  |  |  |  |  |  |  |  |  |  |
| **all** | 1209 | 375 | 0.853 | 0.441 | 0.27 | 0.256 | 0.014 | 0.696 | 0.775 | 0.769 | 0.033 | 3.208 |

## Per category (all splits)

| category | records | scenes | choice_matters | always_drive_safe | best_stop | best_stop_with_drive_option | only_stop_offered | ge2_driving | hazard_visible_of_cm | hazard_actor_visible_of_actor_hazard | answer_path_hidden | mean_sample_weight |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| close_pedestrian | 69 | 31 | 0.783 | 0.565 | 0.116 | 0.087 | 0.029 | 0.71 | 0.759 | 0.759 | 0.043 | 2.717 |
| cluttered_corridor | 195 | 40 | 0.913 | 0.511 | 0.067 | 0.046 | 0.021 | 0.923 | 0.517 | 0.478 | 0.031 | 2.903 |
| dead_end | 141 | 40 | 0.915 | 0.163 | 0.766 | 0.759 | 0.007 | 0.574 | 0.876 | 0.876 | 0.078 | 4.342 |
| double_box_gate | 129 | 40 | 0.845 | 0.455 | 0.24 | 0.217 | 0.023 | 0.628 | 0.908 | 0.906 | 0.031 | 3.107 |
| group | 88 | 38 | 0.83 | 0.494 | 0.182 | 0.182 | 0.0 | 0.739 | 0.781 | 0.778 | 0.034 | 3.023 |
| head_on | 88 | 38 | 0.67 | 0.597 | 0.17 | 0.136 | 0.034 | 0.58 | 0.915 | 0.914 | 0.011 | 2.588 |
| multi_crossing | 104 | 36 | 0.856 | 0.292 | 0.567 | 0.558 | 0.01 | 0.433 | 0.764 | 0.764 | 0.019 | 3.82 |
| occluded_emergence | 146 | 38 | 0.904 | 0.414 | 0.274 | 0.267 | 0.007 | 0.726 | 0.909 | 0.903 | 0.007 | 3.337 |
| overtake_or_follow | 127 | 37 | 0.803 | 0.542 | 0.102 | 0.094 | 0.008 | 0.764 | 0.755 | 0.745 | 0.039 | 2.789 |
| stop_in_path | 122 | 37 | 0.869 | 0.471 | 0.197 | 0.189 | 0.008 | 0.713 | 0.736 | 0.731 | 0.033 | 3.109 |
