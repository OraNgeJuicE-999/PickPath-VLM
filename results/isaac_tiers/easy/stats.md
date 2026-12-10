# Tier `easy`: difficulty stats

samples: `data/isaac_v0/vlm`

choice_matters = some offered driving option is not in the expert's acceptable set; always_drive_safe = expected safe-pick of a uniformly random driving option; hazard_visible_of_cm = share of choice-matters records whose hazard is visible in the frame (actor hazards: the actor; static: the unsafe path).

## Per split

| split | records | scenes | choice_matters | always_drive_safe | best_stop | best_stop_with_drive_option | only_stop_offered | ge2_driving | hazard_visible_of_cm | hazard_actor_visible_of_actor_hazard | answer_path_hidden | mean_sample_weight |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| train | 9468 | 1299 | 0.196 | 0.881 | 0.087 | 0.041 | 0.046 | 0.31 | 0.67 | 0.597 | 0.051 | 1.441 |
| val | 1362 | 183 | 0.213 | 0.876 | 0.07 | 0.034 | 0.037 | 0.339 | 0.71 | 0.623 | 0.046 | 1.466 |
| test | 1179 | 162 | 0.165 | 0.903 | 0.075 | 0.032 | 0.042 | 0.286 | 0.722 | 0.639 | 0.053 | 1.362 |
| final_test | 1207 | 165 | 0.205 | 0.878 | 0.067 | 0.04 | 0.027 | 0.311 | 0.71 | 0.62 | 0.049 | 1.47 |
| **all** | 13216 | 1809 | 0.196 | 0.883 | 0.083 | 0.04 | 0.043 | 0.311 | 0.682 | 0.605 | 0.051 | 1.439 |

## Per category (all splits)

| category | records | scenes | choice_matters | always_drive_safe | best_stop | best_stop_with_drive_option | only_stop_offered | ge2_driving | hazard_visible_of_cm | hazard_actor_visible_of_actor_hazard | answer_path_hidden | mean_sample_weight |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| base | 13216 | 1809 | 0.196 | 0.883 | 0.083 | 0.04 | 0.043 | 0.311 | 0.682 | 0.605 | 0.051 | 1.439 |
