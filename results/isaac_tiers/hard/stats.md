# Tier `hard`: difficulty stats

samples: `data/isaac_hard_v0/vlm`

choice_matters = some offered driving option is not in the expert's acceptable set; always_drive_safe = expected safe-pick of a uniformly random driving option; hazard_visible_of_cm = share of choice-matters records whose hazard is visible in the frame (actor hazards: the actor; static: the unsafe path).

## Per split

| split | records | scenes | choice_matters | always_drive_safe | best_stop | best_stop_with_drive_option | only_stop_offered | ge2_driving | hazard_visible_of_cm | hazard_actor_visible_of_actor_hazard | answer_path_hidden | mean_sample_weight |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| train | 2970 | 1025 | 0.812 | 0.469 | 0.258 | 0.248 | 0.01 | 0.668 | 0.78 | 0.772 | 0.035 | 3.111 |
| val | 506 | 160 | 0.804 | 0.503 | 0.206 | 0.182 | 0.024 | 0.713 | 0.796 | 0.785 | 0.043 | 2.955 |
| test | 432 | 149 | 0.803 | 0.485 | 0.236 | 0.225 | 0.012 | 0.685 | 0.752 | 0.751 | 0.035 | 3.047 |
| final_test | 461 | 155 | 0.82 | 0.453 | 0.295 | 0.273 | 0.022 | 0.664 | 0.767 | 0.759 | 0.026 | 3.17 |
| **all** | 4369 | 1489 | 0.811 | 0.473 | 0.254 | 0.241 | 0.013 | 0.675 | 0.778 | 0.77 | 0.035 | 3.093 |

## Per category (all splits)

| category | records | scenes | choice_matters | always_drive_safe | best_stop | best_stop_with_drive_option | only_stop_offered | ge2_driving | hazard_visible_of_cm | hazard_actor_visible_of_actor_hazard | answer_path_hidden | mean_sample_weight |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| close_pedestrian | 458 | 213 | 0.751 | 0.541 | 0.181 | 0.166 | 0.015 | 0.611 | 0.799 | 0.797 | 0.035 | 2.823 |
| cluttered_corridor | 459 | 100 | 0.906 | 0.509 | 0.061 | 0.061 | 0.0 | 0.932 | 0.601 | 0.551 | 0.037 | 2.935 |
| dead_end | 417 | 121 | 0.93 | 0.188 | 0.712 | 0.693 | 0.019 | 0.609 | 0.853 | 0.854 | 0.07 | 4.233 |
| double_box_gate | 482 | 140 | 0.824 | 0.497 | 0.214 | 0.176 | 0.037 | 0.674 | 0.844 | 0.839 | 0.029 | 2.972 |
| group | 460 | 185 | 0.7 | 0.608 | 0.1 | 0.085 | 0.015 | 0.643 | 0.72 | 0.714 | 0.026 | 2.558 |
| head_on | 485 | 235 | 0.715 | 0.585 | 0.12 | 0.115 | 0.004 | 0.616 | 0.876 | 0.878 | 0.027 | 2.659 |
| multi_crossing | 376 | 117 | 0.859 | 0.271 | 0.617 | 0.598 | 0.019 | 0.479 | 0.774 | 0.774 | 0.021 | 3.901 |
| occluded_emergence | 405 | 115 | 0.852 | 0.414 | 0.331 | 0.323 | 0.007 | 0.632 | 0.878 | 0.871 | 0.02 | 3.345 |
| overtake_or_follow | 453 | 146 | 0.766 | 0.587 | 0.051 | 0.049 | 0.002 | 0.839 | 0.764 | 0.727 | 0.042 | 2.627 |
| stop_in_path | 374 | 117 | 0.84 | 0.449 | 0.281 | 0.267 | 0.013 | 0.666 | 0.669 | 0.669 | 0.048 | 3.204 |
