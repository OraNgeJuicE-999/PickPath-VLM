# Test results

Run: 2026-11-27 12:42  ·  **102 passed, 6 skipped**  ·  regenerate with `PYTHONPATH=. python3 scripts/run_tests_report.py`

Full output: [pytest_report.txt](pytest_report.txt)

| File | Test | Result | Note | Picture |
|---|---|---|---|---|
| `test_candidates.py` | `test_block_center_gives_left_right_stop` | ✅ pass |  | [view](test_block_center_gives_left_right_stop.png) |
| `test_candidates.py` | `test_never_returns_colliding_candidate[box]` | ✅ pass |  |  |
| `test_candidates.py` | `test_never_returns_colliding_candidate[two_boxes]` | ✅ pass |  | [view](test_never_returns_colliding_candidate_two_boxes.png) |
| `test_candidates.py` | `test_never_returns_colliding_candidate[oncoming_left]` | ✅ pass |  |  |
| `test_candidates.py` | `test_never_returns_colliding_candidate[oncoming_right]` | ✅ pass |  |  |
| `test_candidates.py` | `test_never_returns_colliding_candidate[crossing]` | ✅ pass |  |  |
| `test_candidates.py` | `test_always_includes_stop_even_if_planning_fails` | ✅ pass |  |  |
| `test_candidates.py` | `test_no_padding_on_an_empty_road` | ✅ pass |  |  |
| `test_candidates.py` | `test_respects_max_candidates` | ✅ pass |  |  |
| `test_candidates.py` | `test_fake_walls_do_not_change_the_real_map` | ✅ pass |  |  |
| `test_candidates.py` | `test_oncoming_actor_gives_both_sides` | ✅ pass |  | [view](test_oncoming_actor_gives_both_sides.png) |
| `test_candidates.py` | `test_actor_straight_ahead_is_a_timing_decision_not_a_side` | ✅ pass |  | [view](test_actor_straight_ahead_is_a_timing_decision_not_a_side.png) |
| `test_candidates.py` | `test_stop_candidate_brakes_to_zero` | ✅ pass |  |  |
| `test_candidates.py` | `test_dedup_removes_near_duplicates` | ✅ pass |  |  |
| `test_candidates.py` | `test_find_obstacles_skips_edge_walls` | ✅ pass |  |  |
| `test_candidates.py` | `test_side_of[pt0-left]` | ✅ pass |  |  |
| `test_candidates.py` | `test_side_of[pt1-right]` | ✅ pass |  |  |
| `test_candidates.py` | `test_side_of[pt2-None]` | ✅ pass |  |  |
| `test_candidates.py` | `test_validator_accepts_a_planned_path_and_fills_metrics` | ✅ pass |  |  |
| `test_candidates.py` | `test_validator_does_not_modify_its_input` | ✅ pass |  |  |
| `test_candidates.py` | `test_validator_rejects_wall_hit` | ✅ pass |  |  |
| `test_candidates.py` | `test_validator_rejects_actor_hit` | ✅ pass |  |  |
| `test_candidates.py` | `test_validator_rejects_too_sharp_turn` | ✅ pass |  |  |
| `test_candidates.py` | `test_validator_rejects_teleport_and_time_going_back` | ✅ pass |  |  |
| `test_candidates.py` | `test_validator_rejects_overspeed` | ✅ pass |  |  |
| `test_candidates.py` | `test_validator_progress_rule_skips_stop` | ✅ pass |  |  |
| `test_candidates.py` | `test_fixed_width_wall_can_be_sneaked_around` | ✅ pass |  |  |
| `test_candidates.py` | `test_wide_berth_adds_a_same_side_path_with_more_room` | ✅ pass |  |  |
| `test_candidates.py` | `test_ids_randomized_per_render` | ⏭️ skip | M3b: display IDs (vlm/rendering.py) |  |
| `test_control.py` | `test_tracks_a_planned_path_closely` | ✅ pass |  |  |
| `test_control.py` | `test_respects_waits_and_accel_limit` | ✅ pass |  |  |
| `test_control.py` | `test_empty_trajectory_is_a_stop` | ✅ pass |  |  |
| `test_control.py` | `test_monitor_brakes_for_an_actor_ahead_but_not_far_away` | ✅ pass |  |  |
| `test_control.py` | `test_monitor_brakes_for_a_wall_ahead` | ✅ pass |  |  |
| `test_control.py` | `test_closed_loop_planner_reaches_the_goal` | ✅ pass |  |  |
| `test_control.py` | `test_closed_loop_invalid_output_falls_back_to_stop` | ✅ pass |  |  |
| `test_control.py` | `test_local_grid_from_pointcloud` | ✅ pass |  |  |
| `test_data_pipeline.py` | `test_scenes_are_reproducible_and_hash_stable` | ✅ pass |  |  |
| `test_data_pipeline.py` | `test_levels_add_one_factor_at_a_time` | ✅ pass |  |  |
| `test_data_pipeline.py` | `test_actor_trajectory_follows_its_script` | ✅ pass |  |  |
| `test_data_pipeline.py` | `test_grid_has_road_walls_and_boxes` | ✅ pass |  |  |
| `test_data_pipeline.py` | `test_observation_has_no_future_and_privileged_has_it` | ✅ pass |  |  |
| `test_data_pipeline.py` | `test_execute_moves_the_ego_along_the_candidate` | ✅ pass |  |  |
| `test_data_pipeline.py` | `test_collision_counts_only_when_the_ego_moves` | ✅ pass |  |  |
| `test_data_pipeline.py` | `test_candidate_roundtrip` | ✅ pass |  |  |
| `test_data_pipeline.py` | `test_collect_writes_matching_records_and_privileged` | ✅ pass |  |  |
| `test_data_pipeline.py` | `test_records_hold_no_privileged_data` | ✅ pass |  |  |
| `test_data_pipeline.py` | `test_should_record_prefers_hard_decisions` | ✅ pass |  |  |
| `test_data_pipeline.py` | `test_label_writes_one_label_per_record` | ✅ pass |  |  |
| `test_data_pipeline.py` | `test_label_rejects_unknown_uids_and_keeps_old_labels` | ✅ pass |  |  |
| `test_data_pipeline.py` | `test_split_by_scene_and_deterministic` | ✅ pass |  |  |
| `test_data_pipeline.py` | `test_final_test_stays_frozen` | ✅ pass |  |  |
| `test_data_pipeline.py` | `test_leakage_check_catches_copied_parameters` | ✅ pass |  |  |
| `test_eval.py` | `test_exact_vs_acceptable_and_hard_easy_split` | ✅ pass |  |  |
| `test_eval.py` | `test_invalid_output_falls_back_to_stop` | ✅ pass |  |  |
| `test_eval.py` | `test_collision_pick_uses_the_true_future` | ✅ pass |  |  |
| `test_eval.py` | `test_latency_and_empty_parts` | ✅ pass |  |  |
| `test_eval.py` | `test_closed_loop_metrics` | ✅ pass |  |  |
| `test_eval.py` | `test_planner_selector_matches_a_planner_expert` | ✅ pass |  |  |
| `test_eval.py` | `test_stop_selector_scores_zero_and_rows_are_saved` | ✅ pass |  |  |
| `test_eval.py` | `test_crashing_or_unknown_uid_selector_counts_as_invalid` | ✅ pass |  |  |
| `test_eval.py` | `test_selector_sees_no_privileged_data` | ✅ pass |  |  |
| `test_hybrid_st_astar.py` | `test_static_empty_arena_reaches_goal` | ✅ pass |  | [view](test_static_empty_arena_reaches_goal.png) |
| `test_hybrid_st_astar.py` | `test_static_respects_turning_radius` | ✅ pass |  | [view](test_static_respects_turning_radius.png) |
| `test_hybrid_st_astar.py` | `test_static_single_block_avoids` | ✅ pass |  | [view](test_static_single_block_avoids.png) |
| `test_hybrid_st_astar.py` | `test_static_unreachable_fails_cleanly` | ✅ pass |  | [view](test_static_unreachable_fails_cleanly.png) |
| `test_hybrid_st_astar.py` | `test_static_start_in_collision` | ✅ pass |  | [view](test_static_start_in_collision.png) |
| `test_hybrid_st_astar.py` | `test_time_monotonic` | ✅ pass |  | [view](test_time_monotonic.png) |
| `test_hybrid_st_astar.py` | `test_wait_primitive_keeps_pose` | ✅ pass |  |  |
| `test_hybrid_st_astar.py` | `test_dynamic_crossing_actor_yields` | ✅ pass |  | [view](test_dynamic_crossing_actor_yields.png) |
| `test_hybrid_st_astar.py` | `test_dynamic_oncoming_passes_free_side[left]` | ✅ pass |  | [view](test_dynamic_oncoming_passes_free_side_left.png) |
| `test_hybrid_st_astar.py` | `test_dynamic_oncoming_passes_free_side[right]` | ✅ pass |  | [view](test_dynamic_oncoming_passes_free_side_right.png) |
| `test_hybrid_st_astar.py` | `test_analytic_shot_ends_search_early_and_is_valid` | ✅ pass |  |  |
| `test_hybrid_st_astar.py` | `test_speed_profile_stops_at_the_end_and_respects_limits` | ✅ pass |  |  |
| `test_hybrid_st_astar.py` | `test_smoothing_straightens_a_zigzag_but_never_hits_walls` | ✅ pass |  |  |
| `test_vlm_pipeline.py` | `test_parse_accepts_reasonable_answers[B-B]` | ✅ pass |  |  |
| `test_vlm_pipeline.py` | `test_parse_accepts_reasonable_answers[**b**-B]` | ✅ pass |  |  |
| `test_vlm_pipeline.py` | `test_parse_never_raises[]` | ✅ pass |  |  |
| `test_vlm_pipeline.py` | `test_parse_never_raises[None]` | ✅ pass |  |  |
| `test_vlm_pipeline.py` | `test_parse_never_raises[Z]` | ✅ pass |  |  |
| `test_vlm_pipeline.py` | `test_parse_never_raises[\x00\xff]` | ✅ pass |  |  |
| `test_vlm_pipeline.py` | `test_parse_with_no_valid_ids_and_reason_extraction` | ✅ pass |  |  |
| `test_vlm_pipeline.py` | `test_vlm_selector_maps_display_id_back_to_uid` | ✅ pass |  |  |
| `test_vlm_pipeline.py` | `test_vlm_selector_invalid_output_is_none` | ✅ pass |  |  |
| `test_vlm_pipeline.py` | `test_vlm_selector_score_options_and_timeout` | ✅ pass |  |  |
| `test_vlm_pipeline.py` | `test_vlm_selector_reads_the_reason_in_e4_mode` | ✅ pass |  |  |
| `test_vlm_pipeline.py` | `test_geometric_selector_picks_highest_score_among_valid` | ✅ pass |  |  |
| `test_vlm_pipeline.py` | `test_prompt_has_no_privileged_fields` | ⏭️ skip | M3b/M4: VLM pipeline |  |
| `test_vlm_pipeline.py` | `test_target_text_formats` | ⏭️ skip | M3b/M4: VLM pipeline |  |
| `test_vlm_pipeline.py` | `test_assign_ids_randomized_and_complete` | ⏭️ skip | M3b/M4: VLM pipeline |  |
| `test_vlm_pipeline.py` | `test_labels_mask_everything_but_answer` | ⏭️ skip | M3b/M4: VLM pipeline |  |
| `test_vlm_pipeline.py` | `test_collate_multi_image_batch` | ⏭️ skip | M3b/M4: VLM pipeline |  |
| `test_vlm_pipeline.py` | `test_split_has_no_scene_overlap` | ✅ pass |  |  |

Skipped tests are not written yet: `test_ids_randomized_per_render` waits for M3b,
`test_vlm_pipeline.py` for M3b/M4. `test_wait_primitive_keeps_pose` has no picture (it tests one move, not a path).

Dynamic pictures: the path and the actors are coloured by **time**, so the same colour means the same moment. Right panel: real body-to-body gap over time (red line = contact), WAIT periods shaded grey.

Candidate pictures: every option `generate_candidates` returns, drawn on the real map (STOP = thick red stub).

## Pictures

### `test_static_empty_arena_reaches_goal`

![test_static_empty_arena_reaches_goal](test_static_empty_arena_reaches_goal.png)

### `test_static_respects_turning_radius`

![test_static_respects_turning_radius](test_static_respects_turning_radius.png)

### `test_static_single_block_avoids`

![test_static_single_block_avoids](test_static_single_block_avoids.png)

### `test_static_unreachable_fails_cleanly`

![test_static_unreachable_fails_cleanly](test_static_unreachable_fails_cleanly.png)

### `test_static_start_in_collision`

![test_static_start_in_collision](test_static_start_in_collision.png)

### `test_time_monotonic`

![test_time_monotonic](test_time_monotonic.png)

### `test_dynamic_crossing_actor_yields`

![test_dynamic_crossing_actor_yields](test_dynamic_crossing_actor_yields.png)

### `test_dynamic_oncoming_passes_free_side[left]`

![test_dynamic_oncoming_passes_free_side[left]](test_dynamic_oncoming_passes_free_side_left.png)

### `test_dynamic_oncoming_passes_free_side[right]`

![test_dynamic_oncoming_passes_free_side[right]](test_dynamic_oncoming_passes_free_side_right.png)

### `test_block_center_gives_left_right_stop`

![test_block_center_gives_left_right_stop](test_block_center_gives_left_right_stop.png)

### `test_never_returns_colliding_candidate[two_boxes]`

![test_never_returns_colliding_candidate[two_boxes]](test_never_returns_colliding_candidate_two_boxes.png)

### `test_oncoming_actor_gives_both_sides`

![test_oncoming_actor_gives_both_sides](test_oncoming_actor_gives_both_sides.png)

### `test_actor_straight_ahead_is_a_timing_decision_not_a_side`

![test_actor_straight_ahead_is_a_timing_decision_not_a_side](test_actor_straight_ahead_is_a_timing_decision_not_a_side.png)
