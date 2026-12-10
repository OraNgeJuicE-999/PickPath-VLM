# PickPath-VLM: notes for Claude Code

Handoff notes from the previous Claude Code session (last updated 2026-12-10). Read this first,
then `docs/planC.md` (the living plan + results) and `docs/PLAN.md` (original design).

## What the project is
Hybrid Space-Time A* (x, y, yaw, t + WAIT) generates a few candidate paths (+ STOP) ->
a VLM (Qwen2.5-VL-7B-Instruct + LoRA) looks at the front camera image and picks one ->
validator -> pure pursuit. Ego car = Leatherback (`configs/vehicle.yaml`). Data comes from Isaac Sim.
A learned RL weight policy (SAC) over planner sub-scores is a competing baseline.

## How the user wants to work (important)
- **Learning mode.** The user writes the code themselves from walkthroughs; Claude explains and reviews.
  Fix or write code only when the user asks ("fix it for me", "build it for me").
- Explanations: purpose first, then numbered steps with a short why. Hints and fill-in-the-blank
  skeletons, not full solutions. Keep it simple; the user often asks for simpler wording.
- **Never delete or reword the user's own code comments** when editing their files.
- When calling something done, list what is skipped or deferred.
- After editing a file, remind the user to reload it (their editor has overwritten edits before).
- Review code by running it and explain bugs concretely.
- Commit or push only when asked. This repo is PUBLIC: no personal or workplace details in it.

## Ownership
- User writes: scorer, prompts, rendering, scene-generation logic, VLM backbone, LoRA, dataset,
  training loop, loss.
- Claude wrote the plumbing: parser, selectors, control, closed loop, local grid, Isaac bridge,
  data pipeline scripts, RL tables/baselines/eval, tests.

## Environment
- Conda env `pickpath` (Python 3.12, torch cu128, transformers 5.x, gymnasium, SB3, cma).
  No environment.yml yet (todo).
- Run tests with `PYTHONPATH=. PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest tests`
  (the plugin flag avoids ROS packages on PYTHONPATH breaking pytest).
- transformers 5.x: use `dtype=` (not `torch_dtype`), `AutoProcessor`,
  `Qwen2_5_VLForConditionalGeneration`.
- GPU on the old machine: 24 GB. Qwen bf16 needs ~16 GB, so it cannot run while Isaac collection runs.
- Isaac collection: `scripts/launch_isaac_parts.sh <config> <tier> <n> <seed0> <seedstep> <parts...>`
  (headless Isaac per part; start parts one at a time). Isaac Sim python at `~/isaac_sim/bin/python3.12`.

## Status (2026-12-10)
**VLM code (user writing):**
- `vlm/backbone/base.py` done (BackboneConfig, ChatTurn, VLMBackbone ABC).
- `vlm/prompts.py` done: P8 SYSTEM_PROMPT / USER_TEMPLATE / FORMAT_SENTENCES (from
  `docs/prompt_design.md`), `_goal_relative`, `build_turns`, `target_text`.
- `vlm/backbone/qwen_vl.py` in progress. `load()` done; `generate()` written but has 2 typos the user
  was told about: `"roles"` -> `"role"` in `_message_and_images`, `batch_decodes` -> `batch_decode`.
  Not tested on GPU yet. Still to write: `score_options`, `build_inputs` (labels -100 except the
  answer tokens), `trainable_model`; LoRA loading waits for `lora.py`.
- Next after that: `lora.py`, `dataset.py` (use `meta.sample_weight`), `train_lora.py` (user writes).
- Claude todo: selector update (drop BEV input, pass goal pixel, optional PIVOT voting).

**Decisions made by the user:**
- VLM input is CAMERA-ONLY (no BEV image; the user considers it cheating). No multi-frame history
  for now (recorded limitation: ~half of STOP labels have no hazard visible in one frame).
- Labels come from hindsight with true futures, not from RL.
- RL policy to use: SAC run 5 (`runs/sac_c1_v1_sb_n64_pred_li25/best.zip`, in git) + 3-STOP limit;
  default in `configs/rl.yaml` `closed_loop:`. Results in planC 4.7d.
- The easy dataset is too easy (76 % of records have every driving path safe). So:
  (1) headline VLM metrics = accuracy on the "choice matters" subset + STOP recall, per tier, always
  next to always-drive baselines; (2) oversample via `sample_weight`; (3) separate tiers:
  easy = `data/isaac_v0`, medium = `data/isaac_medium_v0` (seeds 410000+),
  hard = `data/isaac_hard_v0` (seeds 510000+, scenario categories in `vlm_jetracer/sim/scenarios.py`).
- Prompt rules: strict role, no leakage, no predefined pedestrian/obstacle hints in the prompt.

**Datasets (NOT in git, `data/` is ignored; the user keeps them on a drive / cloud):**
- `data/isaac_v0` easy, 13,216 records, split done, VLM jsonl in `data/isaac_v0/vlm/`.
- Hard + medium were being collected overnight 2026-12-10 by `scripts/overnight_tiers.sh`
  (log `logs/overnight_tiers.log`, ends with `ALL DONE`). It merges, labels, splits and builds both.
  Then: check stats in `results/isaac_tiers/<tier>/stats.md`, re-tune `--keep` values if needed
  (re-run only `build_vlm_dataset.py`), and fill the tier tables in planC 4.10b.

**Deferred / open:**
- Score RL and NAVSIM on isaac_v0 for a head-to-head with the VLM (offered, not confirmed).
- Hold-out closed loop: run 5 + limit was worse than NAVSIM at seeds 950000+ (94.5/3.0 vs 97.5/1.0).
- Live goal pixel computation; E4 reason source; box clearance in sub-scores (needs user OK).
- `vehicle.yaml` rear axle 0.16 vs 0.15 used to build tables (no measurable effect).
- `pyproject` lacks scipy; no environment.yml.
