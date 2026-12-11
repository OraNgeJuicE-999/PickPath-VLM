# PickPath-VLM: memory / handoff notes for Claude Code

Handoff notes from the previous Claude Code session (last updated 2026-12-11). Read this first,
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
  Recreate with `conda env create -f environment.yml` (pinned versions).
- Run tests with `PYTHONPATH=. PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest tests`
  (the plugin flag avoids ROS packages on PYTHONPATH breaking pytest).
- transformers 5.x: use `dtype=` (not `torch_dtype`), `AutoProcessor`,
  `Qwen2_5_VLForConditionalGeneration`.
- GPU on the old machine: 24 GB. Qwen bf16 needs ~16 GB, so it cannot run while Isaac collection runs.
- Isaac: see "Running Isaac Sim headless" below.

## Running Isaac Sim headless (how all data was collected)
Headless = Isaac Sim with no window, started from a Python script (a "standalone" SimulationApp).
It is the ONLY supported way to render bridge frames: inside the Isaac GUI (Script Editor / MCP
`execute_script`) Replicator refuses the synchronous `rep.orchestrator.step()` and camera annotators
don't update while the timeline is stopped, so the GUI raises "no frame".

1. One-time setup (plain Python, no Isaac): `python3 scripts/isaac_fetch_assets.py`
   (photo textures -> `~/.cache/vlm_jetracer/textures`; optional, falls back to the asset server).
2. Always run from the repo root with Isaac's own Python (Isaac Sim 6.0 at `~/isaac_sim`), with `-I`
   (isolated mode, so the conda env / ROS PYTHONPATH can't leak in):
   ```
   ~/isaac_sim/bin/python3.12 -I scripts/isaac_run.py smoke --modes kinematic,physics      # bridge self-test
   ~/isaac_sim/bin/python3.12 -I scripts/isaac_run.py collect -- --config configs/data_isaac_hard.yaml \
       --n 400 --base-seed 510000 --out data/isaac_hard_v0_parts/p0 [--start N]            # one collection part
   ~/isaac_sim/bin/python3.12 -I scripts/isaac_run.py script <any_script.py> [args]          # any script, app up
   ~/isaac_sim/bin/python3.12 -I scripts/isaac_run.py --gui smoke                            # windowed, for debugging
   ```
   `isaac_run.py` sets `OMNI_KIT_ACCEPT_EULA=YES`, starts `SimulationApp({"headless": True})`, opens a
   new stage, then runs the sub-command. Startup ~15 s; the very first start on a new machine compiles
   shaders (~6 min), so don't think it hung.
3. Parallel collection: `bash scripts/launch_isaac_parts.sh <config> <tier> <n> <seed0> <seedstep> <parts...>`
   e.g. `bash scripts/launch_isaac_parts.sh configs/data_isaac_medium.yaml medium 250 410000 10000 0 1 2 3`.
   It starts each part with `nohup` in the background, waits until that part prints its first scene
   (`[   0] ...`) before starting the next (staggered so the Isaac startups never overlap), and writes
   `logs/isaac_collect_<tier>_p<k>.log` and `logs/pids/<tier>_p<k>.pid`. 4 parts used ~10.6 GB GPU and ran
   ~37 scenes/h each (hard). Distinct seeds per part (seed0 + k*seedstep) keep the parts disjoint.
4. Watch: `grep -cE '^\[ *[0-9]+\]' logs/isaac_collect_hard_p0.log` (scenes done); a finished part
   ends with `done: N scenes, M records ...`. A crashed part: rerun it with `--start <scenes done>` into a
   NEW out folder, then merge both.
5. After collection (pickpath env, `PYTHONPATH=.`): `scripts/merge_datasets.py --out data/isaac_T_v0
   data/isaac_T_v0_parts/p*` -> `python -m vlm_jetracer.data.label --config configs/data_isaac_T.yaml` ->
   `python -m vlm_jetracer.data.split --config ...` -> `scripts/build_vlm_dataset.py --data data/isaac_T_v0
   --tier T --keep ... --report results/isaac_tiers/T`. `scripts/overnight_tiers.sh` chains all of it
   unattended (run with `setsid nohup bash scripts/overnight_tiers.sh > logs/overnight_tiers.log 2>&1 &`,
   survives closing the terminal / Claude).
6. Rules: the PC must stay awake; don't open the Isaac GUI or load Qwen while collecting (GPU is shared);
   Isaac kinematic mode reproduces the 2D `KinematicSim` records exactly (same scene hashes).
   Details: `docs/isaac_bridge.md`.

## Status (2026-12-11)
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
- `data/isaac_medium_v0` (7,208 raw records, 4,878 VLM samples) and `data/isaac_hard_v0` (11,253 raw,
  4,369 VLM samples): DONE 2026-12-10, numbers in planC 4.10b and `results/isaac_tiers/<tier>/`.
  Hard: choice matters 0.81, always-drive safe 0.47. Medium: 0.45 / 0.69. Easy: ~0.20 / ~0.88.
- Dedicated test sets (DONE 2026-12-11, user asked for them): `data/isaac_medium_test` (400 scenes, 1,989
  VLM samples) and `data/isaac_hard_test` (400 scenes, 1,209 samples). New seeds (610000+ / 650000+), equal
  scenes per category, all split `test`, 0 overlap with the tiers. Use for per-category results; the
  tiers' own val / test / final_test stay (no extra val needed, user decided). planC 4.10b.

**Deferred / open:**
- Score RL and NAVSIM on isaac_v0 for a head-to-head with the VLM (offered, not confirmed).
- Hold-out closed loop: run 5 + limit was worse than NAVSIM at seeds 950000+ (94.5/3.0 vs 97.5/1.0).
- Live goal pixel computation; E4 reason source; box clearance in sub-scores (needs user OK).
- `vehicle.yaml` rear axle 0.16 vs 0.15 used to build tables (no measurable effect).
- `pyproject` lacks scipy (environment.yml has it).
