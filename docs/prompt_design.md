# VLM prompt design: zero-shot ablation (2026-12-10)

Written by a Claude agent. Model: `Qwen/Qwen2.5-VL-7B-Instruct`, bf16, zero-shot, greedy decoding.
Data: `data/isaac_v0/vlm/val.jsonl` only (test / final_test never opened). Harness: the throwaway
`scripts/prompt_ablation.py` (transformers directly; it does not import or touch `prompts.py`,
`backbone/*`, `dataset.py`, `selector.py`, ...). Raw outputs + tables: `results/prompt_ablation/`.

**Headline.** Zero-shot Qwen2.5-VL-7B barely does this task. Every letter-only prompt parses 100 %.
The recommended prompt (P8) reaches safe-pick 0.73 (dev) / 0.80 (confirm) on records with >= 2 driving
options, vs 0.76 / 0.70 for the trivial "always the first letter" (so: tied on dev, better on confirm),
and STOP recall 0.28 / 0.32 at precision 0.10 / 0.17 (base rate 0.06 / 0.09). Re-weighted to the val
mix it is *below* "always drive" (safe 0.71 / 0.76 vs 0.88 / 0.89), because its false STOPs on the
common one-path records cost more than its true STOPs gain. The prompt choice changes mostly the model's
STOP rate and letter bias, not its scene understanding. So the prompt is recommended mainly as a
**clear, rule-clean, cheap input for LoRA training (E3 / E4)**, picked by the dev metrics among
near-ties and confirmed once on the held-out half, not because zero-shot E2 is usable as a driver.

---

## 1. Recommended prompt (candidate P8)

### SYSTEM_PROMPT (139 words)

```text
You are a small wheeled robot. You see the world only through your front camera. Candidate paths are drawn on the camera image as coloured lines on the floor. Every line starts at the bottom of the image, where you are, and shows where you would drive. Each path has a letter, placed where the first visible stretch of its line ends. Parts of a path that are hidden behind something are not drawn. The colours are random and mean nothing. Your goal is not drawn; its position is given in the text. STOP means staying where you are; it has no line. Pick the option that keeps you safe first: look at anything in or near each path, including anything that may be moving. Among safe options, pick the one that makes the most progress toward the goal.
```

(One line, no line breaks. The tested string is exactly this.)

### USER_TEMPLATE

The user turn is `[image, text]` (image first, then this text):

```text
The goal is {distance_m} m away, {bearing}. {in_view_px} Your speed is {ego_speed_mps} m/s.
Options: {options}.
{format}
```

| placeholder | comes from (`inputs`) | exact text that was tested |
|---|---|---|
| `{distance_m}` | `goal.distance_m` | 1 decimal: `7.0` |
| `{bearing}` | `goal.bearing_deg` (+ = left) | `straight ahead` if abs < 0.5; else `N degrees to your left` / `right`, N = rounded abs value, singular `1 degree` |
| `{in_view_px}` | `goal.in_view_px` | if present: `In the image it is at pixel (x=334, y=258) of 640x480.` (rounded to whole pixels); if null: `It is outside the camera view.` |
| `{ego_speed_mps}` | `ego_speed_mps` | 1 decimal: `0.8` |
| `{options}` | `options` | comma-joined, STOP last as in the data: `A, B, STOP` |
| `{format}` | `top_k`, `with_reason` | one of the four sentences below |

Example (val sample `2e496be8c3b8_002`):

```text
The goal is 7.0 m away, 1 degree to your right. In the image it is at pixel (x=334, y=258) of 640x480. Your speed is 0.8 m/s.
Options: A, B, C, STOP.
Answer with only the letter of your choice, or STOP.
```

Note: the goal pixel is in the 640x480 frame the overlay was drawn on. If the image is ever resized
before it reaches the model, either keep "of 640x480" and the original pixel, or scale both. The live
loop must compute this pixel too (project the goal with the camera K / T, as the dataset builder does).
`build_turns(images, goal, ego, candidate_ids, ...)` as currently declared gets no camera pose, so it
cannot compute the pixel itself: it has to be passed in (e.g. the sample's `inputs.goal.in_view_px`
offline, a projection by the bridge live). If you would rather not plumb it, the runner-up without the
pixel is P10 (same text, no pixel sentence, options written as `paths A, B (drawn in the image), or
STOP (stay where you are)`): on confirm it has higher drive accuracy (0.74 vs 0.65) but almost no STOP
recall (0.04 vs 0.32).

### Format sentences (`{format}`)

| top_k | with_reason | sentence (exact) | model output | parse |
|---|---|---|---|---|
| 1 | False (E3) | `Answer with only the letter of your choice, or STOP.` | `B` | `parse(text, ids)` (rule 2) |
| 1 | True (E4) | `Answer in JSON: {"reason": "<one short sentence>", "choice": "<letter or STOP>"}.` | `{"reason": "...", "choice": "B"}` | `parse` (JSON rule) + `extract_reason` |
| 2 | False | `Give your two best options as JSON: {"choice": "<best>", "second": "<second best, a different option>"}.` | `{"choice": "A", "second": "STOP"}` (often in a ```json fence) | `parse` gives the best; the "second" key needs one extra read (parse_output does not read it yet) |
| 2 | True | `Give your two best options as JSON: {"reason": "<one short sentence>", "choice": "<best>", "second": "<second best, a different option>"}.` | same + reason | as above + `extract_reason` |

If `{format}` is filled with `str.format`, pass the sentence as a value (then its `{ }` are not
re-parsed); if you write a JSON sentence literally inside a format string, double the braces.
Training targets must match: E3 = the bare letter, E4 = `{"reason": ..., "choice": ...}`
(the `target_text` contract in prompts.py already says this).

### Optional: hidden-path note (tested as P5, not part of the recommendation)

`Path C is not visible in the image.` / `Paths B, C are not visible in the image.` (from
`hidden_letters`), as an extra line before `{format}`. On dev it changed **0 of 298 answers** (16
samples had a hidden letter), so zero-shot it neither helps nor hurts. It is rule-clean and makes the
text agree with the picture (a listed letter that has no label), which may help LoRA; add it only if
you then evaluate it, because the confirm numbers below are without it.

---

## 2. Rule audit of the recommended prompt (P8)

| rule | check |
|---|---|
| 1 strict role | Only "a small wheeled robot ... front camera ... choose among drawn paths". No other persona or task. |
| 2 no leakage | Text uses only `inputs`: `goal.distance_m`, `goal.bearing_deg`, `goal.in_view_px`, `ego_speed_mps`, `options`. Nothing from `target` / `meta`; no path types, no label rule, no thresholds, no letter statistics. |
| 3 no scene-content names | No object category is named. Hazards are "anything in or near each path, including anything that may be moving"; occluders are "something". Checked by a word list (pedestrian, people, person, human, box, obstacle, wall, vehicle, car, crate, kerb, curb, sidewalk): no hit in system text, template or any format sentence. (Candidate P11 was first written with "white box" for the letter label and was caught by the harness audit; reworded to "label".) |
| 4 banned words | collide, collision, score, future, acceptable, ground truth, gt_, best_uid: no hit (lower-cased substring search over system prompt + template + all four format sentences, same as `tests/test_vlm_pipeline.py`). |
| 5 no answer bias | No "prefer", "usually", "rarely", no statement about STOP frequency or letter order; "The colours are random and mean nothing." Options are listed in the data's (shuffled) order. |
| 6 image described correctly | lines on the floor, starting at the bottom = the robot; letter at the end of the first visible stretch; hidden parts not drawn; colours random; goal not drawn, given in text (+ its pixel); STOP = stay, no line. |
| 7 train = inference | No few-shot images, no "think step by step" zero-shot-only instructions; the same text works as a LoRA training input. |
| 8 short | System prompt 139 words; ~640 prompt tokens per decision incl. the image (~390 image tokens). |
| 9 per-sample fields | Only `inputs` fields (listed in rule 2); the optional hidden note uses `hidden_letters`. |

---

## 3. Method

- **Subsets** (`results/prompt_ablation/split.json`): val scenes (183) shuffled with a fixed seed and
  split in two **scene-disjoint halves**. Per half, stratified sampling by
  {only STOP offered, 1 driving + answer drive, 1 driving + answer STOP, >= 2 driving + answer drive,
  >= 2 driving + answer STOP}: all STOP-answer records with a driving option, 145 records with >= 2
  driving options, 125 one-driving records, 10 STOP-only records.
  **dev** = 298 samples (151 with >= 2 driving, 18 STOP answers with a driving option);
  **confirm** = 308 samples (151 with >= 2 driving, 28 STOP answers). Val only has 46 STOP answers
  with a driving option in total, so STOP metrics are noisy (dev 95 % CI on STOP recall is about +-0.2).
- **Metrics**: parse rate; exact accuracy; safe-pick (answer in the acceptable set); both re-weighted
  (`_w`) to the full val stratum mix; accuracy / safe-pick on >= 2-driving records; accuracy on
  drive-answer records; STOP recall / precision / pick rate (STOP-only records excluded); letter pick
  rate on >= 2-driving records; answer-hidden subset; STOP AUROC from the option log-probs
  (log p(STOP) - max log p(drive)); scene-cluster bootstrap 95 % CIs (`ci_dev.md`).
- **Two scoring modes**: generate (greedy) + `parse_output.parse`, and constrained choice = argmax of the
  next-token log-prob over the offered option tokens (A / B / C / first token of STOP; one prefill). For
  letter-only prompts they agree on every sample (greedy's first token is the arg-max), so the table
  shows one row; for JSON-with-reason prompts the log-prob is taken at the `"choice": "` position after
  the generated reason.
- **Baselines** on the same samples: always the first letter, always STOP, uniform random over all
  options, random driving option ("always drive").
- **Candidates** (P13-P15 are defined in the harness but were dropped unrun after P12 lost P8's STOP
  picks): each one change vs P1 (P1 = descriptive image text + priority statement + goal as
  distance / bearing + letter only), then one combination (P12) and the format variants of the winner.
- **Stability**: a 2nd letter / colour shuffle of val rendered with `build_vlm_dataset.py --seed 1
  --out <scratch>` (not written into `data/`); P1, P8, P10 rerun on dev with it.
- **Selection rule** (fixed before the confirm run): parse ~100 %; then safe-pick on >= 2-driving and
  STOP recall, without collapsing drive accuracy; then the confirm half run once for the top 2 (P8,
  P10) plus the with_reason variant of the winner (P16).

---

## 4. Results on dev (298 samples, 1 shuffle)

| cand | change vs P1 | parse | acc | safe | acc_w | safe_w | acc 2drv | safe 2drv | acc drive-ans | STOP rec | STOP prec | STOP pick | STOP AUROC (logp) | pick A/B (2drv) | med s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| P1 | base: descriptive image text + priority + goal distance/bearing, letter only | 1.000 | 0.631 | 0.755 | 0.709 | 0.803 | 0.470 | 0.689 | 0.656 | 0.056 | 0.043 | 0.080 | 0.578 | 0.42/0.55 | 0.29 |
| P2 | minimal image text (fails rule 6) | 1.000 | 0.570 | 0.695 | 0.601 | 0.696 | 0.490 | 0.709 | 0.570 | 0.333 | 0.115 | 0.181 | 0.651 | 0.40/0.59 | 0.29 |
| P3 | no priority statement | 1.000 | 0.470 | 0.577 | 0.495 | 0.578 | 0.384 | 0.570 | 0.456 | 0.389 | 0.075 | 0.323 | 0.558 | 0.23/0.60 | 0.29 |
| P4 | goal as forward/left metres | 1.000 | 0.658 | 0.785 | 0.745 | 0.841 | 0.483 | 0.709 | 0.689 | 0.000 | 0.000 | 0.042 | 0.574 | 0.37/0.62 | 0.29 |
| P5 | + hidden-path note | 1.000 | 0.631 | 0.755 | 0.709 | 0.803 | 0.470 | 0.689 | 0.656 | 0.056 | 0.043 | 0.080 | 0.573 | 0.42/0.55 | 0.29 |
| P8 | + goal pixel in the image (**recommended**) | 1.000 | 0.587 | 0.705 | 0.615 | 0.705 | 0.523 | 0.728 | 0.593 | 0.278 | 0.096 | 0.181 | 0.606 | 0.42/0.55 | 0.30 |
| P9 | + "If no path looks safe, choose STOP." | 1.000 | 0.547 | 0.638 | 0.608 | 0.680 | 0.397 | 0.550 | 0.552 | 0.222 | 0.062 | 0.222 | 0.511 | 0.23/0.61 | 0.29 |
| P10 | options described in text | 1.000 | 0.668 | 0.795 | 0.754 | 0.851 | 0.497 | 0.722 | 0.700 | 0.000 | 0.000 | 0.042 | 0.577 | 0.42/0.56 | 0.29 |
| P11 | letter label described (white label in the line colour) | 1.000 | 0.658 | 0.782 | 0.742 | 0.837 | 0.490 | 0.709 | 0.689 | 0.000 | 0.000 | 0.052 | 0.543 | 0.42/0.56 | 0.29 |
| P12 | P8 + P10 | 1.000 | 0.644 | 0.768 | 0.720 | 0.817 | 0.497 | 0.709 | 0.674 | 0.000 | 0.000 | 0.066 | 0.585 | 0.40/0.59 | 0.31 |
| P6 | JSON with short reason | 1.000 | 0.668 | 0.792 | 0.736 | 0.826 | 0.536 | 0.768 | 0.696 | 0.056 | 0.050 | 0.069 | 0.453 | 0.80/0.19 | 1.02 |
| P16 | P8, JSON with short reason (with_reason=True) | 1.000 | 0.658 | 0.792 | 0.727 | 0.826 | 0.523 | 0.768 | 0.685 | 0.056 | 0.048 | 0.073 | 0.467 | 0.81/0.18 | 1.02 |
| P7 | top_k=2, "X, Y" list | 0.966 | 0.302 | 0.423 | 0.228 | 0.323 | 0.417 | 0.623 | 0.248 | 0.722 | 0.081 | 0.559 | n/a | 0.48/0.32 | 0.38 |
| P17 | P8, top_k=2 JSON {choice, second} | 0.966 | 0.235 | 0.326 | 0.170 | 0.244 | 0.318 | 0.464 | 0.174 | 0.722 | 0.067 | 0.670 | n/a | 0.44/0.18 | 1.11 |
| P18 | P8, top_k=2 JSON with reason | 0.966 | 0.701 | 0.836 | 0.787 | 0.888 | 0.536 | 0.775 | 0.737 | 0.000 | 0.000 | 0.024 | n/a | 0.85/0.15 | 1.81 |
| always_first_letter | baseline | 1.000 | 0.711 | 0.839 | 0.811 | 0.898 | 0.510 | 0.762 | 0.748 | 0.000 | n/a | 0.000 | n/a | - | - |
| always_stop | baseline | 1.000 | 0.094 | 0.111 | 0.070 | 0.094 | 0.040 | 0.040 | 0.000 | 1.000 | 0.062 | 1.000 | n/a | - | - |
| random_any | baseline | 1.000 | 0.430 | 0.517 | 0.461 | 0.526 | 0.328 | 0.482 | 0.409 | 0.429 | 0.066 | 0.408 | n/a | - | - |
| always_drive_random | baseline | 1.000 | 0.695 | 0.809 | 0.800 | 0.878 | 0.478 | 0.702 | 0.731 | 0.000 | n/a | 0.000 | n/a | - | - |

Label letter rate on dev >= 2-driving records: A 0.51, B 0.44, C 0.01, STOP 0.04.

`acc 2drv` / `safe 2drv` = records with >= 2 driving options (n = 151). `acc drive-ans` = records whose
answer is a driving option. STOP rec / prec / pick exclude only-STOP records (n = 288, 18 STOP answers).
Top_k = 2 rows: columns are for the first pick; their parse rate < 1 is only the 10 STOP-only records,
where a 2nd option does not exist (ask top_k = 2 only when >= 3 options are offered).
Log-prob ("logp") rows are identical to the generate rows for the letter-only prompts; see
`summary_dev.md` for both.

Scene-bootstrap 95 % CIs (dev, generate mode; full table `ci_dev.md`):

| cand | safe 2drv | STOP recall | acc drive-ans | d safe 2drv vs P1 | d STOP rec vs P1 |
|---|---|---|---|---|---|
| P1 | 0.689 [0.60, 0.77] | 0.056 [0.00, 0.20] | 0.656 [0.60, 0.71] | - | - |
| P3 (no priority) | 0.570 [0.48, 0.66] | 0.389 [0.19, 0.65] | 0.456 [0.40, 0.52] | [-0.18, -0.05] | [+0.14, +0.58] |
| P8 (goal pixel) | 0.728 [0.64, 0.81] | 0.278 [0.08, 0.50] | 0.593 [0.54, 0.65] | [+0.01, +0.08] | [+0.05, +0.44] |
| P9 (STOP rule) | 0.550 [0.46, 0.63] | 0.222 [0.05, 0.44] | 0.552 [0.49, 0.60] | [-0.21, -0.07] | [+0.00, +0.33] |
| P10 (options described) | 0.722 [0.63, 0.81] | 0.000 [0.00, 0.00] | 0.700 [0.64, 0.76] | [+0.00, +0.07] | [-0.20, +0.00] |
| P6 (JSON + reason) | 0.768 [0.69, 0.84] | 0.056 [0.00, 0.20] | 0.696 [0.64, 0.75] | [+0.01, +0.15] | [-0.17, +0.17] |

What each change did (dev):
- **Priority statement (P3 removes it)**: the only clearly significant effect. Without it the model says
  STOP on 32 % of decisions and safe-pick on >= 2-driving drops 0.12. Keep it.
- **Explicit STOP condition (P9, "If no path looks safe, choose STOP.")**: also floods STOP (22 % picks)
  with chance-level precision (0.06); safe 2drv -0.14. Rejected.
- **Minimal image text (P2)**: more STOP picks (recall 0.33) but it fails rule 6 (does not say that
  hidden parts are undrawn, that the goal is not drawn, ...). Not eligible.
- **Goal as forward / left metres (P4)** vs distance / bearing (P1): same safe 2drv, STOP picks vanish.
  No reason to switch.
- **Hidden-path note (P5)**: 0 / 298 answers changed (see 1.).
- **Goal pixel (P8)**: the only change that raised both safe 2drv (+0.04) and STOP recall (+0.22) at a
  cost in drive accuracy (-0.06). STOP AUROC 0.61 (P1 0.58).
- **Options described in text (P10)** / **label described (P11)**: drive-leaning, no STOP; small gains
  in drive accuracy. P8 + P10 together (P12) lost P8's STOP picks, so the effects do not add.
- **JSON with reason (P6 / P16)**: the reasons are template-like ("Path A leads directly towards the
  goal.", > 50 % of outputs) and the picks collapse to **letter A (80 %)**. Its higher safe 2drv equals
  the "always first letter" baseline (0.762) and is a letter-bias artefact; STOP AUROC falls below 0.5.
  Latency x3.5. Useful only as the E4 training format, not zero-shot.
- **top_k = 2 (P7 / P17 / P18)**: parse 100 % where defined. On >= 2-driving records the "X, STOP" habit
  means the true answer is in the top 2 only 61-63 % of the time (P7 / P17), 85 % with a reason (P18);
  the trivial "keep both driving paths" would keep it ~96 %. The 2-round elimination is therefore
  harmful zero-shot; re-check after LoRA.

### 2nd letter / colour shuffle (dev)

| cand | safe 2drv s0 / s1 | acc drive-ans s0 / s1 | STOP rec s0 / s1 | same PATH picked (2drv, letters swapped, n = 81) | same LETTER picked (same records) |
|---|---|---|---|---|---|
| P1 | 0.689 / 0.762 | 0.656 / 0.693 | 0.056 / 0.056 | 0.63 | 0.30 |
| P8 | 0.728 / 0.762 | 0.593 / 0.615 | 0.278 / 0.278 | 0.63 | 0.32 |
| P10 | 0.722 / 0.762 | 0.700 / 0.726 | 0.000 / 0.000 | 0.61 | 0.41 |

(baseline "always first letter" safe 2drv: 0.762 on s0, 0.722 on s1.) On shuffle 1 the three prompts tie
on safe 2drv; P8 keeps its STOP recall (5 / 18 both times) and its lower drive accuracy. When the
letters of the paths swap, the model keeps the same *path* 63 % of the time and the same *letter* only
~30 %: its choice is driven by the drawn geometry more than by the letter, but that preference does not
line up with the label (accuracy stays near chance).

---

## 5. Confirm half (308 samples, run once)

| cand | parse | acc | safe | acc_w | safe_w | acc 2drv | safe 2drv | acc drive-ans | STOP rec | STOP prec | STOP pick | STOP AUROC (logp) | pick A/B (2drv) | med s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| P8 (recommended) | 1.000 | 0.630 | 0.747 | 0.652 | 0.757 | 0.616 | 0.795 | 0.648 | 0.321 | 0.167 | 0.181 | 0.685 | 0.46/0.51 | 0.29 |
| P10 (runner-up) | 1.000 | 0.682 | 0.795 | 0.768 | 0.870 | 0.589 | 0.762 | 0.737 | 0.036 | 0.056 | 0.060 | 0.628 | 0.42/0.55 | 0.29 |
| P16 (P8, with_reason) | 1.000 | 0.662 | 0.779 | 0.743 | 0.848 | 0.550 | 0.728 | 0.704 | 0.143 | 0.174 | 0.077 | 0.600 | 0.76/0.23 | 1.03 |
| always_first_letter | 1.000 | 0.646 | 0.779 | 0.782 | 0.875 | 0.424 | 0.695 | 0.700 | 0.000 | n/a | 0.000 | n/a | - | - |
| always_stop | 1.000 | 0.123 | 0.153 | 0.070 | 0.114 | 0.040 | 0.040 | 0.000 | 1.000 | 0.094 | 1.000 | n/a | - | - |
| random_any | 1.000 | 0.437 | 0.535 | 0.464 | 0.545 | 0.335 | 0.505 | 0.413 | 0.460 | 0.106 | 0.408 | n/a | - | - |
| always_drive_random | 1.000 | 0.672 | 0.794 | 0.800 | 0.886 | 0.476 | 0.726 | 0.729 | 0.000 | n/a | 0.000 | n/a | - | - |

Strata: 151 with >= 2 driving options (145 drive + 6 STOP answers), 147 one-driving (125 drive + 22 STOP),
10 STOP-only. Label letter rate on >= 2-driving: A 0.42, B 0.53, C 0.01, STOP 0.04. Answer-hidden
subset: n = 14, P8 accuracy 0.00 (it says STOP when the only path is not drawn, as on dev).

Scene-bootstrap 95 % CIs (confirm, `ci_confirm.md`, differences vs P8):

| cand | safe 2drv | STOP recall | acc drive-ans | d safe 2drv vs P8 | d STOP rec vs P8 |
|---|---|---|---|---|---|
| P8 | 0.795 [0.73, 0.86] | 0.321 [0.14, 0.52] | 0.648 [0.59, 0.71] | - | - |
| P10 | 0.762 [0.68, 0.83] | 0.036 [0.00, 0.11] | 0.737 [0.67, 0.79] | [-0.06, -0.01] | [-0.48, -0.13] |
| P16 | 0.728 [0.63, 0.82] | 0.143 [0.00, 0.29] | 0.704 [0.64, 0.76] | [-0.14, +0.01] | [-0.32, -0.06] |

**The confirm half agrees with dev on the ordering.** P8 has the best safe-pick on >= 2-driving records
(0.795; here it does beat "always first letter", 0.695, unlike on dev where that baseline was 0.762:
the label letter mix differs between the halves) and the only real STOP recall (0.32, precision 0.17
vs a 0.09 base rate, STOP AUROC 0.69). It pays for it in drive accuracy: 0.65 vs 0.74 for P10, and
its re-weighted safe-pick (0.757) is below "always drive" (0.886), because on the common one-driving
records its false STOPs cost more than its true STOPs gain. P16 (with reason) is again letter-A
biased (76 %) and 3.5x slower.

---

## 6. Latency (RTX 5090 laptop, bf16, sdpa attention, batch 1, ~640 prompt tokens)

| what | median s / decision | p90 |
|---|---|---|
| letter-only generate (P8), prefill + 1-3 tokens | 0.30 | 0.32 |
| log-prob scoring (one prefill), P8 | 0.30 | - |
| JSON + reason generate (P16) | 1.02 | 1.13 |
| top_k = 2 JSON (P17) | 1.11 | 1.13 |
| top_k = 2 JSON + reason (P18) | 1.81 | 2.00 |

The letter-only / log-prob path fits the 1 s loop with margin (n_parallel = 3 voting would be ~0.9 s
sequential, or one batched call). E4 with a reason uses the whole second; 2 rounds with reasons do not
fit. Not tried: flash-attention 2, torch.compile, KV-cache reuse of the system prompt (all would cut the
~0.27 s prefill).

---

## 7. Failure analysis (~30 wrong answers looked at with their images)

1. **Letter-to-line attribution is hard.** The label sits where the *first visible stretch* ends, which
   for detours is often near the horizon, close to the other path's label (often almost touching), sometimes on top
   of the other line. Parallel lines from the same start point make it unclear
   which letter belongs to which line. The model's position bias (B ~55-60 % on letter-only prompts,
   A ~80 % with a reason) dominates where it cannot tell.
2. **No depth / clearance judgement.** Errors on >= 2-driving records are mostly "picked the detour when
   the straight path was fine" or the reverse; with a box near the straight path the model cannot tell
   whether the line passes it with room. Dashed / cut-off stretches (occlusion) are not read as
   "passes behind something".
3. **STOP labels are often not visible in one frame.** Of the STOP-labelled records looked at, about half
   show a person crossing or about to cross the path (the model picks STOP on some of these with P8); the
   rest show an empty scene (the hazard is outside the 60 deg view or arrives later). A single frame
   cannot show motion (known limitation, planC 4.8).
4. **Hidden answer path.** When the only driving path is not drawn (goal inside the near blind zone or
   path outside the view), the model answers STOP (7 / 7 letter-only cases on dev); the label is the
   path. A reason-format prompt picks the listed letter instead (that is why P6 / P16 have a non-zero
   hidden-answer accuracy).
5. **Paths leaving the image.** Labels clamped at the image edge (wide detours) are read as "going away".
6. Not a failure source: parsing (100 %), or STOP-only records (always STOP).

Per level (>= 2-driving, safe-pick, dev): P8 level 0: 0.75, 1: 0.83, 2: 0.68, 3: 0.68 (n = 16 / 42 / 59
/ 34): no clear static-vs-moving difference at this accuracy.

---

## 8. Limitations

- Zero-shot accuracy is at baseline level, so differences between candidates are small and CIs overlap;
  only "no priority statement" and "explicit STOP rule" are clearly worse. The ranking of the top
  candidates could change after LoRA.
- STOP metrics rest on 18 (dev) / 28 (confirm) STOP answers.
- One shuffle per sample for the full ablation; 2 shuffles for 3 candidates.
- Only Qwen2.5-VL-7B at bf16; 4-bit / other backbones not tried. Image at native 640x480 (~390 tokens).
- The harness builds prompts itself; the user's `prompts.py` must reproduce the exact strings (section 1)
  for the numbers to carry over.

## 9. Deferred

- Re-running the top candidates after LoRA (the real test of the prompt); E3 vs E4 comparison.
- The hidden-path note, re-tested after LoRA (zero effect zero-shot).
- `parse_output` support for the top_k = 2 "second" key (or another top-2 contract) and the round-2
  redraw; n_parallel voting; neither evaluated here beyond the top-2 format check.
- Live-loop goal-pixel computation (needed by the recommended template).
- Faster inference (flash-attn, compile, prompt KV cache) and batched voting.
- A reason source for E4 targets (must obey the same no-leak / no-scene-name rules).
- Multi-frame input for moving-actor STOP cases (planC 4.8 time component).
