"""Step 6: train the adaptive weight policy with SAC on the offline bandit (C1). TEMPLATE.

    conda activate pickpath
    PYTHONPATH=. python scripts/train_weight_policy.py --run runs/sac_c1_eps002

TODO:
  1. cfg = configs/rl.yaml; tr = tables.load(train.npz); va = tables.load(val.npz)
  2. env = WeightBanditEnv(tr, cfg, train=True); lag = reward.Lagrangian(eps, lam0, lr)
  3. model = SAC("MlpPolicy", env, gamma=0.0, learning_rate, batch_size,
                 policy_kwargs={"net_arch": net_arch}, seed, tensorboard_log=run)
  4. loop in chunks (e.g. 5000 steps): model.learn(chunk, reset_num_timesteps=False)
       -> mean cost of the chunk (from info['cost'], e.g. a small callback or a Monitor wrapper)
       -> lag.update(mean_cost); env.lam = lag.value()
       -> every few chunks: baselines.evaluate_weights(va, policy weights) ; log ep / collision / lambda
  5. save model + the cfg used + a json with the final val metrics in the run dir
Done when: val collision rate <= epsilon AND mean ep >= the CMA-ES tuned fixed weights.
"""
import argparse, json, os, time, yaml
import numpy as np
from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import BaseCallback
from vlm_jetracer.rl import tables, reward
from vlm_jetracer.rl.bandit_env import WeightBanditEnv

ap = argparse.ArgumentParser()
ap.add_argument("--run", default="runs/sac_c1")
ap.add_argument("--steps", type=int)
ap.add_argument("--chunk", type=int, default=5000)
ap.add_argument("--threads", type=int, default=4)
# Overfitting fixes (planC 4.7, 2026-12-07): config / tables / net size / weight decay from the CLI
ap.add_argument("--config", default="configs/rl.yaml")
ap.add_argument("--tables_dir", help="override tables_dir in the config (e.g. data/v1/tables)")
ap.add_argument("--net_arch", type=int, nargs="+", help="override bandit.sac.net_arch, e.g. 64 64")
ap.add_argument("--weight_decay", type=float, help="override bandit.sac.weight_decay (AdamW)")
ap.add_argument("--lambda_source", choices=["val", "train"], help="override bandit.lambda_source")
ap.add_argument("--obs_pred_table", action="store_true", help="append the predicted sub-score table to obs")
ap.add_argument("--lambda_lr", type=float, help="override bandit.lambda_lr")
ap.add_argument("--seed", type=int, help="override bandit.sac.seed")
# Action space (planC 4.7c, 2026-12-08): optional STOP bias / fixed weights; defaults = old behaviour
ap.add_argument("--stop_bias", action="store_true", help="extra action: a bias added to STOP's score (bandit.stop_bias)")
ap.add_argument("--stop_bias_range", type=float, nargs=2, help="override bandit.stop_bias_range, e.g. -0.5 0.5")
ap.add_argument("--fixed_weights", type=float, nargs=4, help="fix the 4 weights (not learned), e.g. 5 5 2 2")
ap.add_argument("--epsilon", type=float, help="override bandit.epsilon")
ap.add_argument("--lambda_init", type=float, help="override bandit.lambda_init")
ap.add_argument("--select_eps", type=float,
                help="override bandit.select_eps: val-collision limit for best.zip selection (default = epsilon)")
ap.add_argument("--save_chunks", action="store_true", help="also save every chunk as <run>/chunks/<steps>.zip")
args = ap.parse_args()

# Speed: by default PyTorch spreads this tiny 2x256 network over every CPU core, and the cores spend
# their time coordinating instead of computing (smoke test: ~4 steps/s). 4 threads: ~97 steps/s.
import torch
torch.set_num_threads(args.threads)

cfg = yaml.safe_load(open(args.config))
b, s = cfg["bandit"], cfg["bandit"]["sac"]
# CLI overrides are written back into cfg so metrics.json records what was really used
if args.tables_dir: cfg["tables_dir"] = args.tables_dir
if args.net_arch: s["net_arch"] = args.net_arch
if args.weight_decay is not None: s["weight_decay"] = args.weight_decay
if args.lambda_source: b["lambda_source"] = args.lambda_source
if args.lambda_lr is not None: b["lambda_lr"] = args.lambda_lr
if args.seed is not None: s["seed"] = args.seed
if args.stop_bias: b["stop_bias"] = True
if args.stop_bias_range: b["stop_bias_range"] = args.stop_bias_range
if args.fixed_weights: b["fixed_weights"] = args.fixed_weights
if args.epsilon is not None: b["epsilon"] = args.epsilon
if args.lambda_init is not None: b["lambda_init"] = args.lambda_init
if args.select_eps is not None: b["select_eps"] = args.select_eps
sel_eps = b.get("select_eps") or b["epsilon"]   # planC 4.7c: selection may keep a margin below epsilon
lam_src = b.get("lambda_source", "train")   # "val": lambda follows the VAL crash rate (deterministic policy)
wd = float(s.get("weight_decay", 0.0))
tr = tables.load(os.path.join(cfg["tables_dir"], "train.npz"))
va = tables.load(os.path.join(cfg["tables_dir"], "val.npz"))
pred_obs = args.obs_pred_table or b.get("obs_pred_table", False)
b["obs_pred_table"] = pred_obs
if pred_obs:   # fix 5: append the predicted sub-score table to the observation (55 -> 91 numbers)
    tr, va = tables.with_pred_table(tr), tables.with_pred_table(va)

# Two envs + the Lagrangian
# Traning/Val environment is separate
env = WeightBanditEnv(tr, cfg, train=True, seed=s["seed"])
val_env = WeightBanditEnv(va, cfg, train=True)
lag = reward.Lagrangian(b["epsilon"], b["lambda_init"], b["lambda_lr"])

# SAC model
model = SAC("MlpPolicy", env,
            gamma=s["gamma"],
            learning_rate=s["learning_rate"],
            batch_size=s["batch_size"],
            # weight decay > 0: AdamW (decoupled L2) for actor and critics, a regulariser against memorising
            policy_kwargs=dict({"net_arch": s["net_arch"]},
                               **({"optimizer_class": torch.optim.AdamW,
                                   "optimizer_kwargs": {"weight_decay": wd}} if wd > 0 else {})),
            seed=s["seed"], device="cpu", verbose=0)
# SAC: Soft Actor-Critic
# Actor-Critic: one network acts and the others judge
# Soft: it's rewarded for staying a bit random while it learns

"""
  MlpPolicy: plaing fully connected network (reads the 55 inputs and 4 outputs) mlp (multi-layer perceptron)
  
  Gamma: 
  - How much to care about future rewards, gamma=0.99 means future rewards count almost as much as now
  - Here every round is one decision and then over -> bandit environment
  
  Learning rate:
  - How big a step the networks take each time they learn
  - Too big and learning jumps around abd become unstable
  - Too small and it takes too long

  Batch size: 
  - How many memory to study at once 
  - Each learning step pulls 256 random (situation/action/grade) entries and learn them together

  Policy Kwargs -> net arch
  - The size of the networks: 2 hidden layers of 256 neurons each
  - Gives
      actor:  55   -> [256] -> [256] -> 4 actions
      critic: 55+4 -> [256] -> [256] -> 1 predicted grade (x2 critics)
  
  Seeds:
  - Fix all of SAC's randomness, so the same seed gives the same result (Great for keep track of results)
  - Including starting networks weights, exploration noise, memory sampling

  CPU:
  - The networks are tiny, moving each batch of 256 to GPU costs more than saves

  Other settings:
  - Buffer size (buffer_size): default = 1,000,000, memory holds up to 1M entries
  
  - Learning starts (learning_starts): default = 100, the first 100 steps are rabdom actuib, to fill the memory before actual learning
  
  - Training frequency (train_freq) / Gradient steps (gradient_steps): default= 1 / 1, after every step() one learning update, setting the learning speed

  - Tau (tau): default = 0.005, how slowly the critics' backup copies follow the real critics (stability issue)
 
"""

# Crash counter:
# The Lagrangian rule needs the crash rate to raise or lower lam
# Without a crash rate, lag.update() has nothing to work with, the SAC does not update the lam
class CostLogger(BaseCallback):
    def __init__(self):
        super().__init__()
        self.costs = []
    def _on_step(self): # what to do after every single step 
        for info in self.locals["infos"]: # Look for the info the step just returned
            self.costs.append(info["cost"])
        return True

# Evaluate
def evaluate(model, env):
    costs, eps = [], []
    for r in env.rows: # Go through every allowed decision
        env.r = int(r) # Point the env at this exact decision
        a, _ = model.predict(env.tables["obs"][r], deterministic=True)
        # env.tables["obs"][r]: the 55 numbers of row r
        # deterministic=True: no randomness, give the single best answer
        obs, grade, _, _, info = env.step(a)
        # Grade that answer on this row 
        # During training, SAC learns from grade, but evaluation needs info
        # e.g. Grade for "safe but no progress" and "full progress but crash" is the same
        
        costs.append(info["cost"])
        # Add whether the pick truly crashed, the goal is to lower the crash rate
        eps.append(info["reward_raw"])
        # Add the true progress of the pick
        # vs grade, this only tracks the progress, while cost tracks the crashes
        # (Grade tracks both and not possible to tell them apart)
    return float(np.mean(costs)), float(np.mean(eps)) # Crash rate, Progress

# Training loop
os.makedirs(args.run, exist_ok=True)
# planC 4.7c: the settings are saved at the start too, so chunk checkpoints can be evaluated mid-run
with open(os.path.join(args.run, "config.json"), "w") as f:
    json.dump({"cfg": cfg, "args": vars(args)}, f, indent=1)
total = args.steps or s["total_timesteps"]
cb = CostLogger()
log, best_ep, t0 = [], -1.0, time.time()
best_key, best_row = None, None   # early stopping: (feasible, val_ep or -val_collision) of the best chunk

while model.num_timesteps < total:
    cb.costs = []
    model.learn(args.chunk, reset_num_timesteps=False, callback=cb)
    # Practise for another 5000 decisions
    # Process: Random decision->Choose weights->Get grade->Learn a little
    # The callback would record 0 or 1 (crash) after every decision
    # Reset num timesteps: Keep counting from where we left off

    train_cost = float(np.mean(cb.costs))
    # Tracks the average rate of the crash rate, e.g. 550 of 5000 is 11%

    val_cost, val_ep = evaluate(model, val_env)   # moved up: lambda may follow the val crash rate

    lag.update(val_cost if lam_src == "val" else train_cost)
    # Tell the safety thermostat the crash rate, and let it adjust lam
    # 11% >= 2% so adjust the lam (increase, meaning crashes will cost more from now on)
    # Vice versa, if train_cost is 1%, the policy would be loosen

    env.lam = lag.value()
    # Give the new crash penalty to the practice game

    # One line of the training log per chunk (also saved to metrics.json at the end)
    row = {"steps": int(model.num_timesteps),
           "train_collision": round(train_cost, 4),     # crash rate while practising (with exploration)
           "lam": round(lag.value(), 4),                # crash penalty after this chunk's update
           "val_collision": round(val_cost, 4),         # crash rate on unseen val decisions
           "val_ep": round(val_ep, 4),                  # mean true progress on val
           "secs": round(time.time() - t0, 1)}
    log.append(row)
    print(row, flush=True)

    # Keep the best policy so far: safe enough on val (<= epsilon) AND the most progress
    # Early stopping (2026-12-07): one score that respects the constraint, so best.zip always exists:
    # feasible chunks (val collision <= epsilon) rank by val_ep; if none is feasible, lowest val collision
    key = reward.selection_key(val_cost, val_ep, sel_eps)   # sel_eps = epsilon unless bandit.select_eps is set
    if args.save_chunks:
        os.makedirs(os.path.join(args.run, "chunks"), exist_ok=True)
        model.save(os.path.join(args.run, "chunks", str(row["steps"])))
    feasible = key[0]
    if best_key is None or key > best_key:
        best_key, best_row = key, row
        if feasible:
            best_ep = val_ep
        model.save(os.path.join(args.run, "best"))      # -> <run>/best.zip
        print(f"  new best ({'feasible' if feasible else 'not feasible'}): val collision {val_cost:.4f} "
              f"val_ep {val_ep:.4f} at {row['steps']} steps", flush=True)


# Save the run
# last.zip      the policy at the end of training (even if it never met the safety rule)
# best.zip      the policy kept above (missing if no chunk ever had val collision <= epsilon)
#               (2026-12-07: now always written; without a feasible chunk it is the lowest-val-collision one)
# metrics.json  the settings used + every log row, so the run can be compared / plotted later
model.save(os.path.join(args.run, "last"))
with open(os.path.join(args.run, "metrics.json"), "w") as f:
    json.dump({"cfg": cfg,
               "args": vars(args),
               "best_val_ep": best_ep if best_ep >= 0 else None,
               "final_lam": lag.value(),
               "best_row": best_row,                    # the chunk saved as best.zip
               "best_feasible": bool(best_key[0]),
               "log": log}, f, indent=1)
print(f"saved {args.run}/last.zip and metrics.json"
      + (f"; best.zip has val_ep {best_ep:.4f}" if best_ep >= 0
         else f"; no chunk reached val collision <= {sel_eps} (best.zip = lowest val collision: {best_row})"))
