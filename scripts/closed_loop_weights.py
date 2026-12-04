"""Step 7: drive the evaluation seeds closed loop with fixed vs learned weights. TEMPLATE.

    PYTHONPATH=. python scripts/closed_loop_weights.py --n 50 --policy runs/sac_c1_eps002/model.zip

Uses eval/closed_loop.run_episode unchanged, with selector = rl.weight_provider.AdaptiveGeometricSelector
and providers FixedWeights(NAVSIM) | FixedWeights(CMA-ES best) | PolicyWeights(model).
Seeds: configs/rl.yaml seeds.eval (900000+), never training seeds.
Report closed_loop_metrics: goal rate, collision rate, contacts while stopped, time.
TODO: build sim / planner / tracker / monitor like eval/closed_loop.py main; loop seeds x arms.
"""
raise SystemExit("closed_loop_weights.py: template, not implemented yet (docs/planC.md 4.7 step 7)")
