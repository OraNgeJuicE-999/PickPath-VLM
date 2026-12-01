"""Actor motion prediction from OBSERVABLE history only.

Never read ground-truth future trajectories here. That is what the expert scorer is for.
"""
from __future__ import annotations

from typing import List
from dataclasses import replace
import math

from ...common.types import ActorObservation, PredictedActor


def constant_velocity(actor: ActorObservation, horizon_s: float, dt: float) -> PredictedActor:
    """Baseline predictor: fit velocity from the last N history poses and extrapolate."""
    hist = actor.history
    if not hist:                    # never seen: nothing to predict
        return PredictedActor(actor_id=actor.actor_id, footprint=actor.footprint,
                              future=[], uncertainty_growth=0.0, t_now=0.0)

    if len(hist) < 2:               # seen once: no speed info -> stands still
        # One point is enough: DynamicChecker holds the last pose (np.interp clamps).
        # list() makes a copy, so changing the prediction never changes the observed history.
        return PredictedActor(actor_id=actor.actor_id, footprint=actor.footprint,
                              future=list(hist), uncertainty_growth=0.0, t_now=hist[0][0])

    t0, x0, y0, yaw0 = hist[0]
    tn, xn, yn, yawn = hist[-1]
    duration = tn - t0
    vx = (xn - x0) / duration
    vy = (yn - y0) / duration
    speed = math.hypot(vx, vy)
    yaw = math.atan2(vy, vx)
    if speed <= 0.05:
        speed = 0
        yaw = yawn

    steps = round(horizon_s / dt)          # range() needs an int: 2.0 / 0.5 -> 4
    future = [(tn, xn, yn, yaw)]           # a NEW list, starting at "now"; never touch actor.history
    for i in range(steps):
        t1, x1, y1, _ = future[-1]         # step forward from the last PREDICTED point
        future.append((t1 + dt, x1 + vx * dt, y1 + vy * dt, yaw))   # heading stays the same

    return PredictedActor(actor_id=actor.actor_id, footprint=actor.footprint,
                          future=future, uncertainty_growth=0.0, t_now=tn)    

def inflate_with_uncertainty(pred: PredictedActor, growth_m_per_s: float) -> PredictedActor:
    """Optional: grow the actor footprint with prediction time to be conservative."""
    return replace(pred, uncertainty_growth=growth_m_per_s)


def predict_all(actors: List[ActorObservation], horizon_s: float, dt: float,
                growth_m_per_s: float = 0.05) -> List[PredictedActor]:
    """Predict every actor. growth_m_per_s = planner.yaml prediction.uncertainty_growth_mps:
    each actor's radius grows by this much per second of look-ahead (0.05 -> +0.4 m at 8 s)."""
    preds = []
    for actor in actors:
        pred = constant_velocity(actor=actor, horizon_s=horizon_s, dt=dt)
        inf_pred = inflate_with_uncertainty(pred=pred, growth_m_per_s=growth_m_per_s)
        preds.append(inf_pred)

    return preds
