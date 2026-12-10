"""Step 4: reward and cost of ONE pick, graded with the TRUE table. TEMPLATE.

The reward measures OUTCOMES, not trajectory quality, and safety is a CONSTRAINT (CMDP), so the
only design number is epsilon (docs/planC.md 4.7):
    reward = true ep of the picked candidate (0..1)        efficiency
    cost   = 1 if the picked candidate truly collides else 0   safety
    train on  reward - lambda * cost;  lambda rises while the collision rate > epsilon, falls otherwise
"""
from __future__ import annotations
import numpy as np


def pick(pred_scores_row, mask_row) -> int:
    """Index of the candidate the scorer picks: argmax of the PREDICTED final scores over existing
    candidates. TODO: s = where(mask, scores, -inf); return int(argmax(s)) (ties -> lowest index =
    generator order)."""
    s = np.where(mask_row, pred_scores_row, -np.inf)
    return int(np.argmax(s)) # argmax gives the position of the largest number


def reward_and_cost(tables: dict, r: int, i: int) -> tuple:
    """(reward, cost) for record r, candidate slot i.
    TODO: reward = tables['true_gates'][r, i] * tables['true_scores'][r, i, 0]  (ep, 0 if truly gated out)
          cost   = float(tables['true_collides'][r, i])
    """
    reward = tables['true_gates'][r, i] * tables['true_scores'][r, i, 0]
    cost = float(tables['true_collides'][r, i])
    return (reward, cost)


def selection_key(val_cost: float, val_ep: float, eps: float) -> tuple:
    """Early-stopping score of one checkpoint (larger is better; compare tuples). Feasible checkpoints
    (val collision <= eps) beat every infeasible one and rank by val ep; infeasible ones rank by the
    lowest val collision (ties: higher ep), so there is always a best checkpoint."""
    feasible = val_cost <= eps
    return (feasible, val_ep if feasible else -val_cost, val_ep)


class Lagrangian:
    """lambda for the collision constraint. TODO:
    __init__(eps, lam0, lr); 
    update(mean_cost): lam = max(0, lam + lr * (mean_cost - eps)); 
    value()."""

    def __init__(self, eps: float, lam0: float = 1.0, lr: float = 0.05):
        self.eps = eps # Allowed crash rate
        self.lam0 = lam0
        self.lr = lr # Learning rate

    def update(self, mean_cost):
        self.lam0 = max(0, self.lam0 + self.lr * (mean_cost - self.eps))
        # UPDATE: How much the crash rate is hurting right now

    def value(self):
        return self.lam0