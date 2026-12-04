"""Step 7: give the scorer its weights at each closed-loop decision. TEMPLATE.

Closed loop needs no change in eval/closed_loop.run_episode: it already calls a selector. An
AdaptiveGeometricSelector wraps vlm.selector.GeometricSelector, and at each decision asks a provider
for weights, then scores the candidates with subscores.subscore_table (PREDICTED futures) +
pdm_scores, and returns the best valid uid.

Providers:
    FixedWeights(w)                      .weights(obs) -> w
    PolicyWeights(sb3_model, cfg)        .weights(obs) -> action_to_weights(model.predict(feat, deterministic=True))
                                         feat = features.observation built from the live Observation
"""
from __future__ import annotations


class FixedWeights:
    def __init__(self, weights):
        """TODO: store np.asarray(weights, float)."""
        raise NotImplementedError

    def weights(self, obs):
        raise NotImplementedError


class PolicyWeights:
    def __init__(self, model_path: str, cfg: dict):
        """TODO: from stable_baselines3 import SAC; self.model = SAC.load(model_path)."""
        raise NotImplementedError

    def weights(self, obs):
        """TODO: feature vector from the live Observation (same as features.observation, but from
        obs instead of a record dict) -> model.predict -> weights."""
        raise NotImplementedError


class AdaptiveGeometricSelector:
    """Selector interface used by run_episode: select(obs, candidates) -> uid or None.
    TODO: preds = predict_all(obs.actors, ...); table = subscore_table(cands, preds, obs.grid, obs.goal, cfg);
          s = pdm_scores(table, provider.weights(obs)); return the best uid among valid candidates."""

    def __init__(self, provider, cfg: dict, prediction_cfg: dict):
        raise NotImplementedError
