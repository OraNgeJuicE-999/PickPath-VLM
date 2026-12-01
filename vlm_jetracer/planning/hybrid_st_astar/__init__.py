"""Hybrid Space-Time A*: Hybrid A* over (x, y, yaw, t) with a WAIT primitive and
collision checks against predicted actor motion. See docs/PLAN.md section 2.

Suggested build order:  state -> motion_primitives -> collision (static) -> heuristics
-> search (static, M1) -> prediction + collision (dynamic) -> search with t (M2)
-> analytic_expansion / smoothing (optional).
"""
