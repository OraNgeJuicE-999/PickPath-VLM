"""Step 2 tests for planning/subscores.py. They skip until the functions exist. TEMPLATE checks:

- clear road, one driving path + STOP: driving ep == 1, STOP ep < 0.5, all gates 1, ttc 1
- pedestrian standing ahead on the path: driving gate 0 (collides) and ttc 0; STOP gate 1
- pedestrian walking into the PARKED STOP car: STOP gate stays 1 (moving-only rule), clear < 1
- waiting path vs. driving path with nobody around: waiting ep < driving ep (fixed horizon)
- comfort: a tight turn at full speed -> 0; the same turn slowly -> 1
- pdm_scores: scaling all weights by 10 changes nothing (only ratios matter)
- pdm_scores: an invalid candidate (valid=False) scores 0 for any weights
"""
import pytest

subscores = pytest.importorskip("vlm_jetracer.planning.subscores")


def _implemented():
    try:
        subscores.clearance_score(1.0, {"clear_safe_m": 0.5})
        return True
    except NotImplementedError:
        return False


pytestmark = pytest.mark.skipif(not _implemented(), reason="subscores.py not implemented yet")


def test_placeholder():
    """Replace with the checks listed in the module docstring."""
    assert True
