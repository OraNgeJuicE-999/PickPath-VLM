"""Step 0: confirm the 'pickpath' conda env has what the RL plan needs.

    conda activate pickpath && python scripts/check_env.py
"""
import importlib

for name in ["numpy", "scipy", "yaml", "torch", "gymnasium", "stable_baselines3", "cma", "matplotlib"]:
    try:
        m = importlib.import_module(name)
        print(f"  ok   {name:18s} {getattr(m, '__version__', '')}")
    except Exception as e:                      # noqa: BLE001
        print(f"  FAIL {name:18s} {e}")

import torch  # noqa: E402

print(f"cuda available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"gpu: {torch.cuda.get_device_name(0)}  capability {torch.cuda.get_device_capability(0)}")
    x = torch.randn(1024, 1024, device="cuda")
    print(f"matmul on gpu ok: {float((x @ x).sum()):.1f}")
import vlm_jetracer  # noqa: E402,F401

print("vlm_jetracer importable")
