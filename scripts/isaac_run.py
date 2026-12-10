"""Headless (standalone) Isaac Sim launcher for the bridge: smoke test, data collection, tools.

Why standalone: inside the Kit GUI (Script Editor / MCP execute_script) Replicator refuses the
synchronous `rep.orchestrator.step()` that the bridge uses to render a FRESH camera frame at the
current pose ("can only be performed in a standalone workflow"), and annotators don't update while
the timeline is stopped. A standalone SimulationApp has neither problem and is faster (no UI).

Usage (repo root; never run two Isaac instances at once):
  ~/isaac_sim/bin/python3.12 -I scripts/isaac_run.py smoke [--modes kinematic,physics] [--seed 11]
  ~/isaac_sim/bin/python3.12 -I scripts/isaac_run.py collect -- --config configs/data_isaac.yaml --n 20 --out data/isaac_try
  ~/isaac_sim/bin/python3.12 -I scripts/isaac_run.py script <file.py> [args...]   # any script, app already up
Options before the sub-command: --gui (windowed instead of headless).
"""
import os
import runpy
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    argv = sys.argv[1:]
    headless = True
    if argv and argv[0] == "--gui":
        headless = False
        argv = argv[1:]
    if not argv:
        print(__doc__)
        sys.exit(2)
    cmd, rest = argv[0], argv[1:]
    os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")
    t0 = time.perf_counter()
    from isaacsim import SimulationApp
    app = SimulationApp({"headless": headless, "width": 1280, "height": 720})
    print(f"isaac_run: SimulationApp up in {time.perf_counter() - t0:.1f} s (headless={headless})", flush=True)
    os.chdir(REPO)
    if REPO not in sys.path:
        sys.path.insert(0, REPO)
    code = 0
    try:
        import omni.usd
        omni.usd.get_context().new_stage()
        app.update()
        if cmd == "smoke":
            modes, seed = "kinematic,physics", "11"
            for i, a in enumerate(rest):
                if a == "--modes":
                    modes = rest[i + 1]
                if a == "--seed":
                    seed = rest[i + 1]
            os.environ["ISAAC_SMOKE_MODES"] = modes
            os.environ["ISAAC_SMOKE_SEED"] = seed
            os.environ["ISAAC_BRIDGE_SMOKE_NO_RUN"] = "1"
            mod = runpy.run_path(os.path.join(REPO, "scripts", "isaac_bridge_smoke.py"))
            summary = mod["main"]()
            code = 0 if summary.get("passed") else 1
        elif cmd == "collect":
            if rest and rest[0] == "--":
                rest = rest[1:]
            from vlm_jetracer.data import collect
            collect.main(rest)
        elif cmd == "script":
            sys.argv = rest
            runpy.run_path(rest[0], run_name="__main__")
        else:
            print(f"isaac_run: unknown command {cmd!r}")
            code = 2
    except SystemExit as exc:
        code = exc.code if isinstance(exc.code, int) else 1
    except Exception:  # noqa: BLE001
        import traceback
        traceback.print_exc()
        code = 1
    finally:
        print(f"isaac_run: {cmd} finished (exit {code}) after {time.perf_counter() - t0:.1f} s", flush=True)
        sys.stdout.flush()
        app.close()
    os._exit(code)


if __name__ == "__main__":
    main()
