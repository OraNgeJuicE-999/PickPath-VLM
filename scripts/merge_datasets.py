"""Step 1: merge several collect.py output dirs into one dataset dir.

    PYTHONPATH=. python3 scripts/merge_datasets.py --out data/v0 data/v0_parts/p0 data/v0_parts/p1 ...

Concatenates records.jsonl and privileged.jsonl, copies scenes/ and grids/. Refuses duplicate
record ids (two parts with overlapping seed ranges). Labels and splits are NOT merged: run
label.py and split.py on the merged dir.
"""
import argparse
import os
import shutil
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from vlm_jetracer.data.records import append_jsonl, read_jsonl  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("parts", nargs="+")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    for name in ("records.jsonl", "privileged.jsonl"):
        if os.path.exists(os.path.join(a.out, name)):
            raise SystemExit(f"{a.out}/{name} exists; merge into an empty dir")
    seen, n = set(), 0
    for part in a.parts:
        for name in ("records.jsonl", "privileged.jsonl"):
            path = os.path.join(part, name)
            if not os.path.exists(path):
                continue
            for rec in read_jsonl(path):
                if name == "records.jsonl":
                    if rec["record_id"] in seen:
                        raise SystemExit(f"duplicate record id {rec['record_id']} in {part}")
                    seen.add(rec["record_id"])
                    n += 1
                append_jsonl(os.path.join(a.out, name), rec)
        for sub in ("scenes", "grids", "frames"):
            src = os.path.join(part, sub)
            if os.path.isdir(src):
                shutil.copytree(src, os.path.join(a.out, sub), dirs_exist_ok=True)
    print(f"merged {len(a.parts)} parts: {n} records -> {a.out}")


if __name__ == "__main__":
    main()
