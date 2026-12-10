"""TEMPORARY EXPERIMENT SCRIPT: zero-shot prompt ablation for Qwen2.5-VL-7B on isaac_v0 val.

This is NOT the project backbone. It calls transformers directly and does not import the user's
vlm/prompts.py, vlm/backbone/*.py, dataset.py, selector.py, ... (they are the user's to write).
It exists only to choose the SYSTEM_PROMPT / USER_TEMPLATE text recommended in docs/prompt_design.md.
Delete it (or keep it as a record) once the user's own prompts.py + qwen_vl.py exist.

    # 1. build the scene-disjoint dev / confirm subsets of val (never test / final_test)
    PYTHONPATH=. python scripts/prompt_ablation.py split
    # 2. run candidates on a half (raw outputs -> results/prompt_ablation/<half>/<cand>.jsonl)
    PYTHONPATH=. python scripts/prompt_ablation.py run --half dev --cands P1 P2 P3
    # 3. metrics table (md + json) from the raw outputs
    PYTHONPATH=. python scripts/prompt_ablation.py summarize --half dev

Uses only `inputs` and the image of each sample in the prompt; `target` is used only for metrics and
`meta` only for stratification (n_driving), never in a prompt.
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import os
import random
import re
import statistics
import sys
import time
from typing import Dict, List, Optional

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from vlm_jetracer.vlm.parse_output import extract_reason, parse  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VLM_DIR = os.path.join(ROOT, "data", "isaac_v0", "vlm")
OUT_DIR = os.path.join(ROOT, "results", "prompt_ablation")
MODEL_ID = "Qwen/Qwen2.5-VL-7B-Instruct"
BANNED = ("collide", "collision", "best_uid", "acceptable", "gt_", "ground truth", "future", "score")
SCENE_WORDS = ("pedestrian", "people", "person", "human", "box", "obstacle", "wall", "car ", "vehicle",
               "kerb", "curb", "sidewalk", "crate")

# ----------------------------------------------------------------------------------------------
# Prompt candidates. Each differs from P1 in ONE thing.
# ----------------------------------------------------------------------------------------------
IMG_DESCRIPTIVE = (
    "You are a small wheeled robot. You see the world only through your front camera. "
    "Candidate paths are drawn on the camera image as coloured lines on the floor. "
    "Every line starts at the bottom of the image, where you are, and shows where you would drive. "
    "Each path has a letter, placed where the first visible stretch of its line ends. "
    "Parts of a path that are hidden behind something are not drawn. "
    "The colours are random and mean nothing. "
    "Your goal is not drawn; its position is given in the text. "
    "STOP means staying where you are; it has no line.")
IMG_DESCRIPTIVE_BOX = IMG_DESCRIPTIVE.replace(
    "Each path has a letter, placed where the first visible stretch of its line ends. ",
    "Each path has a letter on a small white label, drawn in the line's colour and placed where "
    "the first visible stretch of the line ends. ")
assert IMG_DESCRIPTIVE_BOX != IMG_DESCRIPTIVE
IMG_MINIMAL = (
    "You are a small wheeled robot looking through your front camera. "
    "The coloured lines on the floor, each with a letter, are paths you could drive "
    "(colours mean nothing). STOP means staying where you are.")
PRIORITY = (
    " Pick the option that keeps you safe first: look at anything in or near each path, "
    "including anything that may be moving. Among safe options, pick the one that makes "
    "the most progress toward the goal.")
PRIORITY_NONE = " Pick the option you would take."
PRIORITY_STOP = PRIORITY + " If no path looks safe, choose STOP."

FMT_LETTER = "Answer with only the letter of your choice, or STOP."
FMT_REASON = ('Answer in JSON: {"reason": "<one short sentence>", "choice": "<letter or STOP>"}.')
FMT_TOP2 = ("Give your two best options, best first, separated by a comma (for example: X, STOP).")
FMT_TOP2_JSON = ('Give your two best options as JSON: '
                 '{"choice": "<best>", "second": "<second best, a different option>"}.')
FMT_TOP2_REASON = ('Give your two best options as JSON: {"reason": "<one short sentence>", '
                   '"choice": "<best>", "second": "<second best, a different option>"}.')


def _side(b: float) -> str:
    if abs(b) < 0.5:
        return "straight ahead"
    n = round(abs(b))
    return f"{n} degree{'' if n == 1 else 's'} to your {'left' if b > 0 else 'right'}"


def goal_polar(inp) -> str:
    g = inp["goal"]
    return f"The goal is {g['distance_m']:.1f} m away, {_side(g['bearing_deg'])}."


def goal_cart(inp) -> str:
    g = inp["goal"]
    lr = "left" if g["left_m"] >= 0 else "right"
    return f"The goal is {g['forward_m']:.1f} m ahead and {abs(g['left_m']):.1f} m to your {lr}."


def goal_polar_px(inp) -> str:
    s = goal_polar(inp)
    px = inp["goal"].get("in_view_px")
    if px:
        s += f" In the image it is at pixel (x={px[0]:.0f}, y={px[1]:.0f}) of 640x480."
    else:
        s += " It is outside the camera view."
    return s


def options_text(inp) -> str:
    return ", ".join(inp["options"])


def options_text_desc(inp) -> str:
    d = [o for o in inp["options"] if o != "STOP"]
    if not d:
        return "STOP (stay where you are)"
    return (f"path{'s' if len(d) > 1 else ''} {', '.join(d)} (drawn in the image), "
            "or STOP (stay where you are)")


def hidden_note(inp) -> str:
    h = inp.get("hidden_letters") or []
    if not h:
        return ""
    if len(h) == 1:
        return f"Path {h[0]} is not visible in the image.\n"
    return f"Paths {', '.join(h)} are not visible in the image.\n"


CANDS = {
    # name: (system, goal_fn, hidden?, format, top_k)
    "P1": dict(system=IMG_DESCRIPTIVE + PRIORITY, goal=goal_polar, hidden=False, fmt=FMT_LETTER, top_k=1),
    "P2": dict(system=IMG_MINIMAL + PRIORITY, goal=goal_polar, hidden=False, fmt=FMT_LETTER, top_k=1),
    "P3": dict(system=IMG_DESCRIPTIVE + PRIORITY_NONE, goal=goal_polar, hidden=False, fmt=FMT_LETTER, top_k=1),
    "P4": dict(system=IMG_DESCRIPTIVE + PRIORITY, goal=goal_cart, hidden=False, fmt=FMT_LETTER, top_k=1),
    "P5": dict(system=IMG_DESCRIPTIVE + PRIORITY, goal=goal_polar, hidden=True, fmt=FMT_LETTER, top_k=1),
    "P6": dict(system=IMG_DESCRIPTIVE + PRIORITY, goal=goal_polar, hidden=False, fmt=FMT_REASON, top_k=1),
    "P7": dict(system=IMG_DESCRIPTIVE + PRIORITY, goal=goal_polar, hidden=False, fmt=FMT_TOP2, top_k=2),
    "P9": dict(system=IMG_DESCRIPTIVE + PRIORITY_STOP, goal=goal_polar, hidden=False, fmt=FMT_LETTER, top_k=1),
    "P10": dict(system=IMG_DESCRIPTIVE + PRIORITY, goal=goal_polar, hidden=False, fmt=FMT_LETTER, top_k=1,
                opts=options_text_desc),
    "P11": dict(system=IMG_DESCRIPTIVE_BOX + PRIORITY, goal=goal_polar, hidden=False, fmt=FMT_LETTER, top_k=1),
    "P12": dict(system=IMG_DESCRIPTIVE + PRIORITY, goal=goal_polar_px, hidden=False, fmt=FMT_LETTER, top_k=1,
                opts=options_text_desc),
    "P13": dict(system=IMG_DESCRIPTIVE + PRIORITY, goal=goal_polar_px, hidden=False, fmt=FMT_TOP2_JSON, top_k=2,
                opts=options_text_desc),
    "P14": dict(system=IMG_DESCRIPTIVE + PRIORITY, goal=goal_polar_px, hidden=False, fmt=FMT_TOP2_REASON,
                top_k=2, opts=options_text_desc),
    "P15": dict(system=IMG_DESCRIPTIVE + PRIORITY, goal=goal_polar_px, hidden=False, fmt=FMT_REASON, top_k=1,
                opts=options_text_desc),
    "P16": dict(system=IMG_DESCRIPTIVE + PRIORITY, goal=goal_polar_px, hidden=False, fmt=FMT_REASON, top_k=1),
    "P17": dict(system=IMG_DESCRIPTIVE + PRIORITY, goal=goal_polar_px, hidden=False, fmt=FMT_TOP2_JSON, top_k=2),
    "P18": dict(system=IMG_DESCRIPTIVE + PRIORITY, goal=goal_polar_px, hidden=False, fmt=FMT_TOP2_REASON, top_k=2),
    "P8": dict(system=IMG_DESCRIPTIVE + PRIORITY, goal=goal_polar_px, hidden=False, fmt=FMT_LETTER, top_k=1),
}


def user_text(c, inp) -> str:
    speed = inp["ego_speed_mps"]
    return (f"{c['goal'](inp)} Your speed is {speed:.1f} m/s.\n"
            f"Options: {c.get('opts', options_text)(inp)}.\n"
            f"{hidden_note(inp) if c['hidden'] else ''}"
            f"{c['fmt']}")


def audit(name: str) -> List[str]:
    c = CANDS[name]
    probs = []
    text = (c["system"] + " " + c["fmt"]).lower()
    for w in BANNED + SCENE_WORDS:
        if w in text:
            probs.append(f"{name}: mentions {w!r}")
    return probs


# ----------------------------------------------------------------------------------------------
# Data / split
# ----------------------------------------------------------------------------------------------
def load_val() -> List[dict]:
    with open(os.path.join(VLM_DIR, "val.jsonl")) as f:
        return [json.loads(l) for l in f]


def stratum(s) -> str:
    nd = s["meta"]["n_driving"]
    st = s["target"]["answer_letter"] == "STOP"
    if nd == 0:
        return "only_stop"
    return f"{'1' if nd == 1 else '2+'}drv_{'stop' if st else 'drive'}"


QUOTA = {"only_stop": 10, "1drv_drive": 125, "1drv_stop": 999, "2+drv_drive": 145, "2+drv_stop": 999}


def cmd_split(args):
    S = load_val()
    scenes = sorted({s["scene_hash"] for s in S})
    rng = random.Random(20261210)
    rng.shuffle(scenes)
    halves = {"dev": set(scenes[0::2]), "confirm": set(scenes[1::2])}
    out = {"val_strata": dict(collections.Counter(stratum(s) for s in S)), "halves": {}}
    for h, sc in halves.items():
        pool = collections.defaultdict(list)
        for s in S:
            if s["scene_hash"] in sc:
                pool[stratum(s)].append(s["sample_id"])
        ids = []
        for k, lst in sorted(pool.items()):
            rng2 = random.Random(f"{h}-{k}")
            lst = sorted(lst)
            rng2.shuffle(lst)
            ids += lst[:QUOTA[k]]
        out["halves"][h] = {"scenes": sorted(sc), "sample_ids": sorted(ids),
                            "pool_strata": {k: len(v) for k, v in pool.items()},
                            "strata": dict(collections.Counter(
                                stratum(s) for s in S if s["sample_id"] in set(ids)))}
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(os.path.join(OUT_DIR, "split.json"), "w") as f:
        json.dump(out, f, indent=1)
    for h in halves:
        print(h, out["halves"][h]["strata"], "n =", len(out["halves"][h]["sample_ids"]))


def load_half(half: str, vlm_dir: str = VLM_DIR) -> List[dict]:
    with open(os.path.join(OUT_DIR, "split.json")) as f:
        ids = set(json.load(f)["halves"][half]["sample_ids"])
    with open(os.path.join(vlm_dir, "val.jsonl")) as f:
        S = [json.loads(l) for l in f]
    # a re-rendered shuffle has sample ids "<record>_s<k>": match on record id
    rid = {i.rsplit("_s", 1)[0] for i in ids}
    return [s for s in S if s["record_id"] in rid]


# ----------------------------------------------------------------------------------------------
# Model
# ----------------------------------------------------------------------------------------------
class Model:
    def __init__(self):
        import torch
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
        self.torch = torch
        self.proc = AutoProcessor.from_pretrained(MODEL_ID)
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            MODEL_ID, dtype=torch.bfloat16, device_map="cuda", attn_implementation="sdpa").eval()
        tok = self.proc.tokenizer
        self.first_tok = {}
        for o in ("A", "B", "C", "D", "STOP"):
            self.first_tok[o] = tok.encode(o, add_special_tokens=False)[0]
        assert len(set(self.first_tok.values())) == len(self.first_tok), self.first_tok

    def _inputs(self, system: str, user: str, image, prefix: str = ""):
        msgs = [{"role": "system", "content": [{"type": "text", "text": system}]},
                {"role": "user", "content": [{"type": "image", "image": image},
                                             {"type": "text", "text": user}]}]
        text = self.proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True) + prefix
        return self.proc(text=[text], images=[image], return_tensors="pt").to("cuda")

    def generate(self, system, user, image, max_new_tokens):
        torch = self.torch
        inp = self._inputs(system, user, image)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            out = self.model.generate(**inp, max_new_tokens=max_new_tokens, do_sample=False,
                                      temperature=None, top_p=None, top_k=None)
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        text = self.proc.batch_decode(out[:, inp["input_ids"].shape[1]:], skip_special_tokens=True)[0]
        return text, dt, int(inp["input_ids"].shape[1])

    def score(self, system, user, image, options, prefix=""):
        """log-prob of each option's first token as the next token after `prefix` (one prefill)."""
        torch = self.torch
        inp = self._inputs(system, user, image, prefix)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            logits = self.model(**inp).logits[0, -1].float()
        lp = torch.log_softmax(logits, -1)
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        return {o: float(lp[self.first_tok[o]]) for o in options}, dt


def parse_top2(text: str, valid: List[str]):
    """top_k = 2 answers: 'B, STOP', JSON list, or JSON {"choice": .., "second": ..}. (list or None, ok)."""
    for mm in re.finditer(r"\{[^{}]*\}", text, flags=re.S):
        try:
            obj = json.loads(mm.group(0))
        except (ValueError, TypeError):
            continue
        if isinstance(obj, dict) and isinstance(obj.get("choice"), str) and isinstance(obj.get("second"), str):
            a, ok_a = parse(obj["choice"], valid)
            b, ok_b = parse(obj["second"], valid)
            if ok_a and ok_b and a != b:
                return [a, b], True
            return ([a] if ok_a else None), False
    m = re.search(r"\[([^\[\]]*)\]", text)
    body = m.group(1) if m else text
    parts = [p for p in re.split(r"[,\n;]| and ", body) if p.strip()]
    ids = []
    for p in parts:
        v, ok = parse(p, valid)
        if ok and v not in ids:
            ids.append(v)
    return (ids[:2], True) if len(ids) >= 2 else (ids or None, False)


def cmd_run(args):
    from PIL import Image
    vlm_dir = args.vlm_dir or VLM_DIR
    S = load_half(args.half, vlm_dir)
    if args.limit:
        S = S[:args.limit]
    for c in args.cands:
        probs = audit(c)
        if probs:
            sys.exit("audit failed: " + "; ".join(probs))
    m = Model()
    tag = args.half + (f"_{args.tag}" if args.tag else "")
    os.makedirs(os.path.join(OUT_DIR, tag), exist_ok=True)
    for cname in args.cands:
        c = CANDS[cname]
        path = os.path.join(OUT_DIR, tag, f"{cname}.jsonl")
        t_start = time.time()
        with open(path, "w") as f:
            for i, s in enumerate(S):
                inp = s["inputs"]
                img = Image.open(os.path.join(vlm_dir, s["image"])).convert("RGB")
                user = user_text(c, inp)
                opts = inp["options"]
                max_new = 96 if "reason" in c["fmt"] else (32 if "{" in c["fmt"] else 12)
                text, t_gen, n_tok = m.generate(c["system"], user, img, max_new)
                rec = dict(sample_id=s["sample_id"], record_id=s["record_id"],
                           scene_hash=s["scene_hash"], stratum=stratum(s), level=s["level"],
                           options=opts, hidden_letters=inp["hidden_letters"],
                           answer=s["target"]["answer_letter"],
                           acceptable=s["target"]["acceptable_letters"],
                           answer_visible=s["target"]["answer_visible"],
                           raw=text, t_gen=t_gen, n_prompt_tokens=n_tok)
                if c["top_k"] == 1:
                    rec["parsed"], rec["parse_ok"] = parse(text, opts)
                    rec["reason"] = extract_reason(text)
                    prefix = None
                    if "reason" in c["fmt"]:
                        mm = re.search(r'"choice"\s*:\s*"', text)
                        if mm:
                            prefix = text[:mm.end()]
                    else:
                        prefix = ""
                    if prefix is not None:
                        sc, t_sc = m.score(c["system"], user, img, opts, prefix)
                        rec["scores"], rec["t_score"] = sc, t_sc
                        rec["score_pick"] = max(sc, key=sc.get)
                else:
                    rec["parsed"], rec["parse_ok"] = parse_top2(text, opts)
                f.write(json.dumps(rec) + "\n")
                if i % 50 == 0:
                    print(f"[{cname}] {i}/{len(S)} {time.time() - t_start:.0f}s  raw={text!r}", flush=True)
        print(f"[{cname}] done {len(S)} in {time.time() - t_start:.0f}s -> {path}", flush=True)


# ----------------------------------------------------------------------------------------------
# Metrics
# ----------------------------------------------------------------------------------------------
def _weights(rows, val_strata):
    n_sub = collections.Counter(r["stratum"] for r in rows)
    tot = sum(val_strata.values())
    return [val_strata[r["stratum"]] / tot / n_sub[r["stratum"]] for r in rows]


def metrics(rows, pick_key, val_strata) -> Dict:
    """pick_key: 'parsed' (generate + parse) or 'score_pick' (constrained choice) or a callable."""
    def pick(r):
        return pick_key(r) if callable(pick_key) else r.get(pick_key)
    out = {"n": len(rows)}
    picks = [pick(r) for r in rows]
    out["parse_rate"] = sum(p is not None for p in picks) / len(rows)
    ex = [p == r["answer"] for p, r in zip(picks, rows)]
    safe = [p in r["acceptable"] for p, r in zip(picks, rows)]
    w = _weights(rows, val_strata)
    out["acc"] = sum(ex) / len(rows)
    out["safe"] = sum(safe) / len(rows)
    out["acc_w"] = sum(wi * e for wi, e in zip(w, ex)) / sum(w)
    out["safe_w"] = sum(wi * e for wi, e in zip(w, safe)) / sum(w)
    for name, cond in (("2drv", lambda r: r["stratum"].startswith("2+")),
                       ("1drv", lambda r: r["stratum"].startswith("1drv")),
                       ("hidden_ans", lambda r: not r["answer_visible"]),
                       ("drive_ans", lambda r: r["answer"] != "STOP" and r["stratum"] != "only_stop")):
        idx = [i for i, r in enumerate(rows) if cond(r)]
        out[f"n_{name}"] = len(idx)
        out[f"acc_{name}"] = sum(ex[i] for i in idx) / len(idx) if idx else float("nan")
        out[f"safe_{name}"] = sum(safe[i] for i in idx) / len(idx) if idx else float("nan")
    # STOP recall / precision, excluding only-STOP records (trivial)
    idx = [i for i, r in enumerate(rows) if r["stratum"] != "only_stop"]
    tp = sum(1 for i in idx if picks[i] == "STOP" and rows[i]["answer"] == "STOP")
    pos = sum(1 for i in idx if rows[i]["answer"] == "STOP")
    pp = sum(1 for i in idx if picks[i] == "STOP")
    out["stop_recall"] = tp / pos if pos else float("nan")
    out["stop_precision"] = tp / pp if pp else float("nan")
    out["stop_pick_rate"] = pp / len(idx)
    out["only_stop_acc"] = (sum(ex[i] for i, r in enumerate(rows) if r["stratum"] == "only_stop")
                            / max(1, sum(r["stratum"] == "only_stop" for r in rows)))
    # letter-position bias on >= 2-driving records: pick rate by letter vs label rate
    idx2 = [i for i, r in enumerate(rows) if r["stratum"].startswith("2+")]
    pc = collections.Counter(picks[i] for i in idx2)
    lc = collections.Counter(rows[i]["answer"] for i in idx2)
    out["pick_by_letter_2drv"] = {k: round(pc[k] / len(idx2), 3) for k in ("A", "B", "C", "STOP", None)
                                  if pc[k]}
    out["label_by_letter_2drv"] = {k: round(lc[k] / len(idx2), 3) for k in ("A", "B", "C", "STOP")
                                   if lc[k]}
    out["per_stratum_acc"] = {}
    for k in sorted({r["stratum"] for r in rows}):
        ii = [i for i, r in enumerate(rows) if r["stratum"] == k]
        out["per_stratum_acc"][k] = {"n": len(ii), "acc": round(sum(ex[i] for i in ii) / len(ii), 3),
                                     "safe": round(sum(safe[i] for i in ii) / len(ii), 3)}
    return out


def _auroc(pos: List[float], neg: List[float]) -> float:
    if not pos or not neg:
        return float("nan")
    wins = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg)
    return wins / (len(pos) * len(neg))


def signal_metrics(rows) -> Dict:
    """How much the option log-probs carry, independent of the argmax / letter bias:
    STOP AUROC = does log p(STOP) - max log p(drive) rank STOP-labelled records higher (records with
    >= 1 driving option); 2drv_debiased_acc = argmax after subtracting each letter's mean log-prob on
    the >= 2-driving records (contextual-calibration style, leave-one-out not applied: diagnostic only)."""
    have = [r for r in rows if r.get("scores") and r["stratum"] != "only_stop"]
    out = {}
    if not have:
        return out
    margin = lambda r: r["scores"]["STOP"] - max(v for k, v in r["scores"].items() if k != "STOP")  # noqa
    out["stop_auroc"] = _auroc([margin(r) for r in have if r["answer"] == "STOP"],
                               [margin(r) for r in have if r["answer"] != "STOP"])
    two = [r for r in have if r["stratum"].startswith("2+")]
    if two:
        mean = collections.defaultdict(list)
        for r in two:
            for k, v in r["scores"].items():
                mean[k].append(v)
        mean = {k: sum(v) / len(v) for k, v in mean.items()}
        ok = 0
        for r in two:
            d = {k: v - mean[k] for k, v in r["scores"].items() if k != "STOP"}
            ok += max(d, key=d.get) == r["answer"]
        out["2drv_debiased_acc"] = ok / len(two)
        out["2drv_debiased_safe"] = sum(
            max({k: v - mean[k] for k, v in r["scores"].items() if k != "STOP"},
                key=lambda k, r=r: r["scores"][k] - mean[k]) in r["acceptable"] for r in two) / len(two)
    return out


def baselines(rows, val_strata) -> Dict:
    def first_drive(r):
        d = [o for o in r["options"] if o != "STOP"]
        return d[0] if d else "STOP"
    res = {"always_first_letter": metrics(rows, first_drive, val_strata),
           "always_stop": metrics(rows, lambda r: "STOP", val_strata)}
    # random: expectation over uniform picks, (a) among all options, (b) among driving options
    for name, pool in (("random_any", lambda r: r["options"]),
                       ("always_drive_random", lambda r: [o for o in r["options"] if o != "STOP"] or ["STOP"])):
        acc = []
        for k in range(200):
            rng = random.Random(k)
            acc.append(metrics(rows, lambda r: rng.choice(pool(r)), val_strata))
        avg = {}
        for key, v in acc[0].items():
            if isinstance(v, float):
                vals = [a[key] for a in acc if not (isinstance(a[key], float) and math.isnan(a[key]))]
                avg[key] = sum(vals) / len(vals) if vals else float("nan")
            elif isinstance(v, int):
                avg[key] = v
        res[name] = avg
    return res


COLS = [("parse_rate", "parse"), ("acc", "acc"), ("safe", "safe"), ("acc_w", "acc_w"),
        ("safe_w", "safe_w"), ("acc_2drv", "acc 2drv"), ("safe_2drv", "safe 2drv"),
        ("acc_1drv", "acc 1drv"), ("acc_drive_ans", "acc drive-ans"), ("stop_recall", "STOP rec"),
        ("stop_precision", "STOP prec"), ("stop_pick_rate", "STOP pick"),
        ("acc_hidden_ans", "acc hidden-ans"), ("stop_auroc", "STOP AUROC"),
        ("2drv_debiased_acc", "2drv debiased acc")]


def _fmt(v):
    if isinstance(v, float):
        return "nan" if math.isnan(v) else f"{v:.3f}"
    return str(v)


def cmd_summarize(args):
    with open(os.path.join(OUT_DIR, "split.json")) as f:
        val_strata = json.load(f)["val_strata"]
    d = os.path.join(OUT_DIR, args.half)
    summary = {"half": args.half, "candidates": {}, "baselines": None}
    lines = [f"# Prompt ablation, {args.half}\n"]
    hdr = "| candidate | mode | " + " | ".join(c[1] for c in COLS) + " | pick A/B/C/STOP (2drv) | med t (s) |"
    lines += [hdr, "|" + "---|" * (len(COLS) + 4)]
    rows0 = None
    for fn in sorted(os.listdir(d)):
        if not fn.endswith(".jsonl"):
            continue
        cname = fn[:-6]
        rows = [json.loads(l) for l in open(os.path.join(d, fn))]
        rows0 = rows0 or rows
        entry = {}
        top_k = CANDS.get(cname.split("_")[0], {}).get("top_k", 1)
        if top_k == 2:
            n = len(rows)
            ok = sum(r["parse_ok"] for r in rows)
            first = lambda r: (r["parsed"] or [None])[0]  # noqa: E731
            m1 = metrics(rows, first, val_strata)
            in2 = sum(1 for r in rows if r["parsed"] and r["answer"] in r["parsed"]) / n
            safe2 = sum(1 for r in rows if r["parsed"] and any(p in r["acceptable"] for p in r["parsed"])) / n
            entry["generate"] = dict(m1, top2_parse_rate=ok / n, top2_contains_answer=in2,
                                     top2_contains_safe=safe2,
                                     med_t_gen=statistics.median(r["t_gen"] for r in rows))
            lines.append(f"| {cname} (top2: parse {ok / n:.3f}, answer in top2 {in2:.3f}, safe in top2 "
                         f"{safe2:.3f}; cols = 1st pick) | gen | "
                         + " | ".join(_fmt(m1.get(c[0], float("nan"))) for c in COLS)
                         + f" | {m1['pick_by_letter_2drv']} | {entry['generate']['med_t_gen']:.3f} |")
        else:
            for mode, key, tk in (("gen", "parsed", "t_gen"), ("logp", "score_pick", "t_score")):
                have = [r for r in rows if key in r and tk in r]
                if not have:
                    continue
                mm = metrics(rows, key, val_strata)
                mm["med_t"] = statistics.median(r[tk] for r in have)
                mm["n_with_scores"] = len(have)
                if mode == "logp":
                    mm.update(signal_metrics(have))
                entry["generate" if mode == "gen" else "logprob"] = mm
                lines.append(f"| {cname} | {mode} | " + " | ".join(_fmt(mm.get(c[0], float("nan"))) for c in COLS)
                             + f" | {mm['pick_by_letter_2drv']} | {mm['med_t']:.3f} |")
        summary["candidates"][cname] = entry
    if rows0:
        b = baselines(rows0, val_strata)
        summary["baselines"] = b
        for k, mm in b.items():
            lines.append(f"| baseline {k} | - | " + " | ".join(_fmt(mm.get(c[0], float('nan'))) for c in COLS)
                         + f" | {mm.get('pick_by_letter_2drv', '')} | - |")
        st = collections.Counter(r["stratum"] for r in rows0)
        lines.append(f"\nSamples: {len(rows0)}; strata {dict(st)}; val strata {val_strata}.")
    lines.append("\nacc = exact match; safe = pick in the acceptable set; _w = re-weighted to the val "
                 "stratum distribution; 2drv / 1drv = records with >= 2 / exactly 1 driving option; "
                 "STOP rec / prec exclude only-STOP records; gen = generate + parse_output.parse; "
                 "logp = argmax of next-token log-prob over the offered options; med t = median seconds "
                 "per decision (generate incl. prefill, or one prefill for logp).")
    with open(os.path.join(OUT_DIR, f"summary_{args.half}.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    with open(os.path.join(OUT_DIR, f"summary_{args.half}.json"), "w") as f:
        json.dump(summary, f, indent=1)
    print("\n".join(lines))


def cmd_ci(args):
    """Scene-cluster bootstrap 95 % CIs of the key metrics, and paired differences vs --ref."""
    d = os.path.join(OUT_DIR, args.half)
    data = {}
    for fn in sorted(os.listdir(d)):
        if fn.endswith(".jsonl") and CANDS.get(fn[:-6], {}).get("top_k", 1) == 1:
            data[fn[:-6]] = {r["sample_id"]: r for r in map(json.loads, open(os.path.join(d, fn)))}
    ids = sorted(next(iter(data.values())))
    scenes = sorted({data[next(iter(data))][i]["scene_hash"] for i in ids})
    by_scene = collections.defaultdict(list)
    for i in ids:
        by_scene[data[next(iter(data))][i]["scene_hash"]].append(i)

    def key_metrics(rows):
        two = [r for r in rows if r["stratum"].startswith("2+")]
        stop = [r for r in rows if r["answer"] == "STOP" and r["stratum"] != "only_stop"]
        drv = [r for r in rows if r["answer"] != "STOP" and r["stratum"] != "only_stop"]
        f = lambda xs, c: sum(map(c, xs)) / len(xs) if xs else float("nan")  # noqa: E731
        return {"safe_2drv": f(two, lambda r: r["parsed"] in r["acceptable"]),
                "acc_2drv": f(two, lambda r: r["parsed"] == r["answer"]),
                "stop_recall": f(stop, lambda r: r["parsed"] == "STOP"),
                "acc_drive_ans": f(drv, lambda r: r["parsed"] == r["answer"])}
    rng = random.Random(0)
    boots = collections.defaultdict(lambda: collections.defaultdict(list))
    for b in range(args.n_boot):
        samp = [rng.choice(scenes) for _ in scenes]
        sel = [i for sc in samp for i in by_scene[sc]]
        ref = key_metrics([data[args.ref][i] for i in sel]) if args.ref in data else None
        for c in data:
            km = key_metrics([data[c][i] for i in sel])
            for k, v in km.items():
                boots[c][k].append(v)
                if ref:
                    boots[c]["d_" + k].append(v - ref[k])
    out = {}
    lines = [f"| candidate | " + " | ".join(["safe 2drv", "acc 2drv", "STOP recall", "acc drive-ans"]) +
             f" | d safe 2drv vs {args.ref} | d STOP rec vs {args.ref} |", "|---" * 7 + "|"]
    for c in data:
        full = key_metrics(list(data[c].values()))
        ci = {}
        for k, v in boots[c].items():
            v = sorted(x for x in v if not math.isnan(x))
            ci[k] = (v[int(0.025 * len(v))], v[int(0.975 * len(v)) - 1]) if v else (float("nan"),) * 2
        out[c] = {"point": full, "ci95": ci}
        cell = lambda k: f"{full[k]:.3f} [{ci[k][0]:.2f}, {ci[k][1]:.2f}]"  # noqa: E731
        dcell = lambda k: (f"[{ci['d_' + k][0]:+.2f}, {ci['d_' + k][1]:+.2f}]" if 'd_' + k in ci else "-")  # noqa
        lines.append(f"| {c} | " + " | ".join(cell(k) for k in ("safe_2drv", "acc_2drv", "stop_recall",
                                                                 "acc_drive_ans"))
                     + f" | {dcell('safe_2drv')} | {dcell('stop_recall')} |")
    with open(os.path.join(OUT_DIR, f"ci_{args.half}.json"), "w") as f:
        json.dump(out, f, indent=1)
    with open(os.path.join(OUT_DIR, f"ci_{args.half}.md"), "w") as f:
        f.write(f"Scene-cluster bootstrap ({args.n_boot} resamples of {len(scenes)} scenes), generate+parse picks.\n\n"
                + "\n".join(lines) + "\n")
    print("\n".join(lines))


def cmd_consistency(args):
    """Same records, two letter / colour shuffles: does the model pick the same PATH (uid via meta,
    analysis only) or the same LETTER? Also accuracy per shuffle and of the 2-shuffle vote."""
    def load(tag, vdir):
        meta = {}
        with open(os.path.join(vdir, "val.jsonl")) as f:
            for l in f:
                x = json.loads(l)
                meta[x["record_id"]] = x["meta"]["id_map"]
        rows = {}
        with open(os.path.join(OUT_DIR, tag, f"{args.cand}.jsonl")) as f:
            for l in f:
                r = json.loads(l)
                r["uid"] = meta[r["record_id"]].get(r["parsed"]) if r["parsed"] else None
                rows[r["record_id"]] = r
        return rows
    A = load(args.a, VLM_DIR)
    B = load(args.b, args.vlm_b)
    common = sorted(set(A) & set(B))
    out = {"cand": args.cand, "n": len(common)}
    for name, cond in (("all", lambda r: True), ("2drv", lambda r: r["stratum"].startswith("2+"))):
        ids = [i for i in common if cond(A[i])]
        same_path = sum(A[i]["uid"] == B[i]["uid"] for i in ids) / len(ids)
        same_letter = sum(A[i]["parsed"] == B[i]["parsed"] for i in ids) / len(ids)
        safe_a = sum(A[i]["parsed"] in A[i]["acceptable"] for i in ids) / len(ids)
        safe_b = sum(B[i]["parsed"] in B[i]["acceptable"] for i in ids) / len(ids)
        acc_a = sum(A[i]["parsed"] == A[i]["answer"] for i in ids) / len(ids)
        acc_b = sum(B[i]["parsed"] == B[i]["answer"] for i in ids) / len(ids)
        out[name] = dict(n=len(ids), same_path=same_path, same_letter=same_letter, safe_s0=safe_a,
                         safe_s1=safe_b, acc_s0=acc_a, acc_s1=acc_b)
    # records where the letters of the paths actually differ between the shuffles (2drv)
    meta_a, meta_b = {}, {}
    for vdir, m in ((VLM_DIR, meta_a), (args.vlm_b, meta_b)):
        with open(os.path.join(vdir, "val.jsonl")) as f:
            for l in f:
                x = json.loads(l)
                m[x["record_id"]] = x["meta"]["id_map"]
    sw = [i for i in common if A[i]["stratum"].startswith("2+") and meta_a[i] != meta_b[i]]
    if sw:
        out["2drv_letters_swapped"] = dict(
            n=len(sw), same_path=sum(A[i]["uid"] == B[i]["uid"] for i in sw) / len(sw),
            same_letter=sum(A[i]["parsed"] == B[i]["parsed"] for i in sw) / len(sw))
    print(json.dumps(out, indent=1))
    with open(os.path.join(OUT_DIR, f"consistency_{args.cand}.json"), "w") as f:
        json.dump(out, f, indent=1)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("split")
    r = sub.add_parser("run")
    r.add_argument("--half", required=True, choices=["dev", "confirm"])
    r.add_argument("--cands", nargs="+", required=True)
    r.add_argument("--limit", type=int)
    r.add_argument("--vlm_dir", help="other rendering of val (e.g. a 2nd letter shuffle)")
    r.add_argument("--tag", help="output subdir suffix")
    s = sub.add_parser("summarize")
    s.add_argument("--half", required=True)
    sub.add_parser("show").add_argument("--cand", required=True)
    co = sub.add_parser("consistency")
    co.add_argument("--cand", required=True)
    co.add_argument("--a", default="dev")
    co.add_argument("--b", default="dev_shuf1")
    co.add_argument("--vlm_b", required=True)
    ci = sub.add_parser("ci")
    ci.add_argument("--half", required=True)
    ci.add_argument("--ref", default="P1")
    ci.add_argument("--n_boot", type=int, default=1000)
    args = ap.parse_args()
    if args.cmd == "split":
        cmd_split(args)
    elif args.cmd == "run":
        cmd_run(args)
    elif args.cmd == "summarize":
        cmd_summarize(args)
    elif args.cmd == "consistency":
        cmd_consistency(args)
    elif args.cmd == "ci":
        cmd_ci(args)
    elif args.cmd == "show":
        c = CANDS[args.cand]
        print("SYSTEM:\n" + c["system"] + f"\n({len(c['system'].split())} words)\n")
        print("USER example:\n" + user_text(c, load_val()[2]["inputs"]))
        print(audit(args.cand))


if __name__ == "__main__":
    main()
