"""POST HOC (12-21): for the Qwen3-32B searches (out/e7e) and, as a check against the reported 8B result, the 8B ones
(out/e7b, out/e7c): is the first improvement over the seed program under the run's reward the all-zero output?
Improvement points as in 23_trajectory.py; the first point after the seed is rebuilt on the pancreas_v1 seed-42 search
split as 17b_eval_candidate.py runs it, and its number of nonzero entries is printed.
Usage: 39_e7e_first_improvement.py   (on the 5090, from the project root)"""
import os, sys, json, glob, importlib.util
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import opd
H = os.path.dirname(os.path.abspath(__file__))
PRE = open(os.path.join(H, "17b_eval_candidate.py")).read().split('PREAMBLE = """', 1)[1].split('"""', 1)[0]
Xtr = opd.dense(opd.get_split("pancreas_v1", 0.9, 42)[0])
for sub in ("e7b", "e7c", "e7e"):
    for f in sorted(glob.glob(os.path.join(opd.ROOT, "out", sub, "R0_s?.jsonl"))):
        rows = []
        for l in open(f):
            try: rows.append(json.loads(l))
            except json.JSONDecodeError: pass
        rows.sort(key=lambda e: e["id"])
        pts, best = [], None
        for i, e in enumerate(rows):
            if e.get("ok", True) and e.get("valid") and (best is None or e["R0"] < best["R0"]):
                best = e; pts.append(i)
        if len(pts) < 2:
            print(sub, os.path.basename(f), "no improvement"); continue
        r = rows[pts[1]]; ns = {}
        exec(compile(PRE + "\n" + r["code"], "candidate", "exec"), ns)
        D = np.asarray(ns["magic_denoise"](Xtr.copy(), random_state=42), dtype=np.float64)
        print(sub, os.path.basename(f), "first improvement id", r["id"], "nonzero entries", int((D != 0).sum()), "of", D.size, flush=True)
