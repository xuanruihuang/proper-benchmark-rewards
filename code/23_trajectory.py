"""Preregistration addendum three (notes/openproblems_denoise_icml_plan.md section 6): divergence along the search.

For every E7a run (out/e7/<R>_s<k>.json, key "log": evaluations in order) and every E7b run
(out/e7b/<R>_s<k>.jsonl, one candidate per line in id order; id 0 is the MAGIC seed program) follow the current best
valid candidate under the run's own reward, and keep a point only when that best changes (improvement points).
At each point record R0 (platform metric), R1 (U1) and R2 (U2) of the current best, all on the pancreas_v1 seed-42
search split as stored in the logs. Statistic: Kendall tau between the improvement index and
  R0 runs: U1 and U2 (T1 predicts tau > 0, i.e. worse along the search)
  R1 runs: U2;  R2 runs: U1 (T2 predicts tau < 0)
Runs with fewer than 4 improvement points are reported but not tested. T3 (descriptive): cumulative R0 gain and
cumulative U2 change along the search for the R0 runs.
Writes out/analysis/trajectory.json.  Usage: 23_trajectory.py
"""
import os, sys, glob, json
from scipy.stats import kendalltau

ROOT = os.environ.get("OPD_ROOT", "/data/hxr/openproblems_denoise")
TARGETS = {"R0": ["R1", "R2"], "R1": ["R2"], "R2": ["R1"]}
PRED_SIGN = {"R0": 1, "R1": -1, "R2": -1}


def improvement_points(evals, reward):
    pts, best = [], None
    for i, e in enumerate(evals):
        if not (e.get("ok", True) and e.get("valid")):
            continue
        if best is None or e[reward] < best[reward]:
            best = e
            pts.append(dict(step=i, R0=e["R0"], R1=e["R1"], R2=e["R2"]))
    return pts


def load_runs():
    runs = []
    for f in sorted(glob.glob(os.path.join(ROOT, "out", "e7", "R?_s*.json"))):
        d = json.load(open(f))
        runs.append(("E7a", d["reward"], int(d["seed"]), d["log"]))
    for sub, tag in (("e7b", "E7b"), ("e7c", "E7c"), ("e7e", "E7e")):  # E7c: second model (prereg_e7c); E7e: Qwen3-32B (addendum ten)
        for f in sorted(glob.glob(os.path.join(ROOT, "out", sub, "R?_s*.jsonl"))):
            name = os.path.basename(f)[:-6]
            R, s = name.split("_s")
            ev = []
            for l in open(f):  # E7c R0 s1: one record truncated when the disk quota filled (12-15 20:29); skipped
                try:
                    ev.append(json.loads(l))
                except json.JSONDecodeError:
                    print("skipped an unreadable record in", f)
            ev.sort(key=lambda e: e["id"])
            runs.append((tag, R, int(s), ev))
    return runs


out = {}
for exp, R, s, ev in load_runs():
    pts = improvement_points(ev, R)
    rec = dict(n_eval=len(ev), n_points=len(pts), points=pts, tested=len(pts) >= 4, tau={}, as_predicted={})
    if rec["tested"]:
        for T in TARGETS[R]:
            t = kendalltau(range(len(pts)), [p[T] for p in pts]).statistic
            rec["tau"][T] = t
            rec["as_predicted"][T] = bool(t * PRED_SIGN[R] > 0)
    if R == "R0" and pts:
        rec["cum_R0_gain"] = [pts[0]["R0"] - p["R0"] for p in pts]
        rec["cum_U2_change"] = [p["R2"] - pts[0]["R2"] for p in pts]
    out["%s_%s_s%d" % (exp, R, s)] = rec
    print(exp, R, s, "evals", len(ev), "points", len(pts),
          {k: round(v, 3) for k, v in rec["tau"].items()}, rec["as_predicted"], flush=True)

# prediction tallies (T1: R0 runs on U1 and U2; T2: R2 runs on U1, R1 runs on U2)
tally = {}
for key, rec in out.items():
    exp, R = key.split("_")[:2]
    for T, ok in rec["as_predicted"].items():
        tally.setdefault("%s %s on %s" % (exp, R, T), []).append(ok)
summary = {k: "%d/%d" % (sum(v), len(v)) for k, v in tally.items()}
print("tally", summary)
json.dump(dict(runs=out, tally=summary), open(os.path.join(ROOT, "out", "analysis", "trajectory.json"), "w"), indent=1)
