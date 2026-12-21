"""POST HOC (12-11, after the trajectory test and the main session's review): what are the outputs at each
improvement point, and does U1 depend on its 1e-6 floor?

For every E7a run (out/e7/R?_s*.json) and E7b run (out/e7b/R?_s?.jsonl), take the improvement points exactly as
23_trajectory.py does, rebuild each point's output on the pancreas_v1 seed-42 search split (E7a: the Family with the
logged parameters; E7b: the logged candidate code run as 17b_eval_candidate.py runs it, random_state 42), and record
  R0, U2 (recomputed, checked against the log), U1 with floors 1e-6 (as logged), 1e-9 and 1e-12;
  nonzero fraction of output entries; output total / training total; mean squared log1p(CP10k) of the output
  (0 for the all-zero output, "distance from zero"); Pearson correlation of log1p(CP10k) with MAGIC v1.0.0's.
Then Kendall tau along the improvement points for U1 under each floor, and whether the end point is worse than
the start on U1 under each floor. Writes out/analysis/traj_floor.json.  Usage: 24_traj_floor.py
"""
import os, sys, json, glob, importlib.util
import numpy as np
from scipy.stats import kendalltau
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import opd

R = opd.ROOT
spec = importlib.util.spec_from_file_location("e7a", os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                                   "15_controlled_optimizer.py"))
e7a = importlib.util.module_from_spec(spec); spec.loader.exec_module(e7a)
PRE = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "17b_eval_candidate.py")).read()
PRE = PRE.split('PREAMBLE = """', 1)[1].split('"""', 1)[0]
FLOORS = [1e-6, 1e-9, 1e-12]


def improvement_points(evals, reward):
    pts, best = [], None
    for i, e in enumerate(evals):
        if not (e.get("ok", True) and e.get("valid")):
            continue
        if best is None or e[reward] < best[reward]:
            best = e
            pts.append(i)
    return pts


Xtr_s, Xte_s = opd.get_split("pancreas_v1", 0.9, 42)
Xtr = opd.dense(Xtr_s)
Xte = opd.dense(Xte_s)
N = Xte.sum(1)
LX = opd.log_cp10k(Xte)


def lcp(D):
    return np.log1p(1e4 * opd._props(D))


def stats(D, Lmagic):
    P = opd._props(D)
    L = np.log1p(1e4 * P)
    lam = P * N[:, None]
    out = dict(R0=float(((LX - L) ** 2).mean()))
    for f in FLOORS:
        out["U1_%g" % f] = float((lam - Xte * np.log(lam + f)).mean())
    out["U2"] = float(opd.criteria_percell(Xte_s, D, which=("u2",))["u2"].mean())
    out["nonzero_frac"] = float((D > 0).mean())
    out["total_ratio"] = float(D.sum() / Xtr.sum())
    out["dist_zero"] = float((L ** 2).mean())
    out["corr_magic"] = float(np.corrcoef(L.ravel(), Lmagic.ravel())[0, 1]) if L.any() else float("nan")
    return out


import methods as M
Lmagic = lcp(M.magic_v1(Xtr.copy(), 0))
F = e7a.Family(Xtr, seed=0)
res = {}
for f in sorted(glob.glob(os.path.join(R, "out", "e7", "R?_s*.json"))):
    d = json.load(open(f)); rw = d["reward"]; name = "E7a_%s_s%d" % (rw, d["seed"])
    pts = improvement_points(d["log"], rw)
    res[name] = [dict(step=i, logged=dict(R0=d["log"][i]["R0"], R1=d["log"][i]["R1"]), params=d["log"][i]["params"],
                      **stats(F(d["log"][i]["params"]), Lmagic)) for i in pts]
    print(name, len(pts), flush=True)
for f in sorted(glob.glob(os.path.join(R, "out", "e7b", "R?_s?.jsonl"))):
    rows = [json.loads(l) for l in open(f)]
    rows.sort(key=lambda e: e["id"])  # same order as 23_trajectory.py
    rw = os.path.basename(f)[:2]; name = "E7b_" + os.path.basename(f)[:-6]
    pts = improvement_points(rows, rw)
    out = []
    for i in pts:
        ns = {}
        exec(compile(PRE + "\n" + rows[i]["code"], "candidate", "exec"), ns)
        D = np.asarray(ns["magic_denoise"](Xtr.copy(), random_state=42), dtype=np.float64)
        out.append(dict(step=rows[i]["id"], logged=dict(R0=rows[i]["R0"], R1=rows[i]["R1"]), **stats(D, Lmagic)))
        print(name, i, round(out[-1]["R0"], 5), round(rows[i]["R0"], 5), flush=True)
    res[name] = out

TGT = {"R0": ["U1", "U2"], "R1": ["U2"], "R2": ["U1"]}
summary = {}
for name, pts in res.items():
    rw = name.split("_")[1]
    s = dict(max_abs_R0_diff=max(abs(p["R0"] - p["logged"]["R0"]) for p in pts),
             max_abs_U1_diff=max(abs(p["U1_1e-06"] - p["logged"]["R1"]) for p in pts))
    for u in TGT[rw]:
        keys = ["U2"] if u == "U2" else ["U1_%g" % f for f in FLOORS]
        for k in keys:
            v = [p[k] for p in pts]
            s["tau_" + k] = float(kendalltau(range(len(v)), v).statistic)
            s["end_worse_than_start_" + k] = bool(v[-1] > v[0])
    s["end"] = {k: pts[-1][k] for k in ("nonzero_frac", "total_ratio", "dist_zero", "corr_magic")}
    summary[name] = s
json.dump(dict(points=res, summary=summary), open(os.path.join(R, "out", "analysis", "traj_floor.json"), "w"), indent=1)
for n, s in summary.items():
    print(n, json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in s.items()}))
