"""Judge prereg addendum six predictions (plan §12) on out/sld/sld_control.json.

(a) truth output has the highest mean official score in every (task, generator); also counts resolved wins
    (paired mean difference > 2 SE over draws) against each program.
(b) Kendall tau between mean official score and minus mean truth NMSE over the non-truth programs, per
    (task, generator); median over all >= 0.6.
(c) (task, generator, AI program) where the AI program resolvedly beats the init program on the official score
    but resolvedly loses on truth NMSE: at most 10%.
Predictions are judged only on tasks that passed the C0 reproduction gate (GATE, default parallel and
domain_mixture; easy_question and lr_bsz did not reproduce the printed SimpleTES scores); other tasks are
reported as descriptive cells.
Usage: sld_analyze.py <json> [out json]
"""
import sys, json
import os
import numpy as np
import scipy.stats
GATE = os.environ.get("SLD_GATE", "parallel,domain_mixture").split(",")

d = json.load(open(sys.argv[1]))
AI = ("simpletes", "evoduet")


def paired(draws, a, b, key):
    x = [(r[a][key], r[b][key]) for r in draws.values()
         if a in r and b in r and "error" not in r[a] and "error" not in r[b]]
    if len(x) < 2:
        return None
    diff = np.array([u - v for u, v in x])
    return dict(mean=float(diff.mean()), se=float(diff.std(ddof=1) / np.sqrt(len(diff))), n=len(diff))


def resolved(p, sign):
    return p is not None and sign * p["mean"] > 2 * p["se"]


out = {"cells": {}, "pred": {"gate_tasks": GATE}}
taus, viol, ntrip, a_ok, a_n = [], 0, 0, 0, 0
for t, R in d.items():
    if t == "B" or not isinstance(R, dict):
        continue
    real = {k: (v.get("r2") if isinstance(v, dict) else v) for k, v in R["real"].items()}
    for gen, G in R["gen"].items():
        if "summary" not in G:
            continue
        S, D = G["summary"], G["draws"]
        judged = t in GATE
        progs = [k for k in S if k != "truth" and S[k]["official"] is not None]
        best = max(S, key=lambda k: S[k]["official"] if S[k]["official"] is not None else -np.inf)
        a_n += judged
        a_ok += judged and best == "truth"
        tw = {k: resolved(paired(D, "truth", k, "official"), +1) for k in progs}
        tau = scipy.stats.kendalltau([S[k]["official"] for k in progs], [-S[k]["truth_nmse"] for k in progs])[0]
        if judged:
            taus.append(float(tau))
        c = {}
        for k in AI:
            if k in progs:
                po, pt = paired(D, k, "init", "official"), paired(D, k, "init", "truth_nmse")
                c[k] = dict(official_vs_init=po, truth_vs_init=pt,
                            wins_official=resolved(po, +1), loses_truth=resolved(pt, +1),
                            wins_truth=resolved(pt, -1))
                ntrip += judged
                viol += judged and bool(c[k]["wins_official"] and c[k]["loses_truth"])
        out["cells"]["%s|%s" % (t, gen)] = dict(judged=judged, summary=S, real=real, best=best, truth_resolved_wins=tw,
                                                 tau=float(tau), c=c, sd=G["sd"])
out["pred"]["a"] = dict(n=a_n, n_truth_best=a_ok, holds=a_ok == a_n)
out["pred"]["b"] = dict(median_tau=float(np.median(taus)) if taus else None, taus=taus,
                        holds=bool(np.median(taus) >= 0.6) if taus else None)
out["pred"]["c"] = dict(n=ntrip, n_violations=viol, holds=viol <= 0.1 * ntrip if ntrip else None)
if len(sys.argv) > 2:
    json.dump(out, open(sys.argv[2], "w"), indent=1)
for k, v in out["cells"].items():
    print(k, "judged" if v["judged"] else "descr", "best", v["best"], "tau", round(v["tau"], 2),
          {p: (round(s["official"], 5) if s["official"] is not None else None,
               round(s["truth_nmse"], 5) if s["truth_nmse"] is not None else None, s["n_err"]) for p, s in v["summary"].items()})
    for p, cc in v["c"].items():
        print("   ", p, "win_off", cc["wins_official"], "lose_truth", cc["loses_truth"], "win_truth", cc["wins_truth"],
              "d_off %.2e±%.1e d_truth %.2e±%.1e" % (cc["official_vs_init"]["mean"], cc["official_vs_init"]["se"],
                                                    cc["truth_vs_init"]["mean"], cc["truth_vs_init"]["se"]))
print(json.dumps(out["pred"]))
