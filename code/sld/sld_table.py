"""LaTeX rows of the SLDBench negative-control table (ICML draft Table 2) from out/sld/sld_control.json and
out/sld/sld_analysis.json. Mean official R^2 over draws; for a program with any failed fit in a cell, the median
over its successful draws (marked ^a), since one diverged fit makes the mean uninformative.
Usage: sld_table.py <sld_control.json> <sld_analysis.json> <out .tex>
"""
import sys, json
import numpy as np

ctl, ana = json.load(open(sys.argv[1])), json.load(open(sys.argv[2]))
TASK = {"parallel": "parallel", "domain_mixture": "domain mixture"}
GEN = {"init": "seed", "simpletes": "SimpleTES", "evoduet": "EvoDuet"}
COLS = ["truth", "init", "simpletes", "evoduet"]
rows, nfail = [], {}
for t in ana["pred"]["gate_tasks"]:
    digits = 4 if t == "parallel" else 3
    for gi, g in enumerate(GEN):
        cell = ana["cells"]["%s|%s" % (t, g)]
        D = ctl[t]["gen"][g]["draws"]
        out = []
        for p in COLS:
            ok = [r[p]["official"] for r in D.values() if p in r and "error" not in r[p]]
            nerr = len(D) - len(ok)
            if nerr:
                nfail["%s|%s|%s" % (t, g, p)] = nerr
                out.append("$%.*f^a$" % (digits, float(np.median(ok))))
            else:
                out.append("%.*f" % (digits, float(np.mean(ok))))
        if gi == 0:
            rows.append("\\multicolumn{6}{@{}l}{\\emph{%s}} \\\\" % TASK[t])
        rows.append("%s & %s & %d \\\\" % (GEN[g], " & ".join(out), round(cell["tau"])))
open(sys.argv[3], "w").write("\n".join(rows) + "\n")
print("\n".join(rows))
print("failed fits:", nfail)
