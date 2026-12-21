"""Serial timing of one synthetic draw per generator for one task (debug for sld_control.py)."""
import sys, time, os
task = sys.argv[2]
sys.argv = [sys.argv[0], sys.argv[1], "/dev/null"]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import sld_control as S
S.TASKS = {task: S.TASKS[task]}
S._init(task)
ev, progs, data = S._S["ev"], S._S["progs"], S._S["data"]
for gen in [k for k in progs if k != "constant"]:
    t0 = time.time()
    allD = {g: (np.concatenate([data["train"][g][0], data["test"][g][0]]), np.concatenate([data["train"][g][1], data["test"][g][1]])) for g in data["train"]}
    params = {g: progs[gen].fit_scaling_law(X, y) for g, (X, y) in allD.items()}
    mu = {sp: {g: np.asarray(progs[gen].scaling_law_func(X, params[g]), float).reshape(np.shape(y)) for g, (X, y) in data[sp].items()} for sp in ("train", "test")}
    sd = {g: np.std(y - np.asarray(progs[gen].scaling_law_func(X, params[g]), float).reshape(np.shape(y)), axis=0) for g, (X, y) in allD.items()}
    print(gen, "gen fit %.1fs" % (time.time() - t0), {g: np.round(np.atleast_1d(v), 5).tolist() for g, v in sd.items()}, flush=True)
    for name, prog in progs.items():
        t0 = time.time()
        S.progs_one = {name: prog}
        saved = S._S["progs"]; S._S["progs"] = {name: prog}
        _, _, res = S.one_draw((gen, 0, mu, sd))
        S._S["progs"] = saved
        print("  ", name, "%.1fs" % (time.time() - t0), res[name], flush=True)
