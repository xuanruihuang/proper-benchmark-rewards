"""Time one fit per program per task on real train data (smoke check for sld_control.py)."""
import sys, time, os
sys.argv = [sys.argv[0], sys.argv[1], "/dev/null"]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sld_control as S
for t in S.TASKS:
    ev, progs, data = S.task_setup(t)
    for n, p in progs.items():
        t0 = time.time()
        try:
            for g, (X, y) in data["train"].items():
                p.fit_scaling_law(X, y)
            print(t, n, "%.1fs" % (time.time() - t0), "groups", len(data["train"]), flush=True)
        except Exception as e:
            print(t, n, "ERR", repr(e)[:100], flush=True)
