"""Addendum ten: does the A100 give the same scores as the 5090 for programs already scored there?
Re-scores 40 programs of the Qwen3-8B runs (the seed program, then every 75th valid one of R0_s0 and R2_s0) with
17b_eval_candidate.py, 12 at a time with 2 threads each as in the search, and compares with the recorded values.
Usage: e7e_eval_check.py <programs.jsonl>"""
import json, os, subprocess, sys, tempfile, time
from concurrent.futures import ThreadPoolExecutor
ROOT = os.environ["OPD_ROOT"]
env = dict(os.environ, OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2", MKL_NUM_THREADS="2", CUDA_VISIBLE_DEVICES="")


def run(a):
    with tempfile.NamedTemporaryFile("w", suffix=".py", dir=ROOT + "/tmp", delete=False) as f:
        f.write(a["code"])
    t = time.time()
    r = subprocess.run([ROOT + "/env/bin/python", ROOT + "/code/17b_eval_candidate.py", f.name], capture_output=True,
                       text=True, timeout=1200, env=env)
    os.unlink(f.name)
    l = [x for x in r.stdout.splitlines() if x.startswith("RESULT ")]
    return (json.loads(l[-1][7:]) if l else dict(ok=False, msg=r.stderr[-300:])), time.time() - t


P = [json.loads(l) for l in open(sys.argv[1])]
with ThreadPoolExecutor(12) as ex:
    R = list(ex.map(run, P))
d = {k: [] for k in ("R0", "R1", "R2")}; bad = 0
for p, (r, s) in zip(P, R):
    if not r.get("ok") or r.get("valid") != p.get("valid"):
        bad += 1; print("differs", p["id"], r.get("msg", r)); continue
    for k in d:
        d[k].append(abs(r[k] - p[k]) / abs(p[k]))
print("n", len(P), "ok/valid differs", bad, {k: "max rel diff %.2e" % max(v) for k, v in d.items()})
print("seconds here / there (sum): %.0f / %.0f, longest here %.0f" % (sum(s for _, s in R), sum(p["sec"] for p in P), max(s for _, s in R)))
