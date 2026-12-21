"""One queue for all jobs of this study on the shared 5090 server, with a cap on OUR total memory.

Reservation (GB) of a job = 1.15 x coef x (cells x genes) / 1e9, where coef (bytes per matrix element) is the
largest measured peak / (cells x genes) over every dataset for the methods that job runs (01_run records the
peak RSS of each method; 02/04 jobs are recorded here), or a conservative default before any measurement.
So reservations scale linearly with the size of the dataset and cover the method's peak from the moment the
job starts (the RSS of a fresh job does not show its future peak).
A job starts only if  sum over running jobs of max(reservation, current RSS) + reservation(new) <= BUDGET_GB
and the machine keeps >= MIN_AVAIL_GB available. At most MAX_JOBS jobs.
"Heavy" jobs -- TTT (both modes) and EvoDuet on the four largest datasets (cells x genes >= 3e8: hcla,
tabula_sapiens, allen_brain_atlas, hypomap) -- are queued last and run one at a time.
On start, already running 01/02/04 processes of this study are adopted, so nothing is run twice.
Usage: scheduler.py   (env BUDGET_GB, MIN_AVAIL_GB, MAX_JOBS)
"""
import os, sys, json, glob, time, subprocess
import numpy as np
import psutil
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import opd

ROOT = opd.ROOT
BUDGET = float(os.environ.get("BUDGET_GB", 400))
MIN_AVAIL = float(os.environ.get("MIN_AVAIL_GB", 150))
MAX_JOBS = int(os.environ.get("MAX_JOBS", 10))
PY = os.path.join(ROOT, "env", "bin", "python")
LOG = os.path.join(ROOT, "logs")
desc = {d: json.load(open(os.path.join(ROOT, "out", "describe", d + ".json"))) for d in opd.DATASETS}
ELEM = {d: desc[d]["n_cells"] * desc[d]["n_genes"] for d in opd.DATASETS}
BIG = [d for d in opd.DATASETS if ELEM[d] >= 3e8]
UMI = [d for d in opd.DATASETS if d not in ("allen_brain_atlas", "mouse_hspc_nestorowa2016",
                                            "mouse_blood_olsson_labelled")]
ENV = dict(os.environ, OMP_NUM_THREADS="4", OPENBLAS_NUM_THREADS="4", MKL_NUM_THREADS="4",
           NUMEXPR_NUM_THREADS="4", NUMPY_MADVISE_HUGEPAGE="0")
ALL_M = ["nd", "perfect", "magic", "magic_dm_sink", "magic_dm_naive", "magic_v11", "knn", "alra", "dca",
         "ttt", "ttt_mse", "evoduet", "simpletes", "pr39", "aster"]
HEAVY_M = ["ttt", "ttt_mse", "evoduet"]
LIGHT_M = [m for m in ALL_M if m not in HEAVY_M]
DEFAULT_COEF = 200.0  # bytes per element (~25 dense float64 matrices) until measured
COEF_FILE = os.path.join(LOG, "coef_measured.json")


_coef_cache = {}


def coef_main(methods):
    """Largest measured peak bytes per element among these methods over all datasets (cached 10 min)."""
    key = tuple(methods)
    if key in _coef_cache and time.time() - _coef_cache[key][1] < 600:
        return _coef_cache[key][0]
    c = _coef_main(methods)
    _coef_cache[key] = (c, time.time())
    return c


def _coef_main(methods):
    best, missing = 0.0, False
    for m in methods:
        vals = []
        for d in opd.DATASETS:
            for f in glob.glob(os.path.join(ROOT, "out", "runs", d, "*", m + ".npz")):
                try:
                    z = np.load(f)
                    if "peak_rss_gb" in z.files:
                        vals.append(float(z["peak_rss_gb"]) * 1e9 / ELEM[d])
                except Exception:
                    pass
        if vals:
            best = max(best, max(vals))
        elif m not in ("nd", "perfect"):
            missing = True
    return DEFAULT_COEF if (missing or best == 0) else best


def coef_other(kind):
    c = json.load(open(COEF_FILE)) if os.path.exists(COEF_FILE) else {}
    return c.get(kind, DEFAULT_COEF)


def methods_of(job):
    return {"main": ALL_M, "light": LIGHT_M, "heavy": HEAVY_M}.get(job[0])


def reservation(job):
    kind, d = job[0], job[1]
    coef = coef_main(methods_of(job)) if kind in ("main", "light", "heavy") else coef_other(kind)
    return 1.15 * coef * ELEM[d] / 1e9


def outdir(d, f, s):
    return os.path.join(ROOT, "out", "runs", d, "f%.1f_s%d" % (f, s))


def done(job):
    kind, d = job[0], job[1]
    if kind in ("main", "light", "heavy"):
        od = outdir(d, job[2], job[3])
        return all(os.path.exists(os.path.join(od, m + ".npz")) or os.path.exists(os.path.join(od, m + ".failed"))
                   for m in methods_of(job))
    if kind == "redisc":
        return os.path.exists(os.path.join(ROOT, "out", "rediscovery", "%s_%s_s%d.json" % (d, job[3], job[2])))
    return os.path.exists(os.path.join(ROOT, "out", "semisynth", "%s_%s.json" % (d, job[2])))


def is_heavy(job):
    return job[0] == "heavy" or (job[0] == "redisc" and job[3] == "evoduet" and job[1] in BIG)


def command(job):
    kind, d = job[0], job[1]
    code = os.path.join(ROOT, "code")
    if kind in ("main", "light", "heavy"):
        cmd = [PY, os.path.join(code, "01_run.py"), d, str(job[2]), str(job[3])]
        if kind != "main":
            cmd.append(",".join(methods_of(job)))
        return cmd, os.path.join(LOG, "runs", "%s_f%s_s%d.log" % (d, job[2], job[3])), \
            os.path.join(LOG, "run_all_status.txt")
    if kind == "redisc":
        return [PY, os.path.join(code, "04_rediscovery.py"), d, str(job[2]), job[3]], \
            os.path.join(LOG, "rediscovery", "%s_%s_s%d.log" % (d, job[3], job[2])), \
            os.path.join(LOG, "rediscovery_status.txt")
    return [PY, os.path.join(code, "02_semisynthetic.py"), d, job[2]], \
        os.path.join(LOG, "semisynth", "%s_%s.log" % (d, job[2])), os.path.join(LOG, "semisynth_status.txt")


def jobs():
    J, tail = [], []

    def main(f, s):
        out = []
        for d in opd.DATASETS:
            if d in BIG:
                out.append(("light", d, f, s)); tail.append(("heavy", d, f, s))
            else:
                out.append(("main", d, f, s))
        return out
    J += main(0.9, 0)
    J += [("redisc", d, 0, "ttt") for d in opd.DATASETS]
    J += main(0.5, 0)
    J += [("semi", d, "knn") for d in UMI]
    J += main(0.9, 1) + main(0.9, 2)
    J += [("redisc", d, s, "ttt") for s in (1, 2) for d in opd.DATASETS]
    J += main(0.5, 1) + main(0.9, 3) + main(0.9, 4) + main(0.5, 2)
    for m in ("pr39", "aster", "simpletes", "evoduet"):
        for d in opd.DATASETS:
            (tail if (m == "evoduet" and d in BIG) else J).append(("redisc", d, 0, m))
    return J + tail


def rss_tree(p):
    tot = 0
    try:
        for q in [p] + p.children(recursive=True):
            tot += q.memory_info().rss
    except psutil.Error:
        pass
    return tot / 1e9


def adopt():
    """Find already running 01/02/04 processes of this study and map them to jobs."""
    found = []
    for p in psutil.process_iter(["pid", "cmdline", "username"]):
        cl = p.info["cmdline"] or []
        if len(cl) < 3 or not cl[0].endswith("python"):
            continue
        script = os.path.basename(cl[1])
        try:
            if script == "01_run.py" and ROOT in cl[1]:
                d, f, s = cl[2], float(cl[3]), int(cl[4])
                job = ("main", d, f, s) if len(cl) == 5 else (
                    "heavy" if cl[5] == ",".join(HEAVY_M) else "light", d, f, s)
            elif script == "04_rediscovery.py" and ROOT in cl[1]:
                job = ("redisc", cl[2], int(cl[3]), cl[4] if len(cl) > 4 else "ttt")
            elif script == "02_semisynthetic.py" and ROOT in cl[1]:
                job = ("semi", cl[2], cl[3])
            else:
                continue
        except (IndexError, ValueError):
            continue
        found.append((job, p))
    return found


def covered(job, running_jobs):
    """A queued job is covered by a running one on the same split (a running 'main' covers light and heavy)."""
    for rj in running_jobs:
        if rj == job:
            return True
        if job[0] in ("light", "heavy") and rj[0] == "main" and rj[1:] == job[1:]:
            return True
    return False


def main():
    for sub in ("runs", "rediscovery", "semisynth"):
        os.makedirs(os.path.join(LOG, sub), exist_ok=True)
    sched_log = open(os.path.join(LOG, "scheduler.log"), "a")
    running = []  # dict(job, proc or None, ps, res, peak, stf)
    for job, p in adopt():
        stf = command(job)[2]
        running.append(dict(job=job, proc=None, ps=p, res=reservation(job), peak=[0.0], stf=stf))
        print("%s adopt %s pid %d reserve %.1f GB" % (time.strftime("%F %T"), job, p.pid, running[-1]["res"]),
              file=sched_log, flush=True)
    queue = [j for j in jobs() if not done(j)]
    print("%s start: %d jobs queued, %d adopted, budget %.0f GB, big datasets %s" % (
        time.strftime("%F %T"), len(queue), len(running), BUDGET, BIG), file=sched_log, flush=True)
    while queue or running:
        for r in list(running):
            if r["proc"] is not None:
                ended = r["proc"].poll() is not None
                rc = r["proc"].returncode if ended else None
            else:
                ended = not r["ps"].is_running() or r["ps"].status() == psutil.STATUS_ZOMBIE
                rc = (0 if done(r["job"]) else 99) if ended else None
            if ended:
                running.remove(r)
                job = r["job"]
                tag = " ".join(str(x) for x in job[1:])
                if job[0] in ("light", "heavy"):
                    tag += " " + job[0]
                open(r["stf"], "a").write("%s %s rc=%d\n" % (time.strftime("%F_%T"), tag, rc))
                if job[0] in ("redisc", "semi") and r["peak"][0] > 0:
                    c = json.load(open(COEF_FILE)) if os.path.exists(COEF_FILE) else {}
                    meas = r["peak"][0] * 1e9 / ELEM[job[1]]
                    c[job[0]] = max(c.get(job[0], 0.0), meas) if job[0] in c else meas
                    json.dump(c, open(COEF_FILE, "w"))
                print("%s end %s rc=%d peak %.1f GB (reserved %.1f)" % (time.strftime("%F %T"), job, rc,
                                                                       r["peak"][0], r["res"]),
                      file=sched_log, flush=True)
        for r in running:
            r["peak"][0] = max(r["peak"][0], rss_tree(r["ps"]))
        used = sum(max(r["res"], rss_tree(r["ps"])) for r in running)
        avail = psutil.virtual_memory().available / 1e9
        heavy_running = any(is_heavy(r["job"]) for r in running)
        rj = [r["job"] for r in running]
        i = 0
        while i < len(queue) and len(running) < MAX_JOBS:
            job = queue[i]
            if done(job) or covered(job, rj):
                if done(job):
                    queue.pop(i)
                else:
                    i += 1
                continue
            if is_heavy(job) and heavy_running:
                i += 1; continue
            res = reservation(job)
            if used + res > BUDGET or avail - res < MIN_AVAIL:
                break  # keep queue order: wait for memory instead of jumping ahead with a smaller job
            queue.pop(i)
            cmd, logf, stf = command(job)
            proc = subprocess.Popen(cmd, stdout=open(logf, "a"), stderr=subprocess.STDOUT, env=ENV,
                                    cwd=os.path.join(ROOT, "code"), start_new_session=True)
            running.append(dict(job=job, proc=proc, ps=psutil.Process(proc.pid), res=res, peak=[0.0], stf=stf))
            rj.append(job)
            heavy_running = heavy_running or is_heavy(job)
            used += res; avail -= res
            print("%s start %s reserve %.1f GB (used %.1f / %.0f)" % (time.strftime("%F %T"), job, res, used, BUDGET),
                  file=sched_log, flush=True)
        time.sleep(20)
    open(os.path.join(LOG, "run_all_status.txt"), "a").write("ALLSCHEDULEDDONE\n")
    print("%s all done" % time.strftime("%F %T"), file=sched_log, flush=True)


if __name__ == "__main__":
    main()
