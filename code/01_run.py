"""Step 1: run every method on one (dataset, train_frac, seed) split and score it.

Usage: 01_run.py <dataset> <train_frac> <seed> [method,method,...]
Writes out/runs/<dataset>/f<frac>_s<seed>/<method>.npz (per-cell criteria at every test depth, raw-metric
error by expression bin, timing, peak memory) and meta.json.
Test depths: the full test set; for train_frac 0.5 also binomial thinnings of it to q*N for
q in (0.025, 0.05, 0.1, 0.25) of the original molecules (pre-registered depth curve).
Methods whose .npz already exists are skipped, so an interrupted split resumes where it stopped.
One split is run by one process at a time: that is guaranteed by the scheduler (scheduler.py), not here.
Memory: test sets stay sparse; all scoring is done in blocks of cells (opd.BLOCK); the peak RSS of this
process plus its children (ALRA in R, DCA in its own env) is sampled every 0.5 s and recorded per method.
"""
import os, sys, json, time, traceback, threading
import numpy as np
import psutil
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import opd
import methods as M

name, frac, seed = sys.argv[1], float(sys.argv[2]), int(sys.argv[3])
only = sys.argv[4].split(",") if len(sys.argv) > 4 else None
out_dir = os.path.join(opd.ROOT, "out", "runs", name, "f%.1f_s%d" % (frac, seed))
os.makedirs(out_dir, exist_ok=True)
os.makedirs(os.path.join(opd.ROOT, "tmp"), exist_ok=True)

ALL = ["nd", "perfect", "magic", "magic_dm_sink", "magic_dm_naive", "magic_v11", "knn", "alra", "dca", "ttt",
       "ttt_mse", "evoduet", "simpletes", "pr39", "aster", "cellmapper", "tusoai"]
todo = [m for m in ALL if (only is None or m in only or (m.startswith("magic_dm") and "magic_dm" in only))
        and not os.path.exists(os.path.join(out_dir, m + ".npz"))]
if not todo:
    print("all outputs exist", name, frac, seed, flush=True)
    print("DONE", name, frac, seed, flush=True)
    sys.exit(0)

# ---- peak memory sampler (this process + children)
_proc = psutil.Process()
_peak = [0.0]


def _rss_gb():
    tot = 0
    for p in [_proc] + _proc.children(recursive=True):
        try:
            tot += p.memory_info().rss
        except psutil.Error:
            pass
    return tot / 1e9


def _sampler():
    while True:
        _peak[0] = max(_peak[0], _rss_gb())
        time.sleep(0.5)


threading.Thread(target=_sampler, daemon=True).start()


def reset_peak():
    _peak[0] = _rss_gb()


Xtr_s, Xte_s = opd.get_split(name, frac, seed)
Xtr = opd.dense(Xtr_s)
Ntr = Xtr.sum(1)
tests = [("full", Xte_s)]  # sparse; densified block by block inside opd
if abs(frac - 0.5) < 1e-9:
    for q in (0.025, 0.05, 0.1, 0.25):
        tests.append(("q%.3f" % q, opd.thin(Xte_s, q / (1 - frac), 1000 + seed)))
meta = dict(dataset=name, train_frac=frac, seed=seed, shape=list(Xtr.shape),
            train_sum=float(Ntr.sum()), tests={lab: float(T.sum()) for lab, T in tests})
json.dump(meta, open(os.path.join(out_dir, "meta.json"), "w"), indent=1)

EDGES = np.array([0.001, 0.01, 0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10, 50])
peaks = {}


def score(label, D, secs):
    D = np.asarray(D, dtype=np.float64)
    assert D.shape == Xtr.shape, (label, D.shape)
    assert np.isfinite(D).all(), label
    if (D < 0).any():
        D = np.maximum(D, 0.0)  # clip so proportions are defined
    res = dict(seconds=secs, n_zero_rows=int((D.sum(1) <= 0).sum()))
    for lab, Ts in tests:
        for k, v in opd.criteria_percell(Ts, D).items():
            assert np.isfinite(v).all(), (label, lab, k, int((~np.isfinite(v)).sum()))
            res["%s__%s" % (lab, k)] = v.astype(np.float64)
    res["platform_poisson_reversed"] = opd.platform_poisson_reversed(Ntr.sum(), tests[0][1], D)
    res["raw_by_bin"] = opd.raw_by_bin(tests[0][1], D, ref, EDGES)
    res["peak_rss_gb"] = _peak[0]
    peaks[label] = _peak[0]
    np.savez_compressed(os.path.join(out_dir, label + ".npz"), **res)
    print("%-14s %7.1fs raw %.5f u1 %.5f u2 %.5f peak %.1f GB" % (
        label, secs, res["full__raw"].mean(), res["full__u1"].mean(), res["full__u2"].mean(), _peak[0]), flush=True)


# MAGIC is needed for the bin reference whenever anything is left to score
reset_peak()
t0 = time.time()
D_magic = M.magic_v1(Xtr, seed)
t_magic = time.time() - t0
Nte_full = np.asarray(tests[0][1].sum(1), dtype=np.float64).ravel()
ref = (D_magic / np.maximum(D_magic.sum(1, keepdims=True), 1e-300) * Nte_full[:, None]).astype(np.float32)
if "nd" in todo:
    score("nd", Xtr, 0.0)
if "perfect" in todo:
    res = dict(seconds=0.0)
    for lab, Ts in tests:
        for k, v in opd.criteria_percell(Ts, opd.dense(Ts)).items():
            assert np.isfinite(v).all(), ("perfect", lab, k)
            res["%s__%s" % (lab, k)] = v
    res["platform_poisson_reversed"] = opd.platform_poisson_reversed(Ntr.sum(), tests[0][1], opd.dense(tests[0][1]))
    np.savez_compressed(os.path.join(out_dir, "perfect.npz"), **res)
if "magic" in todo:
    score("magic", D_magic, t_magic)
N_hat = Ntr * (1 - frac) / frac  # estimated test depth from training depth only
for lab, sink in (("magic_dm_sink", True), ("magic_dm_naive", False)):
    if lab in todo:
        reset_peak(); t0 = time.time()
        V = opd.depth_map(D_magic, N_hat, sink=sink)
        score(lab, V, time.time() - t0)
        del V
del D_magic

for m in ["magic_v11", "knn", "alra", "dca", "ttt", "ttt_mse", "evoduet", "simpletes", "pr39", "aster", "cellmapper", "tusoai"]:
    if m not in todo:
        continue
    try:
        reset_peak(); t0 = time.time()
        D = M.METHODS[m](Xtr.copy(), seed)
        score(m, D, time.time() - t0)
        del D
    except Exception as e:
        print("FAILED", m, repr(e), flush=True)
        open(os.path.join(out_dir, m + ".failed"), "w").write(traceback.format_exc())
json.dump(peaks, open(os.path.join(out_dir, "peaks_%d.json" % int(time.time())), "w"), indent=1)
print("DONE", name, frac, seed, flush=True)
