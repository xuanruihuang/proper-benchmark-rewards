"""E7 evaluation: score the programs found by the controlled searches away from the search set.

Programs: a_<R>_s<k> = best program of 15_controlled_optimizer.py (out/e7/<R>_s<k>.json, parameters of the family);
          b_<R>_s<k> = best program of 17_llm_search.py (out/e7b/<R>_s<k>_best.py);
          c_<R>_s<k> = the same with Olmo-3-7B-Instruct (E7c, out/e7c/).
          e_<R>_s<k> = the same with Qwen3-32B-FP8 on the A100 (addendum ten, out/e7e/).
Settings: <dataset> f0.9 seed s (v1.0.0 or platform datasets; the same split as out/runs, so nd / MAGIC / perfect of
          out/runs give the normalisation and the reference), or truth:<dataset>:<T>:<s> (the E5 construction of
          14_downsample_truth.py, rebuilt here; the truth error is computed as there).
For every (program, setting): raw, U1, U2 per cell (and truth_mse / truth_kl for truth settings), plus the
entrywise correlation of the program's change to MAGIC v1.0.0 with the depth map's change (as in 04_rediscovery).
Writes out/e7/eval/<prog>__<setting>.npz.
Usage: 16_e7_eval.py <prog> <setting>      e.g. 16_e7_eval.py a_R0_s0 pbmc_v1:0   |   a_R0_s0 truth:hcla:2000:0
"""
import os, sys, json, time
import numpy as np
import scipy.sparse as sp
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import opd
import methods as M

prog, setting = sys.argv[1], sys.argv[2]
out = os.path.join(opd.ROOT, "out", "e7", "eval"); os.makedirs(out, exist_ok=True)
os.makedirs(os.path.join(opd.ROOT, "tmp"), exist_ok=True)
fn = os.path.join(out, "%s__%s.npz" % (prog, setting.replace(":", "_")))
if os.path.exists(fn):
    print("exists"); sys.exit(0)


def program(prog):
    kind, R, s = prog.split("_")
    if kind == "a":
        import importlib.util
        spec = importlib.util.spec_from_file_location("co", os.path.join(os.path.dirname(__file__), "15_controlled_optimizer.py"))
        co = importlib.util.module_from_spec(spec); spec.loader.exec_module(co)
        params = json.load(open(os.path.join(opd.ROOT, "out", "e7", "%s_%s.json" % (R, s))))["best"]["params"]
        return lambda X, seed: co.Family(X, seed=seed)(params), params  # split seed (preregistration; was 0 before 12-12)
    code = open(os.path.join(opd.ROOT, "out", {"b": "e7b", "c": "e7c", "e": "e7e"}[kind], "%s_%s_best.py" % (R, s))).read()
    pre = open(os.path.join(os.path.dirname(__file__), "17b_eval_candidate.py")).read().split('PREAMBLE = """')[1].split('"""')[0]
    ns = {}
    exec(compile(pre + "\n" + code, "candidate", "exec"), ns)
    return lambda X, seed: ns["magic_denoise"](X, random_state=seed), None


def truth_setting(name, T, seed):
    """Rebuild the E5 sample exactly as 14_downsample_truth.py does."""
    FULL = ("allen_brain_atlas", "mouse_hspc_nestorowa2016")
    Xtr0, Xte0, _ = opd.load_platform_split(name)
    C = sp.csr_matrix(Xtr0 + Xte0)
    depth = np.asarray(C.sum(1)).ravel()
    elig = np.arange(C.shape[0]) if name in FULL else np.flatnonzero(depth >= 20_000)
    if len(elig) > 5_000:
        elig = np.sort(np.random.RandomState(0).choice(elig, 5_000, replace=False))
    C = C[elig]
    C = C[:, np.asarray((C > 0).sum(0)).ravel() > 0]
    dd = np.asarray(C.sum(1)).ravel().astype(np.float64)
    P = opd._props(opd.dense(C))
    rs = np.random.RandomState(5000 + seed)
    rows = np.repeat(np.arange(C.shape[0]), np.diff(C.indptr))
    S = sp.csr_matrix((rs.binomial(C.data.astype(np.int64), np.minimum(1.0, T / dd)[rows]), C.indices.copy(),
                       C.indptr.copy()), shape=C.shape)
    S.eliminate_zeros()
    Xtr_s, Xte_s, keep = opd.resplit(S, 0.9, seed)
    return Xtr_s, Xte_s, P[:, keep], np.asarray(S.sum(1)).ravel().astype(np.float64)


f, params = program(prog)
if setting.startswith("truth:"):
    _, name, T, seed = setting.split(":"); T, seed = int(T), int(seed)
    Xtr_s, Xte_s, P, Nsamp = truth_setting(name, T, seed)
else:
    name, seed = setting.split(":"); seed = int(seed)
    Xtr_s, Xte_s = opd.get_split(name, 0.9, seed)
    P = None
Xtr = opd.dense(Xtr_s)
t0 = time.time()
D = np.maximum(np.asarray(f(Xtr.copy(), seed), dtype=np.float64), 0)
secs = time.time() - t0
res = dict(seconds=secs)
res.update(opd.criteria_percell(Xte_s, D, which=("raw", "u1", "u2")))
Dm = M.magic_v1(Xtr.copy(), seed)
Ntr = Xtr.sum(1)
V = opd.depth_map(Dm, Ntr * 0.1 / 0.9, sink=True)
Lm = np.log1p(1e4 * opd._props(Dm))
a = (np.log1p(1e4 * opd._props(D)) - Lm).ravel(); b = (np.log1p(1e4 * opd._props(V)) - Lm).ravel()
res["r_entry_dm"] = float(np.corrcoef(a, b)[0, 1])
if P is not None:
    Ph = opd._props(D)
    res["truth_mse"] = ((np.log1p(1e4 * Ph) - np.log1p(1e4 * P)) ** 2).mean(1)
    lam, lamh = Nsamp[:, None] * P, np.maximum(Nsamp[:, None] * Ph, 1e-12)
    res["truth_kl"] = (lamh - lam + np.where(lam > 0, lam * np.log(np.where(lam > 0, lam, 1.0) / lamh), 0.0)).mean(1)
    for lab, DD in (("magic", Dm),):
        Ph = opd._props(DD)
        res["ref_magic_truth_mse"] = ((np.log1p(1e4 * Ph) - np.log1p(1e4 * P)) ** 2).mean(1)
np.savez_compressed(fn, **res)
print(prog, setting, "raw %.5f u1 %.5f u2 %.5f r_dm %.3f %s" % (res["raw"].mean(), res["u1"].mean(), res["u2"].mean(),
      res["r_entry_dm"], ("truth_mse %.5f" % res["truth_mse"].mean()) if P is not None else ""), flush=True)
