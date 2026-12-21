"""Step 4 (prereg addendum, notes/openproblems_denoise_prereg_addendum.md): does the AI method's change to MAGIC
coincide with the zero-parameter depth map (the rescaling Batson 2019 Prop. 3 prescribes and the platform omits)?

For one (dataset, seed) at train_frac 0.9:
  r_entry   correlation over entries of (L_ttt - L_magic) and (L_dm - L_magic), L = log1p(1e4 p_hat)
            (the quantity the platform metric compares), all entries
  frac      (raw(magic) - raw(magic_dm)) / (raw(magic) - raw(ttt))       share of the TTT raw gain the map reproduces
  stack     raw(ttt_dm) - raw(ttt)                                         > 0: mapping TTT again makes it worse
Control (addendum 1b): one-parameter shrink s = c * L_magic, c fitted on training counts only by an inner
0.9/0.1 molecular split; r_shrink, frac_shrink, partial correlations.
Post hoc (added 11-23, after seeing seed 0): the pre-registered grid c in {0.05..1.50} put c_hat on its upper
edge on 13/17 datasets, so the fit is also run on an extended grid up to 5.00 and the shrink with that c
(shrink_ext) is reported alongside; the pre-registered quantities are unchanged.
Also U1/U2 of ttt_dm and of the shrink, and correlations restricted to entries with MAGIC test-depth rate
0.05-1 (where the map acts). All entry-level quantities are accumulated over blocks of cells (memory).
Usage: 04_rediscovery.py <dataset> <seed> [method=ttt]
"""
import os, sys, json, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import opd
import methods as M

name, seed = sys.argv[1], int(sys.argv[2])
meth = sys.argv[3] if len(sys.argv) > 3 else "ttt"
out_dir = os.path.join(opd.ROOT, "out", "rediscovery"); os.makedirs(out_dir, exist_ok=True)
os.makedirs(os.path.join(opd.ROOT, "tmp"), exist_ok=True)
frac = 0.9
B = opd.BLOCK
Xtr_s, Xte_s = opd.get_split(name, frac, seed)
Ntr = np.asarray(Xtr_s.sum(1), dtype=np.float64).ravel()
Nte = np.asarray(Xte_s.sum(1), dtype=np.float64).ravel()
N_hat = Ntr * (1 - frac) / frac
n = Xtr_s.shape[0]

# --- shrink control: c fitted on the training counts only (inner split, seed 10000+seed)
Xi_tr, Xi_te, _ = opd.resplit(Xtr_s, 0.9, 10_000 + seed)
Di = M.magic_v1(opd.dense(Xi_tr), seed)
del Xi_tr
grid_c = np.round(np.arange(0.05, 5.001, 0.05), 3)  # prereg part: c <= 1.50
loss = np.zeros(len(grid_c))
for i0 in range(0, n, B):
    i1 = min(n, i0 + B)
    Lm_b = np.log1p(1e4 * opd._props(Di[i0:i1]))
    Lt_b = opd.log_cp10k(opd.dense(Xi_te[i0:i1]))
    for j, c in enumerate(grid_c):
        loss[j] += ((Lt_b - np.log1p(1e4 * opd._props(np.expm1(c * Lm_b)))) ** 2).sum()
loss /= Di.size
pre = grid_c <= 1.5 + 1e-9
c_hat = float(grid_c[pre][int(np.argmin(loss[pre]))])
c_hat_ext = float(grid_c[int(np.argmin(loss))])
del Di, Xi_te

# --- MAGIC, the AI method, the depth maps, the shrink
Xtr = opd.dense(Xtr_s)
t0 = time.time(); Dm = M.magic_v1(Xtr.copy(), seed); tm = time.time() - t0
t0 = time.time(); Dt = np.maximum(M.METHODS[meth](Xtr.copy(), seed), 0); tt = time.time() - t0
del Xtr
Vm = opd.depth_map(Dm, N_hat, sink=True)
Vt = opd.depth_map(Dt, N_hat, sink=True)
Vs = np.empty_like(Dm)
Vx = np.empty_like(Dm)
for i0 in range(0, n, B):
    i1 = min(n, i0 + B)
    Lb = np.log1p(1e4 * opd._props(Dm[i0:i1]))
    Vs[i0:i1] = np.expm1(c_hat * Lb)
    Vx[i0:i1] = np.expm1(c_hat_ext * Lb)

# --- streaming accumulation over cell blocks
keys = ["magic", "ttt", "dm", "ttt_dm", "shrink", "shrink_ext"]
sq = {k: 0.0 for k in keys}


def new_acc():
    return dict(n=0.0, s1=np.zeros(4), s2=np.zeros((4, 4)))


acc_all, acc_win = new_acc(), new_acc()
n_win = 0
for i0 in range(0, n, B):
    i1 = min(n, i0 + B)
    Lte = opd.log_cp10k(opd.dense(Xte_s[i0:i1]))
    L = {k: np.log1p(1e4 * opd._props(D[i0:i1])) for k, D in zip(keys, (Dm, Dt, Vm, Vt, Vs, Vx))}
    for k in keys:
        sq[k] += float(((Lte - L[k]) ** 2).sum())
    # a = L_ttt - L_magic, b = L_dm - L_magic, s = L_shrink - L_magic
    Z = np.stack([(L["ttt"] - L["magic"]).ravel(), (L["dm"] - L["magic"]).ravel(),
                  (L["shrink"] - L["magic"]).ravel(), (L["shrink_ext"] - L["magic"]).ravel()])
    lam = (opd._props(Dm[i0:i1]) * Nte[i0:i1, None]).ravel()
    w = (lam >= 0.05) & (lam <= 1)
    n_win += int(w.sum())
    for acc, ZZ in ((acc_all, Z), (acc_win, Z[:, w])):
        acc["n"] += ZZ.shape[1]; acc["s1"] += ZZ.sum(1); acc["s2"] += ZZ @ ZZ.T
raw = {k: sq[k] / Dm.size for k in keys}


def corrmat(acc):
    mu = acc["s1"] / acc["n"]
    C = acc["s2"] / acc["n"] - np.outer(mu, mu)
    d = np.sqrt(np.diag(C))
    return C / np.outer(d, d)


def pcorr(R, x, y, z):
    return float((R[x, y] - R[x, z] * R[y, z]) / np.sqrt((1 - R[x, z] ** 2) * (1 - R[y, z] ** 2)))


R, Rw = corrmat(acc_all), corrmat(acc_win)
res = dict(dataset=name, seed=seed, method=meth, raw=raw,
           r_entry=float(R[0, 1]), r_entry_window=float(Rw[0, 1]), window_share=n_win / Dm.size,
           frac=float((raw["magic"] - raw["dm"]) / (raw["magic"] - raw["ttt"])),
           stack=float(raw["ttt_dm"] - raw["ttt"]),
           c_hat=c_hat, loss_c=dict(zip([float(c) for c in grid_c], loss.tolist())),
           r_shrink=float(R[0, 2]), r_shrink_window=float(Rw[0, 2]), r_dm_shrink=float(R[1, 2]),
           frac_shrink=float((raw["magic"] - raw["shrink"]) / (raw["magic"] - raw["ttt"])),
           pcorr_ttt_dm_given_shrink=pcorr(R, 0, 1, 2), pcorr_ttt_shrink_given_dm=pcorr(R, 0, 2, 1),
           pcorr_window_ttt_dm_given_shrink=pcorr(Rw, 0, 1, 2), pcorr_window_ttt_shrink_given_dm=pcorr(Rw, 0, 2, 1),
           c_hat_ext=c_hat_ext, c_hat_ext_on_edge=bool(c_hat_ext >= grid_c[-1] - 1e-9),
           r_shrink_ext=float(R[0, 3]), r_shrink_ext_window=float(Rw[0, 3]), r_dm_shrink_ext=float(R[1, 3]),
           frac_shrink_ext=float((raw["magic"] - raw["shrink_ext"]) / (raw["magic"] - raw["ttt"])),
           pcorr_ttt_dm_given_shrink_ext=pcorr(R, 0, 1, 3), pcorr_ttt_shrink_ext_given_dm=pcorr(R, 0, 3, 1),
           pcorr_window_ttt_dm_given_shrink_ext=pcorr(Rw, 0, 1, 3),
           pcorr_window_ttt_shrink_ext_given_dm=pcorr(Rw, 0, 3, 1),
           seconds=dict(magic=tm, method=tt))
for k, D in dict(ttt_dm=Vt, shrink=Vs, shrink_ext=Vx).items():
    c = opd.criteria_percell(Xte_s, D, which=("u1", "u2"))
    res[k] = {kk: float(v.mean()) for kk, v in c.items()}
json.dump(res, open(os.path.join(out_dir, "%s_%s_s%d.json" % (name, meth, seed)), "w"), indent=1)
print("written", name, meth, seed, flush=True)  # numbers are read by the analysis, not printed
