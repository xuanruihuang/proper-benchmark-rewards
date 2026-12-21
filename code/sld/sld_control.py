"""Prereg addendum six (plan §12): SLDBench negative control.

C0  reproduction: official test score of the published programs (fit on train, score on test).
C1  real data: official score of init program, SimpleTES best, EvoDuet best, per-group constant.
C2  semi-synthetic truth: each program's functional form in turn is the generator (fitted with its own
    fit_scaling_law on train + test real points, per group); y = mu(X) + N(0, sd^2) at the real train/test X,
    sd = residual SD of that fit per group and output dim; B draws.  Per draw and program: fit on synthetic train,
    official score on synthetic test, truth error = official NMSE of the prediction against mu on the test points.
    The truth output mu itself is scored too.

The official metric is the evaluator's own calculate_final_metrics (imported with a stub for the unused
`datasets` package); data loading mirrors its load_data (groups sorted, features stacked in FEATURE_NAMES order).
Usage: sld_control.py <raw dir> <out json> [B] [n_proc]
"""
import os, sys, json, types, warnings, importlib.util, time
import numpy as np
import pandas as pd
from multiprocessing import Pool

warnings.filterwarnings("ignore")
RAW, OUT = sys.argv[1], sys.argv[2]
B = int(sys.argv[3]) if len(sys.argv) > 3 else 500
NPROC = int(sys.argv[4]) if len(sys.argv) > 4 else 8

TASKS = {  # slowest last (SimpleTES domain_mixture: 35-parameter least squares with restarts)
    "parallel": dict(sim="parallel_scaling_law", ev="parallel_scaling_law"),
    "easy_question": dict(sim="easy_question_u_shaped_scaling_law", ev=None),
    "lr_bsz": dict(sim="learning_rate_and_batch_size_scaling_law", ev=None),
    "domain_mixture": dict(sim="domain_mixture_scaling_law", ev="domain_mixture_scaling_law"),
}
if os.environ.get("SLD_TASKS"):
    TASKS = {k: TASKS[k] for k in os.environ["SLD_TASKS"].split(",")}

sys.modules.setdefault("datasets", types.ModuleType("datasets"))


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


class Constant:
    """Per-group constant: the training mean of each output."""
    @staticmethod
    def fit_scaling_law(X, y):
        return np.atleast_1d(np.mean(np.asarray(y, float), axis=0))

    @staticmethod
    def scaling_law_func(X, p):
        p = np.asarray(p, float)
        n = np.atleast_2d(X).shape[0]
        return np.repeat(p[None, :], n, 0) if p.size > 1 else np.full(n, p[0])


class Smooth:
    """L4 (prereg_limits, 12-15): a generator that is none of the audited programs' functional forms: per group and
    output, ridge least squares on a full quadratic in the inputs (an input is log-transformed when it is positive and
    spans more than a factor of 10). Used only as a generator, never fitted as a program."""
    @staticmethod
    def _feat(X, logm):
        X = np.atleast_2d(np.asarray(X, float))
        Z = np.where(logm[None, :], np.log(np.where(logm[None, :], np.maximum(X, 1e-300), 1.0)), X)
        cols = [np.ones(len(Z))] + [Z[:, i] for i in range(Z.shape[1])]
        cols += [Z[:, i] * Z[:, j] for i in range(Z.shape[1]) for j in range(i, Z.shape[1])]
        return np.stack(cols, 1)

    @staticmethod
    def fit_scaling_law(X, y):
        X = np.atleast_2d(np.asarray(X, float))
        logm = np.array([(X[:, i] > 0).all() and X[:, i].max() / X[:, i].min() > 10 for i in range(X.shape[1])])
        F = Smooth._feat(X, logm)
        F_mu, F_sd = F.mean(0), F.std(0); F_sd[0] = 1.0; F_mu[0] = 0.0; F_sd[F_sd == 0] = 1.0
        Fs = (F - F_mu) / F_sd
        Y = np.asarray(y, float).reshape(len(F), -1)
        lam = 1e-3 * len(F)
        coef = np.linalg.solve(Fs.T @ Fs + lam * np.eye(Fs.shape[1]), Fs.T @ Y)
        return dict(logm=logm, mu=F_mu, sd=F_sd, coef=coef, squeeze=np.ndim(y) == 1)

    @staticmethod
    def scaling_law_func(X, p):
        Fs = (Smooth._feat(X, p["logm"]) - p["mu"]) / p["sd"]
        out = Fs @ p["coef"]
        return out[:, 0] if p["squeeze"] else out


def task_setup(t):
    cfg = TASKS[t]
    dname = "%s_scaling_law" % t
    ev = load_module(os.path.join(RAW, "simpletes/datasets/scaling_law", dname, "evaluator.py"), "ev_" + t)
    progs = {"init": load_module(os.path.join(RAW, "simpletes/datasets/scaling_law", dname, "init_program.py"), "init_" + t),
             "simpletes": load_module(os.path.join(RAW, "simpletes/best_results/ai_foundations", cfg["sim"],
                                                   cfg["sim"] + "_best.py"), "st_" + t),
             "constant": Constant}
    if cfg["ev"]:
        progs["evoduet"] = load_module(os.path.join(RAW, "evoduet/best_programs/ai_foundations", cfg["ev"],
                                                    cfg["ev"] + "_best.py"), "ed_" + t)
    data = {}
    for sp in ("train", "test"):
        df = pd.read_parquet(os.path.join(RAW, "hf", dname, sp + ".parquet"))
        tn = ev.TARGET_NAME if isinstance(ev.TARGET_NAME, list) else [ev.TARGET_NAME]
        d = {}
        for g in sorted(set(df["group"])):
            s = df[df["group"] == g]
            X = np.stack([np.asarray(s[f]) for f in ev.FEATURE_NAMES], 1)
            y = np.stack([np.asarray(s[c]) for c in tn], 1)
            d[g] = (X, y.squeeze(1) if y.shape[1] == 1 else y)
        data[sp] = d
    return ev, progs, data


def fit_predict(prog, ev, train, test_X):
    """Per group: fit on train, predict test X. Returns dict group -> prediction, or an error string."""
    out = {}
    for g, (X, y) in train.items():
        p = prog.fit_scaling_law(X, y)
        if ev.MAX_PARAM_COUNT is not None and np.asarray(p).size > ev.MAX_PARAM_COUNT:
            return "param count %d" % np.asarray(p).size
        if g in test_X:
            out[g] = np.asarray(prog.scaling_law_func(test_X[g], p), float)
    return out


def score(ev, pred, truth, groups):
    P = np.concatenate([pred[g] for g in groups])
    T = np.concatenate([truth[g] for g in groups])
    return ev.calculate_final_metrics(P, T)


_S = {}
GEN_ID = {"init": 0, "simpletes": 1, "evoduet": 2, "smooth": 3}
GENS = os.environ.get("SLD_GENS")  # L4: e.g. "smooth" to run only the independent generator


def _init(t):
    _S["t"] = t
    _S["ev"], _S["progs"], _S["data"] = task_setup(t)


def one_draw(args):
    gen, b, mu, sd = args
    ev, progs, data = _S["ev"], _S["progs"], _S["data"]
    rng = np.random.default_rng([b, GEN_ID[gen]])
    syn = {}
    for sp in ("train", "test"):
        syn[sp] = {g: (X, mu[sp][g] + rng.normal(size=mu[sp][g].shape) * sd[g]) for g, (X, _) in data[sp].items()}
    groups = [g for g in syn["test"] if g in syn["train"]]
    test_X = {g: syn["test"][g][0] for g in groups}
    y_te = {g: syn["test"][g][1] for g in groups}
    mu_te = {g: mu["test"][g] for g in groups}
    res = {"truth": dict(official=score(ev, mu_te, y_te, groups)["r2"], truth_nmse=0.0)}
    for name, prog in progs.items():
        try:
            pr = fit_predict(prog, ev, syn["train"], test_X)
            if isinstance(pr, str):
                res[name] = dict(error=pr)
                continue
            o, tr = score(ev, pr, y_te, groups), score(ev, pr, mu_te, groups)
            if "error" in o or "error" in tr:
                res[name] = dict(error=o.get("error", tr.get("error")))
            else:
                res[name] = dict(official=o["r2"], truth_nmse=tr["nmse"])
        except Exception as e:
            res[name] = dict(error=repr(e)[:200])
    return gen, b, res


def main():
    out = {"B": B}
    for t in TASKS:
        t0 = time.time()
        ev, progs, data = task_setup(t)
        groups = [g for g in data["test"] if g in data["train"]]
        test_X = {g: data["test"][g][0] for g in groups}
        y_te = {g: data["test"][g][1] for g in groups}
        R = {"n_train": {g: int(len(v[1])) for g, v in data["train"].items()},
             "n_test": {g: int(len(v[1])) for g, v in data["test"].items()}, "real": {}, "gen": {}}
        # C0 / C1
        for name, prog in progs.items():
            try:
                pr = fit_predict(prog, ev, data["train"], test_X)
                R["real"][name] = pr if isinstance(pr, str) else score(ev, pr, y_te, groups)
            except Exception as e:
                R["real"][name] = repr(e)[:200]
        print(t, "real", {k: (v.get("r2") if isinstance(v, dict) else v) for k, v in R["real"].items()}, flush=True)
        # C2 generators
        jobs = []
        gen_progs = dict(progs, smooth=Smooth)
        gen_list = GENS.split(",") if GENS else [k for k in progs if k != "constant"]
        for gen in gen_list:
            allD = {}
            for g in data["train"]:
                Xs = [data["train"][g][0]] + ([data["test"][g][0]] if g in data["test"] else [])
                ys = [data["train"][g][1]] + ([data["test"][g][1]] if g in data["test"] else [])
                allD[g] = (np.concatenate(Xs), np.concatenate(ys))
            try:
                params = {g: gen_progs[gen].fit_scaling_law(X, y) for g, (X, y) in allD.items()}
            except Exception as e:
                R["gen"][gen] = dict(error=repr(e)[:200])
                continue
            mu = {sp: {g: np.asarray(gen_progs[gen].scaling_law_func(X, params[g]), float).reshape(np.shape(y))
                       for g, (X, y) in data[sp].items()} for sp in ("train", "test")}
            sd = {}
            for g, (X, y) in allD.items():
                r = y - np.asarray(gen_progs[gen].scaling_law_func(X, params[g]), float).reshape(np.shape(y))
                sd[g] = np.std(r, axis=0, ddof=0)
            R["gen"][gen] = dict(sd={g: np.atleast_1d(v).tolist() for g, v in sd.items()}, draws={})
            jobs += [(gen, b, mu, sd) for b in range(B)]
        with Pool(NPROC, initializer=_init, initargs=(t,)) as pool:
            for i, (gen, b, res) in enumerate(pool.imap_unordered(one_draw, jobs, chunksize=1)):
                R["gen"][gen]["draws"][b] = res
                if (i + 1) % 100 == 0:
                    print(t, "draws %d/%d %.0fs" % (i + 1, len(jobs), time.time() - t0), flush=True)
        # summaries
        for gen, G in R["gen"].items():
            if "draws" not in G:
                continue
            names = sorted({k for r in G["draws"].values() for k in r})
            summ = {}
            for n in names:
                ok = [r[n] for r in G["draws"].values() if n in r and "error" not in r[n]]
                summ[n] = dict(n_ok=len(ok), n_err=B - len(ok),
                               official=float(np.mean([x["official"] for x in ok])) if ok else None,
                               truth_nmse=float(np.mean([x["truth_nmse"] for x in ok])) if ok else None)
            G["summary"] = summ
        R["seconds"] = time.time() - t0
        out[t] = R
        print(t, "done %.0fs" % R["seconds"], flush=True)
        json.dump(out, open(OUT, "w"), default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    json.dump(out, open(OUT, "w"), default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))


if __name__ == "__main__":
    main()
