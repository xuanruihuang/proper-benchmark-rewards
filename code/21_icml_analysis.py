"""Analysis of the ICML additions (notes/openproblems_denoise_icml_plan.md, E1-E9). Descriptive tables and the
pre-registered checks; every number of the ICML paper's new results is read from out/analysis/icml.json.

Sections (each skipped with a note if its inputs are missing):
  E1  original protocol: headline and its two halves per dataset x method (seed means and per seed); Poisson share
      of the headline gain over MAGIC v1.0.0 (prediction a: seeds 1-4); Delta' and resolved wins/losses under
      raw / U1 / U2 (five seeds; pancreas also seed 42); three tests per AI method (seeds 0-2; prediction b).
  E2  leaderboard: platform aggregate (scaled raw and scaled reversed Poisson, mean over the two, mean over 17
      datasets, seeds 0-4) and corrected aggregate (scaled U1, U2); ranks; Kendall tau; prediction (top-1 of the
      platform aggregate not in the top 3 of the corrected aggregate).
  E3  three tests per AI method and seed on the 17 platform datasets (seeds 0-2), pass counts.
  E5  downsampled truth: per dataset x depth, every method's truth error relative to MAGIC v1.0.0 (resolved over
      3 seeds + cell bootstrap); Kendall tau of raw / U1 / U2 with each truth error over methods; predictions a-c.
  E6  downstream: kNN accuracy / macro-F1 per method (seeds 0-2); gene-gene correlation recovery (from E5).
  E7  controlled searches: best programs per reward x seed, their criteria on the search set and on held-out
      settings (out/e7/eval); predictions a-c.
  E9  sensitivity: sign of TTT - MAGIC under each setting.
Usage: 21_icml_analysis.py
"""
import os, sys, json, glob
import numpy as np
import scipy.stats
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import opd

R = opd.ROOT
RUNS = os.path.join(R, "out", "runs")
rng = np.random.default_rng(0)
V1 = ["pancreas_v1", "pbmc_v1", "tms_lung_v1"]
READS = {"allen_brain_atlas", "mouse_hspc_nestorowa2016", "mouse_blood_olsson_labelled"}
UMI = [d for d in opd.DATASETS if d not in READS]
AI = ["ttt", "ttt_mse", "evoduet", "simpletes", "aster", "pr39", "tusoai"]
HUMAN = ["magic", "magic_v11", "knn", "alra", "dca", "cellmapper"]
ALLM = ["nd", "perfect"] + HUMAN + AI + ["magic_dm_sink"]
res = {}


def load_split(d, frac, s):
    out = {}
    for f in glob.glob(os.path.join(RUNS, d, "f%.1f_s%d" % (frac, s), "*.npz")):
        m = os.path.basename(f)[:-4]
        z = np.load(f)
        out[m] = {c: z["full__" + c] for c in ("raw", "u1", "u2") if "full__" + c in z}
        if "platform_poisson_reversed" in z:
            out[m]["pois"] = float(z["platform_poisson_reversed"])
    return out


def seeds(d, frac=0.9):
    p = os.path.join(RUNS, d)
    return sorted(int(x.split("_s")[1]) for x in os.listdir(p) if x.startswith("f%.1f_" % frac)) if os.path.isdir(p) else []


def boot_ci(x, n=10000, stat=np.mean):
    x = np.asarray(x, dtype=float)
    b = stat(x[rng.integers(0, len(x), (n, len(x)))], axis=1)
    return [float(stat(x)), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]


def resolved(per_seed_a, per_seed_b, cells_a, cells_b, nboot=1000):
    """a - b: mean over seeds, floor = 2 max(seed SE, cell-bootstrap SE on the first seed); returns (mean, floor)."""
    d = np.array(per_seed_a) - np.array(per_seed_b)
    se_s = d.std(ddof=1) / np.sqrt(len(d)) if len(d) > 1 else np.nan
    dd = cells_a - cells_b
    se_c = dd[rng.integers(0, len(dd), (nboot, len(dd)))].mean(1).std(ddof=1)
    return float(d.mean()), float(2 * np.nanmax([se_s, se_c]))


def compare_block(dsets, frac=0.9, ref="magic", methods=None, crit=("raw", "u1", "u2"), seed_list=None):
    """Delta'_c(m) = [c(ref) - c(m)] / [c(nd) - c(perfect)] per dataset (seed mean), resolved wins / losses."""
    out = {}
    for d in dsets:
        S = seed_list or seeds(d, frac)
        L = {s: load_split(d, frac, s) for s in S}
        for m in methods or ALLM:
            for c in crit:
                ok = [s for s in S if all(k in L[s] and c in L[s][k] for k in (m, ref, "nd", "perfect"))]
                if not ok:
                    continue
                dn = [(L[s][ref][c].mean() - L[s][m][c].mean()) / (L[s]["nd"][c].mean() - L[s]["perfect"][c].mean())
                      for s in ok]
                mu, fl = resolved([L[s][ref][c].mean() for s in ok], [L[s][m][c].mean() for s in ok],
                                  L[ok[0]][ref][c], L[ok[0]][m][c])
                out.setdefault(m, {}).setdefault(c, {})[d] = dict(
                    delta=float(np.mean(dn)), diff=mu, floor=fl, win=bool(mu > fl), lose=bool(mu < -fl),
                    n_seeds=len(ok), value=float(np.mean([L[s][m][c].mean() for s in ok])))
    return out


def summarise(block, dsets):
    s = {}
    for m, bc in block.items():
        for c, per in bc.items():
            ds = [d for d in dsets if d in per]
            if not ds:
                continue
            x = [per[d]["delta"] for d in ds]
            s.setdefault(m, {})[c] = dict(n=len(ds), mean_ci=boot_ci(x), median=float(np.median(x)),
                                          n_win=sum(per[d]["win"] for d in ds), n_lose=sum(per[d]["lose"] for d in ds))
    return s


# ---------------------------------------------------------------- E1
def e1():
    out = {"headline": {}, "poisson_share": {}, "tests": {}}
    for d in V1:
        S = seeds(d)
        for s in S:
            L = load_split(d, 0.9, s)
            if "nd" not in L or "perfect" not in L or "pois" not in L.get("perfect", {}):
                continue
            nd, pf = L["nd"], L["perfect"]
            for m, v in L.items():
                if "pois" not in v:
                    continue
                mse_n = (nd["raw"].mean() - v["raw"].mean()) / (nd["raw"].mean() - pf["raw"].mean())
                pois_n = (nd["pois"] - v["pois"]) / (nd["pois"] - pf["pois"])
                out["headline"].setdefault(d, {}).setdefault(m, {})[s] = dict(mse_norm=mse_n, pois_norm=pois_n,
                                                                               headline=(mse_n + pois_n) / 2)
        H = out["headline"].get(d, {})
        if "magic" in H:
            for m in H:
                if m == "magic":
                    continue
                sh = {}
                for s in H[m]:
                    if s in H["magic"]:
                        g = H[m][s]["headline"] - H["magic"][s]["headline"]
                        sh[s] = dict(gain=g, poisson_part=(H[m][s]["pois_norm"] - H["magic"][s]["pois_norm"]) / 2,
                                     share=((H[m][s]["pois_norm"] - H["magic"][s]["pois_norm"]) / 2) / g if g else None)
                out["poisson_share"].setdefault(d, {})[m] = sh
    out["compare"] = compare_block(V1, seed_list=None)
    # prediction (a): seeds 1-4, Poisson share of TTT's headline gain < 15% on PBMC and TMS
    pa = {}
    for d in ("pbmc_v1", "tms_lung_v1"):
        sh = out["poisson_share"].get(d, {}).get("ttt", {})
        pa[d] = {s: sh[s]["share"] for s in sh if s in (1, 2, 3, 4)}
    out["pred_a"] = dict(values=pa, holds=all(v is not None and v < 0.15 for dd in pa.values() for v in dd.values())
                         if any(pa.values()) else None)
    # three tests (04_rediscovery outputs)
    for f in glob.glob(os.path.join(R, "out", "rediscovery", "*_v1_*_s*.json")):
        j = json.load(open(f))
        out["tests"].setdefault(j["method"], {}).setdefault(j["dataset"], {})[j["seed"]] = dict(
            r=j["r_entry"], frac=j["frac"], stack=j["stack"],
            passed=bool(j["r_entry"] >= 0.7 and j["frac"] >= 0.5 and j["stack"] > 0))
    pb = {}
    for d in ("pbmc_v1", "tms_lung_v1"):
        t = out["tests"].get("ttt", {}).get(d, {})
        if t:
            m = {k: float(np.mean([t[s][k] for s in t])) for k in ("r", "frac", "stack")}
            pb[d] = dict(means=m, passed=bool(m["r"] >= 0.7 and m["frac"] >= 0.5 and m["stack"] > 0), n_seeds=len(t))
    out["pred_b"] = pb
    pc = {}
    for d in V1:
        for c in ("u1", "u2"):
            x = out["compare"].get("ttt", {}).get(c, {}).get(d)
            if x:
                pc.setdefault(d, {})[c] = dict(delta=x["delta"], lose=x["lose"])
    out["pred_c"] = dict(values=pc, holds=all(v["lose"] for dd in pc.values() for v in dd.values()) if pc else None)
    return out


# ---------------------------------------------------------------- E2
def e2():
    pp = json.load(open(os.path.join(R, "out", "analysis", "perfect_pois.json")))
    agg = {}
    per_ds = {}
    den = {}  # platform Poisson scaling: nd and perfect reversed Poisson per dataset (mean over seeds)
    for d in opd.DATASETS:
        for s in seeds(d):
            L = load_split(d, 0.9, s)
            if "nd" not in L or "perfect" not in L:
                continue
            pfp = pp.get(d, {}).get(str(s))
            if "pois" in L["nd"] and pfp is not None:
                den.setdefault(d, []).append((L["nd"]["pois"], pfp))
            for m, v in L.items():
                if m in ("perfect", "magic_dm_naive"):
                    continue
                sc = {}
                for c in ("raw", "u1", "u2"):
                    sc[c] = (L["nd"][c].mean() - v[c].mean()) / (L["nd"][c].mean() - L["perfect"][c].mean())
                if "pois" in v and pfp is not None:
                    sc["pois"] = (L["nd"]["pois"] - v["pois"]) / (L["nd"]["pois"] - pfp)
                per_ds.setdefault(m, {}).setdefault(d, []).append(sc)
    # The scaling is degenerate where "no denoising" already scores at or below the perfect control on the reversed
    # Poisson (denominator <= 0); found on 12-11 after the E2 prediction was read.  platform_valid drops those datasets.
    den = {d: tuple(float(x) for x in np.mean(v, 0)) for d, v in den.items()}
    VALID = [d for d in opd.DATASETS if d in den and den[d][0] > den[d][1]]
    for m, dd in per_ds.items():
        if len(dd) < len(opd.DATASETS):
            continue
        plat = [np.mean([(x["raw"] + x["pois"]) / 2 for x in dd[d]]) for d in opd.DATASETS if all("pois" in x for x in dd[d])]
        corr = [np.mean([(x["u1"] + x["u2"]) / 2 for x in dd[d]]) for d in opd.DATASETS]
        plat_umi = [np.mean([(x["raw"] + x["pois"]) / 2 for x in dd[d]]) for d in UMI if all("pois" in x for x in dd[d])]
        corr_umi = [np.mean([(x["u1"] + x["u2"]) / 2 for x in dd[d]]) for d in UMI]
        agg[m] = dict(platform=float(np.mean(plat)) if len(plat) == 17 else None, corrected=float(np.mean(corr)),
                      platform_umi=float(np.mean(plat_umi)) if len(plat_umi) == 14 else None,
                      corrected_umi=float(np.mean(corr_umi)),
                      raw_only=float(np.mean([np.mean([x["raw"] for x in dd[d]]) for d in opd.DATASETS])))
        pv = [np.mean([(x["raw"] + x["pois"]) / 2 for x in dd[d]]) for d in VALID if all("pois" in x for x in dd[d])]
        agg[m]["platform_valid"] = float(np.mean(pv)) if len(pv) == len(VALID) else None
        agg[m]["corrected_valid"] = float(np.mean([np.mean([(x["u1"] + x["u2"]) / 2 for x in dd[d]]) for d in VALID]))
    ms = [m for m in agg if agg[m]["platform"] is not None and m != "magic_dm_sink"]
    rank = lambda key: {m: i + 1 for i, m in enumerate(sorted(ms, key=lambda m: -agg[m][key]))}
    rp, rc = rank("platform"), rank("corrected")
    tau = scipy.stats.kendalltau([agg[m]["platform"] for m in ms], [agg[m]["corrected"] for m in ms])[0]
    top = min(ms, key=lambda m: rp[m])
    mv = [m for m in ms if agg[m]["platform_valid"] is not None]
    rankv = lambda key: {m: i + 1 for i, m in enumerate(sorted(mv, key=lambda m: -agg[m][key]))}
    rpv, rcv = rankv("platform_valid"), rankv("corrected_valid")
    topv = min(mv, key=lambda m: rpv[m])
    valid = dict(datasets=VALID, excluded=[d for d in opd.DATASETS if d not in VALID], denominators=den,
                 rank_platform=rpv, rank_corrected=rcv, top_platform=topv, top_platform_rank_corrected=rcv[topv],
                 kendall_tau=float(scipy.stats.kendalltau([agg[m]["platform_valid"] for m in mv],
                                                          [agg[m]["corrected_valid"] for m in mv])[0]))
    # Post hoc (user 12-12, decided after seeing TTT's scaled Poisson scores): the MSE half of the platform aggregate
    # alone (raw_only: platform nd/perfect scaling, all 17 datasets, seeds 0-4, same methods).
    rr = rank("raw_only")
    mse_only = dict(rank=rr, rank_ttt=rr["ttt"], rank_magic=rr["magic"], top=min(ms, key=lambda m: rr[m]),
                    tau_platform=float(scipy.stats.kendalltau([agg[m]["raw_only"] for m in ms],
                                                              [agg[m]["platform"] for m in ms])[0]),
                    tau_corrected=float(scipy.stats.kendalltau([agg[m]["raw_only"] for m in ms],
                                                               [agg[m]["corrected"] for m in ms])[0]))
    return dict(aggregate=agg, rank_platform=rp, rank_corrected=rc, kendall_tau=float(tau), top_platform=top,
                top_platform_rank_corrected=rc[top], pred_holds=bool(rc[top] > 3), methods=ms, valid_scaling=valid,
                mse_only=mse_only)


# ---------------------------------------------------------------- E3
def e3():
    t = {}
    for f in glob.glob(os.path.join(R, "out", "rediscovery", "*.json")):
        j = json.load(open(f))
        if j["dataset"] not in opd.DATASETS or j["seed"] not in (0, 1, 2):
            continue
        t.setdefault(j["method"], {}).setdefault(j["dataset"], {})[j["seed"]] = (j["r_entry"], j["frac"], j["stack"])
    out = {}
    for m, dd in t.items():
        full = {d: v for d, v in dd.items() if len(v) == 3}
        mean = {d: np.mean(np.array(list(v.values())), 0) for d, v in full.items()}
        passed = {d: bool(x[0] >= 0.7 and x[1] >= 0.5 and x[2] > 0) for d, x in mean.items()}
        same = {d: len({bool(v[s][0] >= 0.7 and v[s][1] >= 0.5 and v[s][2] > 0) for s in v}) == 1 for d, v in full.items()}
        out[m] = dict(n_datasets=len(full), n_pass=sum(passed.values()), n_pass_umi=sum(passed[d] for d in passed if d in UMI),
                      n_umi=sum(d in UMI for d in passed), passed=passed, consistent_over_seeds=sum(same.values()),
                      r_median=float(np.median([x[0] for x in mean.values()])) if mean else None,
                      frac_median=float(np.median([x[1] for x in mean.values()])) if mean else None)
    return out


# ---------------------------------------------------------------- E5
def e5():
    base = os.path.join(R, "out", "truth")
    rows = {}
    for dpath in glob.glob(os.path.join(base, "*_T*_s*")):
        meta = json.load(open(os.path.join(dpath, "meta.json"))) if os.path.exists(os.path.join(dpath, "meta.json")) else None
        if not meta or meta.get("skipped"):
            continue
        # prereg: the two full-length datasets plus UMI datasets.  14_downsample_truth.py let the read dataset
        # mouse_blood_olsson_labelled in as if it were UMI (its "deep" cells have ~26k reads); excluded 12-11.
        if meta["dataset"] in READS and not meta["full_length"]:
            continue
        L = {}
        for f in glob.glob(os.path.join(dpath, "*.npz")):
            z = np.load(f)
            L[os.path.basename(f)[:-4]] = {k: z[k] for k in z.files if k != "seconds"}
        rows[(meta["dataset"], meta["T"], meta["seed"])] = (meta, L)
    out = {"per": {}, "tau": {}, "pred": {}}
    keys = sorted({(d, T) for d, T, s in rows})
    for d, T in keys:
        S = sorted(s for dd, TT, s in rows if dd == d and TT == T)
        Ls = {s: rows[(d, T, s)][1] for s in S}
        ms = sorted(set.intersection(*[set(Ls[s]) for s in S]))
        if "magic" not in ms:
            continue
        per = {}
        for m in ms:
            for c in ("truth_mse", "truth_kl", "raw", "u1", "u2"):
                mu, fl = resolved([Ls[s]["magic"][c].mean() for s in S], [Ls[s][m][c].mean() for s in S],
                                  Ls[S[0]]["magic"][c], Ls[S[0]][m][c])
                per.setdefault(m, {})[c] = dict(value=float(np.mean([Ls[s][m][c].mean() for s in S])), diff=mu, floor=fl,
                                                better=bool(mu > fl), worse=bool(mu < -fl))
            per[m]["genecorr"] = float(np.mean([float(Ls[s][m]["genecorr_spearman"]) for s in S]))
        out["per"]["%s|%d" % (d, T)] = dict(n_seeds=len(S), methods=per, meta=rows[(d, T, S[0])][0])
        # Kendall tau of each criterion with each truth error, over methods (excluding truth / truth_dm), per seed
        cand = [m for m in ms if m not in ("truth", "truth_dm")]
        for s in S:
            for tcrit in ("truth_mse", "truth_kl"):
                tv = [Ls[s][m][tcrit].mean() for m in cand]
                for c in ("raw", "u1", "u2"):
                    tau = scipy.stats.kendalltau([Ls[s][m][c].mean() for m in cand], tv)[0]
                    out["tau"].setdefault(tcrit, {}).setdefault(c, []).append(float(tau))
    for tcrit in out["tau"]:
        out["tau"][tcrit] = {c: dict(median=float(np.median(v)), n=len(v), values=v) for c, v in out["tau"][tcrit].items()}
    umi_depth = [k for k in out["per"] if not out["per"][k]["meta"]["full_length"]]
    allk = list(out["per"])
    # (a) TTT worse than MAGIC on truth_mse in > 1/2 of (dataset, depth) cells
    a = [out["per"][k]["methods"]["ttt"]["truth_mse"]["worse"] for k in allk if "ttt" in out["per"][k]["methods"]]
    out["pred"]["a"] = dict(n=len(a), n_worse=int(sum(a)), holds=bool(sum(a) > len(a) / 2) if a else None)
    tm = out["tau"].get("truth_mse", {})
    if tm:
        out["pred"]["b"] = dict(raw=tm["raw"]["median"], u1=tm["u1"]["median"], u2=tm["u2"]["median"],
                                holds=bool(tm["raw"]["median"] < tm["u1"]["median"] and tm["raw"]["median"] < tm["u2"]["median"]))
    c_ = [out["per"][k]["methods"]["truth"]["raw"]["value"] > out["per"][k]["methods"]["magic"]["raw"]["value"]
          for k in allk if "truth" in out["per"][k]["methods"]]
    out["pred"]["c"] = dict(n=len(c_), n_truth_loses=int(sum(c_)), holds=bool(all(c_)) if c_ else None)
    dm_ = [out["per"][k]["methods"]["truth_dm"]["raw"]["value"] < out["per"][k]["methods"]["truth"]["raw"]["value"]
           for k in allk if "truth_dm" in out["per"][k]["methods"]]
    out["truth_dm_beats_truth_on_raw"] = dict(n=len(dm_), n_beats=int(sum(dm_)) if dm_ else 0)
    return out


# ---------------------------------------------------------------- E6
def e6():
    out = {}
    for f in glob.glob(os.path.join(R, "out", "downstream", "*.json")):
        j = json.load(open(f))
        for m, v in j["methods"].items():
            if "accuracy" in v:
                out.setdefault(j["dataset"], {}).setdefault(m, []).append((v["accuracy"], v["macro_f1"]))
    return {d: {m: dict(acc=float(np.mean([x[0] for x in v])), f1=float(np.mean([x[1] for x in v])), n=len(v))
                for m, v in dd.items()} for d, dd in out.items()}


# ---------------------------------------------------------------- E7
def e7():
    out = {"a": {}, "b": {}, "eval": {}}
    for f in glob.glob(os.path.join(R, "out", "e7", "R*_s*.json")):
        j = json.load(open(f))
        out["a"]["%s_s%d" % (j["reward"], j["seed"])] = dict(params=j["best"]["params"],
                                                            **{k: j["best"][k] for k in ("R0", "R1", "R2", "pois_norm")})
    for f in glob.glob(os.path.join(R, "out", "e7b", "R*_s*.jsonl")):
        recs = [json.loads(l) for l in open(f)]
        rw = os.path.basename(f).split("_")[0]
        valid = [r for r in recs if r.get("ok") and r.get("valid")]
        if valid:
            b = min(valid, key=lambda r: r[rw])
            out["b"][os.path.basename(f)[:-6]] = dict(n=len(recs) - 1, n_valid=len(valid) - 1, best_id=b["id"],
                                                    **{k: b[k] for k in ("R0", "R1", "R2", "pois_norm")})
    for f in glob.glob(os.path.join(R, "out", "e7", "eval", "*.npz")):
        prog, setting = os.path.basename(f)[:-4].split("__")
        z = np.load(f)
        out["eval"].setdefault(prog, {})[setting] = {k: float(np.mean(z[k])) for k in z.files if k != "seconds"}
    return out


# ---------------------------------------------------------------- E9
def e9():
    out = {}
    for f in glob.glob(os.path.join(R, "out", "sensitivity", "*.json")):
        j = json.load(open(f))
        out[j["dataset"]] = {k: v["ttt_better"] for k, v in j["ttt_vs_magic"].items()}
    agg = {}
    for d, dd in out.items():
        for k, b in dd.items():
            agg.setdefault(k, {"ttt_better": 0, "n": 0, "umi_better": 0, "n_umi": 0})
            agg[k]["ttt_better"] += b; agg[k]["n"] += 1
            if d in UMI:
                agg[k]["umi_better"] += b; agg[k]["n_umi"] += 1
    return dict(per_dataset=out, aggregate=agg)


for name, fn in (("E1", e1), ("E2", e2), ("E3", e3), ("E5", e5), ("E6", e6), ("E7", e7), ("E9", e9)):
    try:
        res[name] = fn()
        print(name, "ok", flush=True)
    except Exception as ex:
        import traceback
        res[name] = dict(error=traceback.format_exc()[-600:])
        print(name, "skipped:", repr(ex)[:200], flush=True)


def clean(o):
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.bool_):
        return bool(o)
    return o


json.dump(clean(res), open(os.path.join(R, "out", "analysis", "icml.json"), "w"), indent=1)
print("written out/analysis/icml.json")
