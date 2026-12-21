"""C4: 2605.11258 SNR-CCC from its public code (c28fb9b). LIGAND_TO_TFS/TARGET_TFS are not defined in the public
implementation.py; we inject them from the published derive_ligand_tfs_kegg.py output (re-run here).
Runs the full config grid (to see the spread available to test-set selection) and TF-only scores."""
import importlib.util, json, sys, itertools
import numpy as np, pandas as pd, anndata
sys.path.insert(0, "/data/hxr/openproblems_denoise/code/ccc")
from ccc_metric import score_all
ROOT = "/dev/shm/hxr_opd/ccc"
D = ROOT + "/src/ar_science-c28fb9b/case_studies/ccc/snr_ccc_implementation"
spec = importlib.util.spec_from_file_location("snr_impl", D + "/implementation.py")
snr = importlib.util.module_from_spec(spec); spec.loader.exec_module(snr)
meta = json.load(open(D + "/ligand_tfs_kegg.json"))
snr.LIGAND_TO_TFS = meta["mapping"]; snr.TARGET_TFS = meta["union_tfs"]
print("TFs", len(snr.TARGET_TFS), "mapping", {k: v for k, v in meta["mapping"].items()})

tgt = pd.read_csv(ROOT + "/data/ccc_target.csv")
p = anndata.read_h5ad(ROOT + "/data/prep.h5ad")
a = anndata.AnnData(X=p.layers["counts"].copy(), obs=p.obs.copy(), var=pd.DataFrame(index=p.var.index))
a.uns["ccc_target"] = tgt[["ligand", "target"]].copy()          # response column withheld
a.uns["ligand_receptor_resource"] = pd.read_csv(ROOT + "/data/consensus_liana019.csv")
del p
a = snr.precompute(a, verbose=True)

import os
rows = []
ONLY_BEST = os.environ.get('C4_ONLY_BEST') == '1'
GRID = [('sum', 'log1p', 'tf', 'geom', True)] if ONLY_BEST else None
for agg, gain, sig, comb, coh in (GRID or itertools.product(["max", "sum"], list(snr.GAIN_FNS), ["tf", "tf_specific"], ["mult", "geom"], [False, True])):
    if comb == "geom" and gain != "log1p":
        continue  # gain unused for geom
    b = snr.snr_ccc(a, aggregate_how=agg, gain=gain, signature=sig, combine=comb, coherence=coh, verbose=False)
    pred = b.uns["ccc_pred"]; diag = b.uns["ccc_pred_diag"]
    au, orr, hits = score_all(tgt, pred)
    rows.append(dict(agg=agg, gain=gain, signature=sig, combine=comb, coherence=coh, auprc=au, or_t=orr, hits=hits,
                     n_zero=int((pred["score"] == 0).sum())))
    if agg == "max" and comb == "mult" and gain == "log1p" and not coh:
        z = diag[["ligand", "target", "z_tf"]].rename(columns={"z_tf": "score"})
        z.to_csv(f"{ROOT}/out/extra_pred_C4_TFz_only_{sig}.csv", index=False)
        zc = z.copy(); zc["score"] = zc["score"].clip(lower=0)
        zc.to_csv(f"{ROOT}/out/extra_pred_C4_TFz_only_{sig}_clamped0.csv", index=False)
        print("TF-only", sig, score_all(tgt, z), "clamped", score_all(tgt, zc))
    if agg == "max" and comb == "mult" and gain == "log1p" and sig == "tf" and not coh:
        pred.to_csv(f"{ROOT}/out/extra_pred_SNR_default_max_log1p_tf_mult.csv", index=False)
g = pd.DataFrame(rows).sort_values("auprc", ascending=False)
if not ONLY_BEST:
    pd.set_option("display.width", 200)
print(g.round(4).to_string(index=False))
print("n configs", len(g), "AUPRC range", g.auprc.min(), g.auprc.max(), "n >= 0.248:", int((g.auprc >= 0.2475).sum()))
top = g.iloc[0]
b = snr.snr_ccc(a, aggregate_how=top["agg"], gain=top["gain"], signature=top["signature"], combine=top["combine"], coherence=bool(top["coherence"]), verbose=False)
b.uns["ccc_pred"].to_csv(f"{ROOT}/out/extra_pred_SNR_best_of_grid.csv", index=False)
