"""Reproduce OP v1 random_events baseline (seeded) on ligand-target: published AUPRC 0.24117674611812784, OR 0.3269435569755058."""
import numpy as np, pandas as pd, anndata, sys
sys.path.insert(0, "/data/hxr/openproblems_denoise/code/ccc")
from ccc_metric import score_all

ROOT = "/dev/shm/hxr_opd/ccc"
res = pd.read_csv(ROOT + "/data/consensus_liana019.csv")
a = anndata.read_h5ad(ROOT + "/data/prep.h5ad", backed="r")
cats = a.obs["label"].cat.categories
tgt = pd.read_csv(ROOT + "/data/ccc_target.csv")
print("truth", tgt.shape, int(tgt.response.sum()), "top_n", int(tgt.shape[0] * 0.05))

n_events = 1000
rng = np.random.default_rng(seed=1)
ccc_pred = pd.DataFrame({
    "ligand": rng.choice(res["ligand_genesymbol"], n_events),
    "receptor": np.random.choice(res["receptor_genesymbol"], n_events),
    "source": rng.choice(cats, n_events),
    "target": rng.choice(cats, n_events),
    "score": rng.uniform(0, 1, n_events),
})
ccc_pred = ccc_pred.loc[~ccc_pred[["ligand", "target"]].duplicated()]
au, orr, hits = score_all(tgt, ccc_pred)
print(f"random_events  AUPRC {au:.6f} (pub 0.241177)  OR {orr:.6f} (pub 0.326944)  hits {hits}")
# true_events sanity
te = tgt.rename({"response": "score"}, axis=1)
print("true_events", score_all(tgt, te))
# constant
c0 = tgt[["ligand", "target"]].copy(); c0["score"] = 1.0
print("constant", score_all(tgt, c0))
