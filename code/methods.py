"""Denoising methods, each called as published (default arguments) on a dense cells x genes count matrix.

Sources (all pinned; see notes/openproblems_denoise_prereg.md):
  magic        openproblems v1.0.0 methods/magic.py magic_approx_reverse_norm (seed method of all AI papers)
  magic_v11    task_denoising src/methods/magic (exact solver, log norm, decay 1, t 3) -- platform v1.1 default
  knn          task_denoising src/methods/knn_smoothing (scottgigante-immunai/knn-smoothing@python_package f193976, k=10)
  alra         task_denoising src/methods/alra/script.R with KlugerLab/ALRA f34d465 (norm=log), run in R 4.1.2
  dca          task_denoising src/methods/dca (dca 0.3.x, epochs=300), separate env
  ttt          test-time-training/discover @6c40e82 results/denoising/denoise_ttt.py magic_denoise (mode="balanced", default)
  ttt_mse      same, mode="mse"
  evoduet      Open-Galapagos/EvoDuet @75c9ba3 best_programs/scientific_algorithms/denoising/denoising_best.py
  simpletes    wq-will/SimpleTES @47d3413 .../single_cell_rna_seq_denoising_best.py
  pr39         openproblems-bio/task_denoising PR #39 head 7848fc2 src/methods/mcv_diffusion/script.py (calibrate + denoise)
  aster        arXiv 2602.07040 Appendix A, transcribed by hand (aster_transcribed.py)
  magic_dm     magic followed by the zero-parameter depth map (sink / naive)
"""
import os, sys, subprocess, tempfile, importlib.util, types
import numpy as np
import scipy.sparse as sp
import scprep

ROOT = os.environ.get("OPD_ROOT", "/data/hxr/openproblems_denoise")
SRC = os.path.join(ROOT, "src")


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def magic_v1(X, seed=0):
    from magic import MAGIC
    Y = scprep.utils.matrix_transform(X, np.sqrt)
    Y, libsize = scprep.normalize.library_size_normalize(Y, rescale=1, return_library_size=True)
    Y = MAGIC(solver="approximate", verbose=False, random_state=seed).fit_transform(Y, genes="all_genes")
    Y = scprep.utils.matrix_transform(Y, np.square)
    Y = scprep.utils.matrix_vector_elementwise_multiply(Y, libsize, axis=0)
    return np.asarray(Y, dtype=np.float64)


def magic_v11(X, seed=0):
    from magic import MAGIC
    Y, libsize = scprep.normalize.library_size_normalize(X, rescale=1, return_library_size=True)
    Y = scprep.utils.matrix_transform(Y, np.log1p)
    Y = MAGIC(solver="exact", decay=1, t=3, verbose=False, random_state=seed).fit_transform(Y, genes="all_genes")
    Y = scprep.utils.matrix_transform(Y, np.expm1)
    Y = scprep.utils.matrix_vector_elementwise_multiply(Y, libsize, axis=0)
    return np.asarray(Y, dtype=np.float64)


def knn(X, seed=0):
    import knn_smooth
    return np.asarray(knn_smooth.knn_smoothing(np.asarray(X, dtype=float).T.copy(), k=10).T, dtype=np.float64)


ALRA_R = r"""
.libPaths(c("%(rlib)s", .libPaths()))
suppressMessages({library(Matrix); library(rsvd)})
source("%(alra)s")
set.seed(%(seed)d)
dims <- readBin("%(f)s.dim", "integer", 2)
data <- matrix(readBin("%(f)s.bin", "double", dims[1] * dims[2]), nrow = dims[1], ncol = dims[2])
totalPerCell <- rowSums(data)
data <- sweep(data, 1, totalPerCell, "/")
data <- log1p(data)
data <- alra(data)$A_norm_rank_k_cor_sc
data <- expm1(data)
data <- sweep(data, 1, totalPerCell, "*")
writeBin(as.vector(data), "%(f)s.out")
"""


def alra(X, seed=0):
    X = np.asarray(X, dtype=np.float64)
    with tempfile.TemporaryDirectory(dir=os.path.join(ROOT, "tmp")) as d:
        f = os.path.join(d, "m")
        np.asfortranarray(X).T.ravel().tofile(f + ".bin")  # column-major for R
        np.array(X.shape, dtype=np.int32).tofile(f + ".dim")
        script = ALRA_R % dict(rlib=os.path.join(ROOT, "Rlib"), alra=os.path.join(SRC, "ALRA", "R", "alra.R"),
                               f=f, seed=seed)
        open(f + ".R", "w").write(script)
        r = subprocess.run(["Rscript", f + ".R"], capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError("ALRA failed: " + r.stderr[-2000:])
        Y = np.fromfile(f + ".out", dtype=np.float64).reshape(X.shape[1], X.shape[0]).T
    return np.ascontiguousarray(Y)


DCA_PY = r"""
import sys, numpy as np, anndata as ad, scipy.sparse as sp
import tensorflow as tf, random
seed = int(sys.argv[2]); np.random.seed(seed); random.seed(seed); tf.random.set_seed(seed)
from dca.api import dca
X = np.load(sys.argv[1] + ".npy")
a = ad.AnnData(X=X.astype(np.float32))
dca(a, epochs=300, threads=4, random_state=seed)
np.save(sys.argv[1] + "_out.npy", np.asarray(a.X, dtype=np.float32))
"""


def dca(X, seed=0):
    with tempfile.TemporaryDirectory(dir=os.path.join(ROOT, "tmp")) as d:
        f = os.path.join(d, "m")
        np.save(f + ".npy", np.asarray(X, dtype=np.float32))
        open(f + ".py", "w").write(DCA_PY)
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
        r = subprocess.run([os.path.join(ROOT, "env_dca", "bin", "python"), f + ".py", f, str(seed)],
                           capture_output=True, text=True, env=env)
        if r.returncode != 0:
            raise RuntimeError("DCA failed: " + r.stderr[-2000:])
        return np.load(f + "_out.npy").astype(np.float64)


def cellmapper(X, seed=0):
    """task_denoising src/methods/cellmapper (defaults: kernel umap, norm log, t 3), cellmapper 0.2.3
    (the platform pins >= 0.2.1). Added 12-05 for the leaderboard re-ranking (E2)."""
    import anndata as ad
    import scanpy as sc
    import cellmapper as cm
    np.random.seed(seed)
    X = np.asarray(X, dtype=np.float64)
    a = ad.AnnData(X=sp.csr_matrix(X))
    a.layers["counts"] = a.X.copy()
    sc.pp.normalize_total(a, target_sum=1e4)
    sc.pp.log1p(a)
    sc.pp.highly_variable_genes(a)
    sc.pp.pca(a, random_state=seed)
    cmap = cm.CellMapper(a)
    cmap.compute_neighbors(use_rep="X_pca")
    cmap.compute_mapping_matrix(kernel_method="umap")
    cmap.map_layers(key="counts", t=3)
    Y = cmap.query_imputed.X
    return np.asarray(Y.todense() if sp.issparse(Y) else Y, dtype=np.float64)


def tusoai(X, seed=0):
    """TusoAI (arXiv 2509.23986) final denoising program, Alistair-Turcan/TusoAI TusoAI_ICLR.zip
    examples/single_cell_denoise/denoise_tusoai.py (tuso_model), called on the training counts. Added 12-05 (E4)."""
    if "tusoai" not in _mods:
        _mods["tusoai"] = _load(os.path.join(SRC, "ai", "tusoai_denoise.py"), "tusoai")
    np.random.seed(seed)

    class _A:  # the program reads adata.obsm["train"], .obs, .var and writes adata.obsm["denoised"]
        pass
    a = _A()
    a.obsm = {"train": np.asarray(X, dtype=np.float64).copy()}
    import anndata, pandas as pd
    a.obs, a.var = pd.DataFrame(index=range(X.shape[0])), pd.DataFrame(index=range(X.shape[1]))
    orig = _mods["tusoai"].AnnData
    _mods["tusoai"].AnnData = lambda X, obs=None, var=None: anndata.AnnData(X=X)
    try:
        _mods["tusoai"].tuso_model(a)
    finally:
        _mods["tusoai"].AnnData = orig
    return np.maximum(np.asarray(a.obsm["denoised"], dtype=np.float64), 0)


_mods = {}


def _ttt():
    if "ttt" not in _mods:
        _mods["ttt"] = _load(os.path.join(SRC, "discover", "results", "denoising", "denoise_ttt.py"), "denoise_ttt")
    return _mods["ttt"]


def ttt(X, seed=0, mode="balanced"):
    np.random.seed(seed)
    return np.asarray(_ttt().magic_denoise(np.asarray(X, dtype=np.float64).copy(), mode=mode), dtype=np.float64)


def ttt_mse(X, seed=0):
    return ttt(X, seed, mode="mse")


def evoduet(X, seed=0):
    if "evoduet" not in _mods:
        _mods["evoduet"] = _load(os.path.join(SRC, "ai", "evoduet_denoising_best.py"), "evoduet")
    np.random.seed(seed)
    return np.asarray(_mods["evoduet"].magic_denoise(np.asarray(X, dtype=np.float64).copy()), dtype=np.float64)


def simpletes(X, seed=0):
    if "simpletes" not in _mods:
        _mods["simpletes"] = _load(os.path.join(SRC, "ai", "simpletes_denoising_best.py"), "simpletes")
    np.random.seed(seed)
    return np.asarray(_mods["simpletes"].magic_denoise(np.asarray(X, dtype=np.float64).copy()), dtype=np.float64)


def aster(X, seed=0):
    """Aster (arXiv 2602.07040) program transcribed from the paper's Appendix A (aster_transcribed.py)."""
    if "aster" not in _mods:
        _mods["aster"] = _load(os.path.join(os.path.dirname(os.path.abspath(__file__)), "aster_transcribed.py"), "aster")
    np.random.seed(seed)
    return np.asarray(_mods["aster"].magic_denoise(np.asarray(X, dtype=np.float64).copy()), dtype=np.float64)


def _pr39_module(seed):
    src = open(os.path.join(SRC, "ai", "pr39_mcv_diffusion.py")).read()
    src = src.split('print("Load data", flush=True)')[0]  # functions only, no I/O
    m = types.ModuleType("pr39")
    exec(compile(src, "pr39_mcv_diffusion.py", "exec"), m.__dict__)
    m.par["seed"] = seed
    m.rng = np.random.RandomState(seed)
    return m


def pr39(X, seed=0):
    m = _pr39_module(seed)
    Xs = sp.csr_matrix(np.asarray(X, dtype=np.float32))
    t, b = m.calibrate(Xs)
    return np.asarray(m.denoise(Xs, t, b), dtype=np.float64)


METHODS = dict(magic=magic_v1, magic_v11=magic_v11, knn=knn, alra=alra, dca=dca, ttt=ttt, ttt_mse=ttt_mse,
               evoduet=evoduet, simpletes=simpletes, pr39=pr39, aster=aster, cellmapper=cellmapper, tusoai=tusoai)
AI_METHODS = ["ttt", "ttt_mse", "evoduet", "simpletes", "pr39", "aster", "tusoai"]
