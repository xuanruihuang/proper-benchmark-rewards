"""E1 data: the three openproblems v1.0.0 denoising datasets used by the AI-discovery papers.

  pancreas_v1  load_pancreas(keep_techs=["inDrop1"])            (search set of TTT-Discover, CURIO, ...)
  pbmc_v1      load_tenx_1k_pbmc()                              (reported)
  tms_lung_v1  load_tabula_muris_senis(["lung"], ["droplet"])    (reported), with the cellxgene API fix shipped
                in test-time-training/discover (openproblems_api_fix.patch)

Replicates openproblems v1.0.0 (f54e8e9) data/{pancreas,tenx,tabula_muris_senis}.py and utils.filter_genes_cells,
then saves the counts (CSR int64) and obs to data_v1/<name>/counts.npz + obs.csv. The split itself
(tasks/denoising/datasets/utils.split_data) is v1_split() in opd_v1.py.

Usage: 10_v1_data.py [name ...]     (downloads go through $https_proxy if set)
"""
import os, sys, json, tempfile, subprocess
import numpy as np
import scipy.sparse as sp
import anndata as ad
import scanpy as sc

ROOT = os.environ.get("OPD_ROOT", "/data/hxr/openproblems_denoise")
OUT = os.path.join(ROOT, "data_v1")
PBMC_1K_URL = "https://ndownloader.figshare.com/files/36088667"
PANCREAS_URL = "https://ndownloader.figshare.com/files/36086813"
TMS_COLLECTION = "0b9d8a04-bb9d-44da-aa27-705bb65b54eb"
TMS_API = "https://api.cellxgene.cziscience.com/curation/v1/collections/" + TMS_COLLECTION
METHOD_ALIASES = {"10x 3' v2": "droplet", "Smart-seq2": "facs"}


def download(url, path):
    r = subprocess.run(["curl", "-sSL", "--retry", "5", "--speed-limit", "50000", "--speed-time", "120",
                        "-o", path, url], capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError("download failed %s: %s" % (url, r.stderr[-500:]))
    print("downloaded", url, os.path.getsize(path) // 2**20, "MB", flush=True)


def filter_genes_cells(a):
    """openproblems v1.0.0 data/utils.filter_genes_cells"""
    if "var_names_all" not in a.uns:
        a.uns["var_names_all"] = a.var.index.to_numpy()
    sc.pp.filter_genes(a, min_cells=1)
    sc.pp.filter_cells(a, min_counts=2)


def load_pbmc(tmp):
    f = os.path.join(tmp, "pbmc.h5ad"); download(PBMC_1K_URL, f)
    a = sc.read_h5ad(f); filter_genes_cells(a)
    return a


def load_pancreas(tmp):
    f = os.path.join(tmp, "pancreas.h5ad"); download(PANCREAS_URL, f)
    a = sc.read(f)
    a = a[a.obs["tech"].isin(["inDrop1"])].copy()
    a.layers["log_normalized"] = a.X
    a.X = a.layers["counts"]
    filter_genes_cells(a)
    return a


def load_tms_lung(tmp):
    out = subprocess.run(["curl", "-sSL", "--retry", "5", TMS_API], capture_output=True, text=True, check=True).stdout
    datasets = json.loads(out)["datasets"]
    keep = []
    for d in datasets:  # v1.0.0 matching_dataset(), method_list=["droplet"], organ_list=["lung"]
        if len(d["assay"]) > 1 or len(d["tissue"]) > 1:
            continue
        if METHOD_ALIASES.get(d["assay"][0]["label"]) != "droplet" or d["tissue"][0]["label"] != "lung":
            continue
        keep.append(d)
    print("TMS lung droplet datasets:", [(d["dataset_id"], d.get("title")) for d in keep], flush=True)
    parts = []
    for d in keep:  # load_raw_counts() with the API fix (dataset_id, embedded assets, asset["url"])
        assets = [x for x in d["assets"] if x["filetype"] == "H5AD"]
        assert len(assets) == 1
        f = os.path.join(tmp, "%s_%s.h5ad" % (TMS_COLLECTION, d["dataset_id"]))
        download(assets[0]["url"], f)
        a = sc.read_h5ad(f)
        filter_genes_cells(a)
        if getattr(a, "raw", None) is not None:
            a = a.raw.to_adata()
        parts.append(a)
    a = ad.concat(parts, join="outer")
    if "is_primary_data" in a.obs:
        del a.obs["is_primary_data"]
    return a


LOADERS = dict(pancreas_v1=load_pancreas, pbmc_v1=load_pbmc, tms_lung_v1=load_tms_lung)

if __name__ == "__main__":
    names = sys.argv[1:] or list(LOADERS)
    for name in names:
        d = os.path.join(OUT, name)
        if os.path.exists(os.path.join(d, "counts.npz")):
            print("exists", name); continue
        os.makedirs(d, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=os.path.join(ROOT, "tmp")) as tmp:
            a = LOADERS[name](tmp)
        X = sp.csr_matrix(a.X)
        assert np.allclose(X.data, np.round(X.data)), name + ": not integer counts"
        X = sp.csr_matrix((np.round(X.data).astype(np.int64), X.indices, X.indptr), shape=X.shape)
        sp.save_npz(os.path.join(d, "counts.npz"), X)
        a.obs.to_csv(os.path.join(d, "obs.csv"))
        np.savetxt(os.path.join(d, "var_names.txt"), a.var_names.to_numpy().astype(str), fmt="%s")
        print(name, X.shape, "total counts", int(X.sum()), flush=True)
