"""Rebuild the OP v1 tnbc_data dataset object exactly (load -> filter_genes_cells -> map_gene_symbols),
then log_cp10k, and export: (1) h5 with CSC counts/logcounts for R liana; (2) prep.h5ad for controls."""
import collections, sys
import anndata, numpy as np, pandas as pd, scipy.sparse, scanpy as sc, h5py

ROOT = "/dev/shm/hxr_opd/ccc"
MAP = ROOT + "/src/openproblems-65efdc87e3f4048b94b98c6f9fbfe10dae8d5ab0/openproblems/tasks/_cell_cell_communication/cell_cell_communication_ligand_target/datasets/tnbc_wu2021_gene_symbols.csv"


def map_gene_symbols(adata, map_filename):  # verbatim from OP _common/utils.py
    map_df = pd.read_csv(map_filename)
    var = adata.var.rename_axis("alias", axis=0)[[]]
    gene_match_idx = np.isin(var.index, map_df["gene"])
    var_gene_match, var = var.loc[gene_match_idx].copy(), var.loc[~gene_match_idx]
    alias_match_idx = np.isin(var.index, map_df["alias"])
    var_alias_match, var_no_map = (var.loc[alias_match_idx].copy(), var.loc[~alias_match_idx].copy())
    var_alias_match = var_alias_match.reset_index().merge(map_df, on="alias", how="left")
    var_gene_match["gene"] = var_gene_match.index
    var_no_map["gene"] = var_no_map.index
    var_dealiased = pd.concat([var_gene_match.reset_index(), var_no_map.reset_index(), var_alias_match])
    duplicate_idx = var_dealiased["gene"].duplicated(keep=False)
    var_dealiased_many_to_one, var_dealiased_one_to_any = (var_dealiased.loc[duplicate_idx], var_dealiased.loc[~duplicate_idx])
    adata_one_to_any = adata[:, var_dealiased_one_to_any["alias"]]
    adata_one_to_any.var.index = var_dealiased_one_to_any["gene"]
    many_to_one_genes = var_dealiased_many_to_one["gene"].unique()
    many_to_one_X = []
    many_to_one_layers = collections.defaultdict(list)
    for gene in var_dealiased_many_to_one["gene"].unique():
        gene_aliases = var_dealiased_many_to_one.loc[var_dealiased_many_to_one["gene"] == gene, "alias"]
        adata_gene = adata[:, gene_aliases]
        many_to_one_X.append(scipy.sparse.coo_matrix(adata_gene.X.sum(axis=1)))
        for layer_name, layer in adata_gene.layers.items():
            many_to_one_layers[layer_name].append(scipy.sparse.coo_matrix(adata_gene.X.sum(axis=1)))
    return anndata.AnnData(
        X=scipy.sparse.hstack([adata_one_to_any.X] + many_to_one_X).tocsr(),
        obs=adata.obs,
        var=pd.DataFrame(index=np.concatenate([adata_one_to_any.var.index, many_to_one_genes])),
        layers={ln: scipy.sparse.hstack([adata_one_to_any.layers[ln]] + many_to_one_layers[ln]).tocsr() for ln in adata.layers},
        uns=adata.uns, obsm=adata.obsm)


a = sc.read(ROOT + "/data/tnbc.h5ad")
a.uns["var_names_all"] = a.var.index.to_numpy()
sc.pp.filter_genes(a, min_cells=1)
sc.pp.filter_cells(a, min_counts=2)
a.uns["ccc_target"] = a.uns["ccc_target"][["ligand", "target", "response"]]
print("after filter", a.shape)
a = map_gene_symbols(a, MAP)
print("after map", a.shape, "dup var", a.var.index.duplicated().sum())
a.layers["counts"] = a.X.copy()
X = sc.pp.normalize_total(a, target_sum=1e4, inplace=False)["X"]
a.layers["logcounts"] = sc.pp.log1p(X.copy()) if not scipy.sparse.issparse(X) else X.log1p()
a.layers["logcounts"] = scipy.sparse.csr_matrix(a.layers["logcounts"])
a.write_h5ad(ROOT + "/data/prep.h5ad")
# CSC export (genes x cells as dgCMatrix == cells x genes CSR)
with h5py.File(ROOT + "/data/prep_for_r.h5", "w") as f:
    for ln in ["counts", "logcounts"]:
        m = scipy.sparse.csr_matrix(a.layers[ln]); m.sort_indices()
        g = f.create_group(ln)
        g["data"] = m.data.astype(np.float64); g["indices"] = m.indices.astype(np.int32); g["indptr"] = m.indptr.astype(np.int64)
    f["genes"] = np.array(a.var.index.astype(str), dtype="S")
    f["cells"] = np.array(a.obs.index.astype(str), dtype="S")
    f["label"] = np.array(a.obs["label"].astype(str), dtype="S")
    f["label_levels"] = np.array(list(a.obs["label"].cat.categories), dtype="S")
a.uns["ccc_target"].to_csv(ROOT + "/data/ccc_target.csv", index=False)
print("done", a.layers["counts"].nnz)
