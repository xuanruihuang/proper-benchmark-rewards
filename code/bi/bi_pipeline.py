"""Batch-integration truth test (prereg addendum five, notes/openproblems_denoise_icml_plan.md section 10).
Driver for the Open Problems v2.0.0 component scripts (run verbatim through run_viash.py), adapted from the
11-30 probe (work/sc_round2/batch_integration/pipeline.py): own root, own environments, direct S3, no proxy.

Usage: bi_pipeline.py build <ds>                         real dataset from Census 2023-07-25 (platform loader)
       bi_pipeline.py process_raw <ds>                   log_cp -> hvg -> pca -> knn -> process_dataset on data/<ds>/raw.h5ad
       bi_pipeline.py full <ds> <method_or_control>      run method + transform + leiden + 13 metrics (+ U if truth exists)
       bi_pipeline.py score <ds> <run_id> <types,...>    transform + leiden + metrics for an integrated.h5ad made elsewhere
"""
import sys, os, json, subprocess, re, yaml, shutil, time

B = "/dev/shm/hxr_opd/bi"
TIB = f"{B}/src/task_batch_integration-2.0.0"
OP = f"{B}/src/openproblems-2.0.0"
HELP = f"{B}/helpers"
PY = f"{B}/env/bin/python"
GPY = f"{B}/genv/bin/python"
RUN = "/data/hxr/openproblems_denoise/code/bi/run_viash.py"
STATION = "/data/hxr/openproblems_denoise/bi_src/station_sota_script.py"
RES = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
THREADS = {k: "1" for k in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS",
                            "NUMBA_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"]}
THREADS["NUMPY_MADVISE_HUGEPAGE"] = "0"


def run(script, par, meta, tag, py=PY, env=None):
    os.makedirs(f"{B}/cfg", exist_ok=True)
    cf = f"{B}/cfg/{tag}.json"
    meta = {"resources_dir": HELP, **meta}
    # BI_CENSUS_PROXY=1: Census through the server's local http proxy (connection detail only; added 12-15 for L2,
    # direct S3 stalled at ~14 kB/s)
    json.dump({"par": par, "meta": meta, "census_proxy": os.environ.get("BI_CENSUS_PROXY") == "1"}, open(cf, "w"))
    t = time.time()
    e = dict(os.environ, **THREADS, **(env or {}))
    r = subprocess.run([py, RUN, script, cf], env=e)
    print(f"[{time.strftime('%H:%M:%S')}] {tag} rc={r.returncode} {time.time()-t:.0f}s", flush=True)
    if r.returncode != 0:
        raise SystemExit(f"FAILED {tag}")


def ds_params(name):
    txt = open(f"{OP}/src/datasets/resource_scripts/cellxgene_census.sh").read()
    block = re.search(r"cat > \"/tmp/params.yaml\" << 'HERE'\n(.*?)\nHERE", txt, re.S).group(1)
    for p in yaml.safe_load(block)["param_list"]:
        if p["id"] == f"cellxgene_census/{name}":
            return p
    raise KeyError(name)


def build(name):
    d = f"{B}/data/{name}"; os.makedirs(d, exist_ok=True)
    p = ds_params(name)
    ob = p["obs_batch"]; ob = ob if isinstance(ob, list) else [ob]
    if not os.path.exists(f"{d}/raw.h5ad"):
        uri = f"s3://cellxgene-census-public-us-west-2/cell-census/{p['census_version']}/soma/"
        par = dict(input_uri=uri, census_version=p["census_version"], species=p["species"],
                   obs_value_filter=p["obs_value_filter"], cell_filter_grouping=None,
                   cell_filter_minimum_count=None, cell_filter_min_genes=50, cell_filter_min_counts=0,
                   gene_filter_min_cells=5, gene_filter_min_counts=0, obs_batch=ob, obs_batch_separator="+",
                   dataset_id=p["id"], dataset_name=p["dataset_name"], dataset_url=p["dataset_url"],
                   dataset_reference=p["dataset_reference"], dataset_summary=p["dataset_summary"],
                   dataset_description=p["dataset_description"], dataset_organism=p["dataset_organism"],
                   output=f"{d}/raw.h5ad", output_compression="gzip")
        run(f"{OP}/src/datasets/loaders/cellxgene_census/script.py", par, {"name": "cellxgene_census"},
            f"{name}.loader")
    process_raw(name, keep_raw=True)


def process_raw(name, keep_raw=True):
    d = f"{B}/data/{name}"
    steps = [
        ("normalized", f"{OP}/src/datasets/normalization/log_cp/script.py", "raw",
         dict(layer_output="normalized", obs_size_factors="size_factors", n_cp=10000, normalization_id="log_cp10k"),
         {"functionality_name": "log_cp", "name": "log_cp"}),
        ("hvg", f"{OP}/src/datasets/processors/hvg/script.py", "normalized",
         dict(input_layer="normalized", var_hvg="hvg", var_hvg_score="hvg_score", num_features=1000), {"name": "hvg"}),
        ("pca", f"{OP}/src/datasets/processors/pca/script.py", "hvg",
         dict(input_layer="normalized", input_var_features="hvg", obsm_embedding="X_pca", varm_loadings="pca_loadings",
              uns_variance="pca_variance", num_components=None), {"name": "pca"}),
        ("knn", f"{OP}/src/datasets/processors/knn/script.py", "pca",
         dict(input_layer="normalized", key_added="knn", num_neighbors=15), {"name": "knn"}),
    ]
    for out, script, inp, extra, meta in steps:
        if not os.path.exists(f"{d}/{out}.h5ad") and not os.path.exists(f"{d}/solution.h5ad"):
            run(script, dict(input=f"{d}/{inp}.h5ad", output=f"{d}/{out}.h5ad", **extra), meta, f"{name}.{out}")
    if not os.path.exists(f"{d}/solution.h5ad"):
        cfgp = f"{TIB}/target/nextflow/data_processors/process_dataset/.config.vsh.yaml"
        shutil.copy(f"{TIB}/common/helper_functions/subset_h5ad_by_format.py", f"{HELP}/subset_h5ad_by_format.py")
        run(f"{TIB}/src/data_processors/process_dataset/script.py",
            dict(input=f"{d}/knn.h5ad", hvgs=2000, obs_label="cell_type", obs_batch="batch",
                 output_dataset=f"{d}/dataset.h5ad", output_solution=f"{d}/solution.h5ad"),
            {"name": "process_dataset", "config": cfgp}, f"{name}.process_dataset")
    for f in ["normalized", "hvg", "pca", "knn"] + ([] if keep_raw else ["raw"]):
        if os.path.exists(f"{d}/{f}.h5ad") and os.path.exists(f"{d}/solution.h5ad"):
            os.remove(f"{d}/{f}.h5ad")


def method(name, mid):
    d = f"{B}/data/{name}"; o = f"{B}/out/{name}/{mid}"; os.makedirs(o, exist_ok=True)
    if os.path.exists(f"{o}/integrated.h5ad") or os.path.exists(f"{o}/processed.h5ad"):
        return
    py = GPY if mid in ("scvi", "scanvi") else PY
    if mid == "station_sota":
        script = STATION
        par = dict(input=f"{d}/dataset.h5ad", output=f"{o}/integrated.h5ad", n_hvgs=1500, k_total=48, k_density=20,
                   delta=0.10, alpha_var_graph=0.6, alpha_var_emb=0.5)
        run(script, par, {"name": mid, "config": "none"}, f"{name}.{mid}.method", py=py)
        return
    ctrl = os.path.exists(f"{TIB}/src/control_methods/{mid}")
    script = f"{TIB}/src/{'control_methods' if ctrl else 'methods'}/{mid}/script.py"
    if ctrl:
        par = dict(input_dataset=f"{d}/dataset.h5ad", input_solution=f"{d}/solution.h5ad", output=f"{o}/integrated.h5ad")
    else:
        par = dict(input=f"{d}/dataset.h5ad", output=f"{o}/integrated.h5ad")
    if mid == "embed_cell_types_jittered":  # config default
        par.update(jitter=0.01)
    if mid == "bbknn":
        par.update(annoy_n_trees=10, neighbors_within_batch=3, n_hvg=2000)
    if mid == "scvi":  # platform config: max_epochs has no default -> None -> scvi-tools' own heuristic
        par.update(n_hvg=2000, n_latent=30, n_hidden=128, n_layers=2, max_epochs=None)
    if mid == "scanvi":
        par.update(n_hvg=2000, n_latent=30, n_hidden=128, n_layers=2, max_epochs_scvi=None, max_epochs_scanvi=None)
    run(script, par, {"name": mid, "config": "none"}, f"{name}.{mid}.method", py=py,
        env={"CUDA_VISIBLE_DEVICES": os.environ.get("OPD_GPU", "0")} if py == GPY else None)


def method_types(mid):
    if mid == "station_sota":
        return ["embedding"]
    for sub in ("methods", "control_methods"):
        p = f"{TIB}/src/{sub}/{mid}/config.vsh.yaml"
        if os.path.exists(p):
            return yaml.safe_load(open(p))["info"]["method_types"]


def process(name, rid, types):
    d = f"{B}/data/{name}"; o = f"{B}/out/{name}/{rid}"
    if os.path.exists(f"{o}/processed.h5ad"):
        return
    run(f"{TIB}/src/data_processors/transform/script.py",
        dict(input_integrated=f"{o}/integrated.h5ad", input_dataset=f"{d}/dataset.h5ad",
             expected_method_types=types, output=f"{o}/transformed.h5ad"), {"name": "transform"},
        f"{name}.{rid}.transform")
    clus = []
    for r in RES:
        run(f"{TIB}/src/data_processors/precompute_clustering_run/script.py",
            dict(input=f"{o}/transformed.h5ad", output=f"{o}/clus_{r}.h5ad", resolution=r),
            {"name": "precompute_clustering_run"}, f"{name}.{rid}.leiden{r}")
        clus.append(f"{o}/clus_{r}.h5ad")
    run(f"{TIB}/src/data_processors/precompute_clustering_merge/script.py",
        dict(input=f"{o}/transformed.h5ad", clusterings=clus, output=f"{o}/processed.h5ad"),
        {"name": "precompute_clustering_merge"}, f"{name}.{rid}.merge")
    for f in clus + [f"{o}/transformed.h5ad", f"{o}/integrated.h5ad"]:
        if os.path.exists(f):
            os.remove(f)


METRIC_TYPE = {"asw_batch": "embedding", "asw_label": "embedding", "cell_cycle_conservation": "embedding",
               "isolated_label_asw": "embedding", "kbet": "embedding", "pcr": "embedding",
               "clustering_overlap": "graph", "graph_connectivity": "graph", "isolated_label_f1": "graph",
               "lisi": "graph", "hvg_overlap": "feature"}


def metrics(name, rid, types):
    import anndata as ad
    d = f"{B}/data/{name}"; o = f"{B}/out/{name}/{rid}"
    cleaned = {"feature": ["feature", "embedding", "graph"], "embedding": ["embedding", "graph"], "graph": ["graph"]}
    top = "feature" if "feature" in types else ("embedding" if "embedding" in types else "graph")
    sf = f"{o}/scores.json"
    scores = json.load(open(sf)) if os.path.exists(sf) else {}
    scores = {k: v for k, v in scores.items() if not k.endswith(":FAILED")}
    for m, mt in METRIC_TYPE.items():
        if mt not in cleaned[top]:
            continue
        if any(k.startswith(m + ":") for k in scores):
            continue
        out = f"{o}/score_{m}.h5ad"
        env = {"R_LIBS_USER": f"{B}/Rlib"} if m == "kbet" else None
        try:
            run(f"{TIB}/src/metrics/{m}/script.py",
                dict(input_integrated=f"{o}/processed.h5ad", input_solution=f"{d}/solution.h5ad", output=out,
                     resolutions=RES), {"name": m}, f"{name}.{rid}.{m}", env=env)
            u = ad.read_h5ad(out).uns
            for k, v in zip(u["metric_ids"], u["metric_values"]):
                scores[f"{m}:{k}"] = float(v)
            os.remove(out)
        except SystemExit as e:
            print(e, flush=True); scores[f"{m}:FAILED"] = None
        json.dump(scores, open(sf, "w"), indent=1)
    if os.path.exists(f"{d}/truth_pca.npy") and "U:graph_top14" not in scores:
        r = subprocess.run([PY, "/data/hxr/openproblems_denoise/code/bi/bi_uscore.py", name, rid],
                           env=dict(os.environ, **THREADS))
        if r.returncode != 0:
            print("FAILED U", name, rid, flush=True)
    meta = dict(types=types)
    json.dump(meta, open(f"{o}/run_meta.json", "w"))
    # keep only small files on the RAM disk once scored; graph/embedding needed for nothing else
    # processed.h5ad is kept by default (needed to recompute U scores); BI_DELETE_PROCESSED=1 removes it
    if os.environ.get("BI_DELETE_PROCESSED") == "1" and os.path.exists(f"{o}/processed.h5ad") \
            and not any(k.endswith(":FAILED") for k in json.load(open(sf))):
        os.remove(f"{o}/processed.h5ad")
    os.makedirs(f"/data/hxr/openproblems_denoise/out/bi/{name}", exist_ok=True)
    for f in ("scores.json", "run_meta.json"):
        if os.path.exists(f"{o}/{f}"):
            shutil.copy(f"{o}/{f}", f"/data/hxr/openproblems_denoise/out/bi/{name}/{rid}.{f}")


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "build":
        build(sys.argv[2])
    elif cmd == "process_raw":
        process_raw(sys.argv[2])
    elif cmd == "full":
        n, mid = sys.argv[2], sys.argv[3]
        method(n, mid); t = method_types(mid); process(n, mid, t); metrics(n, mid, t)
    elif cmd == "score":
        n, rid, t = sys.argv[2], sys.argv[3], sys.argv[4].split(",")
        process(n, rid, t); metrics(n, rid, t)
