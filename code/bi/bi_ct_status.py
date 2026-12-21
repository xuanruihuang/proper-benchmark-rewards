"""Prereg L2: which _ct data sets are complete (all 16 required outputs scored without FAILED entries)?
With --clean: delete out/<sid>/<rid> run dirs that have no run_meta.json (partial writes, e.g. after the 12-15 20:28
disk-quota stop), and the intermediate files of data sets whose processing did not finish, so the chains redo them.
Prints the incomplete data sets as "<base> <sigma> <comp> <seed>" lines (jobs.txt format).
Usage: bi_ct_status.py [--clean]
"""
import os, sys, json, glob, shutil, re

B = "/dev/shm/hxr_opd/bi"
OUT = "/data/hxr/openproblems_denoise/out/bi"
NEED = ["no_integration", "no_integration_batch", "shuffle_integration", "shuffle_integration_by_batch",
        "shuffle_integration_by_cell_type", "embed_cell_types", "embed_cell_types_jittered",
        "truth_fe", "truth_e", "truth_shrink50", "truth_shrink80", "truth_shrink95", "truth_bbsg", "truth_bin",
        "combat", "station_sota"]
clean = "--clean" in sys.argv
for line in open("/data/hxr/openproblems_denoise/logs/bi_ct/jobs.txt"):
    base, sg, comp, seed = line.split()
    sid = f"{base}_s{sg.replace('0.', '')}_{comp}_{seed}_ct"
    d = f"{B}/data/{sid}"
    ok = os.path.exists(f"{d}/solution.h5ad") and os.path.exists(f"{d}/truth_pca.npy")
    missing = []
    for rid in NEED:
        f = f"{OUT}/{sid}/{rid}.scores.json"
        if not (os.path.exists(f) and os.path.exists(f"{OUT}/{sid}/{rid}.run_meta.json")) or \
                any(k.endswith(":FAILED") for k in json.load(open(f))):
            missing.append(rid)
    if ok and not missing:
        continue
    print(base, sg, comp, seed)
    print("  #", sid, "data_ok" if ok else "data_incomplete", "missing:", ",".join(missing), file=sys.stderr)
    if clean:
        if not os.path.exists(f"{d}/solution.h5ad"):
            for f in ("normalized", "hvg", "pca", "knn", "dataset"):
                if os.path.exists(f"{d}/{f}.h5ad"):
                    os.remove(f"{d}/{f}.h5ad")
        for o in glob.glob(f"{B}/out/{sid}/*"):
            if os.path.isdir(o) and not os.path.exists(f"{o}/run_meta.json"):
                shutil.rmtree(o)
            elif os.path.isdir(o):                       # finished in the work dir but the copy may have failed
                rid = os.path.basename(o)
                os.makedirs(f"{OUT}/{sid}", exist_ok=True)
                for f in ("scores.json", "run_meta.json"):
                    shutil.copy(f"{o}/{f}", f"{OUT}/{sid}/{rid}.{f}")
