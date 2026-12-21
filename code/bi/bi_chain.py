"""Run everything for one data set (prereg addendum five), sequentially, skipping finished runs.
Usage: bi_chain.py semi <base> <sigma> <bal|imb> <seed> [ct]  semi-synthetic data set (truth outputs included);
                                                            ct = second model (cell-type-specific batch effects,
                                                            prereg L2): sid suffix _ct, methods ComBat and Station only
       bi_chain.py real <ds> [<n_max>]                      real data set (stratified subsample to n_max, default all)
"""
import sys, os, json, subprocess, time

B = "/dev/shm/hxr_opd/bi"
PY = f"{B}/env/bin/python"
C = "/data/hxr/openproblems_denoise/code/bi"
CONTROLS = ["no_integration", "no_integration_batch", "shuffle_integration", "shuffle_integration_by_batch",
            "shuffle_integration_by_cell_type", "embed_cell_types", "embed_cell_types_jittered"]
METHODS = ["combat", "harmonypy", "scanorama", "bbknn", "scvi", "scanvi", "station_sota"]
THREADS = {k: "1" for k in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS",
                            "NUMBA_NUM_THREADS"]}
THREADS["NUMPY_MADVISE_HUGEPAGE"] = "0"


def sh(args, env=None):
    t = time.time()
    r = subprocess.run(args, env=dict(os.environ, **THREADS, **(env or {})), capture_output=True, text=True)
    print(f"[{time.strftime('%m-%d %H:%M:%S')}] rc={r.returncode} {time.time()-t:.0f}s {' '.join(args[1:])}", flush=True)
    if r.returncode != 0:
        print(r.stdout[-3000:], r.stderr[-3000:], flush=True)
    return r


def done(sid, rid):
    o = f"{B}/out/{sid}/{rid}"
    if not os.path.exists(f"{o}/run_meta.json"):
        return False
    s = json.load(open(f"{o}/scores.json"))
    return not any(k.endswith(":FAILED") for k in s)


def full(sid, mid, keep=False):
    if done(sid, mid) and (not keep or os.path.exists(f"{B}/out/{sid}/{mid}/processed.h5ad")
                           or done(sid, "harmonypy_shrink95")):
        return
    sh([PY, f"{C}/bi_pipeline.py", "full", sid, mid], env={"BI_KEEP_PROCESSED": "1"} if keep else None)


def score_lines(sid, lines):
    for ln in lines:
        if not ln.strip():
            continue
        rid, types = ln.split()
        if not done(sid, rid):
            sh([PY, f"{C}/bi_pipeline.py", "score", sid, rid, types])


def main():
    kind = sys.argv[1]
    if kind == "semi":
        base, sigma, comp, seed = sys.argv[2], float(sys.argv[3]), sys.argv[4], int(sys.argv[5])
        mode = sys.argv[6] if len(sys.argv) > 6 else "gene"
        sid = f"{base}_s{int(round(sigma * 10))}_{comp}_{seed}" + ("_ct" if mode == "ct" else "")
        if mode == "ct":
            global METHODS
            METHODS = ["combat", "station_sota"]
        if not os.path.exists(f"{B}/data/{sid}/solution.h5ad"):
            r = sh([PY, f"{C}/bi_semisynth.py", base, str(sigma), comp, str(seed), mode])
            if r.returncode: sys.exit(1)
            r = sh([PY, f"{C}/bi_pipeline.py", "process_raw", sid])
            if r.returncode: sys.exit(1)
        r = sh([PY, f"{C}/bi_outputs.py", "truth", sid])
        if r.returncode: sys.exit(1)
        score_lines(sid, r.stdout.strip().splitlines()[-7:])
    else:
        sid = sys.argv[2]
        if len(sys.argv) > 3:
            nmax = int(sys.argv[3])
            src, sid = sid, f"{sid}_sub{nmax // 1000}k"
            if not os.path.exists(f"{B}/data/{sid}/solution.h5ad"):
                r = sh([PY, f"{C}/bi_subsample.py", src, str(nmax)])
                if r.returncode: sys.exit(1)
    for m in CONTROLS:
        full(sid, m)
    for m in METHODS:
        full(sid, m, keep=m in ("combat", "harmonypy"))
    if all(os.path.exists(f"{B}/out/{sid}/{m}/processed.h5ad") for m in ("combat", "harmonypy")):
        r = sh([PY, f"{C}/bi_outputs.py", "derived", sid])
        if r.returncode == 0:
            score_lines(sid, r.stdout.strip().splitlines()[-8:])
            if all(done(sid, rid) for rid in ("combat_e", "era_struct", "combat_shrink95", "harmonypy_shrink95")):
                for m in ("combat", "harmonypy"):
                    os.remove(f"{B}/out/{sid}/{m}/processed.h5ad")
    print("CHAIN DONE", sid, flush=True)


if __name__ == "__main__":
    main()
