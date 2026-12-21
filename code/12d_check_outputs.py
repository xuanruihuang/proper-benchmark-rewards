"""Integrity check after the double-execution fault of 12-05 (see 12c_dedup.py): load every file written since
then and report any that fails to load or is inconsistent. Checks data_v1/*/counts.npz (shape and total against
the values printed at download), every .npz under out/runs/*_v1, out/truth, out/e7, out/downstream and every .json
under out/analysis, out/truth, out/e7, out/rediscovery written on 12-05 or later. Failing files are listed (to be
deleted and recomputed). Usage: 12d_check_outputs.py [--delete]
"""
import os, sys, glob, json, time
import numpy as np
import scipy.sparse as sp

ROOT = "/data/hxr/openproblems_denoise"
since = time.mktime((2026, 12, 5, 0, 0, 0, 0, 0, -1))
EXPECT = {"pancreas_v1": ((1937, 15575), 11087686), "pbmc_v1": ((1087, 15099), 8104756),
          "tms_lung_v1": ((24540, 17943), 117545540)}
bad = []
for n, (shape, tot) in EXPECT.items():
    f = os.path.join(ROOT, "data_v1", n, "counts.npz")
    try:
        X = sp.load_npz(f)
        if X.shape != shape or int(X.sum()) != tot:
            bad.append((f, "shape/total %s %d" % (X.shape, int(X.sum()))))
    except Exception as e:
        bad.append((f, repr(e)[:100]))
pats = ["out/runs/*_v1/*/*.npz", "out/runs/*/*/cellmapper.npz", "out/runs/*/*/tusoai.npz", "out/truth/*/*.npz",
        "out/e7/**/*.npz", "out/downstream/*.json", "out/analysis/*.json", "out/truth/*.json", "out/truth/*/*.json",
        "out/e7/*.json", "out/rediscovery/*.json", "out/sensitivity/*.json"]
n = 0
for p in pats:
    for f in glob.glob(os.path.join(ROOT, p), recursive=True):
        if os.path.getmtime(f) < since:
            continue
        n += 1
        try:
            if f.endswith(".npz"):
                z = np.load(f)
                for k in z.files:
                    _ = z[k]
            else:
                json.load(open(f))
        except Exception as e:
            bad.append((f, repr(e)[:100]))
print("checked", n, "files;", len(bad), "bad")
for f, why in bad:
    print("BAD", f, why)
    if "--delete" in sys.argv and not f.endswith("counts.npz"):
        os.remove(f)
