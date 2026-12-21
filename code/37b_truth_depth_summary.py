import numpy as np, glob, json
D=["hcla","immune_cell_atlas","mouse_pancreas_atlas","tabula_sapiens","tnbc_wu2021"];F=["0.25","0.5","1"]
M=["ttt","evoduet","aster","tusoai","simpletes","magic_v11","dca"]
ok={}
for d in D:
    z=[np.load("out/truth_depth/%s_T2000_s%d.npz"%(d,s)) for s in range(3)]
    print(d,[float(z[0]["truth_depth_"+f]) for f in F])
    for m in M:
        e=np.array([[ (x[m+"_"+f]-x["magic_"+f]).mean() for f in F] for x in z]); a=e.mean(0)
        ok[d,m]=bool(a[0]<a[1]<a[2]); print("  %-10s"%m,np.round(a,5),ok[d,m],"per seed",[bool(r[0]<r[1]<r[2]) for r in e])
for m in M: print(m,sum(ok[d,m] for d in D))
print("four systems",sum(ok[d,m] for d in D for m in M[:4]),"/20")
for d in ["pancreas_v1"]: print([json.load(open("out/downstream/%s_s%d_tusoai.one.json"%(d,s))) for s in range(3)])
