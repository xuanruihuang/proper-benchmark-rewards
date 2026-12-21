"""Per-target positives vs C1b (total receptor expression) and per-ligand positives."""
import pandas as pd
ROOT = "/dev/shm/hxr_opd/ccc"
t = pd.read_csv(ROOT + "/data/ccc_target.csv")
c = pd.read_csv(ROOT + "/out/controls_table.csv") if False else None
pt = t.groupby("target").response.sum().sort_values(ascending=False)
pl = t.groupby("ligand").response.sum().sort_values(ascending=False)
print("positives per target:", pt.to_dict())
print("positives per ligand:", pl.to_dict())
