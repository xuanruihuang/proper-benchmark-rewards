"""Markdown table of the dataset descriptors (out/describe/*.json), sorted by J / MSE_nd."""
import os, sys, json, glob
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import opd
rows = [json.load(open(f)) for f in glob.glob(os.path.join(opd.ROOT, "out", "describe", "*.json"))]
rows.sort(key=lambda r: -r["J_over_mse_nd"])
READS = {"allen_brain_atlas", "mouse_hspc_nestorowa2016", "mouse_blood_olsson_labelled"}
print("| 数据集 | 计数 | 细胞 | 基因 | 训练深度中位数 | 测试深度 N'' 中位数 | s'' 中位数 (IQR) | 压缩倍数 | 最大计数 | 条目≥100 比例 | J | J/MSE_nd |")
print("|---|---|---|---|---|---|---|---|---|---|---|---|")
for r in rows:
    print("| %s | %s | %d | %d | %.0f | %.0f | %.1f (%.1f–%.1f) | %.3f | %d | %.4f | %.4f | %.3f |" % (
        r["name"], "读数" if r["name"] in READS else "UMI", r["n_cells"], r["n_genes"], r["train_depth_median"],
        r["test_depth_median"], r["s_test_median"], r["s_test_q25"], r["s_test_q75"], r["mean_compression"],
        r["max_count"], r["frac_entries_ge_100"], r["J"], r["J_over_mse_nd"]))
print()
print("TOP5:", ", ".join(r["name"] for r in rows[:5]))
