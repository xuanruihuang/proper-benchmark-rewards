"""Parse the platform's own published scores (s3://openproblems-data/resources/task_denoising/results/
run_2025-08-11_16-45-36/score_uns.yaml) into out/analysis/platform_scores.json, for the reproduction check."""
import os, sys, json, collections, yaml
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import opd
x = yaml.safe_load(open(os.path.join(opd.ROOT, "platform_results", "score_uns_2025-08-11.yaml")))
rows = collections.defaultdict(dict)
for r in x:
    ids = r["metric_ids"] if isinstance(r["metric_ids"], list) else [r["metric_ids"]]
    vals = r["metric_values"] if isinstance(r["metric_values"], list) else [r["metric_values"]]
    for i, v in zip(ids, vals):
        rows[r["dataset_id"].split("/")[-1]].setdefault(r["method_id"], {})[i] = float(v)
os.makedirs(os.path.join(opd.ROOT, "out", "analysis"), exist_ok=True)
json.dump(rows, open(os.path.join(opd.ROOT, "out", "analysis", "platform_scores.json"), "w"), indent=1)
print(json.dumps({d: rows[d].get("no_denoising") for d in sorted(rows)}, indent=0))
