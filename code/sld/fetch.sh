#!/bin/bash
# SLDBench negative control: fetch data (HF pkuHaowei/sldbench, ~130 KB) and the published programs/evaluators
# (SimpleTES, EvoDuet; < 200 KB). Downloads go to ext/sld/raw (data, not executed here).
set -u
P="-x http://127.0.0.1:27891 -sfL --max-time 60"
O=/data/hxr/openproblems_denoise/ext/sld/raw; mkdir -p $O
cd $O
for s in parallel domain_mixture lr_bsz easy_question; do
  for sp in train test; do
    mkdir -p hf/${s}_scaling_law
    curl $P "https://huggingface.co/datasets/pkuHaowei/sldbench/resolve/main/${s}_scaling_law/${sp}-00000-of-00001.parquet" -o hf/${s}_scaling_law/$sp.parquet || echo FAIL $s $sp
  done
done
curl $P https://huggingface.co/datasets/pkuHaowei/sldbench/resolve/main/README.md -o hf/README.md
S=https://raw.githubusercontent.com/wq-will/SimpleTES/main
for f in best_results/ai_foundations/domain_mixture_scaling_law/domain_mixture_scaling_law_best.py \
  best_results/ai_foundations/easy_question_u_shaped_scaling_law/easy_question_u_shaped_scaling_law_best.py \
  best_results/ai_foundations/learning_rate_and_batch_size_scaling_law/learning_rate_and_batch_size_scaling_law_best.py \
  best_results/ai_foundations/parallel_scaling_law/parallel_scaling_law_best.py \
  datasets/scaling_law/README.md datasets/scaling_law/data_manifest.json datasets/scaling_law/prepare_dataset.py \
  datasets/scaling_law/requirements.txt; do
  mkdir -p simpletes/$(dirname $f); curl $P $S/$f -o simpletes/$f || echo FAIL $f
done
for s in domain_mixture easy_question lr_bsz parallel; do
  for f in evaluator.py init_program.py ${s}_scaling_law.txt; do
    g=datasets/scaling_law/${s}_scaling_law/$f; mkdir -p simpletes/$(dirname $g); curl $P $S/$g -o simpletes/$g || echo FAIL $g
  done
done
E=https://raw.githubusercontent.com/Open-Galapagos/EvoDuet/main
for f in best_programs/ai_foundations/domain_mixture_scaling_law/domain_mixture_scaling_law_best.py \
  best_programs/ai_foundations/domain_mixture_scaling_law/domain_mixture_scaling_law_best_info.json \
  best_programs/ai_foundations/parallel_scaling_law/parallel_scaling_law_best.py \
  best_programs/ai_foundations/parallel_scaling_law/parallel_scaling_law_best_info.json \
  best_programs/reproduction.json \
  benchmarks/simpletes/datasets/scaling_law/parallel_scaling_law/config.yaml \
  benchmarks/simpletes/datasets/scaling_law/domain_mixture_scaling_law/config.yaml \
  benchmarks/simpletes/datasets/scaling_law/parallel_scaling_law/evaluator.py; do
  mkdir -p evoduet/$(dirname $f); curl $P $E/$f -o evoduet/$f || echo FAIL $f
done
find . -type f | xargs ls -la | awk '{print $5, $9}'
