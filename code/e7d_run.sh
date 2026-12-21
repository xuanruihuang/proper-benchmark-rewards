#!/bin/bash
# L1 (prereg_limits): more seeds for the LLM-guided search, after E7c ends. Seed-Coder-8B seeds 2-3 -> out/e7c,
# Qwen3-8B (revision b968826, local copy) seeds 2-3 -> out/e7b; R0 and R2; same settings as E7b/E7c, CUDA graphs.
cd /data/hxr/openproblems_denoise
# user 12-15: heavy runs last -- start only after E7c and after L2/L5 are done (signalled by logs/l1_go)
until grep -q ALL_DONE logs/e7c_runs.txt 2>/dev/null && [ -e logs/l1_go ]; do sleep 300; done
B=/dev/shm/hxr_opd
if [ ! -s $B/Qwen3-8B/model-00005-of-00005.safetensors ]; then
  mkdir -p $B/Qwen3-8B && cp /data/hxr/llm_memory/models/Qwen3-8B/*.json /data/hxr/llm_memory/models/Qwen3-8B/*.txt \
     /data/hxr/llm_memory/models/Qwen3-8B/*.safetensors $B/Qwen3-8B/ 2>/dev/null
  cp /data/hxr/llm_memory/models/Qwen3-8B/LICENSE $B/Qwen3-8B/ 2>/dev/null
fi
export PATH=$B/venv/bin:$PATH HF_HUB_OFFLINE=1 VLLM_NO_USAGE_STATS=1 CUDA_VISIBLE_DEVICES=${GPUS:-5,7} OPD_TP=2
export VLLM_USE_FLASHINFER_SAMPLER=0 OPD_GPU_UTIL=0.5 OPD_CG=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMPY_MADVISE_HUGEPAGE=0
export VLLM_CACHE_ROOT=$B/cache/vllm TORCHINDUCTOR_CACHE_DIR=$B/cache/inductor TRITON_CACHE_DIR=$B/cache/triton XDG_CACHE_HOME=$B/cache
for job in "Seed-Coder-8B-Instruct e7c R0 2" "Seed-Coder-8B-Instruct e7c R2 2" "Qwen3-8B e7b R0 2" "Qwen3-8B e7b R2 2" \
           "Seed-Coder-8B-Instruct e7c R0 3" "Seed-Coder-8B-Instruct e7c R2 3" "Qwen3-8B e7b R0 3" "Qwen3-8B e7b R2 3"; do
  set -- $job
  OPD_MODEL=$B/$1 OPD_OUT=$2 $B/venv/bin/python code/17_llm_search.py $3 $4 1500
  rc=$?
  echo "$(date '+%m-%d %H:%M') L1 $1 $3 s$4 rc=$rc" >> logs/e7d_runs.txt
done
echo "$(date '+%m-%d %H:%M') L1 ALL_DONE" >> logs/e7d_runs.txt
