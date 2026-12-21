#!/bin/bash
# L1, second attempt (12-16): the first attempt failed at engine start (GPUs 5 and 7 now hold 15 GB of another user's
# jobs; the Qwen3-8B copy it read from had been removed). Seed-Coder-8B seeds 2-3 on the free GPU 1 alone
# (tensor parallel 1; speed only). Qwen3-8B seeds wait for its weights (download pending approval).
cd /data/hxr/openproblems_denoise
B=/dev/shm/hxr_opd
export PATH=$B/venv/bin:$PATH HF_HUB_OFFLINE=1 VLLM_NO_USAGE_STATS=1 CUDA_VISIBLE_DEVICES=${GPUS:-1} OPD_TP=1
export VLLM_USE_FLASHINFER_SAMPLER=0 OPD_GPU_UTIL=0.85 OPD_CG=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMPY_MADVISE_HUGEPAGE=0
export VLLM_CACHE_ROOT=$B/cache/vllm TORCHINDUCTOR_CACHE_DIR=$B/cache/inductor TRITON_CACHE_DIR=$B/cache/triton XDG_CACHE_HOME=$B/cache
for job in "R0 2" "R2 2" "R0 3" "R2 3"; do
  set -- $job
  OPD_MODEL=$B/Seed-Coder-8B-Instruct OPD_OUT=e7c $B/venv/bin/python code/17_llm_search.py $1 $2 1500
  rc=$?
  echo "$(date '+%m-%d %H:%M') L1b Seed-Coder-8B $1 s$2 rc=$rc" >> logs/e7d_runs.txt
done
echo "$(date '+%m-%d %H:%M') L1b SEEDCODER_DONE" >> logs/e7d_runs.txt
