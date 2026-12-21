#!/bin/bash
# E7c (prereg_e7c): four runs, one after another, on two GPUs (tensor parallel 2), CUDA graphs without compilation.
cd /data/hxr/openproblems_denoise
export PATH=/dev/shm/hxr_opd/venv/bin:$PATH HF_HUB_OFFLINE=1 VLLM_NO_USAGE_STATS=1 CUDA_VISIBLE_DEVICES=${GPUS:-5,7} OPD_TP=2
export VLLM_USE_FLASHINFER_SAMPLER=0 OPD_GPU_UTIL=0.5 OPD_MODEL=/dev/shm/hxr_opd/Seed-Coder-8B-Instruct OPD_OUT=e7c OPD_CG=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMPY_MADVISE_HUGEPAGE=0
export VLLM_CACHE_ROOT=/dev/shm/hxr_opd/cache/vllm TORCHINDUCTOR_CACHE_DIR=/dev/shm/hxr_opd/cache/inductor TRITON_CACHE_DIR=/dev/shm/hxr_opd/cache/triton XDG_CACHE_HOME=/dev/shm/hxr_opd/cache
for job in "R0 0" "R2 0" "R0 1" "R2 1"; do
  set -- $job
  /dev/shm/hxr_opd/venv/bin/python code/17_llm_search.py $1 $2 1500
  rc=$?
  echo "$(date '+%m-%d %H:%M') E7c $1 s$2 rc=$rc" >> logs/e7c_runs.txt
done
echo "$(date '+%m-%d %H:%M') E7c ALL_DONE" >> logs/e7c_runs.txt
