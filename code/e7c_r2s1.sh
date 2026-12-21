#!/bin/bash
# rerun of E7c R2 seed 1: the first attempt failed at engine start (12-15 20:29) when the account's disk quota was full
cd /data/hxr/openproblems_denoise
B=/dev/shm/hxr_opd
export PATH=$B/venv/bin:$PATH HF_HUB_OFFLINE=1 VLLM_NO_USAGE_STATS=1 CUDA_VISIBLE_DEVICES=5,7 OPD_TP=2
export VLLM_USE_FLASHINFER_SAMPLER=0 OPD_GPU_UTIL=0.5 OPD_MODEL=$B/Seed-Coder-8B-Instruct OPD_OUT=e7c OPD_CG=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMPY_MADVISE_HUGEPAGE=0
export VLLM_CACHE_ROOT=$B/cache/vllm TORCHINDUCTOR_CACHE_DIR=$B/cache/inductor TRITON_CACHE_DIR=$B/cache/triton XDG_CACHE_HOME=$B/cache
$B/venv/bin/python code/17_llm_search.py R2 1 1500
echo "$(date '+%m-%d %H:%M') E7c R2 s1 rerun rc=$?" >> logs/e7c_runs.txt
