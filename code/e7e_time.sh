#!/bin/bash
# Addendum ten, timing only (12-17, approved by the coordinating session): 64 candidates of Qwen3-32B-FP8, R0, seed 99,
# not part of any result. Tensor parallel over two cards, vLLM memory use capped at 0.80 (the cards may be shared;
# other jobs are not touched). Peak memory per card is sampled every 5 s.
cd /data/hxr/openproblems_denoise
B=/dev/shm/hxr_opd
export CUDA_DEVICE_ORDER=PCI_BUS_ID PATH=$B/venv/bin:$PATH HF_HUB_OFFLINE=1 VLLM_NO_USAGE_STATS=1 CUDA_VISIBLE_DEVICES=${GPUS:?two card numbers} OPD_TP=2
export VLLM_USE_FLASHINFER_SAMPLER=0 OPD_GPU_UTIL=0.80 OPD_CG=1 OPD_MODEL=$B/Qwen3-32B-FP8 OPD_OUT=e7e_time
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMPY_MADVISE_HUGEPAGE=0
export VLLM_CACHE_ROOT=$B/cache/vllm TORCHINDUCTOR_CACHE_DIR=$B/cache/inductor TRITON_CACHE_DIR=$B/cache/triton XDG_CACHE_HOME=$B/cache
( while true; do nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits -i $CUDA_VISIBLE_DEVICES; sleep 5; done > logs/e7e_mem.log ) &
MP=$!
date '+start %m-%d %H:%M:%S'
$B/venv/bin/python code/17_llm_search.py R0 99 64
rc=$?
kill $MP
date "+end %m-%d %H:%M:%S rc=$rc"
echo TIMING_DONE
