#!/bin/bash
# L1, Qwen3-8B seeds 2-3 in parallel (12-17, coordinator offered idle GPUs): replaces the serial tail of
# e7d3_run.sh (killed before launch; its download had finished). Two lanes, one card each, same settings as e7d3:
# GPU 2 runs R0/R2 seed 2, GPU 7 runs R0/R2 seed 3 (coordinator moved GPU 5 to GPU 2). Weights deleted and QWEN_DONE written when both lanes end.
cd /data/hxr/openproblems_denoise
B=/dev/shm/hxr_opd; M=$B/Qwen3-8B
export PATH=$B/venv/bin:$PATH HF_HUB_OFFLINE=1 VLLM_NO_USAGE_STATS=1 OPD_TP=1
export VLLM_USE_FLASHINFER_SAMPLER=0 OPD_GPU_UTIL=0.85 OPD_CG=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMPY_MADVISE_HUGEPAGE=0
export VLLM_CACHE_ROOT=$B/cache/vllm TORCHINDUCTOR_CACHE_DIR=$B/cache/inductor TRITON_CACHE_DIR=$B/cache/triton XDG_CACHE_HOME=$B/cache
lane() {  # gpu seed
  for r in R0 R2; do
    CUDA_VISIBLE_DEVICES=$1 OPD_MODEL=$M OPD_OUT=e7b $B/venv/bin/python code/17_llm_search.py $r $2 1500 \
      > logs/e7d4_${r}_s$2.log 2>&1
    rc=$?
    echo "$(date '+%m-%d %H:%M') L1b Qwen3-8B $r s$2 rc=$rc (GPU $1)" >> logs/e7d_runs.txt
  done
}
lane ${GPU_A:-2} 2 &
sleep 120  # stagger engine start
lane ${GPU_B:-7} 3 &
wait
rm -rf $M
echo "$(date '+%m-%d %H:%M') L1b QWEN_DONE" >> logs/e7d_runs.txt
