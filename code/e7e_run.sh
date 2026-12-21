#!/bin/bash
# Addendum ten (notes/openproblems_denoise_prereg_limits.md), formal runs: Qwen3-32B-FP8, R0 and R2, seeds 0-3, 1,500
# candidates each, one after another, two cards at a time (tensor parallel 2), picked
# before every start by e7e_pick.sh. Same search script, prompts, sampling,
# search set and checks as the two 8B models. A run that stops is resumed from its log; a finished one is skipped.
# Weights are kept until the outputs have been checked by hand.
cd /data/hxr/openproblems_denoise
. code/e7e_pick.sh
B=/dev/shm/hxr_opd
export CUDA_DEVICE_ORDER=PCI_BUS_ID PATH=$B/venv/bin:$PATH HF_HUB_OFFLINE=1 VLLM_NO_USAGE_STATS=1 OPD_TP=2
export VLLM_USE_FLASHINFER_SAMPLER=0 OPD_GPU_UTIL=0.80 OPD_CG=1 OPD_MODEL=$B/Qwen3-32B-FP8 OPD_OUT=e7e
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMPY_MADVISE_HUGEPAGE=0
export VLLM_CACHE_ROOT=$B/cache/vllm TORCHINDUCTOR_CACHE_DIR=$B/cache/inductor TRITON_CACHE_DIR=$B/cache/triton XDG_CACHE_HOME=$B/cache
lines() { wc -l < out/e7e/$1.jsonl 2>/dev/null || echo 0; }
for s in 0 1 2 3; do
  for r in R0 R2; do
    j=${r}_s$s; stuck=0
    while ! { [ -s out/e7e/${j}_best.py ] && [ "$(lines $j)" = 1501 ]; }; do
      wait_pair 72 || { echo "$(date '+%m-%d %H:%M') E7E_NO_PAIR before $j" >> logs/e7e_runs.txt; exit 3; }
      a=$(lines $j)
      claim "GPUs $PAIR, Qwen3-32B-FP8 $j started at line $a (vLLM memory use at most 0.80, restartable)."
      CUDA_VISIBLE_DEVICES=$PAIR $B/venv/bin/python code/17_llm_search.py $r $s 1500 >> logs/e7e_$j.log 2>&1
      rc=$?
      claim "GPUs $PAIR, $j ended, cards released."
      echo "$(date '+%m-%d %H:%M') Qwen3-32B-FP8 $j GPUs $PAIR rc=$rc lines $a -> $(lines $j)" >> logs/e7e_runs.txt
      if [ "$(lines $j)" = "$a" ]; then stuck=$((stuck+1)); else stuck=0; fi
      [ $stuck -ge 3 ] && { echo "$(date '+%m-%d %H:%M') E7E_STUCK $j" >> logs/e7e_runs.txt; exit 4; }
      sleep 20
    done
  done
done
echo "$(date '+%m-%d %H:%M') E7E_ALL_DONE" >> logs/e7e_runs.txt
