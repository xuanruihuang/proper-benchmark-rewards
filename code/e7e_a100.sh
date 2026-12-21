#!/bin/bash
# Addendum ten on the A100 (single card, shared; vLLM memory use at most 0.58 as set by the coordinating session).
# usage: e7e_a100.sh time | pairtime | formal
# time:   64 candidates, R0, seed 99, not part of any result; memory sampled every 5 s.
# pairtime: 96 candidates each of R0 and R2, seed 98, sharing one engine (17c_llm_search_pair.py); not part of any result.
# formal [seeds]: seeds (default "0 1 2 3") one after another, R0 and R2 of a seed sharing one engine, 1,500 candidates each; resumed after a stop.
# Everything lives in /dev/shm/hxr_opd; results are copied to /yimin/hxr/openproblems_denoise after every run.
B=/dev/shm/hxr_opd; R=$B/root; K=/yimin/hxr/openproblems_denoise; cd $R
export PATH=$B/venv/bin:$PATH HF_HUB_OFFLINE=1 VLLM_NO_USAGE_STATS=1 CUDA_VISIBLE_DEVICES=0 OPD_TP=1
export VLLM_USE_FLASHINFER_SAMPLER=0 OPD_GPU_UTIL=0.58 OPD_CG=1 OPD_MODEL=$B/Qwen3-32B-FP8 OPD_ROOT=$R
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMPY_MADVISE_HUGEPAGE=0
export VLLM_CACHE_ROOT=$B/cache/vllm TORCHINDUCTOR_CACHE_DIR=$B/cache/inductor TRITON_CACHE_DIR=$B/cache/triton XDG_CACHE_HOME=$B/cache
mkdir -p logs out tmp
lines() { [ -f out/$1 ] && wc -l < out/$1 || echo 0; }
room() {  # wait until the card has 48 GB free in three checks a minute apart (at most 6 h)
  local n=0
  for i in $(seq 1 360); do
    f=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
    if [ "$f" -ge 49152 ]; then n=$((n+1)); else n=0; fi
    [ $n -ge ${CHK:-3} ] && return 0
    sleep 60
  done
  return 1
}
if [ "$1" = time ]; then
  rm -rf out/e7e_time; export OPD_OUT=e7e_time
  CHK=1 room || { echo NO_ROOM; exit 3; }
  ( while true; do nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits; sleep 5; done > logs/e7e_mem.log ) & MP=$!
  date '+start %m-%d %H:%M:%S'
  $B/venv/bin/python code/17_llm_search.py R0 99 64; rc=$?
  kill $MP; date "+end %m-%d %H:%M:%S rc=$rc"; echo TIMING_DONE
elif [ "$1" = pairtime ]; then
  rm -rf out/e7e_pairtime; export OPD_OUT=e7e_pairtime
  CHK=1 room || { echo NO_ROOM; exit 3; }
  ( while true; do nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits; sleep 5; done > logs/e7e_mem2.log ) & MP=$!
  date '+start %m-%d %H:%M:%S'
  $B/venv/bin/python code/17c_llm_search_pair.py 98 96; rc=$?
  kill $MP; date "+end %m-%d %H:%M:%S rc=$rc"; echo TIMING_DONE
elif [ "$1" = formal ]; then
  export OPD_OUT=e7e
  ok() { [ -s out/e7e/$1_best.py ] && [ "$(lines e7e/$1.jsonl)" = 1501 ]; }
  for s in ${2:-0 1 2 3}; do
    stuck=0
    while ! { ok R0_s$s && ok R2_s$s; }; do
      room || { echo "$(date '+%m-%d %H:%M') E7E_NO_ROOM before seed $s" >> logs/e7e_runs.txt; exit 3; }
      a="$(lines e7e/R0_s$s.jsonl) $(lines e7e/R2_s$s.jsonl)"; t0=$(date +%s)
      $B/venv/bin/python code/17c_llm_search_pair.py $s 1500 >> logs/e7e_s$s.log 2>&1; rc=$?
      b="$(lines e7e/R0_s$s.jsonl) $(lines e7e/R2_s$s.jsonl)"
      echo "$(date '+%m-%d %H:%M') seed $s rc=$rc lines (R0 R2) $a -> $b in $(( ($(date +%s)-t0)/60 )) min" >> logs/e7e_runs.txt
      mkdir -p $K/e7e && cp out/e7e/* logs/e7e_runs.txt $K/e7e/
      [ "$a" = "$b" ] && stuck=$((stuck+1)) || stuck=0
      [ $stuck -ge 3 ] && { echo "$(date '+%m-%d %H:%M') E7E_STUCK seed $s" >> logs/e7e_runs.txt; exit 4; }
    done
  done
  echo "$(date '+%m-%d %H:%M') E7E_ALL_DONE seeds ${2:-0 1 2 3}" >> logs/e7e_runs.txt; cp logs/e7e_runs.txt $K/e7e/
fi
