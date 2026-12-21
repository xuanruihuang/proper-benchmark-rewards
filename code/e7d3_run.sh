#!/bin/bash
# L1, Qwen3-8B seeds 2-3 (approved 12-16): download revision b968826 from hf-mirror into /dev/shm (RAM disk),
# wait for the Seed-Coder-8B seeds to finish on GPU 1, run R0/R2 x seeds 2-3 there, then delete the weights.
cd /data/hxr/openproblems_denoise
B=/dev/shm/hxr_opd; M=$B/Qwen3-8B; mkdir -p $M
REV=b968826d9c46dd6066d109eabc6255188de91218
for f in config.json generation_config.json merges.txt model.safetensors.index.json tokenizer.json tokenizer_config.json \
         vocab.json LICENSE model-0000{1,2,3,4,5}-of-00005.safetensors; do
  [ -s $M/$f ] && continue
  curl -sSL --retry 5 -C - --speed-limit 100000 --speed-time 120 -o $M/$f "https://hf-mirror.com/Qwen/Qwen3-8B/resolve/$REV/$f"
  echo "$(date +%H:%M) $f rc=$? $(stat -c %s $M/$f)"
done
du -sh $M
until grep -q SEEDCODER_DONE logs/e7d_runs.txt; do sleep 300; done
export PATH=$B/venv/bin:$PATH HF_HUB_OFFLINE=1 VLLM_NO_USAGE_STATS=1 CUDA_VISIBLE_DEVICES=${GPUS:-1} OPD_TP=1
export VLLM_USE_FLASHINFER_SAMPLER=0 OPD_GPU_UTIL=0.85 OPD_CG=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMPY_MADVISE_HUGEPAGE=0
export VLLM_CACHE_ROOT=$B/cache/vllm TORCHINDUCTOR_CACHE_DIR=$B/cache/inductor TRITON_CACHE_DIR=$B/cache/triton XDG_CACHE_HOME=$B/cache
for job in "R0 2" "R2 2" "R0 3" "R2 3"; do
  set -- $job
  OPD_MODEL=$M OPD_OUT=e7b $B/venv/bin/python code/17_llm_search.py $1 $2 1500
  rc=$?
  echo "$(date '+%m-%d %H:%M') L1b Qwen3-8B $1 s$2 rc=$rc" >> logs/e7d_runs.txt
done
rm -rf $M
echo "$(date '+%m-%d %H:%M') L1b QWEN_DONE" >> logs/e7d_runs.txt
