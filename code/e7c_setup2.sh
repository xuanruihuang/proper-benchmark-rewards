#!/bin/bash
# E7c, second model choice (12-15, after the smoke test, before any formal run): Olmo-3-7B-Instruct produced no valid
# program in 32 candidates (mostly syntax errors), so E7c uses Seed-Coder-8B-Instruct (ByteDance, MIT licence),
# revision 1c5af72, from hf-mirror, into this project's own folder.
set -u
B=/dev/shm/hxr_opd; M=$B/Seed-Coder-8B-Instruct; mkdir -p $M
REV=1c5af72afa21c22c9272a0b60a3a404195e88fcd
for f in config.json generation_config.json model.safetensors.index.json special_tokens_map.json tokenizer.json \
         tokenizer_config.json model-0000{1,2,3,4}-of-00004.safetensors; do
  [ -s $M/$f ] && continue
  curl -sSL --retry 5 -C - --speed-limit 100000 --speed-time 120 -o $M/$f "https://hf-mirror.com/ByteDance-Seed/Seed-Coder-8B-Instruct/resolve/$REV/$f"
  echo "$(date +%H:%M) $f rc=$? $(stat -c %s $M/$f)"
done
du -sh $M
echo SETUP2_DONE
