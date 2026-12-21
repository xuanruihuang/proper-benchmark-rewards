#!/bin/bash
# E7b setup on the 5090 server: Qwen3-8B weights (revision b968826) from hf-mirror and a vLLM environment, both in
# /dev/shm/hxr_opd (RAM-backed; /data has ~17 GB free). Remove the whole folder when E7b ends.
set -u
B=/dev/shm/hxr_opd; M=$B/Qwen3-8B; mkdir -p $M
REV=b968826d9c46dd6066d109eabc6255188de91218
for f in config.json generation_config.json merges.txt model.safetensors.index.json tokenizer.json tokenizer_config.json \
         vocab.json LICENSE model-0000{1,2,3,4,5}-of-00005.safetensors; do
  [ -s $M/$f ] && continue
  curl -sSL --retry 5 -C - --speed-limit 100000 --speed-time 120 -o $M/$f "https://hf-mirror.com/Qwen/Qwen3-8B/resolve/$REV/$f"
  echo "$(date +%H:%M) $f rc=$? $(stat -c %s $M/$f)"
done
if [ ! -x $B/venv/bin/python ]; then
  /usr/bin/python3 -m venv $B/venv 2>/dev/null || /data/hxr/openproblems_denoise/env/bin/python -m venv $B/venv
fi
export https_proxy=http://127.0.0.1:27891 http_proxy=http://127.0.0.1:27891 PIP_CACHE_DIR=$B/pipcache
$B/venv/bin/pip install -q --upgrade pip
$B/venv/bin/pip install -q vllm 2>&1 | tail -3
$B/venv/bin/python -c "import vllm, torch; print('vllm', vllm.__version__, 'torch', torch.__version__, torch.cuda.is_available())"
du -sh $B
echo SETUP_DONE
