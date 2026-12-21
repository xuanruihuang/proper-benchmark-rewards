#!/bin/bash
# E7b environment, third build (12-08): the server rebooted and /dev/shm was wiped; its proxy did not come back, so
# pip uses the Tsinghua PyPI mirror (same wheels as PyPI) and versions are pinned to the first build
# (vllm 0.31.0, which pulls torch 2.13). Weights: Qwen3-8B revision b968826 from hf-mirror, as before.
set -u
B=/dev/shm/hxr_opd; M=$B/Qwen3-8B; mkdir -p $M
REV=b968826d9c46dd6066d109eabc6255188de91218
for f in config.json generation_config.json merges.txt model.safetensors.index.json tokenizer.json tokenizer_config.json \
         vocab.json LICENSE model-0000{1,2,3,4,5}-of-00005.safetensors; do
  [ -s $M/$f ] && continue
  curl -sSL --retry 5 -C - --speed-limit 100000 --speed-time 120 -o $M/$f "https://hf-mirror.com/Qwen/Qwen3-8B/resolve/$REV/$f"
  echo "$(date +%H:%M) $f rc=$? $(stat -c %s $M/$f)"
done
export PIP_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple PIP_CACHE_DIR=$B/pipcache
if [ ! -x $B/venv/bin/pip ]; then
  rm -rf $B/venv
  /usr/bin/python3 -m venv --without-pip $B/venv
  curl -sSL --retry 5 -o $B/get-pip.py https://bootstrap.pypa.io/get-pip.py
  $B/venv/bin/python $B/get-pip.py -q 2>&1 | tail -2
fi
$B/venv/bin/pip install -q vllm==0.31.0 ninja numpy 2>&1 | tail -3
$B/venv/bin/python -c "import vllm, torch; print('vllm', vllm.__version__, 'torch', torch.__version__, torch.cuda.is_available())"
rm -rf $B/pipcache
du -sh $B
echo SETUP_DONE
