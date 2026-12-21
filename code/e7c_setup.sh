#!/bin/bash
# E7c setup (prereg_e7c, 12-15): the server rebooted and /dev/shm was wiped. Rebuild the vLLM env as in e7b_setup3.sh
# (vllm 0.31.0) and copy the Olmo-3-7B-Instruct weights already on this machine into this project's own folder,
# checking the three shard sha256 sums. Everything lives in /dev/shm/hxr_opd (removed after E7c).
set -u
B=/dev/shm/hxr_opd; M=$B/Olmo-3-7B-Instruct; SRC=/data/hxr/llm_memory/models/Olmo-3-7B-Instruct
mkdir -p $M
for f in chat_template.jinja config.json generation_config.json merges.txt model.safetensors.index.json \
         special_tokens_map.json tokenizer_config.json tokenizer.json vocab.json model-0000{1,2,3}-of-00003.safetensors; do
  [ -s $M/$f ] || cp $SRC/$f $M/$f
done
(cd $M && sha256sum model-0000?-of-00003.safetensors) > $B/olmo_sha_copy.txt
diff <(sort -k2 $B/olmo_sha_copy.txt | awk '{print $1}') <(sort -k2 /data/hxr/llm_memory/olmo_sha.txt | awk '{print $1}') && echo SHA_OK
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
