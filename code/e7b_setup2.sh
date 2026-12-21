#!/bin/bash
# E7b environment, second try: the system python3 has no ensurepip, so the venv is created without pip and pip is
# bootstrapped with get-pip.py (through the server's proxy). Everything lives in /dev/shm/hxr_opd (removed after E7b).
set -u
B=/dev/shm/hxr_opd
export https_proxy=http://127.0.0.1:27891 http_proxy=http://127.0.0.1:27891 PIP_CACHE_DIR=$B/pipcache
rm -rf $B/venv
/usr/bin/python3 -m venv --without-pip $B/venv
curl -sSL --retry 5 -o $B/get-pip.py https://bootstrap.pypa.io/get-pip.py
$B/venv/bin/python $B/get-pip.py -q 2>&1 | tail -2
$B/venv/bin/pip install -q vllm 2>&1 | tail -3
$B/venv/bin/python -c "import vllm, torch; print('vllm', vllm.__version__, 'torch', torch.__version__, torch.cuda.is_available())"
# the evaluation workers run in the study env; the search driver needs these too
$B/venv/bin/pip install -q numpy 2>&1 | tail -1
du -sh $B
echo SETUP2_DONE
