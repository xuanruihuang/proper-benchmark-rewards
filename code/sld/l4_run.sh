#!/bin/bash
# L4 (prereg_limits): SLDBench negative control with an independent smooth generator (only), parallel and domain_mixture.
cd /data/hxr/openproblems_denoise
B=/dev/shm/hxr_opd
if [ ! -x $B/sldenv/bin/python ]; then
  /usr/bin/python3 -m venv --without-pip $B/sldenv && $B/sldenv/bin/python $B/get-pip.py -q 2>&1 | tail -1
  PIP_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple $B/sldenv/bin/pip install -q numpy pandas pyarrow scipy 2>&1 | tail -2
fi
$B/sldenv/bin/python -c "import numpy, pandas, pyarrow, scipy; print('env ok', numpy.__version__, scipy.__version__)"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMPY_MADVISE_HUGEPAGE=0 SLD_GENS=smooth SLD_TASKS=parallel,domain_mixture
$B/sldenv/bin/python -I code/sld/sld_control.py ext/sld/raw out/sld/sld_control_smooth.json 500 32
echo "L4 DONE rc=$?"
