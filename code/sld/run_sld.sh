#!/bin/bash
# launcher for the SLDBench control (prereg addendum six); 48 single-thread workers
cd /data/hxr/openproblems_denoise
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMPY_MADVISE_HUGEPAGE=0
/dev/shm/hxr_opd/ccc/env/bin/python -I code/sld/sld_control.py ext/sld/raw out/sld/sld_control.json 500 48 > logs/sld_control.log 2>&1
echo "SLD DONE rc=$?" >> logs/sld_control.log
