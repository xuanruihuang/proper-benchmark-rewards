#!/bin/bash
# L3, part that needs no further download: prep + constant/random scoring with the existing env.
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 NUMPY_MADVISE_HUGEPAGE=0
C=/dev/shm/hxr_opd/ccc; K=/data/hxr/openproblems_denoise/code/ccc; L=$C/logs
PY="/data/hxr/openproblems_denoise/env/bin/python -I"
mkdir -p /data/hxr/openproblems_denoise/out/ccc_st
$PY $K/prep_st.py > $L/st_prep.log 2>&1; echo "[$(date +%H:%M:%S)] prep rc=$?" >> $L/st_run.log
$PY $K/score_st.py > $L/st_score.log 2>&1; echo "[$(date +%H:%M:%S)] score rc=$?" >> $L/st_run.log
cp $L/st_prep.log $L/st_score.log /data/hxr/openproblems_denoise/out/ccc_st/
echo NODL DONE >> $L/st_run.log
