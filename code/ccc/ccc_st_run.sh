#!/bin/bash
# L3 driver: prep -> mouse resource -> 4 LIANA methods (parallel, 1 thread each) -> score.
# No reproduction gate: v1 published no source-target results.
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 NUMPY_MADVISE_HUGEPAGE=0
C=/dev/shm/hxr_opd/ccc
K=/data/hxr/openproblems_denoise/code/ccc
O=/data/hxr/openproblems_denoise/out/ccc_st
L=$C/logs
D=/data/hxr/openproblems_denoise/data/ccc_st
PY="$C/env/bin/python -I"
mkdir -p $O; cd $C/out
log() { echo "[$(date +%H:%M:%S)] $1 rc=$2" >> $L/st_run.log; }

[ -f $D/prep_st_for_r.h5 ] || { $PY $K/prep_st.py > $L/st_prep.log 2>&1; log prep $?; }
if [ ! -f $D/consensus_liana019_mouse.rds ]; then
  unset https_proxy http_proxy
  $C/renv/bin/Rscript $K/export_resource_mouse.R 10090 > $L/st_resource.log 2>&1; rc=$?; log resource_direct $rc
  if [ $rc -ne 0 ]; then
    export https_proxy=http://127.0.0.1:27891 http_proxy=http://127.0.0.1:27891
    $C/renv/bin/Rscript $K/export_resource_mouse.R 10090 > $L/st_resource_proxy.log 2>&1; log resource_proxy $?
    unset https_proxy http_proxy
  fi
fi
[ -f $D/consensus_liana019_mouse.rds ] || { echo "RUN STOPPED: no resource" >> $L/st_run.log; exit 1; }
for m in logfc sca natmi connectome; do
  [ -f $O/liana_st_$m.csv ] && continue
  ( $C/renv/bin/Rscript $K/run_liana_st.R $m > $L/st_liana_$m.log 2>&1; log "liana $m" $? ) &
done
wait
$PY $K/score_st.py > $L/st_score.log 2>&1; log score $?
cp $L/st_*.log $O/ 2>/dev/null
echo "RUN DONE" >> $L/st_run.log
