#!/bin/bash
# CCC replication driver (plan §9). Sequential; controls run only if the reproduction gate passes.
# cellphonedb is not run (as in the 11-30 probe; plan §9 says so); specificity/magnitude need it.
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 NUMPY_MADVISE_HUGEPAGE=0
unset https_proxy http_proxy
C=/dev/shm/hxr_opd/ccc
K=/data/hxr/openproblems_denoise/code/ccc
O=/data/hxr/openproblems_denoise/out/ccc
L=$C/logs
PY="$C/env/bin/python -I"
cd $C/out
log() { echo "[$(date +%H:%M:%S)] $1 rc=$2" >> $L/run.log; }
py() { s=$1; n=$2; shift 2; $PY $K/$s "$@" > $L/$n.log 2>&1; rc=$?; log $n $rc; return $rc; }

[ -f $C/data/consensus_liana019.csv ] || { $C/renv/bin/Rscript $K/export_resource.R > $L/export_resource.log 2>&1; log export_resource $?; }
[ -f $C/data/prep_for_r.h5 ] || py prep.py prep
py repro_random.py repro_random
for job in "logfc 0" "sca 0" "natmi 0" "connectome 0"; do
  set -- $job
  [ -f $C/out/liana_$1_shuf$2.csv ] && continue
  $C/renv/bin/Rscript $K/run_liana.R $1 $2 > $L/liana_$1_shuf$2.log 2>&1; log "liana $1 $2" $?
done
py score_liana.py score_liana
cp $L/score_liana.log $L/repro_random.log $O/ 2>/dev/null
if ! grep -q "GATE PASS" $L/score_liana.log; then echo "RUN STOPPED: gate not passed" >> $L/run.log; exit 1; fi

# after the gate: shuffled-label logfc (seeds 1..10), SNR, controls, post hoc, diagnostics
for s in 1 2 3 4 5 6 7 8 9 10; do
  [ -f $C/out/liana_logfc_shuf$s.csv ] && continue
  $C/renv/bin/Rscript $K/run_liana.R logfc $s > $L/liana_logfc_shuf$s.log 2>&1; log "liana logfc $s" $?
done
D=$C/src/ar_science-c28fb9b/case_studies/ccc/snr_ccc_implementation
[ -f $D/ligand_tfs_kegg.json ] || { $PY $D/derive_ligand_tfs_kegg.py > $L/derive_kegg.log 2>&1; log derive_kegg $?; }
py c4_snr.py c4_snr
py controls.py controls
py post_hoc.py post_hoc
py diag_ligexpr.py diag_ligexpr
py diag_coverage.py diag_coverage
py diag_c1b.py diag_c1b
cp $C/out/controls_table.csv $C/out/random_null.json $C/out/extra_pred_*.csv $D/ligand_tfs_kegg.json $L/*.log $O/ 2>/dev/null
echo "RUN DONE" >> $L/run.log
