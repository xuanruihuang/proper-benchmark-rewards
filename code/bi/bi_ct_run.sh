#!/bin/bash
# Prereg L2: second semi-synthetic model (cell-type-specific batch effects, sid suffix _ct).
# 1. rebuild the three base data sets from Census 2023-07-25 (RAM disk was cleared), one at a time;
# 2. generate the 36 _ct data sets one at a time (each reads a large base solution);
# 3. run the chains (controls, truth outputs, ComBat, Station), NPAR at a time, each starting only when
#    >= 140 GB memory is available.   Usage: bi_ct_run.sh [NPAR] [gen]  (gen: stop after step 2)
cd /data/hxr/openproblems_denoise; B=/dev/shm/hxr_opd/bi; P=$B/env/bin/python; NPAR=${1:-12}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMPY_MADVISE_HUGEPAGE=0
for base in dkd gtex_v9 immune_cell_atlas; do
  if [ ! -f $B/data/$base/solution.h5ad ]; then
    BI_CENSUS_PROXY=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 $P code/bi/bi_pipeline.py build $base || { echo BUILD_FAILED $base; exit 1; }
  fi
  echo "BUILT $base $(date)"
done
JOBS=logs/bi_ct/jobs.txt; : > $JOBS
for base in dkd gtex_v9 immune_cell_atlas; do for sg in 0.3 0.6; do for comp in bal imb; do for seed in 0 1 2; do
  $P code/bi/bi_semisynth.py $base $sg $comp $seed ct > /dev/null || echo SEMI_FAILED $base $sg $comp $seed
  echo "$base $sg $comp $seed" >> $JOBS
done; done; done; done
echo "GENERATED $(date)"
[ "$2" = gen ] && exit 0
cat > $B/ct_one.sh << 'EOF'
#!/bin/bash
# one chain; wait for memory first
while [ $(free -g | awk '/^Mem:/{print $7}') -lt 140 ]; do sleep 60; done
set -- $1
sid=${1}_s${2/0./}_${3}_${4}_ct
cd /data/hxr/openproblems_denoise
/dev/shm/hxr_opd/bi/env/bin/python code/bi/bi_chain.py semi $1 $2 $3 $4 ct >> logs/bi_ct/chain_${sid}.log 2>&1
echo "END $sid rc=$? $(date)"
EOF
xargs -P $NPAR -I{} bash $B/ct_one.sh "{}" < $JOBS
echo "ALL_CHAINS_DONE $(date)"
$P code/bi/bi_analyse.py ct > logs/bi_ct/analyse.log 2>&1
$P code/bi/bi_l2_eval.py > logs/bi_ct/l2_eval.log 2>&1
echo "ANALYSIS_DONE $(date)"
