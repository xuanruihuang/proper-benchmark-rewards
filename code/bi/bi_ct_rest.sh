#!/bin/bash
# Prereg L2: start the chains that bi_ct_run.sh had not started (its xargs was killed from outside at 20:21 on 12-15;
# the chains already running were unaffected). NPAR at a time with a bash job pool, then analysis once no L2 chain
# is left running.   Usage: bi_ct_rest.sh [NPAR] [JOBFILE]
# With JOBFILE (e.g. from bi_ct_status.py after the 20:28 disk-quota stop) every listed chain is (re)run; finished
# outputs are skipped inside bi_chain.py.
cd /data/hxr/openproblems_denoise; B=/dev/shm/hxr_opd/bi; P=$B/env/bin/python; NPAR=${1:-10}; JF=${2:-}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMPY_MADVISE_HUGEPAGE=0
while read -r base sg comp seed; do
  sid=${base}_s${sg/0./}_${comp}_${seed}_ct
  [ -z "$JF" ] && [ -f logs/bi_ct/chain_${sid}.log ] && continue
  while [ $(jobs -rp | wc -l) -ge $NPAR ]; do wait -n; done
  bash $B/ct_one.sh "$base $sg $comp $seed" &
  echo "STARTED $sid $(date)"
  sleep 5
done < ${JF:-logs/bi_ct/jobs.txt}
wait
while pgrep -f "bi_chain.py semi .* ct$" > /dev/null; do sleep 120; done
echo "ALL_CHAINS_DONE $(date)"
$P code/bi/bi_analyse.py ct > logs/bi_ct/analyse.log 2>&1
$P code/bi/bi_l2_eval.py > logs/bi_ct/l2_eval.log 2>&1
echo "ANALYSIS_DONE $(date)"
