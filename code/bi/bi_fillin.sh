#!/bin/bash
# After the first pass: add the degree-matched U readout where it is missing (recompute from processed.h5ad, or
# force a rescore when processed.h5ad was already deleted), then rerun the chains to fill any failed runs.
cd /data/hxr/openproblems_denoise; B=/dev/shm/hxr_opd/bi; P=$B/env/bin/python
for s in $B/out/*/*/scores.json; do
  o=$(dirname $s); rid=$(basename $o); sid=$(basename $(dirname $o))
  [ -f $B/data/$sid/truth_pca.npy ] || continue
  grep -q 'U:graph_top14' $s && continue
  if [ -f $o/processed.h5ad ]; then
    OMP_NUM_THREADS=1 $P code/bi/bi_uscore.py $sid $rid > /dev/null && cp $s out/bi/$sid/$rid.scores.json && echo "U recomputed $sid $rid"
  else
    rm -f $s $o/run_meta.json out/bi/$sid/$rid.scores.json out/bi/$sid/$rid.run_meta.json; echo "forced rescore $sid $rid"
  fi
done
for base in "$@"; do bash code/bi/bi_launch.sh $base; done
