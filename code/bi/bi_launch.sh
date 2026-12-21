#!/bin/bash
# bi_launch.sh <base>: start the 12 semi-synthetic chains of one base (2 strengths x 2 compositions x 3 seeds)
cd /data/hxr/openproblems_denoise; P=/dev/shm/hxr_opd/bi/env/bin/python; g=0
for sg in 0.3 0.6; do for comp in bal imb; do for seed in 0 1 2; do
  sid=${1}_s${sg/0./}_${comp}_${seed}
  g=$(( (g % 7) + 1 ))
  if ! pgrep -f "bi_chain.py semi $1 $sg $comp $seed" > /dev/null; then
    OPD_GPU=$g nohup $P code/bi/bi_chain.py semi $1 $sg $comp $seed >> logs/bi/chain_${sid}.log 2>&1 &
  fi
done; done; done
echo launched $1
