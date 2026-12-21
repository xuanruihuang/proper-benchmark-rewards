#!/bin/bash
# immune_cell_atlas: finish the build, then make the 12 semi-synthetic data sets one at a time (each read of the
# 330k-cell solution is large), then start the chains and the real-data subsample chain.
cd /data/hxr/openproblems_denoise; P=/dev/shm/hxr_opd/bi/env/bin/python
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 NUMPY_MADVISE_HUGEPAGE=0
$P code/bi/bi_pipeline.py build immune_cell_atlas || { echo BUILD_FAILED; exit 1; }
for sg in 0.3 0.6; do for comp in bal imb; do for seed in 0 1 2; do
  $P code/bi/bi_semisynth.py immune_cell_atlas $sg $comp $seed
done; done; done
bash code/bi/bi_launch.sh immune_cell_atlas
OPD_GPU=6 nohup $P code/bi/bi_chain.py real immune_cell_atlas 20000 > logs/bi/chain_real_immune_cell_atlas_sub20k.log 2>&1 &
echo IMMUNE_STARTED
