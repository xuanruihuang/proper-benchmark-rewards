#!/bin/bash
# rerun the two allen T5000 Aster outputs that were written empty while the disk quota was full (12-15 ~20:29)
cd /data/hxr/openproblems_denoise
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 NUMPY_MADVISE_HUGEPAGE=0 OPD_TRUTH=complement
rm -f out/truth_complement/allen_brain_atlas_T5000_s0/aster.npz out/truth_complement/allen_brain_atlas_T5000_s1/aster.npz
env/bin/python code_l5/14_downsample_truth.py allen_brain_atlas 5000 0 > logs/l5_aster_s0.log 2>&1 &
env/bin/python code_l5/14_downsample_truth.py allen_brain_atlas 5000 1 > logs/l5_aster_s1.log 2>&1 &
wait
echo "$(date '+%m-%d %H:%M') L5_ASTER_DONE $(ls -la out/truth_complement/allen_brain_atlas_T5000_s0/aster.npz out/truth_complement/allen_brain_atlas_T5000_s1/aster.npz | awk '{print $5}' | tr '\n' ' ')"
