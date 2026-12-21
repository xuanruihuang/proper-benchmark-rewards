#!/bin/bash
# L5 finisher: after the L5 queues end, rerun every (dataset, depth, seed) whose folder lacks outputs (e.g. the two
# allen T5000 Aster outputs lost to the full disk quota on 12-15 ~20:29); 14_downsample_truth.py skips existing outputs.
cd /data/hxr/openproblems_denoise
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 NUMPY_MADVISE_HUGEPAGE=0 OPD_TRUTH=complement
while pgrep -f "[1]2_queue.py logs/jobs_l5" > /dev/null || pgrep -f "[l]5_launch2.sh" > /dev/null || pgrep -f "[c]ode_l5/14_downsample_truth.py" > /dev/null; do sleep 300; done
for pass in 1 2; do
  for ds in allen_brain_atlas mouse_hspc_nestorowa2016 hcla immune_cell_atlas mouse_pancreas_atlas tabula_sapiens tnbc_wu2021; do
    for T in 1000 2000 5000; do for s in 0 1 2; do
      d=out/truth_complement/${ds}_T${T}_s${s}
      n=$(ls $d/*.npz 2>/dev/null | wc -l)
      if [ "$n" -lt 17 ]; then
        echo "$(date '+%m-%d %H:%M') pass $pass rerun $ds $T $s (had $n)"
        env/bin/python code_l5/14_downsample_truth.py $ds $T $s > logs/l5_finish_${ds}_${T}_${s}.log 2>&1
        echo "  rc=$? now $(ls $d/*.npz 2>/dev/null | wc -l)"
      fi
    done; done
  done
done
echo "$(date '+%m-%d %H:%M') L5_FINISHED"
