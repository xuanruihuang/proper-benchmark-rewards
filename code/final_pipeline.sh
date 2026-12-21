#!/bin/bash
R=/data/hxr/openproblems_denoise; cd $R/code; P=$R/env/bin/python
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
set -x
$P 06_rediscovery_summary.py > $R/logs/final_06.txt 2>&1 || echo FAIL06
$P 03_analyze.py > $R/logs/final_03.txt 2>&1 || echo FAIL03
for m in pr39 magic_v11; do $P method_curve_interim.py $m > $R/logs/final_curve_$m.txt 2>&1 || echo FAILcurve_$m; cp $R/out/analysis/${m}_depth_curve_interim.json $R/out/analysis/${m}_depth_curve.json; done
$P 07_figures.py analysis.json > $R/logs/final_07.txt 2>&1 || echo FAIL07
echo PIPELINE_DONE
