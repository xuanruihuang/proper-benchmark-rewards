#!/bin/bash
# CCC replication (plan §9): own envs + data under /dev/shm/hxr_opd/ccc (/data has < 60 GB free).
# Sources already in $C/src: results.json (website main), op @65efdc87, liana 0.1.9, ar_science @c28fb9b.
# Proxy is not used: tuna conda/pypi mirrors and figshare ndownloader are reachable directly.
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 NUMPY_MADVISE_HUGEPAGE=0
unset https_proxy http_proxy
C=/dev/shm/hxr_opd/ccc
L=$C/logs
T=https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud
cd $C
step() { echo "[$(date +%H:%M:%S)] $1 rc=$2" >> $L/setup.log; }

# data: figshare file 37593188 (tnbc.h5ad, 621 MB)
curl -sL --retry 3 --speed-limit 50000 --speed-time 120 -o data/tnbc.h5ad https://ndownloader.figshare.com/files/37593188
rc=$?; step "download tnbc $(stat -c %s data/tnbc.h5ad 2>/dev/null)" $rc

# python env
conda create -y -p $C/env --override-channels -c $T/conda-forge python=3.11 > $L/env_py.log 2>&1
rc=$?; step "conda py" $rc
$C/env/bin/pip install -i https://pypi.tuna.tsinghua.edu.cn/simple "numpy<2.3" pandas scipy scikit-learn anndata h5py \
  scanpy "decoupler>=2" networkx >> $L/env_py.log 2>&1
rc=$?; step "pip py" $rc

# R 4.2 env for liana 0.1.9 (same package list as the 11-30 probe)
for try in 1 2 3; do
  conda create -y -p $C/renv --override-channels -c $T/conda-forge -c $T/bioconda \
    r-base=4.2 bioconductor-singlecellexperiment bioconductor-scran bioconductor-scater bioconductor-scuttle \
    bioconductor-omnipathr bioconductor-complexheatmap bioconductor-basilisk bioconductor-basilisk.utils \
    bioconductor-zellkonverter r-seuratobject r-dplyr r-tidyr r-purrr r-stringr r-readr r-tibble r-magrittr \
    r-rlang r-tidyselect r-ggplot2 r-rcolorbrewer r-reticulate r-matrix r-anndata r-hdf5r >> $L/env_r.log 2>&1
  rc=$?; step "conda R try $try" $rc
  [ $rc -eq 0 ] && break
done
$C/renv/bin/R CMD INSTALL $C/src/liana-0.1.9 > $L/liana_install.log 2>&1
rc=$?; step "liana install" $rc
$C/renv/bin/Rscript -e 'library(liana); cat(as.character(packageVersion("liana")), "\n")' >> $L/setup.log 2>&1
echo SETUP DONE >> $L/setup.log
