#!/bin/bash
# L3 (prereg_limits): rebuild the CCC environment (same steps as ccc_setup.sh) and fetch the
# OP v1 source-target dataset (mouse brain atlas, figshare file 36509385, 1,024,961,374 bytes)
# instead of tnbc. Sources (OP @65efdc87, liana 0.1.9) are already unpacked in $C/src.
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 NUMPY_MADVISE_HUGEPAGE=0
unset https_proxy http_proxy
C=/dev/shm/hxr_opd/ccc
L=$C/logs
T=https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud
D=/data/hxr/openproblems_denoise/data/ccc_st
mkdir -p $D $C/out $L
cd $C
step() { echo "[$(date +%H:%M:%S)] $1 rc=$2" >> $L/st_setup.log; }

[ "$(stat -c %s $D/allen_brain.h5ad 2>/dev/null)" = 1024961374 ] || for try in 1 2 3 4 5 6; do
  curl -sL -C - --retry 3 --speed-limit 50000 --speed-time 120 -o $D/allen_brain.h5ad https://ndownloader.figshare.com/files/36509385
  rc=$?; step "download allen_brain try $try size $(stat -c %s $D/allen_brain.h5ad 2>/dev/null)" $rc
  [ $rc -eq 0 ] && break
  sleep 30
done

if [ ! -x $C/env/bin/python ]; then
  conda create -y -p $C/env --override-channels -c $T/conda-forge python=3.11 > $L/env_py.log 2>&1
  rc=$?; step "conda py" $rc
  $C/env/bin/pip install -i https://pypi.tuna.tsinghua.edu.cn/simple "numpy<2.3" pandas scipy scikit-learn anndata h5py \
    scanpy "decoupler>=2" networkx >> $L/env_py.log 2>&1
  rc=$?; step "pip py" $rc
fi

if [ ! -x $C/renv/bin/Rscript ]; then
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
fi
$C/renv/bin/Rscript -e 'library(liana); cat(as.character(packageVersion("liana")), as.character(packageVersion("OmnipathR")), "\n")' >> $L/st_setup.log 2>&1
$C/env/bin/python -I -c "import anndata; a=anndata.read_h5ad('$D/allen_brain.h5ad', backed='r'); print('allen ok', a.shape)" >> $L/st_setup.log 2>&1
echo SETUP DONE >> $L/st_setup.log
