#!/bin/bash
# Own environment for the batch-integration truth test (prereg addendum five). Everything under /dev/shm/hxr_opd/bi.
set -x
B=/dev/shm/hxr_opd/bi; mkdir -p $B/src $B/helpers $B/Rlib $B/logs; cd $B/src
for t in tib-2.0.0 op-2.0.0; do [ -d ${t} ] || tar xzf /data/hxr/openproblems_denoise/bi_src/$t.tar.gz; done
cp task_batch_integration-2.0.0/src/utils/*.py task_batch_integration-2.0.0/src/control_methods/utils.py $B/helpers/
export PIP_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple PIP_NO_CACHE_DIR=1
/data/hxr/openproblems_denoise/env/bin/python -m venv --without-pip $B/env
$B/env/bin/python /dev/shm/hxr_opd/get-pip.py -q
P=$B/env/bin/python
$P -m pip install -q "numpy<2" "scipy<=1.13" "pandas<2.3" "anndata==0.11.3" "scanpy==1.10.4" "scib==1.1.7" "bbknn==1.6.0" "igraph==0.11.8" "leidenalg==0.10.2" "scikit-learn<1.6" numba pynndescent umap-learn h5py pyyaml annoy louvain "harmonypy==0.0.10" "scanorama==1.7.4" cellxgene-census "rpy2>=3,<3.6" anndata2ri
echo "pip1 rc=$?"
R_LIBS_USER=$B/Rlib R CMD INSTALL -l $B/Rlib /data/hxr/openproblems_denoise/bi_src/kBET.tar.gz > $B/logs/kbet_install.log 2>&1; echo "kbet rc=$?"
# GPU env for scVI / scANVI
/data/hxr/openproblems_denoise/env/bin/python -m venv --without-pip $B/genv
$B/genv/bin/python /dev/shm/hxr_opd/get-pip.py -q
$B/genv/bin/python -m pip install -q torch "scvi-tools>=1.1.0" "anndata==0.11.3" "scanpy==1.10.4" pyyaml "numpy<2"
echo "pip2 rc=$?"
echo BI_SETUP_DONE
