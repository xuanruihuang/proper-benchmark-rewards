#!/bin/bash
# Rebuild the CPU environment of bi_setup.sh for prereg L2 (the RAM disk was cleared); the GPU env (scVI/scANVI)
# is not needed for L2. Then recompile scib's LISI helper (wheel's binary needs GLIBC 2.38; same fix as 12-09).
set -x
B=/dev/shm/hxr_opd/bi; mkdir -p $B/src $B/helpers $B/Rlib $B/logs; cd $B/src
for t in tib-2.0.0 op-2.0.0; do [ -d ${t} ] || tar xzf /data/hxr/openproblems_denoise/bi_src/$t.tar.gz; done
ls $B/src
cp task_batch_integration-2.0.0/src/utils/*.py task_batch_integration-2.0.0/src/control_methods/utils.py $B/helpers/
cp -n openproblems-2.0.0/src/common/helper_functions/setup_logger.py $B/helpers/   # needed by the Census loader
export PIP_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple PIP_NO_CACHE_DIR=1
[ -x $B/env/bin/python ] || /data/hxr/openproblems_denoise/env/bin/python -m venv --without-pip $B/env
$B/env/bin/python /dev/shm/hxr_opd/get-pip.py -q
P=$B/env/bin/python
$P -m pip install -q "numpy<2" "scipy<=1.13" "pandas<2.3" "anndata==0.11.3" "scanpy==1.10.4" "scib==1.1.7" "bbknn==1.6.0" "igraph==0.11.8" "leidenalg==0.10.2" "scikit-learn<1.6" numba pynndescent umap-learn h5py pyyaml annoy louvain "harmonypy==0.0.10" "scanorama==1.7.4" cellxgene-census "rpy2>=3,<3.6" anndata2ri
echo "pip1 rc=$?"
R_LIBS_USER=$B/Rlib R CMD INSTALL -l $B/Rlib /data/hxr/openproblems_denoise/bi_src/kBET.tar.gz > $B/logs/kbet_install.log 2>&1; echo "kbet rc=$?"
KD=$($P -c "import scib, os; print(os.path.join(os.path.dirname(scib.__file__), 'knn_graph'))")
ls -la $KD
cd $KD && g++ -std=c++11 -O3 knn_graph.cpp -o knn_graph.o; echo "lisi compile rc=$?"
$P -m pip freeze > $B/logs/pip_freeze.txt
echo BI_CT_SETUP_DONE
