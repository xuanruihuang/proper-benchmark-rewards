#!/bin/bash
# Resume the tnbc.h5ad download (figshare 37593188), then start the run driver.
C=/dev/shm/hxr_opd/ccc
unset https_proxy http_proxy
for try in 1 2 3 4 5 6; do
  curl -sL -C - --speed-limit 50000 --speed-time 120 -o $C/data/tnbc.h5ad https://ndownloader.figshare.com/files/37593188
  rc=$?; echo "[$(date +%H:%M:%S)] resume try $try rc=$rc size $(stat -c %s $C/data/tnbc.h5ad)" >> $C/logs/setup.log
  [ $rc -eq 0 ] && break
  sleep 30
done
[ $rc -eq 0 ] || { echo "DOWNLOAD FAILED" >> $C/logs/setup.log; exit 1; }
$C/env/bin/python -I -c "import anndata; a=anndata.read_h5ad('$C/data/tnbc.h5ad', backed='r'); print('tnbc ok', a.shape)" >> $C/logs/setup.log 2>&1 || { echo "DOWNLOAD BAD" >> $C/logs/setup.log; exit 1; }
bash /data/hxr/openproblems_denoise/code/ccc/ccc_run.sh > $C/logs/run.out 2>&1
