#!/bin/bash
# L3: finish HomoloGene build 68 (13,803,677 bytes; the "current" path is gone), then run the L3 driver.
D=/data/hxr/openproblems_denoise/data/ccc_st; L=/dev/shm/hxr_opd/ccc/logs
U=https://ftp.ncbi.nih.gov/pub/HomoloGene/build68/homologene.data
for try in 1 2 3 4 5 6 7 8; do
  [ "$(stat -c %s $D/homologene_build68.data)" = 13803677 ] && break
  if [ $try -gt 4 ]; then P="-x http://127.0.0.1:27891"; else P=""; fi
  curl -s $P -C - --max-time 900 -o $D/homologene_build68.data $U
  echo "[$(date +%H:%M:%S)] homologene try $try rc=$? size $(stat -c %s $D/homologene_build68.data)" >> $L/st_run.log
done
[ "$(stat -c %s $D/homologene_build68.data)" = 13803677 ] || { echo "RUN STOPPED: homologene incomplete" >> $L/st_run.log; exit 1; }
bash /data/hxr/openproblems_denoise/code/ccc/ccc_st_run.sh
