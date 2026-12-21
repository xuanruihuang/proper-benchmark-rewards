# Sourced by e7e_watch.sh and e7e_run.sh. Picks two cards by free memory, as set by the coordinating session (12-17):
# at least 27 GB free (27,000 MiB; vLLM at 0.80 takes 26,086) and low use on each, in three checks about two minutes apart. Read-only towards other jobs.
# All eight cards are candidates (the reservation of GPUs 4 and 6 was lifted by the coordinating session on 12-17).
CAND=${CAND:-0,1,2,3,4,5,6,7}; NEED=${NEED:-27000}; MAXU=${MAXU:-30}; GAP=${GAP:-90}; NCHK=${NCHK:-3}
CLAIMS=/data/hxr/GPU_CLAIMS.md
cards_ok() {  # one check: cards whose free memory (minimum) and use (mean) over six samples pass
  for k in 1 2 3 4 5 6; do nvidia-smi --query-gpu=index,memory.free,utilization.gpu --format=csv,noheader,nounits -i $CAND; sleep ${STEP:-5}; done |
    awk -F', *' -v need=$NEED -v maxu=$MAXU '{n[$1]++; u[$1]+=$3; if(!($1 in m)||$2<m[$1]) m[$1]=$2}
      END{for(i in n) if(n[i]==6 && m[i]>=need && u[i]/n[i]<=maxu) print i, m[i]}' | sort -k2,2nr | awk '{print $1}'
}
wait_pair() {  # sets PAIR; $1 = longest wait in hours; returns 1 if none was found
  local t0=$(date +%s) keep new n=0
  PAIR=
  while [ $(( $(date +%s) - t0 )) -lt $(( $1 * 3600 )) ]; do
    new=$(cards_ok); both=$new
    [ $n -gt 0 ] && both=$(echo "$new" | grep -xF -f <(echo "$keep"))
    if [ "$(echo "$both" | grep -c .)" -ge 2 ]; then keep=$both; n=$((n+1))
    elif [ "$(echo "$new" | grep -c .)" -ge 2 ]; then keep=$new; n=1   # a new pair: start counting from this check
    else keep=; n=0; fi
    echo "$(date '+%m-%d %H:%M') free: $(echo $new) | held $n checks: $(echo $keep)" >> ${PICKLOG:-logs/e7e_pick.log}
    if [ $n -ge $NCHK ]; then PAIR=$(echo "$keep" | head -2 | sort -n | paste -sd,); return 0; fi
    sleep $GAP
  done
  return 1
}
claim() { echo "- $(date '+%m-%d %H:%M') denoise-metric: $*" >> $CLAIMS; }
