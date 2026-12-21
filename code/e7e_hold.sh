#!/bin/bash
# Stop the formal loop (e7e_a100.sh formal, pid $1) once seed $2 is complete, before the next seed's search starts.
# The loop waits at least two minutes (room(): three checks a minute apart) before starting the next seed, so a 20 s poll is in time.
P=$1; S=$2; cd /dev/shm/hxr_opd/root
while kill -0 $P 2>/dev/null; do
  if grep -q "seed $S rc=.* -> 1501 1501 in" logs/e7e_runs.txt 2>/dev/null; then
    kill $P; sleep 2
    for q in $(pgrep -u fym -f "17c_llm_search_pair.py $((S+1)) "); do kill $q; done
    sleep 5; pkill -u fym -f "VLLM::EngineCore" -P $(pgrep -u fym -f 17c_llm_search_pair.py | tr '\n' ',' | sed 's/,$//') 2>/dev/null
    echo "$(date '+%m-%d %H:%M') E7E_HELD after seed $S (resume later with: e7e_a100.sh formal $((S+1)))" >> logs/e7e_runs.txt
    cp logs/e7e_runs.txt /yimin/hxr/openproblems_denoise/e7e/
    exit 0
  fi
  sleep 20
done
echo "$(date '+%m-%d %H:%M') e7e_hold: loop $P ended on its own" >> logs/e7e_runs.txt
