#!/bin/bash
# Addendum ten: run the timing test (e7e_time.sh) on the first pair of cards that passes e7e_pick.sh. If other jobs push
# it out, its output is cleared and it waits for a pair again (at most five tries). Does not start the formal runs.
cd /data/hxr/openproblems_denoise
. code/e7e_pick.sh
for try in 1 2 3 4 5; do
  wait_pair 222 || { echo "$(date '+%m-%d %H:%M') WATCH_TIMEOUT no pair"; exit 3; }
  echo "$(date '+%m-%d %H:%M') try $try on GPUs $PAIR"
  claim "GPUs $PAIR, Qwen3-32B-FP8 timing test started (about 1 h, vLLM memory use at most 0.80, restartable)."
  rm -rf out/e7e_time
  GPUS=$PAIR bash code/e7e_time.sh > logs/e7e_time.log 2>&1
  n=$(wc -l < out/e7e_time/R0_s99.jsonl 2>/dev/null || echo 0)
  claim "GPUs $PAIR, timing test ended, cards released."
  echo "$(date '+%m-%d %H:%M') ended, lines $n, $(grep '^end' logs/e7e_time.log)"
  [ "$n" = 65 ] && { echo WATCH_TIMED; exit 0; }
  cp logs/e7e_time.log logs/e7e_time_try$try.log
  [ "$n" -le 1 ] && { echo WATCH_FAILED_EARLY; exit 4; }
done
echo WATCH_GAVE_UP; exit 5
