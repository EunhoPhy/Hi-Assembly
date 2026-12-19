#!/bin/bash
# C4 (cycle C1, C2, C4, C2): rebuild seeds 0–3 and their count models, then dev-seed-0 DAPT and L1 scoring.
# Run in its own terminal (Claude Code stops background jobs under memory pressure): bash scripts/p3_bench/run_rebuild.sh
# Progress lines go to the terminal and to logs/run_rebuild.status; per-step logs in logs/*_c4.log, logs/lm_*_seed0.log.
cd /c/InML/Sillok/Sillok
export PYTHONUTF8=1
PY=/c/Anaconda3/envs/lm/python.exe
ST=logs/run_rebuild.status
: > $ST
step() {  # step <name> <log> <command...>
  local name=$1 log=$2; shift 2
  echo "$(date +%H:%M) start $name" | tee -a $ST
  if ! "$@" > "$log" 2>&1; then echo "$(date +%H:%M) FAILED $name (see $log)" | tee -a $ST; exit 1; fi
  echo "$(date +%H:%M) ok $name" | tee -a $ST
}
for s in 0 1 2 3; do
  step "build seed $s" logs/build_seed${s}_c4.log $PY -u scripts/p3_bench/build_corpus.py --seed $s --workers 8
  step "count seed $s" logs/count_seed${s}_c4.log $PY -u scripts/p3_bench/run_count.py --seed $s
done
step "summary count" logs/summary_count_c4.log $PY -u scripts/p3_bench/summarize.py
step "dapt seed 0" logs/lm_dapt_seed0.log $PY -u scripts/p3_bench/lm_dapt.py --seed 0
step "score dapt seed 0" logs/lm_score_dapt_seed0.log $PY -u scripts/p3_bench/lm_score.py --seed 0 --model dapt --workers 4
step "score base seed 0" logs/lm_score_base_seed0.log $PY -u scripts/p3_bench/lm_score.py --seed 0 --model base --workers 4
echo "$(date +%H:%M) ALL DONE" | tee -a $ST
