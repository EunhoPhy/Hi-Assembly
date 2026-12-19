#!/bin/bash
# L1 on test seeds 1–3, run once (variant fixed on dev seed 0: last layer, PRT): DAPT, then L1 and L1-base scoring.
# Run in its own terminal: bash scripts/p3_bench/run_test_lm.sh (about 9 h).
# Progress lines go to the terminal and to logs/run_test_lm.status; per-step logs in logs/lm_*_seed{1,2,3}.log.
cd /c/InML/Sillok/Sillok
export PYTHONUTF8=1
PY=/c/Anaconda3/envs/lm/python.exe
ST=logs/run_test_lm.status
: > $ST
step() {  # step <name> <log> <command...>
  local name=$1 log=$2; shift 2
  echo "$(date +%H:%M) start $name" | tee -a $ST
  if ! "$@" > "$log" 2>&1; then echo "$(date +%H:%M) FAILED $name (see $log)" | tee -a $ST; exit 1; fi
  echo "$(date +%H:%M) ok $name" | tee -a $ST
}
for s in 1 2 3; do
  step "dapt seed $s" logs/lm_dapt_seed${s}.log $PY -u scripts/p3_bench/lm_dapt.py --seed $s
  step "score dapt seed $s" logs/lm_score_dapt_seed${s}.log $PY -u scripts/p3_bench/lm_score.py --seed $s --model dapt --workers 4
  step "score base seed $s" logs/lm_score_base_seed${s}.log $PY -u scripts/p3_bench/lm_score.py --seed $s --model base --workers 4
done
echo "$(date +%H:%M) ALL DONE" | tee -a $ST
