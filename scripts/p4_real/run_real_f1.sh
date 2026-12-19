#!/bin/bash
# P2 on the real concepts, up to and including the exploratory F1 phase (docs/ANALYSIS_PLAN.md §6.1).
# Run in its own terminal: bash scripts/p4_real/run_real_f1.sh   (about 2.5–3 h: DAPT ~1 h, embedding ~1 h, F1 ~0.5 h)
# Does NOT run the F2 test. Progress: terminal + logs/run_real_f1.status; per-step logs logs/real_*.log.
# A failed step can be resumed by commenting out the finished steps (DAPT also has --resume).
cd /c/InML/Sillok/Sillok
export PYTHONUTF8=1
LM=/c/Anaconda3/envs/lm/python.exe
PY=/c/Anaconda3/envs/ml_1.0/python.exe
mkdir -p logs
ST=logs/run_real_f1.status
: > $ST
step() {  # step <name> <log> <command...>
  local name=$1 log=$2; shift 2
  echo "$(date +%H:%M) start $name" | tee -a $ST
  if ! "$@" > "$log" 2>&1; then echo "$(date +%H:%M) FAILED $name (see $log)" | tee -a $ST; exit 1; fi
  echo "$(date +%H:%M) ok $name" | tee -a $ST
}
step "dapt real"  logs/real_dapt.log  $LM -u scripts/p4_real/dapt_real.py
step "embed real" logs/real_embed.log $LM -u scripts/p4_real/embed_real.py --workers 8
step "p2 F1"      logs/real_p2_F1.log $PY -u scripts/p4_real/p2_analysis.py --phase F1 --workers 8
echo "$(date +%H:%M) ALL DONE (F2 not run)" | tee -a $ST
