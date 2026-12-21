#!/usr/bin/env bash
# §8.3 turn-order coupling: embed every occurrence of the 57 words (GPU + Kiwi), then the analysis.
# Run in an external Git Bash from anywhere. Status: logs/run_turns.status; logs: logs/real_embed_all.log,
# logs/turn_coupling.log
set -u
cd "$(dirname "$0")/../.." || exit 1
mkdir -p logs
LM=/c/Anaconda3/envs/lm/python.exe
PY=/c/Anaconda3/envs/ml_1.0/python.exe
export PYTHONUTF8=1
: > logs/run_turns.status
echo "$(date '+%F %T') start embed all" >> logs/run_turns.status
if "$LM" -u scripts/p4_real/embed_real.py --set all --workers 8 > logs/real_embed_all.log 2>&1; then
  echo "$(date '+%F %T') OK embed all" >> logs/run_turns.status
else
  echo "$(date '+%F %T') FAILED embed all (see logs/real_embed_all.log)" >> logs/run_turns.status
  exit 1
fi
echo "$(date '+%F %T') start turn_coupling" >> logs/run_turns.status
if "$PY" -u scripts/p4_real/turn_coupling.py > logs/turn_coupling.log 2>&1; then
  echo "$(date '+%F %T') OK turn_coupling" >> logs/run_turns.status
else
  echo "$(date '+%F %T') FAILED turn_coupling (see logs/turn_coupling.log)" >> logs/run_turns.status
fi
echo "$(date '+%F %T') done" >> logs/run_turns.status
