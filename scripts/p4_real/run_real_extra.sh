#!/usr/bin/env bash
# S1 and P3 occurrence embeddings (GPU + Kiwi): run in an external Git Bash from anywhere.
# Logs: logs/real_embed_{wide,p3}.log, status in logs/run_real_extra.status
set -u
cd "$(dirname "$0")/../.." || exit 1
mkdir -p logs
LM=/c/Anaconda3/envs/lm/python.exe
export PYTHONUTF8=1
: > logs/run_real_extra.status
for s in p3 wide; do
  echo "$(date '+%F %T') start embed $s" >> logs/run_real_extra.status
  if "$LM" -u scripts/p4_real/embed_real.py --set "$s" --workers 8 > "logs/real_embed_$s.log" 2>&1; then
    echo "$(date '+%F %T') OK embed $s" >> logs/run_real_extra.status
  else
    echo "$(date '+%F %T') FAILED embed $s (see logs/real_embed_$s.log)" >> logs/run_real_extra.status
  fi
done
echo "$(date '+%F %T') done" >> logs/run_real_extra.status
