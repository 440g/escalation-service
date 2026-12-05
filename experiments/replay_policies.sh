#!/usr/bin/env bash
# Replays one seeded workload on the live system under each policy (compare with simulate.py).
set -euo pipefail
for cfg in "fifo predicted" "severity reference" "severity predicted" "aging reference"; do
  set -- $cfg
  POLICY=$1 SCORE_SOURCE=$2 WORKERS=2 docker compose up -d --no-build --wait >/dev/null 2>&1
  until curl -sf localhost:8000/health >/dev/null; do sleep 1; done
  python -m experiments.loadgen replay --label "live-$1-$2" --requests 300 --rho 0.8 --workers 2 --seed 0 >/dev/null
  echo "done: $cfg"
done
