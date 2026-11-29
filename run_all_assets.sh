#!/usr/bin/env bash
# Full replication on all markets (confirmatory seeds 3, 4, 5). Forecasts are cached, so the script
# can be interrupted and restarted. Set PY to the Python interpreter (default: python).
#   bash run_all_assets.sh                       # all assets
#   ASSETS="EURUSD" bash run_all_assets.sh       # one asset
set -eo pipefail
PY=${PY:-python}
export PYTHONUNBUFFERED=1
ASSETS=${ASSETS:-"EURUSD USDJPY EURGBP GBPUSD"}
mkdir -p results/logs
for A in $ASSETS; do
  $PY run_main.py      --asset $A --seeds 3 4 5                 2>&1 | tee results/logs/${A}_main.log
  $PY run_extended.py  --asset $A --seeds 3 4 5 --no-ablation   2>&1 | tee results/logs/${A}_extended_noabl.log
  $PY run_benchmarks.py --asset $A --seeds 3 4 5                2>&1 | tee results/logs/${A}_benchmarks.log
done
for A in $ASSETS; do      # router ablation (single seed) last: it is not needed for H1-H3
  $PY run_extended.py  --asset $A --seeds 3 4 5                 2>&1 | tee results/logs/${A}_extended.log
done
$PY make_summary.py 2>&1 | tee results/logs/summary.log
