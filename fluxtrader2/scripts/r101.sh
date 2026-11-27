#!/usr/bin/env bash
# R101 (PLAN §8, registered 2026-11-27): R99's frozen one-day short book read ONCE on the members' history (ft2/histbook.py).
#   ./fluxtrader2/scripts/vm.sh bgsh r101chain 'bash scripts/r101.sh'    # log: output/logs/r101chain.log (the job's name differs from the steps')
# Step 1 scores F3+F4's members with the frozen file (validity 2, exit 2 = VOID); step 2 is the read (validity, the three books, the gate).
# A step that fails stops the chain (set -e): a VOID is fixed and registered as a void before anything is run again — never relaunch as is.
# The chain's exit (done or failed) arms a poweroff 30 minutes later; kill the `sudo poweroff` wrapper first if another chain follows.
set -euo pipefail
mkdir -p output/logs
trap 'nohup bash -c "sleep 1800; sudo poweroff" > /dev/null 2>&1 &' EXIT
step() {
  local name="$1"; shift
  if [[ -e "output/logs/$name.done" ]]; then echo "$(date -u +%H:%M:%S) skip  $name (done)"; return; fi
  echo "$(date -u +%H:%M:%S) start $name: $*"
  "$@" > "output/logs/$name.log" 2>&1
  touch "output/logs/$name.done"
  echo "$(date -u +%H:%M:%S) done  $name"
}
echo "$(date -u +%H:%M:%S) model: $(md5sum ft2/r89_model.txt | cut -c1-32); cost rows: $(md5sum data/cost_daily_wide.parquet | cut -c1-32); old: $(md5sum data/cost_daily_wide_before_cy1.parquet | cut -c1-32); F5 forecast: $(md5sum output/allgbm/r89/forecast.parquet | cut -c1-32); PRE forecast: $(md5sum output/allgbm/r97/forecast.parquet | cut -c1-32); ledger lines: $(wc -l < output/backtest/confirmation_reads.csv)"
df -h --output=avail . | tail -1; free -g | sed -n 2p
step r101_score python -u -m ft2 histbook score
step r101_read python -u -m ft2 histbook read
echo "$(date -u +%H:%M:%S) R101_DONE"
