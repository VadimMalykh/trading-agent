#!/usr/bin/env bash
# Decision DA2 (PLAN P8, 2026-11-26): the wide names' measured taker leg in the 00:00–00:10 UTC window against the same name-day's
# median book (ft2/dacost.py) — CX1's sample and files as they stand, nothing fetched, no label.
#   ./fluxtrader2/scripts/vm.sh bgsh da2chain 'bash scripts/da2.sh'      # log: output/logs/da2chain.log (the job's name differs from the step's)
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
echo "$(date -u +%H:%M:%S) sample: $(md5sum ft2/cx1_sample.csv | cut -c1-32); cost rows: $(md5sum data/cost_daily_wide.parquet | cut -c1-32); CY1 cells: $(md5sum output/cycost/cells.parquet | cut -c1-32); k: $(md5sum output/cxcost/validity.csv | cut -c1-32)"
df -h --output=avail . | tail -1; free -g | sed -n 2p
step da2_measure python -u -m ft2 dacost measure
echo "$(date -u +%H:%M:%S) DA2_DONE"
