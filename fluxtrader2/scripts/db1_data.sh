#!/usr/bin/env bash
# Decision DB1 (2026-11-27), step (i): the Data line for the THIRD SIXTY (the screener's ranks 121–180; ft2/screen_third60_*.csv, F5's
# PERPETUAL rows), the features-only cover of the three lists, the cost rows by `costwide` with the frozen CY1 coefficients, and the
# cost count. No label, no forecast, no IC anywhere in this chain (ft2/third60data.py — next60data's functions on the third lists).
#   ./fluxtrader2/scripts/vm.sh bgsh db1line 'bash scripts/db1_data.sh'      # log: output/logs/db1line.log (the job's name differs from the steps')
# The chain's exit (done or failed) arms a poweroff 30 minutes later; kill the `sudo poweroff` wrapper first if another chain follows.
set -euo pipefail
mkdir -p output/logs
trap 'nohup bash -c "sleep 1800; sudo poweroff" > /dev/null 2>&1 &' EXIT
step() {
  local name="$1"; shift
  if [[ -e "output/logs/$name.done" ]]; then echo "$(date -u +%H:%M:%S) skip  $name (done)"; return; fi
  local cmd="$*"
  echo "$(date -u +%H:%M:%S) start $name: ${cmd:0:160}"
  "$@" > "output/logs/$name.log" 2>&1
  touch "output/logs/$name.done"
  echo "$(date -u +%H:%M:%S) done  $name"
}
FILES="data/candles_5m_archive.parquet data/funding_archive.parquet data/metrics.parquet data/perp_mix_1h.parquet data/cost_daily_wide.parquet"
echo "$(date -u +%H:%M:%S) lists: $(md5sum ft2/screen_third60_pre.csv ft2/screen_third60_f34.csv ft2/screen_third60_f5.csv ft2/screen_third60_f5_coins.csv | cut -c1-32 | tr '\n' ' ')"
echo "$(date -u +%H:%M:%S) md5 before: $(md5sum $FILES | cut -c1-32 | tr '\n' ' ')"
df -h --output=avail . | tail -1
step t60_plan    python -u -m ft2 third60data plan
step t60_klines  python -u -m ft2 third60data klines
step t60_funding python -u -m ft2 third60data funding
step t60_metrics python -u -m ft2 third60data metrics
step t60_mix     python -u -m ft2 third60data mix
echo "$(date -u +%H:%M:%S) md5 after:  $(md5sum $FILES | cut -c1-32 | tr '\n' ' ')"
df -h --output=avail . | tail -1
step t60_cover_pre python -u -m ft2 third60data cover --seg pre
step t60_cover_f5  python -u -m ft2 third60data cover --seg f5
step t60_cover_f34 python -u -m ft2 third60data cover --seg f34
# the cost rows: `costwide` writes its parquet whole for the names given — its rows are set aside and the file put back at once, then
# merged into the table it replaced (overlapping rows identical or VOID; on a VOID the cost file stays the before-copy's)
NAMES=$(python -c 'from ft2 import third60data as t; print(" ".join(t.names()))')
echo "$(date -u +%H:%M:%S) cost names: $(echo $NAMES | wc -w); cost file before: $(md5sum data/cost_daily_wide.parquet | cut -c1-32)"
cp -n data/cost_daily_wide.parquet data/cost_daily_wide_before_db1.parquet || true
costwide_aside() {
  local rc=0
  python -u -m ft2 costwide --symbols $NAMES --start 2021-12-01 || rc=$?
  if [[ $rc -eq 0 ]]; then mv data/cost_daily_wide.parquet data/cost_daily_wide_db1_new.parquet; fi
  cp data/cost_daily_wide_before_db1.parquet data/cost_daily_wide.parquet
  return $rc
}
step t60_costwide costwide_aside
step t60_costmerge python scripts/costwide_merge.py data/cost_daily_wide_before_db1.parquet data/cost_daily_wide_db1_new.parquet data/cost_daily_wide.parquet
echo "$(date -u +%H:%M:%S) cost file after: $(md5sum data/cost_daily_wide.parquet | cut -c1-32)"
step t60_costcount python -u -m ft2 third60data costcount
echo "$(date -u +%H:%M:%S) DB1_DATA_DONE"
