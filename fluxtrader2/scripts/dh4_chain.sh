#!/usr/bin/env bash
# DH4 (docs/PLAN.md P8, "DH4 — the hedge a book can buy: the measurement's SPEC", 2026-12-09; decision DT "DT1"): per UTC day of the one-day
# book's four historical samples the statistic's basket against BTC, BTC + ETH, the twelve and the day's sixty — drift, tracking sd, funding,
# a round trip's cost. MARKET SERIES ONLY: no forecast, no position, no saved fill; no gate, no ledger row; nothing at or after 2026-09-15.
# ONE run: `ft2 hedgebuy run` refuses a second while output/hedgebuy/dh4/read.md stands. The md5 of the lists and the tables before and after.
#   ./fluxtrader2/scripts/vm.sh bgsh dh4chain "bash scripts/dh4_chain.sh"     # log: output/logs/dh4chain.log
#   (launch it in the BACKGROUND: bgsh blocks until the chain exits; watch the VM's log separately, never relaunch)
# The step is named dh4_run, never like the bgsh job. A failed step stops the chain. The chain's exit arms a poweroff 30 min later.
set -euo pipefail
export PYTHONPATH=.
mkdir -p output/logs output/hedgebuy
LISTS="ft2/screen_members_pre.csv ft2/screen_members.csv ft2/screen_members_f34.csv ft2/screen_members_f5_coins.csv"
TABLES="data/candles_5m.parquet data/candles_5m_archive.parquet data/funding_archive.parquet data/cost_daily.parquet data/cost_daily_pre.parquet data/cost_daily_wide.parquet"
sums() { md5sum $1 2>/dev/null | cut -c1-32 | tr '\n' ' '; }
ledger() { echo "$(wc -l < output/backtest/confirmation_reads.csv) lines, md5 $(sums output/backtest/confirmation_reads.csv)"; }
trap 'echo "$(date -u +%H:%M:%S) the ledger at the chain'"'"'s exit (DH4 writes no row): $(ledger)"; nohup bash -c "sleep 1800; sudo poweroff" > /dev/null 2>&1 &' EXIT
step() {
  local name="$1"; shift
  if [[ -e "output/logs/$name.done" ]]; then echo "$(date -u +%H:%M:%S) skip  $name (done)"; return; fi
  echo "$(date -u +%H:%M:%S) start $name: $*"
  "$@" > "output/logs/$name.log" 2>&1
  touch "output/logs/$name.done"
  echo "$(date -u +%H:%M:%S) done  $name"
}
echo "$(date -u +%H:%M:%S) commit: ${FT2_COMMIT:-not given}"
echo "$(date -u +%H:%M:%S) lists before (PRE, F1+F2, F3+F4, F5's coins): $(sums "$LISTS")   [as registered: 901782ce… 0e55255d… 9625d74d… 816f8ab9…]"
echo "$(date -u +%H:%M:%S) tables before (the twelve's bars, the archive's, funding, the three cost files): $(sums "$TABLES")"
echo "$(date -u +%H:%M:%S) the ledger before: $(ledger)"
echo "$(date -u +%H:%M:%S) code: $(sums "ft2/hedgebuy.py ft2/ceiling.py ft2/histbook.py ft2/trainspan.py ft2/folds.py ft2/cost.py")"
step dh4_run python -m ft2 hedgebuy run
echo "$(date -u +%H:%M:%S) lists after:  $(sums "$LISTS")"
echo "$(date -u +%H:%M:%S) tables after: $(sums "$TABLES")"
echo "$(date -u +%H:%M:%S) the files: $(sums "output/hedgebuy/dh4/read.md output/hedgebuy/dh4/by_sample.csv output/hedgebuy/dh4/by_year.csv output/hedgebuy/dh4/all_days.csv output/hedgebuy/dh4/days.parquet output/hedgebuy/dh4/validity.json")"
echo "$(date -u +%H:%M:%S) DH4_CHAIN_DONE"
