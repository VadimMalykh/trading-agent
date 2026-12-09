#!/usr/bin/env bash
# R115 (docs/PLAN.md §8, registered 2026-12-09 17:12 UTC on Vadim's "handover/push. R115 in the next session" and his "yes go"; decision DR1):
# R99's frozen ONE-DAY short book read ONCE on the TRAINING SPAN (F1+F2's members) through ONE file of the frozen recipe fitted on the
# PRE-HISTORY ALONE — R105's walk step W1 of B0 fitted again on R105's cached builds and checked identical to its saved forecast — a taker on
# the rebuilt cost rows, pooled with R101's three samples as its gate.json printed them. No fetch, no build: the md5 of the lists, the cached
# builds, the saved W1 forecast, the tables, R101's gate and the ledger before and after.
# READ ONCE: `ft2 trainspan read` runs validity (0)–(3) first (the lists, the builds' reports, the fit and its identity, the days) — a void
# there comes BEFORE the ledger row and spends nothing; then it appends (R115, F1+F2) to output/backtest/confirmation_reads.csv, BEFORE the
# market is loaded, and refuses a second read; a void after the row leaves it standing.
#   ./fluxtrader2/scripts/vm.sh bgsh r115chain "FT2_COMMIT=$(git rev-parse --short HEAD) bash scripts/r115_chain.sh"   # log: output/logs/r115chain.log
#   (launch it in the BACKGROUND: bgsh blocks until the chain exits; watch the VM's log separately, never relaunch)
# The steps are named r115_<action>, never like the bgsh job. A failed step stops the chain. The chain's exit arms a poweroff 30 min later.
set -euo pipefail
: "${FT2_COMMIT:?R115: FT2_COMMIT is not set — launch from a clean tree with the id of the commit}"
export FT2_COMMIT
export PYTHONPATH=.
mkdir -p output/logs output/trainspan
LISTS="ft2/screen_members.csv ft2/screen_members_pre.csv"
BUILDS="output/refit/r105/cache/pre.npz output/refit/r105/cache/f12.npz output/refit/r105/cache/pre.json output/refit/r105/cache/f12.json output/refit/r105/fc/pre1_s20_s30_r87_big0_n0_W1.npy"
TABLES="data/candles_5m_archive.parquet data/funding_archive.parquet data/cost_daily_wide.parquet output/histbook/r101/gate.json"
sums() { md5sum $1 2>/dev/null | cut -c1-32 | tr '\n' ' '; }
ledger() { echo "$(wc -l < output/backtest/confirmation_reads.csv) lines, md5 $(sums output/backtest/confirmation_reads.csv)· R115 rows: $(grep -c ',R115,' output/backtest/confirmation_reads.csv || true)"; }
trap 'echo "$(date -u +%H:%M:%S) the ledger at the chain'"'"'s exit: $(ledger)"; nohup bash -c "sleep 1800; sudo poweroff" > /dev/null 2>&1 &' EXIT
step() {
  local name="$1"; shift
  if [[ -e "output/logs/$name.done" ]]; then echo "$(date -u +%H:%M:%S) skip  $name (done)"; return; fi
  echo "$(date -u +%H:%M:%S) start $name: $*"
  "$@" > "output/logs/$name.log" 2>&1
  touch "output/logs/$name.done"
  echo "$(date -u +%H:%M:%S) done  $name"
}
echo "$(date -u +%H:%M:%S) commit: $FT2_COMMIT"
echo "$(date -u +%H:%M:%S) lists before (F1+F2's, the pre-history's):  $(sums "$LISTS")   [as registered: 0e55255d… 901782ce…]"
echo "$(date -u +%H:%M:%S) builds before (pre.npz, f12.npz, their reports, R105's W1 forecast): $(sums "$BUILDS")"
echo "$(date -u +%H:%M:%S) tables before (bars, funding, cost, R101's gate): $(sums "$TABLES")   [cost c0f0c89c…, the gate d9f39e04…]"
echo "$(date -u +%H:%M:%S) the ledger before: $(ledger)"
echo "$(date -u +%H:%M:%S) code: $(sums "ft2/trainspan.py ft2/allbook.py ft2/refitdev.py ft2/allgbm.py ft2/histbook.py ft2/backtest.py ft2/cycost.py ft2/squeeze.py ft2/folds.py ft2/universe.py")"
step r115_read python -m ft2 trainspan read
echo "$(date -u +%H:%M:%S) lists after:   $(sums "$LISTS")"
echo "$(date -u +%H:%M:%S) builds after:  $(sums "$BUILDS")"
echo "$(date -u +%H:%M:%S) tables after:  $(sums "$TABLES")"
echo "$(date -u +%H:%M:%S) the read's files: $(sums "output/trainspan/r115/model.txt output/trainspan/r115/forecast.parquet output/trainspan/r115/gate.json output/allbook/r115_f12/fills.parquet")"
echo "$(date -u +%H:%M:%S) R115_CHAIN_DONE"
