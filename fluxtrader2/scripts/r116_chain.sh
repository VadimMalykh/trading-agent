#!/usr/bin/env bash
# R116 (docs/PLAN.md §8, registered 2026-12-11 12:35 UTC on Vadim's "Yes, let's go with all three as recommended"; decision DW1):
# an order resting 2 % from the last 5-minute close on F1+F2's members — a BUY under it, a SELL above it — filled only by a strict
# trade-through of the bar, closed as a taker at the next bar's close, the exit's cost leg doubled. One word a side. No fetch, no build.
# READ ONCE: `ft2 deepbid read` runs validity (1)–(4) first (the count's fills reproduced exactly, the registered fills counted, the
# exits inside the span, a cost leg for every fill) — a void there comes BEFORE the ledger rows and spends nothing; then it appends
# (R116-buy, F1+F2) and (R116-sell, F1+F2) to output/backtest/confirmation_reads.csv, BEFORE any price after a fill is read, and refuses
# a second read; a void after the rows leaves them standing.
#   ./fluxtrader2/scripts/vm.sh bgsh r116c "FT2_COMMIT=$(git rev-parse --short HEAD) bash scripts/r116_chain.sh"   # log: output/logs/r116c.log
#   (launch it in the BACKGROUND: bgsh blocks until the chain exits; watch the VM's log separately, never relaunch)
# The step is named r116_read, never like the bgsh job. A failed step stops the chain. The chain's exit arms a poweroff 30 min later.
set -euo pipefail
: "${FT2_COMMIT:?R116: FT2_COMMIT is not set — launch from a clean tree with the id of the commit}"
export FT2_COMMIT
export PYTHONPATH=.
mkdir -p output/logs output/deepbid
LISTS="ft2/screen_members.csv"
TABLES="data/candles_5m_archive.parquet data/candles_5m.parquet data/funding_archive.parquet data/cost_daily_wide.parquet output/deepbid/audit.json"
sums() { md5sum $1 2>/dev/null | cut -c1-32 | tr '\n' ' '; }
ledger() { echo "$(wc -l < output/backtest/confirmation_reads.csv) lines, md5 $(sums output/backtest/confirmation_reads.csv)· R116 rows: $(grep -c ',R116-' output/backtest/confirmation_reads.csv || true)"; }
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
echo "$(date -u +%H:%M:%S) the list before (F1+F2's): $(sums "$LISTS")   [as registered: 0e55255d…]"
echo "$(date -u +%H:%M:%S) tables before (the archive's bars, the collector's, funding, cost, the count): $(sums "$TABLES")   [the count d32d82c2…]"
echo "$(date -u +%H:%M:%S) the ledger before: $(ledger)"
echo "$(date -u +%H:%M:%S) code: $(sums "ft2/deepbid.py ft2/cb_ext.py ft2/backtest.py ft2/ceiling.py ft2/audit.py ft2/cost.py ft2/data.py ft2/folds.py ft2/universe.py")"
step r116_read python -m ft2 deepbid read
echo "$(date -u +%H:%M:%S) the list after:  $(sums "$LISTS")"
echo "$(date -u +%H:%M:%S) tables after: $(sums "$TABLES")"
echo "$(date -u +%H:%M:%S) the read's files: $(sums "output/deepbid/r116/validity.json output/deepbid/r116/positions.parquet output/deepbid/r116/read.json")"
echo "$(date -u +%H:%M:%S) R116_CHAIN_DONE"
