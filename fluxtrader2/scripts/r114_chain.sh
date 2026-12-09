#!/usr/bin/env bash
# R114 (docs/PLAN.md §8, registered 2026-12-09 14:46 UTC on Vadim's "register R114", decision DO2): the confirmation read of R113's candidate
# on the FROZEN ft2/notices_f5.csv — the perpetual SOLD at the first 5m bar closing after the Monitoring Tag or the spot-delisting notice of
# its token, held THREE DAYS against the coin members of the F5 block that holds t. 80 tag and spot-delisting rows, seven named out (five
# dead at the notice, two before F5's first coin-member block): 73 cells. Gate (A) on the 10 % trimmed mean of the 3-day hold; money
# sentence (B) the sold unit with every cell in and a stop at 2.0 x the entry price. No fetch: the archive slice's fingerprint before and
# after; the md5 of the lists, the member files, the three tables and the ledger before and after.
# READ ONCE: `ft2 noticeevent confirm` appends (R114, F5) to output/backtest/confirmation_reads.csv BEFORE the market is loaded and refuses a second
# read; a void of the list or of the activity count comes before that row and spends nothing.
#   ./fluxtrader2/scripts/vm.sh bgsh r114chain "FT2_COMMIT=$(git rev-parse --short HEAD) bash scripts/r114_chain.sh"   # log: output/logs/r114chain.log
#   (launch it in the BACKGROUND: bgsh blocks until the chain exits; watch the VM's log separately, never relaunch)
# The steps are named r114_<action>, never like the bgsh job. A failed step stops the chain. The chain's exit arms a poweroff 30 min later.
set -euo pipefail
: "${FT2_COMMIT:?R114: FT2_COMMIT is not set — launch from a clean tree with the id of the commit}"
export FT2_COMMIT
export PYTHONPATH=.
mkdir -p output/logs output/listing
trap 'nohup bash -c "sleep 1800; sudo poweroff" > /dev/null 2>&1 &' EXIT
step() {
  local name="$1"; shift
  if [[ -e "output/logs/$name.done" ]]; then echo "$(date -u +%H:%M:%S) skip  $name (done)"; return; fi
  echo "$(date -u +%H:%M:%S) start $name: $*"
  "$@" > "output/logs/$name.log" 2>&1
  touch "output/logs/$name.done"
  echo "$(date -u +%H:%M:%S) done  $name"
}
LISTS="ft2/notices_f14.csv ft2/notices_f5.csv ft2/screen_members_f5.csv ft2/screen_members_f5_coins.csv data/binance_events.parquet"
TABLES="data/candles_5m_archive.parquet data/funding_archive.parquet data/cost_daily_wide.parquet"
sums() { md5sum $1 2>/dev/null | cut -c1-32 | tr '\n' ' '; }
ledger() { echo "$(wc -l < output/backtest/confirmation_reads.csv) lines, md5 $(sums output/backtest/confirmation_reads.csv)· R114 rows: $(grep -c ',R114,' output/backtest/confirmation_reads.csv || true)"; }
echo "$(date -u +%H:%M:%S) commit: $FT2_COMMIT"
echo "$(date -u +%H:%M:%S) lists before:  $(sums "$LISTS")   [the F5 list as registered: 9e95005206ab9e55360ed8ea44400c2d]"
echo "$(date -u +%H:%M:%S) tables before (bars, funding, cost): $(sums "$TABLES")   [after decision DO's Data line: f4a9ef2c… 63d1f249… c0f0c89c…]"
echo "$(date -u +%H:%M:%S) the ledger before: $(ledger)"
echo "$(date -u +%H:%M:%S) code: $(sums "ft2/noticeevent.py ft2/notices.py ft2/upgevent.py ft2/krevent.py ft2/fundevent.py ft2/listing.py ft2/krlist.py ft2/horizon.py ft2/backtest.py ft2/universe.py")"
step r114_fingerprint python -m ft2 noticeevent fingerprint --name r114
step r114_confirm     python -m ft2 noticeevent confirm
step r114_check       python -m ft2 noticeevent check --name r114
echo "$(date -u +%H:%M:%S) lists after:   $(sums "$LISTS")"
echo "$(date -u +%H:%M:%S) tables after:  $(sums "$TABLES")"
echo "$(date -u +%H:%M:%S) the ledger after:  $(ledger)"
echo "$(date -u +%H:%M:%S) R114_CHAIN_DONE"
