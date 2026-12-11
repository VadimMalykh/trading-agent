#!/usr/bin/env bash
# R117 (docs/PLAN.md §8, registered 2026-12-11 12:35 UTC on Vadim's "Yes, let's go with all three as recommended"; decision DW2):
# the archive quote test — R115's saved one-day short positions of 2023-05-16 → 2024-03-30 (1,204 of 1,778) with both orders RESTING
# fifteen minutes under the queue rule on every change of the best bid / ask, read ONCE as a paired difference against crossing.
#   fetch  per leg name-day (2,406) the archive's aggTrades and bookTicker zips, checksums verified, reduced to the four rules' fates and
#          to the prints and quote rows of 00:04:00 … 00:20:01 → data/r117_quotes/; the zips deleted. ≈ 39 GB of quotes + the trades.
#   read   `ft2 quotefill read`: validity (0)–(4) first — a void there comes BEFORE the ledger row and spends nothing; then it appends
#          (R117, F1+F2 — the quotes' window) to output/backtest/confirmation_reads.csv, BEFORE any d is computed, and refuses a second read.
# BEFORE the chain, by hand (README HANDOFF): the listing copied to the VM (output/ is not pushed) and ONE name-day probed end to end:
#   scp fluxtrader2/output/bookticker_audit/listing_20261211.csv <vm>:fluxtrader2/output/bookticker_audit/
#   ./fluxtrader2/scripts/vm.sh run quotefill precheck && ./fluxtrader2/scripts/vm.sh run quotefill fetch --limit 1 --workers 1
#   ./fluxtrader2/scripts/vm.sh bgsh r117c "FT2_COMMIT=$(git rev-parse --short HEAD) bash scripts/r117_chain.sh"   # log: output/logs/r117c.log
#   (launch it in the BACKGROUND: bgsh blocks until the chain exits; watch the VM's log separately, never relaunch)
# The steps are named r117_<action>, never like the bgsh job. A failed step stops the chain. The chain's exit arms a poweroff 30 min later
# (to keep the VM: kill the `sudo poweroff` wrapper BEFORE its `sleep 1800`).
set -euo pipefail
: "${FT2_COMMIT:?R117: FT2_COMMIT is not set — launch from a clean tree with the id of the commit}"
export FT2_COMMIT
export PYTHONPATH=.
mkdir -p output/logs output/quotefill/r117 data/r117_quotes
FILES="output/allbook/r115_f12/fills.parquet output/bookticker_audit/listing_20261211.csv data/cost_daily_wide.parquet"
sums() { md5sum $1 2>/dev/null | cut -c1-32 | tr '\n' ' '; }
ledger() { echo "$(wc -l < output/backtest/confirmation_reads.csv) lines, md5 $(sums output/backtest/confirmation_reads.csv)· R117 rows: $(grep -c ',R117,' output/backtest/confirmation_reads.csv || true)"; }
stored() { echo "$(find data/r117_quotes -name '*.fates.parquet' | wc -l) name-days, $(du -sh data/r117_quotes | cut -f1)"; }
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
echo "$(date -u +%H:%M:%S) files before (R115's fills, the listing, the cost rows): $(sums "$FILES")   [as registered: 5a06bddb… 2d2343ff…; cost c0f0c89c…]"
echo "$(date -u +%H:%M:%S) the ledger before: $(ledger)"
echo "$(date -u +%H:%M:%S) code: $(sums "ft2/quotefill.py ft2/queuefill.py ft2/allbook.py ft2/histmaker.py ft2/trainspan.py ft2/archive.py ft2/backtest.py")"
echo "$(date -u +%H:%M:%S) stored before: $(stored)"
step r117_precheck python -u -m ft2 quotefill precheck
step r117_fetch    python -u -m ft2 quotefill fetch --workers 4
step r117_fetch2   python -u -m ft2 quotefill fetch --workers 2      # a second pass picks up transient errors; done name-days are skipped
echo "$(date -u +%H:%M:%S) stored after the fetch: $(stored)"
step r117_read     python -u -m ft2 quotefill read
echo "$(date -u +%H:%M:%S) files after: $(sums "$FILES")"
echo "$(date -u +%H:%M:%S) the read's files: $(sums "output/quotefill/r117/validity.json output/quotefill/r117/gate.json output/quotefill/r117/positions.parquet output/quotefill/r117/legs.parquet output/quotefill/r117/read.md")"
echo "$(date -u +%H:%M:%S) R117_CHAIN_DONE"
