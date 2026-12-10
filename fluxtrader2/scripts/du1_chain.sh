#!/usr/bin/env bash
# DU1 (docs/PLAN.md P8, "DU1 — SPEC", 2026-12-10; decision DU, Vadim's "DU1" — the word carries the amendment the SPEC names): (i) the split
# of the basket's names outside the day's block by the sample's own list (NOT YET a member / PAST), market series only; (ii) the ONE
# re-pricing of the hedge leg of the SAVED positions (R101's three samples, R115's F1+F2) with the other coins of the decision day's own
# block. No gate, no word, no ledger row; nothing at or after 2026-09-15; nothing of F6. Validity first: DH4's days and the saved basket,
# gross and gate rows reproduced, or nothing is printed.
# ONE run: `ft2 hedgebuy du1` refuses a second while output/hedgebuy/du1/read.md stands. The md5 of the lists, tables and fills before and after.
#   ./fluxtrader2/scripts/vm.sh bgsh du1chain "FT2_COMMIT=<commit> bash scripts/du1_chain.sh"     # log: output/logs/du1chain.log
#   (launch it in the BACKGROUND: bgsh blocks until the chain exits; watch the VM's log separately, never relaunch)
# The step is named du1_run, never like the bgsh job. A failed step stops the chain. The chain's exit arms a poweroff 30 min later.
set -euo pipefail
export PYTHONPATH=.
mkdir -p output/logs output/hedgebuy
LISTS="ft2/screen_members_pre.csv ft2/screen_members.csv ft2/screen_members_f34.csv ft2/screen_members_f5_coins.csv"
TABLES="data/candles_5m.parquet data/candles_5m_archive.parquet"
FILLS="output/allbook/r101_pre/fills.parquet output/allbook/r115_f12/fills.parquet output/allbook/r101_f34/fills.parquet output/allbook/r101_f5/fills.parquet"
GATES="output/allbook/r101_pre/gate.json output/allbook/r115_f12/gate.json output/allbook/r101_f34/gate.json output/allbook/r101_f5/gate.json output/histbook/r101/gate.json output/trainspan/r115/gate.json"
DH4="output/hedgebuy/dh4/read.md output/hedgebuy/dh4/days.parquet"
OUT="output/hedgebuy/du1/read.md output/hedgebuy/du1/reprice.csv output/hedgebuy/du1/reprice_positions.parquet output/hedgebuy/du1/split_by_sample.csv output/hedgebuy/du1/split_by_year.csv output/hedgebuy/du1/split_all.csv output/hedgebuy/du1/split_days.parquet output/hedgebuy/du1/validity.json"
sums() { md5sum $1 2>/dev/null | cut -c1-32 | tr '\n' ' '; }
ledger() { echo "$(wc -l < output/backtest/confirmation_reads.csv) lines, md5 $(sums output/backtest/confirmation_reads.csv)"; }
trap 'echo "$(date -u +%H:%M:%S) the ledger at the chain'"'"'s exit (DU1 writes no row): $(ledger)"; nohup bash -c "sleep 1800; sudo poweroff" > /dev/null 2>&1 &' EXIT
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
echo "$(date -u +%H:%M:%S) tables before (the twelve's bars, the archive's): $(sums "$TABLES")"
echo "$(date -u +%H:%M:%S) saved fills before (PRE, F1+F2, F3+F4, F5): $(sums "$FILLS")   [pinned: be9a0d51… 5a06bddb… 3b7ce744… 790ec0a9…]"
echo "$(date -u +%H:%M:%S) saved gates before: $(sums "$GATES")"
echo "$(date -u +%H:%M:%S) DH4's files before: $(sums "$DH4")"
echo "$(date -u +%H:%M:%S) the ledger before: $(ledger)"
echo "$(date -u +%H:%M:%S) code: $(sums "ft2/hedgebuy.py ft2/allbook.py ft2/backtest.py ft2/ceiling.py ft2/histbook.py ft2/trainspan.py ft2/folds.py")"
step du1_run python -m ft2 hedgebuy du1
echo "$(date -u +%H:%M:%S) lists after:  $(sums "$LISTS")"
echo "$(date -u +%H:%M:%S) tables after: $(sums "$TABLES")"
echo "$(date -u +%H:%M:%S) saved fills after: $(sums "$FILLS")"
echo "$(date -u +%H:%M:%S) saved gates after: $(sums "$GATES")"
echo "$(date -u +%H:%M:%S) DH4's files after: $(sums "$DH4")"
echo "$(date -u +%H:%M:%S) the files: $(sums "$OUT")"
echo "$(date -u +%H:%M:%S) DU1_CHAIN_DONE"
