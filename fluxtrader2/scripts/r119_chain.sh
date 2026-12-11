#!/usr/bin/env bash
# R119 (docs/PLAN.md §8, registered 2026-12-11 19:20 UTC on Vadim's "Register as drafted (Recommended)"; decision DX1): R116's BUY order —
# 2 % under each member's last 5-minute close, filled only by a strict trade-through — on F3+F4's members (216 names, 2024-09-03 →
# 2026-01-01), ONE position a name, sold as a taker at the close of the twelfth bar after the fill. ONE sentence, one word. No fetch.
# READ ONCE: `ft2 deepbid confirm` runs validity (0)–(6) first — (1) R116's 17,743 saved BUY fills reproduced on F1+F2's panel (fills
# only), (2) F3+F4's panel as prechecked, (3) the fills counted, (4) the exits, void cells and volume-less bars, (5) a cost leg for
# every fill, (6) funding known — a void there comes BEFORE the ledger row and spends nothing; then it appends (R119, F3+F4) to
# output/backtest/confirmation_reads.csv, BEFORE any exit price is read, and refuses a second read; a void after the row leaves it.
#   ./fluxtrader2/scripts/vm.sh bgsh r119c "FT2_COMMIT=$(git rev-parse --short HEAD) bash scripts/r119_chain.sh"   # log: output/logs/r119c.log
#   (launch it in the BACKGROUND: bgsh blocks until the chain exits; watch the VM's log separately, never relaunch)
# The step is named r119_confirm, never like the bgsh job. A failed step stops the chain. The chain's exit arms a poweroff 30 min later
# (to keep the VM: kill the `sudo poweroff` wrapper BEFORE its `sleep 1800`).
set -euo pipefail
: "${FT2_COMMIT:?R119: FT2_COMMIT is not set — launch from a clean tree with the id of the commit}"
export FT2_COMMIT
export PYTHONPATH=.
mkdir -p output/logs output/deepbid/r119
LISTS="ft2/screen_members_f34.csv ft2/screen_members.csv"
TABLES="data/candles_5m_archive.parquet data/candles_5m.parquet data/funding_archive.parquet data/cost_daily_wide.parquet output/deepbid/r116/positions.parquet"
sums() { md5sum $1 2>/dev/null | cut -c1-32 | tr '\n' ' '; }
ledger() { echo "$(wc -l < output/backtest/confirmation_reads.csv) lines, md5 $(sums output/backtest/confirmation_reads.csv)· R119 rows: $(grep -c ',R119,' output/backtest/confirmation_reads.csv || true)"; }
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
echo "$(date -u +%H:%M:%S) the lists before (F3+F4's, F1+F2's): $(sums "$LISTS")   [as registered: 9625d74d… ; 0e55255d…]"
echo "$(date -u +%H:%M:%S) tables before (the archive's bars, the collector's, funding, cost, R116's saved fills): $(sums "$TABLES")   [cost c0f0c89c… ; R116's fills e8d95c33…]"
echo "$(date -u +%H:%M:%S) the ledger before: $(ledger)"
echo "$(date -u +%H:%M:%S) code: $(sums "ft2/deepbid.py ft2/cb_ext.py ft2/backtest.py ft2/ceiling.py ft2/audit.py ft2/cost.py ft2/data.py ft2/folds.py ft2/universe.py")"
step r119_confirm python -u -m ft2 deepbid confirm
echo "$(date -u +%H:%M:%S) the lists after:  $(sums "$LISTS")"
echo "$(date -u +%H:%M:%S) tables after: $(sums "$TABLES")"
echo "$(date -u +%H:%M:%S) the read's files: $(sums "output/deepbid/r119/validity.json output/deepbid/r119/positions.parquet output/deepbid/r119/read.json")"
echo "$(date -u +%H:%M:%S) R119_CHAIN_DONE"
