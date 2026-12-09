#!/usr/bin/env bash
# Decision DP1 (docs/PLAN.md P8, decided 2026-12-09 on Vadim's "DP1"): R113 / THE RE-EXECUTION `live` (PLAN §3's rule; §8 "R113 — the
# re-execution `live`", written before this chain and before its code). The seven rows of the frozen ft2/notices_f14.csv whose contract did
# not trade in the 24 hours before the notice are NAMED OUT of the gate's cells (72 → 65: tag 36, spot delisting 29); everything else is
# R113 as registered, into output/listing/r113_live/ — the first read's folder and the void output/listing/r113_funding/ untouched.
# No fetch. Validity (9) before the market is loaded (the activity count's dead rows exactly the seven), validity (8) on the 65 (the
# settlements; the own label changed against the first read only where funding was gained). The market ends at F4's end: nothing of F5.
# The slice holds F5's months and the cost file the F5 names' rows since the first read — the fingerprint file is NOT the first read's.
# ONCE: `ft2 noticeevent run --tag live` refuses a second run and a launch without the commit's id.
#   ./fluxtrader2/scripts/vm.sh bgsh dpchain "FT2_COMMIT=$(git rev-parse --short HEAD) bash scripts/dp_chain.sh"   # log: output/logs/dpchain.log
#   (launch it in the BACKGROUND: bgsh blocks until the chain exits; watch the VM's log separately, never relaunch)
# The steps are named r113l_<action>, never like the bgsh job. A failed step stops the chain. The chain's exit arms a poweroff 30 min later.
set -euo pipefail
: "${FT2_COMMIT:?decision DP1: FT2_COMMIT is not set — launch from a clean tree with the id of the commit}"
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
LISTS="ft2/notices_f14.csv ft2/notices_f5.csv ft2/screen_members.csv ft2/screen_members_f34.csv data/binance_events.parquet"
TABLES="data/candles_5m_archive.parquet data/funding_archive.parquet data/cost_daily_wide.parquet data/funding_archive_before_do.parquet"
FIRST="output/listing/r113/holds.csv output/listing/r113/events.csv output/listing/r113/noticeevent.md output/listing/r113/validity.json output/listing/r113_funding/validity.json"
sums() { md5sum $1 2>/dev/null | cut -c1-32 | tr '\n' ' '; }
echo "$(date -u +%H:%M:%S) commit: $FT2_COMMIT"
echo "$(date -u +%H:%M:%S) lists before:  $(sums "$LISTS")"
echo "$(date -u +%H:%M:%S) tables before (bars, funding, cost, the funding as the first read had it): $(sums "$TABLES")   [after decision DO's Data line: f4a9ef2c… 63d1f249… c0f0c89c… b9dcf585…]"
echo "$(date -u +%H:%M:%S) the first read and the void before: $(sums "$FIRST")"
echo "$(date -u +%H:%M:%S) code: $(sums "ft2/noticeevent.py ft2/notices.py ft2/upgevent.py ft2/krevent.py ft2/fundevent.py ft2/listing.py ft2/krlist.py ft2/horizon.py ft2/backtest.py")"
step r113l_fingerprint python -m ft2 noticeevent fingerprint --tag live
if cmp -s output/listing/r113_fingerprint_before.csv output/listing/r113_live_fingerprint_before.csv; then
  echo "$(date -u +%H:%M:%S) the archive slice's fingerprint is the first read's, byte for byte"
else
  echo "$(date -u +%H:%M:%S) the archive slice's fingerprint is NOT the first read's byte for byte (F5's months came in with decision DO's Data line, as written before the run) — validity (8) decides whether a bar of a cell moved"
fi
step r113l_run   python -m ft2 noticeevent run --tag live
step r113l_check python -m ft2 noticeevent check --tag live
echo "$(date -u +%H:%M:%S) lists after:   $(sums "$LISTS")"
echo "$(date -u +%H:%M:%S) tables after:  $(sums "$TABLES")"
echo "$(date -u +%H:%M:%S) the first read and the void after:  $(sums "$FIRST")"
echo "$(date -u +%H:%M:%S) DP_CHAIN_DONE"
