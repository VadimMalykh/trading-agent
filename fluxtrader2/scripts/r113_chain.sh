#!/usr/bin/env bash
# R113 (docs/PLAN.md §8, registered 2026-12-09 04:49 UTC on Vadim's "Register as recommended then handover", decision DN1): the exchange's own
# WARNING on a name — the Monitoring Tag extended to its token, or the token's spot delisting — the name's perpetual SOLD at the first 5m bar
# closing after the notice on the FROZEN ft2/notices_f14.csv's `tag` and `spot_delist` rows (73; ZECUSDT 2024-01-04 described: 72 cells), held
# 1 and 3 days against the members of the block that holds t; the gate on the 10 % TRIMMED mean over the family of two holds; the perpetual's
# own delisting described at 1 day. No fetch: the archive slice's fingerprint before and after; the md5 of the frozen lists, the member lists
# and the cost file before and after. READ ONCE: `ft2 noticeevent run` refuses a second run and a launch without the commit's id.
#   ./fluxtrader2/scripts/vm.sh bgsh r113 "FT2_COMMIT=$(git rev-parse --short HEAD) bash scripts/r113_chain.sh"   # log: output/logs/r113.log
#   (launch it in the BACKGROUND: bgsh blocks until the chain exits; watch the VM's log separately, never relaunch)
# The steps are named r113_<action>, never r113 (a step named like the bgsh job clobbers the chain log). The chain's exit arms a poweroff
# 30 min later.
set -euo pipefail
: "${FT2_COMMIT:?R113: FT2_COMMIT is not set — launch from a clean tree with the id of the commit}"
export FT2_COMMIT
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
FILES="ft2/notices_f14.csv ft2/notices_f5.csv ft2/screen_members.csv ft2/screen_members_f34.csv data/cost_daily_wide.parquet data/binance_events.parquet"
echo "$(date -u +%H:%M:%S) commit: $FT2_COMMIT"
echo "$(date -u +%H:%M:%S) md5 before: $(md5sum $FILES | cut -c1-32 | tr '\n' ' ')"
echo "$(date -u +%H:%M:%S) code: $(md5sum ft2/noticeevent.py ft2/notices.py ft2/upgevent.py ft2/krevent.py ft2/fundevent.py ft2/listing.py ft2/krlist.py ft2/horizon.py ft2/backtest.py | cut -c1-32 | tr '\n' ' ')"
step r113_fingerprint python -m ft2 noticeevent fingerprint
step r113_run         python -m ft2 noticeevent run
step r113_check       python -m ft2 noticeevent check
echo "$(date -u +%H:%M:%S) md5 after:  $(md5sum $FILES | cut -c1-32 | tr '\n' ' ')"
echo "$(date -u +%H:%M:%S) R113_CHAIN_DONE"
