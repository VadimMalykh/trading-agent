#!/usr/bin/env bash
# Decision DO (docs/PLAN.md P8, decided 2026-12-09 on Vadim's "Go as recommended, then handover" = DO2 + DO-f), three phases in this order:
#   1. THE FUNDING, label-free — the monthly fundingRate files of every frozen notice row's window (both lists) fetched and the settlements
#      `funding_archive` lacks added (every old row kept to the digit; nothing stamped at or after F5's end); the settlements per row counted
#      before and after. The table as R113's first read had it is kept beside (data/funding_archive_before_do.parquet).
#   2. R113 / THE RE-EXECUTION `funding` (PLAN §3's rule; §8 "R113 — the re-execution `funding`", written before this chain) — the read made
#      again exactly as registered into output/listing/r113_funding/ BEFORE anything else of the data moves: the bars and the cost file are
#      the first read's (the fingerprint files compared, the cost file's md5 printed), the funding table alone has gained rows. Once.
#   3. F5's DATA LINE for R114's draft, label-free — the F5 notice rows' missing monthly 5m klines fetched and the slice re-ingested under
#      krlist's fingerprint (a hole filled inside a name's old extent is decided by the row check), `costwide --symbols` for the F5 list's
#      names from 2025-12-20 merged into the cost file (every old row kept, the overlap identical), the settlements counted again, the audit.
#      No bar after an F5 notice is joined to a label; no price of an F5 row is read; the frozen lists are not touched.
#   ./fluxtrader2/scripts/vm.sh bgsh dochain "FT2_COMMIT=$(git rev-parse --short HEAD) bash scripts/do_chain.sh"   # log: output/logs/dochain.log
#   (launch it in the BACKGROUND: bgsh blocks until the chain exits; watch the VM's log separately, never relaunch)
# The steps are named dofund_* / r113f_* / dof5_*, never like the bgsh job. A failed step stops the chain (phase 3 does not run after a
# void of phase 2). The chain's exit arms a poweroff 30 min later.
set -euo pipefail
: "${FT2_COMMIT:?decision DO: FT2_COMMIT is not set — launch from a clean tree with the id of the commit}"
export FT2_COMMIT
export PYTHONPATH=.
mkdir -p output/logs output/listing output/notices
trap 'nohup bash -c "sleep 1800; sudo poweroff" > /dev/null 2>&1 &' EXIT
step() {
  local name="$1"; shift
  if [[ -e "output/logs/$name.done" ]]; then echo "$(date -u +%H:%M:%S) skip  $name (done)"; return; fi
  local cmd="$*"
  echo "$(date -u +%H:%M:%S) start $name: ${cmd:0:200}"
  "$@" > "output/logs/$name.log" 2>&1
  touch "output/logs/$name.done"
  echo "$(date -u +%H:%M:%S) done  $name"
}
LISTS="ft2/notices_f14.csv ft2/notices_f5.csv ft2/screen_members.csv ft2/screen_members_f34.csv ft2/screen_members_f5.csv ft2/screen_members_f5_coins.csv data/binance_events.parquet"
TABLES="data/candles_5m_archive.parquet data/funding_archive.parquet data/cost_daily_wide.parquet"
sums() { md5sum $1 2>/dev/null | cut -c1-32 | tr '\n' ' '; }
echo "$(date -u +%H:%M:%S) commit: $FT2_COMMIT"
echo "$(date -u +%H:%M:%S) lists before:  $(sums "$LISTS")"
echo "$(date -u +%H:%M:%S) tables before (bars, funding, cost): $(sums "$TABLES")   [the cost file at R113's first read: af948d10f6ef409c40832cd46a42e2dc]"
echo "$(date -u +%H:%M:%S) code: $(sums "ft2/noticeevent.py ft2/notices.py ft2/upgevent.py ft2/krevent.py ft2/fundevent.py ft2/listing.py ft2/krlist.py ft2/horizon.py ft2/backtest.py")"
df -h --output=avail . | tail -1

# ---- phase 1: the funding ----
cp -n data/funding_archive.parquet data/funding_archive_before_do.parquet || true
echo "$(date -u +%H:%M:%S) the funding table as the first read had it: $(sums data/funding_archive_before_do.parquet)"
step dofund_before python -u -m ft2 notices funding
# (cp -n: a relaunch that skips the step must not write the later count over the earlier one — it did on 2026-12-09's relaunch; the VM's copy was put back from the laptop's)
cp -n output/notices/funding.csv output/notices/funding_before.csv; cp -n output/notices/funding.json output/notices/funding_before.json
step dofund_fetch  python -u -m ft2 notices funding --fetch --tags f14 f5
cp -n output/notices/funding.csv output/notices/funding_after.csv; cp -n output/notices/funding.json output/notices/funding_after.json
echo "$(date -u +%H:%M:%S) tables after phase 1 (bars and cost as before, the funding changed): $(sums "$TABLES")"

# ---- phase 2: R113, the re-execution `funding` ----
# DO_SKIP_REEXEC=1 skips this phase: only after the re-execution has been run and recorded (a VOID at validity (8) included — a cell whose
# funding the archive does not hold cannot pass it by running again), so that phase 3 can run. The void is the record's, not skipped over.
if [[ -z "${DO_SKIP_REEXEC:-}" ]]; then
step r113f_fingerprint python -m ft2 noticeevent fingerprint --tag funding
if cmp -s output/listing/r113_fingerprint_before.csv output/listing/r113_funding_fingerprint_before.csv; then
  echo "$(date -u +%H:%M:%S) the archive slice's fingerprint is the first read's, byte for byte"
else
  echo "$(date -u +%H:%M:%S) the archive slice's fingerprint DIFFERS from the first read's (or the first read's file is absent) — said in the record; validity (8) decides"
fi
step r113f_run   python -m ft2 noticeevent run --tag funding
step r113f_check python -m ft2 noticeevent check --tag funding
echo "$(date -u +%H:%M:%S) lists after phase 2:  $(sums "$LISTS")"
echo "$(date -u +%H:%M:%S) tables after phase 2: $(sums "$TABLES")"
echo "$(date -u +%H:%M:%S) R113_FUNDING_DONE"
else
  echo "$(date -u +%H:%M:%S) phase 2 skipped (DO_SKIP_REEXEC): the re-execution's outcome is in output/logs/r113f_run.log and output/listing/r113_funding/"
fi

# ---- phase 3: F5's Data line ----
step dof5_bars python -u -m ft2 notices bars --fetch --tags f5 || echo "$(date -u +%H:%M:%S) dof5_bars exited non-zero (the extent fingerprint, if it is that) → the row check decides"
step dof5_rowcheck python -u scripts/do_rowcheck.py
step dof5_count    python -u -m ft2 notices bars
NAMES=$(python - <<'PY'
import pandas as pd
from ft2.krw import TWELVE
print(" ".join(sorted(set(pd.read_csv("ft2/notices_f5.csv")["symbol"]) - set(TWELVE))))
PY
)
echo "$(date -u +%H:%M:%S) cost names: $(echo $NAMES | wc -w) (every name of the frozen F5 list); the cost file before: $(sums data/cost_daily_wide.parquet)"
cp -n data/cost_daily_wide.parquet data/cost_daily_wide_before_do.parquet || true
costwide_aside() {
  local rc=0
  python -u -m ft2 costwide --symbols $NAMES --start 2025-12-20 || rc=$?
  if [[ $rc -eq 0 ]]; then mv data/cost_daily_wide.parquet data/cost_daily_wide_do_new.parquet; fi
  cp data/cost_daily_wide_before_do.parquet data/cost_daily_wide.parquet
  return $rc
}
step dof5_costwide  costwide_aside
step dof5_costmerge python scripts/costwide_merge.py data/cost_daily_wide_before_do.parquet data/cost_daily_wide_do_new.parquet data/cost_daily_wide.parquet
step dof5_funding   python -u -m ft2 notices funding
step dof5_audit     python -u -m ft2 notices audit
echo "$(date -u +%H:%M:%S) lists after:  $(sums "$LISTS")"
echo "$(date -u +%H:%M:%S) tables after (bars, funding, cost): $(sums "$TABLES")"
df -h --output=avail . | tail -1
echo "$(date -u +%H:%M:%S) DO_CHAIN_DONE"
