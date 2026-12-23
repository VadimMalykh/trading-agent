#!/usr/bin/env bash
# R124 (docs/PLAN.md §8, registered 2026-12-23 22:25 UTC on Vadim's "Go as recommended"; decision EH): R109's book (A), not a token
# changed, on R109's own 29 names (the EQUITY rows of ft2/f5_contract_types.csv) on the 14 weekends of F6 that have passed
# (Saturdays 2026-09-19 … 12-19) — an EARLY read beside R110, its own bar (t_w ≥ 2.0), its own ledger row. Nothing at or after
# 2026-12-22 00:00 UTC is fetched or read. R110's block, its amendments, `ft2 tradfi confirm`, its root (data/raw/external/binance_tradfi)
# and its folder (output/tradfi/r110) are not touched — the chain prints their state before and after.
# TWO launches, so that a person reads the label-free counts BEFORE the read:
#   ./fluxtrader2/scripts/vm.sh bgsh r124a "FT2_COMMIT=$(git rev-parse --short HEAD) bash scripts/r124_chain.sh fetch"   # log: output/logs/r124a.log
#       `ft2 tradfi echeck`: validity (1) (R109's +90.506 by the read's own path), (2) (the FAQ — a changed text STOPS before the
#       fetch: a question for Vadim; his word: FT2_R124_FAQ=none), the fetch into the block's OWN root
#       (data/raw/external/binance_tradfi_early/), (3) the cut, (4) the counts — no return. READ output/tradfi/r124/check.json.
#       It arms no poweroff and may be launched again.
#   ./fluxtrader2/scripts/vm.sh bgsh r124b "FT2_COMMIT=$(git rev-parse --short HEAD) bash scripts/r124_chain.sh read"    # log: output/logs/r124b.log
#       `ft2 tradfi eread`, ONCE. It refuses without a passed check and a second time. Its exit arms a poweroff 30 min later (to
#       keep the VM: kill the `sudo poweroff` wrapper BEFORE its `sleep 1800`).
# (launch in the BACKGROUND: bgsh blocks until the chain exits; watch the VM's log separately, never relaunch the read.) The steps
# are named r124_echeck, r124_eread — never like the bgsh job. A failed step stops the chain.
set -euo pipefail
: "${FT2_COMMIT:?R124: FT2_COMMIT is not set — launch from a clean tree with the id of the commit}"
export FT2_COMMIT
export PYTHONPATH=.
stage="${1:?fetch | read}"
mkdir -p output/logs output/tradfi/r124
sums() { md5sum $1 2>/dev/null | cut -c1-32 | tr '\n' ' '; }
OLD="output/tradfi/r109/read.json data/candles_5m_archive.parquet data/funding_archive.parquet"
EARLY=data/raw/external/binance_tradfi_early
r110() { echo "R110's root: $(find data/raw/external/binance_tradfi -type f 2>/dev/null | wc -l) files, of them fundingRest $(find data/raw/external/binance_tradfi/fundingRest -type f 2>/dev/null | wc -l); output/tradfi/r110: $(ls output/tradfi/r110 2>/dev/null | wc -l) files; the ledger: $(wc -l < output/backtest/confirmation_reads.csv) lines, rows named R110: $(grep -c ',R110,' output/backtest/confirmation_reads.csv || true)"; }
step() {
  local name="$1"; shift
  if [[ -e "output/logs/$name.done" ]]; then echo "$(date -u +%H:%M:%S) skip  $name (done)"; return; fi
  echo "$(date -u +%H:%M:%S) start $name: $*"
  "$@" > "output/logs/$name.log" 2>&1
  touch "output/logs/$name.done"
  echo "$(date -u +%H:%M:%S) done  $name"
}
echo "$(date -u +%H:%M:%S) commit: $FT2_COMMIT · stage: $stage"
echo "$(date -u +%H:%M:%S) the names file: $(sums ft2/f5_contract_types.csv)  [registered ba761b20…]"
echo "$(date -u +%H:%M:%S) R109's read, the archive's bars, funding (validity (1)'s inputs): $(sums "$OLD")  [R109's read de31dca3…]"
echo "$(date -u +%H:%M:%S) code: $(sums "ft2/tradfi.py ft2/cost.py ft2/archive.py ft2/data.py")"
echo "$(date -u +%H:%M:%S) before — $(r110)"
case "$stage" in
  fetch)
    rm -f output/logs/r124_echeck.done                             # the check is label-free and may be run again; the read may not
    step r124_echeck python -u -m ft2 tradfi echeck
    echo "$(date -u +%H:%M:%S) the block's root: $(find $EARLY -name '*.zip' | wc -l) zip files, $(find $EARLY/fundingRest -name '*.json' | wc -l) funding files by the call, $(du -sh $EARLY | cut -f1)"
    echo "$(date -u +%H:%M:%S) files of a day at or after 2026-12-22 (must be 0): $(find $EARLY -name '*2026-12-2[2-9]*' -o -name '*2026-12-3*' -o -name '*-2026-12.zip' -o -name '*2027-*' | wc -l)"
    echo "$(date -u +%H:%M:%S) the check: $(sums "output/tradfi/r124/fetch.json output/tradfi/r124/check.json") · $(tail -1 output/logs/r124_echeck.log)"
    ;;
  read)
    trap 'nohup bash -c "sleep 1800; sudo poweroff" > /dev/null 2>&1 &' EXIT
    echo "$(date -u +%H:%M:%S) the check before: $(sums output/tradfi/r124/check.json)"
    step r124_eread python -u -m ft2 tradfi eread
    echo "$(date -u +%H:%M:%S) the read's files: $(sums "output/tradfi/r124/read.json output/tradfi/r124/cells.parquet output/logs/r124_eread.log")"
    ;;
  *) echo "fetch | read"; exit 64 ;;
esac
echo "$(date -u +%H:%M:%S) after  — $(r110)"
echo "$(date -u +%H:%M:%S) R109's read, the archive's bars, funding after: $(sums "$OLD")"
echo "$(date -u +%H:%M:%S) R124_CHAIN_DONE $stage"
