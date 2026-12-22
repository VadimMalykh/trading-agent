#!/usr/bin/env bash
# R123 (docs/PLAN.md §8, registered 2026-12-22 10:07 UTC on Vadim's "Go ED3 and with R123' as drafted"; decision ED): R109's book (A), not
# a token changed, on the 126 US stock perpetuals of ft2/r123_names_20261222.csv — the names outside R109's list — on R109's own 18
# weekends (2026-05-16 … 09-12). No ledger row (as R109: the ledger is the folds'). Nothing at or after 2026-09-15 is fetched or read.
# TWO launches, so that a person reads the label-free counts BEFORE the read:
#   ./fluxtrader2/scripts/vm.sh bgsh r123a "FT2_COMMIT=$(git rev-parse --short HEAD) bash scripts/r123_chain.sh fetch"   # log: output/logs/r123a.log
#       the names' 5m bars and funding into their OWN root (data/raw/external/binance_tradfi_wide/), then `ft2 tradfi wcheck`:
#       validity (3) — counts only, no return. READ output/tradfi/r123/check.json. It arms no poweroff.
#   ./fluxtrader2/scripts/vm.sh bgsh r123b "FT2_COMMIT=$(git rev-parse --short HEAD) bash scripts/r123_chain.sh read"    # log: output/logs/r123b.log
#       `ft2 tradfi wread`, ONCE: validity (1) (R109's +90.506 by the read's own path) … (5), the MDE, book (A) against the bar, the
#       described rows. It refuses without a passed check and a second time. Its exit arms a poweroff 30 min later (to keep the VM:
#       kill the `sudo poweroff` wrapper BEFORE its `sleep 1800`).
# (launch in the BACKGROUND: bgsh blocks until the chain exits; watch the VM's log separately, never relaunch.) The steps are named
# r123_fetch, r123_wcheck, r123_wread — never like the bgsh job. A failed step stops the chain.
set -euo pipefail
: "${FT2_COMMIT:?R123: FT2_COMMIT is not set — launch from a clean tree with the id of the commit}"
export FT2_COMMIT
export PYTHONPATH=.
stage="${1:?fetch | read}"
mkdir -p output/logs output/tradfi/r123
sums() { md5sum $1 2>/dev/null | cut -c1-32 | tr '\n' ' '; }
OLD="output/tradfi/r109/read.json data/candles_5m_archive.parquet data/funding_archive.parquet"
step() {
  local name="$1"; shift
  if [[ -e "output/logs/$name.done" ]]; then echo "$(date -u +%H:%M:%S) skip  $name (done)"; return; fi
  echo "$(date -u +%H:%M:%S) start $name: $*"
  "$@" > "output/logs/$name.log" 2>&1
  touch "output/logs/$name.done"
  echo "$(date -u +%H:%M:%S) done  $name"
}
echo "$(date -u +%H:%M:%S) commit: $FT2_COMMIT · stage: $stage"
echo "$(date -u +%H:%M:%S) the names file: $(sums ft2/r123_names_20261222.csv)  [registered 0861766f…]"
echo "$(date -u +%H:%M:%S) R109's read, the archive's bars, funding (validity (1)'s inputs): $(sums "$OLD")  [R109's read de31dca3…]"
echo "$(date -u +%H:%M:%S) code: $(sums "ft2/tradfi.py ft2/cost.py ft2/archive.py ft2/data.py")"
case "$stage" in
  fetch)
    step r123_fetch python -u -m ft2 tradfi wfetch
    echo "$(date -u +%H:%M:%S) the fetch's root: $(find data/raw/external/binance_tradfi_wide -name '*.zip' | wc -l) zip files, $(find data/raw/external/binance_tradfi_wide/fundingRest -name '*.json' | wc -l) September funding files, $(du -sh data/raw/external/binance_tradfi_wide | cut -f1)"
    echo "$(date -u +%H:%M:%S) files of a day at or after 2026-09-15 (must be 0): $(find data/raw/external/binance_tradfi_wide -name '*2026-09-1[5-9]*' -o -name '*2026-09-[23]*' -o -name '*-2026-09.zip' -o -name '*2026-1[0-2]*' | wc -l)"
    rm -f output/logs/r123_wcheck.done                             # the check is label-free and may be run again; the read may not
    step r123_wcheck python -u -m ft2 tradfi wcheck
    echo "$(date -u +%H:%M:%S) the check: $(sums "output/tradfi/r123/fetch.json output/tradfi/r123/check.json") · $(tail -1 output/logs/r123_wcheck.log)"
    ;;
  read)
    trap 'nohup bash -c "sleep 1800; sudo poweroff" > /dev/null 2>&1 &' EXIT
    echo "$(date -u +%H:%M:%S) the check before: $(sums output/tradfi/r123/check.json)"
    step r123_wread python -u -m ft2 tradfi wread
    echo "$(date -u +%H:%M:%S) the read's files: $(sums "output/tradfi/r123/read.json output/tradfi/r123/cells.parquet output/logs/r123_wread.log")"
    ;;
  *) echo "fetch | read"; exit 64 ;;
esac
echo "$(date -u +%H:%M:%S) R109's read, the archive's bars, funding after: $(sums "$OLD")"
echo "$(date -u +%H:%M:%S) R123_CHAIN_DONE $stage"
