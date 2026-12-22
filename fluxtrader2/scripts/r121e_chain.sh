#!/usr/bin/env bash
# R121's half E, read EARLY (docs/PLAN.md §8: R121, AMENDMENT 1 and AMENDMENT 2 of 2026-12-22; decision EE2-a): the Korean and Hong Kong
# stock perpetuals' weeknights 2026-09-17 … 12-21, in a session of its own on or after 2026-12-23 00:30 UTC — without R110's row; half C
# stays April's (scripts/r91_chain.sh, step f6_r121, only if E's line reads CLEARS). Nothing after 2026-12-22 02:35 UTC is fetched.
# BEFORE the first launch, on the work VM: the recorder's day files 2026-11-17 … 12-22 under data/raw/external/binance_quotes_live/
# (README, the newest HANDOFF, step (d)) — 2026-12-22 has no proxy cost row in E's frame, its exit legs are priced from the quotes.
# TWO launches, so that a person reads the label-free counts BEFORE the read; the words go in BOTH launch lines:
#   W="FT2_R121_HOLIDAYS_KR=… FT2_R121_HOLIDAYS_HK=… [FT2_R121_HOLIDAYS_TW=… FT2_R121_HOLIDAYS_CN=…] [FT2_R121_NEW=…] [FT2_R121_FAQ=…]"
#   ./fluxtrader2/scripts/vm.sh bgsh r121ea "FT2_COMMIT=$(git rev-parse --short HEAD) $W bash scripts/r121e_chain.sh check"   # log: output/logs/r121ea.log
#       `ft2 tradfi ncheck`: the words, the fetch into data/raw/external/binance_tradfi_asia/ (the archive to 2026-12-21, the last day's
#       bars and December's settlements by the exchange's calls cut at 02:35 UTC), then COUNTS only → output/tradfi/r121/e_check.json.
#       READ it: pass, the last night's legs all from a quote, no position failing the funding clause. It arms no poweroff.
#   ./fluxtrader2/scripts/vm.sh bgsh r121eb "FT2_COMMIT=$(git rev-parse --short HEAD) $W bash scripts/r121e_chain.sh read"    # log: output/logs/r121eb.log
#       `ft2 tradfi nread`, ONCE: half E alone (the clock is before R91's session). It writes the ledger's row (R121, F6 — the Korean
#       and Hong Kong stock perpetuals' weeknights) with E's line and refuses a second time. Its exit arms a poweroff 30 min later.
# (launch in the BACKGROUND: bgsh blocks until the chain exits; watch the VM's log separately, never relaunch.) A step that prints
# "R121 STOPPED before any bar" is PAUSED, not void: a word is missing — read its log, relaunch with the word. The steps are named
# r121e_check and r121e_read — never like the bgsh job.
set -euo pipefail
: "${FT2_COMMIT:?R121: FT2_COMMIT is not set — launch from a clean tree with the id of the commit}"
export FT2_COMMIT
export PYTHONPATH=.
stage="${1:?check | read}"
mkdir -p output/logs output/tradfi/r121
sums() { md5sum $1 2>/dev/null | cut -c1-32 | tr '\n' ' '; }
ledger() { echo "$(wc -l < output/backtest/confirmation_reads.csv) lines, md5 $(sums output/backtest/confirmation_reads.csv)· R121 rows: $(grep -c ',R121,' output/backtest/confirmation_reads.csv || true)"; }
step() {
  local name="$1"; shift
  if [[ -e "output/logs/$name.done" ]]; then echo "$(date -u +%H:%M:%S) skip  $name (done)"; return; fi
  echo "$(date -u +%H:%M:%S) start $name: $*"
  set +e; "$@" > "output/logs/$name.log" 2>&1; local rc=$?; set -e
  if [[ $rc -eq 3 ]]; then echo "$(date -u +%H:%M:%S) PAUSED $name (exit 3, not a void) — a person's word is missing: $(grep 'STOPPED' "output/logs/$name.log" | tail -1 | cut -c1-300)"; exit 3; fi
  if [[ $rc -ne 0 ]]; then echo "$(date -u +%H:%M:%S) FAILED $name (exit $rc): $(tail -1 "output/logs/$name.log" | cut -c1-300)"; exit $rc; fi
  touch "output/logs/$name.done"
  echo "$(date -u +%H:%M:%S) done  $name"
}
echo "$(date -u +%H:%M:%S) commit: $FT2_COMMIT · stage: $stage · words: KR=${FT2_R121_HOLIDAYS_KR:-} HK=${FT2_R121_HOLIDAYS_HK:-} TW=${FT2_R121_HOLIDAYS_TW:-} CN=${FT2_R121_HOLIDAYS_CN:-} NEW=${FT2_R121_NEW:-} FAQ=${FT2_R121_FAQ:-}"
echo "$(date -u +%H:%M:%S) the frozen list: $(sums ft2/r121_contracts_20261222.csv)  [ade13403…]"
echo "$(date -u +%H:%M:%S) code: $(sums "ft2/tradfi.py ft2/cost.py ft2/archive.py ft2/data.py")"
echo "$(date -u +%H:%M:%S) the recorder's day files on this disk: $(ls data/raw/external/binance_quotes_live 2>/dev/null | wc -l) (first $(ls data/raw/external/binance_quotes_live 2>/dev/null | head -1), last $(ls data/raw/external/binance_quotes_live 2>/dev/null | tail -1))"
echo "$(date -u +%H:%M:%S) the ledger before: $(ledger)"
case "$stage" in
  check)
    rm -f output/logs/r121e_check.done                             # the check is label-free and may be run again; the read may not
    step r121e_check python -u -m ft2 tradfi ncheck
    echo "$(date -u +%H:%M:%S) the root: $(find data/raw/external/binance_tradfi_asia -name '*.zip' | wc -l) zip files, $(find data/raw/external/binance_tradfi_asia -name '*.json' | wc -l) files of the calls, $(du -sh data/raw/external/binance_tradfi_asia | cut -f1)"
    echo "$(date -u +%H:%M:%S) archive files of 2026-12-22 or later (must be 0): $(find data/raw/external/binance_tradfi_asia -name '*2026-12-2[2-9]*.zip' -o -name '*2026-12-3*.zip' -o -name '*-2026-12.zip' -o -name '*-2027-*.zip' | wc -l)"
    echo "$(date -u +%H:%M:%S) the check: $(sums output/tradfi/r121/e_check.json) · $(tail -1 output/logs/r121e_check.log)"
    ;;
  read)
    trap 'echo "$(date -u +%H:%M:%S) the ledger at the exit: $(ledger)"; nohup bash -c "sleep 1800; sudo poweroff" > /dev/null 2>&1 &' EXIT
    echo "$(date -u +%H:%M:%S) the check before: $(sums output/tradfi/r121/e_check.json)"
    step r121e_read python -u -m ft2 tradfi nread
    echo "$(date -u +%H:%M:%S) the read's files: $(sums "output/tradfi/r121/e_read.json output/tradfi/r121/e_cells.parquet output/logs/r121e_read.log")"
    ;;
  *) echo "check | read"; exit 64 ;;
esac
echo "$(date -u +%H:%M:%S) R121E_CHAIN_DONE $stage"
