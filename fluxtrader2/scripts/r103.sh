#!/usr/bin/env bash
# R103 (PLAN §8, registered 2026-11-28): the one-day squeeze on F1+F2's ranks 1–120 — (A) the guard fitted on F1, read once on F2; (B) the +20 % stop.
# One step: `ft2 squeeze read` — validity first, silently; exit 2 = VOID (no number printed or kept, the guard's file removed).
#   ./fluxtrader2/scripts/vm.sh bgsh r103chain 'bash scripts/r103.sh'      # log: output/logs/r103chain.log (the job's name differs from the step's)
# The chain's exit (done or failed) arms a poweroff 30 minutes later; kill the `sudo poweroff` wrapper first if another chain follows.
set -euo pipefail
mkdir -p output/logs
trap 'nohup bash -c "sleep 1800; sudo poweroff" > /dev/null 2>&1 &' EXIT
step() {
  local name="$1"; shift
  if [[ -e "output/logs/$name.done" ]]; then echo "$(date -u +%H:%M:%S) skip  $name (done)"; return; fi
  echo "$(date -u +%H:%M:%S) start $name: $*"
  "$@" > "output/logs/$name.log" 2>&1
  touch "output/logs/$name.done"
  echo "$(date -u +%H:%M:%S) done  $name"
}
echo "$(date -u +%H:%M:%S) lists: $(md5sum ft2/screen_members.csv ft2/screen_next60_f12.csv | cut -c1-32 | tr '\n' ' ')"
echo "$(date -u +%H:%M:%S) counted name-days: $(md5sum output/squeeze/name_days.parquet | cut -c1-32); ledger lines: $(wc -l < output/backtest/confirmation_reads.csv)"
free -g | sed -n 2p
step r103_read python -u -m ft2 squeeze read
echo "$(date -u +%H:%M:%S) the guard: $(md5sum output/squeeze/r103/guard.json 2>/dev/null | cut -c1-32); ledger lines: $(wc -l < output/backtest/confirmation_reads.csv)"
echo "$(date -u +%H:%M:%S) R103_DONE"
