#!/usr/bin/env bash
# R102 (PLAN §8, registered 2026-11-27): the frozen trees (A) and R99's frozen one-day short book (B) read ONCE on the third sixty.
# One step: `ft2 thirdbook read` — validity first, silently; exit 2 = VOID (no IC and no money number printed or kept).
#   ./fluxtrader2/scripts/vm.sh bgsh r102chain 'bash scripts/r102.sh'      # log: output/logs/r102chain.log (the job's name differs from the step's)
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
echo "$(date -u +%H:%M:%S) lists: $(md5sum ft2/screen_third60_pre.csv ft2/screen_third60_f34.csv ft2/screen_third60_f5.csv ft2/screen_third60_f5_coins.csv | cut -c1-32 | tr '\n' ' ')"
echo "$(date -u +%H:%M:%S) model: $(md5sum ft2/r89_model.txt | cut -c1-32); cost file: $(md5sum data/cost_daily_wide.parquet | cut -c1-32); ledger lines: $(wc -l < output/backtest/confirmation_reads.csv)"
free -g | sed -n 2p
step r102_read python -u -m ft2 thirdbook read
echo "$(date -u +%H:%M:%S) ledger lines: $(wc -l < output/backtest/confirmation_reads.csv)"
echo "$(date -u +%H:%M:%S) R102_DONE"
