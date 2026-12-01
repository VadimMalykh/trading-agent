#!/usr/bin/env bash
# R107 (PLAN §8, registered 2026-12-01): R101's saved positions resting instead of crossing — the paired difference, read ONCE (ft2/histmaker.py).
#   ./fluxtrader2/scripts/vm.sh bgsh r107chain 'bash scripts/r107.sh'    # IN THE BACKGROUND (bgsh blocks until the chain exits); log: output/logs/r107chain.log
# The precheck (md5, the arithmetic; no trade file), the fetch per sample and a second pass (transient errors; verified name-days are skipped),
# then a gate on the FILES alone — a sample with more than 0.5 % of its name-days not fetched stops the chain before the read (exit 3: look at
# the errors, relaunch; nothing has been read) — then the read. A VOID (exit 2) is registered as a void before anything runs again.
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
echo "$(date -u +%H:%M:%S) fills: $(md5sum output/allbook/r101_pre/fills.parquet output/allbook/r101_f34/fills.parquet output/allbook/r101_f5/fills.parquet | cut -c1-32 | tr '\n' ' '); cost rows: $(md5sum data/cost_daily_wide.parquet | cut -c1-32); ledger lines: $(wc -l < output/backtest/confirmation_reads.csv)"
df -h --output=avail . | tail -1
step r107_precheck  python -u -m ft2 histmaker precheck
step r107_fetch_pre python -u -m ft2 histmaker fetch --sample pre
step r107_fetch_f34 python -u -m ft2 histmaker fetch --sample f34
step r107_fetch_f5  python -u -m ft2 histmaker fetch --sample f5
rm -f output/logs/r107_fetch2.done                                      # the second pass runs on every launch
step r107_fetch2    python -u -m ft2 histmaker fetch
grep -h "^tapefetch" output/logs/r107_fetch_*.log output/logs/r107_fetch2.log || true
python - <<'PY'
import json, sys
bad = False
for s in ("pre", "f34", "f5"):
    c = json.load(open(f"output/histmaker/r107/fetch_{s}.json"))
    n = sum(c[k] for k in ("ok", "skip", "err", "bad", "parse"))
    miss = c["err"] + c["bad"] + c["parse"]
    print(f"files gate {s}: {n} name-days, not fetched {miss} ({miss / max(n, 1):.4f})")
    bad |= miss > 0.005 * n
sys.exit(3 if bad else 0)
PY
step r107_read      python -u -m ft2 histmaker read
echo "$(date -u +%H:%M:%S) ledger lines: $(wc -l < output/backtest/confirmation_reads.csv)"
echo "$(date -u +%H:%M:%S) R107_DONE"
