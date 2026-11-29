#!/usr/bin/env bash
# R105 (PLAN §8): the refit's recipe by the declared development ladder. Two chains, the second only after the first's report is read:
#   ./fluxtrader2/scripts/vm.sh bgsh r105a 'bash scripts/r105.sh build'     # the eight builds, cached; LABEL-FREE report output/refit/r105/build.md
#   ./fluxtrader2/scripts/vm.sh bgsh r105b 'bash scripts/r105.sh dev'       # validity, the ladder, the recipe, the ONE fit, the ledger rows — once
# Logs: output/logs/r105a.log / r105b.log (the job's name differs from the steps'). A build already cached is skipped; a killed ladder
# resumes from its saved forecasts. The chain's exit (done or failed) arms a poweroff 30 minutes later; kill the `sudo poweroff` wrapper
# first if another chain follows.
set -euo pipefail
mkdir -p output/logs
trap 'nohup bash -c "sleep 1800; sudo poweroff" > /dev/null 2>&1 &' EXIT
step() {
  local name="$1"; shift
  if [[ -e "output/logs/$name.done" ]]; then echo "$(date -u +%H:%M:%S) skip  $name (done)"; return; fi
  echo "$(date -u +%H:%M:%S) start $name: ${*:0:160}"
  "$@" > "output/logs/$name.log" 2>&1
  touch "output/logs/$name.done"
  echo "$(date -u +%H:%M:%S) done  $name"
}
FILES="data/candles_5m_archive.parquet data/funding_archive.parquet data/metrics.parquet data/cost_daily_wide.parquet data/refit_daily_max.parquet data/refit_first_bar.csv ft2/sector_map.csv"
echo "$(date -u +%H:%M:%S) md5: $(md5sum $FILES | cut -c1-32 | tr '\n' ' ')"
case "${1:-}" in
  build)
    for t in f5 pre f12 f34 n_f5 n_pre n_f12 n_f34; do step "r105_build_$t" python -u -m ft2 refit build --only "$t"; done
    step r105_build_report python -u -m ft2 refit build
    tail -12 output/logs/r105_build_report.log ;;
  dev)
    step r105_dev python -u -m ft2 refit dev
    tail -25 output/logs/r105_dev.log
    md5sum output/refit/r105/model.txt output/refit/r105/de3_recipe.json ;;
  *) echo "usage: r105.sh build|dev"; exit 2 ;;
esac
