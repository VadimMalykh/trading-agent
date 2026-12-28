#!/usr/bin/env bash
# fluxtrader2 — manage the dedicated work VM and run commands on it.
#
# The work VM is where data lives and every CPU job runs (decided 2026-09-15: the MacBook is
# short on disk, its CPU is shared, and a VPN toggle can kill a long download). Nothing is
# installed in Docker on the VM; ft2 runs in a plain virtualenv there (see vm_setup.sh).
# The VM is STOPPED when idle — a stopped VM bills only its disk.
#
#   ./fluxtrader2/scripts/vm.sh create      # one-time: create the VM (spec below), then setup
#   ./fluxtrader2/scripts/vm.sh setup       # (re)install python venv + deps on the VM, idempotent
#   ./fluxtrader2/scripts/vm.sh start|stop|status
#   ./fluxtrader2/scripts/vm.sh push        # rsync fluxtrader2/ code up (never data/ or output/)
#   ./fluxtrader2/scripts/vm.sh pull        # rsync output/ down (results, reports)
#   ./fluxtrader2/scripts/vm.sh run <ft2 args…>     # python -m ft2 <args> on the VM, in tmux-less foreground
#   ./fluxtrader2/scripts/vm.sh bg <name> <ft2 args…>  # same, detached with nohup, log in output/logs/<name>.log
#   ./fluxtrader2/scripts/vm.sh bgsh <name> '<shell…>'   # any command line detached (chained jobs), same log
#   ./fluxtrader2/scripts/vm.sh ssh [cmd]   # interactive shell or a one-off command
#
# The always-on SERVE host (P7, docs/SERVE.md) — `serve-*` verbs always address it, whatever FT2_VM says:
#   ./fluxtrader2/scripts/vm.sh create-serve    # one-time: e2-small, 20 GB, then setup (venv) — the same image and venv as the work VM
#   ./fluxtrader2/scripts/vm.sh serve-seed      # copy the seed candles from the work VM's output/serve_seed/ to the host, VM to VM
#   ./fluxtrader2/scripts/vm.sh serve-install   # push code + install/update the systemd timers (scripts/serve_install.sh)
#   ./fluxtrader2/scripts/vm.sh serve-run <ft2 serve action>   # e.g. serve-run replay, serve-run start, serve-run check
#   ./fluxtrader2/scripts/vm.sh serve-status    # health in one line + the timers
#   ./fluxtrader2/scripts/vm.sh serve-pull      # rsync the host's output/serve/ (ledger, models, health, checks) to local output/serve/
#   ./fluxtrader2/scripts/vm.sh serve-pull-cex  # rsync R96's daily balance files + fetch log from the host (PLAN §8 R96)
#   ./fluxtrader2/scripts/vm.sh serve-pull-quotes  # rsync the all-names quote files + hourly log from the host (decision CW2)
#   ./fluxtrader2/scripts/vm.sh serve-pull-liq  # rsync the all-names liquidation files + hourly log from the host (decision CX2)
#   ./fluxtrader2/scripts/vm.sh serve-pull-supply  # rsync the daily supply files + their log from the host (decision DF1)
#   ./fluxtrader2/scripts/vm.sh serve-pull-wkpaper  # rsync the weekend paper book + the depth files from the host (decision EI1)
#   ./fluxtrader2/scripts/vm.sh serve-pull-hlbook   # rsync Hyperliquid's xyz book files (unread backup) + the sweep log (decision EQ)
#   ./fluxtrader2/scripts/vm.sh serve-ssh [cmd] # shell on the host
#
# Env: FT2_VM (default fluxtrader2-work), FT2_SERVE_VM (fluxtrader2-serve), GCP_PROJECT (fluxtrader), GCP_ZONE (me-central1-b).
# Same zone as the collector so the data export is VM-to-VM inside the region.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export PATH="/opt/homebrew/bin:/usr/local/bin:$HOME/google-cloud-sdk/bin:$PATH"
PROJECT="${GCP_PROJECT:-fluxtrader}"
ZONE="${GCP_ZONE:-me-central1-b}"
# gcloud account: the laptop's default account changed 2026-10-23; the project's VMs are owned by this one. Override with GCP_ACCOUNT.
export CLOUDSDK_CORE_ACCOUNT="${GCP_ACCOUNT:-vadim.malykh@gmail.com}"
VM="${FT2_VM:-fluxtrader2-work}"
SERVE_VM="${FT2_SERVE_VM:-fluxtrader2-serve}"
MACHINE="${FT2_MACHINE:-e2-standard-4}"     # 4 vCPU / 16 GB is enough for P0–P5; resize later if a job is CPU-bound for hours
DISK_GB="${FT2_DISK_GB:-200}"               # full-history 1m candles (~2 GB parquet) + public archives (tens of GB)
REMOTE_DIR="fluxtrader2"                    # ~/fluxtrader2 on the VM
SSH_HOST="$VM.$ZONE.$PROJECT"               # alias created by `gcloud compute config-ssh`

gssh() { gcloud compute ssh --zone "$ZONE" --project "$PROJECT" "$VM" --quiet -- "$@"; }
ensure_ssh_alias() {
  grep -q "Host $SSH_HOST" ~/.ssh/config 2>/dev/null || gcloud compute config-ssh --project "$PROJECT" --quiet >/dev/null
}
use_serve() { VM="$SERVE_VM"; SSH_HOST="$VM.$ZONE.$PROJECT"; }

cmd="${1:-}"; shift || true
case "$cmd" in
  create)
    gcloud compute instances create "$VM" --zone "$ZONE" --project "$PROJECT" \
      --machine-type "$MACHINE" --image-family debian-12 --image-project debian-cloud \
      --boot-disk-size "${DISK_GB}GB" --boot-disk-type pd-balanced \
      --scopes cloud-platform --labels project=fluxtrader2
    echo "created; waiting for ssh…" >&2; sleep 30
    exec "$0" setup ;;
  setup)
    gcloud compute scp --zone "$ZONE" --project "$PROJECT" --quiet \
      "$ROOT/fluxtrader2/scripts/vm_setup.sh" "$ROOT/fluxtrader2/requirements.txt" "$VM:~/"
    gssh "bash ~/vm_setup.sh"
    exec "$0" push ;;
  start)  gcloud compute instances start "$VM" --zone "$ZONE" --project "$PROJECT" --quiet
          # the external IP changes on every start; refresh the ssh alias rsync uses (push/pull)
          gcloud compute config-ssh --project "$PROJECT" --quiet >/dev/null ;;
  stop)   gcloud compute instances stop  "$VM" --zone "$ZONE" --project "$PROJECT" --quiet ;;
  status) gcloud compute instances describe "$VM" --zone "$ZONE" --project "$PROJECT" \
            --format='value(status,machineType.basename(),networkInterfaces[0].networkIP,disks[0].diskSizeGb)' ;;
  push)
    ensure_ssh_alias
    rsync -az --delete --exclude data/ --exclude output/ --exclude __pycache__/ \
      "$ROOT/fluxtrader2/" "$SSH_HOST:$REMOTE_DIR/" && echo "pushed" >&2 ;;
  pull)
    ensure_ssh_alias
    mkdir -p "$ROOT/fluxtrader2/output"
    rsync -az "$SSH_HOST:$REMOTE_DIR/output/" "$ROOT/fluxtrader2/output/" && echo "pulled output/" >&2 ;;
  run)
    "$0" push
    gssh "cd ~/$REMOTE_DIR && source ~/ft2-venv/bin/activate && PYTHONPATH=. python -m ft2 $*" ;;
  bg)
    name="$1"; shift
    "$0" push
    # setsid + </dev/null: otherwise the ssh session stays attached to the detached job and never returns
    gssh "cd ~/$REMOTE_DIR && mkdir -p output/logs && source ~/ft2-venv/bin/activate && \
          PYTHONPATH=. setsid nohup python -m ft2 $* > output/logs/$name.log 2>&1 < /dev/null & echo started \$!"
    echo "log: ./fluxtrader2/scripts/vm.sh ssh 'tail -f ~/$REMOTE_DIR/output/logs/$name.log'" >&2 ;;
  bgsh)
    # run an arbitrary shell command line detached on the VM (for chained jobs): vm.sh bgsh <name> '<cmd…>'
    name="$1"; shift
    "$0" push
    gssh "cd ~/$REMOTE_DIR && mkdir -p output/logs && source ~/ft2-venv/bin/activate && export PYTHONPATH=. && \
          setsid nohup bash -c '$*' > output/logs/$name.log 2>&1 < /dev/null & echo started \$!" ;;
  ssh)
    if [[ $# -eq 0 ]]; then gcloud compute ssh --zone "$ZONE" --project "$PROJECT" "$VM"; else gssh "$@"; fi ;;
  # ---- the serve host (P7) ----
  create-serve)
    FT2_VM="$SERVE_VM" FT2_MACHINE="${FT2_MACHINE:-e2-small}" FT2_DISK_GB="${FT2_DISK_GB:-20}" exec "$0" create ;;
  serve-seed)
    # the work VM copies its seed straight to the serve host (both in the project; the work VM has the cloud-platform scope)
    use_serve; gssh "mkdir -p ~/$REMOTE_DIR/data/serve"
    VM="${FT2_VM:-fluxtrader2-work}"
    gssh "gcloud compute scp --zone $ZONE --project $PROJECT --quiet ~/$REMOTE_DIR/output/serve_seed/candles_seed.parquet $SERVE_VM:~/$REMOTE_DIR/data/serve/candles_seed.parquet"
    use_serve; gssh "ls -la ~/$REMOTE_DIR/data/serve/" ;;
  serve-install)
    use_serve
    FT2_VM="$SERVE_VM" "$0" push
    gssh "bash ~/$REMOTE_DIR/scripts/serve_install.sh" ;;
  serve-run)
    use_serve; FT2_VM="$SERVE_VM" "$0" push
    gssh "cd ~/$REMOTE_DIR && source ~/ft2-venv/bin/activate && PYTHONPATH=. python -m ft2 serve $*" ;;
  serve-status)
    use_serve
    gssh "cd ~/$REMOTE_DIR && source ~/ft2-venv/bin/activate && PYTHONPATH=. python -m ft2 serve status | head -1; systemctl list-timers 'ft2-*' --no-pager | head -8; tail -3 output/serve/runs.log 2>/dev/null; echo \"cexlive (R96): \$(tail -1 output/cexflow_live/fetch_log.csv 2>/dev/null)\"; echo \"quotes (CW2): \$(systemctl is-active ft2-quotes.service) | last hour \$(tail -1 output/quotes_live/poll_log.csv 2>/dev/null) | newest file (KB) \$(ls -s data/raw/external/binance_quotes_live/ 2>/dev/null | tail -1) | all \$(du -sh data/raw/external/binance_quotes_live 2>/dev/null | cut -f1)\"; echo \"supply (DF1): \$(tail -2 output/supply_live/fetch_log.csv 2>/dev/null | tr '\n' ' ') | all \$(du -sh data/raw/external/supply_live 2>/dev/null | cut -f1)\"; echo \"wkpaper (EI1): \$(python -m ft2 wkpaper status 2>&1 | tail -1) | service \$(systemctl is-active ft2-wkpaper.service) | \$(tail -1 output/wkpaper/runs.log 2>/dev/null | cut -c1-160) | all \$(du -sh data/raw/external/binance_depth_live 2>/dev/null | cut -f1)\"; echo \"hlbook (EQ): \$(python -m ft2.hlbook status 2>&1 | tail -1) | service \$(systemctl is-active ft2-hlbook.service) | \$(tail -1 output/hlbook/runs.log 2>/dev/null | cut -c1-140) | all \$(du -sh data/raw/external/hl_xyz_book_live 2>/dev/null | cut -f1)\"; echo \"liq (CX2): \$(systemctl is-active ft2-liq.service) | last hour \$(tail -1 output/liq_live/recv_log.csv 2>/dev/null) | all \$(du -sh data/raw/external/binance_liq_live 2>/dev/null | cut -f1)\"; df -h / | tail -1" ;;
  serve-pull)
    use_serve; ensure_ssh_alias
    mkdir -p "$ROOT/fluxtrader2/output/serve"
    rsync -az "$SSH_HOST:$REMOTE_DIR/output/serve/" "$ROOT/fluxtrader2/output/serve/" && echo "pulled output/serve/" >&2 ;;
  serve-pull-cex)   # R96's fetched balance files (≈ 15 MB a day, gzipped) and their log → the laptop; rsync never deletes on the host
    use_serve; ensure_ssh_alias
    mkdir -p "$ROOT/fluxtrader2/data/raw/external/defillama_cex_live" "$ROOT/fluxtrader2/output/cexflow_live"
    rsync -az "$SSH_HOST:$REMOTE_DIR/data/raw/external/defillama_cex_live/" "$ROOT/fluxtrader2/data/raw/external/defillama_cex_live/"
    rsync -az "$SSH_HOST:$REMOTE_DIR/output/cexflow_live/" "$ROOT/fluxtrader2/output/cexflow_live/" && echo "pulled the live balance files" >&2 ;;
  serve-pull-quotes)   # the all-names quote files (decision CW2; ≈ 20–40 MB a day, gzipped) and their hourly log → the laptop; never deletes on the host
    use_serve; ensure_ssh_alias
    mkdir -p "$ROOT/fluxtrader2/data/raw/external/binance_quotes_live" "$ROOT/fluxtrader2/output/quotes_live"
    rsync -az "$SSH_HOST:$REMOTE_DIR/data/raw/external/binance_quotes_live/" "$ROOT/fluxtrader2/data/raw/external/binance_quotes_live/"
    rsync -az "$SSH_HOST:$REMOTE_DIR/output/quotes_live/" "$ROOT/fluxtrader2/output/quotes_live/" && echo "pulled the live quote files" >&2 ;;
  serve-pull-supply)   # the daily supply files (decision DF1; ≈ 0.7 MB a day) and their log → the laptop; never deletes on the host
    use_serve; ensure_ssh_alias
    mkdir -p "$ROOT/fluxtrader2/data/raw/external/supply_live" "$ROOT/fluxtrader2/output/supply_live"
    rsync -az "$SSH_HOST:$REMOTE_DIR/data/raw/external/supply_live/" "$ROOT/fluxtrader2/data/raw/external/supply_live/"
    rsync -az "$SSH_HOST:$REMOTE_DIR/output/supply_live/" "$ROOT/fluxtrader2/output/supply_live/" && echo "pulled the live supply files" >&2
    # the one-off free year (DF1 ii), fetched on this host 2026-11-28/29: its raw answers and table, if there
    mkdir -p "$ROOT/fluxtrader2/data/raw/external/coinpaprika_hist" "$ROOT/fluxtrader2/output/supply"
    gssh "mkdir -p ~/$REMOTE_DIR/data/raw/external/coinpaprika_hist ~/$REMOTE_DIR/output/supply"
    rsync -az "$SSH_HOST:$REMOTE_DIR/data/raw/external/coinpaprika_hist/" "$ROOT/fluxtrader2/data/raw/external/coinpaprika_hist/"
    rsync -az "$SSH_HOST:$REMOTE_DIR/output/supply/" "$ROOT/fluxtrader2/output/supply/" && echo "pulled the free year" >&2 ;;
  serve-pull-liq)   # the all-names liquidation files (decision CX2; small) and their hourly log → the laptop; never deletes on the host
    use_serve; ensure_ssh_alias
    mkdir -p "$ROOT/fluxtrader2/data/raw/external/binance_liq_live" "$ROOT/fluxtrader2/output/liq_live"
    rsync -az "$SSH_HOST:$REMOTE_DIR/data/raw/external/binance_liq_live/" "$ROOT/fluxtrader2/data/raw/external/binance_liq_live/"
    rsync -az "$SSH_HOST:$REMOTE_DIR/output/liq_live/" "$ROOT/fluxtrader2/output/liq_live/" && echo "pulled the live liquidation files" >&2 ;;
  serve-pull-wkpaper)   # the weekend paper book (decisions, marks, costs, ledger, logs) and the depth files (decision EI1; ≈ 10 MB a weekend) → the laptop; never deletes on the host
    use_serve; ensure_ssh_alias
    mkdir -p "$ROOT/fluxtrader2/data/raw/external/binance_depth_live" "$ROOT/fluxtrader2/output/wkpaper"
    gssh "mkdir -p ~/$REMOTE_DIR/data/raw/external/binance_depth_live ~/$REMOTE_DIR/output/wkpaper"
    rsync -az "$SSH_HOST:$REMOTE_DIR/data/raw/external/binance_depth_live/" "$ROOT/fluxtrader2/data/raw/external/binance_depth_live/"
    rsync -az "$SSH_HOST:$REMOTE_DIR/output/wkpaper/" "$ROOT/fluxtrader2/output/wkpaper/" && echo "pulled the weekend paper book and the depth files" >&2 ;;
  serve-pull-hlbook)   # Hyperliquid's xyz book files (decision EQ; UNREAD — a backup, opened by no script) and the sweep log → the laptop; never deletes on the host
    use_serve; ensure_ssh_alias
    mkdir -p "$ROOT/fluxtrader2/data/raw/external/hl_xyz_book_live" "$ROOT/fluxtrader2/output/hlbook"
    gssh "mkdir -p ~/$REMOTE_DIR/data/raw/external/hl_xyz_book_live ~/$REMOTE_DIR/output/hlbook"
    rsync -az "$SSH_HOST:$REMOTE_DIR/data/raw/external/hl_xyz_book_live/" "$ROOT/fluxtrader2/data/raw/external/hl_xyz_book_live/"
    rsync -az "$SSH_HOST:$REMOTE_DIR/output/hlbook/" "$ROOT/fluxtrader2/output/hlbook/" && echo "pulled Hyperliquid's book files (unread) and the sweep log" >&2 ;;
  serve-ssh)
    use_serve
    if [[ $# -eq 0 ]]; then gcloud compute ssh --zone "$ZONE" --project "$PROJECT" "$VM"; else gssh "$@"; fi ;;
  *) sed -n '2,34p' "$0"; exit 2 ;;
esac
