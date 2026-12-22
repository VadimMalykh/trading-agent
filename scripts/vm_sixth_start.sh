#!/usr/bin/env bash
# fluxtrader1 — the sixth start (M3_5 §4.7: MAX_DAILY_LOSS_PCT=off), BACKLOG E11 / E14.
# Runs on fluxtrader-1 as ~/sixth_start.sh (copied by hand; retried by vm_sixth_start_loop.sh).
#
# Version 2, 2026-12-10. Version 1 (git 7b5779f) deployed at 19:25 UTC that day and came up
# with the clause still ON: the switch was read in runtime.exs's :prod block only and the VM
# runs MIX_ENV=dev. This version pulls the fix while the app is stopped and PROVES the switch
# reads nil in the VM's own environment BEFORE the ledger is touched; the health check after
# the start is an assertion, not a print.
#
# Version 3, 2026-12-22. Version 2 deployed the sixth start on 2026-12-12 (in force since
# 08:16:06 UTC) and ended `FAILED rc=7`: it asserted on the first health answer, 43 s after
# the start, before the checkpoint was bound. The health wait now polls for the binding.
# Nothing else changed. For the NEXT start: copy this file, change TAG, FIX_MARK and the
# .env / probe lines to that start's switch — the stages and the health wait carry over.
#
# Touches nothing unless paper_trades has no open row at a quiet second of the bar; the
# `live` rows stay (E11's recorded deviation). rc: 3 = not flat (retry), 0 = in force,
# anything else = stopped, read the log.
set -euo pipefail
cd ~/trading_agent
D=$(date -u +%Y%m%dT%H%M)
TAG=${TAG:-presixth}
PT=~/paper_trades_${TAG}_$D.csv
PB=~/policy_bars_${TAG}_$D.csv
FIX_MARK="M3_5 §4.7's switch, in the environment the VM actually runs"
q() { docker compose exec -T postgres psql -U fluxtrader -d fluxtrader -v ON_ERROR_STOP=1 -At -c "$1"; }

for f in "$PT" "$PB"; do
  [ -e "$f" ] && { echo "REFUSED: $f exists — nothing touched"; exit 9; }
done
[ -z "$(git status --porcelain --untracked-files=no)" ] || { echo "REFUSED: the VM's checkout has local changes"; exit 9; }

# entries are written 62..295 s into a 5-minute bar (measured 2026-12-10): act in 3..30 s
while :; do s=$(( $(date -u +%s) % 300 )); [ "$s" -ge 3 ] && [ "$s" -le 30 ] && break; sleep 1; done
n=$(q "select count(*) from paper_trades where status <> 'closed'")
[ "$n" = 0 ] || { echo "NOT FLAT ($n open) at $(date -u +%FT%TZ) — nothing touched"; exit 3; }
echo "flat at $(date -u +%FT%TZ); stopping app"

stage=stopped
trap 'rc=$?; if [ "$stage" = stopped ]; then echo "FAILED before the ledger was touched (rc=$rc) — starting app, ledger as it was"; docker compose start app; else echo "FAILED at stage=$stage (rc=$rc) — LOOK AT THE VM"; fi' ERR

docker compose stop app
echo "app stopped at $(date -u +%FT%TZ)"
n=$(q "select count(*) from paper_trades where status <> 'closed'")
[ "$n" = 0 ] || { echo "an entry slipped in ($n open)"; false; }

# the fix, pulled with the app down (a pull under a running dev app can hot-reload modules)
echo "checkout before: $(git log --oneline -1 | cut -c1-60)"
git pull -q --ff-only origin main
echo "checkout after:  $(git log --oneline -1 | cut -c1-60)"
grep -qF "$FIX_MARK" config/runtime.exs || { echo "the pulled runtime.exs does not carry the fix"; false; }

if grep -q '^MAX_DAILY_LOSS_PCT=' .env; then
  [ "$(grep -c '^MAX_DAILY_LOSS_PCT=off$' .env)" = 1 ] || { cp -p .env ".env.bak.sixth_$D"; sed -i 's/^MAX_DAILY_LOSS_PCT=.*/MAX_DAILY_LOSS_PCT=off/' .env; }
else
  cp -p .env ".env.bak.sixth_$D"
  [ -z "$(tail -c1 .env)" ] || echo >> .env
  echo 'MAX_DAILY_LOSS_PCT=off' >> .env
fi
[ "$(grep -c '^MAX_DAILY_LOSS_PCT=off$' .env)" = 1 ] || { echo ".env does not read MAX_DAILY_LOSS_PCT=off"; false; }

# PROOF, before anything is deleted: the app's own config, in the app's own environment
probe=$(docker compose run --rm --no-deps -T app mix run --no-start -e \
  'IO.puts("CLAUSE=" <> inspect(Application.get_env(:fluxtrader, :trading)[:max_daily_loss_pct]) <> " ENV=" <> to_string(Mix.env()))' 2>&1 | grep '^CLAUSE=' | tail -1)
echo "probe: $probe"
[ "$probe" = "CLAUSE=nil ENV=dev" ] || { echo "the switch does not read nil in the VM's environment — ledger NOT touched"; false; }

echo "--- the ledger as it ends"
q "select arm, status, count(*), min(entry_ts), max(exit_ts) from paper_trades group by 1,2 order by 1,2"
pt=$(q "select count(*) from paper_trades")
lv=$(q "select count(*) from paper_trades where arm = 'live'")
pb=$(q "select count(*) from policy_bars")
echo "paper_trades=$pt (live=$lv) policy_bars=$pb"
c1=$(q "\copy (SELECT * FROM paper_trades ORDER BY id) TO '/tmp/paper_trades_${TAG}_$D.csv' CSV HEADER")
c2=$(q "\copy (SELECT * FROM policy_bars) TO '/tmp/policy_bars_${TAG}_$D.csv' CSV HEADER")
[ "$c1" = "COPY $pt" ] && [ "$c2" = "COPY $pb" ] || { echo "copy counts differ: $c1 / $c2"; false; }
docker compose cp "postgres:/tmp/paper_trades_${TAG}_$D.csv" "$PT"
docker compose cp "postgres:/tmp/policy_bars_${TAG}_$D.csv" "$PB"
l1=$(wc -l < "$PT"); l2=$(wc -l < "$PB")
[ "$l1" -ge $((pt + 1)) ] && [ "$l2" -ge $((pb + 1)) ] || { echo "backup files short: $l1 / $l2"; false; }
echo "backups: $PT ($l1 lines, $(md5sum < "$PT" | cut -c1-32)) $PB ($l2 lines, $(md5sum < "$PB" | cut -c1-32))"

stage=clearing
q "BEGIN; DELETE FROM paper_trades WHERE arm <> 'live'; DELETE FROM policy_bars; COMMIT;"
pt2=$(q "select count(*) from paper_trades"); pb2=$(q "select count(*) from policy_bars")
echo "after the clear: paper_trades=$pt2 (expected $lv, all live) policy_bars=$pb2 (expected 0)"
[ "$pt2" = "$lv" ] && [ "$pb2" = 0 ] || { echo "the clear left unexpected counts"; false; }

stage=starting
docker compose up -d --no-deps app
echo "app up issued at $(date -u +%FT%TZ)"
# Version 3: health answers before the first inference answer binds the checkpoint (43 s
# after the start on 2026-12-12, bound at 76 s), so poll until the binding shows, for at most
# 10 minutes; the assertion below reads the last answer and stays strict.
bound_now() { python3 -c 'import json, sys
p = json.load(open(sys.argv[1]))["policy"]
sys.exit(0 if p.get("checkpoint_bound") is True and len(p.get("served_pairs", [])) == 12 else 1)' "$1" 2>/dev/null; }
ok=0; bound=0
for i in $(seq 1 60); do
  sleep "${HEALTH_POLL_S:-10}"
  if curl -sf "${HEALTH_URL:-localhost:4000/api/health}" > /tmp/health_sixth.json.new 2>/dev/null; then
    mv /tmp/health_sixth.json.new /tmp/health_sixth.json; ok=1
    if bound_now /tmp/health_sixth.json; then bound=1; break; fi
  fi
done
[ "$ok" = 1 ] || { echo "health did not answer in 10 minutes"; false; }
echo "health read at $(date -u +%FT%TZ), poll $i; checkpoint bound: $([ "$bound" = 1 ] && echo yes || echo "NOT within 10 minutes")"
docker inspect -f 'app container started {{.State.StartedAt}}' "$(docker compose ps -q app)"
python3 - <<'PY'
import json, sys
d = json.load(open('/tmp/health_sixth.json'))
p, r, lp = d['policy'], d['risk'], d['live_pilot']
print('health now', d['now'], 'mode', d['mode'])
print('risk.daily_loss_limit', r.get('daily_loss_limit'), '| rejections', r.get('rejections'), '| daily_pnl', r.get('daily_pnl'))
print('checkpoint_bound', p.get('checkpoint_bound'), '| served', len(p.get('served_pairs', [])), '| last_error', p.get('last_error'),
      '| cut', p.get('frozen_threshold'), '| rule', p.get('rule'))
print('hour_filter', p.get('hour_filter', {}).get('enabled'), '| hold_extension', p.get('hold_extension', {}).get('enabled'),
      '| pair_filter', (p.get('pair_filter') or {}).get('enabled'))
print('pilot enabled', lp.get('enabled'), 'open', lp.get('open'), 'total', lp.get('realised_usd_total'), 'today', lp.get('realised_usd_today'),
      'refusal', lp.get('refusal'))
ok = (r.get('daily_loss_limit') is None and p.get('checkpoint_bound') is True and len(p.get('served_pairs', [])) == 12
      and p.get('last_error') is None)
print('SIXTH START IN FORCE' if ok else 'FAILED: the health block is not the sixth start — the clause or the binding is wrong')
sys.exit(0 if ok else 7)
PY
stage=done
