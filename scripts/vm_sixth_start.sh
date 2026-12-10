#!/usr/bin/env bash
# fluxtrader1 — the sixth start (M3_5 §4.7: MAX_DAILY_LOSS_PCT=off), BACKLOG E11's steps.
# Runs on fluxtrader-1. Touches nothing unless paper_trades has no open row at a quiet
# second of the bar; the `live` rows stay (E11's recorded deviation).
set -euo pipefail
cd ~/trading_agent
D=$(date -u +%Y%m%d)
PT=~/paper_trades_start5_$D.csv
PB=~/policy_bars_start5_$D.csv
ENVBAK=.env.bak.sixth_$D
q() { docker compose exec -T postgres psql -U fluxtrader -d fluxtrader -v ON_ERROR_STOP=1 -At -c "$1"; }

for f in "$PT" "$PB" "$ENVBAK"; do
  [ -e "$f" ] && { echo "REFUSED: $f exists — nothing touched"; exit 9; }
done
grep -q 'MAX_DAILY_LOSS_PCT' docker-compose.yml || { echo "REFUSED: compose has no passthrough"; exit 9; }

# entries are written 62..295 s into a 5-minute bar (measured 2026-12-10): act in 3..30 s
while :; do s=$(( $(date -u +%s) % 300 )); [ "$s" -ge 3 ] && [ "$s" -le 30 ] && break; sleep 1; done
n=$(q "select count(*) from paper_trades where status <> 'closed'")
[ "$n" = 0 ] || { echo "NOT FLAT ($n open) at $(date -u +%FT%TZ) — nothing touched"; exit 3; }
echo "flat at $(date -u +%FT%TZ); stopping app"

stage=stopped
trap 'rc=$?; if [ "$stage" = stopped ]; then echo "FAILED before the ledger was touched (rc=$rc) — starting app unchanged"; [ -e "$ENVBAK" ] && cp -p "$ENVBAK" .env; docker compose start app; else echo "FAILED at stage=$stage (rc=$rc) — LOOK AT THE VM"; fi' ERR

docker compose stop app
echo "app stopped at $(date -u +%FT%TZ)"
n=$(q "select count(*) from paper_trades where status <> 'closed'")
[ "$n" = 0 ] || { echo "an entry slipped in ($n open)"; false; }

echo "--- the fifth start's ledger as it ends"
q "select arm, status, count(*), min(entry_ts), max(exit_ts) from paper_trades group by 1,2 order by 1,2"
pt=$(q "select count(*) from paper_trades")
lv=$(q "select count(*) from paper_trades where arm = 'live'")
pb=$(q "select count(*) from policy_bars")
echo "paper_trades=$pt (live=$lv) policy_bars=$pb"

c1=$(q "\copy (SELECT * FROM paper_trades ORDER BY id) TO '/tmp/paper_trades_start5_$D.csv' CSV HEADER")
c2=$(q "\copy (SELECT * FROM policy_bars) TO '/tmp/policy_bars_start5_$D.csv' CSV HEADER")
[ "$c1" = "COPY $pt" ] && [ "$c2" = "COPY $pb" ] || { echo "copy counts differ: $c1 / $c2"; false; }
docker compose cp postgres:/tmp/paper_trades_start5_$D.csv "$PT"
docker compose cp postgres:/tmp/policy_bars_start5_$D.csv "$PB"
l1=$(wc -l < "$PT"); l2=$(wc -l < "$PB")
[ "$l1" -ge $((pt + 1)) ] && [ "$l2" -ge $((pb + 1)) ] || { echo "backup files short: $l1 / $l2"; false; }
echo "backups: $PT ($l1 lines, $(md5sum < "$PT" | cut -c1-32)) $PB ($l2 lines, $(md5sum < "$PB" | cut -c1-32))"

cp -p .env "$ENVBAK"
if grep -q '^MAX_DAILY_LOSS_PCT=' .env; then
  sed -i 's/^MAX_DAILY_LOSS_PCT=.*/MAX_DAILY_LOSS_PCT=off/' .env
else
  [ -z "$(tail -c1 .env)" ] || echo >> .env
  echo 'MAX_DAILY_LOSS_PCT=off' >> .env
fi
[ "$(grep -c '^MAX_DAILY_LOSS_PCT=off$' .env)" = 1 ] || { echo ".env edit failed"; false; }
echo ".env: MAX_DAILY_LOSS_PCT=off (backup $ENVBAK)"

stage=clearing
q "BEGIN; DELETE FROM paper_trades WHERE arm <> 'live'; DELETE FROM policy_bars; COMMIT;"
pt2=$(q "select count(*) from paper_trades"); pb2=$(q "select count(*) from policy_bars")
echo "after the clear: paper_trades=$pt2 (expected $lv, all live) policy_bars=$pb2 (expected 0)"
[ "$pt2" = "$lv" ] && [ "$pb2" = 0 ] || { echo "the clear left unexpected counts"; false; }

stage=starting
docker compose up -d --no-deps app
echo "app up issued at $(date -u +%FT%TZ)"
ok=0
for i in $(seq 1 60); do
  sleep 10
  if curl -sf localhost:4000/api/health > /tmp/health_sixth.json 2>/dev/null; then ok=1; break; fi
done
[ "$ok" = 1 ] || { echo "health did not answer in 10 minutes"; false; }
stage=done
python3 - <<'PY'
import json
d = json.load(open('/tmp/health_sixth.json'))
p, r, lp = d['policy'], d['risk'], d['live_pilot']
print('health now', d['now'], 'mode', d['mode'])
print('risk.daily_loss_limit', r.get('daily_loss_limit'), '| rejections', r.get('rejections'), '| daily_pnl', r.get('daily_pnl'))
print('checkpoint_bound', p.get('checkpoint_bound'), '| served', len(p.get('served_pairs', [])), '| last_error', p.get('last_error'),
      '| cut', p.get('frozen_threshold'), '| rule', p.get('rule'))
print('hour_filter', p.get('hour_filter', {}).get('enabled'), '| hold_extension', p.get('hold_extension', {}).get('enabled'),
      '| skips', p.get('skips'), '| decisions', p.get('decisions'))
print('pilot enabled', lp.get('enabled'), 'open', lp.get('open'), 'total', lp.get('realised_usd_total'), 'today', lp.get('realised_usd_today'),
      'refusal', lp.get('refusal'))
print('retrain_trigger', p.get('retrain_trigger'))
PY
docker inspect -f 'app container started {{.State.StartedAt}}' "$(docker compose ps -q app)"
