#!/usr/bin/env bash
# fluxtrader1 — retry ~/sixth_start.sh at each 5-minute quiet window until paper_trades is
# flat; stop on any outcome other than "NOT FLAT" (rc 3), and at the end of 2026-12-10 UTC.
LOG=~/sixth_start_20261210.log
while [ "$(date -u +%Y%m%d)" = 20261210 ]; do
  bash ~/sixth_start.sh >> "$LOG" 2>&1
  rc=$?
  if [ "$rc" != 3 ]; then echo "LOOP END rc=$rc at $(date -u +%FT%TZ)" >> "$LOG"; exit "$rc"; fi
  sleep 45
done
echo "LOOP END: the day ended without a flat moment — nothing touched" >> "$LOG"
