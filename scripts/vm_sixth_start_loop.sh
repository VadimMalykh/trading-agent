#!/usr/bin/env bash
# fluxtrader1 — retry ~/sixth_start.sh at each 5-minute quiet window until paper_trades is
# flat; stop on any outcome other than "NOT FLAT" (rc 3). No day limit (Vadim's "Wait for a
# flat moment", 2026-12-10); the first version stopped at the end of 2026-12-10 UTC.
LOG=~/sixth_start_20261210.log
while :; do
  bash ~/sixth_start.sh >> "$LOG" 2>&1
  rc=$?
  if [ "$rc" != 3 ]; then echo "LOOP END rc=$rc at $(date -u +%FT%TZ)" >> "$LOG"; exit "$rc"; fi
  sleep 45
done
