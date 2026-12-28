# SERVE — P7 paper trading of R14 on the always-on host (runbook)

**What runs:** R14 exactly (`ridgebook`, candle features, hold 288, grid 12, min_bps 15, cap 2, groups 4, min_pairs 5,
holdout on, the twelve `PAIRS`), refitted every 30 days by the harness's block rule, scored every hour, its decisions and
fills written to an append-only ledger. Code: `ft2/serve.py` (the header is the specification); tests:
`tests/test_p7_serve.py`; registration of the read: PLAN §8 R17. Nothing here tunes the model; a change to what is
served is a new registration.

**Where:** `fluxtrader2-serve` — e2-small (2 shared vCPU, 2 GB), 20 GB pd-balanced, Debian 12, `me-central1-b`,
≈ 13–15 USD a month, timezone UTC. A fluxtrader2 host: nothing of this project runs on fluxtrader1's collector VM. Same
venv as the work VM (`~/ft2-venv`, installed by `scripts/vm_setup.sh`), no Docker (the cloud exception of PLAN §6). Every
`vm.sh serve-*` verb addresses it regardless of `FT2_VM`.

**Needed from Vadim: nothing.** Claude operates it; the monthly check and R17's read are Claude's.

## The clock

| when (UTC) | unit | does |
|---|---|---|
| HH:00:15 | `ft2-decide` | fetch every closed 5m bar since the last stored one; refit if a block starts at HH:00; forecast the grid bar HH:00 from the tail of the market; write one row per pair to `decisions.csv` |
| HH:05:15 | `ft2-mark` | fetch bars; record best bid/ask of all twelve (`quotes.csv`); write the entry mark (close of the bar ending HH:05) for HH:00's taken decisions and the exit mark (close of the bar ending HH:05 tomorrow-relative: t + 5 min + 24 h) for those due; append settled funding events |
| 1st of month 01:30 | `ft2-check` | identity check 2: the harness re-run over the ledger's whole life on the appended candle file, diffed against `decisions.csv`; `bt.causal_check` on the current block; `checks/check_<date>.md`, `health.json.last_check` |

A decision is **taken** only if written before its entry bar closed (`decided_at` < t + 5 min); one written later (the
host was down) is recorded with its forecast and `skip = late`, never traded. A pair whose bar is missing at decision time
gets `skip = no_bar`. The book rule is the harness's: a taken decision blocks its pair until t + 288 bars.

**The refit schedule** is the harness's: `bt.blocks` for F3, F4, F5 (fold start + 2-day embargo, then every 30 days), then
every 30 days after F5's last block start (2026-08-31 → 2026-09-30 → 2026-10-30 → …). A refit fits on the market strictly
before the block start and on labels that ended before it, even when done late. Models: `output/serve/models/model_<block
start>.json` (μ, σ, coefficients per group, σ_ref, data_end). The scorer loads the JSON and never fits.

## Files on the host (`~/fluxtrader2/`)

| file | what |
|---|---|
| `data/serve/candles_seed.parquet` | the collector's 5m candles of the twelve from F0's start (`ft2 serve seed` on the work VM, 2022-08-18 → 2026-09-14 23:55, 4.68 M rows); never rewritten |
| `data/serve/candles_live.parquet` | closed bars appended from Binance futures REST `/fapi/v1/klines` (public, no key); a stored bar is never overwritten — a fetched bar that disagrees with a stored one is counted in `health.overlap_mismatch` |
| `output/serve/state.json` | `ledger_start` (written by `ft2 serve start`), params, pairs |
| `output/serve/decisions.csv` | one row per grid bar × pair: `id, t, symbol, group, f_bps, sigma_h, side, size, skip, model_id, decided_at` |
| `output/serve/marks.csv` | one row per taken decision × leg: `id, t, symbol, side, size, leg, mark_t, close, bid, ask, quote_at, funding_bps, marked_at` |
| `output/serve/quotes.csv` | `mark_t, symbol, bid, ask, quote_at` for all twelve at every mark time — the live spread |
| `output/serve/funding.csv` | `symbol, ts, rate` settled funding events |
| `output/serve/health.json`, `runs.log` | what `status` prints; one line per run |
| `output/serve/checks/check_<date>.md` | the monthly identity check 2 |
| `output/serve/replay/` | identity check 1 (run on the work VM, then copied): `replay.md`, `ledger.parquet`, `models/` |

No money number is computed on the host before R17's read (PLAN P7): `ft2 serve ledger` joins decisions and marks, it
does not price them. The read (R17, ≥ 600 priced trades and ≥ 6 months) prices `serve-pull`'s ledger with the harness's
`price()` and the live spread — code written at read time, not before.

## Install / reinstall (everything installed on the host, in order)

```sh
./fluxtrader2/scripts/vm.sh create-serve          # 1. the VM (e2-small, 20 GB) + venv; or on an existing host: FT2_VM=fluxtrader2-serve vm.sh setup
./fluxtrader2/scripts/vm.sh run serve seed --dst output/serve_seed/candles_seed.parquet   # 2. on the work VM: the seed from data/candles_5m.parquet
./fluxtrader2/scripts/vm.sh serve-seed            # 3. copy it VM-to-VM into the host's data/serve/
./fluxtrader2/scripts/vm.sh serve-run fetch       # 4. backfill from the seed's end to now; expect overlap mismatch 0 on every pair
./fluxtrader2/scripts/vm.sh bg p7_replay serve replay   # 5. identity check 1, on the WORK VM (needs output/backtest/r16_…/): pass required
./fluxtrader2/scripts/vm.sh serve-run start       # 6. go live: ledger_start = the next grid bar (refuses unless candles are caught up)
./fluxtrader2/scripts/vm.sh serve-install         # 7. push code + systemd timers (scripts/serve_install.sh; idempotent, re-run after any code change)
./fluxtrader2/scripts/vm.sh serve-status          # 8. next day: one line of health + the timers
```

After a code change: `vm.sh serve-install` (pushes and reloads the units; a running unit finishes first). After a
reinstall on a new host: steps 1, 3 (the seed is still on the work VM), 4, 7 — and copy `output/serve/` back from the
last `serve-pull` before step 7, or the ledger starts over (a restart is a new ledger; say so in PLAN).

## Operating

- **Health:** `vm.sh serve-status` — `updated / decide / mark / last bar / missing24h / decisions taken late open / marks
  entries/exits / model (age) / check / err`. Expect: decide and mark within the last hour, missing24h 0, late 0, err None,
  model age < 30 d, `check` True after the first month.
- **Logs:** `vm.sh serve-ssh 'tail -20 ~/fluxtrader2/output/serve/runs.log'`; `journalctl -u ft2-decide -n 50`.
- **Pull the ledger:** `vm.sh serve-pull` → local `output/serve/`.
- **Manual run:** `vm.sh serve-run decide|mark|check|status|ledger`.
- **A failed run** leaves `health.last_error`; the next run clears it if it succeeds. Marks catch up by themselves
  (idempotent); missed decide hours are recorded as `late` at the next run and never traded.
- **A failed monthly check** (`last_check.pass` false with unexplained differences) is a serving bug: the ledger is void
  back to the last clean month once the cause is fixed (R17: void and re-run, never salvage). Late/no_bar differences are
  explained, not failures.
- **Memory (measured on the host 2026-09-25):** the hourly decide loads only a 2,031-bar tail of the market; a refit is
  the expensive run — 935 MB peak, 13 s (the host has ≈ 1.6 GB available). Three things keep it there, all in
  `ft2/serve.py`, none in the model: `load_market` scatters streamed parquet row groups straight into the four wide
  arrays (a long frame of every row with Python-string symbols was 1.5 GB and OOM-killed the very first decide run at
  16:00:15); `last_bars` streams too; `ensure_chunked` copies the rows `RidgeBook._ensure` caches, which are otherwise
  views that keep every chunk's full 5-minute feature array alive (≈ 600 MB). The refit's coefficients are bit-identical
  to the one-shot fit. If a refit is ever OOM-killed again (`journalctl -u ft2-decide`), the model file is simply missing
  and the decisions of that block are recorded `late` until it exists: fit it on the work VM (`vm.sh run serve …` is not
  wired for that; `sv.fit`/`sv.save_model` by hand) and copy the JSON into `output/serve/models/`, or move the refit there
  monthly (PLAN P7).
- **Stop:** `vm.sh serve-ssh 'sudo systemctl disable --now ft2-decide.timer ft2-mark.timer ft2-check.timer'`; the VM stays
  on for the ledger files until pulled.

## R96's daily balance fetch (`ft2-cexlive`) — a second job on this host, independent of P7

PLAN §8 R96 (the forward test of the exchange-balance kind) needs DefiLlama's Binance balance file as it stands at 06:00 UTC
each day. Installed 2026-11-13 by `vm.sh serve-install` (the same script, idempotent — this IS the reinstall step):

- **Unit:** `ft2-cexlive.timer` → `ft2-cexlive.service`, `OnCalendar=*-*-* 06:00:30`, `Persistent=true`; runs
  `~/ft2-venv/bin/python ~/fluxtrader2/scripts/cexflow_live.py` (standard library only, streamed: ≈ 4 s, no pandas — it cannot
  starve the hourly decide).
- **Files (never under `output/serve/`):** `data/raw/external/defillama_cex_live/binance-cex_<YYYYMMDD>T<HHMM>Z.json.gz`
  (≈ 14.5 MB a day, ≈ 4 GB by the read; the host had 15 GB free), `output/cexflow_live/fetch_log.csv` (one row a fetch:
  started, done, file, raw bytes, raw md5, status).
- **Health:** `vm.sh serve-status` ends with the log's last row — expect today's date, `06:00:3x`, `ok`. A day whose fetch did
  not START 05:55:00 … 06:04:59 UTC has no usable file and R96 counts it out; nothing is back-filled. After a host outage
  `Persistent=true` fires the missed run at boot: the file is saved, but named by its real minute, so it is not usable.
- **Backup:** `vm.sh serve-pull-cex` copies the files and the log to the laptop (rsync, never deletes on the host). Do it at
  least monthly — the files cannot be re-fetched (a later file is a different, possibly rewritten history).
- **Reinstall on a new host:** `vm.sh setup` (venv), copy the last `serve-pull-cex` back into the same two folders, then
  `vm.sh serve-install`. Days missed in between are R96's unusable days (its validity asks 85 % usable).
- **Stop** (only at R96's read or if the kind is parked): `vm.sh serve-ssh 'sudo systemctl disable --now ft2-cexlive.timer'`.
- A hand run (`sudo systemctl start ft2-cexlive.service`) is harmless: its file carries its own minute. The first one,
  2026-11-13 13:43 UTC, is the install's proof (47,027,851 bytes, md5 de4ea98c…), not a usable file.

## The all-names quote recorder (`ft2-quotes`) — a third job on this host, independent of P7 and of R96

PLAN P8 decision CW2 (2026-11-17): Binance's archive holds no best bid / ask (`bookTicker` is discontinued), so what a resting
order on a screened name would have met can only be recorded live. Installed 2026-11-17 by `vm.sh serve-install` (the same
script, idempotent — this IS the reinstall step):

- **Unit:** `ft2-quotes.service` (a service, not a timer: `Type=simple`, `Restart=always`, `Nice=10`, `MemoryMax=150M`,
  enabled at boot) runs `~/ft2-venv/bin/python ~/fluxtrader2/scripts/quotes_live.py` — standard library only. Every 30 s on
  the clock one call of `/fapi/v1/ticker/bookTicker` with no symbol (every USDⓈ-M symbol; weight 5 of the 2,400 a minute).
- **Files (never under `output/serve/`):** `data/raw/external/binance_quotes_live/quotes_<YYYYMMDD>.csv.gz` —
  `poll_ms, symbol, bid, bid_qty, ask, ask_qty, time_ms`, a symbol's row written only when its exchange stamp changed since
  the previous poll; `output/quotes_live/poll_log.csv` — one row an hour: `hour_utc, polls_ok, polls_failed, rows, last_error`
  (120 polls an hour expected; the current hour's row is written when the hour ends or the service stops).
- **Health:** `vm.sh serve-status` — the `quotes (CW2)` line: `active`, the last finished hour's row, the newest file's size,
  the folder's size; then the disk. A failed poll is not retried and nothing is back-filled: a missed half-minute is gone.
- **Backup and disk:** `vm.sh serve-pull-quotes` (rsync, never deletes on the host) with the monthly serve check. The size a
  day is measured in PLAN's CW block; the host's 15 GB free (2026-11-17) also holds R96's ≈ 4 GB by 2027-07 — if the disk
  line shows under 4 GB free, pull, verify the laptop copies by size, then delete the host's OLDEST quote files by hand.
- **After a code change to `quotes_live.py`:** `vm.sh serve-install` restarts the service (a gap of one or two polls).
- **Reinstall on a new host:** `vm.sh setup`, `vm.sh serve-install`; the old files stay wherever the last pull put them.
- **Stop:** `vm.sh serve-ssh 'sudo systemctl disable --now ft2-quotes.service'`.
- Nothing reads these files for a decision: they are a fetch log until a registration names them (PLAN §8); joining them to
  a fill of R91 / R93 / R98 / R99 before those reads is a look at F6 and is forbidden.

## Identity checks (the build is not done until these pass)

1. **Replay (before go-live):** `ft2 serve replay` on the work VM runs the live path — refit at the harness's block
   starts, JSON model saved and reloaded, one grid bar at a time on the tail of the market, the ledger's book rule —
   over F3+F4 and diffs it against R16's `forecast.parquet` (every `f_bps` and `sigma_h` cell within 1e-6, NaN with NaN)
   and `decisions.parquet` (the same accepted set: t, symbol, side, size). Result in `output/serve/replay/replay.md`
   and PLAN P7. **Run 2026-09-25 on the work VM: PASS** — 11,592 grid bars, 139,104 cells, max |Δ f_bps| 1.5e-10,
   max |Δ σ_h| 1.2e-10, 1,753 taken in both and identical, 7.5 minutes. On synthetic data the same identity is a unit test (`test_replay_reproduces_the_harness_forecasts_and_decisions_exactly`).
2. **Monthly check (live):** above; `taken_differ` and `cells_differ` must be 0 after explanation.

## The all-names liquidation recorder (`ft2-liq`) — a fourth job on this host, independent of the others

PLAN P8 decision CX2 (2026-11-19): Binance's archive has no liquidation file for USDT-margined contracts, so forced orders can
only be recorded live. Installed 2026-11-19 by `vm.sh serve-install` (the same script, idempotent — this IS the reinstall step):

- **Unit:** `ft2-liq.service` (`Type=simple`, `Restart=always`, `Nice=10`, `MemoryMax=100M`, enabled at boot) runs
  `~/ft2-venv/bin/python ~/fluxtrader2/scripts/liq_live.py` — standard library only (its own small websocket client). ONE
  socket to `wss://fstream.binance.com/market/ws/!forceOrder@arr`. **The path matters:** probed 2026-11-19, the legacy
  `/ws/…` and `/stream?streams=…` paths accept the socket and send nothing. If the rows stop while the service is `active`
  with no errors for a day, probe the path first (`FT2_LIQ_URL=… FT2_LIQ_PROBE=100 FT2_ROOT=/tmp/x python3 scripts/liq_live.py`).
- **Files (never under `output/serve/`):** `data/raw/external/binance_liq_live/liq_<YYYYMMDD>.csv.gz` —
  `recv_ms, event_ms, symbol, side, type, tif, qty, price, avg_price, status, last_qty, cum_qty, trade_ms` (`side` is the forced
  order's: SELL = a long liquidated); `output/liq_live/recv_log.csv` — one row an hour the service ran, also without a
  liquidation: `hour_utc, rows, connects, errors, last_error`.
- **Health:** `vm.sh serve-status` — the `liq (CX2)` line: `active`, the last finished hour's row, the folder's size. An hour
  with `connects` > 0 or `errors` > 0 had a gap (the socket is re-opened every 23 h — one `connects` a day is normal; after an
  error 5 s later; after 10 min without any frame). What was pushed while the socket was down is gone.
- **Backup:** `vm.sh serve-pull-liq` (rsync, never deletes on the host) with the monthly serve check — the files are small.
- **After a code change to `liq_live.py`:** `vm.sh serve-install` restarts the service (a gap of seconds; it also restarts
  `ft2-quotes`, one or two polls).
- **Reinstall on a new host:** `vm.sh setup`, `vm.sh serve-install`.
- **Stop:** `vm.sh serve-ssh 'sudo systemctl disable --now ft2-liq.service'`.
- Nothing reads these files for a decision: they are a fetch log until a registration names them (PLAN §8); joining them to a
  price of F6 before the 2027-03-18 reads is a look at F6 and is forbidden.
- **Size and disk (measured over the first 7 minutes, 2026-11-19: 117 KB — ≈ 24 MB a day if that pace is typical; to be
  re-measured at the 2026-12-01 serve check from the `liq (CX2)` line):** at that rate the folder reaches ≈ 2.9 GB by
  2027-03-18, beside the quotes' 5.7 GB and R96's ≈ 4 GB on a disk with 15 GB free. If the disk line shows under 4 GB free
  before March: `vm.sh serve-pull-liq`, verify the laptop copies by size, then delete the host's OLDEST liquidation files
  by hand (they are small enough for the laptop; the quote files are not).

## The daily supply recorder (`ft2-supply`) — a fifth job on this host, independent of the others

PLAN P8 decision DF1 (2026-11-28): no documented free source serves a coin's circulating supply or market cap before the last
365 days (DE1's audit), so the series is recorded from now — point-in-time by construction. Installed 2026-11-28 by
`vm.sh serve-install` (the same script, idempotent — this IS the reinstall step):

- **Unit:** `ft2-supply.timer` → `ft2-supply.service`, `OnCalendar=*-*-* 23:40:10`, `Persistent=true`, `TimeoutStartSec=900`;
  runs `~/ft2-venv/bin/python ~/fluxtrader2/scripts/supply_live.py` — standard library only. Nine requests a day: CoinPaprika's
  `/v1/tickers` (one; the 2,000 largest coins) and CoinGecko's `/coins/markets` pages 1…8 (15 s apart; a 429 waits 60 s, 120 s,
  180 s and tries again). About three minutes.
- **Files (never under `output/serve/`):** `data/raw/external/supply_live/coinpaprika_<YYYYMMDD>T<HHMM>Z.jsonl.gz` and
  `coingecko_<…>.jsonl.gz` — each source AS ANSWERED, one line a page; the name carries the minute the run started; never
  overwritten. `output/supply_live/fetch_log.csv`: `started_utc, done_utc, source, file, raw_bytes, raw_md5, coins, status` —
  one row a source a run.
- **Health:** `vm.sh serve-status` — the `supply (DF1)` line: the last two log rows (both `ok`, today's or yesterday's date,
  `coins` 2000) and the folder's size. A source that failed leaves `error: …` and no file; nothing is back-filled — that
  source's day is gone, the other source still holds it. Two failed days in a row from one source: look at the answer by hand
  (`curl -s https://api.coinpaprika.com/v1/tickers | head -c 300`) — a changed plan or path is the likely cause.
- **Known-at:** a value is known at its file's minute. A study deciding at 00:00 UTC of day d may use the file started on d−1.
- **Backup:** `vm.sh serve-pull-supply` (rsync, never deletes on the host) with the monthly serve check; ≈ 0.7 MB a day
  (≈ 250 MB a year) — no disk question.
- **A hand run** (`vm.sh serve-ssh 'sudo systemctl start ft2-supply.service'`) is harmless: its files carry their own minute.
- **Reinstall on a new host:** `vm.sh setup`, `vm.sh serve-install`; copy the last `serve-pull-supply` back into the same two
  folders if the history is to live on the host.
- **Stop:** `vm.sh serve-ssh 'sudo systemctl disable --now ft2-supply.timer'`.
- Nothing reads these files for a decision: they are a fetch log until a registration names them (PLAN §8); joining them to a
  price of F6 before the 2027-03-18 reads is a look at F6 and is forbidden. The table: `python -m ft2 supply live`.
- **A ONE-OFF beside it, not an install: the free year's fetch (`ft2 supply year`, DF1 ii)** ran on this host from 2026-11-28
  15:58 UTC as the transient unit `ft2-supplyyear` (CoinPaprika's free plan allows 60 requests an HOUR, so 647 coins take
  ≈ 10 hours — the always-on host, not the work VM; `MemoryMax=400M`, `Nice=19`). A transient unit is gone at its end and does
  not survive a reboot; it is resumable (the answers are kept under `data/raw/external/coinpaprika_hist/`) by the same line, run
  ON the host (`vm.sh serve-ssh`, then):
  `sudo systemd-run --unit ft2-supplyyear --uid=$(id -u) --gid=$(id -g) -p MemoryMax=400M -p Nice=19 -p WorkingDirectory=$HOME/fluxtrader2 -p Environment="PYTHONPATH=$HOME/fluxtrader2 PYTHONUNBUFFERED=1" -p StandardOutput=append:$HOME/fluxtrader2/output/logs/supplyyear.log -p StandardError=append:$HOME/fluxtrader2/output/logs/supplyyear.log $HOME/ft2-venv/bin/python -m ft2 supply year`
  Check: `systemctl is-active ft2-supplyyear; tail -3 ~/fluxtrader2/output/logs/supplyyear.log`. Its files come with `vm.sh serve-pull-supply`.

## Hyperliquid's `xyz` order books on the weekend sessions (`ft2-hlbook`) — a seventh job, UNREAD files

PLAN P8 decision EQ (Vadim's "recorder", 2026-12-28): the stock perpetuals' weekend fade may fit a second, larger book on Hyperliquid's
`xyz` markets, and what an order costs there cannot be had later — the venue's only published book history is in a requester-pays
bucket whose docs do not say these markets are in it. So this job records their books through the paper job's own weekend window.
**No order, no key: the venue's public `info` call. The files are opened by NO code until a registration or a decision of Vadim's
names the root** (`UNREAD.txt` sits in it). Code: `ft2/hlbook.py` (its header is the specification; it parses nothing of an answer);
tests: `tests/test_p8_hlbook.py`; the frozen list: `ft2/hl_xyz_names_20261228.csv` (27 markets — SPY and QQQ have none there).

- **Unit:** `ft2-hlbook.timer` → `ft2-hlbook.service`; the paper job's evenings (`OnCalendar=Sun,Mon *-*-* 17:10:00 America/New_York`,
  `OnBootSec=3min`); `Type=simple`, `Restart=on-failure`, `Nice=10`, `MemoryMax=400M`; runs `~/ft2-venv/bin/python -m ft2.hlbook run`.
  Outside a session it logs `no session now` and exits. The window is `wkpaper.session`'s (T1 − 30 min … the exit bar's close + 10 min).
- **One sweep every 30 s:** each market asked twice (`l2Book` as it stands — 20 levels a side — and at 4 significant figures), 54 calls,
  one keep-alive connection; a failed call is counted and skipped; HTTP 429 silences the job for a minute (the venue allows this
  address 1,200 weight a minute; a sweep is 108).
- **Files:** `data/raw/external/hl_xyz_book_live/book_<saturday YYYYMMDD>.tsv.gz` — a line: the instant the request was sent (ms),
  the market, 0 or 4, the answer's bytes; `output/hlbook/poll_log.csv` (a row a sweep), `output/hlbook/runs.log`.
- **Health:** `vm.sh serve-status` — the `hlbook (EQ)` line: weekends, the last one's sweeps (449–450 a plain session), answers ok
  (54 a sweep), failed, the median and the longest sweep in seconds (must stay under 30), the file's size; the service `inactive`
  between sessions. **A missed sweep or weekend is gone.**
- **Backup:** `vm.sh serve-pull-hlbook` (rsync, never deletes on the host) — the laptop's copy is as unread as the host's.
- **After a code change to `ft2/hlbook.py`:** `vm.sh serve-install` (it never restarts this service), then off-session
  `vm.sh serve-ssh 'cd ~/fluxtrader2 && PYTHONPATH=. ~/ft2-venv/bin/python -m ft2.hlbook rehearse'` — three sweeps into a temporary
  folder, counted, timed, deleted (it refuses inside a session).
- **Reinstall on a new host:** `vm.sh setup`, `vm.sh serve-install`; copy the last `serve-pull-hlbook` back into the same two folders.
- **The calendar** is the paper job's (`tradfi.closures`; its holiday list ends 2027-03-26 — see that section's last lines).
- **Stop:** `vm.sh serve-ssh 'sudo systemctl disable --now ft2-hlbook.timer'` (in a session also `sudo systemctl stop ft2-hlbook.service`).

## The weekend book on paper and the depth recorder (`ft2-wkpaper`) — a sixth job on this host, independent of the others

PLAN P8 decision EI1 (Vadim's "EI1", 2026-12-24): after R124 (the US stock perpetuals' weekend fade, confirmed early on 14 unseen
weekends) the one number between the result and a decision to trade it is what SIZE the book takes — and the order book past its
best quote can only be recorded live. So each weekend this job (a) writes the rule's positions with a timestamp before the entry bar
closes and (b) records every name's order book through the entry and the exit. **No order, no key: public calls only.** Code:
`ft2/wkpaper.py` (its header is the specification); tests: `tests/test_p8_wkpaper.py`. Installed 2026-12-24 by
`vm.sh serve-install` (the same script, idempotent — this IS the reinstall step).

- **Unit:** `ft2-wkpaper.timer` → `ft2-wkpaper.service`. The timer: `OnCalendar=Sun,Mon *-*-* 17:10:00 America/New_York` (the
  reopening is 20:00 New York winter and summer, so the timer's clock is New York's; Monday is for a holiday Monday) and
  `OnBootSec=3min` (after a reboot inside a session the run resumes). The service: `Type=simple`, `Restart=on-failure` (a crash
  resumes in 20 s), `Nice=5`, `MemoryMax=800M`, runs `~/ft2-venv/bin/python -m ft2 wkpaper run`. Outside a session the run prints
  `no session now; the next T1 is …` and exits in a second — that is what the other evening of each pair, a boot and a hand run do.
- **One session (≈ 4 h 10 min; T1 = the reopening − 2 h = 18:00 New York = 23:00 UTC in winter, 22:00 in summer):**

  | when | what |
  |---|---|
  | T1 − 50 min | the 29 names' closed 5m bars of the last 45 days by the kline call (2½–4 min; ≈ 2,000 request weight in all — 805 a minute measured at its end, of the 2,400 a minute the exchange allows this address) |
  | T1 − 30 min … the exit bar's close + 10 min | every 30 s: each name's order book (`/fapi/v1/depth`, 500 levels asked, kept to 250,000 USDT a side and never fewer than 20 levels; ≈ 9 s a sweep, weight 290) |
  | T1 + 8 s | the DECISION: the last bars, the feature by `ft2.tradfi`'s own functions, the fifth sold and the fifth bought; `on_time` if written before T1 + 5 min, else `late` (recorded, not a paper position taken on time) |
  | the exit bar's close + 10 min 20 s | the MARK: entry and exit closes, each cell's hedged move, funding inside the hold, and what a 10,000 / 25,000 / 50,000 USDT market order paid against the mid in the entry and the exit bar, walked through the recorded books |

- **Files (never under `output/serve/`, never under R110's root or folder):**
  `data/raw/external/binance_depth_live/depth_<saturday YYYYMMDD>.csv.gz` — `poll_ms, symbol, update_id, event_ms, tx_ms, n_bids,
  n_asks, bid_usd_all, ask_usd_all, bids, asks` (a side = `price:qty|…` from the touch, the exchange's own strings; `poll_ms` = the
  moment that name's request was sent; ≈ 6 MB a weekend). `output/wkpaper/<saturday>/`: `decision.json` (status, the host's clock and
  the exchange's, the names sold and bought, the md5 of the CSV), `decision.csv` (every cell: beta, the move, x, the side),
  `bars_decide.parquet` (the bars the decision saw, ≈ 10 MB), `costs.csv` (every name × entry / exit bar: half-spread, touch, the
  cost of each size on each side — label-free), `marks.csv` (every cell). `output/wkpaper/ledger.csv` (the positions, appended once
  a weekend), `depth_log.csv` (one row a sweep), `runs.log`. `output/wkpaper/replay/` is hand-made (`ft2 wkpaper replay`), never the ledger.
- **Health:** `vm.sh serve-status` — the `wkpaper (EI1)` line: weekends, the last one's status (`on_time` expected), cells (29) and
  positions (10), `marked True`, the sweeps (450 a plain session, `failed 0`, median ≈ 9 s), the file's size; then the service
  (`inactive` between sessions, `active` during one) and the log's last line. On a Monday morning expect a `mark …` line last. A
  `PAPER FAILED` line = the paper thread died (the depth went on); `late` = the host or the exchange was slow at T1; a weekend with
  no folder = the session never ran (`journalctl -u ft2-wkpaper -n 50`). **A missed sweep or a missed weekend is gone** — nothing
  is back-filled; a decided weekend left unmarked is marked by the next run (bars and funding stay on the exchange for months).
- **The address is shared** with P7's hourly runs and the quote recorder. A rate-limit answer (HTTP 429 / 418) silences this job's
  connection until the answer's Retry-After has passed (a minute if it names none): the sweeps in between are lost and logged in
  `depth_log.csv` (`failed`, `last_error`), nothing is hammered. A session's own load is ≈ 600 weight a minute.
- **Backup:** `vm.sh serve-pull-wkpaper` (rsync, never deletes on the host) after each weekend — the decisions' timestamps exist
  nowhere else. The table: `python -m ft2 wkpaper report` (the measured cost by size, then the positions weekend by weekend —
  described, no bar).
- **After a code change to `ft2/wkpaper.py`:** `vm.sh serve-install` (it never restarts this service: a session in progress keeps
  its code), then a rehearsal ON the host against the live exchange, in a scratch folder (≈ 26 min; its costs mean nothing, its
  decision and hedged moves are a passed weekend's own):
  `cd ~/fluxtrader2 && PYTHONPATH=. ~/ft2-venv/bin/python scripts/wkpaper_rehearse.py 2026-12-19 10 /tmp/wkreh` — hold
  `/tmp/wkreh/output/wkpaper/20261219/marks.csv` against R124's cells of 2026-12-19 (the same ten positions, `hA` equal), then
  delete the folder. Not during a session, and not in the minutes of P7's hourly runs if it can be helped (one address, one weight).
- **Reinstall on a new host:** `vm.sh setup`, `vm.sh serve-install`; copy the last `serve-pull-wkpaper` back into the same two
  folders (or the ledger starts over and `pending` re-marks nothing). The host needs its timezone data (`/usr/share/zoneinfo`,
  Debian's default) for the timer and for the calendar.
- **The calendar ends with the holiday list.** A session is found by `tradfi.closures`, whose `US_HOLIDAYS` ends 2027-03-26. The
  first weekend it would get wrong is Memorial Day's (2027-05-29: the reopening is Monday, the list says Sunday). The list is
  R110's code and is not edited before the F6 session; **in that session (April), after R110's read, extend it — or stop this
  timer.**
- **Stop:** `vm.sh serve-ssh 'sudo systemctl disable --now ft2-wkpaper.timer'` (a session in progress: also `sudo systemctl stop ft2-wkpaper.service`).
- These weekends are R110's twelve remaining ones, watched as they happen (R124's Licenses line says so; April's R110 is read by its
  own frozen code and its own fetch, and its Result says its weeks were watched). Nothing here is a registered statistic, no file
  of this job is read by R110, and nothing may be written under `data/raw/external/binance_tradfi/` or `output/tradfi/r110/`.
  Another lead, exit, fifth, beta, size or side tried on these positions is a variant on R110's cells and is forbidden.
