# Funding carry on the twelve — a study of income that is not a forecast (fluxtrader1)

**Status: C1 🔵 REGISTERED 2026-11-28 on Vadim's "Yes, go with funding carry" — written before any
code and before any funding number of ours was read. Nothing served changes on this read.**

Why this document exists: the directional model's forward test cannot answer "does it earn" in
useful time (BACKLOG "Right now", 2026-11-28 discussion). Vadim asked what else the rails could
carry. Carry is the first candidate whose income is *paid by the exchange's rules*, not predicted,
so history can be read almost as accounting.

---

## C1 — the registration

### In plain terms

A perpetual future never expires; to hold its price near spot the exchange makes one side pay
the other a **funding rate** every few hours. When leveraged buyers dominate, longs pay shorts.
The trade: **buy a coin on spot, short the same quantity on the perpetual.** The two price moves
cancel; what is left is the funding collected, minus four fees (in and out on two legs), minus
or plus the small change in the spot–perp gap between entry and exit.

The question: **on our twelve pairs, after fees, what would that have paid on the money
committed — over four years and over the last twelve months — under one simple rule fixed
today?** Vadim's bar, his words 2026-11-28: "10 % a year, who would trade for it at all, isn't it
simpler to put money in bank?" The gate below is built on that.

### Data, fixed now

Binance's public archive (`data.binance.vision`, sha256-verified, monthly files), fetched in the
`ml_analysis` container — no collector table, no model, no dump:

| series | archive path | use |
|---|---|---|
| funding events | `futures/um/monthly/fundingRate/<SYM>/` | rate and stamp of every settlement |
| perp 1h klines | `futures/um/monthly/klines/<SYM>/1h/` | perp entry/exit price, funding-time price, the hold's high |
| spot 1h klines | `spot/monthly/klines/<SPOT>/1h/` | spot entry/exit price |

- **Pairs:** the twelve served (`archiveoi.DEFAULT_PAIRS`). Spot symbol = the perp's, except
  `1000PEPEUSDT` ↔ spot `PEPEUSDT` × 1000. Existence of all three series checked 2026-11-28 on
  2026-10 (file listing only, no value read).
- **Span:** 2023-01 → 2026-10 (the archive's last complete month). A pair enters on the first
  day all three series exist for it. **The recent year = 2025-11-01 → 2026-10-31.**
- A pair-day is tradable only when both 1h bars at the decision hour exist; a missing bar
  blocks entry that day and delays an exit to the next day with both.

### The accounting, per position — fixed now

Quantity `q = 1 / S0` on both legs (one dollar of spot bought, the same number of coins shorted).

- **gap** = `q · [(S1 − S0) − (P1 − P0)]` — spot and perp prices at entry (0) and exit (1);
- **funding** = `Σ rate_i · q · P_i` over settlements stamped after entry and at or before exit,
  `P_i` the perp 1h open at the settlement hour (the archive's funding file carries no mark
  price); a positive rate is income to the short, a negative one is paid;
- **fees** = `(f_spot + s) · q·(S0 + S1) + (f_perp + s) · q·(P0 + P1)` with **f_perp 5.0 bps**
  (the account's taker rate, verified 2026-09-10, REAL_MONEY_TRACK §5), **f_spot 10 bps**
  (Binance's published base spot rate — NOT verified on the account; a prerequisite of
  building, not of this read), **s 2 bps a leg** for the half-spread at an hourly open (an
  assumption). Base round trip ≈ **38 bps of notional**. Described beside: 60 bps.

Daily marking: every open position is marked at each day's decision hour, so any window's
result is a sum of days and a position straddling a boundary is split by time, not assigned.

**Capital convention (primary): two dollars of capital per dollar of spot** — one buys the
coin, one sits as margin behind the short (the perp price must roughly double before
liquidation). Described beside: 1.5 dollars (margin 50 %). **Idle capital earns nothing.**

### The arms — the list is the registration

- **A — always on (descriptive, no gate).** Each pair held from its first day to the span's
  end. Printed per pair and per calendar year: gross funding per dollar of notional,
  annualised; the share of settlements that were negative. This is "what the structure paid".
- **B — the rule (the gate).** One decision a day at **01:00 UTC**, on settlements stamped at or
  before 00:30 UTC that day; trades at the 01:00 bar's open on both legs.
  - `a7` = the pair's summed funding rate over the trailing 7 days × 365/7.
  - **ENTER** when `a7 ≥ 15 %` a year — the level at which seven days of funding repay the
    round trip. **EXIT** when `a7 < 5 %` — funding no longer pays above what idle cash earns.
  - **Four slots**, a quarter of the capital each. When more pairs qualify than slots are
    free, the highest `a7` first; a held position is never replaced, only exited by its rule.
  - **Margin stop:** if a perp 1h high reaches 1.5 × the entry price, the position closes at
    the next hour's open on both legs (fees paid); re-entry by the rule from the next decision.
- Described beside B, not gated: slots 2 / 6 / 12; enter 10 % and 25 %; the 60-bps cost; the
  1.5-dollar capital convention. A table, read after the gate.

Nothing is fitted: the two thresholds come from the fee arithmetic above, written before a
funding number was read.

### The statistic and the rule

**S = arm B's net result ÷ total capital ÷ years, simple (no compounding; slot size fixed)**, at
base cost and the primary capital convention — on the full span, and on the recent year.

- **WORTH BUILDING** iff S ≥ **15 % a year on the full span AND on the recent year**.
- **NOT WORTH BUILDING** iff S < **8 % a year on the recent year**, whatever the full span says —
  the recent year is the market we would trade into.
- **MARGINAL** otherwise — the numbers go to Vadim; nothing is built.

Why 15 and 8: a bank or T-bill dollar rate taken as roughly 4–5 % (an assumption, not looked
up); the trade keeps all of its capital on one exchange and costs a spot leg in the executor,
so the premium over a bank has to be plain, not arguable.

Printed with S, described: per calendar year; share of days with any position and mean slots
used; number of round trips and mean hold; the result per dollar-year *deployed*; the worst
peak-to-trough of the daily curve on capital; margin stops fired; the largest rise of the perp
above entry inside any hold; gap and funding and fees as three separate sums.

### Harness checks, before any number is read (falsifiable)

Planted tests on made-up series (`tests/test_carry.py`): (1) flat prices, 0.01 % every 8 h →
arm A's gross = 10.95 % a year on notional, and one round trip costs exactly the registered
fees; (2) spot and perp moving together by any path → gap zero; (3) a positive rate is income,
a negative one a cost; (4) no look-ahead — changing every value after a decision does not
change that decision; (5) the margin stop fires at the bar after the high and not before;
(6) slots: the highest `a7` first, a held position never replaced. Data checks printed before
the result: settlements per pair-month against the stated interval, gaps in both kline sets,
the median |spot − perp| gap per pair (a pair above 50 bps median is named, not dropped).

### What each outcome licenses

- **WORTH BUILDING** → *writing* a build registration: the spot leg in the executor, the spot
  fee read from the account, wallet transfer and a margin monitor, pilot-sized. Nothing is
  built on this read.
- **NOT WORTH BUILDING** → carry on the twelve is closed. A wider universe (funding is usually
  richer on smaller coins, with thinner books and wider gaps) is a separate registration with
  its own costs — not a re-cut of this one.
- **MARGINAL** → Vadim's decision, with the table.

### Expectation, recorded before the run

**NOT WORTH BUILDING, or MARGINAL at best.** The full span should be lifted by 2024's two hot
phases; the recent year I expect near the 0.01 %-per-8 h baseline (≈ 11 % a year on notional,
≈ 5.5 % on capital before fees) with the rule in the market well under half the time — S on the
recent year somewhere in 2–8 %. Arm A should show the majors paying close to the baseline and
the smaller pairs more volatile in both directions.

### Contamination, stated

No funding number of ours has been read for this purpose; the collector's `funding_rates` table
and X14's premium file were not opened. What I carry in is general knowledge: the 0.01 %
baseline, and that early and late 2024 were hot. The thresholds were not chosen from data.

### Code, planned (none written)

`ml/train/m3/carry.py` — `fetch` (archiveprem's shape: cached, sha256-verified, resumable) and
`read`; the `m3 carry` command; `ml/train/tests/test_carry.py`.

### BUILT 2026-11-28 (Claude) — mechanical choices fixed before the first real number

`ml/train/m3/carry.py`, `m3 carry fetch|read`, `ml/train/tests/test_carry.py` (10 green in
`ml_analysis`, on made-up series; no archive file opened). Choices the registration left open,
each written here before the fetch:

- **Arm A's basis:** the summed rate per dollar of *current* notional (a position re-sized to
  one dollar at every settlement), annualised over the pair's hours in that year — price-free,
  so it is the structure's pay and nothing else.
- **The span's end:** every position still open at the last decision is closed there at that
  hour's opens, fees paid (reason `end`). No entry is made at the last decision.
- **The full span's years** = every day from the grid's first to its last decision, the seven
  days before any `a7` exists included (capital idle at zero).
- **`a7` is valid** only when the pair has all three series for the whole trailing 168 hours.
- **A settlement in the same hour as a trade:** not received by a position entered in that
  hour, received by one exited in it ("after entry, at or before exit"). Settlements land on
  00 / 04 / 08 … UTC and decisions on 01:00, so this binds only on a margin-stop exit.
- **A missing bar at a decision:** no entry; a rule exit waits for the next decision with both
  bars; the day's mark is skipped (its change lands on the next marked day). A funding price
  missing at a settlement hour takes the perp's last known open.
- **The margin stop** reads every perp 1h high from the entry bar on; the close is at the
  first later hour with both opens.
- **The 60-bps variant** raises the per-leg slippage to 7.5 bps (fees unchanged).
- **Ties in `a7`** are broken by symbol name.

### Commands

```sh
./scripts/m3.sh tests/test_carry.py                 # the planted tests, first
./scripts/m3.sh -m m3 carry fetch                    # ≈ 1,600 small files
./scripts/m3.sh -m m3 carry read | tee logs/c1_carry_20261128.log
```
