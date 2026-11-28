# Funding carry on the twelve — a study of income that is not a forecast (fluxtrader1)

**Status: C1 🟢 READ 2026-11-28 — NOT WORTH BUILDING; carry on the twelve is CLOSED** (result
block at the end; `logs/c1_carry_20261128.log`). The rule earned **+2.13 % a year on capital over
2023-01 → 2026-10 and −0.04 % on the recent year** against bars of 15 % and 8 %. Funding on these
pairs fell from a median +13.6 % a year on notional in 2024 to +1.0 % on the recent year.
Registered the same day on Vadim's "Yes, go with funding carry", before any code and before any
funding number of ours was read (`082b894`; code `48e5693`). Nothing served changes.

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

### RESULT, read 2026-11-28 (`logs/c1_fetch_20261128.log`, `logs/c1_carry_20261128.log`; `output/archive/carry/c1_trades.parquet`): **NOT WORTH BUILDING**

**Data.** 1,526 archive files, sha256-verified; grid 2023-01-01 → 2026-10-31 23:00 UTC (33,600
hours). Every pair's settlements cover its hours on the grid exactly (8 h on eleven pairs, 4 h on
HYPE); no perp gap, one missing spot hour on ten pairs; median |spot − perp| 4.5–9.8 bps, none
flagged. HYPE's spot series starts 2026-09-24, so it is in the study for five weeks only.

**Arm A — what the structure paid** (gross funding per dollar of notional, a year):

| | 2023 | 2024 | 2025 | 2026 (to 10-31) | recent year |
|---|---|---|---|---|---|
| median pair | +8.2 % | +13.6 % | +3.8 % | +1.5 % | **+1.0 %** |
| BTC | +7.9 % | +11.9 % | +5.1 % | +3.1 % | |
| best / worst pair, recent year | | | | | +5.1 % (HYPE, 5 weeks) / −7.3 % |

The share of negative settlements rose from 4–23 % in 2024 to 20–46 % in 2026. The 0.01 %-per-8 h
baseline (10.95 % a year) that the expectation leaned on was not paid in 2025 or 2026 on any
pair held through.

**Arm B — the rule** (base cost, two dollars of capital per dollar of spot, idle at zero):

| | S, a year on capital |
|---|---|
| full span | **+2.13 %** |
| recent year (2025-11-01 → 2026-10-31) | **−0.04 %** |
| 2023 / 2024 / 2025 / 2026 | +2.72 / +5.38 / +0.10 / −0.05 % |

33 round trips, mean hold 45 days; a position on 37 % of days, 1.06 of 4 slots in use on
average; **+8.0 % per dollar-year deployed**; worst peak-to-trough 0.16 % of capital. Sums on
capital over the span: funding +9.55 %, gap +0.25 %, fees −1.63 %. **Verdict by the registered
rule: the recent year is under 8 % → NOT WORTH BUILDING.**

**Why, in two facts.** (1) The entry level was met on 25 % of pair-days in 2024, on **none in
2025** and on 0.2 % in 2026 (the recent year's highest `a7` anywhere: 18.2 %) — the rule's two
trades of the recent year, both PEPE, lost their fees. (2) Even in 2024, the best year, the rule
paid 5.4 % on capital: the hot spells are short, capital sits idle between them, and half of every
deployed dollar is margin.

**The margin stop is not a detail: 14 of the 33 positions were closed by it** (the perp rose 50 %
above entry; largest rise inside a hold 62.9 %). High funding and a rallying coin are the same
event, so the short's margin is under the most stress exactly when the trade pays. No stop cost
a gap (spot and perp moved together), but each cost a round trip of fees and a day out.

**Beside the gate (not gated):** slots 2 / 6 / 12 → +2.30 / +1.95 / +1.65 % full, −0.08 … −0.01 %
recent; enter 10 % → +2.65 % / −0.11 %; enter 25 % → +1.50 % / 0.00 %; cost 60 bps → +1.88 % /
−0.09 %; capital 1.5 → +2.84 % / −0.05 %. No cell of the table reaches a bank's rate on either
window.

**Checked after the read:** one rule-exit trade (AVAX, 2023-01-19 → 03-10) recomputed by hand
from the three raw files — funding 0.017913, gap 0.001268, fees 0.003623 per dollar of spot, the
engine's figures to the sixth decimal.

**Against the expectation:** NOT WORTH was expected, on a recent year of 2–8 %; it came in at
zero. What I had wrong: I assumed the baseline rate was still being paid.

**What this closes and what it does not.** Carry on the twelve served pairs is closed — on the
letter and with no variant near the bar. Not tested here and not licensed by this read: a wider
universe of smaller coins (richer and more negative funding, thinner books, wider gaps — a
separate registration with its own costs), and other venues. The read also says something about
the directional model's own costs: a short held through 2026 on these pairs paid or received
almost nothing in funding, so funding is not a hidden drag on the paper ledger's shorts.

---

## C2 — the funding of every Binance perpetual: is carry dead everywhere, or only on the twelve?

**Status: 🟢 READ 2026-11-28 — CARRY ON BINANCE CLOSED** (result block at the end of this section;
`logs/c2_wide_20261128.log`): the median perpetual paid a short −1.75 % a year over the recent
year, one steady payer sits in the top 150 by size, and last month's best payers among the top
150 averaged −14.7 % the next month. Beside the verdict: 51 steady payers exist among the
smallest perpetuals, and 51 of those 52 symbols have **no Binance spot market** — nothing to buy
against the short. Registered the same day on Vadim's "yes go", after C1's read and before any
code or any number outside the twelve (`c9138fe`; code `75ab009`). A look, not a strategy test:
no rule is traded, no fee is charged.

### In plain terms

C1 found that shorts on our twelve pairs collected about 1 % a year over the last twelve months.
Small coins often have much larger funding, in both directions. This reads the same raw number —
what a short would have collected, per dollar of position, per year — for **every USDT-margined
perpetual in Binance's archive, delisted ones included**, and asks two things: how many coins
still pay well *steadily*, and whether last month's best payers are still paying the next month
(a coin has to be picked before it pays, not after).

### Data, fixed now

- **Symbols:** every directory under the archive's `futures/um/monthly/fundingRate/` whose name
  ends in `USDT` and holds no `_` (919 plain names plus a few non-Latin ones on 2026-11-28; the
  listing was read for names only). Delisted symbols stay in — the archive keeps their files.
- **Funding:** the monthly files 2024-01 → 2026-10, sha256-verified. **Volume:** the perp's 1d
  klines for 2025-11 → 2026-10, used only to rank symbols by size.
- **Windows:** 2024, 2025, and the recent year (2025-11-01 → 2026-10-31), the one that decides.
- **A symbol's funding in a window** = its summed settlement rates × 365 ÷ the days from its
  first to its last settlement inside the window (arm A's basis: per dollar of current notional,
  gross). It counts in a year window with ≥ 180 such days, in a calendar month with ≥ 20.
- **Size tier:** rank by the recent year's median daily quote volume — 1–50, 51–150, 151+.

### Measurements — the list is the registration

1. **The spread across symbols**, per window and per size tier: quartiles, the 90th percentile,
   the share of symbols at ≥ 10 % and ≥ 20 % a year, and at ≤ −10 % (the mirror trade, which
   needs the coin borrowed — described, not pursued).
2. **Steady payers, recent year:** symbols with funding ≥ 20 % a year AND a positive sum in at
   least 9 of their months AND ≥ 180 days. Counted per tier and listed with their volume.
3. **Does it last?** For each month of the recent year: the Spearman rank correlation between
   that month's funding and the next month's across symbols; and **the next-month funding of the
   tenth of symbols that paid most this month** (equal-weighted mean, a year), in the top 150 by
   size and in all. This is the gross of "hold last month's best payers" — the simplest rule
   that picks before it is paid.

### The reading rule, written now

- **CARRY ON BINANCE CLOSED** iff, on the recent year, the median symbol is under 5 % a year AND
  fewer than 10 steady payers sit in the top 150 by size AND the top tenth's next-month funding
  (top 150) is under 20 % a year.
- **WORTH A COSTED STUDY** iff at least 10 steady payers sit in the top 150 AND that next-month
  figure is at or above 20 % a year. It licenses *writing* a C3 with real costs — whether each
  coin has a spot market at all, its spread and depth, the margin stop that closed 14 of C1's 33
  positions — and nothing else.
- **UNCLEAR** otherwise — the table goes to Vadim.

Why 20 %: gross on notional halves on capital (C1's convention) before any fee, so 20 % here is
the least that could reach C1's 8 % floor after costs.

### What this cannot say, stated now

No fees, no spot leg (many small perpetuals have no Binance spot market, and without one there
is no trade), no price path. A coin that pays 50 % a year while rising fivefold is a margin
problem, not an income. A pass here is a reason to look, never a result.

### Expectation, recorded before the run

**CLOSED, or UNCLEAR on the persistence figure.** The median symbol near zero or negative; a
handful of steady payers, mostly outside the top 150; last month's best payers still positive
the next month but well under 20 %. I was too optimistic on C1 by the width of the baseline, so
this is held loosely.

### Contamination, stated

C1's numbers on the twelve are known (recent-year median +1.0 %). The thresholds above were set
knowing those and no number of any other symbol.

### Code, planned (none written)

`carry.py`: the archive listing, `wide-fetch`, `wide-read`; tests beside C1's.

### BUILT 2026-11-28 (Claude) — mechanical choices fixed before the first wide number

`carry.py` (`wide_symbols`, `wide_fetch`, `window_funding`, `size_rank`, `monthly_table`,
`steady_payers`, `persistence`, `c2_verdict`, `wide_read`), `m3 carry wide-fetch|wide-read`,
four planted tests beside C1's ten (14 green in `ml_analysis`; no wide file opened).

- **Days in a window** = first-to-last settlement with the fencepost restored (× n ÷ (n − 1)),
  so a full year of 8-hour settlements counts as the full year.
- **A settlement's window** is decided by its stamp rounded to the hour, `[start, end)`.
- **Size tiers apply to every window by the recent year's rank** — a 2024 row's tier is where
  the symbol stands now; a symbol with no recent-year volume is in "all" only.
- **Positive months** are counted over every calendar month in which the symbol settled.
- **The top tenth** = ⌊n ÷ 10⌋ symbols (at least one) among those with both months valid (≥ 20
  days each). A symbol delisted the next month drops out of that pair — the read is therefore
  slightly kind to the rule, said here before it is read.
- **The verdict's persistence figure** = the mean over the eleven month pairs of the recent
  year, top 150 by size.
- **A self-check printed first:** the twelve's recent-year median, to be compared with C1's.

```sh
./scripts/m3.sh tests/test_carry.py
./scripts/m3.sh -m m3 carry wide-fetch | tee logs/c2_fetch_20261128.log
./scripts/m3.sh -m m3 carry wide-read  | tee logs/c2_wide_20261128.log
```

### RESULT, read 2026-11-28 (`logs/c2_fetch_20261128.log`, `logs/c2_wide_20261128.log`): **CARRY ON BINANCE CLOSED**

**Data.** 924 symbols listed, 24,462 files, every one sha256-verified; 912 symbols with
settlements 2024-01-01 → 2026-10-31 (2.30 M settlements), 896 ranked by recent-year volume; 4
settlements outside ±3 %. Self-check: the twelve's recent-year median reads +1.04 % here, C1's
figure.

**1. The spread** (gross funding to a short, a year; symbols with ≥ 180 days in the window):

| window | n | p25 | median | p75 | p90 | ≥ 20 % | ≤ −10 % |
|---|---|---|---|---|---|---|---|
| 2024 | 293 | +10.8 % | +13.5 % | +16.0 % | +18.3 % | 5 % | 2 % |
| 2025 | 450 | −13.0 % | +0.8 % | +5.8 % | +11.0 % | 5 % | 28 % |
| **recent year** | 563 | −23.1 % | **−1.75 %** | +5.6 % | +20.3 % | 10 % | 37 % |
| recent, size 1–50 | 37 | −0.9 % | +2.5 % | +4.6 % | +11.2 % | 0 % | 8 % |
| recent, size 51–150 | 76 | −9.1 % | −0.9 % | +4.7 % | +9.7 % | 5 % | 25 % |
| recent, size 151+ | 447 | −27.1 % | −3.3 % | +6.2 % | +23.1 % | 12 % | 41 % |

2024 paid nearly every coin 11–16 %. Since 2025 the typical coin pays nothing and more than a
third of coins charge the short over 10 % a year: the market has turned from "longs pay" to
"mostly shorts pay", most of all on small coins.

**2. Steady payers, recent year: 52 — none in the top 50, one in 51–150, 51 beyond rank 150**
(+24 % … +81 % a year; median daily perp volume $0.6–7.8 M). They are steady by more than the
rule asked: most are positive in 12 of 12 months.

**3. Does it last?** The rank correlation between one month's funding and the next is 0.59 (top
150) and 0.65 (all) — funding is persistent. But in the top 150 the tenth that paid most
(+31.7 %) paid **−14.7 % the next month on average** (median of the eleven months +10.2 %, eight
positive; three months of −59 … −155 % carry the mean). Across all symbols the same tenth paid
+21.7 % the next month (median +19.5 %, ten of eleven positive) — the micro-caps again.

**Verdict by the registered rule:** median −1.75 % (< 5 %), one steady payer in the top 150
(< 10), the top tenth's next month −14.7 % (< 20 %) → **CARRY ON BINANCE CLOSED.**

**Checked after the read (not registered, names only):** of the 52 steady payers **one** has a
spot directory in Binance's archive (币安人生USDT); 83 of the top 150 perpetuals do. The steady
payers' funding over 2026-08 → 10 is still a median +29.8 %, 81 % of them at ≥ 20 %. Read
together: the funding stays high on exactly the coins where the trade cannot be closed on
Binance — there is no spot coin to buy against the short, so nobody competes the rate away. The
pay is the price of that obstacle, not free income.

**Against the expectation:** CLOSED was expected and the median near zero was right; wrong on the
count — "a handful" of steady payers was 52 — and on their shape (steadier than expected, and
the all-symbols persistence figure cleared 20 %).

**What this closes and what it leaves.** Carry as a Binance-only trade is closed on every size
tier that has a spot market. What it leaves is a different object, not licensed by this read
and not a re-cut of it: shorting a micro-cap perpetual on Binance against the same token bought
*somewhere else* (another exchange or on-chain). That is a study of where those tokens trade,
their depth there, moving collateral between venues, and the margin stop — on coins that can
rise fivefold in a week. Vadim's decision whether to look.
