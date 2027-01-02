# M3-5 — the rule, wired to the executor

*Written 2026-08-28, when the integration was built. This is the record of **what runs**,
**how to run it**, **how to read what it produces**, and — the part that matters most —
**every place the live rule differs from the backtested one**. It is not a protocol: M3-5 is
an integration step, not a search, and M3_PROTOCOL §0 forbids re-tuning the policy against
the evidence that chose it. The one thing here that IS pre-registered is §4, the A/B, because
that produces new numbers.*

**Related:** [M3_PLAN.md](./M3_PLAN.md) §2 M3-5 (the specification) · §3.1 (where the gate
lives) · §0.8 (why signal liveness is on `/health`) · [M3_2_RESULTS.md](./M3_2_RESULTS.md) §D1
(the rule that was selected) · [M3_4_RESULTS.md](./M3_4_RESULTS.md) (the costs it is charged) ·
[BACKLOG.md](./BACKLOG.md)

---

## §0 — In plain language, before any jargon

A **basis point (bps)** is one hundredth of one percent, so 100 bps is 1%. **Crossing the
spread** means taking whatever price is on offer for an instant fill; **resting** means posting
an order and waiting for someone to come to it. **Gross** is before trading costs, **net** is
after. A **paper trade** is a trade we write down and score but never send to an exchange.

### What was built

Before this, M3's output was a rule in a Python file. Nothing in the running system called it,
so we could not tell whether it obeyed the risk limits, and we were not accumulating any new
evidence about whether it works. Now:

Every five minutes the model scores each of the twelve pairs we trade (eight until 2026-08-29).
Each score is written down. Any score at or above **0.6319** — a fixed number, which is where
the most confident 2% of the evaluation period began — is traded: long or short as the model
says, sized between **one third and five thirds** of a base position depending on how violent
the last 24 hours of Bitcoin have been, held for **four hours**, then closed. Every trade is charged the **real** cost of crossing the
spread on that specific pair, as measured in M3-4 — 8.0 bps round trip on Bitcoin, 14.1 on
WLDUSDT. Nothing is sent to Binance: it is all paper.

Alongside it, a second paper ledger runs the **control**: trade every signal the model's own
gate approves, at flat size, same four-hour hold, same costs. Comparing the two says what the
policy's coverage-and-sizing rule is worth over the raw signal.

### Can it trade profitably? — still the same answer, and it has not changed

**Not certifiably, and this milestone was never going to change that.** The offline edge is
real (+15.0 bps per trade net of the 14-bps cost that was assumed at the time, and better now
that the true cost is measured at 9.84), but 253 days of history holding roughly 220
independent trading days cannot establish a 15-bps-per-trade effect, and re-analysing those
same days never will. **Only forward time produces new independent days**, and this is the
machine that collects them. What M3-5 delivers is the collection, not the verdict.

### Two things to expect that look like faults and are not

*Rewritten 2026-08-31 by the freeze — the first item used to say the opposite.*

1. **It trades from its first bar; there is no warmup.** Entry is by a **fixed** confidence
   cut (0.6319), derived offline over the served checkpoint's whole evaluation split, so it needs no
   population to rank against. `/api/health` reports `"warm": true` immediately and always.
   ⚠️ Until 2026-08-31 entry was by a *trailing* rank and the policy did sit out its first
   ~2,016 bars; that rule was measured, cost the edge its sign, and was retired
   ([M3_FIDELITY_RESULTS.md](./M3_FIDELITY_RESULTS.md)). Any document still describing a
   warmup is stale.
2. **It may then not trade for weeks.** The strategy only fires in volatile markets, and the
   market has been the calmest of the whole evaluation period since July — **the served
   checkpoint has produced no gated signal since 2026-06-29**, and August's confidence never
   exceeded 0.569 against the 0.6319 cut, so the validated rule takes **nothing** all month.
   That is the strategy correctly sitting out. It is exactly why `/api/health` and the
   dashboard report the cut in force beside a trailing diagnostic: so that correct silence is
   visible as correct, and so a reader can see *how far* below the cut the market is rather
   than guessing.

---

## §1 — What runs

| module | what it is |
|---|---|
| `Trading.Policy` | The rule, pure and stateless: the coverage cut, the quintile edges, the 1/3..5/3 size ladder, the 4h hold, and `decide/3`. **The rule exists here and nowhere else.** |
| `Trading.ExecCost` | M3-4's measured per-pair crossing cost. No maker branch, no queue model — see §3. |
| `Trading.Regime` | `btc_absret_1d`, rebuilt from Binance klines so a redeploy costs no warmup. ⚠️ Since 2026-08-31 the quintile edges it serves are **frozen constants**, not its trailing 30-day ones; the trailing ones remain as a drift diagnostic. |
| `Trading.Ledger` | `policy_bars` (the forward evidence, and the population the drift diagnostic ranks over — no longer the rule's own population) and `paper_trades` (both arms of the A/B), plus the scoring. |
| `Trading.PolicyEngine` | The loop: bar → rank → decide → risk check → order → 4h timer → close. |
| `Trading.RiskManager` | The hard limits, rewritten. Position cap, notional ceiling, daily loss, leverage. |
| `Trading.Executor` | The order path. Crossing only. Paper in `simulation` mode. |
| `GET /api/health` | Signal liveness, the current coverage cut, named skip reasons, both arms of the A/B. |
| `mix flux.fee_tier` | Checks the account's real commission rate against what every M3 number assumes. |

### The path a bar takes

```
SignalEngine polls inference every 30s
  -> PolicyEngine tick (30s)
     -> key the signal on the CLOSED bar it scored (bar_open_time)   one decision per bar, on the tick it is first served (§4.5; until 2026-10-21 the wall clock floored to the grid)
     -> INSERT into policy_bars (idempotent)                the population the 2% cut is taken over
     -> Ledger.coverage_threshold/3                         the k-th largest of the trailing 14 days
     -> Policy.decide/3                                     the rule
     -> RiskManager.check/1                                 hard limits, never bypassed
     -> Executor.open/3                                     crossing; a paper row in simulation
     ... 48 bars later, on the tick the EXIT bar (bar_ts + 240 min) is first served ...
     -> Executor.close/2 at that bar's close -> RiskManager.release/0 + record_close/1
```

The control arm branches off after `Policy.decide_flat/3` and goes straight to the
ledger: it is a measurement arm and never produces an order (§4).

---

## §2 — How to run it, and how to read it

✅ **Deployed to `fluxtrader-1` on 2026-08-28. The forward test is running and the clock has
started.** B4's collector fixes went out with it and are verified
([BOOK_ERA_PLAN.md](./BOOK_ERA_PLAN.md) §2 B4). The migrations ran at boot.

⚠️ **The host port differs between the two stacks.** Locally compose maps the app to **4001**;
on `fluxtrader-1` it maps to **4000**. Both are container port 4000. Using 4001 on the VM gets
a bare `Connection refused`, which reads exactly like a dead app.

```sh
# on fluxtrader-1
curl -s localhost:4000/api/health | jq
docker compose logs -f app | grep -E "OPEN|CLOSE|RiskManager"

# on the local stack
docker compose up -d postgres ml_inference app     # migrations run at boot
curl -s http://localhost:4001/api/health | jq
```

⚠️ **Every `docker compose restart app` triggers the full historical kline backfill** (four
intervals × every collected pair, `handle_info(:backfill_history, …)`), and while it runs it
shares the collector's mailbox with the book poll: expect roughly **ten minutes** of degraded
`orderbook_snapshots` cadence after any restart. Measure collection health only after
`Historical backfill complete`, or you will diagnose the backfill as a regression.

Tests — including the parity tests that pin the Elixir rule to `ml/train/m3/backtest.py`:

```sh
docker compose run --rm -e MIX_ENV=test -e POSTGRES_HOST=postgres app mix test
```

### Reading `/api/health`

| field | what it tells you |
|---|---|
| `signal_liveness.bars_last_24h` | Is the model being scored at all? Should be ~288 x pairs. |
| `signal_liveness.seconds_since_last_gated` | How long the system has been silent. `null` means never gated in the retained window — check it against §0's "no gated signal since 2026-06-29". |
| `policy.warm` | Always `true` since the 2026-08-31 freeze — a fixed cut has no warmup. Kept in the payload because the dashboard and this checklist read it; `false` now means only that the engine has not ticked yet. |
| `policy.confidence_threshold` vs `policy.frozen_threshold` | The cut the running engine is deciding with, beside this build's constant. 🔴 **They must be equal.** A difference means the VM is running a pre-freeze binary or the trailing rank has been wired back in, and its trades belong to neither rule. This is the single most important line on the page. |
| `policy.rolling_threshold` | 🟢 DIAGNOSTIC, decides nothing. What the retired trailing-14d rank would say today. Read it *against* the cut: below it means even the top 2% of recent bars does not clear the bar, so the policy is correctly taking nothing; above it means bars are clearing. Not an alarm in either direction. |
| `policy.served_pairs` | The twelve pairs the policy may rank and trade (eight until 2026-08-29). **This is not the collector's whitelist** — see §3.4; the two now hold the same twelve but remain separate settings, and the whitelist stays free to be wider. The invariant to check is not a count: **if this ever shows a pair `ExecCost` has not measured, the coverage cut is being taken over a population containing a trade we cannot price.** `exec_cost.measured_pairs` is the list to compare against, and `config_test.exs` asserts it. |
| `policy.checkpoint_bound`, `policy.served_candle_interval` vs `policy.expected_candle_interval` | The binding guard (M3_PROTOCOL §9.5). `checkpoint_bound` must be `true`, and it is only `true` when **both** the served checkpoint hash equals `frozen_checkpoint` **and** the candle interval `ml_inference` builds features on equals `5m`. 🔴 Added 2026-09-10: from the 08-24 promotion to 09-10 the VM served the right weights from **1m** candles, the hash matched throughout, and every live confidence sat ~0.05 below the offline value on the same bars — the forward test took no trades ([M3_FIDELITY_RESULTS §7.5](./M3_FIDELITY_RESULTS.md)). `served_candle_interval: null` means the running `serve.py` predates that fix. 🔴 Added 2026-09-11: the guard also requires `policy.served_closed_bars_only: true` — `serve.py` reporting that its features end on a **closed** candle. Before that it scored the still-forming bar and re-scored it every 30 s as the bar moved; the forward test's first trade opened on such a re-score ([M3_FIDELITY_RESULTS §7.6](./M3_FIDELITY_RESULTS.md)). `null` means an old `serve.py`. |
| `policy.skips` | Named reasons bars were not traded: `below_coverage`, `position_open`, `no_regime`, `no_side`, `not_served`, and the guard's five: `checkpoint_mismatch`, `checkpoint_unverified`, `interval_mismatch`, `interval_unverified`, `forming_bar_unverified`. **`bar_already_recorded` is the largest count on a healthy system** (2026-09-11): the engine ticks every 30 s but decides each `(pair, bar_ts)` once, on the tick that put it in `policy_bars`, so roughly nine of every ten evaluations of a 5m bar land here by design. `bar_not_recorded` (the ledger insert failed, so the bar was not decided either) should be zero. **Added 2026-10-21 (§4.5):** `signal_unusable` — a signal with no 240m head, no price or no `bar_open_time` (a `serve.py` predating `last_closed_bar_open_time`); should be zero. Under `policy.decisions`: `closed` (the timer close at the exit bar's close), `close_deferred_bar_pending` (due on the clock, the exit bar not yet served — a few per close is normal), `closed_at_mark` (no exit bar within 15 min of its open; closed at the mark — should be zero on a healthy system), `close_deferred_no_price`.
 ⚠️ `warming_up` should **never appear again** — if it does, the running binary predates the freeze. **A silent system with a populated `skips` map is working.** `not_served` counts bars for collected-but-not-traded pairs; since 2026-08-29 the collector and the served set hold the same twelve, so it should now be **zero** — a non-zero value means the two lists have drifted apart. |
| `policy.risk_rejections` | Counted refusals by reason. A non-empty map means a hard limit is binding and the A/B is being throttled on one side only. |
| `regime.quintile_edges` / `regime.frozen_p80` | The sizing ladder in force. Constants since 2026-08-31; `frozen_p80` is **0.0252**. ⚠️ Not §1.8's published 4.31% — that was measured on an earlier window. |
| `regime.trailing_p80` vs `frozen_p80` | 🟢 DIAGNOSTIC. The trailing-30d top quintile against the frozen one. A trailing value far below means nearly everything sizes into the bottom buckets — correct in a calm market, and worth being able to see rather than infer. It no longer affects sizing. |
| `ab` | Both arms: trades, net bps per trade, net bps per unit of notional, win rate, drawdown, trades/day. |

### The empty-state doctrine — the one design rule the dashboard inherited

Moved here from `M3_UI_PLAN.md` when that document was archived, because it is the reason the
panel looks the way it does and it outlives the build plan.

🔴 **The panel's job is to make CORRECT SILENCE legible**, for the same reason `/api/health`
exists. The served checkpoint produced no gated signal between 2026-06-29 and the forward test's
restart, because the edge lives in volatile bars and the market was calm. That is the strategy
working — but *a system that has been silent for two months is indistinguishable from a broken
one*, and a panel that renders that state as a grey box reading "0 trades" is **worse than no
panel**: it will be read as a fault, and someone will "fix" a working system.

So every empty state says **why** it is empty and **what would change it** — "The policy trades
any bar at or above a fixed confidence of 0.630; right now even the top 2% of recent bars only
reaches 0.548, so it is correctly taking nothing" — and never *"No data"* on its own. The
corollary is the `nil` rule: with no trades yet `gross_bps` / `net_bps` / `win_rate` come back
`nil` and render as `—`, **never** as `0.00`, which would read as "measured, and it is zero".
The panel also degrades rather than 500s: with Postgres down the M3 block says the bar log cannot
be read and the rest of the dashboard still renders.

`net_bps` and `net_bps_per_notional` are **two different readings** and both are reported for
the same reason M3_2_RESULTS §D1 reports both: the policy arm varies size, so its per-trade
mean is size-weighted. Offline the same policy is +15.03 per trade and +11.24 per unit of
notional deployed. Quoting only the first flatters a policy that sizes up on its good bars.

---

## §3 — Decisions this integration made, and the evidence behind each

### 3.1 It crosses. There is no limit-order path at all.

M3-4 measured resting against crossing on 23 days of book history. Resting looks 3.60 bps
cheaper round trip on the fee arithmetic — but the adverse-selection panel is negative in
**16 of 16** (pair, direction) cells, from -0.07 bps at best to -1.69 on ZECUSDT sell. A
resting buy fills *because* the price came down through it and then keeps going, and the touch
spread on BTC is 0.01 bps, so there is essentially no spread to capture in the first place. The
saving is a fee-rebate accounting gain, not a trading gain.

So: no queue model, no fill probability, no chase logic, no partial fills. That is days of work
M3-5 did not have to do, and M3_PLAN §0.8 item 3 called it in advance. Building the maker arm
later is a new study with a new protocol, not an edit to `Trading.Executor`.

*2026-10-21: that study happened — BOOK_WAVE2_PLAN §M1 priced the maker path on this policy's
own trades with an uncensored tape (+3.1 bps net a round trip on the quoted leg) and §M2 built
it into the executor **for the pilot arm only**, off until `LIVE_PILOT_MAKER_PATH=true`. The
paper arms still cross and still book the bar price: this section stands for them, and R0–R5
never read the pilot's arm. The pilot's rows record each leg (`entry_order_type` …), and S2 is
read by `m3 makerpath live`.*

### 3.2 The policy owns coverage; the serve gate is a diagnostic.

M3_PLAN §3.1 framed this as architectural and it is. `serve.py` gates, and the app used to gate
again; if the policy gated too there would be **three gates in series** and the policy could
only ever see bars M2 had already approved — it could never *widen* coverage, which §1.3.1
makes a first-class decision variable. It is now settled: the policy owns coverage, and
`gated` is recorded on every bar as a diagnostic and as the control arm's entry condition.

`RiskManager`'s old hard-coded `confidence < 0.65` refusal was a **fourth** gate and is gone.
It survives as `min_confidence`, defaulting to `0.0`, as an operator override. A confidence
floor is not a risk limit: it could only narrow what the policy chose.

### 3.3 The position cap is 8, not 3.

M3-2 searched this exact knob over 36 configurations and `max_concurrent=3` was **worse than
its uncapped twin in every one**, on both pooled and worst-window net. The cap does not select
trades, it drops whichever ones arrive while three are open. Held serially per pair — which the
policy enforces independently — one slot per served pair is a real portfolio, not leverage. The cap moved 8 → 12 with the universe on 2026-08-29; it must track `served_pairs`, because a cap below the universe size is the binding concurrency constraint T6 measured as costing net bps.

It also has to be 8 for the A/B to mean anything: the control arm is a ledger and cannot be
refused, so a cap that throttles only the policy arm would show up as the policy losing.

### 3.4 Serial-per-pair is enforced in the database, not only in the decision.

A partial unique index on `(arm, pair) WHERE status = 'open'` refuses a second open position.
The decision code checks too, but a race between a poll and a restart must not be able to book
two overlapping four-hour holds on one pair — that is the mechanism by which a backtest books
the same move twice and the P&L becomes fiction.

---

### 3.5 The served universe is separate from the collection whitelist — found by deploying

🔴 **This was a live defect for the first ~35 minutes of the forward test, and it is the kind
that would have quietly invalidated the evidence rather than announcing itself.**

`Trading.Policy` ranks whatever `SignalEngine` serves, and `SignalEngine` follows
`Settings.get_whitelist/0` — which is the **collector's** pair list, stored in `app_settings`.
On `fluxtrader-1` that row still held the twelve pairs of the 8-vs-12 era, so on deploy the
policy was:

* taking its **top-2% coverage cut over a 12-pair population**, when M3-2 selected the rule on
  eight. "The top 2%" is a rank, so widening the population silently changes the rule; and
* able to **enter AVAX/ADA/LINK/XRP**, which M3-4 never measured a crossing cost for. Those
  fall back to `ExecCost`'s pooled 9.842 bps — a number pooled over the *other* eight pairs.

The fix is a second, separate list: `config :fluxtrader, :trading, served_pairs`, filtered
**before** `record_bars/2` so an unserved bar never joins the ranking population, and surfaced
as `policy.served_pairs` with a `not_served` skip counter.

⚠️ **The obvious fix is the wrong one and it was tried first.** Narrowing the *whitelist* to the
served eight does make the policy correct — and stops the collector, which halted
`orderbook_snapshots` on the four dropped pairs for ~18 minutes before it was caught. **Book
history never backfills.** Collecting a pair is cheap; not collecting it is permanent. The two
lists exist precisely so that the narrow one can be narrowed without touching the wide one.

🟢 **Postscript, 2026-08-29: the served list was widened to those same twelve — deliberately
this time.** It is worth being precise about why that is not a reversal, because the two look
identical from the outside and are opposite in kind. On deploy day the policy ranked twelve
pairs **by accident**, following the wrong list, charging four of them a cost pooled from the
other eight. The fix was not "eight is correct" — it was "the policy must own its universe, and
may only serve a pair it can price." The second condition has since been met: M3-4 had already
measured all twelve, ADAUSDT at 13.733 bps against the pooled 9.842 (so the accidental version
really was mispricing it by 40%), and promoting those four constants is what made the deliberate
widening safe.

The two lists still exist and still mean different things. What changed is that the narrow one
is no longer narrower. The invariant that replaced "it must be the eight" is the one that was
doing the real work all along: **every served pair carries its own measured crossing cost**,
now asserted in `config_test.exs` rather than maintained by hand.

## §4 — The A/B (this part IS pre-registered)

**⚠️ RE-REGISTERED 2026-08-31.** The original registration is kept verbatim in §4.2 below,
because a pre-registration that can be edited without trace is not one. §4.1 is what runs.

### 4.1 The registration in force, from 2026-08-31

**Question.** **Is the regime sizing worth anything?** M3-2 says the 1/3..5/3 ladder is worth
**+8.6 bps on the worst window** — the whole difference between failing Tier 1 and passing it
(M3_PLAN §0 item 4, which holds the entry set constant bar for bar and is the strongest form of
that claim). It has never been checked forward.

**Arms.** Both paper, both live at once, both charged M3-4's measured per-pair crossing cost,
both held four hours, both serial per pair, **and both taking their entry decision from the
same function** — `Policy.decide_flat/3` delegates to `Policy.decide/3` and overrides the size.

| | `policy` | `flat_size` |
|---|---|---|
| entry | confidence ≥ the frozen cut 0.6319 | **identical, by delegation** |
| side | the model's 240m direction | the same |
| size | 1/3..5/3 by BTC 24h-move quintile | **flat 1.0** |
| risk path | through `RiskManager` | none — a measurement arm, never an order |

🟢 **The two ledgers differ in exactly one dimension.** That is enforced structurally rather
than by discipline: there is one entry rule, in one function, and the control cannot drift away
from it under a later edit. `policy_test.exs` asserts the arms agree on every skip reason and on
every entry field except `size`.

**Metrics**, unchanged from §4.2 and matching M3_PROTOCOL §4: trades, net bps/trade, net bps per
unit of notional, win rate, cumulative net bps, max drawdown, trades/day. Reported per arm by
`/api/health`'s `ab` block and by `Ledger.ab_summary/1`.

**What would count as the sizing working:** the `policy` arm's net bps **per unit of notional**
above the `flat_size` arm's, on a trade count large enough to resolve it. Per-trade net bps is
the wrong column for this comparison and will mislead — the policy arm varies size, so its
per-trade mean is size-weighted and is flattered by exactly the thing under test. Offline the
same policy is +15.03 per trade against +11.24 per unit of notional.

**One acknowledged divergence.** The policy arm passes through `RiskManager` and the control
does not, so a risk refusal leaves a pair held on one arm and not the other until both are flat.
That is deliberate: a control that could be refused for lack of a slot would flatter the policy
by throttling only its competitor. `risk_rejections` on `/api/health` is where it shows up, and
a non-empty map is the signal to discount the comparison over that period.

🔴 **Read this before quoting any live number.** The forward test cannot be certified any
faster than the offline one could. M3-2's pooled per-trade standard deviation is 259 bps; at
~2.7 trades/day the arms will not separate at 8.6 bps for a very long time. The A/B's near-term
value is **that the pipeline is provably running and obeying its limits**, not its P&L column.

### 4.2 ⚫ The original registration, 2026-08-28 — superseded, kept for the record

> **Question.** What does the M3-2 rule add over trading M2's raw gated signal?
>
> | | `policy` | `signal_only` |
> |---|---|---|
> | entry | top 2% by confidence rank over the trailing 14 days | every bar M2's serve gate approves |
> | side | the model's 240m direction | the same |
> | size | 1/3..5/3 by BTC 24h-move quintile | flat 1.0 |
> | risk path | through `RiskManager` | none — a measurement arm, never an order |
>
> **What would count as the policy working:** the `policy` arm's net bps per unit of notional
> above the `signal_only` arm's, on a trade count large enough to resolve the difference.

**Why it was replaced.** It could not produce data. `signal_only` required `bar.gated`, and
**no bar was gated across all 8,184 bars** from the 2026-08-29 reset onward — the served
checkpoint has emitted no gated signal since **2026-06-29**, because the edge lives in volatile
bars and the market has been the calmest of the whole period. The control stood at **0 trades
against the policy arm's 12**, and would have stayed there for as long as the calm lasted, which
nobody controls and nobody can date. An A/B with one arm is not an A/B.

The question it asked is not lost: *what the rule adds over M2's raw gate* is answered offline
in `docs/M3_2_RESULTS.md`. What was missing was any forward check of the policy's own central
claim, and §4.1 is that.

**Why this is a legitimate re-registration and not a result-driven edit** — the test
M3_PROTOCOL §0 exists to apply:

1. **No comparable evidence existed when it was made.** The control had zero trades. There was
   no "which control looks better" to choose between.
2. **The policy arm's twelve trades were discarded in the same change**, for an unrelated
   reason (they ran a different rule — [M3_FIDELITY_RESULTS.md](./M3_FIDELITY_RESULTS.md)), so
   no live P&L survives that could have motivated the choice.
3. **The change was forced by a structural defect, not by a number.** The trigger is "this arm
   cannot fire", which is verifiable from `last_gated_at: null` without reference to any result.
4. **It is dated, and the original is above.**

⚠️ **The `signal_only` comparison is not measured live any more.** If M2's gate ever starts
firing again, reviving it as a third arm is small — `decide_signal_only/3` was deleted rather
than left as dead code, and git has it — but it should not be revived on the assumption the
gate will reopen.

### 4.3 Pre-registered readings of the forward ledger — 2026-09-13, at 7 signal bars

**Why this section exists, and why now.** Four questions were parked offline as "needs
untouched data": the coverage cut *level* (BACKLOG "Re-pre-register the served coverage"), the
regime observable's sign (BACKLOG row 7), the §9.2 hour set (WALKFORWARD, NOT CONFIRMED on
F2+F3), and §4.2 of M3_FIDELITY_RESULTS (the daily-loss limit's bias). Every one of them can be
read off *this* ledger as a **subset or split of the trades already taken**, because a tighter
cut selects a subset of the bars the 0.02 cut trades, and every row records its confidence,
regime value and entry hour. No new arm is needed for any of them. What makes such a reading
legitimate under M3_PROTOCOL §0 is that the subsets, the constants and the statistics are
fixed **before** the ledger holds enough trades to suggest them — and on 2026-09-13 it holds
seven, all from one afternoon. This section is that fixing. The executable form is
`ml/train/m3/forward.py`; the constants below are transcribed there and checked against the
ledger on every run.

**What was known when this was written.** 7 policy-arm trades and their 7 flat-arm twins, all
entered 2026-09-11 15:25–22:15 UTC, all timer exits, every one below the frozen regime p80.
The tighter cuts were derived (logged, container run) *before* the ledger CSV was first
exported; the coverages are protocol-named levels, not chosen values. The hour set is §9.2's
recorded one, unchanged. Nothing in this section was tuned on the seven.

**The unit, for everything below.** Net bps **per unit of notional** = Σ `net_bps` / Σ `size`
over a set of trades (the ledger's `net_bps` is already size-weighted). On the flat arm that is
the plain mean; on the policy arm the size-weighted mean. Costs are the ledger's own
`cost_bps` — the measured per-pair crossing cost at the verified 5.0-bps fee. Intervals are
day-clustered on the UTC **entry** day; contrasts between two subsets are day-bootstrapped
(2,000 draws, seed 20260913, days drawn from the union of both subsets and both means
recomputed on the same draw).

**The readings.**

| # | question | population | statistic |
|---|---|---|---|
| **R0** | §4.1's A/B — is the size ladder worth anything? | `policy` vs `flat_size`, all closed rows | per-notional net of each arm; contrast policy − flat with bootstrap CI. Note this is Σnet/Σsize against a plain mean of the *same* returns — the ladder "works" iff size correlates positively with the trade's return |
| **R1** | the cut level — are the marginal trades worth anything? | policy arm split at each tighter cut: TIGHT = `confidence ≥ cut(c)`, MARGINAL = the rest | per-notional net of TIGHT and of MARGINAL; contrast TIGHT − MARGINAL. A subset is a sub-sample, not a re-simulation (a freed pair could have taken a later bar under serial-per-pair); stated, not corrected |
| **R2** | the regime split — which sign does `btc_absret_1d` carry forward? | policy arm, entry `regime ≥ 0.025596268475055695` (the frozen p80) vs below | per-notional net of each; contrast top − below. M3-2 says top is better (the ladder's premise); the book era says the opposite (BACKLOG row 7) |
| **R3** | §9.2's hour set, on untouched data | policy arm, UTC entry hour ∈ **{0, 1, 2, 3, 4, 5, 7, 9, 10, 11, 12, 13, 14, 18, 21, 22}** vs excluded | per-notional net of each; contrast in − excluded. Sub-sample, same caveat as R1 |
| **R4** | M3_FIDELITY §4.2 — how much does the −50/day limit bias the estimate? | flat-arm rows with no policy-arm row at the same (pair, entry_ts) — a refusal, or the divergence after one | reconstruct each as a policy trade at the frozen ladder size for its own `regime`; report the recorded arm, the counterfactual arm (recorded + reconstructed) and the reconstructed rows alone |

**R5 — added 2026-09-15, at 7 signal bars (unchanged since 09-11), before any further trade.**
WALKFORWARD §9.7 tested hold extension while the signal persists (`persist05`) on the folds:
positive on every fold and seed, NOT CONFIRMED at the registered bar (+25.7 [−23.2, +74.7] bps
per seed-day), not resolvable offline. The forward ledger can carry the same question at no
cost, because `policy_bars` stores the served model's side, confidence and the bar's price for
every closed 5-minute bar. **R5** reconstructs `persist05` as a counterfactual of the recorded
policy arm: at a trade's timer exit bar, if the bar's row for the same pair takes the **same
side with confidence ≥ 0.5500438213348389** — `coverage_threshold(conf, 0.05)` on the same
population as the cuts below, derived 2026-09-15, restated 2026-09-20 for the U12
checkpoint (0.6179307699203491) and 2026-10-04 for X8″ seed 3 — and the bar 240 minutes later exists, the
hold is extended to it and re-priced at its stored price; at most **two** extensions (12 h). A
later recorded policy trade on the same pair whose entry falls inside the extension is
**swallowed** (it could not have been taken; its P&L is what the extension replaces — the saved
crossing). Cost stays the row's own `cost_bps`, once. Statistic: the counterfactual arm vs the
recorded arm, **per unit of notional** as R0–R4, with the day-bootstrapped contrast, **and** the
Σ net difference (extension changes notional-time, not notional). Consistency, enforced before
it prints: every policy trade's `entry_price` equals the stored bar price at its entry bar.
Executable: `forward.py:reading_extension`, `--bars`; the export script now pulls
`policy_bars` too. Same schedule, same TEXTURE rule, same licence as R0–R4: a reading whose
interval excludes zero licenses *writing* the served-change registration §9.7 describes.

**The constants.** Coverage cuts are `backtest.coverage_threshold(conf, c)` over the served
checkpoint's own split — **since the 2026-10-04 promote (the forward clock's fifth start,
15:18:49 UTC): X8″ seed 3, eval run `20261003T191545Z`, the twelve served pairs, horizon 240**
(NEXT_TRAINING_PLAN §2 X8″; `logs/X8pp_c4_20261004.log`). R0–R5 are unchanged as readings;
only these per-checkpoint constants were restated, before the new ledger held a row. U12 seed
2's values (the fourth start, 2026-09-20 → 10-04, 14 closed policy trades, void and backed up)
were 0.6709 / 0.6958 / 0.7077 / 0.7253; the ladder is the same numbers (same split, same BTC
bars). The 0.02 entry reproduces
`Policy.frozen_threshold/0` to the digit, which is the check that the population is right.

| coverage | cut | why this level |
|---|---|---|
| 0.02 | 0.5860595703125 | the served cut; the full policy arm |
| 0.015 | 0.6075984835624695 | the round level between |
| 0.01288 | 0.6196200251579285 | T6's count-matched coverage on twelve pairs — the parked question's own number |
| 0.01 | 0.6390083432197571 | the round tighter level |

Ladder edges `[0.003849115688353777, 0.008730954490602016, 0.014942771755158901,
0.025370502844452858]`, size `(count of edges ≤ regime + 1) / 3` — `Policy.size_multiplier/2`.

**The schedule.** The first reading is at **50 closed policy-arm trades**, then at every
further 50. Before 50 the command prints every table under a TEXTURE banner and **nothing in
it may be quoted as a result** — not in a document, not in chat. At 50 the per-trade interval
is about ±72 bps (sd 259, §4.1), so the first two or three readings are texture in all but
name; ~290 trades resolve a +30 bps mean against zero. No reading is a stopping rule.

**What a reading licenses.** Nothing served changes on any of R0–R4. A reading whose interval
excludes zero licenses *writing* a pre-registration of a served change on the population it
would be served from — exactly what the parked coverage row already says — and a reading whose
interval includes zero is reported as such and re-read at the next 50. R4's counterfactual
arm is the number to quote for the policy's unconditional per-trade edge whenever
`risk_rejections` on `/api/health` has been non-empty over the span; when the reconstructed
set is empty, the recorded arm *is* the unbiased estimate and §4.2's bias is zero over that
ledger.

**Consistency, enforced before any table prints:** one checkpoint on every row, `threshold`
equal to the served cut, `ladder_p80` equal to the frozen p80, no row entered below the cut.
A failure prints the problems and no tables.

**Exact command** (read-only against the VM; writes the CSV under `ml/train/output/forward/`,
gitignored):

```sh
./scripts/gcp_forward_ledger.sh              # export today's ledger + policy_bars (+ book_at_bars, X23's — not read by R0–R5) and run R0–R5
./scripts/m3.sh -m m3 forward --ledger output/forward/paper_trades_<YYYYMMDD>.csv \
    --bars output/forward/policy_bars_<YYYYMMDD>.csv                              # re-read
```

Run 2026-09-13 on the seven: consistency ok, TEXTURE banner, R4 empty (no refusals yet).
Run 2026-09-15 on the same seven with R5: consistency ok (entry prices match the bars), TEXTURE;
R5 fired one extension and swallowed one later trade — texture, not a number.

**Run 2026-10-19 — reading #1 of the schedule, at 57 closed policy trades**
(`logs/forward_ledger_20261019.log`; entries 10-07 → 10-18, 12 entry days; consistency ok;
one checkpoint, the served cut and the frozen ladder on every row). Per unit of notional,
day-clustered: **R0** policy +36.5 [−51.8, +124.8] vs flat_size +32.1 [−42.9, +107.2],
contrast +4.4 [−21.5, +46.3]. **R1** tight − marginal: cov 0.015 −40.6 [−121, +98] (n 15 / 42);
0.01288 +30.2 [−134, +154] (7 / 50); 0.01 +78.2 [−175, +381] (4 / 53). **R2** top quintile +161
(n 10, 3 days) vs below −5.6 (47), contrast +167 [−15, +362]. **R3** in-set +63 (41) vs excluded
−27 (16), +90 [−6, +325]. **R4** four suppressed trades (the −50/day limit on 10-08) at +116;
counterfactual arm +42.5 vs recorded +36.5. **R5** counterfactual +88.9 vs recorded +36.5,
**contrast +52.3 [+0.4, +117.3]**, Σ net +2,980 bps × size; 13 extensions, 5 later trades
swallowed, 52 counterfactual trades, mean hold 314 m. R5's is the only interval clear of zero,
by its lower edge, on twelve days. As registered that **licenses writing** §9.7's served-change
registration — writing it now with the served change gated on reading #2 at 100, or waiting for
#2, is Vadim's decision (BACKLOG handoff, E3). Nothing served changes on this reading. *Val
expectation, noted the same day (NEXT_TRAINING_PLAN §2 X8″-6):* wherever this ledger is set
against the served checkpoint's val numbers, X8″'s six-seed family — plateau LB 0.5323
(0.5242 all-epoch), cov-0.02 gross +17.5 bps — replaces the three-seed 0.5349 / +21.4.

**R5's executable corrected 2026-11-09, before reading #2's verdict was written.** The ledger
books `gross_bps` = side · return · size and `net_bps` = `gross_bps` − cost · size
(ledger.ex `close_trade`; checked on all 110 policy rows against the raw return and the
flat-arm twins). `forward.py:reading_extension` read `gross_bps` as the raw return and booked
every **unextended** trade in the counterfactual arm as size × (`gross_bps` − cost) — the size
factor applied twice, so a sized winner was inflated and a sized loser deflated on that arm
while the recorded arm kept the booked net. Extended trades (re-priced from the raw return)
and R0–R4 were booked correctly; R0–R4's tables are identical before and after the fix. Fixed
(an unextended trade keeps its booked `net_bps`), three planted tests in
`tests/test_forward.py` (unextended sized trades → zero contrast; an extended 5/3 trade
re-priced as size × (raw − cost); a swallowed trade leaves the arm). The defective run of
reading #2 is kept as `logs/forward_ledger_20261109_defective_r5.log` (R5 +87.5 [+9.6, +185.6]
there). **Reading #1's R5 restated on its own files** (`logs/forward_ledger_20261019_corrected_r5.log`):
counterfactual +57.6 vs recorded +36.5, **contrast +21.0 [+0.2, +40.7]**, Σ net +1,082 — was
+52.3 [+0.4, +117.3] / +2,980. Still clear of zero by its lower edge, so the licence to write
§4.4 stands; the number it quotes is the corrected one from here.

**Run 2026-11-09 — reading #2 of the schedule, at 110 closed policy trades**
(`logs/forward_ledger_20261109.log`; the 100th closed 2026-11-09 02:01:57 UTC in a cluster of
exits — the 101st in the same second — and the command ran at ≈ 06:30 UTC on the ledger as
exported, the same way reading #1 ran at 57 for the 50 mark; entries 10-07 → 11-09, 25 entry
days; consistency ok; one checkpoint, the served cut and the frozen ladder on every row;
§4.5's parity line: 50 exits since 2026-10-21 15:02 UTC at the exit bar's close, 0 elsewhere,
0 with no bar at `exit_after_ts`). Per unit of notional, day-clustered: **R0** policy
**−26.4** [−145.0, +92.2] (n 110, win 0.51) vs flat_size **+19.9** [−94.2, +133.9] (128),
contrast **−46.2 [−125.7, +15.8]** — the ladder's sign is now against it, interval including
zero. **R1** tight − marginal: cov 0.015 +9.3 [−73, +79] (n 31 / 79); 0.01288 +2.1 [−98, +84]
(16 / 94); 0.01 +24.9 [−96, +144] (12 / 98) — every subset negative, every contrast inside its
interval. **R2** top quintile **−55.6** (n 28, 8 days) vs below −10.2 (82), contrast −45.4
[−193, +161] — reading #1's +167 reversed in sign. **R3** in-set **+55.0** (71, 21 days) vs
excluded **−143.7** (39, 11 days), contrast **+198.7 [+22.7, +406.1]** — clear of zero; as
registered that licenses *writing* a served-change registration for §9.2's hour set (nothing
served changes; Vadim's decision, BACKLOG E9). **R4** 18 suppressed policy trades (the
−50/day limit, 4 entry days) reconstructed at **+283.7 [+140.3, +427.0]**, win 0.89;
counterfactual arm **+28.2** [−108.8, +165.2] (128) vs recorded −26.4 — the limit's bias on this
ledger is ≈ 55 bps per notional against the recorded arm, and R4's counterfactual arm is the
number to quote for the unconditional edge (`risk_rejections` was non-empty over the span). **R5**
counterfactual **+41.8** [−23.9, +107.4] (98 trades, 36 extensions — ext1 28, ext2 8 — 12 later
trades swallowed, mean hold 348 m) vs recorded −26.4, **contrast +68.1 [−0.4, +168.9]**, Σ net
+8,425 bps × size. **§4.4's gate: the sign is the same, the interval is NOT clear of zero — by
0.4 bps on its lower edge. NOT PASSED by the letter; the question moves to reading #3 at 150.**
Described beside, none of it a reading and none of it the verdict: (i) on the ledger as it stood
when the 100th/101st trade closed (closed rows with `exit_ts` ≤ 02:01:57, bars to that instant;
`logs/forward_ledger_20261109_at100_diag.log`) the same statistic reads +73.6 [+3.0, +176.6] —
the letter's "at 100" would pass and the run four hours later does not, which says the edge is
unresolved at this count, not which way it points; (ii) the bootstrap's own noise: with the
registered seed and 20,000 draws the lower edge is −0.6, and over 20 other seeds at 2,000 draws
it is −1.7 … +1.2, under zero in 17 of 20 (`output/probe/r5_mc.py`, untracked); (iii) the
Σ difference is one evening's: the eleven long entries of 2026-10-29 20:30–21:40 UTC (every pair,
−290 … −1,370 bps gross at the timer) persisted above the explore cut at their exit bars and
the extension carried them into the bounce — that day is +7,223 of the +8,425 (86 %); without
it the point estimate is +10.6 per notional (`output/probe/r5_decomp.py`, untracked; 36 extended
trades: booked −9,726 → extended −770, 27 of 36 improved; the 12 swallowed trades were +530);
(iv) the recorded policy arm turned negative since reading #1 (+36.5 → −26.4): the 10-29
evening is −7,800 bps × size of it. *Against the registration's recorded expectation* ("includes
zero"): it does, by less than one bps, on a contrast whose half-width is ≈ 85.

**Run 2026-11-17 — reading #3 of the schedule, at 154 closed policy trades**
(`./scripts/gcp_forward_ledger.sh` at ≈ 04:40 UTC, 897 rows / 150,503 bars;
`logs/forward_ledger_20261117.log`; entries 10-07 → 11-16, 32 entry days; consistency ok; the
150th closed 2026-11-15 09:02:04 UTC). Per unit of notional, day-clustered: **R0** policy −4.9
[−92.3, +82.5] vs flat_size +23.8 [−62.7, +110.4], contrast −28.7 [−89.3, +13.4]. **R1** tight −
marginal: cov 0.015 −4.9 [−68, +52] (n 49 / 105); 0.01288 +9.6 [−74, +76] (27 / 127); 0.01 +10.8
[−118, +107] (17 / 137). **R2** top quintile +12.0 (62, 13 days) vs below −23.5 (92), +35.5
[−76, +157] — the sign back to reading #1's. **R3** in-set +76.2 [+3.0, +149.4] (92) vs excluded
−107.0 [−223.8, +9.7] (62), **+183.2 [+60.8, +315.4]**, clear of zero; the in-set share 92 / 154 =
**59.7 %**. **R4** 35 suppressed trades on 7 days at **+167.3 [−23.1, +357.7]** (18 on 4 days at
#2), counterfactual arm +32.8 vs recorded −4.9. **R5** counterfactual +40.8 vs recorded −4.9,
**contrast +45.7 [−0.9, +127.5]**, Σ net +7,783 bps × size; ext1 34, ext2 13, 24 later trades
swallowed, 130 counterfactual trades, mean hold 351 m. Exit-bar parity 94 at the exit bar's
close, 0 elsewhere. **The three gates, by their letters:** §4.4 (R5) NOT PASSED, the second miss
— **CLOSED, NOT CONFIRMED FORWARD**; §4.6 (R3) the interval clears and the retention clause
fails by 0.3 points (59.7 % against ≥ 60 %) — **NOT PASSED, moves to reading #4 at 200**; §4.7
(R4) the interval includes zero — **NOT PASSED, moves to reading #4 at 200**. Nothing served
changes; no sixth start. *Described, not the verdict:* on the ledger as it stood at the 150th
close the in-set share is 89 / 150 = 59.3 % — the clause fails at either count; the four trades
after it are three in-set and one excluded, all winners. The bootstrap's seed noise on R5 was
not re-measured (at #2 it was ±1.5 bps on the lower edge, the size of this miss).

**Run 2026-12-03 — reading #4 of the schedule, at 204 closed policy trades**
(`./scripts/gcp_forward_ledger.sh` at ≈ 17:36 UTC, 1,244 rows / 207,671 bars;
`logs/forward_ledger_20261203.log`; entries 10-07 → 12-03, 45 entry days; consistency ok; the
200th closed 2026-12-03 09:32:44 UTC). Per unit of notional, day-clustered: **R0** policy −17.5
[−93.2, +58.2] vs flat_size +40.1 [−29.6, +109.8], contrast **−57.6 [−112.0, −8.3]** — clear of
zero for the first time, and not a reading of the ladder: 195 bars on both arms, 9 policy-only,
59 flat-only, so the arms differ by the refused rows (§4.1's acknowledged divergence); with
those restored at ladder size R4's counterfactual arm is +43.3 against the flat arm's +40.1.
**R1** tight − marginal: cov 0.015 −2.3 [−73, +58] (n 58 / 146); 0.01288 +0.7 [−76, +63]
(33 / 171); 0.01 +38.5 [−88, +134] (20 / 184). **R2** top quintile −30.9 (90, 22 days) vs below
−0.4 (114), −30.5 [−150, +86] — the sign back to reading #2's. **R3** in-set +21.4
[−67.3, +109.9] (119) vs excluded −67.5 [−175.3, +40.4] (85), **+88.8 [−57.1, +213.0]**, the
interval including zero; the in-set share 119 / 204 = **58.3 %**. **R4** 59 suppressed trades on
11 days at **+217.3 [+89.3, +345.4]** (win 0.75; 35 on 7 days at #3), counterfactual arm +43.3
vs recorded −17.5. **R5** counterfactual +34.9 vs recorded −17.5, contrast +52.4 [+7.2, +113.1],
Σ net +7,994 bps × size; ext1 43, ext2 19, 30 later trades swallowed, 174 counterfactual trades,
mean hold 352 m — a description only, §4.4 closed at #3. Exit-bar parity 144 at the exit bar's
close, 0 elsewhere. **The two gates, by their letters:** §4.6 (R3) the interval includes zero
and the retention clause fails (58.3 % against ≥ 60 %) — the second miss, **CLOSED, NOT
CONFIRMED FORWARD**; §4.7 (R4) the same sign and the interval clear of zero — **GATE PASSED:
the change is LICENSED, NOT DEPLOYED; Vadim's word deploys it, alone, as the sixth start**
(decision E11 in BACKLOG's handoff). Nothing served changed at the read. *Described, not the
verdict:* on the ledger cut at the 200th close (`logs/forward_ledger_20261203_at200_diag.log`,
rows with `exit_ts` ≤ 09:32:44) R4 is +182.3 [+40.4, +324.3] on 50 trades / 10 days and R3
+106.6 [−33.6, +224.7] at 115 / 200 = 57.5 % — each gate reads the same at either count. The
day of the read is itself a limit day: BTC's 24 h move 10.4 %, six policy trades entered
12-03 closed at −3,536 bps × size (paper −$294.69 against the −$50 clause), then nine refused
entries that the flat arm closed at +3,601 (win 0.89). Of the suppressed rows' +12,121 flat
bps, three days carry +11,015 (10-30 +4,517 on 13, 11-21 +2,897 on 9, 12-03 +3,601 on 9); the
other eight limit days sum to +1,106 on 28.

---

### 4.4 Pre-registration of a served change: hold extension while the signal persists (`persist05`) — WRITTEN 2026-10-19 on Vadim's "E3 - ok", after reading #1 and before reading #2; NOT IN FORCE until its gate — **READING #2 2026-11-09: GATE NOT PASSED (the interval includes zero by 0.4 bps); one look left, reading #3 at 150** — **READING #3 2026-11-17: SECOND MISS (the interval includes zero by 0.9 bps) — CLOSED, NOT CONFIRMED FORWARD**

**Why now, and what this is.** WALKFORWARD §9.7 tested `persist05` on the folds (positive on every fold and seed, NOT CONFIRMED at the bar) and named the forward ledger as its revival at zero cost; §4.3's R5 reconstructs it as a counterfactual on every reading. Reading #1 (57 trades, 2026-10-19) read R5 at **+52.3 [+0.4, +117.3] bps per unit of notional** — the interval clear of zero by its lower edge on twelve entry days — which, as §4.3 registered, licenses *writing* this section. It is written now so the served rule, the gate and what the gate licenses are fixed before reading #2 can suggest them. **Nothing changes on the VM until the gate below passes and Vadim says so.**

**The served rule, exactly `forward.py:reading_extension`'s counterfactual.** When an open `policy` or `flat_size` row reaches its `exit_after_ts`, the engine reads the pair's `policy_bars` row at that bar (the 240m head's side and confidence, the same row the ledger already stores). If **the side equals the trade's side and the confidence ≥ the explore cut `Policy.explore_threshold/0`** (0.5500438213348389 on X8″ s3 — `coverage_threshold(conf, 0.05)` on the served checkpoint's own split, restated at any promotion), the row's `exit_after_ts` moves forward by 240 minutes and the row is **not** closed; otherwise it closes on the timer as today. **At most two extensions** (12 h total); the third due is a close. A bar missing at the due tick (no `policy_bars` row for that `(pair, bar_ts)`) is a close, never a wait. The row records `extensions` (0 / 1 / 2) and `exit_reason` `timer` / `ext1_timer` / `ext2_timer`. **Entries are unchanged**: serial-per-pair means a pair under extension takes no new entry (the "swallowed" trade of R5 is exactly this), the cut, ladder, cost and brakes are as today. The `live` pilot mirrors `policy`'s exit as it mirrors its entry (its timed close moves with the row). `explore_cov05` is **not** extended (it is the exploratory arm at the cut the extension itself uses; extending it would conflate the two). R5 keeps running on the new ledger as a consistency check: on an extended ledger its counterfactual must equal the recorded arm (zero contrast) — the parity test for the implementation, in the spirit of `policy_test.exs`'s rule-parity tests against `backtest.py`.

**The gate, fixed now.** Reading #2 of §4.3 (at **100 closed policy trades** of the fifth start) must read R5 with **the same sign and the day-bootstrapped interval clear of zero**, on the ledger as it stands at 100 — the first 57 included, nothing excluded, nothing re-cut. Then the change is licensed; Vadim's word deploys it. If reading #2's interval includes zero the section stays written and the question moves to reading #3 at 150 (one more look, the last under this registration); two misses close it as NOT CONFIRMED FORWARD and nothing is served. 🔴 Not licensed by any reading: a different cut for the extension, a third extension, a flip exit, extending `explore_cov05`, or deploying before the gate.

**What deploying it means for the forward clock.** A served exit-rule change is a new registered start (the sixth): the fifth start's ledger is backed up and cleared with nothing open, `Policy.hold_minutes/0` stays 240 (the base hold), the constants restated in `policy.ex` / `config_test.exs` / `forward.py`, parity tests added for the extension (same side above the cut → extended; below the cut, opposite side, or a missing bar → closed; the third due → closed), `/api/health` shows the rule name with `_ext2`, and the acceptance replay is run as for the fifth start. R0–R5's readings restart their schedule on the sixth start's ledger; the fifth start's 100+ trades remain the record that licensed the change. **The cost of this is stated:** the fifth start's accumulation ends at the deploy; that is why the gate is at 100, not now.

**Recorded expectation.** Reading #2 at 100 **includes zero** (the first reading's lower edge is +0.4 on twelve days; the next ~43 trades are more days than trades, and the contrast's half-width at 57 is ~58). The section is written so that if it does clear, the change is not designed after the fact.

**Reading #2 — READ 2026-11-09 at 110 closed policy trades (§4.3's run block): R5 +68.1 [−0.4, +168.9] per unit of notional, the same sign, the interval including zero by 0.4 bps on its lower edge. GATE NOT PASSED by the letter.** As written above: the section stays, the question moves to **reading #3 at 150 closed policy trades** (≈ 22 days at the 17-day pace of 1.8 a day, sooner at this week's), the last look under this registration; a second miss closes it as NOT CONFIRMED FORWARD. Nothing served changes. The expectation held in letter and not in spirit — the contrast grew (+21 corrected → +68) and its interval with it, because one evening (2026-10-29) carries 86 % of the Σ difference and the day-clustered bootstrap prices exactly that (§4.3 (iii)). Two things noted beside, neither a licence: R5's executable had booked unextended sized trades wrongly since 09-15 and was corrected before this verdict was written (§4.3; reading #1's R5 is +21.0 [+0.2, +40.7] corrected, still clear); and on the ledger as it stood at the 100th close the same statistic clears zero by +3.0 — recorded as a description because choosing that cut after reading both would be the hindsight this section exists to prevent. The rule, the cut, the two-extension cap and the gate are unchanged for reading #3.

**BUILT 2026-11-09 on Vadim's "E8 (a)+(c)" — NOT DEPLOYED, NOT IN FORCE; the fifth start runs on unchanged.** The code exists so that a pass at reading #3 is a one-step deploy instead of a session of work after the read. What was built, and where: `Policy.extend_hold?/3` (pure: the bar's side equals the trade's, confidence ≥ `explore_threshold/0` — forward.py's `EXT_CUT`, one constant — and fewer than `hold_extension_max/0` = 2 taken), `Policy.rule_name/1` (`cov0.02_hold240_ext2_rqnone_mcnone_SIZED` when in force); `PolicyEngine` state `hold_extension` from `:policy_hold_extension` (env `POLICY_HOLD_EXTENSION`, compose default `false`), applied in `exit_for/4` before the mark fallback and only when the bar served at the due tick IS the exit bar; `extend_hold/2` moves `exit_after_ts` by one hold and increments the row's new `extensions` column (migration `20261109000001`, default 0, runs with `mix ecto.migrate` at the app's start), counted `hold_extended_1` / `hold_extended_2` on `/api/health`, which now also carries `rule` and a `hold_extension` block (enabled, max, cut, arms); `Ledger.close_trade/4` names the eventual timer close `ext1_timer` / `ext2_timer`. `forward.py`'s R5 resumes from a row's `extensions`, so on a ledger the served rule has acted on its counterfactual reconstructs every row as itself — the zero-contrast parity this section asked for (`tests/test_forward.py`, planted). Tests: `policy_test.exs` (the rule's four cases and the name), `policy_engine_test.exs` (five end-to-end: a persisting exit bar extends the policy and flat rows by one hold and closes the explore row on its timer, the slot held; the extended hold closes at ITS bar's close as `ext1_timer`, booked size × (raw − cost); the third due closes as `ext2_timer`; a later bar than the exit bar closes, never waits or extends; the default closes on the timer with the fifth start's rule name), `config_test.exs` pins the explore cut and the max — the whole Elixir suite green in Docker. **Deviations from the letter above, none a change of rule:** (i) the pilot's row is not "mirrored" from the policy row's decision but put through the same test itself — same bar, same side, same count, so the same answer, and a pilot row the brakes closed earlier has nothing to extend; (ii) "a bar missing at the due tick is a close" is implemented as "the bar served at the due tick must be the exit bar": a later bar closes at that bar's close as today, and the `closed_at_mark` fallback never extends; (iii) the arms are a list in one place (`@extended_arms`: `policy`, `flat_size`, `live`), `explore_cov05` left out as registered. **The deploy, when the gate passes and Vadim says so — the sixth start, as the fifth was started (BACKLOG row 1's runbook):** `POLICY_HOLD_EXTENSION=true` in the VM's `.env` and the compose service (and, for whichever of §4.6 / §4.7 passed in the same read, `POLICY_HOUR_FILTER=true` / `MAX_DAILY_LOSS_PCT=off` — one start for all that passed); the fifth start's ledger backed up (`paper_trades`, `policy_bars`) and cleared with nothing open; the app recreated (the migration runs at boot); `/api/health` `rule` ending `_ext2_…`, `hold_extension.enabled true`, `checkpoint_bound true`; acceptance the same day — the first `hold_extended_1` and the first `ext1_timer` close at its bar's close, R5 on the new ledger reading a zero contrast; `forward.py`'s reading schedule restarts at 50. The fifth start's 150 trades stay the record that licensed it.

**Reading #3 — READ 2026-11-17 at 154 closed policy trades (§4.3's run block): R5 +45.7 [−0.9, +127.5] per unit of notional, the same sign, the interval including zero by 0.9 bps. The second miss — CLOSED as NOT CONFIRMED FORWARD, as the gate paragraph says; nothing is served.** The code stays in the tree behind `POLICY_HOLD_EXTENSION` (default false, off on the VM) and is not deployed by any later reading under this registration; R5 keeps printing in the ledger's readings as a description. Three readings, three positive contrasts (+21.0, +68.1, +45.7), the lower edge within one bps of zero each time — unresolved at this count, which is the case the two-look limit was written for. A new registration (a different gate count, not a different rule) would be Vadim's decision and a fresh section, not a re-read of this one.

### 4.6 Pre-registration of a served change: §9.2's hour set as an entry filter — WRITTEN 2026-11-09 on Vadim's "E9", after reading #2 and before reading #3; NOT IN FORCE until its gate — **READING #3 2026-11-17: GATE NOT PASSED (interval clear, in-set share 59.7 % < 60 %); one look left, reading #4 at 200** — **READING #4 2026-12-03: SECOND MISS (the interval includes zero, in-set share 58.3 %) — CLOSED, NOT CONFIRMED FORWARD**

**Why now, and what this is.** WALKFORWARD §9.2 chose a UTC entry-hour set by a mechanical rule on F0+F1 on 2026-09-10 — **{0, 1, 2, 3, 4, 5, 7, 9, 10, 11, 12, 13, 14, 18, 21, 22}**, 16 hours, excluded 6, 8, 15, 16, 17, 19, 20, 23 — and did NOT confirm it on F2+F3 (MDE 12.8 bps a trade there). §4.3's R3 has read the same set on the forward ledger as a sub-sample contrast at every reading: #1 +89.9 [−5.7, +324.8] (41 / 16 trades), **#2 +198.7 [+22.7, +406.1]** (in-set 71 trades +55.0 on 21 days; excluded 39 trades −143.7 on 11 days). The interval clear of zero at #2 licenses, as §4.3 registered, *writing* this section. It is written now so the rule and its gate are fixed before reading #3 can suggest them. **Nothing changes on the VM until the gate below passes and Vadim says so.**

**The served rule.** `Policy.decide/3` takes a ctx field `entry_hours` (a set of UTC hours, or `nil` = every hour); a bar whose `bar_ts` hour is outside the set is skipped with the named reason `:hour_excluded`, before the serial-per-pair test and the regime test, so a freed pair may take a later in-set bar (§9.2's re-simulated arm, not a sub-sample). The engine passes the set above — a frozen constant in `policy.ex`, pinned in `config_test.exs` — for the **`policy` and `flat_size` arms** (`decide_flat/3` delegates, so the A/B keeps differing in size alone); the **`live` pilot** mirrors the policy's executions as today and so inherits the filter; **`explore_cov05` is not filtered** (it passes `nil`), so one arm keeps recording the unfiltered rule at the explore cut. The cut, hold, ladder, cost and brakes are unchanged. 🔴 Not licensed by any reading: a different set, an hour added or removed by hand, a per-pair set, filtering the explore arm.

**The gate, fixed now.** Reading #3 of §4.3 (at **150 closed policy trades** of the fifth start) must read R3 with **the same sign and the day-bootstrapped interval clear of zero**, on the ledger as it stands — nothing excluded, nothing re-cut — **and** the in-set share of the recorded policy trades must be **≥ 60 %** (§9.2's retention clause: 64.5 % at #2; a filter that confirms by discarding most of the sample is a coverage change in costume). Then the change is licensed; Vadim's word deploys it. If the interval includes zero or the share is under 60 %, the section stays written and the question moves to reading #4 at 200, the last look under this registration; two misses close it as NOT CONFIRMED FORWARD.

**What deploying it means.** A served entry-rule change is a new registered start: it deploys **with the sixth start**, together with §4.4 and §4.7 if theirs pass, alone otherwise — never as a start of its own beside another. After it, R3's excluded subset is empty by construction on the new ledger (the reading prints "none"); the filter is not re-confirmable forward on the arm it filters, only against the unfiltered explore arm as texture. The evidence that licensed it is the fifth start's.

**Recorded expectation.** Reading #3 **clears zero, by a small margin, more likely than not**: the two readings so far were +90 and +199 on a set fixed before any forward trade existed, and 40 more trades at the recent pace add ≈ 4 excluded-hour days. Stated beside, the weakness: at #2 the excluded side is 39 trades on 11 entry days, and 2026-10-29's evening (hour 20, excluded) is −7,800 bps × size of it; the interval's lower edge will move with whether such a day recurs.

**BUILT 2026-11-09 on Vadim's "build E9 and E10" — NOT DEPLOYED, NOT IN FORCE.** `Policy.entry_hours/0` is the set above as a literal (pinned in `config_test.exs`); `Policy.decide/3` takes `ctx.entry_hours` (`nil` / absent = every hour, today's rule) and skips a bar outside it as `:hour_excluded`, placed after the cut test and before serial-per-pair, so a held pair's excluded bar names the hour and a freed pair may take a later in-set bar; `decide_flat/3` delegates, so the control declines for the same reason (its parity test gained the case). `PolicyEngine` state `hour_filter` from `:policy_hour_filter` (env `POLICY_HOUR_FILTER`, compose default `false`) passes the set for the `policy` and `flat_size` arms and `nil` for `explore_cov05`; `/api/health` reports `rule` ending `_hours16` and an `hour_filter` block (enabled, hours, arms). Tests: `policy_test.exs` (the set, every hour enters without it, in / out on both arms with it, the clause order), `policy_engine_test.exs` (an excluded-hour top-2 % bar skipped on the A/B pair and taken by the explore arm with no risk slot used; an in-set bar trades on both; the default trades the excluded hour and carries the plain rule name) — the full Elixir suite green in Docker. Deploy: `POLICY_HOUR_FILTER=true` with the sixth start (§4.4's deploy paragraph).

**Reading #3 — READ 2026-11-17 at 154 closed policy trades (§4.3's run block): R3 +183.2 [+60.8, +315.4], the same sign, the interval clear of zero (in-set +76.2 on 92, excluded −107.0 on 62) — and the in-set share 92 / 154 = 59.7 %, under the 60 % retention clause by 0.3 points (59.3 % at the 150th close). GATE NOT PASSED by the letter; the question moves to reading #4 at 200 closed policy trades, the last look.** Nothing served changes. Against the expectation ("clears zero by a small margin"): the interval clears by a wide one; the clause that failed is the one about how much of the sample the filter keeps (64.5 % at #2 → 59.7 %: of the 44 trades since, 21 in-set and 23 excluded).

**Reading #4 — READ 2026-12-03 at 204 closed policy trades (§4.3's run block): R3 +88.8 [−57.1, +213.0], the same sign, the interval including zero (in-set +21.4 on 119, excluded −67.5 on 85), and the in-set share 119 / 204 = 58.3 % (57.5 % at the 200th close). Both clauses fail — the second miss: CLOSED as NOT CONFIRMED FORWARD, as the gate paragraph says; nothing is served.** The code stays in the tree behind `POLICY_HOUR_FILTER` (default false, off on the VM) and is not deployed by any later reading under this registration; R3 keeps printing as a description. What moved it: of the 50 trades since #3, 27 are in-set and 23 excluded, and the six losing entries of 2026-12-03 (six longs at the top rung, hours 5, 7 and 9, all in-set, −3,536 bps × size) took the in-set mean from +76.2 to +21.4. Four readings: +89.9, +198.7, +183.2, +88.8 — positive every time, clear of zero twice, never with the retention clause met at a gated look.

---

### 4.7 Pre-registration of a served change: the paper policy arm no longer refused by RiskManager's daily-loss limit — WRITTEN 2026-11-09 on Vadim's "E10", after reading #2 and before reading #3; NOT IN FORCE until its gate — **READING #3 2026-11-17: GATE NOT PASSED (the interval includes zero); one look left, reading #4 at 200** — **READING #4 2026-12-03: GATE PASSED (+217.3 [+89.3, +345.4] on 59 trades / 11 days) — LICENSED, NOT DEPLOYED; Vadim's word deploys it as the sixth start** — 🟢 **DEPLOYED 2026-12-12: THE SIXTH START, IN FORCE since 08:16:06 UTC (the paragraph "Deploy 2026-12-12" below)**

**Why now, and what this is.** `RiskManager` refuses a `policy` entry once the day's booked paper P&L is at or under −5 % of its paper capital (the "−50/day" of M3_FIDELITY §4.2, $50 of $1,000). §4.3's R4 reconstructs every refused trade from its `flat_size` twin; at reading #2 the **18 refused trades read +283.7 [+140.3, +427.0]** per unit of notional (win 0.89) on 4 entry days, and the recorded arm −26.4 against the counterfactual arm's +28.2 — the limit costs the recorded arm ≈ 55 bps per notional on this ledger. **13 of the 18 are one morning**, 2026-10-30 00:30 → 01:40 UTC: the 10-29 evening's eleven long entries into a market-wide drop closed at a loss after midnight, tripped the day's limit, and the bounce the model then called was refused. M3_FIDELITY §4.2 CLOSED the question on 2026-09-13 by making R4 the unbiased estimator and keeping the limit as "a real-money brake the paper test is meant to exercise" — and since 2026-09-21 the real money has brakes of its own (`LivePilot`: `daily_loss_usd` 20, `max_total_loss_usd` 200, the 10 % stop; REAL_MONEY_TRACK §7), so the paper limit now does two things only: truncates the paper arm's left tail, and — because the pilot mirrors *executions* — refuses the pilot the same entries. The interval clear of zero licenses *writing* this section; it is written now so the rule and gate are fixed before reading #3. **Nothing changes on the VM until the gate below passes and Vadim says so.**

**The served rule.** `RiskManager.check/1` no longer applies the `daily_loss_limit` clause to the paper `policy` arm's entries — a configuration (`MAX_DAILY_LOSS_PCT=off` → `max_daily_loss_pct: nil`, the clause skipped), not a removal: every other check stays (slots, the notional cap, leverage, the brake prices), `record_close/1` keeps booking the day's P&L so `/api/health` still shows it, and the `live` pilot keeps `LivePilot`'s own daily and total brakes, which are the money's protection. The `flat_size` arm never passed through `RiskManager`; after the change neither arm is refused for a bad day, and the one acknowledged way the two arms could diverge (`Policy.decide_flat/3`'s doc, §4.1) is closed. 🔴 Not licensed: a different limit (a number chosen from four days is the thing to avoid), touching the pilot's brakes, or any other `RiskManager` check.

**The gate, fixed now.** Reading #3 of §4.3 (at **150 closed policy trades** of the fifth start) must read R4's **suppressed rows alone** with **the same sign and the day-bootstrapped interval clear of zero**, on the ledger as it stands — the set as `risk_rejections` and the flat-only rows define it, nothing excluded. Then the change is licensed; Vadim's word deploys it. If the interval includes zero the question moves to reading #4 at 200, the last look; two misses close it. Stated now, not a gate: the set grows only on days the limit trips (4 of 33 so far), so at 150 it may be the same 18 rows on 4 clusters re-read — a pass by the letter on thin clusters; Vadim's word is where that weighs.

**What deploying it means.** A change to which trades exist is a new registered start: it deploys **with the sixth start**, together with §4.4 / §4.6 if theirs pass, alone otherwise. After it, R4's population is empty by construction on the new ledger (the reading prints "none", and §4.2's bias is zero), and the recorded policy arm IS the unconditional estimate — the thing R4 existed to supply.

**Recorded expectation.** Reading #3 **clears zero**: the refused set is the bounce after a limit-tripping drop by construction, and every limit-tripping day so far has been followed by one. The honest caveat is the one above — the clusters are few, and a pass on four of them is a pass about one kind of day.

**BUILT 2026-11-09 on Vadim's "build E9 and E10" — NOT DEPLOYED, NOT IN FORCE.** `RiskManager` accepts `max_daily_loss_pct: nil`: the `daily_loss_limit` clause is skipped when the value is not a number, every other check stands, `record_close/1` still books the day's P&L, and `get_stats/0` reports `daily_loss_limit: nil` so `/api/health`'s `risk` block says the clause is off. `MAX_DAILY_LOSS_PCT=off` in `runtime.exs` is the switch (any number is the limit as before; the compose default `0.05` is the fifth start's). Test: `risk_manager_test.exs` — a −90 % day refuses nothing with the clause off while the slot cap still refuses — the full Elixir suite green in Docker. The pilot's `LivePilot` brakes are not touched by any of this. Deploy: `MAX_DAILY_LOSS_PCT=off` with the sixth start (§4.4's deploy paragraph).

**Reading #3 — READ 2026-11-17 at 154 closed policy trades (§4.3's run block): the suppressed rows alone +167.3 [−23.1, +357.7] on 35 trades and 7 entry days (18 on 4 days at #2: +284 [+140, +427]), the same sign, the interval including zero. GATE NOT PASSED; the question moves to reading #4 at 200 closed policy trades, the last look.** Nothing served changes. The expectation ("clears zero") did not hold: the three new limit days brought 17 refused trades that were not the bounce the first four days were (win 0.89 → 0.71). The counterfactual arm (+32.8 against the recorded −4.9) remains the number to quote for the rule's unconditional edge.

**Reading #4 — READ 2026-12-03 at 204 closed policy trades (§4.3's run block): the suppressed rows alone +217.3 [+89.3, +345.4] on 59 trades and 11 entry days (win 0.75), the same sign, the interval clear of zero. GATE PASSED — the change is LICENSED; NOT DEPLOYED, NOT IN FORCE until Vadim's word (decision E11, BACKLOG's handoff).** It passes at either count (+182.3 [+40.4, +324.3] on 50 / 10 days at the 200th close). §4.4 and §4.6 are closed, so it would deploy alone: `MAX_DAILY_LOSS_PCT=off`, the sixth start, by §4.4's deploy paragraph without the extension lines (the fifth start's ledger backed up and cleared with nothing open, the app recreated, `/api/health` `risk.daily_loss_limit: null`, the acceptance replay, the reading schedule restarting at 50). The counterfactual arm reads +43.3 against the recorded −17.5 — the clause costs the recorded arm ≈ 61 bps per notional on this ledger, and is what makes R0's contrast read −57.6 [−112.0, −8.3]. **The caveat the gate paragraph asked to be weighed, with today's numbers:** 11 limit days of 45; three of them (10-30, 11-21, 12-03) carry +11,015 of the suppressed rows' +12,121 flat bps, the other eight sum to +1,106 on 28 trades — a pass about the bounce after a market-wide drop, on three such days. And what the change does not do: the pilot mirrors the policy's executions, so with the clause off it is offered the entries the paper limit refuses today, and `LivePilot`'s own `daily_loss_usd` 20 then decides — on 12-03 the pilot stood at −$16.55 of that $20 after three trades.

**Deploy attempt 2026-12-10 — THE LEDGER WAS CLEARED AND THE CLAUSE IS STILL ON: §4.7 is NOT IN FORCE, no sixth start exists yet (BACKLOG decision E14).** On Vadim's word of that day the guarded script (`scripts/vm_sixth_start.sh`, version 1) caught the first moment with no open row at 19:25:05 UTC: app stopped 19:25:19; the fifth start's ledger as it ended — 228 closed `policy`, 348 `flat_size`, 796 `explore_cov05`, 150 `live` — backed up to `~/paper_trades_start5_20261210.csv` (1,522 rows, md5 `816d88ed…`) and `~/policy_bars_start5_20261210.csv` (232,127 rows, md5 `4ebe4214…`); `.env` backed up (`.env.bak.sixth_20261210`) and `MAX_DAILY_LOSS_PCT=off` added; 1,372 non-`live` rows and every `policy_bars` row deleted, the 150 `live` rows kept; app container recreated, started 19:25:49 UTC. Health at 19:26:53: `checkpoint_bound` true, 12 served, `last_error` null, the pilot enabled with nothing open and its total −105.70 intact — and **`risk.daily_loss_limit: -50.0`, not null.** **Cause, a defect of the 2026-11-09 build:** `runtime.exs` read `MAX_DAILY_LOSS_PCT` inside its `:prod` block only, and the VM's container runs `MIX_ENV=dev` (the container held the variable; the app never read it) — the same defect the credentials had until 2026-09-10, written in that file's own comment. `risk_manager_test.exs` passed `max_daily_loss_pct: nil` directly, so nothing ever exercised the variable in the deployed environment, and the script printed the health line instead of asserting it. **What runs since 19:25:49 UTC: the fifth start's rule, clause on, on an emptied paper ledger** — rows that belong to neither start; they are backed up and cleared again when the fix deploys. **The fix, in the repository only (not on the VM):** the switch is read in `runtime.exs`'s every-environment-but-test block whenever the variable is set (`"off"` → `nil`); `runtime_env_test.exs` reads `runtime.exs` as `:dev` (off → nil and it survives the merge over 0.05; a number is the limit; unset leaves 0.05); the Elixir suite 203 + 20 green in Docker; `mix run --no-start` under `MIX_ENV=dev` prints `nil` / `0.07` / `0.05` for `off` / `0.07` / unset. `scripts/vm_sixth_start.sh` version 2 pulls the fix with the app stopped, **proves the switch reads `nil` in the VM's own environment before the ledger is touched**, and fails unless the health block reads `daily_loss_limit: null`.

**Deploy 2026-12-12 — THE SIXTH START: IN FORCE since 2026-12-12 08:16:06 UTC (the app container's start), the daily-loss clause OFF; BACKLOG decision E14 = (a), on Vadim's "Ok go with option 1" after his push of `main` (`origin/main` = `e8c5ad1`).** `scripts/vm_sixth_start.sh` version 2 (md5 `6c8775ea…` on the laptop and the VM) under its retry loop, started 08:06:36 UTC: the 08:10 window was not flat (one `explore_cov05` row open; it closed 08:12:41), the 08:15 window was — flat at 08:15:05, app stopped 08:15:17, the checkout pulled `7f385f6` → `e8c5ad1` with the app down (on the app's side: the switch read in every environment, §4.9's pair filter behind its flag (off), tests; `ml_inference` not recreated), `.env` already read `MAX_DAILY_LOSS_PCT=off` from 12-10. **The proof before the ledger was touched: `CLAUSE=nil ENV=dev`** — the app's own config in the VM's own environment. The interim ledger of 12-10 19:25:49 → 12-12 (a registered start's it never was): 4 closed `policy`, 4 `flat_size`, 13 `explore_cov05`, 151 `live`, 5,304 `policy_bars` rows — backed up to `~/paper_trades_presixth_20261212T0810.csv` (172 rows, md5 `79457987…`) and `~/policy_bars_presixth_20261212T0810.csv` (5,304 rows, md5 `c947ee82…`); the 21 non-`live` rows and every `policy_bars` row deleted, the 151 `live` rows kept (E11's recorded deviation); the app recreated and started 08:16:06 — stopped 49 seconds.

⚠️ **The script's own last line reads `FAILED … LOOP END rc=7`, and the start stands — recorded, not smoothed over.** Its closing assertion asks for `daily_loss_limit` null AND `checkpoint_bound` true AND 12 served pairs AND no `last_error`, and read health once, 43 seconds after the start: `risk.daily_loss_limit None`, served 12, `last_error None`, **`checkpoint_bound False`** — the checkpoint is bound at the first inference answer, which had not arrived yet (version 1 on 12-10 happened to read later and printed `True`). Read by hand at 08:17:22 UTC, 76 seconds after the start: `daily_loss_limit: null`, `checkpoint_bound: true` on `d4621b0f…` (X8″ seed 3 — the fifth start's checkpoint, unchanged), 12 served, `last_error: null`, cut 0.5860595703125, rule `cov0.02_hold240_rqnone_mcnone_SIZED`; at 08:27:24, after the boot grace: `last_tick_at` 08:27:06, skips `boot_grace` 14 / `below_coverage` 22 / `bar_already_recorded` 168, `risk_rejections` {}, hour filter / hold extension / pair filter all `enabled: false`; `paper_trades` holds the 151 `live` rows only, `policy_bars` 36 rows (12 pairs × the 08:10, 08:15, 08:20 bars). Every condition the assertion names holds; what failed is when it looked. A line saying so was appended to the VM's `~/sixth_start_20261210.log` under the FAILED. No loop is running. **The script's defect for the next start (the seventh, if §4.8 or §4.9 passes): the health assertion must wait for `checkpoint_bound` (poll up to a few minutes), not read once.** Nothing was open across the restart; the pilot's rows are intact (151, realised total −$106.59; it was −$105.70 at 150 on 12-10). **The collector across the restart (checked 08:31 UTC on the VM):** 5m candles complete on all twelve pairs (18 of 18 bars 07:00 → 08:30, last bar 08:30), order-book snapshots fresh on all twelve; the largest gap between two book snapshots of one pair in 08:00 → 08:30 is 5 min 16 s — longer than the 49-second stop (the recreated container compiles the pulled code before its collectors start), and not repairable.

**What starts now.** The sixth start's ledger counts from 2026-12-12 08:16:06 UTC: `./scripts/gcp_forward_ledger.sh` readings at 50 / 100 / 150 / 200 closed `policy` trades as before; §4.8's R5 and §4.9's R6 are read once each at its reading #4 (200); R4's population is empty by construction on this ledger. ~~Owed: the acceptance replay~~ — DONE 2026-12-22, next paragraph.

**Acceptance replay of the sixth start, 2026-12-22 — ACCEPTED: the live path reproduces offline on every row that could decide anything** (`ml/train/output/probe/accept_76_s6.py`, the sixth-start variant of `accept_76.py`: a bar-keyed row names its own bar, so there is no search — the row's `price` either is that bar's final close or the row is unidentified; log `ml/train/output/probe/serve_vs_eval/accept_76_s6_20261222.log`, table `…/accept_76_s6_20261222.csv`, sha256 `be10b275…`, both untracked). Inputs exported read-only from the VM at 05:25 UTC: every `policy_bars` row of the start (34,176 rows, twelve pairs, bars 2026-12-12 08:10 → 12-22 05:25, 598 at or above the cut), candles / funding / open interest from 2026-11-10 upserted into the laptop's `fluxtrader_vm` scratch database, and the served checkpoint copied out of the VM's container (sha256 `d4621b0f…f140` on both machines). Three arms, as on 2026-09-11 and for the fifth start: L the live row; S the live path replayed (`serve.predict_symbol` with its candle tail bounded at the row's bar) — **run on all 34,176 rows, not a sample**; E the offline scorer on the same bars. **Result: the bar identified on 34,173 rows, each on its own `bar_ts` (lag 0); `last_closed_bar_open_time` and `price` equal the replay's on all of them; live == S exact at four decimals on 34,172; live == E within 6e-5 on 34,173 (max 5.0e-5, median 2.5e-5 — the storage rounding); all 598 gated rows identified and equal to both S and E.** Insert time minus bar close: 48 … 306 s, median 138 s (the 40-s settle plus the cycle). **The four rows that are not "exact", each looked at:** (1) WLDUSDT, bar 12-20 17:10 — live 0.5548 against 0.5547 replayed and 0.55475 offline: a rounding tie at the fourth decimal, not a difference. (2–4) 1000PEPEUSDT at bars 12-21 00:45 and 08:55 and AVAXUSDT at 12-21 08:55 — the recorded `price` (0.0040136; 0.0039515; 5.800) lies inside its bar's range and is not the bar's final close (0.0040119; 0.0039512; 5.801): the row was scored, 102 s and 85 s after the bar closed, on a candle the collector's poll had not yet refreshed to its final values (the app's log shows a transport timeout on another pair's poll inside the first window and nothing at the second; the cause was not pursued further). Confidences 0.5038 / 0.5049 / 0.5026 against the 0.5861 cut: no decision, no trade. This is §7.6's stale-last-candle shape appearing mid-run, at **3 rows in 34,176**; on the fifth start it appeared only at boot (13 rows), and here the boot rows are all identified. 🔵 Recorded as a measured rate, not a defect to fix now: a gated row scored on a not-yet-final close would decide on a price a few ticks off the bar's close; it has not happened on either start (0 of 720 gated rows).

**Reading #1 of the sixth start — READ 2027-01-02 13:24–13:26 UTC at exactly 50 closed policy trades (§4.3's run block, `./scripts/gcp_forward_ledger.sh`, exit 0; `logs/forward_ledger_20270102.log`, md5 `23c4be75…`; the export `ml/train/output/forward/paper_trades_20270102.csv`, 460 rows, md5 `81279393…`, and `policy_bars_20270102.csv`, 73,320 rows). Every interval but one includes zero; R2 (the regime split) reads −106.3 [−180.0, −13.4], clear of zero — as registered that licenses *writing* a served-change registration, nothing more (BACKLOG decision E15, recommended: not written). Nothing served changes.** Consistency ok (one checkpoint, the served cut and ladder on every row); entries 2026-12-14 03:25 → 2027-01-02 06:45 UTC, 17 entry days; 3 rows open at the export (one on each paper arm); exit-bar parity 50 of 50. Net bps per unit of notional, day-clustered: **the policy arm −32.0 [−93.5, +29.6]** (50, win 0.50; Σ net −2,301). **R0** policy −32.0 vs flat_size −25.4 [−84.1, +33.2] on the same 50 bars, contrast **−6.6 [−13.5, +3.7]** — the ladder costing, the interval including zero. **R1** tight − marginal +49.2 [−122.6, +228.4] (13 tight at cov 0.015), +88.5 [−34.4, +294.6] (8 at 0.01288), +90.6 [−11.0, +176.3] (5 at 0.01) — the same sign at every cut, every interval including zero, on 5–13 trades. **R2** top quintile **−69.4 [−137.2, −1.6]** (28 trades, 9 days, win 0.39) vs below **+37.0 [−29.2, +103.1]** (22, 13 days, win 0.64), contrast **−106.3 [−180.0, −13.4]**; rungs traded 0.6667×3, 1×6, 1.3333×13, 1.6667×28 — the ladder put its largest size on the 28 trades that lost. **R3** in-set −52.6 (35) vs excluded +18.2 (15), −70.9 [−219.7, +127.5] — §9.2's set the wrong way round, as at the fifth start's end (closed, §4.6). **R4** empty, as by construction (the clause is off; `risk_rejections` holds no paper refusal). **R5** (description only until reading #4, §4.8): 12 first and 2 second extensions, 10 later trades swallowed; counterfactual −31.0 vs recorded −32.0, contrast +1.0 [−27.6, +33.8], Σ net difference +516. **R6** (description only until reading #4, §4.9): kept (no BTCUSDT / ETHUSDT, 25 rows) −45.1 vs all −32.0, contrast −13.1 [−42.3, +41.1] — against the change; the gate as it would read here: not met. **What R2's clear interval is worth, said with the record beside it.** The same contrast on the fifth start read +167 [−15, +362] at 57, −45 [−193, +161] at 110, +35 [−76, +157] at 154 and −31 [−150, +86] at 204 — four signs in four readings, never clear; R3 was clear of zero twice (110, 154) and included it at 204; R5 was clear at 57 and missed at 110. This is one contrast of six at a first reading, on 9 top-regime days, and §4.3 calls the first two or three readings texture in all but name. It points the way BACKLOG row 7's book-era observation did (the top quintile losing, the calm subset earning) and against M3-2's premise for the ladder. **Priced before recommending anything (E15):** a registration written now could honestly gate only on trades entered after this export — about 150 by reading #4; the fifth start's interval at 204 trades was ±118 bps, so about ±138 on 150: such a gate clears only if the true contrast is about as large as today's −106 or larger, and a first-reading estimate picked as the one clear contrast of six overstates. The reachable word is NOT CONFIRMED on almost any truth the record makes plausible. The sizing half of the question is already carried at far better resolution by R0 (paired on the same bars, ±8.6 bps at 50 against R2's ±83) and is read again at every 50. **Not read, not done:** no sub-split of R2 by pair, day or side; no re-simulation; the side arms (`explore_cov05` 170 closed, `live` 187) not read. Next reading at 100 closed — at this ledger's 2.6 closes a day ≈ 2027-01-21 (01-18 … 01-26).

---

### 4.8 Re-registration of §4.4's served change (hold extension, `persist05`) on the sixth start's ledger — WRITTEN 2026-12-04 on Vadim's "Yes, let's go in proposed order", before the sixth start exists; NOT IN FORCE until its gate

**Why now, and what this is.** §4.4 closed at reading #3 under its two-look rule with three positive contrasts whose lower edges sat within one bps of zero (+21.0 [+0.2, +40.7], +68.1 [−0.4, +168.9], +45.7 [−0.9, +127.5]); reading #4, a description by then, read **+52.4 [+7.2, +113.1]** at 204 trades. §4.4's own last line names the path: *a new registration — a different gate count, not a different rule — is Vadim's decision and a fresh section.* This is that section (BACKLOG row X26). 🔴 The fifth start's ledger suggested it and counts for nothing here: the gate below is read on the **sixth start's** ledger alone.

**The served rule.** §4.4's, unchanged in every constant: at a trade's timer exit bar, the same side with confidence ≥ 0.5500438213348389 extends the hold by 240 minutes, at most twice; arms `policy`, `flat_size`, `live`; the code is the one built 2026-11-09 behind `POLICY_HOLD_EXTENSION` (default false). R5 in `forward.py` is the estimator, unchanged.

**The gate, fixed now — one look.** The sixth start's reading **#4, at 200 closed policy trades**: R5 with **the same sign and the day-bootstrapped interval clear of zero**, on the ledger as it stands, nothing excluded. A miss closes the question as NOT CONFIRMED FORWARD; there is no second look. R5 keeps printing at 50, 100 and 150 as a description and decides nothing there. Why 200 and one look: on the fifth start the interval first cleared at 204, and three looks at 57 / 110 / 154 spent the registration on counts where the half-width was still ± 60–85.

**What deploying it means.** As §4.4's deploy paragraph: a served exit-rule change is a new start (the seventh), the sixth start's ledger backed up and the paper arms cleared with nothing open, `POLICY_HOLD_EXTENSION=true`, Vadim's word.

**Recorded expectation.** About even. The effect has been +21 … +68 at four counts and the folds were positive on every fold and seed (§9.7, NOT CONFIRMED at +25.7 [−23.2, +74.7]); but the lower edge at 204 was +7 on a ledger that had already been looked at three times, and the sixth start's policy arm differs from the fifth's (no daily-loss refusals, so more trades on the days after a loss).

---

### 4.9 Pre-registration of a served change: no entries on BTCUSDT and ETHUSDT — WRITTEN 2026-12-04 on Vadim's "yes" (BACKLOG E13), before the sixth start exists and before any code; BUILT the same day behind `POLICY_PAIR_FILTER` (default false); NOT IN FORCE until its gate

**Why now, and what this is.** WALKFORWARD §9.10 (X25-A) read the incumbent's own trades on the served recipe's folds with and without the two market-defining pairs: on the decision folds the trades without them earn **+5.47 bps per unit of notional more, 95 % [+2.33, +8.61]** (z 2.394: [+1.63, +9.31]; every seed-number and both folds positive), and the dropped BTC + ETH trades earn **+0.07 [−24.52, +24.67]** after their own cost against +37.08 on the other ten. §9.3's mechanism: the call is mostly a market-direction call, the alts carry it at a beta of 1.18–2.25, and the two pairs that are the market get the market's part and no more. §9.10's licence is to *write* this section, with its gate on forward days. It is written now so the rule and gate are fixed before the sixth start's ledger holds a trade. 🔴 The fifth start's ledger suggested the question (BTC −21 / −22, ETH +3 / −15 a trade at the two cuts) and counts for nothing here. **Nothing changes on the VM until the gate below passes and Vadim says so.**

**The served rule.** `Policy.decide/3` takes a ctx field `excluded_pairs` (a list of symbols, or `nil` / absent = none, today's rule); a bar at or above the cut whose pair is in it is skipped with the named reason `:pair_excluded`, placed with §4.6's hour test — after the cut, before serial-per-pair. The engine passes the frozen literal **`["BTCUSDT", "ETHUSDT"]`** (`Policy.excluded_pairs/0`, pinned in `config_test.exs`) for the **`policy` and `flat_size` arms** (`decide_flat/3` delegates, so the A/B still differs in size alone); the **`live` pilot** mirrors the policy's executions and so inherits it; **`explore_cov05` is not filtered**, so one arm keeps recording both pairs at the explore cut. Both pairs stay collected, served, scored, in `policy_bars`, in the coverage cut's population and in the regime key — only the entry is withheld. 🔴 Not licensed by any reading: a third pair, a different pair, a per-pair cut or size, filtering the explore arm.

**The gate, fixed now — one look.** A new reading of §4.3, **R6**, defined here before the ledger it reads exists: on the `policy` arm's closed rows, **KEPT = rows whose pair is not BTCUSDT or ETHUSDT; contrast = net per unit of notional of KEPT − net per unit of notional of ALL rows** (the ledger's own `net_bps` and `size`, so each row's own per-pair cost is in it), day-bootstrapped as every other contrast of §4.3 (2,000 draws, seed 20260913, days of the union, both means recomputed on the same draw). Printed beside it and not deciding: the dropped rows' own net per notional with its day-clustered interval, their count and share. **The gate: the sixth start's reading #4, at 200 closed policy trades — R6's contrast positive and its interval clear of zero, on the ledger as it stands.** One look; a miss closes the question as NOT CONFIRMED FORWARD. R6 prints at 50, 100 and 150 as a description and decides nothing there. The subset is exact (serial per pair, no cap: withholding two pairs moves no other trade), so no new arm is needed to read it.

**What deploying it means.** A change to which trades exist is a new registered start: the one after the sixth, together with §4.8's extension if that passes at the same look — one start for all that passed. After it R6's dropped subset is empty by construction on the `policy` arm; the explore arm's BTC and ETH rows remain the only forward record of them. The registration that deploys it must restate the two fold numbers above: where the dropped trades are worth zero, the change frees fees, variance and — for the pilot, eight slots of $200 — capacity on cluster days, rather than adding return.

**Recorded expectation.** **About even.** The fold effect is +5.5 with an SE of 1.6 over 304 days; at 200 trades and ≈ 45 days the forward SE of this contrast will be several times that, so the gate passes only if the forward gap between the two groups is large, as it was on the fifth start (≈ +15 on the contrast) — and that ledger is the one that suggested the idea. A positive sign with the interval including zero is the single most likely outcome, and by the letter that closes it.

**Built 2026-12-04, after this section's commit (`2040910`); NOT IN FORCE.** `Policy.excluded_pairs/0` and the `:pair_excluded` branch of `Policy.decide/3` (after the cut and the hour, before serial-per-pair); `PolicyEngine` state `pair_filter` from `POLICY_PAIR_FILTER` (`config/runtime.exs`, `docker-compose.yml`, default **false**), passed to the `policy` and `flat_size` arms only; the pilot opens only from the policy arm's entry (`mirror_live`), so it inherits it. `/api/health` reports `pair_filter: {enabled, excluded, arms}` and the rule's name gains `_excl2` when it is on. `forward.py` prints **R6** (`reading_pairs`, constant `R6_DROPPED`) on every ledger read. Tests: `policy_test.exs` (4), `policy_engine_test.exs` (3: on → BTC and ETH skipped on policy / flat_size / live and taken by explore; on → another pair trades; off → today's rule), `config_test.exs` pins the list; `test_forward.py` (2, R6 by hand and its gate). Elixir 199 + 20 green, `test_forward.py` 6 ok. To deploy after a pass, on Vadim's word: `POLICY_PAIR_FILTER=true` in the VM's `.env` with a new registered start.

**Correction to the expectation, 2026-12-04, same day, gate and rule unchanged.** The paragraph above cites the fifth start's contrast as "≈ +15"; that was an estimate from the per-pair texture. Smoke-running R6 on the fifth start's export (`paper_trades_20261203.csv`, 204 policy rows, the ledger that suggested the idea and counts for nothing) prints **kept − all +7.60 [−14.57, +30.41]** (kept 149 rows −9.92, dropped 55 rows −36.55, all −17.53 per notional) — **not met**. So even a repeat of the fifth start's gap would miss the gate at 200 trades. **Expectation restated: a miss is more likely than a pass**; the gate would need a forward gap roughly twice the fifth start's, or a much quieter ledger.

---

### 4.5 Served change: the row and the exit keyed on the served bar, and a 40 s settle — BUILT 2026-10-21 on Vadim's "Ok, go A plus B"; DEPLOYED 2026-10-21 15:02:33 UTC on his "push and deploy" (deploy record at the end of the section)

**What was wrong.** `serve.py` scores the last *settled* closed bar and reports it (`last_closed_bar_open_time`); `predict.ex` discarded that and stamped the wall clock; the engine floored the wall clock to the grid and recorded each `(pair, bar_ts)` once. In the first two minutes of every bar the served bar was the one that closed five minutes earlier, so the row stamped B carried the B − 10 min bar's close (99.7 % of 57,515 rows) and the order went out at the recording tick — **≈ 7 minutes after the price it was booked at**; the backtest trades at that close (BOOK_WAVE2_PLAN §M1 Result, "The 7-minute clock"). The paper arms were nevertheless bar-exact at both ends — entry at the scored close, exit at the mark, which the signal broadcast kept equal to the latest scored close — so arm-vs-arm readings (R0–R5) were never touched; paper-vs-backtest and paper-vs-pilot comparability were, and the real pilot paid the delay.

**The change, exactly.**
- **(A) The row is the bar.** `predict.ex` carries `last_closed_bar_open_time` as `bar_open_time`; `PolicyEngine.to_bar/2` stamps `bar_ts` with it. `bar_ts` now equals the dump's `ts` and `candles.open_time`; `price` is the close at `bar_ts` + 5 min. The row is recorded and decided on the first tick the bar is served. A signal without the stamp is dropped and counted `signal_unusable` — never keyed on the clock again.
- **(A′) The exit is a bar too.** `exit_after_ts` = `bar_ts` + 240 min is unchanged in code and is now the **exit bar's open**; the position closes on the tick that bar is first served, at **that bar's close** (`close_due/3`) — `fwd_ret_240`'s exit, bar for bar. Before that bar is served the trade is not due (`close_deferred_bar_pending`). If no bar comes within 15 min of `exit_after_ts` (`@exit_bar_grace_s`; a pair dropped from the served set, inference down) the close falls back to the mark and is counted `closed_at_mark`. Every arm, the `live` mirror included, closes through this path; the brakes are untouched.
- **(B) The settle — its premise corrected.** The registration said "the collector polls every 60 s, so 65–70 s". Measured on the VM 2026-10-21 (twelve consecutive poll stamps at 1-s resolution, 09:46–10:01 UTC): the candle poll walks four intervals over twelve pairs serially and reschedules itself after it finishes, so its period is **62–90 s, median 82 s** (eleven periods: 62, 81, 87, 81, 87, 83, 85, 82, 90, 89, 81), and `db.py`'s own 2026-09-11 measurement had the final row 7–93 s after the close. A 65–70 s settle would have scored the in-bar snapshot on a fraction of bars — the very defect of 2026-09-11, now unrepairable because the row is decided once. Built instead: the collector re-reads the **5m candles alone every 15 s** (`collector.ex` `:poll_candles_fast`, `CANDLE_FAST_POLL_MS`, twelve weight-1 calls → 48 weight a minute against the 2,400 cap; the 60 s poll unchanged beside it) and `docker-compose.yml` sets **`CANDLE_SETTLE_S=40`** on `ml_inference` (≤ ~20 s to the final row, 20 s margin; `db.py`'s default stays 120 for offline replays). With the fast poll off the settle must go back to 120.
- **Expected latency, close → real order:** 40 s settle + the pair's slot in the serial inference cycle (0–92 s, measured p50 of the cycle 92 s) + the 30 s tick → **≈ 1.5–2 min median**, against ≈ 7 before. The cycle is now the largest term and is not touched here.

**What does not change.** The rule, the cut, the ladder, the four arms, the 48-bar hold, the costs, the brakes, the paper arms' booked prices (the scored close in, the exit bar's close out — as before). `Policy.hold_minutes/0` 240; `policy_test.exs`'s parity tests unchanged; `config_test.exs` unchanged.

**The forward clock: NOT a new start.** §4.4's doctrine makes a served *exit-rule* change a new start because it changes which trades exist and how long they live; this changes neither — every arm takes the same bars at the same booked prices as before, only the row's name and the real order's timing move. The fifth start's ledger continues. The convention boundary is **2026-10-21 15:02:33 UTC** — the app's recreate on the VM, `forward.BAR_KEY_CHANGE_UTC`: rows with `bar_ts` before it are wall-clock-keyed (the scored bar's open + 10 min), rows from it are bar-keyed. Two transition artefacts, stated now: (i) the first one or two bars served after the deploy carry `bar_ts` values at which wall-clock rows already exist (the old rows for those stamps hold *earlier* bars' scores) — they land as `bar_already_recorded` and are not decided: ≤ 10 min without entries; (ii) trades open across the deploy keep their old `exit_after_ts` (the scored open + 250 min), which the new engine reads as an exit bar's open — they close at the close of the bar opening there, 10 min later than the old rule would have closed them, at that bar's close. Their ids are listed in the deploy record.

**R5 parity (forward.py).** `check_bars` (entry price = the stored bar price at `entry_ts`) holds under both conventions because the row and the trade move together. R5's lookup at `(pair, exit_after_ts)` names the **same informational bar** under both: before, the row at S + 250 carried the bar that opened at S + 240; now the row at S + 240 *is* that bar. So R0–R5 run unchanged on the mixed ledger; only the straddling trades of (ii) differ, by one bar. Added to `check_bars` for rows from the boundary: the **exit-bar parity line** — every timer close's `exit_price` must equal the stored price at `(pair, exit_after_ts)`; mismatches are `closed_at_mark` fallbacks or brakes and are printed, not blockers. `makerpath.py` shifts stratum B's signal bar by two bars only before the boundary.

**§4.4 under the new clock.** The hold-extension rule reads "the pair's `policy_bars` row at `exit_after_ts`" — that is now exactly the exit bar the engine waits for before closing, so the served rule, if its gate passes, is implementable bar for bar with no further convention. Its gate is unchanged.

**Acceptance after the deploy (Claude runs it, same day):** `/api/health` shows `signal_unusable` 0 and `closed_at_mark` 0 after the first closes; the VM's `/predict` `last_closed_bar_open_time` advances within ~45 s of each 5-minute close; new `policy_bars` rows are inserted 40–160 s after `bar_ts` + 5 min (before: 37–169 s after `bar_ts`, i.e. 337–469 s after the scored close); the first new trades' `inserted_at` − (`entry_ts` + 5 min) ≈ 1–2.5 min; the collector's request weight unchanged within noise; the ledger's open trades at the deploy listed with their ids. The first ledger reading after it (§4.3's #2 at 100) runs `forward.py` with the boundary set and quotes the parity line.

**Deploy record, 2026-10-21 (Claude ran the VM steps on Vadim's "push and deploy"; commits `d5bfcdb` … `3509b04` pushed, the VM at `3509b04`).** Sequence: `git pull` at 15:01 UTC; `docker compose up -d ml_inference` (recreated with `CANDLE_SETTLE_S=40`; `/predict` reports `candle_settle_s: 40`); `mix compile`; `docker compose up -d app` at **15:02:33 UTC — the boundary** (the container recreated so `CANDLE_FAST_POLL_MS` is in its environment; up by 15:02:50). **Open at the deploy: one paper trade, id 497** (`explore_cov05`, WLDUSDT short, entry bar 14:40, `exit_after_ts` 18:40, paper fill) — artefact (ii): the new engine closes it at the 18:40 bar's close on the tick that bar is served (≈ 18:46), where the old rule would have closed it at 18:40 at the mark. The pilot had no open position. Artefact (i) as stated: the old engine had recorded every pair's 15:00 row before the boundary (six at 15:00:43, six at 15:02:17, all carrying the 14:50 bar's scores), so the new engine's 15:00-bar signals landed as `bar_already_recorded` and no 15:00-keyed trade exists on either convention; the first bar-keyed rows are the 15:05 bar's.

**Acceptance, same day — what was checked and what it showed.** `signal_unusable` absent from `/api/health`'s skips through 15:24 (every served signal carries the stamp) ✅. `/predict`'s `last_closed_bar_open_time` showed the 15:05 bar at 15:10:56, 56 s after its close (the two earlier probes, at 15:10:26 and 15:10:41, timed out: `/predict` is serial and a probe queues behind the engine's own calls — **do not probe `/predict` during an acceptance window; it delays the engine**) ✅. The collector's 15 s poll is live: the forming 5m bar was in `candles` 26 s into the bar (under the 60 s poll alone it could lag up to 90 s) ✅; no Binance errors or rate-limit lines in the app log; the weight (48 a minute added against the 2,400 cap) not separately measured. **`policy_bars` insert latency after the scored bar's close, the first three bar-keyed bars (12 rows each):** 15:05 bar: all twelve at 217 s (contaminated by the probes above — discard); **15:10 bar: 132 … 224 s; 15:15 bar: 79 … 171 s** — against the registered 40–160 s and the old 337–469 s. The window as registered is missed at its top: the rows of one bar now arrive spread over ≈ 92 s (each pair's row is written on the tick its signal comes through, and the engine queries the twelve pairs serially at ≈ 7.7 s each), and when the serial cycle straddles the settle moment the pairs queried before it wait a whole further cycle — so the honest range is 40 … ≈ 230 s, median ≈ 2–2.5 min, a 5-minute improvement on the old clock, not the 1.5–2 min §4.5 expected. The cause is the serial inference cycle this section already named as the next largest term; it licenses nothing here (parallelising inference is its own registration). Still to read at the next look: `closed_at_mark` 0 after the first closes (trade 497's at ≈ 18:46, then the new trades'), and the first new trades' `inserted_at` − (`entry_ts` + 5 min), expected ≈ 1.5–4 min by the row numbers above; no trade had opened by 15:24 (`below_coverage`).

**Acceptance, continued (read 2026-10-22 01:30 UTC).** The first three closes under the new rule
(trades 497, 498, 499 — all `explore_cov05`) were booked by the timer at the exit bar's close,
`closed_at_mark` absent from the counters ✅: exits written 206 / 151 / 190 s after the exit
bar's close (18:48:26 for the 18:40 bar, 20:37:31 for 20:30, 22:48:10 for 22:40), i.e. on the
tick the bar was served; `close_deferred_bar_pending` counted 45 ticks waiting, as designed. The
first new trade's row (498, HYPE, the 16:30 bar) was inserted 134 s after the scored close —
inside the measured 79 … 224 s band. Nothing left to read for this section's acceptance.

**Forward-record note, 2026-10-21 16:13:46 UTC — M2 deployed (BOOK_WAVE2_PLAN §M2 "Deployed"): the pilot arm's entries and exits rest at the touch for 60 s before crossing; its rows from that instant carry the leg columns. Not a new start: the paper arms book exactly what they booked, and R0–R5 never read the pilot arm.**

**Licensed by this section:** the deploy on Vadim's word (done), the boundary constant (set), the parity line. 🔴 **Not licensed:** any change to the cut, hold, arms, costs or brakes; a shorter settle than the fast poll's worst case plus margin; touching the 60 s poll or any other collected table; parallelising inference (a separate change, if ever, with its own registration).

## §5 — Where the live rule differs from the backtested one

Every one of these is a deliberate choice, and each is a place a future discrepancy will come
from. None of them is a re-tune of the policy.

| # | difference | why, and which way it cuts |
|---|---|---|
| 1 | **The coverage cut comes from a trailing 14-day window, not the whole split.** | The backtest can afford lookahead because it is scoring, not trading. Trailing-only is strictly more conservative, and it is what §1.3.3 actually wants: it holds coverage at 2% while the model's confidence scale drifts. The live cut will not equal any number in M3_2_RESULTS, and it is not supposed to. |
| 2 | **Regime quintile edges come from a trailing 30 days of BTC klines**, not from the split's bar distribution. | Same reason, plus it is re-derivable from the exchange after a restart. As of 2026-08-28 the live p80 edge is 1.77% against §1.8's published 4.31%, so **the whole size ladder is currently calibrated to a calm market** — sizes will be 5/3 on moves that would have been mid-bucket during the evaluation period. This is the intended behaviour of a relative ladder, but it means live sizing is not comparable to backtest sizing bar-for-bar. |
| 3 | **The ranking population is bars actually observed**, not a complete 5-minute grid. | A slow or failed inference cycle simply produces no bar. It stays an honest sample of market states, but it means "2% of bars" is 2% of *seen* bars. `signal_liveness.bars_last_24h` is how you check the grid is not full of holes. |
| 4 | **Entry price is the scored bar's close; the real order goes out ≈ 2–2.5 min (median) after that close** (measured at §4.5's deploy: the rows 79 … 224 s after the close; the paper arms book the close itself). ⚠️ *Until the 2026-10-21 fix it was ≈ **7 minutes**, not the ~30 s this row claimed: the row stamped B carried the close of the bar that closed at B − 5 min on 99.7 % of 57,515 rows (BOOK_WAVE2_PLAN §M1 Result; the mechanism and the fix in §4.5).* | The engine keys the row and the exit on the served bar; the remaining gap is the collector's poll (≤ ~20 s), the 40 s settle, the serial inference cycle (~92 s over twelve pairs, the largest term) and the 30 s tick. Delaying the backtest's trades by 5 min costs −0.85 bps gross a trade [−3.4, +1.7], by 10 min −2.5 [−6.6, +1.6] (§M1 Result). |
| 5 | **`RiskManager` attaches a stop and a target; the paper arms ignore them.** | The M3-2 policy has neither — it was scored on a fixed four-hour hold, and a barrier exit scored against a fixed-horizon return is precisely the policy mismatch C4b was filed for. On the `auto` path they are attached as a catastrophe brake, and **that brake is an unmeasured deviation** which must be priced (M3-0b's price path is what would let us price it) before real money. *2026-10-19:* the micro-pilot (REAL_MONEY_TRACK §7) carries this brake on the exchange and it is now measured there: 13 of its 38 trades stopped and 2 hit the target, and the brake is ~80 % of the pilot's −1,662-bps gross gap to the `policy` arm on the shared entries (≈ 35 bps a trade; X6 priced it at ~30 offline). The `live` arm is therefore not a reading of the scored rule while the brake is on. |
| 6 | **The cost charged is the measured one, and it is measured in the wrong regime.** | M3-4's window is the calmest month of the period and holds none of the policy's trades. Cost rises with volatility (9.77 → 10.09 bps across BTC-vol quintiles) and this policy trades the high end. Treat live net numbers as the optimistic end by a few tenths of a bp. |

---

## §6 — What M3-5 does NOT deliver

Stated plainly so nobody assumes otherwise:

- ~~🔴 **The fee tier is still unverified.**~~ ✅ **Verified 2026-09-10 — and it was wrong:
  taker 5.0 bps/side, not 4.0.** Both paper arms are charged the measured per-pair cost **plus
  2.0 bps** from that day (`ExecCost`); no trade existed yet, so nothing was re-scored. This
  is an amendment to §4.1's cost clause, made before the first tagged row and recorded here.
  See [REAL_MONEY_TRACK.md](./REAL_MONEY_TRACK.md) §5.
- ~~🔴 **`auto` mode cannot actually place an order.**~~ ✅ **Signed, reconciled and braked
  as of 2026-09-10** — built after M3-5, under REAL_MONEY_TRACK step 3, and demonstrated
  against the testnet is the one thing still pending. `auto` on the VM stays **off**: the row
  an exchange fill writes is scored from the real `avgPrice` and charged the two fees only,
  which is a different ledger from the paper one, and §4.1's A/B is registered on paper.
- **No barrier exits, no funding term.** Both need M3-0b's price/funding side-table. The 4h
  hold is exactly what was scored.
- **No verdict.** See §0: this collects evidence, it does not conclude.

---

## §7 — One bug fixed on the way

`ml/train/config.py` did `float(os.environ.get("GATE_THRESHOLD", "0.58"))`, and
`docker-compose.yml` passes `GATE_THRESHOLD: ${ML_GATE_THRESHOLD:-}` **deliberately empty** —
an empty value there means "no operator override, serve at the checkpoint's own measured gate"
(C13). `float("")` raises, so `ml_inference` crash-looped at import **in the default
configuration**. It now treats an empty value as unset. Nothing about the served gate's
semantics changed; the service simply starts.

---

## §8 — Deploy day, 2026-08-28: three defects that only the real VM exposed

*Moved here from `BACKLOG.md` on 2026-09-04 (RULES_REVIEW §6.3). Each of these was invisible on the local stack, which is the reason to record them where the deploy is documented rather than in an index.*

**M3-4 completed 2026-08-28** — [M3_4_RESULTS.md](./M3_4_RESULTS.md), read via
[M3_PLAN.md](./M3_PLAN.md) §0.8. Risk #2 closed.

**Deploy day, 2026-08-28 — three defects were found and fixed by deploying.** Recorded here
because each was invisible on the local stack and only the real VM exposed it:

1. **The policy was ranking over 12 pairs, not 8.** `Settings.get_whitelist/0` is the
   *collector's* pair list and the VM's copy still held the 12-pair 8-vs-12 era list; the
   policy followed it, so the top-2% coverage cut was being taken over a population including
   four pairs `ExecCost` has never measured. Fixed by giving the policy its own universe
   (`config :fluxtrader, :trading, served_pairs`), reported at `policy.served_pairs`, with
   unserved bars counted as the named skip `not_served`. 🔴 **Do not "fix" a future mismatch
   by narrowing the collection whitelist** — see #2.
2. **Narrowing the whitelist stopped collection.** The first attempt at #1 set the whitelist to
   the served eight, which halted `orderbook_snapshots` on ADA/AVAX/LINK/XRP for ~18 minutes.
   Collection gaps do not backfill. Restored, and the code now separates the two concerns.
3. **The tape fix starved the book poll.** Raising the aggTrades limit ran inline in the same
   GenServer as the book poll and cost 2.5x of the book snapshot rate (55.2 → 22.2 rows/min).
   The sweep now runs under `Task.Supervisor`.

**M3-5 completed 2026-08-28** — [M3_5_INTEGRATION.md](./M3_5_INTEGRATION.md). The policy is
wired to a crossing executor, the hard `RiskManager` path is exercised on every entry, the
signal-only A/B control runs beside it, and `/api/health` reports signal liveness. Risk #7
closed; §6's last two exit criteria closed. It left two items open, both below.
