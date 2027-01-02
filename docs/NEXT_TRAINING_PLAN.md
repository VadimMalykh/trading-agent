# Training plan — what M2 measured, and the rules that govern a training run

**This is a reference, not a status page.** M2 is frozen as a research object, §2's run queue
is empty, and nothing here is waiting on anyone. Two things live in this file and nowhere
else: **§0's standing rules**, which govern every training run this project will ever launch,
and **§1's reference numbers**, which are what the served model actually measures.

👉 **[BACKLOG.md](./BACKLOG.md) is the entry point** for everything open, parked or closed.
For the policy and what runs live, read [M3_PLAN.md](./M3_PLAN.md) and
[M3_5_INTEGRATION.md](./M3_5_INTEGRATION.md); for the rules that govern a promotion,
[M3_PROTOCOL.md](./M3_PROTOCOL.md) §9.

**The served model** is X8″ seed 3, `m2_multi_20261003T191545Z_117836a9.pt` (sha256
`d4621b0f…`), served on twelve pairs since 2026-10-04 15:18:49 UTC — the full-window instance
of the fold-certified open-interest recipe (§2, X8″; WALKFORWARD §10). Serving constants from
its own split: coverage cut `0.5860595703125`, ladder p80 `0.025370502844452858`. Before it:
U12 seed 2 (2026-09-20 → 10-04, cut `0.6708709597587585`) and the eight-pair seed 2,
`m2_multi_20260819T142759Z_a186182b.pt` (to 2026-09-20), which §1's reference numbers describe.

🔴 **Every number below §1 was measured PRE-REPAIR.** Candles stored between 2026-07-18 and
2026-09-03 were partial bars ([CANDLE_POLL_DEFECT.md](./CANDLE_POLL_DEFECT.md)); the data is
repaired and the three checkpoints were re-scored ([M3_2_RESULTS_REPAIRED.md](./M3_2_RESULTS_REPAIRED.md)).
The re-score moved the headline numbers by about a bar's width and changed no conclusion, but
quote the repaired file, not this one, for a current figure.

**Where the rest of this document went.** On 2026-09-04 (RULES_REVIEW §6.3) everything that was
narrative rather than reference moved to [archive/TRAINING_HISTORY.md](./archive/TRAINING_HISTORY.md):
§1.0/§1.2/§1.4–§1.7/§1.9/§1.10 (the wave-by-wave readings), §3 (what to bring back), §4 (the
results ledger) and §6 (the completed code batches). Citations to those section numbers resolve
there. What follows is §0, §1.1/§1.3/§1.8, §2, §5 and §7 — unchanged.

---

## §0 — STANDING RULES

### 0.1 Data lives on the always-on VM, never the local DB

**The source of truth for ALL data is the always-on GCP VM `fluxtrader-1`.** Training,
eval, backfill and data-collection all run against the collector Postgres there. The
local `docker compose exec postgres` is a **throwaway dev DB** — it does NOT mirror the
VM's candle/book history, its whitelist, or the backfilled pairs. **Never reason about
pair readiness / history / row counts from the local DB.**

```sh
./scripts/gcp_data_collection_stats.sh          # the full report (slow, ~15min+)
```

Ad-hoc queries are much faster than the full report. Quote-escaping through
`gcloud … --command` breaks SQL string literals (`"1m"` becomes an identifier); pipe a
script over stdin instead:

```sh
cat > /tmp/q.sh <<'EOF'
cd ~/trading_agent && docker compose exec -T postgres psql -U fluxtrader -d fluxtrader <<'SQL'
SELECT interval, symbol, min(open_time)::date, max(open_time)::date, count(*)
FROM candles WHERE interval IN ('1m','5m','15m') GROUP BY 1,2 ORDER BY 1,2;
SQL
EOF
gcloud compute ssh --zone me-central1-b fluxtrader-1 --project fluxtrader -- bash -s < /tmp/q.sh
```

The `candles` time column is **`open_time`**, not `ts`.

### 0.2 One change per run

Never change data AND architecture/selection/labels in the same run — the result becomes
un-attributable. This rule has voided E3a, E2b(v1) and E3-tb.

### 0.3 🔴 Rank arms on the epoch *distribution*, never on the max

**This is the newest rule and it retroactively weakens most of §4.** The headline
`cov05 wilson_lb` printed by every run is `max over epochs`. Measured directly from the
two runs that share a training configuration (F4 and N3 differ only in which epoch gets
checkpointed, which cannot affect the training trajectory):

| run | epochs | mean LB | sd | max LB | max, in sd above mean |
|---|---:|---:|---:|---:|---:|
| F4 | 18 | 0.5058 | 0.0162 | 0.5310 (ep 8) | +1.56 |
| N3 | 11 | 0.4987 | 0.0155 | 0.5230 (ep 1) | +1.57 |

Paired per-epoch difference F4 − N3 across epochs 1–11: mean **+0.010**, sd **0.018**.
Two runs of the *same* config differ by more than most of the effects we have been
chasing. Consequences, all binding:

- **A cov05-LB difference below ~0.04 between two single runs is not evidence.** The GBT
  at 0.469 vs the LSTM at ~0.53 clears that bar. Nothing else in §4 does.
- **The honest point estimate of the current model's cov05 edge is ≈ 0.505 ± 0.016**, not
  0.531. `max over epochs` on a flat, noisy series is an order statistic; it manufactures
  ~+0.025 of apparent edge out of nothing.
- **Report mean ± sd of the per-epoch LB series alongside the selected epoch.** With 20+
  epochs the standard error of the mean is ~0.004, which *can* resolve a 0.01 effect.
  **Every training log now ends with this summary** (C10, done) — read
  `selected - mean = ±… (… sd)` before believing any single-run improvement.

Compute it from any log with:

```sh
grep -oE 'epoch [0-9]+.*lb=[0-9.]+' logs/X.log | grep -oE 'lb=[0-9.]+' | cut -d= -f2 | \
  awk '{n++;s+=$1;q+=$1*$1;if($1>m)m=$1}END{printf "n=%d mean=%.4f sd=%.4f max=%.4f\n",n,s/n,sqrt(q/n-(s/n)^2),m}'
```

🔴 **Refinement, new 2026-08-22 (Q3): the all-epoch mean is only comparable between runs
whose overfitting starts at the same time.** Every 19-column run sits on a long plateau
(`loss_tr` ≈ 1.72, `loss_va` ≈ 1.041) for 21–26 epochs and *all* of its edge lives there;
Q3's 30-column run left that plateau at epoch 5, so its 28-epoch mean averages 5 plateau
epochs against 23 degraded ones while the baseline's averages ~24 against ~10. **Report the
mean restricted to plateau epochs** — those whose `loss_va` is within 0.02 of the run's
minimum — alongside the all-epoch mean, and treat a plateau shorter than ~15 epochs as a
sign the arms are not comparable at all (§1.6). Compute both from any log with:

```sh
grep -oE 'epoch [0-9]+  loss_tr=[0-9.]+ loss_va=[0-9.]+.*lb=[0-9.]+' logs/X.log | \
  sed -E 's/epoch 0*([0-9]+)  loss_tr=([0-9.]+) loss_va=([0-9.]+).*lb=([0-9.]+).*/\1 \2 \3 \4/' | \
  awk '{e[NR]=$1;va[NR]=$3;lb[NR]=$4;n=NR}
  END{m=99;for(i=1;i<=n;i++)if(va[i]<m)m=va[i];t=m+0.02;
      for(i=1;i<=n;i++){s+=lb[i]; if(va[i]<=t){np++;sp+=lb[i];last=e[i]}}
      printf "all: n=%d mean=%.4f | plateau: n=%d lastEp=%d mean=%.4f\n",n,s/n,np,last,sp/np}'
```

The plateau means for the baseline family are **0.5235 / 0.5273 / 0.5209 (pooled 0.5239)**
— that is the number every arm is ranked against, not 0.5219. Nothing ever beat it: R1 0.4979,
Q3 0.5000, R2 0.5058, R3a 0.5185, R3b 0.5199, O8 0.5222 (≈0.512 pair-mix-corrected). 🔴 **The
plateau length is part of the read, not a footnote** — R3b's 36-epoch plateau and R3a's
26-epoch one are trustworthy; a run under ~15 epochs is not comparable at all (§1.6).

**The mean-of-epochs series to date** (C10 prints this at the end of every training log):

| run | n | mean LB | sd | max | selected − mean |
|---|---:|---:|---:|---:|---|
| **O2** (5m, seq 384, seed 1) | 34 | **0.5248** | 0.0148 | 0.5565 | +2.15 sd |
| **P0-seed2** (5m, seq 384, seed 2) | 28 | **0.5207** | 0.0202 | 0.5576 | +1.83 sd |
| **P0-seed3** (5m, seq 384, seed 3) | 39 | **0.5203** | 0.0123 | 0.5425 | +1.81 sd |
| P2 (1m, seq 768) | 38 | 0.5256 | 0.0150 | 0.5579 | +2.15 sd — *LB inflated, see §0.6* |
| F4 (15m, seq 128) | 18 | 0.5058 | 0.0162 | 0.5310 | +1.56 sd |
| N3 (15m, cost-sel) | 11 | 0.4987 | 0.0155 | 0.5230 | +1.57 sd |
| O3 (15m, seq 256) | 24 | 0.4925 | 0.0227 | 0.5313 | +1.71 sd |
| **O8** (12 pairs — *12-pair val population, not comparable, §1.9*) | 30 | 0.5126 | 0.0208 | 0.5431 | +1.47 sd |
| **R2** (`DIR_MAG_WEIGHT=1`) | 37 | 0.5102 | 0.0108 | 0.5345 | +2.25 sd |
| **R3a** (`HIDDEN_SIZE=128`) | 58 | 0.5182 | 0.0131 | 0.5432 | +1.91 sd |
| **R3b** (`HIDDEN_SIZE=32`) | 37 | 0.5194 | 0.0133 | 0.5459 | +1.99 sd |

🟢 **The three 5m seeds are the first replicated result in the project.** Their means agree
to within 0.0025 (SEM 0.0014), pooling to **0.5219**, and the gap to F4 is **+0.016 ≈ 4σ**.
Note what replicated and what did not: the *mean-of-epochs level* and the *top-2%
fixed-coverage P&L* both did; the *serial-sim P&L magnitude* did not (§1.5), and neither
did side balance, the book-era split, or any per-pair number (§1.3). Between-seed sd of
the mean is the error bar to quote — not one run's sd, which describes epochs.

Every run's selected epoch still sits 1.5–2.2 sd above its own mean, so any *single* run's
`Fixed-coverage P&L` table is measured on an optimistically selected epoch. **Seed
replication is the only way to bank a result** — P0 did it, and §1.3 is what a banked
result looks like: pool the trades across seeds, quote the between-seed SEM.

### 0.4 Verify these lines in EVERY log before trusting a run

Each line is here because its absence voided a real run.

| grep for | must say | voided |
|---|---|---|
| `=== resolved knobs:` + `knob K=V` | the env you intended | R3 |
| `Pair embedding:` | `ON dim=8`, not `off` | E3a, E3-tb |
| `Training pairs: [...]` | the intended set | F3 |
| `primary=` | matches intent | R3 |
| `Split global_time … train [..] val [..]` | **record it** — a backfill moves it | E2b comparability |
| `WARNING [norm] …` | how many columns degenerate, and which | — |
| `[norm] <pair>: max\|z\|=` | must NOT say `BROKEN SCALE` — with one traced exception: `ETHUSDT … on 'spread_bps'` on any run whose val window contains **2026-09-01 18:30 UTC**. That is a single 8.2-bps bar against a spread pinned at one tick for the whole era (train std 0.013 bps), clipped to ±50 and absent from training; BOOK_ERA_PLAN §R.2. Any *other* pair or column saying it is still a void | all pre-`2e7b272` runs |
| `P&L sim: … hold=N bars` | N == horizon_minutes / bar_minutes | F4 prereq |
| `WARNING: at the SERVED gate` | absent — if present, the checkpoint never reaches the served confidence and would trade nothing | N3 (fired; correctly) |
| `Fixed-coverage P&L` | present — if missing, the run predates C2 | resolved by O0 for F4 |
| `Fixed-coverage P&L` ordering | gross bps/trade should **decrease** with coverage; a sign flip between cov 0.01 and 0.05 means confidence is not ranking economics and the head is not usable | O2's 1440m head (fails); O2's 240m head (passes) |
| `Early stop at epoch N` | N should not be `1 + patience` — if it is, selection peaked at epoch 1 and the run never explored | N3 |
| `Feature columns:` | the count and list you intended (30 after C12; 19 for a pre-C12 checkpoint) | — |
| `[market] cross-pair context filled for N/N pairs` | **N/N**, and `mean has_market` ≈ 1.0. Anything less means the cross-pair columns are zeros for some pair and Q3 tested less than it looks | — |
| `SERVED GATE (C13, coverage-targeted)` | present, and the realized coverage is the one you asked for | — |
| `Feature groups:` | the groups **and** the column count you intended — a knob that did not reach the VM shows up here and nowhere else (C18) | — |
| `DEGENERATE SPIKE` | **absent on any NEW column.** A column flagged here is near-constant with a few odd rows rendered as a huge z; the CONSTANT detector missed it because its raw std clears `NORM_DEGENERATE_STD`. `heavy tail … N rows beyond — a populated tail` is fine (C15). ⚠️ **`hl_range` is a known standing exception** — it flags on ~6 of 8 pairs at 66–364σ with 2–4 rows, it is a *legacy* column present identically in the §1.3 baseline, and it is **not** a reason to void a run (C19) | would have caught Q3's `beta_btc_1d` |

**Two CONSTANT-column warnings are EXPECTED after C12 and are not defects.**
`has_market` is constant (always 1) because the market context spans the whole
history — unlike `has_book`, there is no era where it is missing, so the mask is
correctly zeroed by the degenerate handler and costs one dead column. And
`btc_rel_ret_1h` is identically zero **for BTCUSDT only**, since BTC's return relative
to itself is zero; it is live for every other pair. Expect
`13/30 CONSTANT` for BTC and `12/30` for the others, not the old 12/19. **Q3 measured
`13/30` for BTC *and* for every other pair, and `14/30` for 1000PEPE** — `has_market` is
constant for the non-BTC pairs while `btc_rel_ret_1h` is constant for BTC, so each pair
loses one column, just not the same one. That is expected. What is *not* expected, and is a
defect, is `beta_btc_1d` escaping this list on the BTC row despite being identically 1
there (§6 C15).

### 0.5 Standing traps

1. Data lives on the VM, not the local DB (§0.1).
2. **Env knobs whose default ≠ the incumbent silently change the experiment.** Echo every
   knob. Prefer defaults that equal the incumbent.
3. **Silent fallbacks** (`.get(x, default)`) on horizons/intervals/primary. Make them raise.
4. **A backfill landing mid-experiment moves the train/val split.** Pin and re-record it.
5. **Additive epsilons are not floors.** (`std = sqrt(var) + 1e-6` — the 2026-08-17 P0 bug.)
6. **A knob that is only applied `if [[ -z "$OTHER" ]]` is dead** if `$OTHER` has a
   default. That is how `WF_LONG_PAIRS_ONLY` silently did nothing in F3. Fixed in C4a.
7. **A knob that exists in `config.py` but not in `FLUX_TRAIN_ENV_KEYS` cannot be set from
   the launcher at all.** `EARLY_STOP_PATIENCE` was one such knob and it is what truncated
   N3 at 11 epochs; there was also no `SEED` knob anywhere, so no run was reproducible.
   Both are fixed (C8) and are now in the allowlist. The trap itself stands: check §7's
   allowlist before assuming a knob you set actually reached the VM.
8. **A blended selection score is only "50/50" if both terms have the same dynamic range.**
   N3's nominal 50/50 blend was ~88% cost term because `net_score` swung 0.378 while
   `edge_lb` swung 0.050.
9. **Training runs are serial, and a concurrent launch is destructive, not just futile.**
   `gcp_train.sh` adopts a single fixed instance name and will delete/recreate it on a
   machine-type mismatch, so launching a second run can kill the one already in flight
   (§7). Plan queues in summed wall clock.
10. **`gcp_gbt.sh` restores `dumps/latest.sql.gz` (cache ≤ 30 min), so a "seed-fixed"
    re-run is not a reproduction unless the dump is the same.** B3b's 5m re-emit got a dump
    made 105 min after B3's: the val window moved 21 bars, the fit saw 0.4% different rows,
    and the 2.7-day fold LBs moved by up to 0.06 (BOOK_ERA_PLAN §R.3). Each run's dump *is*
    snapshotted as `dumps/<RUN_ID>.sql.gz`; a digit-for-digit reproduction needs a knob to
    restore a named one, which does not exist yet. Also the general form of trap 7 — `VAL_FRACTION`
    was another config.py knob the GBT launcher did not forward until 2026-09-11.
11. 🔴 **The staleness caps have never fired (found 2026-09-24).** `features._align_with_age`
    turns the grid-minus-source difference into minutes by dividing `.asi8` by 6e10 — nanoseconds.
    Every training image since T1 and the VM's inference image run pandas 3.0.x (3.0.5 / 3.0.6 in
    the logs), where DB-loaded and parsed timestamps are `datetime64[us]`, so every age is 1000×
    too small: a bar 8 hours from the last funding row reads as 0.48 minutes. `BOOK_MAX_AGE_MIN`,
    `TRADES_MAX_AGE_MIN` and `FUNDING_OI_MAX_AGE_MIN` therefore never trip; a source is "stale"
    only before its first row, and `has_book` / `has_trades` / `has_funding_oi` are 1 from that
    row onward whatever the gap. Training and serving share the code and the pandas version, so
    the served model sees exactly what it was trained on — this is a recipe property, not a
    train/serve skew, and every banked number (folds, X0–X8, U12) carries it uniformly. Exposure
    on the served path is small: the book/trade columns are forced to zero anyway (CONSTANT in
    train), so only `funding`, `oi`, `oi_chg` and `has_funding_oi` are live, and the collector
    rarely gaps. **The fix is built as `ALIGN_AGE_FIX=1`** (config.py; unit-aware Timedelta
    arithmetic; recorded in the checkpoint `meta`, bound at serve time from that meta, shown on
    `/health`, forwarded by `gcp_train.sh`, reported as recipe drift and refused on folds without
    `ALLOW_RECIPE_DRIFT=1`; regression test `ml/train/tests/test_flow_features.py` pins both
    behaviours). **Default OFF**, and off for X8-F and X8b, which reuse banked controls; it goes
    ON together with X5's `SPLIT_EMBARGO` in the first family whose control is retrained from
    scratch. Found by X8b's synthetic alignment test, which asserted minutes and got thousandths.
12. 🔴 **Binance's archive labels a 5-minute bucket by its START and stores the value at its
    END (found 2026-09-24, X8b's identity check).** The collector stamps the account ratios
    with the exchange's bucket timestamp (the end) and open interest with its poll time. Unshifted,
    archive and collector disagreed on the two account ratios by exactly one bucket's move (p99
    1.3–3.1 %, medians ≈ the series' own 5-minute median change); re-labelled +5 min they are
    identical (median 0.011 %, p99 0.02–0.03 %, all twelve pairs). The taker ratio, a bucket
    aggregate, aligns unshifted. Open interest shows the same direction: nearest-match p99
    0.36–0.96 % unshifted vs 0.08–0.28 % shifted. **Consequence for X8:** its training data
    carried, at bar T, the open interest of T+5 min — the value at the bar's close — while serving
    forward-fills the collector's last poll at or before T, the value at the bar's open. One bar
    of freshness on a slow variable; `oi_chg` is the same series one bar earlier. Not a lookahead
    past the decision instant (the bar is acted on after it closes), but a train/serve
    difference. The loader now re-labels the archive's account ratios unconditionally
    (`db.ARCHIVE_FLOW_ACCOUNT_SHIFT_MIN = 5`, pinned to `m3/archiveoi.py`'s copy by the test) and
    open interest under `ARCHIVE_OI_SHIFT_MIN` (default 0 = X8 exactly; 5 = the served
    convention), recorded in the checkpoint meta and reported as launcher drift. X8′ measured
    the difference (2026-09-27: +0.005 with the value at the open against X8's +0.011); it was
    then closed from the serve side — `OI_JOIN_AT_CLOSE=1` joins open interest at the bar's
    close, which with the shift at 5 is X8's training data exactly (BACKLOG X8-F). 🔴 The two
    knobs go together: the close join over an unshifted archive is a lookahead, and both
    `features.py` and the launcher refuse it.
13. 🟡 **Unpinned pip dependencies change between image builds (found 2026-09-25, X8′ seed 3).**
    `gcp_train.sh` builds `ml_trainer_gpu` from scratch on every fresh VM, so a release on PyPI
    between two seeds of one family changes the image under it. SQLAlchemy 2.1.0 shipped between
    the seed-2 build (2026-09-24 ≈15:30 UTC) and the seed-3 build (2026-09-25 02:30 UTC); 2.1
    resolves `postgresql://` to the psycopg 3 driver, which the image does not carry, and the run
    died at `DB table counts` with `No module named 'psycopg'` before loading anything. Fix: both
    requirement files hold `SQLAlchemy>=2.0.0,<2.1` (resolves to 2.0.54 — the exact version seeds
    1 and 2 trained under; nothing numeric depends on it). The failed log is kept as
    `logs/X8p_s3_failed.log`; seed 3 is relaunched unchanged. Go/no-go for any run: the
    `Successfully installed` line should name the same versions as the family's earlier seeds —
    a new major of pandas, numpy, torch or SQLAlchemy there is a recipe change, not noise.

### 0.6 🔴 When two arms have different bar counts, rank on `dir_acc`, not Wilson-LB

New with the O-wave. Wilson-LB narrows with `n_dir`, and `n_dir` scales with the number of
val *bars*, not with the number of independent observations. O2 (5m bars) has 579,157 val
bars against F4's 193,019 — 3× the rows for the same 8 months of calendar time and the same
4h forward returns, so its 4h labels overlap 48-fold where F4's overlap 16-fold. Both runs
carry ~12,000 independent 4h observations; only one of them gets a tighter confidence
interval for it.

Concretely at cov 0.05: F4 `dir_acc 0.542 → LB 0.531` (gap 0.011); O2 `dir_acc 0.563 →
LB 0.557` (gap 0.006). About a quarter of the apparent LB improvement is just the interval
tightening. **The honest comparison is `dir_acc` 0.563 vs 0.542, i.e. +0.021** — still a
real gain, but quote that number, not the LB delta, whenever the bar interval differs
between arms. Within one bar interval, LB remains fine.

**P2 demonstrated the trap a second time and more starkly** (§1.4). At 1m bars it has 2.9M
val rows — 5× the 5m family's 0.58M — and posts the highest mean-of-epochs LB in the whole
ledger (0.5256) while its `dir_acc` at cov05 is **0.561 against the family's 0.559**, i.e.
dead flat, and its economics are two to eight times worse. Had this section not existed,
P2 would have been read as the best run in the project. **When the bar interval differs,
LB is not a ranking metric at all.**

---


---

## §1 — REFERENCE NUMBERS

*§1.0, §1.2 and §1.4–§1.10 moved to [archive/TRAINING_HISTORY.md](./archive/TRAINING_HISTORY.md)
on 2026-09-04. The three subsections kept here are the ones other documents read numbers out
of: the summary, the family's reference table, and the regime finding M3's policy is built on.*

### 1.1 The one-paragraph summary

🔴 **Updated 2026-08-24 — the conditional has been discharged.** The paragraph below ended by
naming encoder capacity as the one untested structural knob and O8/R2 as the remaining
information levers. All three have now run and all three are flat or negative (§1.9): O8's
pair-mix-corrected plateau mean is ≈0.512 against the family's 0.5239, R2 lost economics at
every coverage while driving brier from 0.250 to 0.316, R3a memorized (`loss_tr` → 0.888,
brier 0.419) and R3b at half the width reproduced the baseline exactly. **§2's pre-registered
exit condition fired on every clause, so M2 is frozen at §1.3 and the queue is now one
promote.** The paragraph below stands as written for the reasoning that got us here.

**Per-timestep candle features are closed, M2 is finished as a research object, and the
largest measured lever in the project belongs to M3.** R1 was the clean retest Q3 was
supposed to be — the well-conditioned six-column half (`ret_1h/4h/1d`, `vol_1h/4h/1d`),
`FEATURE_GROUPS` verified at 25 columns, every §0.4 line green — and it came back
**plateau-mean cov05 LB 0.4979 against the family's 0.5239** (between-seed sd 0.0032, so
≈8σ down), all-epoch mean 0.4889 vs 0.5219, `brier` 0.286 vs 0.250, and a calibration table
that is flat at `emp_up ≈ 0.48` across every bin from 0.10 to 0.80. It is worse than Q3.
🔴 **The decisive new fact is that R1 never reaches the baseline's validation loss at any
epoch, including epoch 1** (best `loss_va` 1.0451 vs the family's 1.0398–1.0404). Q3 could
be dismissed as "overfits too fast, needs regularization"; R1 cannot, because no amount of
regularization recovers a level the model never touched. §1.6 has the mechanism, and it is
a simple one: at `seq 384` every one of the six columns is an **exact function of bars
already inside the window** at the timestep the prediction is made from, so they add no
information while adding six smooth, strongly autocorrelated channels that are far easier
to memorize than `ret_1` — `loss_tr` duly collapses 1.70 → 1.13 from epoch 12 while
`loss_va` climbs to 1.45. Two feature waves, two rejections, and the second one rules out
the escape hatch the first one left open. **The 3-seed 5m/seq384 baseline (§1.3) is the
final M2.** What remains genuinely untested is not features and not model family but
**encoder capacity on the current baseline** — never once swept, and newly measurable now
that the plateau-restricted mean resolves ~0.01 (§2 R3). That is one cheap probe, not a
wave. Everything else moves to M3, where Q1's `btc_absret_1d` turns the top-5% slice from
+8.8 to **+35.5 gross bps/trade** (§1.8) — a 4× that no M2 change has come within an order
of magnitude of.


### 1.3 🟢 Current reference numbers — the 5m/seq384 family (3 seeds, banked)

Config, identical across all three: `CANDLE_INTERVAL=5m`, `seq 384` (= 32h context),
`PAIR_EMBED_DIM=8`, `EARLY_STOP_PATIENCE=20`, fixed labels, 8 pairs, horizons 60/240/1440,
primary 240. ~2.90M samples (~2.32M / ~0.58M).

| seed | run | log | checkpoint key | epochs | mean LB ± sd | selected |
|---|---|---|---|---:|---|---|
| 1 (O2) | `20260818T185438Z` | `logs/O2.log` | `m2_multi_20260818T185438Z_8c4b2a03.pt` | 34 | 0.5248 ± 0.0148 | ep 14 (0.5565) |
| 2 | `20260819T142759Z` | `logs/P0-seed2.log` | `m2_multi_20260819T142759Z_a186182b.pt` | 28 | 0.5207 ± 0.0202 | ep 8 (0.5576) |
| 3 | `20260820T025723Z` | `logs/P0-seed3.log` | `m2_multi_20260820T025723Z_a186182b.pt` | 39 | 0.5203 ± 0.0123 | ep 19 (0.5425) |

**Pooled mean-of-epochs cov05 LB = 0.5219**, between-seed sd 0.0025 (SEM 0.0014).
Against F4's 0.5058 that is **+0.0161, ≈ 4σ**. This is the number to quote for the model's
edge. Every seed's *selected* epoch still sits 1.5–2.2 sd above its own mean, so single-run
`max` figures remain order statistics (§0.3) — but the family mean no longer depends on that.

**4h pooled fixed-coverage P&L — the table that matters.** Trade-weighted across the three
seeds; `net` is exactly `gross − trades × cost`, so no re-run changes fees.

| cov | trades | gross bps/trade | net @5bps maker | net @14bps taker | per-seed gross (s1/s2/s3) |
|---|---:|---:|---:|---:|---|
| 0.01 | 1081 | **+19.38** | **+14.38** | **+5.38** | +24.5 / +16.6 / +14.5 |
| 0.02 | 1783 | **+22.03** | **+17.03** | **+8.03** | +22.1 / +16.8 / +26.2 |
| 0.05 | 3718 | +8.91 | +3.91 | −5.09 | +3.5 / +14.7 / +9.6 |
| 0.10 | 7104 | +1.89 | −3.11 | −12.11 | −5.2 / +4.9 / +6.8 |
| 0.20 | 13462 | −0.00 | −5.00 | −14.00 | −3.1 / +1.8 / +1.3 |

Three things to read off it. **(a) The top-2% cell replicated almost exactly** — pooled
+22.0 against O2's own +22.11, with every seed above +16. **(b) The cov-0.05 collapse in
O2 (+3.5) was seed noise**, not a decay curve; seeds 2 and 3 book +14.7 and +9.6 there, so
the signal degrades more gently with coverage than O2 alone suggested. **(c) The ordering
is monotone in confidence** at the family level, which is the §0.4 check that makes the
head usable at all. With per-trade sd ≈ 150bps, the cov-0.02 pooled gross has a standard
error near 3.5bps if trades were independent and ~5–6bps allowing for cross-pair
correlation — so **+22 gross is a ~4σ result and +8 net at taker is ~1.5σ**. The signal is
banked; that it clears *taker* cost is suggestive, not proven.

Health checks across the three seeds:

- **Beats both trivial baselines, every seed.** Momentum (sign of trailing 48 bars) cov05
  `dir_acc` 0.469 in both replicates; pooled buy-and-hold ≈ −35 over the val window (only
  HYPE and ZEC positive).
- **Side balance is NOT seed-stable.** s1 up 0.563 / down 0.563; s2 up 0.567 / down 0.561;
  **s3 up 0.563 / down 0.502** — one seed's short side is a coin flip. Do not treat
  "balanced sides" as a property of the configuration; check it per checkpoint.
- **Calibration is unchanged and still over-confident** — `[0.60,0.70)` bin `mean_pred`
  0.640 / 0.626 vs `emp_up` 0.576 / 0.578 (s2 / s3). §5's entry stands: do not sharpen.
- **The book-era split says nothing.** s1 0.545 vs 0.561, s2 **0.486 vs 0.569**, s3
  **0.624 vs 0.552** — the sign flips between seeds because the book era is ~31 days and
  ~1,300–1,900 directional bars. Stop reading this line until the window is months long.
- **Per-pair `dir_acc` at cov05 is not stable either** (ZEC 0.498 / 0.602 / 0.565 across
  seeds). There is no per-pair story in this data.


### 1.8 🟢 Q1 — one regime observable separates, and it belongs to M3

Q1 ran locally on the three 5m seed dumps (`eval_preds.parquet` for runs
`20260818T185438Z` / `20260819T142759Z` / `20260820T025723Z`). All observables were built
from the dumps themselves: `fwd_ret` at horizon *h* shifted back *h* minutes is a
lookahead-free trailing return, and the three horizons compound exactly (verified,
max abs diff 3.2e-7), so no DB round-trip was needed. The harness reproduces the published
fixed-coverage tables exactly — O2's cov 0.01/0.02/0.05 gross came back +24.50 / +22.11 /
+3.50 against the logged +24.5 / +22.1 / +3.5 — so these numbers are on the same footing as
§1.3's.

**Test 1 — AUC against "this gated trade was correct", per seed. Nothing passes.** The
pre-registered bar was ≥0.60 in all three seeds; the largest deviation from 0.50 anywhere in
the table is 0.06.

| observable | seed 1 | seed 2 | seed 3 |
|---|---:|---:|---:|
| `btc_absret_1d` | 0.538 | 0.549 | 0.557 |
| `xs_corr_7d` | 0.525 | 0.511 | 0.564 |
| `xs_corr_1d` | 0.523 | 0.525 | 0.563 |
| `rv_30d` | 0.521 | 0.507 | 0.559 |
| `btc_ret_7d` | 0.501 | 0.530 | 0.510 |
| `btc_sign_1d` | 0.492 | 0.502 | 0.489 |
| `xs_disp_4h` | 0.488 | 0.489 | 0.491 |
| `mean_conf_1d` | 0.480 | 0.471 | 0.499 |
| `rv_7d` / `rv_1d` | 0.481 / 0.472 | 0.462 / 0.460 | 0.486 / 0.495 |
| `btc_ret_1d` | 0.469 | 0.469 | 0.449 |

Worth noting in passing: `mean_conf_1d` — the model's own trailing-1d confidence — is
*anti*-predictive in all three seeds. A confident recent stretch is not a good stretch.

**Test 2 — conditional lift, which is the test that matters.** Pooled cov05 trades across
the three seeds (n=3,717; per-trade sd 259bps, so a quintile's SEM is ≈9.5bps), bucketed
into quintiles by each observable, reported as gross bps/trade:

| observable | Q1 | Q2 | Q3 | Q4 | Q5 | per-seed Q5 |
|---|---:|---:|---:|---:|---:|---|
| **`btc_absret_1d`** | −3.4 | −15.3 | +10.1 | +17.4 | **+35.5** | **+35 / +33 / +39** |
| `xs_corr_1d` | −8.6 | −3.7 | +12.5 | +12.7 | +31.5 | +16 / +36 / +46 |
| `xs_corr_7d` | +20.1 | −7.5 | −1.8 | +11.4 | +26.1 | +10 / +36 / +34 |
| `rv_30d` | +26.2 | +15.7 | −11.6 | +4.2 | +25.4 | +11 / +32 / +36 |
| `rv_7d` | +21.9 | +9.3 | +28.6 | −29.0 | +17.5 | +10 / +21 / +21 |
| `btc_ret_1d` | +33.9 | +17.2 | −4.7 | −3.7 | +1.5 | −10 / +21 / −5 |
| `rv_1d` | +7.2 | −4.5 | +38.3 | +1.8 | +1.6 | −7 / +1 / +11 |
| `btc_ret_7d` | −10.7 | +14.4 | +18.1 | +25.7 | +0.4 | +1 / +3 / −2 |
| `xs_disp_4h` | +17.0 | +8.2 | +3.2 | +6.8 | +9.1 | −6 / +22 / +11 |

**`btc_absret_1d` is the only one with a monotone ladder in both bps and `dir_acc`**
(0.517 / 0.494 / 0.545 / 0.579 / **0.618**) *and* close agreement across three independently
seeded models. The others are U-shaped (`xs_corr_7d`, `rv_30d`), seed-unstable
(`xs_corr_1d`: +16/+36/+46), or flat (`xs_disp_4h`, spread 13.9bps — the least informative
of the nine, and the family C12 chose to add).

**The rule, and what it is worth.** BTC trailing-24h |return| ≥ **4.31%**, which is **5.2%
of val bars**:

| slice | trades | gross bps/trade | net @14bps taker | dir_acc |
|---|---:|---:|---:|---:|
| cov 0.05, in-state | 742 | **+35.5** (SEM 10.5) | **+21.5** | 0.618 |
| cov 0.05, all | 3,710 | +8.8 | −5.2 | 0.559 |
| cov 0.02, in-state | 493 | **+54.9** | **+40.9** | — |
| cov 0.02, out-of-state | 1,288 | +9.1 | −4.9 | — |
| cov 0.01, in-state | 339 | **+45.9** | **+31.9** | — |
| cov 0.01, out-of-state | 741 | +7.2 | −6.8 | — |

The lift at cov05 is +26.6bps, ≈2.5σ on the pooled SEM — but the per-seed agreement
(+34.8 / +32.5 / +38.7 on three independent models) is the stronger evidence, and it is the
kind §0.3 asks for. It is direction-free: Q5 on BTC-up days is +36.9 (n=109), on BTC-down
days +35.2 (n=633), so this is about the *magnitude* of the market move, not its sign.

⚠️ **Two honest caveats, both binding.**
1. **It is partly a calendar effect.** 47% of the Q5 trades fall in window 2 and only 2% in
   window 3. Computed *within* calendar windows the ladder holds in three of four — w1 Q5
   +74, w4 Q5 +74, w3 Q5 +103 (n=13, ignore) — but **fails in window 2 (Q5 = −10)**, which
   is where nearly half its trades live. So the rule is not uniformly good; it is very good
   in three windows and bad in the one where it fires most often.
2. **Sharpening past the quintile does not help.** The top *decile* is +27.1bps with
   per-seed +19 / +16 / +45 — worse and less stable than the quintile.

🔴 **Verdict: it is an M3 observable, not an M2 feature, and the distinction is the whole
point of this document's preamble.** "BTC has moved 4%+ in the last day, so trade more
here" is a statement about *when to be in the market and how large* — M3's job. M2 should
**emit** trailing market-move magnitude as an observation and let the policy condition on
it. Do not add a gate to M2 for it; that is the cost-aware-selection mistake (§5) in a new
costume. As an M2 *input* column it is a reasonable candidate for a later feature wave, but
it is not what R1 tests, because R1 has one variable already.


---

## §2 — THE RUN QUEUE

**U12 is done: seed 2 (`20260916T164212Z`) was promoted 2026-09-20 as the twelve-pair served
checkpoint, certified by the walk-forward folds after failing one-split Tier 1 (record below).
Nothing is queued** *(as written 2026-09-20; since then every experiment has its own block below — the last one, **X29**, the freshness test at matched training size, was READ 2026-12-25: NOT SEPARATED, closed; no experiment is open)*. It is not a lever and
it does not reopen §5: no knob changes, only the pair set, and the pair set it moves to is the
one the walk-forward folds already train on. X0/X1 and X2, the two levers the freeze *was*
reopened for, both ran and both closed WORSE (below); §5's freeze stays sealed and its only
reopening condition is still §1.7's (≈2027). Everything else open or parked is in
[BACKLOG.md](./BACKLOG.md), which is the list to read — not this section.

### 🔵 U12 — a twelve-pair checkpoint for the served universe. REGISTERED 2026-09-16, RUN 2026-09-16→17, READ AND **PROMOTED 2026-09-20** (failed one-split Tier 1; certified by the folds)

🔴 **This registration is written before any U12 number exists. Nothing below may be edited
once the first log is read** (M3_PROTOCOL §0).

**The defect that forces it, found 2026-09-16.** The served checkpoint
`m2_multi_20260819T142759Z_a186182b.pt` (sha `882cd41…`) was trained on **eight** pairs, but
the live path serves **twelve**. `serve.py:314` `_servable_pairs()` — the T5 fix — intersects
the whitelist with the checkpoint's own `meta["pairs"]` and is applied only on `/predict_all`
(`serve.py:636`). The engine does not use that endpoint: `signal_engine.ex:146` loops
`active_pairs()` and calls `/predict?symbol=` per pair, which has no ceiling. Verified live on
`fluxtrader-1`: `/predict_all` returns 8 pairs, `/predict?symbol=XRPUSDT` returns a prediction.
So ADA / AVAX / LINK / XRP resolve to `pair_oov_id` — an `nn.Embedding` row no pair ever
trained (`config.py:189`, `PAIR_EMBED_DIM=8`) — which is precisely the T5 defect
(M3_PLAN §0.6), still live on the single-symbol path. Measured on the forward test's own
untouched `policy_bars` (2026-09-11 → 09-16, 17,349 bars): **84 of the 109 bars above the
frozen cut (77%), and 7 of the 12 closed policy trades, come from those four OOV pairs**;
XRP alone is 50, and five of the eight *trained* pairs never cleared the cut at all.

**Why twelve and not eight.** The twelve walk-forward folds are trained on the twelve
(`WALKFORWARD_PROTOCOL.md` §5, and §5.1 check 5 requires "the twelve, not `dumps.BASE8`"),
and `gcp_train.sh:234` defines `FLUX_INCUMBENT_PAIRS` as the twelve. **W1 = +33.23 net bps,
CI [+9.28, +57.17] — the CONFIRMED verdict this project rests on — is a twelve-pair result.**
Promoting a twelve-pair checkpoint puts the served model back onto the recipe the folds
validated. Decided by Vadim 2026-09-16.

**Why fresh seeds and not the three that exist.** O8 `20260822T012619Z`, T1 `20260827T050701Z`
and T2 `20260827T114122Z` are already a three-seed twelve-pair family on this exact recipe
(verified from their logs: `SEQ_LEN=384`, `CANDLE_INTERVAL=5m`, `PAIR_EMBED_DIM=8 n_pairs=12`,
`HORIZONS=60,240,1440 PRIMARY=240`, `FEATURE_GROUPS=legacy`, `EARLY_STOP_PATIENCE=20`,
`Split global_time val_frac=0.2`). They are not used: all three were trained *and* scored
before the 2026-09-04 candle repair, so every T6 number about them is on partial bars. Vadim
chose fresh training over a re-score on 2026-09-16.

**The recipe — identical to the incumbent in every knob, pair set excepted.**
`FEATURE_GROUPS=legacy CANDLE_INTERVAL=5m PAIR_EMBED_DIM=8 EARLY_STOP_PATIENCE=20`,
`TRAIN_HORIZONS=60,240,1440 TRAIN_PRIMARY=240`, `TRAIN_PAIRS` = the twelve, `60 384`, no
`VAL_OFFSET` / `TRAIN_FRACTION` so the split is `global_time val_frac=0.2 val_offset=0.0`.
`SPLIT_EMBARGO` stays **off**. X5's row reserves the right to switch it on "in the recipe of
the next registered M2 family" — but the whole point of U12 is recipe identity with the folds,
which ran before the knob existed, so turning it on here would break the one property being
bought. It is deferred to the §1.7 family, unchanged.

**The selection rule, fixed in advance.** Three seeds, `SEED=1,2,3`, one shared snapshot.
The served checkpoint is the **median of the three by plateau-restricted mean LB** (§0.3's
statistic, with §0.3's documented fallback if a plateau is shorter than 15 epochs) — a
selection statistic, never P&L. Ranking the three on net bps would be exactly the shopping §0
forbids. Chosen by Vadim 2026-09-16 over "highest LB".

**The acceptance bar, fixed in advance.** The chosen checkpoint must pass **Tier 1 under
M3_PROTOCOL §9.2 on repaired dumps**, the same bar the incumbent clears (worst window −4.61
against the −5 bps floor, pooled net positive at taker). ⚠️ This is a real risk, not a
formality: T6 §3 found P3, the −5 worst-window floor, failing on *both* universes on
pre-repair data. **If the chosen seed fails Tier 1, nothing is promoted.** The fallback,
pre-committed by Vadim 2026-09-16, is to close the defect the other way — apply the T5 ceiling
on the `/predict` path too, narrow `served_pairs` to the eight trained pairs, void and restart.
Either branch ends with no pair served through the OOV row.

**Then, and only if Tier 1 passes:** derive the served gate under C13 and the ladder p80 under
C4 over the chosen checkpoint's own split; `gcp_promote.sh --checkpoint <key>` with
`ML_GATE_THRESHOLD` set to the derived gate; update the constants in `policy.ex`; back up and
void `paper_trades` + `policy_bars` on the VM; restart the forward clock (**fourth start**);
run the `accept_76.py` replay. M3_5 §4.3's forward registration (R0–R5) is restated against the
new checkpoint — R1's cut levels are per-checkpoint and change with it.

**Expectation, recorded so the result cannot be rationalised afterwards:** the twelve-pair
family lands inside the eight-pair family's between-seed spread on LB (O8 did, §1.9), and
Tier 1 is genuinely uncertain because of T6 §3. U12 is not expected to earn more. It is
expected to make the served universe legitimate.

**Commands: `docs/BACKLOG.md`, the U12 row.** Three serial GPU runs, ~2–3 h and ≈$1.5 each,
plus the fresh dump on the first — about 8–10 h of serial wall clock.

**Bring back, per run (§0.4's checklist):** the `Split …` line; the `=== resolved knobs` block
and `Feature groups: … -> 19 columns`; `Training pairs: [...]` showing **twelve**;
`Pair embedding: ON dim=8 n_pairs=12`; `Early stop at epoch N`; the
`epoch LB series @cov0.05: n=… mean=… sd=… max=… selected=…` line; the `Fixed-coverage
directional edge` and `Fixed-coverage P&L` tables **for the 240m head** (the 60m block is what
produced the retracted "repair bought back edge" headline, RETRAIN_PLAN §4); and the run id.
The read happens in a fresh session — bring the three logs, not a summary of them.

**Result, read 2026-09-20** (`logs/U12_s1.log`, `logs/U12-s2.log`, `logs/U12-s3.log`; dumps in
`ml/train/output/eval_dumps/`). Nothing above this line was edited. All three pass §0.4: twelve
pairs, `Pair embedding: ON dim=8 n_pairs=12`, 19 legacy columns, seq 384, patience 20, and the
identical `Split global_time | val_frac=0.2 val_offset=0.0 | train=3724724 val=931182 | val
[2025-12-14 09:35 → 2026-09-09 20:05 UTC]`.

| run | run id | epochs | all-epoch mean LB | plateau n / mean | selected | cov 0.02 gross bps/trade, 240m |
|---|---|---:|---|---|---|---:|
| U12 s1 | `20260916T070245Z` | 31 | 0.5255 | 17 / **0.5305** | ep 11 (0.5508) | +9.29 |
| **U12 s2** | **`20260916T164212Z`** | 45 | 0.5192 | 26 / **0.5276** ← median | ep 25 (0.5680) | +21.11 |
| U12 s3 | `20260917T023537Z` | 27 | 0.5266 | 27 / **0.5266** | ep 7 (0.5492) | +4.24 |

- **Selection: seed 2, `20260916T164212Z`** — the median by plateau-restricted mean LB. Every
  plateau is ≥ 15 epochs, so the fallback did not fire. The order is the same at four decimals
  (0.53038 / 0.52761 / 0.52665); the s2–s3 gap is 0.001, i.e. the rule picked mechanically
  between two statistically indistinguishable seeds, which is what it is for.
- **The recorded expectation held:** pooled 0.5282 against the eight-pair family's 0.5239
  (0.5209–0.5273) and X0's 0.5258 — inside or at the top of the between-seed spread. Not an
  improvement claim.
- ⚠️ **Deviation 1 — the snapshot is shared but not fresh.** The val window still ends
  2026-09-09: `DUMP_MAX_AGE_MIN=100000` was exported before run 1, so the launcher reused
  `dumps/latest.sql.gz` and BACKLOG's "rm the cache" step bought nothing. The registration
  asks for "one shared snapshot", which holds. Side effect worth keeping: val ends before the
  forward test's first bar (2026-09-11), so C13/C4 constants derived on this split cannot
  touch forward data.
- ⚠️ **Deviation 2 — U12 is X0's recipe on X0's snapshot, and training is near-deterministic.**
  U12 s3 is **bit-identical to X0 s3** (`20260914T193920Z`) on all 27 epoch lines; s1 and s2
  differ from X0 s1/s2 only by GPU nondeterminism. So "three fresh seeds" is in practice a
  second draw of X0, not independent of it. Harmless for the selection rule; it means a
  future "fresh family" needs new seed numbers, not a new launch.
- The 240m fixed-coverage P&L rows are texture, not Tier 1 (no regime ladder, no sizing):
  net at the 14-bps taker line, cov 0.02 → −4.71 / **+7.11** / −9.76.

**Tier 1, run 2026-09-20 — FAIL as registered. Nothing is promoted yet.**
Pinned with Vadim before any policy P&L was read: the incumbent's spec only (`WINNER_SPEC`, the
§3.2 sized variant of `cov0.02_hold240_rqnone_mcnone`), twelve pairs, P1–P6 at the 14-bps taker
line, no grid; the stale snapshot accepted. Command (existing code, nothing changed):
`M3_ERA=repaired ./scripts/m3.sh -m m3 universe --runs 20260916T070245Z,20260916T164212Z,20260917T023537Z`
→ `logs/U12_tier1_20260920.log`. Confidence cuts reproduce each log's cov-0.02 `conf_thr`
(0.694 / 0.671 / 0.591), so the dumps are the runs.

| | trades | pooled net | w1 | w2 | w3 | w4 | s1 / s2 / s3 | P1–P6 |
|---|---:|---:|---:|---:|---:|---:|---|---|
| **U12, 12 pairs, sized** | 2,723 | **+4.95** [−41.6, +51.5] | −0.38 | +17.80 | +3.93 | **−4.64** | −1.85 / +24.35 / −4.83 | Y **N** Y Y **N** Y |
| U12, 8-pair subset, sized | 1,864 | +6.86 | −8.53 | +19.80 | −1.08 | +2.82 | — | Y N N Y N Y |
| U12, 12 pairs, unsized (texture) | 2,729 | −3.34 | −20.87 | +12.63 | +4.19 | −10.70 | −4.71 / +7.11 / −9.76 | fails P1,P2,P3,P5 |
| incumbent of record (8-pair ckpt, repaired) | — | +13.82 | | | | −4.61 (w3) | +8.41 / +11.94 / +21.97 | all Y |

- **Fails P2** (two of four windows positive, three needed) **and P5** (seeds 1 and 3 are
  negative). P3 passes by a hair (−4.64 against −5). Chosen seed 2 alone is +24.35 pooled with
  w3 at −14.3 on 53 trades — one good seed, which is exactly what the family test is there to
  catch.
- **What this does and does not say.** It says this family does not clear the bar the
  registration fixed, so the fallback fires. It does **not** say twelve pairs are worse than
  eight: the pooled interval is ±47 bps, the four new pairs earn +5.69 against the base eight's
  +4.57 inside the same run, and T6 measured P5 failing ~54% of the time on the incumbent's own
  bootstrap. The standing intent to trade twelve is unchanged; the route back is a twelve-pair
  family in the next registered M2 wave (§1.7), or a registration that certifies a fresh
  checkpoint on the walk-forward folds (M3_PROTOCOL §9.3 item 2) — written before its data is read.
- 🔴 **The registered fallback ("serve the eight") is rejected, and the bar is contested —
  2026-09-20.** Vadim: twelve pairs is the decided universe; a failure branch that reinstates
  eight should never have been registered. Two facts on record *before* U12 ran show the
  acceptance bar could not do its job: (1) T6_RESULTS' power table — the **incumbent itself
  fails "all six" in 98.7% of day-resamples** (P3 97.8%, P2 74.7%, P5 52.4%), so one-split
  Tier 1 cannot arbitrate a checkpoint swap; passing at −4.61 and failing at P2/P5 are the same
  coin. (2) RETRAIN_PLAN §8 Q2 chose **(B) walk-forward certification** as how a fresh
  checkpoint is certified, and it came back **CONFIRMED on twelve pairs on this recipe** (W1
  +33.23, CI [+9.28, +57.17], all three seeds positive). This is a defect in the criterion,
  named from prior records, not a threshold lowered after a result; the Tier 1 table above
  stays as the record.
- **Amendment accepted by Vadim 2026-09-20, and the promotion record.** U12 seed 2 — chosen by
  median LB *before* any P&L was read — is served as the full-window instance of the
  fold-certified recipe. **This artefact failed one-split Tier 1 (P2, P5) and is certified by
  the walk-forward folds, not by Tier 1.** Checkpoint `m2_multi_20260916T164212Z_ace3ae5e.pt`,
  sha256 `30e6ac1e0e9233cd88b4ba9fdddba5cefca16a0311c66b34a54d27990977d6cf`. C13/C4 from its
  own split (931,182 bars, twelve pairs): cut **0.6708709597587585** (the trainer's SERVED GATE
  line reads 0.6709), ladder `[0.003849…, 0.008731…, 0.014943…, 0.025370502844452858]`;
  recomputing reproduces 847 trades, mean size 1.295. Deployed 2026-09-20 (`e5e3d12`): promote
  script green at the requested gate, `/predict` ceiling fix live, old ledgers backed up and
  cleared, **forward clock's fourth start 08:15:10 UTC**, health `checkpoint_bound: true` with
  twelve served. R0–R5's per-checkpoint constants restated in M3_5 §4.3 with the ledger empty.
  Accepted 2026-09-21 by the `accept_76.py` replay (BACKLOG row 1).
- **Rule carried forward:** no registration may name "serve eight" as a failure branch, and an
  acceptance bar's power on the incumbent is checked before it is registered.

### 🟢 X0 / X1 — the cross-sectional block, separated. CLOSED 2026-09-15: **WORSE** (−0.021)

**Result, read 2026-09-15 in a fresh session** (`logs/X0_s1..3.log`, `logs/X1_s1..3.log`; all
six on `4c2794d`, all six on the identical `Split` line `train=3724724 val=931182 | val
[2025-12-14 09:35 → 2026-09-09 20:05 UTC]`).

| run | run id | recipe check (§0.4) | epochs | all-epoch mean LB | plateau n / mean | selected | cov 0.02 gross bps/trade, 240m |
|---|---|---|---:|---|---|---|---:|
| X0 s1 | `20260913T050118Z` | ✅ 19 cols | 28 | 0.5247 | 21 / 0.5245 | ep 8 (0.5500) | +11.61 |
| X0 s2 | `20260913T094329Z` | ✅ 19 cols | 32 | 0.5248 | 31 / 0.5264 | ep 12 (0.5489) | +18.43 |
| X0 s3 | `20260914T193920Z` | ✅ 19 cols (re-run; the first attempt `20260913T183049Z` was launched at seq 128 and is void, its log overwritten) | 27 | 0.5266 | 27 / 0.5266 | ep 7 (0.5492) | +4.24 |
| X1 s1 | `20260914T020907Z` | ✅ 24 cols, market 12/12 | 26 | 0.4816 | 7 / 0.5174 | ep 6 (0.5424) | +15.44 |
| X1 s2 | `20260914T062650Z` | ✅ 24 cols, market 12/12 | 24 | 0.5189 | 7 / 0.5287 | ep 4 (0.5582) | +11.00 |
| X1 s3 | `20260914T114407Z` | ✅ 24 cols, market 12/12 | 35 | 0.5130 | 4 / 0.4993 | ep 15 (0.5328) | −5.51 |

- **The pre-registered fallback fired:** every X1 plateau is shorter than 15 epochs (7 / 7 / 4),
  so both families are read on the all-epoch mean. X0 = **0.5254** (between-seed sd 0.0011);
  X1 = **0.5045** (sd 0.020). **Contrast X1 − X0 = −0.021**, ≈ 8σ on the registered SE of
  0.0026, every X1 seed below the X0 mean → **WORSE.** The plateau-mean read (the non-fallback
  column) gives −0.011 — every reading is past the −0.008 line.
- **Mechanism — the same one Q3 and R1 showed:** the 24-column runs leave the plateau at epoch
  6–7 (`loss_tr` 1.73 → 1.14 while `loss_va` climbs 1.04 → 1.40); the 19-column controls hold
  it for 21–31 epochs. Five *external* columns were enough new surface to memorise, so
  "external information" was not the exception §5 hoped for. X1 s3's selected epoch (15) sits
  deep in that regime: brier 0.3665, served gate 0.9967, and its 60m head fires the §0.4
  "gates ZERO bars" warning.
- **Secondary reading (not deciding):** pooled cov-0.02 gross on the 240m head, X0 **+10.9**
  over 3,231 trades vs X1 **+5.4** over 2,648 — same direction as the primary, and both well
  inside one SE (~5 bps) of each other.
- **Two `DEGENERATE SPIKE` flags on new columns**, recorded per §0.4 and not a void: `has_market`
  on BTC (1 row of 427k at 591σ) and `xs_disp_1h` on ETH/SOL/ZEC (one shared row at 118σ). A
  single clipped row cannot carry a 0.02 effect.
- **X0 as the repaired-era baseline (banked, three seeds):** all-epoch means 0.5247 / 0.5248 /
  0.5266, pooled **0.5254**, on the banked family's level (§1.3: 0.5248 / 0.5207 / 0.5203).
  Cov-0.02 gross is lower and noisier (+11.6 / +18.4 / +4.2, pooled +10.9 vs +22) on a val
  window that now runs 2025-12-14 → 2026-09-09 over twelve pairs and contains the calm spring —
  walk-forward window 3 (04-28 → 07-04) is 0.50–0.52 at cov 0.05 in every seed, the offline
  face of the forward test's silence. Side counts at cov 0.05 are long-skewed in s1 (43k up /
  3.5k down), balanced in s2 and s3; check per checkpoint, as §1.3 already says.

**What this licenses (as pre-registered):** the lever closes; §5's feature row carries its
second entry; the M2 freeze is re-sealed with its original reopening condition. X0 is banked as
the control family for X2 — same snapshot (`dumps/20260913T050118Z.sql.gz` and its three
copies in the bucket), its three `eval_preds.parquet` under `gs://…/eval/<run_id>/`.

*The registration as written on 2026-09-13 follows, unchanged, as the record of what was
fixed before the logs were read.*

**The question.** Does the five-column market block — `btc_rel_ret_1h`, `beta_btc_1d`,
`xs_rank_1h`, `xs_disp_1h`, `has_market` — move the 240m directional head when it is the
**only** addition to the served recipe?

**Why this is not a re-proposal of a closed lever.** §5's feature row closed the *own-pair*
multiscale channels and says "reopen only for genuinely *external* information". The market
block is external — it is built from the other pairs' returns — and it was never tested on its
own: Q3 carried it inside a 30-column bundle whose six own-pair channels R1 later showed were
the memorisation surface, so Q3's verdict is the bundle's, not the block's. The new evidence
since the freeze is B3's O5 (BOOK_ERA_PLAN §R.3): a tree model given every candle and book
scalar over the book era puts 33–38% of its gain on `xs_disp_1h`, more than any other
feature, at both 5m and 15m. That is evidence the block carries information at short horizons;
whether it carries *directional* information at 240m is exactly what X1 asks. Honest caveat,
written before the run: dispersion is plausibly a magnitude proxy, which would make it M3's
business (the regime row of §5) and not M2's — `xs_rank_1h` and `btc_rel_ret_1h` are the
members with a directional reading (cross-sectional momentum or reversal).

**Why a control family is needed (§0.2).** The banked §1.3 family was trained pre-repair on
a snapshot ending 2026-08-19. A run today trains on repaired candles and a month more history,
so comparing X1 to §1.3 would change data *and* features in one step. X0 retrains the served
recipe, unchanged, on the same snapshot X1 uses; X1 − X0 is then one change. X0 is also the
repaired-era baseline every later lever (X2, BACKLOG) will reuse, so its cost is shared.

**The recipe.** The launcher's pinned incumbent (`FLUX_INCUMBENT_*`, `scripts/gcp_train.sh`):
twelve pairs, `CANDLE_INTERVAL=5m`, seq 384, 60 epochs, horizons 60/240/1440, primary 240,
`PAIR_EMBED_DIM=8`, `EARLY_STOP_PATIENCE=20`, `VAL_FRACTION` default 0.2, labels and loss
unchanged. X0: `FEATURE_GROUPS=legacy` (19 columns). X1: `FEATURE_GROUPS=legacy,market`
(24 columns) — **and nothing else differs**. Three seeds each: 1, 2, 3.

⚠️ **Code prerequisite, done 2026-09-13, must be on `main` before the first X1 run:**
`FEATURE_GROUPS=legacy,market` used to crash the dataset build, because
`data.features.market_context_inputs` sliced a multiscale column (`ret_1h`) the frame no
longer carried. It now derives `ret_1h` from `close` when absent, with the same formula
`build_feature_frame` uses — verified bit-identical over 2,000 synthetic 5m bars, and
`apply_market_context` verified end-to-end on legacy+market frames. The two callers
(`dataset.py`, `serve.py`) pass the candle interval. A checkpoint with the market block
serves through the existing `_fill_market_context` path; nothing on the served path changes
for the 19-column checkpoint.

**One snapshot for all six runs.** The split is a fraction of a growing history (§0.5 trap
10), so six runs hours apart would have six different val windows. Clear the always-on VM's
dump cache **once** before the first run, then pin `DUMP_MAX_AGE_MIN=100000` on every run so
the cache hits and `dumps/latest.sql.gz` is reused; the launcher copies it to
`dumps/<run_id>.sql.gz` each time. **Acceptance:** all six logs print an identical
`Split global_time | … | train [… → …] | val [… → …]` line. If they do not, the run whose line
differs is void — re-run it with the cache intact, do not "correct" for it.

**Order.** Serial, one at a time, each launched after the previous reports DONE (§0.5 — a
second `gcp_train.sh` destroys the live one): X0 s1, X0 s2, X0 s3, X1 s1, X1 s2, X1 s3. If a
run fails, re-run the same seed before moving on.

**The statistic, fixed now (§0.3).** Per run: the **plateau-restricted mean of the per-epoch
cov 0.05 Wilson-LB series on the 240m head** (plateau = epochs whose `loss_va` is within 0.02
of the run's minimum). Per family: the mean of its three seeds; error bar = the between-seed
sd of that mean. The contrast is **X1 family mean − X0 family mean**. From the banked family's
between-seed sd of 0.0032, the SE of a family-mean difference is ≈ 0.0026. Fallback, stated
now: if any run's plateau is shorter than 15 epochs, that arm is read on the all-epoch mean
for *both* families (the §0.3 table's other column), and the verdict says so.

**The gate.**

| contrast X1 − X0 | verdict |
|---|---|
| ≥ **+0.008** *and* every X1 seed above the X0 family mean | **MOVED** |
| in (−0.008, +0.008), or ≥ +0.008 with a seed below | **FLAT** — the lever closes, with the number |
| ≤ −0.008 | **WORSE** — closes, and the §5 feature row gains a second entry |

+0.008 is ≈ 3σ on the difference and half of the one effect that ever moved (15m → 5m,
+0.016). It is deliberately below R3's +0.011 because this is a *family* contrast, not a
single run against a family.

**The secondary reading, reported but not deciding:** the pooled `Fixed-coverage P&L` at cov
0.02 on the 240m head, gross bps/trade, X1 vs X0. With per-trade sd ≈ 150 bps its SE is
~5 bps, so it can only sanity-check: a MOVED verdict whose cov-0.02 gross is more than 5 bps
*below* X0's is reported as MOVED-BUT-NOT-EARNING and licenses nothing.

**Expectation, recorded before the run: FLAT.** Seven of eight levers were flat; the block's
strongest member by O5 is plausibly a magnitude proxy. A FLAT result is a useful result: it
closes the last untested feature family and leaves X0 as the repaired-era baseline.

**What each verdict licenses.** MOVED → fetch both families' `eval_preds`, register `x0` and
`x1` eras in `m3/dumps.py`, and run the *incumbent* rule (not a search) on the X1 family under
M3_PROTOCOL §9 — Tier 1, C3, cut derived on X1's own split — as a promotion candidate. It does
**not** touch the served checkpoint or the running forward test; a promotion is its own
registered clock restart. FLAT / WORSE → close the lever in §5 and BACKLOG; X0 remains banked
for X2. Nothing in the read licenses a fourth seed, a second feature subset, or a re-run with
a different band.

**Commands.** Run from the laptop, in this order. `<12>` is the launcher's incumbent list:
`BTCUSDT,ETHUSDT,SOLUSDT,DOGEUSDT,WLDUSDT,HYPEUSDT,ZECUSDT,1000PEPEUSDT,ADAUSDT,AVAXUSDT,LINKUSDT,XRPUSDT`.

```sh
# 0. the features.py fix must be pushed to main first (the train VM clones GIT_REF=main)
git log --oneline -1 -- ml/train/data/features.py      # should show the 2026-09-13 commit

# 1. fresh snapshot, once
gcloud compute ssh fluxtrader-1 --zone me-central1-b --project fluxtrader \
  --command "rm -f /var/tmp/fluxtrader_dump_cache.sql.gz"

# 2. the six runs — serial; wait for DONE (./scripts/gcp_status.sh) before the next
export CANDLE_INTERVAL=5m PAIR_EMBED_DIM=8 EARLY_STOP_PATIENCE=20
export TRAIN_HORIZONS=60,240,1440 TRAIN_PRIMARY=240 TRAIN_PAIRS=<12>
export DUMP_MAX_AGE_MIN=100000

FEATURE_GROUPS=legacy        SEED=1 ./scripts/gcp_train.sh --gpu 60 384   # X0 s1
FEATURE_GROUPS=legacy        SEED=2 ./scripts/gcp_train.sh --gpu 60 384   # X0 s2
FEATURE_GROUPS=legacy        SEED=3 ./scripts/gcp_train.sh --gpu 60 384   # X0 s3
FEATURE_GROUPS=legacy,market SEED=1 ./scripts/gcp_train.sh --gpu 60 384   # X1 s1
FEATURE_GROUPS=legacy,market SEED=2 ./scripts/gcp_train.sh --gpu 60 384   # X1 s2
FEATURE_GROUPS=legacy,market SEED=3 ./scripts/gcp_train.sh --gpu 60 384   # X1 s3

# 3. after each DONE: the log (never --save) and the dump
./scripts/gcp_status.sh
./scripts/gcp_logs.sh <run_id> > logs/X0-s1.log        # X0-s2, X0-s3, X1-s1, X1-s2, X1-s3
gcloud storage cp gs://fluxtrader-train-artifacts/eval/<run_id>/eval_preds.parquet \
  ml/train/output/eval_dumps/eval_preds_<run_id>.parquet
```

Each GPU run is ~2–3 h and ≈ $1.5 (n1-standard-4 + T4 in us-central1-a, §7); six runs are
~15 h of serial wall clock. The first run also waits on the fresh dump.

**Bring back, per run (§0.4's checklist):** the `Split …` line; the `=== resolved knobs` block
and `Feature groups: … -> N columns` (19 for X0, 24 for X1); `Training pairs: [...]`; `Early
stop at epoch N`; the `epoch LB series @cov0.05: n=… mean=… sd=… max=… selected=…` summary;
the `Fixed-coverage directional edge` and `Fixed-coverage P&L` tables for the 240m head; the
run id. The read happens in a fresh session (§0.3's `grep`/`awk` for the plateau mean, then
the table above) — bring the six logs, not a summary of them.

**Two things are queued elsewhere and are not M2 runs:**

* **The walk-forward folds** — twelve serial `gcp_train.sh` runs, pre-registered in
  [WALKFORWARD_PROTOCOL.md](./WALKFORWARD_PROTOCOL.md). They retrain the §1.3 recipe with the
  split boundary moved back; they are not a change to M2 and they do not reopen §5.
* **B3c**, the book-era 15m re-test — one CPU run on `gcp_gbt.sh`, parked until 2026-11-02 (below and in BACKLOG.md).

### 🟢 X2 — volatility-normalised training labels. CLOSED 2026-09-15: **WORSE** (−0.010)

**In plain terms.** The idea was to stop calling every calm-market move "flat", so the model
would learn direction on calm days too. It did not help: the model trained this way memorised
its training data within 4–9 epochs (X0 holds out for 21–31), and its accuracy on the same
validation period, scored the same way, is lower in all three seeds. Its best top-2% trades
earned +8.7 bps gross (before costs) against the control's +10.9 — no better, within noise.
Nothing served changes; M2 stays frozen.

**Result, read 2026-09-15** (`logs/X2_s1..3.log`; s1/s2 on `03d7a22`, s3 on `150d37f` — no
change under `ml/` or `scripts/` between them). All three pass §0.4 acceptance: `Split` line
identical to X0's (`train=3724724 val=931182 | val [2025-12-14 09:35 → 2026-09-09 20:05 UTC]`),
`Feature groups: legacy -> 19 columns`, `Pair embedding: ON dim=8`, the four label knobs
resolved, and the `Labels:` line with k = 0.4076 / 0.4047 / 0.4019 and flat volnorm within
0.0002 of flat fixed at every horizon (0.4153/0.4155, 0.4103/0.4105, 0.3745/0.3747).

| run | run id | epochs | all-epoch mean LB | plateau n / mean | selected | cov 0.02 gross bps/trade, 240m |
|---|---|---:|---|---|---|---:|
| X2 s1 | `20260915T015514Z` | 24 | 0.5117 | 6 / 0.5287 | ep 4 (0.5444) | +9.73 (931) |
| X2 s2 | `20260915T051139Z` | 28 | 0.5144 | 7 / 0.5313 | ep 8 (0.5477) | +4.12 (846) |
| X2 s3 | `20260915T121504Z` | 24 | 0.5212 | 3 / 0.5243 | ep 4 (0.5479) | +11.55 (973) |

- **The pre-registered fallback fired:** every X2 plateau is shorter than 15 epochs (6 / 7 / 3),
  so both families are read on the all-epoch mean. X2 = **0.5158** (between-seed sd 0.0049);
  X0 = **0.5254** (sd 0.0011). **Contrast X2 − X0 = −0.0096**, ≈ 3.3σ on the two families'
  own spread (≈ 3.7σ on the registered 0.0026), every X2 seed below the X0 mean → **WORSE.**
  It lands 0.0016 past the −0.008 line, under one SE — but FLAT and WORSE license the same
  thing, and MOVED (+0.008) is excluded by ≈ 6σ, so the decision does not hang on that margin.
- **Not deciding, reported for completeness:** the plateau-mean read gives +0.002 (0.5281 vs
  0.5258), on 3–7 early epochs that §1.6 says are not comparable with X0's 21–31; the selected
  (max) epoch is below X0's in all three seeds (0.544–0.548 vs 0.549–0.550).
- **Mechanism — memorisation, earlier than any 19-column run:** `loss_tr` leaves 1.78 at epoch
  7 / 9 / 4 and falls to ≈ 1.25 by the stop, and the fixed-label cov-0.05 LB decays with it to
  ≈ 0.50–0.52. This is a training-set fact, not an artefact of `loss_va` being scored on the
  fixed labels: X0 s2/s3 end at `loss_tr` 1.65 / 1.73. A plausible reading (a hypothesis, not
  tested): dividing by a calm day's small σ turns noise-sized moves into directional labels,
  which are easy to memorise and carry no forward information.
- **Secondary reading (not deciding):** pooled cov-0.02 gross on the 240m head, X2 **+8.65**
  over 2,750 trades vs X0 **+10.90** over 3,231 — same direction, well inside one SE (~5 bps).
- **Class mix (`3cls_pred`, reported as registered):** the hoped-for "fewer flats" did not
  appear while the head was useful — over the plateau epochs X2 predicts flat on 80–90% of val
  bars vs X0's ≈ 62%; the mix only turns to ≈ 30% flat once memorisation starts. The checkpoints
  are long-skewed at their served gates (s2: 52 longs / 0 shorts; s3: 3 trades at gate 0.769).
- **Expectation recorded before the run was FLAT;** it came back one bucket lower.

**What this licenses (as pre-registered):** the label row joins §5 and the M2 freeze is
re-sealed with §1.7's reopening condition. Nothing licenses a fourth seed, another k rule,
another window or a second label mode. The X2 checkpoints and dumps stay in the bucket
unregistered; no `x2` era is added to `m3/dumps.py`.

*The registration as written on 2026-09-15 follows, unchanged, as the record of what was fixed
before the logs were read.*

**The question.** The 3-class label calls a 4-hour move "flat" when it is inside a fixed
±0.6% band (`FLAT_TH_4H`) in every regime. In calm months almost every bar is therefore flat
and the directional head learns direction mostly from volatile bars — which is one candidate
reason the served model goes silent in calm markets (M3_5 §4.2; the forward test's three quiet
days). **If the band is measured in units of each pair's own trailing volatility — so a calm
month has as many directional labels as a volatile one — does the 240m directional head move?**

**Why this is not a re-proposal.** §5 closes *magnitude-weighted losses* (`DIR_MAG_WEIGHT`,
R2): up-weighting large moves taught the head that "confident and large" is one axis. X2 does
the opposite — it *removes* the volatility scale from the target, so calm and volatile bars
contribute equally. The only vol-scaled label ever tried was E3's triple-barrier (`E3-tb`),
voided by the pair-embedding rule (§0.2) and never redone; it also changed *what* is labelled
(a path event). X2 keeps the fixed-Δt endpoint sign and changes only the band's shape. The M2
freeze (§5) is reopened for this one lever by Vadim's decision on 2026-09-15, as the last
offline M2 lever with a rationale; its result re-seals the freeze either way.

**The change (§0.2: one).** `LABEL_MODE=volnorm` (built 2026-09-15, `config.py`,
`data/features.py`, `data/dataset.py`): z = fwd_ret / (σ₁ × √h_bars), σ₁ the rolling std of
1-bar returns over `VN_VOL_WINDOW=288` bars (one day of 5m) ending at the bar, floored at
`VN_MIN_SIGMA=1e-5`. UP if z > k, DOWN if z < −k, FLAT otherwise. **k is derived, not chosen:**
per horizon it is the |z| quantile, pooled over all pairs on bars before `VN_CALIB_END`, at the
*fixed* label's own flat share on those bars — the recipe's average band, reshaped per pair and
per time. `VN_CALIB_END=2025-12-14T09:35:00Z` is X0's split boundary, so no validation-window
return enters k. Bars without a full trailing window keep the fixed label, so the valid-sample
set — and therefore the `Split` line — is identical to X0's. Synthetic check (2026-09-15):
fixed labels 89% flat in a calm half and 26% in a volatile half; volnorm 64% / 67%; validity
mask identical; fallback exact.

🔴 **Selection and evaluation stay on the FIXED labels.** The dataset carries both label sets
(`PairSeries.labels_eval`); the validation loader and `eval_m2` read the fixed ones
(`label_set="eval"`). So every printed `dir_acc` / `lb` / `n_dir`, the `sel@cov0.05` early-stop
score and the dump's `y3` are on exactly X0's definition — the contrast below compares like with
like, and X0's own runs are unchanged by the code (fixed == fixed). `loss_va` is cross-entropy
against the fixed labels in both families; for X2 it is not the training objective, so read
the plateau rule as relative-to-its-own-minimum, as §0.3 already does.

**The recipe.** X0's exactly — twelve pairs, 5m, seq 384, 60 epochs, horizons 60/240/1440,
primary 240, `PAIR_EMBED_DIM=8`, `EARLY_STOP_PATIENCE=20`, `FEATURE_GROUPS=legacy` (19
columns) — plus the four label knobs above. **Same snapshot as X0**: `DUMP_MAX_AGE_MIN=100000`
with the cache untouched. Three seeds: 1, 2, 3. **Control = X0, banked** (§2 above: all-epoch
means 0.5247 / 0.5248 / 0.5266, pooled **0.5254**; plateau means 0.5245 / 0.5264 / 0.5266).

**Acceptance, per run (§0.4):** the `Split global_time` line **identical to X0's**
(`train=3724724 val=931182 | val [2025-12-14 09:35 UTC → 2026-09-09 20:05 UTC]`); the line
`Labels: mode=volnorm vol_window=288 calib_end=2025-12-14T09:35:00Z | 60m: k=… flat fixed=…
volnorm=… 240m: … 1440m: …` present, with `flat volnorm` within 0.01 of `flat fixed` at each
horizon; `knob LABEL_MODE=volnorm` and the three `VN_*` knobs in the resolved block;
`Feature groups: legacy -> 19 columns`; `Pair embedding: ON dim=8`. A run missing any of these
is void and is re-run.

**The statistic — X0/X1's, unchanged.** Per run: the plateau-restricted mean of the per-epoch
cov-0.05 Wilson-LB series on the 240m head (plateau = `loss_va` within 0.02 of the run's
minimum); per family the mean of three seeds; contrast **X2 − X0**. Fallback as before: any
plateau shorter than 15 epochs → both families on the all-epoch mean, and the verdict says so.
Gate: **≥ +0.008 with every X2 seed above the X0 mean → MOVED; (−0.008, +0.008) → FLAT;
≤ −0.008 → WORSE.** Secondary, reported not deciding: pooled cov-0.02 gross bps/trade on the
240m head (X0: +10.9 over 3,231 trades). Also reported: the class-prediction mix
(`3cls_pred`) — a volnorm-trained head should predict fewer flats in calm stretches.

**Expectation, recorded before the run: FLAT.** Nine levers, one moved. The head is still
selected and scored on the fixed labels, so a reshaped training signal has to improve a
fixed-band objective it was not trained on; the plausible outcome is a different confidence
profile (fewer silent calm days) with the same directional edge, which this statistic would
read as FLAT and the served policy might still care about — that is the one thing to look at
in the dumps if FLAT lands, as an exploratory observation only.

**What each verdict licenses.** MOVED → fetch the three `eval_preds`, register an `x2` era in
`m3/dumps.py`, and run the *incumbent* rule on the X2 family under M3_PROTOCOL §9 (Tier 1, C3,
cut and ladder derived on X2's own split) as a promotion candidate; nothing served changes here.
FLAT / WORSE → the label row joins §5 and the freeze is re-sealed. Nothing in the read licenses
a fourth seed, another window, another k rule or a second label mode.

**Commands — Vadim runs these; serial, one at a time, each after the previous reports DONE.**
(The pair list is spelled out: a `<12>` placeholder is a zsh redirection and aborts the
whole pasted block — 2026-09-15.)

```sh
# 0. the volnorm code must be on main first (the train VM clones GIT_REF=main)
git push                                            # commit 2026-09-15 "X2 registered…" and later
git log --oneline -1 -- ml/train/data/dataset.py    # must show the volnorm commit

# 1. do NOT clear the dump cache — X2 must train on X0's snapshot
export CANDLE_INTERVAL=5m PAIR_EMBED_DIM=8 EARLY_STOP_PATIENCE=20
export TRAIN_HORIZONS=60,240,1440 TRAIN_PRIMARY=240
export TRAIN_PAIRS=BTCUSDT,ETHUSDT,SOLUSDT,DOGEUSDT,WLDUSDT,HYPEUSDT,ZECUSDT,1000PEPEUSDT,ADAUSDT,AVAXUSDT,LINKUSDT,XRPUSDT
export DUMP_MAX_AGE_MIN=100000
export LABEL_MODE=volnorm VN_VOL_WINDOW=288 VN_MIN_SIGMA=1e-5 VN_CALIB_END=2025-12-14T09:35:00Z

FEATURE_GROUPS=legacy SEED=1 ./scripts/gcp_train.sh --gpu 60 384   # X2 s1
FEATURE_GROUPS=legacy SEED=2 ./scripts/gcp_train.sh --gpu 60 384   # X2 s2
FEATURE_GROUPS=legacy SEED=3 ./scripts/gcp_train.sh --gpu 60 384   # X2 s3

# 2. after each DONE
./scripts/gcp_status.sh
./scripts/gcp_logs.sh <run_id> > logs/X2_s1.log      # X2_s2, X2_s3
```

~2.5 h and ≈ $1.5 each, ~8 h serial. **Bring back the three logs** (never a summary); the read
happens in a fresh session with §0.3's awk over the epoch lines, then the gate above.

### 🟢 X8 — open-interest history inside the training window, from Binance's public archive. REGISTERED 2026-09-23, RUN 2026-09-23→24, READ 2026-09-24: **MOVED** (+0.011 plateau-mean LB, 4σ, every seed above the control; cov-0.02 gross +18.2 vs +10.9). Re-run under the served convention (X8′), READ 2026-09-27: **FLAT** (+0.005, every seed above the control, under the +0.008 bar). X8b (the flow ratios on top of X8′), READ 2026-10-01: **FLAT**. X8″ (the fold-certified recipe on the full window — the promotion candidate), READ 2026-10-04: **MOVED** (+0.009, every seed above the control; cov-0.02 gross +21.4)

#### X8″ — the fold-certified recipe (end-of-bar open interest, served the same way) on the full window. RUN 2026-10-01→04, READ 2026-10-04: **MOVED** — *annotated 2026-10-19, not rewritten: on six seeds (X8″-6 below) the contrast is −0.0012 on the registered fallback / +0.0065 on plateau means, under the bar — MOVED ON THREE, NOT ON SIX*

**Plain reading first.** X8″ is the model that would actually be served: X8's recipe, with the
knob that makes serving read open interest at the bar's close, exactly as the twelve certified
fold runs trained (WALKFORWARD §10). The score — the conservative "share of correct calls" on
the 5% most confident bars of the 4-hour head — is **0.535 against the control's 0.526**, above
the control on all three seeds and over the +0.008 bar written down before X8 ran. In money
terms, at the served top-2% cut one trade earns **+21.4 basis points gross** (1 bp = 0.01%;
≈ $1.07 on the $500 size unit) against the control's +10.9, i.e. **+7.4 after the 14-bps cost
of a round trip** against −3.1, and positive after costs on every seed. **Can it be promoted:
yes — this is the read §10.4 made the condition, and the recipe is already certified on the
folds.** Nothing served changes until the promotion itself is run (BACKLOG handoff).

| run | run id | acceptance (WALKFORWARD §10.8) | epochs | all-epoch mean LB | plateau n / mean | selected | cov 0.02 gross bps/trade, 240m (trades) |
|---|---|---|---:|---|---|---|---:|
| X8″ s1 | `20261001T155917Z` | ✅ every line | 37 | 0.5259 | 26 / **0.5334** | ep 17 (0.5512) | +19.15 (1,101) |
| X8″ s2 | `20261002T053534Z` | ✅ every line | 36 | 0.5276 | 22 / **0.5363** | ep 16 (0.5578) | +20.66 (637) |
| **X8″ s3** | **`20261003T191545Z`** | ✅ every line | 36 | 0.5254 | 23 / **0.5350** ← median | ep 16 (0.5507) | +24.86 (820) |

- **Acceptance, each log by its own lines** (run id, `knob SEED=`, md5 distinct, and the
  bucket lists exactly these three runs after F0 s1): X0's `Split` line exactly (`train=3724724
  val=931182 | val [2025-12-14 09:35 → 2026-09-09 20:05 UTC]`); `knob ARCHIVE_OI_SHIFT_MIN=5`,
  `knob OI_JOIN_AT_CLOSE=1`, no `VAL_OFFSET` / `ALLOW_RECIPE_DRIFT` knob; twelve `Archive OI: …
  sha8=83c85bd7, shift_min=5` lines (printed by train and again by eval); `OI join:
  OI_JOIN_AT_CLOSE=1 (open interest as of the bar close)`; `Align age: ALIGN_AGE_FIX=0`; no
  `Embargo:` line; `oi` / `oi_chg` in no CONSTANT list (11/19, WLD and `_global` 10/19, as X8);
  git `117836a` on all three (after `be9df37`); twelve pairs, `Pair embedding: ON dim=8`, 19
  columns; no `BROKEN SCALE`, no `WARNING: at the SERVED gate`; SQLAlchemy 2.0.54.
- **Primary, as registered (no fallback — plateaus 26 / 22 / 23, all ≥ 15):** X8″ **0.5349**
  (between-seed sd 0.0015) vs X0 **0.5258**. **Contrast X8″ − X0 = +0.0091** — over the
  +0.008 bar by 0.001, 3.5σ from zero on the registered SE of 0.0026; every X8″ seed (lowest
  0.5334) above the X0 family mean and above X0's best seed (0.5266) → **MOVED.** The
  recorded expectation (MOVED) held.
- **The footnote X8 carries, larger here:** all-epoch means differ by only +0.0009 (0.5263 vs
  0.5254) — the runs hold the plateau for 22–26 epochs and then run 11–14 degraded ones before
  patience fires. The registered statistic is the plateau mean; the checkpoints are selected
  inside the plateau (ep 17 / 16 / 16).
- **Secondary — earning, not only ranking:** pooled cov-0.02 gross on the 240m head **+21.4
  bps over 2,558 trades** (X0 +10.9 over 3,231; X8 +18.2 over 2,509); net at 14 bps per seed
  +5.2 / +6.7 / +10.9; dir_acc at cov 0.02 0.599 / 0.579 / 0.576 on the identical 18,624 gated
  bars (X0 0.576 / 0.562 / 0.570). At cov 0.05 gross +9.9 / +3.8 / +7.9. Not
  MOVED-BUT-NOT-EARNING. Gross falls with coverage on s1 and s2; on s3 cov 0.01 is below cov
  0.02 (+20.4 vs +24.9, 393 trades) and no sign flips (§0.4).
- **"Its training rows are X8's exactly" — verified on two seeds, not on the third.** s1 and
  s2 print X8 s1's and s2's `loss_tr` to four decimals at every epoch, stop at the same epoch
  and select the same one; only the val side moves (≤ 0.002 LB per epoch — the collector tail
  joined at the close). **s3 does not reproduce X8 s3**: `loss_tr` differs from epoch 1 (1.7383
  vs 1.7382) and the runs diverge (36 epochs / plateau 23 / 0.5350 against 34 / 24 / 0.5393),
  although its data block is line-for-line s1's apart from the seed. The cause is not
  established from the log: the run was created in another zone (us-central1-b), took about
  50 minutes longer and built its image with MarkupSafe 3.0.4 (3.0.3 before; filelock 4.0.9
  from s2 — §0.5 trap 13, neither is numeric); GPU-level non-determinism on a different host
  is the likely reading. It breaches no acceptance line and it is a valid seed-3 draw of the
  recipe; it also lowers the family mean (a replica of X8 s3 would have read ≈ 0.539), so it
  does not manufacture the MOVED. Observation, not a decision.
- **Texture to carry into the promotion, none a gate:** side split at cov 0.05 — up LB 0.550 /
  0.561 / 0.556, down 0.565 / 0.538 / 0.533, both sides above 0.52 on every seed; serialised
  trades at the served gate are almost all long (1,100 / 1, 637 / 0, 786 / 34 — X0's are 981 /
  0, 945 / 62, 1,225 / 18). Book-era LB at cov 0.05 0.558 / 0.558 / 0.535 (X0 0.546 / 0.557 /
  0.527; X8 0.564 / 0.565 / 0.542), pre-book 0.547 / 0.554 / 0.551 — the median seed is the
  weakest of the three on the most recent seven weeks, as X8's s3 was. C13 gates printed:
  0.6088 / 0.6217 / 0.5861 (the served cut is re-derived by the runbook, not read from here).
- **Norm flags, none a void:** X0's `hl_range` spikes, WLD's `has_funding_oi` spike and the
  two `oi_chg` heavy-tail notes (HYPE 3 rows, ZEC 23), identical on all three logs and to X8.
- **Promotion candidate, by the rule fixed in §10.4 before any fold was read (family median by
  plateau-mean LB): s3**, run `20261003T191545Z`, checkpoint
  `gs://fluxtrader-train-artifacts/checkpoints/m2_multi_20261003T191545Z_117836a9.pt`. Logs
  `logs/X8pp_s{1,2,3}.log`; the three eval dumps are in `ml/train/output/eval_dumps/`.

**What the read licenses (WALKFORWARD §10.4, first bullet, nothing more):** the promotion of
X8″ s3 through the U12 runbook as the forward clock's **fifth start** — C13 cut and C4 ladder
from its own val window, `gcp_promote.sh --checkpoint` with `ML_GATE_THRESHOLD` at that cut,
constants restated in `policy.ex` / `regime.ex` / `config_test.exs` / `forward.py`, ledgers
backed up and cleared, `/health` showing `n_features: 19`, `align_age_fix: false`,
`oi_join_at_close: true`, `checkpoint_bound: true`, then the acceptance replay. It does not
license a fourth seed, choosing a seed on P&L, or any other recipe change.

**The promotion record — 2026-10-04, on Vadim's go ("Promote now").** X8″ seed 3 is served.
Checkpoint `m2_multi_20261003T191545Z_117836a9.pt`, sha256
`d4621b0f230c1fee42084e1fe6e70ffe1d5f5bdee27d59c57231d99446d9f140`. C13/C4 from its own split
(931,182 bars, twelve pairs; `logs/X8pp_c4_20261004.log` — the same script reproduces U12 seed
2's cut, four cut levels, explore cut, ladder, 847 trades and mean size 1.295 to the digit):
cut **0.5860595703125** (the trainer's SERVED GATE line reads 0.5861), top-5% explore cut
0.5500438213348389, R1 levels 0.6075984835624695 / 0.6196200251579285 / 0.6390083432197571;
ladder **unchanged** `[0.003849…, 0.008731…, 0.014943…, 0.025370502844452858]` (same split,
same BTC bars); recomputing reproduces 818 trades, mean size 1.308, entry confidence 0.5861 ..
0.8349. Code `0ee28f5` (constants in `policy.ex` / `config_test.exs` / `forward.py`,
`regime.ex` unchanged in value; four tests whose literal confidences stood for "below the cut"
moved under the new one; 142 tests, 0 failures). Deployed by Claude over `gcloud compute ssh`
with no pilot position open (one open `explore_cov05` paper row went with the ledger): app
stopped 15:15:36 UTC → `gcp_promote.sh` green at the requested gate, inference `/health`
`n_features: 19`, `align_age_fix: false`, `oi_join_at_close: true`, `norm_degenerate_cols: 11`
→ the app's checkpoint guard refused to trade on the old constants, as designed → VM on
`0ee28f5` → ledgers backed up (`~/paper_trades_u12s2_20261004.csv`, 108 rows;
`~/policy_bars_u12s2_20261004.csv`, 49,392 rows) and cleared → **app started 15:18:49 UTC, the
forward clock's fifth start**; `/api/health`: `checkpoint_bound: true`, `frozen_threshold`
0.5860595703125, twelve served, `last_error: null`, mode `simulation`, pilot enabled, nothing
open. R0–R5's per-checkpoint constants restated in M3_5 §4.3 before the new ledger held a row.
The inference image was not rebuilt: `serve.py` is bind-mounted and identical between
`117836a` and `0ee28f5`, and a rebuild would re-resolve unpinned dependencies (§0.5 trap 13).
Accepted 2026-10-07 by the `accept_76.py` replay: 8,846 of 8,846 identified rows exact, every row
at or above the cut among them; two rows of the second tick unidentifiable (the restart-backfill
artefact outlasting the 300-s boot grace), recorded as a deviation for Vadim's word (BACKLOG row 1).

#### X8′ — the same recipe with open interest as serving supplies it today. RUN 2026-09-24→25, READ 2026-09-27: **FLAT**

**Plain reading first.** X8 trained on open interest measured at the *end* of each 5-minute
bar; the live system feeds the model the value from the *start* of the bar. X8′ retrained the
same recipe with the start-of-bar value, so that training matches what is served today. The
score (the conservative share of correct calls on the 5% most confident bars) came out at
**0.531 — above the control's 0.526 on all three seeds, but only about half of X8's gain
(0.537), and under the bar written down beforehand (+0.008).** In money terms the served
top-2% cut still earns like X8: **+17.3 basis points gross per trade** (1 bp = 0.01%; ≈ $0.86
on the $500 size unit) against the control's +10.9 and X8's +18.2, which after the 14-bps cost
of entering and leaving (4 bps fee + 3 bps assumed slippage, twice) is **+3.3 net per trade, ≈ $0.16**,
on about four trades a day across the twelve pairs. **Bottom line: open-interest history helps
under either convention, but the version that matches today's serving keeps only about half
the gain and does not clear the registered bar; nothing served changes, and the fold run is on
the subject of Decision 1 (below; decided (b)).**

| run | run id | recipe check (§0.4) | epochs | all-epoch mean LB | plateau n / mean | selected | cov 0.02 gross bps/trade, 240m (trades) |
|---|---|---|---:|---|---|---|---:|
| X8′ s1 | `20260924T125100Z` | ✅ 19 cols, twelve `Archive OI … shift_min=5` sha8 83c85bd7, X0's `Split` line, SQLAlchemy 2.0.54 | 28 | 0.5184 | 19 / **0.5275** | ep 8 (0.5444) | +10.25 (982) |
| X8′ s2 | `20260924T183749Z` | ✅ same | 38 | 0.5208 | 26 / **0.5336** | ep 18 (0.5555) | +25.82 (1,008) |
| X8′ s3 | `20260925T150501Z` | ✅ same (git `95ff091`, the SQLAlchemy pin; 2.0.54 as seeds 1–2) | 38 | 0.5249 | 21 / **0.5307** | ep 18 (0.5598) | +15.78 (1,124) |

- **Primary, as registered (no fallback — plateaus 19 / 26 / 21, all ≥ 15):** X8′ **0.5306**
  (between-seed sd 0.0031) vs X0 **0.5258**. **Contrast X8′ − X0 = +0.0048**, 1.8σ on the
  registered SE of 0.0026 (2.5σ on the two families' own spread); every X8′ seed above the X0
  family mean and above X0's best seed (0.5266). Gate: inside (−0.008, +0.008) → **FLAT.**
- **This FLAT is "smaller than the bar", not "no effect".** The design resolves ≈ 0.007 at 80%
  power, so a bar of 0.008 is passed only about half the time by a true effect of 0.008. The
  point estimate is positive on every seed; the lever is not closed by this read.
- **X8 against X8′ (not a registered contrast — texture):** 0.5367 − 0.5306 = **+0.0061**, 2.6σ
  on the families' own spread. The only difference between the arms is whether bar T carries
  the open interest at its close or at its open; the LSTM sees 384 bars, so that is the last
  bar's OI change and nothing else. Suggestive that the closing value carries information,
  not proven. On the pure archive part of val at the selected epochs the two are equal
  (pre-book LB 0.547 / 0.558 / 0.551 vs X8's 0.547 / 0.554 / 0.551).
- **Secondary — it earns:** pooled cov-0.02 gross **+17.3 bps over 3,114 trades** (X0 +10.9
  over 3,231; X8 +18.2 over 2,509); per seed +10.3 / +25.8 / +15.8, net at 14 bps −3.8 /
  +11.8 / +1.8; dir_acc at cov 0.02 0.557 / 0.584 / 0.581 (X0 0.576 / 0.562 / 0.570; X8 0.600
  / 0.581 / 0.594). At cov 0.05 gross +3.0 / +4.3 / +2.6 — X0's level (+0.7 / +7.9 / +0.3),
  below X8's (+10.0 / +5.6 / +6.2). Gross falls with coverage on every seed (§0.4).
- **All-epoch means are below X0's** (0.5214 vs 0.5254) because the runs carry 9–17 degraded
  epochs after the plateau before patience fires; the registered statistic is the plateau mean.
- **Norm flags, none a void:** X0's `hl_range` spikes; ZEC's `oi_chg` heavy tail as in X8; one
  new line, HYPE `has_funding_oi` spike on 1 row (the shift moves HYPE's first archive row one
  bar later, so its first train bar has no OI; HYPE is 10/19 constant instead of 11/19).
  `Align age: ALIGN_AGE_FIX=0`, no `Embargo:` line, no `WARNING: at the SERVED gate`. Both
  sides are above 0.52 LB at cov 0.05 on all three seeds.
- **Family-median seed (WALKFORWARD §10.1's rule): s3**, run `20260925T150501Z`, checkpoint
  `m2_multi_20260925T150501Z_95ff091d.pt`. Logs `logs/X8p_s{1,2,3}.log` (seed 3's first
  attempt `logs/X8p_s3_failed.log`, §0.5 trap 13); eval dumps fetched.

**What the read licenses, by X8's own list:** FLAT with plateaus ≥ 15 → nothing served
changes; X8b is a decision for Vadim (already funded 2026-09-24 — its block below is
launchable against X8′ as control). The folds were licensed by X8's MOVED and funded on it;
whether they now run under X8′'s convention is **Decision 1** below.

**🔴 Decision 1, for Vadim — which open-interest convention the twelve fold runs carry.**
Found while reading: serving does not *have* to use the start-of-bar value. The collector
polls open interest every 60 s and the engine decides 120 s after the bar closes, so the
closing value is already in the database at decision time; `features.py` simply joins every
side table at the bar's `open_time` and discards the last five minutes. The train/serve
difference can therefore be closed from either side:

| | (a) start-of-bar OI — as decided 2026-09-24 | (b) end-of-bar OI — serve joins OI at the bar's close |
|---|---|---|
| one-split evidence | X8′: +0.0048, FLAT | X8: +0.0108, MOVED (its training data is exactly this convention) |
| build before launch | none | a default-off knob `OI_JOIN_AT_CLOSE` in `features.py` (OI aligned at `open_time` + one bar; with `ARCHIVE_OI_SHIFT_MIN=5` this reproduces X8's training rows bit-for-bit on the archive era — pinned by a test), recorded in checkpoint meta, bound at serve from meta, on `/health`, launcher passthrough; CPU only, in Docker, Claude builds |
| fold runs | 12, ≈ $18, §10.5 as written | 12, ≈ $18, §10.5 plus the knob; F2 and F3 (2024-10 → 2025-10) contain archive rows only |
| promotion candidate | X8′ s3 | X8 s2 (as §10.4 first named) — *amended on the decision: X8″'s median seed* |
| honest risk | certifying the smaller effect | the convention is chosen after seeing both reads — a two-way fork; the folds are untouched by either read and remain the test |

Claude recommended (b); (c) — run no folds — was the third option. 🟢 **DECIDED 2026-09-27,
Vadim: (b).** Built and tested the same day (`tests/test_oi_join_at_close.py`, trainer image:
knob on + shift 5 equals X8's rows bit for bit on the archive era; on collector polls the
bar reads the last one at or before its close, never later; the unshifted combination is
refused by `features.py` and by the launcher). One cost the table above did not show: X8's
checkpoints carry no `oi_join_at_close` in their meta, so **the checkpoint that would be
served is retrained under the registered recipe — X8″, three full-window runs, ≈ $4.5,
launched only if the folds come back CONFIRMED** (WALKFORWARD §10.4). Commands and checks:
WALKFORWARD §10.5–10.6. 🟢 *2026-10-01: the folds came back CONFIRMED, the contrast NOT
DETECTABLE (§10.8) — X8″ was licensed, run 2026-10-01→04 and read **MOVED** on 2026-10-04
(the X8″ block above).*

**Result of X8, read 2026-09-24 in a fresh session** (`logs/X8_s1..3.log` against `logs/X0_s1..3.log`;
all six on the identical `Split` line `train=3724724 val=931182 | val [2025-12-14 09:35 →
2026-09-09 20:05 UTC]`, 19 columns, X0's numbers below reproduced exactly from the logs).

**Plain reading first.** The score is the Wilson lower bound of directional accuracy on the 5%
most confident bars of the 4-hour head — a conservative "share of correct calls". Filling the
two open-interest columns with the archive's history moved it from **0.526 to 0.537**, about one
more correct call per hundred confident bars, in the same direction on all three seeds and
well outside the noise the design was built to resolve. In money terms, at the served top-2%
cut, one trade now earns **+18.2 basis points gross** (0.01% each; ≈ $0.91 on the $500 size
unit) instead of +10.9, so at the 14-bps taker round trip the pooled result is **+4.2 net
per trade against −3.1** for the control. The expectation was FLAT; it was wrong. This is one
validation split, not a certification: what it licenses is the fold run that could certify it.

| run | run id | recipe check (§0.4) | epochs | all-epoch mean LB | plateau n / mean | selected | cov 0.02 gross bps/trade, 240m (trades) |
|---|---|---|---:|---|---|---|---:|
| X0 s1 | `20260913T050118Z` | ✅ 19 cols, 12/19 constant | 28 | 0.5247 | 21 / 0.5245 | ep 8 (0.5500) | +11.61 (981) |
| X0 s2 | `20260913T094329Z` | ✅ | 32 | 0.5248 | 31 / 0.5264 | ep 12 (0.5489) | +18.43 (1,007) |
| X0 s3 | `20260914T193920Z` | ✅ | 27 | 0.5266 | 27 / 0.5266 | ep 7 (0.5492) | +4.24 (1,243) |
| X8 s1 | `20260923T160559Z` | ✅ 19 cols, twelve `Archive OI` sha8 83c85bd7, `oi`/`oi_chg` off the CONSTANT list | 37 | 0.5265 | 26 / **0.5341** | ep 17 (0.5521) | +19.93 (1,102) |
| X8 s2 | `20260923T204303Z` | ✅ same | 36 | 0.5276 | 22 / **0.5366** | ep 16 (0.5581) | +22.38 (640) |
| X8 s3 | `20260924T024247Z` | ✅ same | 34 | 0.5330 | 24 / **0.5393** | ep 14 (0.5553) | +12.29 (767) |

- **Primary, as registered (no fallback — every plateau ≥ 15 epochs: 26 / 22 / 24):** plateau
  means X8 **0.5367** (between-seed sd 0.0026) vs X0 **0.5258** (sd 0.0012). **Contrast
  X8 − X0 = +0.0108**, ≈ 4σ on the registered SE of 0.0026 (≈ 6.5σ on the two families' own
  spread); every X8 seed (lowest 0.5341) above the X0 family mean and above X0's best seed
  (0.5266) → **MOVED.**
- **Honest footnote on the other column:** the all-epoch means differ by only +0.0037 (0.5290
  vs 0.5254), because each X8 run holds its plateau longer *and then* runs 10–14 degraded
  epochs before patience fires (early stops 37 / 36 / 34 vs 28 / 32 / 27). The registered
  statistic is the plateau mean precisely so that this does not decide; the plateau series
  itself sits at 0.53–0.55 for X8 against 0.52–0.53 for X0 on nearly every epoch.
- **Secondary reading — the arm earns, it does not merely rank:** pooled cov-0.02 gross on the
  240m head **+18.2 bps over 2,509 trades vs +10.9 over 3,231** (per seed +19.9 / +22.4 / +12.3
  vs +11.6 / +18.4 / +4.2; SE ≈ 5 bps). Not MOVED-BUT-NOT-EARNING. Net at the 14-bps line per
  seed +5.9 / +8.4 / −1.7 vs −2.4 / +4.4 / −9.8; dir_acc at cov 0.02 0.600 / 0.581 / 0.594 vs
  0.576 / 0.562 / 0.570 on the identical 18,624 gated bars (§0.6 does not apply). At cov 0.05,
  gross +10.0 / +5.6 / +6.2 vs +0.7 / +7.9 / +0.3. Fewer serialised trades at cov 0.02 (2,509 vs
  3,231): the confident bars cluster more, so the one-position-per-pair sim merges more of them.
- **The plateau-length reading that decides X8b: plateaus held.** 26 / 22 / 24 epochs with a
  filled column, against X1's 7 / 7 / 4 and X2's 6 / 7 / 3; `loss_tr` leaves 1.72 at epoch
  25–27 vs X0's 19–22. So the memorisation mechanism is about *redundant or noisy added*
  columns, not about any change to the input — **X8b may be launched** (per the licence list).
- **Integrity check a positive result deserves (done, passes — with one refinement found
  later the same day, §0.5 trap 12):** the archive rows are forward-filled onto the bar's
  `open_time` by the same `_align_with_age` join the collector's rows use, and serve only ever
  reads collector rows (the archive stops where the collector starts). The archive's
  `create_time`, however, is the bucket's *start* while its value is the bucket's *end*, so a
  training bar T saw the open interest of T+5 min — the value at that bar's close, i.e. at the
  instant the bar is acted on. Not a lookahead past the decision, but one bar fresher than
  serving provides (the collector's last poll at or before T). The identity check matched
  values at 0.03–0.19% median unshifted and 3–4× tighter shifted. The read stands as a
  measurement that OI history helps; the served configuration differs from it by one bar of
  OI freshness. **Resolved 2026-09-24, Vadim: option (2) — X8′:** the same three commands as
  X8 with `ARCHIVE_OI_SHIFT_MIN=5` added, read with X8's statistic, gate and secondary,
  expectation recorded MOVED. **Read 2026-09-27: FLAT — the X8′ block above.** X8 s1–s3 stay
  banked as the unshifted record.
- **Norm flags, per §0.4, none a void:** the hl_range `DEGENERATE SPIKE` lines and WLD's
  `has_funding_oi` spike are X0's own; new are two *heavy-tail* notes on `oi_chg` (HYPE 3 rows,
  ZEC 23 rows beyond ±50, winsorised — a populated tail, not a spike). Class mix at the selected
  epochs is X0-like (flat 0.53–0.60); the up-share of directional calls is lower in s2/s3 (0.23 /
  0.20 vs X0's 0.27–0.36) — check side balance per checkpoint before any promotion, as §1.3 says.

**What this licenses, exactly as pre-registered, and nothing more:** (i) the incumbent rule on
the three X8 checkpoints under M3_PROTOCOL §9 (Tier 1, C3) — U12's precedent is
`M3_ERA=repaired ./scripts/m3.sh -m m3 universe --runs 20260923T160559Z,20260923T204303Z,20260924T024247Z`
after `m3 validate`; recall from U12 that one-split Tier 1 could not arbitrate a checkpoint
swap (the incumbent itself fails it in 98.7% of resamples), so it is texture; (ii) **the
walk-forward folds for this recipe under their own pre-registration** — **funded by Vadim and
registered 2026-09-24 as [WALKFORWARD_PROTOCOL §10](./WALKFORWARD_PROTOCOL.md)** (era
`walkforward_x8`; `ARCHIVE_OI` set, `ALLOW_RECIPE_DRIFT=1`, `SPLIT_EMBARGO` and `ALIGN_AGE_FIX`
off so the fold control stays the banked one; 12 runs, launched by Vadim) — promotion only
through §3's W1–W5 plus §10's contrast veto, never by this read; the full-window instance that
a pass would promote is fixed there as X8 s2; (iii) X8b (below, three runs ≈ $4.5, control =
X8) — funded 2026-09-24, with one pre-launch question open (its identity acceptance). Nothing
served changes on this read. §5's freeze row carries the entry. *Tier 1 texture, run 2026-09-24
(`logs/X8_tier1_20260924.log`, `m3 validate` PASS first):* twelve pairs, sized, 2,504 trades,
pooled net at taker **+11.61** (U12: +4.95), windows w1 −10.08 / w2 +21.04 / w3 −5.46 / w4
+17.30, **P2 and P3 fail** (two windows negative; worst −10.08 against −5), P1/P4/P5/P6 pass —
the same shape as U12's failure, and per U12's record one-split Tier 1 arbitrates nothing.

*The registration as written on 2026-09-23 follows, unchanged, as the record of what was fixed
before the logs were read.*

**Written before any number was read. Nothing below this block is to be edited after a log
comes back; the result block goes above it.**

**The question.** The served model carries `oi` and `oi_chg` in its 19 legacy columns, but the
collector's `open_interest` table starts 2026-07-18 and X0's train window ends 2025-12-14, so
both columns are constant zero in train and are forced to zero in train, val **and serve**
(`NORM_DEGENERATE_MODE=zero`; X0's log: `12/19 features are CONSTANT in the train window ->
forcing them to 0`). Binance's public archive (`data.binance.vision`, USDⓈ-M `metrics`, one row
per 5 minutes) carries the same quantity, `sum_open_interest`, from 2020-09 for every pair the
collector trades. **Does filling these two existing columns over the whole training window
move the 240m head?**

**Why this is not a re-proposal.** §5's feature row closes *added* columns: own-pair
re-parameterisations (R1) and the external market block (X1) both memorised. X8 adds no column
— 19 in, 19 out, `LEGACY_FEATURE_COLS` unchanged, no serve-side feature code touched. It is the
freeze's own reopening condition, "history deep enough to sit inside the *training* window",
for the one legacy quantity where the archive and the collector are literally the same series.
The "≈2027" attached to that condition was the date at which the **collector** would have
supplied it; the archive supplies it today. (The archive's existence and coverage were measured
by the fluxtrader2 project on 2026-09-15 — a fact about Binance, not a fluxtrader2 conclusion,
and nothing else from that project is used.)

**Why one lever, and which.** The archive offers three things: OI (an existing served column;
no serve change), the long/short and taker ratios (new columns; the collector's
`long_short_ratios` table since 2026-08-24 would be the serve source) and depth within ±1..5 %
of mid (new columns; **no live counterpart** — the collector's snapshot holds the top levels
only, so a serve path needs a collector change first). §0.2: one change per run. **X8 is OI
only.** The ratio block is written below as **X8b**, with its own gate, and is *run* only on a
decision taken after X8 is read. Depth bands are not registered here.

**The control — X0, banked, reused.** Same snapshot `dumps/20260913T050118Z.sql.gz`,
`FEATURE_GROUPS=legacy`, seeds 1/2/3 (`20260913T050118Z`, `20260913T094329Z`,
`20260914T193920Z`): plateau means 0.5245 / 0.5264 / 0.5266 (plateaus 21 / 31 / 27 epochs),
all-epoch 0.5254, between-seed sd 0.0011; cov-0.02 gross +10.9 over 3,231 trades. Reusable
because X8 changes neither the snapshot nor the split: the fill is a side file, not a new dump.

**The recipe — X0 plus exactly one thing.** `ARCHIVE_OI=<bucket path>` set. With it,
`db.load_open_interest` returns, per pair, the archive rows for every timestamp **before the
collector's first row for that pair**, followed by the collector's own rows; without it the
loader is byte-for-byte the current one. Everything else is X0's: 12 pairs, seq 384, 60 epochs,
horizons 60/240/1440, primary 240, 5m, `PAIR_EMBED_DIM=8`, `EARLY_STOP_PATIENCE=20`,
`FEATURE_GROUPS=legacy`, `SPLIT_EMBARGO` **off** — X5's row says it turns on "in the next
registered family", but X8 reuses X0 as its control and a second recipe difference would break
the pairing; X5 goes on in the first family whose control is retrained (X8b, if run). Three
seeds: 1, 2, 3.

**Code prerequisite on `main`, built before launch; none of it reads a model number:**

1. `scripts/fetch_archive_metrics.sh` → runs `m3 archiveoi fetch` (`ml/train/m3/archiveoi.py`)
   in the `ml_analysis` image (Docker; nothing on the host). Downloads
   `data/futures/um/daily/metrics/{SYMBOL}/{SYMBOL}-metrics-{YYYY-MM-DD}.zip` from
   `https://data.binance.vision/` for the twelve pairs, 2022-08-01 → 2026-09-13 (the snapshot's
   date), verifying each `.CHECKSUM` (sha256), retrying, resumable. Keeps all seven columns
   (X8b needs the ratios) and writes one parquet `(symbol, ts, open_interest, oi_value,
   top_ls_count, top_ls_sum, global_ls, taker_ratio)` at 5-minute cadence, ~4.7 M rows, then
   uploads it as `gs://fluxtrader-train-artifacts/archive/metrics_um_5m_<sha8>.parquet`. The
   sha is the file's identity and goes into every run's `meta`.
2. `ml/train/data/db.py::load_open_interest`: the `ARCHIVE_OI` union above, and one log line
   per pair — `Archive OI: <pair> <n> archive rows <first> -> <last>, collector from <ts>` —
   plus `meta["archive_oi"] = <sha8>`.
3. `scripts/gcp_train.sh`: `ARCHIVE_OI` on `FLUX_TRAIN_ENV_KEYS` (§7 "Env knob passthrough")
   and the parquet copied from the bucket to the train VM next to the dump; on the fold
   allowlist it is **not** — a fold run with it set needs `ALLOW_RECIPE_DRIFT=1` and its own
   registration.
4. 🔴 **Identity acceptance, before the first launch** (`./scripts/archive_oi_check.sh
   <parquet>` → `m3 archiveoi check`, `ml_analysis` image): over the overlap 2026-07-18 → 2026-09-09, join each archive row to the nearest
   collector `open_interest` row within 5 minutes; per pair, report median and 99th-percentile
   relative difference and the matched count. **Pass:** median < 0.5 % and p99 < 2 % on every
   pair. Fail on any pair → X8 is **void before it runs** — the two series are not the same
   quantity and the serve path would feed the checkpoint something it never saw. (Funding, the
   one archive series already compared, matched the collector 99.94–100 %.)

**Prerequisites 1–4 done 2026-09-23, before launch, no model number read.** Fetch: 18,060
daily files, 16,391 present, 1,669 absent (all pre-listing except one day each for WLD
2023-12-16 and ZEC 2023-12-13); 4,718,594 rows, 2 duplicate keys dropped; every pair from
2022-08-01 or its listing (1000PEPE 2023-05-05, WLD 2023-07-24, HYPE 2025-05-30) to
2026-09-13 23:55. File `metrics_um_5m_83c85bd7.parquet` (253 MB) →
`gs://fluxtrader-train-artifacts/archive/`. Identity check over 2026-07-17 21:13 → 09-23
16:02 (770,979 collector rows): **PASS on all twelve** — median relative difference 0.026 %
(BTC) to 0.186 % (HYPE), p99 0.36–0.96 %, worst single row 5.9 %; ADA/AVAX/LINK/XRP match
~8.9k rows against the others' ~15–16k because the collector added them on 2026-08-29.
Loader union verified in the trainer image: archive rows precede the collector's first row,
the frame stays monotonic, `since` applies, `sha8=83c85bd7` on every line.

**One snapshot, three identical `Split` lines.** `DUMP_MAX_AGE_MIN=100000` with the pinned
dump; every X8 log must print X0's line exactly: `Split global_time | val_frac=0.2
val_offset=0.0 train_frac=0.0 | train=3724724 val=931182 | train [2022-08-19 21:45 UTC →
2025-12-14 09:35 UTC] | val [2025-12-14 09:35 UTC → 2026-09-09 20:05 UTC]`. Also required in
each log: `Feature groups: legacy -> 19 columns`; twelve `Archive OI:` lines with the same
sha8; and the norm block now reporting **10/19** constant features — `oi` and `oi_chg` gone
from the list. A run missing any of these is void, not read.

**Serial order:** X8 s1 → s2 → s3. One `gcp_train.sh` at a time.

*Launch log, no epoch read.* **s1 = `20260923T160559Z`**, launched 2026-09-23 16:15 UTC on an
L4 (`us-central1-b`), git `54a5fff`, cache hit at 16,666 min (the pinned dump; bucket
`latest.sql.gz` crc32c-identical to `20260913T050118Z.sql.gz`). Acceptance on the log:
`Split` line identical to X0's ✓; `Feature groups: legacy -> 19 columns` ✓; twelve
`Archive OI:` lines, 120,011 (HYPE) to 424,418 rows each, all `sha8=83c85bd7` ✓; **`oi` and
`oi_chg` are gone from every CONSTANT list** ✓. ⚠️ The count is **11/19 on the long pairs
and 10/19 on WLD and the global fit**, not 10 everywhere: the eleventh is `has_funding_oi`,
which the archive fill makes 1 on every train bar of a pair listed before the window (X0 had
it at 1 with a few gaps — WLD's z = 501 "degenerate spike" in both logs), so it is now forced
to 0 on those pairs in train, val and serve. A presence flag that is always 1 carries nothing
either way; recorded as the one side effect of the fill, not a deviation. The `hl_range`
spike warnings are X0's too.
**s1 DONE 2026-09-23 20:37 UTC** (early stop at epoch 37, checkpoint
`m2_multi_20260923T160559Z_54a5fff4.pt`; `logs/X8_s1.log`, `eval_preds_20260923T160559Z.parquet`
fetched; no epoch line read). **s2 = `20260923T204303Z`**, launched 20:43 UTC, same cache hit. **s2 DONE 2026-09-24 01:02 UTC** (early stop at epoch 36, git
`d88f350`, checkpoint `m2_multi_20260923T204303Z_d88f3506.pt`; `logs/X8_s2.log`,
`eval_preds_20260923T204303Z.parquet` fetched). Acceptance on the s2 log identical to s1's:
same `Split` line, 19 columns, twelve `Archive OI:` lines sha8 83c85bd7, `oi`/`oi_chg` absent
from every CONSTANT list, 11/19 on the long pairs and 10/19 on WLD and the global fit. ⚠️ One
grep for the pairs/horizons line also matched three checkpoint-save lines carrying epoch
`sel_score` values; they were not recorded or used, the read still happens in a fresh session.
**s3 = `20260924T024247Z`**, launched 2026-09-24 02:42 UTC on an L4 (`us-central1-a`), same
cache hit, same env, `SEED=3`. Acceptance verified on the live log at 03:15 UTC (git `0a83a0e`): identical `Split` line, 19 columns, twelve `Archive OI:` lines sha8 83c85bd7, same CONSTANT lists (11/19 long pairs, 10/19 WLD and global); no epoch line read. **s3 DONE 2026-09-24 06:51 UTC** (early stop at epoch 34, git `0a83a0e`, checkpoint
`m2_multi_20260924T024247Z_0a83a0eb.pt`; `logs/X8_s3.log`, `eval_preds_20260924T024247Z.parquet`
fetched; bucket log re-checked: one identical `Split` line, twelve `Archive OI:` lines).
**All three logs are on disk: `logs/X8_s1.log`, `logs/X8_s2.log`, `logs/X8_s3.log`; nothing read.**
Early stops 37 / 36 / 34. **Next, in a fresh session:** §0.3's awk over the epoch lines of the
three logs and X0's three, then the gate above; the plateau length decides X8b.

**The statistic** (X1's, unchanged): per run, the plateau-restricted mean of the per-epoch
cov 0.05 Wilson-LB series on the 240m head (plateau = epochs whose `loss_va` is within 0.02 of
the run's minimum); per family, the mean of its three seeds, error bar the between-seed sd.
**Fallback, stated now:** if any run's plateau is shorter than 15 epochs, both families are
read on the all-epoch mean (X0 = 0.5254) and the verdict says so.

**The gate:** X8 − X0 ≥ **+0.008** *and* every X8 seed above the X0 family mean → **MOVED**;
in (−0.008, +0.008), or ≥ +0.008 with a seed below → **FLAT**; ≤ −0.008 → **WORSE**.

**Secondary reading:** pooled cov-0.02 gross bps/trade on the 240m head against X0's +10.9
(SE ≈ 5 bps). A MOVED whose cov-0.02 gross is more than 5 bps below X0's is
**MOVED-BUT-NOT-EARNING** and licenses nothing.

**Recorded expectation: FLAT.** Open interest is a slow positioning variable; its information
about the next four hours' direction is small, and the X1/X2 pattern is that the LSTM
memorises whatever it is handed. **The reading that matters beyond the gate is the plateau
length.** If the three plateaus stay ≥ 15 epochs with a filled column, the memorisation
mechanism is about *redundant* columns and not about any column, and X8b is worth running. If
they collapse under 15 (X1: 7 / 7 / 4; X2: 6 / 7 / 3), even a FLAT closes the filled-column
route and X8b is not run.

**What each verdict licenses — and nothing more:**

* **MOVED:** (i) register the era in `m3/dumps.py` and run the incumbent rule on the X8
  checkpoints under M3_PROTOCOL §9 (Tier 1, C3); (ii) the walk-forward folds for this recipe
  under their own pre-registration with `ALLOW_RECIPE_DRIFT=1`, promotion only through W1–W5
  (WALKFORWARD §3, §5.1), never by this read; (iii) X8b may be launched.
* **FLAT with plateaus ≥ 15:** a decision for Vadim on X8b (three more runs); nothing served
  changes.
* **FLAT with a short plateau, or WORSE:** the filled-column route is closed. §5's reopening
  condition is then rewritten to say the fill of an existing column does not reopen M2 and only
  a genuinely new observation with history could — which, on the evidence of X1, is unlikely
  to survive either. X8b is not run.
* Nothing licenses a fourth seed, a different fill window, a different OI transform, or
  re-reading with the ratios "since the data is there".

**Commands** (after the four prerequisites are on `main` and the identity check has passed):

```sh
export CANDLE_INTERVAL=5m PAIR_EMBED_DIM=8 EARLY_STOP_PATIENCE=20
export TRAIN_HORIZONS=60,240,1440 TRAIN_PRIMARY=240 TRAIN_PAIRS=<12>
export DUMP_MAX_AGE_MIN=100000                      # the pinned 20260913T050118Z snapshot
export ARCHIVE_OI=gs://fluxtrader-train-artifacts/archive/metrics_um_5m_<sha8>.parquet

FEATURE_GROUPS=legacy SEED=1 ./scripts/gcp_train.sh --gpu 60 384   # X8 s1
FEATURE_GROUPS=legacy SEED=2 ./scripts/gcp_train.sh --gpu 60 384   # X8 s2  (after s1 is DONE)
FEATURE_GROUPS=legacy SEED=3 ./scripts/gcp_train.sh --gpu 60 384   # X8 s3

./scripts/gcp_status.sh
./scripts/gcp_logs.sh <run_id> > logs/X8_s1.log      # X8_s2, X8_s3 — never --save
gcloud storage cp gs://fluxtrader-train-artifacts/eval/<run_id>/eval_preds.parquet \
  ml/train/output/eval_dumps/eval_preds_<run_id>.parquet
```

~2.5 h and ≈ $1.5 each, ~8 h serial. **Bring back the three logs** (never a summary); the read
happens in a fresh session with §0.3's awk over the epoch lines, then the gate above.

#### X8b — the flow ratios as a feature group. WRITTEN 2026-09-23, FUNDED 2026-09-24, RUN 2026-09-27, READ 2026-10-01: **FLAT** (+0.007 on the registered fallback, bar +0.008; +0.001 on plateau means; cov-0.02 gross +16.3 vs X8′'s +17.3)

Run only on the decision X8's read leaves for Vadim; the text is fixed now so that the decision
cannot shape it. **The change:** `FEATURE_GROUPS=legacy,flow`, a new group `flow` of four
columns appended after `legacy` — `ls_global` (log of the global long/short account ratio),
`ls_top` (log of the top-trader long/short position ratio, the `sum` variant), `taker_ratio`
(log of the taker buy/sell volume ratio), `has_flow` — all as-of-joined to the candle grid with
`FUNDING_OI_MAX_AGE_MIN`'s 480-minute cap and zero when stale, exactly as `funding`/`oi` are.
Training source: the same archive parquet; serve source: the collector's `long_short_ratios`
(top / global / taker families at 5m since 2026-08-24), with the same identity acceptance as
X8's over 2026-08-24 → 09-09 before launch. Serve-side: `features.py`, `serve.py` and the
checkpoint guard learn the 23-column layout; `LEGACY_FEATURE_COLS == FEATURE_COLS[:19]` holds.
**Control:** X8 (so both arms carry `ARCHIVE_OI`); `SPLIT_EMBARGO=1` on **both** arms would need
X8 re-run — so it stays off here too, and X5 waits for a family that retrains its control from
scratch. Same statistic, fallback, gate and secondary as X8. **Recorded expectation: WORSE or
FLAT with short plateaus** — X1 is the precedent for five added external columns. Three runs.

**Funded by Vadim 2026-09-24 ("2. Yes"). Built the same day, before any X8b number exists —
three pre-launch amendments, each a fact found while building, none shaped by a result:**

1. **`ls_top` is the top-trader long/short *account* ratio, not the position ratio.** The
   collector polls `topLongShortAccountRatio` only (`collector.ex`; the position endpoint is not
   collected), so the archive column with a live counterpart is `count_toptrader_long_short_ratio`
   (`top_ls_count`), not the `sum_*` position variant the text above named. Adding the position
   endpoint to the collector would give it no history to accept against. The group is therefore
   `ls_global` = log(global long/short account ratio), `ls_top` = log(top-trader long/short
   **account** ratio), `taker_ratio` = log(taker buy/sell volume ratio), `has_flow`.
2. **The identity acceptance — FAILED as first run, then PASSED at the original bar once the
   archive's timestamps were understood** (`logs/X8b_identity_flow_20260924.log`, both runs;
   `./scripts/archive_flow_check.sh`). First run, archive timestamps as published: FAIL on 5 of
   36 series at p99 (DOGE top, HYPE both, ZEC both: 2.05–3.14% against 2%), every median
   passing, the taker series exact. Vadim chose to amend the bar to 3% ("X8b — (A)"); before
   applying it the tail was diagnosed and the amendment turned out to be **unnecessary and is
   withdrawn**: the disagreement equalled each series' own one-bucket move to within 1% at
   every pair — the signature of a one-bucket label offset, not of noise — and shifting the
   archive's account-ratio rows by +5 min makes the two sources identical (**median 0.011%,
   p99 0.02–0.03% on both series, all twelve pairs; PASS at the original 0.5% / 2% bar**). The
   taker ratio is a bucket aggregate and aligns unshifted (§0.5 trap 12 for the mechanism and
   its consequence for X8). The loader applies the +5 min re-labelling to the two account series
   unconditionally, so a timestamp means the same instant in training and serving; nothing about
   the bar changed. One more archive fact, a note not a blocker: the **top-trader ratio is absent
   for the first ~136 days (2022-08-01 → ~2022-12-14) on the nine pairs listed then** (39,130 rows
   each; global and taker present), so `ls_top` is 0 there with `has_flow` still 1 — it will not
   be CONSTANT, and the run's norm block should be read with that in mind.
3. **Serve-side:** `features.py` gains the `flow` group (appended after `market` in
   `_GROUP_ORDER`, so `FEATURE_GROUPS=legacy,flow` is 23 columns with `LEGACY_FEATURE_COLS ==
   FEATURE_COLS[:19]` intact and `ALL_FEATURE_COLS` unchanged in its first 30); `db.load_long_short_ratios`
   (collector `long_short_ratios`, 5m period; under `ARCHIVE_OI` the archive's three series
   before the collector's first row, logged as `Archive flow: …`); `serve.py` binds by the
   checkpoint's `feature_cols` as before and now reports `n_features` on `/health`; the Elixir
   binding guard checks sha / interval / closed-bars and needs no change. The staleness cap on
   the ratios is `FUNDING_OI_MAX_AGE_MIN` — which, per §0.5 trap 11, does not fire with
   `ALIGN_AGE_FIX` off; X8b keeps it off, like its control. Tests: `tests/test_flow_features.py`
   (groups, alignment under the fix, the legacy pin, empty source) and `tests/test_serve_universe.py`
   both PASS in the trainer image (plus `test_archive_flow_shift`, which pins the +5 min
   re-labelling and the OI knob); an end-to-end `build_feature_frame` with the archive attached
   is in `logs/x8b_e2e_local_20260924.log`.
4. **X8b's control is X8′ (decided 2026-09-24, Vadim: option (2)).** X8 is re-run under the
   served convention (`ARCHIVE_OI_SHIFT_MIN=5`, three seeds; registration = X8's, read = X8's
   statistic against X0, expectation now MOVED) and X8b carries the same knob with X8′ as its
   control, so both arms of the contrast share one OI convention. **X8b launches after X8′ is
   read** — its control's plateau means do not exist before that.

**Acceptance, per run (§0.4), in addition to X8's lines:** `Feature groups: legacy,flow -> 23
columns (…, has_funding_oi, ls_global, ls_top, taker_ratio, has_flow)`; twelve `Archive flow:`
lines **and** twelve `Archive OI:` lines, all `sha8=83c85bd7`; the `Split` line identical to
X0/X8's; `Align age: ALIGN_AGE_FIX=0`; **none of the four flow columns in any CONSTANT list**
(they carry archive history from 2022-08 on every pair; `has_flow` will be constant 1 on the
long pairs like `has_funding_oi` — record it, it is the same side effect). A run missing any of
these is void.

**Commands (after X8′ is read; serial, one at a time, before or after X8-F's twelve — the
GPU is the only shared resource):**

```sh
export CANDLE_INTERVAL=5m PAIR_EMBED_DIM=8 EARLY_STOP_PATIENCE=20
export TRAIN_HORIZONS=60,240,1440 TRAIN_PRIMARY=240
export TRAIN_PAIRS=BTCUSDT,ETHUSDT,SOLUSDT,DOGEUSDT,WLDUSDT,HYPEUSDT,ZECUSDT,1000PEPEUSDT,ADAUSDT,AVAXUSDT,LINKUSDT,XRPUSDT
export DUMP_MAX_AGE_MIN=100000                      # the pinned 20260913T050118Z snapshot — same as X0 and X8
export ARCHIVE_OI=gs://fluxtrader-train-artifacts/archive/metrics_um_5m_83c85bd7.parquet
export ARCHIVE_OI_SHIFT_MIN=5                       # the served convention — same as X8′, its control
unset VAL_OFFSET VAL_FRACTION TRAIN_FRACTION ALLOW_RECIPE_DRIFT SPLIT_EMBARGO ALIGN_AGE_FIX   # not a fold

FEATURE_GROUPS=legacy,flow SEED=1 ./scripts/gcp_train.sh --gpu 60 384   # X8b s1
FEATURE_GROUPS=legacy,flow SEED=2 ./scripts/gcp_train.sh --gpu 60 384   # X8b s2  (after s1 is DONE)
FEATURE_GROUPS=legacy,flow SEED=3 ./scripts/gcp_train.sh --gpu 60 384   # X8b s3

./scripts/gcp_status.sh
./scripts/gcp_logs.sh <run_id> > logs/X8b_s1.log     # X8b_s2, X8b_s3 — never --save
```

The launcher's go/no-go line: `recipe differs from the incumbent (T1) in:` with exactly two
items, `FEATURE_GROUPS: incumbent='legacy' this run='legacy,flow'` and `ARCHIVE_OI: …83c85bd7…`
(three, with `ARCHIVE_OI_SHIFT_MIN: incumbent='0' this run='5'`, under the served convention).
Acceptance adds: twelve `Archive flow:` lines ending `account_shift_min=5`, and every
`Archive OI:` line ending `shift_min=<the decided value>`.
**Bring back the three logs**; the read (X8's statistic against the control **X8′**, amendment
4: plateau means 0.5275 / 0.5336 / 0.5307, family **0.5306**; gate ±0.008; secondary against
+17.3 over 3,114) happens in a fresh session. *2026-09-27:* X8′ is read (FLAT, plateaus 19 /
26 / 21), so this block is launchable as written; it does not depend on Decision 1 (X8′
block), because both arms of this contrast share one convention.

**READ 2026-10-01 — FLAT.** *Plain reading first.* X8b put the three long/short and
taker-flow ratios (and their mask) on top of X8′'s recipe as four extra columns. The score
came out **0.529 against X8′'s 0.521 on the all-epoch reading the registration's fallback
prescribes (+0.007, under the +0.008 bar) and 0.531 against 0.531 on the plateau reading
(+0.001)**; the served top-2% cut earns **+16.3 bps gross per trade over 3,103 trades against
X8′'s +17.3 over 3,114** — the same money. **Bottom line: the ratios neither hurt nor help;
nothing served changes, and the flow group is closed as an M2 lever.** The recorded expectation
("WORSE or FLAT with short plateaus") held: FLAT, and the plateaus shortened (13 / 21 / 15
against X8′'s 19 / 26 / 21) without X1's collapse (7 / 7 / 4).

| run | run id | acceptance | epochs | all-epoch mean LB | plateau n / mean | selected | cov 0.02 gross bps/trade, 240m (trades) |
|---|---|---|---:|---|---|---|---:|
| X8b s1 | `20260927T025418Z` | ✅ 23 cols; twelve `Archive flow … account_shift_min=5` and twelve `Archive OI … shift_min=5` lines, sha8 83c85bd7; X0's `Split` line; `ALIGN_AGE_FIX=0`; no flow column CONSTANT; git `95ff091` (predates the `OI join:` line — the join at the open is the only one that clone has, as X8′) | 31 | 0.5267 | 13 / 0.5318 | ep 11 (0.5532) | +15.37 (964) |
| X8b s2 | `20260927T092253Z` | ✅ same; git `7172256`, `OI join: OI_JOIN_AT_CLOSE=0` | 37 | 0.5228 | 21 / 0.5278 | ep 17 (0.5543) | +24.37 (939) |
| X8b s3 | `20260927T153146Z` | ✅ same; git `c5c3168`, `OI join: OI_JOIN_AT_CLOSE=0` | 41 | 0.5362 | 15 / 0.5341 | ep 21 (0.5557) | +10.76 (1,200) |

- **Primary — the fallback fires (s1's plateau is 13 epochs, under 15), so both families are
  read on the all-epoch mean:** X8b **0.5286** (between-seed sd 0.0069) vs X8′ **0.5214**
  (0.5184 / 0.5208 / 0.5249, sd 0.0033). Contrast **+0.0072**: inside (−0.008, +0.008) →
  **FLAT**. Every X8b seed is above X8′'s family mean. On plateau means (the primary statistic
  when no plateau is short): 0.5312 vs 0.5306, **+0.0006** — FLAT by a wider margin; the
  verdict does not depend on which reading is taken. §0.3's caveat applies to the fallback: the
  plateaus end at different epochs (13 / 22 / 15 vs 19 / 26 / 21), so the all-epoch means
  average different mixes of plateau and degraded epochs; it is quoted because the registration
  named it, not because it is the better number.
- **Secondary — it earns what X8′ earns:** pooled cov-0.02 gross **+16.3 bps over 3,103 trades**
  (X8′ +17.3 over 3,114; X0 +10.9 over 3,231); per seed +15.4 / +24.4 / +10.8, net at 14 bps
  +1.4 / +10.4 / −3.2; dir_acc at cov 0.02 0.555 / 0.582 / 0.589. At cov 0.05 gross +7.5 /
  +8.5 / +4.9 (X8′ +3.0 / +4.3 / +2.6; X8 +10.0 / +5.6 / +6.2) — texture, not a registered
  reading. Gross falls with coverage on every seed (§0.4).
- **Seed 3 is a different-looking run and the same answer.** Its softmax runs hot (mean
  confidence 0.745 over all bars against 0.533 / 0.522; ungated 3-class accuracy 0.411 against
  0.464 / 0.469), so its served cut lands at 0.9588, where the 60m head gates no bar (the
  `WARNING: at the SERVED gate` 60m-head variant that five banked fold logs also carry; the 240m
  head trades its 2%). Its selected epoch, 21, sits six epochs past its plateau's end in the
  degraded part of the run (`loss_va` 1.26 against the plateau's 1.05), and its LB series stayed
  ≈ 0.54 while val loss climbed to 1.35 — the ranking survived the overfit on this seed, which is
  why its all-epoch mean exceeds its plateau mean. Recorded; it changes no reading.
- **Norm flags, none a void.** `has_flow` is CONSTANT (1) on ten pairs — the long pairs and
  HYPE, whose archive flow covers their whole train window — the side effect the registration
  said to record; it spikes on one row on WLD and 1000PEPE (`DEGENERATE SPIKE`, max|z| 501 /
  524: their first train bar precedes their first archive flow row by one bar — HYPE's
  `has_funding_oi` mechanism in X8′). A mask is constant by construction, so §0.4's new-column
  clause (an information column with a few odd rows) does not fire. `ls_global`, `ls_top` and
  `taker_ratio` are in no CONSTANT list on any pair. `hl_range` standing exception; eight
  `heavy tail` lines per log; no `BROKEN SCALE`; no `Embargo:` line; SQLAlchemy pinned (trap 13).
- **The three clones differ only by the `OI_JOIN_AT_CLOSE` knob's code (default off), its test
  and the launcher passthrough** (`git diff 95ff091 c5c3168 -- ml/train`); s2 and s3 print
  `OI join: OI_JOIN_AT_CLOSE=0`, s1 predates the line. All three trained on the join at the
  open, as X8′ did — one convention on both arms, as registered.
- Eval dumps fetched (`eval_preds_20260927T{025418,092253,153146}Z.parquet`); logs
  `logs/X8b_s{1,2,3}.log`.

**What the read licenses:** nothing. FLAT → nothing served changes; the flow group is closed
as an M2 lever on measurement (§5: added external columns — X1's row — now with the
positioning ratios tested too). Not licensed: a fourth seed, the position-ratio variant, a
different staleness cap, or the ratios "on the folds".

#### X8c — the depth bands as a feature group. WRITTEN 2026-10-12, before any archive row was reduced or any run launched; PREREQUISITES RUN 2026-10-15: **VOID before any run — the identity on the live columns FAILED on all 20 pair-sides**

**RESULT, 2026-10-15: VOID — prerequisite 1 FAILED on every served-depth pair and side** (`logs/X8c_identity_20261015.log`; the archive re-fetched whole through 2026-10-14, `logs/X8c_archive_fetch_20261015.log`; the reduced parquet `output/archive/bookdepth_5m_fd02aab0.parquet`, 2,825,550 rows, stale drop 0.02–0.91 % per pair, `logs/X8c_reduce_20261015.log`, **not uploaded** — no launch is licensed). Overlap 2026-10-12 02:18 → 2026-10-14 23:59 UTC (the collector's rows run to 10-15 15:03; 8,296–8,307 matched rows per pair after the stale rule and the 20-bps reach mask; the 10-13 ban holes cost ~6 h of matches and change nothing below): **median relative difference 5.0–9.0 %** on every pair and side, p99 30–168 %, against the bar's 2 % / 10 %. No run was launched; nothing served changes.

**The reading (`logs/X8c_identity_diag_20261015.log`, descriptive, no bar): the two series are the same number, and the bar was set where no two clocks can meet it.** (i) The signed median ratio collector ÷ archive is **0.997–1.003** on every pair and side — L1's 1.000 again. (ii) The band's own change between the collector's *consecutive* rows, ~10 s apart, has a median of **5.3–9.3 %** (between the archive's 30 s rows, 6.9–12.5 %): a ±0.2 % band on these pairs moves more in ten seconds than the bar allows, so a nearest-row match within 15 s cannot reach a 2 % median whatever the two sources are. (iii) The archive's stamp sits **14–16 s after** the collector's receipt of the same book, on every pair (an offset scan of the archive clock over −30 … +30 s; at the best offset with a 5 s tolerance the median falls to 2.3–5.8 %): the archive samples its book earlier than it stamps it, which for a 5m-grid feature (last row at or before the bar) is a lag, never a look-ahead. (iv) The miss is flat across |Δt| buckets of the stamped match (0–2 s as bad as 10–15 s), as it must be when the stamp is 15 s off the book. L1 had already measured the same medians (3.7–7.1 %) with the stale rows in, and the stale rule drops under 1 % of rows; the registration's expectation that the rule would close the gap could not hold.

**What this licenses, by the registration: nothing.** X8c is void; the pair list is not trimmed and the bar is not moved for this registration. 🟡 **Decision for Vadim:** (a) the depth group stays closed under this void; or (b) **X8c′**, a new registration written before any further read, identical in every recipe term (the reduced parquet `fd02aab0` is reusable — the reduce does not read the check), whose identity bar measures the *series* rather than the clocks — e.g. the median ratio collector ÷ archive within [0.98, 1.02] on every pair and side, p99 of the relative difference under the archive's own 30 s self-change, and the ~15 s stamp lag recorded as a convention (X8's +5 min shift precedent). Recommended: (b) — the void is the rule working on a bar that was wrong on L1's own numbers, not a finding against the series. *Two harness defects fixed on the way, before any number was read:* `data/db.py` imported `sqlalchemy` at module top (the torch-free `ml_analysis` image has none) and `archivebook reduce` inserted a second `symbol` column; one test added (`tests/test_depth_features.py`, 6 green in `ml_trainer`).

**The question.** Does the order book's *resting depth near the mid* — the one book quantity whose
history reaches inside the training window — move the M2 score? Binance's public bookDepth
archive carries, every 30 s from 2024-05-16/17 (1000PEPE 2024-09-16, WLD 2024-12-04, HYPE
2025-05-30), the quantity resting within ±0.2 % … ±5 % of the mid on each side. BOOK_WAVE2_PLAN
§L1 measured it to be the same number the collector's ladder sums (median ratio 1.000 on every
reachable pair-band), and since **2026-10-12 02:17 UTC** the collector writes that number live
(`orderbook_snapshots.bid/ask_band_0_2 …`, 500-level poll, Vadim's option 2). This is the M2
freeze's reopening condition — "history inside the *training* window" — met for a book
quantity by the archive, as X8 met it for open interest; it is X8b's shape (an added group).

**Why one group and which columns — the list is the registration.** `FEATURE_GROUPS=legacy,depth`,
a new group `depth` of four columns appended after `flow` in `_GROUP_ORDER`, all from the
**±0.2 % band only** (the one computable live on ten pairs; see "served pairs" below):

| column | definition (per pair, on the 5m grid, from the last band row at or before the bar's open, `BOOK_MAX_AGE_MIN` cap) |
|---|---|
| `depth_imb_0_2` | (bid − ask) / (bid + ask) within ±0.2 % of the mid |
| `depth_imb_0_2_d1h` | `depth_imb_0_2` now minus 12 bars ago (zero when either is masked) |
| `depth_rel_0_2` | log(bid + ask) minus the trailing 288-bar median of the same (the pair's own day; zero until 288 bars exist) |
| `has_depth` | 1 where the band row is present, fresh, not stale (below) and the pair is a served-depth pair |

Nothing from ±1 % (seven live pairs only), nothing from the notional, no second window. One
change per run (§0.2); the control's recipe is otherwise untouched.

**Served pairs, fixed now from the deploy's own reach numbers.** A pair carries the group iff the
live ladder's deepest level sits at least **30 bps** from the mid at p50 (1.5× the band's width:
BOOK_WAVE2_PLAN status, 2026-10-12): all twelve **except BTC (7 bps) and ETH (20 bps)**. On BTC
and ETH the four columns are zero and `has_depth` is 0 **in training as well as in serving** —
the archive rows for those two pairs are discarded — so the model never learns a value serving
cannot supply. (A served-depth pair whose reach later falls under 20 bps on a row is masked on
that row by `reach_bps`.) Rows before 2024-05 (and before each listing) are zero with
`has_depth` 0, as `has_flow` was before 2022-12 on the top-trader ratio.

**The stale-row rule, fixed now.** L1 found the archive frozen for stretches (a DOGE ask band
stuck at one value for ninety minutes on 2026-09-03). A 30 s archive row is **stale** when either
side's six band values are all identical to that side's values on the previous row; stale rows
are dropped before the 5m reduction and the drop rate per pair is printed and recorded. The same
rule is applied to the collector's rows at serve time (consecutive snapshots with an identical
band side), so the two sources are cleaned alike. No other filter.

**Control: X8″**, banked and reused — the certified recipe, three full-window seeds
(`20261001T155917Z`, `20261002T053534Z`, `20261003T191545Z`; plateau means 0.5334 / 0.5363 /
0.5350, family **0.5349**; cov-0.02 gross **+21.4** over 2,558). Both arms carry `ARCHIVE_OI` with
`ARCHIVE_OI_SHIFT_MIN=5 OI_JOIN_AT_CLOSE=1`; `SPLIT_EMBARGO` and `ALIGN_AGE_FIX` stay **off** on
both (the control pairing, as X8b).

**Recipe = X8″ plus exactly one thing:** `FEATURE_GROUPS=legacy,depth` and
`ARCHIVE_DEPTH=gs://fluxtrader-train-artifacts/archive/bookdepth_5m_<sha8>.parquet`, the
reduced archive (one row per pair per 5m bar, the two ±0.2 % sums plus the stale flag), named by
its sha8 as X8's parquet is, copied to the training VM by the launcher like `ARCHIVE_OI`.

**Prerequisites, all before launch, none shaped by a result:**
1. 🔴 **The identity acceptance on the live columns.** Archive ±0.2 % band vs the collector's
   `bid/ask_band_0_2` over **2026-10-12 02:18 → 2026-10-13 23:59 UTC** (the archive's files for
   those days publish the next day), nearest row within 15 s, stale rows removed on both sides by
   the rule above, served-depth pairs only. **PASS = median relative difference < 2 % and p99
   < 10 % on every served pair and side** (L1's bar; wider than X8's 0.5 % / 2 % because the two
   clocks are up to 15 s apart on a band twenty bps wide). FAIL on any pair → X8c is **void
   before it runs** and the pair list may not be trimmed to make it pass.
2. The archive fetched whole (`m3 archivebook`, sha256-verified, 12 parquets at 30 s), reduced
   to the 5m grid by `m3 archivebook reduce` with the stale rule, sha8-named, uploaded with the
   `ARCHIVE_OI` script's pattern; the launcher forwards `ARCHIVE_DEPTH` (env key, recipe-drift
   line, copy block).
3. `db.load_depth_bands` (collector SQL + archive rows before the collector's first row, the
   X8 union), `features.depth_features` (the four columns, masks, served-pair list), group
   `depth` in `_GROUP_ORDER`, serve path unchanged in shape (`feature_cols` from meta,
   `n_features` 23); tests: the four columns on a made-up band series (imbalance, the 1h delta,
   the 288-bar relative depth, the masks on BTC/ETH, stale rows, the staleness cap), and the
   serve-side layout `LEGACY_FEATURE_COLS == FEATURE_COLS[:19]`.
4. Acceptance lines in every log: `Feature groups: legacy,depth -> 23 columns (…, has_funding_oi,
   depth_imb_0_2, depth_imb_0_2_d1h, depth_rel_0_2, has_depth)`; twelve `Archive OI:` lines
   (`sha8=83c85bd7, shift_min=5`); **ten** `Archive depth:` lines (one per served-depth pair,
   `sha8=<the reduced parquet's>`, with the stale drop rate) and two `Archive depth: … not a
   served-depth pair` lines for BTC and ETH; X8″'s `Split` line exactly
   (`train=3724724 val=931182 | val [2025-12-14 09:35 → 2026-09-09 20:05 UTC]`,
   `DUMP_MAX_AGE_MIN=100000` on the pinned snapshot); `OI join: OI_JOIN_AT_CLOSE=1`;
   `Align age: ALIGN_AGE_FIX=0`; none of the four depth columns in any CONSTANT list except
   `has_depth` on the pairs where it is constant 1 or 0 (recorded, not a void). A run missing any
   of these is void.

**The statistic, fallback, gate and secondary: X8's, unchanged.** Per run the plateau-restricted
mean of the per-epoch cov-0.05 Wilson-LB on the 240m head; per family the mean of three seeds.
Fallback: any plateau under 15 epochs → both families on the all-epoch mean, said so. **Gate:**
X8c − X8″ ≥ **+0.008** *and* every X8c seed above 0.5349 → **MOVED**; in (−0.008, +0.008), or
≥ +0.008 with a seed below → **FLAT**; ≤ −0.008 → **WORSE**. **Secondary:** pooled cov-0.02 gross
bps/trade on the 240m head against +21.4; MOVED more than 5 bps under it is MOVED-BUT-NOT-EARNING
and licenses nothing.

**What each outcome licenses.** MOVED → the fold certification under `ALLOW_RECIPE_DRIFT=1`
(X8-F's shape, twelve runs) before anything is served; nothing served changes on this read.
FLAT with plateaus ≥ 15 → a decision for Vadim (the group stays admissible on a different
band or window only by a new registration). FLAT with a short plateau, or WORSE → the depth
group is closed as an M2 lever and §5's added-columns row carries it. 🔴 Not licensed by any
outcome: a fourth seed, the ±1 % band, a different reach threshold, a different stale rule, a
trimmed pair list, or re-reading on the folds.

**Recorded expectation: FLAT.** Every added group so far read WORSE (X1, five external
columns) or FLAT (X8b, four ratios); only a *filled* existing column ever moved (X8). The one
thing in this group's favour is that it is the first added column whose history reaches 2024
*and* whose live value the collector now supplies; the one thing against it is B3's O5 reading
that the book block carried under its uniform share of a tree model's gain. A MOVED here would
be the surprising reading and goes straight to the folds.

**Commands.**
```sh
# prerequisites 1–2 (laptop, ml_analysis; after the 2026-10-13 archive file publishes, i.e. on 2026-10-14)
./scripts/m3.sh -m m3 archivebook                                   # whole history, 12 parquets (running 2026-10-12)
./scripts/m3.sh -m m3 archivebook reduce 2>&1 | tee logs/X8c_reduce_$(date +%Y%m%d).log   # stale rule + 5m grid, sha8-named
./scripts/archive_depth_check.sh 2>&1 | tee logs/X8c_identity_$(date +%Y%m%d).log          # prerequisite 1, exit 2 = void
./scripts/fetch_archive_depth.sh                                    # upload; prints ARCHIVE_DEPTH=gs://…
# the three runs, strictly serial, X8″'s recipe plus the group
export CANDLE_INTERVAL=5m PAIR_EMBED_DIM=8 EARLY_STOP_PATIENCE=20
export TRAIN_HORIZONS=60,240,1440 TRAIN_PRIMARY=240
export TRAIN_PAIRS=BTCUSDT,ETHUSDT,SOLUSDT,DOGEUSDT,WLDUSDT,HYPEUSDT,ZECUSDT,1000PEPEUSDT,ADAUSDT,AVAXUSDT,LINKUSDT,XRPUSDT
export DUMP_MAX_AGE_MIN=100000
export ARCHIVE_OI=gs://fluxtrader-train-artifacts/archive/metrics_um_5m_83c85bd7.parquet
export ARCHIVE_OI_SHIFT_MIN=5 OI_JOIN_AT_CLOSE=1
export ARCHIVE_DEPTH=gs://fluxtrader-train-artifacts/archive/bookdepth_5m_<sha8>.parquet
unset VAL_OFFSET VAL_FRACTION TRAIN_FRACTION ALLOW_RECIPE_DRIFT SPLIT_EMBARGO ALIGN_AGE_FIX   # not a fold
FEATURE_GROUPS=legacy,depth SEED=1 ./scripts/gcp_train.sh --gpu 60 384   # then SEED=2, SEED=3 after DONE
./scripts/gcp_logs.sh <run_id> > logs/X8c_s1.log                          # never --save
```
Go/no-go on the launcher's own lines: `recipe differs from the incumbent (T1) in:` lists exactly
`FEATURE_GROUPS: incumbent='legacy' this run='legacy,depth'`, the `ARCHIVE_OI` and
`ARCHIVE_OI_SHIFT_MIN` and `OI_JOIN_AT_CLOSE` items, and `ARCHIVE_DEPTH: … bookdepth_5m_<sha8>`;
no `fold drift accepted` line. Cost: ≈ $1.5 and ~2.5 h a run, ≈ $4.5 and ~8 h serial.

**Built 2026-10-12 (commit `fa98395`), two facts found while building, neither shaped by a result:**
(1) `depth_rel_0_2`'s one-day median takes a bar once **144** of the trailing 288 bars carry the
band (`DEPTH_REL_MIN_PERIODS`), so a half-day gap does not zero the column for a whole day; the
registration's "zero until the day exists" is read as "until half a day of it exists". (2) The
archive's per-pair files show 2 missing days a pair over the fetch (counted, printed) and 26–37
gaps over five minutes a pair; those bars carry `has_depth` 0 by the staleness cap, nothing is
interpolated.

**Needed from Vadim: nothing** — asked for 2026-10-12 ("why wait"); the only calendar item is
prerequisite 1's two days of overlap, read on 2026-10-14.

#### X8c′ — the depth bands as a feature group, re-registered on a series-shaped identity bar. WRITTEN 2026-10-15 on Vadim's "X8c′", before the new bar was run, after X8c's diagnostic above was read; PREREQUISITES DONE 2026-10-15: **identity PASS on all 20 pair-sides, parquet uploaded**; RUN 2026-10-15→16 (three seeds, after one failed launch), READ 2026-10-17: **VOID — all four depth columns CONSTANT in the train window on every pair; the archive's ±0.2 % band begins 2026-01-15, after the training window ends**

**RESULT, read 2026-10-17 (`logs/X8cp_s{1,2,3}.log`, runs `20261015T203951Z` / `20261016T042423Z` / `20261016T151318Z`, git `9f6eea7`, md5 distinct, `knob SEED=1/2/3`, DONE at 25 / 28 / 41 epochs): VOID by acceptance line 4.** Every other acceptance line holds (X8″'s `Split` line exactly; twelve `Archive OI:` lines `sha8=83c85bd7, shift_min=5`; `OI join: OI_JOIN_AT_CLOSE=1`; `Align age: ALIGN_AGE_FIX=0`; `Feature groups: legacy,depth -> 23 columns`; the one `Depth bands: … archive only` line; ten `Archive depth: … collector from — (0 rows, 0 stale dropped), sha8=fd02aab0` lines and two `not a served-depth pair` lines; `Pair embedding: ON dim=8`; no `BROKEN SCALE`). **The line that voids:** `train fit[<pair>]: 15/23 features are CONSTANT in the train window … Affected: …, depth_imb_0_2, depth_imb_0_2_d1h, depth_rel_0_2, has_depth` on all twelve pairs and `_global` (X8″: 11/19, the same list without the four). The normalizer forces a train-constant column to 0 everywhere (`NORM_DEGENERATE_MODE=zero`), so **the model saw zeros for the whole group in training and in val; the three runs are X8″'s recipe with four dead inputs and a fresh init draw, not a read of the depth group.**

**Cause, established from the archive itself, not from the runs** (`output/archive/bookdepth_5m_fd02aab0.parquet` and the raw per-pair parquets): **Binance's bookDepth archive carries the ±0.2 % band only from 2026-01-15 07:04 UTC, on all twelve pairs alike** (the raw files' `d_bid_0.2` / `d_ask_0.2` are NaN on 100 % of 2024 and 2025 rows, 95.4 % present in 2026); the ±1 … ±5 % bands run from 2024-05-16. Per served pair 75,407–77,594 rows carry the band, **0 before the split (2025-12-14 09:35 UTC) and all of them in the val window**. The registration's premise ("the first added column whose history reaches 2024") was true of the archive's files and false of the band chosen from them; nothing in the pipeline checked a band's own first date — the reduce printed rows and first/last per pair for the file, the identity bar measured the 2026-10 overlap where the band exists, the loader's `Archive depth:` line counts file rows. `depth_features` is correct (reproduced on the real SOL rows: a 2024 grid gives all-zero columns because the band is NaN there, `has_depth` 0 by the rule). **Harness fix, 2026-10-17:** `m3 archivebook reduce` now prints, per pair and band, the rows carrying it, the share and the first row; the X8c′ reduce log predates this and is not re-run.

**What the read licenses: nothing.** The gate was not read (a void run's numbers are not the group's). **Descriptive and unregistered, recorded because it is a free fact about the promoted recipe:** since the four columns were inert, the three runs are a second three-seed draw of X8″'s recipe (same data, same split, same 19 live inputs, a different init stream from the 23-wide first layer). Plateau means 0.5276 / 0.5299 / 0.5311, family **0.5295** (plateaus 22 / 19 / 27, all ≥ 15) against X8″'s 0.5334 / 0.5363 / 0.5350 (0.5349) and X0's 0.5258; cov-0.02 gross on the 240m head +18.29 / +11.29 / +7.88 bps over 1,009 / 1,031 / 968 trades against X8″'s +19.15 / +20.66 / +24.86. The six-run mean of the recipe is 0.5322, +0.0064 over X0 — under the +0.008 bar X8″ cleared by 0.001 on three seeds. This is an observation on seed noise (the between-family gap 0.0054 is 2σ on the registered SE), not a re-read of X8″ and not a verdict on the fifth start; §0 forbids re-reading a banked verdict without a registration. 🟡 **Decision for Vadim (two, independent):**
- **(D1) the depth group.** (a) Close it: the ±0.2 % band has nine months of history, all after the split, and no training window the registration allows can see it. (b) **X8c″ — the ±1 % band** (recommended if the group is to be read at all): history from 2024-05-16 (nineteen months inside the train window), the collector writes `bid/ask_band_1` live, served pairs by the same 1.5× reach rule at 150 bps = **seven** (XRP 355, LINK 407, SOL 447, AVAX 482, DOGE 576, WLD 914, ADA 2003; 1000PEPE 135, HYPE 62, ZEC 43, ETH 20, BTC 7 masked) — the registration's own "seven live pairs" count. Needs, before any run: a new registration (columns `depth_imb_1`, `depth_imb_1_d1h`, `depth_rel_1`, `has_depth`), the identity check parameterised by band (`archivebook check` is hard-wired to `0_2`) and re-run on band 1 over the 10-12 → now overlap, the same stale rule, X8″ as control, X8's statistic and gate, expectation FLAT. ≈ $4.5 and 8 h GPU plus a CPU afternoon. (c) Park the ±0.2 % band until it has a training history (not before 2027).
- **(D2) the X8″ replicate observation.** (a) Record only (this paragraph). (b) Register a read of X8″'s recipe on six seeds against X0 — three more X8″ seeds (≈ $4.5, 8 h) under X8's statistic — before the fifth start's forward read is interpreted; nothing served changes either way. Recommended: (a) now, (b) only if the forward clock's first 100 trades read against X8″'s val numbers rather than with them.

**Launch 1 (`20261015T161402Z`), 2026-10-15 16:14 → 16:41 UTC: FAILED before training, nothing read; not a seed.** The restored snapshot is the registered pinned one (`DUMP_MAX_AGE_MIN=100000` → `20260913T050118Z`, X8″'s `Split` line), and it predates migration `20261012000001` (the band columns, deployed 2026-10-12): `load_depth_bands`' collector SQL named `bid_band_0_2` on a table without it (`UndefinedColumn`, first served pair SOL, after the BTC/ETH `not a served-depth pair` lines). A harness defect of the same class as X8c's two: prerequisite 3 wrote "collector SQL + archive rows before the collector's first row" assuming the restored DB carries the columns, which the pinned snapshot never can — and on that snapshot the collector's contribution is empty anyway (its rows begin 2026-10-12, the snapshot ends 2026-09-13), so the archive supplies every band row. **Fix (code, not the dump — refreshing the dump would change the `Split` line and void the run by acceptance line 4):** `db.orderbook_has_depth_bands()` checks `information_schema` once; without the columns the collector part is empty and the line `Depth bands: orderbook_snapshots has no band columns in this snapshot (before migration 20261012000001) — collector rows 0, archive only` is printed once; with them (the live DB, the serve path) nothing changes. One test added (`test_snapshot_without_band_columns_is_archive_only`: the schema check once per process, no band SQL, archive-only rows with unbounded reach; 8 green in `ml_trainer`). **Acceptance line 4 gains, on this snapshot, that one `Depth bands:` line and ten `Archive depth:` lines reading `collector from — (0 rows, 0 stale dropped), sha8=fd02aab0`** — a run whose `Archive depth:` lines show collector rows is on a different snapshot and void. Cost of the failed launch ≈ $0.3 (27 min, no GPU epoch). **Relaunch: the identical block, SEED=1, then 2, 3; `git pull` is implicit (the launcher clones `main`).**

**RESULT, prerequisite 1′, read 2026-10-15 after the registration and the code were committed (`1c01e05`, `29c007b`): PASS on every served-depth pair and side** (`logs/X8cp_identity_20261015.log`; overlap 2026-10-12 02:19 → 10-15 16:04 UTC on the collector, archive files through 10-14; n 6,767–6,836 matched rows per pair at δ*). δ* = −14 s on seven pairs and −16 s on three (1000PEPE, SOL, WLD) — one archive convention. Centre 1.000–1.002 everywhere. Median D **2.25–6.30 %** against median S **5.33–9.66 %**: the two sources differ by less than half of what the band does in ten seconds. **The unread quantity, the tail: p99 D 24–124 % against p99 S 33–165 % — under S's own p99 on every pair and side without using the 1.5× margin**; the archive carries no excursion the collector does not (one WLD ask row at max D 189× is a single archive row against a near-empty collector band, inside the bar). Recorded for the feature's reader: the band's own p99 ten-second change is 33–165 %, i.e. the ±0.2 % band is a spiky quantity even on the clean collector series; `depth_rel_0_2` is a log level against a one-day median and `depth_imb_0_2` a ratio, both bounded, which is why the group was registered on those forms and not on the raw sums. **Prerequisite 2 done:** `gs://fluxtrader-train-artifacts/archive/bookdepth_5m_fd02aab0.parquet` (194,561,653 bytes, sha256 `fd02aab0ba210504…`). Prerequisites 3–4 as built 2026-10-12. **Launch block handed to Vadim 2026-10-15** (the Commands below, `ARCHIVE_DEPTH` filled in). Claude then: fetch each log with `gcp_logs.sh` (never `--save`), verify the acceptance lines of prerequisite 4, read the gate against X8″.

**Identical to X8c, by reference:** the question, the group and its four columns, the served-pair
list (ten; BTC and ETH masked in training and in serving), the stale-row rule, the control X8″,
the recipe (X8″ plus `FEATURE_GROUPS=legacy,depth` and `ARCHIVE_DEPTH`), prerequisites 2–4, the
statistic, the fallback, the gate, the secondary, what each outcome licenses, and the recorded
expectation **FLAT**. The reduced parquet is the one X8c made, `bookdepth_5m_fd02aab0.parquet`
(2,825,550 rows; the reduce does not read the identity). **The only change is prerequisite 1's
bar.**

**Why the bar changes, and what was already known when this was written.** X8c's bar (median
|Δ|/c < 2 %, p99 < 10 % on the nearest row within 15 s) compared two clocks, not two series: the
±0.2 % band on these pairs moves **5.3–9.3 %** (median) between the collector's own rows ten
seconds apart, and the archive stamps its rows **14–16 s after** the book they describe
(`logs/X8c_identity_diag_20261015.log`). The same diagnostic showed the centre ratio collector ÷
archive at **0.997–1.003** and the median |Δ|/c at the best clock offset with a 5 s tolerance at
**2.3–5.8 %**. Those numbers are known and the bars below are written knowing them. What is **not**
known is the tail of the difference at the best offset against the band's own tail — the one
quantity this registration actually reads. The bar is written so that a *definitional*
difference fails it (another reference price, notional for quantity, a truncated sum, a frozen
or interpolated source) while two samplings of one series pass it.

**Prerequisite 1′ — the identity, series-shaped. Fixed now.** Per served-depth pair and side,
over the overlap of the collector's live band rows (since 2026-10-12 02:18 UTC) with the
archive's files, stale rows dropped on both sides by the registered rule, collector rows masked
where either side's reach is under 20 bps or the band is not positive:

* *Clock offset.* The archive's stamp is shifted by δ ∈ {−30, −28, …, +30} s and matched to the
  nearest collector row within 5 s; δ* is the shift that minimises the median |a − c| / c on the
  bid side. δ* is recorded per pair (descriptive; its agreement across pairs is reported, not
  gated).
* **D**, the cross-source difference: |a − c| / c on the matched rows at δ*, per side. **S**, the
  series' own change: |c(t′) − c(t)| / c(t) over the collector's consecutive rows with
  5 ≤ t′ − t ≤ 15 s, same pair, same side, same window.
* **Bars, all three on every pair and side: (1) centre — the median of c ÷ a at δ* within
  [0.98, 1.02]; (2) spread — median(D) ≤ median(S); (3) tail — p99(D) ≤ 1.5 × p99(S); and
  n(D) ≥ 2,000.** (2) and (3) say: the two sources differ by no more than the band itself moves in
  ten seconds, with a half-again margin on the tail for the ±5 s tolerance and the archive's
  sampling phase. PASS on all → the launch. 🔴 **FAIL on any pair-side → X8c′ is void before it
  runs; the pair list is not trimmed and no further bar is written.**
* Command: `./scripts/archive_depth_check.sh --series` (the same VM export; `m3 archivebook check
  --series`), log `logs/X8cp_identity_<date>.log`, exit 2 on FAIL.

**Expectation for prerequisite 1′, recorded now:** PASS on (1) and (2) by the numbers already
read; (3) unknown — the stamped-match p99 was 30–168 %, and whether that collapses at δ* or is a
property of the band's own tail (S's p99) is what the read tells. A FAIL on (3) alone would say
the archive carries excursions the collector does not, and closes the group as X8c's void did.

**The 15 s stamp lag, as a convention.** An archive row stamped T describes the book at ≈ T − 15 s.
The loader takes, for each 5m bar, the last row at or before the bar's open, so the archive's
value for a bar is the book ≈ 15 s before the stamp the loader sees — a lag, never a look-ahead;
the collector's live rows carry no such lag. The training/serving asymmetry is at most 15 s of
signal age on a 1 h delta and a one-day relative level. Recorded, not corrected (X8's +5 min
shift precedent: a convention is recorded, not tuned).

**Commands.** X8c's, with `ARCHIVE_DEPTH=gs://fluxtrader-train-artifacts/archive/bookdepth_5m_fd02aab0.parquet`,
the logs named `X8cp_s{1,2,3}.log`, and the ten `Archive depth:` acceptance lines naming
`sha8=fd02aab0`. **Needed from Vadim:** the three serial GPU launches once prerequisite 1′ has
passed and the parquet is uploaded — Claude hands the block then.

#### X8″-6 — X8″'s recipe on three more seeds: the six-seed read against X0. WRITTEN 2026-10-17 on Vadim's "D2 - b", before any of the three ran, after X8c′'s void trio was read descriptively; RUN 2026-10-17, READ 2026-10-19: **MOVED ON THREE, NOT ON SIX** (six-seed −0.0012 over X0 on the registered fallback, +0.0065 on plateau means — under the +0.008 bar either way; recorded as FLAT on six)

**RESULT, read 2026-10-19 after the third DONE (`logs/X8pp_s{4,5,6}.log`, runs `20261017T052315Z` / `20261017T120245Z` / `20261017T180148Z`, git `9f6f2b7` on all three — after the registration's `0e0e557`; DONE at 42 / 33 / 25 epochs): MOVED ON THREE, NOT ON SIX.** The recorded expectation (NOT ON SIX) held.

- **Acceptance, each log by its own lines, ✅ on all three:** `knob SEED=4/5/6`; `knob ARCHIVE_OI_SHIFT_MIN=5`, `knob OI_JOIN_AT_CLOSE=1`; X0's `Split` line exactly (`train=3724724 val=931182 | val [2025-12-14 09:35 → 2026-09-09 20:05 UTC]`); 24 `Archive OI: … sha8=83c85bd7, shift_min=5` lines (twelve by train, twelve by eval); `OI join: OI_JOIN_AT_CLOSE=1`; `Align age: ALIGN_AGE_FIX=0`; no `Embargo:`, no `Depth bands:` / `Archive depth:`; `Feature groups: legacy -> 19 columns`; CONSTANT lists 11/19 (WLD and `_global` 10/19) without `oi` / `oi_chg`; `Pair embedding: ON dim=8`; no `BROKEN SCALE`, no `WARNING: at the SERVED gate`; three distinct checkpoints pushed (`m2_multi_<run>_9f6f2b77.pt`). The launcher's `recipe differs from the incumbent` go/no-go prints to the launching terminal, not into the fetched log (as for X8″) — Vadim's launches, not re-checked here.

| run | run id | epochs | all-epoch mean LB | plateau n / mean | selected | cov 0.02 gross bps/trade, 240m (trades) |
|---|---|---:|---|---|---|---:|
| X8″-6 s4 | `20261017T052315Z` | 42 | 0.5161 | 23 / 0.5303 | ep 22 (0.5580) | +19.93 (913) |
| X8″-6 s5 | `20261017T120245Z` | 33 | 0.5289 | 21 / 0.5339 | ep 13 (0.5580) | +16.89 (937) |
| X8″-6 s6 | `20261017T180148Z` | 25 | 0.5212 | **13** / 0.5252 | ep 5 (0.5457) | +5.44 (957) |

- **The registered fallback fires** — s6's plateau is 13 epochs, under 15 — so all six and X0 are read on the all-epoch mean: six-seed family **0.5242** (0.5259 / 0.5276 / 0.5254 / 0.5161 / 0.5289 / 0.5212; between-seed sd 0.0047) against X0's **0.5254** (0.5247 / 0.5248 / 0.5266): contrast **−0.0012**, four of six above X0's mean (s3 sits on it to four decimals) → **NOT ON SIX**.
- **The plateau reading beside it**, so the verdict is seen not to hang on the fallback: six-seed plateau family **0.5323** (sd 0.0040) against X0's 0.5258: contrast **+0.0065** — 2.8 SE from zero on the registered 0.0023, but under the +0.008 bar; five of six above X0 → NOT ON SIX by this reading too. The new three alone average 0.5298, between X8″'s 0.5349 and X8c′'s void trio's 0.5295, as the registration's prompt said they might.
- **Descriptive, as registered:** the nine-run plateau mean with X8c′'s void trio 0.5314 (sd 0.0036). The between-seed sd of the six is 0.0040 against the 0.0015 X8″'s three showed — the three-seed spread under-stated the family's noise, which is why +0.0091 read as 3.5σ.
- **Secondary:** pooled cov-0.02 gross on the 240m head over the six **+17.5 bps on 5,365 trades** (X8″'s three +21.4 on 2,558; the new three +14.0 on 2,807; X0 +10.9); net +5.7 at the measured 11.8-bps round trip, +3.5 at 14. s6 is the weakest seed on both readings (+5.4 gross; plateau 13, selected epoch 5 — §0.3's "not comparable" shape).

**What this licenses, as registered, and nothing more.** Nothing served changes; the fifth start is **not** stopped by this read — stopping or replacing X8″ s3 is a forward-ledger decision (M3_5 §4.3 reading #1, 2026-10-19), not this read's. Wherever the forward ledger is set against X8″'s val numbers, the six-seed family's **0.5323 plateau LB (0.5242 all-epoch) and +17.5 cov-0.02 gross bps replace 0.5349 / +21.4** — noted in M3_5 §4.3 the same day. X8″'s MOVED entry above is annotated, not rewritten. **Proposed for WALKFORWARD §10.4, Vadim decides (not in force):** a promotion read whose margin over the bar is under one SE needs six seeds before promotion — X8″'s margin was 0.001 on an SE of 0.0026. Not licensed and not done: choosing which seeds count, a seventh seed, a six-seed X0 (asymmetric, said so — a separate registration if wanted), a new served checkpoint on P&L.

**Question.** Does X8″'s MOVED (+0.0091 over X0 on three seeds, 0.001 over the +0.008 bar) survive three more seeds of the same recipe? The prompt is X8c′'s void trio — the recipe with four inert inputs and a fresh init stream — at 0.5276 / 0.5299 / 0.5311 (family 0.5295) against X8″'s 0.5334 / 0.5363 / 0.5350; if seeds 4–6 read like that trio the recipe's six-seed mean is ≈ 0.532, +0.006 over X0 and under the bar. **Recorded expectation: NOT ON SIX** (the replicate is the only evidence and it points down).

**Recipe: X8″'s exactly** — WALKFORWARD §10's block (`FEATURE_GROUPS=legacy`, the pinned snapshot, `ARCHIVE_OI` + `ARCHIVE_OI_SHIFT_MIN=5 OI_JOIN_AT_CLOSE=1`, no fold variables), `SEED=4`, `5`, `6`, strictly serial; logs `logs/X8pp_s{4,5,6}.log`. Git at or after this registration's commit. No other knob.

**Statistic: X8's**, per run the plateau-restricted mean of the per-epoch cov-0.05 Wilson-LB on the 240m head (plateau = `loss_va` within 0.02 of the run's minimum; §0.3's awk). **Fallback:** any plateau under 15 epochs among the SIX → all six and X0 on the all-epoch mean, said so. **The read:** the six-seed family mean (X8″ s1–s3 + s4–s6) − X0's three-seed family mean (0.5258); SE ≈ 0.0032 · √(1/6 + 1/3) = 0.0023. **Verdicts, fixed now:** ≥ +0.008 **and** at least five of the six seeds above X0's family mean → **MOVED STANDS**; anything else → **MOVED ON THREE, NOT ON SIX** (recorded as FLAT on six). Descriptive beside, not a verdict: the nine-run mean with X8c′'s void trio, and the between-seed sd of the six.

**What each verdict licenses.** STANDS → nothing served changes; the six-seed mean is X8c″'s control (below) and the forward read's val expectation. NOT ON SIX → the fifth start is **not** stopped by this read (the forward test is its own registered read, WALKFORWARD §10.4; stopping or replacing it is Vadim's decision, taken with the forward ledger, not here); wherever the forward ledger is interpreted against X8″'s val numbers (M3_5 §4.3, the ledger script's expectation lines) the six-seed mean replaces the three-seed one, said so in the record; and a rule is **proposed** for §10.4, decided by Vadim: a promotion read whose margin over the bar is under one SE needs six seeds before promotion. X8″'s MOVED entry above is annotated, not rewritten. 🔴 **Not licensed:** choosing which seeds count, a seventh seed, re-reading X0 on more seeds (X0 stays three — asymmetric, said so; a six-seed X0 is a separate registration), choosing a new served checkpoint from the six on P&L.

**Acceptance per log:** X8″'s lines (§10.8 / X8″ above): X0's `Split` line exactly; `knob SEED=4/5/6`; `knob ARCHIVE_OI_SHIFT_MIN=5`, `knob OI_JOIN_AT_CLOSE=1`; twelve `Archive OI: … sha8=83c85bd7, shift_min=5`; `OI join: OI_JOIN_AT_CLOSE=1`; `Align age: ALIGN_AGE_FIX=0`; no `Embargo:`; `Feature groups: legacy -> 19 columns`; no `Depth bands:` / `Archive depth:` line; `oi` / `oi_chg` in no CONSTANT list (11/19, WLD and `_global` 10/19); `Pair embedding: ON dim=8`; md5 distinct; `recipe differs from the incumbent (T1) in:` exactly the three `ARCHIVE_OI` / `ARCHIVE_OI_SHIFT_MIN` / `OI_JOIN_AT_CLOSE` items, no `fold drift accepted`. A run missing any is void and re-run on the same seed.

**Commands** (WALKFORWARD §10's block; ≈ $1.5 and ~2.5 h a run, ≈ $4.5 and ~8 h serial):
```sh
export CANDLE_INTERVAL=5m PAIR_EMBED_DIM=8 EARLY_STOP_PATIENCE=20
export TRAIN_HORIZONS=60,240,1440 TRAIN_PRIMARY=240
export TRAIN_PAIRS=BTCUSDT,ETHUSDT,SOLUSDT,DOGEUSDT,WLDUSDT,HYPEUSDT,ZECUSDT,1000PEPEUSDT,ADAUSDT,AVAXUSDT,LINKUSDT,XRPUSDT
export DUMP_MAX_AGE_MIN=100000                      # the pinned 20260913T050118Z snapshot — same as X0, X8″
export ARCHIVE_OI=gs://fluxtrader-train-artifacts/archive/metrics_um_5m_83c85bd7.parquet
export ARCHIVE_OI_SHIFT_MIN=5 OI_JOIN_AT_CLOSE=1
unset VAL_OFFSET VAL_FRACTION TRAIN_FRACTION ALLOW_RECIPE_DRIFT SPLIT_EMBARGO ALIGN_AGE_FIX ARCHIVE_DEPTH   # not a fold; no depth
FEATURE_GROUPS=legacy SEED=4 ./scripts/gcp_train.sh --gpu 60 384   # X8″-6 s4; then SEED=5, SEED=6 after each DONE
./scripts/gcp_logs.sh <run_id> > logs/X8pp_s4.log                   # X8pp_s5, X8pp_s6 — never --save
```

**Needed from Vadim:** the three serial launches, **before X8c″'s** (so X8c″'s control is read first). Claude: fetch each log, acceptance lines, the read after the third.

#### X8c″ — the depth bands as a feature group, on the ±1 % band. WRITTEN 2026-10-17 on Vadim's "D1 - b", after X8c′ read VOID, before the ±1 % identity was run and before any number was read; PREREQUISITES DONE 2026-10-17: **identity PASS on all 14 pair-sides — READY FOR VADIM'S LAUNCH, after X8″-6**; RUN 2026-10-18, READ 2026-10-19: **WORSE** (−0.017 against X8″'s six-seed family on plateau means, −0.012 on the all-epoch reading, every seed below the control's weakest; cov-0.02 gross +5.2 vs +17.5) — **the depth-band group is closed (§5)**

**RESULT, read 2026-10-19 after the third DONE (`logs/X8cpp_s{1,2,3}.log`, runs `20261018T024451Z` / `20261018T093341Z` / `20261018T173722Z`, git `9f6f2b7`, `knob SEED=1/2/3`, DONE at 28 / 26 / 51 epochs): WORSE.** The recorded expectation was FLAT; the read is one step worse.

- **Acceptance line 4 on all three, ✅:** `Feature groups: legacy,depth1 -> 23 columns (…, has_funding_oi, depth_imb_1, depth_imb_1_d1h, depth_rel_1, has_depth_1)`; the `Depth bands: orderbook_snapshots has no band columns in this snapshot (before migration 20261012000001) — collector rows 0, archive only` line by train and by eval; **14** `Archive depth: … sha8=fd02aab0` lines (seven served pairs × train and eval) and **10** `not a served-depth pair (band 1)` lines (five × two); 24 `Archive OI: … sha8=83c85bd7, shift_min=5`; X8″'s `Split` line exactly; `OI join: OI_JOIN_AT_CLOSE=1`; `Align age: ALIGN_AGE_FIX=0`; **none of the four `depth1` columns in any served pair's CONSTANT list** (SOL, DOGE, ADA, AVAX, LINK, XRP 11/23 and WLD 10/23 — X8″'s lists plus nothing; BTC, ETH, ZEC, HYPE, 1000PEPE 15/23 = the four masked columns, recorded; `_global` 10/23); `Pair embedding: ON dim=8`. X8c′'s void line is cleared: this time the model saw the band. One flag, not a void: s3's eval prints the 60m-head `WARNING: at the SERVED gate 0.9842` — the variant X8b's read recorded as carried by banked fold logs; what it says here is that s3's selected epoch (31 of 51) puts its top 2 % above 0.98 confidence, a collapsed scale of its own.

| run | run id | epochs | all-epoch mean LB | plateau n / mean | selected | cov 0.02 gross bps/trade, 240m (trades) |
|---|---|---:|---|---|---|---:|
| X8c″ s1 | `20261018T024451Z` | 28 | 0.5005 | 16 / 0.5102 | ep 8 (0.5328) | +1.09 (735) |
| X8c″ s2 | `20261018T093341Z` | 26 | 0.5127 | 15 / 0.5198 | ep 6 (0.5416) | +8.72 (527) |
| X8c″ s3 | `20261018T173722Z` | 51 | 0.5233 | 18 / 0.5150 | ep 31 (0.5444) | +6.25 (1,123) |

- **Primary.** Plateaus 16 / 15 / 18 — none under 15 on this side; the control (X8″-6, read first) fired its own fallback on s6, so both readings are given and agree. Plateau means: family **0.5150** against X8″₆'s **0.5323**: contrast **−0.0173** (7.5 SE on the registered 0.0023), every X8c″ seed below the control's mean and below its weakest seed (0.5252) → **WORSE**. All-epoch means: 0.5122 against 0.5242, **−0.0120** → WORSE. Against X8″'s three-seed family, the registration's stand-in control, −0.0199. No reading puts the contrast inside ±0.008.
- **Secondary:** pooled cov-0.02 gross on the 240m head **+5.2 bps on 2,385 trades** against X8″₆'s +17.5 (X8″'s +21.4; X0's +10.9) — not earning either.
- **Texture:** plateaus of 15–18 epochs against the control's 21–26 — the added-column memorisation signature (§0.3; X1, X2, R1 had the same shape, shorter), with s3 running 33 epochs past its plateau and its all-epoch mean above its plateau mean (the late epochs scored a higher LB on a collapsing confidence scale). The ±1 % band's imbalance, its one-hour change and the relative depth on seven pairs, with nineteen months of training history, made the model worse, not merely no better.

**What this licenses (X8c′'s terms by reference): WORSE → the depth-band group is closed** (§5 row, 2026-10-19). Nothing served changes. Not licensed: another band, another window, a subset of the columns, a re-run — each is a new registration under the M2 freeze's reopening clause, and the book-derived groups now read depth ±0.2 % VOID (no history), depth ±1 % WORSE, flow FLAT beside the open-interest MOVED-on-three. X8c′'s D1 (c) — the ±0.2 % band parked until it has a training history (not before 2027) — stands as a note, not a plan.

**RESULT, prerequisite 1′ on band 1, read 2026-10-17 after the registration and the code were committed (`0e0e557`): PASS on every served pair and side** (`logs/X8cpp_identity_20261017.log`; collector overlap 2026-10-12 02:19 → 10-17 05:08 UTC, 458,602 rows, archive files through 10-14; n 6,767–6,828 matched rows per pair at δ*). δ* = −14 s on six pairs, −16 s on SOL — the same archive convention X8c′ found on the ±0.2 % band. Centre 1.000–1.001 everywhere. Median D **0.42–1.40 %** against median S **1.07–1.84 %**; p99 D **5.9–15.8 %** against p99 S **8.8–19.0 %** — under S's own p99 on all fourteen without the 1.5× margin. As expected of a deeper band, both the cross-source difference and the band's own ten-second change are about a quarter of the ±0.2 % band's (X8c′: medians 2.3–6.3 % vs 5.3–9.7 %). Max D 27–163 % on single rows, inside the bar. Prerequisites 2–3 as registered. **Launch block: the Commands above, after X8″-6's third DONE.**

**Identical to X8c′ by reference** — the question, the stale-row rule, the reduced parquet `fd02aab0` (unchanged: it carries all six bands), the statistic, the fallback, the gate size, the secondary, what each outcome licenses, the recorded expectation **FLAT** — **except five things, fixed now:**
1. **The band: ±1 % of the mid.** Binance's archive carries it from 2024-05-16 on SOL, DOGE, ADA, AVAX, LINK, XRP and from 2024-12-04 on WLD (100 % of the reduced rows per pair, measured 2026-10-17 on `fd02aab0`): nineteen and twelve months inside the train window, where the ±0.2 % band had none. The collector writes `bid/ask_band_1` live since 2026-10-12.
2. **The columns: `depth_imb_1`, `depth_imb_1_d1h`, `depth_rel_1`, `has_depth_1`** — the same four quantities on the new band; group **`depth1`**, appended after `depth` in the canonical layout (slots 38–41; `depth` keeps 34–37 so every banked checkpoint is served what it was trained on). `FEATURE_GROUPS=legacy,depth1`, 23 columns.
3. **The served pairs: seven** — by X8c's own 1.5× rule on the live reach (p50 ≥ 150 bps for a 100-bps band; BOOK_WAVE2_PLAN's numbers): XRP 355, LINK 407, SOL 447, AVAX 482, DOGE 576, WLD 914, ADA 2003. **Masked in training as in serving:** 1000PEPE (135), HYPE (62), ZEC (43), ETH (20), BTC (7). The row-level reach floor is the band's width, **100 bps**.
4. **The control: X8″-6's six-seed family** (above), read before this one. Contrast = X8c″ family mean (three seeds) − X8″₆ (six); SE ≈ 0.0023. **Gate:** ≥ +0.008 **and** every X8c″ seed above X8″₆'s mean → MOVED; in (−0.008, +0.008), or ≥ +0.008 with a seed below → FLAT; ≤ −0.008 → WORSE. Secondary: pooled cov-0.02 gross on the 240m head against X8″₆'s pooled. If X8″-6 is void or unread when X8c″ is read, the control is X8″'s three-seed family (0.5349, +21.4), said so.
5. **Acceptance line 4 (re-cut for the band):** `Feature groups: legacy,depth1 -> 23 columns (…, has_funding_oi, depth_imb_1, depth_imb_1_d1h, depth_rel_1, has_depth_1)`; twelve `Archive OI:` lines (`sha8=83c85bd7, shift_min=5`); one `Depth bands: orderbook_snapshots has no band columns in this snapshot … archive only` line; **seven** `Archive depth: <pair> N archive rows 2024-… -> 2026-10-14 23:59, collector from — (0 rows, 0 stale dropped), sha8=fd02aab0` lines and **five** `Archive depth: <pair> not a served-depth pair (band 1) — the four depth columns are 0` lines (BTC, ETH, ZEC, HYPE, 1000PEPE), each set printed by train and again by eval; X8″'s `Split` line exactly; `OI join: OI_JOIN_AT_CLOSE=1`; `Align age: ALIGN_AGE_FIX=0`; **none of the four `depth1` columns in the CONSTANT list of any served pair or of `_global`** (the X8c′ void line, now the first thing read; `has_depth_1` constant 0 on the five masked pairs is recorded, not a void); `Pair embedding: ON dim=8`. A run missing any is void.

**Prerequisites, before launch, none shaped by a result:** (1′) the identity on band 1, X8c′'s series-shaped bar unchanged (centre within 2 %, median D ≤ median S, p99 D ≤ 1.5 × p99 S, n ≥ 2,000), seven served pairs, both sides, over the 2026-10-12 → now collector overlap against the archive files through 10-14 — `./scripts/archive_depth_check.sh --series --band 1`, exit 2 = void before it runs; (2) `fd02aab0` as uploaded; (3) code — `features.DEPTH1_COLS` / `DEPTH1_SERVED_PAIRS` / `DEPTH_BANDS`, `depth_features(…, tag="1")`, group `depth1`, `archivebook check --band`, the wrapper's `--band`; tests: the band-1 columns on a made-up series, the ±0.2 % group zero on the same NaN rows, the 100-bps floor, the seven-pair set, the layout 34–37 / 38–41, the series bar on band 1 (9 green in `ml_trainer`, 2026-10-17, this commit).

**Commands** (X8c′'s with the group renamed; ≈ $4.5 and ~8 h serial, **after X8″-6's three**):
```sh
# prerequisite 1′ (laptop, ml_analysis; exit 2 = void)
./scripts/archive_depth_check.sh --series --band 1 2>&1 | tee logs/X8cpp_identity_$(date +%Y%m%d).log
# the three runs, strictly serial
export CANDLE_INTERVAL=5m PAIR_EMBED_DIM=8 EARLY_STOP_PATIENCE=20
export TRAIN_HORIZONS=60,240,1440 TRAIN_PRIMARY=240
export TRAIN_PAIRS=BTCUSDT,ETHUSDT,SOLUSDT,DOGEUSDT,WLDUSDT,HYPEUSDT,ZECUSDT,1000PEPEUSDT,ADAUSDT,AVAXUSDT,LINKUSDT,XRPUSDT
export DUMP_MAX_AGE_MIN=100000
export ARCHIVE_OI=gs://fluxtrader-train-artifacts/archive/metrics_um_5m_83c85bd7.parquet
export ARCHIVE_OI_SHIFT_MIN=5 OI_JOIN_AT_CLOSE=1
export ARCHIVE_DEPTH=gs://fluxtrader-train-artifacts/archive/bookdepth_5m_fd02aab0.parquet
unset VAL_OFFSET VAL_FRACTION TRAIN_FRACTION ALLOW_RECIPE_DRIFT SPLIT_EMBARGO ALIGN_AGE_FIX   # not a fold
FEATURE_GROUPS=legacy,depth1 SEED=1 ./scripts/gcp_train.sh --gpu 60 384   # then SEED=2, SEED=3 after each DONE
./scripts/gcp_logs.sh <run_id> > logs/X8cpp_s1.log                         # X8cpp_s2, X8cpp_s3 — never --save
```
Go/no-go on the launcher's lines: `FEATURE_GROUPS: incumbent='legacy' this run='legacy,depth1'`, the three `ARCHIVE_OI…` / `OI_JOIN_AT_CLOSE` items and `ARCHIVE_DEPTH: … bookdepth_5m_fd02aab0`; no `fold drift accepted`.

**Needed from Vadim:** the three serial launches once prerequisite 1′ has passed (Claude runs it and reports) and X8″-6 is DONE.

#### X14 — the mark–index premium as a feature group, from Binance's archive, served from the collector's mark and index prices. WRITTEN 2026-10-19 on Vadim's "Ok let's test", before any archive row was fetched, any code written or any number read. 🟢 **CLOSED 2026-10-22: FLAT** (−0.0058 against X8″'s six-seed family on the registered all-epoch fallback — s3's plateau was 7 epochs; on plateau means −0.0117, which would read WORSE, same consequence; cov-0.02 gross +10.0 vs +17.5) — **the premium group is closed (§5)**. PREREQUISITES 1–3 DONE 2026-10-20 — identity PASS on all twelve pairs, `premium_5m_83931c45.parquet` uploaded, code and tests in; **s1 DONE 2026-10-20, ACCEPTED on every line, read 2026-10-21: plateau 0.5176 / all-epoch 0.5157 against the control's 0.5323 / 0.5242 — below it, so MOVED is already unreachable (the every-seed clause); FLAT or WORSE is decided by s2 + s3; **s2 DONE 2026-10-21, ACCEPTED on every line: plateau 0.5322 / all-epoch 0.5241 — at the control's 0.5323 / 0.5242 (−0.0001 on both); the family of two 0.5249 on plateau means; FLAT iff s3's plateau mean > 0.5231, WORSE at or under it; **s3 DONE 2026-10-21, ACCEPTED on every line, read 2026-10-22: plateau 7 epochs → the fallback, all-epoch means: family 0.5184 against 0.5242 → FLAT**

**Plain language first.** A perpetual has no expiry; the exchange keeps its price near the spot index with funding payments. The model already sees the funding rate (an 8-hour number) and open interest. It does not see the **premium itself** — how far the contract trades above or below its index right now — which is the continuous quantity funding averages, and a direct reading of how crowded and leveraged positioning is. This is information from outside the perp candle, the same kind as the open-interest history that was the one input ever to move the model (X8), and Binance's public archive carries it for every served pair back to 2022, so it sits inside the training window where the order book does not. **Narrower than first described in chat:** the perp-vs-*Binance-spot* basis is **not** in this test — five served pairs have no like-for-like Binance spot symbol and the collector does not poll spot — and the archive's `premiumIndexKlines` (the impact-mid premium) is not served live either. What *is* the same series on both sides is **mark ÷ index − 1**: the archive's `markPriceKlines` and `indexPriceKlines` (5m closes) and the collector's `funding_rates.mark_price` / `index_price` (every ~78 s from `/fapi/v1/premiumIndex`, live since 2026-07-17 on BTC / ETH / SOL, 07-21 DOGE / HYPE / WLD, 07-25 ZEC, 07-27 1000PEPE, 08-14 ADA / AVAX / LINK / XRP). Binance's mark price is the index plus a 30-second moving average of the impact-mid premium (clamped by the funding basis), so mark ÷ index − 1 is a smoothed near-real-time premium — not the 8-hour funding number. Measured on the collector 2026-10-19: median −0.9 … −5.1 bps per pair, p99 |premium| 6.6 … 17.5 bps.

**Question.** Does adding the premium at the bar close, its one-hour change and a presence mask to X8″'s recipe move the pre-registered score against X8″'s **six-seed** family (X8″-6, read first)? **Recorded expectation: FLAT** — funding is already an input, the premium's amplitude is a few bps, and every added group but one has read FLAT or WORSE.

**Recipe: X8″'s exactly plus one group.** `FEATURE_GROUPS=legacy,prem` → **22 columns**: group **`prem`**, appended after `depth1` in `_GROUP_ORDER` (slots 42–44, so every banked checkpoint keeps its layout): `prem_bps` = (mark ÷ index − 1) × 10⁴ **as of the bar close** (the archive 5m kline's close for that bar; on the collector side the last poll at or before the close — the `OI_JOIN_AT_CLOSE` convention, the decision runs 120 s after the close so the value exists), `prem_d1h` = `prem_bps` minus its value 12 bars earlier (0 when either is masked), `has_prem` = 1 where the value is present and at most 10 minutes old. **Data = X8's union by precedent:** the archive's rows before each pair's first collector mark row (the dates above), the collector's rows after; `ARCHIVE_PREM=gs://…/archive/premium_5m_<sha8>.parquet`, reduced by `m3 archiveprem reduce` from the monthly `markPriceKlines` + `indexPriceKlines` 5m zips, 2022-08 → the archive's last day, one row per pair-bar, the sha8 from the file. All twelve pairs served; no pair mask (the series exists wherever the perp does). Pinned snapshot `20260913T050118Z`, `ARCHIVE_OI` + `ARCHIVE_OI_SHIFT_MIN=5 OI_JOIN_AT_CLOSE=1`, no fold variables, `SEED=1,2,3` strictly serial, logs `logs/X14_s{1,2,3}.log`. Git at or after this registration's commit. No other knob.

**Statistic, fallback, gate, secondary — X8's.** Per run the plateau-restricted mean of the per-epoch cov-0.05 Wilson-LB on the 240m head (§0.3's awk); family mean of three; **control = X8″'s six-seed family: 0.5323 on plateau means, 0.5242 on all-epoch means** (NEXT_TRAINING_PLAN §2 X8″-6); SE ≈ 0.0023. **Fallback:** any X14 plateau under 15 epochs → both families on the all-epoch mean (the control's own fallback reading), said so. **Gate:** X14 − X8″₆ ≥ **+0.008** *and* every X14 seed above the control's mean → **MOVED**; in (−0.008, +0.008), or ≥ +0.008 with a seed below → **FLAT**; ≤ −0.008 → **WORSE**. **Secondary:** pooled cov-0.02 gross bps/trade on the 240m head against the control's **+17.5** (5,365 trades); MOVED more than 5 bps under it is MOVED-BUT-NOT-EARNING and licenses nothing. Described beside, no verdict: the per-pair CONSTANT lists (`prem_bps` must be constant nowhere), the plateau lengths against the control's 21–26, dir_acc at cov 0.02 on the identical gated bars.

**What each outcome licenses.** MOVED → the WALKFORWARD §10.4 path as for X8: fold certification under `ALLOW_RECIPE_DRIFT=1` (X8-F's shape) before anything is served, and — the rule in force since 2026-10-19 — **three more seeds (six) if the margin over the bar is under one SE**; the serve path must then compute `prem_bps` from `funding_rates` at the bar close and `/health` report it. FLAT or WORSE → the group is closed (§5 row); nothing served changes. 🔴 Not licensed: another transform of the same series (a longer delta, a z-score, the raw `premiumIndexKlines`), the spot basis, a subset of pairs, a re-run — each a new registration.

**Prerequisites, before launch, none shaped by a result:**
1. 🔴 **The identity, archive vs collector, on the live overlap** (per pair 2026-07-17 / 07-21 / 07-25 / 07-27 / 08-14 → the archive's last day): the archive's **1m** mark and index closes against the collector's poll in the same minute, D = archive premium − collector premium in bps; S = the archive series' own change between consecutive 1m closes. **PASS per pair iff median |D| ≤ median |S|, p99 |D| ≤ 1.5 × p99 |S|, and n ≥ 2,000; FAIL on any pair → void before any run**, no trimming, no re-cut. `./scripts/archive_prem_check.sh` (X8c′'s series-shaped bar, in bps not ratios because the series crosses zero), exit 2 = void, log `logs/X14_identity_<date>.log`.
2. The reduced parquet uploaded to the train bucket, its sha8 in the log's `Archive premium:` lines.
3. Code: `features.PREM_COLS`, group `prem`, `data/db.py load_premium` (archive before the collector's first mark row, collector after; the 10-minute staleness cap), `m3 archiveprem reduce / check`, `scripts/fetch_archive_prem.sh` + `archive_prem_check.sh` (X8's shapes), launcher `ARCHIVE_PREM` env key + recipe-drift line + copy block, checkpoint meta `archive_prem`; tests on a made-up series (the three columns, the mask and the staleness cap, the union boundary, the 5m reduction, the layout `[42:45]`, the bar on a planted divergence).
4. **Acceptance lines in every log:** X0's `Split` line exactly; `knob SEED=1/2/3`, `knob ARCHIVE_OI_SHIFT_MIN=5`, `knob OI_JOIN_AT_CLOSE=1`; twelve `Archive OI: … sha8=83c85bd7, shift_min=5`; `OI join: OI_JOIN_AT_CLOSE=1`; `Align age: ALIGN_AGE_FIX=0`; no `Embargo:`; `Feature groups: legacy,prem -> 22 columns (…, has_funding_oi, prem_bps, prem_d1h, has_prem)`; **twelve** `Archive premium: <pair> N archive rows <first> -> <last>, collector from <pair's first mark row> (M rows), sha8=<parquet>` lines, by train and again by eval; `prem_bps` / `prem_d1h` in **no** CONSTANT list (11/22 on the long pairs, 10/22 WLD and `_global` — X8″'s lists plus nothing); `Pair embedding: ON dim=8`; no `BROKEN SCALE`; the launcher's go/no-go `FEATURE_GROUPS: incumbent='legacy' this run='legacy,prem'` with the three `ARCHIVE_OI…` items and `ARCHIVE_PREM: … premium_5m_<sha8>`, no `fold drift accepted`. A run missing any is void and re-run on the same seed.

**Cost.** CPU: the fetch (12 pairs × 2 series × ~50 monthly 5m zips + the 1m files for the overlap months, minutes), the reduction, the identity — an afternoon. GPU: 3 runs ≈ $4.5, ~8 h serial, Vadim's launches; six if the §10.4 rule bites.

**Commands** (X8c″'s block with the group and the archive key renamed; after prerequisites 1–3 and this commit):
```sh
./scripts/fetch_archive_prem.sh && ./scripts/archive_prem_check.sh 2>&1 | tee logs/X14_identity_$(date +%Y%m%d).log   # exit 2 = void
export CANDLE_INTERVAL=5m PAIR_EMBED_DIM=8 EARLY_STOP_PATIENCE=20
export TRAIN_HORIZONS=60,240,1440 TRAIN_PRIMARY=240
export TRAIN_PAIRS=BTCUSDT,ETHUSDT,SOLUSDT,DOGEUSDT,WLDUSDT,HYPEUSDT,ZECUSDT,1000PEPEUSDT,ADAUSDT,AVAXUSDT,LINKUSDT,XRPUSDT
export DUMP_MAX_AGE_MIN=100000
export ARCHIVE_OI=gs://fluxtrader-train-artifacts/archive/metrics_um_5m_83c85bd7.parquet
export ARCHIVE_OI_SHIFT_MIN=5 OI_JOIN_AT_CLOSE=1
export ARCHIVE_PREM=gs://fluxtrader-train-artifacts/archive/premium_5m_<sha8>.parquet
unset VAL_OFFSET VAL_FRACTION TRAIN_FRACTION ALLOW_RECIPE_DRIFT SPLIT_EMBARGO ALIGN_AGE_FIX ARCHIVE_DEPTH
FEATURE_GROUPS=legacy,prem SEED=1 ./scripts/gcp_train.sh --gpu 60 384   # then SEED=2, SEED=3 after each DONE
./scripts/gcp_logs.sh <run_id> > logs/X14_s1.log                        # X14_s2, X14_s3 — never --save
```

**Needed from Vadim:** nothing until Claude reports the identity PASS and the parquet uploaded; then the three serial launches.

**Prerequisites 1–3 DONE 2026-10-20 (Claude), in the registered order, nothing shaped by a result.**

* **Fetch** (`m3 archiveprem fetch`, `logs/X14_fetch_20261020.log`): 1,597 sha256-verified files —
  monthly 5m `markPriceKlines` + `indexPriceKlines` 2022-08 → 2026-09 for the twelve pairs
  (every pair complete from its listing: 1000PEPE 2023-05-05, WLD 2023-07-24, HYPE 2025-05-30,
  the rest 2022-08-01; 107 "missing" files are pre-listing months), plus the 1m files for the
  overlap (monthly 2026-07 → 09, daily 2026-10-01 → 10-18) for the identity. One trap found and
  fixed before any parquet was read: the two series name their zips identically, so the cache
  carries the series name — the first pass had silently "cached" the index files as copies of the
  mark files (the cache was wiped and refetched; the 1m index parquet is the index).
* **Reduce** (`logs/X14_reduce_20261020.log`): **`output/archive/premium_5m_83931c45.parquet`**,
  4,769,432 rows (12 pairs; 1,440 mark bars without an index bar dropped, AVAX 863 / BTC 575 /
  the rest ≤ 1), `ts` = the bar's CLOSE (open + 5 min) so the loader's asof at the close needs no
  shift knob; `premium_bps` median −0.8 (1000PEPE) … −4.2 (SOL) per pair, p99 |x| 9.4 (BTC) …
  27.7 (ZEC) bps — the collector's 2026-10-19 scale (−0.9 … −5.1, 6.6 … 17.5) over four years;
  constant nowhere. **Uploaded:** `gs://fluxtrader-train-artifacts/archive/premium_5m_83931c45.parquet`
  (145.5 MB, beside X8's `metrics_um_5m_83c85bd7`).
* **Prerequisite 1, the identity (`logs/X14_identity_20261020.log`): PASS on all twelve pairs.**
  1,131,411 collector polls exported 2026-07-17 → 10-20; the archive's 1m closes against the last
  poll of the same minute, n = 73,017 (LINK) … 104,812 (SOL) per pair:

  | pair | med \|D\| | med \|S\| | p99 \|D\| | p99 \|S\| | bias |
  |---|---|---|---|---|---|
  | BTC | 0.29 | 0.50 | 2.5 | 3.0 | −0.01 |
  | ETH | 0.37 | 0.60 | 3.2 | 3.9 | −0.02 |
  | SOL | 0.53 | 0.66 | 3.0 | 3.2 | 0.00 |
  | XRP (the tightest tail) | 0.50 | 0.57 | 3.6 | 3.1 (≤ 1.5×) | −0.01 |
  | 1000PEPE (the widest) | 2.33 | 4.00 | 17.0 | 20.3 | 0.00 |

  Every pair: median |D| under median |S|, p99 |D| under 1.5 × p99 |S| (XRP the only one above
  1×), the median signed difference −0.03 … 0.00 bps. The two sources are two samplings of one
  series.
* **Prerequisite 3, code (commit after this block):** `features.PREM_COLS` / group `prem`
  (`_GROUP_ORDER` after `depth1`, `ALL_FEATURE_COLS[42:45]`), `features.prem_features` (the join
  at the bar close, the 10-minute cap computed unit-aware so it FIRES as registered regardless
  of `ALIGN_AGE_FIX` — a new group has no bit-identity to keep), `db.load_premium` (archive rows
  strictly before the collector's first mark row, then the collector's polls with both prices;
  the `Archive premium:` line per pair), `db.ARCHIVE_PREM` + `archive_prem_sha`, checkpoint meta
  `archive_prem`, launcher `ARCHIVE_PREM` (env key, recipe-drift line, copy block),
  `m3 archiveprem fetch / reduce / check`, `scripts/fetch_archive_prem.sh` +
  `archive_prem_check.sh`. Tests `tests/test_prem_features.py` (7 green in `ml_trainer`: layout
  `[42:45]`, the three columns at the close and no lookahead on a poll after it, the mask and
  the cap on a planted hole, the union boundary, the 5m reduction with a missing and a
  non-positive index bar, the kline parser, the bar on a planted offset and on planted spikes);
  `test_depth_features` pinned to its fixed slots `[38:42]` (it had asserted "last four").
  Not touched: the serve path (`prem_bps` from `funding_rates` and `/health`) — licensed only by
  MOVED.
* **Prerequisite 4** is read from each log after its DONE, as written.

**Launch block (Vadim), after `git push origin main` — the launcher clones origin:**
```sh
git push origin main
export CANDLE_INTERVAL=5m PAIR_EMBED_DIM=8 EARLY_STOP_PATIENCE=20
export TRAIN_HORIZONS=60,240,1440 TRAIN_PRIMARY=240
export TRAIN_PAIRS=BTCUSDT,ETHUSDT,SOLUSDT,DOGEUSDT,WLDUSDT,HYPEUSDT,ZECUSDT,1000PEPEUSDT,ADAUSDT,AVAXUSDT,LINKUSDT,XRPUSDT
export DUMP_MAX_AGE_MIN=100000
export ARCHIVE_OI=gs://fluxtrader-train-artifacts/archive/metrics_um_5m_83c85bd7.parquet
export ARCHIVE_OI_SHIFT_MIN=5 OI_JOIN_AT_CLOSE=1
export ARCHIVE_PREM=gs://fluxtrader-train-artifacts/archive/premium_5m_83931c45.parquet
unset VAL_OFFSET VAL_FRACTION TRAIN_FRACTION ALLOW_RECIPE_DRIFT SPLIT_EMBARGO ALIGN_AGE_FIX ARCHIVE_DEPTH
FEATURE_GROUPS=legacy,prem SEED=1 ./scripts/gcp_train.sh --gpu 60 384   # then SEED=2, SEED=3 after each DONE
./scripts/gcp_logs.sh <run_id> > logs/X14_s1.log                        # X14_s2, X14_s3 — never --save
```

**Seed 1 DONE and ACCEPTED, read 2026-10-21 (`logs/X14_s1.log`, run `20261020T054233Z`, git `581fe7e` — the prerequisites commit, after the registration's `c155a6f`; 2026-10-20 05:51 → 09:14 UTC; the bucket lists exactly this one run after X8c″ s3; DONE at 27 epochs). No verdict until the third seed — the numbers, and what they already fix.**

- **Acceptance line 4, ✅ every item by the log's own lines:** X0's `Split` line exactly (`train=3724724 val=931182 | val [2025-12-14 09:35 → 2026-09-09 20:05 UTC]`); `knob SEED=1`, `knob ARCHIVE_OI_SHIFT_MIN=5`, `knob OI_JOIN_AT_CLOSE=1`, `knob FEATURE_GROUPS=legacy,prem`, `knob ARCHIVE_PREM=…/premium_5m_83931c45.parquet`, no `VAL_OFFSET` / `ALLOW_RECIPE_DRIFT`; 24 `Archive OI: … sha8=83c85bd7, shift_min=5`; `OI join: OI_JOIN_AT_CLOSE=1`; `Align age: ALIGN_AGE_FIX=0`; no `Embargo:`; `Feature groups: legacy,prem -> 22 columns (…, has_funding_oi, prem_bps, prem_d1h, has_prem)`; **24 `Archive premium:` lines** (twelve by train, twelve by eval), `sha8=83931c45`, each pair's collector start the registered first mark row (BTC / ETH / SOL 2026-07-17 21:13, DOGE / WLD 07-21 03:31, HYPE 07-21 03:38, ZEC 07-25 05:46, 1000PEPE 07-27 05:57, ADA / AVAX / LINK / XRP 08-14 03:11–03:12; archive rows 119,737 HYPE … 423,681); `prem_bps` / `prem_d1h` in **no** CONSTANT list — 11/22 on ten pairs, 10/22 WLD and `_global`, X8″'s lists; `Pair embedding: ON dim=8 n_pairs=12`; no `BROKEN SCALE`; checkpoint `m2_multi_20261020T054233Z_581fe7e0.pt` pushed. The launcher's go/no-go prints to the launching terminal, not into the fetched log (as X8″-6 recorded) — Vadim's launch, not re-checked here.
- **Recorded beside, not a void:** HYPE's CONSTANT list is 12/22 — `has_prem` constant 1 on HYPE in the train window (HYPE's premium series begins with its listing, 2025-05-30, so every HYPE train bar has a value; the normaliser forces the mask to 0 on HYPE, as `has_depth_1` was on X8c″'s masked pairs). The two value columns are live on every pair. One `DEGENERATE SPIKE` on XRP's `prem_d1h` (2 of 427,419 rows beyond 50 sd, max|z| 253.5) — the class of line X8″'s own logs carry on `hl_range` / `oi_chg` / `has_funding_oi`.

| run | run id | epochs | all-epoch mean LB | plateau n / mean | selected | cov 0.02 gross bps/trade, 240m (trades) |
|---|---|---:|---|---|---|---:|
| X14 s1 | `20261020T054233Z` | 27 | 0.5157 | 21 / **0.5176** | ep 7 (0.5477) | +12.96 (982) |
| X14 s2 | `20261021T070700Z` | 31 | 0.5241 | 16 / **0.5322** | ep 11 (0.5603) | +14.18 (695) |
| X14 s3 | `20261021T144530Z` | 35 | **0.5153** | 7 / 0.5119 — under 15, **fallback** | ep 15 (0.5382) | +4.74 (1,083) |

- **Against the control (X8″'s six: 0.5323 plateau / 0.5242 all-epoch; weakest seed 0.5252 / 0.5161):** s1 is **−0.0147** on plateau means and −0.0085 on all-epoch means — under the control's weakest seed on the plateau reading. Plateau 21 (≥ 15: no fallback from this seed). **What this fixes before s2 and s3: MOVED is no longer reachable** — the gate needs every X14 seed above the control's mean, and s1 is below it. FLAT against WORSE is the family mean of three: FLAT needs s2 + s3 to average ≥ 0.5277 on plateau means, WORSE anything under. Both open; the control's own seeds span 0.5252 … 0.5363.
- **Shape, descriptive, not a statistic:** `loss_tr` holds 1.73 → 1.72 through epoch 14 and starts down at 15 (1.7218 → 1.6870 by 21, 1.34 by 27); `loss_va` stays within 0.02 of its minimum (1.0444, epoch 2) through epoch 21, so the plateau rule counts 21 — but the LB series inside it is two regimes: epochs 1–14 average 0.5294 (X8″'s level), epochs 15–21 average 0.494. The 22-column run leaves the plateau earlier than the 19-column control (whose `loss_tr` descent begins at 21–26) — X8c″'s added-column memorisation shape, milder. The registered statistic stands as written.
- **Secondary, s1 alone:** cov-0.02 gross on the 240m head **+12.96 bps on 982 trades** (the control +17.5 on 5,365; net at 14 bps −1.04); dir_acc at cov 0.02 **0.567** on the identical 18,624 gated bars (lb 0.558; X8″ s1–s3 0.599 / 0.579 / 0.576); brier 0.2515; side split at cov 0.05 up 0.647 / down 0.540; book-era split at cov 0.05 book 0.523 (n_dir 5,064) / pre-book 0.534; the served gate at cov 0.02 takes 13.4 % of WLD's bars and ≤ 1.5 % of every other pair's.

**Seed 2 DONE and ACCEPTED, read 2026-10-21 (`logs/X14_s2.log`, run `20261021T070700Z`, git `581fe7e` — the same commit as s1; 2026-10-21 07:13 → 11:03 UTC; the bucket lists exactly this one run after s1; early stop at 31 epochs). Still no verdict — the numbers, and what s3 now has to be.**

- **Acceptance line 4, ✅ every item by the log's own lines — s1's list, repeated:** the `Split` line identical; `knob SEED=2` and the same four knobs (`ARCHIVE_OI_SHIFT_MIN=5`, `OI_JOIN_AT_CLOSE=1`, `FEATURE_GROUPS=legacy,prem`, `ARCHIVE_PREM=…/premium_5m_83931c45.parquet`), no `VAL_OFFSET` / `ALLOW_RECIPE_DRIFT`; 24 `Archive OI:` lines `sha8=83c85bd7, shift_min=5`; `OI join: OI_JOIN_AT_CLOSE=1`; `Align age: ALIGN_AGE_FIX=0`; no `Embargo:`; `Feature groups: legacy,prem -> 22 columns (…, prem_bps, prem_d1h, has_prem)`; **24 `Archive premium:` lines**, `sha8=83931c45`, the same twelve collector starts and archive row counts as s1 (HYPE 119,737 … ADA / LINK / XRP 423,681); CONSTANT lists identical to s1's (11/22 on ten pairs, 10/22 WLD and `_global`, 12/22 HYPE with `has_prem` — s1's recorded-beside item, the data being the same), `prem_bps` / `prem_d1h` in **no** list; the same single `DEGENERATE SPIKE` on XRP's `prem_d1h` (2 of 427,419 rows, max|z| 253.5 — a property of the data, not the seed); `Pair embedding: ON dim=8 n_pairs=12`; no `BROKEN SCALE`; checkpoint `m2_multi_20261021T070700Z_581fe7e0.pt` pushed. The launcher's go/no-go printed to Vadim's terminal, as before.
- **Against the control (0.5323 plateau / 0.5242 all-epoch):** s2 is **−0.0001** on plateau means and −0.0001 on all-epoch means — a control-level seed, inside the control's own spread (0.5252 … 0.5363). Plateau 16 (≥ 15 by one epoch: no fallback from this seed). **The family of two: 0.5249 on plateau means, 0.5199 all-epoch.** MOVED stays unreachable (s1 below the control's mean). **What s3 decides, fixed from the registered gate and the two means in hand: FLAT iff s3's plateau-restricted mean > 0.5231 (family mean > 0.5243 = control − 0.008), WORSE at or under it; if s3's plateau is under 15 epochs the whole read moves to all-epoch means, and then FLAT iff s3's all-epoch mean > 0.5088.** s3's own number is the verdict; it is read exactly as registered, nothing re-cut.
- **Shape, descriptive, not a statistic:** `loss_tr` holds 1.737 → 1.725 through epoch 15 and starts down at 16 (1.6975; 1.62 by 17; 1.23 by 31); `loss_va` bottoms at 1.0448 (epoch 12) and is more than 0.02 above it from epoch 17 (1.1068), so the plateau rule counts 16 and only one degraded epoch (16, LB 0.512) sits inside it. Both seeds leave the plateau at the same point (`loss_tr` down from 15 / 16 — the 22-column run's earlier departure, as s1 recorded), but s1's `loss_va` lingered within 0.02 for seven degraded epochs and s2's did not — so the rule, applied as written, counts 21 for s1 and 16 for s2. On their first fifteen epochs alone the two seeds read 0.5279 and 0.5335. Recorded beside; the registered reading stands.
- **Secondary, s2 alone:** cov-0.02 gross on the 240m head **+14.18 bps on 695 trades** (net at 14 bps +0.18; the control +17.5 on 5,365); pooled s1 + s2 **+13.5 on 1,677**. dir_acc at cov 0.02 **0.575** on the identical 18,624 gated bars (lb 0.566; s1 0.567; X8″ s1–s3 0.599 / 0.579 / 0.576); brier 0.2497; side split at cov 0.05 up 0.575 / down 0.543; book-era split at cov 0.05 book 0.529 (n_dir 4,428) / pre-book 0.574; walk-forward quarters at cov 0.05 lb 0.599 / 0.616 / 0.489 / 0.538; the served gate at cov 0.02 takes 4.9 % of XRP's bars, 4.2 % of DOGE's, 3.9 % of BTC's, ≤ 1.8 % elsewhere — s1's 13.4 % of WLD is not repeated, so that concentration was the seed's, not the group's.

**Seed 3 DONE and ACCEPTED, read 2026-10-22 (`logs/X14_s3.log`, run `20261021T144530Z`, git `581fe7e` — the same commit as s1 and s2; 2026-10-21 14:52 → 19:16 UTC; the bucket lists exactly this one run after s2; the three logs' md5 distinct; early stop at 35 epochs). The family is complete — the verdict is below.**

- **Acceptance line 4, ✅ every item by the log's own lines — s1's list, repeated:** the `Split` line identical; `knob SEED=3` and the same four knobs (`ARCHIVE_OI_SHIFT_MIN=5`, `OI_JOIN_AT_CLOSE=1`, `FEATURE_GROUPS=legacy,prem`, `ARCHIVE_PREM=…/premium_5m_83931c45.parquet`), no `VAL_OFFSET` / `ALLOW_RECIPE_DRIFT`; 24 `Archive OI:` lines `sha8=83c85bd7, shift_min=5`; `OI join: OI_JOIN_AT_CLOSE=1`; `Align age: ALIGN_AGE_FIX=0`; no `Embargo:`; `Feature groups: legacy,prem -> 22 columns (…, prem_bps, prem_d1h, has_prem)`; **24 `Archive premium:` lines**, `sha8=83931c45`, the same twelve collector starts and archive row counts as s1 and s2; CONSTANT lists identical (11/22 on ten pairs, 10/22 WLD and `_global`, 12/22 HYPE with `has_prem`), `prem_bps` / `prem_d1h` in **no** list; the same single `DEGENERATE SPIKE` on XRP's `prem_d1h` (2 of 427,419 rows, max|z| 253.5); `Pair embedding: ON dim=8 n_pairs=12`; no `BROKEN SCALE`; checkpoint `m2_multi_20261021T144530Z_581fe7e0.pt` pushed. The launcher's go/no-go printed to Vadim's terminal, as before.
- **The seed: all-epoch mean 0.5153 over 35 epochs; plateau 7 epochs** (`loss_va` bottoms at 1.0445 at epoch 2, is within 0.02 through epoch 7 and at 1.0939 by epoch 8), plateau mean 0.5119 — **under the registered 15, so the fallback fires: the whole read moves to all-epoch means**, the control's own fallback reading (0.5242). Selected epoch 15 (LB 0.5382, +0.0229 = 1.87 sd over the mean — an order statistic), deep in the degraded region (`loss_va` 1.305 there).
- **Shape, descriptive, not a statistic:** `loss_tr` holds 1.737 → 1.714 through epoch 6 and starts down at 7 (1.6945; 1.64 by 8; 1.45 by 10; 1.20 by 35). The three seeds leave the plateau at epochs 15, 16 and 7 — each before the 19-column control's 21–26; s3 is the sharpest instance of the added-column shape every group since X8 has carried (X8c″'s plateaus were 15–18). First-15-epoch mean 0.5110 (s1 0.5279, s2 0.5335). Recorded beside; the registered reading stands.
- **Secondary, s3 alone:** cov-0.02 gross on the 240m head **+4.74 bps on 1,083 trades** (net at 14 bps −9.26, at 5 bps −0.26; the control +17.5 on 5,365). dir_acc at cov 0.02 **0.546** on the identical 18,624 gated bars (lb 0.536; s1 0.567, s2 0.575; X8″ s1–s3 0.599 / 0.579 / 0.576); brier **0.3326** (s1 0.2515, s2 0.2497 — the epoch-15 checkpoint's directional head is uncalibrated: the empirical up-rate is 0.47 … 0.50 in every predicted-probability bin); side split at cov 0.05 up 0.549 / down 0.543; book-era split at cov 0.05 book 0.559 (n_dir 3,444) / pre-book 0.541; walk-forward quarters at cov 0.05 lb 0.490 / 0.545 / 0.563 / 0.529; the served gate at cov 0.02 takes 5.6 % of BTC's bars, 4.2 % of ETH's, 2.6 % of AVAX's, ≤ 2.2 % elsewhere — a third different concentration (s1 WLD, s2 XRP / DOGE / BTC), so none of them is the group's.

**VERDICT, read 2026-10-22 exactly as registered: FLAT. The premium group is closed; nothing served changes.**

- **Primary.** s3's plateau is 7 epochs → the registered fallback: both families on all-epoch means. X14 0.5157 / 0.5241 / 0.5153, family **0.5184**; control X8″₆ **0.5242**; contrast **−0.0058** (2.5 SE on the registered 0.0023), inside (−0.008, +0.008) → **FLAT**. The s2 block's pre-computed line said the same before s3 ran: FLAT iff s3's all-epoch mean > 0.5088, and 0.5153 is. MOVED has been unreachable since s1 (the every-seed clause).
- **Recorded beside, not the reading:** on plateau means — the registered statistic, but by the registration not the reading once any plateau is under 15 — the family is 0.5206 (0.5176 / 0.5322 / 0.5119) against 0.5323, **−0.0117**, which would read WORSE; against X8″'s three-seed family (0.5349) −0.014. FLAT and WORSE license the same thing (the group closed, nothing served), so the choice of reading changes no action; the fallback is applied as written because it was written before the first run.
- **Secondary.** Pooled cov-0.02 gross **+10.0 bps on 2,760 trades** (s1 +12.96 / 982, s2 +14.18 / 695, s3 +4.74 / 1,083) against the control's **+17.5 on 5,365** — −7.5, under the control on every seed; pooled net at 14 bps −4.0. dir_acc at cov 0.02 0.567 / 0.575 / 0.546 against X8″ s1–s3's 0.599 / 0.579 / 0.576.
- **Described beside, no verdict:** `prem_bps` constant nowhere in any of the three logs; plateaus 21 / 16 / 7 against the control's 21–26, every seed's `loss_tr` turning down by epoch 16 at the latest; the recorded expectation was FLAT and FLAT is what it read, with the earlier-memorisation shape of every added group since X8.

**What this licenses (as registered): FLAT → the premium group is closed** (§5 row, 2026-10-22). Nothing served changes; the serve path (`prem_bps` from `funding_rates`, `/health`) is not built. Not licensed: another transform of the same series (a longer delta, a z-score, the raw `premiumIndexKlines`), the spot basis, a subset of pairs, a re-run — each a new registration under the M2 freeze's reopening clause, and the external-information route now reads open interest MOVED on three (about half holding on six), flow FLAT, depth ±1 % WORSE, depth ±0.2 % VOID, premium FLAT.

**Needed from Vadim: nothing for X14. No GPU launch is pending.**

#### X17 — a gradient-boosted tree on the full training window, with the archive's external columns: the registration. WRITTEN 2026-10-22 on Vadim's "go with 1 and 2" (item 1), before any launcher change and before any number. CPU only; Claude launches. 🟢 **CLOSED 2026-10-22: Q1 WORSE, Q2 FLAT** (the tree on the LSTM's own columns 0.5107 against the control's 0.5323, −0.0216, every seed under; the external columns +0.0066 paired by seed, pairs −0.015 / +0.027 / +0.008, inside ±0.008 while taking ≈ 40 % of the tree's gain) — **the archive's external series are closed as inputs on both model classes (§5)**. Six runs DONE and ACCEPTED on every line 2026-10-22; the result block is at the end of this entry.

**Plain language first.** Five feature groups have been added to the LSTM since X8 and all five failed the same way: the network leaves its training plateau early and memorises the new column (X14's plateaus 21 / 16 / 7 against the control's 21–26; X8c″ 15–18; X1 and X2 under 8). The LSTM has stopped being a fair instrument for the question "do these external series carry information?" — what it answers is "can a sequence model be handed this column without memorising it", a different question. A gradient-boosted tree has no sequence to memorise: it reads a fixed table of window summaries, over-fits in a different and better-understood way, and reports which columns it used. The project already has the model (`gbt_baseline.py`, B3/B3b's) and the columns (X8's open interest and flow ratios, X14's premium — fetched, identity-checked, in the loaders). X17 runs that model on the whole four-year window twice: on X8″'s nineteen columns, and with the two external groups added.

**Two questions, two contrasts.** **Q1:** does the tree class, on the LSTM's own columns, reach the LSTM's level? GBT-legacy against X8″-6. **Q2:** do the external columns add anything when the model cannot memorise them? GBT-ext against GBT-legacy, paired by seed. Q2 is the one X14 and X8b could not answer; Q1 calibrates it.

**Recipe — `gbt_baseline.py` unchanged in model and metrics.** LightGBM binary up/down on the moved train bars, p(up) mapped to the 3-class logits; per-sample features = the six window summaries (last / mean / std / min / max / delta) of each column over **`SEQ_LEN=384`** bars (the LSTM's 32-hour window, so both classes see the same history); `num_leaves 63, n_estimators 400, learning_rate 0.05`, bagging 0.8 / feature_fraction 0.8 / l2 1.0 — the file's defaults (B3's smaller tree was sized for 55 days; this window is ~1,200). Data: the pinned snapshot by the `DUMP_MAX_AGE_MIN=100000` convention (the bucket's `latest.sql.gz`, the dump X14 trained on; crc32c recorded), `CANDLE_INTERVAL=5m`, **twelve pairs**, `HORIZONS=60,240,1440 PRIMARY=240`, `VAL_FRACTION=0.2` global time split — the `Split` line must equal X0's (`train=3724724 val=931182 | val [2025-12-14 09:35 → 2026-09-09 20:05 UTC]`); no `--tail-days`, no `--max-train-rows`, no embargo (X0 has none). `ARCHIVE_OI=…metrics_um_5m_83c85bd7.parquet ARCHIVE_OI_SHIFT_MIN=5 OI_JOIN_AT_CLOSE=1` in both arms (X8″'s convention; the flow ratios come from the same parquet, account shift 5).
- Arm **`legacy`**: `FEATURE_GROUPS=legacy` → 19 columns → 114 features.
- Arm **`ext`**: `FEATURE_GROUPS=legacy,flow,prem` → 26 columns (+ `ls_global, ls_top, taker_ratio, has_flow`, `prem_bps, prem_d1h, has_prem`) → 156 features; `ARCHIVE_PREM=…premium_5m_83931c45.parquet`. The depth groups are not in (±0.2 % VOID for lack of history, ±1 % WORSE).
- **Seeds 1, 2, 3 per arm** (`--seed`; bagging and feature_fraction make the fit seed-dependent): six CPU runs, strictly serial on the throwaway GBT VM, `GCP_TRAIN_MACHINE=e2-highmem-8` (the 2–4 GB note in the launcher is for 55 days of eight pairs). Logs `logs/X17_legacy_s{1,2,3}.log`, `logs/X17_ext_s{1,2,3}.log`. **No other knob.**

**Statistic.** Per run, the **cov-0.05 Wilson lower bound of directional accuracy on the 240m head** over the val window (the LSTM's per-epoch quantity; the GBT prints it in its fixed-coverage table). A tree has no epochs — its one fit is one unselected number — so the comparable LSTM figure is the control's **plateau mean, 0.5323** (every plateau epoch, no selection), not a selected-epoch LB. Family mean of three per arm; SE taken as the LSTM's 0.0023 and the seed spread printed beside it.
- **Q1 gate** (GBT-legacy − X8″₆): ≥ +0.008 and every seed above the control's mean → **MOVED**; in (−0.008, +0.008), or ≥ +0.008 with a seed below → **FLAT**; ≤ −0.008 → **WORSE**.
- **Q2 gate** (GBT-ext − GBT-legacy, the same seed in both arms): ≥ +0.008 and positive on all three seed pairs → **EXTERNAL-INFORMATIVE**; in (−0.008, +0.008), or ≥ +0.008 with a pair negative → **FLAT**; ≤ −0.008 → **WORSE**.
- **Secondary, no verdict:** cov-0.02 gross bps/trade on the 240m head per arm, pooled over seeds, against the control's +17.5 (a selected-epoch figure — selection-inflated, said so); the four walk-forward window LBs; the side split at cov 0.05; the gain-share importance of the seven external columns' summaries in the ext arm (which of OI, flow, premium the tree used); the LB at cov 0.02 and 0.10.

**Acceptance lines in every log** (a run missing any is void, re-run on the same seed): the launcher's `resolved knobs` line with `CANDLE_INTERVAL=5m PRIMARY_HORIZON=240 SEQ_LEN=384 VAL_FRACTION=0.2` and the forwarded `FEATURE_GROUPS` / `ARCHIVE_*` / `OI_JOIN_AT_CLOSE` keys; `Feature groups: legacy -> 19 columns (…)` or `legacy,flow,prem -> 26 columns (…)` (the line `train_m2.py` prints, added to the GBT script — a print, not a model change); the `Split` line equal to X0's; twelve `Archive OI: … sha8=83c85bd7, shift_min=5` lines; `OI join: OI_JOIN_AT_CLOSE=1`; in the ext arm twelve `Archive flow: … sha8=83c85bd7, account_shift_min=5` and twelve `Archive premium: … sha8=83931c45` lines; no external column in any CONSTANT list; the seed in the `gbt_baseline.py` args echo; the importance table present; the JSON report in `gs://…/gbt/<run>.json`.

**What each outcome licenses.** **Q1 MOVED** → a fold-certification registration for the tree recipe (W1–W5 on the four folds, the fold protocol being the only promotion path); nothing served — serving a tree needs its own path in `serve.py`, registered then. **Q1 FLAT / WORSE with Q2 EXTERNAL-INFORMATIVE** → the external columns carry information the LSTM cannot use; licenses *writing* a registration for a two-model design — a tree on the external columns feeding the policy as a regime or size key (X7's shape) — not a feature group in the LSTM. **Q2 FLAT or WORSE** → the external-information route is closed for the archive series in hand (open interest, flow, premium) on both model classes; §5 row. 🔴 **Not licensed:** hyperparameter sweeps, other window summaries, a 15m variant, another horizon as primary, a subset of pairs, the depth groups, a re-run — each a new registration.

**Expectation, recorded now.** Q1: GBT-legacy **under** the LSTM by 0.005–0.015 (WORSE or low FLAT) — the sequence model's small edge is in the path, which six summaries flatten. Q2: **FLAT** (within ±0.005); if anything moves it is open interest, the one series that ever moved the LSTM, and the importance table will rank OI's summaries above the premium's. Secondary: cov-0.02 gross under +17.5 in both arms.

**Build, before the first launch (none shaped by a number).** `scripts/gcp_gbt.sh`: forward `FEATURE_GROUPS`, `ARCHIVE_OI`, `ARCHIVE_OI_SHIFT_MIN`, `OI_JOIN_AT_CLOSE`, `ARCHIVE_PREM` into the container, with `gcp_train.sh`'s gs:// staging block copied for the parquets; print them in `resolved knobs`. `gbt_baseline.py`: print the `Feature groups:` and `Split` lines in `train_m2.py`'s format (prints only). Dump pin: the restored `latest.sql.gz`'s crc32c against the X14 runs', in the first log's acceptance. Tests: the existing feature tests untouched; a shell dry-run of the launcher's resolved env.

**Commands** (after the build is pushed; serial; Claude launches — a CPU VM, not a GPU run):
```sh
export CANDLE_INTERVAL=5m DUMP_MAX_AGE_MIN=100000 GCP_TRAIN_MACHINE=e2-highmem-8
export GBT_PAIRS=BTCUSDT,ETHUSDT,SOLUSDT,DOGEUSDT,WLDUSDT,HYPEUSDT,ZECUSDT,1000PEPEUSDT,ADAUSDT,AVAXUSDT,LINKUSDT,XRPUSDT
export GBT_HORIZONS=60,240,1440 GBT_PRIMARY=240 GBT_SEQ_LEN=384 GBT_VAL_FRACTION=0.2
export ARCHIVE_OI=gs://fluxtrader-train-artifacts/archive/metrics_um_5m_83c85bd7.parquet ARCHIVE_OI_SHIFT_MIN=5 OI_JOIN_AT_CLOSE=1
unset ARCHIVE_DEPTH ARCHIVE_PREM SPLIT_EMBARGO
FEATURE_GROUPS=legacy ./scripts/gcp_gbt.sh --seed 1                      # then --seed 2, --seed 3, each after DONE
export ARCHIVE_PREM=gs://fluxtrader-train-artifacts/archive/premium_5m_83931c45.parquet
FEATURE_GROUPS=legacy,flow,prem ./scripts/gcp_gbt.sh --seed 1            # then 2, 3
./scripts/gcp_gbt.sh --log > logs/X17_<arm>_s<n>.log                     # after each DONE
```

**Needed from Vadim: nothing.** The read happens after the sixth log, with this block's gates, nothing re-cut.

**RESULT — read 2026-10-22 after the sixth log, with the gates above, nothing re-cut.** Runs `gbt-20261022T022757Z / 025011Z / 030914Z` (legacy s1–s3) and `032841Z / 040705Z / 042634Z` (ext s1–s3), ≈ 16 min each on e2-highmem-8, serial through `scripts/gcp_gbt_chain.sh`; logs `logs/X17_{legacy,ext}_s{1,2,3}.log`. **Acceptance, every line of every log:** `resolved knobs` with the five knobs and the forwarded keys (four in legacy, five in ext); `Feature groups: legacy -> 19 columns` / `legacy,flow,prem -> 26 columns`; the `Split` line equal to X0's (`train=3724724 val=931182 | val [2025-12-14 09:35 → 2026-09-09 20:05 UTC]`); twelve `Archive OI` lines sha8=83c85bd7 shift_min=5; `OI join: OI_JOIN_AT_CLOSE=1`; in ext twelve `Archive flow` (sha8=83c85bd7, account_shift_min=5) and twelve `Archive premium` (sha8=83931c45) lines; no external column in any CONSTANT list (the presence flag `has_flow` is constant on the pairs the archive covers from their first bar — a mask, not a series; one DEGENERATE SPIKE note on XRP's `prem_d1h`, 2 rows of 427k, the class of note `hl_range` carries in both arms); the seed in the args echo; the importance table; the JSON report in `gs://fluxtrader-train-artifacts/gbt/<run>.json`. **Dump pin:** the six restored `latest.sql.gz` copies and X14's three carry one crc32c (`RqQnXg==`, 1,136,307,404 bytes) — one snapshot across X14 and X17.

| run | cov-0.05 LB (240m) | dir_acc | cov-0.02 LB | cov-0.10 LB | cov-0.02 gross bps/trade (n) | up / down LB @0.05 | windows 1–4, cov-0.05 LB | Brier |
|---|---|---|---|---|---|---|---|---|
| legacy s1 | **0.5221** | 0.5280 | 0.5184 | 0.5150 | +3.86 (1,117) | 0.5319 / 0.5015 | 0.5506 · 0.5129 · 0.4815 · 0.5109 | 0.2671 |
| legacy s2 | **0.4990** | 0.5050 | 0.4989 | 0.4927 | −4.03 (1,108) | 0.5199 / 0.4664 | 0.5384 · 0.5135 · 0.4596 · 0.4569 | 0.2678 |
| legacy s3 | **0.5111** | 0.5171 | 0.4922 | 0.5053 | +4.93 (1,108) | 0.5282 / 0.4860 | 0.5460 · 0.5238 · 0.4565 · 0.4980 | 0.2671 |
| ext s1 | **0.5073** | 0.5133 | 0.5065 | 0.5089 | +6.85 (1,073) | 0.5219 / 0.4661 | 0.5377 · 0.5888 · 0.4541 · 0.4357 | 0.2710 |
| ext s2 | **0.5259** | 0.5318 | 0.5088 | 0.5198 | −5.79 (1,002) | 0.5270 / 0.5172 | 0.5606 · 0.5706 · 0.4793 · 0.4739 | 0.2707 |
| ext s3 | **0.5189** | 0.5248 | 0.5171 | 0.5108 | +0.46 (1,055) | 0.5235 / 0.5040 | 0.5360 · 0.5533 · 0.4691 · 0.4978 | 0.2705 |

**Q1 — WORSE.** Legacy family **0.5107** (seed sd 0.0116) against the control's plateau mean 0.5323: **−0.0216**, every seed under the control's mean (the best seed, 0.5221, is 0.010 under). The registered expectation was 0.005–0.015 under; the tree is further under than expected.
**Q2 — FLAT.** Ext family 0.5174 (seed sd 0.0094); ext − legacy on the same seed **−0.0148 / +0.0269 / +0.0078, mean +0.0066** — inside ±0.008, and one pair negative, so FLAT on both clauses. The between-pair sd (0.021) is three times the mean: a family of three cannot resolve a Q2 effect under about ±0.02, so this FLAT is "not detected at ±0.008 on three seeds", said so. The expectation was FLAT within ±0.005 — met in verdict, wider in spread.

**Secondaries, no verdict.** cov-0.02 gross, pooled: legacy **+1.59** on 3,333 trades, ext **+0.65** on 3,130, against the control's +17.5 on 5,365 (a selected-epoch figure) — neither arm earns at the LSTM's cut, and net at taker is negative at every coverage in all six runs. The four windows (the val window in four chronological quarters, ≈ 2.2 months each from 2025-12-14, scored by the one fit): both arms carry their edge in the first half and none in the second — windows 3 and 4 are under 0.50 on every seed of both arms; the ext arm lifts window 2 by ≈ +0.05 on every seed and lowers window 4, so the external columns re-time the edge rather than add to it. Side split at cov 0.05: legacy's edge is on the up side on every seed (up LB 0.520–0.532, down 0.466–0.502); ext takes more up-side trades (17.5–18.9k of 27k against 14.3–16.2k) with the same shape, except s2's down side at 0.517. Importance in ext: the seven external columns take **≈ 40 % of gain on every seed** (`ls_global` 9.3–9.6 %, `ls_top` 9.0–9.3, `taker_ratio` 7.4–8.0, `prem_bps` 7.3–7.4, `prem_d1h` 5.6–5.8, `has_prem` 1.2, `has_flow` 0.0); `funding` falls 17.6 → 10.1 % and `oi` 14.6 → 8.6 %; OI's summaries rank above the premium's, as expected, and the flow ratios above both. Brier worsens 0.267 → 0.271 in ext on every seed. The tree uses the external columns heavily in-sample and gains nothing out-of-sample by the registered statistic — the tree-class counterpart of the LSTM's memorisation shape. The seed-to-seed spread of a single fit (sd ≈ 0.01 on both arms) is four to five times the LSTM's between-seed 0.0023.

**Licences, applied.** Q1 WORSE → no fold-certification registration; the tree at this recipe is not a promotion candidate on these columns. Q2 FLAT → **the external-information route is closed for the archive series in hand (open interest, flow, premium) on both model classes — §5 row written**; no two-model design is licensed. Nothing served changes. 🔴 Not done and not licensed: sweeps, other summaries, a 15m variant, another primary, pair subsets, the depth groups, more seeds, re-runs.

**Limits, stated.** (1) One hyperparameter setting — the file's defaults, no early stopping — on a window twenty times the one B3 sized them for; Q1 is a statement about this recipe, not the tree class at its best; Q2 is paired at the setting and does not depend on it. (2) The LSTM's figure is a plateau mean over epochs, the tree's a single unselected fit — the registered comparison, with the tree's seed sd beside. (3) Q2's power is bounded by three seed pairs that disagree in sign; more seeds were not registered and are not run. (4) The chain driver was fixed twice during the series (stdin consumed by the launcher's ssh; the next launch racing the previous VM's deletion) — driver faults between runs, the runs themselves the launcher's and unaffected (the `resolved knobs` and run ids above are each run's own).

#### X19 — the clock as a feature group: time of day, the funding phase and the weekend, derived from the bar's own timestamp. WRITTEN 2026-10-23 on Vadim's "go with 1 now" (the 2026-10-23 brainstorm, decision E7 in BACKLOG), before any code was written or any number read. 🟢 **CLOSED 2026-10-25: WORSE** (family of three 0.5158 against X8″₆'s 0.5242 on the registered all-epoch fallback — plateaus 4 / 7 / 12, every seed under 15; **−0.0084, at the −0.008 bar**; on plateau means −0.0178, every seed under the control's weakest; pooled cov-0.02 gross +9.78 on 3,328 vs +17.5, s3 alone +25.75 on 1,181) — **the clock group is closed (§5)**; the cov-0.02 gate moved toward particular hours, different ones on each seed. s1 and s2 DONE and ACCEPTED (read 2026-10-23 / 2026-10-24), **s3 DONE and ACCEPTED (read 2026-10-25)**

**Plain language first.** Nothing in the model's input says what time it is. The nineteen columns are prices, volumes, funding and open interest; the 32-hour window lets the encoder *infer* a daily rhythm from the volume cycle if it wants to, but it is never told the hour, whether a funding settlement is near, or whether it is a weekend. Perpetual funding settles at 00, 08 and 16 UTC (HYPE every four hours), so a four-hour hold either straddles a settlement or does not; weekend liquidity and participation differ from weekday; and the one policy-level look at this, the hour-of-day filter on the folds (WALKFORWARD §9.2), read **+3.84 bps [−9.5, +17.2]** — not confirmed, but the right sign, which is more than any closed group had before it ran. **Why this group is unlike the five that failed:** every added group since X8 (multiscale, market, flow, depth, premium) was a *noisy* series the encoder could memorise, and every one left its plateau early; the clock is five deterministic, bounded, low-entropy columns that take the same values on every pair and every year. There is nothing to memorise in them. It also costs nothing to supply: no archive, no fetch, no identity check, no loader, no collector change — the columns are computed from the bar's timestamp inside `build_feature_frame`, so training and serving get them from one function by construction. **Record check (2026-10-23):** zero hits for a clock, hour-of-day or weekday *input* in NEXT_TRAINING_PLAN, TRAINING_HISTORY, BACKLOG and WALKFORWARD; §9.2 is a policy filter on the incumbent's trades, not a model input.

**Question.** Does adding the clock group to X8″'s recipe move the pre-registered score against X8″'s **six-seed** family (X8″-6)? **Recorded expectation: FLAT to a small MOVED**, with the stated way it fails being that the encoder already extracts the daily phase from the volume cycle in its window.

**Recipe: X8″'s exactly plus one group.** `FEATURE_GROUPS=legacy,clock` → **24 columns**: group **`clock`**, appended after `prem` in `_GROUP_ORDER` (slots 45–49 of `ALL_FEATURE_COLS`, so every banked checkpoint keeps its layout). All five are evaluated at the bar's **close** (open + 5 min — the decision time; the same convention as `prem_bps` and `OI_JOIN_AT_CLOSE`): `tod_sin`, `tod_cos` = sin / cos(2π · minute-of-day ÷ 1440); `fund_sin`, `fund_cos` = sin / cos(2π · minutes since the last 8-hour settlement ÷ 480), settlements at 00 / 08 / 16 UTC — Binance's default interval; HYPE settles every four hours, and its extra settlements (04 / 12 / 20) fall at phase π of this column, so one column identifies them on every pair without a per-pair schedule; `is_weekend` = 1 when the close falls on Saturday or Sunday UTC, else 0. No presence mask (the value always exists); constant on no pair (every pair sees every phase). Everything else X8″'s: pinned snapshot `20260913T050118Z`, `ARCHIVE_OI` + `ARCHIVE_OI_SHIFT_MIN=5 OI_JOIN_AT_CLOSE=1`, no `ARCHIVE_PREM` / `ARCHIVE_DEPTH`, no fold variables, `SEED=1,2,3` strictly serial, logs `logs/X19_s{1,2,3}.log`. Git at or after this registration's commit. No other knob.

**Statistic, fallback, gate, secondary — X8's.** Per run the plateau-restricted mean of the per-epoch cov-0.05 Wilson-LB on the 240m head (§0.3's awk); family mean of three; **control = X8″'s six-seed family: 0.5323 on plateau means, 0.5242 on all-epoch means** (§2 X8″-6; weakest seed 0.5252 / 0.5161); SE ≈ 0.0023. **Fallback:** any X19 plateau under 15 epochs → both families on the all-epoch mean (the control's own fallback reading), said so. **Gate:** X19 − X8″₆ ≥ **+0.008** *and* every X19 seed above the control's mean → **MOVED**; in (−0.008, +0.008), or ≥ +0.008 with a seed below → **FLAT**; ≤ −0.008 → **WORSE**. **Secondary:** pooled cov-0.02 gross bps/trade on the 240m head against the control's **+17.5** (5,365 trades); MOVED more than 5 bps under it is MOVED-BUT-NOT-EARNING and licenses nothing. **Described beside, no verdict:** the plateau lengths against the control's 21–26 (this group's central side-question — a deterministic group should *not* shorten them; if it does, the memorisation story is not about noise); the CONSTANT lists (a clock column in none); dir_acc at cov 0.02 on the identical gated bars; the served gate's per-pair concentration; and the hour-of-day and weekend share of the cov-0.02 trades against the control's — whether the gate moved toward particular hours.

**What each outcome licenses.** MOVED → the WALKFORWARD §10.4 path as for X8: fold certification under `ALLOW_RECIPE_DRIFT=1` (X8-F's shape) before anything is served, and **three more seeds (six) if the margin over the bar is under one SE** (the rule in force since 2026-10-19); the serve path needs no new loader — `build_feature_frame` computes the group from the checkpoint's recorded `feature_cols` — and `/health` reports the served column count as it does. FLAT or WORSE → the group is closed (§5 row); nothing served changes. 🔴 Not licensed: other harmonics (a 12-hour or 4-hour term), a per-pair funding schedule, a day-of-week encoding, a month or a year column, an interaction with volume, a re-run — each a new registration.

**Prerequisites, before launch, none shaped by a result:**
1. Code: `features.CLOCK_COLS`, group `clock` (`_GROUP_ORDER` after `prem`, `ALL_FEATURE_COLS[45:50]`), `features.clock_features(grid, bar_min)` (pure function of the grid), wired in `build_feature_frame` on request; `features.py`'s group comment names this registration. No `db.py`, launcher or collector change (`FEATURE_GROUPS` already passes through and is already in the go/no-go; no archive key). Tests (`tests/test_clock_features.py`, in `ml_trainer`): the layout `[45:50]` and `legacy,clock` → 24; the values at the close (an open of 23:55 → close 00:00 → `tod_sin` 0, `tod_cos` 1, `fund_sin` 0, `fund_cos` 1; 04:00 → `fund_cos` −1; a Friday 23:55 open → `is_weekend` 1, a Sunday 23:55 open → 0); a tail grid's values equal the full grid's on the shared bars (serving = training); no NaN, every value in [−1, 1]; the other groups untouched (`[42:45]` still `prem`). The repo's suite stays green.
2. **Acceptance lines in every log:** X0's `Split` line exactly (`train=3724724 val=931182 | val [2025-12-14 09:35 → 2026-09-09 20:05 UTC]`); `knob SEED=1/2/3`, `knob ARCHIVE_OI_SHIFT_MIN=5`, `knob OI_JOIN_AT_CLOSE=1`, `knob FEATURE_GROUPS=legacy,clock`; no `ARCHIVE_PREM`, `ARCHIVE_DEPTH`, `VAL_OFFSET` or `ALLOW_RECIPE_DRIFT`; 24 `Archive OI: … sha8=83c85bd7, shift_min=5` lines; `OI join: OI_JOIN_AT_CLOSE=1`; `Align age: ALIGN_AGE_FIX=0`; no `Embargo:`; `Feature groups: legacy,clock -> 24 columns (…, has_funding_oi, tod_sin, tod_cos, fund_sin, fund_cos, is_weekend)`; **no clock column in any CONSTANT list** (11/24 on ten pairs, 10/24 WLD and `_global`, 11/24 HYPE — X8″'s lists plus nothing); no `DEGENERATE SPIKE` on a clock column (bounded columns cannot spike); `Pair embedding: ON dim=8 n_pairs=12`; no `BROKEN SCALE`; the launcher's go/no-go `FEATURE_GROUPS: incumbent='legacy' this run='legacy,clock'` with the three `ARCHIVE_OI…` items, no `fold drift accepted`. A run missing any is void and re-run on the same seed.

**Cost.** CPU: an hour of code and tests, nothing to fetch. GPU: 3 runs ≈ $4.5, ~8–10 h serial, Vadim's launches; six if the §10.4 rule bites.

**Commands** (X14's block with the group renamed and the premium key dropped; after prerequisite 1 and this commit, `git push origin main` first — the launcher clones origin):
```sh
git push origin main
export CANDLE_INTERVAL=5m PAIR_EMBED_DIM=8 EARLY_STOP_PATIENCE=20
export TRAIN_HORIZONS=60,240,1440 TRAIN_PRIMARY=240
export TRAIN_PAIRS=BTCUSDT,ETHUSDT,SOLUSDT,DOGEUSDT,WLDUSDT,HYPEUSDT,ZECUSDT,1000PEPEUSDT,ADAUSDT,AVAXUSDT,LINKUSDT,XRPUSDT
export DUMP_MAX_AGE_MIN=100000
export ARCHIVE_OI=gs://fluxtrader-train-artifacts/archive/metrics_um_5m_83c85bd7.parquet
export ARCHIVE_OI_SHIFT_MIN=5 OI_JOIN_AT_CLOSE=1
unset VAL_OFFSET VAL_FRACTION TRAIN_FRACTION ALLOW_RECIPE_DRIFT SPLIT_EMBARGO ALIGN_AGE_FIX ARCHIVE_DEPTH ARCHIVE_PREM
FEATURE_GROUPS=legacy,clock SEED=1 ./scripts/gcp_train.sh --gpu 60 384   # then SEED=2, SEED=3 after each DONE
./scripts/gcp_logs.sh <run_id> > logs/X19_s1.log                         # X19_s2, X19_s3 — never --save
```

**Needed from Vadim:** nothing until Claude reports the code and tests in; then the three serial launches.

**Prerequisite 1 DONE 2026-10-23 (Claude), nothing shaped by a result — code and tests in, committed after the registration's `a96eced`.** `features.CLOCK_COLS` / group `clock` (`_GROUP_ORDER` after `prem`, `ALL_FEATURE_COLS[45:50]`, the canonical list now 50), `features.clock_features(grid, bar_min)` — a pure function of the grid, every column at the close (open + the bar), minute resolution, tz-aware or naive-as-UTC grids alike — wired in `build_feature_frame` on request like `prem`; `features.py`'s group comment names this registration. No `db.py`, launcher or collector change. **Tests `tests/test_clock_features.py`, 5 green in `ml_trainer`:** the layout `[45:50]` and `legacy,clock` → 24 with every earlier slot fixed; the values at the close (23:55 → 00:00 phase 0 on both clocks; 03:55 → 04:00 `fund_cos` −1, `tod_cos` 0.5; 07:55 → 08:00 a settlement; 11:55 → 12:00 `tod_cos` −1); the weekend flag at the close (Friday 23:55 → 1, Sunday 23:55 → 0, Saturday noon → 1); naive and aware grids equal, a 15m bar's close at open + 15; a 500-bar tail equal to the full grid on the shared bars to 0, every value finite in [−1, 1], every column varying, the 8-hour and 24-hour periods exact (96 / 288 bars). `test_prem_features`, `test_depth_features`, `test_flow_features` unchanged and green. **Smoke through `build_feature_frame` itself** (synthetic 5m candles, every other loader empty, `FEATURE_GROUPS=legacy,clock`): 24 columns + close, the full frame and a 200-bar tail frame equal on the clock columns, `is_weekend` flipping at the Friday 23:55 open (whose close is Saturday 00:00). The serve path is not touched — nothing to touch: serving builds the same frame from the checkpoint's recorded `feature_cols`.

**Launch block (Vadim), after `git push origin main` — the launcher clones origin, local main is ahead:**
```sh
git push origin main
export CANDLE_INTERVAL=5m PAIR_EMBED_DIM=8 EARLY_STOP_PATIENCE=20
export TRAIN_HORIZONS=60,240,1440 TRAIN_PRIMARY=240
export TRAIN_PAIRS=BTCUSDT,ETHUSDT,SOLUSDT,DOGEUSDT,WLDUSDT,HYPEUSDT,ZECUSDT,1000PEPEUSDT,ADAUSDT,AVAXUSDT,LINKUSDT,XRPUSDT
export DUMP_MAX_AGE_MIN=100000
export ARCHIVE_OI=gs://fluxtrader-train-artifacts/archive/metrics_um_5m_83c85bd7.parquet
export ARCHIVE_OI_SHIFT_MIN=5 OI_JOIN_AT_CLOSE=1
unset VAL_OFFSET VAL_FRACTION TRAIN_FRACTION ALLOW_RECIPE_DRIFT SPLIT_EMBARGO ALIGN_AGE_FIX ARCHIVE_DEPTH ARCHIVE_PREM
FEATURE_GROUPS=legacy,clock SEED=1 ./scripts/gcp_train.sh --gpu 60 384   # then SEED=2, SEED=3 after each DONE
./scripts/gcp_logs.sh <run_id> > logs/X19_s1.log                         # X19_s2, X19_s3 — never --save
```
After each DONE Claude fetches the log, checks every acceptance line (prerequisite 2), and reads the family after the third. **Needed from Vadim: `git push origin main`, then the three serial launches.**

**Seed 1 DONE and ACCEPTED, read 2026-10-23 (`logs/X19_s1.log`, run `20261023T061835Z`, git `7784e77` — the prerequisite-1 commit, after the registration's `a96eced`; 2026-10-23 06:32 → 09:25 UTC, 2 h 53 min; the bucket lists exactly this one run after X14 s3; early stop at 24 epochs, no sel-score improvement after epoch 4). No verdict until the third seed — the numbers, and what they already fix.**

- **Acceptance (prerequisite 2), ✅ every item by the log's own lines:** X0's `Split` line exactly (`train=3724724 val=931182 | val [2025-12-14 09:35 → 2026-09-09 20:05 UTC]`); `knob SEED=1`, `knob ARCHIVE_OI_SHIFT_MIN=5`, `knob OI_JOIN_AT_CLOSE=1`, `knob FEATURE_GROUPS=legacy,clock`; no `ARCHIVE_PREM`, `ARCHIVE_DEPTH`, `VAL_OFFSET` or `ALLOW_RECIPE_DRIFT` knob; 24 `Archive OI: … sha8=83c85bd7, shift_min=5` lines (twelve by train, twelve by eval); `OI join: OI_JOIN_AT_CLOSE=1`; `Align age: ALIGN_AGE_FIX=0`; no `Embargo:`; `Feature groups: legacy,clock -> 24 columns (…, has_funding_oi, tod_sin, tod_cos, fund_sin, fund_cos, is_weekend)`; CONSTANT lists **11/24 on eleven pairs (HYPE among them), 10/24 WLD and `_global`** — X8″'s lists plus nothing, **no clock column in any**; `DEGENERATE SPIKE` only on `hl_range` (BTC, ETH, DOGE, 1000PEPE, ADA, AVAX) and WLD's `has_funding_oi` — X8″'s own lines, none on a clock column; `Pair embedding: ON dim=8 n_pairs=12`; no `BROKEN SCALE`; checkpoint `m2_multi_20261023T061835Z_7784e77b.pt` pushed, `eval_preds.parquet` beside it in the bucket. The launcher's go/no-go printed to the launching terminal, not into the fetched log (as X14 recorded) — Vadim's launch, not re-checked here.

| run | run id | epochs | all-epoch mean LB | plateau n / mean | selected | cov 0.02 gross bps/trade, 240m (trades) |
|---|---|---:|---|---|---|---:|
| X19 s1 | `20261023T061835Z` | 24 | **0.5158** | **4** / 0.5160 — under 15, **fallback** | ep 4 (0.5387) | +1.56 (899) |

- **The seed: plateau 4 epochs** — `loss_va` bottoms at **epoch 1** (1.0433), is within 0.02 through epoch 4 (1.0573) and at 1.1221 by epoch 5 (1.37 by 24); `loss_tr` never holds: 1.7303 → 1.7208 → 1.7028 → 1.6705 → 1.5786 → 1.4531 by epoch 6, 1.29 by 9, 1.16 by 24. **The registered fallback fires on this seed alone: the whole X19 read moves to all-epoch means** (the control's own fallback reading, 0.5242), whatever s2 and s3 do. All-epoch mean **0.5158** over 24 epochs (sd 0.0130); selected epoch 4 (LB 0.5387, +0.0229 = 1.76 sd over the mean — an order statistic).
- **Against the control (X8″₆: 0.5242 all-epoch; 0.5323 plateau):** s1 is **−0.0084** on the reading now in force — under the control's mean, inside its own seeds' span (0.5161 … 0.5289) at the bottom edge; on plateau means −0.0163, under the control's weakest (0.5252). **What this fixes before s2 and s3: MOVED is no longer reachable** (the every-seed clause). **FLAT against WORSE is the family mean of three on all-epoch means: FLAT iff s2 + s3 average > 0.5164 (family > 0.5162 = control − 0.008), WORSE at or under.** Both open; both license the same thing (the group closed, nothing served).
- **The central side-question, answered on one seed and the wrong way: the plateau is the shortest in the record.** The registration said a deterministic group *should not* shorten the plateaus, and that if it did "the memorisation story is not about noise". Four epochs against the control's 21–26, X8c″'s 15–18 and X14's 21 / 16 / 7 — the sharpest departure any added group has shown, from five bounded columns with no noise in them. One reading, not tested here and not a verdict: a deterministic clock is not un-memorisable, it is a *key* — time of day and the weekend flag, beside the 32-hour price path already in the window, let the encoder index the training set by calendar position rather than learn from it. If s2 and s3 repeat the shape, the "noisy columns memorise" account of the five earlier failures has to be rewritten as "any added column memorises". Recorded beside; the registered reading stands.
- **Secondary, s1 alone:** cov-0.02 gross on the 240m head **+1.56 bps on 899 trades** (net at 14 bps −12.44, at 5 bps −3.44; the control +17.5 on 5,365; X14's weakest seed +4.74); dir_acc at cov 0.02 **0.535** on the identical 18,624 gated bars (lb 0.526; X8″ s1–s3 0.599 / 0.579 / 0.576; X14 0.567 / 0.575 / 0.546); brier 0.2597 (the top bin [0.9, 1.0] empirical up-rate 0.173 on 248 bars); side split at cov 0.05 **up 0.501 / down 0.589** — the edge is one-sided; book-era split at cov 0.05 book 0.484 (n_dir 4,212) / pre-book 0.550; **walk-forward quarters at cov 0.05 lb 0.573 / 0.533 / 0.494 / 0.471 — monotone decay across the val window**, the latest quarter under a coin flip; the served gate at cov 0.02 takes 5.4 % of BTC's bars, 4.4 % of ETH's, 2.6 % ADA, 2.4 % LINK, 2.2 % XRP, ≤ 1.9 % elsewhere (WLD 0.2 %, HYPE 0.5 %). The hour-of-day and weekend share of the cov-0.02 trades against the control's — the registered described-beside item — is read at the family, from this run's `eval_preds.parquet` and the control's six, not here.

**Needed from Vadim: the s2 launch as registered (`SEED=2`, the block above), then s3.** The fallback and the every-seed clause are already decided by s1; what s2 and s3 add is the FLAT / WORSE label (same licence either way) and the one open question — whether the 4-epoch plateau is the group's or the seed's.

**Seed 2 DONE and ACCEPTED, read 2026-10-24 (`logs/X19_s2.log`, run `20261023T162031Z`, git `7784e77` — the same commit as s1; 2026-10-23 16:27 → 21:51 UTC, 5 h 24 min; the bucket lists exactly this one run after s1, `md5` differs from s1's; early stop at 47 epochs, no sel-score improvement after epoch 27). No verdict until the third seed.**

- **Acceptance (prerequisite 2), ✅ every item by the log's own lines:** X0's `Split` line exactly; `knob SEED=2`, `knob ARCHIVE_OI_SHIFT_MIN=5`, `knob OI_JOIN_AT_CLOSE=1`, `knob FEATURE_GROUPS=legacy,clock`; no `ARCHIVE_PREM`, `ARCHIVE_DEPTH`, `VAL_OFFSET` or `ALLOW_RECIPE_DRIFT` knob; 24 `Archive OI: … sha8=83c85bd7, shift_min=5` lines; `OI join: OI_JOIN_AT_CLOSE=1`; `Align age: ALIGN_AGE_FIX=0`; no `Embargo:`; `Feature groups: legacy,clock -> 24 columns (…, is_weekend)`; CONSTANT lists 11/24 on eleven pairs, 10/24 WLD and `_global`, **no clock column in any**; `DEGENERATE SPIKE` only on `hl_range` (BTC, ETH, DOGE, 1000PEPE, ADA, AVAX) and WLD's `has_funding_oi` — s1's lines exactly; `Pair embedding: ON dim=8 n_pairs=12`; no `BROKEN SCALE`; checkpoint `m2_multi_20261023T162031Z_7784e77b.pt` pushed, `eval_preds.parquet` beside it. The launcher's go/no-go printed to the launching terminal, as before.

| run | run id | epochs | all-epoch mean LB | plateau n / mean | selected | cov 0.02 gross bps/trade, 240m (trades) |
|---|---|---:|---|---|---|---:|
| X19 s1 | `20261023T061835Z` | 24 | **0.5158** | **4** / 0.5160 — under 15, **fallback** | ep 4 (0.5387) | +1.56 (899) |
| X19 s2 | `20261023T162031Z` | 47 | **0.5204** | **7** / 0.5093 — under 15, **fallback** | ep 27 (0.5498) | +0.58 (1,248) |
| family of two | | | **0.5181** | | | pooled **+0.99** (2,147) |

- **The seed: plateau 7 epochs** — `loss_va` bottoms at **epoch 6** (1.0422), is within 0.02 through epoch 7 (1.0480), 1.0732 at 8, 1.15 at 9, 1.44 by 47; `loss_tr` holds at 1.72–1.73 through epoch 6, then 1.7042 → 1.6728 → 1.5633 → 1.4404 (epochs 7–10), 1.13 by 47. The all-epoch mean **0.5204** over 47 epochs (sd 0.0144); selected epoch 27 (LB 0.5498, +0.0294 = 2.04 sd over the mean — an order statistic, and deep in the overfit region). **The plateau epochs score *under* the run's mean here (0.5093 against 0.5204):** epochs 21–33, with `loss_va` at 1.34–1.42, carry LBs of 0.52–0.55 while the seven plateau epochs carry 0.499–0.525. Recorded as a fact of this seed, no reading attached: the registered statistic is the all-epoch mean under the fallback, and it is read as written.
- **Against the control (X8″₆: 0.5242 all-epoch; 0.5323 plateau):** s2 is **−0.0038** on the reading in force — under the control's mean, inside its seeds' span (0.5161 … 0.5289); on plateau means −0.0230, under the control's weakest (0.5252) and the lowest plateau mean in the X19 / X14 record. **Family of two 0.5181 (−0.0061).** MOVED unreachable since s1. **FLAT iff s3's all-epoch mean > 0.5124 (family > 0.5162 = control − 0.008), WORSE at or under.** For scale: no X14 or X19 seed has read under 0.5153 on all-epoch means, so FLAT is the likelier label; the same licence either way (the group closed, nothing served).
- **The side-question, second seed, the same way: plateau 7** against the control's 21–26 — two of two X19 seeds at or under 7, with X14 s3 the only other run in the record under 15. The shape is the group's, not the seed's, unless s3 says otherwise; the reading recorded under s1 (the clock as a lookup key beside the price path) stands as one reading, not a verdict.
- **Secondary, s2 alone:** cov-0.02 gross on the 240m head **+0.58 bps on 1,248 trades** (net at 14 bps −13.42, at 5 bps −4.42; cov 0.05 +2.88 on 2,538; the control +17.5 on 5,365); **pooled s1 + s2 +0.99 on 2,147** — MOVED-BUT-NOT-EARNING territory were MOVED still reachable; dir_acc at cov 0.02 **0.556** (lb 0.547) on the identical 18,624 gated bars (s1 0.535); brier **0.3768** on the 510,509 moved bars (s1 0.2597) — the calibration table is flat at an empirical up-rate of 0.477–0.503 in every bin, with 228k of the moved bars in the two extreme bins: the directional head is confident and uninformative on the moved bars as a whole, and the cov-0.02 edge lives in the gate's top slice alone; side split at cov 0.05 up 0.550 / down 0.561 (s1 one-sided 0.501 / 0.589); book-era split at cov 0.05 book 0.522 (n_dir 3,520) / pre-book 0.561 (s1 0.484 / 0.550); **walk-forward quarters at cov 0.05 lb 0.545 / 0.522 / 0.588 / 0.523** — not s1's monotone decay, the third quarter the best; the served gate at cov 0.02 takes 4.5 % of BTC's bars, 3.1 % ETH, 2.6 % LINK, 2.3 % AVAX, 2.1 % ADA, 1.9 % DOGE and XRP, 1.5 % ZEC, 1.4 % SOL, 1.3 % 1000PEPE, 1.0 % HYPE, 0.5 % WLD — less concentrated than s1 (BTC 5.4 %, ETH 4.4 %). The hour-of-day and weekend share of the cov-0.02 trades is read at the family from the three `eval_preds.parquet` files against the control's six, after s3.

**Needed from Vadim: the s3 launch as registered (`SEED=3`, the block above) — the last one.** What s3 adds is the FLAT / WORSE label (same licence) and the third plateau length.

**Seed 3 DONE and ACCEPTED, read 2026-10-25 (`logs/X19_s3.log`, run `20261024T042724Z`, git `7784e77` — the same commit as s1 and s2; 2026-10-24 04:35 → 08:14 UTC, 3 h 39 min; the bucket lists exactly this one run after s2; the three logs' md5 distinct; early stop at 31 epochs, no sel-score improvement after epoch 11). The family is complete — the verdict is below.**

- **Acceptance (prerequisite 2), ✅ every item by the log's own lines:** X0's `Split` line exactly; `knob SEED=3`, `knob ARCHIVE_OI_SHIFT_MIN=5`, `knob OI_JOIN_AT_CLOSE=1`, `knob FEATURE_GROUPS=legacy,clock`; no `ARCHIVE_PREM`, `ARCHIVE_DEPTH`, `VAL_OFFSET` or `ALLOW_RECIPE_DRIFT` knob; 24 `Archive OI: … sha8=83c85bd7, shift_min=5` lines; `OI join: OI_JOIN_AT_CLOSE=1`; `Align age: ALIGN_AGE_FIX=0`; no `Embargo:`; `Feature groups: legacy,clock -> 24 columns (…, is_weekend)`; CONSTANT lists 11/24 on eleven pairs, 10/24 WLD and `_global`, **no clock column in any**; `DEGENERATE SPIKE` only on `hl_range` (BTC, ETH, DOGE, 1000PEPE, ADA, AVAX) and WLD's `has_funding_oi` — s1's and s2's lines exactly; `Pair embedding: ON dim=8 n_pairs=12`; no `BROKEN SCALE`; checkpoint `m2_multi_20261024T042724Z_7784e77b.pt` pushed, `eval_preds.parquet` beside it. The launcher's go/no-go printed to the launching terminal, as before.

| run | run id | epochs | all-epoch mean LB | plateau n / mean | selected | cov 0.02 gross bps/trade, 240m (trades) |
|---|---|---:|---|---|---|---:|
| X19 s1 | `20261023T061835Z` | 24 | **0.5158** | **4** / 0.5160 — under 15, **fallback** | ep 4 (0.5387) | +1.56 (899) |
| X19 s2 | `20261023T162031Z` | 47 | **0.5204** | **7** / 0.5093 — under 15, **fallback** | ep 27 (0.5498) | +0.58 (1,248) |
| X19 s3 | `20261024T042724Z` | 31 | **0.5112** | **12** / 0.5182 — under 15, **fallback** | ep 11 (0.5606) | +25.75 (1,181) |
| **family of three** | | | **0.5158** | 0.5145 | | pooled **+9.78** (3,328) |
| control X8″₆ | six runs | | **0.5242** | 0.5323 (plateaus 21–26) | | **+17.5** (5,365) |

- **The seed: plateau 12 epochs** — the longest of the three, still under 15 — `loss_va` bottoms at **epoch 11** (1.0422), is within 0.02 through epoch 12 (1.0583), 1.1087 at 13, 1.24 by 15, 1.37 by 31; `loss_tr` holds at 1.71–1.73 through epoch 11, then 1.7015 → 1.6065 → 1.4617 → 1.3703 (epochs 12–15), 1.17 by 31. All-epoch mean **0.5112** over 31 epochs (sd 0.0156) — the lowest X19 seed; plateau mean 0.5182 (the plateau epochs score *above* the run's mean here, the reverse of s2). Selected epoch 11 (LB 0.5606, +0.0495 = 3.12 sd over the mean — an order statistic) is the last plateau epoch, where the `loss_va` minimum sits — which is why this seed's secondary is the family's strongest: the evaluated checkpoint is on the plateau, s2's (epoch 27) was deep in the overfit region.

**VERDICT — WORSE.** The registered gate on the registered fallback (every X19 plateau under 15 — 4 / 7 / 12): the family of three on all-epoch means **0.5158** (0.5158 / 0.5204 / 0.5112) against X8″₆'s **0.5242** → **−0.0084, at or under −0.008 → WORSE**; s3's 0.5112 is under the 0.5124 the s2 read fixed. On plateau means the same label (0.5145 against 0.5323, −0.0178, every seed under the control's weakest 0.5252). The margin to the FLAT boundary is 0.0004 — a fifth of one SE; WORSE and FLAT carry the same licence and the label is read as written. **The group is closed (§5 row); nothing served changes.** The recorded expectation was FLAT to a small MOVED; the stated way it would fail (the encoder already extracts the daily phase from the volume cycle) is not what the plateaus and the gate's hour profile below show.

- **Secondary, s3 alone and pooled:** cov-0.02 gross on the 240m head **+25.75 bps on 1,181 trades** (net at 14 bps +11.75, at 5 bps +20.75; cov 0.05 +9.01 on 2,426) — above the control's +17.5 on this one seed, after s1's +1.56 and s2's +0.58; **pooled three seeds +9.78 on 3,328** (the control +17.5 on 5,365) — under the control, on the widest between-seed range of any family in the record (+0.58 … +25.75). dir_acc at cov 0.02 **0.599** (lb 0.590) on the identical 18,624 gated bars (s1 0.535, s2 0.556; X8″ s1 0.599); brier **0.2525** on the 510,509 moved bars (s1 0.2597, s2 0.3768), the upper bins informative (empirical up-rate 0.543 / 0.617 / 0.771 in [0.6, 0.7) / [0.7, 0.8) / [0.8, 0.9) against mean_pred 0.637 / 0.735 / 0.835 — s2's flat table is not the group's); side split at cov 0.05 **up 0.594 / down 0.487** — one-sided again, on the *opposite* side from s1's 0.501 / 0.589; book-era split at cov 0.05 book 0.593 (n_dir 3,484) / pre-book 0.561; walk-forward quarters at cov 0.05 lb **0.556 / 0.604 / 0.484 / 0.554** — the third quarter under a coin flip (s1 decayed monotonically, s2 peaked in that quarter: three seeds, three shapes); the served gate at cov 0.02 takes 3.8 % of DOGE's bars, 3.4 % XRP, 3.1 % BTC and ETH, 2.0 % ADA, 1.8 % LINK, 1.6 % 1000PEPE, 1.5 % SOL, 1.3 % ZEC, 1.0 % AVAX, 0.7 % HYPE, 0.5 % WLD.
- **The side-question, answered on three seeds the same way: plateaus 4 / 7 / 12 against the control's 21–26** — every X19 seed under 15 and under the control's shortest; the record's only other sub-15 plateau is X14 s3's 7. A deterministic group with nothing in it to memorise shortened the plateaus more than every noisy group did (X8c″ 15–18, X14 21 / 16 / 7). **The reading recorded under s1 stands on three seeds:** the clock is a *key* — beside the 32-hour price path, time of day and the weekend flag let the encoder index the training set by calendar position instead of learning from it — so the "noisy columns memorise" account of the five earlier failures reads, on this evidence, as "any added column memorises"; X21's column dropout (BACKLOG, parked) is the one arm aimed at exactly that. Recorded beside as a reading; nothing in §0 is rewritten on it.
- **The hour-of-day and weekend share of the cov-0.02 gated bars, X19's three against X8″'s six — the registered described-beside item, read 2026-10-25 from the nine `eval_preds.parquet` files** (`ml/train/output/probe/clock_hours.py` in `ml_analysis`, the dumps under `output/eval_dumps/`; the top 2 % of the 931,182 val bars by confidence on the 240m head, 18,624 bars a run — the log's fixed-coverage slice, whose dir_acc the probe reproduces to the digit; the bar's open hour, UTC; all val bars are uniform by hour and 28.4 % weekend). **The gate moved toward particular hours — and toward different hours on each seed.** Departure from uniform (L1 distance of the 24 hour shares): X19 **0.65 / 0.43 / 0.73** against the control's 0.11–0.35 (mean 0.21); the most-populated hour holds **11.1 / 9.0 / 14.9 %** of a seed's gated bars against the control's 5.1–7.7 % (uniform 4.2 %). Family mean by hour: X19 peaks at 16–17 UTC (8.7 / 9.1 %) and empties 03–09 UTC (1.2–1.9 %); the control's profile stays within 2.9–6.2 %, peaking 17–19 UTC. By 8-hour block (00–08 / 08–16 / 16–24) the seeds disagree: s1 **0.12 / 0.52 / 0.36**, s2 0.20 / 0.38 / 0.43, s3 **0.30 / 0.17 / 0.53** (the control's six within 0.26–0.34 / 0.26–0.32 / 0.34–0.45). Funding phase (2-hour bins after a 00 / 08 / 16 settlement): s3 puts **49.8 %** of its gated bars in the first two hours after a settlement, s1 21.6 %, s2 23.2 % (the control 24.9–29.2 %). Weekend share **18.2 / 21.5 / 32.9 %** (mean 24.2 %) against the control's 21.3–32.1 % (mean 24.9 %) — not moved as a family; the seeds span the control's whole range. Where the mass went it did not earn: gross bps on the gated bars by block, X19 **+32.7 / −9.0 / +7.4** (s1 +38.3 / −1.1 / −1.7, s2 +22.3 / −25.4 / +5.2, s3 +37.4 / −0.6 / +18.5) against the control's +39.3 / +8.3 / +16.0 — the X19 gate's extra mass sits at 12–17 UTC, the block where neither family earns. One reading, the same as the plateau one: each seed learned its own calendar lookup, not a shared hour effect — a real hour effect would have put three seeds on the same hours. The policy-level hour-of-day filter (WALKFORWARD §9.2, +3.84 [−9.5, +17.2]) is untouched by this: it reads the served checkpoint's trades, not this group.

**Needed from Vadim: nothing — X19 is closed, no GPU launch is pending.** The parked plan (X20–X24, BACKLOG rows) waits on its triggers; X21 (column dropout) is the one row this read bears on.

#### X21 — column dropout at the model's input, with the first from-scratch control (X21-C: X8″'s recipe under `SPLIT_EMBARGO=1 ALIGN_AGE_FIX=1`). WRITTEN 2026-10-29 on Vadim's "Let's go with X20/X21" (BACKLOG rows X20 / X21, the 2026-10-23 plan), before any code was written or any number read. 🔵 **REGISTERED 2026-10-29; X21-C RUN 2026-10-29→30 and READ 2026-10-30 — Q1 FLAT (−0.0009 on plateau means, −0.0027 all-epoch; the X21-C block below); X21-C is the control. X21a s1–s3 DONE and ACCEPTED, read 2026-11-01 — Q2 FLAT (plateaus 25 / 30 / 25, plateau means 0.5236 / 0.5308 / 0.5314, family 0.5286 against X21-C's 0.5314 → −0.0028; all-epoch 0.5272 against 0.5215, +0.0057, the same label); dropout alone neither moved the score nor shortened the plateaus. The first s3 (`20261031T133115Z`) VOID — launched without the exports (`logs/X21a_s3_void.log`); the re-run `20261101T023246Z` is the accepted s3. X21b s1–s3 DONE and ACCEPTED, read 2026-11-03 — **Q3 DOES NOT SURVIVE: plateaus 21 / 7 / 25** (s2 under 15), the score FLAT on the registered fallback (all-epoch family 0.5192 against X21-C's 0.5215, −0.0023; plateau means 0.5234 against 0.5314 described); **X21 CLOSED** (§5 row), X22 / X24 stay parked with their trigger unmet, nothing served changes, no launch pending (the X21b block below).** X20 is NOT registered here — see "X20, examined" at the end of this block (a decision for Vadim).

**Plain language first.** Every feature group added to M2 since X8 has died the same way: the validation loss bottoms out early (plateaus 4–18 epochs against the control's 21–26) and the run spends the rest of its epochs fitting the training set. The record called this "noisy columns memorise"; X19 showed that five deterministic clock columns with nothing in them to memorise shortened the plateaus *more* than any noisy group, so the honest reading is now "any added column memorises": beside the 32-hour price path, one more column lets the encoder index the training set by position instead of learning from it. Column dropout is the one training-side change aimed at exactly that mechanism: during training only, each sample has every input column zeroed in its entirety (the whole 384-bar slice) with probability p, independently per column, so no column can be the key the encoder indexes by — it must carry what it carries on the bars where it is present, and the model must still work when it is absent. At evaluation and serving nothing is dropped. The group chosen to re-add under it is the **flow ratios** (`ls_global`, `ls_top`, `taker_ratio`, `has_flow`), the closed group with the best record (X8b FLAT, +0.007 on the fallback; plateaus 13 / 21 / 15). **The control is retrained from scratch** because the arms change the training recipe, and because two hygiene knobs have waited since September for exactly this moment: X5's `SPLIT_EMBARGO=1` (the last 288 bars of train, whose 1440m labels are built from validation prices, dropped — 24 h) and `ALIGN_AGE_FIX=1` (unit-aware staleness ages, so the `has_*` caps fire as designed). Both go ON in the control and in every arm; X8″'s six seeds, trained with both off, are no longer a matched control for anything in this family. **Record check (2026-10-29):** §5's "add regularization and retry the feature set" was withdrawn on R1's evidence (a 25-column arm whose best epoch never reached the control's best loss — regularisation cannot fix that); the new evidence is X19's plateaus on a group that cannot be memorised, and this is not a `DROPOUT` (head) arm but input-column dropout, which the record has never run. `SPLIT_EMBARGO` and `ALIGN_AGE_FIX` have no run either (X5's row; "staleness caps never fired"; both "ON in the first family whose control is retrained from scratch").

**Questions, with the recorded expectations.** (Q1, the hygiene read) Does X8″'s recipe under the two knobs score as X8″'s six seeds did? **Expectation: FLAT** — the embargo removes 0.1 % of train, the fix changes a few masks. (Q2) Does column dropout alone move the score? **Expectation: FLAT**, plateaus no shorter than the control's. (Q3, the question that matters) **Does a closed group survive its plateau under dropout** — do the three `legacy,flow` seeds hold their plateaus to the control's length instead of leaving at 4–18 epochs — and what does the score do then? **Expectation: the plateaus hold (≥ 15 on every seed), the score FLAT against the control**; the recorded way it fails is that the plateaus shorten anyway, which would say the memorisation is not about the input pathway and closes the "feed the series differently" reopener in §5.

**Recipe: three arms, X8″'s recipe otherwise, three seeds each, nine runs.**
- **X21-C, the control:** `FEATURE_GROUPS=legacy` (19 columns), `SPLIT_EMBARGO=1 ALIGN_AGE_FIX=1`, `COL_DROPOUT_P` unset (0). Logs `logs/X21C_s{1,2,3}.log`.
- **X21a:** X21-C plus `COL_DROPOUT_P=0.15`. Logs `logs/X21a_s{1,2,3}.log`.
- **X21b:** X21a plus `FEATURE_GROUPS=legacy,flow` (23 columns; the flow group from the same archive parquet, `account_shift_min=5` as X8b). Logs `logs/X21b_s{1,2,3}.log`.
- **Column dropout, defined once:** in the training loop only, before the forward pass, each sample's input `[T, F]` is multiplied by a per-sample, per-column Bernoulli(1 − p) mask broadcast over `T` — a dropped column is zero on every bar of that sample (zero is the normalised mean). **No rescaling** of the kept columns (the model sees present columns at their serving scale at train time; inverted-dropout scaling would put an 18 % train/serve scale gap on every input). **Every column is droppable**, masks included (`has_funding_oi`, `has_flow` …) — a dropped mask reads as "unknown", which is the point. p = **0.15**, one setting (§5: no sweep; 0.1–0.2 is the row's range, the midpoint is taken). The model class is unchanged; eval and serve never see a mask; the knob is recorded in the checkpoint `meta` (`col_dropout_p`) and printed as `Col dropout: COL_DROPOUT_P=0.15 (per-sample, whole-column, no rescale)` / `=0 (off)`.
- Everything else X8″'s: pinned snapshot `20260913T050118Z`, `ARCHIVE_OI` + `ARCHIVE_OI_SHIFT_MIN=5 OI_JOIN_AT_CLOSE=1`, 12 pairs, `--gpu 60 384`, `PAIR_EMBED_DIM=8 EARLY_STOP_PATIENCE=20`, no `ARCHIVE_PREM` / `ARCHIVE_DEPTH`, no fold variables. Git at or after the code commit that follows this registration. No other knob. **Launch order: X21-C s1–s3, then X21a s1–s3, then X21b s1–s3**, strictly serial (one GPU VM at a time); each log fetched and accepted before the next launch.

**Statistic, fallback, gates — X8's, against X21-C.** Per run the plateau-restricted mean of the per-epoch cov-0.05 Wilson-LB on the 240m head (§0.3's awk) and the all-epoch mean; family means of three. **Fallback:** any plateau under 15 epochs in a comparison → both families on the all-epoch mean, said so. SE for 3 vs 3 ≈ 0.0032 · √(2/3) = 0.0026; the bar stays **±0.008**.
- **Q1:** X21-C − X8″₆ (0.5323 plateau / 0.5242 all-epoch) by the X8 gate (≥ +0.008 and every seed above → MOVED; (−0.008, +0.008) → FLAT; ≤ −0.008 → WORSE). **Whatever Q1 reads, X21-C is the control for Q2 and Q3** — the arms are compared with the family trained the same way, never with X8″₆.
- **Q2:** X21a − X21-C by the same gate.
- **Q3, two parts.** (i) **Plateau survival**: the plateau length of every X21b seed, by §0.3's definition (the epochs through the validation-loss minimum). **Survives iff all three X21b plateaus are ≥ 15 epochs**; the described comparison is X21-C's own three and the record's added-column 4–18 (X8b's 13 / 21 / 15 for this very group without dropout). (ii) **Score**: X21b − X21-C by the gate, read on plateau means if (i) survives and on all-epoch means otherwise.
- **Secondary, every arm:** pooled cov-0.02 gross bps/trade on the 240m head against X21-C's own pooled figure (X8″₆'s +17.5 on 5,365 recorded beside); MOVED more than 5 bps under the control is MOVED-BUT-NOT-EARNING and licenses nothing.
- **Described beside, no verdict:** X21a's plateaus against X21-C's (dropout alone should not shorten them); the `Embargo:` dropped count; the CONSTANT lists under `ALIGN_AGE_FIX=1` against X8″'s 11/19 (a change there is the fix at work, recorded, not a defect — except a flow column CONSTANT on X21b, which voids the run as it did on X8b); dir_acc at cov 0.02 on the identical gated bars; brier and the calibration table; the served gate's per-pair concentration.

**What each outcome licenses.**
- Q3 survives (all three ≥ 15) and the score FLAT or better → **"an added column can survive its plateau under dropout" is established**, which is the revival trigger written on X22 (the trade columns as kline aggregates) and X24 (the liquidation snapshots): each may be *registered* in its own block, under dropout, against X21-C. Column dropout becomes part of the recipe for any future group's arm, stated in that group's registration.
- Q3 does not survive (any X21b plateau under 15) → **X21 is closed** (§5 row): the memorisation shape is not an input-pathway effect; X22 and X24 stay parked with their trigger unmet and the "feed the series differently" reopener closes with it. Q2 and Q1 are still read and recorded.
- Any arm MOVED against X21-C (≥ +0.008, every seed above) → the WALKFORWARD §10.4 path: fold certification under `ALLOW_RECIPE_DRIFT=1`, three more seeds if the margin is under one SE, and — because every member of this family carries `ALIGN_AGE_FIX=1`, which is **bound at serve time from the meta** and changes when the `has_*` masks zero a stale row — a serving acceptance of its own (a §4.5-style read of the served masks against the trained ones) before any promotion. Dropout itself needs nothing at serve.
- Q1 WORSE → the two knobs are read as costing score; recorded, the family still stands on X21-C; whether the knobs stay in future controls is a decision for Vadim, not this block's.
- 🔴 Not licensed: another p, a rescaled variant, dropout restricted to a subset of columns, dropout on another closed group (depth, prem, clock, market, multiscale) without its own registration, a longer patience, a re-run of any seed that passed acceptance, and X20 in any form (below).

**Prerequisites, before launch, none shaped by a result:**
1. Code: `config.COL_DROPOUT_P` (float, default `0`, off = today's loop exactly); `models.multi_horizon.column_dropout(x, p, generator=None)` — a pure function on a `[B, T, F]` tensor, per-sample per-column Bernoulli mask over `T`, no rescaling, identity at p = 0; applied in `train_m2.py`'s training loop to `xb` before `model.forward_all` when p > 0 and nowhere else; the `Col dropout:` line and `meta["col_dropout_p"]`; `COL_DROPOUT_P` on `scripts/gcp_train.sh`'s passthrough list and in the go/no-go's `_recipe_cmp` (incumbent `0`), and `SPLIT_EMBARGO` added to the same `_recipe_cmp` (it was never compared; the drift must print). Tests (`tests/test_col_dropout.py`, in `ml_trainer`): p = 0 is the identity; shape preserved; a dropped column is zero on every bar of that sample and only there; kept values are unchanged (no rescale); the drop rate over many samples is within 0.01 of p; masks differ between samples; the same generator seed gives the same mask; the model's `eval()` forward is untouched by the knob. The repo's suite stays green.
2. **Acceptance lines in every log:** the `Split` line with **val exactly X0's** (`val=931182 | val [2025-12-14 09:35 → 2026-09-09 20:05 UTC]`) and **train = 3724724 − n**, where n is the `Embargo: SPLIT_EMBARGO=1 dropped n train samples within 288 bars (1440 min) of val start` line's count (n ≤ 3,456 = 288 × 12); `Align age: ALIGN_AGE_FIX=1 (unit-aware; pandas 3.0.x)`; `knob SEED=1/2/3`, `knob SPLIT_EMBARGO=1`, `knob ALIGN_AGE_FIX=1`, `knob ARCHIVE_OI_SHIFT_MIN=5`, `knob OI_JOIN_AT_CLOSE=1`, `knob FEATURE_GROUPS=legacy` (X21-C, X21a) / `legacy,flow` (X21b), `knob COL_DROPOUT_P=0.15` on X21a / X21b and absent on X21-C; `Col dropout: COL_DROPOUT_P=0.15 (per-sample, whole-column, no rescale)` on the arms, `Col dropout: COL_DROPOUT_P=0 (off)` on the control; no `ARCHIVE_PREM`, `ARCHIVE_DEPTH`, `VAL_OFFSET` or `ALLOW_RECIPE_DRIFT`; twelve `Archive OI: … sha8=83c85bd7, shift_min=5` lines, and on X21b twelve `Archive flow … account_shift_min=5` lines beside them; `OI join: OI_JOIN_AT_CLOSE=1`; `Feature groups: legacy -> 19 columns` / `legacy,flow -> 23 columns`; the CONSTANT lists recorded (no flow column in any, on X21b); `Pair embedding: ON dim=8 n_pairs=12`; no `BROKEN SCALE`; the launcher's go/no-go listing the drift items `ARCHIVE_OI`, `ARCHIVE_OI_SHIFT_MIN`, `OI_JOIN_AT_CLOSE`, `ALIGN_AGE_FIX`, `SPLIT_EMBARGO`, plus `COL_DROPOUT_P` on the arms and `FEATURE_GROUPS` on X21b, no `fold drift accepted`; checkpoint pushed; md5 distinct across the family. A run missing any is void and re-run on the same seed.

**Cost.** CPU: two hours of code and tests, nothing to fetch. GPU: **9 runs ≈ $13.5, ~3 days serial** at 4–5 h a run, Vadim's launches; twelve if X20 is kept (below); more only if §10.4 bites.

**Commands** (X19's block with the group and the two knobs changed; after prerequisite 1 and its commit, `git push origin main` first — the launcher clones origin):
```sh
git push origin main
export CANDLE_INTERVAL=5m PAIR_EMBED_DIM=8 EARLY_STOP_PATIENCE=20
export TRAIN_HORIZONS=60,240,1440 TRAIN_PRIMARY=240
export TRAIN_PAIRS=BTCUSDT,ETHUSDT,SOLUSDT,DOGEUSDT,WLDUSDT,HYPEUSDT,ZECUSDT,1000PEPEUSDT,ADAUSDT,AVAXUSDT,LINKUSDT,XRPUSDT
export DUMP_MAX_AGE_MIN=100000
export ARCHIVE_OI=gs://fluxtrader-train-artifacts/archive/metrics_um_5m_83c85bd7.parquet
export ARCHIVE_OI_SHIFT_MIN=5 OI_JOIN_AT_CLOSE=1
export SPLIT_EMBARGO=1 ALIGN_AGE_FIX=1                                   # the two hygiene knobs, ON for the whole family
unset VAL_OFFSET VAL_FRACTION TRAIN_FRACTION ALLOW_RECIPE_DRIFT ARCHIVE_DEPTH ARCHIVE_PREM COL_DROPOUT_P
FEATURE_GROUPS=legacy SEED=1 ./scripts/gcp_train.sh --gpu 60 384                            # X21-C; then SEED=2, SEED=3 after each DONE
./scripts/gcp_logs.sh <run_id> > logs/X21C_s1.log                                           # X21C_s2, X21C_s3 — never --save
COL_DROPOUT_P=0.15 FEATURE_GROUPS=legacy SEED=1 ./scripts/gcp_train.sh --gpu 60 384         # X21a s1–s3 → logs/X21a_s{1,2,3}.log
COL_DROPOUT_P=0.15 FEATURE_GROUPS=legacy,flow SEED=1 ./scripts/gcp_train.sh --gpu 60 384    # X21b s1–s3 → logs/X21b_s{1,2,3}.log
```

**X21-C DONE and ACCEPTED, read 2026-10-30 (three runs, Vadim's launches; `logs/X21C_s{1,2,3}.log`; `./scripts/gcp_logs.sh --list` shows exactly these three after X19 s3's `20261024T042724Z`; md5 `95a9530c` / `86bac7a8` / `e477921f`, distinct).** s1 `20261029T175229Z`, git `779a83a` (the X21 code commit), 2026-10-29 18:02 → 23:41 UTC, early stop at 42; s2 `20261030T035139Z`, git `a60c8de`, 04:00 → 08:00, stop at 32; s3 `20261030T080707Z`, git `4a62577`, 08:13 → 12:37, stop at 37. The three commits differ only in `fluxtrader2/` and two doc lines (`git diff --stat 779a83a 4a62577 -- . ':!fluxtrader2'`): the same code on every seed.

- **Acceptance (prerequisite 2), ✅ every item by the log's own lines, on all three:** `Split global_time | … | train=3721262 val=931182 | train [2022-08-19 21:45 UTC → 2025-12-13 09:30 UTC] | val [2025-12-14 09:35 UTC → 2026-09-09 20:05 UTC]` — train = 3724724 − 3462, the Embargo line's n, val exactly X0's; `Embargo: SPLIT_EMBARGO=1 dropped 3462 train samples within 288 bars (1440 min) of val start`; `Align age: ALIGN_AGE_FIX=1 (unit-aware; pandas 3.1.0)`; `Col dropout: COL_DROPOUT_P=0 (off)`; `knob SEED=1/2/3`, `knob SPLIT_EMBARGO=1`, `knob ALIGN_AGE_FIX=1`, `knob ARCHIVE_OI_SHIFT_MIN=5`, `knob OI_JOIN_AT_CLOSE=1`, `knob FEATURE_GROUPS=legacy`, no `COL_DROPOUT_P` knob; no `ARCHIVE_PREM`, `ARCHIVE_DEPTH`, `VAL_OFFSET` or `ALLOW_RECIPE_DRIFT`; twelve `Archive OI: … sha8=83c85bd7, shift_min=5` lines; `OI join: OI_JOIN_AT_CLOSE=1`; `Feature groups: legacy -> 19 columns`; `Pair embedding: ON dim=8 n_pairs=12`; no `BROKEN SCALE`; checkpoints `m2_multi_<run>_<sha8>.pt` pushed, `eval_preds.parquet` beside each. The launcher's go/no-go prints on the launching terminal, not in the fetched log (read the same way on X19); every knob it compares is present as a `knob` line.
- ⚠️ **One acceptance figure differs from the registration's arithmetic, not from the run: n = 3,462, six over the written bound "n ≤ 3,456 = 288 × 12".** The bound missed the split's boundary ties: X8″'s train window ended at 2025-12-14 09:35 — the val start itself — because the index split by count puts six pairs' 09:35 bar in train and six in val (val per pair is 77,598 on six pairs, 77,599 on the other six), so the embargo removed 288 × 12 bars and those six. The `Split` line is exactly 3724724 − n, train now ends 24 h 5 min before val, val is untouched. Recorded as a slip in the registration's bound; **the acceptance reads n = 3,462 on every X21 run from here** (the same split on every arm).
- **The CONSTANT lists under `ALIGN_AGE_FIX=1` against X8″'s: identical** — 11/19 on eleven pairs and 10/19 on WLD and `_global`, the same columns (`spread_bps, imbalance, micro_mid, bid_ask_vol_ratio, depth_near_imb, trade_count, buy_sell_imb, trade_vol, has_book, has_trades`, plus `has_funding_oi` where 11); `DEGENERATE SPIKE` on the same seven lines (`hl_range` on BTC, ETH, DOGE, 1000PEPE, ADA, AVAX; WLD's `has_funding_oi`, one row). The fix changed no norm statistic the log prints; whatever it changed sits inside the `has_*` masks on single rows, and the score below says how much that is worth.

| run | run id | epochs | all-epoch mean LB | plateau n / mean | selected | cov 0.02 gross bps/trade, 240m (trades) |
|---|---|---:|---|---|---|---:|
| X21-C s1 | `20261029T175229Z` | 42 | 0.5312 | 34 / **0.5325** | ep 22 (0.5542) | +27.03 (848) |
| X21-C s2 | `20261030T035139Z` | 32 | 0.5159 | **15** / **0.5273** — at the bar, not under | ep 12 (0.5471) | +10.64 (1,012) |
| X21-C s3 | `20261030T080707Z` | 37 | 0.5175 | 22 / **0.5343** | ep 17 (0.5549) | +16.89 (1,096) |
| **family of three** | | | **0.5215** | **0.5314** | | pooled **+17.66** (2,956) |
| control X8″₆ | six runs | | **0.5242** | **0.5323** (plateaus 26 / 22 / 23 / 23 / 21 / 13) | | **+17.5** (5,365) |

- **The plateaus: 34 / 15 / 22 — every seed at or over 15, so the registered statistic is the plateau mean, no fallback.** s1: `loss_va` bottoms at epoch 22 (1.0437), within 0.02 through 34 (1.0601), 1.1213 at 35; s2: bottoms at epoch 7 (1.0441), within 0.02 through 15 (1.0510), 1.0713 at 16 — exactly at the bar, the shortest in a control after X8″ s6's 13; s3: bottoms at epoch 6 (1.0438), within 0.02 through 22 (1.0527), 1.0666 at 23. `loss_tr` holds at 1.72–1.73 through each plateau and falls only after it — the control's shape, on three seeds. Selected epochs 22 / 12 / 17 all sit on their plateaus (+1.73 / +1.80 / +1.54 sd over the run's mean — order statistics, as every selected epoch is).

**Q1 VERDICT — FLAT, as recorded in the expectation.** Plateau means 0.5325 / 0.5273 / 0.5343, family **0.5314** against X8″₆'s **0.5323** → **−0.0009**, inside (−0.008, +0.008); on all-epoch means 0.5215 against 0.5242, −0.0027, the same label (X8″₆'s own six-seed read was on the fallback because of s6's 13; X21-C's three are all ≥ 15, so the plateau mean is the reading in force here). The two hygiene knobs cost nothing the family can see: the embargo removed 0.09 % of train and the age fix moved no CONSTANT list. Nothing served changes — no arm is served from this family; X8″ stays the incumbent. **X21-C is the control for Q2 and Q3 from here: plateau means 0.5325 / 0.5273 / 0.5343 (family 0.5314), all-epoch 0.5312 / 0.5159 / 0.5175 (0.5215), pooled cov-0.02 +17.66 on 2,956.** The gates in numbers, fixed before any arm runs: **X21a (Q2) MOVED iff its family plateau mean ≥ 0.5394 with every seed above 0.5314; WORSE iff ≤ 0.5234; FLAT between** — on the fallback (any X21a plateau under 15; X21-C's are all ≥ 15, so the fallback hinges on the arm alone) the all-epoch bars are 0.5295 / 0.5135. **X21b (Q3):** (i) survives iff all three plateaus ≥ 15; (ii) the same bars on plateau means if (i) holds, on the all-epoch bars 0.5295 / 0.5135 otherwise. The secondary's MOVED-BUT-NOT-EARNING line is pooled cov-0.02 gross under **+12.66**.

- **Secondary — the control's own figures, which the arms are read against:** cov-0.02 gross on the 240m head +27.03 (848) / +10.64 (1,012) / +16.89 (1,096), **pooled +17.66 on 2,956** (X8″₆ +17.5 on 5,365 — the same figure, as a control should give); dir_acc at cov 0.02 on the identical 18,624 gated bars **0.581 / 0.580 / 0.580** (lb 0.572 / 0.572 / 0.571; X8″ s1–s3 0.599 / 0.579 / 0.576); brier **0.2496 / 0.2496 / 0.2497** on the 510,509 moved bars, the calibration table informative in [0.6, 0.7) (empirical up-rate 0.576 / 0.598 / 0.596 against mean_pred 0.647 / 0.638 / 0.633) and over-confident in [0.7, 0.8) (0.601 / 0.511 / 0.478 on 2,487 / 771 / 923 bars); side split at cov 0.05 up / down 0.571 / 0.542, 0.556 / 0.547, 0.567 / 0.544 — two-sided on every seed (X19 was one-sided on two); book-era split at cov 0.05 book 0.587 / 0.570 / 0.582 against pre-book 0.555 / 0.546 / 0.553; walk-forward quarters at cov 0.05 **0.580 / 0.538 / 0.541 / 0.581**, 0.583 / 0.543 / 0.536 / 0.552, 0.579 / 0.539 / 0.526 / 0.594 — the first and last quarters carry the edge on every seed, the middle two sit at 0.53–0.54 (the control's known shape); the served gate's per-pair coverage: BTC 0.059 / 0.036 / 0.041 and XRP 0.042 / 0.031 / 0.024 of their own bars, DOGE 0.035 / 0.029 / 0.024, ZEC 0.012 / 0.038 / 0.025 — the usual BTC / XRP / DOGE head, with s2 leaning on ZEC.

**Needed from Vadim: `git push origin main`, then the X21a launches as registered — `COL_DROPOUT_P=0.15 FEATURE_GROUPS=legacy SEED=1 ./scripts/gcp_train.sh --gpu 60 384` after the block's exports (the Commands block above), `SEED=2` and `SEED=3` after each DONE; return with the three run ids for `logs/X21a_s{1,2,3}.log`.** Each log's acceptance adds `knob COL_DROPOUT_P=0.15` and `Col dropout: COL_DROPOUT_P=0.15 (per-sample, whole-column, no rescale)`, with n = 3,462 on the Embargo line.

**X21a s1 and s2 DONE and ACCEPTED, the first s3 VOID — read 2026-11-01 (Vadim's launches; `logs/X21a_s{1,2}.log` and `logs/X21a_s3_void.log`, md5 `e336566b` / `81077337` / `4862ead0`, distinct; all three at git `3fa912f`, which differs from X21-C s3's `4a62577` in two doc files only).** s1 `20261030T151035Z`, 2026-10-30 15:23 → 18:57 UTC, early stop at 29; s2 `20261031T020132Z`, 2026-10-31 02:07 → 09:04, **no early stop — the 60-epoch cap**; the first s3 `20261031T133115Z`, 2026-10-31 13:37 → 21:46, void (below). **The re-run s3 `20261101T023246Z` DONE and ACCEPTED, read 2026-11-01 (Claude's launch after the restore; `logs/X21a_s3.log`, md5 `b78b5a36`, distinct from the six others; `./scripts/gcp_logs.sh --list` shows exactly it after the void run; git `ba054b3`, which differs from `3fa912f` in two doc files only), 2026-11-01 02:40 → 07:27 UTC, early stop at 40.**

- **Acceptance, s1, s2 and the re-run s3 ✅ every item by the log's own lines:** the X21-C list plus `knob COL_DROPOUT_P=0.15` and `Col dropout: COL_DROPOUT_P=0.15 (per-sample, whole-column, no rescale)`; `Split … train=3721262 val=931182 | … val [2025-12-14 09:35 UTC → 2026-09-09 20:05 UTC]`, `Embargo: … dropped 3462`, `Align age: ALIGN_AGE_FIX=1`, `knob SEED=1/2`, the two hygiene knobs, `ARCHIVE_OI_SHIFT_MIN=5`, `OI_JOIN_AT_CLOSE=1`, `FEATURE_GROUPS=legacy`, twelve `Archive OI … sha8=83c85bd7, shift_min=5`, `Feature groups: legacy -> 19 columns`, `Pair embedding: ON dim=8 n_pairs=12`, no `ARCHIVE_PREM` / `ARCHIVE_DEPTH` / `VAL_OFFSET` / `ALLOW_RECIPE_DRIFT`, no `BROKEN SCALE`, checkpoints pushed with `eval_preds.parquet` beside. The CONSTANT lists and the seven `DEGENERATE SPIKE` lines identical to X21-C's (11/19, 10/19 on WLD and `_global`). The re-run s3's first line read was the `Split` line — `train=3721262 val=931182`, val `[2025-12-14 09:35 UTC → 2026-09-09 20:05 UTC]` — on the restored snapshot (the launcher's `cache hit (7m old)`; the bucket's `latest.sql.gz` re-checked after the run: 1,136,307,404 bytes, CRC32C `RqQnXg==`, still pinned); `knob SEED=3`, the go/no-go's six drift items recorded at launch, checkpoint `m2_multi_20261101T023246Z_ba054b3f.pt` pushed with `eval_preds.parquet` beside.
- ❌ **The first s3 VOID at acceptance — launched without the block's exports.** The log's resolved knobs are the launcher's defaults: `candles=1m`, horizons 5/30/60 primary 30m, `n_pairs=8`, patience 10, `cache ≤ 30m`, no `ARCHIVE_OI` step, `Align age: ALIGN_AGE_FIX=0`, `OI join: OI_JOIN_AT_CLOSE=0`, no `Embargo:` line, `Split … train=12281980 val=3070496 | … val [2026-02-06 23:43 UTC → 2026-10-31 12:37 UTC]`; the only knob lines `SEED=3`, `COL_DROPOUT_P=0.15`, `FEATURE_GROUPS=legacy`. Nothing in it is read. Its checkpoint `m2_multi_20261031T133115Z_3fa912f2.pt` is a 1m / 8-pair model and is what `checkpoints/latest.pt` now points at — never promote `latest` (every run overwrites it; `gcp_promote.sh` says so); serving is untouched, promotion is explicit. **Re-run on `SEED=3` after the dump is restored (below).**
- ⚠️ **Side effect of the void launch — the shared dump was regenerated.** `DUMP_MAX_AGE_MIN` defaulted to 30, so `ensure_dump` took a fresh collector dump: `gs://fluxtrader-train-artifacts/dumps/latest.sql.gz` is now the 2026-10-31 14:22 UTC dump (1,852,583,324 bytes, CRC32C `jXp6/A==`, also saved as `dumps/20261031T133115Z.sql.gz`) and the collector VM's cache `/var/tmp/fluxtrader_dump_cache.sql.gz` is the same file (14:19 UTC). The family's pinned snapshot — `dumps/20260913T050118Z.sql.gz`, 1,136,307,404 bytes, CRC32C `RqQnXg==`, identical on every X21-C / X21a run's `dumps/<run>.sql.gz` copy — is intact but no longer `latest`. With `DUMP_MAX_AGE_MIN=100000` the next launch would report `cache hit` and train on the fresh dump: a different split, void at the `Split` line four hours later. **Restore before any launch** (Claude's bucket write was blocked by the session's permission rule on 2026-11-01; the fresh dump keeps its run-id copy, nothing is lost):
  ```sh
  gcloud storage cp gs://fluxtrader-train-artifacts/dumps/20260913T050118Z.sql.gz gs://fluxtrader-train-artifacts/dumps/latest.sql.gz --account vadim.malykh@gmail.com
  gcloud storage ls -L gs://fluxtrader-train-artifacts/dumps/latest.sql.gz --account vadim.malykh@gmail.com | grep -E 'Content-Length|CRC32C'   # 1136307404 / RqQnXg==
  gcloud compute ssh --zone me-central1-b fluxtrader-1 --project fluxtrader --account vadim.malykh@gmail.com -- \
    'gcloud storage cp gs://fluxtrader-train-artifacts/dumps/20260913T050118Z.sql.gz /var/tmp/fluxtrader_dump_cache.sql.gz && ls -l /var/tmp/fluxtrader_dump_cache.sql.gz'   # the VM cache, so a cache-hit upload can never re-displace it
  ```
  The launcher then prints `cache hit` and the re-run's `Split` line must read `train=3721262 val=931182` with val `[2025-12-14 09:35 UTC → 2026-09-09 20:05 UTC]` — the first acceptance item on every X21 log from here.

| run | run id | epochs | all-epoch mean LB | plateau n / mean | selected | cov 0.02 gross bps/trade, 240m (trades) |
|---|---|---:|---|---|---|---:|
| X21a s1 | `20261030T151035Z` | 29 | 0.5196 | 25 / **0.5236** | ep 9 (0.5493), on the plateau | +8.08 (970) |
| X21a s2 | `20261031T020132Z` | 60 (cap) | 0.5341 (tail-inflated) | 30 / **0.5308** | ep 49 (0.5557), **off the plateau** | +13.23 (1,112), on the off-plateau checkpoint |
| X21a s3 (first) | `20261031T133115Z` | — | VOID | — | — | — |
| X21a s3 | `20261101T023246Z` | 40 | 0.5280 | 25 / **0.5314** | ep 20 (0.5594), on the plateau | +12.18 (767) |
| **family of three** | | | **0.5272** | **0.5286** | | pooled **+11.19** (2,849) |
| control X21-C | three runs | | 0.5215 | **0.5314** (plateaus 34 / 15 / 22) | | +17.66 (2,956) |

- **The plateaus: 25 / 30 / 25 — all ≥ 15, the registered statistic is the plateau mean, no fallback.** s3: `loss_va` bottoms at epoch 18 (1.0434), within 0.02 through 25 (1.0576), 1.0652 at 26; `loss_tr` 1.7405 → 1.7304 across the plateau, its descent from epoch 22; selected epoch 20 (0.5594, +2.67 sd over the run's mean — an order statistic) on the plateau. s1: `loss_va` bottoms at epoch 4 (1.0434), within 0.02 through 25 (1.0560), 1.0752 at 26. s2: bottoms at epoch 13 (1.0435), within 0.02 through 30 (1.0634 — one ten-thousandth under the 1.0635 bar), 1.0892 at 31. Against the control's 34 / 15 / 22: dropout did not shorten them (the described expectation holds on three seeds; mean 26.7 against 23.7). `loss_tr` under dropout sits higher (1.741 → 1.730 across the plateau, the control's 1.72–1.73) and begins its descent at epoch 18 (s1) / 25 (s2), a few epochs before `loss_va` leaves.
- **Two things to describe, no verdict on either.** (i) **s1's LB left the plateau before `loss_va` did:** epochs 19–25 run 0.509 / 0.509 / 0.502 / 0.482 / 0.503 / 0.506 / 0.510 while `loss_va` is still within 0.02 of its minimum; the first 18 epochs average 0.5329, the plateau mean 0.5236 carries seven ≈ 0.50 epochs. The definition is §0.3's and stands; it is recorded that on this seed the two signals part company. The same shape, milder, on s3: epochs 21–25 run 0.537 / 0.526 / 0.521 / 0.514 / 0.523 while `loss_va` is still within 0.02; the first 20 epochs average 0.5333, the plateau mean 0.5314. (ii) **s2 never early-stopped — the overfit tail out-scored the plateau on the selection statistic:** the plateau's best sel-score 0.5482 (epoch 19) was beaten at 38 / 43 / 49 (0.5508 / 0.5531 / 0.5557) with `loss_va` at 1.24–1.28, so patience 20 never elapsed and the run hit the 60-epoch cap; epochs 31–60 average **0.5374** on cov-0.05 LB with `loss_va` 1.09–1.35, against the control's tails of 0.526 / 0.507 / 0.494 (X21-C s1 / s2 / s3). The selected checkpoint is epoch 49: served gate conf 0.9818, **brier 0.3299** on the 510,509 moved bars (the calibration table is flat at 0.47–0.50 empirical up-rate in every bin below 0.9 — probabilities spread over [0, 1] with no information in them below the top bin), the control's 0.2496. Its top-5 % *ranking* still carries edge (0.556 LB at cov 0.05) while its probabilities carry none. Precedent: X19 s2 selected epoch 27 off its plateau. The registered statistic does not depend on the selected epoch; the secondary does, and s2's +13.23 on 1,112 is that checkpoint's figure. 🔴 A re-run of s2 is not licensed (it passed acceptance); whether the selection rule should be plateau-restricted is a question for a registration of its own, not this block.
- **Q2 so far (family of two): 0.5272 against the control's 0.5314 → −0.0042, inside the bar.** MOVED is unreachable (s1's 0.5236 is below the control's 0.5314, and the family would need s3 ≥ 0.5638). **FLAT iff s3's plateau mean > 0.5158, WORSE iff ≤ 0.5158** (3 × 0.5234 − 0.5236 − 0.5308). On the fallback (s3's plateau under 15): all-epoch means 0.5196 / 0.5341, family of two 0.5269; MOVED unreachable (s1 below 0.5215); WORSE iff s3's all-epoch mean ≤ 0.4868. Either label licenses X21b the same way — Q3 runs regardless of Q2.

**Q2 VERDICT — FLAT, as the expectation said (read 2026-11-01 on the re-run s3).** Plateau means 0.5236 / 0.5308 / 0.5314, family **0.5286** against X21-C's **0.5314** → **−0.0028**, inside (−0.008, +0.008); s3's 0.5314 clears the FLAT bar 0.5158 by 0.0156 and equals the control's family mean to the digit. On all-epoch means 0.5196 / 0.5341 / 0.5280, family 0.5272 against 0.5215, +0.0057 — the same label (s2's tail-inflated 0.5341 carries it; the plateau mean is the reading in force, every plateau ≥ 15). Dropout at p = 0.15 on the 19 legacy columns costs nothing the family can see and earns nothing: the score is the control's, the plateaus are the control's (25 / 30 / 25 against 34 / 15 / 22). Nothing served changes; X8″ stays the incumbent; no §10.4 path opens. **What this licenses: exactly what the registration wrote — Q3 runs regardless of Q2; X21b s1–s3 as registered, read against X21-C, the survival gate (every plateau ≥ 15) first and the score gate on plateau means if it holds.** 🔴 Not licensed, restated: another p, a rescaled variant, a plateau-restricted selection rule (s2's and X19 s2's off-plateau selections are a question for a registration of their own), a re-run of any accepted seed.
- **Secondary, s1 (the on-plateau checkpoint):** cov-0.02 gross +8.08 on 970 (net@maker +3.08); dir_acc at cov 0.02 on the identical 18,624 gated bars **0.567** (lb 0.558; the control 0.581 / 0.580 / 0.580); brier 0.2496 (the control's); side split at cov 0.05 up 0.556 / down 0.549, two-sided; book-era 0.566 / pre-book 0.552; walk-forward quarters at cov 0.05 **0.583 / 0.567 / 0.487 / 0.554** (the control's shape, with the third quarter under 0.50); per-pair coverage at the served gate BTC 0.036, DOGE 0.035, HYPE 0.032, ZEC 0.032, XRP 0.029. **s2 (off-plateau):** dir_acc at cov 0.02 0.592 (lb 0.582); side split up 0.592 / down 0.537; book 0.551 / pre-book 0.563 — the first checkpoint in this family where the pre-book era scores above the book era; walk-forward 0.569 / 0.539 / 0.552 / 0.540; per-pair BTC 0.043, ETH 0.040, AVAX 0.027, ADA 0.026 — a different head. **s3 (on the plateau):** cov-0.02 gross +12.18 on 767 (net@maker +7.18); dir_acc at cov 0.02 on the identical 18,624 gated bars **0.592** (lb 0.583); brier 0.2497 (the control's), the calibration table informative in [0.6, 0.7) (0.581 against 0.643) and over-confident in [0.7, 0.8) (0.604 against 0.718 on 2,571); side split at cov 0.05 up 0.566 / down 0.561, two-sided; book 0.549 / pre-book 0.564 — the second checkpoint in this family with the pre-book era above the book era, this time on an on-plateau selection; walk-forward quarters at cov 0.05 **0.637 / 0.605 / 0.473 / 0.567** — the third quarter under 0.50 as on s1, the first two above every control quarter; per-pair coverage at the served gate BTC 0.042, ZEC 0.035, XRP 0.032, DOGE 0.027, LINK 0.022, ETH 0.021. Pooled cov-0.02 gross **+11.19 on 2,849** against the control's +17.66: under the MOVED-BUT-NOT-EARNING line of +12.66, which matters only if the family reads MOVED, and it does not (FLAT). Described beside, no verdict: the family's dir_acc at cov 0.02 (0.567 / 0.592 / 0.592) brackets the control's 0.580–0.581 while its gross per trade sits under — the gated bars are right as often and pay less.

**DONE 2026-11-01 (Claude, Vadim's "Please do that"): the restore and the re-launch.** `dumps/latest.sql.gz` restored from `dumps/20260913T050118Z.sql.gz` (verified 1,136,307,404 bytes, CRC32C `RqQnXg==`, 02:3x UTC); the collector VM's `/var/tmp/fluxtrader_dump_cache.sql.gz` replaced with the same file (02:32:08 UTC); `ba054b3` pushed; **X21a s3 re-launched as run `20261101T023246Z`** from one shell holding the Commands block's exports — the launcher's go/no-go listed exactly `ARCHIVE_OI`, `ARCHIVE_OI_SHIFT_MIN`, `ALIGN_AGE_FIX`, `SPLIT_EMBARGO`, `COL_DROPOUT_P`, `OI_JOIN_AT_CLOSE` (no fold drift), T4 exhausted in all four us-central1 zones, L4 (`g2-standard-4`) created in us-central1-a, **`cache hit (7m old) → reuse`** on the restored snapshot, tmux `fluxtrain` started 02:40 UTC. DONE 07:27 UTC, fetched and accepted the same day (above). **Needed from Vadim: the X21b launches as registered — from one shell holding the Commands block's exports, `COL_DROPOUT_P=0.15 FEATURE_GROUPS=legacy,flow SEED=1 ./scripts/gcp_train.sh --gpu 60 384`, then `SEED=2` and `SEED=3` after each DONE; before each launch `gcloud storage ls -L gs://fluxtrader-train-artifacts/dumps/latest.sql.gz --account vadim.malykh@gmail.com | grep -E 'Content-Length|CRC32C'` must read 1136307404 / `RqQnXg==` (it did at 2026-11-01 ~08 UTC). Each X21b log's acceptance adds `knob FEATURE_GROUPS=legacy,flow`, `Feature groups: legacy,flow -> 23 columns`, twelve `Archive flow … account_shift_min=5` lines, no flow column in any CONSTANT list, and `FEATURE_GROUPS` among the go/no-go's drift items; Claude fetches each as `./scripts/gcp_logs.sh <run_id> > logs/X21b_s{1,2,3}.log` and reads Q3 after the third.** Nothing served changes.

**X21b s1–s3 DONE and ACCEPTED, read 2026-11-03 (Vadim's launches and fetches; `logs/X21b_s{1,2,3}.log`, md5 `a20e606f` / `9475d5f6` / `c8c7d056`, distinct from each other and from the seven X21-C / X21a logs; `./scripts/gcp_logs.sh --list` shows exactly these three after X21a s3's `20261101T023246Z`; the bucket's `latest.sql.gz` still pinned after the third run — 1,136,307,404 bytes, CRC32C `RqQnXg==`).** s1 `20261101T132747Z`, 2026-11-01 13:37 → 16:35 UTC, early stop at 23, git `9a809a2` (two doc commits after `ba054b3`); s2 `20261101T164821Z`, 16:58 → 20:14 UTC, early stop at 23, git `1d50b98`; s3 `20261102T054016Z`, 2026-11-02 05:53 → 09:42 UTC, early stop at 30, git `1d50b98` (differs from `9a809a2` in BACKLOG.md only). The go/no-go's drift list is printed by the launcher on the laptop at launch and is not in a fetched log; the three logs' resolved knobs are the registered ones and nothing else, which is what that list guards.

- **Acceptance ✅ every item by the log's own lines, all three:** `knob SEED=1/2/3`, `knob SPLIT_EMBARGO=1`, `knob ALIGN_AGE_FIX=1`, `knob COL_DROPOUT_P=0.15`, `knob FEATURE_GROUPS=legacy,flow`, `knob ARCHIVE_OI_SHIFT_MIN=5`, `knob OI_JOIN_AT_CLOSE=1`, `knob PAIR_EMBED_DIM=8`, `knob EARLY_STOP_PATIENCE=20`, `knob CANDLE_INTERVAL=5m`; `Feature groups: legacy,flow -> 23 columns (…, has_funding_oi, ls_global, ls_top, taker_ratio, has_flow)`; `Split … train=3721262 val=931182 | … val [2025-12-14 09:35 UTC → 2026-09-09 20:05 UTC]` — the pinned snapshot, the first line read on each; `Embargo: … dropped 3462`; `Align age: ALIGN_AGE_FIX=1 (unit-aware; pandas 3.1.0)`; `Col dropout: COL_DROPOUT_P=0.15 (per-sample, whole-column, no rescale)`; `OI join: OI_JOIN_AT_CLOSE=1`; twelve `Archive OI … sha8=83c85bd7, shift_min=5` and twelve `Archive flow … sha8=83c85bd7, account_shift_min=5` lines by train and again by eval (24 + 24); `Pair embedding: ON dim=8 n_pairs=12`; no `ARCHIVE_PREM` / `ARCHIVE_DEPTH` / `VAL_OFFSET` / `ALLOW_RECIPE_DRIFT`, no `BROKEN SCALE`; checkpoints `m2_multi_20261101T132747Z_9a809a2b.pt` / `…20261101T164821Z_1d50b986.pt` / `…20261102T054016Z_1d50b986.pt` pushed with `eval_preds.parquet` beside.
- **The CONSTANT lists — the one acceptance line that needed a reading, and it is not a void.** `ls_global`, `ls_top`, `taker_ratio` are CONSTANT nowhere on any seed. `has_flow` is CONSTANT (1) on **HYPEUSDT only** (12/23 there; 11/23 on ten pairs and 10/23 on WLD and `_global` — the legacy lists of X21-C / X21a with nothing added). X8b's registration and read wrote this case down before any of it ran: a mask constant 1 where the archive flow covers the pair's whole train window is "the same side effect as `has_funding_oi` — record it", and X8b's read had it constant on ten pairs, "none a void". The registration's "a flow column CONSTANT voids the run as it did on X8b" is the ratio columns' case (the flow identity of 2026-09-24), not the mask's. What changed since X8b is the fix at work, as this block said to record: under `ALIGN_AGE_FIX=1` the unit-aware caps fire on a handful of stale rows on the nine long pairs, so `has_flow` is no longer constant there (BTC / ETH / SOL now report it as their max-|z| column at 111.7 — about one zero in twelve thousand rows — and their `hl_range` spike lines of 66 / 75 / 82 are gone; the five `DEGENERATE SPIKE` lines on DOGE, WLD, 1000PEPE, ADA, AVAX are X21a's to the digit); HYPE's archive flow starts 2025-05-30 10:30, five minutes before its first OI row, with no stale row after it, so its mask is 1 everywhere — constant by construction, forced to 0 on that pair as `has_funding_oi` is on ten.

| run | run id | epochs | all-epoch mean LB | plateau n / mean | selected | cov 0.02 gross bps/trade, 240m (trades) |
|---|---|---:|---|---|---|---:|
| X21b s1 | `20261101T132747Z` | 23 | **0.5144** | 21 / 0.5170 | ep 3 (0.5404), on the plateau | +9.39 (798) |
| X21b s2 | `20261101T164821Z` | 23 | **0.5163** | **7** / 0.5267 | ep 3 (0.5505), on the plateau | +12.07 (725) |
| X21b s3 | `20261102T054016Z` | 30 | **0.5269** | 25 / 0.5266 | ep 10 (0.5544), on the plateau | +13.09 (924) |
| **family of three** | | | **0.5192** (the reading in force) | 0.5234 (described) | | pooled **+11.58** (2,447) |
| control X21-C | three runs | | **0.5215** | 0.5314 (plateaus 34 / 15 / 22) | | +17.66 (2,956) |

**Q3 VERDICT — (i) DOES NOT SURVIVE: plateaus 21 / 7 / 25, s2 under 15. X21 is CLOSED, the registration's second outcome.** s2: `loss_va` bottoms at epoch 2 (1.0454), is within 0.02 through 7 (1.0525), 1.0750 at 8, 1.14 by 10 and 1.28 at 23; `loss_tr` leaves 1.72 at epoch 6 and is 1.54 by epoch 10 — the added-column shape of X1, X8b s1 and X19, on a seed trained under dropout. s1: bottoms at epoch 1 (1.0441), within 0.02 through 21 (1.0616), 1.0755 at 22; `loss_tr` 1.740 → 1.7005 across the plateau, its descent from epoch 19. s3: bottoms at epochs 1 and 8 (1.0444), within 0.02 through 25 (1.0637, seven ten-thousandths under the bar), 1.0659 at 26; `loss_tr` flat at 1.73 through 23. Against the control's 34 / 15 / 22 and X8b's 13 / 21 / 15 for this group without dropout: two seeds held the control's length and one left at 7 — and the gate was written as every seed. **(ii) Score, on the registered fallback (any plateau under 15 → all-epoch means): 0.5144 / 0.5163 / 0.5269, family 0.5192 against X21-C's 0.5215 → −0.0023, inside (−0.008, +0.008): FLAT** (the fallback bars 0.5295 / 0.5135). Described beside, not the reading in force: plateau means 0.5170 / 0.5267 / 0.5266, family 0.5234 against 0.5314, −0.0079 — a hair inside the WORSE bar. **Plainly: column dropout at p = 0.15 did not keep the flow group on its plateau on one seed in three, and where the plateau held the score did not move.** As registered: the memorisation shape is not an input-pathway effect; the "feed the series differently" reopener closes (§5 row updated); X22 and X24 stay parked with their trigger unmet; column dropout becomes part of no recipe (it earned nothing on X21a either). Nothing served changes; X8″ stays the incumbent; no §10.4 path opens. The whole family's ledger: Q1 FLAT (−0.0009), Q2 FLAT (−0.0028), Q3 not survived / FLAT (−0.0023) — nine runs, ≈ $13.5, every expectation but Q3's plateau held.

- **Secondary.** Pooled cov-0.02 gross **+11.58 on 2,447** against the control's +17.66 (X21a's +11.19 on 2,849) — under the MOVED-BUT-NOT-EARNING line of +12.66, which bites only on a MOVED family, and this one is FLAT; net@maker +4.39 / +7.07 / +8.09. dir_acc at cov 0.02 on the identical 18,624 gated bars 0.558 / 0.588 / 0.581 (lb 0.549 / 0.579 / 0.572; the control 0.581 / 0.580 / 0.580). brier 0.2499 / 0.2495 / 0.2500 on the 510,509 moved bars (the control's), s1's calibration table over-confident in [0.6, 0.7) (0.562 against 0.637) and [0.7, 0.8) (0.516 against 0.720 on 1,191). Selected epochs 3 / 3 / 10 (+1.75 / +2.52 / +2.78 sd over the run's mean — order statistics), each on its plateau — s2's on the seven-epoch one. **Side split at cov 0.05: one-sided on two seeds** — s1 up 0.546 on 31,839 directional bars against down 1.000 on 18; s3 up 0.560 with **zero** down bars gated; s2 two-sided (up 0.573 / down 0.505 on 7,662). The control was two-sided on every seed, X21a on every seed, X19 one-sided on two. Book / pre-book at cov 0.05: 0.590 / 0.542, **0.511 / 0.564** (s2's book era at a coin flip, the pre-book era above it — the third such checkpoint in this family), 0.611 / 0.555. Walk-forward quarters at cov 0.05: 0.557 / 0.573 / 0.492 / 0.583, 0.605 / 0.621 / 0.492 / 0.527, 0.582 / 0.573 / 0.517 / 0.567 — the third quarter at or under 0.52 on every seed, as on X21a. Per-pair coverage at the served gate: s1 BTC 0.040, XRP 0.040, ZEC 0.033, DOGE 0.032; s2 DOGE 0.035, XRP 0.034, ZEC 0.031, 1000PEPE 0.026, BTC 0.025; s3 ZEC 0.057, BTC 0.037, DOGE 0.027, XRP 0.024, ADA 0.023.

**Needed from Vadim: nothing — X21 is closed, no GPU launch is pending.** The one calendar item this unblocks is B3c (BACKLOG, "on or after 2026-11-02, only after X21b s3 has started"): its launcher regenerates the shared dump, which no longer matters to any licensed run; it runs on Vadim's word.

**X20, examined 2026-10-29 — not registered. DECIDED 2026-10-29, Vadim's "(c)": the row stays PARKED as written; the argument below stands beside it as the record, not as a closure.** The row's first form, *weights by label uniqueness*: a 240m label at bar t spans bars t … t+47, so on a contiguous 5m grid every bar lies inside 48 labels and every sample's uniqueness is the same 1/48 — after the mean-1 normalisation every weight is 1.0, and the loss is today's loss to the digit. Only bars next to a gap or the split boundary would differ. It is a no-op on this data. The row's second form, *a random stride per epoch*: with stride 48 an epoch holds 1/48 of the samples (≈ 78 k), so "epoch", "plateau length", patience and the all-epoch mean all change scale and nothing in this family is comparable to it; with a budget-matched definition (48 random-offset passes per epoch) the samples seen are the same set in a different order, which SGD with shuffling already does — no mechanism. The deeper point: the overlap caps the training set's *information* at ≈ 78 k independent labels, and no reweighting or reordering changes information; §0.6 already treats the overlap as what it is, a confidence-interval problem. **Options:** (a) **close X20 by argument** (recommended; BACKLOG row → 🟢 with this paragraph as the tombstone; the family stays at nine runs); (b) register a stride-48 arm anyway with its own epoch definition, three runs ≈ $4.5, read only on the *selected* epoch's score against X21-C's selected epochs (the one statistic that survives the scale change; §0.3 ranks on distributions and would not accept it as a verdict); (c) leave the row parked as written. Nothing of X21 depends on the answer.

**Needed from Vadim:** ~~the word on X20~~ (given 2026-10-29: (c), parked); ~~`git push origin main`, then the nine serial launches above, X21-C `SEED=1` first~~ (all nine run and read by 2026-11-03; X21 closed — nothing).

**Prerequisite 1 DONE 2026-10-29 (Claude), nothing shaped by a result — code and tests in, committed after the registration's `7631646`.** `config.COL_DROPOUT_P` (float, default 0, the comment names this registration); `models.multi_horizon.column_dropout(x, p, generator=None)` — pure, `[B, T, F]`, per-sample per-column Bernoulli(1 − p) mask broadcast over `T`, no rescale, returns `x` itself at p ≤ 0, refuses p ≥ 1 and non-3-D input; `train_m2.py` applies it to `xb` before `model.forward_all` in the training loop when p > 0 and nowhere else, refuses p outside [0, 1) at start-up, prints `Col dropout: COL_DROPOUT_P=0.15 (per-sample, whole-column, no rescale)` / `Col dropout: COL_DROPOUT_P=0 (off)` beside the `Align age:` line and records `meta["col_dropout_p"]` (into the checkpoint through `**meta`). `scripts/gcp_train.sh`: `COL_DROPOUT_P` on the passthrough list; `_recipe_cmp SPLIT_EMBARGO` and `_recipe_cmp COL_DROPOUT_P` (incumbent `0`) added beside `ALIGN_AGE_FIX`, so the go/no-go prints all three as drift. Eval and serve untouched (no mask, no model change). **Tests `tests/test_col_dropout.py`, 6 green in `ml_trainer`:** p = 0 returns the same object; shape and dtype preserved, a column zero on every bar of a sample or on none, kept entries equal to the input (no rescale); the drop rate within 0.01 of p at 0.1 / 0.15 / 0.2 on 4,096 × 19; masks differ between samples and a pinned generator reproduces them; p ≥ 1 and 2-D input refused; the model's `eval()` forward identical with the knob's identity applied and no dropout module on the model. `test_clock_features`, `test_flow_features`, `test_oi_join_at_close` green; `train_m2.py`, `config.py`, `multi_horizon.py` compile; the launcher parses. **Nothing launched.**

#### X27 — Bybit's open interest summed into the existing `oi` / `oi_chg` columns: the registration. WRITTEN 2026-12-04 ≈ 08:30 UTC on Vadim's "Yes, let's go in proposed order" (BACKLOG E12, row X27), before any fetcher or loader code was written, before the full Bybit history was fetched and before any number was read. 🔵 **REGISTERED 2026-12-04; PREREQUISITES 1–3 and 5 DONE 2026-12-04 ≈ 12:00 UTC (12 of 12 pairs included) — s1 DONE and ACCEPTED 2026-12-05 (run `20261204T140306Z`); s2 DONE and ACCEPTED 2026-12-05 (run `20261204T204744Z`); s3 DONE and ACCEPTED 2026-12-06 (run `20261205T093853Z`). 🔴 READ 2026-12-06 — FLAT (−0.0041 on the all-epoch fallback, 0.5200 against 0.5242); X27 CLOSED.**

**Prerequisites DONE, 2026-12-04 ≈ 12:00 UTC — recorded before any launch; the registration below is unedited.**
- **1, code and tests.** Commit `3b2d45e`, plus the builder change in the commit that carries this paragraph (the deviation below). `tests/test_bybit_oi.py` 8 green in `ml_analysis` and in `ml_trainer`.
- **2, the fetch.** Run on `fluxtrader-1`, started 08:18 UTC, `FETCH DONE`, twelve `.done` markers, no error or retry line in `fetch.log`. Rows per pair: ADA, AVAX, BTC, DOGE, ETH, SOL, XRP, ZEC 433,440 each (2022-08-01 00:00 → 2026-09-13 23:55, every 5-minute stamp); LINK 433,439 (one stamp absent); 1000PEPE 354,103 from 2023-05-03 11:25; WLD 330,490 from 2023-07-24 11:10; HYPE 186,468 from 2024-12-05 13:00. **4,772,020 rows, no duplicate dropped → `bybit_oi_5m_23fd0a6c.parquet`, sha256 `23fd0a6c91c5b8f42a9a5151a61e72a7119be107bb1355137fde7690b61931bd`**, 63,245,118 bytes, uploaded to `gs://fluxtrader-train-artifacts/archive/` (the bucket's MD5 equals the local file's).
- **2, the gap scan and inclusion table** (`m3 bybitoi check`, `logs/x27_check_20261204.log`, against `metrics_um_5m_83c85bd7.parquet`): **12 of 12 INCLUDED → LAUNCHABLE, none BORDERLINE.** Missing 0.000 % on every pair; longest gap 0.1 h (LINK 0.2 h). Bybit's first known row against Binance's first: equal (2022-08-01 00:05) on the nine pairs that open the window; 1000PEPE 2.2 days earlier (05-03 11:30 against 05-05 16:40); WLD 55 minutes earlier (07-24 11:15 against 12:10); HYPE 175.9 days earlier (2024-12-05 against 2025-05-30). **The twelve `Bybit OI:` lines of every run must read `summed` — an `EXCLUDED` line in a log voids that run** (prerequisite 4).
- **3, the unit check, live from `fluxtrader-1`:** PASS on all twelve at 08:18 UTC and again at 11:45:06 UTC. At 11:45: `openInterestValue ÷ openInterest` against the mark price 0.000 % on every pair (bar 1 %); the history endpoint's newest row against the ticker's `openInterest` 0.001 % (SOL, WLD) to 0.048 % (BTC) (bar 2 %). `openInterest` is in base units, 1000PEPE included.
- **The stamp probe (decides nothing here):** a row stamped 08:15 was served at 08:18; the row stamped 11:50 was served at 11:52:32; at 11:59:57 → 12:00:00 the newest row was the one stamped 11:55. So a row stamped T exists no later than T + 2.5 minutes; the registered T + 5 is never early.
- **5, the pinned dump restored** at 11:58 UTC: `dumps/latest.sql.gz` reads 1,136,307,404 bytes / CRC32C `RqQnXg==`, and the collector VM's `/var/tmp/fluxtrader_dump_cache.sql.gz` is the same file (same size and CRC32C). The 2026-11-03 dump it displaced keeps its own copy, `dumps/gbt-20261103T172455Z.sql.gz`. **Re-check before every launch** (the first line of the Commands block).
- ⚠️ **One deviation, in a guard of the builder, made before any run and shaped by no result.** `m3 bybitoi build` as committed in `3b2d45e` refused any non-positive value; the fetch holds exactly one, **1000PEPE's listing row (2023-05-03 11:25, open interest 0)**. The builder now keeps a pair's leading zero rows as fetched (and prints them) and still refuses a zero after the pair's first positive row, a negative and a missing value. The row is 2.2 days before Binance's first 1000PEPE row, so it enters no sum and no feature; the registered series, shift and inclusion rule are untouched.
- **Described, no verdict (the registration's "described beside").** Median Bybit ÷ Binance by year, per pair: 0.11–0.43 in 2022, 0.27–0.65 in 2023, 0.55–1.00 in 2024, 0.53–1.04 in 2025 (HYPE 1.73), 0.35–0.97 in 2026 — Bybit is a third to the whole of Binance's size, and the ratio is not constant. **The two venues' 5-minute changes disagree in sign on 45.9 % (BTC) to 48.2 % of steps** — close to a coin flip, where the registration's expectation reasoned that "the two venues' open interest moves together". At 5 minutes they do not; the expectation (FLAT) and the gate stand as registered, and whether that divergence is information or noise is what the three runs read.
- **Found while checking, recorded, nothing changed:** the Binance archive file itself carries **1,089 rows with `sum_open_interest` = 0** (0.023 % of 4,718,594; 10–346 a pair, BTC 346; between 2022-09-03 and 2025-07-21, shared outage stamps) — the cause of the check's `divide by zero` warnings. They are in X8″'s six control runs as they stand (`oi` = 0 on those rows). Under X27 those rows hold Bybit's value alone, by the registered sum; it is one of the ways the summed column differs from the control's and is too small to move a family mean.

**s1 — DONE, ACCEPTED 2026-12-05 (`logs/X27_s1.log`, run `20261204T140306Z`, git `b6624f3`, train 14:27 → 18:03 UTC 12-04, early stop at epoch 30, status DONE). Acceptance only; no epoch or eval number read — the read is after s3.**
- ✅ **By the log's own lines (prerequisite 4):** `Split global_time | … | train=3724724 val=931182 | … | val [2025-12-14 09:35 UTC → 2026-09-09 20:05 UTC]` (X0's, `val_offset=0.0 train_frac=0.0`); `knob SEED=1`, `knob ARCHIVE_OI_SHIFT_MIN=5`, `knob OI_JOIN_AT_CLOSE=1`, `knob FEATURE_GROUPS=legacy`, `knob PAIR_EMBED_DIM=8`, `knob EARLY_STOP_PATIENCE=20`, `knob BYBIT_OI=…/bybit_oi_5m_23fd0a6c.parquet`, no `SPLIT_EMBARGO` / `ALIGN_AGE_FIX` / `COL_DROPOUT_P` / `VAL_OFFSET` / `ALLOW_RECIPE_DRIFT` knob; 24 `Archive OI: … sha8=83c85bd7, shift_min=5` (12 train + 12 eval); **24 `Bybit OI: … summed … sha8=23fd0a6c, shift_min=5` (12 + 12), all twelve pairs, no `EXCLUDED`** — the split of prerequisite 2's table; `OI join: OI_JOIN_AT_CLOSE=1`; `Align age: ALIGN_AGE_FIX=0`; no `Embargo:`; `Feature groups: legacy -> 19 columns`; CONSTANT lists 11/19 (WLD and `_global` 10/19), `oi` / `oi_chg` in none; `Pair embedding: ON dim=8 n_pairs=12`; no `BROKEN SCALE`, no traceback; checkpoint pushed, `m2_multi_20261204T140306Z_b6624f35.pt` (298,470 bytes, MD5 `15oxNAZa3CLKEBcHv3EBmw==` — to compare against s2's and s3's).
- ✅ **Against the control's own log:** the block from the knobs to `Pair embedding` diffed against `logs/X8pp_s4.log` differs in `SEED`, the `BYBIT_OI` knob, the `Bybit OI:` lines, four `[norm] normalized[…]` lines whose largest |z| is now on `oi_chg` (ETH, SOL, HYPE, ZEC — the summed column, expected), and two lines of the image (below). Table counts, row counts, the `Split` line and every CONSTANT list are identical.
- ✅ **The dump:** the run's own copy `dumps/20261204T140306Z.sql.gz` is 1,136,307,404 bytes / CRC32C `RqQnXg==` — the pinned snapshot; `dumps/latest.sql.gz` reads the same on 12-05 (ready for s2).
- ⚠️ **Two acceptance items are launcher-terminal lines, not in the bucket log:** `recipe differs from the incumbent (T1) in:` (exactly four) and `cache hit`. Taken here from their log-side equivalents above (the knob list = X8″'s three + `BYBIT_OI`, no fold variable; the run's dump copy = the pinned bytes). If Vadim's terminal showed anything else for s1, that voids it — say so before s2.
- **Recorded, no effect seen:** the image now carries **pandas 3.1.2** (the six control runs 3.0.6; X19 / X21 3.1.0) and prints a `Col dropout: COL_DROPOUT_P=0 (off)` line the control's code did not have. With identical counts, split and CONSTANT lists there is no sign it changed the data; the dependency is unpinned, as it was for X19 (3.1.0), read against the same six.

**s2 — DONE, ACCEPTED 2026-12-05 (`logs/X27_s2.log`, run `20261204T204744Z`, git `b6624f3`, VM 20:59 UTC 12-04 → 01:31 UTC 12-05, early stop at epoch 38, status DONE; launched after s1's acceptance commit of 20:31 UTC). Acceptance only — the read is after s3.**
- ✅ **By the log's own lines (prerequisite 4):** the bucket lists the run, its log md5 differs from s1's; X0's `Split` line exactly (`train=3724724 val=931182`, val `[2025-12-14 09:35 UTC → 2026-09-09 20:05 UTC]`); `knob SEED=2` and otherwise s1's knob list (`BYBIT_OI=…23fd0a6c.parquet`, no fold or hygiene knob); 24 `Archive OI: … sha8=83c85bd7, shift_min=5`; **24 `Bybit OI: … summed … sha8=23fd0a6c, shift_min=5` (12 + 12), all twelve pairs, no `EXCLUDED`**; `OI join: OI_JOIN_AT_CLOSE=1`; `Align age: ALIGN_AGE_FIX=0`; no `Embargo:`; `Feature groups: legacy -> 19 columns`; `Pair embedding: ON dim=8 n_pairs=12`; no `BROKEN SCALE`, no traceback; checkpoint pushed, `m2_multi_20261204T204744Z_b6624f35.pt` (298,470 bytes, MD5 `+OZEJdyH6/xnJKXYRjr1Jg==` — distinct from s1's).
- ✅ **Against s1 and the control:** the block from the knobs to `Pair embedding` is **identical to s1's line for line except the two seed lines** — so row counts, `Bybit OI:` counts, `[norm]` lines and every CONSTANT list are s1's (equal to X8pp_s4's, `oi` / `oi_chg` in none).
- ✅ **The dump:** the run's copy `dumps/20261204T204744Z.sql.gz` is 1,136,307,404 bytes / CRC32C `RqQnXg==`; `dumps/latest.sql.gz` reads the same on 12-05 (ready for s3).
- ⚠️ **As for s1, two items are launcher-terminal lines** (drift = exactly four; `cache hit`), taken from their log-side equivalents. If Vadim's terminal showed anything else for s2, that voids it — say so before s3.
- ⚠️ **Four `saved →` lines were printed by the acceptance grep** (a `.pt` pattern): the best-so-far checkpoint lines of s2, each with one epoch's selection score. They are not the registered statistic (the all-epoch mean against 0.5242), no epoch table or eval row was read, and nothing is decided on them — s3 launches on this acceptance regardless. Recorded so the read's "first look" claim is exact.

**s3 — DONE, ACCEPTED 2026-12-06 (`logs/X27_s3.log`, run `20261205T093853Z`, git `b6624f3`, VM 09:44 → 12:57 UTC 12-05, early stop at epoch 25, status DONE; launched after s2's acceptance commit of 09:29 UTC 12-05). Acceptance only — the read is the next session's.**
- ✅ **By the log's own lines (prerequisite 4):** the bucket lists the run (the only one after s2's), its log md5 differs from s1's and s2's; X0's `Split` line exactly (`train=3724724 val=931182`, val `[2025-12-14 09:35 UTC → 2026-09-09 20:05 UTC]`); `knob SEED=3` and otherwise s1's knob list (`BYBIT_OI=…23fd0a6c.parquet`, no fold or hygiene knob); 24 `Archive OI: … sha8=83c85bd7, shift_min=5`; **24 `Bybit OI: … summed … sha8=23fd0a6c, shift_min=5` (12 + 12), all twelve pairs, no `EXCLUDED`**; `OI join: OI_JOIN_AT_CLOSE=1`; `Align age: ALIGN_AGE_FIX=0`; no `Embargo:`; `Feature groups: legacy -> 19 columns`; `Pair embedding: ON dim=8 n_pairs=12`; no `BROKEN SCALE`, no traceback; checkpoint pushed, `m2_multi_20261205T093853Z_b6624f35.pt` (298,470 bytes, MD5 `4rhPHANhiP/NUdFbnoZCWg==` — distinct from s1's and s2's); eval artifacts in the bucket (`eval/20261205T093853Z/`, not opened).
- ✅ **Against s2:** the block from the knobs to `Pair embedding` (142 lines) is **identical to s2's line for line except the two seed lines** — so row counts, `Bybit OI:` counts, `[norm]` lines and every CONSTANT list are s1's and s2's.
- ✅ **The dump:** the run's copy `dumps/20261205T093853Z.sql.gz` is 1,136,307,404 bytes / CRC32C `RqQnXg==`; `dumps/latest.sql.gz` reads the same on 12-06.
- ⚠️ **As for s1 and s2, two items are launcher-terminal lines** (drift = exactly four; `cache hit`), taken from their log-side equivalents. If Vadim's terminal showed anything else for s3, that voids it — say so before the read.
- **No epoch table, eval row or `saved →` line was printed by this acceptance** (the greps were setup-line patterns only). The family stands as registered: three seeds, pandas 3.1.2 in all three.

**READ 2026-12-06 — FLAT. X27 is CLOSED.** *Plain reading first.* Adding Bybit's open interest to Binance's inside the same two columns did not make the model better: the three runs score a little **under** the six control runs, by about one standard error — inside the noise band on the registered reading, and on the bar's lower edge on the other. A second venue's open interest, summed in, is not information this model can use. Nothing served changes; no checkpoint of this family is servable.
- **Process.** Read in the session that accepted s3, on Vadim's "Ok go with X27 read then" — his word sets aside the registration's "in a fresh session"; before the read that session had printed no epoch or eval line of any seed (of the family, only s2's four recorded `saved →` lines had ever been seen). **Validity first:** §0.3's awk run on the six control logs (`logs/X8pp_s{1..6}.log`) reproduced the registered control exactly — all-epoch 0.5259 / 0.5276 / 0.5254 / 0.5161 / 0.5289 / 0.5212 (0.5242), plateau lengths 26 / 22 / 23 / 23 / 21 / 13, plateau mean 0.5323 — and their eval rows reproduced the secondary's +17.5 bps on 5,365 trades. Then the same commands on `logs/X27_s{1,2,3}.log`.
- **The verdict, on the registered all-epoch fallback (cov-0.05 Wilson-LB, 240m head):** X27 **0.5146 / 0.5247 / 0.5209 → 0.5200** (sd 0.0051) against X8″₆'s **0.5242** (sd 0.0048): **−0.0041**, inside (−0.008, +0.008) → **FLAT**. The SE on the two measured sds is 0.0035, so the difference is −1.2 SE; two of the three seeds are below the control's mean, one (s2) is 0.0005 above it.
- **The plateau reading, printed beside (not the verdict):** 0.5227 / 0.5268 / 0.5235 → **0.5243** against 0.5323: **−0.0080** (−0.00801 unrounded) — at the WORSE bar. It is described, not ruled on: the fallback was fixed before any run because the control's s6 has a 13-epoch plateau, and FLAT and WORSE license the same thing. Both readings point the same way, down.
- **Plateau lengths:** 16 / 25 / 22 epochs (control 26 / 22 / 23 / 23 / 21 / 13) — none under 15, no collapse; the filled column kept its plateau, as on X8. Epochs run 30 / 38 / 25, selected epoch 10 / 18 / 5.
- **Secondary (it qualifies a MOVED only; described):** pooled cov-0.02 gross on the 240m head **+10.1 bps on 3,201 trades** (per seed +11.15 on 1,134 / +12.96 on 885 / +6.93 on 1,182; net at 14 bps −3.9) against the control's +17.5 on 5,365 — every X27 seed under the control's pooled figure, one control seed (s6, +5.4) under all three.
- **Described, no verdict:** dir_acc at cov 0.02 on the identical 18,624 gated bars 0.569 / 0.545 / 0.569 (control 0.599 / 0.579 / 0.576 / 0.593 / 0.603 / 0.561); brier 0.2496 / 0.2497 / 0.2496; the CONSTANT lists equal X8″'s in all three (the acceptance blocks above); the per-pair Bybit ÷ Binance ratio and the 46–48 % sign disagreement of the two venues' 5-minute changes are in the prerequisites paragraph. That disagreement, read after the fact, behaved as noise added to the column rather than as information — a description, not a tested claim.
- **What this closes and licenses (the registration's FLAT line):** X27 is closed; §5's archive-series row loses its first named reopener (amended there). 🔴 Not licensed, as registered: a fourth seed, a second venue, Bybit as its own / ratio / share column, Bybit in place of Binance, another shift or inclusion rule, re-reading against X0 or X21-C. No Bybit poll is built in the collector. **Next in Vadim's 2026-12-04 order: X28 (the market-level model) — its revival trigger, "X27 read", is met; its registration, naming the control before any run, is the next work.**

**Plain language first.** The model has two open-interest inputs, `oi` (the level) and `oi_chg` (its change), and today they hold Binance's open interest only. Bybit is the second-largest venue for the same contracts and publishes its own open interest every five minutes back to each pair's listing (sampled 2026-12-04: full days for all twelve pairs). This experiment adds Bybit's number to Binance's **inside the same two columns** — the model still gets 19 inputs — and retrains three seeds to see whether a fuller measurement of "how much is open in this contract" scores better than Binance's alone. It is the reopener §5's X17 row names ("other exchanges' open interest (no history source yet)"), under the freeze's clause as X8 used it: new history inside the training window for a quantity the model already has, no added column.

**What the record says about the premise, checked before writing (and a correction to the 2026-12-04 brainstorm).** The brainstorm called open-interest history "the only input that ever moved M2". On three seeds it did (X8 +0.0091, X8″ MOVED); **on six seeds it did not clear the bar** — X8″-6 read NOT ON SIX: −0.0012 against X0 on the registered all-epoch fallback, +0.0065 on plateau means (2.8 SE from zero, under +0.008). So the honest premise is "filling these columns did not hurt, kept its plateaus, and may be worth about +0.006"; a second venue is being added to a column whose own contribution is not established at the bar.

**Question, with the recorded expectation.** Does summing Bybit's open interest into `oi` / `oi_chg` over the whole window move the 240m head against X8″'s six seeds? **Expectation: FLAT**, about 85 %. The two venues' open interest moves together; after the per-pair z-score, the logarithm of a sum that is roughly a constant multiple of Binance's is roughly Binance's, so the model sees new information only on the bars where the venues diverge. The recorded way it could be right: a WORSE is unlikely (no new column to memorise), a MOVED would have to come from those divergence bars.

**Recipe: X8″'s exactly, one change, three seeds.** `FEATURE_GROUPS=legacy` (19 columns), the pinned snapshot `20260913T050118Z`, `ARCHIVE_OI=…metrics_um_5m_83c85bd7.parquet`, `ARCHIVE_OI_SHIFT_MIN=5 OI_JOIN_AT_CLOSE=1`, 12 pairs, `--gpu 60 384`, `PAIR_EMBED_DIM=8 EARLY_STOP_PATIENCE=20`, **no** `SPLIT_EMBARGO` / `ALIGN_AGE_FIX` / `COL_DROPOUT_P` / `ARCHIVE_PREM` / `ARCHIVE_DEPTH`, no fold variables — so the control is the six X8″ runs as they stand, nothing retrained. The one change: **`BYBIT_OI=gs://fluxtrader-train-artifacts/archive/bybit_oi_5m_<sha8>.parquet`**. `SEED=1`, `2`, `3`, strictly serial; logs `logs/X27_s{1,2,3}.log`. Git at or after the code commit that follows this registration.

**The summed series, defined once — fixed now, none of it tunable after the fetch.**
- **Source:** `api.bybit.com/v5/market/open-interest`, `category=linear`, `intervalTime=5min`, the twelve symbols under their Binance names (Bybit lists them under the same twelve), 2022-08-01 → 2026-09-13 (the Binance archive file's own range). One parquet `(symbol, ts, open_interest)`, de-duplicated on `(symbol, ts)`, named by the first 8 hex of its sha256, as the Binance file is. Bybit's `openInterest` on a linear contract is in units of the base asset, as Binance's `sum_open_interest` is — **checked, not assumed** (prerequisite 3).
- **When a Bybit row is known:** a row stamped T is used from **T + 5 minutes** (`BYBIT_OI_SHIFT_MIN=5`, the same shift as the Binance archive). Whichever convention Bybit's stamp follows (the value at T, or the bucket that starts at T), T + 5 is never earlier than the moment the value existed; at worst the Bybit term is one bar stale. The stamp convention is probed live and recorded for a later serving design; it decides nothing here.
- **The sum:** `load_open_interest` builds Binance's series as today (archive rows before the collector's first row, the collector's after); then, for a pair that is *included*, each row's value becomes **Binance's + Bybit's latest known value at that row's time** (as-of, carried forward without limit, as the family's own alignment carries Binance's). `oi = log1p(sum)` and `oi_chg = pct_change(sum)` follow from the unchanged feature code; normalisation, masks, `has_funding_oi` and the 19 columns are untouched.
- **Which pairs are included — all or nothing per pair, so no pair's level steps mid-history.** A pair gets the sum iff (i) Bybit's first known row is at or before the first Binance row the loader returns for it, and (ii) over that pair's window Bybit is missing at most **1.0 %** of the 5-minute stamps and has no gap longer than **24 hours**. A pair failing either keeps Binance's series alone for the whole window, and its line in the log says why. **If fewer than nine of the twelve are included, nothing is launched** and the list goes to Vadim as a decision.
- **Not servable.** The collector has no Bybit poll, so a checkpoint trained this way cannot be served; `ml_inference` must refuse to load a checkpoint whose `meta` carries `bybit_oi` (a guard and its test are part of prerequisite 1). Nothing served changes on any outcome of this block.

**Statistic, fallback, gate — X8's, against X8″₆.** Per run the plateau-restricted mean of the per-epoch cov-0.05 Wilson-LB on the 240m head (plateau = `loss_va` within 0.02 of the run's minimum; §0.3's awk) and the all-epoch mean; the family mean of three. **The fallback is already in force for this comparison:** the control's s6 has a 13-epoch plateau, so — as for X14 and X19 — **the verdict is read on all-epoch means, X27's three against X8″₆'s 0.5242** (0.5259 / 0.5276 / 0.5254 / 0.5161 / 0.5289 / 0.5212, sd 0.0047); the plateau reading (control 0.5323, sd 0.0040) is printed beside it and described. SE for 3 against 6: 0.0032 · √(1/3 + 1/6) = 0.0023 on the registered per-seed figure, 0.0033 on the six's measured sd; the bar stays **±0.008**.
- **X27 − X8″₆ ≥ +0.008 and every X27 seed above 0.5242 → MOVED;** in (−0.008, +0.008), or ≥ +0.008 with a seed at or below 0.5242 → **FLAT**; ≤ −0.008 → **WORSE**.
- **Secondary:** pooled cov-0.02 gross bps/trade on the 240m head against X8″₆'s +17.5 on 5,365 trades; a MOVED more than 5 bps under it is **MOVED-BUT-NOT-EARNING** and licenses nothing.
- **Described beside, no verdict:** the three plateau lengths against the control's 26 / 22 / 23 / 23 / 21 / 13 (a filled column kept its plateau on X8; a collapse under 15 here would be new and is recorded); per pair, the median Bybit ÷ Binance ratio by year and the share of bars where the two venues' 5-minute changes disagree in sign; dir_acc at cov 0.02 on the identical gated bars; the CONSTANT lists (must equal X8″'s).

**What each outcome licenses.**
- **MOVED** → WALKFORWARD §10.4's rule first (in force): three more seeds if the margin over the bar is under one SE. Then, and only then, two registrations may be *written*: fold certification of the recipe, and a Bybit poll in the collector with its own identity check against this history. Nothing is served by this block.
- **FLAT or WORSE** → **X27 is closed** and §5's X17 row loses its first named reopener: other venues' open interest, summed into the existing columns, does not move M2. Nothing served changes.
- 🔴 **Not licensed on any outcome:** a fourth seed without a MOVED; a second venue (OKX, Hyperliquid …); Bybit's series as its own column, a ratio or a venue-share column (added columns are closed, §5); Bybit alone in place of Binance; another shift, another inclusion rule or tolerance after the list is seen; re-running a seed that passed acceptance; reading the family against X0 or X21-C instead of X8″₆.

**Prerequisites, before launch, none shaped by a result:**
1. **Code** (after this registration's commit): `m3 bybitoi fetch | check` in `ml/train/m3/bybitoi.py` (the fetcher, the parquet, the gap scan and inclusion table, the unit check); `data/db.py`: `BYBIT_OI` and `BYBIT_OI_SHIFT_MIN` (default unset / 5), the as-of sum in `load_open_interest` behind the inclusion table carried in the parquet's sidecar, one `Bybit OI:` line per pair (`summed <n> rows, sha8=…, shift_min=5` or `EXCLUDED — <reason>`); `train_m2.py`: `meta["bybit_oi"]`, `meta["bybit_oi_shift_min"]`; `serve.py`: refuse a checkpoint whose meta has `bybit_oi`; `scripts/gcp_train.sh`: `BYBIT_OI` / `BYBIT_OI_SHIFT_MIN` on the passthrough list, staged from `gs://` as `ARCHIVE_OI` is, in the go/no-go's `_recipe_cmp` (incumbent `''`), and refused unless `ARCHIVE_OI` is set with `ARCHIVE_OI_SHIFT_MIN=5 OI_JOIN_AT_CLOSE=1`. Tests on planted data: unset = today's series exactly, row for row; the sum is as-of with the shift (a Bybit row stamped T is absent at T + 4:59 and present at T + 5:00); an excluded pair is Binance's series exactly; the archive→collector seam still holds; carry-forward across a Bybit gap; the serve guard. The repository's suites stay green.
2. **The fetch**, run from `fluxtrader-1` (the laptop cannot be assumed to reach the venue): the full range for the twelve, the file's sha256, row counts per pair, and the **gap scan and inclusion table** by the rule above — recorded here before any launch.
3. **The unit check, live, per pair — pass rule fixed now:** from Bybit's `v5/market/tickers` at one moment, `openInterestValue ÷ openInterest` within **1 %** of the mark price (so `openInterest` is in base units, 1000PEPE included), and the history endpoint's newest row within **2 %** of the ticker's `openInterest`. A pair failing it stops the experiment until the unit is understood — it is not "excluded".
4. **Acceptance lines in every log:** X8″'s list unchanged — X0's `Split` line exactly (`train=3724724 val=931182`, val `[2025-12-14 09:35 → 2026-09-09 20:05 UTC]`); `knob SEED=1/2/3`; `knob ARCHIVE_OI_SHIFT_MIN=5`, `knob OI_JOIN_AT_CLOSE=1`; twelve `Archive OI: … sha8=83c85bd7, shift_min=5`; `OI join: OI_JOIN_AT_CLOSE=1`; `Align age: ALIGN_AGE_FIX=0`; no `Embargo:`; `Feature groups: legacy -> 19 columns`; `oi` / `oi_chg` in no CONSTANT list and the lists equal to X8″'s (11/19; WLD and `_global` 10/19); `Pair embedding: ON dim=8 n_pairs=12`; no `BROKEN SCALE` — **plus** `knob BYBIT_OI=…<sha8>.parquet`, twelve `Bybit OI:` lines carrying the same sha8 and `shift_min=5` whose included / excluded split equals prerequisite 2's table, and the go/no-go's `recipe differs from the incumbent (T1) in:` listing **exactly four** items (`ARCHIVE_OI`, `ARCHIVE_OI_SHIFT_MIN`, `OI_JOIN_AT_CLOSE`, `BYBIT_OI`), no `fold drift accepted`, `cache hit` on the dump; checkpoint pushed; md5 distinct across the three. A run missing any is void and re-run on the same seed.
5. **The pinned dump restored before the first launch** — `dumps/latest.sql.gz` is the 2026-11-03 dump since B3c; the three restore lines of X21's block, then 1136307404 bytes / CRC32C `RqQnXg==` checked before **every** launch, exports and launch in one shell.

**Cost.** CPU: the fetch (about 36,000 requests, one to two hours on the collector VM) and half a day of code and tests, Claude's. GPU: **3 runs ≈ $4.5, ~8 h serial**, Vadim's launches; three more only on a MOVED under one SE.

**Commands** (written 2026-12-04 with the file's sha8; X8″-6's block with `BYBIT_OI` added; ≈ $1.5 and ~2.5 h a run, ≈ $4.5 and ~8 h serial). **Exports and launch in ONE shell; strictly serial; the dump line before every launch.**
```sh
git push origin main                                # once, before the first launch
gcloud storage ls -L gs://fluxtrader-train-artifacts/dumps/latest.sql.gz --account vadim.malykh@gmail.com | grep -E 'Content-Length|CRC32C'   # must read 1136307404 / RqQnXg== — if not, STOP
export CANDLE_INTERVAL=5m PAIR_EMBED_DIM=8 EARLY_STOP_PATIENCE=20
export TRAIN_HORIZONS=60,240,1440 TRAIN_PRIMARY=240
export TRAIN_PAIRS=BTCUSDT,ETHUSDT,SOLUSDT,DOGEUSDT,WLDUSDT,HYPEUSDT,ZECUSDT,1000PEPEUSDT,ADAUSDT,AVAXUSDT,LINKUSDT,XRPUSDT
export DUMP_MAX_AGE_MIN=100000                      # the pinned 20260913T050118Z snapshot — same as X0, X8″
export ARCHIVE_OI=gs://fluxtrader-train-artifacts/archive/metrics_um_5m_83c85bd7.parquet
export ARCHIVE_OI_SHIFT_MIN=5 OI_JOIN_AT_CLOSE=1
export BYBIT_OI=gs://fluxtrader-train-artifacts/archive/bybit_oi_5m_23fd0a6c.parquet
unset VAL_OFFSET VAL_FRACTION TRAIN_FRACTION ALLOW_RECIPE_DRIFT SPLIT_EMBARGO ALIGN_AGE_FIX ARCHIVE_DEPTH ARCHIVE_PREM COL_DROPOUT_P BYBIT_OI_SHIFT_MIN
FEATURE_GROUPS=legacy SEED=1 ./scripts/gcp_train.sh --gpu 60 384   # X27 s1; SEED=2, then SEED=3, each after the previous DONE and its log's acceptance
./scripts/gcp_logs.sh <run_id> > logs/X27_s1.log                    # X27_s2, X27_s3 — never --save
```
**Needed from Vadim:** `git push origin main`, then the three serial launches; return with each run id. Claude: fetch each log, read it against prerequisite 4 (the go/no-go's drift = exactly four items; twelve `Bybit OI: … summed … sha8=23fd0a6c, shift_min=5` lines; `cache hit`; X0's `Split` line) **before the next launch**; the read after the third, §0.3's, in a fresh session, on the all-epoch fallback against 0.5242.

#### X28 — a market-level model: one series (the pairs averaged), one label (the basket's direction): the registration. WRITTEN 2026-12-09 on Vadim's "Yes, go as recommended" (BACKLOG E12's order, row X28; trigger met 2026-12-06 by X27's read), before any dataset, loader or harness code, before the control's number was computed and before any run. 🔵 **REGISTERED 2026-12-09 — PREREQUISITE 2 (the control's six numbers) DONE the same day; PREREQUISITE 1 (the code) DONE 2026-12-10, on planted data only; the Commands block is below; **s1, s2 DONE and ACCEPTED 2026-12-10, s3 2026-12-11 (runs `20261210T150717Z`, `20261210T171305Z`, `20261210T223350Z`); READ ONCE 2026-12-11: MOVED on three seeds (+0.0243 over the control, bar 0.0177), the margin over the bar 0.74 SE — under one SE, so by WALKFORWARD §10.4 nothing is licensed until three more seeds are read: X28-6 below, REGISTERED 2026-12-11 before any of them ran.** 🔴 **X28-6 READ ONCE 2026-12-12: MOVED ON THREE, NOT ON SIX (FLAT on six) — X28 CLOSED, §5 has its row; needed from Vadim: nothing.**

**Prerequisite 2 DONE, 2026-12-09 — recorded before any X28 code beyond the control harness exists and before any run; the registration below is unedited.** `m3 basket control` (`ml/train/m3/basket.py`, commit `e94f4aa`, `tests/test_basket.py` 3 passed on planted rows first; `logs/x28_control_20261209.log`).
- **The bars.** 77,598 validation basket bars, 2025-12-14 **09:40** → 2026-09-09 20:05 UTC, twelve members on every one. The six dumps sit on identical bars with identical basket returns.
- **The label's class shares on them:** down 0.255 / flat 0.487 / up 0.259 (per pair: 0.29 / 0.41 / 0.30 on train).
- **The control at cov 0.05 on the basket label** (3,880 gated bars a run; `n_dir` 2,576–2,771): **0.5443 / 0.5503 / 0.5301 / 0.5386 / 0.5463 / 0.5210 → mean 0.5384, sd 0.0111.** This is the number X28's three plateau means are read against. With an X28 sd of the same size the bar `max(0.015, 2 × SE)` comes to ≈ 0.016.
- **The secondary's six** (the top-2 % call traded on every member, 18,624 pair-trades a run, gross): +16.96 / +47.88 / +3.63 / +43.95 / +22.78 / +15.08 → **mean +25.05 bps, sd 17.36**.
- **Described:** `dir_acc` at cov 0.02 0.577 / 0.629 / 0.534 / 0.635 / 0.586 / 0.558; at cov 0.10 0.519–0.533.
- ⚠️ **One deviation, found by this count, made before any run and shaped by no model number: `SPLIT_AT=2025-12-14T09:40:00Z`, not 09:35.** X0's global-time split cut inside the 09:35 timestamp — some pairs' 09:35 sample is the control's first validation row, the others' is its last training row — so the control's dumps hold that bar for fewer than nine pairs and it is not a basket bar. With 09:40 X28's validation bars are exactly the control's 77,598 (validity check 1); the 09:35 bar is a training bar. Acceptance: the `Split` line's val range reads `[2025-12-14 09:40 UTC → 2026-09-09 20:05 UTC]` and the `Basket:` line 77,598 validation bars.

**Prerequisite 1 DONE, 2026-12-10 — the code, written after the registration's commit and tested on planted frames and planted logs only; no real bar read, no run; the registration below is unedited.**
- **What exists.** `config.py`: `BASKET`, `SPLIT_AT` (the member minimum 9 and the name `BASKET` are constants, not knobs). `data/dataset.py`: `split_at_ns`, `split_at_indices`, `build_basket_bundle` (the one `Basket:` line: the first bar with 9 / 10 / 11 / 12 members, bars dropped under nine, train / val sample counts with their member counts, class shares per horizon on both sides). `train_m2.py`: the per-pair matrices z-scored on the bars before `SPLIT_AT`, averaged, the basket z-scored once more by the ordinary fit / apply; `meta["basket"]` (members, the per-pair statistics, the counts), `meta["split_at"]`, `split = split_at`, `pair_vocab = ["BASKET"]`. `eval_m2.py`: a checkpoint with `meta["basket"]` is rebuilt from the checkpoint alone (stored per-pair statistics → the basket → the stored basket statistics → the stored timestamp), pair `BASKET` in the dump; an ensemble, a tail window or a mismatched env is refused. `serve.py`: `unservable_reason` refuses a checkpoint whose meta has `basket`. `scripts/gcp_train.sh`: both knobs forwarded and in the go/no-go's drift list; `BASKET` without `SPLIT_AT`, `SPLIT_AT` without `BASKET`, and `BASKET` with a fold variable or `SPLIT_EMBARGO` are refused before a VM exists. `m3 basket read --runs s1=…,s2=…,s3=…` (`m3/basket.py`): the control recomputed from its six dumps, validity checks 1 and 2 first (a failure prints VOID and no verdict number), the three plateau means from the logs, the bar, the verdict, the secondary, the described rows.
- **Tests, all on planted data.** `tests/test_basket_dataset.py` (trainer image, 8): the knobs off by default and the per-pair samples untouched; every basket column = the hand mean of the z-scored members; membership steps 9 → 10 → 11 → 12 at the listings; a bar with eight members dropped and counted, one with eleven kept; the forward return = the members' mean and the label the unchanged band on it; a bar where a member lacks a forward return is no sample; `SPLIT_AT` reproduces a boundary and never cuts a timestamp in two; the second z-score fitted on training bars only, a constant column stays zero, the series rebuilt from the stored statistics bit-identical; the lazy window; the refusals. `tests/test_basket_e2e.py` (trainer image, 4): `BASKET=1` through `train_m2` → checkpoint → `eval_m2` → dump on CPU — the `Basket:` and `Split split_at` lines, the meta, serve's refusal, the dump on exactly the validation basket bars with `fwd_ret` = the members' mean, and the registered statistic from the dump equal to the trainer's selected-epoch line (validity check 2, end to end). `tests/test_basket.py` (analysis image, 6): the control's three plus the log parser and the plateau, the verdict rule by hand, the validity checks naming each planted defect. `tests/test_serve_universe.py`: the serve guard.
- **Choices the registration left open, each made before any run and shaped by no number** (described, none changes the registered statistic): (a) the second z-score is the ordinary `fit_norm_from_bundle` / `apply_norm_to_bundle`, so the ±`NORM_CLIP` winsorising and the zeroing of train-constant columns apply at both stages; (b) the per-pair statistics are fitted on the bars before `SPLIT_AT` (09:40) — for the pairs whose 09:35 sample was X0's first validation row that is one bar more than the control's fit; (c) a sample is 384 consecutive rows of the basket series, so a bar dropped under nine is skipped, not a break (the `Basket:` line prints the count; expected 0 inside validation); (d) the basket's `close` is a rebalanced equal-weight index (the cumulated mean of the members' one-bar log returns) read by eval's momentum baseline only; (e) the log prints the per-epoch `dir_acc` to three decimals, so a plateau mean is a mean of three-decimal values (≤ 0.0005 an epoch, against a bar of ≥ 0.015); (f) with three seeds the clause "every seed above the control's mean" is implied by the bar (one seed at the control's mean and two at +d give 2 × SE ≥ 2d / 3, the difference) — carried and printed all the same.
- **Acceptance, restated with prerequisite 2's deviation** (prerequisite 3's list otherwise unchanged): `knob BASKET=1`, `knob SPLIT_AT=2025-12-14T09:40:00Z`; the go/no-go's drift = exactly five items (`ARCHIVE_OI`, `ARCHIVE_OI_SHIFT_MIN`, `OI_JOIN_AT_CLOSE`, `BASKET`, `SPLIT_AT`); a `Split split_at` line with `val [2025-12-14 09:40 UTC → 2026-09-09 20:05 UTC]`; the `Basket:` line reading `dropped under 9: 0`, `val samples 77,598 members {12: 77598}` and val class shares at 240m of 0.255/0.487/0.259; `Pair embedding: ON dim=8 n_pairs=1`. **A `Basket:` line with another validation count is a void before any epoch is read** — the series would not be the control's bars.

**Commands** (written 2026-12-10; X8″'s block with `BASKET` and `SPLIT_AT` added; an estimate, not a measurement: under an hour and ≈ $0.5 a run). **Exports and launch in ONE shell; strictly serial; the dump line before every launch** (checked 2026-12-10: 1136307404 / `RqQnXg==`).
```sh
git push origin main                                # once, before the first launch
gcloud storage ls -L gs://fluxtrader-train-artifacts/dumps/latest.sql.gz --account vadim.malykh@gmail.com | grep -E 'Content-Length|CRC32C'   # must read 1136307404 / RqQnXg== — if not, STOP
export CANDLE_INTERVAL=5m PAIR_EMBED_DIM=8 EARLY_STOP_PATIENCE=20
export TRAIN_HORIZONS=60,240,1440 TRAIN_PRIMARY=240
export TRAIN_PAIRS=BTCUSDT,ETHUSDT,SOLUSDT,DOGEUSDT,WLDUSDT,HYPEUSDT,ZECUSDT,1000PEPEUSDT,ADAUSDT,AVAXUSDT,LINKUSDT,XRPUSDT
export DUMP_MAX_AGE_MIN=100000                      # the pinned 20260913T050118Z snapshot — same as X0, X8″
export ARCHIVE_OI=gs://fluxtrader-train-artifacts/archive/metrics_um_5m_83c85bd7.parquet
export ARCHIVE_OI_SHIFT_MIN=5 OI_JOIN_AT_CLOSE=1
export BASKET=1 SPLIT_AT=2025-12-14T09:40:00Z
unset VAL_OFFSET VAL_FRACTION TRAIN_FRACTION ALLOW_RECIPE_DRIFT SPLIT_EMBARGO ALIGN_AGE_FIX ARCHIVE_DEPTH ARCHIVE_PREM COL_DROPOUT_P BYBIT_OI BYBIT_OI_SHIFT_MIN
FEATURE_GROUPS=legacy SEED=1 ./scripts/gcp_train.sh --gpu 60 384   # X28 s1; SEED=2, then SEED=3, each after the previous DONE and its log's acceptance
./scripts/gcp_logs.sh <run_id> > logs/X28_s1.log                    # X28_s2, X28_s3 — never --save
```
**Needed from Vadim:** `git push origin main`, then the three serial launches; return with each run id. Claude: fetch each log, read it against the acceptance list above — the `Basket:` line first — **before the next launch**, no epoch or eval number read; after the third, in a fresh session: the three dumps into `ml/train/output/eval_dumps/`, the three logs copied to `ml/train/output/basket/logs/`, then `./scripts/m3.sh -m m3 basket read --runs s1=<id>,s2=<id>,s3=<id>`, once.

**s1 — DONE, ACCEPTED 2026-12-10 (run `20261210T150717Z`, git `7b5779f`, `logs/X28_s1.log`; VM 15:13:55 → 16:02:50 UTC, 39 epochs, early stop) — acceptance only; no plateau, epoch `dir_acc` or eval number read.** By the log's own lines: `knob SEED=1`, `BASKET=1`, `SPLIT_AT=2025-12-14T09:40:00Z`, `ARCHIVE_OI_SHIFT_MIN=5`, `OI_JOIN_AT_CLOSE=1`, no other data knob; twelve `Archive OI: … sha8=83c85bd7, shift_min=5`; `Feature groups: legacy -> 19 columns`; `Align age: ALIGN_AGE_FIX=0`; no `Embargo:`; the twelve per-pair CONSTANT lists identical to X27 s1's (X8″'s); no `BROKEN SCALE`; **`Split split_at | … train=349149 val=77598 | … val [2025-12-14 09:40 UTC → 2026-09-09 20:05 UTC]`; the `Basket:` line: `val samples 77,598 members {12: 77598}`, val class shares at 240m 0.255/0.487/0.259 — prerequisite 2's bars and shares exactly**; `Pair embedding: ON dim=8 n_pairs=1`; eval rebuilt the same `Basket:` line character for character and wrote 232,794 dump rows (77,598 × 3 horizons); the run's dump copy 1136307404 / `RqQnXg==`; checkpoint `m2_multi_20261210T150717Z_7b5779fa.pt` pushed (MD5 `jfG4vs+RXjxk/u4fcgsZdw==`).
- ⚠️ **One line of the acceptance list restated on 12-10 was wrong, and is corrected here, not met: `dropped under 9: 50`, not 0.** The 50 are the series' first 50 bars (2022-08-18 13:45 → 17:50 UTC), before the ninth pair's first feature row: BTC's frame holds 427,469 rows, the four pairs that start at 17:55 hold 427,419, and the basket holds 427,419 bars — every bar from 17:55 on is kept, none is dropped inside the series, no sample's window touches a dropped bar. The registration's own list (prerequisite 3) asks for the count printed, twelve members throughout validation and prerequisite 2's validation count — all met. The "0" was Claude's prediction written without the data. **The corrected line for s2 and s3: `bars 427,419, dropped under 9: 50`, identical to s1's `Basket:` line in full.**
- **Described, deciding nothing:** the per-pair split line reads `train=3724730 val=931176` against X0's 3724724 / 931182 — the six 09:35 samples of choice (b). The basket has **10 constant columns, not the registration's eleven**: `has_funding_oi` is constant on eleven pairs and not on WLDUSDT (one odd row at its listing, the per-pair `DEGENERATE SPIKE` X8″'s logs carry too), so the basket's column is that pair's z over the member count — a step of about 0.02 sd at WLD's listing, one training row clipped at −50, a constant on every validation bar. The registered rule applied as written (one rule for all 19 columns); nothing re-derived.
- **Not in this log** (the launcher prints them on Vadim's terminal): the go/no-go's drift listing and `cache hit`; the five knob lines and the dump copy's bytes stand in for them, as at X27.
- **Seen by the acceptance grep, recorded, not the registered statistic and nothing decided on it:** the trainer's summary line `epoch LB series @cov0.05: n=39 mean=0.5535 sd=0.0387 … selected=epoch 19 (lb=0.6375)` (Wilson lower bounds, not `dir_acc`; the selected epoch is the maximum of 39 draws with sd 0.039). The recipe of s2 and s3 is fixed by the registration; no seed is re-run, no knob changes.
- **Timing, asked by Vadim ("too fast?"): as expected.** 49 minutes on the VM against X27 s1's 3 h 36 min: about 25 minutes are the fixed setup (dump restore, image build); the rest is 39 epochs on 349,149 training samples where X27 ran 30 on 3,724,724 — a 10.7th of the samples, about a twelfth of the time per epoch.

**s2 — DONE, ACCEPTED 2026-12-10 (run `20261210T171305Z`, git `7b5779f`, `logs/X28_s2.log`; VM 17:19:43 → 17:58:58 UTC, 30 epochs, early stop) — acceptance only; no plateau, epoch, lower-bound or eval number read (this time the acceptance commands print none).** The setup block — every line from `resolved knobs` to the first epoch line, 146 lines — is identical to s1's except `knob SEED=2` and the trainer's `seed=2` line; the DB table counts are s1's; both `Basket:` lines (the trainer's and eval's) are s1's in full (`bars 427,419, dropped under 9: 50`, `val samples 77,598 members {12: 77598}`); 24 `Archive OI: … sha8=83c85bd7, shift_min=5` lines; no `BROKEN SCALE`; 232,794 dump rows; the run's dump copy 1136307404 / `RqQnXg==`, and the bucket's `latest.sql.gz` still reads the same after the run; checkpoint `m2_multi_20261210T171305Z_7b5779fa.pt` pushed, MD5 `Cy2cQsc22ZV528XH+FPPdg==`, distinct from s1's. **The acceptance command, for s3** (it prints no epoch line): `s() { awk '/^=== resolved knobs/{f=1} /^epoch 01 /{f=0} f' "$1" | grep -v '^Loaded'; }; diff <(s logs/X28_s2.log) <(s logs/X28_s3.log)` → exactly the two seed lines; `diff <(grep '^Basket: ' logs/X28_s2.log | sort -u) <(grep '^Basket: ' logs/X28_s3.log | sort -u)` → empty; then the dump copy's bytes and the checkpoint's MD5 from the bucket.

**s3 — DONE, ACCEPTED 2026-12-11 (run `20261210T223350Z`, git `960eefd`, `logs/X28_s3.log`; VM 22:47:31 → 23:31:11 UTC on 12-10, 39 epochs, early stop) — acceptance only; no plateau, epoch, lower-bound or eval number read.** The setup block (152 lines by the s2 command, `resolved knobs` to the first epoch line) is identical to s2's except `knob SEED=3` and the trainer's `seed=3` line; the `Loaded` lines and the DB table counts are s2's; both `Basket:` lines are s2's in full; 24 `Archive OI: … sha8=83c85bd7, shift_min=5` lines; no `BROKEN SCALE`; the `Split` line s1's (`train=349149 val=77598`, val from 09:40); 232,794 dump rows; the run's dump copy 1136307404 / `RqQnXg==`, and the bucket's `latest.sql.gz` reads the same (created 2026-12-04, untouched); checkpoint `m2_multi_20261210T223350Z_960eefd6.pt` pushed, MD5 `/K9Ca5sNDrKDDqESW2P3Pw==`, distinct from s1's and s2's. **One difference from s1 / s2, stated: the commit.** s3 trained on `960eefd`, not `7b5779f` (the launch clones `main`, which was pushed between the runs). `git diff --stat 7b5779f 960eefd` touches seven files — `config/runtime.exs`, an Elixir test, two VM scripts, three docs — and nothing under `ml/` or the training scripts; the trainer's code is byte-identical, and the identical setup block is the log's own evidence. Accepted.

**READ ONCE 2026-12-11 — validity PASS; MOVED on three seeds, margin over the bar +0.74 SE → three more seeds before anything else (X28-6, below).** `./scripts/m3.sh -m m3 basket read --runs s1=20261210T150717Z,s2=20261210T171305Z,s3=20261210T223350Z`, `logs/x28_read_20261211.log`, `ml/train/output/basket/read.{md,json}`; the code at `7b5779f` (untouched between the registration's prerequisite 1 and this read).
- **Validity:** (1) each dump holds the control's 77,598 validation basket bars with the control's basket return; (2) each dump's statistic equals its log's selected epoch to 0.001 (0.6565 / 0.6161 / 0.6662 against 0.656 / 0.616 / 0.666); (3) the three acceptance blocks above. The control recomputed: 0.5443 / 0.5503 / 0.5301 / 0.5386 / 0.5463 / 0.5210 → 0.5384, sd 0.0111 — prerequisite 2's numbers.
- **The verdict's numbers (plateau means of the per-epoch `sel@cov0.05 dir_acc`):** s1 **0.5755** (33 plateau epochs of 39), s2 **0.5491** (25 of 30), s3 **0.5637** (15 of 39) → **0.5627, sd 0.0132**, against the control's 0.5384: **+0.0243**; SE 0.0089, bar `max(0.015, 2 × SE)` = 0.0177; every seed above the control's mean → **MOVED**. Secondary (top 2 % traded on every member): +36.77 bps gross (37.46 / 27.42 / 45.44) against the control's +25.05 — not under, so not MOVED-BUT-NOT-EARNING.
- **Described, no verdict:** selected epochs 19 / 10 / 19 at 0.656 / 0.616 / 0.666 (`n_dir` 2,480 / 2,110 / 2,382); all-epoch means 0.5740 / 0.5500 / 0.5667; `dir_acc` at cov 0.02 0.676 / 0.641 / 0.687, at 0.10 0.614 / 0.587 / 0.605 (all three at the selected checkpoints); no plateau under 5 epochs — not the memorisation shape; the correlation of the two families' seed-averaged signed confidence **+0.138**; the day-clustered paired difference of hit − miss at cov 0.05 on the seed-averaged calls **−0.050 (se 0.101, the 43 days on which both gate)**; label shares 0.255 / 0.487 / 0.259.
- 🔴 **What this MOVED is and is not — the scrutiny a negative read would have got.** (a) **The margin is thin by this project's own history:** +0.0066 over the bar, 0.74 SE. X8″ read MOVED on three seeds and did not on six (WALKFORWARD §10.4, 2026-10-19) — the rule that sends this read to six seeds exists because of it. (b) **The selected-epoch numbers are not the result.** 0.656 / 0.616 / 0.666 are maxima over 30–39 epochs on ≈ 3,900 overlapping bars and sit 0.07–0.10 above their own runs' plateau means; the dumps are those selected checkpoints, so every dump-based row — the secondary's +36.8 and the cov 0.02 / 0.10 rows — carries that selection on X28's side and none on the control's. The secondary met its registered job (it does not veto); it is not a measure of what the model would earn. (c) **The SE is between seeds only.** Both arms are scored on one validation window whose gated bars cluster in time; the one described row that counts days instead of seeds reads −0.05 ± 0.10 on hit − miss (the verdict's +0.024 of `dir_acc` is +0.049 on that scale — inside the interval, as is zero and its negative). Three seeds agreeing says the recipe reproduces on this window, not that the window generalises; only folds answer that, and they are the trading registration's cost, not this block's. (d) **For it:** the correlation with the control's averaged call is +0.14 — this is not the per-pair model's opinion re-derived (objection (ii) of the premise check below does not describe what was trained); and none of the three runs shows the short-plateau shape objection (i) predicted. (e) The asymmetry the registration stated stands: the control was never trained on this label.
- **Licensed: X28-6 and nothing else.** No trading registration is written, no fold is trained, nothing served changes; the registration's expectation (FLAT 50 % / WORSE 30 % / MOVED 20 %) is recorded as missed on three seeds.

**Plain language first.** Today one network reads each of the twelve pairs separately and predicts that pair's own direction over the next four hours. WALKFORWARD §9.3 measured that what it gets right is mostly the *market's* direction (two-fifths of an alt trade's gross is the BTC move its side agrees with; the alts' beta to BTC is 1.2–2.3), so it is learning one thing from twelve noisy copies. This experiment trains the same network on **one** series — every input averaged across the pairs at each 5-minute bar — against **one** target, the direction of the equal-weight basket's next four hours. Averaging removes each pair's own noise from the inputs and from the label. The question is whether a model taught the market directly calls the market better than the per-pair model already does when its twelve opinions are averaged. That average — not the per-pair score — is the control, and it is named and computed before any run.

**What the record says about the premise, checked before writing.** For it: §9.3's diagnostic; §5 puts the limit at input signal-to-noise, not modelling, and "a different label" is the one reopener §5's archive-series row still names. Against it: (i) the family memorises whatever is easy, and one series is **a twelfth of the samples** (≈ 350,000 training bars against 3,724,724) for the same network; (ii) the per-pair model already pools the twelve through shared weights, so its averaged opinion may already be the cleaned market call; (iii) X1 handed the per-pair model market columns and read WORSE (−0.021) — not this design (those were added columns; this adds none), but the same information. `grep` of `docs/` for a basket or market-level target: 0 hits (BACKLOG row X28).

**Question, with the recorded expectation.** On the control's own validation bars, does the market-level model call the basket's 240-minute direction better than the six X8″ runs' basket-averaged call? **Expectation: FLAT about 50 %, WORSE about 30 %, MOVED about 20 %.** The recorded way it could be right: the averaged inputs carry the market's state with less noise than any single pair's row, and the averaged label is cleaner than twelve labels that each add a pair's own four-hour noise to the same market move. The recorded way it fails: the plateau collapses within a few epochs on a sample this small (X2's and X19's shape), or it lands on the control's number because the control already is the market call.

**Recipe: X8″'s exactly, one change, three seeds.** `FEATURE_GROUPS=legacy` (19 columns), the pinned snapshot `20260913T050118Z`, `ARCHIVE_OI=…metrics_um_5m_83c85bd7.parquet`, `ARCHIVE_OI_SHIFT_MIN=5 OI_JOIN_AT_CLOSE=1`, the same twelve `TRAIN_PAIRS`, horizons `60,240,1440` primary `240`, `--gpu 60 384`, `PAIR_EMBED_DIM=8 EARLY_STOP_PATIENCE=20`, **no** `SPLIT_EMBARGO` / `ALIGN_AGE_FIX` / `COL_DROPOUT_P` / `ARCHIVE_PREM` / `ARCHIVE_DEPTH` / `BYBIT_OI`, no fold variables. The one change: **`BASKET=1`** (with `SPLIT_AT`, below, which only reproduces X0's boundary on a series whose sample count differs). `SEED=1`, `2`, `3`, strictly serial; logs `logs/X28_s{1,2,3}.log`. Network, loss, class weights, label smoothing, learning rate, batch size, patience: untouched — in particular **no change of capacity or regularisation for the smaller sample** (both closed in §5; a model resized to fit the sample would be a second variable). With one series the pair embedding has one row and acts as a constant; it stays on so the recipe line is X8″'s.

**The basket series, defined once — fixed now, none of it tunable after a run.**
- **Members.** A pair is a member at bar *t* iff it has a feature row at *t* under the unchanged per-pair feature code. Membership therefore steps 9 → 10 (1000PEPE, 2023-05) → 11 (WLD, 2023-07) → 12 (HYPE, 2025-05) inside the training window and is twelve throughout validation. A bar with **fewer than nine** members is not a basket bar (count printed).
- **Inputs — one rule for all 19 columns, no per-column choice.** Each pair's columns are computed and z-scored exactly as today (per pair, statistics fitted on that pair's training bars only, the same degenerate-column and clip rules). The basket's value of a column at bar *t* is the **equal-weight mean of the members' z-scored values**. The basket's 19 columns are then z-scored once more with statistics fitted on the basket's training bars only (the mean of correlated unit-variance columns does not have unit variance). The eleven columns that are constant on this window stay constant; no column is added, dropped or re-derived.
- **Label.** For each horizon the basket's forward return at *t* is the **equal-weight mean of the members' own forward returns** (`fwd_ret`, the same bars, the same members as the inputs); the 3-class label applies the **unchanged fixed bands** (±0.6 % at 240m) to it. A bar where any member lacks a forward return at any horizon is not a sample. The class shares that result are recorded before the first launch (prerequisite 2) and decide nothing; the basket moves less than a single alt, so a larger flat share than the per-pair 0.41 is expected. 🔴 The band is not re-fitted to restore the class balance — that is X2's lever, closed.
- **Sequences.** A sample is 384 consecutive basket bars ending at *t*; one pseudo-pair, named `BASKET` in the dump.
- **Split — X0's boundary, by timestamp.** The global-time 80 / 20 rule would put the boundary elsewhere on a series with a different sample count, and the control's dumps exist only on X0's validation bars. So `SPLIT_AT=2025-12-14T09:35:00Z`: training samples are those with *t* before it, validation those at or after it, to 2026-09-09 20:05 UTC. The per-pair normalisation statistics are fitted on the same training bars as the control's.
- **Not servable.** `ml_inference` must refuse a checkpoint whose `meta` carries `basket` (a guard and its test are part of prerequisite 1). Nothing served changes on any outcome of this block.

**The control — the per-pair model's own basket-averaged call, on the same bars.** From each of the six X8″ dumps (`20261001T155917Z`, `20261002T053534Z`, `20261003T191545Z`, `20261017T052315Z`, `20261017T120245Z`, `20261017T180148Z`; 240m rows): at each validation bar, the mean over the member pairs of the dump's `p_up`; the control's side is long iff that mean is above 0.5 and its confidence is the distance from 0.5. The target for both arms is the basket label as defined above, rebuilt from the control dump's own per-pair `fwd_ret`. Nothing is retrained. The six numbers are computed and written into this block **before the first launch** (prerequisite 2) — the bar X28 must clear exists before X28 does.

**Statistic and gate.**
- **Per call, on a set of bars:** take the top **5 %** of the validation basket bars by confidence (tie-inclusive, the harness's `coverage_threshold`, cut per run); among those whose basket label is not flat, the share where the side equals the label — **`dir_acc` at cov 0.05 on the basket label**, with `n_dir` printed.
- **The control's six numbers:** that statistic on each dump's basket-averaged call (one checkpoint per run — the one its own selection chose).
- **X28's three numbers:** per run, the **mean over the plateau epochs** (epochs whose `loss_va` is within 0.02 of the run's minimum, §0.3's definition) of the log's per-epoch `sel@cov0.05 dir_acc` on the 240m head. *Why not the selected epoch:* X28's checkpoint is selected on this very statistic, on ≈ 3,900 heavily overlapping bars, so its selected-epoch value is biased upward by the selection; the plateau mean is §0.3's estimator of what a trained epoch scores. The control's epoch was chosen on a different statistic (its per-pair score on twelve times the bars), so its own selection bias on this one is small — stated, and it leans against X28. The selected-epoch value and the all-epoch mean are printed beside and described.
- **The bar, fixed now by rule:** `B = max(0.015, 2 × SE)`, `SE = √(sd_X28² / 3 + sd_control² / 6)` on the measured seed sds. The floor is there because three seeds can show a spuriously small sd.
- **X28's mean − the control's mean ≥ +B and every X28 seed above the control's mean → MOVED;** ≤ −B → **WORSE**; otherwise **FLAT**.
- **Secondary (it qualifies a MOVED only):** the top **2 %** of each call traded on **every member pair** in the call's direction — the pooled mean of side × the pair's own `fwd_ret` over (bar, pair), gross bps, per-pair rows from the control dumps for both arms; X28 at its selected checkpoint (its dump), family mean against the control's. A MOVED whose secondary is under the control's is **MOVED-BUT-NOT-EARNING** and licenses nothing.
- **Validity, before any verdict:** (1) X28's dump holds exactly the validation basket bars the control was computed on, and its `fwd_ret` equals the mean of the control dump's per-pair `fwd_ret` at every bar to float32 precision — the label was built as registered; (2) the statistic recomputed from X28's dump equals the log's selected-epoch `sel@cov0.05 dir_acc` to 0.001 — the two harnesses agree; (3) every acceptance line of prerequisite 3. A failure of any is a void, repaired and re-read; no number of the verdict is quoted from a void.
- **Described beside, no verdict:** plateau lengths (a plateau under 5 epochs on any seed is recorded as the memorisation shape); `dir_acc` at cov 0.02 and 0.10; the class shares; the correlation between X28's and the control's signed confidence on the same bars (near 1 means the control already is this model); the day-clustered paired difference of the two families' seed-averaged calls.

**What each outcome licenses.**
- **MOVED** → WALKFORWARD §10.4's rule first: three more seeds if the margin over the bar is under one SE. Then one registration may be *written*: how a market-level call is traded through the pairs (entries, size, cost, against the incumbent's policy), on folds that would have to be trained for it — a spend decision for Vadim. Nothing is served by this block.
- **FLAT or WORSE** → **X28 is closed**; §5 gains a row (a market-level series and label does not beat the per-pair model's own averaged call) and the archive-series row's "a different label" reopener is spent in this form. Nothing served changes.
- 🔴 **Not licensed on any outcome:** another weighting (capitalisation, volatility, liquidity, BTC alone), another member rule or minimum, per-column aggregation choices (a recomputed basket volatility, summed volume, a dispersion column), the basket's series as added columns of the per-pair model (X1, closed), a network or regulariser resized for the sample, augmentation, another band, coverage or horizon for the verdict, a fourth seed without a MOVED, re-running a seed that passed acceptance, reading against X0.

**Prerequisites, before launch, none shaped by a result:**
1. **Code** (after this registration's commit): `BASKET` and `SPLIT_AT` in `config.py` / `data/dataset.py` (the basket built after the per-pair features, forward returns and train-only normalisation; one `Basket:` log line with members by date, bars dropped under nine, train / val bar counts, class shares per horizon); `train_m2.py`: `meta["basket"]`, `meta["split_at"]`; `eval_m2.py`: the same series under the same knobs, pair `BASKET` in the dump; `serve.py`: refuse a checkpoint whose meta has `basket`; `scripts/gcp_train.sh`: both knobs on the passthrough list and in the go/no-go's recipe comparison, `BASKET` refused without `SPLIT_AT`; `m3 basket control | read` in `ml/train/m3/basket.py` (the control's six numbers; the validity checks; the read). Tests on planted data: unset = today's samples exactly; the basket column equals the hand mean of z-scored members; membership steps at a listing; a bar under nine members is dropped; the label equals the mean forward return under the fixed band; `SPLIT_AT` reproduces a given boundary; the serve guard; the control and the statistic equal a hand computation. The repository's suites stay green.
2. **The control, CPU, recorded here before the first launch:** the six numbers at cov 0.05 with their `n_dir`, mean and sd; the secondary's six; the count of validation basket bars; the basket label's class shares on those bars. (These read validation bars of dumps that have been read many times; no X28 number exists yet.)
3. **Acceptance lines in every log:** X8″'s list unchanged where it applies (`knob SEED`, `ARCHIVE_OI_SHIFT_MIN=5`, `OI_JOIN_AT_CLOSE=1`, twelve `Archive OI: … sha8=83c85bd7, shift_min=5`, `Align age: ALIGN_AGE_FIX=0`, no `Embargo:`, `Feature groups: legacy -> 19 columns`, the per-pair CONSTANT lists equal to X8″'s, no `BROKEN SCALE`) — **plus** `knob BASKET=1`, `knob SPLIT_AT=2025-12-14T09:35:00Z`, the `Basket:` line with twelve members throughout validation and a validation bar count equal to prerequisite 2's, a `Split` line whose val range reads `[2025-12-14 09:35 UTC → 2026-09-09 20:05 UTC]`, the go/no-go's drift listing exactly X8″'s three items plus `BASKET` and `SPLIT_AT`, `cache hit` on the dump; checkpoint pushed; md5 distinct across the three. A run missing any is void and re-run on the same seed.
4. **The pinned dump** — `dumps/latest.sql.gz` must read 1136307404 bytes / CRC32C `RqQnXg==` before **every** launch, exports and launch in one shell.

**Cost.** CPU: about a day of code and tests and the control's computation, Claude's. GPU: **3 runs**, each on a twelfth of the samples — an estimate, not a measurement: under an hour and ≈ $0.5 a run, most of it the VM's fixed setup; Vadim's launches. The Commands block is written into this section with prerequisite 2's numbers, before the first launch.

**Needed from Vadim:** nothing until the Commands block exists; then `git push origin main` and the three serial launches.

#### X28-6 — X28's recipe on three more seeds: the six-seed read against the same control. WRITTEN 2026-12-11, after X28's read and before any of the three ran, under the rule in force since 2026-10-19 (WALKFORWARD §10.4: a MOVED whose margin over the bar is under one SE needs six seeds) and X28's own licence line ("MOVED → §10.4's rule first"). 🔴 **READ ONCE 2026-12-12: MOVED ON THREE, NOT ON SIX (FLAT on six) — X28 CLOSED** (six-seed mean 0.5537 against the control's 0.5384, +0.0153 on a bar of 0.0150, s4 under the control; the block "READ ONCE 2026-12-12" below). Was: REGISTERED 2026-12-11; s4, s5, s6 accepted 2026-12-12.

**Plain language.** Three runs said the market-level model calls the basket's direction better than the per-pair model's averaged opinion, by a little more than the bar. The last time three seeds said that by a thin margin (X8″), three more took it back. So the same recipe runs three more times and all six are read together, by the same rule. Nothing else changes.

**Recipe: X28's exactly** — the Commands block of the X28 section above with `SEED=4`, `5`, `6`, strictly serial; logs `logs/X28_s{4,5,6}.log`. No other knob. The trainer's code is `7b5779f`'s (no file under `ml/` or the training scripts has changed since; the six-seed read's code, written today, touches `m3/basket.py`'s read only and was tested on planted dumps and logs — `tests/test_basket.py` 8 passed).

**Statistic, control and rule: X28's, unchanged, on six.** Per run the plateau mean of the per-epoch `sel@cov0.05 dir_acc` (240m); the six-seed mean (s1–s3 as read above + s4–s6) − the control's 0.5384; `B = max(0.015, 2 × SE)`, `SE = √(sd_six² / 6 + 0.0111² / 6)`. **≥ +B, every one of the six seeds above the control's mean, and the six-seed secondary not under the control's +25.05 → MOVED STANDS ON SIX; anything else → MOVED ON THREE, NOT ON SIX** (recorded with the six-seed word beside it, FLAT or WORSE). Validity as X28's, on all six dumps; a void is repaired and re-read. *One choice made here, before s4, and stated:* X8″-6 asked for "at least five of six" above the control; this read keeps X28's registered "every seed", because it is the unchanged rule and the looser clause would be chosen knowing s1–s3 are all above. Vadim may overrule it before the first launch, not after.

**What the three new runs have to do, computed from s1–s3 only.** If the six-seed sd stays near 0.013 the bar is the floor, 0.015, so the six-seed mean must reach 0.5534: **s4–s6 must average ≥ 0.544**, each above 0.5384. Three runs at the control's own level (0.538) would give +0.012 — NOT ON SIX. Expectation, recorded now: STANDS 45 % / NOT ON SIX 55 % (s2 alone is 0.011 above the control's mean on a seed sd of 0.013).

**Acceptance per log, before the next launch (no epoch, plateau or eval number read):** `s() { awk '/^=== resolved knobs/{f=1} /^epoch 01 /{f=0} f' "$1" | grep -v '^Loaded'; }; diff <(s logs/X28_s3.log) <(s logs/X28_s4.log)` → exactly the two seed lines; `diff <(grep '^Loaded' logs/X28_s3.log) <(grep '^Loaded' logs/X28_s4.log)` → empty; `diff <(grep '^Basket: ' logs/X28_s3.log | sort -u) <(grep '^Basket: ' logs/X28_s4.log | sort -u)` → empty; 24 `Archive OI: … sha8=83c85bd7, shift_min=5`; no `BROKEN SCALE`; `232,794 rows`; the run's dump copy and `latest.sql.gz` 1136307404 / `RqQnXg==`; the checkpoint's MD5 distinct from the others'; if the run's `git_sha` is not `960eefd`, `git diff --stat 960eefd <sha> -- ml/ scripts/gcp_train.sh` empty.

**What each outcome licenses.** **STANDS** → the one registration X28's block names may be *written*: how a market-level call is traded through the pairs, on folds that would have to be trained for it — a spend decision for Vadim; the six-seed mean is the number quoted from then on. **NOT ON SIX** → X28 is closed; §5 gains its row (a market-level series and label does not beat the per-pair model's own averaged call on six seeds; MOVED on three). Nothing served changes on either. 🔴 **Not licensed:** a seventh seed, choosing which seeds count, re-running a seed that passed acceptance, another statistic, coverage, bar or control for the verdict, reading s4 or s5 before s6 is accepted, and everything X28's own list forbids.

**The read — once, after s6 is accepted:**
```sh
cp logs/X28_s4.log logs/X28_s5.log logs/X28_s6.log ml/train/output/basket/logs/
bash -c 'source scripts/gcp_common.sh >/dev/null 2>&1; for r in <s4_run_id> <s5_run_id> <s6_run_id>; do gcloud storage cp gs://fluxtrader-train-artifacts/eval/$r/eval_preds.parquet ml/train/output/eval_dumps/eval_preds_$r.parquet; done'
./scripts/m3.sh -m m3 basket read --runs s1=20261210T150717Z,s2=20261210T171305Z,s3=20261210T223350Z,s4=<s4_run_id>,s5=<s5_run_id>,s6=<s6_run_id> | tee logs/x28_6_read_<date>.log
```
It writes `output/basket/read6.{md,json}`; the three-seed `read.*` is not rewritten.

**Needed from Vadim:** the Commands block of the X28 section above in one shell (the dump line first — 1136307404 / `RqQnXg==`, or STOP), last line `FEATURE_GROUPS=legacy SEED=4 ./scripts/gcp_train.sh --gpu 60 384`; return with the run id; then `SEED=5`, then `SEED=6`, each after Claude's acceptance of the previous log. ≈ 45 minutes and ≈ $1.5 a run. No push is needed for the runs (the launch clones `origin/main` = `960eefd`, whose trainer is the registered one).

**s4 — first launch attempt 2026-12-11 09:40 UTC: ABORTED BEFORE THE JOB EXISTED; no run id, no seed trained, nothing read (checked ≈ 11:45 UTC).** The bucket's newest log / eval / checkpoint / `status/latest.json` are s3's. The launcher created `fluxtrader-train` (us-central1-c) at 09:40:17 and passed the Docker GPU check at 09:44:34; its dump step's session on `fluxtrader-1` opened 09:44:39, stayed open 8 min 53 s and closed 09:53:36; no step-3 login followed on the train VM (no `run_flux_train.sh`, no tmux `fluxtrain`, no checkout). Most likely the laptop's connection dropped in the dump step (its public address changed between 09:44 and 11:40) — an inference; the collector VM answers the same `gcloud storage ls` in 52 s now. The pinned dump and the collector's cache are untouched (1136307404 / `RqQnXg==`). The train VM was left running idle; a relaunch reuses it. This is not a re-run of a seed (none ran) and changes nothing in the registration: s4 is launched again by the same block.

**s4 — DONE, ACCEPTED 2026-12-12 (run `20261211T114649Z`, git `960eefd`, `logs/X28_s4.log`; the relaunch of 12-11, VM 11:49:17 → 12:36:15 UTC, 45 epochs, early stop, status DONE) — acceptance only; no plateau, epoch-series, lower-bound or eval number read.** By the registered commands: the setup block (152 lines, `resolved knobs` to the first epoch line, `Loaded` lines apart) is identical to s3's except `knob SEED=4` and the trainer's `seed=4` line; the `Loaded` diff is empty; both `Basket:` lines are s3's in full; 24 `Archive OI: … sha8=83c85bd7, shift_min=5` lines (24 of 24); no `BROKEN SCALE`; 232,794 dump rows; the run's dump copy `dumps/20261211T114649Z.sql.gz` and `latest.sql.gz` both 1136307404 / `RqQnXg==`; checkpoint `m2_multi_20261211T114649Z_960eefd6.pt` pushed, MD5 `A011NSGXgdrG4QwDU6Ok8w==`, distinct from s1's, s2's and s3's; the commit is s3's, so no code diff applies; the log's MD5 distinct from the other three logs'; the train VM deleted itself at the end (none listed). **Seen and recorded, nothing decided on it:** a grep for the checkpoint-push lines, wider than the registered list, also printed the five `saved → /models/m2_multi.pt` lines — the selected epochs' selection scores (maxima, not the statistic; the verdict reads plateau means, once, after s6). The six-seed rule, bar and clause were fixed on 12-11 before this run existed and are unchanged. **s5 is next: the same block, `SEED=5`.** Checked the same day: `origin/main` is still `960eefd`; local `main` differs from it under `ml/` in `m3/basket.py` and `tests/test_basket.py` only (the six-seed read's code, 12-11) — so `main` is not pushed before s6 has run, or s5 / s6 would train on a commit whose `ml/` diff against `960eefd` is not empty.

**s5 — DONE, ACCEPTED 2026-12-12 (run `20261211T195051Z`, git `960eefd`, `logs/X28_s5.log`; launched 19:50:51, train start 20:03:08 → ended 20:41:29 UTC 12-11, 26 epoch lines, early stop, status DONE) — acceptance only; no plateau, epoch-series, lower-bound or eval number read.** By the registered commands, against s4: the setup block (152 lines, `resolved knobs` to the first epoch line, `Loaded` lines apart) is identical to s4's except `knob SEED=5` and the trainer's `seed=5` line; the `Loaded` diff is empty; both `Basket:` lines are s4's in full; 24 `Archive OI: … sha8=83c85bd7, shift_min=5` lines (24 of 24); no `BROKEN SCALE`; 232,794 dump rows; the run's dump copy `dumps/20261211T195051Z.sql.gz` and `latest.sql.gz` both 1136307404 / `RqQnXg==`; checkpoint `m2_multi_20261211T195051Z_960eefd6.pt` pushed, MD5 `6KmuRw/U77+nJCMujHPn6g==`, distinct from s1's, s2's, s3's and s4's (read from the bucket listing, not the log); `eval/20261211T195051Z/eval_preds.parquet` present (5,303,747 bytes); the commit is s3's and s4's, so no code diff applies; the log's MD5 distinct from the other four logs'; the log's own lines carry the run id and the seed its filename says; the train VM deleted itself at the end (none listed). **Seen and recorded, nothing decided on it:** a grep for the run's end marker, wider than the registered list, printed `Early stop at epoch 26 (no sel-score improve for 20 epochs)` — so the last selection maximum sits at epoch 6 and the run is the shortest of the five (39 / 30 / 39 / 45 / 26). That is a fact about the selection score, not the statistic; the plateau and its length are the read's to compute, once, after s6, by the code as it stands. The six-seed rule, bar and clause were fixed on 12-11 before this run existed and are unchanged. **s6 is next and last: the same block, `SEED=6`.** Checked the same day: `origin/main` is still `960eefd`; local `main` differs from it under `ml/` in `m3/basket.py` and `tests/test_basket.py` only — no push before s6 has run.

**s6 — DONE, ACCEPTED 2026-12-12 (run `20261212T022524Z`, git `960eefd`, `logs/X28_s6.log`; launched 02:25:24, train start 02:31:43 → ended 03:27:42 UTC 12-12, 60 epoch lines, status DONE) — acceptance only; no plateau, epoch-series, lower-bound or eval number read; the registered commands only (no end-marker grep this time; the status and the checkpoint read from the bucket).** Against s5: the setup block (152 lines, `resolved knobs` to the first epoch line, `Loaded` lines apart) is identical to s5's except `knob SEED=6` and the trainer's `seed=6` line; the `Loaded` diff is empty; both `Basket:` lines are s5's in full; 24 `Archive OI: … sha8=83c85bd7, shift_min=5` lines (24 of 24); no `BROKEN SCALE`; 232,794 dump rows; the run's dump copy `dumps/20261212T022524Z.sql.gz` and `latest.sql.gz` both 1136307404 / `RqQnXg==`; checkpoint `m2_multi_20261212T022524Z_960eefd6.pt` pushed, MD5 `1UXxp8HWCidID4HbxSoQlw==`, distinct from the other five; `eval/20261212T022524Z/eval_preds.parquet` present (5,337,920 bytes); the commit is s3's–s5's, so no code diff applies; the log's MD5 distinct from the other five logs'; the log's own lines carry the run id and the seed its filename says; the train VM deleted itself at the end (none listed). Described, deciding nothing: the launcher's GPU differed by run (T4 on s1 and s5, L4 on s2, s3, s4, s6 — the status markers' `accelerator`), as it already did inside s1–s3. **All six seeds are accepted; the six-seed read is next, once.** `origin/main` was `960eefd` through this launch (checked after a fetch), so the no-push condition held for every run.

**READ ONCE 2026-12-12 — validity PASS; MOVED ON THREE, NOT ON SIX (FLAT on six) → X28 is CLOSED; §5 has its row.** `./scripts/m3.sh -m m3 basket read --runs s1=20261210T150717Z,s2=20261210T171305Z,s3=20261210T223350Z,s4=20261211T114649Z,s5=20261211T195051Z,s6=20261212T022524Z`, `logs/x28_6_read_20261212.log` (= `ml/train/output/basket/read6.md`, md5 `c5e1f42a…`; `read6.json` `1cc21baf…`); the read's code at `fa37d14` (written 12-11 before s4 ran, untouched since); the three-seed `read.*` not rewritten (md5 unchanged). Run once; no second form, statistic or seed list.
- **Validity:** (1) every one of the six dumps holds the control's 77,598 validation basket bars with the control's basket return; (2) each dump's statistic equals its log's selected epoch to 0.001 (s4 0.6420 / 0.642, s5 0.5826 / 0.583, s6 0.6316 / 0.632); (3) the six acceptance blocks above. The control recomputed: 0.5384, sd 0.0111 — prerequisite 2's numbers.
- **The verdict's numbers (plateau means of the per-epoch `sel@cov0.05 dir_acc`):** s1 0.5755, s2 0.5491, s3 0.5637 (as read on 12-11), **s4 0.5327** (42 plateau epochs of 45), **s5 0.5474** (20 of 26), **s6 0.5540** (15 of 60) → **0.5537, sd 0.0147**, against the control's 0.5384: **+0.0153**; SE 0.0075, bar `max(0.015, 2 × SE)` = 0.0150 — the mean clears the bar by 0.0003 (+0.03 SE). **Every seed above the control's mean: NO — s4 is 0.0057 under it.** By the registered rule (the mean ≥ the bar AND every seed above AND the secondary not under) → **MOVED ON THREE, NOT ON SIX**, the six-seed word FLAT. Secondary (top 2 % traded on every member): +26.60 bps gross against the control's +25.05 — not under; it qualifies a MOVED only and there is none.
- **What the three new runs did:** s4–s6 average 0.5447 — +0.0063 over the control, against s1–s3's +0.0243. The block computed beforehand that they had to average ≥ 0.544 for the mean to reach the bar; they did, by 0.0007, and one of them sat under the control. Expectation recorded on 12-11: STANDS 45 % / NOT ON SIX 55 % — the more likely outcome happened.
- **Described, no verdict:** selected epochs 25 / 6 / 41 at 0.642 / 0.583 / 0.632 (`n_dir` 1,891 / 2,398 / 1,881); all-epoch means 0.5345 / 0.5432 / 0.5440 (six-seed all-epoch mean 0.5521); the secondary by seed 37.46 / 27.42 / 45.44 / **24.55 / 14.49 / 10.23** — each of the three new seeds under the control's +25.05; `dir_acc` at cov 0.02 0.663 / 0.600 / 0.602, at 0.10 0.594 / 0.572 / 0.593; no plateau under 5 epochs; the correlation of the two families' seed-averaged signed confidence +0.135 (three seeds: +0.138); the day-clustered paired difference of hit − miss at cov 0.05 on the seed-averaged calls **−0.155 (se 0.122, the 42 days on which both gate)** (three seeds: −0.050, se 0.101); label shares 0.255 / 0.487 / 0.259.
- 🔴 **What decided it, stated plainly — the scrutiny a positive read would have got.** (a) **One clause decided the word.** The mean passed its bar by +0.03 SE; "every seed above the control" failed on s4. Under X8″-6's looser "at least five of six" the letter would have read STANDS. That choice was written on 12-11 before s4 existed, with the reason (the unchanged registered rule; the looser clause would have been chosen knowing s1–s3), and offered to Vadim to overrule before the first launch, not after; it was not overruled, so it stands and is not re-opened now that its consequence is known. (b) **The evidence does not lean the other way either.** A pass by 0.0003 on a floor bar is not a margin; the second three seeds gave a quarter of the first three's difference; every new seed's money row is under the control's; and the only row that counts days instead of seeds moved from −0.05 to −0.16 — the market-level calls hit less often than the control's on the days both gate, not more (inside 1.3 se of zero, described). The X8″ pattern — MOVED on three, taken back by the next three — repeated. (c) **What is NOT shown:** that the market-level model is worse than the per-pair model's averaged call (six of six all-epoch means are at or above the control's weakest seed; the word is FLAT, not WORSE), or that the two carry the same information (correlation +0.135 — they are different calls of similar quality).
- **Licensed: nothing.** X28 is closed; no trading registration is written, no fold is trained, nothing served changes. §5 gains the row "a market-level series and label". 🔴 Not licensed, as registered: a seventh seed, choosing which seeds count, the five-of-six clause after the fact, another statistic / coverage / bar / control, an ensemble of the two families on the strength of the +0.135 correlation (a new question — it needs its own registration under the freeze's clause, and §5's ensembling row to overcome).

#### X29 — is the served model handicapped by its age? Freshness at matched training size, read on the model's score: the registration. WRITTEN 2026-12-22 on Vadim's "Yes, please go as recommended" (the 2026-12-22 brainstorm, BACKLOG row X29), before any split, launcher or read code, before the dump it runs on exists and before any run. 🔴 **READ ONCE 2026-12-25: NOT SEPARATED, FINAL ON THREE SEEDS — X29 CLOSED** (fresh 0.5553 against stale 0.5546, d +0.0006, SE 0.0029, bar 0.008, interval [−0.0052, +0.0064]; case (b) not met, no further seeds; the block "READ ONCE 2026-12-25" below). Was: REGISTERED 2026-12-22; the six launches accepted 12-22 … 12-25, the dump pinned (2716316230 bytes / CRC32C `1xhYXw==`).

**Prerequisite 1 DONE, 2026-12-22 — the code, written after the registration's commit (`91cd8a9`) and tested on planted frames and planted logs only; no dump exists, no run, no X29 number read; the registration below is unedited.**
- **What exists.** `config.py`: `TRAIN_END_AT`, `TRAIN_MATCH_AT` (beside `SPLIT_AT`). `data/dataset.py`: `train_window_at_indices` — validation = samples at or after `SPLIT_AT`; train = samples before `TRAIN_END_AT`, the newest N when `TRAIN_MATCH_AT` is set (N = the count before it), the start rounded down to a whole timestamp. `train_m2.py`: split kind `train_window_at`, the one line `Split train_window_at | split_at=… train_end_at=… train_match_at=… match_n=… gap_samples=… | train=… val=… | train [… → …] | val [… → …]`, `meta["split"]`, `train_end_at`, `train_match_at`, `train_match_n` beside the stored `train_start` / `train_end` / `val_start` / `val_end`; refused with `BASKET`, with `SPLIT_EMBARGO` or a fold variable, half-set, out of order, or with an empty side. `eval_m2.py`: `split_from_meta` rebuilds the validation rows from the stored boundaries for this kind as for a fold. `scripts/gcp_train.sh`: both knobs forwarded and in the go/no-go's drift list; `SPLIT_AT` without `BASKET` allowed only with `TRAIN_END_AT`; the same refusals before a VM exists. `m3 freshness accept | read` (`ml/train/m3/freshness.py`): `accept` prints one run's setup lines and checks them against this block — it reads no epoch line, lower bound or eval table; `read` prints the validity lines first (a failure prints VOID and no verdict number), picks plateau or all-epoch means by the plateau lengths alone, applies the rule, says whether three more seeds are owed (case a / b), prints the secondary and the described rows (the by-half and per-pair rows when the six dumps are in `ml/train/output/eval_dumps/`), and writes `output/freshness/read.{md,json}` (`read6.*` on six, `read.*` untouched).
- **Tests, all on planted data.** `tests/test_train_window_at.py` (trainer image, 6): the knobs off by default; the stale shape (a gap, on neither side); the fresh shape (count N … N + one timestamp's samples − 1, a whole-timestamp start, late listings, no training label reaching a validation price); stamps out of order and an empty match; both arms through `train_m2` → checkpoint → `eval_m2` → dump on CPU (the Split lines, the meta, normalisation fitted on each arm's own rows, the same validation rows and returns in both dumps); nine trainer refusals. `tests/test_freshness.py` (analysis image, 7): the parser and the plateau by hand; the Split line and each planted defect; the verdict rule by hand on three and on six, cases (a) and (b) and their absence; the reading choice; validity naming six planted defects; the secondary's veto; `read` end to end (three, six, a void that prints no verdict number, a not-final heading); `accept` passing a good log with no epoch or eval number in its output and naming six planted defects; the by-half rows by hand. The basket, column-dropout, open-interest-join, Bybit and serve suites stay green in both images.
- **One check against real logs, on the control family already read (no X29 number exists):** the parser run on `logs/X8pp_s{1..6}.log` reproduces the registered control exactly — all-epoch means 0.5259 / 0.5276 / 0.5254 / 0.5161 / 0.5289 / 0.5212, plateau lengths 26 / 22 / 23 / 23 / 21 / 13 — and each eval report's cov-0.05 row is its run's selected epoch to the log's three decimals.
- **Choices the registration left open, each made before any dump or run and shaped by no number** (none changes the registered statistic): (a) "eval's cov-0.05 row is the selected epoch's" is held to 0.0011 on the lower bound and 0.5 % on `n_dir` — the trainer's and eval's passes count `n_dir` a few bars apart on real logs (31,379 against 31,370 on X8″ s1); (b) the fresh arm's count may exceed N by at most eleven (twelve pairs, one timestamp), as registered, and the read also requires `match_n` to equal the stale arm's printed train count; (c) the by-half rows use one cov-0.05 threshold over the whole window, then cut the gated bars at the window's midpoint in time; (d) the selected checkpoints of X29 are ordinary per-pair checkpoints and `serve.py` would load one — the registration, not a guard, keeps them out of serving.

**Commands** (written 2026-12-22 with the code; X8″'s block with the three stamps; an estimate, not a measurement: ≈ 2.5–3 h and $1.5 a run). **Exports and launch in ONE shell; strictly serial; return with each run id and wait for its acceptance before the next launch.** The FIRST launch makes the new dump (its line `cache miss → async dump`); every later one must reuse it — the bytes line must read the pin recorded below after stale s1, or STOP.
```sh
git push origin main                                # once, before the first launch
export CANDLE_INTERVAL=5m PAIR_EMBED_DIM=8 EARLY_STOP_PATIENCE=20
export TRAIN_HORIZONS=60,240,1440 TRAIN_PRIMARY=240
export TRAIN_PAIRS=BTCUSDT,ETHUSDT,SOLUSDT,DOGEUSDT,WLDUSDT,HYPEUSDT,ZECUSDT,1000PEPEUSDT,ADAUSDT,AVAXUSDT,LINKUSDT,XRPUSDT
export ARCHIVE_OI=gs://fluxtrader-train-artifacts/archive/metrics_um_5m_83c85bd7.parquet
export ARCHIVE_OI_SHIFT_MIN=5 OI_JOIN_AT_CLOSE=1
export SPLIT_AT=2026-06-14T00:00:00Z
unset VAL_OFFSET VAL_FRACTION TRAIN_FRACTION ALLOW_RECIPE_DRIFT SPLIT_EMBARGO ALIGN_AGE_FIX ARCHIVE_DEPTH ARCHIVE_PREM COL_DROPOUT_P BYBIT_OI BYBIT_OI_SHIFT_MIN BASKET TRAIN_MATCH_AT

# 1 — stale s1: the ONLY launch that makes a dump
export DUMP_MAX_AGE_MIN=30 DUMP_POLL_TRIES=480
TRAIN_END_AT=2025-12-13T00:00:00Z FEATURE_GROUPS=legacy SEED=1 ./scripts/gcp_train.sh --gpu 60 384

# 2 … 6 — every later launch, in this order: fresh s1, stale s2, fresh s2, stale s3, fresh s3
export DUMP_MAX_AGE_MIN=100000
gcloud storage ls -L gs://fluxtrader-train-artifacts/dumps/latest.sql.gz --account vadim.malykh@gmail.com | grep -E 'Content-Length|CRC32C'   # must read X29's pin: Content-Length 2716316230, CRC32C 1xhYXw== (recorded below after stale s1) — if not, STOP
#   a fresh run:
TRAIN_END_AT=2026-06-13T00:00:00Z TRAIN_MATCH_AT=2025-12-13T00:00:00Z FEATURE_GROUPS=legacy SEED=1 ./scripts/gcp_train.sh --gpu 60 384
#   a stale run:
TRAIN_END_AT=2025-12-13T00:00:00Z FEATURE_GROUPS=legacy SEED=2 ./scripts/gcp_train.sh --gpu 60 384
```
The go/no-go must list the drift as exactly `ARCHIVE_OI`, `ARCHIVE_OI_SHIFT_MIN`, `OI_JOIN_AT_CLOSE`, `SPLIT_AT`, `TRAIN_END_AT` (five; a fresh run also `TRAIN_MATCH_AT`, six) and must not say `fold`. **Claude, after each run id:** `./scripts/gcp_logs.sh <run_id> > logs/X29_<arm>_s<n>.log`, then `./scripts/m3.sh -m m3 freshness accept --arm <arm> --log /workspace/train/…` on a copy under `ml/train/output/freshness/logs/` (with `--prev` the same arm's previous seed), the run's dump copy against the pin, the checkpoint's MD5, the CONSTANT lists across the arms — before the next launch. After the sixth: the six dumps into `ml/train/output/eval_dumps/`, then `./scripts/m3.sh -m m3 freshness read --stale s1=<id>,s2=<id>,s3=<id> --fresh s1=<id>,s2=<id>,s3=<id>`, once. **After X29, `dumps/latest.sql.gz` is X29's dump, not the X0 snapshot** — an X0-comparable launch must restore `dumps/20260913T050118Z.sql.gz` first (X21's three restore lines).

**X29's dump pin (prerequisite 3), recorded 2026-12-22 from stale s1's own copy: `dumps/20261222T063932Z.sql.gz` = 2716316230 bytes, CRC32C `1xhYXw==`; `dumps/latest.sql.gz` reads the same (created 07:45:23 UTC).** The X0 snapshot `dumps/20260913T050118Z.sql.gz` is untouched (1136307404 / `RqQnXg==`). Launches 2–6 must see 2716316230 / `1xhYXw==` on the check line, or STOP.

**stale s1 — DONE, ACCEPTED 2026-12-22 (run `20261222T063932Z`, git `c9174e7`, `logs/X29_stale_s1.log`, md5 `6a17a6968f4da0e5a03eafecf5016a77`; VM 06:45:54 → 11:05:51 UTC, of which about an hour waiting for the new dump; 27 epochs, early stop) — acceptance only; no epoch, plateau, lower-bound or eval number read (`m3 freshness accept --arm stale` prints none).** `Split train_window_at | split_at=2026-06-14T00:00:00Z train_end_at=2025-12-13T00:00:00Z train_match_at=- match_n=- gap_samples=632448 | train=3719882 val=657624 | train [2022-08-19 21:45 UTC → 2025-12-12 23:55 UTC] | val [2026-06-14 00:00 UTC → 2026-12-21 06:45 UTC]` — **so the fresh arm must print `match_n=3719882`, a train count of 3,719,882 … 3,719,893, and this validation range and count (657,624) exactly.** Knobs set: `ARCHIVE_OI`, `ARCHIVE_OI_SHIFT_MIN=5`, `CANDLE_INTERVAL`, `EARLY_STOP_PATIENCE`, `FEATURE_GROUPS`, `OI_JOIN_AT_CLOSE=1`, `PAIR_EMBED_DIM`, `SEED=1`, `SPLIT_AT`, `TRAIN_END_AT` (no `TRAIN_MATCH_AT`, no fold variable); 24 `Archive OI … sha8=83c85bd7, shift_min=5` lines; `OI join: OI_JOIN_AT_CLOSE=1`; `Align age: ALIGN_AGE_FIX=0`; no `Embargo:`; `Feature groups: legacy -> 19 columns`; `Pair embedding: ON dim=8 n_pairs=12`; no `BROKEN SCALE`; no traceback; `=== finish: DONE`; setup block 139 lines; DB table counts candles 32,199,070 / orderbook_snapshots 13,158,257 / market_trades 9,212,028. The run's dump copy = the pin above. Checkpoint `checkpoints/m2_multi_20261222T063932Z_c9174e75.pt`, MD5 `4neUI4/uEAtg+afUX+P05w==`, shared with no other of the bucket's 138 checkpoint objects but the launcher's alias `latest.pt`. **CONSTANT lists, the stale arm's, for the cross-arm check at fresh s1:** eleven pairs 11 of 19 (the eight book and trade columns, `has_book`, `has_trades`, `has_funding_oi`); **WLDUSDT and `_global` 10 — `has_funding_oi` is not constant there (one odd row of 359,074 for WLDUSDT), as in X8″ on the old dump.** The fresh arm must print these thirteen lists; a difference goes to Vadim before any epoch number is read. Trainer code: `git diff c9174e7 main` outside `fluxtrader2/` is empty on 12-22, so a launch that clones a later `main` runs the same trainer.

**fresh s1 — DONE, ACCEPTED 2026-12-23 (run `20261222T114728Z`, git `8a5b90e`, `logs/X29_fresh_s1.log`, md5 `f667bf56372d2bd58799965065bfdc6a`; VM 11:54:04 → 15:27:59 UTC on 12-22; 29 epochs, early stop) — acceptance only; no epoch, plateau, lower-bound or eval number read.** `Split train_window_at | split_at=2026-06-14T00:00:00Z train_end_at=2026-06-13T00:00:00Z train_match_at=2025-12-13T00:00:00Z match_n=3719882 gap_samples=3456 | train=3719889 val=657624 | train [2023-04-19 16:15 UTC → 2026-06-12 23:55 UTC] | val [2026-06-14 00:00 UTC → 2026-12-21 06:45 UTC]` — `match_n` is the stale arm's train count, the train count is N + 7 (inside the registered eleven), the validation range and count are the stale arm's exactly. `m3 freshness accept --arm fresh` exit 0: eleven knobs = the stale arm's ten plus `TRAIN_MATCH_AT` (`SEED=1`, no fold variable); 24 `Archive OI … sha8=83c85bd7, shift_min=5` lines; `OI join: OI_JOIN_AT_CLOSE=1`; `Align age: ALIGN_AGE_FIX=0`; no `Embargo:`; `Feature groups: legacy -> 19 columns`; `Pair embedding: ON dim=8 n_pairs=12`; no `BROKEN SCALE`; no traceback; `=== finish: DONE`; setup block 140 lines (the stale arm's 139 plus the `TRAIN_MATCH_AT` knob line — the knobs-to-`Split` lines differ from stale s1's in `TRAIN_END_AT`, `TRAIN_MATCH_AT` and the `Split` line only); DB table counts as stale s1's (32,199,070 / 13,158,257 / 9,212,028). The dump was reused, not remade (`cache ≤ 100000m`, a copy of `latest.sql.gz`): the run's copy `dumps/20261222T114728Z.sql.gz` = 2716316230 bytes / CRC32C `1xhYXw==`, and `dumps/latest.sql.gz` still reads the pin (created 07:45:23 UTC on 12-22). Checkpoint `checkpoints/m2_multi_20261222T114728Z_8a5b90e8.pt`, MD5 `Yat4HKQEqw9hgIoHxWcyGw==`, shared with no other of the bucket's 140 checkpoint objects but the alias `latest.pt` (stale s1's is `4neUI4/uEAtg+afUX+P05w==`). **CONSTANT lists: the thirteen equal the stale arm's line for line** (eleven pairs 11, WLDUSDT and `_global` 10). Trainer code: `git diff c9174e7 8a5b90e` outside `fluxtrader2/` is empty. One difference between the arms' logs that is not an acceptance line and follows from the design: the `DEGENERATE SPIKE` warnings (a few bars of `hl_range` beyond 50 sd of the training window's scale; WLDUSDT's one odd `has_funding_oi` row) number 14 in stale s1 and 10 in fresh s1 — BTCUSDT and 1000PEPEUSDT fall under the 50-sd line on the later window's scale; the spike rows themselves are the same bars. **For stale s2's acceptance: `--prev` = `X29_stale_s1.log`; it must print stale s1's `Split` line exactly.**

**stale s2 — DONE, ACCEPTED 2026-12-23 (run `20261222T210024Z`, git `8a5b90e`, `logs/X29_stale_s2.log`, md5 `df5658e101d97ad561977cf3b9b04a44`; train start 21:10:40 → finish 23:52:22 UTC on 12-22; 21 epochs, early stop) — acceptance only; no epoch, plateau, lower-bound or eval number read.** The `Split` line is stale s1's character for character (`train=3719882 val=657624`, `gap_samples=632448`, the same two ranges). `m3 freshness accept --arm stale --prev X29_stale_s1.log`: every log-side line holds — the ten knobs of stale s1 with `SEED=2` (no `TRAIN_MATCH_AT`, no fold variable); 24 `Archive OI … sha8=83c85bd7, shift_min=5` lines; `OI join: OI_JOIN_AT_CLOSE=1`; `Align age: ALIGN_AGE_FIX=0`; no `Embargo:`; `Feature groups: legacy -> 19 columns`; `Pair embedding: ON dim=8 n_pairs=12`; no `BROKEN SCALE`; no traceback; `=== finish: DONE`; setup block 139 lines, **2 lines differing from stale s1's, both seed lines**; DB table counts as before (32,199,070 / 13,158,257 / 9,212,028); 14 `DEGENERATE SPIKE` warnings, as stale s1. The dump was reused (`cache ≤ 100000m`): the run's copy `dumps/20261222T210024Z.sql.gz` = 2716316230 bytes / CRC32C `1xhYXw==`, and `dumps/latest.sql.gz` still reads the pin. Checkpoint `checkpoints/m2_multi_20261222T210024Z_8a5b90e8.pt`, MD5 `1oy78/6nPQiq/v1UUrPYGQ==`, shared with no other of the bucket's 141 checkpoint objects but the alias `latest.pt`. **CONSTANT lists: the thirteen equal stale s1's and fresh s1's line for line.** Trainer code: the same commit as fresh s1; `git diff 8a5b90e main` outside `fluxtrader2/` touches `docs/` only on 12-23. One count noted, not an acceptance line and no score behind it: 21 epochs is the shortest run of the family so far (X8″ and X28: 25–45; stale s1 27, fresh s1 29) — with patience 20 the stop fell early; whether the verdict is read on plateau or on all-epoch means is decided at the read by the plateau lengths alone, as registered, and a seed that passed acceptance is not re-run. **For fresh s2's acceptance: `--prev` = `X29_fresh_s1.log`; it must print fresh s1's `Split` line exactly (`match_n=3719882`, `train=3719889`, `val=657624`).**

**fresh s2 — DONE, ACCEPTED 2026-12-24 (run `20261223T134118Z`, git `8a5b90e`, `logs/X29_fresh_s2.log`, md5 `acb197dd321c4e2d0099c6baa01f54c1`; train start 13:51:28 → finish 16:48:56 UTC on 12-23; 22 epochs, early stop) — acceptance only; no epoch, plateau, lower-bound or eval number read.** The `Split` line is fresh s1's character for character (`match_n=3719882`, `train=3719889`, `val=657624`, `gap_samples=3456`, the same two ranges). `m3 freshness accept --arm fresh --prev X29_fresh_s1.log`: every log-side line holds — the eleven knobs of fresh s1 with `SEED=2` (no fold variable); 24 `Archive OI … sha8=83c85bd7, shift_min=5` lines; `OI join: OI_JOIN_AT_CLOSE=1`; `Align age: ALIGN_AGE_FIX=0`; no `Embargo:`; `Feature groups: legacy -> 19 columns`; `Pair embedding: ON dim=8 n_pairs=12`; no `BROKEN SCALE`; no traceback; `=== finish: DONE`; setup block 140 lines, **2 lines differing from fresh s1's, both seed lines**; DB table counts as before (32,199,070 / 13,158,257 / 9,212,028); 10 `DEGENERATE SPIKE` warnings, as fresh s1. The dump was reused (`cache ≤ 100000m`): the run's copy `dumps/20261223T134118Z.sql.gz` = 2716316230 bytes / CRC32C `1xhYXw==`, `dumps/latest.sql.gz` still reads the pin (created 07:45:23 UTC on 12-22), the X0 snapshot untouched (1136307404 / `RqQnXg==`). Checkpoint `checkpoints/m2_multi_20261223T134118Z_8a5b90e8.pt`, MD5 `/2TftRvzUEpuan728gCzxg==`, shared with no other of the bucket's 142 checkpoint objects but the alias `latest.pt`. **CONSTANT lists: the thirteen equal the three earlier runs' line for line** (one md5 over the sorted lists of all four logs). Trainer code: the same commit as fresh s1 and stale s2; `git diff 8a5b90e HEAD` outside `fluxtrader2/` touches `docs/` only on 12-24. One count noted, not an acceptance line and no score behind it: 22 epochs — with stale s2's 21 the two shortest of the family; the plateau-or-all-epoch choice is made at the read by the plateau lengths alone, as registered. **For stale s3's acceptance: `--prev` = `X29_stale_s2.log`; it must print stale s1's `Split` line exactly (`train=3719882 val=657624`, `gap_samples=632448`).**

**stale s3 — DONE, ACCEPTED 2026-12-25 (run `20261224T082723Z`, git `8a5b90e`, `logs/X29_stale_s3.log`, md5 `1a2e6d1003fcc6fca80c57e71192a256`; train start 08:34:03 → finish 11:27:41 UTC on 12-24; 23 epochs, early stop) — acceptance only; no epoch, plateau, lower-bound or eval number read.** The `Split` line is stale s1's and stale s2's character for character (one md5 over the three lines; `train=3719882 val=657624`, `gap_samples=632448`, the same two ranges). `m3 freshness accept --arm stale --prev X29_stale_s2.log`: every log-side line holds — the ten knobs of stale s1 with `SEED=3` (no `TRAIN_MATCH_AT`, no fold variable); 24 `Archive OI … sha8=83c85bd7, shift_min=5` lines; `OI join: OI_JOIN_AT_CLOSE=1`; `Align age: ALIGN_AGE_FIX=0`; no `Embargo:`; `Feature groups: legacy -> 19 columns`; `Pair embedding: ON dim=8 n_pairs=12`; no `BROKEN SCALE`; no traceback; `=== finish: DONE`; setup block 139 lines, **2 lines differing from stale s2's, both seed lines**; DB table counts as before (32,199,070 / 13,158,257 / 9,212,028); 14 `DEGENERATE SPIKE` warnings, as stale s1 and s2. The dump was reused (`cache ≤ 100000m`): the run's copy `dumps/20261224T082723Z.sql.gz` = 2716316230 bytes / CRC32C `1xhYXw==`, `dumps/latest.sql.gz` still reads the pin (created 07:45:23 UTC on 12-22), the X0 snapshot untouched (1136307404 / `RqQnXg==`). Checkpoint `checkpoints/m2_multi_20261224T082723Z_8a5b90e8.pt`, MD5 `jCwXxgTZNarpMR/qGtueQQ==`, shared with no other of the bucket's 143 checkpoint objects but the alias `latest.pt` (no other MD5 in the bucket is held twice). **CONSTANT lists: the thirteen equal the four earlier runs' line for line** (one md5 over the accept tool's sorted lists of all five logs). Trainer code: the same commit as fresh s1, stale s2 and fresh s2; `git diff 8a5b90e HEAD` outside `fluxtrader2/` touches `docs/` only on 12-25. Epoch count noted, not an acceptance line: 23 (the stale arm: 27 / 21 / 23). **For fresh s3's acceptance: `--prev` = `X29_fresh_s2.log`; it must print fresh s1's `Split` line exactly (`match_n=3719882`, `train=3719889`, `val=657624`, `gap_samples=3456`). After it: the six dumps into `ml/train/output/eval_dumps/`, then `m3 freshness read`, once.**

**fresh s3 — DONE, ACCEPTED 2026-12-25 (run `20261224T204014Z`, git `8a5b90e`, `logs/X29_fresh_s3.log`, md5 `d8b8acfef007b8eeba1af8ef9f6b553a`; train start 20:42:52 → finish 23:28:06 UTC on 12-24; 21 epochs, early stop) — acceptance only; no epoch, plateau, lower-bound or eval number read. THE SIXTH AND LAST LAUNCH: all six runs accepted.** The `Split` line is fresh s1's and fresh s2's character for character (one md5 over the three lines; `match_n=3719882`, `train=3719889`, `val=657624`, `gap_samples=3456`, the same two ranges). `m3 freshness accept --arm fresh --prev X29_fresh_s2.log` exit 0: every log-side line holds — the eleven knobs of fresh s1 with `SEED=3` (no fold variable); 24 `Archive OI … sha8=83c85bd7, shift_min=5` lines; `OI join: OI_JOIN_AT_CLOSE=1`; `Align age: ALIGN_AGE_FIX=0`; no `Embargo:`; `Feature groups: legacy -> 19 columns`; `Pair embedding: ON dim=8 n_pairs=12`; no `BROKEN SCALE`; no traceback; `=== finish: DONE`; setup block 140 lines, **2 lines differing from fresh s2's, both seed lines**; DB table counts as before (32,199,070 / 13,158,257 / 9,212,028); 10 `DEGENERATE SPIKE` warnings, as fresh s1 and s2. The dump was reused (`cache ≤ 100000m`): the run's copy `dumps/20261224T204014Z.sql.gz` = 2716316230 bytes / CRC32C `1xhYXw==`, `dumps/latest.sql.gz` still reads the pin (created 07:45:23 UTC on 12-22), the X0 snapshot untouched (1136307404 / `RqQnXg==`). Checkpoint `checkpoints/m2_multi_20261224T204014Z_8a5b90e8.pt`, MD5 `HjLXhD4vW4LgS1GtjrMYrw==`, shared with no other of the bucket's 144 checkpoint objects but the alias `latest.pt` (no other MD5 in the bucket is held twice) — **the six X29 checkpoints' MD5s are distinct.** **CONSTANT lists: the thirteen equal the five earlier runs' line for line** (one md5 over the lists of all six logs) — the cross-arm clause holds on all six. Trainer code: the same commit as the four runs before it; `git diff 8a5b90e HEAD` outside `fluxtrader2/` touches `docs/` only on 12-25. Epoch count noted, not an acceptance line: 21 (the fresh arm: 29 / 22 / 21; the stale arm: 27 / 21 / 23). The six eval dumps fetched to `ml/train/output/eval_dumps/` (`eval_preds_<run_id>.parquet`, six distinct MD5s), unopened. **NEXT, the same session: `m3 freshness read --stale s1=20261222T063932Z,s2=20261222T210024Z,s3=20261224T082723Z --fresh s1=20261222T114728Z,s2=20261223T134118Z,s3=20261224T204014Z`, once.**

**READ ONCE 2026-12-25 (Claude, after fresh s3's acceptance, commit `ff96e7f`; `m3 freshness read` with the six run ids above, exit 0; output `ml/train/output/freshness/read.{md,json}`, a copy in `logs/x29_read_20261225.log`) — 🔴 NOT SEPARATED, FINAL ON THREE; X29 CLOSED. Never re-run with other seeds, windows or readings.**

*In plain words.* The served recipe trained on rows ending the day before the test window scores the same on that window as the same recipe trained on as many rows ending six months earlier. Six months of age, at equal training size, cost nothing this test can see, and the test could have seen a cost of the bar's size.

- **Validity: PASS** — validation 657,624 samples [2026-06-14 00:00 → 2026-12-21 06:45 UTC] identical in all six runs; stale train 3,719,882 [2022-08-19 21:45 → 2025-12-12 23:55]; fresh train 3,719,889 [2023-04-19 16:15 → 2026-06-12 23:55] (N = 3,719,882); the CONSTANT lists equal across the arms; each eval report is its run's selected epoch.
- **Reading: all-epoch means**, chosen by the plateau lengths alone — stale 20 / 15 / 10, fresh 21 / 22 / 16; stale s3's 10 is under the registered 15.
- **Verdict statistic (cov-0.05 Wilson-LB, 240m head):** fresh 0.5552 / 0.5592 / 0.5513 → **0.5553** (sd 0.0039); stale 0.5512 / 0.5571 / 0.5557 → **0.5546** (sd 0.0031); **d = +0.0006, SE 0.0029, bar max(0.008, 2 × SE) = 0.008, interval d ± 2 SE = [−0.0052, +0.0064].** Not every fresh run is above the stale mean, nor below it. By seed, fresh − stale: +0.0040 / +0.0021 / −0.0044 — no common sign.
- **Three more seeds: NOT owed.** Case (a) needs a BETTER or WORSE; case (b) needs `d + 2 × SE ≥ +0.008` and it is +0.0064. **The three-seed verdict is final**, as registered. (The measured SE, 0.0029, came in under the 0.004 the registration priced, which is why (b) did not fire.)
- **Secondary (it can only veto a BETTER; none to veto):** pooled cov-0.02 gross at the selected checkpoints — fresh +35.46 bps on 2,302 trades (by run 31.48 / 37.38 / 38.32), stale +34.25 on 2,728 (31.86 / 52.98 / 25.55).
- **The other reading, described:** plateau means fresh 0.5658 / 0.5592 / 0.5635 → 0.5628, stale 0.5592 / 0.5675 / 0.5645 → 0.5637, d −0.0009 (SE 0.0031) — the same answer with the other sign.

**Described beside, no verdict:**
- Epochs run: stale 27 / 21 / 23, fresh 29 / 22 / 21; selected epochs stale 7 / 1 / 3, fresh 9 / 2 / 1. Selected checkpoints' `dir_acc`: cov 0.05 stale 0.595 / 0.609 / 0.591, fresh 0.600 / 0.593 / 0.592; cov 0.02 stale 0.613 / 0.652 / 0.627, fresh 0.644 / 0.614 / 0.610. Plateau-mean `dir_acc` stale 0.5655 / 0.5737 / 0.5708, fresh 0.5721 / 0.5656 / 0.5698.
- **By half of the validation window** (selected checkpoints' cov-0.05 Wilson-LB): stale first half 0.5957 / 0.6372 / 0.5882 (mean 0.6070), second 0.5837 / 0.5850 / 0.5795 (0.5827); fresh first 0.5643 / 0.5917 / 0.5998 (0.5853), second 0.6089 / 0.5807 / 0.5783 (0.5893). The stale arm's selected checkpoints are higher in the half next to nothing they trained on and lower in the later half; the fresh arm's are level. That is the shape a decay would have, and it is **not evidence of one**: these are three selected checkpoints an arm (epochs 1–9, each picked on these same rows), the first-half gap is carried by stale s2 (0.6372), the second-half difference between the arms is +0.0066 on three noisy picks, and the registered statistic — which carries no selection — shows nothing. It licenses no second window (the 🔴 line: no other window after a number is seen).
- **Per pair, mean cov-0.05 `dir_acc` of the selected checkpoints (fresh / stale):** 1000PEPE 0.614 / 0.622; ADA 0.638 / 0.599; AVAX 0.667 / 0.718; BTC 0.547 / 0.555; DOGE 0.650 / 0.606; ETH 0.620 / 0.606; HYPE 0.606 / 0.633; LINK 0.708 / 0.688; SOL 0.587 / 0.616; WLD 0.575 / 0.610; XRP 0.559 / 0.547; ZEC 0.565 / 0.561 — fresh higher on six of twelve.
- **Label class shares (down / flat / up):** training, 240m — stale 0.29 / 0.41 / 0.30, fresh 0.30 / 0.41 / 0.30 (60m: 0.29 / 0.42 / 0.29 and 0.29 / 0.41 / 0.29; 1440m: 0.32 / 0.37 / 0.31 in both); validation, from a dump's `y3` (the six share the rows) — 60m 0.282 / 0.444 / 0.273, 240m 0.290 / 0.439 / 0.272, 1440m 0.320 / 0.408 / 0.272. The two training windows are alike; validation is flatter and tilted down against both.

**The negative result, scrutinised as a positive one would be.** (1) It is not a low-power shrug: the interval's upper end, +0.0064, is under the bar the block fixed before any run, and it is about an eighth of the two arms' own height above a coin (0.555 − 0.5); the lower end, −0.0052, excludes a cost to freshness of the bar's size as well. (2) Both readings agree to within a third of an SE. (3) Nothing in the acceptance record distinguishes the arms but the registered stamps: one dump, one trainer commit from fresh s1 on (`c9174e7` → `8a5b90e`, no trainer diff), equal CONSTANT lists, interleaved launches. (4) What stays true from "What it cannot say": **one window** (these six months); **a six-month gap**, where the served model is twelve months behind — the test says the first six months of ageing are free on this window, not that the second six are; fresh and stale differ in which rows as well as how near; the per-pair mix is not matched. (5) The arms' absolute scores are on this dump's rows and are not read against X0, X8″ or X21-C (the 🔴 line).

**What it licenses, as registered ("NOT SEPARATED final on three with (b) not met").** The freshness row closes as **"no staleness cost above +0.0064 (cov-0.05 Wilson-LB, 240m) at six months, matched training size"**; the model's age is removed as an explanation of the forward ledger; recency-weighted training is not registered; the 65-day silence trigger stays (M3_PROTOCOL §9, Q3 (b)). No retrain on a later split is registered by this block. 🔴 Not licensed: a seventh seed, another gap / width / validation start, re-running a seed, serving, fold-training or cut-deriving any X29 checkpoint, a P&L reading of the arms beyond the secondary above. **Expectation on record: NOT SEPARATED 55 % — the likelier outcome happened.** Cost as run: six launches, ≈ 19 h between the logs' start and finish lines (stale s1's hour of waiting for the dump included). **Standing after X29:** `dumps/latest.sql.gz` is X29's dump (2716316230 / `1xhYXw==`), not the X0 snapshot — an X0-comparable launch restores `dumps/20260913T050118Z.sql.gz` first; the bucket's `checkpoints/latest.pt` alias is fresh s3's checkpoint, a candidate for nothing.

**Plain language first.** The served model learned from bars up to 2025-12-14 and has been trading bars a year younger than anything it saw. Nobody knows whether that costs anything: the one attempt to measure it (RETRAIN_PLAN §5–§6, 2026-09-04) priced the answer in trading P&L per window and could only have seen an effect seven to twelve times the model's whole edge, and every fold-to-fold comparison since mixes the model's age with a known penalty for training on fewer rows (WALKFORWARD §7.2, about 14 bps). This experiment trains the served recipe twice on **the same number of rows** — once ending six months before a common test window ("stale"), once ending the day before it ("fresh") — and scores both on **the same** newest six months. Same rows scored, same amount of training, only the distance between training and use moves. The score is the one every experiment since X8 has been read on, whose seed-to-seed noise is about 0.005 — the statistic RETRAIN_PLAN §6 asked for ("a statistic that is not a per-window mean of overlapping 4h trades").

**What the record says about the premise, checked before writing.** For it: the Active table's freshness row names exactly this revival trigger ("re-run the freshness arm at matched training size"); RETRAIN_PLAN §6 keeps the paired shape as "the only thing that breaks the regime confound"; X17's trees, fitted on the same window as the served model, carried their edge in the first half of the validation window and none in the second (the quarters from 2025-12-14, §2 X17) — a description on another model class, confounded with regime, but it is what decay would look like. Against it: `§5`'s "more candle history" row is closed and WALKFORWARD §7.2 says less history costs accuracy, so what a later window gains in recency it could lose in the 2022 rows it gives up — with the sample count matched, that trade is the question itself; and the model's inputs are thin (candles, funding, open interest; the book and trade columns are constant in training), so there may be little for a regime change to invalidate. `grep` of `docs/` and the code for a train-end knob, a gap between train and validation, or a freshness read on the Wilson-LB statistic: 0 hits; "recency-weighted training" was offered 2026-10-22 and not taken. **This is not a recipe lever:** network, loss, columns, labels and every knob of X8″ are untouched; the freeze (§5) is not reopened, only the rows the recipe trains on move.

**Question, with the recorded expectation.** On the newest six months, does the served recipe trained up to the day before them score higher than the same recipe trained on as many rows ending six months earlier? **Expectation: NOT SEPARATED (flat) about 55 %, FRESHER BETTER about 35 %, FRESHER WORSE about 10 %.** The recorded way it could be right: the market's habits drift, and a model one year behind is fitting a different market. The recorded way it fails: the inputs are regime-poor and the edge is a generic momentum-and-positioning call that 2022–2025 teaches as well as 2023–2026.

**Recipe: X8″'s exactly, on one new dump; two arms, three seeds each, six runs.** `FEATURE_GROUPS=legacy` (19 columns), `ARCHIVE_OI=…metrics_um_5m_83c85bd7.parquet`, `ARCHIVE_OI_SHIFT_MIN=5 OI_JOIN_AT_CLOSE=1`, the twelve `TRAIN_PAIRS`, horizons `60,240,1440` primary `240`, `--gpu 60 384`, `PAIR_EMBED_DIM=8 EARLY_STOP_PATIENCE=20`, **no** `SPLIT_EMBARGO` / `ALIGN_AGE_FIX` / `COL_DROPOUT_P` / `ARCHIVE_PREM` / `ARCHIVE_DEPTH` / `BYBIT_OI` / `BASKET`, no fold variables. **The dump** is taken by the first launch (the newest collector data; it replaces `dumps/latest.sql.gz`, and the X0 snapshot stays recoverable as `dumps/20260913T050118Z.sql.gz`); its byte count and CRC32C are recorded from that run's own copy and checked before each of the other five launches, which reuse it (`DUMP_MAX_AGE_MIN=100000`). The archive open-interest file ends 2026-09-13 and the collector's own rows start 2026-07-17, so the loader's seam is X8″'s.

**The split, defined once by three timestamps — fixed now, none tunable after a count or a run.**
- **Validation, both arms: every sample at or after `2026-06-14T00:00:00Z`**, to the dump's last labelled bar (about 190 days, all twelve pairs).
- **Stale arm: train on every sample before `2025-12-13T00:00:00Z`** (the served checkpoint's own boundary to within a day and a half) — a six-month gap before validation.
- **Fresh arm: train on the samples before `2026-06-13T00:00:00Z`** (one day before validation, so no training label is built from a validation-period price — the 1440-minute head's reach), **keeping only the newest N of them, N = the stale arm's training count**, the start rounded to a whole timestamp so no bar is cut in two (the count may exceed N by at most eleven samples). The trainer computes N and the start from the two timestamps alone and prints them; no number is typed in by hand.
- Normalisation, the constant-column list and early stopping follow each arm's own training rows and the common validation rows, as in every run of the family. Both training windows end before the book era (2026-07-17), so the same columns are expected dead in both; **the two arms' CONSTANT lists must be equal — a difference is taken to Vadim before any epoch number is read**, because the arms would then differ in live inputs, not only in age.
- **Seeds 1, 2, 3 in each arm, strictly serial, interleaved** — stale s1 (it makes the dump), fresh s1, stale s2, fresh s2, stale s3, fresh s3 — so a drift of the unpinned image over the days of launching falls on both arms. Logs `logs/X29_stale_s{1,2,3}.log`, `logs/X29_fresh_s{1,2,3}.log`.

**Statistic, verdict, power — fixed now.** Per run, from its training log: the all-epoch mean and the plateau-restricted mean (plateau = `loss_va` within 0.02 of the run's minimum, §0.3's awk) of the per-epoch cov-0.05 Wilson-LB on the 240m head. Both arms are scored on identical validation rows, so the lower bounds are comparable (§0.6). **The verdict is read on plateau means if every one of the runs read has a plateau of at least 15 epochs, otherwise on all-epoch means** — decided by the plateau lengths alone, before any mean is compared; the other reading is printed beside it and described. `F`, `S` = the arms' means over seeds, `d = F − S`, `SE = √(sd_F²/n + sd_S²/n)` on the measured between-seed sds, **bar = max(0.008, 2 × SE)**.
- **`d ≥ bar` and every fresh run above `S` → FRESHER BETTER;** `d ≤ −bar` and every fresh run below `S` → **FRESHER WORSE**; anything else → **NOT SEPARATED**.
- **Power, priced here (RETRAIN_PLAN §5.6's lesson).** With the family's between-seed sd of 0.0048 (X8″ on six) the SE of the difference is about 0.004 on three seeds an arm and 0.003 on six; the smallest effect seen four times in five is about 0.011 on three and 0.008 on six. The model's whole score above a coin is about 0.024, X8's entire MOVED was +0.011. So three seeds can see a staleness cost of half the edge and cannot rule out one the size of the bar.
- **Three more seeds an arm (4, 5, 6, interleaved the same way), then one read on six with the same rule — decided by the three-seed numbers alone, in either of two cases fixed now:** (a) a BETTER or WORSE whose margin over the bar is under one SE (WALKFORWARD §10.4's rule, as for X8″ and X28); (b) a NOT SEPARATED with `d + 2 × SE ≥ +0.008` — three seeds cannot exclude an effect of the bar's size. Otherwise the three-seed verdict is final. The six-seed verdict is final whatever it is; NOT SEPARATED on six is written **FLAT, with the interval `d ± 2 × SE` beside it** — "no staleness cost above the interval's upper end at six months", never "freshness does not matter".
- **Secondary (it can only veto):** pooled cov-0.02 gross bps a trade on the 240m head, fresh against stale, at the selected checkpoints; a FRESHER BETTER whose secondary is more than 5 bps under the stale arm's is **BETTER-BUT-NOT-EARNING** and licenses nothing.
- **Described beside, no verdict:** plateau lengths and epochs run; `dir_acc` at cov 0.02 and 0.05; the Wilson-LB of each arm's selected checkpoint on the first and the second half of the validation window (does the stale arm fade, does the fresh one); the per-pair rows; the two arms' training ranges and counts; label class shares on both training windows and on validation.

**What it cannot say, stated before the run.** (i) One test window: six seeds agreeing says the result reproduces on these six months, not that it would on another six. (ii) "Fresh" changes two things at once — the training rows are nearer, and they are different rows (2022-08 → about 2023-03 leave, 2025-12 → 2026-06 enter); both are what a retrain does, so this is a caveat on the mechanism, not on the decision (RETRAIN_PLAN §6, caveat (a)). (iii) Late-listed pairs have more rows in the later window; the total is matched, the per-pair mix is not, and the per-pair rows are described. (iv) The gap tested is six months; the served model is twelve behind today. (v) The selected checkpoints are selected on the validation rows in both arms alike; the verdict's statistic is a mean over epochs and carries no selection.

**What each outcome licenses.**
- **FRESHER BETTER (final)** → two registrations may be *written*, nothing more: (1) the same pair of arms one window earlier (validation 2025-12-14 → 2026-06-13 on the same dump), so the effect is seen on a second six months before money follows it; (2) a retrain of the served recipe on a later split with its fold certification and a new start under WALKFORWARD §10.4, and a measured retrain cadence in place of the 65-day silence trigger (M3_PROTOCOL §9, Q3 (b)). Nothing is served by this block; an X29 checkpoint is not a candidate.
- **FLAT (on six), or NOT SEPARATED final on three with (b) not met** → the freshness row closes as "no staleness cost above the printed bound at six months, matched size"; age is removed as an explanation of the forward ledger; recency-weighted training is not registered. The 65-day trigger stays.
- **FRESHER WORSE** → recorded with the same scrutiny; the freshness row closes, and "the later rows are worth less than the 2022 rows they displace" is named as a description, not a tested claim.
- 🔴 **Not licensed on any outcome:** a seventh seed; another gap, window width or validation start after a number is seen; re-running a seed that passed acceptance; reading the arms against X0, X8″ or X21-C (other dumps, other rows); serving, fold-training or cut-deriving any X29 checkpoint; a P&L or ledger reading of the two arms beyond the registered secondary.

**Prerequisites, before the first launch, none shaped by a result:**
1. **Code** (after this registration's commit). `config.py` / `train_m2.py` / `data/dataset.py`: `TRAIN_END_AT` and `TRAIN_MATCH_AT` beside `SPLIT_AT`, a split kind `train_window_at` (validation = samples at or after `SPLIT_AT`; train = samples before `TRAIN_END_AT`, the newest N of them when `TRAIN_MATCH_AT` is set, N = the count before `TRAIN_MATCH_AT`, the start on a timestamp boundary), one `Split train_window_at` line with both ranges, both counts, N and the three stamps, the boundaries in the checkpoint meta; refused with `BASKET`, with a fold variable, with `SPLIT_EMBARGO`, when the stamps are out of order or a side is empty. `eval_m2.py`: the validation rows from the checkpoint's stored boundaries. `scripts/gcp_train.sh`: the knobs forwarded and in the go/no-go's drift list, `SPLIT_AT` allowed without `BASKET` only with `TRAIN_END_AT`. A read command that prints the validity lines first and the verdict by the rule above, tested on planted logs. Tests on planted data: the default split untouched; the stale shape (a gap) and the fresh shape (matched count, whole-timestamp start, at most one timestamp's samples over N); no training label reaching validation; normalisation fitted on the arm's own rows; train → checkpoint → eval on CPU scoring exactly the stored validation rows; the refusals. The repository's suites stay green.
2. **Acceptance lines in every log:** X8″'s list on the new dump — `knob SEED`, `knob ARCHIVE_OI_SHIFT_MIN=5`, `knob OI_JOIN_AT_CLOSE=1`, 24 `Archive OI: … sha8=83c85bd7, shift_min=5`, `OI join: OI_JOIN_AT_CLOSE=1`, `Align age: ALIGN_AGE_FIX=0`, no `Embargo:`, `Feature groups: legacy -> 19 columns`, `Pair embedding: ON dim=8 n_pairs=12`, no `BROKEN SCALE` — **plus** the arm's stamps as knobs and the `Split train_window_at` line: validation range and count identical in all six; the stale arm's train range ending before 2025-12-13 00:00; the fresh arm's ending before 2026-06-13 00:00 with a count equal to the stale arm's or at most eleven above; the CONSTANT lists equal across the two arms; the setup block of each run identical to the same arm's previous seed except the seed lines; the run's dump copy = the pinned bytes; checkpoint pushed, MD5 distinct across the six. A run missing any is void and re-run on the same seed and arm. No epoch, lower-bound or eval number is read at acceptance.
3. **The dump's pin** recorded here from stale s1's own copy (bytes, CRC32C) before fresh s1 launches.

**Cost.** CPU: about a day of code and tests, Claude's. GPU: **6 serial runs, about 2.5–3 h and $1.5 each (≈ 16 h, ≈ $9), Vadim's launches; 12 runs (≈ 32 h, ≈ $18) if the three-seed read lands in case (a) or (b)** — on a true zero effect case (b) happens about half the time.

**Needed from Vadim, once the code and its Commands block are written below:** `git push origin main`, then the six serial launches in the block's order, returning with each run id. Claude: fetch each log and read it against prerequisite 2 **before the next launch**, no epoch or eval number read; the read after the sixth, once.

#### X32 — does an average of the weights score above the weights it is made from? Two passive averaged copies scored beside the raw weights inside each run: the registration. WRITTEN 2026-12-31 ≈ 13:50 UTC on Vadim's "x32" (BACKLOG row X32, the 2026-12-22 brainstorm; the hold of 12-25 lifted by that word before the forward test's reading #1, which stood at 39 of 50 closed trades that day), before any trainer, launcher or read code and before any run. 🔵 **REGISTERED 2026-12-31; the code built and tested and the X0 snapshot restored the same day (the "Prerequisite 1 DONE" / "Prerequisite 3 DONE" paragraphs and the Commands block below); READY FOR VADIM'S THREE LAUNCHES after `git push origin main`.** 🔵 **2027-01-01: s1 DONE and ACCEPTED (run `20261231T190247Z`; the "s1 — DONE, ACCEPTED" paragraph under the Commands block); NEXT: Vadim's `SEED=2` launch; two launches left; no epoch, `X32` or eval number read.** 🟢 **2027-01-02: s2 and s3 DONE and ACCEPTED; READ ONCE 13:21:59 UTC — FLAT on both arms, FINAL (`avg1` D̄ +0.0018, interval [−0.0011, +0.0048]; `avgc` D̄ +0.0023, [−0.0011, +0.0057]; bar 0.008); no further seed owed; CLOSED — the "READ ONCE" paragraph under the s3 paragraph, §5's row; the M2 freeze re-sealed.**

**Plain language first.** Every number this family is read on is a mean over epochs because one epoch's score is mostly noise: on X8″'s six runs the per-epoch score moves by 0.010–0.013 (one sd) around a plateau that sits only 0.032 above a coin, and the epoch that gets saved and served is the maximum of twenty-odd such draws. The weights at an epoch's end are one point of a path that keeps wandering at a constant learning rate. The textbook remedy is to keep a running **average of the weights** and use that instead of the last point: the average sits nearer the middle of the region the path wanders in. Nobody has tried it here. This experiment keeps two averaged copies of the weights during an ordinary training run of the served recipe and scores them on validation at every epoch, beside the ordinary ("raw") weights. **The copies are passive**: the raw weights train, are selected, saved and early-stopped exactly as today; the copies never feed back. So each run is its own control — same seed, same data order, same epochs — and the seed-to-seed noise that sank two MOVED-on-three results (X8″-6, X28-6) cancels inside the run.

**What the record says about the premise, checked before writing.** `grep` of `docs/` and `ml/train/` for SWA, EMA, Polyak, "weight averaging": one hit, the BACKLOG row. §5's closed "multi-checkpoint ensembling" row (Q2) averaged the *probabilities* of three seeds — a different object: it pulls every bar toward the consensus of different models; this averages the weights of one path into one model. §5's "tuning any single hyperparameter on one run" is closed by §0.3 because one run resolves nothing under ~0.04; this is three seeds and a within-run pair. For the premise: §0.3 (maxima sit 1.5–2.7 sd over their run's mean); the plateau series' lag-1 autocorrelation on X8″'s six control logs is −0.16 … +0.42 (mean +0.14, computed 12-31 from logs already read) — neighbouring epochs are nearly unrelated draws, so the noise lives on a timescale of an epoch or less, which is what an average over one epoch's steps can remove. Against it: the network is small (two layers, 64 units) and §5's capacity bracket found the score indifferent to its size; if every point of the path is the same generic model plus scoring noise, the average is that same model and the read is FLAT. **The M2 freeze (§5) is reopened for this one lever on Vadim's word of 12-31**, as for X19 / X21 / X28; network, loss, columns, labels, optimiser, selection and every knob of X8″ are untouched.

**Recipe: X8″'s exactly, on the pinned X0 snapshot, plus the knob; seeds 1, 2, 3; three runs.** `FEATURE_GROUPS=legacy` (19 columns), `ARCHIVE_OI=…metrics_um_5m_83c85bd7.parquet`, `ARCHIVE_OI_SHIFT_MIN=5 OI_JOIN_AT_CLOSE=1`, the twelve `TRAIN_PAIRS`, horizons `60,240,1440` primary `240`, `--gpu 60 384`, `PAIR_EMBED_DIM=8 EARLY_STOP_PATIENCE=20`, snapshot `20260913T050118Z` (1136307404 bytes / CRC32C `RqQnXg==` — **`dumps/latest.sql.gz` is X29's dump today and is restored first**, prerequisite 3), **no** `SPLIT_EMBARGO` / `ALIGN_AGE_FIX` / `COL_DROPOUT_P` / `ARCHIVE_PREM` / `ARCHIVE_DEPTH` / `BYBIT_OI` / `BASKET` / `SPLIT_AT` / `TRAIN_END_AT`, no fold variable. **`AVG_WEIGHTS=1`** is the one addition. Logs `logs/X32_s{1,2,3}.log`.

**The two averaged copies, defined once — no decay, no window length, nothing to tune.**
- **`avg1`, the epoch's own mean:** the arithmetic mean of the weights after every optimiser step of the current epoch (≈ 14,550 steps at batch 256); it starts again from nothing at each epoch's first step.
- **`avgc`, the running mean:** the arithmetic mean of the weights after every optimiser step from the first step of **epoch 2** to the end of the current epoch (epoch 1 is left out: it starts from the random initial weights). At epoch 2 it is `avg1` exactly; it is printed from epoch 2.
- Both are kept in double precision beside the model and copied into a second and third model of the same class for scoring. The network has no batch statistics (LSTM, linear heads, an embedding), so an averaged copy needs no recalibration. At each epoch's validation pass every batch is scored by the raw model and by both copies **in the same pass** (no second pass over the loader, so the training shuffle's random stream is the one a run without the knob would draw). Selection, the saved checkpoint, early stopping and the `epoch NN` line are the raw model's, unchanged; **no averaged checkpoint is saved and nothing from X32 is servable** (the saved checkpoints are ordinary X8″-recipe checkpoints of seeds 1–3 and are candidates for nothing).
- Printed per epoch, after the unchanged `epoch NN` line: `X32 raw  ep=NN wlb05=… acc05=… n05=… g02=… n02=…`, `X32 avg1 ep=NN steps=… va=… wlb05=… acc05=… n05=… g02=… n02=…`, and from epoch 2 `X32 avgc …` — `wlb05` the cov-0.05 Wilson lower bound on the 240m head to five decimals (the epoch line's `lb`, which prints three), `va` the copy's validation loss, `g02` the mean signed 240-minute forward return in bps over the top 2 % of validation bars by directional confidence (`gate.fixed_coverage_net_return` at cost 0 — per gated bar, not the serial simulator's trades).

**The statistic — the averaged copy against the raw scores of the same stretch of training, so a lag cannot pose as a gain.** An averaged copy at epoch k is made of weights from *before* the end of epoch k. Late on a plateau the raw weights begin to decay while the average still holds earlier ones, so "copy at k minus raw at k" would credit the average with merely being older (the mistake of X34's borrowed control, named here before any number). The control is therefore the raw score averaged over the same stretch, by the trapezoid rule on the epoch-end scores `R_k`:
- `avg1` at epoch k covers the steps between the end of epoch k−1 and the end of epoch k: **`d1_k = avg1_k − ½ (R_{k−1} + R_k)`**.
- `avgc` at epoch k covers the end of epoch 1 to the end of epoch k: **`dc_k = avgc_k − (½ R_1 + R_2 + … + R_{k−1} + ½ R_k) / (k − 1)`**.
- **Plateau, the raw model's, §0.3's:** the epochs whose raw `loss_va` is within 0.02 of the run's raw minimum. Per run, **`D1` = the mean of `d1_k` over the epochs k ≥ 2 with k and k−1 both on the plateau; `DC` = the mean of `dc_k` over the plateau epochs k ≥ 3** (k = 2 is `avg1`'s). An arm needs at least five such epochs in every run; with fewer on any run that arm is written **NOT READ (plateau too short)** and only described. There is no all-epoch fallback as a verdict: the fallback exists because two *different* runs that leave their plateaus at different times are not comparable, and here both sides of every difference are the same run on the same epochs; the all-epoch rows are printed and described.
- **Family, each arm separately:** `D̄` = the mean of the three runs' `D`, `SE = sd / √3` on the three measured values, **bar = max(0.008, 2 × SE)**.
  - `D̄ ≥ bar` and every run's `D > 0` → **AVERAGING HELPS**; `D̄ ≤ −bar` and every run's `D < 0` → **AVERAGING HURTS**; anything else → **FLAT**, written with the interval `D̄ ± 2 × SE` — "no gain above the interval's upper end", never "averaging does nothing". A FLAT whose interval excludes zero is written **FLAT — a small gain (or cost) detected, under the bar**; it licenses nothing by itself (below).
  - **Three more seeds (4, 5, 6), then one read on six by the same rule — decided by the three-seed numbers alone, in either of two cases fixed now** (X29's): (a) a HELPS or HURTS whose margin over the bar is under one SE (WALKFORWARD §10.4's rule; both MOVED-on-three results in the record died on six); (b) a FLAT with `D̄ + 2 × SE ≥ +0.008` — three seeds could not exclude a gain of the bar's size. Otherwise the three-seed word is final. The three extra runs print both arms; an arm whose three-seed word was final keeps it, and its six-seed row is described only. The six-seed word is final whatever it is.
- **Two arms, two words, no correction for two looks** — the correction is what a HELPS must still pass: six seeds when the margin is thin, then fold certification before anything is served.
- **Secondary (it can only veto):** the same paired, lag-matched difference on `g02`; a HELPS whose `g02` difference is under −5 bps is **HELPS-BUT-NOT-EARNING** and licenses nothing.
- **Described beside, no verdict:** the plain same-epoch differences (copy at k minus raw at k) on the plateau and over all epochs — biased toward the copies in the tail by construction, most for `avgc`; each series' sd over the plateau (is the averaged score steadier — the question behind "the served checkpoint is a maximum of noise"); each series' maximum and its distance from its own mean; the copies' `va` against the raw `loss_va`; `avgc` at the plateau's last epoch; `acc05`; the raw arm's plateau and all-epoch means against X8″ s1–s3's (0.5334 / 0.5363 / 0.5350 and 0.5259 / 0.5276 / 0.5254 — the same seeds a second time; a family mean more than 0.008 from X8″₆'s 0.5323 / 0.5242 is said first, as image or data drift, and the within-run word still stands).

**Validity, printed before any verdict number; a failure prints VOID and no number.** The `Split` line is X0's (`train=3724724 val=931182`, val `[2025-12-14 09:35 UTC → 2026-09-09 20:05 UTC]`); `Avg weights: AVG_WEIGHTS=1` in the setup block; every epoch has exactly one `X32 raw` and one `X32 avg1` line and, from epoch 2, one `X32 avgc` line; `X32 raw`'s `wlb05` rounds to the epoch line's `lb` and its `n05` equals the line's `n_dir`; `avg1`'s `steps` is the same number on every epoch and `avgc`'s is (k − 1) times it; at epoch 2 the `avgc` line's numbers equal the `avg1` line's; three distinct logs, seeds 1–3 (or 1–6).

**Power, priced before any run (the lesson of X34's read).** Measured on X8″'s six control logs, already read: per-epoch plateau sd 0.0101–0.0129; plateau lengths 26 / 22 / 23 / 23 / 21 / 13; so one run's plateau mean carries about 0.002–0.0035 of its own noise, and the six plateau means spread by 0.0040 between seeds. **The noise of the paired difference is not known — no averaged series has ever been printed.** If the copies were noiseless and unrelated to the raw draws, a run's `D` would carry the raw side's noise alone, about 0.003, giving an SE near 0.002 on three and the bar at its floor of 0.008; if the copies track the raw scores the SE is smaller; if the true gain differs between seeds it is larger by an amount nobody can state — "at least 0.001, plausibly 0.002, possibly more". At SE 0.002, **HELPS is reached four times in five only if the true gain is about 0.010** — a third of the model's whole score above a coin (0.032), the size of X8's entire MOVED (+0.011). A true gain of half that reads FLAT, at best with "a small gain detected". FLAT is the informative word here only together with its interval; HELPS is reachable but needs a large effect.

**Question, with the recorded expectations (guesses, stated as such; the row's 65 / 25 / 10 was written for one unspecified average).** `avg1`: FLAT about 70 %, HELPS 20 %, HURTS 10 %. `avgc`: FLAT about 55 %, HELPS 25 %, HURTS 20 % (a long average across a path that drifts can land beside it). The recorded way it is right: the path wanders around a flat region and its middle generalises better than its edge. The recorded way it fails: the per-epoch movement is scoring noise on one validation window, not a property of the weights, and the middle of the path scores what the path scores on average.

**What it cannot say, stated before the run.** (i) Two averages; a decayed average, a different start or an average across seeds is untested. (ii) The run is selected and stopped on the raw series; a recipe that served an average would select and stop on the averaged one, and its length could differ. (iii) The control is a trapezoid on epoch-end scores — the raw score inside an epoch is not observed. (iv) One validation window, the one every read since X0 has used; a HELPS is a statement about these nine months until folds say otherwise. (v) Whether the averaged series is steadier is described, not tested, and a steadier series with the same mean changes no expected score.

**What each outcome licenses.**
- **HELPS on either arm (final)** → one registration may be *written*: the fold certification of X8″'s recipe with that averaged copy saved, selected and scored (twelve runs under `ALLOW_RECIPE_DRIFT=1`, WALKFORWARD §10.4; the trainer and eval change to save and score an averaged checkpoint is built there, not here). Serving needs no new code — it is the same model class. **Nothing is served by this block, and a pass that survives the folds would need a new start of the forward test, which would end the sixth start's ledger before its reading #4 (§4.8's and §4.9's single looks) unless it waits for it — that timing is Vadim's decision then, not this block's.**
- **FLAT on both (final), or NOT READ** → the row closes as "weight averaging (the epoch's step mean; the running step mean from epoch 2): no gain above the printed bound"; a §5 row is added; the freeze is re-sealed.
- **FLAT with a small gain detected** → the same closure, plus one question put to Vadim: whether a cost-free averaged checkpoint is worth carrying into the next retrain's registration as part of the recipe (it would then be fold-certified with that retrain, not on its own).
- **HURTS** → recorded with the same scrutiny, closed.
- 🔴 **Not licensed on any outcome:** a decay, another start epoch or window, an average across seeds, a plateau-restricted or averaged-series selection rule without its own registration, a seventh seed, re-running a seed that passed acceptance, serving, fold-training or cut-deriving any X32 checkpoint, reading the raw arm as three more X8″ seeds for X8″-6's closed question.

**Prerequisites, before the first launch, none shaped by a result:**
1. **Code** (after this registration's commit). `config.AVG_WEIGHTS` (0 = today's loop exactly). `models/multi_horizon.py`: a small step-mean accumulator (double precision; `reset`, `update(model)`, `copy_to(model)`), pure and tested on planted tensors. `train_m2.py`: the two accumulators updated after every `opt.step()`, the two scoring models, the same-pass validation scoring, the three `X32` lines, the `Avg weights:` line, `meta["avg_weights"]`; refused with `BASKET` and with `COL_DROPOUT_P` (unregistered combinations). `scripts/gcp_train.sh`: the knob forwarded and in the go/no-go's drift list. `m3 avgw accept | read` (`ml/train/m3/avgw.py`): `accept` prints setup lines and line *counts* only — no epoch, `X32` or eval number; `read` prints validity first, then both arms' words by the rule above, the secondary and the described rows. **Tests on planted data:** the accumulator against a hand mean (and the `reset`); **the knob is passive — a CPU run with the knob on prints the same `epoch NN` lines and saves the same checkpoint bytes' worth of weights as the same seed with the knob off**; `avgc` equals `avg1` at epoch 2; the step counts; a planted model whose path oscillates around a known centre (the copy must score the centre); the reader's `D1` / `DC` by hand on planted logs, the lag-matched control (a planted decaying raw series with copies that are only *older* must read zero, not a gain), the three words, the two three-more cases, each validity line naming its planted defect, `accept` printing no result number. The repository's suites stay green.
2. **Acceptance lines in every log (no epoch, `X32` or eval number read at acceptance):** X8″'s list — `knob SEED`, `knob ARCHIVE_OI_SHIFT_MIN=5`, `knob OI_JOIN_AT_CLOSE=1`, `knob FEATURE_GROUPS=legacy`, `knob PAIR_EMBED_DIM=8`, `knob EARLY_STOP_PATIENCE=20`, 24 `Archive OI: … sha8=83c85bd7, shift_min=5` lines, `OI join: OI_JOIN_AT_CLOSE=1`, `Align age: ALIGN_AGE_FIX=0`, no `Embargo:`, `Col dropout: COL_DROPOUT_P=0 (off)`, `Feature groups: legacy -> 19 columns`, `Pair embedding: ON dim=8 n_pairs=12`, no `BROKEN SCALE`, the CONSTANT lists X8″'s (11 of 19 on eleven pairs, 10 on WLDUSDT and `_global`), `=== finish: DONE` — **plus** `knob AVG_WEIGHTS=1`, the `Avg weights: AVG_WEIGHTS=1 …` line, X0's `Split` line exactly, the counts of `X32` lines against the count of epoch lines, the setup block equal to the previous seed's except the seed lines, the run's dump copy = the pinned bytes, the checkpoint pushed with an MD5 of its own. A run missing any is void and re-run on the same seed.
3. **The snapshot restored** as `dumps/latest.sql.gz` and as the collector VM's cache (X21's three lines), read back as 1136307404 / `RqQnXg==`; X29's dump stays as `dumps/20261222T063932Z.sql.gz`.

**Cost.** CPU: about a day of code and tests, Claude's. GPU: **3 serial runs, Vadim's launches — X8″ s1–s3 took 4 h 16 min … 5 h 07 min by their logs' start and finish lines, ≈ $1.5 each; the two extra scoring passes add an unmeasured share of each epoch's validation time (a guess: 10–25 % on the run); 6 runs if the three-seed read lands in case (a) or (b).** A HELPS then costs twelve fold runs under its own registration.

**Needed from Vadim, once the code and its Commands block are written below:** `git push origin main`, then the three serial launches, returning with each run id. Claude: fetch each log and read it against prerequisite 2 **before the next launch**; the read after the third, once.

**Prerequisite 1 DONE, 2026-12-31 ≈ 14:14 UTC — the code, written after the registration's commit (`45385a1`) and tested on planted tensors, planted frames and planted logs only; no run, no X32 number exists; the registration above is unedited.**
- **What exists.** `config.AVG_WEIGHTS` (default 0). `models/multi_horizon.StepMean` — the float64 running mean of a model's parameters over the steps it is shown (`reset`, `update`, `copy_to`); it reads the model and never writes to it. `train_m2.py`: two accumulators updated after every `opt.step()` (`avg1` reset at each epoch's start, `avgc` updated from epoch 2), two scoring models (deep copies, `eval()`, no gradients), each validation batch scored by the raw model and by the copies in the one existing pass, the three `X32` lines after the unchanged `epoch NN` line, the `Avg weights:` line beside `Col dropout:`, `meta["avg_weights"]`; refused with `BASKET` or `COL_DROPOUT_P`, with a value other than 0 / 1, with `SEL_COVERAGE` other than 0.05, or on a model with buffers. `scripts/gcp_train.sh`: `AVG_WEIGHTS` forwarded and in the go/no-go's drift list. `m3 avgw accept | read` (`ml/train/m3/avgw.py`).
- **Tests.** `tests/test_avg_weights.py` (trainer image): the accumulator against a hand mean, `reset`, read-only, `copy_to` and its refusals, 200,000 steps without losing increments, an oscillating path's centre scoring what neither end does; **the knob is passive — the same seed with the knob off and on prints the same `epoch NN` / `saved →` / summary lines and saves the same weights, tensor for tensor**; the `X32` line counts, `X32 raw` = the epoch line's own bound and count, the step counts, `avgc` = `avg1` at epoch 2; the weights the two scoring models hold at every validation pass equal the hand means of the raw weights captured at every step; two refusals. `tests/test_avgw.py` (analysis image, 7): the lag-matched differences by hand; **older-only copies on a decaying raw series read D = 0 on both arms while the plain same-epoch difference reads a gain, and a planted gain reads itself**; the eligible epochs; the three words, the small-gain wording, cases (a) and (b) and their absence, six seeds; NOT READ; the secondary's veto; validity naming eight planted defects of a run and three of a family; `read` end to end on three and on six (an arm final on three stays final; a void prints no verdict number); `accept` passing a good log with no epoch or `X32` number in its output and naming ten planted defects. Green beside them: `test_col_dropout`, `test_train_window_at`, `test_basket_e2e`, `test_basket_dataset`, `test_oi_join_at_close`, `test_flow_features`, `test_clock_features`, `test_bybit_oi`, `test_serve_universe`, `test_freshness`, `test_basket`.
- **One check against real logs, setup lines only (no epoch or eval number printed):** `m3 avgw accept` on `logs/X8pp_s1.log` and `logs/X29_fresh_s3.log` fails on exactly the lines a run without the knob must fail (the knob, the `Avg weights:` line, the `X32` counts; the Oct-1 log also predates the `Col dropout:` line) and passes the rest — X0's `Split` line, 24 `Archive OI` lines, the thirteen CONSTANT lists (eleven pairs 11 of 19, WLDUSDT and `_global` 10).
- **Choices the registration left open, each made before any run and shaped by no number:** (a) `acc05` is printed beside `wlb05` on every `X32` line; (b) `X32 raw` is held to the epoch line's `lb` within 0.00051 (five decimals against three); (c) the reader takes the raw plateau from the epoch lines' `loss_va` (four decimals), as every read of the family does; (d) on a six-seed read an arm's three-seed word is recomputed from s1–s3 by the same code, and an arm final on three is marked so; (e) acceptance also requires `Col dropout: COL_DROPOUT_P=0 (off)` and takes an optional control log whose CONSTANT lists the run's must equal (`logs/X8pp_s1.log`).
- **Not tested here:** the launcher's go/no-go on a real launch (`bash -n` passes; the line is `COL_DROPOUT_P`'s with the name changed) and the GPU path (the scoring models' LSTM weights are flattened after the copy, as `nn.LSTM` asks on CUDA; a CPU test cannot show it). s1's log shows both: the drift list at launch and the first `X32` lines.

**Prerequisite 3 DONE, 2026-12-31 14:07–14:09 UTC (Claude):** `dumps/latest.sql.gz` restored from `dumps/20260913T050118Z.sql.gz` — read back 1136307404 bytes / CRC32C `RqQnXg==` (created 14:07:23 UTC); the collector VM's `/var/tmp/fluxtrader_dump_cache.sql.gz` replaced by the same file (1136307404 bytes, 14:09 UTC; it was X29's 2716316230). X29's dump stays as `dumps/20261222T063932Z.sql.gz` (2716316230 / `1xhYXw==`, checked before the overwrite). The archive file `archive/metrics_um_5m_83c85bd7.parquet` is in the bucket (253078963 bytes).

**Commands** (written 2026-12-31 with the code; X8″'s block with the one knob added; an estimate, not a measurement: 4.5–6 h and ≈ $1.5–2 a run). **Exports and launch in ONE shell; strictly serial; the dump line before every launch; return with each run id and wait for its acceptance before the next launch.**
```sh
git push origin main                                # once, before the first launch — the launcher clones origin
gcloud storage ls -L gs://fluxtrader-train-artifacts/dumps/latest.sql.gz --account vadim.malykh@gmail.com | grep -E 'Content-Length|CRC32C'   # must read 1136307404 / RqQnXg== — if not, STOP
export CANDLE_INTERVAL=5m PAIR_EMBED_DIM=8 EARLY_STOP_PATIENCE=20
export TRAIN_HORIZONS=60,240,1440 TRAIN_PRIMARY=240
export TRAIN_PAIRS=BTCUSDT,ETHUSDT,SOLUSDT,DOGEUSDT,WLDUSDT,HYPEUSDT,ZECUSDT,1000PEPEUSDT,ADAUSDT,AVAXUSDT,LINKUSDT,XRPUSDT
export DUMP_MAX_AGE_MIN=100000                      # the pinned 20260913T050118Z snapshot — same as X0, X8″
export ARCHIVE_OI=gs://fluxtrader-train-artifacts/archive/metrics_um_5m_83c85bd7.parquet
export ARCHIVE_OI_SHIFT_MIN=5 OI_JOIN_AT_CLOSE=1
export AVG_WEIGHTS=1
unset VAL_OFFSET VAL_FRACTION TRAIN_FRACTION ALLOW_RECIPE_DRIFT SPLIT_EMBARGO ALIGN_AGE_FIX ARCHIVE_DEPTH ARCHIVE_PREM COL_DROPOUT_P BYBIT_OI BYBIT_OI_SHIFT_MIN BASKET SPLIT_AT TRAIN_END_AT TRAIN_MATCH_AT DUMP_POLL_TRIES
FEATURE_GROUPS=legacy SEED=1 ./scripts/gcp_train.sh --gpu 60 384   # X32 s1; SEED=2, then SEED=3, each after the previous DONE and its log's acceptance
```
The go/no-go must list the drift as exactly `ARCHIVE_OI`, `ARCHIVE_OI_SHIFT_MIN`, `OI_JOIN_AT_CLOSE`, `AVG_WEIGHTS` (four) and must not say `fold`; the dump step must say `cache hit`, not `cache miss` (a miss means the snapshot moved — stop). **Claude, after each run id:** `./scripts/gcp_logs.sh <run_id> > logs/X32_s<n>.log`, a copy to `ml/train/output/avgw/logs/X32_s<n>.log`, then `./scripts/m3.sh -m m3 avgw accept --log output/avgw/logs/X32_s<n>.log --const-ref output/avgw/logs/X8pp_s1.log` (from s2 on with `--prev output/avgw/logs/X32_s<n−1>.log`), the run's dump copy against the pin, the checkpoint's MD5 — before the next launch. After the third: `./scripts/m3.sh -m m3 avgw read --runs s1=<id>,s2=<id>,s3=<id>`, once.

**s1 — DONE, ACCEPTED 2027-01-01 20:53 UTC (run `20261231T190247Z`, git `3addd88`, `logs/X32_s1.log`, md5 `ead7c15f98fb0dc9362b88e0e44d2055`; train start 19:10:21 → finish 23:54:18 UTC on 12-31, 4 h 44 min; 37 epochs, early stop) — acceptance only; no epoch, `X32`, lower-bound or eval number read.** The bucket's `logs/` holds one run after X29's six, this one; the log's own lines read `run=20261231T190247Z`, `knob SEED=1`, `knob AVG_WEIGHTS=1`. `m3 avgw accept --const-ref X8pp_s1.log`: every log-side line holds — the `Split` line is X0's (`train=3724724 val=931182`, val `[2025-12-14 09:35 UTC → 2026-09-09 20:05 UTC]`); knobs set exactly `ARCHIVE_OI`, `ARCHIVE_OI_SHIFT_MIN`, `AVG_WEIGHTS`, `CANDLE_INTERVAL`, `EARLY_STOP_PATIENCE`, `FEATURE_GROUPS`, `OI_JOIN_AT_CLOSE`, `PAIR_EMBED_DIM`, `SEED`; 24 `Archive OI … sha8=83c85bd7, shift_min=5` lines; `OI join: OI_JOIN_AT_CLOSE=1`; `Align age: ALIGN_AGE_FIX=0`; no `Embargo:`; `Col dropout: COL_DROPOUT_P=0 (off)`; `Avg weights: AVG_WEIGHTS=1 (passive; …)`; `Feature groups: legacy -> 19 columns`; `Pair embedding: ON dim=8 n_pairs=12`; no `BROKEN SCALE`; no traceback; `=== finish: DONE`; the thirteen CONSTANT lists (eleven pairs 11 of 19, WLDUSDT and `_global` 10) equal `X8pp_s1.log`'s; **line counts: 37 epoch lines, `X32 raw` 37, `X32 avg1` 37, `X32 avgc` 36** — so the GPU path prints the copies' lines (the second "not tested here" item; the first, the launcher's drift list, was on Vadim's terminal and is not in the log — the log's knob list is the four drift knobs plus the recipe's); setup block 139 lines; 14 `DEGENERATE SPIKE` warnings. The dump was reused: the run's copy `dumps/20261231T190247Z.sql.gz` = 1136307404 bytes / CRC32C `RqQnXg==`, and `dumps/latest.sql.gz` still reads the same (created 14:07:23 UTC on 12-31, not rewritten). Checkpoint `checkpoints/m2_multi_20261231T190247Z_3addd884.pt`, MD5 `4yccghwMNkjc9QT7ar4aSg==`, shared with no other of the bucket's 145 checkpoint objects but the alias `latest.pt` (no other MD5 in the bucket is held twice). Trainer code: `git diff 3addd88 HEAD` outside `fluxtrader2/` is empty. Epoch count noted, not an acceptance line: 37. **For s2's acceptance: `--prev output/avgw/logs/X32_s1.log`; the setup block must differ in the seed lines only.**

**s2 — DONE, ACCEPTED 2027-01-02 04:39 UTC (run `20270101T211124Z`, git `3addd88`, `logs/X32_s2.log`, md5 `88a3eded1baaa72a71618731c5e0abe9`; train start 21:18:11 on 01-01 → finish 01:44:47 UTC on 01-02, 4 h 27 min; 36 epochs) — acceptance only; no epoch, `X32`, lower-bound or eval number read.** The bucket's `logs/` holds one run after s1's, this one; the log's own lines read `run=20270101T211124Z`, `knob SEED=2`, `knob AVG_WEIGHTS=1`; its md5 is held by no other file in `logs/`. `m3 avgw accept --const-ref X8pp_s1.log --prev X32_s1.log`: every log-side line holds — X0's `Split` line (`train=3724724 val=931182`, the same val window); the same nine knobs set as s1; 24 `Archive OI … sha8=83c85bd7, shift_min=5` lines; `OI join: OI_JOIN_AT_CLOSE=1`; `Align age: ALIGN_AGE_FIX=0`; no `Embargo:`; `Col dropout: COL_DROPOUT_P=0 (off)`; `Avg weights: AVG_WEIGHTS=1 (passive; …)`; `Feature groups: legacy -> 19 columns`; `Pair embedding: ON dim=8 n_pairs=12`; no `BROKEN SCALE`; no traceback; `=== finish: DONE`; the thirteen CONSTANT lists equal `X8pp_s1.log`'s; **line counts: 36 epoch lines, `X32 raw` 36, `X32 avg1` 36, `X32 avgc` 35; the setup block (139 lines) differs from s1's in 2 lines, both seed lines**; 14 `DEGENERATE SPIKE` warnings, as s1. The dump was reused: the run's copy `dumps/20270101T211124Z.sql.gz` = 1136307404 bytes / CRC32C `RqQnXg==`, and `dumps/latest.sql.gz` reads the same (created 14:07:23 UTC on 12-31, not rewritten). Checkpoint `checkpoints/m2_multi_20270101T211124Z_3addd884.pt`, MD5 `1KNNfYeT9Uo10hHDs35GrA==`, shared with no other of the bucket's 146 checkpoint objects but the alias `latest.pt`; s1's MD5 now stands alone. Trainer code: `git diff 3addd88 HEAD` outside `docs/` and `fluxtrader2/` is empty. **For s3's acceptance: `--prev output/avgw/logs/X32_s2.log`; after it, `./scripts/m3.sh -m m3 avgw read --runs s1=20261231T190247Z,s2=20270101T211124Z,s3=<id>`, once.**

**s3 — DONE, ACCEPTED 2027-01-02 13:21 UTC (run `20270102T044116Z`, git `3addd88`, `logs/X32_s3.log`, md5 `737210a0c745667b1dcd86781725394d`; train start 04:47:43 → finish 09:08:30 UTC on 01-02, 4 h 21 min; 35 epochs) — acceptance only, written BEFORE the read; no epoch, `X32`, lower-bound or eval number read.** The bucket's `logs/` holds one run after s2's, this one; the log's own lines read `run=20270102T044116Z`, `knob SEED=3`, `knob AVG_WEIGHTS=1`; its md5 is held by no other file in `logs/`. `m3 avgw accept --const-ref X8pp_s1.log --prev X32_s2.log`: every log-side line holds — X0's `Split` line (`train=3724724 val=931182`, the same val window); the same nine knobs set as s1 and s2; 24 `Archive OI … sha8=83c85bd7, shift_min=5` lines; `OI join: OI_JOIN_AT_CLOSE=1`; `Align age: ALIGN_AGE_FIX=0`; no `Embargo:`; `Col dropout: COL_DROPOUT_P=0 (off)`; `Avg weights: AVG_WEIGHTS=1 (passive; …)`; `Feature groups: legacy -> 19 columns`; `Pair embedding: ON dim=8 n_pairs=12`; no `BROKEN SCALE`; no traceback; `=== finish: DONE`; the thirteen CONSTANT lists equal `X8pp_s1.log`'s; **line counts: 35 epoch lines, `X32 raw` 35, `X32 avg1` 35, `X32 avgc` 34; the setup block (139 lines) differs from s2's in 2 lines, both seed lines**; 14 `DEGENERATE SPIKE` warnings, as s1 and s2. The dump was reused: the run's copy `dumps/20270102T044116Z.sql.gz` = 1136307404 bytes / CRC32C `RqQnXg==`, and `dumps/latest.sql.gz` reads the same (created 14:07:23 UTC on 12-31, not rewritten). Checkpoint `checkpoints/m2_multi_20270102T044116Z_3addd884.pt`, MD5 `8Oms71ypwd9g6/iZ6hIT0g==`, shared with no other of the bucket's 147 checkpoint objects but the alias `latest.pt` (no other MD5 is held twice). Trainer code: `git diff 3addd88 HEAD` outside `docs/` and `fluxtrader2/` is empty. **All three launches accepted; next, the same session: `./scripts/m3.sh -m m3 avgw read --runs s1=20261231T190247Z,s2=20270101T211124Z,s3=20270102T044116Z`, once.**

**READ ONCE 2027-01-02 13:21:59 UTC (Claude, after s3's acceptance, commit `324793b`; `m3 avgw read --runs s1=20261231T190247Z,s2=20270101T211124Z,s3=20270102T044116Z`, exit 0; output `ml/train/output/avgw/read.{md,json}`, the terminal's copy `logs/x32_read_20270102.log`, md5 `069a5fd5…`) — FLAT on both arms, the three-seed words FINAL; neither case (a) nor (b) holds, no further seed is owed. CLOSED.**
- **Validity: PASS**, every line — X0's split on the three runs; the `Avg weights:` line; one `X32 raw` / `avg1` line an epoch and `avgc` from epoch 2; `X32 raw` equal to the epoch line's own bound and count; the step counts; `avgc` = `avg1` at epoch 2. Epochs 37 / 36 / 35, raw plateau lengths 26 / 22 / 24.
- **`avg1` (the epoch's own step mean): FLAT.** `D` by run +0.0026 / +0.0039 / −0.0010 → **D̄ = +0.0018**, SE 0.0015, bar 0.0080, interval **[−0.0011, +0.0048]**; eligible epochs 25 / 21 / 23. Secondary (the lag-matched difference on the top-2 % gross): +0.83 bps, no veto.
- **`avgc` (the running step mean from epoch 2): FLAT.** `D` by run +0.0048 / +0.0031 / −0.0009 → **D̄ = +0.0023**, SE 0.0017, bar 0.0080, interval **[−0.0011, +0.0057]**; eligible epochs 24 / 20 / 22. Secondary +1.63 bps, no veto.
- **In words, as the registration asks a FLAT to be written:** no gain above +0.0048 (`avg1`) / +0.0057 (`avgc`) of validation score — not "averaging does nothing". Both intervals include zero, so it is not "a small gain detected" either and the question to Vadim that word carried is not put. Both upper ends are under +0.008, so three seeds did exclude a gain of the bar's size (case (b) absent); a FLAT has no case (a). Seed 3 is negative on both arms; two of three runs positive is what the point estimate (+0.002, 1.2–1.35 SE) rests on.
- **The power, against what was priced:** the SE was guessed at about 0.002 and measured 0.0015 / 0.0017 — the read had the resolution the registration said it would, and a gain of 0.010 (the size HELPS needed) is outside both intervals by more than two SE.
- **The reader checked independently, after the read (same scrutiny for a negative):** a 25-line recomputation written from the registration's formulas alone, not importing `m3/avgw.py`, run in the analysis image on the three logs — plateau 26 / 22 / 24, `D1` +0.0026 / +0.0039 / −0.0010, `DC` +0.0048 / +0.0031 / −0.0009, D̄, SE and both intervals equal to the reader's to the printed digit.
- **The knob is passive on the GPU, shown on real runs:** the 37 and 36 `epoch NN` lines of s1 and s2 are byte-identical to `logs/X8pp_s1.log`'s and `X8pp_s2.log`'s (same seeds, 2026-10-03, git `117836a`) — the raw path with the copies carried is the path without them. **s3 is not X8″ s3's path:** it differs from epoch 1 (`loss_tr` 1.7382 against 1.7383; 35 epochs against 36) with a setup block that differs in the `pandas` version and the two new setup lines only — the GPU nondeterminism this family has shown before on a seed 3 (X8″ s3 against X8 s3, §2 X8″; U12, Deviation 2), cause not pursued; the within-run difference does not depend on it.
- **Raw arm, described:** plateau means 0.5334 / 0.5363 / 0.5386 → 0.5361 (X8″ s1–s3 0.5334 / 0.5363 / 0.5350; X8″₆ 0.5323 — 0.0038 apart, inside the 0.008 that would have been said first); all-epoch 0.5259 / 0.5276 / 0.5324 → 0.5287 (X8″₆ 0.5242). 🔴 Not three more X8″ seeds for X8″-6's closed question (two of them are the same runs again).
- **Described beside, no verdict.** The plain same-epoch difference on the plateau reads +0.0030 / +0.0041 / −0.0006 (`avg1`) and +0.0057 / +0.0051 / +0.0018 (`avgc`), and over all epochs `avgc` reads +0.0141 / +0.0215 / +0.0054 — the bias toward an older copy that the lag-matched control was built to remove (lag-matched over all epochs: `avg1` +0.0021 / +0.0005 / +0.0002, `avgc` +0.0069 / +0.0131 / −0.0019). **Is the averaged series steadier? `avg1` no** (sd over its eligible epochs 0.0115 / 0.0122 / 0.0099 against the raw 0.0102 / 0.0106 / 0.0118); **`avgc` somewhat** (0.0099 / 0.0094 / 0.0069 against 0.0102 / 0.0102 / 0.0121) — as a cumulative mean must be, and with the same mean it changes no expected score (limit (v)). Maxima: `avg1` 0.5488 / 0.5624 / 0.5557, `avgc` 0.5540 / 0.5644 / 0.5576, raw 0.5512 / 0.5578 / 0.5543. Validation loss: `avg1` 1.0464 / 1.0457 / 1.0467 against the raw plateau's 1.0472 / 1.0461 / 1.0475 (lower by 0.0004–0.0008 on every run); `avgc` 1.0481 / 1.0508 / 1.0503 (higher on every run — a long average across a drifting path lands beside it on the loss, as the `avgc` expectation line guessed, without costing the cov-0.05 score). `acc05`: `avg1` 0.5417 / 0.5462 / 0.5436 and `avgc` 0.5447 / 0.5463 / 0.5458 against 0.5390 / 0.5417 / 0.5442.
- **What it says about the premise.** The recorded way it fails is the one that fits: an epoch's own step mean scores what the path scores over that epoch, and its series is as noisy as the raw one — the per-epoch movement of 0.010–0.013 is mostly scoring noise on one validation window, not a wandering of the weights that an average could steady. The recorded expectation (FLAT 70 % / 55 %) held on both arms.
- **What it licenses (the registration's FLAT-on-both line):** the BACKLOG row closes as "weight averaging (the epoch's step mean; the running step mean from epoch 2): no gain above the printed bound"; §5's row is added; **the M2 freeze is re-sealed.** Nothing is served, saved or fold-trained from X32; the three checkpoints are ordinary X8″-recipe checkpoints and candidates for nothing. 🔴 Not licensed: a decay, another start epoch or window, an average across seeds, a seventh seed, a selection rule on an averaged series. The limits (i)–(v) stand: two averages on one validation window; a decayed average is untested, and re-proposing it needs new evidence, not this read's described rows.

### 🟢 B3b — CLOSED 2026-09-11. Both runs done; the book-era wave closed on their verdict

`logs/b3b_gbt_5m_20260911.log`, `logs/b3b_gbt_15m_20260911.log`; reading in
[BOOK_ERA_PLAN.md](./BOOK_ERA_PLAN.md) §R.3. 15m at cov 5%: gross +5.29, **net at maker +0.29
vs a +5 gate, day-clustered band ±8.4 → FAIL as written, gate inside the band**; 5m re-emit
confirmed FAIL (not digit-identical: the dump refreshed, trap 10 below). O5 filed there. The one
follow-up is **B3c** — the identical 15m registration on a ~53-day val window, **on or after
2026-11-02**, parked in [BACKLOG.md](./BACKLOG.md) with the exact command in §R.3; it uses the
new `GBT_VAL_FRACTION` launcher passthrough. No third setting, no sweep. **B3c DONE 2026-11-03 (`gbt-20261103T172455Z`, `logs/b3c_gbt_15m_20261103.log`): FAIL, the gate excluded at cov 5% — net at maker −3.43 ± 3.75 on 55 days / 3,102 trades, dir_acc 0.536 (LB 0.522) on 4,571 against B3b's 0.627 on 911; at 1% +2.63 ± 4.4 with the gate inside the band (no further calendar recommended); O5 reproduced. B3 closed on the letter; BOOK_ERA_PLAN §R.3 item 1. Its launcher regenerated `dumps/latest.sql.gz` (now 2026-11-03 17:23 UTC, CRC32C `Hq5U/g==`) — the X21 restore lines above stand if ever needed.**

**Nothing else in the B-wave needs a GPU or a training run.** B0, B1 and B2 all ran on the
laptop's `ml_analysis` container.

---

## §5 — CLOSED LEVERS (do not re-propose without new evidence)

| Lever | Status | Why |
|---|---|---|
| **Cost-aware checkpoint selection (`SEL_NET_WEIGHT`)** | **Closed (new, 2026-08-18)** | N3 ran it at the horizon where R5's objection no longer applies. The term is alive but ranks a statistic with ~600 effective samples and ~5bps standard error against a 19bps range, at ~88% effective weight. Chosen epoch was no more profitable than F4's. §1.5. Reopen only with a fixed range (`SEL_NET_SCALE≈0.04`) *and* a reason to believe per-epoch net/trade is estimable. |
| **The book ON/OFF walk-forward *design*** | **Retired (new, 2026-08-18)** | Three attempts, zero decidable verdicts. The book-OFF arm's modal failure (collapse to an all-flat predictor) is exactly what pushes `n_dir` under the reliability floor, so the design is least able to decide precisely when the book helps most. The book question is not closed — it moves to within-model attribution (**O5**). Do not launch `gcp_walkforward.sh` for it again. 🔴 **The archive records a trigger to re-run this at ≥30d book history (≈2026-08-25); that trigger is superseded, not live** — 30 days does not repair a design that cannot decide. The question is picked up instead by `docs/BOOK_ERA_PLAN.md`, which measures in bps before training anything, and O5's attribution finally arrives there as B3's feature importances. |
| **Context length / sequence window** | **Closed (new, 2026-08-19)** | O3 ran seq 128→256 at 15m as a clean one-variable test and it is *worse* on mean-of-epochs (0.4925±0.023 vs F4's 0.5058±0.016), with a collapsing confidence distribution and a coin-flip up side. The LSTM already uses all the window it can. Do not sweep seq 512. Note this is about *window*, not *resolution* — finer bars at the same window (O2) is a separate and live lever. §1.4 |
| **Encoder capacity / layers / hidden** | 🔴 **CLOSED ON MEASUREMENT, 2026-08-23 — R3a and R3b both ran** | It was reopened once, on the one legitimate basis (the plateau-restricted mean resolves ~0.01, so a single run can now decide), and the bracket was run as designed. **Both arms are flat on the low side**: 128 units → plateau mean 0.5185, 32 units → 0.5199, against 0.5239 (between-seed sd 0.0032). Neither approaches the +0.011 the pre-registration required. The bracket also refutes the *shape* of the hypothesis, not just its size: going up produces pure memorization (`loss_tr` 1.72 → 0.888 with `loss_va` never reaching baseline, brier 0.419), and going *down* to a quarter of the parameters changes nothing. There is no monotone curve to climb, so **no third run is justified and this is closed for good.** §1.9 |
| **Training data volume / pair count** | **Closed (new, 2026-08-22)** | O8 added ADA/AVAX/LINK/XRP for 4.59M samples, +58%, the largest data increase available without new *kinds* of data. Re-aggregated onto the original 8 pairs it is inside the 3-seed family's spread at every coverage (+23.9 / +21.3 / +6.8 vs +19.4 / +22.0 / +8.9), and the pair-mix-corrected plateau mean is ≈0.512 vs 0.5239. Crypto pairs are highly correlated, so 58% more *rows* is far less than 58% more independent observations — the effective-sample gain was small and the measured gain is zero. Do not start a pair-count ladder *as a data experiment*. 🟢 **Amended 2026-08-27; both halves are now closed.** Pair count as *traded universe* is a genuinely different lever from pair count as *training data*, and it was tested on its own: the T-wave ran two more 12-pair seeds and the single-seed "+7.5 net bps/trade" **did not replicate**, then T6 ran the fair comparisons — trade-count-matched, cut-matched, cap-re-tuned — and put the effect within a couple of bps of zero in every one, against a data-resolution limit of ±37 bps. **The traded-universe question is closed as *undecidable on this evaluation period*, not as decided against.** ⚠️ This row read "the incumbent 8-pair universe stands" until 2026-08-29; it no longer does — **the served universe is twelve**, once every added pair carried its own measured crossing cost. What stays closed is the *question*, not the universe. §1.9 and §1.10 in [archive/TRAINING_HISTORY.md](./archive/TRAINING_HISTORY.md), `docs/T6_RESULTS.md` |
| **Magnitude / cost-shaped training losses (`DIR_MAG_WEIGHT`)** | **Closed (new, 2026-08-23)** | R2 was the second and better-designed attempt at teaching M2 about economics rather than accuracy (N3's selection-time cousin was the first, closed 2026-08-18). It ran correctly — `at_clip` under 1%, `scale` ≈ 0.98, `mean\|r\|` rising with horizon — and it lost gross bps/trade at every coverage while driving brier from 0.250 to 0.316 and flattening `emp_up` to ≈0.48 in all ten bins. The mechanism generalizes past this one knob: **up-weighting large moves teaches the head that "confident and large" is the same axis as "confident and correct", and it is not.** Position sizing by expected move magnitude is M3's job and belongs in the policy, where it can be applied without corrupting the probability M2 exists to emit. §1.9 |
| **Order-book depth bands as an M2 feature group (`depth1` on the ±1 % band; `depth` on ±0.2 %)** | **Closed (new, 2026-10-19) — WORSE** | X8c″ trained the ±1 % band's imbalance, its 1h change and relative depth on the seven pairs whose live ladder reaches it, with nineteen months of archive history inside the train window, against X8″'s six-seed family: −0.017 on plateau means, −0.012 all-epoch, every seed below the control's weakest, cov-0.02 gross +5.2 vs +17.5, plateaus 15–18 (the added-column memorisation shape). The ±0.2 % band (X8c′) was void for lack of history before 2026-01-15 and is parked, not closed, until it has one (2027). Re-opening either needs a new registration under the freeze's clause and has three book-derived groups' results (depth void, depth WORSE, flow FLAT) to overcome. §2 X8c / X8c′ / X8c″. |
| **The mark–index premium as an M2 feature group (`prem`: `prem_bps`, `prem_d1h`, `has_prem`)** | **Closed (new, 2026-10-22) — FLAT** | X14 trained mark ÷ index − 1 at the bar close, its 1h change and a mask on all twelve pairs, four years of archive history inside the train window (the archive-vs-collector identity PASS on every pair), against X8″'s six-seed family. s3's plateau was 7 epochs, so the registered fallback read all-epoch means: 0.5184 vs 0.5242, **−0.0058**, inside ±0.008 → FLAT (on plateau means −0.0117, which would read WORSE — the same consequence). cov-0.02 gross +10.0 vs +17.5, under the control on every seed; plateaus 21 / 16 / 7 — the added-column memorisation shape on every seed. The recorded expectation was FLAT. Re-opening (another transform, the spot basis, a pair subset) needs a new registration under the freeze's clause and has five external-information results to weigh (OI MOVED, flow FLAT, depth void / WORSE, premium FLAT). §2 X14. |
| **The clock as an M2 feature group (`clock`: `tod_sin/cos`, `fund_sin/cos`, `is_weekend`)** | **Closed (new, 2026-10-25) — WORSE** | X19 trained five deterministic columns computed from the bar's own close timestamp (time of day, the 8-hour funding phase, a weekend flag) on all twelve pairs, X8″'s recipe otherwise, against X8″'s six-seed family. Every plateau was under 15 epochs (4 / 7 / 12), so the registered fallback read all-epoch means: 0.5158 vs 0.5242, **−0.0084**, at the −0.008 bar → WORSE (on plateau means −0.0178, every seed under the control's weakest). Pooled cov-0.02 gross +9.78 vs +17.5 on a +0.58 … +25.75 seed range. The recorded expectation was FLAT to a small MOVED, and the recorded failure mode (the volume cycle already carries the phase) is not what happened: the plateaus were the shortest in the record, and the cov-0.02 gate moved 2–3× further from a uniform hour profile than the control's — toward *different* hours on each seed (8-hour-block shares 0.12 / 0.52 / 0.36, 0.20 / 0.38 / 0.43, 0.30 / 0.17 / 0.53). Reading beside, not a rule: a deterministic column is a lookup key for calendar position, so "noisy columns memorise" reads as "any added column memorises"; the one parked arm aimed at that is X21 (column dropout). Not licensed by this read: other harmonics, a per-pair funding schedule, day-of-week, month or year columns, interactions, a re-run — each a new registration under the freeze's clause. §2 X19. |
| **Own-pair order-book state at the decision as a 240m entry filter (the spread's within-pair percentile, the signed top-20 imbalance, the signed near-depth imbalance; either orientation)** | **Closed (new, 2026-11-06) — GATE NOT PASSED** | X23 (BOOK_WAVE2_PLAN §S1) split the incumbent's own trades on the X8″ seeds over the book era by each scalar read at the decision instant, IN − OUT per notional day-bootstrapped: the best arm `imb_against` +8.7 [−38, +52] at cov 0.05, the opposite orientation best at the served cut, s2 against s1/s3 — noise-shaped; every split inside ±9. Not a training lever: it is the entry rule, and it is closed on those bars for any scalar, split, orientation or coverage. A served-change registration for a book filter needs a new question and clean bars (the forward ledger from 2026-10-04 is still untouched by any book reading). |
| **A market-level series and label (`BASKET`: the twelve pairs' z-scored columns averaged into one series, one label = the basket's 240m direction)** | **Closed (new, 2026-12-12) — MOVED on three, NOT on six (FLAT)** | X28 trained X8″'s recipe on one averaged series (a twelfth of the samples) against the six X8″ dumps' own basket-averaged call on the same 77,598 validation bars. Three seeds read MOVED (+0.0243 on a bar of 0.0177, margin 0.74 SE), so §10.4 sent it to six (X28-6): plateau means 0.5755 / 0.5491 / 0.5637 / 0.5327 / 0.5474 / 0.5540 → 0.5537 against 0.5384, **+0.0153 on a bar of 0.0150**, and s4 under the control's mean — the registered "every seed above" clause fails. The second three seeds gave +0.006 where the first three gave +0.024; each new seed's top-2 % gross is under the control's +25.05; the day-clustered hit − miss row reads −0.155 (se 0.122). The second MOVED-on-three in the record that six seeds did not keep (X8″-6 the first). Not shown: that it is worse (FLAT, not WORSE), or that it is the per-pair call re-derived (correlation +0.135). Re-opening — a seventh seed, a looser clause, another member rule or weighting, an ensemble of the two families — needs a new registration under the freeze's clause. §2 X28, X28-6. |
| **Weight averaging (`AVG_WEIGHTS`: the epoch's own step mean; the running step mean from epoch 2)** | **Closed (new, 2027-01-02) — FLAT on both, final on three** | X32 carried two passive averaged copies of the weights inside three runs of X8″'s recipe (seeds 1–3, the X0 snapshot) and scored them every epoch beside the raw weights, each copy against the raw scores of the same stretch of training (a trapezoid, so an older copy cannot pose as a gain). `avg1` D̄ +0.0018, interval [−0.0011, +0.0048]; `avgc` +0.0023, [−0.0011, +0.0057]; bar 0.008, SE 0.0015 / 0.0017 as priced; seed 3 negative on both. No gain above the printed upper ends — a gain of the bar's size is excluded. The epoch mean's series is as noisy as the raw one (the per-epoch movement is scoring noise on the window, not a wandering an average steadies). The knob is passive on the GPU (s1, s2 byte-identical to X8″ s1, s2 on every epoch line). Untested: a decayed average, another start, an average across seeds, selection on an averaged series — none licensed without new evidence. §2 X32 |
| **Binance's archive series — open interest, the flow ratios (`ls_global`, `ls_top`, `taker_ratio`) and the mark–index premium — as model inputs on either model class** | **Closed (new, 2026-10-22) — X17 Q2 FLAT** | X17 ran the gradient-boosted tree (`gbt_baseline.py`: LightGBM on six window summaries over 32 h) on the full four-year window, twelve pairs, X0's split, with X8″'s nineteen columns (`legacy`) and with the flow and premium groups added (`ext`, 26 columns), three seeds each, paired by seed: ext − legacy **+0.0066** on the cov-0.05 LB (pairs −0.015 / +0.027 / +0.008), inside ±0.008 → FLAT, while the seven external columns took ≈ 40 % of the tree's gain and calibration worsened — used in-sample, nothing out-of-sample. On the LSTM the same series read OI MOVED on three / not on six (X8, X8″-6), flow FLAT (X8b), premium FLAT (X14), depth WORSE (X8c″), every one by early memorisation. Two model classes, one answer: the archive's series carry no out-of-sample 240m information this pipeline can use. The tree itself read WORSE against the LSTM on the LSTM's own columns (Q1 −0.0216, every seed under), so it is not a promotion candidate either. Re-opening needs a new registration under the freeze's clause and a new ingredient — ~~other exchanges' open interest~~ (**used and closed 2026-12-06: X27, Bybit's open interest summed into `oi` / `oi_chg`, read FLAT, −0.0041 against X8″₆ on all-epoch means — §2 X27**), a different label, or a design that feeds the series differently (the two-model regime design was licensed only by an informative Q2 and is not). §2 X17. |
| **Volatility-normalised training labels (`LABEL_MODE=volnorm`)** | **Closed (new, 2026-09-15) — WORSE** | X2 replaced the fixed ±0.6% flat band with a band in units of each pair's trailing one-day σ (k derived from the fixed label's flat share on the train window, so the class balance was unchanged), while selection and evaluation stayed on the fixed labels. Against a same-snapshot 3-seed control: **−0.0096** all-epoch mean LB (fallback read, every plateau under 15 epochs), every seed below the control, cov-0.02 gross +8.7 vs +10.9. `loss_tr` collapses from epoch 4–9, earlier than any 19-column run. The mechanism is the opposite of the hope: rescaling by a calm day's σ makes noise-sized moves directional, which the model memorises. It is the training-target cousin of the magnitude-loss row above — both try to change *what* M2 learns from calm vs volatile bars, and both lose. Do not try another k rule, vol window or label mode; the voided triple-barrier (`E3-tb`) is not reopened by this either. §2 |
| **M2 as a research object** | 🔴 **FROZEN, 2026-08-24 — the exit condition fired.** ⚠️ *Amended 2026-09-13, resolved 2026-09-15:* reopened for **one** lever, X0/X1 in §2, under the feature row's own "genuinely external information" clause and on new evidence (B3's O5). **X1 came back WORSE (−0.020, §2) and the freeze is re-sealed.** ⚠️ *Amended again 2026-09-15, resolved the same day:* reopened for **one** further lever, X2 (§2, volatility-normalised training labels), funded by Vadim as the last offline M2 lever with a rationale. **X2 came back WORSE (−0.010, §2) and the freeze is re-sealed.** Eleven levers tested one at a time, one moved. The only reopening condition is §1.7's. ⚠️ *Amended 2026-09-23:* **that condition is met today for one served column** — Binance's public archive holds open interest at 5 minutes from 2020-09, i.e. inside the whole training window, for the two legacy columns (`oi`, `oi_chg`) that are currently zeroed. Reopened for **one** lever under it: **X8** (§2, registered, not launched), which adds no column. The "≈2027" was the date the *collector* would have supplied that history; it is not the condition. 🟢 *Resolved 2026-09-24:* **X8 came back MOVED** (+0.011 plateau-mean LB, every seed above, cov-0.02 gross +18.2 vs +10.9, plateaus intact at 22–26 epochs — §2) — the second lever in the project's history to move, and the first since 15m → 5m. The freeze is **not** re-sealed on this row's old terms: history inside the training window does reopen M2, and the archive supplies it. What stays closed is everything §5 closed on measurement (added columns, labels, losses, capacity, context, resolution, ensembling). Open under X8's licence list only: the fold certification of the `ARCHIVE_OI` recipe and X8b — both spend decisions for Vadim, both pre-registered before launch. 🟢 *2026-10-01:* **X8b read FLAT** (§2 X8b: +0.007 on the registered fallback against a +0.008 bar, +0.001 on plateau means, the same cov-0.02 money as X8′) — the added-columns route is closed with the positioning ratios tested; the fold certification stands at eleven of twelve recorded runs (WALKFORWARD §10.7). 🟢 *2026-10-01, evening:* **X8-F read CONFIRMED on all twelve** (W1 LB +14.46 net bps/trade on F2+F3; the contrast against the banked family +3.29 [−12.30, +18.89], NOT DETECTABLE, not worse — WALKFORWARD §10.8). X8″, the served checkpoint retrained under the certified recipe, is licensed and goes to Vadim (§10.8's commands); its MOVED against X0 is what would promote. 🟢 *2026-10-04:* **X8″ read MOVED** (plateau-mean LB 0.5349 vs 0.5258, +0.0091, every seed above; cov-0.02 gross +21.4 vs +10.9 — §2 X8″); the promotion candidate is s3 `20261003T191545Z`, and the promotion (fifth start) waits on Vadim's go | Written down in advance on 2026-08-22: "if O8 and R3 both come back flat (within ±0.005 plateau-mean LB of 0.5239) **and** R2 does not move gross bps/trade at cov 0.02 by more than +5, M2 is frozen at the §1.3 baseline and every remaining hour goes to M3." O8 −0.0017, R3b −0.0040, R3a −0.0054, R2 −3.2 bps. **Every clause fired.** Eight levers have now been tested one variable at a time against the same baseline — two feature sets, bar resolution, context length, model family, ensembling, loss shaping, data volume, and encoder capacity in both directions — and exactly one (15m → 5m) ever moved. The single reopening condition is §1.7's: order-book history deep enough to sit inside the *training* window, ≈2027. Do not queue an M2 run before then. §1.9, §2. **`docs/BOOK_ERA_PLAN.md` tests whether a *short-horizon* model on the book era can be decided early; it does not reopen this row, and §4.3 there forbids promoting anything on a 7-day validation window.** |
| Full architecture swap (transformer / TCN) | **Closed, and reaffirmed 2026-08-22** | Was gated behind O3; O3 came back negative. The reopening condition written in 2026-08-19 was "if richer per-timestep features saturate and the residual failure looks like a modelling limit rather than an input limit" — Q3 and R1 have now *both* run and the failure looks like the opposite: the model already memorizes the training set the moment it is handed anything easy (`loss_tr` 1.70 → 1.13 in R1), while its validation loss never improves. That is an **input** limit and an SNR floor, not a modelling limit. A higher-capacity family would make it worse, not better. **Do not write a transformer.** 🔴 **Reaffirmed again 2026-08-23: R3a ran the two-run bracket's upward arm and produced exactly this prediction** — `loss_tr` 1.72 → 0.888 with `loss_va` never once reaching the baseline's level, and the worst calibration in the ledger. More capacity of any kind makes this problem worse. There is no remaining capacity question. |
| Confidence calibration / temperature / focal loss | **Closed** | F4's head is *over*-confident (`[0.60,0.70)` bin mean_pred 0.636 vs empirical 0.547; N3's is 0.609 vs 0.521). Sharpening an over-confident head is the wrong direction. |
| Raising `GATE_THRESHOLD` as an experiment | **Superseded by C1+C2** | The served gate is 0.58 and eval now reports there. Derive the operating point from the fixed-coverage P&L table, not from another sweep. |
| Quantile head | **Deferred** | Regressed direction ~0.014; band coverage unstable. Revisit at M3, detached. |
| `liquidations` feed | **Dropped** | 0 rows; Binance gates WS market data from datacenter egress (verified from 3 hosts). |
| More candle *history* | **Closed** | Adds more of the pre-book regime we already fit. Note this is about *history*, not *resolution*. |
| **Bar resolution — 15m → 5m** | **🟢 BANKED and frozen (2026-08-21)** | Replicated across three seeds: pooled mean-of-epochs 0.5219 ± 0.0014 vs F4's 0.5058, and pooled +22 gross bps/trade at the top 2% (§1.3). `5m / seq 384` is the permanent baseline. Nothing further to test here — do not run a fourth seed. |
| **Bar resolution — finer than 5m** | **Closed (new, 2026-08-21)** | P2 ran 1m/seq768 as a direction probe: flat `dir_acc` (0.561 vs 0.559), materially worse economics, **destroyed calibration** (`emp_up ≈ 0.48` in every bin, brier 0.323 vs 0.250), 20h wall clock. The ladder has one rung and we are standing on it. The untested variant (1m at a 32h window, seq 1920) is unaffordable and context length is separately closed. §1.4 |
| **Multi-checkpoint ensembling (probability averaging)** | **Closed (new, 2026-08-22)** | Q2 averaged three seeds of one configuration and compared against the best member on a matched split (Q0). Ranking improved by noise (+0.002 dir_acc), calibration by noise (−0.0005 brier), and **gross bps/trade got worse at four of five coverages**. The mechanism: averaging pulls every bar toward the consensus, which preserves the directional *order* but compresses exactly the outlier-confident bars where the large moves are. Reopen only if calibration — not P&L — becomes the binding constraint on M3. §1.1 |
| **Per-timestep candle features (own-pair)** | **Closed (new, 2026-08-22)** | Two arms, both rejected. Q3 added 11 columns (30 total) and R1 added the well-conditioned 6 (25 total) with every §0.4 line green. R1's plateau mean is 0.4979 vs 0.5239, and — the fact that closes it — **R1's best validation loss (1.0451) is worse than the baseline's (1.0398–1.0404) at every epoch including epoch 1**, so no regularization arm can recover it. At `seq 384` (32h) every multiscale column is an exact function of bars already inside the window at the prediction timestep: zero information, six smooth channels that are far easier to memorize than `ret_1`. **Redundant re-parameterizations of the input are pure overfitting surface.** Reopen only for genuinely *external* information, and note Q1 already measured the informative member of that family and assigned it to M3. §1.6. 🔴 *Second entry, 2026-09-15:* the five-column **market block** (`btc_rel_ret_1h`, `beta_btc_1d`, `xs_rank_1h`, `xs_disp_1h`, `has_market`) — the external information this row reserved an exception for — was tested on its own as X1 against a same-snapshot 3-seed control and came back **WORSE, −0.020** on the registered read (§2), with the identical signature: plateau gone by epoch 6–7. The model memorises *any* added column, own-pair or external. **The feature route into M2 is closed in both directions**; what the block carries (O5's `xs_disp_1h` gain) is magnitude, and magnitude is M3's — BACKLOG's X3 |
| **"Add regularization and retry the feature set"** | **Withdrawn before it ran (2026-08-22). ⚠️ 2026-10-29: one adjacent arm registered on new evidence — X21, input-column dropout (§2 X21), not a head-`DROPOUT` arm; the withdrawal of the head-dropout retry stands. 🔴 2026-11-03: X21 ran and is CLOSED — input-column dropout at p = 0.15 neither moved the score (X21a FLAT, −0.0028 on plateau means) nor kept the flow group on its plateau (X21b 21 / 7 / 25 against the gate of every seed ≥ 15; FLAT on the fallback, −0.0023); the "feed the series differently" reopener closes with it, X22 / X24's trigger is unmet, and no column-targeted regularisation is re-proposed without new evidence (§2 X21)** | It was §2's pre-registered branch for a collapsed plateau, and R1 falsified its premise. Regularization lengthens a plateau; it cannot lower a model onto a validation loss it never reached in its single best epoch. Do not spend 3h GPU on a `DROPOUT` arm at 25 columns. |
| **Gating M2 on a regime observable** | **Barred (new, 2026-08-22)** | Q1's `btc_absret_1d` finding is real and worth +26bps/trade of conditioning (§1.8), and it still must not be built into M2. Deciding *when to be in the market* is M3's job by the design in this document's preamble; building it into the signal model is the cost-aware-selection mistake in a new costume. M2 emits the observable, the policy acts on it. |
| **Absolute `GATE_THRESHOLD` as a serving constant** | **Closed (new, 2026-08-21)** | Not a lever, a defect. The same probability is 1.2% / 2.5% / 1.7% coverage across three seeds of one configuration and 80% on P2 (§1.5). The gate must be a per-checkpoint coverage target chosen from the fixed-coverage P&L table. C13. |
| **"Flat training loss proves nothing" — and now "one seed proves nothing"** | **Reinforced (2026-08-21)** | Of the four claims the O-wave made from one seed, three did not survive replication (§1.2, §1.5). Any result quoted from a single run is provisional until a second seed agrees. |
| **"Flat `loss_tr` proves the model is not data-starved"** | **Falsified (new, 2026-08-19)** | O2's loss was as flat as F4's through the region its selected epoch lives in, and it still improved materially. On a near-noise-floor task the training loss is dominated by the irreducible term. Judge data levers on the validation-selection metric only. §1.5 |
| Tuning any single hyperparameter on one run | **Closed by §0.3** | The measurement cannot resolve effects below ~0.04 LB from a single run. Any such sweep is reading noise. |

---


---

## §7 — MECHANICS

### Launch / monitor / fetch

| Job | Launch | Status | Fetch | VM |
|---|---|---|---|---|
| Train (GPU) | `./scripts/gcp_train.sh --gpu 60 128` | `./scripts/gcp_status.sh` | `./scripts/gcp_logs.sh <run_id> > logs/X.log` | `fluxtrader-train` |
| Eval only (no training) | `./scripts/gcp_train.sh --eval-only <key>[,<key>,…]` (several = ensemble) | `./scripts/gcp_status.sh` | `./scripts/gcp_logs.sh <run_id> > logs/X.log` + `gs://…/eval/<run_id>/` | `fluxtrader-train` |
| Walk-forward | `./scripts/gcp_walkforward.sh` | `--status` | `--fetch` | `fluxtrader-walkforward` |
| GBT diagnostic | `./scripts/gcp_gbt.sh` | `--status` | `--fetch` / `--log` | `fluxtrader-gbt` |
| Single-window ablate | `./scripts/gcp_ablate.sh` | — | — | own VM |
| Feature audit | `./scripts/gcp_audit.sh` | — | — | own VM |
| Data stats | `./scripts/gcp_data_collection_stats.sh` | — | — | always-on |
| Promote | `./scripts/gcp_promote.sh --checkpoint <key>` (`--list` to see keys) | — | — | always-on |

Each *job type* has its own VM, so a walk-forward, a GBT diagnostic and a training run can
overlap. They self-DELETE on success and self-STOP on failure. `KEEP_VM=1` keeps the VM for
debugging. Never run a training-sized job on the always-on VM — it has 2GB and the kernel
OOM-kills it silently.

🔴 **Two runs of the SAME job type cannot overlap — training runs are strictly serial.**
`gcp_train.sh` targets one fixed instance name (`$GCP_TRAIN_INSTANCE`) and *adopts*
whatever it finds there: it starts a stopped VM, reuses a running one, or **deletes and
recreates it** when the requested machine type or accelerator does not match
(`scripts/gcp_train.sh:239,251,297`). A second launch during a live job can therefore
destroy the run already in flight. The shared `gs://…/status/latest.json` marker and the
fixed on-VM paths (`$HOME/run_flux_train.sh`, `m2_multi.pt`) collide the same way.

**Consequence for planning:** a queue of N training runs costs the *sum* of their wall
clocks, not the max. Write multi-run items in this doc as an ordered serial list, never as
a loop or a "launch both" instruction, and state the total wall clock when proposing
replicates.

⚠️ Every new training run overwrites `checkpoints/latest.pt`. **`latest.pt` is currently
X2 s3's checkpoint (`m2_multi_20260915T121504Z_150d37f5.pt`, volnorm labels, closed WORSE in
§2) and must not be promoted.** C13 made `--checkpoint <key>` required, so naming a key explicitly is now the
only way to promote at all. The checkpoints you may actually want:

| run | key |
|---|---|
| **seed 2 — promote this one** (§2, Q0) | `checkpoints/m2_multi_20260819T142759Z_a186182b.pt` |
| seed 1 (O2) | `checkpoints/m2_multi_20260818T185438Z_8c4b2a03.pt` |
| seed 3 | `checkpoints/m2_multi_20260820T025723Z_a186182b.pt` |
| F4 (prior baseline) | `checkpoints/m2_multi_20260817T221811Z_94614795.pt` |
| O3 (do not promote) | `checkpoints/m2_multi_20260819T021020Z_8c4b2a03.pt` |
| P2 (do not promote — uncalibrated 1m model) | `checkpoints/m2_multi_20260820T100042Z_a186182b.pt` |
| **Q3 (do not promote — inverted calibration) = `latest.pt` now** | the 30-column run; it finished last and overwrote the key |

**C13 shipped (2026-08-21)**, so `gcp_promote.sh` now requires `--checkpoint <key>` and
refuses the bare form; `--list` prints the table above from the bucket. It also pins serve
code to the sha in the checkpoint's filename. Remember that every key listed here predates
C13 and therefore carries no `served_gate`: promoting one without an override serves it at
the config fallback of 0.58, which §1.5 shows loses money in all three seeds. Q0 measured
seed 2's gate (**0.6311**) and §2's R0 is the one-line promote that uses it.

### Env knob passthrough

`scripts/gcp_train.sh` forwards only the allowlist in `FLUX_TRAIN_ENV_KEYS`:

```
SEL_NET_WEIGHT SEL_COST_BPS SEL_NET_SCALE SEL_COVERAGE
NUM_LAYERS HIDDEN_SIZE DROPOUT LR WEIGHT_DECAY BATCH_SIZE
EARLY_STOP_PATIENCE SEED
PAIR_EMBED_DIM NUM_WORKERS PREFETCH_FACTOR
CLS_WEIGHT_MODE CLS_WEIGHT_CLIP CLS_LABEL_SMOOTHING DIR_LOSS_WEIGHT
LABEL_MODE TB_TP_MULT TB_SL_MULT TB_VOL_WINDOW TB_MIN_BARRIER
VN_VOL_WINDOW VN_MIN_SIGMA VN_CALIB_END
CANDLE_INTERVAL FEATURE_GROUPS NORM_DEGENERATE_STD NORM_CLIP NORM_LEGACY_BROKEN_STD
BOOK_MAX_AGE_MIN TRADES_MAX_AGE_MIN FUNDING_OI_MAX_AGE_MIN
GATE_THRESHOLD SERVE_TARGET_COVERAGE
FEE_RATE_BPS SLIPPAGE_BPS MAKER_FEE_RATE_BPS MAKER_SLIPPAGE_BPS
```

`EARLY_STOP_PATIENCE` and `SEED` were added by C8 (2026-08-18); `SERVE_TARGET_COVERAGE` by
C13 (2026-08-21); `FEATURE_GROUPS` by C18 (2026-08-22).

**Add every new config knob to this list when you create it** — an unforwarded knob is a
silent no-op on the GPU VM (trap §0.5.2/§0.5.7). Note `TRAIN_PRIMARY` / `TRAIN_HORIZONS` /
`TRAIN_PAIRS` are consumed on the *launcher* and forwarded as CLI flags instead.
`gcp_gbt.sh` and `gcp_walkforward.sh` have their own, narrower forwarding — check before
assuming a knob reaches them.


`ARCHIVE_OI` (X8) is on the list and is special-cased: on the launcher it is a `gs://` path; the
remote job copies the file to `ml/train/output/archive/` on the train VM and re-points the
variable at the container path (`/workspace/train/output/archive/<file>`) before either
passthrough loop reads it. It is not on the fold allowlist. `ARCHIVE_OI_SHIFT_MIN` and
`OI_JOIN_AT_CLOSE` (2026-09-27) are forwarded too, reported as drift, and also off the fold
allowlist; the launcher refuses `OI_JOIN_AT_CLOSE=1` over an archive that is not shifted by 5.

### Cost arithmetic (never needs a re-run)

Cost model: **taker = 14bps** round-trip (`FEE_RATE_BPS=4` + `SLIPPAGE_BPS=3`, ×2 sides);
**maker = 5bps** (`FEE_RATE_BPS=2` + `SLIPPAGE_BPS=0.5`, ×2). `net_ret` is exactly linear
in cost and trade selection is cost-independent (`eval_m2.py:143`), so:

```
net_ret(c) = net_ret(0.0014) + n_trades × (0.0014 − c)
gross_bps_per_trade = (net_ret(0.0014) + n_trades × 0.0014) / n_trades × 1e4
```

**Rank arms on measured gross bps/trade, not on a dir_acc-derived break-even.** A
break-even computed from dir_acc assumes correct and incorrect trades have the same E|r|;
they do not — the model is systematically right on smaller-than-average moves. C2's
`Fixed-coverage P&L` table prints the durable number directly.

Worth keeping in view — **this paragraph was rewritten by the P-wave and is now measured on
three seeds.** Through F4 the only positive cells in the project appeared at maker cost
(F4's best: +6.5 gross, +1.5 net at maker, −7.5 at taker), which made execution work the
single largest sign-flipping lever available. The 5m family's pooled top-2% slice is
**+22.0 gross bps/trade over 1,783 trades — +17.0 net at maker, +8.0 net at taker** (§1.3),
so the signal now clears full taker cost at ~1.5σ and maker cost comfortably. Execution work
is still worth ~9 bps/trade and is still not an ML change, and it is M3's problem regardless.
Do not let it block the model queue. What the replication also says: the *serial* P&L
magnitude was seed luck (§1.5), so size any downstream expectation off the fixed-coverage
table, never off a single run's `net_ret` line.

### Where things live

- Checkpoints: `gs://fluxtrader-train-artifacts/checkpoints/` (+ `latest.pt`)
- Logs: `gs://fluxtrader-train-artifacts/logs/<RUN_ID>.log`
- Walk-forward compares: `…/walkforward/<run_id>.compare.txt`
- GBT reports: `…/gbt/<run_id>.json`
- Status markers: `…/status/latest.json`
- **Per-bar prediction dumps: `…/eval/<RUN_ID>/eval_preds.parquet`** (C9, written by every
  run) — `ts, pair, horizon, side, conf, p_up, fwd_ret, y3, has_book`. This is what makes
  after-the-fact analysis cheap: Q1's whole regime study and O8's 8-pair re-aggregation were
  done from these dumps with no GPU, no DB and no checkpoint.

### Re-aggregating a run onto a different pair set — `ml/train/reaggregate_preds.py`

When an arm changes the **validation population** (a different pair set, a different bar
interval), its logged `cov05` slice is not selecting from the same universe as §1.3's, so the
headline LB and P&L are not comparable (§0.6, §1.9). Re-derive them on the baseline's pairs:

```sh
gsutil cp gs://fluxtrader-train-artifacts/eval/<run_id>/eval_preds.parquet /tmp/
python ml/train/reaggregate_preds.py /tmp/eval_preds.parquet --validate --split-new
```

🔴 **Always pass `--validate` and read its first table before anything else.** It recomputes
the metrics on the *full* population, which must reproduce the run's logged `Fixed-coverage
directional edge` and `Fixed-coverage P&L` blocks **exactly** — that is the only proof the
harness has not drifted from `eval_m2.py`/`gate.py`, whose definitions it deliberately
duplicates so it can run locally without torch. It reproduced O8's table to the digit
(+24.76 / +23.63 / +6.85). If it ever does not, fix the script before believing any subset
number it prints.

Needs only `pandas pyarrow numpy` and never runs on the VM — but it runs in Docker like
everything else here, via `./scripts/m3.sh reaggregate_preds.py …` (M3_PLAN §0.0). Nothing
is installed on the host.

**This script answers the M2 question** — what does the run score at fixed coverage on a
given pair set. For the M3 question — what does the *policy* earn on a given traded universe
— use `./scripts/m3.sh -m m3 universe` instead (§1.10). They are not interchangeable: the
first re-aggregates bars, the second re-runs entries, holds, sizing and fees.

### Related docs

- `docs/BACKLOG.md` — **the index of every open, parked and closed item. Start there.**
- `docs/M3_PLAN.md` — **the policy milestone.** M2's
  handover, the constraints it imposes on the policy, and the ordered sequence.
- `docs/archive/TRAINING_HISTORY.md` — the full session narrative, 2026-07-23 → 2026-08-21,
  including the O-wave as written before seed replication corrected three of its claims.
- `docs/archive/DATA_COLLECTION_AUDIT.md` — what the collector captures vs silently drops.
- `docs/archive/QUANT_AB_HANDOFF.md` — quantile-head A/B and its deferral.
- `docs/archive/MODEL.md` — architecture contract; §4.3 labels, §4.4 architecture options.
- `AGENTS.md` — Docker-only workflow, data-lives-on-the-VM rule.
