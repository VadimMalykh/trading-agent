# Walk-forward folds — the pre-registered protocol

**Status:** ✅ **COMMITTED 2026-09-04, before any fold was trained.** No fold checkpoint, no fold
dump and no fold P&L existed when this was written. The only numbers in it are sample counts,
calendar estimates and the constants inherited from completed, published runs.
**Sits under:** [M3_PROTOCOL.md](./M3_PROTOCOL.md) §9.3 (why the folds exist), §9.4 (the ranking
axis this protocol is the first to use), §8.3 (the champion–challenger rule a fold family must
satisfy). **Owner of the plumbing:** [RETRAIN_PLAN.md](./RETRAIN_PLAN.md) §2–§3.

**The rule, identical to M3_PROTOCOL §0: this file is not edited after the first fold is
launched.** A better fold shape, a better statistic or a different k is a proposal for a future
pre-registration, never a re-scoring of these runs.

⚠️ **Three edits have been made since a fold was first launched, and all three are recorded here
rather than made quietly. All three are to §5, which is an operating instruction; nothing that
decides anything has moved.** The fold design (§1), what is scored (§2), the five criteria (§3), the
confirmatory status of each fold (§4) and the twelve-pair universe (§6) are untouched, and **no
fold number has ever been read** — the registry has been empty at every point below.

1. **2026-09-05, the recipe.** §5 was rewritten and §6.1 added, because the 2026-09-04 launch
   attempt was void (it trained the wrong recipe — §6.1) and §5's command was the cause. §5 was
   brought into line with the recipe §1 already specified.
2. **2026-09-05, the eval window.** §5.1 gained a **sixth** check, because the four runs it
   already passed were scored on the wrong window (§6.1) — `eval_m2.py` took the newest
   `VAL_FRACTION` of history regardless of the fold, and §5.1's five checks all read the training
   `Split` line, so none of them looked at the eval. The sixth check reads the eval block.
3. **2026-09-09, a path only.** `docs/RULES_REVIEW.md` in §5's recipe comment became
   `docs/archive/RULES_REVIEW.md`, because that file was archived on 2026-09-09 once its §6.1
   and §6.2 were both complete (its own §6.3 item 6 asked for the move). **No value, knob,
   criterion or number changed.** This entry exists only so that no edit to this file is silent.
   Unlike the first two it was made *after* all twelve runs were banked and scored, which is why
   it is confined to a file path.

---

## §0 — In plain language

**What a fold is.** Today's model was trained on everything up to 2025-12-10 and judged on the
nine months after. A *fold* is the same recipe trained with the cut-off moved back — to mid-2025,
to early 2025, and so on — and judged on the months right after *its* cut-off, which that model
never saw. Each fold hands the trading rule a fresh stretch of out-of-sample predictions on a
period **no policy search has ever looked at**, because every M3 number so far was measured on
2025-12 → 2026-09 only.

**Why it matters.** The binding limit on this whole project is ~220 independent trading days
(M3_PROTOCOL §2). Folds do not manufacture new market history, but they let the rule be scored on
years of it instead of nine months, which roughly triples the independent days and halves the
error bars. That is what makes three things decidable that are not decidable today: whether a
fresher model is better, whether any parked idea (served coverage, a learned or RL policy, a book
observable) is real, and how long a dry spell is "too long" (the retrain trigger).

**What it costs.** One training run per fold per seed, strictly serial on the GCP box: 4 folds ×
3 seeds ≈ 12 runs ≈ 40–55 hours of wall clock, spread over as many sessions as needed.

---

## §1 — THE FOLD DESIGN

**The recipe is the incumbent's, unchanged:** 5m bars, `seq 384`, horizons 60/240/1440, primary
240, the twelve collected pairs, every knob at the banked default. **One thing changes per fold:
where the split falls.** Two split parameters are fixed here and are not searched:

| parameter | value | why |
|---|---|---|
| `VAL_FRACTION` | **0.125** of time-ordered samples | ≈ 160 days at today's 12-pair density; long enough for the two calendar halves §3 needs, short enough for four non-overlapping folds |
| `TRAIN_FRACTION` | **0.5** of samples, **rolling fixed-width** | every fold trains on the same number of samples, so boundary age is the only thing that moves. Anchored folds (train on all earlier data) would mix boundary age with training-set size — the confound RETRAIN_PLAN §7 B named and that this design removes. Decided 2026-09-04 |
| `VAL_OFFSET` | 0.000 / 0.125 / 0.250 / 0.375 | four non-overlapping val windows; the oldest fold's train window ends exactly at the start of history (0.375 + 0.125 + 0.5 = 1.0) |

**The folds**, with calendar spans *estimated* from the T1 run's split line (train 3.68M samples
over 2022-08-19 → 2025-12-02; val 0.92M over 267 days). ⚠️ The estimate is approximate because
sample density rises as pairs were listed; **the actual boundaries are read from each run's own
`Split walkforward_window | … | train [a → b] | val [c → d]` line and recorded in §6, never from
this table.**

| fold | `VAL_OFFSET` | val window (est.) | train window (est.) | note |
|---|---|---|---|---|
| F0 | 0.000 | ~2026-03 → 2026-09 | ~2023-12 → 2026-03 | overlaps the published split's second half; **not** untouched — reported, never used for confirmation (§4) |
| F1 | 0.125 | ~2025-10 → 2026-03 | ~2023-06 → 2025-10 | straddles the current train boundary; its val is partly inside today's model's training data but **outside this fold model's** |
| F2 | 0.250 | ~2025-04 → 2025-10 | ~2022-12 → 2025-04 | untouched by every M3 search |
| F3 | 0.375 | ~2024-11 → 2025-04 | 2022-08 → 2024-11 | untouched; fewest pairs (HYPE/WLD/ZEC/1000PEPE are late listings and may be absent) |

**Seeds.** Three per fold (`SEED=1,2,3`), so every fold statistic is a family statistic
(M3_PROTOCOL §8.3: a single-seed win is not a win). **12 runs.**

**Constants per fold (C4).** Each fold checkpoint's coverage cut and regime ladder are derived
from **its own** val window by `backtest.coverage_threshold` and the bar-quintile rule, exactly as
for the served checkpoint. Nothing is inherited from the incumbent.

### 1.1 What this design does not separate, stated now

* A fold model differs from the incumbent in **training-set size** (0.5 of samples versus 0.8)
  as well as in boundary. F0 is the control for that: same era as the published split, smaller
  train window. If F0's family is far below the incumbent on the same rows, the fixed width is
  costing accuracy and §5's freshness reading is confounded; that comparison is reported first.
* Older folds see fewer pairs. Every per-fold table therefore reports its pair count, and the
  pooled statistics are also given restricted to the pairs present in all four folds.

---

## §2 — WHAT IS SCORED

The **incumbent policy**, `cov0.02_hold240_rqnone_mcnone_SIZED` (M3_PROTOCOL §9.2), with each
fold's own cut and ladder — the rule as served. Alongside it, **reported and never selected on**,
the flat-size anchor `cov0.02_hold240_rqnone_mcnone`, so the ladder's contribution is visible
per fold as it was in M3_3_RESULTS §D2.

**No grid.** This protocol scores one rule to measure the evidence; it searches nothing. A
search over folds is a future pre-registration.

**Harness.** `ml/train/m3/` scores fold dumps under a new era, `M3_ERA=walkforward`, whose
population is the twelve `(fold, seed)` dumps and whose *window* is the fold (`w := F0..F3`) in
place of `dumps.WINDOWS`. `m3 validate` is extended with a third test — each fold dump reproduces
its own trainer log's `Fixed-coverage P&L` 240m table digit-exact — and **must pass before any
fold number is read** (C3). This harness change is code that exists before the first fold
finishes training, and is committed as such.

---

## §3 — THE DECISION RULE, UNDER M3_PROTOCOL §9.4

Reported for the family (three seeds pooled, seed as a key) on the **untouched folds F2 + F3**
pooled, and separately per fold:

| # | criterion | role |
|---|---|---|
| W1 | day-clustered 95% **lower bound** of pooled net at taker on F2 + F3 | **the ranking statistic** (§9.4) |
| W2 | each of F2, F3 individually: clustered **upper** bound of net at taker > 0 | **veto** — a fold that is significantly negative fails the rule; a merely negative point estimate does not |
| W3 | every fold holds ≥ 100 pooled trades **and** ≥ 40 exit-day clusters | eligibility, fixed from counts before P&L is read (the P4 rule, restated in clusters) |
| W4 | all three seeds pooled-positive at taker on F2 + F3 | P5, unchanged |
| W5 | trade rate ≥ 0.5 / day / seed on every fold | P6, unchanged |

**Readings, fixed now:**

* **W1 > 0 with W2–W5 holding** → the rule is confirmed out of sample on untouched history. This
  is the first result in the project that would be evidence rather than absence-of-refutation,
  and it is the precondition for any exploratory finding to be confirmed on the same folds.
* **W1 ≤ 0 with W2–W5 holding** → not decidable at four folds; the interval is reported and the
  next step is more folds (a fifth and sixth at 0.5/0.625 need `TRAIN_FRACTION` < 0.5 and are a
  new registration), not a wider rule.
* **Any W2 veto** → the rule fails on that era. That is a finding about the rule, recorded as one;
  it is not grounds to drop the fold.
* **F0 or F1 numbers never enter a promotion or confirmation argument.** They are reported for
  the §1.1 control and for continuity with the published split.

**Tier 2 for the folds:** W1 *is* Tier 2's statistic used as an axis. Whether it clears zero is
the headline, and §9.4 says in advance that it may not.

---

## §4 — WHAT THE FOLDS ARE THEN USED FOR

Once §3 has reported, in this order and each as its own short registration written before its
numbers are read:

1. **Freshness** (RETRAIN_PLAN §6's redesign): each fold's val window scored by *that* fold's
   model against the same rows scored by the *previous* fold's model (older boundary, same
   calendar). Paired by day-cluster. The freshness effect is the family-median difference with
   its clustered interval; the minimum detectable effect is printed with it and the reading is
   `NOT DECIDABLE` if it exceeds the incumbent's pooled edge.
2. **The retrain trigger's N** (M3_PROTOCOL §9.1 Q3): the distribution of dry spells of each
   fold's own cut across all folds and seeds. N is restated as the 95th percentile of that
   distribution, replacing the 65-day estimate from one split.
3. **Confirmation of parked findings** (M3_PROTOCOL §9.3): served coverage at twelve pairs, the
   hour-of-day and market-neutral probes, a learned or sequential (RL) policy under
   M3_3_PROTOCOL's leave-one-out shape with folds as the units. Each needs its own registration
   naming which folds it may read, and none may read F2/F3 for exploration first.

---

## §5 — THE RUN QUEUE

⚠️ **Strictly serial — one `gcp_train.sh` at a time.** Launch the next only after
`./scripts/gcp_status.sh` reports the previous DONE. ⚠️ **Delete the dump cache first** if it is
older than the candle repair (`rm -f /var/tmp/fluxtrader_dump_cache.sql.gz` on the VM); every fold
must be trained on repaired candles — the `cache miss` line in the launcher log confirms it.

🔴 **The command states the WHOLE recipe, every time.** This is not verbosity. `scripts/gcp_env`
is machine-local and gitignored and still holds the M2-era defaults (8 pairs, 1m candles, seq 128,
horizons 5/30/60, primary 30m), so a command that sets only the split variables inherits a recipe
nobody chose. That is exactly what voided the first fold attempt on 2026-09-04 — see §6.1. The
lines below carry §1's recipe explicitly; **`VAL_OFFSET` and `SEED` are the only parts that vary
between the twelve runs.**

```sh
# ---- the recipe, identical in all twelve runs (docs/archive/RULES_REVIEW.md §6.2, §1 above) ----
export FEATURE_GROUPS=legacy CANDLE_INTERVAL=5m PAIR_EMBED_DIM=8 EARLY_STOP_PATIENCE=20
export TRAIN_HORIZONS=60,240,1440 TRAIN_PRIMARY=240
export TRAIN_PAIRS=BTCUSDT,ETHUSDT,SOLUSDT,DOGEUSDT,WLDUSDT,HYPEUSDT,ZECUSDT,1000PEPEUSDT,ADAUSDT,AVAXUSDT,LINKUSDT,XRPUSDT
export VAL_FRACTION=0.125 TRAIN_FRACTION=0.5

# ---- F2 (untouched, run first) — three seeds, strictly serial ----
VAL_OFFSET=0.250 SEED=1 ./scripts/gcp_train.sh --gpu 60 384
./scripts/gcp_status.sh && ./scripts/gcp_logs.sh <run_id> > logs/WF-F2-s1.log
VAL_OFFSET=0.250 SEED=2 ./scripts/gcp_train.sh --gpu 60 384
./scripts/gcp_status.sh && ./scripts/gcp_logs.sh <run_id> > logs/WF-F2-s2.log
VAL_OFFSET=0.250 SEED=3 ./scripts/gcp_train.sh --gpu 60 384
./scripts/gcp_status.sh && ./scripts/gcp_logs.sh <run_id> > logs/WF-F2-s3.log
# F3, F1, F0: the same three lines with VAL_OFFSET=0.375, 0.125, 0.000
#   -> logs/WF-F3-s{1,2,3}.log, logs/WF-F1-s{1,2,3}.log, logs/WF-F0-s{1,2,3}.log
```

**Recommended order: F2 first, then F3, then F1, then F0.** F2 and F3 are the folds §3 decides
on; if the budget is interrupted, the untouched evidence exists before the control does.

`gcp_train.sh` refuses to launch a run that moves the split (`VAL_OFFSET` / `TRAIN_FRACTION` set)
unless every recipe knob matches the incumbent, and it refuses any *extra* forwarded knob
(`HIDDEN_SIZE`, `LR`, `FEE_RATE_BPS`, …) that would make the fold non-comparable. It prints
`recipe: incumbent (T1) exactly …` when the command is right — **that line is the go/no-go before
the VM is created**, and it costs nothing to read. A fold that deliberately departs from the
recipe needs a fresh pre-registration (M3_PROTOCOL §0) and then `ALLOW_RECIPE_DRIFT=1`.

### 5.1 Verify every run from its own log BEFORE recording it

🔴 All five must be true. A run failing any of them is **void**: do not record it, and do not
promote its checkpoint (every training run overwrites `checkpoints/latest.pt`, so after a void
run `gcp_promote.sh --checkpoint latest` would ship the wrong model — promote by explicit run id).

| # | log line | required value |
|---|---|---|
| 1 | `Split walkforward_window \| val_frac=… val_offset=… train_frac=…` | `0.125` / the fold's offset / `0.5`. **`Split global_time` means the fold variables never arrived — void.** |
| 2 | `=== resolved knobs: …` | `SEQ_LEN=384 HORIZONS=60,240,1440 PRIMARY=240`, and `PAIRS_FLAG` listing **twelve** pairs |
| 3 | `knob CANDLE_INTERVAL=…` | `5m` — its absence means 1m, a different model on ~5× the samples |
| 4 | `knob FEATURE_GROUPS=` / `knob PAIR_EMBED_DIM=` / `knob EARLY_STOP_PATIENCE=` | `legacy` / `8` / `20` |
| 5 | `Training pairs: [...]` | the twelve, not `dumps.BASE8` |
| 6 | `Val samples=… \| [c → d]`, in the **eval** block below `Checkpoint primary=…` | **the same span as check 1's `val [c → d]`.** These are two different code paths — the trainer splits, then `eval_m2.py` splits again — and until 2026-09-05 the second ignored the fold entirely and always scored the newest `VAL_FRACTION` of history. A fold scored there is still out-of-sample, so nothing else in the log looks wrong; this line is the only place the defect is visible |

The checkpoint's `meta` also carries `val_offset`, `train_fraction`, `run_id` and the four
boundary timestamps, so a fold can be verified after the fact as well.

**Bring back per run:** the `Split` line; the `resolved knobs` line; the `Fixed-coverage P&L`
table for the **240m** head; the `SERVED GATE (C13)` line; the run id; and the
`eval_preds_<run>.parquet` fetched into `ml/train/output/eval_dumps/`. Then, once all twelve
exist:

```sh
M3_ERA=walkforward ./scripts/m3.sh -m m3 validate     # C3, the third test must PASS
M3_ERA=walkforward ./scripts/m3.sh -m m3 folds        # §3, all five criteria, per fold and pooled
```

---

## §6 — THE RECORD (filled in as folds complete; nothing above this line changes)

**The harness §2 requires exists and is committed (2026-09-04), before the first fold was
launched:** `ml/train/m3/walkforward.py` (the five criteria), the `walkforward` era in
`dumps.py`, `m3 folds` in the CLI, and validate's **TEST 3**. Both entry points run today
against an empty registry and say so:

```sh
M3_ERA=walkforward ./scripts/m3.sh -m m3 validate   # C3 — must pass before any fold is read
M3_ERA=walkforward ./scripts/m3.sh -m m3 folds      # §3; refuses a verdict until all twelve exist
```

**To record a finished run, three places, from that run's own log — never from §1's estimates:**

1. `dumps.WALKFORWARD_RUNS["F2s1"] = "<run_id>"`, and `dumps.WALKFORWARD_SPLITS["F2"]` from the
   `Split walkforward_window …` line's `val [c → d]`;
2. `validate.PUBLISHED_FIXED_COV_WALKFORWARD["F2s1"]` — the **Horizon 240m** `Fixed-coverage P&L`
   block, as `{0.01: (trades, gross_bps, win), …}`;
3. the row in the table below.

A run whose split line reads `global_time` did not receive the fold variables and is **void** —
do not record it. `m3 folds` prints every criterion against a partial registry so the queue can be
steered, but marks the whole block **PROVISIONAL** and produces no verdict until all twelve exist.

✅ **§2 left the pair universe unspecified; it is pinned here on 2026-09-04, before any fold was
trained: §3 is decided on TWELVE** — every pair present in each fold's own dump, the universe
actually served since 2026-08-29. `--universe 8` restricts to `dumps.BASE8` and is a diagnostic.

🔴 **The cost of that choice, and what it obliges every reading to do.** HYPE, WLD, ZEC and
1000PEPE are late listings, so older folds hold fewer pairs and a pooled number across the four
mixes universes — part of any fold-to-fold difference is the pair list moving, not the market.
§1.1 already required the pair count on every table and the pooled statistic restricted to the
pairs present in all four folds; under twelve that restricted table is **not optional garnish, it
is the control**, and it is read before any fold-to-fold difference is interpreted.


### 6.0 Notes carried with the recorded runs (observations, not decisions)

Recorded 2026-09-06 when F2 s1 and s2 were entered in the table below. None of these change
anything §1–§5 fixed; they exist so that whoever reads §3's verdict knows what was visible at
the time the runs were banked.

* **The val window drifts by hours between seeds of one fold.** F2 s1's val starts 2025-04-15
  14:05, s2's 21:30 — 7h25m later, same length. §6.1 already named the cause: the training dump
  grows between runs, so the same `val_offset` maps to a slightly later window. It is drift in the
  data, not a mis-recorded run. `dumps.WALKFORWARD_SPLITS["F2"]` holds the **first seed's** span,
  as the registry's own rule says; nothing that decides §3 reads it (`walkforward.fold_table`
  groups trades by seed → fold, never by the window tag).
* **F2's model is close to long-only on this window.** At the served gate s1 places 741 long
  trades against 7 short, s2 834 against 7; at fixed-cov 0.05 the up/down split is 26,102/2,887
  and 27,526/1,473. F2's val is 2025-04 → 2025-10, a rising market. So F2's per-fold P&L cannot
  distinguish "the rule has an edge" from "the rule was long in an up-market" on its own — which
  is exactly why §3 decides on **F2 + F3 pooled** and vetoes per fold. Read F3 (2024-11 → 2025-04)
  with this in mind; it is the fold that carries the different market.
* **Seed 1's checkpoint is epoch 1.** `epoch LB series @cov0.05: n=21 … selected=epoch 1
  (lb=0.5866)`; s2 selected epoch 11 of 31. Early selection is normal for the fold recipe (half
  the training samples, `EARLY_STOP_PATIENCE=20`) and the void 2026-09-05 F2 s3 run selected epoch
  1 too. It is recorded because a one-epoch checkpoint is worth knowing about when the fold's
  numbers are read, not because any rule bars it.
* **The two seeds ran different commits** (`30b2dae` and `a3657c7`). The diff between them is
  `config/runtime.exs` and `docker-compose.yml` only — the Elixir app's log rotation. No file under
  `ml/` changed, so both seeds trained and were scored by identical code.

### 6.1 Void runs — attempted, thrown away, not part of any statistic

| when | run id | intended | why void |
|---|---|---|---|
| 2026-09-04 | `20260904T172905Z` | F2 seed 1 | Trained the **M2-era defaults**, not the incumbent recipe: 8 pairs, 1m candles, `seq 128`, horizons `5,30,60`, primary 30m, `EARLY_STOP_PATIENCE` 10, `FEATURE_GROUPS`/`PAIR_EMBED_DIM` unset. The fold variables *did* arrive (`Split walkforward_window … val_offset=0.25`); only the recipe was wrong. Cause: §5's command set the split variables and let every other knob fall back to the gitignored `scripts/gcp_env`. Log kept at `logs/archive/VOID-WF-F2-s1-20260904T172905Z.log`. |
| 2026-09-05 | `20260904T213815Z` | F2 seed 1 | **Scored on the wrong window.** Training was correct — all five §5.1 checks pass, `Split walkforward_window … val_offset=0.25 train_frac=0.5`, val `[2025-04-15 00:50 → 2025-10-03 14:05]`, twelve pairs, 5m, repaired candles — but the eval block reports `Val samples=579424 \| [2026-03-20 05:50 → 2026-09-03 21:35]`: the newest 12.5% of history, i.e. **F0's window**, not F2's. Cause: `eval_m2.py` split with `time_split_indices(times, VAL_FRACTION)` and never read `val_offset` / `train_fraction`, and `gcp_train.sh` passes eval no split flags. Everything downstream of the eval is therefore on the wrong rows — the `SERVED GATE (C13)` cut (the C4 constants), the `Fixed-coverage P&L` tables, and `eval_preds.parquet`. Log kept at `logs/archive/VOID-WF-F2-s1-20260904T213815Z.log` |
| 2026-09-05 | `20260905T063602Z` | F2 seed 2 | Same defect. Eval window `[2026-03-20 13:50 → 2026-09-04 06:40]` against a fold val of `[2025-04-15 07:00 → 2025-10-03 20:55]`. Log kept at `logs/archive/VOID-WF-F2-s2-20260905T063602Z.log` |
| 2026-09-05 | `20260905T101852Z` | F2 seed 3 | Same defect. Eval window `[2026-03-20 17:00 → 2026-09-04 10:20]` against a fold val of `[2025-04-15 09:30 → 2025-10-03 23:40]`. Log kept at `logs/archive/VOID-WF-F2-s3-20260905T101852Z.log` |
| 2026-09-05 | `20260905T132644Z` | F3 seed 1 | Same defect. Eval window `[2026-03-20 19:45 → 2026-09-04 13:30]` against a fold val of `[2024-10-14 11:55 → 2025-04-15 11:40]`. Log kept at `logs/archive/VOID-WF-F3-s1-20260905T132644Z.log` |

Nothing was written into `dumps.WALKFORWARD_RUNS`, `validate.PUBLISHED_FIXED_COV_WALKFORWARD` or
the table below, so the registry never saw it. Two consequences were handled: §5 now states the
full recipe and lists the five lines that must be checked before a run is recorded, and
`gcp_train.sh` refuses a split-moving run whose recipe is not the incumbent's. Note also that the
void run overwrote `checkpoints/latest.pt` in the bucket, as every training run does — **promote
by explicit run id, never `--checkpoint latest`, until a valid run has replaced it.**

**On the second defect (the four 2026-09-05 runs).** It was not leakage: each fold's eval window
sits entirely after that fold's train end, so the predictions are honest out-of-sample. It voids
the runs because it voids the *design* — all four folds were scored on the **same calendar rows**,
so F2-versus-F3 is no longer a fold comparison and pooling F2+F3 for **W1** would pool the same
days twice. The four checkpoints were trained correctly and could have been re-scored eval-only
(`EVAL_ONLY_CKPT`, no retrain); the decision on 2026-09-05 was to **void and retrain** instead, so
that no fold in the record has a history of being measured twice.

Three consequences were handled. `eval_m2.py` now takes the val window from the **checkpoint's own
meta** (`split_from_meta`, selecting by the recorded `val_start` / `val_end` timestamps rather than
re-deriving the fraction, because the dump grows between runs and the same `val_offset` maps to a
window shifted by hours — the three F2 seeds' split lines already differed by ~9h); the fold
identity joined `_member_fingerprint`, so an ensemble of two different folds is refused instead of
being scored on member 0's window; and §5.1 gained check 6. Nothing was written into
`dumps.WALKFORWARD_RUNS`, `validate.PUBLISHED_FIXED_COV_WALKFORWARD` or the table below, and the
four dumps were never fetched into `ml/train/output/eval_dumps/`.

Left unfixed this would have surfaced only after all twelve runs: `WALKFORWARD_SPLITS` clips each
dump to its fold's val span, these dumps hold **zero** rows there, and every fold would have failed
**W3** with 0 trades — ~50 GPU-hours later.

| fold | seed | run id | split line (train → / val →) | pairs | status |
|---|---|---|---|---|---|
| F2 | 1 | `20260905T164940Z` | train [2023-03-31 16:30 → 2025-04-15 14:00] / val [2025-04-15 14:05 → 2025-10-04 04:35] | 12 | ✅ all six §5.1 checks pass; recorded |
| F2 | 2 | `20260906T034840Z` | train [2023-03-31 18:20 → 2025-04-15 21:30] / val [2025-04-15 21:30 → 2025-10-04 12:45] | 12 | ✅ all six §5.1 checks pass; recorded |
| F2 | 3 | `20260906T151425Z` | train [2023-03-31 20:15 → 2025-04-16 05:15] / val [2025-04-16 05:15 → 2025-10-04 21:20] | 12 | ✅ all six §5.1 checks pass; recorded |
| F3 | 1 | `20260907T004430Z` | train [2022-08-19 21:45 → 2024-10-15 07:10] / val [2024-10-15 07:10 → 2025-04-16 11:45] | 11 | ✅ all six §5.1 checks pass; recorded |
| F3 | 2 | `20260907T045358Z` | train [2022-08-19 21:45 → 2024-10-15 09:25] / val [2024-10-15 09:25 → 2025-04-16 14:35] | 11 | ✅ all six §5.1 checks pass; recorded |
| F3 | 3 | `20260907T075701Z` | train [2022-08-19 21:45 → 2024-10-15 11:10] / val [2024-10-15 11:10 → 2025-04-16 16:40] | 11 | ✅ all six §5.1 checks pass; recorded |
| F1 | 1 | `20260907T123158Z` | train [2023-10-15 01:20 → 2025-10-05 13:20] / val [2025-10-05 13:20 → 2026-03-22 13:00] | 12 | ✅ all six §5.1 checks pass; recorded |
| F1 | 2 | `20260907T145404Z` | train [2023-10-15 02:00 → 2025-10-05 15:15] / val [2025-10-05 15:15 → 2026-03-22 15:15] | 12 | ✅ all six §5.1 checks pass; recorded |
| F1 | 3 | `20260907T175833Z` | train [2023-10-15 02:45 → 2025-10-05 17:25] / val [2025-10-05 17:25 → 2026-03-22 17:45] | 12 | ✅ all six §5.1 checks pass; recorded |
| F0 | 1 | `20260908T045913Z` | train [2024-04-15 14:15 → 2026-03-23 03:25] / val [2026-03-23 03:25 → 2026-09-07 05:05] | 12 | ✅ all six §5.1 checks pass; recorded |
| F0 | 2 | `20260908T085950Z` | train [2024-04-15 15:50 → 2026-03-23 06:50] / val [2026-03-23 06:50 → 2026-09-07 09:00] | 12 | ✅ all six §5.1 checks pass; recorded |
| F0 | 3 | `20260908T141818Z` | train [2024-04-15 18:00 → 2026-03-23 11:30] / val [2026-03-23 11:30 → 2026-09-07 14:20] | 12 | ✅ all six §5.1 checks pass; recorded |

---

## §7 — THE RESULT (recorded 2026-09-09, after all twelve runs passed §5.1 and C3)

### 7.0 In plain language

**The trading rule held up on history it had never been tested on.** Four models were
retrained with the cut-off moved back in time, and the same rule was run on the months
right after each cut-off. On the two folds no policy search has ever looked at, the rule
made **+33.2 basis points per trade after costs** — a basis point is 0.01%, so that is
about **0.33% of the traded amount per round trip, net of the 14 bps taker fee-plus-slippage
assumption**. On a $1,000 position that is roughly **$3.30 a trade**, at about **4 trades a
day per model**.

**The number that decides is the lower end of the error bar, not the average**, because with
285 independent trading days the average alone could be luck. That lower bound is **+9.3 bps**
— still comfortably above zero. That is what "CONFIRMED" means here: **this is the first
result in the project that is positive evidence, rather than merely the absence of a
refutation.**

**Bottom line: the edge is real and now demonstrated out of sample — but this does not by
itself say "go trade real money."** Two things are unchanged by it. The fold models are
*handicapped* copies of the served model (see §7.2), so this measures the rule, not the
incumbent checkpoint; and nothing here touches the open real-money blockers, which are
about execution and operations, not about whether the signal exists.

### 7.1 §3's five criteria — the verdict

Command: `M3_ERA=walkforward ./scripts/m3.sh -m m3 folds`. Twelve pairs, taker 14 bps round
trip, day-clustered throughout.

| # | criterion | result |
|---|---|---|
| **W1** | pooled net at taker on F2+F3, clustered 95% **lower** bound | **+33.23 bps, CI [+9.28, +57.17]** — LB **+9.28 > 0** ✅ |
| **W2** | each decision fold's clustered **upper** bound > 0 | F2 +39.89 (hi +73.92) ✅ · F3 +25.26 (hi +58.74) ✅ |
| **W3** | ≥ 100 trades and ≥ 40 exit-day clusters per fold | F2 2318/144 · F3 1940/142 · F1 1406/93 · F0 2009/166 ✅ |
| **W4** | all three seeds pooled-positive on the decision folds | s1 +44.87 · s2 +29.78 · s3 +24.36 ✅ |
| **W5** | trade rate ≥ 0.5/day/seed on every fold | 4.48 · 3.53 · 2.79 · 3.98 ✅ |

**Verdict: CONFIRMED — W1 > 0 with W2–W5 holding.** Pooled n = 4,258 trades in 285
day-clusters. Under §3's readings this is the precondition for confirming any parked
finding (§4.3) on these folds.

### 7.2 🔴 §1.1's control fires — read this before quoting any fold number

**F0, the control, comes in at −0.66 net bps** (gross +15.51), against the incumbent's
+13.82 net pooled on the same era. F0 is the same calendar window as the published split
and differs from the incumbent only in training-set size (`TRAIN_FRACTION` 0.5 versus 0.8).
§1.1 pre-registered exactly this comparison and what it would mean: **the fixed-width train
window is costing real accuracy — on the order of 14 bps.**

Two consequences, and they point in opposite directions:

* **It makes W1 conservative, not suspect.** The confirmation was obtained with models
  handicapped by roughly half the training data. A fold family that clears zero *despite*
  that handicap is stronger evidence for the rule than the same result from full-size
  models would have been. The verdict stands as §3 wrote it.
* **It confounds the freshness reading (§4.1), as §1.1 warned.** Fold-to-fold differences
  now mix boundary age with a known ~14 bps training-size penalty. §4.1 must therefore be
  registered with that penalty as an explicit term, or on same-size models. **Do not read
  §4.1 off this table.**

Also as §1.1 required: **F3 holds 11 pairs, not 12** (HYPE is a late listing). The restricted
11-pair table is printed by `m3 folds` and is the control for any fold-to-fold comparison.
On it, F2's own CI is [−1.7, +69.1] — F2 alone is not significant at 11 pairs, which is why
§3 pools F2+F3 rather than vetoing on a per-fold lower bound.

### 7.3 One amendment was made to the harness, after C3 first failed

**Nothing that decides anything moved; the change is to a comparison, not to a criterion.**
On the first run, C3 reported FAIL on 3 of 60 cells, all in the `win` column, all off by
~0.0005 — F1s3 @0.01, F3s2 @0.05, F3s2 @0.20. `trades` and `gross_bps` matched digit-exact
in all 60 cells, then and now.

Cause: `eval_m2.py` stores `win_rate` as `round(float(wins.mean()), 4)` (line 359) and prints
it with `%5.3f` (line 1392) — a **double rounding**. `validate.py` compared a singly-rounded
value against that doubly-rounded reference with tolerance `< 0.0005`, which is precisely the
width at which a 4dp value sitting on a 3dp half-way point crosses. All three cells are
reproduced exactly by replaying the trainer's pipeline and by no other reading:

```
F1s3 0.01: raw=0.5874587459 -> round4=0.5875 -> "%.3f"=0.588 (log 0.588); single-round=0.587
F3s2 0.05: raw=0.5575146935 -> round4=0.5575 -> "%.3f"=0.557 (log 0.557); single-round=0.558
F3s2 0.20: raw=0.5225269344 -> round4=0.5225 -> "%.3f"=0.522 (log 0.522); single-round=0.523
```

The fix replicates that pipeline rather than widening a tolerance, so a genuine
one-in-last-place disagreement still fails. It was **put to the operator as an explicit
choice before any fold number was read**, because amending an acceptance test after seeing
it fail is the move a pre-registration exists to prevent; the alternatives offered were a
widened tolerance, dropping `win` from C3, and staying blocked. C3 then passed 12 of 12 with
no mismatches, and only then was `m3 folds` run.

---

## §8 — REGISTRATION: the retrain trigger's N (§4.2)

**Written 2026-09-09, before any dry-spell number was computed.** Registered under §4, which
requires each downstream use of the folds to be pre-registered separately. This one is
eligible now because §3 returned CONFIRMED, and it is the §4 item **not** confounded by the
§7.2 training-size penalty: a dry spell is a property of *when a fold's own cut is met*, and
each fold derives its own cut on its own window (C4), so a uniformly weaker model shifts the
cut down with it rather than lengthening the gaps.

### 8.1 What is being replaced

M3_PROTOCOL §9.1 Q3 (b) fixes the retrain trigger at **N = 65 days without a served bar
meeting the cut**, estimated from a single split. §4.2 restates it from the folds.

### 8.2 The statistic, fixed before it is read

* **Population:** all twelve `(fold, seed)` dumps, at the primary 240m head, twelve pairs —
  the same population and universe §3 decided on.
* **The cut, per dump:** that dump's own `backtest.coverage_threshold(conf, 0.02)`, exactly
  as §2/C4 defines it. Nothing is inherited across folds.
* **A dry spell:** the gap, in days, between consecutive *bar timestamps* whose confidence
  meets that dump's cut, pooled over pairs — i.e. the wait between one served-eligible bar
  anywhere in the universe and the next. Measured on bar timestamps, not on trades, because
  the trigger fires on bars (`Ledger.last_cut_exceeded_at` reads `policy_bars`), and a bar can
  meet the cut while the risk manager declines the trade.
* **Edge handling:** the interval from a fold's val start to its first qualifying bar, and
  from its last qualifying bar to its val end, are **censored** and excluded — neither is a
  completed spell, and including them would bias N by the arbitrary placement of the window.
* **N := the 95th percentile** of that pooled distribution, rounded up to a whole day.
* **Reported alongside, never in place of it:** the per-fold p95, the pooled p50/p90/p99 and
  max, the count of spells, and the same table restricted to the 11 pairs present in every
  fold (§1.1's control).

### 8.3 The readings, fixed now

* The folds' N **replaces** the 65-day estimate in M3_PROTOCOL §9.1 Q3 (b) whatever it comes
  out as — that is the point of restating it on more history, and a value that happens to be
  larger is not a reason to keep 65.
* If the per-fold p95s disagree by more than 2x, N is reported as **NOT DECIDABLE** on four
  folds and 65 stands, because a trigger whose value depends on which era measured it is not
  a trigger. The spread is printed before the pooled number.
* This registration reads **all four folds**, F0 and F1 included, and that is deliberate and
  permitted: §3's last bullet bars F0/F1 from *promotion or confirmation* arguments, and N is
  neither — it is an operational constant, and excluding the two most recent eras from a
  staleness estimate would bias it toward older market conditions.

### 8.4 Command

```sh
M3_ERA=walkforward ./scripts/m3.sh -m m3 dryspells      # §8's table and N
```

### 8.5 OUTCOME (2026-09-09) — N = 65 stands; §8's statistic was the wrong one

`M3_ERA=walkforward ./scripts/m3.sh -m m3 dryspells`, run once, against §8 as registered.

| fold | spells | p95 (days) |
|---|---|---|
| F2 | 34,796 | 0.00 |
| F3 | 34,823 | 0.01 |
| F1 | 34,833 | 0.00 |
| F0 | 34,856 | 0.01 |

Pooled: 139,308 spells, p50 0.00, p90 0.00, **p95 0.01**, p99 0.20, **max 21.49 days**.
Restricted to the 11 common pairs (§1.1): p95 0.01 days.

**§8.3's spread check fired and the verdict is NOT DECIDABLE, so — as pre-registered —
M3_PROTOCOL §9.1 Q3 (b)'s N = 65 days STANDS, unchanged.** Recorded as the registration
required, whatever the reason.

🔴 **But the honest reading is that §8.2 registered the wrong statistic, and the verdict
fired on rounding noise rather than on real disagreement.** Both facts are recorded here
rather than fixed by a quiet re-run:

* The "3.00x spread" is the ratio of 0.01 to 0.00 — two values that are both essentially
  zero after rounding to two decimals. It is an artifact of the printing precision, not a
  finding that the eras disagree.
* The deeper defect is the choice of **p95**. At 2% coverage over twelve pairs a qualifying
  bar arrives roughly seventy times a day, so 95% of consecutive gaps are minutes. The p95
  of that distribution measures **signal density, not silence** — it can never speak to a
  trigger denominated in months. §8.2 fixed this choice before the data was seen, and it was
  simply a bad choice.

**What the run does legitimately establish**, because §8.2 listed the maximum among the
statistics to report alongside N: across all twelve runs, ~2 years of history and four eras,
the **longest dry spell ever observed is 21.49 days** (per-run maxima range 2.00 → 21.49).
So **N = 65 sits at roughly 3x the longest silence any fold model ever produced.** It will
essentially never false-fire — and by the same token it is a very insensitive alarm.

**Not restated here.** A sharper N needs its own pre-registration, written by someone who has
not just read the table above; proposing one in this section would be choosing a statistic
after seeing the data, which is the move §8 exists to prevent. The parked item and its
revival trigger are in [BACKLOG.md](./BACKLOG.md).

🔴 **A discrepancy that matters more than N does, found while writing this up.** M3_PROTOCOL
§9.1 Q3 (b) calibrated N = 65 as ~1.25x **51.8 days**, the longest dry spell of the cut in the
*served* checkpoint's own repaired split (24.9 and 12.7 days on seeds 1 and 3). The folds'
longest spell, across four eras and twelve models, is **21.49 days** — less than half of it.

**The measurement code is validated against those published numbers.** Running
`walkforward.dry_spells` over the three repaired-era baseline dumps reproduces
M3_PROTOCOL §9.1 Q3 (b) exactly — s1 **24.9d**, s2 **51.8d**, s3 **12.7d**, against published
24.9 / 51.8 / 12.7 — so the 21.49-day fold maximum is a correctly measured number and the gap
below is real rather than an implementation artifact.

The two are not measuring the same thing, and the difference is diagnostic rather than
contradictory. **Each fold derives its own cut on its own window (C4), so a fold's qualifying
bars are ~2% of that window throughout.** The served checkpoint's cut is derived over its
whole split, and its qualifying bars are not spread evenly across it: they concentrate early
and thin out badly toward the end. A 51.8-day silence inside the very split the cut was
derived on means **the served model was already going quiet before it was ever deployed** —
which is the same phenomenon [M3_FIDELITY_RESULTS §7](./M3_FIDELITY_RESULTS.md) then measured
live, where 11 days have passed with the cut not merely unmet but never approached. Read §7
first; it is the live half of this observation and it is the more urgent one.

---

## §9 — REGISTRATIONS: confirming the parked findings on the folds (§4.3)

**Written 2026-09-09, before any of the numbers below were computed.** §4.3 requires each
parked finding to carry its own registration naming which folds it may read. These are those
registrations. §9.1 (closed at the F0+F1 gate), §9.2 (confirmed once on F2+F3: NOT
CONFIRMED) and §9.3 were run on 2026-09-10; §9.4's eligibility gate was pinned and run the
same day (FUNDABLE — end of §9.4), and the fitting registration it licensed, §9.5, was
written, explored and **closed at its exploration gate** the same day (end of §9.5).

### 9.0 🔴 Read before running any of these

1. **They are ranked below the live tail gap.** [M3_FIDELITY_RESULTS §7](./M3_FIDELITY_RESULTS.md)
   found that the served cut is above the live maximum confidence, so the forward test takes no
   trades. Every registration below is offline work that does not fix that, and the tail gap is
   the thing standing between this project and any new independent trading day. **Do that first.**
2. **The exploration/confirmation order is not optional.** §4.3: *none may read F2/F3 for
   exploration first.* Each finding is explored on **F0 + F1** (which §3 already bars from
   promotion arguments, so nothing is spent by looking) and only then confirmed on **F2 + F3**,
   once, with the confirmation statistic fixed beforehand. A finding explored on F2/F3 has
   burned the only untouched history this project has, and there is no second copy.
3. **The §7.2 training-size penalty applies to every one of these.** Fold models are ~14 bps
   weaker than the incumbent from the fixed-width train window alone. That is fine for a
   *relative* comparison (arm A versus arm B within the same fold) and fatal for any absolute
   claim. Every registration below is therefore written as a within-fold contrast.

### 9.1 Served coverage at twelve pairs

**The question.** The served cut comes from seed 2's **eight**-pair split while **twelve** are
served (`Policy` provenance, "KNOWN GAP"). T6's count-matched twelve-pair cut is 0.01288. Does
coverage at twelve pairs beat coverage at eight, on the same bars?

* **Arms:** the incumbent spec at `coverage=0.02` derived over the fold's twelve-pair
  population, against the same spec derived over its `dumps.BASE8` population and applied to
  the twelve. One variable: the population the cut is derived on.
* **Explore on F0+F1.** Confirm on F2+F3 only if the F0+F1 contrast is positive.
* **Statistic:** the day-clustered mean difference in net bps at taker, paired by fold-seed.
  **Confirmed iff** the F2+F3 clustered 95% lower bound of the difference > 0.
* **Reported with it:** realized coverage per arm per fold, because the whole defect this
  probes is that a threshold's realized coverage moves with the universe.
* **Fixed 2026-09-10, before the first run** — the harness is `walkforward.coverage12_report`,
  run as `M3_ERA=walkforward ./scripts/m3.sh -m m3 coverage12 --stage explore|confirm`. These
  resolve what the 09-09 text left open; none was chosen with a number in view:
  * **Sign.** The difference is *twelve-derived minus eight-derived*. Positive means the cut
    derived over the population actually served beats the cut derived the way the served
    constant was — over the eight-pair population — and applied to twelve.
  * **Fee.** "At taker" is `metrics.TAKER_COST_BPS` = 14, as in W1 and every registration in
    this file. The account's taker fee was corrected to 5.0/side on 2026-09-10
    ([REAL_MONEY_TRACK §5](./REAL_MONEY_TRACK.md)) and the published constant deliberately
    kept; the same contrast at the verified 11.84 line is printed beside it for information
    and decides nothing. In a within-fold contrast the fee enters only through the two arms'
    mean size, so it cannot move the sign.
  * **"Positive" for the explore gate** = the pooled F0+F1 point estimate of the difference
    > 0. Not its lower bound: §9.0 says looking at F0+F1 spends nothing, and a lower-bound
    gate on the exploration folds would make the confirmation redundant.
  * **The regime ladder is held fixed.** Both arms use the fold-seed's own bar-quintile edges
    over its full dump, so the population the cut is derived on is the only variable. The
    eight-derived arm is run through `backtest.run`'s fixed-threshold path
    (`score_col="conf", score_min=<cut>`); the harness checks on every fold-seed that this
    path reproduces the derived path exactly at the same cut, so the two arms differ in the
    cut and in nothing else.
  * **Realized coverage** = share of the fold-seed's *twelve-pair* 240m bars at or above the
    arm's cut. Also reported: the eight-derived cut's realized coverage on the four added
    pairs alone, because that is where an eight-pair cut mis-sizes.
  * **F3 holds 11 pairs and 7 of `dumps.BASE8`** (HYPE is a late listing); its "eight" arm is
    derived over the seven present. F0–F2 hold all eight.
  * **Order.** `--stage explore` reads F0+F1 only. `--stage confirm` reads F2+F3, refuses
    without `--exploration-recorded`, and is run **once**, after the explore table has been
    written into this section.

**EXPLORATION (F0+F1), run 2026-09-10 — NOT POSITIVE; F2/F3 not read; §9.1 closes here.**
Log: `logs/coverage12_explore_20260910.log`. The self-check passed on all six fold-seeds
(the fixed-threshold path reproduces the derived path exactly at the same cut).

| unit | trades A (12-derived) | net A | trades B (8-derived) | net B | diff A − B | clusters | 95% CI of diff |
|---|---|---|---|---|---|---|---|
| F0s1 | 562 | −1.81 | 556 | −2.90 | +1.09 | 107 | [−1.11, +3.28] |
| F0s2 | 825 | +3.36 | 821 | +3.48 | −0.12 | 159 | [−0.86, +0.61] |
| F0s3 | 622 | −4.96 | 610 | −5.17 | +0.21 | 145 | [−1.72, +2.13] |
| F1s1 | 455 | +35.20 | 433 | +41.80 | −6.60 | 58 | [−16.97, +3.77] |
| F1s2 | 477 | +80.88 | 432 | +77.64 | +3.24 | 69 | [−16.78, +23.26] |
| F1s3 | 474 | +66.36 | 440 | +127.49 | −61.12 | 78 | [−176.40, +54.16] |
| F0 pooled | 2,009 | −0.66 | 1,987 | −0.96 | +0.29 | 166 | [−0.67, +1.26] |
| F1 pooled | 1,406 | +61.20 | 1,305 | +82.55 | −21.35 | 94 | [−59.87, +17.17] |
| **F0+F1 pooled** | 3,415 | +24.81 | 3,292 | +32.15 | **−7.34** | 260 | [−21.85, +7.17] |

At the verified 11.84 line the pooled difference is −7.34 [−21.84, +7.17] — identical to two
decimals, as the fee bullet above predicted.

Realized coverage, the column the registration asked for: the eight-derived cut is **tighter**
on every fold-seed (cut B ≥ cut A), so on the twelve it realizes 1.77–1.99% instead of 2.00%,
and on the four added pairs alone 1.30–1.97%. The served "KNOWN GAP" is therefore an
under-trading of the added pairs by at most 0.7 percentage points of coverage, not a
mis-sizing of the whole book.

**Reading, with the same scrutiny a positive result would get.** The pooled point estimate is
negative, so the explore gate is not met and the confirmation is not run — that is the whole
of what §9.1 decides. It is *not* evidence that the twelve-derived cut is worse: the interval
is wide and includes zero, and the point estimate is carried by F1s3, where the ~34 marginal
trades that arm A adds happen to be very bad (net +66 against +127 on a base of 440). F0, the
fold with the tightest intervals, is +0.29 [−0.67, +1.26] — nil. What the table does say is
directionally consistent with T6: since B ⊂ A on every fold-seed, the difference *is* the
marginal trades a looser cut admits, and on these folds they earn nothing. Consequence for the
parked "Re-pre-register the served coverage" item: re-deriving the served cut over twelve is
not a lever worth a registration; the lever T6 pointed at — the cut *level* — is untouched by
this test and stays parked on its own terms.

### 9.2 The hour-of-day probe

**The question.** Does restricting entries by UTC hour improve net bps, or is the hour effect
seen on the published split an artifact of it?

* **Arms:** the incumbent unrestricted, against the incumbent restricted to the hour set
  chosen **on F0+F1 alone**. The hour set is chosen once, written into this section before
  F2/F3 is touched, and never revised.
* **Statistic:** as §9.1. **Confirmed iff** the F2+F3 clustered 95% lower bound of the
  difference > 0 **and** the chosen hour set retains ≥ 60% of trades — a filter that confirms
  by discarding most of the sample is a coverage change wearing a costume.
* 🔴 **The hour set MUST be recorded here before F2/F3 is read.** Chosen set: *(see
  "Exploration" below once run).*
* **Fixed 2026-09-10, before the first run** — harness `walkforward.hourofday_report`, run as
  `M3_ERA=walkforward ./scripts/m3.sh -m m3 hourofday --stage explore` and then
  `--stage confirm --exploration-recorded --hours <set>`, the set transcribed from this section:
  * **There is no published-split hour effect to confirm.** The probe was filed in
    CANDLE_POLL_DEFECT §(exploratory lane) and archive/RULES_REVIEW notes the lane was never
    used; §9.2's "hour effect seen on the published split" does not exist in the record. So
    F0+F1 is the first look, and the choice rule below is the whole of the exploration.
  * **The hour** of a trade is the UTC hour of its entry bar's timestamp (`entry_ts`).
  * **The choice rule, mechanical.** Run the incumbent unrestricted on F0+F1 (six seeds
    pooled). Rank the 24 UTC hours by mean net bps at taker of the trades entered in that
    hour. Take hours in descending order until the cumulative share of F0+F1 unrestricted
    trades reaches ≥ 60%. That set, and no other, is the hour set. No contiguity is imposed
    and no hour is hand-added or hand-removed.
  * **The restricted arm** keeps the incumbent's cut — derived over the fold-seed's full
    population exactly as `m3 folds` — and drops selected bars whose hour is outside the
    set *before* the serial-per-pair simulation, so a freed pair may take a later bar. It is
    re-simulated, not sub-sampled: this is what a served hour filter would do.
  * **Sign.** diff = restricted − unrestricted. Positive means the filter helps.
  * **Retention** = restricted-arm trades ÷ unrestricted-arm trades on the re-simulated arms,
    checked on F2+F3 at confirmation (the registered ≥ 60%); reported on F0+F1 too.
  * **Fee** as §9.1: `metrics.TAKER_COST_BPS` = 14 decides; the verified 11.84 line is
    printed for information.
  * **Power.** The confirmation report prints the F2+F3 clustered SE of the difference and
    1.96 × SE as the minimum detectable effect, so "not confirmed" is read against what the
    test could have seen. The F0+F1 SE is printed at exploration as a forecast.
  * **Order.** `explore` reads F0+F1 only and has no gate: the in-sample contrast is positive
    by construction and decides nothing. `confirm` reads F2+F3 once, refuses without
    `--exploration-recorded`, and takes the hour set only from `--hours`, so the recorded set
    is the one that is run.

**EXPLORATION (F0+F1), run 2026-09-10.** Log: `logs/hourofday_explore_20260910.log`. The
unrestricted F0 arm reproduces §7.2's −0.66, so the backtester's new `entry_hours` field is a
no-op when unset.

The 24 UTC entry hours, F0+F1 unrestricted, six seeds pooled (3,415 trades), mean net bps at
taker 14 — the ranking input of the choice rule:

| hour | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| trades | 144 | 143 | 125 | 139 | 125 | 147 | 139 | 150 | 140 | 119 | 119 | 128 |
| net | +165.0 | +41.3 | +16.3 | +83.2 | +15.8 | +6.8 | +2.1 | +26.9 | −48.5 | +11.9 | +68.3 | +36.4 |

| hour | 12 | 13 | 14 | 15 | 16 | 17 | 18 | 19 | 20 | 21 | 22 | 23 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| trades | 130 | 169 | 157 | 154 | 162 | 143 | 134 | 180 | 170 | 139 | 120 | 139 |
| net | +71.7 | +29.6 | +26.9 | −49.3 | −125.5 | −85.2 | +31.8 | −0.2 | −20.1 | +314.7 | +42.0 | −9.1 |

🔴 **CHOSEN HOUR SET (UTC), by the rule, recorded before F2/F3 is read:**
**{0, 1, 2, 3, 4, 5, 7, 9, 10, 11, 12, 13, 14, 18, 21, 22}** — 16 hours, 64.1% of the
unrestricted F0+F1 trades by entry hour. Excluded: 6, 8, 15, 16, 17, 19, 20, 23. Read as a
texture only: the excluded block is mostly the US afternoon (15–17, 19–20 UTC).

In-sample contrast on F0+F1 (restricted − unrestricted, day-clustered, taker 14):

| unit | n restricted | net restricted | n unrestricted | net unrestricted | diff | clusters | 95% CI |
|---|---|---|---|---|---|---|---|
| F0 pooled | 1,716 | +3.42 | 2,009 | −0.66 | +4.08 | 167 | [−2.58, +10.73] |
| F1 pooled | 1,207 | +89.83 | 1,406 | +61.20 | +28.63 | 94 | [+0.51, +56.74] |
| F0+F1 pooled | 2,923 | +39.10 | 3,415 | +24.81 | +14.29 | 261 | [+1.51, +27.08] |

Re-simulated retention 85.6% (the by-hour share is 64.1%; freed pairs take later bars).
Power forecast for F2+F3 from the F0+F1 clustered SE of 6.52 bps: minimum detectable effect
≈ 12.8 bps per trade. The in-sample +14.29 is selected on these very trades and is not
evidence of anything.

**CONFIRMATION (F2+F3), run once 2026-09-10 — NOT CONFIRMED.** Log:
`logs/hourofday_confirm_20260910.log`, hour set passed verbatim from above. The unrestricted
F2+F3 arm reproduces W1's +33.23 on 4,258 trades, so the two harnesses agree.

| unit | n restricted | net restricted | n unrestricted | net unrestricted | diff | clusters | 95% CI |
|---|---|---|---|---|---|---|---|
| F2s1 | 585 | +37.42 | 747 | +49.26 | −11.83 | 110 | [−34.63, +10.96] |
| F2s2 | 652 | +37.18 | 830 | +36.37 | +0.81 | 135 | [−21.25, +22.87] |
| F2s3 | 606 | +35.05 | 741 | +34.40 | +0.65 | 105 | [−20.95, +22.25] |
| F3s1 | 631 | +50.13 | 725 | +40.35 | +9.79 | 87 | [−13.79, +33.37] |
| F3s2 | 498 | +34.54 | 567 | +20.14 | +14.41 | 92 | [−10.99, +39.80] |
| F3s3 | 549 | +26.08 | 648 | +12.87 | +13.21 | 137 | [−7.57, +33.99] |
| F2 pooled | 1,843 | +36.56 | 2,318 | +39.89 | −3.34 | 144 | [−22.03, +15.36] |
| F3 pooled | 1,678 | +37.64 | 1,940 | +25.26 | +12.38 | 143 | [−5.88, +30.64] |
| **F2+F3 pooled** | 3,521 | +37.07 | 4,258 | +33.23 | **+3.84** | 286 | **[−9.50, +17.19]** |

Retention 82.7% (passes the 60% floor). At the verified 11.84 line: +3.89 [−9.46, +17.23].
Clustered SE of the difference 6.81 bps; **minimum detectable effect 13.3 bps per trade.**

**Reading.** The registered criterion — lower bound > 0 — is not met, so the hour filter is
**not confirmed** and does not enter the served rule. The in-sample +14.29 on F0+F1 shrank to
+3.84 out of sample, which is the ordinary fate of a 24-way selection. The two decision folds
split in sign (F2 −3.3, F3 +12.4). Under the negative-results discipline this is **"not
detectable at this power"**, not "hours do not matter": an effect under ~13 bps per trade is
invisible to this test, and the point estimate sits inside that band. Closed on these folds;
🔴 the hour set may not be re-chosen or re-tested on F2/F3 — those folds have now been read
for this question. **Revival trigger:** a larger untouched sample (more folds under a new
registration, or forward paper days), scored against the *same* recorded set.

### 9.3 The market-neutral probe

**The question.** Does netting concurrent long and short exposure across pairs improve net bps
per unit of notional?

* **Arms:** the incumbent as served, against the same entries with per-bar exposure netted
  across the universe.
* **Statistic:** day-clustered mean net bps **per unit of notional**, not per trade — the
  arms deploy different notional by construction, and per-trade would reward the arm that
  simply trades smaller. (This is the same trap M3_5_INTEGRATION §4 recorded for the
  `flat_size` control.)
* **Confirmed iff** the F2+F3 clustered 95% lower bound of the difference > 0.
* **Fixed 2026-09-10, before the first run** — harness `walkforward.marketneutral_report`,
  run as `M3_ERA=walkforward ./scripts/m3.sh -m m3 marketneutral --stage explore|confirm`.
  The 09-09 text names the arms and the statistic but not the construction; these resolve
  it, and none was chosen with a number in view:
  * **What "netted across the universe" is, operationally.** Two different pairs cannot be
    netted into one position; what nets is their *market* exposure. So the market-neutral
    arm holds the incumbent's positions and a hedge in the market proxy sized to hold the
    book's net directional exposure at zero. The proxy is **BTCUSDT** — the deepest book
    and the cheapest crossing in M3-4 — and the hedge ratio is **1.0 (dollar-neutral)**:
    the only parameter-free choice, and the one a "market-neutral book" ordinarily means.
    Beta-neutral needs a fitted beta and a lookback, which is a second variable.
  * **Netting is at the instrument level, per event.** The hedge target at any moment is
    minus the sum of `side × size` over open non-BTC positions. It changes only at entries
    and exits; changes falling on the same bar net before anything is traded (a long entry
    and a short entry on one bar need no hedge); the notional traded is the sum of the
    absolute changes, and one round trip is two changes. An incumbent entry **on BTC
    itself** nets against its own hedge to zero: the market-neutral arm never opens it, and
    its count is reported.
  * **P&L.** Each non-BTC trade earns `size × side × (r_pair − r_BTC)` over its own 240m
    window, `r_BTC` being BTC's `fwd_ret` at the entry bar in the same fold-seed dump. That
    is exactly the P&L of a per-entry hedge leg; netting changes what is *traded*, not what
    is *held*, so the held P&L is the same, up to the second-order term from re-sizing a
    simple-return position (O(r²), well under a basis point on a 4h window; ignored).
  * **Notional** = the sum of `size` over the arm's entered trades plus, for the
    market-neutral arm, half the hedge turnover. **Net bps per unit of notional** =
    (Σ gross P&L − c × Σ notional) ÷ Σ notional, `c` the round-trip cost line. Because the
    fee is `c` per unit of notional in **both** arms, **the difference between the arms
    does not depend on the fee line at all** — the hedge's cost enters through the extra
    notional in the denominator, not through `c`. The two lines are printed anyway; they
    show the same difference.
  * **Sign.** diff = market-neutral − incumbent, per unit of notional. Positive means the
    hedged book earns more per unit deployed.
  * **Interval.** The cluster-robust standard error of a difference of two ratios, by the
    usual linearisation, with the same G/(G−1) correction and the same cluster key as
    `paired_diff_bps`: a trade clusters on its exit day, a hedge change on the day it is
    traded. The explore stage prints the F0+F1 SE and 1.96 × SE as the forecast minimum
    detectable effect; the confirm stage prints its own.
  * **Explore gate** as §9.1: the pooled F0+F1 point estimate > 0 authorises one
    confirmation run; nothing is chosen at exploration, so no lower-bound gate there.
  * **Reported with it:** the hedge notional as a share of the trade notional, netted and
    un-netted (what the netting buys), and the un-netted variant's per-notional line for
    information; the incumbent's BTC entries that the neutral arm never opens; the realised
    beta of the incumbent's non-BTC legs to BTC over their own hold windows (the
    exposure-weighted slope of `side × r_pair` on `side × r_BTC`), so the residual exposure
    the 1.0 hedge leaves is visible; and the incumbent's per-trade pooled net, which must
    reproduce §7's numbers (−0.66 on F0, +33.23 on F2+F3) or the harness is wrong.
  * **An entry whose bar has no BTC row** cannot be hedged at that bar and is dropped from
    **both** arms, with the count printed; if that exceeds 1% of entries the run refuses
    and this registration is revisited before anything is read.
  * **Order** as §9.1: `--stage explore` reads F0+F1 only; `--stage confirm` reads F2+F3,
    refuses without `--exploration-recorded`, and is run **once**, after the explore table
    has been written into this section.

**EXPLORATION (F0+F1), run 2026-09-10 — NOT POSITIVE; F2/F3 not read; §9.3 closes here.**
Log: `logs/marketneutral_explore_20260910.log`. No entry lacked a BTC row on any fold-seed.
The incumbent's per-trade net reproduces §7 exactly (−0.66 on F0, +61.20 on F1, +24.81
pooled), so the two harnesses agree.

The books (section A of the log). "Share netted" is the hedge's round-trip notional as a
fraction of the trade notional it hedges; per-leg hedging would be 1.000.

| seed | entries | on BTC (not opened) | hedged trades | trade notional | hedge notional, netted | share netted | realised beta to BTC |
|---|---|---|---|---|---|---|---|
| F0s1 | 562 | 123 | 439 | 533.7 | 410.7 | 0.770 | 1.35 |
| F0s2 | 825 | 141 | 684 | 763.3 | 678.3 | 0.889 | 1.32 |
| F0s3 | 622 | 130 | 492 | 564.7 | 448.7 | 0.795 | 1.18 |
| F1s1 | 455 | 93 | 362 | 516.3 | 302.3 | 0.586 | 1.27 |
| F1s2 | 477 | 104 | 373 | 508.7 | 316.7 | 0.623 | 1.78 |
| F1s3 | 474 | 91 | 383 | 548.7 | 335.7 | 0.612 | 2.25 |

The contrast (section B), net bps **per unit of notional** at taker 14, day-clustered,
diff = market-neutral − incumbent:

| unit | n inc | notional inc | net inc | n mn | notional mn | net mn | diff | clusters | 95% CI of diff |
|---|---|---|---|---|---|---|---|---|---|
| F0s1 | 562 | 686.3 | −1.48 | 439 | 944.3 | −10.24 | −8.76 | 112 | [−23.99, +6.48] |
| F0s2 | 825 | 923.3 | +3.00 | 684 | 1,441.7 | −11.02 | −14.02 | 163 | [−24.37, −3.68] |
| F0s3 | 622 | 711.7 | −4.33 | 492 | 1,013.3 | −15.40 | −11.06 | 147 | [−21.70, −0.42] |
| F1s1 | 455 | 645.0 | +24.83 | 362 | 818.7 | +0.46 | −24.37 | 64 | [−66.64, +17.90] |
| F1s2 | 477 | 650.7 | +59.29 | 373 | 825.3 | +19.99 | −39.30 | 78 | [−85.47, +6.87] |
| F1s3 | 474 | 679.7 | +46.28 | 383 | 884.3 | +27.08 | −19.20 | 83 | [−74.05, +35.65] |
| F0 pooled | 2,009 | 2,321.3 | −0.57 | 1,615 | 3,399.3 | −12.11 | −11.53 | 167 | [−19.81, −3.26] |
| F1 pooled | 1,406 | 1,975.3 | +43.56 | 1,118 | 2,528.3 | +16.15 | −27.42 | 98 | [−73.40, +18.57] |
| **F0+F1 pooled** | 3,415 | 4,296.7 | +19.72 | 2,733 | 5,927.7 | −0.06 | **−19.77** | 265 | [−42.22, +2.67] |

At the verified 11.84 line both arms move up by 2.16 and the difference is −19.77
[−42.22, +2.67] to the digit, as the fee bullet derived. Hedged leg by leg instead of
netted the book is −1.97 per unit (diff −21.69), so the netting is worth under 2 bps per
unit here. Clustered SE of the difference 11.45 bps; the F2+F3 minimum detectable effect
would have been ≈ 22 bps per unit of notional.

**After-the-fact diagnostic, F0+F1 only** (`logs/marketneutral_explore_diag_20260910.log`;
computed after the gate was read, decides nothing — recorded because the reading below
needs it): the hedge halves the day-clustered SE per unit of notional (18.06 → 9.41, ratio
0.52; 0.64 on F0, 0.54 on F1). The incumbent's non-BTC legs earn +40.14 bps gross per unit
of trade notional, **of which +16.08 is the BTC component `side · r_BTC`** — the part a
dollar hedge removes — leaving +24.06 residual (F0: +13.83 gross, +10.38 market, +3.45
residual; F1: +71.26, +22.82, +48.44). The incumbent's own BTC trades, which the neutral
arm never opens, earn +8.11 gross per unit over 682 trades.

**Reading, with the same scrutiny a positive result would get.** The pooled point estimate
is negative, so the explore gate is not met and the confirmation is not run — that is the
whole of what §9.3 decides. The interval includes zero, so the folds do not *prove* the
neutral book is worse; but the sign is the same on all six fold-seeds and F0's own interval
sits below zero. The mechanism is visible in the diagnostic and is not noise: **on these
folds the incumbent's edge is substantially a market-direction call expressed through the
alts** — two-fifths of its gross per unit is the BTC move its sides agree with — so
neutralising the market throws that part away, and the hedge then costs almost a full
second trade because offsetting long/short positions are rare at 2% coverage (netted share
0.59–0.89). What the hedge does buy is variance: the daily SE per unit halves. Under the
registered statistic — mean per unit of notional — that is worth nothing, and even as a
mean-over-SE reading the neutral book is not ahead at taker 14 (+19.72/18.06 against
−0.06/9.41). The realised beta of the alt legs to BTC is 1.2–2.3, so a beta-neutral hedge
would remove *more* of the market component and more notional, not less; it is not the
un-tried variant that would rescue this. Closed on these folds; 🔴 the construction may not
be re-chosen or re-tested on F2/F3 for this question. **Revival trigger:** a checkpoint
whose non-BTC legs carry most of their gross in the residual after `side · r_BTC` is removed
(measured on new untouched folds or forward paper days, never on F2/F3), or a registered
*risk* objective — a drawdown or daily-loss constraint the forward test shows to be binding —
under which a partial hedge is a risk tool rather than an edge claim.

### 9.4 A learned or sequential (RL) policy

**The question.** M3_PROTOCOL §9.3 records RL as "not forbidden but unfundable on ~220
independent days". The folds roughly triple that. Is it fundable now?

* **Shape:** M3_3_PROTOCOL's leave-one-out design with **folds as the units** — fit on three
  folds, score the held-out one, four times. Seeds stay within their fold.
* **Eligibility gate, checked BEFORE any fitting:** the pooled fold sample must clear
  M3_3_PROTOCOL's minimum-detectable-effect bar against the incumbent's edge. **If it does
  not, the answer is "still unfundable" and no model is fitted** — that is a real answer and
  it costs nothing.
* **Statistic:** the learned arm must beat the incumbent by a clustered 95% lower bound > 0 on
  the held-out folds, under M3_PROTOCOL §8.3's champion–challenger rule (a single-seed win is
  not a win).
* 🔴 **0 of 8 learned runs have ever passed on the published split**
  ([M3_3_RESULTS_REPAIRED.md](./M3_3_RESULTS_REPAIRED.md)). This registration does not
  re-open that; it asks the narrower question of whether more history changes it.
* **Fixed 2026-09-10, before the first run** — harness `walkforward.rlgate_report`, run as
  `M3_ERA=walkforward ./scripts/m3.sh -m m3 rlgate`. The bullet above says "M3_3_PROTOCOL's
  minimum-detectable-effect bar", but that document never wrote one down as a number — it
  sized the model class against a *capacity* budget (≈188 clusters per fit, its §4.1) and
  M3_PROTOCOL §2 made the fundability argument in words (220 independent days cannot certify
  a 15-bps edge net of a 14-bps round trip). So the bar is pinned here, in the same form §4
  item 1 already uses for freshness: **the reading is NOT DECIDABLE if the minimum detectable
  effect exceeds the incumbent's pooled edge.** Everything below is fixed before the command
  exists.
  * **The gate asks one question:** could the registered statistic — a day-clustered 95%
    lower bound of (learned − incumbent) on the held-out folds — detect a challenger that
    beats the incumbent by less than the incumbent's own edge? If not, a "win" would require
    the challenger to roughly *double* the edge, and fitting is not funded.
  * **E, the edge:** the incumbent's pooled net at taker 14 over **all four folds**, day-
    clustered, exactly as `m3 folds` computes it — the leave-one-out shape holds every fold
    out once, so all four are the challenger's sample. Every per-fold input is already public
    in §7.1 (F2 +39.89, F3 +25.26, F1 +61.20, F0 −0.66); pooling them reads nothing new. The
    F2+F3-only figure (W1, +33.23) is printed beside it for the confirmation-only shape.
  * **SE, the contrast's standard error — forecast from F0+F1 only.** No learned arm exists,
    so the SE of (challenger − incumbent) is calibrated on **fitting-free stand-ins** that
    bracket how much a challenger's trade set can overlap the incumbent's, run on the
    exploration folds F0+F1 (which §9.0 rule 2 lets anything read) and never on F2/F3:
    * **stand-in (i), same entries:** the flat-size anchor `cov0.02_hold240_rqnone_mcnone`
      against the incumbent — identical bars, only the ladder differs. The smallest SE a
      challenger can plausibly have.
    * **stand-in (ii), different entries:** M3-1's `cov0.05_hold240` slice (flat size, the
      candidate pool M3_3_PROTOCOL §3.4 fitted over) against the incumbent — a superset
      entry set with 2.5× the trades. The least overlap a learned arm on the same
      observation vector has shown.
    * The contrast SE is `universe.paired_diff_bps` on F0+F1 pooled, the estimator every
      §9 probe used. **The larger of the two is the calibration** — the gate is conservative
      by construction, so a "fundable" reading is not an artefact of picking the tight one.
  * **The forecast to four folds** scales the F0+F1 SE by
    `sqrt(D_F0+F1 / D_all)`, where D is the incumbent's own exit-day cluster count on those
    folds (public: 166 + 93 = 259 versus 545 over four). The F2+F3-only forecast uses
    D_F2+F3 = 286 the same way. Both are printed.
  * **MDE** = 1.96 × forecast SE, the convention §9.2 and §9.3 printed and read against; the
    80%-power figure, 2.80 × SE, is printed for information and decides nothing.
  * **The reading, fixed now:** **FUNDABLE iff MDE (at the larger calibration, four-fold
    shape) < E.** Otherwise **STILL UNFUNDABLE**, no model is fitted, and the row closes with
    the revival trigger "more independent days" — forward paper days or further folds under
    a new registration. FUNDABLE does **not** start any fitting: it licenses writing the
    fitting registration, which must also settle how the leave-one-out shape (fitting on
    F2/F3 to score F0/F1) squares with §9.0 rule 2, a question this gate does not answer.
  * **For information only, printed and not part of the gate:** the ladder's own
    contribution on F0+F1 (stand-in (i) with the sign reversed, sized − flat), because it is
    the size of the last improvement that actually passed and the natural scale for what a
    challenger could plausibly add. It is not the bar, because the bullet at the top of
    this section names the incumbent's edge, and that was written before any of this.
  * **Fee** as §9.1: taker 14 decides; the verified 11.84 line is printed for information.

**OUTCOME (2026-09-10) — FUNDABLE under the registered bar, by a margin that deserves a plain
reading.** Log: `logs/rlgate_20260910.log`. Section A reproduces §7.1 line for line (F2 +39.89,
F3 +25.26, F1 +61.20, F0 −0.66), so the gate's harness agrees with the fold verdict. Nothing
was fitted; F2/F3 entered no contrast.

| quantity | value |
|---|---|
| **E**, incumbent pooled over four folds, taker 14, day-clustered | **+29.48 bps/trade** [+5.59, +53.37], 7,673 trades, 544 clusters (545 summed per fold; one exit day is shared at the F2/F3 boundary) |
| W1, F2+F3 only | +33.23 [+9.28, +57.17], 285 clusters |
| contrast SE on F0+F1, stand-in (i) flat anchor − incumbent | 8.72 bps (diff −13.04 [−30.14, +4.05], 260 clusters) |
| contrast SE on F0+F1, stand-in (ii) cov0.05 flat − incumbent | **13.10 bps** (diff −25.53 [−51.20, +0.14], 317 clusters) — the calibration |
| forecast SE, four-fold shape (D 259 → 545) | 9.03 bps |
| **MDE, four-fold shape (1.96 × SE)** | **17.70 bps/trade** (80% power: 25.30) |
| MDE, F2+F3-only shape (D 259 → 286) | 24.43 bps/trade (80% power: 34.92) |
| ladder's own contribution on F0+F1, sized − flat (information) | +13.04 bps/trade |

**The gate: MDE 17.70 < E +29.48 → FUNDABLE.** The confirmation-only shape would also pass
(24.43 < 33.23).

**Reading, in plain terms.** The folds hold enough independent days that a learned challenger
adding *at least ~18 bps per trade* on top of the incumbent — roughly 60% more edge — could be
seen at the conventional bar, and ~25 bps could be seen with 80% power. That is what "fundable"
means here and all it means. Two things it does not mean. (1) A challenger the size of the
last improvement that actually passed — the regime ladder, worth +13 bps on these same folds —
would still be **invisible**: 13 < 17.7. So this gate funds a search for a *large* improvement,
not an incremental one, and the bar was set that way in the bullet at the top of this section
before any of this was measured. (2) It does not re-open M3-3's result: 0 of 8 learned runs
passed on the published split, and the extra observations there *cost* money
(M3_3_RESULTS_REPAIRED §F). More history makes a win detectable; it does not make one likely.

**What FUNDABLE licenses: writing the fitting registration, and nothing else.** That
registration has to settle, before any fit, at least: (a) the leave-one-out shape — fitting on
F2/F3 to score F0/F1 uses the untouched folds as training data, which §9.0 rule 2 did not
anticipate; the clean alternative is fit on F0+F1 (the folds anything may read), confirm once
on F2+F3, at MDE 24.4; (b) whether the class is M3_3_PROTOCOL §4's two ridge models unchanged
(the honest replication) or one of §7.1's logged proposals; (c) the per-fold training-size
penalty of §7.2, which makes every comparison within-fold only. **Whether to spend on this at
all is a decision, not a consequence**: the expected payoff is low (M3-3's history), the cost is
a protocol plus CPU only, and it competes with nothing that needs the market. It is filed in
BACKLOG.md as parked with that framing. **Revival trigger for a larger effect window:** forward
paper days, or further folds under a new registration, both of which lower the MDE.

### 9.5 The learned challenger on the folds — the fitting registration

**Written 2026-09-10, after §9.4's gate read FUNDABLE and before any fit ran.** Vadim decided
the same day to fund it. Harness `learnfolds.py`, run as
`M3_ERA=walkforward ./scripts/m3.sh -m m3 learnfolds --stage explore` and then, only if the
exploration gate passes and its table is recorded here,
`--stage confirm --exploration-recorded --config <label>` with the label transcribed from
this section. **CPU only, closed-form, inside the analysis container; no training instance is
involved** — the "training" is a ridge solve on a few hundred thousand rows.

**What is fitted: M3_3_PROTOCOL §4, unchanged.** Two ridge classes — **A** (the nine rank
features of `features.FEATURES`, linear) and **B** (the nine plus squares plus the eight
`conf_rank × context` products, 26 terms) — under entry rules **R1** (score ≥ 14 bps) and **R2**
(top 2% of each fold-seed's bars) and sizings **S1** (flat) and **S2** (`clip(s/s_ref, 1/3,
5/3)`): the same **8 configurations**, on the same top-10%-by-confidence candidate pool, with
every rank computed within its own fold-seed's bar population. Nothing is added, for the
reason M3_3_PROTOCOL §4.1 gave: the confirmation fit sees ~400 exit-day clusters (F0 166 +
F1 93 + one of F2/F3), which is twice M3-3's 188 and still nowhere near what a tree ensemble
or a network needs. **The "sequential (RL)" half of §9.4's question is closed on
representation, not on power:** the dumps carry no price path inside a trade
(`features.py`, rule 4), so under a fixed 240-minute hold there is no exit decision for a
sequential policy to learn. Its revival trigger is a price/funding side-table over the fold
era, which does not exist.

**The unit is the fold.** A fold's three seeds are pooled into one fit and one held-out
scoring, as M3-3 pooled its three seeds; `dumps.add_window` already tags every bar with its
fold in this era. **Every held-out score is therefore out-of-fold *and* out-of-checkpoint** —
the bars being scored come from checkpoints the fit never saw — which is a stricter test than
M3-3 could run and is exactly what the rank-only observation vector (rule 1) was built for.

**The shape, under §9.0 rule 2:**

* **`explore` — F0 + F1, two-unit leave-one-out.** Fit on F1, score F0; fit on F0, score F1.
  Both F0 and F1 scores are out-of-fold. Every one of the 8 configurations is scored, plus the
  four **C2 confidence-only ablations** (a ridge on `conf_rank` alone under each rule pairing)
  for information: whether the eight other observations add anything is the question M3-3
  asked, and it is re-asked here at no cost to F2/F3.
* **`confirm` — F2 + F3, once.** Fit on F0 + F1 + F3, score F2; fit on F0 + F1 + F2, score F3.
  F2's and F3's *outcomes* are each read once. Using F3 as training data to score F2 (and vice
  versa) happens at confirmation only, which rule 2 — "none may read F2/F3 for exploration
  first" — permits; it is stated here so nobody later reads it as a leak. Only the one
  configuration chosen at exploration is run.

**The ridge penalty**, M3_3_PROTOCOL §4.2's grid {0.003 … 3.0} and rule (highest inner metric,
ties to the larger λ), selected **inside the training folds only**. The inner units cannot be
seeds (three seeds of one fold overlap the same calendar days) and a single training fold has
no inner folds otherwise, so the inner units are the **calendar halves of each training fold**
(split at the midpoint of the fold-seed's bar timestamps), leave-one-half-out; the inner metric
is `learn._inner_metric` unchanged (raw per-bar mean net at taker under R2, budget 2% of each
seed-half's bars). The outer held-out fold is never consulted.

**The R2 budget at the outer stage is 2% of each fold-seed's bars** — the same budget the
incumbent's cut spends on the same dump, so R2 arms are matched in trade count to the
incumbent by construction. **`s_ref` for S2** comes from the training folds' fitted values
under the configuration's own entry rule (`learn.apply_rules`, unchanged).

**The contrast** is learned − incumbent, where the incumbent is `m3 folds`' SIZED spec scored
on the *same* dump (§7.2: within-fold only), by `universe.paired_diff_bps` — day-clustered on
the union of exit days, taker 14 bps, **per trade** (the registered statistic in §9.4). Net per
unit of notional is printed for information because both arms vary size; it decides nothing.
The verified 11.84 line is printed for information.

**The choice rule at exploration, mechanical:** of the 8 configurations, the one with the
**highest pooled F0+F1 out-of-fold diff** against the incumbent. Its label, its two chosen λ
and the full table are recorded here before `confirm` is run. **Exploration gate, as §9.3:**
if that best diff is ≤ 0, the registration closes here and F2/F3 are not read. The chosen
configuration's matched C2 ablation is recorded beside it for information — if the ablation
is within the noise of the winner, the eight extra observations have again added nothing.

**The confirmation criterion, fixed now.** **CONFIRMED iff** the pooled F2+F3 clustered 95%
lower bound of the diff is **> 0** **and** the diff is positive on the **median seed-number**
(s1, s2, s3 each pooled across F2+F3 — M3_PROTOCOL §8.3: a single-seed win is not a win).
Read against §9.4's forecast MDE for this shape, **24.4 bps/trade**: NOT CONFIRMED means "not
detectable at this power" unless the interval excludes the ladder-sized effect too.

**What each outcome licenses.** CONFIRMED licenses a registration to *serve* the challenger
under M3_PROTOCOL §8.3 C1–C5 on the served checkpoint's own split — it is not itself a change to
anything served, and the training-size handicap (§7.2) means its absolute level on the folds is
not the level it would run at. NOT CONFIRMED closes the learned challenger on these folds:
🔴 no configuration may be re-chosen or re-run on F2/F3; the revival trigger is more
independent days (forward paper days, or further folds under a new registration).

**EXPLORATION (F0+F1), run 2026-09-10 — GATE NOT PASSED; §9.5 CLOSES HERE, F2/F3 NOT READ.**
Log: `logs/learnfolds_explore_20260910.log`. Pools: F0 171,138 rows, F1 173,591 (top 10% per
fold-seed, complete observations). Every score below is out-of-fold *and* out-of-checkpoint.

**The harness check first (M3_3_PROTOCOL §6 C2's falsifiable prediction).** The
confidence-only ablation under R2 + S1 must reproduce the flat grid winner up to the
completeness filter. It does, on both folds: F0 2,011 trades at −4.68 against the flat
anchor's 2,025 at −4.07 (§9.4 stand-in (i)); F1 1,403 at +34.87 against 1,406 at +34.57. The
fold machinery scores what it says it scores.

**The fits.** λ chosen by leave-one-half-out inside the single training fold:

| held | fit on | model | λ | largest standardised terms |
|---|---|---|---|---|
| F0 | F1 (93 clusters) | A | 3.0 | conf_rank_1440 +4.53, conf_rank +4.12, rv_rank +3.75, btc_absret_rank +3.44, agree_1440 +2.50 |
| F0 | F1 | B | 3.0 | rv_rank² +3.15, btc_absret_rank² +2.88, conf_rank_1440² +2.77, conf_rank×conf_rank_1440 +2.72 |
| F1 | F0 (166 clusters) | A | 0.01 | btc_absret_rank +9.06, vol_expansion −7.07, agree_1440 +4.14, conf_rank_1440 −3.04, rv_rank −2.98 |
| F1 | F0 | B | 0.3 | btc_absret_rank² +5.15, xs_disp_rank² −4.09, rv_rank² −3.28, conf_rank×vol_expansion −2.90 |

Read by M3-3's own criterion — *a term that changes sign between folds has not been learned,
it has been fitted*: `conf_rank_1440` (+4.53 / −3.04) and `rv_rank` (+3.75 / −2.98) flip;
only `btc_absret_rank` (the ladder's observable) and `agree_1440` keep their sign. The inner
metric itself says which era each fit lives in: +49 to +59 bps inside F1, −20 to −25 inside F0.

**The contrast, pooled F0+F1, diff = learned − incumbent (+24.81 on 3,415 trades), taker 14,
day-clustered on the union of exit days:**

| configuration | n learned | net learned | diff | 95% CI | F0 diff (CI) | F1 diff (CI) |
|---|---:|---:|---:|---|---|---|
| learnA_R1_S1 | 4,242 | −6.95 | −31.76 | [−74.66, +11.14] | −9.08 [−20.77, +2.61] | −58.30 [−157.18, +40.58] |
| learnA_R1_S2 | 4,242 | −5.17 | −29.98 | [−72.82, +12.85] | −7.07 [−18.50, +4.37] | −57.36 [−156.25, +41.52] |
| learnA_R2_S1 | 4,134 | −8.37 | −33.18 | [−73.50, +7.14] | −8.59 [−18.18, +1.00] | −68.86 [−162.56, +24.85] |
| learnA_R2_S2 | 4,134 | −4.00 | −28.81 | [−69.89, +12.27] | −6.30 [−16.02, +3.42] | −62.81 [−158.20, +32.58] |
| learnB_R1_S1 | 3,534 | −4.68 | −29.49 | [−71.79, +12.81] | −9.14 [−20.28, +2.01] | −48.19 [−144.57, +48.18] |
| **learnB_R1_S2** (chosen by the rule) | 3,534 | −3.30 | **−28.11** | [−70.32, +14.10] | −6.62 [−17.81, +4.56] | −50.72 [−147.06, +45.62] |
| learnB_R2_S1 | 4,075 | −8.99 | −33.79 | [−74.13, +6.54] | −10.65 [−21.23, −0.08] | −68.34 [−161.62, +24.94] |
| learnB_R2_S2 | 4,075 | −4.37 | −29.18 | [−70.08, +11.73] | −6.36 [−17.10, +4.38] | −63.47 [−157.95, +31.02] |
| C2 ablation learnconf_R2_S1 (information) | 3,414 | +11.57 | −13.24 | [−30.19, +3.72] | −4.02 [−9.14, +1.10] | −26.33 [−65.74, +13.08] |
| C2 ablation learnconf_R1_S1 (information) | 5,089 | −12.60 | −37.41 | [−81.25, +6.43] | −11.94 [−26.91, +3.03] | 0 trades on F1 |

At the verified 11.84 line the chosen configuration's diff is −29.25 [−71.52, +13.01]; per unit
of notional −49.35 [−103.99, +5.29] (⚠️ *2026-09-15: this per-notional figure was computed with size applied twice — `learnfolds._ledger` multiplied an already size-weighted `signed_ret` by size again; fixed. The per-trade contrast that decided §9.5 did not use it; do not quote the −49.35*). R1 under the confidence-only fit entered **no bar on F1**
(coefficient +0.36 — the score never reaches 14 bps), the same collapse of an absolute
threshold M3_3_RESULTS §F item 2 recorded.

**The choice rule** picks `learnB_R1_S2` at −28.11; **the gate requires > 0, so it is not
passed.** Its matched ablation is −36.35, so the eight extra observations are worth +8.2
bps/trade over confidence alone *here* — and both are far below the rule.

**Reading, in plain terms.** Every one of the eight learned policies loses to the hand-written
rule on both exploration folds, by 28 to 34 bps per trade pooled. The uncertainty is large
(pooled SE ≈ 21 bps, dominated by F1's +61 era, where the learned arms keep +3 to +13 of it),
so the pooled intervals do not exclude a small positive effect — **but F0 does**: on the fold
with 166 clusters the tighter intervals put the upper bound at +1.0 to +4.6 bps for every
configuration, which excludes an improvement of the §9.4 MDE's size (17.7) and of the ladder's
size (13) outright. This is the third independent look at a linear learned policy on this
observation vector — M3-3 on the published split, M3-3 repaired, and now the folds
out-of-checkpoint — and all three land on the same side. Under the negative-results discipline
that is not "not detectable": on F0 it is a detected loss.

**What closes and what would revive it.** 🔴 Closed on these folds: no configuration may be
re-chosen, and F2/F3 stay unread for this question. The one caveat worth carrying is that a
two-unit exploration fits on *one* fold (93 or 166 clusters) where the confirmation shape would
have fitted on three (~400), so the closure rests on the weaker fit — the registration accepted
that trade before the run, and reopening on it now would be the move §9.0 exists to prevent.
**Revival trigger: not more days, new observations.** The linear class on ranks of what the
dumps carry has now been tried three ways; what has not been tried is an observation vector
the dumps cannot supply — the price/funding side-table or book features over the fold era
(BOOK_ERA_PLAN, the parked book-era wave) — under a fresh registration. §9.4's fundability
reading stands as a statement about power; §9.5 is the statement about this class.

### 9.6 X3 — predicted-magnitude sizing on the folds: the registration — 🟢 CLOSED 2026-09-15, GATE NOT PASSED

**RESULT, read 2026-09-15 from `logs/magsize_explore_20260915.log` (the second attempt; the
first stopped at the fallback cap, Amendment 1 below).** Harness check **PASS on both folds**
(the incumbent's own key through the overlay path reproduces the incumbent SIZED arm with
Δsize = 0 and ΔΣ signed_ret = 0). Fallback trades: F0 104 of 2,009 (5.18%), F1 118 of 1,406
(8.39%), both under the amended cap.

| | F0 (166 clusters) | F1 (93 clusters) | F0+F1 pooled (259) |
|---|---:|---:|---:|
| incumbent SIZED, net per notional @14 | −0.57 | +43.56 | — |
| **X3 − incumbent, per notional** | **−3.71 [−9.73, +2.31]** | **+0.06 [−6.57, +6.69]** | **−2.24 [−6.81, +2.33]**, se 2.33 |
| seed-numbers s1 / s2 / s3, pooled | | | −4.91 / −2.11 / −0.14 → median −2.11 |
| E: ladder's own worth (incumbent − flat, same entries) | −3.78 [−7.38, −0.19] ⚠ | −8.99 [−20.39, +2.41] ⚠ | **+8.05 [−0.08, +16.17]** |
| ablation rv_1d − incumbent (information) | −3.51 [−12.06, +5.04] | +1.80 [−7.95, +11.54] | −0.40 [−6.71, +5.91] |
| mean size, X3 / incumbent | 1.158 / 1.155 | 1.376 / 1.405 | 1.248 / 1.258 |
| max drawdown @14, X3 / incumbent / flat | −3.45 / −3.03 / −2.59 | −4.62 / −4.65 / −2.80 | |

⚠ The E row's per-fold cells are printed as *flat − incumbent* by the harness's arm line
(sign reversed relative to the pooled cell, which is incumbent − flat); read them as the
ladder being worth **+3.78 on F0 and +8.99 on F1**.

**The fits.** Held F0 ← fit on F1: 555,204 rows, 51 rounds, winsor 7.30; held F1 ← fit on
F0: 556,140 rows, 77 rounds, winsor 7.26. Gain share, both fits: `hour_utc` 26–33%, `dow`
16–20%, `vol_expansion` 11–15%, `btc_absret_1d` 4.5–14.7%, `rv_7d` 8–10%; everything
cross-sectional under 7%, `xs_disp_1h` 1.3–1.6%. The model learned **volatility seasonality**
— time of day and day of week dominate — plus vol expansion.

**Exploration gate: NOT PASSED** (pooled −2.24 ≤ 0; median seed-number −2.11 ≤ 0). **§9.6
closes here; F2 and F3 were not loaded.** The forecast confirmation MDE, printed for the
record, was 4.35 bps per notional.

**Reading, in plain terms.** On the hand-written rule's own trades, sizing by a fitted
prediction of the next four hours' move is **no better than sizing by BTC's trailing 24-hour
move** — slightly worse on the 2026 fold, identical on the 2025–26 fold. The design was
well-powered because both arms take the same trades: the pooled interval's upper bound is
+2.3 bps per notional, so it **excludes an improvement the size of the ladder itself (+8.05
here, +10.35 in M3_2 §D1)**. Under the negative-results discipline this is a detected absence
of a ladder-sized gain, not "not detectable". Two supporting facts: the no-model ablation
(own-pair trailing vol as the key) lands at −0.40, so no key tried here beats the incumbent's;
and the model's gain sits in hour-of-day and weekday, which are known to the incumbent's key
only implicitly — knowing *when* magnitude is seasonally high did not turn into better sizing
on these entries. Volatility clusters; the trailing proxy already captures what a magnitude
model of these observables can see.

**What closes and what would revive it.** 🔴 Closed on these folds: no second feature list,
target, model setting or key on F2/F3 (§9.6 as written). The one observation carried forward
is exploratory-lane only (M3_PROTOCOL §8.2): the magnitude model's importances say seasonality,
which is a candidate *entry-hour* or *sizing-hour* observable that §9.2 already tested for
direction (NOT CONFIRMED) — it is not re-opened by this. Revival trigger: a magnitude
observable the dumps cannot supply (book depth or trade-flow over the fold era, once it exists
inside the training window — the same ≈2027 calendar as everything else book-shaped), or the
forward ledger's own R0 reading of the ladder at 50-trade steps (M3_5 §4.3). X4 (dynamic
exits from the side-table) is the next BACKLOG item and is independent of this result.

---

**The registration as written on 2026-09-15, before the run:**

**Written 2026-09-15, after X1 read WORSE and before any number of this section was
computed. Vadim chose X3 the same day (BACKLOG "new experiment ideas").** Harness
`ml/train/m3/magsize.py`, run as `M3_ERA=walkforward ./scripts/m3.sh -m m3 magsize --stage
explore` and then, only if the exploration gate passes and its table is recorded here,
`--stage confirm --exploration-recorded`. **CPU only, inside the analysis container**; the
image gains `lightgbm` (and `libgomp1`) for it, and `m3 validate` must pass on the rebuilt
image **before** anything below runs (M3_PROTOCOL §8.3 C3).

**The question.** The incumbent's size ladder — M3's largest measured effect (M3_2_RESULTS
§D1: pooled +13.82 vs +7.24 per trade, +10.35 per unit of notional at taker) — is keyed on
`btc_absret_1d`, BTC's *trailing* 24-hour |return|: a backward-looking proxy for "the next four
hours will move". Every feature family this project has measured predicts **magnitude, not
direction** (B1's VOL-PROXY, BOOK_ERA_PLAN §R.1; O5's `xs_disp_1h`; X1, which added nothing
directional). **On the incumbent's own trades, does a ladder keyed on a *forward-looking
predicted* magnitude earn more per unit of notional than the same ladder keyed on the
trailing proxy?** Nothing about *which* bars are traded changes; only how much.

**Why this is not a re-proposal.** M3-3 and §9.5 fitted the *entry* (and a confidence-keyed
size, S2) and lost three times; "a learned M3 policy" is a tombstone. X3 fits neither entry
nor confidence: the entries are the hand-written rule's, unchanged, and the fitted quantity is
a market observable — the thing §1.8 said M2 should *emit* and the policy *condition on*. It is
the ladder with a different key, not a different policy.

**One change (§0.2 of NEXT_TRAINING_PLAN, applied here).** Both arms are
`backtest.PolicySpec` with the incumbent's fields — coverage 0.02 on the 240m head, hold 240,
side from the model, no cap, `regime_col="btc_absret_1d"` kept as a *condition without a
threshold* so a bar with no 24-hour BTC lookback is excluded from **both** arms exactly as the
incumbent excludes it. The incumbent arm sets `size_by_regime=True`; the X3 arm sets
`size_by_regime=False, size_col="xsize"` and receives its sizes through `backtest.run`'s
`overlay`. **The mapping is identical on both arms:** bar-quintile edges at [0.2, 0.4, 0.6,
0.8] of the key over the scored fold-seed's own bar population, size `(q + 1) / 3` ∈ {⅓, ⅔,
1, 4⁄3, 5⁄3}. **Only the key differs.**

**The key.** ŷ = the out-of-fold prediction of the pair-normalised forward magnitude
**m = |fwd_ret₂₄₀| / rv_7d**, where `fwd_ret₂₄₀` is the dump's own 240m label (the return the
harness books) and `rv_7d` is `regime.build`'s per-pair sd of trailing-60m returns over 7 days.
Normalising by the pair's own vol is what keeps the key a *regime* observable like the
incumbent's — it ranks **times and market states**, not pairs; an un-normalised |move| would
size 1000PEPE at 5⁄3 forever, which is a per-pair leverage tilt and a different lever. m is
winsorised at the training set's 99th percentile before fitting.

**The observation vector, fixed now (13 columns; the list is the registration).** All are
built from the dumps alone, lookahead-free, by `regime.build` / `regime.trailing_return`
(Q1's construction, NEXT_TRAINING_PLAN §1.8) — no DB, no export:

| # | column | what |
|---|---|---|
| 1 | `btc_absret_1d` | the incumbent key — included so the model can only add to it |
| 2–4 | `rv_1d`, `rv_7d`, `rv_30d` | own-pair realised vol of trailing-60m returns |
| 5 | `vol_expansion` | `rv_1d / rv_7d` |
| 6–8 | `abs_trail_60m`, `abs_trail_240m`, `abs_trail_1440m` | own-pair trailing \|return\| |
| 9 | `xs_disp_4h` | cross-sectional sd of trailing-240m returns at the bar (`regime.build`) |
| 10 | `xs_disp_1h` | cross-sectional sd of trailing-60m returns — O5's largest-gain feature |
| 11 | `xs_absmean_4h` | cross-sectional mean of \|trailing-240m return\| |
| 12–13 | `hour_utc`, `dow` | intraday and weekly volatility seasonality |

🔴 **Not in the vector, on purpose:** the model's confidence (that is M3-3's S2, closed), the
pair identity (see the key), any book scalar (does not exist before 2026-07-17), and the
label's own sign.

**The model, fixed now.** LightGBM regression, L2 objective; `num_leaves 15, learning_rate
0.05, min_data_in_leaf 5000, feature_fraction 0.8, bagging_fraction 0.8, bagging_freq 1,
lambda_l2 10, seed 20260915, deterministic`. The number of rounds (≤ 2000) is chosen **inside
the training folds only**: fit on the earlier calendar half of the training bars, early-stop
(patience 50) on the later half, then refit on all training bars for that many rounds. The
held-out fold is never consulted. The target and every feature are checkpoint-independent, so
a fold's three seeds are **deduplicated on `(pair, ts)`** for the fit and receive the same key.
Training bars are those with a complete vector and a target; a scored bar whose key is missing
(the first 7 days of a fold's window have no `rv_7d`) **keeps the incumbent's size** — a
fallback, counted and printed; if it exceeds 5% of either fold's trades the run stops and this
section is revisited before anything is read.

**The shape, under §9.0 rule 2 (as §9.5).** `explore` — F0 + F1, two-unit leave-one-out: fit on
F1's bars, score F0; fit on F0, score F1. `confirm` — F2 + F3, once: fit on F0 + F1 + F3, score
F2; fit on F0 + F1 + F2, score F3. Every key is out-of-fold; every entry is the incumbent's.

**The statistic, fixed now.** Contrast = **X3 − incumbent, net bps per unit of notional at
taker 14** (Σ signed_ret·size / Σ size; the fee cancels exactly in the difference),
day-clustered on exit days, by `walkforward.paired_notional_diff_bps` — the unit M3_5 §4.3 R0
already uses for the ladder's forward A/B, and the only fair one when two arms take the same
trades at different sizes. **Reported, not deciding:** the per-trade diff (confounded by mean
size), each arm's mean size, each arm's net at 5 / 11.84 / 14 per notional, max drawdown per
arm per fold (M3_2 §D1: sizing into volatility buys drawdown), the count of fallback trades,
and the model's gain importances (which observables it leaned on — a reading for BACKLOG row 7).

**The harness check, before any contrast is read (falsifiable, as M3_3_PROTOCOL §6 C2).** The
key `btc_absret_1d` itself, fed through the very same overlay-and-ladder code, must reproduce
the incumbent SIZED arm **exactly** on every fold-seed: identical trade count, identical Σ size
and identical Σ signed_ret·size to 1e-9. If it does not, the harness is wrong and is fixed
first; the registration does not move.

**One ablation, for information only, exploration stage only, never selected:** the key
`rv_1d` (the pair's trailing realised vol — no model). It answers "is a *model* needed, or would
the obvious backward-looking own-pair proxy do?" If it beats the fitted key, that is a reason
to write a future registration, nothing more (M3_PROTOCOL §8.2).

**Exploration gate.** Passes iff the pooled F0+F1 contrast is **> 0** *and* is positive on the
**median seed-number** (s1, s2, s3 each pooled across F0+F1). If not passed, the registration
closes here and **F2/F3 are not read.** The exploration stage also prints the **forecast MDE
for the confirmation shape**: SE of the F0+F1 contrast × √(D_F0+F1 / D_F2+F3), D = exit-day
clusters of the incumbent, × 1.96 — recorded here before `confirm` runs. **E**, the reference
effect, is the ladder's own per-notional worth on F0+F1 (incumbent SIZED − flat anchor), printed
beside it; §9.4 measured it at +13.04 per trade.

**Confirmation criterion, fixed now.** **CONFIRMED iff** the pooled F2+F3 day-clustered 95%
lower bound of the per-notional contrast is **> 0** **and** the contrast is positive on the
median seed-number. NOT CONFIRMED means "not detectable at this power" unless the interval also
excludes E, in which case it is a detected absence.

**What each outcome licenses.** CONFIRMED licenses *writing* a registration to serve the X3 key
under M3_PROTOCOL §8.3 C1–C5 — its ladder edges re-derived on the served checkpoint's own
split (C4), and the magnitude model evaluated live from candles on the serve side, which is an
engineering item this section does not build. Nothing served changes on any outcome of this
section, and the forward test is untouched. Gate not passed, or NOT CONFIRMED, closes X3 on the
folds: 🔴 no second feature list, target, model setting or key may be tried on F2/F3; revival is
more independent days (forward, or further folds under a new registration). The exploration
stage's ablation and importances are exploratory-lane observations whatever the verdict.

**Expectation, recorded before the run: FLAT-TO-SMALL-POSITIVE, not detectable at
confirmation.** The trailing proxy is a good predictor of the next four hours' magnitude
already (vol clusters), so the fitted key's advantage is whatever the cross-sectional and
seasonal columns add on top — plausibly a few bps per notional against an F2+F3 MDE that §9.4's
per-trade calibration suggests will be of order 15–25.

**Commands.** In this order, from the laptop; each stage is one container run of minutes.

```sh
# 0. the image gains lightgbm — rebuild explicitly (m3.sh only builds when the image is missing)
docker build -f ml/train/Dockerfile.analysis -t trading_agent-ml_analysis:latest ml/train
./scripts/m3.sh -m m3 validate                                        # C3: must pass first

# 1. exploration — F0 + F1 only
M3_ERA=walkforward ./scripts/m3.sh -m m3 magsize --stage explore 2>&1 | tee logs/magsize_explore_$(date -u +%Y%m%d).log
# record the harness check, the table, the MDE forecast and the verdict in this section

# 2. confirmation — F2 + F3, once, only if the gate passed and the table above is written
M3_ERA=walkforward ./scripts/m3.sh -m m3 magsize --stage confirm --exploration-recorded 2>&1 | tee logs/magsize_confirm_$(date -u +%Y%m%d).log
```

**Bring back:** the two logs. The read happens in this document, under the gate as written.

**Amendment 1 — 2026-09-15, before any arm or contrast was printed (M3_PROTOCOL §7: disclosure
first).** The first `--stage explore` run (`logs/magsize_explore_20260915.log`, first attempt)
stopped at the registered fallback cap: on F0, **104 of 2,009 trades (5.18%)** had no key.
*What had been seen when this was written:* section A (frame sizes), section B (both fits:
rounds 51 and 77, target winsor 7.30 / 7.26, and the gain-share tables — `hour_utc` 26–33%,
`dow` 16–20%, `vol_expansion` 11–15%, `btc_absret_1d` 4.5–14.7%), the F0 harness check
(**PASS**, Δsize and ΔΣ signed_ret both exactly 0) and the F0 fallback count. **No arm's P&L,
no drawdown, no contrast, no seed split and nothing about F1's arms was printed.** *Cause,
diagnosed on F0 s1 (30 of 562 trades incomplete):* every one falls in the fold's first month;
`rv_30d` (30-day lookback, `min_periods` 7.5 days) is missing on all 30 and `rv_7d` on 15; no
other observable is missing on any trade. This is precisely the lookback-limited class the
fallback was written for, and the window happens to open in a volatile spell that holds more
than its share of trades. *The amendment:* the sanity cap is raised from 5% to **10%**. It is a
sanity stop for a broken key, not a criterion; fallback trades are identical in both arms and
can only pull the contrast toward zero, so the change is conservative for X3. The feature
list, target, model, statistic and gates are untouched; the fallback rule (incumbent size,
counted and printed) is untouched.

### 9.7 X4 — signal-conditioned exits on the folds: the registration — 🟢 CLOSED 2026-09-15, NOT CONFIRMED (sign consistent, power not there)

**RESULT, read 2026-09-15.** Explore `logs/exits_explore_20260915.log` (gate passed, `persist05`
chosen — table below); confirm `logs/exits_confirm_20260915.log`, F2+F3 read once. Harness checks
passed on all twelve fold-seeds (compounding ≤ 6e-8; the null configuration reproduces the
incumbent exactly); fallbacks 0 everywhere.

| `persist05` − incumbent, bps per seed-day | mean | 95% CI | days | exit mix (ext1 / ext2 / timer) | per trade (info) | maxDD arm / inc |
|---|---:|---|---:|---|---:|---|
| F2 (2025-04 → 10) | +16.76 | [−52.46, +85.99] | 144 | 16% / 7% / 78% | +12.26 [−2.48, +26.99] | −3.60 / −4.08 |
| F3 (2024-10 → 2025-04) | +34.55 | [−34.30, +103.39] | 144 | 23% / 16% / 61% | +21.23 [−2.39, +44.86] | −4.99 / −5.73 |
| **F2+F3 pooled** | **+25.74** | **[−23.17, +74.65]**, se 24.95 | 287 | | +16.56 | |
| seed-numbers s1 / s2 / s3 | +21.73 / +55.10 / +22.35 | median +22.35 | | | | |

E, the incumbent's own mean net per seed-day on F2+F3: **+165.48**.

**Verdict, under §9.7 as written: NOT CONFIRMED** — the lower bound is −23.17, not above zero;
the median seed-number is positive. The interval excludes E, so what is detected as absent is an
improvement the size of the strategy's whole daily edge; a smaller one — the +26 the point
estimate suggests, roughly a sixth of E — is inside the interval and **not resolvable at this
power** (forecast MDE 70, realised half-width 49).

**Reading, in plain terms.** Letting a trade run past four hours *when the model still agrees at
the 5% cut* looks like a small, steady gain: the sign is positive on all four folds (+5, +112,
+17, +35 per seed-day), on all three seeds at both stages, and on eleven of the twelve fold-seed
cells, while drawdown is *lower* on every fold (fewer trades, fewer crossings, no exposure
added on bars the model has gone quiet on). That is a coherent picture, and it is also exactly
the picture that a longer hold in an era with drift would paint — F1, the trending fold, carries
three-quarters of the exploration effect. The day-by-day interval says the folds cannot tell
those two stories apart. The flip half of the question is answered by absence: an opposite-side
bar above the cut inside three hours of an entry occurred on 0.0–0.1% of trades, so there is
nothing for a flip rule to act on at these cuts.

**What closes and what would revive it.** 🔴 Closed on these folds as registered: no other mark,
cut, cap or combination may be tried on F2/F3, and `persist05` may not be re-read there.
**Revival trigger: forward days, at zero cost** — the forward ledger records the model's side
and confidence on every closed 5-minute bar (`policy_bars`), so `persist05` is reconstructable
on the forward data as a *counterfactual* of the running policy without changing anything served.
That reconstruction belongs in M3_5 §4.3's schedule as a further pre-registered reading (R5),
written before the ledger holds enough trades to suggest it; it is proposed in BACKLOG, not
written here. A CONFIRMED forward reading would license writing the served-change registration
this section describes.

---

**The registration as written on 2026-09-15, before the run:**

**Written 2026-09-15, after X3 closed and before any number of this section was computed.
Vadim chose X4 the same day.** Harness `ml/train/m3/exits.py`, run as
`M3_ERA=walkforward ./scripts/m3.sh -m m3 exits --stage explore`, then, only if the
exploration gate passes and its table is recorded here, `--stage confirm
--exploration-recorded --config <label>`. CPU only, inside the analysis container, no new
dependency, no export.

**The question.** Every trade the policy takes is closed by a 240-minute timer and nothing
else (`Trading.Policy`, `@hold_minutes 240`; paper rows carry `exit_reason: "timer"`). The
model re-scores the pair on every 5-minute bar during the hold, and that information is thrown
away. **Does using it — leaving early when the model has turned against the trade, or staying
when it still agrees — earn more than the fixed timer, net of every crossing?**

**What is known, and why this is not a re-proposal.** M3_0B_RESULTS §5 scored six fixed
(stop, target) barriers on the incumbent's entries: **every one loses to the timer**
(best +9.24 vs +19.76 net), monotonically — the wider the band, the closer to the timer. The
reading given there is that a 240-minute signal cut short by a *price* rule forfeits edge that
has not arrived. §5 lists what stays untested: trailing stops, vol-scaled bands, regime-
conditional barriers — and BACKLOG's X4 row adds signal-flip exits and hold extension. This
registration takes the **signal-conditioned** half of that list, because it is the half with a
mechanism the barrier result does not already speak to: a price barrier knows nothing the
model does not; a flip or a persisting signal is the model's own later opinion. The blanket
alternative to extension is also known and fails — the 24-hour hold at cov 0.02 is −2.0 net
with a −66.7 worst window (M3_2_RESULTS_REPAIRED §B) — so "hold longer" is not the question;
"hold longer *when the signal persists*" is.

🔴 **Out of scope, stated:** trailing stops, volatility-scaled bands and intrabar barriers of
any kind. They need a 5-minute price path with highs and lows, and the only side-table
(`ml/train/output/m3_0b/side_5m.parquet`) begins 2025-11-15 — F1 is mostly and F2/F3 entirely
outside it. They stay parked until a side-table over the fold era is exported (≈ 2 minutes,
≈ 1.3 M rows; the collector's candle backfill depth to 2024-10 must be verified first) and a
fresh registration is written. Nothing in this section may be read as evidence about them.

**The price path, from the dumps alone.** The dumps carry no prices, but they carry the 60m
head's `fwd_ret` on every 5-minute bar, and four consecutive 60-minute forward returns compound
to the 240-minute return (NEXT_TRAINING_PLAN §1.8, max abs diff 3.2e-7; `regime.check_compounding`).
So the trade's return to any hourly mark t+60k is Π(1 + r60(t+60j)) − 1 over j < k, and the
return of a hold extended by another 240 minutes is (1 + r240(t))(1 + r240(t+240)) − 1. That is
the entire price model of this section: exits at bar closes on the hourly grid, no intrabar
fills. The harness re-verifies the compounding identity on every fold-seed before scoring.

**Entries — the incumbent's, unchanged.** Coverage cut 0.02 over the fold-seed's own 240m
confidences (`backtest.coverage_threshold`), side from the model, bars without a 24-hour BTC
lookback excluded, size from the `btc_absret_1d` quintile ladder, serial per pair, no cap. ⚠️
Unlike §9.6 this is **not** a same-entries design: a different exit frees the pair at a
different time, so later entries differ. That is the policy under test, not a defect, and it is
why the statistic below is per calendar day, not per trade.

**The two exit rules, four configurations — the list is the registration.** c is a coverage
level; cut(c) is `coverage_threshold` at c over the same fold-seed's bars, so `cut(0.02)` is the
entry cut itself.

| label | rule |
|---|---|
| `flip02`, `flip05` | at t+60, t+120, t+180: if the pair's 240m head at that bar takes the **opposite** side with conf ≥ cut(c), exit at that bar. Otherwise the timer at t+240. The pair is then free; the ordinary entry rule may re-enter (paying its own crossing) |
| `persist02`, `persist05` | at t+240 (and again at t+480): if the 240m head at that bar takes the **same** side with conf ≥ cut(c), hold another 240 minutes with no crossing. At most two extensions — 12 hours cap. Otherwise the timer |

Nothing else varies: no combination arm, no other marks, no other cut, no barrier. Each trade
pays exactly one round trip (`metrics.TAKER_COST_BPS` = 14 × size) whatever its exit, which is
what makes the gate "net of the extra crossing" by construction: a flip arm that re-enters pays
the second crossing as a second trade; a persist arm that saves one is credited for it.

**Fallback.** A mark whose bar is absent from the dump, or whose needed 60m leg is missing,
cannot fire: the trade takes the timer exit, is counted and printed. If fallbacks exceed **10%**
of a fold's trades in any arm, the run stops and this section is revisited first (§9.6
Amendment 1's lesson, applied in advance).

**The statistic, fixed now.** Per arm, the **net P&L per UTC exit day** in bps of one size unit
of notional: Σ over the day's exits of (signed_ret × 10⁴ − 14 × size). The contrast is the
day-by-day difference **arm − incumbent** over the union of days (a day on which one arm has no
exit contributes zero for that arm), divided by the number of seeds pooled into it — **bps per
seed-day** — with its mean, the SE over days (days are the independent units, as everywhere in
this document) and the 95% interval. The total over a fold is that mean × the fold's days and
is printed beside it. Per-trade diff (`universe.paired_diff_bps`), trade counts, mean hold, the
exit-reason mix, mean size, drawdown and the fallback count are printed **for information**.
The reason for the unit: a flip arm takes more, shorter trades and a persist arm fewer, longer
ones, so "net per trade" moves mechanically in opposite directions without any money changing
hands; money per day does not.

**The shape, under §9.0 rule 2.** `explore` — F0 + F1, every fold-seed scored (nothing is
fitted, so there is no leave-one-out; the two folds are simply the exploration population).
`confirm` — F2 + F3, once, the one configuration chosen at exploration.

**Harness checks, before any contrast is read (falsifiable).** (1) The **null configuration**
(no flip, no persist) run through the new simulator must reproduce `backtest.run`'s incumbent
trades on every fold-seed exactly: same count, same entries, same sizes, Σ signed_ret equal to
1e-9. (2) The compounding identity holds on every fold-seed to 1e-5 (`regime.check_compounding`).
If either fails, the harness is fixed; the registration does not move.

**Choice rule at exploration, mechanical:** of the four, the configuration with the **highest
pooled F0+F1 mean daily diff**. Its label and the full table are recorded here before `confirm`
runs. **Exploration gate:** passes iff that best diff is **> 0** *and* positive on the median
seed-number (s1, s2, s3 each pooled across F0+F1). If not passed, the registration closes and
F2/F3 are not read. The explore stage also prints the **forecast MDE for the confirmation
shape**: SE of the chosen contrast × √(D_F0+F1 / D_F2+F3) × 1.96, with D the number of calendar
days in the fold spans (`dumps.WALKFORWARD_SPLITS`; ≈ 336 and ≈ 355) — no F2/F3 dump is opened.

**Confirmation criterion, fixed now.** **CONFIRMED iff** the pooled F2+F3 95% lower bound of the
chosen configuration's mean daily diff is **> 0** *and* the diff is positive on the median
seed-number. NOT CONFIRMED is "not detectable at this power" unless the interval also excludes
the reference effect **E** printed beside it — the incumbent's own mean daily net on the same
folds — in which case it is a detected absence of an improvement the size of the strategy's
whole daily edge.

**What each outcome licenses.** CONFIRMED licenses *writing* a registration to serve the exit
rule under M3_PROTOCOL §8.3 C1–C5 — the engine already re-scores every closed bar, so a flip or
persist check is a policy change with no new data path — as its own registered clock restart.
Nothing served changes on any outcome here; the forward test is untouched. Gate not passed, or
NOT CONFIRMED, closes signal-conditioned exits on these folds: 🔴 no other mark, cut, cap or
combination may be tried on F2/F3. The remaining exit family (trailing / vol-scaled / regime-
conditional barriers) is unaffected either way and needs the fold-era side-table first.

**Expectation, recorded before the run.** `flip*`: **negative to flat** — a flip is still a
cut, and every cut measured so far has forfeited edge, though this is the one cut with the
model's reason behind it. `persist*`: **flat to small positive** — it saves a crossing on each
re-entry the incumbent would have made, against exposure to a horizon where the blanket hold
loses. Overall: the best configuration passes or fails the gate by noise and is **not
detectable at confirmation**.

**Commands.** In this order, from the laptop; each stage is one container run of minutes.

```sh
./scripts/m3.sh -m m3 validate                                          # C3 — unchanged image, still first
M3_ERA=walkforward ./scripts/m3.sh -m m3 exits --stage explore 2>&1 | tee logs/exits_explore_$(date -u +%Y%m%d).log
# record the harness checks, the table, the chosen label, the MDE forecast and the gate verdict here
M3_ERA=walkforward ./scripts/m3.sh -m m3 exits --stage confirm --exploration-recorded --config <label> 2>&1 | tee logs/exits_confirm_$(date -u +%Y%m%d).log
```

**Bring back:** the two logs. The read happens in this document, under the gate as written.

**EXPLORATION (F0+F1), run 2026-09-15 — GATE PASSED; chosen: `persist05`.** Log
`logs/exits_explore_20260915.log`. Harness checks: compounding max |Δ| 2.4e-8 (F0) / 6.0e-8 (F1)
on every pair; the null configuration reproduces the incumbent on all six fold-seeds exactly
(Δsize 0, ΔΣ signed_ret 0). Fallbacks: 0 in every arm.

| config | mean/seed-day, F0+F1 | 95% CI | s1 / s2 / s3 | median seed | trades | mean hold | per trade (info) |
|---|---:|---|---|---:|---:|---:|---:|
| `flip02` | −1.30 | [−3.27, +0.67] | −6.16 / 0 / 0 | 0.00 | 3,417 | 240 m | −0.31 |
| `flip05` | −1.39 | [−3.36, +0.57] | −6.61 / 0 / 0 | 0.00 | 3,417 | 240 m | −0.33 |
| `persist02` | +18.44 | [−50.67, +87.56] | +22.15 / +21.22 / +26.37 | +22.15 | 2,564 | 320 m | +13.82 |
| **`persist05`** | **+43.84** | **[−28.37, +116.05]** | +53.51 / +63.64 / +47.08 | **+53.51** | 2,244 | 406 m | +28.24 |

Per fold, `persist05` − incumbent: F0 +4.96 [−23.97, +33.89] per seed-day (166 days), F1
+111.78 [−79.95, +303.50] (95 days). Exit mix of `persist05`: F0 ext1 20% / ext2 14% / timer
66%; F1 ext1 25% / ext2 42% / timer 33%. The flip arms fired on 0.0–0.1% of trades — an
opposite-side bar above the cut inside three hours of an entry essentially never happens, so
the flip question is answered by absence, not by P&L. E (the incumbent's own mean net per
seed-day on these folds): +109.04. **Forecast MDE for the confirmation shape: 70.28 bps per
seed-day** (SE 35.85 × 1.96), against a chosen effect of +43.84 — the confirmation is
under-powered for an effect of this size unless F2+F3 come in stronger.

⚠️ *Recorded before confirm, as a caution and not a change:* three-quarters of the pooled
effect comes from F1, the fold whose incumbent earns +308 per seed-day; a longer hold in a
strongly trending era captures drift the timer forgoes. Whether that survives F2+F3 is exactly
what the confirmation asks.

### 9.8 X6 — price-path exits (volatility-scaled and trailing stops) on the folds: the registration — 🟢 CLOSED 2026-09-15, GATE NOT PASSED (every stop loses, several detectably)

**RESULT, read 2026-09-15.** Explore `logs/pathexits_explore_20260915.log`. Harness checks passed
on all six F0/F1 fold-seeds: the candle rebuild equals each dump's 240m `fwd_ret` exactly, and the
null walk reproduces the incumbent (max per-trade |Δret| ≤ 8.6e-9, 0 path fallbacks); fallbacks 0
in every arm. `m3 validate` (C3) passed first. **F2 and F3 were not loaded.**

| config | arm − incumbent, bps/notional, F0+F1 | 95% CI | s1 / s2 / s3 | exited early | +5 bps stop slip | F0 | F1 |
|---|---:|---|---|---:|---:|---:|---:|
| `stop_v15` | −12.66 | [−19.45, −5.88] | −12.05 / −16.82 / −8.55 | 15% | −13.46 | −5.77 | −20.77 |
| **`stop_v25`** (chosen) | **−9.42** | [−20.29, +1.46] | −9.10 / −8.79 / −10.43 | 5% | −9.67 | −4.60 | −15.07 |
| `trail_v15` | −17.71 | [−25.64, −9.78] | −14.99 / −23.68 / −13.56 | 23% | −18.88 | −6.31 | −31.11 |
| `trail_v25` | −11.29 | [−23.33, +0.76] | −11.15 / −10.34 / −12.49 | 6% | −11.63 | −5.54 | −18.05 |
| `trail_v15_hi` | −16.47 | [−24.04, −8.90] | −14.44 / −20.49 / −13.86 | 11% | −17.21 | −5.55 | −29.30 |

E, the incumbent's own net per notional at taker 14 on F0+F1: **+19.72** [−15.67, +55.11]
(F0 −0.57, F1 +43.56; 3,415 trades). Forecast confirmation MDE for the chosen arm: 10.59.

**Verdict, under §9.8 as written: GATE NOT PASSED** — the best configuration is −9.42 with every
seed negative. §9.8 closes here. As expected, and more clearly than expected: **all five arms are
negative on every seed and both folds, and the three that fire most (`stop_v15`, `trail_v15`,
`trail_v15_hi`) exclude zero** — the paired design delivered the tight interval it was chosen for,
so this is a *detected* loss, not an undetectable one. The ordering is M3-0b's again: the rarer the
stop fires, the smaller the loss; the trailing stop, which fires on ordinary give-backs, is worst.
Restricting it to the top regime quintile (where the ladder is largest) does not help.

**The brake, re-priced (information only).** The live `auto` path's 2% stop / 4% target on F0+F1:
**−29.50 [−56.50, −2.49] bps per notional** against the timer (per trade −37.11; stop 28.9%, target
7.8% of trades; F0 −6.05, F1 −57.05). M3-0b priced it at −10.5 gross per trade on 2025-12 →
2026-08; on independent history it costs more, and in the volatile fold it costs more than the
strategy's whole edge. This does not change REAL_MONEY_TRACK's Q2 decision by itself — the brake is
catastrophe insurance, and no backtest of this length contains the catastrophe — but the premium is
now measured on the folds, and it is large. Filed against BACKLOG's brake row.

**What closes.** Price-path exits of the stop and trailing kind, on these folds: 🔴 no other k,
reference price, vol window, target or combination may be tried on F2/F3. The one exit lever left
standing is §9.7's `persist05` (hold longer while the model agrees), carried forward as R5.

*The registration as written on 2026-09-15 follows, unchanged, as the record of what was fixed
before the log was read.*

**In plain terms.** Every trade closes after exactly four hours. §9.7 tested exits driven by the
model's own later opinion; this tests the other family — exits driven by **price**: a stop that
closes a trade once it has gone against us by a set multiple of that coin's normal 4-hour move,
and a *trailing* stop that follows the trade's best price and closes it once it gives back that
much. Fixed-percentage stops already lost to the four-hour hold (M3_0B_RESULTS §5), so the
expectation is that these lose too; the reason to test them is that they have never been tested,
and a volatility-scaled stop is the version a real account would actually run as protection.

**Written 2026-09-15, after §9.7 closed and before any number of this section was computed.
Vadim chose it the same day** ("start option 1"). Harness `ml/train/m3/pathexits.py`, run as
`M3_ERA=walkforward ./scripts/m3.sh -m m3 pathexits --stage explore`, then, only if the
exploration gate passes and its table is recorded here, `--stage confirm --exploration-recorded
--config <label>`. CPU only, analysis container. §9.7 stated this family is "unaffected either
way and needs the fold-era side-table first"; it is scored on F2/F3 under its own registration.

**The price path — exported and accepted before this section was written.** 5m candles
(open/high/low/close) for all twelve pairs, 2024-10-01 → 2026-09-11, from `fluxtrader-1`
(`OUT=ml/train/output/wf_side FROM=2024-10-01 TO=2026-09-12 ONLY=candles_5m
./scripts/gcp_m3_export.sh`): 2,387,682 bars, no duplicate `(pair, ts)`. **Acceptance, M3-0b's
gate (sidetable module docstring):** the 240-minute forward return rebuilt from these candles
equals every fold dump's own 240m `fwd_ret` **exactly after the float32 round-trip on all
twelve fold-seeds** (580k bars each, 0 unmatched, max |diff| ≤ 6.3e-8). The live DB holds 5m
candles from 2022-08 for ten pairs (HYPE from 2025-05, 1000PEPE 2023-05, WLD 2023-07, as in
the fold dumps). One loader defect was fixed on the way (`bookprep._csv` inferred `volume` as
int64 in some chunks; candle price/volume columns are now coerced to float64). The harness
re-runs this equality on every fold-seed before scoring.

**Entries — the incumbent's, unchanged, and identical in every arm.** `backtest.run` with
M3-2's winner spec on each fold-seed: coverage cut 0.02, side from the 240m head, BTC 24h
regime filter, quintile ladder size, serial per pair. 🔴 **Each arm may only shorten a trade,
and the pair stays occupied until the original entry + 240 minutes even after an early exit**
— so every arm takes exactly the incumbent's trades at the incumbent's sizes. That makes this a
same-entries design (as §9.6, not §9.7), which is what lets the tight paired statistic below
apply. A served version would have to keep the same lock; that is part of what is registered.

**The volatility unit.** σ₄ₕ = the standard deviation of the pair's 5-minute log returns over
the **288 bars ending at the entry bar** (one day, sample sd), × √48. A stop distance of k·σ₄ₕ
is applied in log space: a long's stop is `ref · exp(−k·σ₄ₕ)`, a short's `ref · exp(+k·σ₄ₕ)`.

**The five configurations — the list is the registration.**

| label | rule |
|---|---|
| `stop_v15`, `stop_v25` | fixed stop at k = 1.5 / 2.5 from the entry price (`ref` = entry close); no target; otherwise the 240-minute timer |
| `trail_v15`, `trail_v25` | trailing stop at k = 1.5 / 2.5 behind the **best close since entry** (`ref` starts at the entry close; for bar j the stop uses the best close through bar j−1, and bar j's close updates it only after bar j is tested); otherwise the timer |
| `trail_v15_hi` | `trail_v15` applied **only to top-regime-quintile trades** (size 5⁄3); every other trade takes the timer — the regime-conditional barrier M3_0B §5 lists |

**Fill rules, fixed now (conservative, one-directional).** Walk bars k+1 … k+48 (positional, as
training's `fwd_ret`). On bar j: if the bar **opens** beyond the stop, fill at the open (a gap
through the stop); else if its low (long) / high (short) touches the stop, fill at the stop;
else continue. No target exists, so there is no same-bar ambiguity. Untouched → the close of bar
k+48, which is the incumbent's own return. Every trade pays exactly one round trip whatever its
exit, so the fee cancels in the contrast.

**Fallback.** An entry bar absent from the grid, fewer than 48 bars after it, or no 288-bar σ₄ₕ
→ the trade keeps the incumbent's return, is counted and printed. More than **10%** of a fold's
trades in any arm → the run stops and this section is revisited first.

**The statistic, fixed now — §9.6's.** Contrast = **arm − incumbent, net bps per unit of
notional** (Σ signed_ret·size / Σ size), cluster-robust on UTC exit days, by
`walkforward.paired_notional_diff_bps`, pooling all fold-seeds of the stage. **Reported, not
deciding:** the per-fold contrast; the per-trade diff; the share of trades stopped and the mean
hold; max drawdown per arm per fold; the fallback count; the same contrast with an extra
**5 bps × size charged on every stopped trade** (a stop-market order's slippage beyond the
3 bps in the taker line — a sensitivity, never a selector).

**One informational arm, exploration stage only, never selectable:** the live `auto` path's
brake, **2% stop / 4% target**, scored by `sidetable.barrier_exit` with M3-0b's own touch rule
(intrabar, same-bar ambiguity charged as the stop). M3-0b priced it at −10.5 gross bps per trade
on 2025-12 → 2026-08; this re-prices it on F0+F1 for REAL_MONEY_TRACK's Q2, whatever the verdict.

**Harness checks, before any contrast is read (falsifiable).** (1) The candle rebuild of 240m
`fwd_ret` equals the fold-seed's dump exactly (float32). (2) The **null configuration** (walk
the path, never stop) reproduces the incumbent on every fold-seed: same trade count, same
entries and sizes, per-trade |Δ return| ≤ 1e-6 (the dump stores float32). If either fails the
harness is fixed; the registration does not move.

**Shape, under §9.0 rule 2.** `explore` — F0 + F1, all five configurations. **Choice rule,
mechanical:** the configuration with the highest pooled F0+F1 contrast; its label and the table
are recorded here before `confirm`. **Exploration gate:** passes iff that contrast is **> 0**
*and* positive on the **median seed-number** (s1, s2, s3 each pooled across F0+F1). If not, this
section closes and F2/F3 are not read. The explore stage prints the **forecast MDE** for the
confirmation shape: SE × √(D_F0+F1 / D_F2+F3) × 1.96, D = calendar days in the fold spans
(`dumps.WALKFORWARD_SPLITS`). **E**, the reference effect, is the incumbent's own net bps per
unit of notional at taker 14 on the same folds.

**Confirmation criterion, fixed now.** `confirm` — F2 + F3, once, the chosen configuration.
**CONFIRMED iff** the pooled F2+F3 95% lower bound of the contrast is **> 0** *and* the contrast
is positive on the median seed-number. NOT CONFIRMED is "not detectable at this power" unless the
interval also excludes E, in which case it is a detected absence.

**What each outcome licenses.** CONFIRMED licenses *writing* a registration to serve the stop
under M3_PROTOCOL §8.3 C1–C5 — which is an engineering item as well, since the paper arms close
on the timer only and have no intrabar stop path — as its own registered clock restart. Nothing
served changes on any outcome here; the forward test is untouched. Gate not passed or NOT
CONFIRMED closes price-path exits on these folds: 🔴 no other k, reference price, vol window,
target or combination may be tried on F2/F3. The brake arm is descriptive either way.

**Expectation, recorded before the run: NEGATIVE, gate not passed.** Every fixed barrier lost to
the timer, monotonically, because a 240-minute signal cut short forfeits edge that has not
arrived (M3_0B §5); a volatility scale changes *where* the stop sits, not that it cuts. Wide
stops (k = 2.5) should sit closest to zero because they rarely fire; trailing stops should be
worst, because they fire on ordinary give-backs inside the hold. Because the design pairs the
same trades, the interval should be tight — a few bps per notional — so a negative result here
is expected to be a *detected* small negative, not an undetectable one.

**Commands.** In this order, from the laptop; each stage is one container run of minutes.

```sh
./scripts/m3.sh -m m3 validate                                          # C3 — unchanged image, still first
M3_ERA=walkforward ./scripts/m3.sh -m m3 pathexits --stage explore 2>&1 | tee logs/pathexits_explore_$(date -u +%Y%m%d).log
# record the harness checks, the table, the chosen label, the MDE forecast and the gate verdict here
M3_ERA=walkforward ./scripts/m3.sh -m m3 pathexits --stage confirm --exploration-recorded --config <label> 2>&1 | tee logs/pathexits_confirm_$(date -u +%Y%m%d).log
```

**Needed from Vadim: nothing.** Claude runs both stages and records them here.

---

### 9.9 X18 — the 1440-minute head as its own policy arm, on the served family's dumps: the registration — 🟢 CLOSED 2026-10-22, GATE NOT PASSED (the 24-hour arm earns more per trade, trades a third as often, and loses per day on two seeds of three)

**RESULT, read 2026-10-22 (`logs/x18_explore_20261022.log`; `m3 validate` passed first; the harness `ml/train/m3/longhead.py`, tests `tests/test_longhead.py`, 5 green).** Harness checks: (1) the incumbent on the cleaned dumps reproduces the incumbent on the raw dumps exactly (1,099 / 637 / 818 trades, Σsize and Σsigned_ret to 1e-9 — the training logs' cov-0.02 counts 1,101 / 637 / 820 less the bars the regime column drops); (2) no NaN forward return at any horizon in any seed, nothing dropped; (3) bars at or above every cut equal coverage × bars (18,624 at 0.02; 46,559–46,560 at 0.05); (4) every arm on all twelve pairs in every seed. `L02`'s trade counts 371 / 236 / 335 are the training logs' 1440-head cov-0.02 counts (372 / 236 / 336) less the same regime bars — the harness and the trainer's own serial simulation agree.

| arm | D = arm − INC, bps/day | 95 % (days) | NW-1 lower | s1 / s2 / s3 | median seed |
|---|---:|---|---:|---|---:|
| **`L02`** (primary) | **−28.9** | [−243.2, +185.5] | −167.6 | −50.4 / +23.8 / −60.0 | −50.4 |
| `L05` | +19.4 | [−241.8, +280.6] | −110.2 | −77.8 / +118.5 / +17.5 | +17.5 |
| `H24` | −27.8 | [−273.2, +217.5] | −152.1 | −62.9 / +7.0 / −27.4 | −27.4 |

**Verdict under §9.9 as written: GATE NOT PASSED** — `L02`'s pooled D is negative and so is the median seed. X18 closes here; the 1440 head stays unserved; nothing served changes.

| arm | trades (3 seeds) | per day per seed | net/day pooled | per-notional net | per-notional vs INC (exit-day clusters) | dir_acc | up / down | book / pre-book | slot occupancy |
|---|---:|---:|---:|---:|---|---:|---|---|---:|
| `INC` | 2,554 | 3.15 | +57.2 | +13.6 | — | 0.570 | 0.571 (2,518) / 0.528 (36) | 0.649 (205) / 0.563 (2,349) | 4.4 % |
| `L02` | 942 | 1.16 | +28.3 | +18.9 | +5.3 [−79.8, +90.5] | 0.529 | 0.535 (835) / 0.477 (107) | 0.598 (87) / 0.522 (855) | 9.7 % |
| `L05` | 2,214 | 2.73 | +76.6 | +24.6 | +11.0 [−35.6, +57.6] | 0.532 | 0.545 (1,630) / 0.496 (584) | 0.561 (301) / 0.527 (1,913) | 22.8 % |
| `H24` | 1,343 | 1.66 | +29.4 | +14.0 | +0.5 [−68.0, +68.9] | 0.531 | 0.532 (1,316) / 0.462 (27) | 0.636 (141) / 0.518 (1,202) | 13.8 % |

**What the numbers say, in plain words.** The 24-hour head's trades are worth more each (+18.9 net per notional against the incumbent's +13.6, the per-notional contrast +5.3 inside ±85) but it fires a third as often, so per calendar day it earns half of what the incumbent earns, and on two seeds of three the daily difference is negative. Its directional accuracy at the cut is 0.529 against the incumbent's 0.570. The per-day design has no power at this length: the forecast confirmation MDE on F2 + F3 (358 days) is **186 bps/day**, three times the incumbent's whole daily earnings — a per-day comparison of two policies with different trade sets cannot resolve anything smaller on a year of bars, which is itself the reading: the long head would have to be dramatically better to show, and it is not. The expectation (inside the interval of zero, per-trade higher, per-day lower) was met; the one-moded side split was expected short-heavy and is **long-heavy** on both heads — the incumbent itself took 2,518 longs against 36 shorts at cov 0.02 on this window, `L02` 835 against 107. Funding bound (descriptive): mean |rate| 0.63 bps per settlement (ETH 0.43 … 1000PEPE 1.33), so ≤ 0.63 bps a trade on a 4-hour hold and ≤ 1.9 on a 24-hour one — small against every line above.

**Recorded beside, not a lead.** `L05` (the 24-hour head at cov 0.05) earns more per day pooled than the incumbent (+76.6 against +57.2, D +19.4 on two seeds of three) with five times the slot occupancy; it is the reported arm, its interval spans ±260, and 🔴 it is not re-cut into a primary. Two deviations from the registration's letter, both stated: check 1's reference is the incumbent scored on the raw dumps by the same backtester (the ledger every wave-2 study read) rather than `m3 policy --winner`, which reads the eight-pair baseline era and is not the X8″ incumbent; the funding bound counts distinct (symbol, rate) values as settlements, an approximation on a descriptive line.

**What closes.** The 1440 head as a policy arm on the served window and, through the gate, its confirmation on F2 + F3 (not loaded). 🔴 No other coverage, side, regime filter or hold may be tried on these dumps; a 24-hour paper arm is not licensed.

*The registration as written on 2026-10-22 follows, unchanged, as the record of what was fixed before the log was read.*


**Written 2026-10-22 on Vadim's "go with 1 and 2" (item 2). CPU only, `ml_analysis`; nothing served changes on any outcome.**

**In plain language.** The served model emits three forecasts at every bar: one hour, four hours, twenty-four hours. The policy has only ever traded the four-hour one. M3-2's "hold 1440" configurations gated on the four-hour forecast and merely held the trade for a day (`cli.py` fixes `signal_horizon=240` in the grid), so **the 24-hour head has never been used as a signal**. Its training-log secondaries on the X8″ seeds (NEXT_TRAINING_PLAN §2 X8″, the eval tails) show a larger gross return per trade than the four-hour head's on two seeds of three, on a third of the trades, with the widest seed spread of any head — the pattern of a number nobody has looked at properly. X18 scores it in the backtester as a policy arm of its own: gate on the 24-hour head's confidence at a coverage cut, hold 24 hours, the incumbent's size ladder and one-position-per-pair rule, taker 14 bps, and compares what it earns **per calendar day** with what the incumbent earns on the same days.

**Why per day, not per trade.** A 24-hour hold occupies the pair's slot six times longer; per-trade return flatters it, and per-notional-per-trade is the wrong unit when holds differ. Under the live engine's rule (one open position per pair, in both arms) the honest comparison is net P&L over the same calendar at the same size unit: who made more money, and is the difference clear of zero across days. Per-notional bps per trade is reported beside as the per-trade quality.

**Population.** *Exploration:* the three X8″ dumps (`bookentry.RUNS`: s1 `20261001T155917Z`, s2 `20261002T053534Z`, s3 `20261003T191545Z`, the served seed), twelve pairs, val 2025-12-14 09:35 → 2026-09-09 20:05, the 240 and 1440 rows. 🔴 Contamination stated: this window has been read by every M3 and wave-2 study; an exploration here can **close** the question and cannot **establish** it. *Confirmation:* the X8-recipe fold dumps, era `walkforward_x8`, **F2 + F3** (six seed-folds, val 2024-10-17 → 2025-10-08 — disjoint from the served window; read by §10.8 for W1–W5 only, never for a 1440 question), loaded only after a recorded PASS, read once. F0 and F1 overlap the served window and are not used.

**Arms — the list is the registration.** All serial per (seed, pair), `max_concurrent` none, both sides, `size_by_regime` on `btc_absret_1d` (⅓ … 5⁄3), cost `metrics.TAKER_COST_BPS` = 14 per trade.

| arm | signal head | cut | hold | note |
|---|---|---|---|---|
| `INC` | 240m | cov 0.02 | 240 | `WINNER_SPEC`, the served rule |
| **`L02`** (primary) | **1440m** | cov 0.02 — its own cut, derived per seed over the window by the harness's tie-inclusive rule | 1440 | the served convention at the served coverage |
| `L05` | 1440m | cov 0.05 | 1440 | reported |
| `H24` | 240m | cov 0.02 | 1440 | M3-2's shape, continuity; reported |

**The statistic.** Per seed and arm, the trade ledger (entry ts, side, size, the arm's hold-horizon `fwd_ret`, net = signed_ret·size − 14·size, in bps of the size unit). Per UTC **entry** day d (entry day, so a 24-hour trade and a four-hour trade decided the same day sit in one cluster), N_arm(d) = Σ net over trades entered on d, summed over the three seeds and divided by three (the family's mean daily P&L). **D(d) = N_L02(d) − N_INC(d)**; the point estimate is the mean of D over **every calendar day G in the window** (zero where neither arm traded); the interval ±1.96 · sd(D)/√G. Days are the clusters, as everywhere in §9; the known weakness — a 24-hour trade's return correlates with the next day's — is stated, and a Newey–West (lag 1) SE is printed beside, information only. Printed beside, never deciding: per-seed D; `notional_ratio_bps` per arm and `paired_notional_diff_bps` (§9.6's per-notional statistic, exit-day clusters); trades per day, pair-slot occupancy, long/short counts; dir_acc and its side split at the cut; the book-era / pre-book split; per-pair counts; and a **funding bound** — a 1440 hold crosses three settlements against one, so mean |funding| per pair over the window × settlements crossed is printed as a bound on what `fwd_ret` leaves out (the dump carries no funding).

**Harness checks before any contrast is read (falsifiable):** (1) `INC` reproduces the incumbent's ledger from `m3 policy --winner` on the same dumps exactly (count, Σsize, Σsigned_ret·size to 1e-9) per seed; (2) 1440 rows with NaN `fwd_ret` are counted per seed and dropped before the cut, the count printed (expected: the window's last day); (3) per arm and seed, the bars at or above the cut equal cov × bars within the tie rule, and the share of signals blocked by an open position is printed; (4) every arm's trades fall on ≥ 9 pairs per seed — a single-pair artefact voids that arm's read. `m3 validate` passes first.

**Exploration gate and rule, mechanical (§9.6's shape).** **PASSED iff D's pooled point estimate > 0 and D > 0 on the median seed.** The forecast confirmation MDE = SE × √(G_explore / G_confirm) × 1.96 is printed. **CONFIRMED iff on F2 + F3 the pooled D's 95 % lower bound > 0 and the median seed-fold is positive**; NOT CONFIRMED reads as "not detectable" unless the interval excludes the exploration's point estimate (a detected absence). The primary is `L02`; `L05` and `H24` are reported and never promoted.

**What each outcome licenses.** NOT PASSED → X18 closes; the 1440 head stays unserved; 🔴 no re-cut (another coverage as primary, one side, a regime filter, a 720-minute hold the dump cannot book). PASSED, NOT CONFIRMED → closed. **CONFIRMED → licenses *writing* a registration for a fourth paper arm in the engine (`long1440`: paper only, its own cut derived on s3's 1440 head at coverage 0.02, hold 1440, the size ladder), read at its own 100 closes against the policy arm's daily P&L** — nothing served changes on this read; nothing with money; the served hold and head do not change.

**Expectation, recorded now.** D inside its interval of zero. `L02`'s per-trade quality above `INC`'s on two seeds and below on one (the training logs' pattern); its per-day P&L lower because it trades a third as often; `H24` below `INC` (M3-2's reading on the earlier family); the 1440 head's side split one-moded (short-heavy) on at least one seed. If `L02` is clear of zero above `INC` it will be seed-driven, and the per-seed line will say so.

**Code, planned (none written).** `ml/train/m3/longhead.py`: `run(stage)` building the arms with `backtest.run(PolicySpec(...))` on `bookentry.load_dumps()` (explore) or the `walkforward_x8` F2/F3 runs (confirm); the ledgers; the daily statistic (`daily_pnl_diff`, plain and NW-1 SE); the §9.6 per-notional lines via `walkforward`; the tables; a parser in `cli.py` (`longhead --stage explore|confirm [--exploration-recorded]`). Tests `tests/test_longhead.py`: a synthetic dump where the daily P&L difference is known by hand; empty days as zeros; the NaN-row drop; the incumbent reproduction.

**Commands**
```sh
./scripts/m3.sh -m m3 validate
./scripts/m3.sh -m m3 longhead --stage explore 2>&1 | tee logs/x18_explore_$(date +%Y%m%d).log
./scripts/m3.sh -m m3 longhead --stage confirm --exploration-recorded 2>&1 | tee logs/x18_confirm_$(date +%Y%m%d).log   # only after PASSED is recorded here
```

**Needed from Vadim: nothing** until the read.

### 9.10 X25 — where the call is expressed and what keys its size, on the served recipe's folds: the registration — 🟢 READ 2026-12-04: A (without BTC and ETH) CONFIRMED on F2+F3, +5.47 [+2.33, +8.61]; B (confidence ladder) and C (implied-volatility ladder) CLOSED at the exploration gate

**CONFIRMATION of A, read 2026-12-04 from `logs/x25_confirm_20261204.log` — once, after the
exploration block below was committed (`17df900`); B and C were not computed on F2/F3.**
Checks (1) and (2) PASS on both folds (F2 1,785 + 305 = 2,090; F3 1,788 + 276 = 2,064).
Incumbent on F2+F3: 4,154 trades, 3,778 long / 376 short, E = +5.81 [+0.29, +11.34].

| A − incumbent, per notional, net of per-pair cost | F2 (164 clusters) | F3 (140) | **F2+F3 pooled (304)** | s1 / s2 / s3 → median |
|---|---:|---:|---:|---:|
| without BTC and ETH | +5.29 [+1.06, +9.52] | +5.67 [+1.15, +10.19] | **+5.47, 95 % [+2.33, +8.61], z 2.394 [+1.63, +9.31]**, se 1.60 | +4.99 / +3.61 / +8.65 → **+4.99** |

At a uniform cost +5.83 [+2.69, +8.98]. Net per notional at per-pair cost: incumbent +31.61,
the kept ten +37.08 [+18.45, +55.71], **the dropped BTC + ETH trades (n 581, 14 % of the
ledger) +0.07 [−24.52, +24.67]**.

**Verdict: A CONFIRMED** (lower bound at z 2.394 = +1.63 > 0; every seed-number positive;
both folds positive). **In plain terms:** on the two decision folds the BTC and ETH trades
earned nothing after their own cost (+0.07 a unit of notional, against +37 on the other ten
pairs), so leaving them out raises the average by 5.5 bps and costs no total P&L on these
days; on F0+F1 they earned +6.65, also not distinguishable from zero. The mechanism §9.3
named is what the number shows: the two pairs that *are* the market get the market's part of
the call and no more. **What it licenses, and only this:** *writing* a served-change
registration — the `policy`, `flat_size` and `live` arms take no entry on `BTCUSDT` or
`ETHUSDT` (both stay served, scored and in the cut's population) — whose own gate is read on
the sixth start's forward ledger; it must carry the two numbers above, because where the
dropped trades are worth zero the change frees slots and fees rather than adding return.
Nothing served changes on this read. Contamination as stated in the registration: these are
days that have been read before, which is why the gate that decides is forward. Against the
expectation ("small positive, not detectable at confirmation"): the size was right, the
power was not — the contrast's SE is 1.60 on F2+F3 against the 4.99 forecast from F0+F1,
where one fold (F1, a trending window) carried all of the difference and its noise.

**EXPLORATION, read 2026-12-04 from `logs/x25_explore_20261204.log` (code `8c48d64`, written
after the registration's commit `7702343`; DVOL `output/dvol/btc_dvol_1h.csv`, 17,856 hourly
candles 2024-09-01 → 2026-09-14, sha256 `a290e274…e62483`; `m3 validate` PASS; 8 harness tests
green).** Checks on both folds: (1) PASS, Δsize and ΔΣ signed_ret exactly 0; (2) PASS (F0
1,648 + 432 = 2,080, F1 968 + 473 = 1,441); (3) PASS, 100 % of hours, longest gap 1 h; C's
fallback 0 of 3,521. Incumbent: 3,521 trades, 2,666 long / 855 short; E (incumbent − flat) =
**+10.18 [+1.81, +18.55]** on 276 clusters.

| arm − incumbent, per notional | F0 (168 clusters) | F1 (108) | F0+F1 pooled (276) | s1 / s2 / s3 → median | confirmation MDE (z 2.394) |
|---|---:|---:|---:|---:|---:|
| **A** without BTC and ETH, net of per-pair cost | −1.16 [−5.29, +2.96] | +25.61 [−0.29, +51.50] | **+8.19 [−2.07, +18.45]**, se 5.23 | +13.73 / +4.85 / +6.02 → **+6.02** | 11.94 |
| **B** ladder on confidence | −4.57 [−12.40, +3.26] | −13.17 [−44.87, +18.53] | **−9.81 [−25.59, +5.97]**, se 8.05 | −17.75 / +0.55 / −12.64 → −12.64 | 18.36 |
| **C** ladder on DVOL | −2.34 [−10.73, +6.05] | −16.49 [−34.58, +1.59] | **−10.20 [−21.05, +0.65]**, se 5.54 | −14.70 / −3.37 / −12.75 → −12.75 | 12.63 |

A, for information: at a uniform cost +8.88 [−1.39, +19.15]; net per notional at per-pair
cost — incumbent +28.83, the kept ten +37.02 [−3.25, +77.29], **the dropped BTC + ETH trades
(n 905) +6.65 [−17.47, +30.78]**. B − flat +0.37 [−11.73, +12.47]; C − flat −0.02
[−7.91, +7.87]; mean size B 0.634 (a trade is entered at the first gated bar of a run, so
it sits in the low confidence rungs), C 1.176, incumbent 1.250.

**Exploration gates.** **A: PASSED** (pooled > 0, every seed-number positive) — F2 + F3 are
read for A, once. **B: NOT PASSED — closed; C: NOT PASSED — closed;** F2/F3 are not read for
either. **Reading, in plain terms.** *B and C:* sizing by the model's own confidence, or by
the options market's implied volatility, is the same as not sizing at all (arm − flat +0.4
and −0.0), and both give up what the incumbent's key earns on these folds — the pooled upper
bounds (+5.97, +0.65) exclude a ladder-sized gain (E = +10.18), a detected absence, not "not
detectable". The trailing-24-hour BTC move stays the one key that has carried weight offline;
the expectation (FLAT against the incumbent) was too kind — both are WORSE by the ladder's
own worth. *A:* the average rises by 8 bps per notional without BTC and ETH, all of it on F1
(+25.6) and none on F0 (−1.2); and the dropped trades are **not** losing money (+6.65 after
their own cost) — so, as the licence paragraph says, a confirmation would argue the change
only where slots or capital bind. The expectation (small positive, the dropped trades near
zero) held. 🔴 Closed with B and C: no second confidence mapping (a rank among traded bars,
a cut-relative scale) and no second volatility index, on any fold.

---

**The registration as written on 2026-12-04, before any code or number:**

**Written 2026-12-04 ≈ 02:30 UTC on Vadim's "Yes, let's go in proposed order" (the brainstorm
of 2026-12-03/04, BACKLOG row X25), before any line of the harness exists and before any
number of this section was computed.** Harness `ml/train/m3/pairkey.py`, run as
`M3_ERA=walkforward_x8 ./scripts/m3.sh -m m3 pairkey --stage explore` and then, only for the
questions whose exploration gate passed and whose table is recorded here, `--stage confirm
--exploration-recorded --questions <letters>`. **CPU only, inside the analysis container.**

**What had been seen when this was written (stated, because it is what suggested A and B).**
The fifth start's forward ledger, exported 2026-12-03 (`paper_trades_20261203.csv`), broken
down by pair, side, confidence quartile and entries-per-hour on the `flat_size` and
`explore_cov05` arms — TEXTURE, never a registered reading: BTC −21 / −22 net bps a trade at
the two cuts and ETH +3 / −15 against +16 … +131 on the ten others; the policy cut's top
confidence quartile +128 against ≤ +23 below it; 241 longs to 13 shorts. Therefore **the
forward ledger of the fifth start cannot confirm A or B**; the folds below can, and the sixth
start's ledger after them. Nothing of the fold dumps was opened for this section: no per-pair,
per-confidence or implied-volatility number on any fold has been computed.

**The three questions.** All three keep the incumbent's entries (`cli.WINNER_SPEC`: coverage
0.02 on the 240m head, hold 240, side from the model, no cap, the ⅓..5⁄3 ladder keyed on
`btc_absret_1d`) on era `walkforward_x8` — the twelve fold runs of the recipe that is served
(§10). Each is one change against that incumbent, each has its own gate, and a question whose
exploration gate fails closes there without F2/F3 being read for it.

* **A — the traded set: the call without BTC and ETH.** WALKFORWARD §9.3 measured that about
  40 % of an alt trade's gross is the BTC component and that the alts' beta to BTC is
  1.18–2.25, so a BTC or ETH trade earns roughly the market part alone against a cost that is
  not much lower (10.0 bps round trip against 11.1–16.1 on the others, at the verified fee).
  Arm A = the incumbent's trades whose pair is not `BTCUSDT` or `ETHUSDT`. Both pairs stay in
  the model's inputs, in the coverage cut's population and in the regime key; under
  serial-per-pair with no cap the other ten pairs' trades are untouched, so the arm is an
  exact subset, not a re-simulation (checked: A's trades + the dropped trades = the
  incumbent's, count and Σ to 1e-9). 🔴 The set {BTC, ETH} is fixed here by the §9.3 argument
  (the two lowest-beta, market-defining pairs); no other pair may be dropped or added on any
  outcome, and the per-pair table the harness prints is information only — per-pair results
  are not seed-stable (NEXT_TRAINING_PLAN §1.3: "there is no per-pair story in this data").
* **B — the ladder keyed on the trade's own confidence.** Same entries; size
  `(q + 1) / 3`, q = the quintile of the bar's 240m confidence **among the fold-seed's gated
  bars** (confidence ≥ the fold-seed's own 0.02 cut, regime value present — the incumbent's
  selected population, bars not trades), edges at [0.2, 0.4, 0.6, 0.8]. Why not a re-proposal:
  M3-3's S2 sized by a *fitted* score inside a learned policy that also changed the entries
  (closed three times); X3 sized by a fitted magnitude and excluded confidence on purpose; R1
  reads the cut level as a subset. A hand-written ladder on the model's own rank, on the
  incumbent's entries, has not been run.
* **C — the ladder keyed on implied volatility.** Same entries; the incumbent's mapping
  exactly (quintile edges over the fold-seed's whole **bar** population, size `(q + 1) / 3`,
  the high quintile large) with the key = **Deribit's BTC volatility index (DVOL), the close
  of the last hourly candle that ended at or before the bar's `ts`** (candle start + 1 h ≤
  `ts`, so nothing after the bar is used whichever edge `ts` marks). Source:
  `public/get_volatility_index_data`, `currency=BTC`, `resolution=3600` — probed 2026-12-04
  from `fluxtrader-1`: rows at 2021-06-01, 2023-01-01 and 2026-11-01; 0 hits for "DVOL",
  "implied vol" or "Deribit" in `docs/` before today. The incumbent's key is the last 24
  hours' realised move; this is the options market's forecast of the next 30 days'. A bar
  with no key keeps the incumbent's size (counted; over 10 % of either fold's trades stops
  the run, as §9.6 Amendment 1).

**The statistic, fixed now.** For each question, **arm − incumbent, net bps per unit of
notional**, day-clustered on exit days, by `walkforward.paired_notional_diff_bps` — §9.6's
statistic. For B and C the fee cancels exactly (same trades, same cost per unit of notional).
For A it does not, because the dropped pairs are the cheapest: A is read **net of the
per-pair measured round-trip cost the live rule charges** (`ExecCost`: M3_4's `C_taker` + 2.0
bps of fee correction — BTC 10.017, ETH 10.057, HYPE 11.125, SOL 11.242, ZEC 11.448, DOGE
11.538, XRP 11.075, LINK 12.754, 1000PEPE 13.263, AVAX 13.401, ADA 15.733, WLD 16.060),
transcribed into the harness as a constant and checked against `exec_cost.ex` by a test;
the same contrast at a uniform 14 is printed for information. **Reported, not deciding:** each
arm's net per notional at 14 / 11.84 / 5, mean size, max drawdown per fold, the flat arm on
the same entries and E (incumbent − flat), B − flat and C − flat, the per-trade diffs; for A
the dropped trades' own net per notional with its interval, the long / short counts and the
per-pair table.

**Harness checks, before any contrast is read.** (1) `btc_absret_1d` through the overlay path
reproduces the incumbent SIZED arm exactly on every fold-seed (§9.6's check, 1e-9). (2) A's
partition, as above. (3) DVOL: hours present ≥ 99 % of the hours of each loaded fold window,
the longest gap printed. Any failure is fixed first; the registration does not move.

**Exploration gate, per question (F0 + F1).** Passes iff the pooled contrast is **> 0** and
positive on the **median seed-number**. The stage prints the forecast MDE for the
confirmation shape (SE × √(D_F0+F1 / 304) × z, 304 = §10.8's recorded F2+F3 day-clusters).

**Confirmation criterion, per question (F2 + F3, once).** **CONFIRMED iff** the pooled
day-clustered lower bound of the contrast is **> 0 at z = 2.394** — three questions are
registered together, so each is held to 98.33 % two-sided whether or not the others reach
this stage — **and** the contrast is positive on the median seed-number. NOT CONFIRMED is
"not detectable at this power" unless the interval excludes a named effect (E for B and C).

**What each outcome licenses — and nothing more.** CONFIRMED licenses *writing* a
served-change registration under M3_PROTOCOL §8.3 whose own gate is read on the forward
ledger (the sixth start's), as §4.4 / §4.6 / §4.7 of M3_5 were. For **A** that registration
must carry the dropped trades' own net: if it is above zero, dropping them raises the average
and lowers the total, and the change is argued only where slots or capital bind (the pilot),
not for the paper arm. For **B** and **C** the ladder edges would be re-derived on the served
checkpoint's own split (C4), and C needs a DVOL poll in the collector — engineering this
section does not build. Gate not passed or NOT CONFIRMED closes that question on the folds:
🔴 no second pair set, confidence mapping, volatility index (ETH's, a term-structure slope, a
premium over realised) or resolution on F2/F3. Nothing served changes on any outcome.

**Contamination, stated.** These calendar days have been read before: F0+F1 by §9.1–§9.9's
explorations on the banked era and by §10's W-criteria on this one; F2+F3 by §3/§7, §9.2,
§9.7 and §10. A confirmation here is one more look at days that have been looked at; that is
why CONFIRMED licenses a forward gate and not a deploy.

**Expectation, recorded before any number.** **A: small positive on the contrast, not
detectable at confirmation** — the dropped trades are about a quarter of the ledger and the
SE of a difference of sub-samples is wide; the dropped trades' own net near zero rather than
clearly negative. **B: FLAT** — within the traded top 2 % the val family is not monotone
(the banked 5m family's pooled gross +19.4 at coverage 0.01 against +22.0 at 0.02, M3_PLAN §1.3) and the forward R1 has
spanned zero at every reading; the forward quartile that suggested it is 64 trades. **C: FLAT
more likely than not** — the regime observable has changed sign across eras (BOOK_ERA_PLAN
§R.1; R2 at readings #2–#4), and an index that moves over weeks has few independent values
inside a five-month fold. A ladder-sized gain (E) on B or C would be a surprise.

**Commands.**

```sh
./scripts/m3.sh -m m3 validate                                   # C3: must pass first
./scripts/m3.sh tests/test_pairkey.py                            # the harness on planted dumps
./scripts/m3.sh -m m3 pairkey --fetch-dvol                       # Deribit -> output/dvol/btc_dvol_1h.csv (sha256 printed)
M3_ERA=walkforward_x8 ./scripts/m3.sh -m m3 pairkey --stage explore 2>&1 | tee logs/x25_explore_$(date -u +%Y%m%d).log
# record the checks, the three tables, the MDE forecasts and each gate verdict in this section
M3_ERA=walkforward_x8 ./scripts/m3.sh -m m3 pairkey --stage confirm --exploration-recorded --questions <passed> 2>&1 | tee logs/x25_confirm_$(date -u +%Y%m%d).log
```

**Needed from Vadim: nothing** until the read. Claude builds, runs and reads it.

### 9.11 X30 — the market call traded on the whole basket instead of pair by pair, on the served recipe's folds: the registration — 🟢 CLOSED 2026-12-22 at the exploration gate (pooled +7.4 per notional, on one seed-number of three; F2/F3 not read)

**EXPLORATION, read 2026-12-22 from `logs/x30_explore_20261222.log` (harness `a9ff404`, written
after the registration's commit `1bbc776`; `m3 validate` PASS; `tests/test_basketcall.py` 8
green).** Checks on all six fold-seeds: (1) PASS — `OWN` equals `pairkey`'s kept ten exactly
(|Δ| 0) and counts 1,648 (F0) and 968 (F1), §9.10's; (2) PASS — 11,640 gated pair-bars of
581,988 on 970 basket bars in every fold-seed, twelve members at each, one side and one
confidence; (3) PASS; (4) PASS, 10 of 10 pairs.

| net per notional at per-pair cost | F0 (169 days) | F1 (169 days) | **F0+F1 pooled** |
|---|---:|---:|---:|
| `OWN` — each pair on its own cut | +4.88 (n 1,648, 941 long / 707 short) | +81.16 (n 968, 952 / 16) | +37.02 [−3.25, +77.29], n 2,616, 245 exit days |
| `AVG` — the averaged call | +10.55 (n 1,830, 1,030 / 800) | +87.79 (n 1,200, 1,200 / 0) | +44.44 [−11.35, +100.24], n 3,030, 107 exit days |
| **`AVG` − `OWN`** | +5.67 [−20.07, +31.41] | +6.63 [−33.56, +46.83] | **+7.42, 95 % [−15.87, +30.71]**, se 11.88, 247 clusters |
| per calendar day (the guard): `AVG` / `OWN` / D | +47.4 / +17.9 / +29.5 [−80.4, +139.4] | +308.2 / +216.9 / +91.3 [−101.1, +283.8] | +178.3 / +117.8 / **+60.6 [−50.5, +171.6]** — holds |

Seed-numbers: s1 **−42.77** / s2 **+100.43** / s3 **−35.04** → median **−35.04**. Forecast for
the confirmation shape: SE 10.71, MDE at z 2.241 = 24.0. For information: at a uniform cost
+7.58 [−15.70, +30.86]; against the twelve-pair incumbent +15.61 [−13.33, +44.55]; mean size
1.339 against 1.229; max drawdown (at 14 bps) −4.16 against −2.81; distinct entry days 108
against 244. **Only 57 of `AVG`'s 3,030 trades (1.9 %) share a seed, pair and entry bar with
an `OWN` trade**; at `AVG`'s gated bars the number of the ten pairs clearing their own cut is
0 on 14 % of bars, 1–3 on 48 %, 4–6 on 32 %, 7–10 on 6 %.

**Exploration gate: NOT PASSED** — pooled > 0 and the guard holds, but the median seed-number
is negative. **X30 closes here; F2 + F3 are not read for it.** **In plain terms:** entering all
ten pairs when the averaged forecast is at its most confident earns about the same per unit
traded as entering each pair on its own forecast — +7 bps better pooled, inside ±23, and the
whole of that +7 comes from one training seed of three (s2 +100; the other two are −35 and
−43). It does trade more notional and made more per day on these two folds, with a drawdown
half again as deep and all of it on 108 days instead of 244; that per-day difference is also
inside its own interval. Nothing here distinguishes the two triggers, and at the forecast
power (a difference under 24 bps would not be detected on F2 + F3) a confirmation could not
have either. **Against the expectation** ("not detectable", 60 %): the verdict is the
expected one; the reason given for it was wrong — the two triggers do **not** share their
bars (1.9 % of entries coincide, and at one gated basket bar in seven no pair clears its own
cut), so they are two different sets of trades that pay about the same, not one set seen
twice. **What closes:** the averaged trigger on the folds. 🔴 No other weighting (volume,
beta, confidence), breadth threshold, coverage, member minimum or union of the two triggers,
on any fold. Nothing served changes. **What stays open and is not this question:** whether
two nearly disjoint trade sets of similar worth diversify each other is a portfolio question
(variance, not mean) that no registration here asks; it is a brainstorm item, not a lead, and
F0 + F1 have now been read for it.

*The registration as written on 2026-12-22 follows, unchanged, as the record of what was
fixed before the log was read.*

**Written 2026-12-22 on Vadim's "Yes, please go as recommended" (the 2026-12-22 brainstorm,
BACKLOG row X30), before any line of the harness exists and before any number of this section
was computed.** Harness `ml/train/m3/basketcall.py`, run as `M3_ERA=walkforward_x8
./scripts/m3.sh -m m3 basketcall --stage explore` and then, only if the exploration gate
passed and its table is recorded here, `--stage confirm --exploration-recorded`. **CPU only,
inside the analysis container. Nothing served changes on any outcome.**

**In plain language.** Today a pair is entered when *its own* four-hour forecast is among the
most confident 2 % of bars. §9.3 measured that what the model gets right is mostly the
market's direction, and §9.10 A confirmed that the two pairs that *are* the market earn
nothing after cost while the ten others carry the result. So the twelve forecasts at a bar are
twelve noisy readings of one thing. This asks whether the *average* of the twelve is the
better trigger: when the averaged forecast is among its most confident 2 % of bars, enter
every one of the ten non-BTC/ETH pairs in the averaged direction — same hold, same size
ladder, same costs, one position per pair — and compare what that earns with what the same
ten pairs earn on their own triggers.

**What had been seen when this was written (stated, because it is what suggested it).** X28's
prerequisite 2 (NEXT_TRAINING_PLAN §2 X28, `logs/x28_control_20261209.log`): on the served
family's six full-window dumps (validation 2025-12-14 → 2026-09-09 — **F0's calendar**), the
averaged call at its top 2 %, booked on every member at every gated bar, reads +25.05 bps
gross (seed sd 17.4) against +17.5 for the per-pair cut. That is a per-(bar, pair) mean with
no one-position-per-pair rule, no ladder and no cost, on one window; it has never been a
ledger. **So F0 cannot be read as clean here; the exploration can close this question and
cannot establish it.** Nothing of the fold dumps was opened for this section. X28's own
licence named "how a market-level call is traded through the pairs" only for X28's model,
which closed FLAT; this is the served recipe's own averaged call, and `grep` of `docs/` finds
no ledger, breadth key or count-of-pairs trigger anywhere.

**The arms — the list is the registration.** Era `walkforward_x8` (the twelve fold runs of the
served recipe, §10). Both arms: hold 240, both sides, no cap, serial per (fold-seed, pair),
the ⅓..5⁄3 ladder on `btc_absret_1d` exactly as `cli.WINNER_SPEC`, read **net of the per-pair
measured round-trip cost** (`pairkey.PAIR_COST_BPS`, §9.10 A's table).

* **`OWN` (the comparator) — §9.10 A's kept ten:** the incumbent's trades (`WINNER_SPEC`,
  coverage 0.02 on each pair's own 240m confidence over the fold-seed's twelve-pair bar
  population) whose pair is not `BTCUSDT` or `ETHUSDT`.
* **`AVG` (the arm) — the averaged call.** At each bar of a fold-seed dump, over the pairs
  with a 240m row there (the members; a bar with fewer than **nine** is not a basket bar and
  cannot be entered — X28's rule): `p̄` = the mean of the members' `p_up`; side = long iff
  `p̄` > 0.5; confidence = 0.5 + |`p̄` − 0.5|. Every member row of the bar gets that side and
  that confidence, and the **unchanged backtester** (`backtest.run`, `WINNER_SPEC`, coverage
  0.02, tie-inclusive, over the fold-seed's pair-bars) is run on it — so the gated bars are
  the top 2 % of basket bars, every member is signalled at each, and a pair already in a
  position ignores the signal. Then the BTC and ETH trades are dropped, as in `OWN` (an exact
  subset under serial-per-pair with no cap). BTC and ETH stay in the average, in the cut's
  population and in the regime key. 🔴 The member minimum, the equal weights, the coverage
  0.02 and the dropped set are fixed here; no other weighting (volume, beta, confidence), no
  breadth threshold ("at least k pairs agree"), no other coverage and no union of the two
  triggers may be tried on any fold on any outcome.

**The statistic, fixed now.** **`AVG` − `OWN`, net bps per unit of notional**, day-clustered on
exit days over the union of the two arms' days, by `walkforward.paired_notional_diff_bps` on
ledgers net of the per-pair cost — §9.10 A's statistic. **And a guard, because the two arms
take different trades and "better per trade, less money" is not an improvement:** each arm's
net P&L per calendar day (Σ net × size by exit day, the three seed-numbers averaged, over
every calendar day of the stage's fold windows); the guard holds iff `AVG`'s pooled daily
mean is **not below** `OWN`'s (point estimates). **Reported, not deciding:** each arm's trade
count, long / short split, mean size, gross and net per notional with its interval, max
drawdown per fold; the daily difference with its day-level interval (X18's `D`; its power is
known to be poor, §9.9); the share of `AVG`'s trades whose (pair, entry bar) is also an `OWN`
trade and the net per notional of the shared and the unshared parts of each arm; at `AVG`'s
gated bars, how many of the ten pairs clear their own cut (the distribution); the same
contrast against the full twelve-pair incumbent and at a uniform 14 bps.

**Harness checks, before any contrast is read.** (1) `OWN` reproduces §9.10's recorded kept
ten on every fold — F0 1,648 and F1 968 trades at exploration, F2 1,785 and F3 1,788 at
confirmation — from the same code path as `pairkey` (count and Σ size, Σ signed_ret to 1e-9
against `pairkey.score_seed`). (2) On every fold-seed, `AVG`'s gated pair-bars equal
`round(0.02 × pair-bars)` within the tie rule, every gated bar has at least nine members, and
all member rows of a gated bar carry one side and one confidence. (3) Every `AVG` trade's
side equals the sign of its bar's `p̄` − 0.5 recomputed from the raw dump, and its `fwd_ret`
is the pair's own. (4) `AVG` trades fall on all ten pairs in every fold-seed whose dump holds
them. Any failure is fixed first; the registration does not move.

**Exploration gate (F0 + F1).** Passes iff the pooled contrast is **> 0**, it is positive on
the **median seed-number**, and the daily guard holds. The stage prints the forecast MDE for
the confirmation shape (SE × √(clusters / 304) × z).

**Confirmation criterion (F2 + F3, once).** **CONFIRMED iff** the pooled day-clustered lower
bound of the contrast is **> 0 at z = 2.241**, the contrast is positive on the median
seed-number, and the daily guard holds on F2 + F3. z = 2.241 because this brainstorm registers
two questions that could each license a served change (this one and X31-B, the trades without
the shorts) — each is held to 97.5 % two-sided whether or not the other reaches this stage.
NOT CONFIRMED reads "not detectable at this power" unless the interval excludes the
exploration's point estimate.

**What each outcome licenses — and nothing more.** CONFIRMED licenses *writing* a
served-change registration under M3_PROTOCOL §8.3 whose own gate is read forward: the engine's
`policy_bars` rows hold every pair's side and confidence at every bar, so the averaged trigger
is a counterfactual arm on the running ledger with no deploy, as R5 and R6 are. Gate not
passed or NOT CONFIRMED closes the averaged trigger on the folds. Nothing served changes on
this read.

**Contamination, stated.** F0 as above (the +25.05 was seen on its calendar). F0 + F1 were read
by §9.1–§9.10's explorations and §10's W-criteria; F2 + F3 by §3/§7, §9.2, §9.7, §10 and
§9.10 A — none of them for an averaged trigger. A confirmation is one more look at days that
have been looked at; that is why it licenses a forward gate and not a deploy.

**Expectation, recorded before any number.** **Not detectable: about 60 %** — the arms share
their best bars (when the market call is strong most pairs clear their own cut too), so the
contrast lives on the unshared trades and its SE will be several times §9.10 A's 1.6; the
+25.05 against +17.5 that suggested it is half a seed sd. **Gate passed and confirmed: about
25 %. `AVG` worse: about 15 %** — averaging also discards whatever pair-specific information
the per-pair cut uses, and enters the laggards of a move with the leaders. Expected texture:
`AVG` trades in bursts (ten entries on one bar), fewer distinct days than `OWN`.

**Commands.**

```sh
./scripts/m3.sh -m m3 validate                                   # C3: must pass first
./scripts/m3.sh tests/test_basketcall.py                         # the harness on planted dumps
M3_ERA=walkforward_x8 ./scripts/m3.sh -m m3 basketcall --stage explore 2>&1 | tee logs/x30_explore_$(date -u +%Y%m%d).log
# record the checks, the table, the MDE forecast and the gate verdict in this section
M3_ERA=walkforward_x8 ./scripts/m3.sh -m m3 basketcall --stage confirm --exploration-recorded 2>&1 | tee logs/x30_confirm_$(date -u +%Y%m%d).log
```

**Needed from Vadim: nothing** until the read. Claude builds, runs and reads it.

---

### 9.12 X31 and X31-B — is the fold result timing or being on the right side of a drifting market, and do the short trades earn anything: the registration — 🟢 READ 2026-12-22: A = TIMING on F2+F3 (G +43.7, the week's drift −1.5, T +45.2 [+27.6, +62.8]); B (without short entries) NOT CONFIRMED (+2.50 [−0.64, +5.64])

**CONFIRMATION, read 2026-12-22 from `logs/x31_confirm_20261222.log` — once, after the
exploration block below was committed (`f144d4e`).** Checks (1)–(3) PASS on both folds (F2
2,090, F3 2,064; 3,778 long / 376 short; exact control against the drawn one F2 +5.67 / +5.52
± 0.44, F3 −8.26 / −8.36 ± 0.49; no trade without a control; `LONG` identical to the
incumbent on the 19 + 32 groups without an incumbent short).

*A — the random-entry control.*

| bps per unit of notional | G (gross) | P (the control) | **T = G − P** |
|---|---:|---:|---:|
| F2 (164 days) | +45.31 [+18.07, +72.55] | +5.67 [−1.39, +12.72] | +39.64 [+13.38, +65.91] |
| F3 (140 days) | +42.24 [+18.07, +66.42] | −8.26 [−16.70, +0.18] | +50.50 [+27.15, +73.85] |
| **F2+F3 (304 days, n 4,154)** | **+43.74 [+25.62, +61.86]** | **−1.46 [−7.23, +4.31]** | **+45.20, 95 % [+27.59, +62.81]**, se 8.98 |
| s1 / s2 / s3 | +30.66 / +42.66 / +62.17 | +2.31 / −3.06 / −4.62 | +28.35 / +45.71 / +66.80 |
| longs (n 3,778) | +46.14 | −0.35 [−6.69, +6.00] | +46.49 [+27.54, +65.44] |
| shorts (n 376) | +15.19 [−18.98, +49.37] | −14.69 [−22.68, −6.69] | +29.88 [−5.12, +64.88] |
| the kept ten | +49.57 | −1.21 | +50.78 [+32.54, +69.03] |
| window ±12 h | +44.71 | −40.49 [−51.73, −29.25] | +85.20 [+70.51, +99.89] |
| window = the whole fold | +43.74 | +5.41 [+5.10, +5.71] | +38.34 [+20.18, +56.49] |

G net of the per-pair cost +31.61 [+13.50, +49.72]. **Verdict A: TIMING** (T's lower bound
+27.59 > 0; T +45.20 ≥ G / 2 = +21.87). **In plain terms:** on the two decision folds the
rule's trades earned +43.7 bps gross per unit traded; the same positions opened at an
arbitrary moment of the same week would have earned −1.5 — nothing. The whole of the
certified result is the choice of moment, on every seed and on both folds. The friendliest
baseline for the "it was just long in a rising market" reading — the same positions held at
the fold's average, the buy-and-hold line — is +5.4, an eighth of the gross, and F2 (the
rising window, §6.0) carries all of it (+5.7 at the week's scale against F3's −8.3). At the
scale of a day the control is strongly *negative* (−40): the rule enters against the last
day's move and is paid in the four hours after — the same shape as on F0 + F1. **Against the
expectation:** TIMING was the 55 % side and is the verdict; the texture expected with it (a
clearly positive control on F2) is much weaker than expected (+5.7, interval spanning zero).
**What it licenses:** nothing served and no registration; §10.8's certified number keeps its
reading. **What it does not say:** nothing about forward days (the forward ledger is read
against costs by its own registered readings), and nothing about *why* the entries are well
timed — a rule that buys the last day's fall and is paid over four hours is also what a
short-horizon reversal premium looks like, and how much of T a plain "enter against the last
day's move" rule with no model would earn has not been measured (the momentum-side control
of M3_PROTOCOL §3.2 is its mirror image and ran once, on the old family). That is a new
question, not a re-run of this one. 🔴 Closed with it: a second window as primary, any filter
built from the control.

*B — without short entries.*

| `LONG` − incumbent, net per notional at per-pair cost | F2 (164 clusters) | F3 (140) | **F2+F3 pooled (304)** | s1 / s2 / s3 → median |
|---|---:|---:|---:|---:|
| without short entries | +5.96 [−1.91, +13.82] | −0.05 [−0.15, +0.05] | **+2.50, 95 % [−0.64, +5.64], z 2.241 [−1.09, +6.09]**, se 1.60 | +0.00 / +2.72 / +10.16 → +2.72 |

`LONG` 3,781 trades against 4,154. Net per notional at per-pair cost: **the incumbent's
shorts (n 376) +1.74 [−32.50, +35.97]**, its longs (n 3,778) +34.12 [+14.53, +53.72]; three
freed longs. Per calendar day `LONG` +148.5 against +149.1, D −0.6 [−13.2, +12.0]. **Verdict
B: NOT CONFIRMED** (lower bound at z 2.241 = −1.09). **In plain terms:** the short trades on
the decision folds earned about nothing after cost (+1.7, anywhere between −32 and +36), so
leaving them out lifts the average by 2.5 bps and changes the money made per day by nothing
(−0.6); neither is distinguishable from zero. Not detectable at this power — which was the
55 % expectation. **One sentence of the registration was wrong and is corrected here, not
edited below:** it said F2 holds almost no shorts and the confirmation would be F3's; on
this era it is the other way round (F2 375 shorts, F3 one) — §6.0's note describes the
banked era's F2 models, not the served recipe's. The statistic does not depend on it.
**What closes:** the side question on the folds — 🔴 no shorts-only arm, side-specific cut
or coverage, per-pair or regime-conditioned side rule. Nothing served changes.

**EXPLORATION, read 2026-12-22 from `logs/x31_explore_20261222.log` (harness `ddf0407`, written
after the registration's commit `7646616`; `m3 validate` PASS; `tests/test_drift.py` 8 green).**
Checks: (1) PASS — the incumbent is §9.10's (F0 2,080, F1 1,441; 2,666 long / 855 short);
(2) PASS — the exact control against the seeded 200-draw one: F0 −11.58 against −12.27 ± 0.39,
F1 −16.79 against −15.99 ± 0.50; whole-fold identity exact on six fold-seeds; no trade without
a control; (3) PASS — `LONG` holds no short and equals the incumbent on all 28 (fold-seed,
pair) groups that have no incumbent short (all in F1; every F0 group has one).

*A on F0 + F1 — recorded, gates nothing, not the verdict.*

| bps per unit of notional | G (gross) | P (the control) | **T = G − P** |
|---|---:|---:|---:|
| F0 (168 days) | +18.34 [+2.46, +34.22] | −11.57 [−16.69, −6.46] | +29.92 [+15.35, +44.48] |
| F1 (108 days) | +67.02 [−0.23, +134.27] | −16.79 [−22.76, −10.81] | +83.80 [+15.66, +151.94] |
| **F0+F1 (276 days, n 3,521)** | **+40.75 [+8.11, +73.39]** | **−13.97 [−17.91, −10.04]** | **+54.72 [+21.75, +87.69]**, se 16.82 |
| s1 / s2 / s3 | +46.09 / +30.03 / +46.51 | −12.22 / −11.78 / −17.95 | +58.31 / +41.80 / +64.46 |
| longs (n 2,666) | +49.95 | −13.06 [−17.85, −8.26] | +63.01 [+21.83, +104.18] |
| shorts (n 855) | +7.10 [−29.41, +43.61] | −17.33 [−28.75, −5.92] | +24.43 [−5.93, +54.80] |
| the kept ten | +49.63 | −14.23 | +63.85 [+23.55, +104.15] |
| window ±12 h | +40.82 | −46.23 [−62.28, −30.18] | +87.05 [+55.84, +118.27] |
| window = the whole fold | +40.75 | −0.99 [−1.80, −0.19] | +41.74 [+8.94, +74.55] |

G net of the per-pair cost +28.83 [−3.79, +61.46]. On these two folds the words would read
TIMING. **What the table says, and what was not expected:** the control is *negative* on both
folds, every seed and both sides — a position on the trade's side opened at an arbitrary
moment of the same week lost 14 bps per four hours, and of the same day (±12 h) 46. The rule
does not ride the week's drift; it enters against the recent move (long into a falling week,
short into a rising one) and the four hours after its entry go its way. The whole-fold line
(−1) says the folds themselves had no drift to ride. The recorded expectation named a
*positive* control on rising windows; on F0 + F1 it is the opposite sign.

*B on F0 + F1.*

| `LONG` − incumbent, net per notional at per-pair cost | F0 (168 clusters) | F1 (108) | **F0+F1 pooled (276)** | s1 / s2 / s3 → median |
|---|---:|---:|---:|---:|
| without short entries | +9.85 [−8.99, +28.70] | +0.38 [−1.07, +1.82] | **+9.97 [−2.71, +22.66]**, se 6.47 | +5.19 / +2.62 / +25.93 → **+5.19** |

`LONG` 2,683 trades against 3,521. For information, net per notional at per-pair cost: the
incumbent's shorts (n 855) −5.86 [−42.36, +30.63]; its longs (n 2,666) +38.32 [−2.17,
+78.82]; the longs `LONG` takes and the incumbent could not (n 25) +84.75; the incumbent
longs `LONG` does not take (n 8) +33.04. Per calendar day: `LONG` +133.6 against +125.6, D
+8.1 [−27.7, +43.8]. Forecast for the confirmation: SE 6.17, MDE at z 2.241 = 13.8.
**Exploration gate: PASSED** (pooled > 0, median seed-number > 0) — F2 + F3 are read for B,
once, with A. The shorts' own net is not distinguishable from zero in either direction; F1
holds 27 of them, so this is F0's reading.

*The registration as written on 2026-12-22 follows, unchanged.*

**Written 2026-12-22 on Vadim's "Yes, please go as recommended" (the 2026-12-22 brainstorm,
BACKLOG rows X31 and X31-B), after §9.11 was read and closed and before any line of this
harness exists or any number of this section was computed.** Harness `ml/train/m3/drift.py`,
run as `M3_ERA=walkforward_x8 ./scripts/m3.sh -m m3 drift --stage explore` and then `--stage
confirm --exploration-recorded --questions A` (or `A,B` if B's exploration gate passed and is
recorded here). **CPU only, inside the analysis container. Nothing served changes on any
outcome.**

**In plain language.** *A (X31).* The folds certify that the rule's trades made money. They
were mostly long (3,778 long to 376 short on F2 + F3) in windows where the market mostly rose,
and nobody has asked the obvious question of that number: how much would the same positions —
same pair, same side, same size, same four hours' length — have made if they had been opened
at an arbitrary moment of the same week instead of the moment the model chose? What is left
after subtracting that is what the model's *timing* earned; the rest is what being on that
side of that pair in that week earned by itself. *B (X31-B).* Separately: the rule takes short
entries too, far fewer. Would it have done better taking none?

**What had been seen when this was written.** The long / short counts per fold (§9.10; §6.0's
note that F2's model is close to long-only in a rising window; §9.11's log printed them again
today: F0 1,252 / 828, F1 1,414 / 27). §9.3's diagnostic on F0 + F1: of the non-BTC trades'
+40.14 gross per notional, +16.08 is BTC's move over the *same* four hours — the market part
of the call, which is still timing and is not this question. On the one-split old family
only (M3_2_RESULTS_REPAIRED D2 / D3; M3_PROTOCOL §3.3): a buy-and-hold line, a momentum-side
control, and +18.1 long against +2.7 short at taker, named there "a hypothesis for a future
pre-registration". The fifth start's forward ledger: 241 longs to 13 shorts (texture). **No
drift baseline and no net by side has been computed on any fold;** `grep` of `docs/` finds no
placebo or random-entry control.

**A — the matched random-entry control.** Population: the incumbent's trades (`cli.WINNER_SPEC`
on era `walkforward_x8`, twelve pairs — the ledger §10.8 certified). For trade *i* (pair *p*,
side *s*, size *z*, entry bar *t*): its **control** is the expected signed return of a
position of the same pair, side, size and 240-minute hold entered at a bar drawn uniformly
from pair *p*'s bars of the same fold-seed dump with `ts` in **[t − 3.5 days, t + 3.5 days)**
— `s · z · m`, *m* the mean of the pair's 240m `fwd_ret` over those bars. The expectation is
computed exactly (the window mean); 1,000 draws would estimate the same number with noise,
and a seeded draw is used only as a harness check. A window cut by the fold's edge is
one-sided there; a trade whose window holds fewer than 288 bars has no control and is
counted (over 5 % of either fold's trades stops the run).

*The statistic, fixed now.* Per unit of notional, day-clustered on exit days
(`walkforward.notional_ratio_bps`), pooled over the stage's folds and seeds: **G** = Σ
signed return / Σ size (the certified gross), **P** = Σ control / Σ size, **T = G − P**, its
standard error taken on the per-trade differences (signed return − control). The fee is the
same on a trade and its control and cancels.

*The verdict words, read on F2 + F3 pooled (the folds §3 and §10 decide on):*
**TIMING** iff T's 95 % lower bound > 0 **and** T ≥ G / 2. **TIMING, BUT HALF OR MORE IS
DRIFT** iff the lower bound > 0 and T < G / 2. **NOT DISTINGUISHED FROM DRIFT** iff the lower
bound ≤ 0. z = 1.96: this is a measurement that licenses no served change. *Reported, not
deciding:* G, P and T per fold and per seed-number; the same on the kept ten (§9.10 A) and by
side (a short's control is minus the pair's drift, so the two sides' T answer different
things and are never compared as a rule); the same with the window at ±12 hours and at the
whole fold (the buy-and-hold line); G net of the per-pair cost beside T.

*Stages.* F0 + F1 first (§9.0 rule 2): it proves the harness on real dumps and is recorded,
and **it gates nothing** — nothing is chosen between the stages; the window, the statistic
and the verdict words are the ones above whatever F0 + F1 show. Then F2 + F3, once.

*What it can and cannot say.* The control's window is centred — it uses bars after the entry
— so it is an attribution of a past result, not a rule anyone could trade; and a control that
averages a week contains about 2.4 % of the trade's own return (48 overlapping bars of about
2,016), which pulls T towards zero by that much. A week is a choice: timing against a slower
drift is credited to timing, timing inside a day against the week's drift is too; the ±12 h
and whole-fold rows show how much the answer moves.

*What each outcome licenses — and nothing more.* Nothing served and no new registration.
**TIMING:** §10.8's certified number keeps its reading. **The other two:** the certified
number is quoted from then on with P beside it ("of which the week's drift on the same side:
…") in BACKLOG's handoff and REAL_MONEY_TRACK wherever it is used as evidence of an edge;
the forward readings are unchanged (they are read against costs, not against drift). 🔴 No
second window as the primary, no filter built from the control (it needs future bars), no
re-run on another population.

*Expectation, recorded before any number.* **TIMING: about 55 %; half or more is drift, or
not distinguished: about 45 %.** F2's window rose and its model was close to long-only, so P
there should be clearly positive; F3 (2024-11 → 2025-04) fell from January and should carry
most of T. A T near G on F3 and well under G on F2 is the expected texture.

**B — the trades without the shorts.** Arm **`LONG`**: `WINNER_SPEC` with `sides="long"` —
the backtester's own filter, applied after the coverage cut and before the simulation, so a
gated short bar is simply not entered and the pair is free for a later long. This is the rule
a served change would run, **not** the incumbent's ledger with the short rows deleted (under
one position per pair a removed short can free a long the incumbent could not take); the
deleted-rows decomposition is reported beside it. Comparator: the incumbent.

*The statistic, fixed now.* **`LONG` − incumbent, net bps per unit of notional at the
per-pair measured cost** (`pairkey.PAIR_COST_BPS`), day-clustered on exit days over the union
of days, by `walkforward.paired_notional_diff_bps` — §9.10 A's statistic. *Reported, not
deciding:* the incumbent's short trades' own net per notional with its interval and count,
the longs' own, the freed longs (in `LONG`, not in the incumbent) with theirs; each arm's net
P&L per calendar day and their difference (§9.11's guard series — here information, because
§9.10 A's shape carries the dropped trades' own net into the licence instead); per fold and
per seed-number.

*Exploration gate (F0 + F1).* Passes iff the pooled contrast is **> 0** and positive on the
**median seed-number**. *Confirmation (F2 + F3, once).* **CONFIRMED iff** the pooled
day-clustered lower bound is **> 0 at z = 2.241** (§9.11's count: two questions of this
brainstorm could each license a served change) **and** the contrast is positive on the median
seed-number. F2 holds almost no shorts, so the confirmation is in effect F3's — stated, not a
reason to re-weight. NOT CONFIRMED reads "not detectable at this power".

*What each outcome licenses — and nothing more.* CONFIRMED licenses *writing* a served-change
registration (no short entry on the `policy`, `flat_size` and `live` arms) that must carry the
shorts' own net — if it is above zero the change raises the average and lowers the total —
and must state that a forward gate has almost no power at the live mix (13 shorts in 254
trades on the fifth start). Gate not passed or NOT CONFIRMED closes the side question on the
folds: 🔴 no shorts-only arm, no side-specific cut or coverage, no per-pair side rule, no
side rule conditioned on the regime or on the control of A.

*Expectation, recorded before any number.* **Not detectable: about 55 %; a small gain,
confirmed: about 30 %; the shorts earn their keep (contrast negative): about 15 %.**

**Harness checks, before any number is read.** (1) The incumbent reproduces §9.10's recorded
ledger: F0 2,080 and F1 1,441 trades, 2,666 long / 855 short (exploration); F2 2,090 and F3
2,064, 3,778 / 376 (confirmation). (2) A: on planted dumps the window mean equals a
brute-force mean; on the real dumps a seeded 200-draw Monte-Carlo control agrees with the
exact P within three of its own standard errors, and the control's mean over every bar of a
pair with the window at the whole fold equals that pair's mean `fwd_ret`. (3) B: `LONG` holds
no short; on every (fold-seed, pair) where the incumbent has no short, `LONG`'s trades equal
the incumbent's exactly. Any failure is fixed first; the registration does not move.

**Contamination, stated.** As §9.10 and §9.11: F0 + F1 and F2 + F3 have been read by every
earlier section, none for a drift baseline or a side contrast.

**Commands.**

```sh
./scripts/m3.sh -m m3 validate                                   # C3: must pass first
./scripts/m3.sh tests/test_drift.py                              # the harness on planted dumps
M3_ERA=walkforward_x8 ./scripts/m3.sh -m m3 drift --stage explore 2>&1 | tee logs/x31_explore_$(date -u +%Y%m%d).log
# record A's F0+F1 table and B's gate verdict in this section
M3_ERA=walkforward_x8 ./scripts/m3.sh -m m3 drift --stage confirm --exploration-recorded --questions <A | A,B> 2>&1 | tee logs/x31_confirm_$(date -u +%Y%m%d).log
```

**Needed from Vadim: nothing** until the read. Claude builds, runs and reads it.

---

### 9.13 X34 — how much of the fold result a plain "enter against the last day's move" rule earns with no model: the registration — 🟢 READ 2026-12-25 on F2+F3: incumbent − plain rule, net, +14.18 [−45.04, +73.40] — NOT DISTINGUISHED (the plain rule +17.4 net [−38.2, +73.1], −42 in F2 and +75 in F3; the incumbent +31.6 [+13.5, +49.7]); statistic 1's word A PLAIN REVERSAL IS PAID is hollow (its control loses by construction)

**CONFIRMATION, read 2026-12-25 from `logs/x34_confirm_20261225.log` — once, after the
exploration block and Amendment 1 below were committed (`0729d63`).** Checks (1)–(3) PASS on
both folds: the incumbent is the recorded ledger (F2 2,090, F3 2,064; 3,778 long / 376 short)
and its G / P / T reproduce §9.12's to the digit (+43.74 / −1.46 / +45.20); `REV` is one ledger
on the three seeds of each fold (F2 421 trades a seed, F3 426), none in a window's first 24
hours; the horizons compound to 2.5e-9 and 5.9e-9. `REV`'s cut: `|r24|` ≥ 11.62 % on F2, ≥
16.46 % on F3.

| bps per unit of notional | n | G (gross) | net at per-pair cost | P (the control) | T = G − P |
|---|---:|---:|---:|---:|---:|
| **incumbent, F2+F3 (304 days)** | 4,154 | +43.74 [+25.62, +61.86] | **+31.61 [+13.50, +49.72]** | −1.46 | +45.20 [+27.59, +62.81] |
| **`REV`, F2+F3 (154 days with a trade)** | 2,541 | +30.50 [−25.11, +86.10] | **+17.43 [−38.21, +73.07]**, se 28.39 | −46.82 [−59.19, −34.44] | +77.32 [+24.95, +129.68], se 26.72 |
| incumbent, F2 / F3 | 2,090 / 2,064 | +45.31 / +42.24 | +33.16 [+5.94, +60.39] / +30.13 [+5.97, +54.29] | +5.67 / −8.26 | +39.64 / +50.50 |
| `REV`, F2 / F3 | 1,263 / 1,278 | −29.14 [−73.15, +14.87] / +87.93 [−2.04, +177.90] | −42.28 [−86.32, +1.76] / +74.93 [−15.07, +164.94] | −49.73 / −44.01 | +20.59 [−18.85, +60.03] / +131.94 [+46.11, +217.78] |
| `REV` longs (after a fall) / shorts (after a rise) | 693 / 1,848 | +140.78 [+48.68, +232.87] / −20.50 [−81.48, +40.48] | | −18.29 / −60.01 | +159.06 / +39.51 |
| `REV`, the kept ten | 2,463 | +30.69 | | −47.17 | +77.86 [+24.92, +130.80] |
| `REV`, control window ±12 h / the whole fold | | | | −125.45 / −3.37 | +157.32 / **+33.87 [−21.00, +88.75]** |

| **D = incumbent − `REV`** | F2 (166 days) | F3 (148) | **F2+F3 pooled (314)** | by the incumbent's seed-number |
|---|---:|---:|---:|---:|
| net at per-pair cost (statistic 2) | +75.45 [+22.78, +128.11] | −44.80 [−139.14, +49.54] | **+14.18, 95 % [−45.04, +73.40]**, se 30.21 | +1.28 / +12.86 / +32.65 |
| gross | | | +13.24 [−45.95, +72.43] | |

Net P&L per calendar day (357 days): incumbent +149.1, `REV` +56.1, difference +93.0 [−102.7,
+288.7]. `REV`'s own net lower bound −38.21 (not above zero).

**Verdicts, as registered. Statistic 2: NOT DISTINGUISHED. Statistic 1: A PLAIN REVERSAL IS
PAID** (`T_REV` +77.32, lower bound +24.95, 171 % of the incumbent's T) — **and that word is
hollow, for the reason written down before these folds were loaded:** `REV`'s control loses by
construction (−46.8), so T is a loss avoided; what the rule *earned* is G +30.5 [−25.1, +86.1],
+17.4 after cost, +33.9 [−21.0, +88.8] against the whole-fold control — none distinguishable
from zero. The one-bar-stale row gives the same two words (G +25.39, net +12.32 [−39.24,
+63.88], D +19.30 [−36.78, +75.38]); no bounce is visible on these folds.

**In plain terms.** On the two decision folds a rule with no model — buy the pairs that fell
hardest over the last day, sell the ones that rose hardest, hold four hours — made about half
of what the model's rule made after costs (+17 against +32 per unit traded), and the two
cannot be told apart, because the plain rule's number could be anywhere from −38 to +73. It
is not one steady +17: **it lost in F2 (−42) and won in F3 (+75)**, the win is its longs after
crashes (+141 gross on 693 trades over 43 days; its shorts after rallies lose, −20), and one
exit day, 2024-12-10, is 41 % of its whole gross (without it: +5.5 net [−46.8, +57.7]). The
model's rule made +33 and +30 in the same two folds, and no single day is more than 9 % of
it. Over the four folds the plain rule's net is −23 / −8 / −42 / +75; the incumbent's
+6 / +56 / +33 / +30.

**The negative result, scrutinised as a positive one would be.**
- 🔴 **This read could not have said THE MODEL ADDS unless the plain rule had lost money, and
  that was visible before it ran.** D's standard error is 30.2 (the exploration forecast 20.5;
  F3's `REV` alone has se 46), so the smallest difference it could see is about 59 — nearly
  twice the incumbent's whole net (+31.6). Even on the forecast (40) a plain rule earning
  exactly nothing would have read NOT DISTINGUISHED. The forecast was printed and recorded and
  Claude did not say what it meant; it is said here. NOT DISTINGUISHED is therefore "the
  top-2 % plain rule is too noisy to compare", not "the model adds nothing".
- **Where the comparison has power, it goes the model's way — described rows, no word.** The
  plain rule taken on more bars is steadier and is clearly worse than the model on these
  folds: D against coverage 0.05 +36.23 [+2.96, +69.51], against 0.10 +36.86 [+10.84, +62.89],
  against every enterable bar +45.91 [+27.66, +64.16], against the 240-minute lookback +42.52
  [+6.78, +78.27]; those variants' own nets are −4.6, −5.3, −14.3 [−21.1, −7.5] and −10.9. The
  cut taken per pair is the one variant near the model (net +26.13 [−21.24, +73.50], D +5.48
  [−46.91, +57.87]) and as noisy as `REV`. None is a candidate (the 🔴 line).
- **The 14-bps lean** (§7.2) is against the model in every D above; the served model is
  stronger than a fold model by about that much.
- **Amendment 1's rows:** without `REV`'s largest day D is +24.96 [−32.22, +82.14]; without the
  incumbent's largest day (2025-06-23, 9 %) the incumbent's net is +28.06 [+11.22, +44.90] and
  D +11.36 [−47.61, +70.34]. The words do not change.
- F0 + F1, recorded and not a verdict, read THE MODEL ADDS (+44.09 [+3.66, +84.51]); the two
  stages do not contradict each other — the pooled F2 + F3 interval contains +44.

**The incumbent's own ledger against the last day's move (described; no re-simulation).** 3,117
of its 4,152 trades with an `r24` (75 %) are against the pair's last day, gross +38.25 [+18.56,
+57.94]; **the 1,035 that go *with* the last day's move earn more, +62.85 [+28.78, +96.91]** —
on F0 + F1 it was the other way (+43.4 against, +24.6 with). **Its own bars with the side
simply set against the last day earn +15.73 [−0.56, +32.02], against +43.73 with the model's
side** (F0 + F1: +33.8 against +40.7). Only 254 of its entry bars (6.1 %) are inside `REV`'s top
2 %, and those trades earn +220.68 [+131.52, +309.83] against +29.53 [+9.24, +49.82] for the
rest. So on the decision folds the model is not a relabelled "against the last day" rule: a
quarter of its trades go with the move and are its better ones, its choice of side is worth
about +28 on its own bars, and it rarely trades the extreme bars the plain rule lives on —
though when it does, those are its best trades. 🔴 That last line licenses no filter and no
size (the registration's 🔴 line; 61 days).

**Against the expectation.** Statistic 2: NOT DISTINGUISHED was the 50 % side and is the
verdict. Statistic 1's word was given 45 % and came out PAID, for a reason the expectation did
not foresee (the control). `REV`'s net lower bound above zero was given 20 % and did not
happen. Not expected at all: the plain rule's sign flipping between the two folds.

**What it licenses, as registered (NOT DISTINGUISHED).** Nothing served, no registration.
From now on the certified number is quoted with the plain rule's beside it wherever it is used
as evidence that the *model* has an edge — *"a rule with no model on the same folds: +17.4 net
[−38.2, +73.1], −42 in F2 and +75 in F3; the difference +14.2 [−45.0, +73.4] is not
distinguishable, on a test that could only have seen a difference near 59, and it leans about
14 bps against the model"* — and X32 / X33 are put to Vadim with that sentence. `REV`'s own net
lower bound is not above zero, so **no registration of the plain rule on other bars is
licensed.** 🔴 Closed with it: a lookback, coverage, lag or cut chosen from the described rows
(the per-pair cut included); a filter or size on the incumbent from `r24`, from its
with / against split or from the top-2 % bars; a re-run on another population or era; a
second, less noisy plain rule as the comparator after these numbers (that is choosing the
variant from the described rows).

**EXPLORATION, read 2026-12-25 from `logs/x34_explore_20261225.log` (harness `be4b552`, written
after the registration's commit `de1f376`; `m3 validate` PASS; `tests/test_reversal.py` 10
green, `tests/test_drift.py` green) — recorded, gates nothing, not the verdict.** Checks:
(1) PASS — the incumbent is the recorded ledger (F0 2,080, F1 1,441; 2,666 long / 855 short)
and its G / P / T reproduce §9.12's to the digit (+40.75 / −13.97 / +54.72); (2) PASS — `REV`
is one ledger on the three seeds of each fold (F0 380 trades a seed, F1 396), none in a
window's first 24 hours; (3) PASS — the horizons compound to 3.8e-9 and 6.3e-9. `REV`'s cut:
`|r24|` ≥ 11.58 % on F0 and ≥ 14.39 % on F1 (11,640 gated bars of 581,988 in each).

| F0 + F1 pooled, bps per unit of notional | n | G (gross) | net at per-pair cost | P (the control) | T = G − P |
|---|---:|---:|---:|---:|---:|
| incumbent | 3,521 | +40.75 [+8.11, +73.39] | +28.83 [−3.79, +61.46] | −13.97 | +54.72 [+21.75, +87.69] |
| **`REV`** | 2,328 | **−2.40 [−36.65, +31.84]** | **−15.26 [−49.47, +18.96]** | −37.52 [−47.94, −27.11] | +35.12 [+4.19, +66.04], se 15.78 |
| `REV`, F0 / F1 | 1,140 / 1,188 | −9.81 / +4.87 | −23.08 / −7.57 | −46.70 / −28.51 | +36.89 / +33.38 |
| `REV` longs (after a fall) / shorts (after a rise) | 702 / 1,626 | +30.31 / −18.95 | | −17.62 / −47.59 | +47.93 / +28.64 |
| `REV`, control window ±12 h / the whole fold | | | | −133.62 / −3.06 | +131.21 / **+0.66 [−33.53, +34.84]** |

**Statistic 2 on F0 + F1: D = incumbent − `REV`, net, +44.09 [+3.66, +84.51]** (se 20.62, 299
days; gross +43.15; F0 +29.13 [−15.87, +74.12], F1 +63.12 [−9.84, +136.08]; by the
incumbent's seed-number +49.60 / +33.45 / +49.60; per calendar day incumbent +125.6 against
`REV` −48.0). On these two folds the words would read **A PLAIN REVERSAL IS PAID** (statistic
1: `T_REV` 64 % of the incumbent's T, lower bound +4.19) and **THE MODEL ADDS TO THE PLAIN
RULE** (statistic 2). Forecast for F2 + F3 (304 days): SE of `T_REV` 15.65 (smallest effect
seen at z 1.96: 30.7); SE of D 20.45 (40.1).

**What the exploration says in plain words.** The plain rule, by itself, earned nothing on
these two folds: −2.4 gross per unit traded, −15.3 after cost, in either fold. The incumbent
earned +40.8 on the same days, and the difference is distinguishable from zero. `REV`'s trades
are not the incumbent's kind of trade: 70 % of them are shorts after a rise (the incumbent is
three-quarters long), and a third of its notional is ZEC (ZEC 32 %, WLD 19 %, 1000PEPE 11 %,
HYPE 9 %; BTC 1 %).

**🔴 Statistic 1 turned out to be a poor measure of this rule, and that is said here before
F2 + F3 are loaded (the registered word is still printed; it is Claude's design error, not a
finding).** `REV` selects bars *because* the pair has just moved hard against the side it
takes, so "the same side entered at a random bar of the same week" includes the bars of that
move and loses by construction (P −37.5 at ±3.5 d, −133.6 at ±12 h). `T_REV` = +35.1 is that
loss avoided, not money made: G is −2.4 and against the whole-fold control T is +0.66. The
readable numbers for "what does the plain rule earn" are G, the net, and the whole-fold row;
the word of statistic 1 is reported as registered and carries this sentence. (The same
mechanism is present in §9.12's P for the incumbent, 83 % of whose trades are against the
pair's last day — far milder there, −14.0 / −1.5, and §9.12's whole-fold row, T +41.7 / +38.3,
does not depend on it.)

**Described rows on F0 + F1 (none a candidate, none changes a word).**

| variant of `REV` | n | G | net | T | D = incumbent − variant, net |
|---|---:|---:|---:|---:|---:|
| signal one bar stale | 2,328 | +113.36 | +100.51 [−123.27, +324.29] | +151.01 [−71.65, +373.68] | −71.68 [−272.37, +129.00] |
| coverage 0.05 | 5,730 | −3.53 | −16.29 [−41.65, +9.07] | +23.11 | +45.13 [+6.67, +83.59] |
| coverage 0.10 | 11,394 | −1.11 | −13.80 [−31.26, +3.66] | +19.38 | +42.63 [+10.60, +74.66] |
| every enterable bar | 72,360 | +0.23 | −12.08 [−18.69, −5.47] | +7.75 | +40.91 [+9.01, +72.82] |
| cut per pair (2 % of each) | 2,496 | +20.70 | +8.45 [−27.24, +44.14] | +53.29 | +20.38 [−18.28, +59.05] |
| lookback 240 minutes | 4,470 | +16.00 | +3.28 [−38.28, +44.84] | +30.57 | +25.56 [−8.58, +59.69] |

- **The one-bar-stale row is one five-minute bar, not a bounce.** With the signal five minutes
  old the words would read NOT SEEN / NOT DISTINGUISHED, and the whole of the change is the
  bar that closed at 2025-10-10 21:15 UTC — the low of that evening's liquidation cascade. The
  stale variant opens eleven longs at that close (WLD +224 % over the next four hours,
  1000PEPE +108 %, ADA +89 %, AVAX +87 %, DOGE +70 %, LINK +59 %, XRP +48 %, HYPE +29 %):
  127,691 of the variant's 124,923 summed bps-units on F1 come from that one exit day. `REV`
  itself was already in those pairs from a bar or more earlier and held through the low.
  Without that day the stale variant earns −8.53 gross (−21.38 net), as `REV` does, and D
  against it is +38.23 [+1.52, +74.94]. (Looked at with `ml/train/output/freshness/x34_look.py`
  on F0 s1 and F1 s1 only — the two exploration folds; no F2 / F3 dump was opened.) Nobody was
  filled in size at that print: **any rule's P&L on F1 that enters or exits on 2025-10-10/11
  is a statement about one bar.**
- **The incumbent's own ledger against the last day's move:** 2,909 of its 3,520 trades with an
  `r24` (83 %) are on the side against the pair's last 24 hours, gross +43.38 [+6.11, +80.66];
  the 611 with the move +24.59 [−2.98, +52.16]. Only 275 of its entry bars (7.8 %) are inside
  `REV`'s top 2 % (gross +189 [−59, +437] — the cascade again). **Its own bars with the side
  simply set against the last day's move earn +33.83 [+1.81, +65.85], against +40.74 with the
  model's side.** So on F0 + F1 the model's side is close to "against the last day", and what
  it adds is *which bars*: a rule that takes that side on the largest moves earns nothing; the
  same side on the model's bars earns four-fifths of the certified gross.

**AMENDMENT 1, written 2026-12-25 after the exploration and before F2 + F3 are loaded —
described rows only; the arm, the two statistics, their words and the licences are unchanged.**
The exploration showed that one exit day can carry an arm (`REV`'s largest, 2026-08-21, is 4.5
times its summed gross with the opposite sign to the rest; the incumbent's largest,
2025-10-11, is 31 % of its F0 + F1 summed gross). So the report also prints, **for each arm,
its G, net and T without the one exit day whose trades sum to the largest |gross|, D with that
day removed from both arms, and the same for the one-bar-stale variant** (`reversal.largest_day`
/ `drop_day`; one planted test). On F0 + F1 (`logs/x34_explore2_20261225.log`; the registered
rows of the two exploration logs are identical line for line): without `REV`'s largest day
`REV` G +8.64, net −4.20 [−31.87, +23.47], D +35.93 [−3.24, +75.11]; without the incumbent's
largest day the incumbent G +28.77, net +16.85 [−6.89, +40.59], T +42.60 [+18.46, +66.74], D
+33.24 [−3.78, +70.25]. The rows describe how much of a number is one day; a word that would
change without one day is written with that said beside it, as for the stale row.

*The registration as written on 2026-12-25 follows, unchanged.*

**Written 2026-12-25 on Vadim's "Yes, go with second first as recommended" (the question §9.12
left open, BACKLOG "Right now" D), after X29 was read and closed and before any line of this
harness exists or any number of this section was computed.** Harness `ml/train/m3/reversal.py`,
run as `M3_ERA=walkforward_x8 ./scripts/m3.sh -m m3 reversal --stage explore` and then `--stage
confirm --exploration-recorded`. **CPU only, inside the analysis container, on the fold dumps
already on disk. Nothing served changes on any outcome.**

**In plain language.** §9.12 found that the certified fold result is the choice of moment, and
that the moments the rule chooses come after the pair has moved the other way over the last
day. Buying what fell and selling what rose needs no model. So: take the rule's own machinery —
the same share of bars, the same four hours' hold, one position a pair, the same sizing — and
replace the model's forecast with the plainest possible one: *rank bars by how far the pair
moved over the last 24 hours, enter against that move.* Two things are then read. How much of
the timing does that rule earn by itself? And does the model's rule earn more than it — is the
network adding anything a one-line rule lacks?

**What had been seen when this was written.** §9.12's tables on all four folds: the incumbent's
control at ±12 h is −46.2 (F0 + F1) and −40.5 (F2 + F3) — its entries sit against the
surrounding day's move; that row is centred, so it uses bars after the entry, and it describes
the incumbent's entry bars, not every bar after a large move. On the one-split old family only:
the momentum-side control (M3_2_RESULTS_REPAIRED D3) — the winner's own entry bars with the
side from `sign(trailing 240m return)` — earned −30.5 net at taker against the model side's
+13.8, so its mirror image, a 240-minute reversal side on the model's bars, would have been
about +16.5 gross; §M3-1 records trailing-48-bar momentum at `dir_acc` 0.469. **No rule that
picks its own bars from a trailing return has been run on any fold or any dump;** `grep` of
`docs/` and `ml/train/m3/` for a reversal arm: 0 hits (`side_from="momentum"` is the only
model-free side, and it keeps the model's bars).

**The arm, `REV` — fixed now, every choice taken from the incumbent or from the phrase "the
last day's move", none tunable after a number.** Population: era `walkforward_x8`, twelve
pairs, one fold-seed dump at a time, the bars the incumbent ranks (the 240m rows).
- **The move:** `r24(p, t)` = the pair's own trailing 1,440-minute return at bar *t* —
  `regime.trailing_return(df, 1440)`, i.e. the dump's 1440m `fwd_ret` of the bar 1,440 minutes
  earlier, which ends at the close the trade's own `fwd_ret` starts from. A bar with no row
  1,440 minutes earlier (the window's first day, a gap) or with `r24 = 0` cannot be entered.
- **Entry:** the top 2 % of the fold-seed's bars by `|r24|` — `backtest.coverage_threshold` at
  the incumbent's coverage 0.02 over the same bar count the incumbent's cut is taken over
  (bars that cannot be entered rank last), tie-inclusive, pooled across the twelve pairs as the
  incumbent's cut is. **Side: against the move, `−sign(r24)`.**
- **Everything else is `cli.WINNER_SPEC`'s, through the unchanged simulator:** hold 240
  minutes, serial per pair, no portfolio cap, size by the bar-quintile of `btc_absret_1d`.
  Implemented by handing `backtest.run` a copy of the dump whose 240m `conf` is `|r24|` and
  whose `side` is `−sign(r24)`; no line of `backtest.py` changes.
- `REV` uses no checkpoint, so it is the same ledger on the three seeds of a fold; it is run on
  each fold-seed dump so the pooling weights equal the incumbent's (check 2 requires the three
  to be identical).

**The statistics, fixed now — both read on F2 + F3 pooled, z = 1.96 (a measurement; it can
license no served change).**
1. **The question as §9.12 put it — `REV`'s own timing.** §9.12 A's control and code, unchanged
   (`drift.add_controls` / `drift.gpt`: the same pair, side, size and hold entered at a random
   bar of [t − 3.5 d, t + 3.5 d), per unit of notional, day-clustered on exit days): `G_REV`,
   `P_REV`, **`T_REV = G_REV − P_REV`**, printed beside the incumbent's own G, P, T recomputed in
   the same run, and the ratio `T_REV / T_INC`. **Word: A PLAIN REVERSAL IS PAID** iff
   `T_REV`'s 95 % lower bound > 0; otherwise **NOT SEEN WITHOUT THE MODEL**.
2. **Does the model add anything — `D` = incumbent − `REV`, net bps per unit of notional at the
   per-pair measured cost** (`pairkey.ledger_net_pair_cost`), day-clustered on exit days over
   the union of days (`walkforward.paired_notional_diff_bps`, §9.10 A's and §9.12 B's
   statistic). **Words: THE MODEL ADDS TO THE PLAIN RULE** iff D's 95 % lower bound > 0;
   **THE PLAIN RULE DOES BETTER** iff its upper bound < 0; otherwise **NOT DISTINGUISHED**.

*Reported, not deciding:* each arm's net per notional at per-pair cost with its interval and
trade count; D gross; each arm's net P&L per calendar day and the difference
(`basketcall.daily_guard`); everything per fold and, for the incumbent, per seed-number; `REV`
by side (a long follows a fall, a short a rise), by pair (counts), on the kept ten (§9.10 A).
**Described variants of `REV`, each one line, none a candidate and none able to change a
word:** the signal one bar stale (`r24` read at t − 5 min, entered at t — see the bounce
caveat); coverage 0.05, 0.10 and every enterable bar; the cut taken per pair (the top 2 % of
each pair's own bars); a 240-minute lookback (D3's mirror image). **Described on the
incumbent's own ledger, no re-simulation:** the share of its trades whose side is against the
pair's `r24`, and G for that part and for the rest; the share whose entry bar is inside
`REV`'s top 2 %; its entry bars with `REV`'s side in place of the model's (the reversal-side
control, the mirror of M3_PROTOCOL §3.2's).

*Stages.* F0 + F1 first (§9.0 rule 2): it proves the harness on real dumps, is recorded, and
**gates nothing** — the arm, the statistics and the words are the ones above whatever F0 + F1
show (§9.12 A's shape). Then F2 + F3, once.

**What it can and cannot say, stated before any number.**
- 🔴 **The comparison leans against the model, by a known amount.** The fold models train on a
  fixed-width window and are about 14 bps weaker than the served model for that reason alone
  (§7.2, §9.0 rule 3); `REV` trains on nothing and pays no such penalty. D is a within-fold
  contrast of one handicapped arm and one that is not: THE MODEL ADDS is conservative; a NOT
  DISTINGUISHED or a PLAIN RULE DOES BETTER whose D is within about 14 bps of zero does not say
  the *served* model adds nothing, and is written with that sentence beside it.
- **One price is used twice.** `r24` ends at the close that the trade's `fwd_ret` starts from.
  Noise in that one close — a wick, half a spread — makes a large trailing move and a small
  bounce back out of nothing, and a rule that ranks on `|r24|` picks exactly those bars. The
  model's inputs end at the same close, so the incumbent may carry the same thing, unmeasured.
  The one-bar-stale row shows how much of `REV` it is; if a word of statistic 1 or 2 would
  change under it, the result is written with both.
- **"No model" is not "no choices":** 24 hours, 2 %, a pooled cut, four hours. Each is the
  incumbent's or the phrase's; the described variants show how much the answer moves and
  select nothing. A pooled cut on raw `|r24|` will concentrate in the most volatile pairs and
  days — the by-pair counts and the per-pair-cut row say how far.
- **The cut is taken over the whole window**, for `REV` as for the incumbent (§9.1): neither is
  a threshold a trader had at the window's first bar.
- **These folds suggested the question.** §9.12's ±12 h row was computed on F0 + F1 and on
  F2 + F3, so no fold is untouched for a reversal rule; this section is an attribution of the
  certified number, not a test of `REV` as a rule to trade.
- Day-clustered intervals; `REV`'s trades will bunch on the days of the largest moves, so its
  interval may be wide. **Its noise is not known:** the incumbent's T has se 8.98 on F2 + F3
  and 16.82 on F0 + F1 (§9.12) and nothing sets an upper end for `REV`'s. The exploration
  prints the forecast SE of both statistics for the confirmation's 304 days before F2 + F3 are
  loaded.

**What each outcome licenses — and nothing more.** Nothing served, no checkpoint, no arm of the
forward test.
- **THE MODEL ADDS** → §10.8's certified number keeps its reading; D is quoted as what the
  model earns over a one-line rule on the folds.
- **NOT DISTINGUISHED, or THE PLAIN RULE DOES BETTER** → from then on the certified number is
  quoted with `REV`'s beside it ("a rule with no model on the same folds: …") wherever it is
  used as evidence that the *model* has an edge (BACKLOG's handoff, REAL_MONEY_TRACK), with the
  14-bps sentence; proposals that spend GPU on the recipe (X32, X33) are put to Vadim with this
  number beside them. Nothing is cancelled by this block.
- **If, in addition, `REV`'s own net per notional at per-pair cost has a 95 % lower bound > 0
  on F2 + F3** → one registration may be *written*: `REV`, exactly as defined here, on bars no
  fold has scored — it needs candles and no model, so every month outside the four fold windows
  is available — because the folds that suggested it cannot confirm it. Not an arm of the paper
  test before that reads.
- 🔴 **Not licensed on any outcome:** choosing a lookback, coverage, lag or cut from the
  described rows; a filter or a size on the incumbent built from `r24` or from its
  with / against split (that is a new registration in §9.10's shape); a re-run on another
  population or era; reading the forward ledger by `r24`.

**Expectation, recorded before any number.** Statistic 2: **NOT DISTINGUISHED about 50 %, THE
MODEL ADDS about 35 %, THE PLAIN RULE DOES BETTER about 15 %.** Statistic 1: **A PLAIN REVERSAL
IS PAID about 45 %.** `REV`'s net lower bound above zero: about 20 %. The recorded way the
model could be shown to add: its bars are not the largest-move bars (the incumbent's ±12 h
control is −40, a top-2 % `|r24|` bar is far beyond that), and a network that sees funding,
open interest and the path can tell a fall that turns from one that continues. The recorded
way it fails: the largest 24-hour moves do revert over four hours on these pairs, and that is
most of what the network learned from candles.

**Harness checks, before any number is read.** (1) The incumbent reproduces the recorded
ledger — F0 2,080 and F1 1,441 trades, 2,666 long / 855 short; F2 2,090 and F3 2,064,
3,778 / 376 — and §9.12's pooled G, P, T to two decimals (+40.75 / −13.97 / +54.72 on
F0 + F1; +43.74 / −1.46 / +45.20 on F2 + F3). (2) On planted dumps: `r24` equals the
brute-force return of a planted price path over the 288 bars before the entry and uses no bar
after it; `REV`'s side is its opposite; the cut is the k-th largest `|r24|` over all bars; a
planted reversal is found (statistic 1's word PAID, D < 0 against a coin-flip model), a planted
continuation loses, pure noise gives neither word. On the real dumps: `REV`'s ledger is
identical on the three seeds of each fold, and no `REV` trade sits in the first 24 hours of a
window. (3) `regime.check_compounding` under 1e-5 on every dump read. (4) `m3 validate` passes
with the new module imported (the simulator is untouched). Any failure is fixed first; the
registration does not move.

**Contamination, stated.** As §9.10–§9.12: F0 + F1 and F2 + F3 have been read by every earlier
section, none for a rule that picks its bars without the model; §9.12's ±12 h row on all four
is what suggested this one.

**Commands.**

```sh
./scripts/m3.sh -m m3 validate                                   # C3: must pass first
./scripts/m3.sh tests/test_reversal.py                           # the harness on planted dumps
M3_ERA=walkforward_x8 ./scripts/m3.sh -m m3 reversal --stage explore 2>&1 | tee logs/x34_explore_$(date -u +%Y%m%d).log
# record the F0+F1 tables in this section and commit, then:
M3_ERA=walkforward_x8 ./scripts/m3.sh -m m3 reversal --stage confirm --exploration-recorded 2>&1 | tee logs/x34_confirm_$(date -u +%Y%m%d).log
```

**Needed from Vadim: nothing** until the read. Claude builds, runs and reads it.

---

## §10 — REGISTRATION: the X8 recipe on the folds (era `walkforward_x8`) — WRITTEN 2026-09-24, BEFORE ANY RUN

**Funded by Vadim 2026-09-24** ("1. Yes") after X8's one-split read came back MOVED
(NEXT_TRAINING_PLAN §2 X8: plateau-mean LB 0.5367 vs 0.5258, every seed above, cov-0.02 gross
+18.2 vs +10.9). Written before the first fold of this era was launched; nothing below the
"Record" heading changes once a log exists.

### 10.0 In plain language

X8 filled two columns the served model already has — open interest and its change — with
Binance's archive history, and on the one validation split the model got better. One split is
where every earlier promise in this project was made and later found wanting, so the rule of the
house (§3, M3_PROTOCOL §9.4) is that nothing is served on a single split. This section retrains
the *same* X8 recipe on the four walk-forward folds and asks two questions, in this order:
**does the X8 recipe pass the same five criteria the banked recipe passed** (certification), and
**how does it compare with the banked family on the two untouched folds** (the contrast). Only
the first can promote; the second can only veto. The honest expectation for the second is that
it cannot see a difference of the size X8 showed — it is here so that a *large* loss cannot hide
behind a pass.

### 10.1 What changes, and what does not

🔴 **HOLD, added 2026-09-24 before any launch (no run exists): the archive's bucket labels are
one bucket early (NEXT_TRAINING_PLAN §0.5 trap 12), so X8 trained on open interest one bar
fresher than serving provides. Vadim decides (BACKLOG X8-F) whether X8 is first re-run under
the served convention (`ARCHIVE_OI_SHIFT_MIN=5`) — in which case this era carries the same
knob, the promotion candidate in 10.4 becomes that re-run's median seed, and 10.5's block
gains `export ARCHIVE_OI_SHIFT_MIN=5` with a second drift item in the go/no-go line — or the
family runs exactly as X8 did (knob at 0, as written below) with the one-bar skew documented.
Nothing else in this section changes on either answer; the decision and its date are recorded
here when made.** 🟢 **DECIDED 2026-09-24, Vadim: (2) — X8 is re-run first under the served
convention (`ARCHIVE_OI_SHIFT_MIN=5`, three seeds, "X8′"), and this era carries the same knob.**
10.4's promotion candidate is therefore *X8′'s* family-median seed by plateau-mean LB, named
when X8′ is read (before any fold of this era is launched). One fold attempt had already been
launched unshifted before the decision — F2 s1, run `20260924T122208Z`, git `0a83a0e`, stopped
during its dump restore — **void**, recorded in 10.7; it trained nothing.

🔴 **HOLD, 2026-09-27, before any valid launch (no run exists): X8′ is read — FLAT.** Plateau
means 0.5275 / 0.5336 / **0.5307**, family 0.5306 against X0's 0.5258 (+0.0048; bar +0.008),
every seed above the control (NEXT_TRAINING_PLAN §2, X8′ block). By the rule above the
promotion candidate under the shifted convention is the family median, **X8′ seed 3, run
`20260925T150501Z`, checkpoint `m2_multi_20260925T150501Z_95ff091d.pt`**. This era was funded
on X8's MOVED, and the read found that the train/serve difference can also be closed from the
serve side (open interest joined at the bar's close, which the collector already holds at
decision time). The choice put to Vadim (BACKLOG X8-F, Decision 1): (a) the twelve runs with
the shift alone, candidate X8′ s3; (b) the twelve runs with a serve-side knob
`OI_JOIN_AT_CLOSE` as well; (c) no fold run. 🟢 **DECIDED 2026-09-27, Vadim: (b).** This era
carries **`ARCHIVE_OI_SHIFT_MIN=5` and `OI_JOIN_AT_CLOSE=1`**: archive rows are re-labelled
to the instant their value was measured, and the open-interest join — only that join — is
taken at the bar's close (`config.py`; `features.build_feature_frame`). On archive rows this
is exactly what X8 trained on (`tests/test_oi_join_at_close.py`: bit-identical `oi`,
`oi_chg`, `has_funding_oi` on every archive-era bar, every other column untouched), and on
the collector's rows it is the last poll at or before the close, never a later one. F2 and
F3 (2024-10 → 2025-10) contain archive rows only. The knob is recorded in the checkpoint
meta (`oi_join_at_close`), bound at serve time from that meta, shown on `/health`, and the
launcher refuses it with an unshifted archive (a lookahead). 10.4's candidate, 10.5's block
and 10.6's checks are amended below accordingly; nothing else in this section changes.

**One change:** `ARCHIVE_OI=gs://fluxtrader-train-artifacts/archive/metrics_um_5m_83c85bd7.parquet`
— the archive fill of `oi` / `oi_chg` before the collector's first row, exactly as in X8
(expressed, since 2026-09-27, as the shift plus the close join above: the same rows). The
fold-drift guard in `gcp_train.sh` refuses this knob on a fold unless `ALLOW_RECIPE_DRIFT=1` is
given; this section is the registration that licenses it.

**Everything else is §1's fold recipe:** `VAL_FRACTION=0.125`, `TRAIN_FRACTION=0.5`, offsets
0.000 / 0.125 / 0.250 / 0.375, twelve pairs, 5m, seq 384, 60 epochs, horizons 60/240/1440,
primary 240, `FEATURE_GROUPS=legacy` (19 columns), `PAIR_EMBED_DIM=8`, `EARLY_STOP_PATIENCE=20`,
three seeds per fold. **`SPLIT_EMBARGO` off and `ALIGN_AGE_FIX` off** (config.py, both
default off): the banked family has neither, and a second recipe difference would break the
contrast — both go on together in the first family whose control is retrained from scratch.
🔴 *The staleness-age defect found 2026-09-24 (NEXT_TRAINING_PLAN §0.5 trap 11) is therefore
present in both families of this comparison, as it was in every run since T1; it is a property
of the environment both arms share, not a difference between them.*

**Snapshot:** the pinned `20260913T050118Z` dump (`DUMP_MAX_AGE_MIN=100000`; the bucket's
`latest.sql.gz` has been that file since 2026-09-13 and every X8 launch reported `cache hit`).
The banked folds were trained on dumps taken 2026-09-05 → 08, so the same offset maps to a val
window a few days later here; §6.0 already documents that drift between seeds of one fold, and
the contrast clips each fold to the calendar both eras' val windows cover (10.3). Because all
twelve runs here share one snapshot, **the three seeds of a fold must print identical `Split`
lines** — a difference means the snapshot moved and that run is void.

### 10.2 The harness — built and committed before the first launch (C3)

* `dumps.py`: era `walkforward_x8` — `WALKFORWARD_X8_RUNS` (twelve `None`s),
  `WALKFORWARD_X8_SPLITS`, `FOLD_ERAS`, `FOLD_SPLITS_BY_ERA`, `is_fold_era()`; the banked
  `walkforward` era is untouched and still reproduces §7.1 (`logs/wf_regression_20260924.log`:
  TEST 3 PASS on all sixty cells, verdict CONFIRMED, W1 +33.23 [+9.28, +57.17]).
* `validate.py`: `PUBLISHED_FIXED_COV_WALKFORWARD_X8` (empty) under
  `PUBLISHED_FIXED_COV_FOLDS_BY_ERA`; TEST 3 runs per era. Today:
  `M3_ERA=walkforward_x8 ./scripts/m3.sh -m m3 validate` → "no fold runs recorded yet — PASS
  in the only sense available".
* `walkforward.py`: `report()` (§3, unchanged) accepts both fold eras;
  `contrast_report()` — §10.3 — behind `m3 folds --contrast <era>`. Both refuse a verdict on an
  incomplete family (checked 2026-09-24: `folds` exits 1 with "no fold dumps recorded yet",
  `--contrast walkforward` exits 1 with "REFUSED … incomplete on those folds").

### 10.3 The statistics, fixed now

**A. Certification — §3's five criteria, unchanged, on era `walkforward_x8`:** W1 (clustered
lower bound of pooled net at taker on F2 + F3), W2 (per-fold upper-bound veto), W3, W4, W5, with
each fold's own cut and ladder, twelve pairs, taker 14 bps. Readings as §3 states them:
CONFIRMED / NOT DECIDABLE / W2 VETO / INELIGIBLE.

**B. The contrast — `M3_ERA=walkforward_x8 m3 folds --contrast walkforward`:** the incumbent
rule's trades on F2 + F3 of *this* family minus the same on the banked family, as the
day-clustered difference of mean net bps per trade at taker (`universe.paired_diff_bps`, the
per-trade estimator T6 settled on; the day-bootstrap SE is printed beside it and the two must
agree), each fold clipped to the calendar span both eras' val windows cover, per fold and
pooled. Readings: **lower bound > 0 → BETTER; upper bound < 0 → WORSE (veto); otherwise NOT
DETECTABLE**, printed with the 80%-power MDE (2.80 × SE).

**Forecast, so the reading cannot be argued with afterwards:** the banked W1 interval is ±24 bps
on 4,258 trades; the difference of two such families has SE ≈ 17 bps, MDE ≈ 48 bps/trade. X8's
one-split gain was +7 bps gross at cov 0.02. **Expectation: NOT DETECTABLE.** The contrast is a
veto against a large loss, not a measurement of X8's gain; do not read a NOT DETECTABLE as
"X8 did not help on the folds".

**F0 and F1** are reported only, as in §3.

### 10.4 What each outcome licenses — and nothing more

* **CONFIRMED on A, and B not WORSE** → **promotion of the X8 recipe's full-window instance**,
  chosen by a rule fixed now, before any fold is read — the U12 rule, family median by
  plateau-mean LB. *As first written (2026-09-24)* that named X8 seed 2, run
  `20260923T204303Z` (plateau means 0.5341 / **0.5366** / 0.5393). 🔴 *Amended 2026-09-27
  with decision (b), before any fold exists:* X8's three checkpoints carry no
  `oi_join_at_close` in their meta, so serving would bind them to the join at the open — the
  very difference (b) removes — and their cut would be derived on a val window whose last
  54 days (the collector's rows) were joined at the open. **The promoted instance is
  therefore the family-median seed of "X8″": three full-window runs of this section's recipe
  (X8's command block plus `ARCHIVE_OI_SHIFT_MIN=5 OI_JOIN_AT_CLOSE=1`, seeds 1–3, ≈ $4.5),
  launched only after a CONFIRMED here, read with X8's statistic against X0.** Its training
  rows are X8's exactly; only the collector tail of val differs. If X8″ does not read MOVED
  against X0, nothing is promoted and the two reads go to Vadim. X8″'s commands, serial, logs
  `logs/X8pp_s{1,2,3}.log`: NEXT_TRAINING_PLAN §2 X8's command block (no fold variables, no
  `ALLOW_RECIPE_DRIFT`) with `export ARCHIVE_OI_SHIFT_MIN=5 OI_JOIN_AT_CLOSE=1` added;
  launcher go/no-go: the same three drift items as 10.5; each log must print X0's `Split`
  line, twelve `Archive OI: … shift_min=5` lines and `OI join: OI_JOIN_AT_CLOSE=1`.
  Promotion goes through the U12 runbook (NEXT_TRAINING_PLAN §2
  U12; BACKLOG row 10): C13 cut and C4 ladder derived from its own val window, `gcp_promote.sh
  --checkpoint <that checkpoint>` with `ML_GATE_THRESHOLD` at the C13 cut,
  the constants restated in `policy.ex` / `regime.ex` / `config_test.exs` / `forward.py`,
  ledgers backed up and cleared, and the forward clock's **fifth start** as its own registered
  restart. No feature code changes on the served path: `oi` / `oi_chg` are in the 19 columns and
  the collector supplies them live (the archive stops where the collector starts). The
  inference image is rebuilt from the current `serve.py`, and `/health` must then show
  `n_features: 19`, `align_age_fix: false`, **`oi_join_at_close: true`**, `checkpoint_bound:
  true`; the acceptance replay's offline scorer must bind the same knob from the meta.
* **CONFIRMED on A, B WORSE** → nothing promoted; recorded as a finding about the recipe.
* **NOT DECIDABLE, W2 VETO or INELIGIBLE on A** → nothing promoted; X8's MOVED stays a
  one-split result. The only route onward is more folds under a new registration (§3), never a
  re-read with a different rule.
* Nothing here licenses a fourth seed, a different snapshot, `SPLIT_EMBARGO` or `ALIGN_AGE_FIX`
  on one arm, or reading F0 / F1 into any argument.
* *2026-10-19 — what happened after the promotion.* X8″ was promoted on three seeds at +0.0091
  over X0, 0.001 over the bar on an SE of 0.0026. Three more seeds of the same recipe (X8″-6,
  NEXT_TRAINING_PLAN §2) read the six-seed family at −0.0012 on the registered fallback /
  +0.0065 on plateau means — **MOVED ON THREE, NOT ON SIX**. The served X8″ s3 stands (this
  section's reads do not stop a forward start; the ledger does). **Rule, IN FORCE from 2026-10-19 on Vadim's "E1 - ok":** a promotion read whose margin over the
  bar is under one SE needs six seeds of the candidate before promotion; the six-seed family
  mean then replaces the three-seed one as the val expectation the forward ledger is read against.
  It applies to every promotion read from here on; X8″'s own promotion is not reopened by it.

### 10.5 The run queue — twelve runs, strictly serial, launched by Vadim

Order **F2, F3, F1, F0**, three seeds each, one `gcp_train.sh` at a time; wait for
`./scripts/gcp_status.sh` to report DONE before the next launch. Logs are named
`logs/WFX8-<fold>-s<seed>.log`; Claude fetches the eval dumps itself.

```sh
# ---- the recipe, identical in all twelve runs (§1, §10.1) ----
export FEATURE_GROUPS=legacy CANDLE_INTERVAL=5m PAIR_EMBED_DIM=8 EARLY_STOP_PATIENCE=20
export TRAIN_HORIZONS=60,240,1440 TRAIN_PRIMARY=240
export TRAIN_PAIRS=BTCUSDT,ETHUSDT,SOLUSDT,DOGEUSDT,WLDUSDT,HYPEUSDT,ZECUSDT,1000PEPEUSDT,ADAUSDT,AVAXUSDT,LINKUSDT,XRPUSDT
export VAL_FRACTION=0.125 TRAIN_FRACTION=0.5
export DUMP_MAX_AGE_MIN=100000                                  # the pinned 20260913T050118Z snapshot
export ARCHIVE_OI=gs://fluxtrader-train-artifacts/archive/metrics_um_5m_83c85bd7.parquet   # the one change
export ARCHIVE_OI_SHIFT_MIN=5                                  # archive rows labelled with the instant of their value
export OI_JOIN_AT_CLOSE=1                                      # decision (b), 2026-09-27: open interest as of the bar's close
export ALLOW_RECIPE_DRIFT=1                                     # licensed by this section only
unset SPLIT_EMBARGO ALIGN_AGE_FIX                               # both stay OFF (§10.1)

# ---- F2 first (decides §3), three seeds, strictly serial ----
VAL_OFFSET=0.250 SEED=1 ./scripts/gcp_train.sh --gpu 60 384      # -> logs/WFX8-F2-s1.log
VAL_OFFSET=0.250 SEED=2 ./scripts/gcp_train.sh --gpu 60 384      # -> logs/WFX8-F2-s2.log
VAL_OFFSET=0.250 SEED=3 ./scripts/gcp_train.sh --gpu 60 384      # -> logs/WFX8-F2-s3.log
# then F3 (VAL_OFFSET=0.375), F1 (0.125), F0 (0.000): the same three lines each
#   -> logs/WFX8-F3-s{1,2,3}.log, logs/WFX8-F1-s{1,2,3}.log, logs/WFX8-F0-s{1,2,3}.log

# after each DONE (./scripts/gcp_status.sh):
./scripts/gcp_logs.sh <run_id> > logs/WFX8-F2-s1.log             # never --save
```

**The go/no-go before the VM is created** (printed by the launcher, costs nothing): the line
`recipe differs from the incumbent (T1) in:` followed by exactly three items, `ARCHIVE_OI:
incumbent=''  this run='gs://…metrics_um_5m_83c85bd7.parquet'`, `ARCHIVE_OI_SHIFT_MIN:
incumbent='0'  this run='5'` and `OI_JOIN_AT_CLOSE: incumbent='0'  this run='1'`, then
`ALLOW_RECIPE_DRIFT=1 — fold drift accepted on the launcher's say-so.` Any other item in that
list (an `ALIGN_AGE_FIX`, a `SPLIT_EMBARGO`, a `FEATURE_GROUPS`), or either of the last two
missing, means the environment is wrong —
stop, fix, relaunch. A `cache miss` line means the snapshot moved — stop before the run
trains.

### 10.6 Verify every run from its own log BEFORE recording it

§5.1's six checks, unchanged, **plus six**. A run failing any is void — not recorded, its
checkpoint never promoted.

| # | log line | required value |
|---|---|---|
| 1–6 | §5.1 | as there: `Split walkforward_window` with `0.125` / the fold's offset / `0.5`; twelve pairs; `5m`; `legacy` / `8` / `20`; the eval block's `Val samples` span equal to check 1's |
| 7 | `=== ARCHIVE_OI (X8) -> /workspace/train/output/archive/metrics_um_5m_83c85bd7.parquet ===` | present, that file |
| 8 | twelve `Archive OI: <pair> … sha8=83c85bd7, shift_min=5` lines | twelve, that sha8, **`shift_min=5`** on every line (fewer archive rows than X8's per pair is expected — a fold's `since` is later) |
| 9 | the `CONSTANT in the train window` block | `oi` and `oi_chg` absent from every list (11/19 on the long pairs, 10/19 on WLD and the global fit, as in X8; F3 may differ for the late listings — record what it prints, but `oi` must be gone everywhere) |
| 10 | `Align age: ALIGN_AGE_FIX=0 (legacy ns arithmetic …)` and no `Embargo:` line with a non-zero count | as stated — both knobs off |
| 11 | the three seeds of one fold | **identical `Split` lines** (one snapshot) |
| 12 | `OI join: OI_JOIN_AT_CLOSE=1 (open interest as of the bar close)` | present, exactly that — a missing line means the clone predates the knob and the run trained X8′'s recipe |
| 13 | the launcher log's `git_sha` | at or after **`be9df37`**, the commit that carries `OI_JOIN_AT_CLOSE` (pushed 2026-09-27) — an older clone ignores the knob silently |

**Bring back per run:** the `Split` line; the `resolved knobs` line; the `Fixed-coverage P&L`
table for the **240m** head; the `SERVED GATE (C13)` line; the run id. Claude records each run
in `dumps.WALKFORWARD_X8_RUNS` / `WALKFORWARD_X8_SPLITS` and
`validate.PUBLISHED_FIXED_COV_WALKFORWARD_X8` from the log, fetches
`gs://fluxtrader-train-artifacts/eval/<run_id>/eval_preds.parquet` into
`ml/train/output/eval_dumps/`, and — only once all twelve exist — runs, in this order and in a
fresh session:

```sh
M3_ERA=walkforward_x8 ./scripts/m3.sh -m m3 validate                       # C3: TEST 3 on all twelve, must PASS
M3_ERA=walkforward_x8 ./scripts/m3.sh -m m3 folds                          # 10.3 A — §3's verdict on the X8 recipe
M3_ERA=walkforward_x8 ./scripts/m3.sh -m m3 folds --contrast walkforward   # 10.3 B — the contrast
```

Nothing from a partial family may be quoted; `m3 folds` prints PROVISIONAL and no verdict until
the twelfth run is recorded, and `--contrast` refuses outright.

### 10.7 Record (filled in as runs complete; nothing above this line changes)

| run | run id | git | `Split walkforward_window` val span | checks 1–13 | notes |
|---|---|---|---|---|---|
| F2 s1 | *void:* `20260924T122208Z` | 0a83a0e | — | launched unshifted before decision (2); stopped in dump restore, nothing trained | not part of any statistic |
| F2 s1 | `20260928T051128Z` | 91d26f6 | val [2025-04-19 02:00 → 2025-10-08 00:55] | ✅ all thirteen, recorded 2026-10-01 | early stop ep 21; gate 0.5989; 12 pairs. Log fetched by Claude from the bucket on 2026-10-01 — it had not been brought back (note d) |
| F2 s2 | `20260928T125736Z` | 117836a | same line as s1 | ✅ recorded 2026-10-01 | ep 25; gate 0.5828 |
| F2 s3 | `20260928T161613Z` | 117836a | same line as s1 | ✅ recorded 2026-10-01 | ep 27; gate 0.6962 |
| F3 s1 | `20260928T223432Z` | 117836a | val [2024-10-17 09:00 → 2025-04-19 02:00] | ✅ recorded 2026-10-01 | ep 23; gate 0.6361; **11 pairs** (HYPE has no val row, as in the banked F3) |
| F3 s2 | `20260929T051858Z` | 117836a | same line as s1 | ✅ recorded 2026-10-01 | ep 29; gate 0.7484; 11 pairs |
| F3 s3 | `20260929T082532Z` | 117836a | same line as s1 | ✅ recorded 2026-10-01 | ep 26; gate 0.6835; 11 pairs |
| F1 s1 | `20260929T120303Z` | 117836a | val [2025-10-08 01:00 → 2026-03-25 10:30] | ✅ recorded 2026-10-01 | ep 21; gate 0.6516; 60m-head gate warning (note a) |
| F1 s2 | `20260929T175418Z` | 117836a | same line as s1 | ✅ recorded 2026-10-01 | ep 26; gate 0.7631 |
| F1 s3 | `20260930T064441Z` | 117836a | same line as s1 | ✅ recorded 2026-10-01 | ep 25; gate 0.6862 |
| F0 s1 | `20261001T062818Z` | 117836a | val [2026-03-25 10:35 → 2026-09-09 20:05] (same line as s2, s3) | ✅ all thirteen, recorded 2026-10-01 | **Launched last** (2026-10-01 06:28 UTC, after the queue had gone F1 s3 → F0 s2 → F0 s3; the file first brought back under this name was a copy of F1 s3's log, deleted). The log's own `knob VAL_OFFSET=0.000` / `knob SEED=1` lines checked; md5 distinct from the other eleven. ep 51 (the family's latest stop); gate 0.9947; 12 pairs; 60m-head gate warning (note a) |
| F0 s2 | `20260930T120908Z` | 117836a | val [2026-03-25 10:35 → 2026-09-09 20:05] | ✅ recorded 2026-10-01 | ep 37; gate 0.9897; 60m-head gate warning (note a) |
| F0 s3 | `20261001T031146Z` | 117836a | same line as s2 | ✅ recorded 2026-10-01 | ep 22; gate 0.5336 |

**Notes carried with the twelve recorded runs (2026-10-01; observations, not decisions):**

* **(a) `WARNING: at the SERVED gate … this head gates ZERO bars — the 60m head would never fire`** on F1 s1, F0 s1 and F0 s2 is the 60m head at the cut derived on the 240m head; the primary head gates its 2% by construction. Five banked fold logs carry the same line (WF-F0-s2, F0-s3, F1-s1, F3-s2, F3-s3) and were recorded. Not a void.
* **(b) Check 9, what the CONSTANT block prints:** F0 and F1 — 11/19 on all twelve pairs and `_global` (`has_funding_oi` joins the ten book/trade columns: the archive covers every pair's whole train window there); F2 and F3 — 11/19 on the long pairs, 10/19 on WLD and `_global` (WLD's train window starts before its 2023-07 listing, so its mask is not constant), and no fit line at all for HYPE (no train row before its listing). `oi` and `oi_chg` appear in no list in any of the twelve logs (F0 s1: 11/19 on all twelve pairs and `_global`, as F0 s2/s3).
* **(c) Check 11:** the three seeds of every fold print identical `Split` lines — one snapshot, so the between-seed drift §6.0 describes for the banked era is absent here. `dumps.WALKFORWARD_X8_SPLITS` carries each fold's span.
* **(d) Git:** F2 s1 cloned `91d26f6`, the other eleven `117836a`; `git diff --stat 91d26f6 117836a -- ml apps scripts` is empty (the span is fluxtrader2 commits only), so all twelve trained and were scored by identical code. Both are after `be9df37` (check 13). F2 s1's log had not been brought back at all; Claude fetched it from `gs://fluxtrader-train-artifacts/logs/20260928T051128Z.log`.
* **(e) Every log:** `OI join: OI_JOIN_AT_CLOSE=1 (open interest as of the bar close)`; `Align age: ALIGN_AGE_FIX=0`; no `Embargo:` line; no `BROKEN SCALE`; eval `Val samples` span equal to the `Split` line's; early stops 21–51 (F0 s1 the latest at 51; F0 s2 37; the other ten 21–29).
* **(f) The harness, run 2026-10-01 on the twelve** (Docker, `ml_analysis` image, in this order): `M3_ERA=walkforward_x8 m3 validate` → **TEST 3 PASS** on all twelve dumps (60 cells, every one MATCH; F0 s1's five rows reproduce its log's 240m table exactly); `m3 folds` → §3's verdict, §10.8; `m3 folds --contrast walkforward` → §10.8. The twelve dumps are in `ml/train/output/eval_dumps/`. An earlier pass on the eleven (before F0 s1 existed) printed PROVISIONAL and its contrast was not read, as §10.6 requires.

### 10.8 THE RESULT (recorded 2026-10-01, after all twelve runs passed §10.6 and TEST 3)

**In plain language.** The same trading rule, run on models retrained with the archive's open-interest history (the X8 recipe, end-of-bar convention), held up on the two folds no policy search has looked at: **+36.2 bps per trade net of the 14-bps taker line, lower bound +14.5**, against the banked family's +33.2 / +9.3. The side-by-side difference between the two families on the same days, **+3.3 bps per trade with an interval of −12 to +19**, is too small to see at this sample — exactly the expectation written in §10.3 ("NOT DETECTABLE"). Read as §10.3 says: the recipe is certified on untouched history, and it is not worse than the banked recipe; the folds do not measure its gain.

**A. §3's five criteria — `M3_ERA=walkforward_x8 ./scripts/m3.sh -m m3 folds`** (twelve pairs, taker 14 bps, day-clustered; 11 pairs on F3 because HYPE has no val row there, as in the banked F3):

| # | criterion | result |
|---|---|---|
| **W1** | pooled net at taker on F2+F3, clustered 95% **lower** bound | **+36.16 bps, CI [+14.46, +57.85]**, n = 4,154 in 304 clusters — LB **+14.46 > 0** ✅ |
| **W2** | each decision fold's clustered **upper** bound > 0 | F2 +36.94 (hi +68.42) ✅ · F3 +35.36 (hi +65.33) ✅ |
| **W3** | ≥ 100 trades and ≥ 40 exit-day clusters per fold | F2 2,090/164 · F3 2,064/140 · F1 1,441/108 · F0 2,080/168 ✅ |
| **W4** | all three seeds pooled-positive on the decision folds | s1 +20.47 (1,573) · s2 +34.63 (1,364) · s3 +58.14 (1,217) ✅ |
| **W5** | trade rate ≥ 0.5/day/seed on every fold | 4.05 · 3.75 · 2.85 · 4.12 ✅ |

**Verdict A: CONFIRMED — W1 > 0 with W2–W5 holding.** Per fold (each fold's own cut and ladder): F2 +36.94 [+5.5, +68.4] over 2,090 trades; F3 +35.36 [+5.4, +65.3] over 2,064. Reported only: F1 +74.56 [−20.5, +169.6] over 1,441; F0 +4.96 [−13.2, +23.1] over 2,080. The flat-size anchor (never selected on): F2 +27.54, F3 +20.14, F1 +45.18, F0 −2.81. Restricted to the 11 pairs present in every fold: F2 +29.06 [−1.6, +59.7], F3 +35.36.

**B. The contrast — `M3_ERA=walkforward_x8 ./scripts/m3.sh -m m3 folds --contrast walkforward`** (A = this family, B = the banked family; net bps per trade at taker, A − B, each fold clipped to the span both eras' val windows cover; `universe.paired_diff_bps`):

| scope | shared span | A trades | B trades | A net | B net | diff | SE | 95% CI | clusters | MDE80 |
|---|---|---:|---:|---:|---:|---:|---:|---|---:|---:|
| F2 | 2025-04-19 02:00 → 2025-10-04 04:35 | 2,029 | 2,312 | +38.02 | +40.14 | −2.12 | 8.73 | [−19.23, +14.99] | 165 | 24.45 |
| F3 | 2024-10-17 09:00 → 2025-04-16 11:45 | 2,063 | 1,937 | +35.37 | +25.33 | +10.03 | 13.44 | [−16.30, +36.37] | 153 | 37.62 |
| **F2+F3** | | 4,092 | 4,249 | +36.68 | +33.39 | **+3.29** | 7.96 | **[−12.30, +18.89]** | 318 | 22.28 |

Day-bootstrap SE of the pooled difference 7.99 against the analytic 7.96 (2,000 draws) — they agree. **Verdict B: NOT DETECTABLE** — the interval covers zero; a difference under 22.3 bps/trade is invisible at this power. Not WORSE. (§10.3's forecast was SE ≈ 17 / MDE ≈ 48 on the per-family intervals; the paired estimator is tighter because both arms share the same days.)

**What this licenses (§10.4, first bullet, nothing more): X8″ — three full-window runs of this section's recipe, seeds 1–3, ≈ $4.5, ~8 h serial, launched by Vadim.** Its family-median seed by plateau-mean LB (the U12 rule) is the promotion candidate, *if* X8″ reads MOVED against X0 with X8's statistic (NEXT_TRAINING_PLAN §2 X8's result block: plateau-mean LB at cov 0.05 on the 240m head, the registered fallback if a plateau is shorter than 15 epochs). If it does not, nothing is promoted and both reads go to Vadim. The commands — X8's block with the two served-convention knobs; **not a fold, so no fold variables and no `ALLOW_RECIPE_DRIFT`**:

```sh
export CANDLE_INTERVAL=5m PAIR_EMBED_DIM=8 EARLY_STOP_PATIENCE=20
export TRAIN_HORIZONS=60,240,1440 TRAIN_PRIMARY=240
export TRAIN_PAIRS=BTCUSDT,ETHUSDT,SOLUSDT,DOGEUSDT,WLDUSDT,HYPEUSDT,ZECUSDT,1000PEPEUSDT,ADAUSDT,AVAXUSDT,LINKUSDT,XRPUSDT
export DUMP_MAX_AGE_MIN=100000                      # the pinned 20260913T050118Z snapshot — same as X0, X8, the folds
export ARCHIVE_OI=gs://fluxtrader-train-artifacts/archive/metrics_um_5m_83c85bd7.parquet
export ARCHIVE_OI_SHIFT_MIN=5 OI_JOIN_AT_CLOSE=1    # decision (b) — the folds' convention
unset VAL_OFFSET VAL_FRACTION TRAIN_FRACTION ALLOW_RECIPE_DRIFT SPLIT_EMBARGO ALIGN_AGE_FIX   # not a fold

FEATURE_GROUPS=legacy SEED=1 ./scripts/gcp_train.sh --gpu 60 384   # X8" s1
FEATURE_GROUPS=legacy SEED=2 ./scripts/gcp_train.sh --gpu 60 384   # X8" s2  (after s1 is DONE)
FEATURE_GROUPS=legacy SEED=3 ./scripts/gcp_train.sh --gpu 60 384   # X8" s3

./scripts/gcp_status.sh
./scripts/gcp_logs.sh <run_id> > logs/X8pp_s1.log     # X8pp_s2, X8pp_s3 — never --save
```

**Go/no-go before each VM** (the launcher prints it, costs nothing): `recipe differs from the incumbent (T1) in:` with exactly three items — `ARCHIVE_OI: incumbent=''  this run='gs://…metrics_um_5m_83c85bd7.parquet'`, `ARCHIVE_OI_SHIFT_MIN: incumbent='0'  this run='5'`, `OI_JOIN_AT_CLOSE: incumbent='0'  this run='1'` — and **no** `fold drift accepted` line (that line means a fold variable leaked in). A `cache miss` line means the snapshot moved — stop. **Acceptance per log, before the read:** X0's `Split` line exactly (`train=3724724 val=931182 | val [2025-12-14 09:35 → 2026-09-09 20:05 UTC]`); `knob ARCHIVE_OI_SHIFT_MIN=5` and `knob OI_JOIN_AT_CLOSE=1` in the resolved-knobs block; twelve `Archive OI: … sha8=83c85bd7, shift_min=5` lines; `OI join: OI_JOIN_AT_CLOSE=1 (open interest as of the bar close)`; `Align age: ALIGN_AGE_FIX=0`; no `Embargo:` line; `oi` / `oi_chg` in no CONSTANT list; `git_sha` at or after `be9df37`. Bring back the three logs; Claude fetches the dumps and reads in a fresh session. Promotion, if MOVED: §10.4's U12 runbook steps (own C13 cut and C4 ladder, `gcp_promote.sh`, constants restated, ledgers backed up and cleared, `/health` showing `oi_join_at_close: true`, the forward clock's fifth start as its own registered restart).

**X8″ — READ 2026-10-04: MOVED** (the full block, with the table and every acceptance line: NEXT_TRAINING_PLAN §2, X8″). Runs `20261001T155917Z` / `20261002T053534Z` / `20261003T191545Z`, all on `117836a`, every acceptance line above present in each log. Plateau-mean LB 0.5334 / 0.5363 / 0.5350 (plateaus 26 / 22 / 23, no fallback) — family **0.5349 against X0's 0.5258, +0.0091** over the +0.008 bar, every seed above the control; pooled cov-0.02 gross +21.4 bps over 2,558 trades against +10.9. **Promotion candidate by §10.4's rule: s3, `m2_multi_20261003T191545Z_117836a9.pt`.** **Promoted 2026-10-04 on Vadim's go — §10.4's runbook, the forward clock's fifth start at 15:18:49 UTC**; `/health` shows `n_features: 19`, `align_age_fix: false`, `oi_join_at_close: true`, `checkpoint_bound: true` (the record: NEXT_TRAINING_PLAN §2 X8″; the acceptance replay is owed, BACKLOG row 1).
