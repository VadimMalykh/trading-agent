"""`python -m m3 <subcommand>` — the entry point scripts/m3.sh drives.

    ./scripts/m3.sh -m m3 validate            # the two acceptance tests (run this first)
    ./scripts/m3.sh -m m3 power               # the pre-registration facts (M3_PROTOCOL §2/§4)
    ./scripts/m3.sh -m m3 fitprep             # M3-3 pre-registration facts (counts only)
    ./scripts/m3.sh -m m3 learn               # M3-3: fit and score the 14 learned runs
    ./scripts/m3.sh -m m3 universe            # T3: 8 pairs vs 12, on the same dumps
    ./scripts/m3.sh -m m3 universe-fair       # T6: the fair version of that comparison
    ./scripts/m3.sh -m m3 bookprep            # M3-4a data-quality facts (no fill number)
    ./scripts/m3.sh -m m3 execcost            # M3-4: the execution-cost study itself
    ./scripts/m3.sh -m m3 sidetable           # M3-0b: the price/funding side-table
    ./scripts/m3.sh -m m3 bookera             # B0: the book-era table, same alignment
    ./scripts/m3.sh -m m3 bookaudit           # B1: is there tradeable information? (bps)
    ./scripts/m3.sh -m m3 bookregime          # B2: does it work as an M3 regime observable?
    ./scripts/m3.sh -m m3 ladderspan report   # BOOK_WAVE2 L1: the ladder's reach, archive band identity
    ./scripts/m3.sh -m m3 bookentry --stage explore   # BOOK_WAVE2 E1: book-timed entry, paired
    ./scripts/m3.sh -m m3 bookdyn             # BOOK_WAVE2 D1: book dynamics through B1's gate
    ./scripts/m3.sh -m m3 fidelity            # is the SERVED rule the one that was scored?

    M3_ERA=walkforward ./scripts/m3.sh -m m3 validate   # C3: every fold reproduces its log
    M3_ERA=walkforward ./scripts/m3.sh -m m3 folds      # WALKFORWARD_PROTOCOL §3's verdict
    M3_ERA=walkforward ./scripts/m3.sh -m m3 coverage12 --stage explore   # §9.1
    M3_ERA=walkforward ./scripts/m3.sh -m m3 hourofday --stage explore    # §9.2
    M3_ERA=walkforward ./scripts/m3.sh -m m3 marketneutral --stage explore  # §9.3
    ./scripts/m3.sh -m m3 policy --help       # score one policy spec
"""
from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd

from . import (backtest, bookaudit, bookprep, bookregime, decay, dumps, execcost, features,
               learn, livemode, metrics, regime, search, sidetable, universe, validate,
               walkforward)


def cmd_validate(args) -> int:
    return validate.main()


# The grid docs/M3_PROTOCOL.md §3 pre-registers. It lives here, in code, so that "the 36
# configurations" is a list a later session can re-derive rather than a claim in prose.
GRID_COVERAGE = (0.01, 0.02, 0.05)
GRID_HOLD = (60, 240, 1440)
GRID_REGIME_Q = (None, 0.80)
GRID_MAX_CONC = (None, 3)
MIN_TRADES_PER_WINDOW = 100          # M3_PROTOCOL §4 rule P4


def primary_grid() -> list[backtest.PolicySpec]:
    """The 3 x 3 x 2 x 2 = 36 specs of the primary grid, in a fixed, reproducible order."""
    specs = []
    for cov in GRID_COVERAGE:
        for hold in GRID_HOLD:
            for rq in GRID_REGIME_Q:
                for mc in GRID_MAX_CONC:
                    specs.append(backtest.PolicySpec(
                        coverage=cov, signal_horizon=240, hold_horizon=hold,
                        regime_col="btc_absret_1d" if rq is not None else None,
                        regime_quantile=rq, max_concurrent=mc,
                        label=f"cov{cov:g}_hold{hold}_rq{rq if rq else 'none'}_mc{mc or 'none'}",
                    ))
    return specs


# The runs docs/M3_3_PROTOCOL.md §4 and §6 pre-register, for the same reason primary_grid()
# exists: "the 14 runs" has to be a list a later session can re-derive, not a claim in prose.
def learned_grid() -> list[features.LearnedConfig]:
    """§4: 2 model classes x 2 entry rules x 2 sizings = the 8 learned configurations."""
    return [features.LearnedConfig(model=m, entry=e, sizing=s)
            for m in ("A", "B") for e in ("R1", "R2") for s in ("S1", "S2")]


def ablation_grid() -> list[features.LearnedConfig]:
    """§6 control C2: the confidence-only fit at all four entry x sizing settings, so a
    matched ablation exists whatever the winner's settings turn out to be."""
    return [features.LearnedConfig(model="conf", entry=e, sizing=s)
            for e in ("R1", "R2") for s in ("S1", "S2")]


def cmd_power(args) -> int:
    """Print the sample-size and uncertainty facts M3-1 pre-registers on — COUNTS ONLY.

    No net-P&L number for any grid config is printed here, deliberately: this command runs
    BEFORE the search and its whole purpose is to fix the eligibility rule without anyone
    having seen which configs make money. The one P&L figure it does show is §1.3's
    already-published cov05 slice, used to calibrate the standard error.
    """
    ds = dumps.load_baseline(pairs=dumps.BASE8)

    print("=" * 88)
    print("A. DATA EXTENT — the windows are not equal, and two are truncated by the dump")
    print("=" * 88)
    allbars = pd.concat([dumps.add_window(d.at(240)) for d in ds], ignore_index=True)
    for name, lo, hi in dumps.WINDOWS:
        sub = allbars[allbars["window"] == name]
        t = pd.to_datetime(sub["ts"], unit="ns", utc=True)
        days = (t.max() - t.min()).total_seconds() / 86400 if len(sub) else 0.0
        print(f"  {name} [{lo} .. {hi})  bars={len(sub):>7,}  actual span={days:5.1f}d  "
              f"{t.min():%Y-%m-%d} .. {t.max():%Y-%m-%d}")

    print("\n" + "=" * 88)
    print("B. STANDARD ERROR CALIBRATION on §1.3's published cov05 slice")
    print("=" * 88)
    t = backtest.run(ds, backtest.PolicySpec(coverage=0.05, signal_horizon=240)).trades
    for cost, name in ((0.0, "gross"), (metrics.TAKER_COST_BPS, "net @ taker 14bps")):
        c = metrics.clustered_mean_bps(t, cost)
        x = (t["signed_ret"] - cost / metrics.BPS).to_numpy() * metrics.BPS
        iid = x.std(ddof=1) / np.sqrt(len(x))
        print(f"  {name:>18}: mean={c['mean_bps']:+6.2f}  n={c['n']:,}  clusters={c['clusters']}  "
              f"iid_se={iid:.2f}  clustered_se={c['se_bps']:.2f}  ({c['se_bps']/iid:.2f}x)  "
              f"95% CI=[{c['lo95_bps']:+.2f}, {c['hi95_bps']:+.2f}]")
    print(f"  per-trade sd = {x.std(ddof=1):.1f} bps")

    print("\n" + "=" * 88)
    print(f"C. TRADE COUNTS per window for all {len(primary_grid())} primary-grid configs.")
    print(f"   ELIGIBLE = every window has >= {MIN_TRADES_PER_WINDOW} pooled trades (rule P4).")
    print("=" * 88)
    regimes = {d.seed: regime.build(d.df) for d in ds}
    print(f"{'config':<40}" + "".join(f"{n:>8}" for n in ("w1", "w2", "w3", "w4", "total"))
          + "   eligible")
    eligible = []
    for spec in primary_grid():
        tr = dumps.add_window(backtest.run(ds, spec, regimes).trades, ts_col="entry_ts")
        per = [int((tr["window"] == n).sum()) for n in ("w1", "w2", "w3", "w4")]
        ok = min(per) >= MIN_TRADES_PER_WINDOW
        eligible.append(ok)
        print(f"{spec.label:<40}" + "".join(f"{v:>8,}" for v in per + [len(tr)])
              + f"   {'YES' if ok else 'no'}")
    print(f"\n  {sum(eligible)} of {len(eligible)} configs are eligible for promotion; "
          f"the rest are under-sampled and are reported but cannot win (M3_PROTOCOL §4).")
    return 0


def cmd_fitprep(args) -> int:
    """Print the facts M3-3's pre-registration is built on — COUNTS AND FEATURE STRUCTURE ONLY.

    The counterpart of `m3 power`, and it exists for the same reason: it runs BEFORE any
    model is fitted, so the fold structure, the capacity budget and the eligibility risk are
    fixed without anyone having seen whether the features predict anything. Nothing here
    touches `y_bps` — not a correlation, not a mean, not a sign. The relationship between an
    observation and the target is the result, and M3_3_PROTOCOL is written before it exists.
    """
    ds = dumps.load_baseline(pairs=dumps.BASE8)
    regimes = {d.seed: regime.build(d.df) for d in ds}
    feats = {d.seed: features.build(d, regimes[d.seed]) for d in ds}

    print("=" * 92)
    print("A. THE OBSERVATION VECTOR — completeness over each seed's full 240m bar population")
    print("=" * 92)
    print(f"  {len(features.FEATURES)} features: {', '.join(features.FEATURES)}")
    print(f"\n  {'seed':<6}{'bars':>12}{'complete':>12}{'dropped':>10}{'  reason a bar drops'}")
    for s, f in feats.items():
        c = features.complete(f)
        print(f"  {s:<6}{len(f):>12,}{len(c):>12,}{len(f) - len(c):>10,}"
              f"   incomplete 24h/7d lookback")
    incomplete = pd.concat([f[~f.index.isin(features.complete(f).index)] for f in feats.values()])
    if len(incomplete):
        t = pd.to_datetime(incomplete["ts"], unit="ns", utc=True)
        print(f"  every dropped bar lies in {t.min():%Y-%m-%d}..{t.max():%Y-%m-%d} "
              f"(the warm-up at the start of the dump), across "
              f"{incomplete['window'].value_counts().to_dict()}")

    print("\n" + "=" * 92)
    print(f"B. THE CANDIDATE POOL — the top {features.POOL_COVERAGE:.0%} of bars by 240m confidence")
    print("=" * 92)
    pools = {s: features.pool(f) for s, f in feats.items()}
    print(f"  {'seed':<6}" + "".join(f"{n:>10}" for n in features.WINDOW_NAMES) + f"{'total':>10}")
    for s, p in pools.items():
        per = [int((p["window"] == n).sum()) for n in features.WINDOW_NAMES]
        print(f"  {s:<6}" + "".join(f"{v:>10,}" for v in per) + f"{len(p):>10,}")
    allpool = pd.concat(pools.values(), ignore_index=True)
    per = [int((allpool["window"] == n).sum()) for n in features.WINDOW_NAMES]
    print(f"  {'POOL':<6}" + "".join(f"{v:>10,}" for v in per) + f"{len(allpool):>10,}")

    print("\n" + "=" * 92)
    print("C. THE FOLDS — leave-one-window-out, and the CLUSTER count is the capacity budget")
    print("=" * 92)
    print("   Rows are not the sample size (M3_PROTOCOL §2). Clustering on the exit calendar")
    print("   day, a fold's fit is backed by this many independent trading days:")
    exit_day = pd.to_datetime(
        allpool["ts"] + 240 * 60 * dumps.NS, unit="ns", utc=True).dt.floor("D")
    allpool = allpool.assign(_day=exit_day)
    print(f"\n  {'held out':<10}{'fit rows':>12}{'fit clusters':>14}"
          f"{'held rows':>12}{'held clusters':>15}")
    for held, train in features.folds():
        tr = allpool[allpool["window"].isin(train)]
        he = allpool[allpool["window"] == held]
        print(f"  {held:<10}{len(tr):>12,}{tr['_day'].nunique():>14,}"
              f"{len(he):>12,}{he['_day'].nunique():>15,}")
    print(f"\n  model A = {len(features.design(allpool.head(2))[1])} terms, "
          f"model B = {len(features.design(allpool.head(2), quadratic=True)[1])} terms, "
          f"against ~{allpool['_day'].nunique() * 3 // 4} training clusters per fold.")

    print("\n" + "=" * 92)
    print("D. COLLINEARITY among the observations (target-free — no y_bps is touched)")
    print("=" * 92)
    corr = allpool[features.FEATURES].corr()
    print(corr.to_string(float_format=lambda v: f"{v:+.2f}"))
    off = corr.where(~np.eye(len(corr), dtype=bool)).abs().stack()
    a, b = off.idxmax()
    print(f"\n  strongest pair: {a} / {b} at {off.max():.2f} — a ridge penalty is chosen per")
    print("  fold (M3_3_PROTOCOL §4.2) precisely because several of these move together.")
    return 0


def cmd_search(args) -> int:
    """M3-2 — run the 40 pre-registered configurations and score them under the rule.

    This command does not decide anything. Every threshold it applies is transcribed from
    docs/M3_PROTOCOL.md, which was committed before any search ran; §6 of that file
    pre-registers what happens if nothing passes, so a clean sweep of failures is an
    outcome this code prints rather than an error it works around.
    """
    ds = dumps.load_baseline(pairs=dumps.BASE8)
    seeds = [d.seed for d in ds]
    cal = search.calendar_days(ds)
    print(f"loaded {len(ds)} seeds ({', '.join(d.run_id for d in ds)}), "
          f"{len(dumps.BASE8)} pairs, calendar span {cal:.1f}d")
    regimes = {d.seed: regime.build(d.df) for d in ds}

    # --- §3.1: the primary grid ------------------------------------------------------
    cards = []
    for i, spec in enumerate(primary_grid(), 1):
        res = backtest.run(ds, spec, regimes)
        c = search.scorecard(spec.label, res.trades, seeds, cal, spec)
        c["thresholds"] = res.thresholds
        c["regime_thresholds"] = res.regime_thresholds
        search.tier1(c)
        cards.append(c)
        print(f"  [{i:>2}/36] {spec.label:<34} "
              f"n={c['trades']:>6,}  worst={c['worst_net']:+7.2f}  "
              f"{'PASS' if c['tier1']['PASS'] else '-'}")
    ranked = search.rank(cards)

    # --- §3.2: the three additions, plus the O8 replication --------------------------
    # If nothing passes Tier 1 the pre-registered runs still have to happen, so they
    # attach to the top-ranked ELIGIBLE (P4-passing) config instead, labelled as such.
    if ranked:
        anchor, anchor_note = ranked[0], "the Tier-1 winner of the primary grid"
    else:
        eligible = [c for c in cards if c["tier1"]["P4"]]
        anchor = max(eligible, key=lambda c: (c["worst_net"], c["taker14"]["net_bps"]))
        anchor_note = ("NO config passed Tier 1; attached instead to the best-ranked "
                       "eligible config so the pre-registered runs still happen")
    print(f"\nanchor config: {anchor['label']} — {anchor_note}")

    sz_spec = backtest.PolicySpec(
        **{**anchor["spec"].__dict__, "regime_col": "btc_absret_1d", "regime_quantile": None,
           "regime_min": None, "size_by_regime": True,
           "label": anchor["spec"].label + "_SIZED"})
    sz = backtest.run(ds, sz_spec, regimes)
    sz_card = search.scorecard(sz_spec.label, sz.trades, seeds, cal, sz_spec)
    search.tier1(sz_card)

    # Whether an §3.2 addition may win the §4.2 ranking is not stated unambiguously in the
    # protocol, so this reports BOTH readings rather than picking one after seeing which
    # is better: the grid winner is the M3-2 baseline under the narrow reading, and the
    # top of the combined ranking is the winner under the wide one. M3-3's bar is set at
    # the stricter of the two (§4.4), so the ambiguity costs nothing.
    grid_winner = ranked[0] if ranked else None
    contenders = search.rank(cards + [sz_card])
    winner = contenders[0] if contenders else anchor

    mom = search.momentum_control(ds, winner["spec"], regimes)
    mom_card = search.scorecard(winner["spec"].label + "_MOMSIDE", mom.trades, seeds, cal)
    search.tier1(mom_card)

    bnh = search.buy_and_hold(ds[0], dumps.BASE8)

    # §3.2's replication, run for every candidate that could be called the winner.
    o8 = dumps.load(dumps.O8_RUN, seed="o8")
    o8_reg = {"o8": regime.build(o8.df)}
    o8_cards = []
    seen = set()
    for cand in [c for c in (grid_winner, winner) if c is not None] or [anchor]:
        if cand["label"] in seen:
            continue
        seen.add(cand["label"])
        r = backtest.run([o8], cand["spec"], o8_reg)
        oc = search.scorecard(cand["label"] + "_O8", r.trades, ["o8"],
                              search.calendar_days([o8]), cand["spec"])
        search.tier1(oc)
        o8_cards.append(oc)

    # --- report -----------------------------------------------------------------------
    text = search.render_report(cards, ranked, grid_winner, winner, anchor, anchor_note,
                                sz_card, mom_card, bnh, o8_cards, ds, cal)
    os.makedirs(os.path.dirname(search.REPORT_PATH), exist_ok=True)
    with open(search.REPORT_PATH, "w") as fh:
        fh.write(text)
    print("\n" + text)
    print(f"\n[report written to {search.REPORT_PATH}] — copy it to its canonical home:")
    print("  cp ml/train/output/m3/M3_2_RESULTS.md docs/M3_2_RESULTS.md")
    return 0


def cmd_learn(args) -> int:
    """M3-3 — fit the learned policy and score it under the committed rule.

    Like `m3 search`, this command decides nothing. Every threshold it applies is
    transcribed from docs/M3_3_PROTOCOL.md, which was committed before the first fit ran;
    §7 of that file pre-registers what happens if nothing beats the baseline, so a clean
    sweep of failures is an outcome this code prints rather than an error it works around.
    """
    ds = dumps.load_baseline(pairs=dumps.BASE8)
    seeds = [d.seed for d in ds]
    cal = search.calendar_days(ds)
    print(f"loaded {len(ds)} seeds ({', '.join(d.run_id for d in ds)}), "
          f"{len(dumps.BASE8)} pairs, calendar span {cal:.1f}d")

    regimes = {d.seed: regime.build(d.df) for d in ds}
    feats = {d.seed: features.build(d, regimes[d.seed]) for d in ds}
    counts = learn.bar_counts(feats)
    pool = pd.concat([features.pool(f) for f in feats.values()], ignore_index=True)
    print(f"candidate pool: {len(pool):,} rows (top {features.POOL_COVERAGE:.0%} by 240m conf)")

    # --- §4: fit each MODEL CLASS once; the rules are read off it -----------------------
    grid = learned_grid() + ablation_grid()
    oofs = {}
    for model in ("A", "B", "conf"):
        oofs[model] = learn.fit_oof(pool, model, counts)
        lams = {w: f.lam for w, f in oofs[model].fits.items()}
        print(f"  fitted model {model}: lambda per fold {lams}")

    def score_cfg(cfg: features.LearnedConfig) -> tuple[dict, learn.Policy]:
        pol = learn.apply_rules(oofs[cfg.model], cfg, counts)
        res = backtest.run(ds, learn.spec_for(cfg), regimes, overlay=learn.overlay(pol))
        card = search.scorecard(cfg.label, res.trades, seeds, cal, learn.spec_for(cfg))
        search.tier1(card)
        return card, pol

    cards, policies = {}, {}
    for i, cfg in enumerate(grid, 1):
        card, pol = score_cfg(cfg)
        cards[cfg.label], policies[cfg.label] = card, pol
        print(f"  [{i:>2}/{len(grid)}] {cfg.label:<20} n={card['trades']:>6,}  "
              f"worst={card['worst_net']:+7.2f}  "
              f"{'PASS' if card['tier1']['PASS'] else '-'}")

    learned = [cards[c.label] for c in learned_grid()]
    ablation = [cards[c.label] for c in ablation_grid()]

    # --- §6 C1: the baseline re-scored under this machinery -----------------------------
    c1_ov, c1_spec = learn.baseline_control(pool, counts)
    c1 = search.scorecard(c1_spec.label, backtest.run(ds, c1_spec, regimes, overlay=c1_ov).trades,
                          seeds, cal, c1_spec)
    search.tier1(c1)
    print(f"\nC1 (M3-2 winner re-scored): worst={c1['worst_net']:+.2f} against the "
          f"published {learn.BASELINE_BAR_BPS:+.2f}")

    # --- §6 C2's falsifiable check ------------------------------------------------------
    # A one-feature fit with a positive coefficient orders bars identically to `conf`, so
    # learnconf_R2_S1 must enter EXACTLY the bars C1 enters. If it does not, the harness is
    # wrong and the run is void rather than interesting.
    signs = {w: float(f.beta[1]) for w, f in oofs["conf"].fits.items()}
    conf_pol = policies["learnconf_R2_S1"]
    conf_bars = set(map(tuple, conf_pol.oof.pool.loc[conf_pol.entry, ["seed", "pair", "ts"]]
                        .to_numpy()))
    base_bars = set(map(tuple, pd.concat(
        [g.assign(seed=s)[["seed", "pair", "ts"]] for s, g in c1_ov.items()]).to_numpy()))
    same = conf_bars == base_bars
    if all(v > 0 for v in signs.values()):
        verdict = ("✅ **The check holds.**" if same else
                   "🔴 **THE CHECK FAILS — the run is void, not interesting.**")
        c2_check = (
            f"All four folds fit `conf_rank` with a **positive** coefficient "
            f"({', '.join(f'{w}={v:+.2f}' for w, v in signs.items())}), so the "
            f"confidence-only model orders bars identically to `conf` and "
            f"`learnconf_R2_S1` must enter exactly the bars C1 enters.\n\n{verdict} "
            f"{len(conf_bars):,} entry bars against {len(base_bars):,}, "
            f"{len(conf_bars & base_bars):,} in common.")
    else:
        c2_check = (
            f"🔴 **The coefficient on `conf_rank` is not positive in every fold** "
            f"({', '.join(f'{w}={v:+.2f}' for w, v in signs.items())}). Within the top "
            f"{features.POOL_COVERAGE:.0%} of bars, more confidence does not mean more edge "
            f"in at least one fold. That is a genuine finding about the signal rather than a "
            f"harness fault, and M3_3_PROTOCOL §6 pre-registered reporting it as one; the "
            f"set-equality check does not apply where the ordering inverts. "
            f"{len(conf_bars):,} entry bars against C1's {len(base_bars):,}, "
            f"{len(conf_bars & base_bars):,} in common.")
    print(c2_check.replace("**", ""))

    # --- ranking and the bar ------------------------------------------------------------
    ranked = search.rank(learned)
    beat = [c for c in ranked if c["worst_net"] > learn.BASELINE_BAR_BPS]
    winner = ranked[0] if ranked else None

    # --- §6 C3: the O8 replication -----------------------------------------------------
    # Following the precedent `m3 search` set for M3-2: if nothing passes, the
    # pre-registered run still happens and attaches to the best-ranked ELIGIBLE (P4-passing)
    # configuration instead, labelled as such. A pre-registered run that only happens on
    # success is a run that can only ever produce good news.
    eligible = [c for c in learned if c["tier1"]["P4"]]
    best = (ranked[0] if ranked else
            max(eligible, key=lambda c: (c["worst_net"], c["taker14"]["net_bps"]))
            if eligible else None)
    c3 = None
    if best is not None:
        w_cfg = next(c for c in learned_grid() if c.label == best["label"])
        o8 = dumps.load(dumps.O8_RUN, seed="o8")
        o8_feat = features.build(o8, regime.build(o8.df))
        o8_pool = features.pool(o8_feat)
        ov = learn.replicate_o8(o8_pool, policies[w_cfg.label],
                                learn.bar_counts({"o8": o8_feat}))
        r = backtest.run([o8], learn.spec_for(w_cfg, label=w_cfg.label + "_O8"), None, overlay=ov)
        c3 = search.scorecard(w_cfg.label + "_O8", r.trades, ["o8"],
                              search.calendar_days([o8]), learn.spec_for(w_cfg))
        search.tier1(c3)

    # The pool's own mean gross edge per window — not a policy result, but the quantity the
    # per-fold intercepts of §C are estimates of, and the only way to read them.
    pool_means = {w: float(g["y_bps"].mean()) for w, g in pool.groupby("window", sort=True)}

    text = learn.render_report(learned, ablation, c1, c3, oofs, winner, best, ranked,
                               c2_check, pool_means, ds, cal,
                               n_runs=len(grid) + 1 + (1 if c3 is not None else 0))
    os.makedirs(os.path.dirname(learn.REPORT_PATH), exist_ok=True)
    with open(learn.REPORT_PATH, "w") as fh:
        fh.write(text)
    print("\n" + text)
    print(f"\n[report written to {learn.REPORT_PATH}] — copy it to its canonical home:")
    print("  cp ml/train/output/m3/M3_3_RESULTS.md docs/M3_3_RESULTS.md")
    return 0


# ---------------------------------------------------------------------------------------
# T3 — the 12-pair adoption probe.
#
# WHY THIS IS COMMITTED CODE and not a scratch script: M3_PLAN §0.0 records that the Q1
# harness was never committed, so `btc_absret_1d` existed only in prose and M3's first task
# was rebuilding it. The 8-vs-12 comparison is the same kind of number — one that decides a
# deployment — and it is measured the same way here every time it is asked.
#
# The comparison is made WITHIN a run, never against the published 8-pair runs: restricting
# the same checkpoint's own dump to the 8 baseline pairs holds the model, the seed and the
# calendar fixed so that the only thing varying is the traded universe. Comparing a new
# 12-pair run against §1.3's 8-pair family would confound universe with seed and split.
# ---------------------------------------------------------------------------------------

# M3-2's winner, verbatim: docs/M3_2_RESULTS.md, cov0.02_hold240_rqnone_mcnone_SIZED. It is
# transcribed rather than re-selected — re-searching the grid on a new pair population and
# taking the best would be exactly the shopping M3_PROTOCOL §0 forbids.
WINNER_SPEC = dict(coverage=0.02, signal_horizon=240, hold_horizon=240,
                   regime_col="btc_absret_1d", regime_quantile=None, regime_min=None,
                   size_by_regime=True, max_concurrent=None, sides="both", side_from="model")


# M3-2's PRIMARY-GRID winner, i.e. the same policy with the sizing overlay off. It is here
# because it, not the SIZED variant, is the config whose w4 is negative
# (+8.2/+16.8/+6.8/-3.6, M3_2_RESULTS §B) — the row that raised the decay question in the
# first place. RETRAIN_PLAN §0.4 quotes it as "the winner", which is true under M3_2_RESULTS
# §B's narrow reading; WINNER_SPEC above is the wide reading. Phase 2 reads both rather than
# picking one, because the question is about the w4 row and only this one has a negative w4.
GRID_WINNER_SPEC = dict(coverage=0.02, signal_horizon=240, hold_horizon=240,
                        regime_col=None, regime_quantile=None, regime_min=None,
                        size_by_regime=False, max_concurrent=None, sides="both",
                        side_from="model")


def cmd_decay(args) -> int:
    """RETRAIN_PLAN Phase 2 — read the decay curve off w1..w4, both eras."""
    specs = {
        "M3-2 grid winner (cov0.02_hold240_rqnone_mcnone) — the negative-w4 row":
            backtest.PolicySpec(label="grid winner", **GRID_WINNER_SPEC),
        "M3-2 winner SIZED (the incumbent m3 fidelity replays)":
            backtest.PolicySpec(label="SIZED incumbent", **WINNER_SPEC),
    }
    decay.report(specs)
    return 0


def _score_universe(label: str, ds: list, spec: backtest.PolicySpec,
                    regimes: dict | None = None) -> dict:
    regimes = regimes if regimes is not None else {d.seed: regime.build(d.df) for d in ds}
    res = backtest.run(ds, spec, regimes)
    card = search.scorecard(label, res.trades, [d.seed for d in ds],
                            search.calendar_days(ds), spec)
    search.tier1(card)
    card["_thresholds"] = res.thresholds
    card["_bars"] = sum(len(d.at(spec.signal_horizon)) for d in ds)
    card["_trades"] = res.trades
    return card


def _print_universe(card: dict) -> None:
    t = card["taker14"]
    thr = ", ".join(f"{k}={v:.4f}" for k, v in card["_thresholds"].items())
    print(f"\n=== {card['label']} ===")
    print(f"bars={card['_bars']:,}  conf thresholds: {thr}")
    print(f"trades={card['trades']:,}  tr/day={t['trades_per_day']:.2f}  "
          f"gross={t['gross_bps']:+.2f}  net@14={t['net_bps']:+.2f}  "
          f"net@5={card['maker5']['net_bps']:+.2f}  sharpe={t['sharpe']:.2f}  "
          f"maxdd={t['maxdd']:.4f}  mean_size={card['mean_size']:.3f}")
    print(card["taker14_windows"].to_string(index=False, float_format=lambda v: f"{v:+.3f}"))
    ci = card["taker14_ci"]
    print("clustered: mean=%+.2f  clusters=%d  se=%.2f  95%% CI=[%+.2f, %+.2f]"
          % (ci["mean_bps"], ci["clusters"], ci["se_bps"], ci["lo95_bps"], ci["hi95_bps"]))
    print("tier-1: " + "  ".join(f"{k}={'Y' if v else 'N'}" for k, v in card["tier1"].items()))


def cmd_universe(args) -> int:
    """T3 — does the traded universe (8 pairs vs 12) change M3-2's winner?

    Scores the winner spec twice on the SAME dumps: once restricted to the 8 pairs every
    published M3 number is measured on, once on every pair the dumps carry. Reports the
    per-pair breakdown of the wide run, because the interesting question after the headline
    is whether the gain is broad or is one instrument.
    """
    run_ids = [r.strip() for r in (args.runs or dumps.O8_RUN).split(",") if r.strip()]
    ds_all = [dumps.load(r, seed=f"s{i+1}" if len(run_ids) > 1 else "o8")
              for i, r in enumerate(run_ids)]
    ds_8 = [dumps.load(r, seed=d.seed, pairs=dumps.BASE8) for r, d in zip(run_ids, ds_all)]

    wide_pairs = sorted(set().union(*[set(d.df["pair"].unique()) for d in ds_all]))
    extra = [p for p in wide_pairs if p not in dumps.BASE8]
    print(f"runs: {', '.join(run_ids)}")
    print(f"universe: {len(wide_pairs)} pairs; {len(extra)} beyond the baseline 8: "
          f"{', '.join(extra) or '(none — nothing to compare)'}")
    print(f"policy:   {backtest.PolicySpec(label='M3-2 winner', **WINNER_SPEC)}")

    narrow = _score_universe(f"baseline {len(dumps.BASE8)} pairs", ds_8,
                             backtest.PolicySpec(label="base8", **WINNER_SPEC))
    wide = _score_universe(f"all {len(wide_pairs)} pairs", ds_all,
                           backtest.PolicySpec(label="wide", **WINNER_SPEC))
    _print_universe(narrow)
    _print_universe(wide)

    # Per-pair, on the wide run. §1.3 warns per-pair dir_acc does not replicate across
    # seeds, so this is read as texture — is the gain broad or one instrument — and never
    # as a reason to drop or keep an individual pair.
    t = wide["_trades"].copy()
    t["net_bps"] = (t["signed_ret"] - metrics.TAKER_COST_BPS / 1e4 * t.get("size", 1.0)) * 1e4
    g = t.groupby("pair").agg(trades=("net_bps", "size"),
                              gross=("signed_ret", lambda s: float(s.mean()) * 1e4),
                              net=("net_bps", "mean"),
                              win=("signed_ret", lambda s: float((s > 0).mean())))
    g["beyond_base8"] = ["" if p in dumps.BASE8 else "NEW" for p in g.index]
    print("\n--- per pair, wide universe (texture only — per-pair numbers do not replicate "
          "across seeds, NEXT_TRAINING_PLAN §1.3) ---")
    print(g.sort_values("net", ascending=False).to_string(float_format=lambda v: f"{v:+.2f}"))
    in8 = t["pair"].isin(dumps.BASE8)
    print(f"\nbase8 pairs within the wide run: n={int(in8.sum()):,}  "
          f"net@14={t.loc[in8, 'net_bps'].mean():+.2f}")
    if (~in8).any():
        print(f"pairs beyond the baseline 8:     n={int((~in8).sum()):,}  "
              f"net@14={t.loc[~in8, 'net_bps'].mean():+.2f}")

    d_net = wide["taker14"]["net_bps"] - narrow["taker14"]["net_bps"]
    d_worst = wide["worst_net"] - narrow["worst_net"]
    print(f"\nWIDE − NARROW:  pooled net@14 {d_net:+.2f}bps   "
          f"worst window {d_worst:+.2f}bps ({narrow['worst_window']}→{wide['worst_window']})   "
          f"trades/day {wide['taker14']['trades_per_day'] - narrow['taker14']['trades_per_day']:+.2f}")
    print("The adoption rule (docs/NEXT_TRAINING_PLAN.md §2 T3): adopt 12 pairs iff the wide "
          "run still passes Tier 1 and its worst window does not degrade.")
    return 0




# ---------------------------------------------------------------------------------------
# T6 — the fair version of the 8-vs-12 comparison.
#
# THE DECISION RULE, PRE-REGISTERED HERE BEFORE THE FIRST RUN (NEXT_TRAINING_PLAN §2 T6,
# M3_PROTOCOL §0's standing requirement that a rule is committed before it is applied):
#
#   * The FAIR TEST is the trade-count-matched comparison of M3-2's winner spec, each
#     universe scored at its own best concurrency cap over the PRE-REGISTERED cap set
#     {None, 3} — the two values the M3-2 grid already contains — ranked as M3_PROTOCOL
#     §4.2 ranks, by worst-window net at taker.
#   * ADOPT 12 pairs iff the paired 95% CI on (wide − narrow) lies entirely above 0.
#   * CLOSE 12 pairs iff it lies entirely below 0.
#   * Otherwise the question stays UNDECIDED and the incumbent 8-pair universe stands by
#     default — and the interval, plus the effect this test could have detected, is what
#     gets written down. "Undecided" is a real outcome here, not a failure to finish.
#
# The wider cap ladder {2, 4, 6, 8} is printed as TEXTURE and is excluded from the rule
# above by construction: choosing a cap from it after seeing the numbers is the shopping
# M3_PROTOCOL §0 forbids, and it would re-open a search on a new pair population.
# ---------------------------------------------------------------------------------------

# The three 12-pair dumps §1.10 measured on: T1, T2 and O8.
T6_RUNS = ("20260827T050701Z", "20260827T114122Z", dumps.O8_RUN)

CAPS_PREREGISTERED = (None, 3)          # GRID_MAX_CONC, verbatim
CAPS_TEXTURE = (2, 4, 6, 8)             # printed, never chosen from

_HEAD = ("| arm | trades | tr/day | gross | net @14 | worst window | Sharpe | maxdd | "
         "clusters |")
_RULE = "|---|---:|---:|---:|---:|---:|---:|---:|---:|"


def _cap_label(cap) -> str:
    return "none" if cap is None else str(cap)


def _card_row(card: dict) -> str:
    t, ci = card["taker14"], card["taker14_ci"]
    return (f"| {card['label']} | {card['trades']:,} | {t['trades_per_day']:.2f} | "
            f"{t['gross_bps']:+.2f} | **{t['net_bps']:+.2f}** | {card['worst_net']:+.2f} "
            f"({card['worst_window']}) | {t['sharpe']:.2f} | {t['maxdd']:.4f} | "
            f"{ci['clusters']} |")


def cmd_universe_fair(args) -> int:
    """T6 — trade-count-matched, cap-re-tuned, and reported with intervals and power."""
    run_ids = [r.strip() for r in (args.runs or ",".join(T6_RUNS)).split(",") if r.strip()]
    ds_all = [dumps.load(r, seed=f"s{i + 1}") for i, r in enumerate(run_ids)]
    ds_8 = [dumps.load(r, seed=d.seed, pairs=dumps.BASE8) for r, d in zip(run_ids, ds_all)]
    reg_all = {d.seed: regime.build(d.df) for d in ds_all}
    reg_8 = {d.seed: regime.build(d.df) for d in ds_8}
    seeds = [d.seed for d in ds_all]
    cal = search.calendar_days(ds_all)
    wide_pairs = sorted(set().union(*[set(d.df["pair"].unique()) for d in ds_all]))
    spec = backtest.PolicySpec(label="winner", **WINNER_SPEC)

    lines: list[str] = []

    def emit(text: str = "") -> None:
        print(text)
        lines.append(text)

    def table(rows: list[str]) -> None:
        emit(_HEAD)
        emit(_RULE)
        for r in rows:
            emit(r)

    def diff_line(a_card: dict, b_card: dict, what: str) -> dict:
        d = universe.paired_diff_bps(a_card["_trades"], b_card["_trades"])
        bs = universe.bootstrap_diff_se(a_card["_trades"], b_card["_trades"],
                                        draws=args.draws)
        emit(f"**{what}: {d['diff_bps']:+.2f} bps**, 95% CI "
             f"[{d['lo95_bps']:+.2f}, {d['hi95_bps']:+.2f}] "
             f"(cluster-robust SE {d['se_bps']:.2f} over {d['clusters']} exit days, "
             f"{d['shared_days']} of them shared; day-bootstrap SE {bs['se_bps']:.2f} on "
             f"{bs['draws']:,} draws, as an independent check on the analytic one). At 80% "
             f"power this comparison resolves effects of about ±{2.8 * d['se_bps']:.1f} bps "
             f"and nothing smaller.")
        return d

    emit("# T6 — the fair 8-vs-12 comparison")
    emit("")
    emit(f"runs: {', '.join(run_ids)}  (seeds {', '.join(seeds)})")
    emit(f"universe: {len(wide_pairs)} pairs, {len(dumps.BASE8)} of them the baseline; "
         f"beyond it: {', '.join(p for p in wide_pairs if p not in dumps.BASE8)}")
    emit(f"policy:   {spec}")
    emit(f"calendar span: {cal:.1f} days;  costs: taker "
         f"{metrics.TAKER_COST_BPS:.0f}bps, maker {metrics.MAKER_COST_BPS:.0f}bps "
         f"round trip")
    emit("")

    # --- reference: the coverage-matched comparison §1.10 published ----------------------
    emit("## 0. The coverage-matched comparison, for reference")
    emit("")
    emit("What `m3 universe` reports and what §1.10 published. It is NOT the fair test: at "
         "a fixed 2% coverage the wider universe takes ~50% more trades, so it is spending "
         "a bigger budget rather than picking better trades.")
    emit("")
    n_cov = _score_universe(f"8 pairs, cov {spec.coverage:g}", ds_8, spec, regimes=reg_8)
    w_cov = _score_universe(f"12 pairs, cov {spec.coverage:g}", ds_all, spec, regimes=reg_all)
    table([_card_row(n_cov), _card_row(w_cov)])
    emit("")
    d_cov = diff_line(w_cov, n_cov, "wide − narrow, coverage-matched")
    emit("")
    emit("### 0b. §1.10's published interval, re-derived — and it is a different estimand")
    emit("")
    emit("§1.10 reports this same comparison as **−0.85 bps, 95% CI [−6.79, +5.09] across "
         "167 shared days**, and concludes from it that the original single-seed "
         "\"+7.5 bps from 12 pairs\" is excluded. That number is reproduced exactly below — "
         "but by a **day-weighted, shared-days-only** estimator, while the table it sits "
         "beside reports **trade-weighted** means. The two answer different questions and "
         "they do not agree about the +7.5.")
    emit("")
    dw_shared = universe.day_weighted_diff_bps(w_cov["_trades"], n_cov["_trades"])
    dw_all = universe.day_weighted_diff_bps(w_cov["_trades"], n_cov["_trades"],
                                            shared_only=False)
    emit("| estimator | estimand | diff | 95% CI | is +7.5 excluded? |")
    emit("|---|---|---:|---|---|")
    emit(f"| trade-weighted, cluster-robust (`paired_diff_bps`) | the difference in net "
         f"bps **per trade** — the statistic the table above reports | "
         f"{d_cov['diff_bps']:+.2f} | [{d_cov['lo95_bps']:+.2f}, {d_cov['hi95_bps']:+.2f}] "
         f"| **{'yes' if d_cov['hi95_bps'] < 7.5 else 'NO'}** |")
    emit(f"| day-weighted, shared days only — **§1.10's** | the average **daily** "
         f"difference in net bps per trade, over days both universes traded | "
         f"{dw_shared['diff_bps']:+.2f} | [{dw_shared['lo95_bps']:+.2f}, "
         f"{dw_shared['hi95_bps']:+.2f}] | "
         f"{'yes' if dw_shared['hi95_bps'] < 7.5 else 'NO'} |")
    emit(f"| day-weighted, all days | the same, but not dropping the "
         f"{d_cov['clusters'] - dw_shared['days']} days only one universe traded | "
         f"{dw_all['diff_bps']:+.2f} | [{dw_all['lo95_bps']:+.2f}, "
         f"{dw_all['hi95_bps']:+.2f}] | "
         f"{'yes' if dw_all['hi95_bps'] < 7.5 else 'NO'} |")
    emit("")
    emit("**The claim under test is a per-trade claim, so the first row governs it.** "
         "Equally weighting days is a different estimand — it coincides with the per-trade "
         "difference only if every day carries the same number of trades in both arms, "
         "which is precisely what changing the universe breaks — and restricting to shared "
         "days discards the days on which the two policies most differ. On the estimator "
         "that matches the published statistic, **+7.5 bps is inside the interval**: the "
         "T-wave did not exclude it either. The +7.5 remains an unreplicated single-seed "
         "point estimate, which is reason enough not to bank it, but §1.10 should not be "
         "read as having refuted it.")
    emit("")

    # --- TEST 1: trade-count-matched ----------------------------------------------------
    emit("## 1. TEST 1 — the trade-count-matched comparison (the fair one)")
    emit("")
    target = n_cov["trades"]
    cov_w, res_wm = universe.match_coverage(ds_all, spec, reg_all, target_trades=target)
    emit(f"The 8-pair arm books **{target:,}** pooled trades at cov {spec.coverage:g}. "
         f"Bisecting coverage on the 12-pair universe to the same budget lands at **cov "
         f"{cov_w:.5f}** and {len(res_wm.trades):,} trades — the wide arm is now "
         f"{spec.coverage / cov_w:.2f}x more selective, which is exactly the hypothesis: a "
         f"deeper cross-section should let the policy pick better trades, not more of them.")
    emit("")
    w_matched = _score_universe(f"12 pairs, cov {cov_w:.5f} (count-matched)", ds_all,
                                universe.with_fields(spec, coverage=cov_w), regimes=reg_all)
    table([_card_row(n_cov), _card_row(w_matched)])
    emit("")
    d_matched = diff_line(w_matched, n_cov, "wide − narrow, TRADE-COUNT-MATCHED")
    emit("")
    emit("### 1b. The selectivity control — is the gain the universe, or just a tighter cut?")
    emit("")
    emit("Matching the trade count makes the wide arm **more selective as well as wider**, "
         "and those are two different levers. Scoring the 8-pair universe at the SAME "
         "coverage separates them: whatever a tighter cut is worth on its own shows up in "
         "the narrow arm too.")
    emit("")
    n_sel = _score_universe(f"8 pairs, cov {cov_w:.5f} (same cut, fewer trades)", ds_8,
                            universe.with_fields(spec, coverage=cov_w), regimes=reg_8)
    table([_card_row(n_cov), _card_row(n_sel), _card_row(w_matched)])
    emit("")
    d_sel = universe.paired_diff_bps(n_sel["_trades"], n_cov["_trades"])
    d_uni = universe.paired_diff_bps(w_matched["_trades"], n_sel["_trades"])
    emit(f"- **tightening the cut alone** (8 pairs, cov {spec.coverage:g} → {cov_w:.5f}): "
         f"{d_sel['diff_bps']:+.2f} bps, 95% CI [{d_sel['lo95_bps']:+.2f}, "
         f"{d_sel['hi95_bps']:+.2f}]")
    emit(f"- **widening the universe at that same cut** (8 → 12 pairs, both at cov "
         f"{cov_w:.5f}): {d_uni['diff_bps']:+.2f} bps, 95% CI [{d_uni['lo95_bps']:+.2f}, "
         f"{d_uni['hi95_bps']:+.2f}]")
    emit(f"- **the two together**, which is the count-matched headline: "
         f"{d_matched['diff_bps']:+.2f} bps")
    emit("")
    emit("⚠️ **Read TEST 1's headline through this decomposition, not on its own.** The "
         "count-matched comparison confounds a wider universe with a tighter confidence "
         "cut, and the second is a lever the 8-pair universe can pull too — at the cost of "
         "trading less often, which is why the M3-2 grid did not choose it.")
    emit("")

    # --- TEST 2: the concurrency cap re-tune --------------------------------------------
    emit("## 2. TEST 2 — re-tuning the concurrency cap")
    emit("")
    emit("⚠️ A **sizing re-tune on a fixed policy**, over the cap values the M3-2 grid "
         "already contains (`GRID_MAX_CONC = (None, 3)`). It is not a re-search of the "
         "40-config grid on a new pair population, which M3_PROTOCOL §0 forbids. The wider "
         "ladder below is texture and nothing is chosen from it.")
    emit("")
    ladder: dict = {}
    for cap in CAPS_PREREGISTERED + CAPS_TEXTURE:
        ladder[("8", cap)] = _score_universe(
            f"8 pairs, cap {_cap_label(cap)}", ds_8,
            universe.with_fields(spec, max_concurrent=cap), regimes=reg_8)
        ladder[("12", cap)] = _score_universe(
            f"12 pairs, cap {_cap_label(cap)} (count-matched)", ds_all,
            universe.with_fields(spec, coverage=cov_w, max_concurrent=cap), regimes=reg_all)
    emit("**Pre-registered cap set — the decision is taken over these rows only.**")
    emit("")
    table([_card_row(ladder[(u, cap)])
           for cap in CAPS_PREREGISTERED for u in ("8", "12")])
    emit("")
    emit("*Texture only — the wider ladder. Not eligible to be chosen (M3_PROTOCOL §0).*")
    emit("")
    table([_card_row(ladder[(u, cap)]) for cap in CAPS_TEXTURE for u in ("8", "12")])
    emit("")

    # M3_PROTOCOL §4.2's ranking rule, applied inside each universe over the
    # pre-registered caps only.
    def best_cap(uni: str):
        cands = [(cap, ladder[(uni, cap)]) for cap in CAPS_PREREGISTERED]
        return sorted(cands, key=lambda kv: (-kv[1]["worst_net"],
                                             -kv[1]["taker14"]["net_bps"]))[0]

    cap_8, best_8 = best_cap("8")
    cap_12, best_12 = best_cap("12")
    emit(f"Best pre-registered cap by worst-window net at taker: **8 pairs → "
         f"`max_concurrent={_cap_label(cap_8)}`**, **12 pairs → "
         f"`max_concurrent={_cap_label(cap_12)}`**.")
    emit("")

    # --- TEST 3: the difference, its interval, and the criterion's power -----------------
    emit("## 3. TEST 3 — the fair difference, its interval, and each criterion's power")
    emit("")
    table([_card_row(best_8), _card_row(best_12)])
    emit("")
    d_fair = diff_line(best_12, best_8,
                       "THE FAIR TEST — wide − narrow, count-matched, each universe at its "
                       "own best pre-registered cap")
    emit("")
    arms = {
        f"8 pairs (cap {_cap_label(cap_8)}) — the INCUMBENT":
            universe.Arm(best_8["_trades"], seeds, cal),
        f"12 pairs (cap {_cap_label(cap_12)}, count-matched)":
            universe.Arm(best_12["_trades"], seeds, cal),
    }
    power = universe.criterion_power(arms, draws=args.draws)
    emit("⚠️ **Whose Tier 1 is this?** These three dumps are the 12-pair checkpoints T1, "
         "T2 and O8 — not the banked 8-pair family M3-2's winner was selected on. A Tier-1 "
         "failure in the table below is a statement about this checkpoint population, and "
         "is NOT the served policy failing its own certification.")
    emit("")
    emit(f"**Bootstrap failure rate of each Tier-1 criterion**, {args.draws:,} common "
         f"day-resamples (`universe.criterion_power`, seed {universe.BOOTSTRAP_SEED}). "
         f"Read the incumbent's row first: a criterion the incumbent also fails half the "
         f"time cannot arbitrate between the two universes.")
    emit("")
    emit("| arm | | P1 | P2 | P3 | P4 | P5 | P6 | all six |")
    emit("|---|---|---:|---:|---:|---:|---:|---:|---:|")
    observed = {"8 pairs (cap %s) — the INCUMBENT" % _cap_label(cap_8): best_8,
                "12 pairs (cap %s, count-matched)" % _cap_label(cap_12): best_12}
    for _, r in power.iterrows():
        # The point result first, then how often a resample of the same days would have
        # flipped it. A criterion is only evidence where those two lines disagree.
        obs = observed[r["arm"]]["tier1"]
        emit(f"| {r['arm']} | observed | " + " | ".join(
            ("Y" if obs[c] else "**N**") for c in ("P1", "P2", "P3", "P4", "P5", "P6", "PASS")) + " |")
        emit(f"| | fails in | " + " | ".join(
            f"{r[c]:.1%}" for c in ("P1", "P2", "P3", "P4", "P5", "P6", "PASS")) + " |")
    emit("")

    # --- the verdict, by the rule pre-registered at the top of this section --------------
    emit("## Verdict, by the rule committed above before this ran")
    emit("")
    lo, hi = d_fair["lo95_bps"], d_fair["hi95_bps"]
    if lo > 0:
        verdict = ("**ADOPT 12 pairs.** The paired interval on the fair test lies entirely "
                   "above zero.")
    elif hi < 0:
        verdict = ("**CLOSE 12 pairs.** The paired interval on the fair test lies entirely "
                   "below zero.")
    else:
        verdict = ("**UNDECIDED — the incumbent 8-pair universe stands by default.** The "
                   "paired interval on the fair test spans zero, so this data cannot "
                   "separate the two universes in either direction.")
    emit(f"{verdict} Fair-test difference **{d_fair['diff_bps']:+.2f} bps**, 95% CI "
         f"[{lo:+.2f}, {hi:+.2f}], over {d_fair['clusters']} exit-day clusters.")
    emit("")
    emit(f"**And the fair test's point estimate is not a universe effect anyway.** §1b "
         f"decomposes it: tightening the confidence cut is worth {d_sel['diff_bps']:+.2f} "
         f"bps on the 8-pair universe by itself, while widening 8 → 12 pairs at that same "
         f"cut is worth {d_uni['diff_bps']:+.2f} bps, 95% CI [{d_uni['lo95_bps']:+.2f}, "
         f"{d_uni['hi95_bps']:+.2f}]. Almost all of the {d_fair['diff_bps']:+.2f} is the "
         f"cut, not the pairs — and the universe term, cleanly separated, is a small "
         f"NEGATIVE point estimate with an interval that still spans zero. Three "
         f"comparisons (coverage-matched, count-matched, cut-matched) now put the universe "
         f"effect within a couple of bps of zero in both directions.")
    emit("")
    emit("**What the concurrency cap turned out to be worth: nothing, on either universe.** "
         "§1.10 read the widened drawdown (−2.83 → −4.53) as an argument for re-tuning the "
         "cap. Re-tuned over the pre-registered set it is not: `max_concurrent=none` wins "
         "on both universes, and every cap in the texture ladder costs net bps. A cap does "
         "cut drawdown, and it buys that by refusing profitable trades.")
    emit("")
    emit("**The criterion-power table settles what §1.10 could only suspect.** P5 — the "
         "all-seeds-positive check an earlier draft used to reject 12 pairs — fails on the "
         "INCUMBENT in "
         f"{power.loc[0, 'P5']:.1%} of resamples against {power.loc[1, 'P5']:.1%} on the "
         "challenger. It cannot decide anything. The criterion that actually bites is "
         "**P3, the −5 bps worst-window floor**, which fails on both arms in the observed "
         f"data and in {power.loc[0, 'P3']:.1%} / {power.loc[1, 'P3']:.1%} of resamples. "
         "**Window 3 is the binding constraint on this policy, and it is not a universe "
         "problem** — widening the pair set does not touch it.")
    emit("")
    emit(f"**What this test could have detected.** The cluster-robust SE on the difference "
         f"is {d_fair['se_bps']:.2f} bps, so at 80% power it resolves effects of about "
         f"±{2.8 * d_fair['se_bps']:.1f} bps and nothing smaller. That bound is a property "
         f"of the ~{d_fair['clusters']} independent exit days this evaluation period "
         f"contains, not of the policy or of the number of seeds — pooling more seeds adds "
         f"correlated trades inside the same days and does not move it (§1.10). **A real "
         f"universe effect of the size anyone cared about (+7.5 bps) is roughly a third of "
         f"what this evaluation period can resolve.** No further offline work on these "
         f"dumps, and no further seeds, can settle 8-vs-12: only a longer evaluation "
         f"period can, and that is calendar, not compute.")
    emit("")
    emit("### One observation that is NOT a recommendation")
    emit("")
    emit(f"On these three checkpoints the 8-pair universe scores {n_sel['taker14']['net_bps']:+.2f} "
         f"net bps at cov {cov_w:.5f} against {n_cov['taker14']['net_bps']:+.2f} at cov "
         f"{spec.coverage:g}, with a better worst window "
         f"({n_sel['worst_net']:+.2f} vs {n_cov['worst_net']:+.2f}) and a higher Sharpe "
         f"({n_sel['taker14']['sharpe']:.2f} vs {n_cov['taker14']['sharpe']:.2f}). **Do "
         f"not act on that here.** Coverage is a searched dimension of the M3-2 grid, "
         f"which chose 0.02 on the banked 8-pair family; re-picking it on a different "
         f"checkpoint population after seeing the numbers is precisely the shopping "
         f"M3_PROTOCOL §0 forbids. If coverage is to be revisited it goes through a fresh "
         f"pre-registration on the population the decision will be served from.")
    emit("")

    path = os.path.join("output", "m3", "T6_RESULTS.md")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as fh:
        fh.write(chr(10).join(lines) + chr(10))
    print(f"{chr(10)}[report written to {path}] — copy it to its canonical home:")
    print("  cp ml/train/output/m3/T6_RESULTS.md docs/T6_RESULTS.md")
    return 0


def cmd_bookprep(args) -> int:
    """Print the facts M3-4's pre-registration rests on — DATA QUALITY ONLY.

    The third in the line `power` / `fitprep` started, and the one with the most to correct:
    M3_PLAN §2 M3-4 described the ladder as a 5s series and the tape as per-window high/low,
    and neither is true (see the module docstring). No fill rate, queue drain, adverse
    selection or effective cost appears here — those are the study, and
    docs/M3_4_PROTOCOL.md is committed before any of them is computed.
    """
    return bookprep.audit()


def cmd_execcost(args) -> int:
    """M3-4 — run the execution-cost study docs/M3_4_PROTOCOL.md pre-registers.

    The protocol is committed; this command only executes it. Two inputs are built here
    rather than inside `execcost` so the module stays free of the grid's definition:

      * the M3-2 winner's own trade ledger, for L3 and for §5.2 clause 2's re-score;
      * the 40 pre-registered configurations, RE-SCORED at the measured cost.

    🔴 Re-scoring is not re-searching (§5.4). `primary_grid()` is the same list M3-2 ran;
    nothing is added, dropped or re-tuned, and if the measured cost changes which config
    ranks first that is a finding to report, never a promotion.
    """
    ds = dumps.load_baseline(pairs=dumps.BASE8)
    regimes = {d.seed: regime.build(d.df) for d in ds}

    winner = backtest.run(ds, backtest.PolicySpec(label="M3-2 winner", **WINNER_SPEC),
                          regimes).trades

    grid = []
    if not args.no_grid:
        for spec in primary_grid():
            grid.append((spec.label or str(spec), backtest.run(ds, spec, regimes).trades))

    return execcost.run_study(winner, grid, levels=args.levels)


def cmd_policy(args) -> int:
    ds = dumps.load_baseline(pairs=dumps.BASE8)
    if args.winner:
        # Verbatim from WINNER_SPEC rather than retyped as flags. Transcribing the winner
        # by hand at each call site is how a "re-score of the incumbent" quietly becomes a
        # score of something else — `--label winner` names a policy, it does not select one.
        spec = backtest.PolicySpec(label=args.label or "M3-2 winner", **WINNER_SPEC)
        return _print_policy(ds, spec)
    spec = backtest.PolicySpec(
        coverage=args.coverage,
        signal_horizon=args.signal_horizon,
        hold_horizon=args.hold_horizon,
        regime_col=args.regime_col,
        regime_quantile=args.regime_quantile,
        regime_min=args.regime_min,
        size_by_regime=args.size_by_regime,
        max_concurrent=args.max_concurrent,
        sides=args.sides,
        label=args.label or "policy",
    )
    return _print_policy(ds, spec)


def _print_policy(ds: list, spec: backtest.PolicySpec) -> int:
    regimes = {d.seed: regime.build(d.df) for d in ds} if spec.regime_col else None
    res = backtest.run(ds, spec, regimes)
    t = res.trades

    print(f"\npolicy: {spec}")
    print(f"per-seed confidence thresholds: "
          + ", ".join(f"{k}={v:.4f}" for k, v in res.thresholds.items()))
    if res.regime_thresholds:
        print("per-seed regime thresholds:   "
              + ", ".join(f"{k}={v:.4f}" for k, v in res.regime_thresholds.items()))

    span = metrics.span_days(t)
    for cost, name in ((metrics.MAKER_COST_BPS, "maker 5bps"), (metrics.TAKER_COST_BPS, "taker 14bps")):
        s = metrics.summarise(t, cost, span, n_seeds=len(ds))
        print(f"\n--- {name} " + "-" * 60)
        print(f"trades={s['trades']:,}  gross={s['gross_bps']:+.2f}bps  net={s['net_bps']:+.2f}bps  "
              f"win={s['win']:.3f}  trades/day={s['trades_per_day']:.2f}  "
              f"maxdd={s['maxdd']:.4f}  sharpe={s['sharpe']:.2f}")
        w = metrics.by_window(t, cost, n_seeds=len(ds))
        print(w.to_string(index=False, float_format=lambda v: f"{v:+.3f}"))
        # The per-window means above have no uncertainty attached, and w1..w4 is the axis
        # RETRAIN_PLAN §5 reads decay off — a window ranking without intervals is not a
        # reading. Clustered on the exit day, per metrics.clustered_mean_bps.
        print(f"  {'window':<8}{'n':>7}{'clusters':>10}{'net bps':>10}"
              f"{'95% CI (day-clustered)':>26}")
        for name in ("w1", "w2", "w3", "w4"):
            sub = dumps.add_window(t, ts_col="entry_ts")
            sub = sub[sub["window"] == name]
            c = metrics.clustered_mean_bps(sub, cost)
            ci = f"[{c['lo95_bps']:+.1f}, {c['hi95_bps']:+.1f}]" if c["clusters"] > 1 else "n/a"
            print(f"  {name:<8}{c['n']:>7,}{c['clusters']:>10,}{c['mean_bps']:>+10.2f}{ci:>26}")
        worst = w.loc[w["net_bps"].idxmin()]
        print(f"WORST WINDOW: {worst['window']}  net={worst['net_bps']:+.2f}bps  "
              f"(n={int(worst['trades'])}) — this is the number M3-1 scores on")
        print(metrics.side_split(t, cost).to_string(index=False,
                                                    float_format=lambda v: f"{v:+.3f}"))
    return 0


# The live executor's catastrophe brake, read off apps/fluxtrader .. risk_manager.ex:
# `stop_loss_pct: 0.02` and `take_profit_ratio: 2.0`. Restated here as the numbers M3-0b
# has to price, because they are the deviation M3-5 shipped and nothing has measured.
LIVE_STOP, LIVE_TARGET = 0.02, 0.04

# M3-4's measured pooled round trip (M3_4_RESULTS.md §1), used here only as the reference
# line for "what the winner nets today". Funding is ADDITIVE and independent of the cost
# line, so the delta this section reports would be the same against 14 bps or against the
# per-pair costs — the constant only sets the number it is a delta from.
MEASURED_POOLED_BPS = 9.842


def _winner_trades():
    """The M3-2 winner's pooled trade ledger — the population every M3-0b number lands on."""
    ds = dumps.load_baseline(pairs=dumps.BASE8)
    regimes = {d.seed: regime.build(d.df) for d in ds}
    res = backtest.run(ds, backtest.PolicySpec(label="M3-2 winner", **WINNER_SPEC), regimes)
    return ds, res.trades



def _conformance(t: pd.DataFrame, n_seeds: int, label: str) -> None:
    """What the rule DOES, independent of what it earns.

    The forward test cannot resolve P&L for months, but it can be checked against this in a
    week: a served policy whose pair mix, side mix, trade rate and entry-confidence band all
    sit outside the arm it is supposed to be running is not that arm, and no amount of
    calendar time fixes it.
    """
    if t.empty:
        print(f"  {label}: no trades")
        return
    span = metrics.span_days(t)
    top = t["pair"].value_counts(normalize=True)
    print(f"  {label}")
    print(f"    trades/day {len(t) / n_seeds / span:>6.2f}   "
          f"long {float((t['side'] > 0).mean()):.0%} / short {float((t['side'] < 0).mean()):.0%}   "
          f"pairs {t['pair'].nunique()}   top pair {top.index[0]} {top.iloc[0]:.0%}")
    c = t["conf"].astype(float)
    print(f"    entry conf   min {c.min():.4f}  p25 {c.quantile(.25):.4f}  "
          f"med {c.median():.4f}  p75 {c.quantile(.75):.4f}  max {c.max():.4f}")
    s = t["size"].astype(float)
    print(f"    size         mean {s.mean():.3f}  "
          + "  ".join(f"{v:.2f}x {float((np.isclose(s, v)).mean()):.0%}"
                      for v in (1/3, 2/3, 1.0, 4/3, 5/3)))


def cmd_folds(args) -> int:
    """WALKFORWARD_PROTOCOL §3 — score the incumbent on the walk-forward folds.

    The specs are taken from WINNER_SPEC and GRID_WINNER_SPEC rather than retyped, for the
    reason cmd_policy gives: transcribing the incumbent by hand at each call site is how a
    re-score of the incumbent quietly becomes a score of something else.
    """
    if getattr(args, "contrast", None):
        return walkforward.contrast_report(WINNER_SPEC, other_era=args.contrast,
                                           universe=args.universe)
    return walkforward.report(WINNER_SPEC, GRID_WINNER_SPEC, universe=args.universe)


def cmd_dryspells(args) -> int:
    """WALKFORWARD_PROTOCOL §4.2 — restate the retrain trigger's N from the folds.

    The statistic is fixed by §8, which was written and committed before this function
    existed; every constant lives in `walkforward`, not here.
    """
    return walkforward.dryspell_report(universe=args.universe)


def cmd_coverage12(args) -> int:
    """WALKFORWARD_PROTOCOL §9.1 — served coverage at twelve pairs, on the folds.

    Same incumbent spec as cmd_folds, for the same reason. The stage decides which folds
    are read; the constants live in `walkforward`, not here.
    """
    return walkforward.coverage12_report(WINNER_SPEC, stage=args.stage,
                                         exploration_recorded=args.exploration_recorded)


def cmd_hourofday(args) -> int:
    """WALKFORWARD_PROTOCOL §9.2 — the hour-of-day probe, on the folds."""
    hours = tuple(int(h) for h in args.hours.split(",")) if args.hours else None
    if hours and any(h < 0 or h > 23 for h in hours):
        raise SystemExit("--hours takes UTC hours 0..23")
    return walkforward.hourofday_report(WINNER_SPEC, stage=args.stage,
                                        exploration_recorded=args.exploration_recorded,
                                        hours=hours)


def cmd_marketneutral(args) -> int:
    """WALKFORWARD_PROTOCOL §9.3 — the market-neutral probe, on the folds."""
    return walkforward.marketneutral_report(WINNER_SPEC, stage=args.stage,
                                            exploration_recorded=args.exploration_recorded)


def cmd_rlgate(args) -> int:
    """WALKFORWARD_PROTOCOL §9.4 — the learned/RL eligibility gate, on the folds.

    Both specs come from WINNER_SPEC / GRID_WINNER_SPEC for cmd_folds' reason; the second
    stand-in and every constant live in `walkforward`. Nothing is fitted.
    """
    return walkforward.rlgate_report(WINNER_SPEC, GRID_WINNER_SPEC)


def cmd_learnfolds(args) -> int:
    """WALKFORWARD_PROTOCOL §9.5 — the learned challenger on the folds."""
    from . import learnfolds
    return learnfolds.report(WINNER_SPEC, stage=args.stage,
                             exploration_recorded=args.exploration_recorded,
                             config=args.config)


def cmd_magsize(args) -> int:
    """WALKFORWARD_PROTOCOL §9.6 — X3: predicted-magnitude sizing on the folds."""
    from . import magsize
    return magsize.report(WINNER_SPEC, stage=args.stage,
                          exploration_recorded=args.exploration_recorded)


def cmd_basketcall(args) -> int:
    """WALKFORWARD_PROTOCOL §9.11 — X30: the averaged call traded on the ten non-BTC/ETH pairs."""
    from . import basketcall
    return basketcall.report(WINNER_SPEC, stage=args.stage,
                             exploration_recorded=args.exploration_recorded)


def cmd_drift(args) -> int:
    """WALKFORWARD_PROTOCOL §9.12 — X31 (the random-entry control) and X31-B (no short entries)."""
    from . import drift
    return drift.report(WINNER_SPEC, stage=args.stage,
                        exploration_recorded=args.exploration_recorded, questions=args.questions)


def cmd_reversal(args) -> int:
    """WALKFORWARD_PROTOCOL §9.13 — X34: a rule with no model, entering against the last day's move."""
    from . import reversal
    return reversal.report(WINNER_SPEC, stage=args.stage, exploration_recorded=args.exploration_recorded)


def cmd_pairkey(args) -> int:
    """WALKFORWARD_PROTOCOL §9.10 — X25: the traded set and the ladder key on the incumbent's trades."""
    from . import pairkey
    if args.fetch_dvol:
        return pairkey.fetch_dvol()
    if not args.stage:
        raise SystemExit("pairkey needs --stage explore|confirm (or --fetch-dvol)")
    return pairkey.report(WINNER_SPEC, stage=args.stage,
                          exploration_recorded=args.exploration_recorded,
                          questions=args.questions)


def cmd_exits(args) -> int:
    """WALKFORWARD_PROTOCOL §9.7 — X4: signal-conditioned exits on the folds."""
    from . import exits
    return exits.report(WINNER_SPEC, stage=args.stage,
                        exploration_recorded=args.exploration_recorded, config=args.config)


def cmd_pathexits(args) -> int:
    """WALKFORWARD_PROTOCOL §9.8 — X6: price-path exits (vol-scaled and trailing stops) on the folds."""
    from . import pathexits
    return pathexits.report(WINNER_SPEC, stage=args.stage,
                            exploration_recorded=args.exploration_recorded, config=args.config)


def cmd_bookentry(args) -> int:
    """BOOK_WAVE2_PLAN §E1 — book-timed entry, paired on the incumbent's trades."""
    from . import bookentry
    return bookentry.report(WINNER_SPEC, stage=args.stage,
                            exploration_recorded=args.exploration_recorded, config=args.config)


def cmd_longhead(args) -> int:
    """WALKFORWARD_PROTOCOL §9.9 — X18: the 1440-minute head as its own policy arm."""
    from . import longhead
    return longhead.report(WINNER_SPEC, stage=args.stage,
                           exploration_recorded=args.exploration_recorded)


def cmd_bookladder(args) -> int:
    """BOOK_ERA_PLAN §R.4 — X7: a book observable as the size-ladder key."""
    from . import bookladder
    if args.stage == "archive-confirm":
        # BOOK_WAVE2_PLAN §K1: X7's key rebuilt from the archive, read on P1 / P2. Refuses
        # without `archivekey check`'s PASS marker, and refuses a second look at a population.
        from . import archivekey
        if not args.population:
            raise SystemExit("--stage archive-confirm needs --population P1|P2")
        return archivekey.confirm_report(WINNER_SPEC, args.population, table=args.book_table)
    return bookladder.report(WINNER_SPEC, stage=args.stage,
                             exploration_recorded=args.exploration_recorded, config=args.config)


def cmd_bookfilter(args) -> int:
    """BOOK_WAVE2_PLAN §S1 — X23: own-pair book state at the decision as a filter on the policy's entries."""
    from . import bookfilter
    return bookfilter.report(WINNER_SPEC, stage=args.stage, ledger=args.ledger, book=args.book,
                             exploration_recorded=args.exploration_recorded, config=args.config)


def cmd_fidelity(args) -> int:
    """Does the SERVED implementation score like the one M3-2 selected?"""
    wide = args.universe == "12"
    if wide:
        ds = [dumps.load(dumps.O8_RUN, seed="o8")]
        universe_label = "O8, 12 pairs, single seed — the served universe"
    else:
        ds = dumps.load_baseline(pairs=dumps.BASE8)
        universe_label = "the three banked seeds, 8 pairs — the population M3-2 chose on"

    spec = backtest.PolicySpec(label="served", **WINNER_SPEC)
    regimes = {d.seed: regime.build(d.df) for d in ds}
    n_seeds = len(ds)

    print(f"\nFIDELITY REPLAY — {universe_label}")
    print(f"policy: {spec}")
    print(f"live constants: rank window {livemode.RANK_WINDOW_DAYS}d / floor "
          f"{livemode.MIN_RANK_BARS:,} bars   ladder window {livemode.REGIME_WINDOW_DAYS}d / "
          f"floor {livemode.REGIME_MIN_BARS:,} bars")
    print("\nacceptance ----------------------------------------------------------------")
    livemode.validate_fidelity(ds, spec, regimes)

    results = {}
    for arm in livemode.ARMS:
        results[arm.label] = livemode.run(ds, spec, regimes, arm)

    print("\nthe cut ---------------------------------------------------------------------")
    ref = results[livemode.ARMS[0].label]
    print("  fixed  " + "  ".join(f"{k}={v:.4f}" for k, v in ref.fixed_thresholds.items()))
    for seed, st in results[livemode.ARMS[3].label].rolling_threshold_stats.items():
        print(f"  rolling {seed}: mean {st['mean']:.4f}  range [{st['min']:.4f}, {st['max']:.4f}]"
              f"  below the fixed cut on {st['p_below_fixed']:.0%} of warm bars"
              f"  (cold {st['cold_ts']:,}/{st['ts']:,} ts)")

    for cost, name in ((metrics.MAKER_COST_BPS, "maker 5bps"),
                       (metrics.TAKER_COST_BPS, "taker 14bps")):
        print(f"\n--- {name} " + "-" * 58)
        rows = []
        for arm in livemode.ARMS:
            t = results[arm.label].trades
            s = metrics.summarise(t, cost, metrics.span_days(t), n_seeds=n_seeds)
            w = metrics.by_window(t, cost, n_seeds=n_seeds)
            worst = w.loc[w["net_bps"].idxmin()] if len(w) else None
            ci = metrics.clustered_mean_bps(t, cost)
            rows.append({
                "arm": arm.label, "trades": s["trades"], "net_bps": s["net_bps"],
                "lo95": ci["lo95_bps"], "hi95": ci["hi95_bps"],
                "worst_w": f"{worst['window']} {worst['net_bps']:+.2f}" if worst is not None else "",
                "per_day": s["trades_per_day"], "sharpe": s["sharpe"],
            })
        hdr = f"{'arm':<44}{'trades':>8}{'net bps':>10}{'95% CI (clustered)':>24}{'worst w':>12}{'/day':>7}{'sharpe':>8}"
        print(hdr)
        for r in rows:
            ci = f"[{r['lo95']:+.1f}, {r['hi95']:+.1f}]"
            print(f"{r['arm']:<44}{r['trades']:>8,}{r['net_bps']:>+10.2f}{ci:>24}"
                  f"{r['worst_w']:>12}{r['per_day']:>7.2f}{r['sharpe']:>8.2f}")

    print("\nconformance — what each rule DOES ------------------------------------------")
    for arm in (livemode.ARMS[0], livemode.ARMS[3]):
        _conformance(results[arm.label].trades, n_seeds, arm.label)

    print("\noverlap ---------------------------------------------------------------------")
    a = results[livemode.ARMS[0].label].trades
    d = results[livemode.ARMS[3].label].trades
    key = ["seed", "pair", "entry_ts"]
    shared = a.merge(d[key], on=key, how="inner")
    print(f"  arm A takes {len(a):,} trades, arm D takes {len(d):,}; "
          f"{len(shared):,} are the same (pair, bar).")
    if len(d):
        below = float((d["conf"].astype(float) <
                       d["seed"].map(results[livemode.ARMS[0].label].fixed_thresholds)).mean())
        print(f"  {below:.0%} of arm D's trades are on bars the FIXED cut rejects — "
              f"the live ledger's first twelve are 12/12.")
    return 0


def cmd_bookaudit(args) -> int:
    """B1 — the economic information check. BOOK_ERA_PLAN §B1, gate §4.1."""
    df5 = bookaudit.build("5m")
    df1 = bookaudit.build("1m")
    tbl, diag, cut = bookaudit.score(df5)
    cut_ts = pd.to_datetime(cut, unit="ns", utc=True)

    print("\nB1 — ECONOMIC INFORMATION CHECK (BOOK_ERA_PLAN §B1)")
    print(f"  book_era_5m: {len(df5):,} rows x {df5['pair'].nunique()} pairs   "
          f"book_era_1m: {len(df1):,} rows")
    print(f"  chronological split at {cut_ts:%Y-%m-%d %H:%M} UTC — "
          f"sign and percentile map fitted on half 1, EVERY number below is half 2")
    print(f"  cost lines: maker {bookaudit.MAKER_BPS:.0f} bps   "
          f"taker {bookaudit.TAKER_BPS:.0f} bps round trip")

    print("\nper-horizon sd — §B1 point 4, replacing §1.2's sqrt(t) estimates -----------")
    sd = bookaudit.sd_by_horizon(df5, df1)
    print(sd.to_string(index=False, float_format=lambda v: f"{v:,.2f}"))
    print("  `ratio` < 1 means the real sd grows SLOWER than sqrt(t) — the fee wall at short")
    print("  horizons is then even harder than §1.2 assumed, not easier.")

    print("\nbps by feature x horizon x coverage — half 2 only --------------------------")
    print("  Two numbers per cell: RAW mean signed return, and (in the second block) the")
    print("  EXCESS over the period's own drift. The book era is three weeks of one market;")
    print("  if it drifted up, every long-biased slice earns that drift for free.")
    for h in bookaudit.HORIZONS:
        tag = "  (NEGATIVE CONTROL — a book feature 'beating' the model here is a bug flag)" \
            if h == 240 else ""
        sub = tbl[tbl["h"] == h].copy()
        if sub.empty:
            continue
        ns = sub.pivot(index="feature", columns="cov", values="n")
        drift = sub["all_bps"].iloc[0]
        print(f"\n  horizon {h}m{tag}")
        print(f"    period drift (mean over ALL half-2 bars): {drift:+.2f} bps   "
              f"n at cov 0.05 = {int(ns[0.05].iloc[0]):,}")
        print("    RAW mean signed return, bps/trade")
        print(sub.pivot(index="feature", columns="cov", values="bps_h2")
              .to_string(float_format=lambda v: f"{v:+8.2f}"))
        print("    EXCESS over drift, bps/trade  <- this is the column that is about the feature")
        print(sub.pivot(index="feature", columns="cov", values="excess_bps")
              .to_string(float_format=lambda v: f"{v:+8.2f}"))
        top = sub[sub["cov"] == bookaudit.GATE_COVERAGE].set_index("feature")
        print(f"    EXCESS at cov 5% with a DAY-CLUSTERED 95% CI ({int(top['clusters'].iloc[0])} "
              f"clusters) — overlapping windows make sd/sqrt(n) far too tight")
        for f, r in top.iterrows():
            flag = "  *" if r["excess_lo95"] > 0 else ""
            print(f"      {f:<20}{r['excess_bps']:+8.2f}  "
                  f"[{r['excess_lo95']:+7.2f}, {r['excess_hi95']:+7.2f}]{flag}")
    n_feat = tbl["feature"].nunique()
    print("\n  ⚠️ `imbalance` and `bid_ask_vol_ratio` are monotone transforms of each other")
    print("  ((b-a)/(b+a) versus b/a), so every rank-based number above is identical for the")
    print(f"  two. There are {n_feat - 1} distinct features here, not {n_feat}.")

    print("\nDIRECTIONAL vs VOL-PROXY — the split §0.4 depends on -----------------------")
    cls = bookaudit.classify(diag)
    show = cls[["feature", "h", "n_h2", "rho_h1", "rho_h2", "sign_agrees",
                "dir_rho", "vol_rho", "class"]]
    print(show.to_string(index=False, float_format=lambda v: f"{v:+.4f}"))
    print("  A VOL-PROXY is NOT a failure: it is useless to M2 (which emits direction) and is")
    print("  exactly what B2 tests as an M3 regime observable. See §0.4.")

    print("\n§4.1 GATE (B1 -> B3) ------------------------------------------------------")
    g = bookaudit.gate(tbl, diag)
    print(f"  needs: top-{bookaudit.GATE_COVERAGE:.0%} mean signed return > "
          f"+{bookaudit.GATE_MIN_BPS:.0f} bps at a horizon <= {bookaudit.GATE_MAX_HORIZON}m, "
          f"n >= {bookaudit.GATE_MIN_N:,}, sign agreeing across the halves")
    print(f"  {g['why']}")
    if g.get("shown"):
        print(f"  evidence anyway: {g['shown']}")
    if g["status"] == "NOT EVALUABLE":
        print("  VERDICT: NOT EVALUABLE — the gate cannot run on this much data.")
        print("  🔴 This is NOT a FAIL and must not be recorded as one. A criterion has to be")
        print("  shown to have the power to decide before it decides. Either wait for the")
        print("  window to grow past the n floor, or re-pre-register the floor BEFORE looking")
        print("  at the numbers again — never after.")
    elif g["pass"]:
        print("  VERDICT: PASS — B3 is authorised")
    else:
        print("  VERDICT: FAIL — B3 does NOT happen")
        print("  Per §4.1 this number is NOT negotiable downward after the fact. If B2 also")
        print("  fails §4.2, §4.4 closes the wave until >=90 days of book history (~2026-10-15).")

    out = os.path.join(bookaudit.BOOK_DIR, "b1_bps_table.csv")
    tbl.to_csv(out, index=False)
    cls.to_csv(os.path.join(bookaudit.BOOK_DIR, "b1_classification.csv"), index=False)
    print(f"\n  wrote {out} and b1_classification.csv")
    return 0


def cmd_bookregime(args) -> int:
    """B2 — book features as M3 regime observables. BOOK_ERA_PLAN §B2, gate §4.2."""
    ds = dumps.load_baseline(pairs=dumps.BASE8)
    book = bookregime.load_book(dumps.BASE8)
    obs = bookregime.observables(book)

    print("\nB2 — BOOK FEATURES AS M3 REGIME OBSERVABLES (BOOK_ERA_PLAN §B2)")
    print(f"  book era: {len(book):,} bars x {book['pair'].nunique()} pairs, "
          f"{pd.to_datetime(book['ts'].min(), unit='ns', utc=True):%Y-%m-%d} .. "
          f"{pd.to_datetime(book['ts'].max(), unit='ns', utc=True):%Y-%m-%d}")
    print(f"  incumbent: {bookregime.INCUMBENT} (trailing 24h) — candidates are CONTEMPORANEOUS")
    print(f"  gate on the top {1 - bookregime.REGIME_QUANTILE:.0%} of BARS, per Q1's framing")

    res = bookregime.run(ds, book, obs)
    for c in bookregime.COVERAGES:
        r = res[c]
        print(f"\n--- coverage {c:.0%} " + "-" * 56)
        print(f"  baseline, no gate:            {r['baseline']['gross_bps']:+8.2f} gross bps "
              f"(n={r['baseline']['n']:,})")
        print(f"  baseline inside calm BTC:     {r['baseline_calm']['gross_bps']:+8.2f} gross bps "
              f"(n={r['baseline_calm']['n']:,})")
        t = r["rows"]
        print(f"    baseline day-clustered 95% CI: +/-{1.96 * r['baseline']['clustered_se']:.2f} bps "
              f"on {r['baseline']['clusters']} day clusters")
        print(f"\n  {'observable':<22}{'n':>7}{'marginal':>11}{'+/-95':>7}{'lift':>9}"
              f"{'n':>8}{'conditional':>13}{'lift':>9}   seeds")
        for row in t.itertuples():
            tag = "" if row.primary else "  (diagnostic, not a test)"
            signs = [np.sign(v) for v in row.seed_lifts.values() if np.isfinite(v)]
            agree = "agree" if len(set(signs)) == 1 else "SPLIT"
            print(f"  {row.observable:<22}{row.n_marg:>7,}{row.marg_bps:>+11.2f}"
                  f"{1.96 * row.marg_se:>7.2f}{row.marg_lift:>+9.2f}{row.n_cond:>8,}"
                  f"{row.cond_bps:>+13.2f}{row.cond_lift:>+9.2f}   {agree}{tag}")
        print("    `+/-95` is the gated arm's own day-clustered half-width; the lift's CI is")
        print("    wider still (two arms). Read it before reading the lift.")

    print("\n§4.2 GATE ------------------------------------------------------------------")
    g = bookregime.gate(res)
    print(f"  needs: marginal lift > +{bookregime.GATE_LIFT_BPS:.0f} gross bps at cov 2%, "
          f"a positive CONDITIONAL lift, and the sign agreeing across all three seeds")
    print(g["rows"].to_string(index=False, float_format=lambda v: f"{v:+.2f}"))
    days = (book["ts"].max() - book["ts"].min()) / (86_400 * 1e9)
    if g["pass"]:
        print("  VERDICT: PASS — carry the observable into M3 as a HYPOTHESIS, per §4.2.")
        print(f"  It is still {days:.0f} days. Re-test when the window is longer before it becomes")
        print("  load-bearing in a policy.")
    else:
        print(f"  VERDICT: NOT YET DECIDABLE — no candidate clears +{bookregime.GATE_LIFT_BPS:.0f} bps.")
        print(f"  🔴 This is NOT a negative result. §1.6 put the 38-day cov02 CI half-width at")
        print(f"  +/-{bookregime.CI_HALF_WIDTH_BPS:.0f} bps; the measured `+/-95` column above is what")
        print(f"  {days:.0f} days resolve. A REAL effect smaller than that would fail this gate too.")
        print("  Record it as 'not yet decidable', per §4.2, never as 'the book is useless'.")
    return 0

def cmd_sidetable(args) -> int:
    """M3-0b — build the price/funding side-table, prove it, and price what it unlocks."""
    print("=" * 88)
    print("M3-0b — THE PRICE/FUNDING SIDE-TABLE")
    print("=" * 88)

    st = sidetable.build_price_table("5m")
    t = pd.to_datetime(st["ts"], unit="ns", utc=True)
    print(f"grid: {len(st):,} bars x {st['pair'].nunique()} pairs, "
          f"{t.min():%Y-%m-%d} .. {t.max():%Y-%m-%d}")

    print("\n" + "=" * 88)
    print("A. ACCEPTANCE TEST — the gate. Rebuilt fwd_ret_240 vs each dump's own fwd_ret.")
    print("   The dumps store fwd_ret as float32, so the test is EXACT EQUALITY after a")
    print("   float32 round-trip, not a tolerance: a rebuild that merely rounds close would")
    print("   pass a 1e-6 check while quietly describing a different series.")
    print("=" * 88)
    runs = dict(dumps.BASELINE_RUNS)
    runs["o8"] = dumps.O8_RUN
    failed = False
    for seed, run_id in runs.items():
        d = dumps.load(run_id, seed=seed)
        h = d.at(240)[["ts", "pair", "fwd_ret"]]
        m = h.merge(st[["pair", "ts", "fwd_ret_240"]], on=["pair", "ts"], how="left")
        miss = int(m["fwd_ret_240"].isna().sum())
        ok = m.dropna(subset=["fwd_ret_240"])
        exact = int((ok["fwd_ret"].to_numpy() ==
                     ok["fwd_ret_240"].to_numpy().astype(np.float32)).sum())
        diff = float((ok["fwd_ret"] - ok["fwd_ret_240"]).abs().max())
        bad = miss or exact != len(ok)
        failed |= bool(bad)
        print(f"  {seed} {run_id}: bars={len(m):>7,}  unmatched={miss:>5,}  "
              f"exact={exact:,}/{len(ok):,}  max|diff|={diff:.3e}  "
              f"{'FAIL' if bad else 'PASS'}")
    if failed:
        print("\n  🔴 ACCEPTANCE FAILED — nothing below is evidence.")
        return 1
    print("\n  ✅ ACCEPTANCE PASSED — the side-table describes the same series the dumps do.")

    print("\n" + "=" * 88)
    print("B. COVERAGE — what the table holds, per pair")
    print("=" * 88)
    g = st.groupby("pair")
    cov = pd.DataFrame({
        "bars": g.size(),
        "first": g["ts"].min().map(lambda v: f"{pd.Timestamp(v, tz='UTC'):%Y-%m-%d}"),
        "last": g["ts"].max().map(lambda v: f"{pd.Timestamp(v, tz='UTC'):%Y-%m-%d}"),
        "fwd240_ok": g["fwd_ret_240"].apply(lambda c: 1.0 - c.isna().mean()),
        "funding_fresh": g["has_funding"].mean(),
    })
    print(cov.to_string(float_format=lambda v: f"{v:.4f}"))

    ev = sidetable.funding_settlements(sidetable.load_funding())
    per = ev.groupby("pair").size()
    days = (t.max() - t.min()).total_seconds() / 86400.0
    print("\n  funding settlements per pair (per day, over the window):")
    print("   " + "  ".join(f"{p}={n / days:.2f}" for p, n in per.items()))
    odd = per[per > per.median() * 1.5]
    for p in odd.index:
        print(f"  ⚠️  {p} settles ~2x as often as the rest — a 4h funding cycle, not 8h. "
              f"A hardcoded 8h schedule would halve its funding.")

    ds, tr = _winner_trades()
    span = metrics.span_days(tr)
    print("\n" + "=" * 88)
    print("C. THE FUNDING TERM — M3's first non-zero funding number")
    print("   Every M3 result to date sets funding to zero. It is charged here on the M3-2")
    print("   winner's own trades: positive = a cost. It is LUMPY, not proportional to the")
    print("   hold — a 4h position pays only if a settlement instant falls inside it.")
    print("=" * 88)
    fund = sidetable.funding_cost_bps(tr, ev)
    crossed = (fund != 0).mean()
    tt = pd.to_datetime(tr["entry_ts"], unit="ns", utc=True)
    dense = int((tt >= pd.Timestamp("2026-07-01", tz="UTC")).sum())
    print(f"  trades={len(tr):,}  crossing a settlement: {crossed:.1%}  "
          f"(a 4h hold against a mostly-8h cycle)")
    print(f"  last entry {tt.max():%Y-%m-%d}; only {dense} trades ({dense / len(tr):.1%}) fall "
          f"after 2026-07-01, which is\n  where the collector's dense mark-price poll begins "
          f"— so the settlement-detection rule matters\n  for very few of these trades, and "
          f"the market being calm since July is why.")
    print(f"  funding bps/trade: mean={fund.mean():+.3f}  "
          f"median={fund.median():+.3f}  p5={fund.quantile(.05):+.3f}  "
          f"p95={fund.quantile(.95):+.3f}  max cost={fund.max():+.2f}")
    paid = fund[fund > 0].sum() / len(tr)
    earned = -fund[fund < 0].sum() / len(tr)
    print(f"  it PAYS as often as it costs: earned {earned:.3f} bps/trade, "
          f"paid {paid:.3f} bps/trade  ->  net {fund.mean():+.3f}")
    base = metrics.summarise(tr, MEASURED_POOLED_BPS, span, n_seeds=len(ds))
    print(f"\n  the winner's net bps/trade moves {base['net_bps']:+.2f} -> "
          f"{base['net_bps'] - fund.mean():+.2f} once funding is charged "
          f"({-fund.mean():+.3f} bps).")
    print("  🟢 VERDICT: funding is a rounding error at a 4h hold — well inside the noise")
    print("     on a per-trade sd of ~250 bps. It does not change any M3 conclusion, which")
    print("     is itself the finding: it was an unquantified open term until now, and the")
    print("     honest reason to charge it was that nobody had shown it was small.")

    print("\n" + "=" * 88)
    print("D. THE LIVE BRAKE — M3-5's stop/target, priced for the first time")
    print(f"   The deployed executor attaches SL {LIVE_STOP:.0%} / TP {LIVE_TARGET:.0%} to")
    print("   every `auto` entry. The policy was scored on a FIXED 4h hold, so that brake is")
    print("   an unmeasured deviation from the rule that was validated. This is the measure.")
    print("=" * 88)
    ent = tr[["pair", "entry_ts", "side", "size", "signed_ret"]].copy()
    for touch in ("intrabar", "close"):
        b = sidetable.barrier_exit(st, ent, tp=LIVE_TARGET, sl=LIVE_STOP,
                                   max_bars=48, touch=touch)
        _report_barrier(b, touch, span, len(ds))

    print("\n" + "=" * 88)
    print("E. A BARRIER LADDER — DESCRIPTIVE ONLY, NOT A POLICY SEARCH")
    print("   🔴 M3_PROTOCOL §0 forbids re-picking a searched dimension after seeing results.")
    print("   Nothing here is promoted and no winner is chosen: the point is to show the")
    print("   SHAPE of the barrier response, so that a future pre-registration can be")
    print("   written knowing what it is choosing between. Choosing a row of this table")
    print("   because it is the best row is precisely what the protocol prohibits.")
    print("=" * 88)
    rows = []
    for sl in (0.005, 0.01, 0.02):
        for ratio in (1.0, 2.0):
            b = sidetable.barrier_exit(st, ent, tp=sl * ratio, sl=sl, max_bars=48,
                                       touch="intrabar")
            v = b.dropna(subset=["barrier_ret"])
            net = (v["barrier_ret"] * v["size"]).mean() * metrics.BPS - metrics.TAKER_COST_BPS
            rows.append({
                "sl": f"{sl:.1%}", "tp": f"{sl * ratio:.1%}",
                "tp_hit": (v["barrier_exit"] == "tp").mean(),
                "sl_hit": (v["barrier_exit"] == "sl").mean(),
                "timeout": (v["barrier_exit"] == "timeout").mean(),
                "mean_bars": v["barrier_bars"].mean(),
                "net_bps@14": net,
            })
    print(pd.DataFrame(rows).to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    fixed_net = (tr["signed_ret"].mean() * metrics.BPS) - metrics.TAKER_COST_BPS
    print(f"\n  the fixed 4h hold, same trades, same cost line: {fixed_net:+.2f} bps")

    out = os.path.join(sidetable.EXPORT_DIR, "side_5m.parquet")
    st.to_parquet(out, index=False)
    print(f"\n  wrote {out}  ({len(st):,} rows)")
    return 0


def _report_barrier(b: pd.DataFrame, touch: str, span: float, n_seeds: int) -> None:
    v = b.dropna(subset=["barrier_ret"])
    lost = len(b) - len(v)
    fixed = (b["signed_ret"].mean()) * metrics.BPS
    got = (v["barrier_ret"] * v["size"]).mean() * metrics.BPS
    print(f"\n  --- touch={touch} " + "-" * 52)
    if lost:
        print(f"      {lost} entries had no matching grid bar and are excluded")
    print(f"      exits: tp={(v['barrier_exit'] == 'tp').mean():.1%}  "
          f"sl={(v['barrier_exit'] == 'sl').mean():.1%}  "
          f"timeout={(v['barrier_exit'] == 'timeout').mean():.1%}  "
          f"mean hold={v['barrier_bars'].mean() * 5:.0f}m of 240m")
    print(f"      gross bps/trade: fixed-hold {fixed:+.2f}  ->  with the brake {got:+.2f}  "
          f"({got - fixed:+.2f})")


def _bookera_acceptance(df: pd.DataFrame) -> None:
    """B0's own acceptance test — 🔴 'not optional' in BOOK_ERA_PLAN §B0.

    Run separately from M3-0b's even though the code path is shared, because the two tables
    are built from DIFFERENT exports: M3-0b's candles span the validation window and live in
    m3_0b/, B0's span the book era and live in m3_4/. A pass on one is not a pass on the
    other, and the whole point of the test is that the side-table describes the same series
    the dumps do.
    """
    print("  acceptance (B0 §B0, mandatory): fwd_ret_240 vs the dumps over the overlap")
    # 🔴 Which dumps can be a gate depends on WHEN the candles were exported. Every dump made
    # before the 2026-09-04 candle repair (the `prerepair` era and O8) was scored on partial
    # bars from 2026-07-18 to 09-03 (docs/CANDLE_POLL_DEFECT.md), so against an export pulled
    # after the repair they disagree on exactly those days — an expected mismatch, not an
    # alignment defect. Seen 2026-09-10: repaired s1/s2/s3 111k/111k exact, O8 42,859/121,188.
    # The gate is therefore the dumps of the era selected by M3_ERA; O8 is printed as a
    # labelled control so the signature stays visible.
    runs = list(dumps.BASELINE_RUNS.items()) + [("o8", dumps.O8_RUN)]
    for seed, run_id in runs:
        d = dumps.load(run_id, seed=seed)
        h = d.at(240)[["ts", "pair", "fwd_ret"]]
        m = h.merge(df[["pair", "ts", "fwd_ret_240"]], on=["pair", "ts"], how="inner")
        m = m.dropna(subset=["fwd_ret_240"])
        if m.empty:
            print(f"    {seed}: no overlap with the book era")
            continue
        exact = int((m["fwd_ret"].to_numpy() ==
                     m["fwd_ret_240"].to_numpy().astype(np.float32)).sum())
        gate = seed != "o8" and dumps.ERA == "repaired"
        if gate:
            tag = "PASS" if exact == len(m) else "🔴 FAIL"
        else:
            tag = ("pre-repair candles — not a gate on a post-repair export"
                   if exact != len(m) else "PASS (pre-repair dump; export must predate the repair)")
        print(f"    {seed}: overlap={len(m):>7,}  exact={exact:,}/{len(m):,}  {tag}")


def cmd_bookera(args) -> int:
    """BOOK_ERA_PLAN B0 — the same alignment, with the book/tape columns, over the book era."""
    print("=" * 88)
    print("B0 — THE BOOK-ERA SIDE-TABLE (built on M3-0b's alignment, as the plan requires)")
    print("=" * 88)
    for interval in ("5m", "1m"):
        df = sidetable.build_book_era(interval)
        t = pd.to_datetime(df["ts"], unit="ns", utc=True)
        print(f"\n--- book_era_{interval} " + "-" * 50)
        print(f"  {len(df):,} rows x {df['pair'].nunique()} pairs, "
              f"{t.min():%Y-%m-%d} .. {t.max():%Y-%m-%d}")
        g = df.groupby("pair")
        cov = pd.DataFrame({
            "bars": g.size(),
            "book_fresh": g["has_book"].mean(),
            "tape_fresh": g["has_trades"].mean(),
            "funding_fresh": g["has_funding"].mean(),
            "oi_fresh": g["has_oi"].mean() if "has_oi" in df.columns else np.nan,
            "fwd240_ok": g["fwd_ret_240"].apply(lambda c: 1.0 - c.isna().mean()),
        })
        print(cov.to_string(float_format=lambda v: f"{v:.4f}"))
        if interval == "5m":
            _bookera_acceptance(df)
        out = os.path.join(sidetable.BOOK_DIR, f"book_era_{interval}.parquet")
        df.to_parquet(out, index=False)
        print(f"  wrote {out}")
    if "has_oi" in df.columns:
        print("\n  all eleven of B0's scalars are built (the `oi` slice is in this export).")
    else:
        print("\n  ⚠️ nine of B0's eleven scalars are built. `oi` and `oi_chg` are absent because")
        print("     this export has no `oi` slice — re-export with ONLY=...,oi (2026-09-10+).")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(prog="m3", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("validate", help="run the two acceptance tests").set_defaults(fn=cmd_validate)
    sub.add_parser("decay", help="RETRAIN_PLAN Phase 2: the w1..w4 decay curve, pre-repair "
                   "vs repaired, restricted to the calendar span both eras cover"
                   ).set_defaults(fn=cmd_decay)
    sub.add_parser("power", help="pre-registration facts: spans, SE calibration, eligibility"
                   ).set_defaults(fn=cmd_power)
    sub.add_parser("search", help="M3-2: run and score the 40 pre-registered configurations"
                   ).set_defaults(fn=cmd_search)
    sub.add_parser("fitprep", help="M3-3 pre-registration facts: features, pool, folds "
                   "(counts only — no learned P&L)").set_defaults(fn=cmd_fitprep)
    sub.add_parser("learn", help="M3-3: fit and score the 14 pre-registered learned runs"
                   ).set_defaults(fn=cmd_learn)

    u = sub.add_parser("universe", help="T3: score M3-2's winner on 8 pairs vs every pair "
                       "the dumps carry (the 12-pair adoption decision)")
    u.add_argument("--runs", default=None,
                   help="comma-separated eval run ids to pool (default: O8, the one "
                        "existing 12-pair dump). Pass the three 12-pair seeds once T1/T2 "
                        "have landed.")
    u.set_defaults(fn=cmd_universe)

    f = sub.add_parser("universe-fair", help="T6: the fair 8-vs-12 comparison — trade-count "
                       "matched, concurrency cap re-tuned, difference reported with its "
                       "interval and each criterion's bootstrap power")
    f.add_argument("--runs", default=None,
                   help="comma-separated eval run ids to pool (default: the three 12-pair "
                        "seeds T1, T2 and O8 — the population NEXT_TRAINING_PLAN §1.10 "
                        "measured on)")
    f.add_argument("--draws", type=int, default=universe.BOOTSTRAP_DRAWS,
                   help="bootstrap draws for the criterion-power table")
    f.set_defaults(fn=cmd_universe_fair)

    wf = sub.add_parser("folds", help="WALKFORWARD_PROTOCOL §3: score the incumbent on the "
                        "walk-forward folds and apply the five pre-registered criteria "
                        "(needs M3_ERA=walkforward)")
    wf.add_argument("--universe", choices=["8", "12"], default="12",
                    help="12 (default) = every pair present in each fold's dump, the served "
                         "universe §3 is decided on; 8 = dumps.BASE8, a diagnostic")
    wf.add_argument("--contrast", default=None, metavar="ERA",
                    help="WALKFORWARD_PROTOCOL §10: instead of §3's verdict, the day-clustered "
                         "difference of pooled net at taker on the decision folds between the "
                         "active fold era and ERA (e.g. M3_ERA=walkforward_x8 --contrast "
                         "walkforward). Refuses until both families are complete")
    wf.set_defaults(fn=cmd_folds)

    dsp = sub.add_parser("dryspells", help="WALKFORWARD_PROTOCOL §4.2/§8: restate the retrain "
                         "trigger's N as the p95 dry spell across all twelve fold runs")
    dsp.add_argument("--universe", choices=["8", "12"], default="12",
                     help="12 (default, the served universe §6 pins the folds to) or the "
                          "8-pair diagnostic")
    dsp.set_defaults(fn=cmd_dryspells)

    c12 = sub.add_parser("coverage12", help="WALKFORWARD_PROTOCOL §9.1: does a coverage cut "
                         "derived over the twelve-pair population beat one derived over "
                         "eight and applied to twelve? (needs M3_ERA=walkforward)")
    c12.add_argument("--stage", choices=["explore", "confirm"], required=True,
                     help="explore = F0+F1 (spends nothing); confirm = F2+F3, run ONCE after "
                          "the explore table is recorded in §9.1")
    c12.add_argument("--exploration-recorded", action="store_true",
                     help="required by --stage confirm: asserts the F0+F1 table has been "
                          "written into WALKFORWARD_PROTOCOL §9.1")
    c12.set_defaults(fn=cmd_coverage12)

    hod = sub.add_parser("hourofday", help="WALKFORWARD_PROTOCOL §9.2: does restricting entries "
                         "to a UTC hour set chosen on F0+F1 improve net bps on F2+F3? "
                         "(needs M3_ERA=walkforward)")
    hod.add_argument("--stage", choices=["explore", "confirm"], required=True,
                     help="explore = choose the set on F0+F1 by §9.2's rule; confirm = F2+F3, "
                          "run ONCE with the recorded set")
    hod.add_argument("--exploration-recorded", action="store_true",
                     help="required by --stage confirm: the chosen set is written in §9.2")
    hod.add_argument("--hours", default=None,
                     help="--stage confirm only: the hour set, comma-separated UTC hours, "
                          "transcribed from §9.2 (never recomputed)")
    hod.set_defaults(fn=cmd_hourofday)

    mn = sub.add_parser("marketneutral", help="WALKFORWARD_PROTOCOL §9.3: does holding the book "
                        "market-neutral with a netted BTC hedge improve net bps per unit of "
                        "notional? (needs M3_ERA=walkforward)")
    mn.add_argument("--stage", choices=["explore", "confirm"], required=True,
                    help="explore = F0+F1 (spends nothing); confirm = F2+F3, run ONCE after "
                         "the explore table is recorded in §9.3")
    mn.add_argument("--exploration-recorded", action="store_true",
                    help="required by --stage confirm: asserts the F0+F1 table has been "
                         "written into WALKFORWARD_PROTOCOL §9.3")
    mn.set_defaults(fn=cmd_marketneutral)

    rlg = sub.add_parser("rlgate", help="WALKFORWARD_PROTOCOL §9.4: is a learned/RL challenger "
                         "fundable on the folds? Reads the incumbent's public numbers and two "
                         "fitting-free contrasts on F0+F1; fits nothing (needs M3_ERA=walkforward)")
    rlg.set_defaults(fn=cmd_rlgate)

    lf = sub.add_parser("learnfolds", help="WALKFORWARD_PROTOCOL §9.5: M3-3's eight learned "
                        "configurations refitted with the FOLD as the unit; explore on F0+F1, "
                        "confirm once on F2+F3 (needs M3_ERA=walkforward)")
    lf.add_argument("--stage", choices=["explore", "confirm"], required=True,
                    help="explore = fit F1->score F0 and F0->score F1, choose one config by "
                         "§9.5's rule; confirm = F2+F3 once, the chosen config only")
    lf.add_argument("--exploration-recorded", action="store_true",
                    help="required by --stage confirm: the exploration table and label are "
                         "written in §9.5")
    lf.add_argument("--config", default=None,
                    help="--stage confirm only: the configuration label transcribed from §9.5")
    lf.set_defaults(fn=cmd_learnfolds)

    ms = sub.add_parser("magsize", help="WALKFORWARD_PROTOCOL §9.6 (X3): the incumbent's size "
                        "ladder keyed on an out-of-fold PREDICTED forward 4h magnitude instead of "
                        "trailing BTC |return|; same entries, same ladder; explore on F0+F1, "
                        "confirm once on F2+F3 (needs M3_ERA=walkforward)")
    ms.add_argument("--stage", choices=["explore", "confirm"], required=True,
                    help="explore = fit F1->score F0 and F0->score F1; confirm = F2+F3 once")
    ms.add_argument("--exploration-recorded", action="store_true",
                    help="required by --stage confirm: the exploration table, MDE forecast and "
                         "gate verdict are written in §9.6")
    ms.set_defaults(fn=cmd_magsize)

    pk = sub.add_parser("pairkey", help="WALKFORWARD_PROTOCOL §9.10 (X25): the incumbent's trades "
                        "without BTC and ETH (A), with the ladder keyed on confidence (B) or on "
                        "Deribit's BTC DVOL (C); explore on F0+F1, confirm once on F2+F3 per "
                        "question (needs M3_ERA=walkforward_x8)")
    pk.add_argument("--stage", choices=["explore", "confirm"])
    pk.add_argument("--exploration-recorded", action="store_true",
                    help="required by --stage confirm: the tables and gate verdicts are in §9.10")
    pk.add_argument("--questions", default=None,
                    help="--stage confirm only: the letters whose exploration gate passed, e.g. A,C")
    pk.add_argument("--fetch-dvol", action="store_true",
                    help="fetch Deribit's hourly BTC DVOL to output/dvol/btc_dvol_1h.csv and exit")
    pk.set_defaults(fn=cmd_pairkey)

    bc = sub.add_parser("basketcall", help="WALKFORWARD_PROTOCOL §9.11 (X30): the members' averaged "
                        "240m call at its top 2 % entering the ten non-BTC/ETH pairs, against §9.10 A's "
                        "kept ten; explore on F0+F1, confirm once on F2+F3 (needs M3_ERA=walkforward_x8)")
    bc.add_argument("--stage", choices=["explore", "confirm"], required=True)
    bc.add_argument("--exploration-recorded", action="store_true",
                    help="required by --stage confirm: the table and a PASSED gate are in §9.11")
    bc.set_defaults(fn=cmd_basketcall)

    dr = sub.add_parser("drift", help="WALKFORWARD_PROTOCOL §9.12: A (X31) the incumbent's trades against "
                        "the same pair, side, size and hold entered at a random bar of the ±3.5-day "
                        "window; B (X31-B) the rule without short entries against the incumbent "
                        "(needs M3_ERA=walkforward_x8)")
    dr.add_argument("--stage", choices=["explore", "confirm"], required=True)
    dr.add_argument("--exploration-recorded", action="store_true",
                    help="required by --stage confirm: A's F0+F1 table and B's gate verdict are in §9.12")
    dr.add_argument("--questions", default=None,
                    help="--stage confirm only: A, or A,B if B's exploration gate passed")
    dr.set_defaults(fn=cmd_drift)

    rv = sub.add_parser("reversal", help="WALKFORWARD_PROTOCOL §9.13 (X34): the incumbent's machinery with the "
                        "forecast replaced by the pair's trailing 24-hour return, entered against it — its "
                        "own timing under §9.12's control, and incumbent − rule net at per-pair cost; "
                        "explore on F0+F1 (gates nothing), then F2+F3 once (needs M3_ERA=walkforward_x8)")
    rv.add_argument("--stage", choices=["explore", "confirm"], required=True)
    rv.add_argument("--exploration-recorded", action="store_true",
                    help="required by --stage confirm: the F0+F1 tables are in §9.13 and committed")
    rv.set_defaults(fn=cmd_reversal)

    ex = sub.add_parser("exits", help="WALKFORWARD_PROTOCOL §9.7 (X4): the incumbent's entries "
                        "with signal-conditioned exits — flip at hourly marks, or hold extension "
                        "while the signal persists; explore on F0+F1, confirm once on F2+F3 "
                        "(needs M3_ERA=walkforward)")
    ex.add_argument("--stage", choices=["explore", "confirm"], required=True)
    ex.add_argument("--exploration-recorded", action="store_true",
                    help="required by --stage confirm: the exploration table and label are in §9.7")
    ex.add_argument("--config", default=None, help="--stage confirm only: the label from §9.7")
    ex.set_defaults(fn=cmd_exits)

    px = sub.add_parser("pathexits", help="WALKFORWARD_PROTOCOL §9.8 (X6): the incumbent's trades "
                        "with price-path exits — volatility-scaled and trailing stops on the 5m "
                        "candle path (output/wf_side); explore on F0+F1, confirm once on F2+F3 "
                        "(needs M3_ERA=walkforward)")
    px.add_argument("--stage", choices=["explore", "confirm"], required=True)
    px.add_argument("--exploration-recorded", action="store_true",
                    help="required by --stage confirm: the exploration table and label are in §9.8")
    px.add_argument("--config", default=None, help="--stage confirm only: the label from §9.8")
    px.set_defaults(fn=cmd_pathexits)

    bl = sub.add_parser("bookladder", help="BOOK_ERA_PLAN §R.4 (X7): the incumbent's trades with the "
                        "size ladder keyed on a book observable instead of btc_absret_1d; explore on "
                        "the book era (M3_ERA=repaired, M3_EXPORT_DIR=book_era), confirm once on "
                        "forward policy_bars on or after 2027-03-10")
    bl.add_argument("--stage", choices=["explore", "confirm", "archive-confirm"], required=True)
    bl.add_argument("--population", choices=["P1", "P2"], default=None,
                    help="--stage archive-confirm only (BOOK_WAVE2_PLAN §K1): P1 decides, P2 replicates")
    bl.add_argument("--book-table", default=None,
                    help="--stage archive-confirm only: the archive key parquet (default: the one the "
                         "PASS marker names)")
    bl.add_argument("--exploration-recorded", action="store_true",
                    help="required by --stage confirm: the exploration table and key are in §R.4")
    bl.add_argument("--config", default=None, help="--stage confirm only: the key from §R.4")
    bl.set_defaults(fn=cmd_bookladder)

    be = sub.add_parser("bookentry", help="BOOK_WAVE2_PLAN §E1: the incumbent's trades with the entry "
                        "waiting ≤ K min for the 1m book state to agree with the side; explore on the "
                        "book era (M3_EXPORT_DIR=book_era, the X8″ dumps), confirm once on forward "
                        "policy_bars on or after 2027-03-10")
    be.add_argument("--stage", choices=["explore", "confirm"], required=True)
    be.add_argument("--exploration-recorded", action="store_true",
                    help="required by --stage confirm: the exploration table and arm are in §E1")
    be.add_argument("--config", default=None, help="--stage confirm only: the arm from §E1")
    be.set_defaults(fn=cmd_bookentry)

    bf = sub.add_parser("bookfilter", help="BOOK_WAVE2_PLAN §S1 (X23): the pair's own book state at the "
                        "decision (spread percentile, signed top-20 imbalance, signed near-depth imbalance) "
                        "as a filter on the incumbent's own 240m entries, IN − OUT per notional; explore on "
                        "the book era (M3_EXPORT_DIR=book_era, the X8″ dumps), confirm on the forward "
                        "ledger's policy arm at the 200th closed policy trade")
    bf.add_argument("--stage", choices=["explore", "confirm"], required=True)
    bf.add_argument("--ledger", default=None, help="--stage confirm: paper_trades export (output/forward/paper_trades_<date>.csv)")
    bf.add_argument("--book", default=None, help="--stage confirm: book_at_bars export (output/forward/book_at_bars_<date>.csv)")
    bf.add_argument("--exploration-recorded", action="store_true",
                    help="required by --stage confirm: the exploration table and arm are in §S1")
    bf.add_argument("--config", default=None, help="--stage confirm only: the arm from §S1")
    bf.set_defaults(fn=cmd_bookfilter)

    lh = sub.add_parser("longhead", help="WALKFORWARD_PROTOCOL §9.9 (X18): the 1440m head as its "
                        "own policy arm (cov 0.02, hold 1440, the incumbent's ladder) against the "
                        "served rule on net P&L per calendar day; explore on the X8″ dumps, confirm "
                        "once on the X8-recipe folds F2 + F3")
    lh.add_argument("--stage", choices=["explore", "confirm"], required=True)
    lh.add_argument("--exploration-recorded", action="store_true",
                    help="required by --stage confirm: the exploration table, MDE forecast and "
                         "PASSED verdict are written in §9.9")
    lh.set_defaults(fn=cmd_longhead)

    fid = sub.add_parser("fidelity", help="does the SERVED implementation (trailing-window "
                         "cut and ladder) score like the fixed-window policy M3-2 chose?")
    fid.add_argument("--universe", default="8", choices=["8", "12"],
                     help="8 = the three banked seeds; 12 = the O8 single-seed 12-pair run")
    fid.set_defaults(fn=cmd_fidelity)

    sub.add_parser("sidetable", help="M3-0b: build the price/funding side-table, run its "
                   "acceptance test, and price the funding term and the live stop/target "
                   "brake that a fixed-hold backtest cannot see").set_defaults(fn=cmd_sidetable)

    sub.add_parser("bookera", help="BOOK_ERA_PLAN B0: the book-era side-table, built on "
                   "M3-0b's alignment").set_defaults(fn=cmd_bookera)

    sub.add_parser("bookaudit", help="B1: the economic information check — book features "
                   "in bps on a held-out half, pooled across pairs (gate §4.1)"
                   ).set_defaults(fn=cmd_bookaudit)

    from . import forward as _forward
    _forward.add_parser(sub)
    from . import archiveoi as _archiveoi
    _archiveoi.add_parser(sub)
    from . import bybitoi as _bybitoi
    _bybitoi.add_parser(sub)
    from . import ladderspan as _ladderspan
    _ladderspan.add_parser(sub)
    from . import archivebook as _archivebook
    _archivebook.add_parser(sub)
    from . import archivekey as _archivekey
    _archivekey.add_parser(sub)
    from . import archiveprem as _archiveprem
    _archiveprem.add_parser(sub)
    from . import makerpath as _makerpath
    _makerpath.add_parser(sub)
    from . import carry as _carry
    _carry.add_parser(sub)
    from . import basket as _basket
    _basket.add_parser(sub)
    from . import freshness as _freshness
    _freshness.add_parser(sub)
    from . import avgw as _avgw
    _avgw.add_parser(sub)
    sub.add_parser("bookdyn", help="BOOK_WAVE2_PLAN §D1: twelve book-dynamics columns from the "
                   "snapshot stream through B1's gate (§4.1 verbatim); M3_EXPORT_DIR=book_era2"
                   ).set_defaults(fn=lambda a: __import__("m3.bookdyn", fromlist=["report"]).report())

    sub.add_parser("bookregime", help="B2: book features as M3 regime observables, "
                   "marginal and conditional on btc_absret_1d (gate §4.2)"
                   ).set_defaults(fn=cmd_bookregime)

    sub.add_parser("bookprep", help="M3-4a pre-registration facts: ladder cadence, book "
                   "staleness, tape censoring and coverage, touch spread and depth. "
                   "No fill number.").set_defaults(fn=cmd_bookprep)

    e = sub.add_parser("execcost", help="M3-4: run the pre-registered execution-cost "
                       "study — measured taker slippage, maker fill rates, adverse "
                       "selection, and the re-score of the M3-2 grid at the measured cost")
    e.add_argument("--levels", type=int, default=20,
                   help="ladder depth to walk; must not exceed the exported depth")
    e.add_argument("--no-grid", action="store_true",
                   help="re-score only the winner, not all 40 configs (faster smoke run)")
    e.set_defaults(fn=cmd_execcost)

    p = sub.add_parser("policy", help="score one policy spec")
    p.add_argument("--coverage", type=float, default=0.05)
    p.add_argument("--signal-horizon", type=int, default=240)
    p.add_argument("--hold-horizon", type=int, default=None, choices=[60, 240, 1440])
    p.add_argument("--regime-col", default=None)
    p.add_argument("--regime-quantile", type=float, default=None,
                   help="threshold as a quantile of BARS, re-derived per split")
    p.add_argument("--regime-min", type=float, default=None, help="absolute threshold (discouraged)")
    p.add_argument("--size-by-regime", action="store_true")
    p.add_argument("--max-concurrent", type=int, default=None)
    p.add_argument("--sides", default="both", choices=["both", "long", "short"])
    p.add_argument("--label", default="")
    p.add_argument("--winner", action="store_true",
                   help="score M3-2's winner verbatim from WINNER_SPEC, ignoring the "
                        "per-knob flags above")
    p.set_defaults(fn=cmd_policy)

    args = ap.parse_args()
    return args.fn(args)
