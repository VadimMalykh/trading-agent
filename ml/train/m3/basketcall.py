"""WALKFORWARD_PROTOCOL §9.11 — X30: the market call traded on the whole basket.

Two arms on the served recipe's folds (M3_ERA=walkforward_x8), both read on the ten pairs
that are not BTCUSDT or ETHUSDT, both with the incumbent's hold, ladder and one-position-per-
pair rule, both net of the per-pair measured cost:

  OWN  §9.10 A's kept ten — a pair is entered on its OWN 240m confidence (top 2 % of the
       fold-seed's pair-bars);
  AVG  at each bar the members' mean p_up gives ONE side and ONE confidence to every member
       row (a bar with fewer than nine members cannot be entered); the unchanged backtester
       at coverage 0.02 on those rows, then the BTC and ETH trades dropped.

Everything here is fixed by §9.11 before any number was read: the member minimum, the equal
weights, the coverage, the dropped set, the statistic, the per-day guard, the gates and the
confirmation z. Changing any of them is a new registration, not a re-run.

Memory discipline, as pairkey: one fold dump at a time.
"""
from __future__ import annotations

import gc

import numpy as np
import pandas as pd

from . import backtest, dumps, metrics, regime
from . import magsize as ms
from . import pairkey as pk
from . import walkforward as wf

EXPLORE_FOLDS = ("F0", "F1")
CONFIRM_FOLDS = ("F2", "F3")
HORIZON = 240
MIN_MEMBERS = 9                     # X28's rule, restated in §9.11
COVERAGE = 0.02
DROPPED = pk.DROPPED
# §9.11: two questions of this brainstorm could each license a served change (this one and
# X31-B) -> each confirmation at 97.5 % two-sided.
Z_CONFIRM = 2.241
CONFIRM_CLUSTERS = pk.CONFIRM_CLUSTERS
# §9.10's recorded kept ten per fold — check (1).
RECORDED_OWN = {"F0": 1648, "F1": 968, "F2": 1785, "F3": 1788}
DAY_NS = 86_400 * dumps.NS


# --------------------------------------------------------------------------------------
# The averaged call
# --------------------------------------------------------------------------------------

def basket_call(d: dumps.Dump) -> pd.DataFrame:
    """Per bar of the 240m rows: ts, n (members), p_bar (mean p_up), side, conf.

    side = +1 iff p_bar > 0.5; conf = 0.5 + |p_bar − 0.5| — the two-way gate's own scale. A bar
    with fewer than MIN_MEMBERS members keeps its row with conf 0.0: it stays in the cut's
    population and can never clear a cut (every real confidence is ≥ 0.5)."""
    h = d.at(HORIZON)
    g = h.groupby("ts", sort=True)["p_up"]
    b = pd.DataFrame({"n": g.size(), "p_bar": g.mean().astype(np.float64)}).reset_index()
    b["side"] = np.where(b["p_bar"] > 0.5, 1.0, -1.0)
    b["conf"] = 0.5 + (b["p_bar"] - 0.5).abs()
    b.loc[b["n"] < MIN_MEMBERS, "conf"] = 0.0
    return b


def averaged_dump(d: dumps.Dump, call: pd.DataFrame | None = None) -> dumps.Dump:
    """The dump with every 240m row's side and confidence replaced by its bar's averaged call.
    Every other column and every other horizon is untouched — `fwd_ret` stays the pair's own."""
    call = basket_call(d) if call is None else call
    df = d.df.copy()
    is_h = (df["horizon"] == HORIZON).to_numpy()
    key = call.set_index("ts")
    ts = df.loc[is_h, "ts"]
    df["conf"] = df["conf"].astype(np.float64)        # the dump stores float32; the average is float64
    df.loc[is_h, "side"] = key["side"].reindex(ts).to_numpy().astype(df["side"].dtype)
    df.loc[is_h, "conf"] = key["conf"].reindex(ts).to_numpy().astype(np.float64)
    return dumps.Dump(seed=d.seed, run_id=d.run_id, df=df)


def drop_market_pairs(trades: pd.DataFrame) -> pd.DataFrame:
    return pk.split_pairs(trades)[0]


def score_seed(d: dumps.Dump, sized_fields: dict) -> dict:
    """Both arms of one fold-seed, with what the four harness checks need."""
    seed = d.seed
    reg = regime.build(d.df)                     # from the RAW dump: one regime key, both arms
    regimes = {seed: reg}
    spec = backtest.PolicySpec(label="incumbent SIZED", **sized_fields)
    if spec.coverage != COVERAGE or spec.signal_horizon != HORIZON:
        raise SystemExit("§9.11 is registered on the incumbent's coverage 0.02 and the 240m head")
    res_inc = backtest.run([d], spec, regimes)
    inc = res_inc.trades
    own = drop_market_pairs(inc)

    call = basket_call(d)
    d_avg = averaged_dump(d, call)
    res_avg = backtest.run([d_avg], spec, regimes)
    avg_all = res_avg.trades
    avg = drop_market_pairs(avg_all)
    thr_avg, thr_own = res_avg.thresholds[seed], res_inc.thresholds[seed]

    raw = d.at(HORIZON)[["pair", "ts", "conf", "p_up", "fwd_ret"]].copy()
    raw["pair"] = raw["pair"].astype(str)
    sig = d_avg.at(HORIZON)[["pair", "ts", "conf", "side"]]
    gated = sig[sig["conf"].to_numpy(np.float64) >= thr_avg]
    n_rows = len(sig)
    per_bar = gated.groupby("ts").agg(n=("pair", "size"), sides=("side", "nunique"),
                                      confs=("conf", "nunique"))
    members = call.set_index("ts")["n"].reindex(per_bar.index)
    k = int(round(n_rows * COVERAGE))
    # the boundary bar's members come in together (one confidence): the excess over k is
    # under one bar's worth unless two basket bars tie exactly
    boundary = int((gated["conf"].to_numpy(np.float64) == thr_avg).sum())
    check2 = {
        "rows": n_rows, "k": k, "gated": int(len(gated)), "boundary": boundary,
        "bars": int(len(per_bar)),
        "ok": bool(k <= len(gated) <= k + boundary - 1
                   and (members.to_numpy() >= MIN_MEMBERS).all()
                   and (per_bar["n"].to_numpy() == members.to_numpy()).all()
                   and (per_bar["sides"] == 1).all() and (per_bar["confs"] == 1).all()),
    }

    # check 3: side and return recomputed from the RAW dump, independently of basket_call
    p_bar = raw.groupby("ts")["p_up"].mean().astype(np.float64)
    t = avg_all.merge(raw[["pair", "ts", "fwd_ret"]].rename(columns={"ts": "entry_ts", "fwd_ret": "raw_ret"}),
                      on=["pair", "entry_ts"], how="left")
    want_side = np.where(p_bar.reindex(t["entry_ts"]).to_numpy() > 0.5, 1.0, -1.0)
    check3 = {
        "n": int(len(t)),
        "ok": bool(len(t) > 0 and (t["side"].to_numpy(np.float64) == want_side).all()
                   and np.allclose(t["fwd_ret"].to_numpy(np.float64), t["raw_ret"].to_numpy(np.float64),
                                   rtol=0, atol=0, equal_nan=False)
                   and np.allclose(t["signed_ret"], t["side"] * t["raw_ret"] * t["size"], rtol=0, atol=1e-12)),
    }

    held = sorted(set(raw["pair"]) - set(DROPPED))
    traded = sorted(set(avg["pair"].astype(str)))
    check4 = {"held": len(held), "traded": len(traded), "ok": traded == held,
              "missing": sorted(set(held) - set(traded))}

    # reported: at AVG's gated bars, how many of the ten pairs clear their OWN cut
    gated_ts = per_bar.index.to_numpy()
    r10 = raw[~raw["pair"].isin(DROPPED) & raw["ts"].isin(gated_ts)]
    clear = (r10["conf"].to_numpy(np.float64) >= thr_own)
    n_clear = pd.Series(clear, index=r10["ts"].to_numpy()).groupby(level=0).sum()
    n_clear = n_clear.reindex(gated_ts, fill_value=0).astype(int)

    ts_all = raw["ts"].to_numpy(np.int64)
    return {"incumbent": inc, "own": own, "avg": avg, "avg_all": avg_all,
            "check2": check2, "check3": check3, "check4": check4,
            "n_clear": n_clear.to_numpy(), "window": (int(ts_all.min()), int(ts_all.max())),
            "thr": (thr_own, thr_avg)}


# --------------------------------------------------------------------------------------
# The statistics
# --------------------------------------------------------------------------------------

def contrast(arm: pd.DataFrame, ref: pd.DataFrame, z: float = 1.96) -> dict:
    """§9.11: arm − ref, net bps per unit of notional at the per-pair measured cost,
    day-clustered on exit days over the union of the two arms' days."""
    return wf.paired_notional_diff_bps(pk.ledger_net_pair_cost(arm), pk.ledger_net_pair_cost(ref), z=z)


def per_seed(arm: pd.DataFrame, ref: pd.DataFrame) -> dict:
    out = {}
    for s in ("s1", "s2", "s3"):
        a = arm[arm["seed"].map(ms._seed_number) == s]
        b = ref[ref["seed"].map(ms._seed_number) == s]
        out[s] = contrast(a, b)["diff_bps"] if len(a) and len(b) else float("nan")
    return out


def net_pnl(t: pd.DataFrame) -> np.ndarray:
    """Per trade, net of its pair's measured cost, in units of the size unit (not bps)."""
    c = t["pair"].astype(str).map(pk.PAIR_COST_BPS).to_numpy(np.float64)
    return t["signed_ret"].to_numpy(np.float64) - c / metrics.BPS * t["size"].to_numpy(np.float64)


def calendar_days(windows: list[tuple[int, int]]) -> pd.DatetimeIndex:
    """Every UTC day of the fold windows (first bar's day … last bar's day), concatenated."""
    days = []
    for lo, hi in windows:
        days.append(pd.date_range(pd.Timestamp(lo, tz="UTC").floor("D"),
                                  pd.Timestamp(hi, tz="UTC").floor("D"), freq="D"))
    out = days[0]
    for d in days[1:]:
        out = out.union(d)
    return out


def daily(t: pd.DataFrame, days: pd.DatetimeIndex, n_seeds: int = 3) -> pd.Series:
    """§9.11's guard series: Σ net P&L by exit day, the seed-numbers averaged, bps of the size
    unit, on every calendar day (zero where nothing closed). An exit that lands after the
    window's last day (a 4-hour hold from its last bars) is booked on that last day."""
    if t.empty:
        return pd.Series(0.0, index=days)
    day = pd.to_datetime(t["exit_ts"], unit="ns", utc=True).dt.floor("D")
    day = day.where(day <= days[-1], days[-1])
    s = pd.Series(net_pnl(t), index=pd.DatetimeIndex(day)).groupby(level=0).sum()
    if not s.index.isin(days).all():
        raise SystemExit("a trade exits on a day outside the fold windows — the calendar is wrong")
    return s.reindex(days, fill_value=0.0) / n_seeds * metrics.BPS


def daily_guard(avg: pd.DataFrame, own: pd.DataFrame, windows: list[tuple[int, int]]) -> dict:
    """AVG's and OWN's mean net P&L per calendar day, and D = AVG − OWN with its day-level
    interval (information; §9.9 measured that this design has little power). The guard holds
    iff AVG's daily mean is not below OWN's."""
    days = calendar_days(windows)
    a, o = daily(avg, days), daily(own, days)
    dd = (a - o).to_numpy()
    g = dd.size
    se = float(dd.std(ddof=1) / np.sqrt(g)) if g > 1 else float("nan")
    return {"days": int(g), "avg": float(a.mean()), "own": float(o.mean()), "d": float(dd.mean()),
            "lo95": float(dd.mean() - 1.96 * se), "hi95": float(dd.mean() + 1.96 * se),
            "holds": bool(a.mean() >= o.mean())}


def overlap(avg: pd.DataFrame, own: pd.DataFrame) -> dict:
    """The share of AVG's trades whose (seed, pair, entry bar) is also an OWN trade, and the
    net per notional of the shared and unshared parts of each arm."""
    key = ["seed", "pair", "entry_ts"]
    a = avg.assign(pair=avg["pair"].astype(str))
    o = own.assign(pair=own["pair"].astype(str))
    m_a = a.merge(o[key].assign(_in=True), on=key, how="left")["_in"].notna().to_numpy()
    m_o = o.merge(a[key].assign(_in=True), on=key, how="left")["_in"].notna().to_numpy()

    def rate(t):
        r = wf.notional_ratio_bps(pk.ledger_net_pair_cost(t), 0.0)
        return r["n"], r["mean_bps"], r["lo95_bps"], r["hi95_bps"]

    return {"shared": int(m_a.sum()), "share_of_avg": float(m_a.mean()) if len(a) else float("nan"),
            "avg_shared": rate(a[m_a]), "avg_only": rate(a[~m_a]),
            "own_shared": rate(o[m_o]), "own_only": rate(o[~m_o])}


def gate_explore(d: dict, seeds: dict, guard: dict) -> bool:
    return bool(d["diff_bps"] > 0 and np.median(list(seeds.values())) > 0 and guard["holds"])


def gate_confirm(d_z: dict, seeds: dict, guard: dict) -> bool:
    return bool(d_z["lo95_bps"] > 0 and np.median(list(seeds.values())) > 0 and guard["holds"])


# --------------------------------------------------------------------------------------
# The report
# --------------------------------------------------------------------------------------

def _net_line(name: str, t: pd.DataFrame) -> str:
    n = wf.notional_ratio_bps(pk.ledger_net_pair_cost(t), 0.0)
    g = wf.notional_ratio_bps(ms._ledger(t), 0.0)
    lg, sh = int((t["side"] > 0).sum()), int((t["side"] < 0).sum())
    return (f"  {name:<22} n={len(t):>6,}  long {lg:>6,} / short {sh:>5,}  mean size {t['size'].mean():.3f}  "
            f"gross {g['mean_bps']:+7.2f}  NET at per-pair cost {n['mean_bps']:+7.2f} "
            f"[{n['lo95_bps']:+.2f}, {n['hi95_bps']:+.2f}]  exit days {n['clusters']}  "
            f"maxDD@14 {ms._drawdown(t, metrics.TAKER_COST_BPS):+.4f}")


def report(sized_fields: dict, stage: str, exploration_recorded: bool = False) -> int:
    wf.require_walkforward_era()
    print("=" * 96)
    print(f"§9.11 — X30: THE AVERAGED CALL TRADED ON THE TEN NON-BTC/ETH PAIRS — stage {stage.upper()}")
    print("=" * 96)
    print(wf.registry_state())
    if dumps.ERA != "walkforward_x8":
        print(f"\n🔴 refusing: §9.11 is registered on era 'walkforward_x8', not {dumps.ERA!r}.")
        return 2
    if dumps.missing_runs():
        print(f"\n🔴 refusing: {dumps.missing_runs()} not recorded.")
        return 2
    if stage == "explore":
        folds = EXPLORE_FOLDS
        print("\nF0 and F1 only (§9.0 rule 2). Decides only whether F2/F3 may be read. F2/F3 are not loaded.")
    elif stage == "confirm":
        if not exploration_recorded:
            print("\n🔴 refusing: --stage confirm reads F2+F3. Pass --exploration-recorded once the")
            print("   exploration table and a PASSED gate are written into §9.11.")
            return 2
        folds = CONFIRM_FOLDS
        print("\n🔴 F2 + F3 are being read for §9.11. This happens once.")
    else:
        raise SystemExit(f"stage must be explore or confirm, got {stage!r}")
    print(f"Both arms are read net of the per-pair measured cost (ExecCost + {pk.FEE_CORRECTION_BPS:.1f}). "
          f"Confirmation z = {Z_CONFIRM}.")

    print("\n" + "=" * 96)
    print("A. THE ARMS — per fold")
    print("=" * 96)
    keep = ("incumbent", "own", "avg")
    arms: dict[str, list] = {k: [] for k in keep}
    windows, clears, fold_guard = [], [], {}
    for fold in folds:
        got: dict[str, list] = {k: [] for k in keep}
        lo_ns = hi_ns = None
        for seed, rid in ms._fold_runs(fold):
            d = dumps.load(rid, seed=seed)              # one dump at a time — memory
            r = score_seed(d, sized_fields)
            ref = pk.score_seed(d, sized_fields, None, ("A",))["A"]
            ok1, msg1 = ms._check_identical(r["own"], ref)
            c2, c3, c4 = r["check2"], r["check3"], r["check4"]
            print(f"\n  {seed}: own cut {r['thr'][0]:.6f}, averaged cut {r['thr'][1]:.6f}")
            print(f"    CHECK 1 (OWN == pairkey's kept ten): {'PASS' if ok1 else 'FAIL'} — {msg1}")
            print(f"    CHECK 2 (AVG gated pair-bars): {'PASS' if c2['ok'] else 'FAIL'} — {c2['gated']:,} gated "
                  f"of {c2['rows']:,} (k = {c2['k']:,}, {c2['boundary']} at the cut) on {c2['bars']:,} basket "
                  f"bars, each ≥ {MIN_MEMBERS} members, one side and one confidence")
            print(f"    CHECK 3 (AVG side = sign of the raw mean p_up − 0.5; return the pair's own): "
                  f"{'PASS' if c3['ok'] else 'FAIL'} — {c3['n']:,} trades")
            print(f"    CHECK 4 (AVG trades on every non-BTC/ETH pair the dump holds): "
                  f"{'PASS' if c4['ok'] else 'FAIL'} — {c4['traded']} of {c4['held']}"
                  + (f", missing {c4['missing']}" if c4["missing"] else ""))
            if not (ok1 and c2["ok"] and c3["ok"] and c4["ok"]):
                print("    🔴 the harness is wrong; nothing below may be read until this passes.")
                return 3
            for k in keep:
                got[k].append(r[k])
            clears.append(r["n_clear"])
            lo_ns = r["window"][0] if lo_ns is None else min(lo_ns, r["window"][0])
            hi_ns = r["window"][1] if hi_ns is None else max(hi_ns, r["window"][1])
            del d, r, ref
            gc.collect()
        f = {k: pd.concat(v, ignore_index=True) for k, v in got.items()}
        print(f"\n  --- {fold} ---")
        n_own = len(f["own"])
        ok = n_own == RECORDED_OWN[fold]
        print(f"  CHECK 1 (OWN's count == §9.10's recorded kept ten): {'PASS' if ok else 'FAIL'} — "
              f"{n_own:,} vs {RECORDED_OWN[fold]:,}")
        if not ok:
            print("  🔴 the comparator is not §9.10 A's; nothing below may be read.")
            return 3
        print(_net_line("incumbent (twelve)", f["incumbent"]))
        print(_net_line("OWN (kept ten)", f["own"]))
        print(_net_line("AVG (averaged call)", f["avg"]))
        d_f = contrast(f["avg"], f["own"])
        g_f = daily_guard(f["avg"], f["own"], [(lo_ns, hi_ns)])
        fold_guard[fold] = g_f
        print(f"  {'':<22} AVG − OWN per notional: {d_f['diff_bps']:+.2f} [{d_f['lo95_bps']:+.2f}, "
              f"{d_f['hi95_bps']:+.2f}] ({d_f['clusters']} clusters);  per day: AVG {g_f['avg']:+.1f}, "
              f"OWN {g_f['own']:+.1f}, D {g_f['d']:+.1f} [{g_f['lo95']:+.1f}, {g_f['hi95']:+.1f}] over {g_f['days']} days")
        windows.append((lo_ns, hi_ns))
        for k in keep:
            arms[k].append(f[k])
        del f, got
        gc.collect()

    pooled = {k: pd.concat(v, ignore_index=True) for k, v in arms.items()}
    own, avg, inc = pooled["own"], pooled["avg"], pooled["incumbent"]

    print("\n" + "=" * 96)
    print(f"B. THE CONTRAST — AVG − OWN, net bps per unit of notional at per-pair cost, day-clustered "
          f"on exit days ({'+'.join(folds)} pooled)")
    print("=" * 96)
    print(_net_line("OWN (kept ten)", own))
    print(_net_line("AVG (averaged call)", avg))
    d = contrast(avg, own)
    dz = contrast(avg, own, z=Z_CONFIRM)
    seeds = per_seed(avg, own)
    med = float(np.median(list(seeds.values())))
    guard = daily_guard(avg, own, windows)
    print(f"\n  pooled: {d['diff_bps']:+.2f}  95% [{d['lo95_bps']:+.2f}, {d['hi95_bps']:+.2f}]  "
          f"z={Z_CONFIRM} [{dz['lo95_bps']:+.2f}, {dz['hi95_bps']:+.2f}]  se {d['se_bps']:.2f}  "
          f"clusters {d['clusters']}")
    print("  seed-numbers: " + " / ".join(f"{s} {v:+.2f}" for s, v in seeds.items()) + f"  -> median {med:+.2f}")
    print(f"  THE GUARD — net P&L per calendar day (bps of the size unit, seeds averaged, {guard['days']} days): "
          f"AVG {guard['avg']:+.2f}, OWN {guard['own']:+.2f} -> holds (AVG ≥ OWN): {guard['holds']}")
    print(f"    D = AVG − OWN per day: {guard['d']:+.2f} [{guard['lo95']:+.2f}, {guard['hi95']:+.2f}] "
          "(day-level interval; information)")

    print("\n  information, never deciding:")
    u = wf.paired_notional_diff_bps(ms._ledger(avg), ms._ledger(own))
    v12 = contrast(avg, inc)
    print(f"    at a uniform cost: {u['diff_bps']:+.2f} [{u['lo95_bps']:+.2f}, {u['hi95_bps']:+.2f}]")
    print(f"    against the full twelve-pair incumbent: {v12['diff_bps']:+.2f} [{v12['lo95_bps']:+.2f}, {v12['hi95_bps']:+.2f}]")
    ov = overlap(avg, own)
    print(f"    AVG trades that are also OWN trades (same seed, pair, entry bar): {ov['shared']:,} of {len(avg):,} "
          f"({ov['share_of_avg']:.1%})")
    for name, key in (("AVG shared", "avg_shared"), ("AVG only", "avg_only"),
                      ("OWN shared", "own_shared"), ("OWN only", "own_only")):
        n, m, lo, hi = ov[key]
        print(f"      {name:<11} n {n:>6,}  net per notional {m:+7.2f} [{lo:+.2f}, {hi:+.2f}]")
    c = np.concatenate(clears) if clears else np.array([], int)
    if c.size:
        counts = np.bincount(c, minlength=11)
        print(f"    at AVG's gated basket bars ({c.size:,} seed-bars), how many of the ten pairs clear their own cut:")
        print("      " + "  ".join(f"{i}: {counts[i] / c.size:.1%}" for i in range(len(counts))))
    days_a = pd.to_datetime(avg["entry_ts"], unit="ns", utc=True).dt.floor("D").nunique()
    days_o = pd.to_datetime(own["entry_ts"], unit="ns", utc=True).dt.floor("D").nunique()
    print(f"    distinct entry days: AVG {days_a}, OWN {days_o}")

    print("\n" + "=" * 96)
    print("C. THE VERDICT, under §9.11 as written")
    print("=" * 96)
    if stage == "explore":
        n_c = d["clusters"]
        se_conf = d["se_bps"] * np.sqrt(n_c / CONFIRM_CLUSTERS) if n_c else float("nan")
        print(f"  forecast for the confirmation shape: SE {se_conf:.2f} -> MDE (z {Z_CONFIRM}) "
              f"{Z_CONFIRM * se_conf:.2f}  (clusters here {n_c}, F2+F3 recorded {CONFIRM_CLUSTERS})")
        print(f"  exploration gate: pooled > 0 -> {d['diff_bps'] > 0}; median seed-number > 0 -> {med > 0}; "
              f"guard holds -> {guard['holds']}")
        passed = gate_explore(d, seeds, guard)
        print("  ==> " + ("GATE PASSED — record this table in §9.11, then --stage confirm --exploration-recorded"
                          if passed else "GATE NOT PASSED — closes here; F2/F3 are not read for it"))
    else:
        ok = gate_confirm(dz, seeds, guard)
        print(f"  lower bound at z {Z_CONFIRM} > 0 -> {dz['lo95_bps'] > 0} ({dz['lo95_bps']:+.2f}); "
              f"median seed-number > 0 -> {med > 0}; guard holds on {'+'.join(folds)} -> {guard['holds']}")
        print("  ==> " + ("CONFIRMED" if ok else "NOT CONFIRMED"))
    return 0
