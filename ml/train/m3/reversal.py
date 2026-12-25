"""WALKFORWARD_PROTOCOL §9.13 — X34 on the served recipe's folds (M3_ERA=walkforward_x8).

How much of the certified fold result does a rule with NO MODEL earn? `REV` is the
incumbent's own machinery — the top 2 % of a fold-seed's bars, a 240-minute hold, one position
a pair, the size keyed on BTC's last-day move — with the forecast replaced by the plainest one:
rank bars by |the pair's trailing 24-hour return|, enter AGAINST that return.

  statistic 1   REV's own timing under §9.12 A's control (drift.add_controls / drift.gpt):
                G, P, T = G − P per unit of notional. Word: A PLAIN REVERSAL IS PAID iff T's
                95 % lower bound > 0.
  statistic 2   D = incumbent − REV, net per unit of notional at the per-pair measured cost,
                day-clustered on the union of exit days. Words: THE MODEL ADDS TO THE PLAIN
                RULE / NOT DISTINGUISHED / THE PLAIN RULE DOES BETTER.

`REV` is built by handing `backtest.run` a COPY of the dump whose 240m `conf` is |r24| and whose
`side` is −sign(r24): no line of the simulator changes, so the cut, the serial positions and the
sizing are the incumbent's by construction.

Everything here is fixed by §9.13 before any number was read: the lookback, the coverage, the
pooled cut, the side, the two statistics and their words. The variants at the bottom are
described rows; none is a candidate and none can change a word. Changing any of it is a new
registration, not a re-run.

Memory discipline, as drift and pairkey: one fold dump at a time.
"""
from __future__ import annotations

import gc

import numpy as np
import pandas as pd

from . import backtest, dumps, metrics, regime
from . import basketcall as bc
from . import drift as dr
from . import magsize as ms
from . import pairkey as pk
from . import walkforward as wf

EXPLORE_FOLDS = ("F0", "F1")
CONFIRM_FOLDS = ("F2", "F3")
HORIZON = 240
LOOKBACK = 1440                               # §9.13: "the last day's move"
BAR_NS = dumps.BAR_SECONDS * dumps.NS
COMPOUND_TOL = 1e-5                           # check (3)
GPT_TOL = 0.0051                              # check (1): §9.12's G, P, T to two decimals
# §9.12's recorded incumbent on this era — check (1)
RECORDED_GPT = {("F0", "F1"): (40.75, -13.97, 54.72), ("F2", "F3"): (43.74, -1.46, 45.20)}
# the described variants of REV (§9.13): name -> rev_dump keywords and the coverage
VARIANTS = {
    "signal one bar stale":        dict(lag_bars=1),
    "coverage 0.05":               dict(coverage=0.05),
    "coverage 0.10":               dict(coverage=0.10),
    "every enterable bar":         dict(coverage="all"),
    "cut per pair (2 % of each)":  dict(per_pair=True),
    "lookback 240 minutes":        dict(lookback=240),
}


# --------------------------------------------------------------------------------------
# The signal and the arm
# --------------------------------------------------------------------------------------

def trail(d: dumps.Dump, lookback: int = LOOKBACK, lag_bars: int = 0) -> pd.DataFrame:
    """(pair, ts, r): the pair's own trailing `lookback`-minute return AT bar ts — the dump's
    `fwd_ret` at that horizon of the bar `lookback` minutes earlier, which ends at the close
    the bar's own forward return starts from. With `lag_bars` the value known `lag_bars` bars
    earlier is the one attached to ts (the stale-signal row)."""
    t = regime.trailing_return(d.df, lookback).rename(columns={f"trail_{lookback}m": "r"})
    t["pair"] = t["pair"].astype(str)
    if lag_bars:
        t["ts"] = t["ts"] + lag_bars * BAR_NS
    if t.duplicated(["pair", "ts"]).any():
        raise SystemExit(f"{d.run_id}: duplicate (pair, ts) rows at horizon {lookback}")
    return t


def signal(d: dumps.Dump, lookback: int = LOOKBACK, lag_bars: int = 0) -> pd.DataFrame:
    """The 240m bars of the dump, in the dump's row order, with `r` (NaN where the lookback is
    not in the dump) and `ok` — the bar can be entered: r known and not zero."""
    h = d.at(HORIZON)[["pair", "ts"]].copy()
    h["pair"] = h["pair"].astype(str)
    n = len(h)
    h = h.merge(trail(d, lookback, lag_bars), on=["pair", "ts"], how="left")
    if len(h) != n:
        raise SystemExit("the signal merge changed the bar count")
    r = h["r"].to_numpy(np.float64)
    h["ok"] = ~np.isnan(r) & (r != 0.0)
    return h


def rev_dump(d: dumps.Dump, lookback: int = LOOKBACK, lag_bars: int = 0,
             per_pair: bool = False) -> tuple[dumps.Dump, pd.DataFrame]:
    """A copy of the dump whose 240m `conf` is |r| and `side` is −sign(r); a bar that cannot be
    entered carries conf −1 (it ranks last and is never at or above a positive cut) and side 0.
    With `per_pair` the rank value is the bar's fractional rank of |r| inside its own pair, so
    one pooled coverage cut takes the same share of every pair. Returns the dump and the signal
    frame. Every other row and column — every `fwd_ret` — is the original's."""
    s = signal(d, lookback, lag_bars)
    r, ok = s["r"].to_numpy(np.float64), s["ok"].to_numpy()
    rank = np.where(ok, np.abs(r), -1.0)
    if per_pair:
        pct = pd.Series(rank).groupby(s["pair"].to_numpy()).rank(method="max", pct=True).to_numpy()
        rank = np.where(ok, pct, -1.0)
    side = np.where(ok, -np.sign(r), 0.0)
    df = d.df.copy()
    m = (df["horizon"] == HORIZON).to_numpy()
    conf = df["conf"].to_numpy(np.float64).copy()
    sd = df["side"].to_numpy(np.float64).copy()
    conf[m] = rank
    sd[m] = side
    df["conf"] = conf
    df["side"] = sd
    s["rank"] = rank
    return dumps.Dump(seed=d.seed, run_id=d.run_id, df=df), s


def run_rev(d: dumps.Dump, sized_fields: dict, regimes: dict, lookback: int = LOOKBACK,
            lag_bars: int = 0, per_pair: bool = False, coverage: float | str | None = None
            ) -> tuple[pd.DataFrame, float, pd.DataFrame]:
    """REV's ledger on one fold-seed dump, its cut and the signal frame. `coverage="all"` takes
    every enterable bar (the coverage is their share of the bars, so the cut is the smallest
    enterable rank)."""
    rd, s = rev_dump(d, lookback, lag_bars, per_pair)
    f = dict(sized_fields)
    if coverage == "all":
        f["coverage"] = float(s["ok"].sum()) / len(s)
    elif coverage is not None:
        f["coverage"] = float(coverage)
    res = backtest.run([rd], backtest.PolicySpec(label="REV", **f), regimes)
    thr = float(res.thresholds[d.seed])
    if not thr > 0.0:
        raise SystemExit(f"{d.seed}: REV's cut is {thr} — fewer enterable bars than the coverage asks for")
    t = res.trades
    if len(t) and (t["side"] == 0).any():
        raise SystemExit(f"{d.seed}: REV entered a bar with no side")
    return t, thr, s


def annotate(inc: pd.DataFrame, s: pd.DataFrame, thr: float) -> pd.DataFrame:
    """The incumbent's trades with the pair's r24 at the entry bar, `against` (the trade's side
    is opposite the last day's move), `in_top` (the entry bar is at or above REV's cut) and
    `rev_signed` — the same bar, size and hold with REV's side in place of the model's."""
    t = inc.copy().reset_index(drop=True)
    key = pd.DataFrame({"pair": t["pair"].astype(str), "ts": t["entry_ts"].to_numpy(np.int64)})
    g = key.merge(s[["pair", "ts", "r", "ok", "rank"]], on=["pair", "ts"], how="left")
    r = g["r"].to_numpy(np.float64)
    ok = g["ok"].fillna(False).to_numpy(bool)
    side = t["side"].to_numpy(np.float64)
    t["r24"] = r
    t["has_r24"] = ok
    t["against"] = ok & (np.sign(side) == -np.sign(np.nan_to_num(r)))
    t["in_top"] = ok & (g["rank"].to_numpy(np.float64) >= thr)
    t["rev_signed"] = np.where(ok, -np.sign(np.nan_to_num(r)) * t["size"].to_numpy(np.float64)
                               * t["fwd_ret"].to_numpy(np.float64), np.nan)
    return t


# --------------------------------------------------------------------------------------
# The statistics
# --------------------------------------------------------------------------------------

def gross_ledger(t: pd.DataFrame, col: str = "signed_ret") -> pd.DataFrame:
    return wf._ledger(dr.bc_day(t), t[col].to_numpy(np.float64), t["size"].to_numpy(np.float64), "trade")


def net_rate(t: pd.DataFrame) -> dict:
    return wf.notional_ratio_bps(pk.ledger_net_pair_cost(t), 0.0)


def contrast(inc: pd.DataFrame, rev: pd.DataFrame, net: bool = True) -> dict:
    """D = incumbent − REV per unit of notional, day-clustered on the union of exit days; net
    of the per-pair measured cost (statistic 2) or gross."""
    if net:
        return wf.paired_notional_diff_bps(pk.ledger_net_pair_cost(inc), pk.ledger_net_pair_cost(rev))
    return wf.paired_notional_diff_bps(gross_ledger(inc), gross_ledger(rev))


def word_1(g: dict) -> str:
    return "A PLAIN REVERSAL IS PAID" if g["T"]["lo95_bps"] > 0 else "NOT SEEN WITHOUT THE MODEL"


def word_2(d: dict) -> str:
    if d["lo95_bps"] > 0:
        return "THE MODEL ADDS TO THE PLAIN RULE"
    if d["hi95_bps"] < 0:
        return "THE PLAIN RULE DOES BETTER"
    return "NOT DISTINGUISHED"


def largest_day(t: pd.DataFrame):
    """§9.13 Amendment 1 (described rows): the exit day whose trades sum to the largest |gross|."""
    day = pd.to_datetime(t["exit_ts"], unit="ns", utc=True).dt.floor("D")
    return t["signed_ret"].groupby(day.to_numpy()).sum().abs().idxmax()


def drop_day(t: pd.DataFrame, day) -> pd.DataFrame:
    keep = (pd.to_datetime(t["exit_ts"], unit="ns", utc=True).dt.floor("D") != day).to_numpy()
    return t[keep].reset_index(drop=True)


def same_ledger(a: pd.DataFrame, b: pd.DataFrame) -> tuple[bool, str]:
    """Check (2), real dumps: two seeds' REV ledgers are the same trades to 1e-12."""
    if len(a) != len(b):
        return False, f"trade count {len(a)} vs {len(b)}"
    ka = a.assign(pair=a["pair"].astype(str)).sort_values(["pair", "entry_ts"]).reset_index(drop=True)
    kb = b.assign(pair=b["pair"].astype(str)).sort_values(["pair", "entry_ts"]).reset_index(drop=True)
    if not ((ka["pair"] == kb["pair"]).all() and (ka["entry_ts"] == kb["entry_ts"]).all()):
        return False, "entry sets differ"
    for c in ("side", "size", "signed_ret"):
        if float(np.abs(ka[c].to_numpy(np.float64) - kb[c].to_numpy(np.float64)).max()) > 1e-12:
            return False, f"{c} differs"
    return True, "identical"


def replicate(t: pd.DataFrame, seeds: list[str]) -> pd.DataFrame:
    """One seed's REV ledger written once per seed of the fold (it is the same ledger on each),
    so a pooled contrast weights the fold as the incumbent's three seeds do."""
    return pd.concat([t.assign(seed=s) for s in seeds], ignore_index=True)


# --------------------------------------------------------------------------------------
# One fold-seed
# --------------------------------------------------------------------------------------

def score_seed(d: dumps.Dump, sized_fields: dict, variants: bool = False) -> dict:
    seed = d.seed
    regimes = {seed: regime.build(d.df)}
    inc = backtest.run([d], backtest.PolicySpec(label="incumbent SIZED", **sized_fields), regimes).trades
    inc = dr.add_controls(d, inc)
    inc.attrs.pop("mc", None)
    rev, thr, s = run_rev(d, sized_fields, regimes)
    rev["seed"] = seed
    rev = dr.add_controls(d, rev)
    rev.attrs.pop("mc", None)
    ts = d.at(HORIZON)["ts"].to_numpy(np.int64)
    out = {"incumbent": annotate(inc, s, thr), "rev": rev, "thr": thr,
           "window": (int(ts.min()), int(ts.max())),
           "bars": len(s), "enterable": int(s["ok"].sum()),
           "gated": int((s["rank"].to_numpy() >= thr).sum()),
           "compound": regime.check_compounding(d.df)}
    if variants:
        out["variants"] = {}
        for name, kw in VARIANTS.items():
            v, _, _ = run_rev(d, sized_fields, regimes, **kw)
            v["seed"] = seed
            v = dr.add_controls(d, v)
            v.attrs.pop("mc", None)
            out["variants"][name] = v
    return out


# --------------------------------------------------------------------------------------
# The report
# --------------------------------------------------------------------------------------

def _rate(name: str, r: dict) -> str:
    return (f"  {name:<34} n={r['n']:>6,}  {r['mean_bps']:+8.2f} [{r['lo95_bps']:+.2f}, {r['hi95_bps']:+.2f}] "
            f"se {r['se_bps']:.2f}  ({r['clusters']} days)")


def _diff(name: str, d: dict) -> str:
    return (f"  {name:<34} {d['diff_bps']:+8.2f} [{d['lo95_bps']:+.2f}, {d['hi95_bps']:+.2f}] "
            f"se {d['se_bps']:.2f}  ({d['clusters']} days)")


def _g_only(t: pd.DataFrame, col: str = "signed_ret") -> dict:
    return wf.notional_ratio_bps(gross_ledger(t, col), 0.0)


def report(sized_fields: dict, stage: str, exploration_recorded: bool = False) -> int:
    wf.require_walkforward_era()
    print("=" * 100)
    print(f"§9.13 — X34: A RULE WITH NO MODEL, \"ENTER AGAINST THE LAST DAY'S MOVE\" — stage {stage.upper()}")
    print("=" * 100)
    print(wf.registry_state())
    if dumps.ERA != "walkforward_x8":
        print(f"\n🔴 refusing: §9.13 is registered on era 'walkforward_x8', not {dumps.ERA!r}.")
        return 2
    if dumps.missing_runs():
        print(f"\n🔴 refusing: {dumps.missing_runs()} not recorded.")
        return 2
    if stage == "explore":
        folds = EXPLORE_FOLDS
        print("\nF0 and F1 only (§9.0 rule 2). Recorded; gates nothing. F2/F3 are not loaded.")
    elif stage == "confirm":
        if not exploration_recorded:
            print("\n🔴 refusing: --stage confirm reads F2+F3. Record the F0+F1 tables in §9.13 and commit,")
            print("   then pass --exploration-recorded.")
            return 2
        folds = CONFIRM_FOLDS
        print("\n🔴 F2 + F3 are being read for §9.13. This happens once.")
    else:
        raise SystemExit(f"stage must be explore or confirm, got {stage!r}")
    print(f"REV: top {sized_fields['coverage']:.0%} of each fold-seed's bars by |trailing {LOOKBACK}m return of the "
          f"pair|, side against it; hold, serial positions and sizing are the incumbent's.")

    print("\n" + "=" * 100)
    print("CHECKS AND PER-FOLD ROWS")
    print("=" * 100)
    incs, revs, windows = [], [], []
    variants: dict[str, list] = {k: [] for k in VARIANTS}
    for fold in folds:
        f_inc, f_rev = [], []
        seeds = [s for s, _ in ms._fold_runs(fold)]
        lo_ns = hi_ns = None
        first_rev = None
        for k, (seed, rid) in enumerate(ms._fold_runs(fold)):
            d = dumps.load(rid, seed=seed)                    # one dump at a time — memory
            r = score_seed(d, sized_fields, variants=(k == 0))
            ok_c = r["compound"] < COMPOUND_TOL
            print(f"  {seed}: CHECK 3 (horizons compound) {'PASS' if ok_c else 'FAIL'} ({r['compound']:.1e}); "
                  f"bars {r['bars']:,}, enterable {r['enterable']:,} ({r['enterable'] / r['bars']:.2%}), "
                  f"REV cut |r24| ≥ {r['thr']:.4%} -> {r['gated']:,} gated bars, {len(r['rev']):,} trades")
            if not ok_c:
                return 3
            lo_ns = r["window"][0] if lo_ns is None else min(lo_ns, r["window"][0])
            hi_ns = r["window"][1] if hi_ns is None else max(hi_ns, r["window"][1])
            early = int((r["rev"]["entry_ts"].to_numpy(np.int64) < r["window"][0] + LOOKBACK * regime.MIN_NS).sum())
            if early:
                print(f"  🔴 CHECK 2 FAIL — {early} REV trades inside the window's first 24 hours")
                return 3
            if first_rev is None:
                first_rev = r["rev"]
                for name, v in r["variants"].items():
                    variants[name].append(replicate(v, seeds))
            else:
                ok_s, msg = same_ledger(first_rev, r["rev"])
                if not ok_s:
                    print(f"  🔴 CHECK 2 FAIL — REV on {seed} is not REV on {seeds[0]}: {msg}")
                    return 3
            f_inc.append(r["incumbent"])
            f_rev.append(r["rev"])
            del d, r
            gc.collect()
        inc, rev = pd.concat(f_inc, ignore_index=True), pd.concat(f_rev, ignore_index=True)
        print(f"\n  --- {fold} ---")
        ok = len(inc) == dr.RECORDED_INC[fold]
        print(f"  CHECK 1 (the incumbent == the recorded ledger): {'PASS' if ok else 'FAIL'} — "
              f"{len(inc):,} vs {dr.RECORDED_INC[fold]:,} trades")
        if not ok:
            return 3
        print(f"  CHECK 2 (REV identical on the fold's three seeds; none in the first 24 h): PASS — "
              f"{len(first_rev):,} trades a seed")
        g_i, g_r = dr.gpt(inc), dr.gpt(rev)
        for nm, g, t in (("incumbent", g_i, inc), ("REV", g_r, rev)):
            if g["no_control"] / max(len(t), 1) > dr.MAX_NO_CONTROL:
                print(f"  🔴 {nm}: {g['no_control']} of {len(t):,} trades have no control — over §9.12's 5 %.")
                return 3
        print(dr._gpt_line(f"1  {fold} incumbent", g_i))
        print(dr._gpt_line(f"1  {fold} REV", g_r))
        print(_rate(f"   {fold} incumbent net", net_rate(inc)))
        print(_rate(f"   {fold} REV net", net_rate(rev)))
        print(_diff(f"2  {fold} D = incumbent − REV, net", contrast(inc, rev)))
        incs.append(inc)
        revs.append(rev)
        windows.append((lo_ns, hi_ns))
        gc.collect()

    inc, rev = pd.concat(incs, ignore_index=True), pd.concat(revs, ignore_index=True)
    n_long, n_short = int((inc["side"] > 0).sum()), int((inc["side"] < 0).sum())
    ok = (n_long, n_short) == dr.RECORDED_SIDES[tuple(folds)]
    print(f"\n  CHECK 1 (long / short, pooled): {'PASS' if ok else 'FAIL'} — {n_long:,} / {n_short:,} vs "
          f"{dr.RECORDED_SIDES[tuple(folds)][0]:,} / {dr.RECORDED_SIDES[tuple(folds)][1]:,}")
    if not ok:
        return 3
    g_i, g_r = dr.gpt(inc), dr.gpt(rev)
    got = (g_i["G"]["mean_bps"], g_i["P"]["mean_bps"], g_i["T"]["mean_bps"])
    rec = RECORDED_GPT[tuple(folds)]
    ok = all(abs(a - b) < GPT_TOL for a, b in zip(got, rec))
    print(f"  CHECK 1 (the incumbent's G, P, T == §9.12's): {'PASS' if ok else 'FAIL'} — "
          f"{got[0]:+.2f} / {got[1]:+.2f} / {got[2]:+.2f} vs {rec[0]:+.2f} / {rec[1]:+.2f} / {rec[2]:+.2f}")
    if not ok:
        return 3
    pooled = "+".join(folds)

    print("\n" + "=" * 100)
    print(f"1. REV'S OWN TIMING — §9.12 A's control, bps per unit of notional, day-clustered ({pooled} pooled)")
    print("=" * 100)
    print(dr._gpt_line("incumbent, ±3.5 d", g_i))
    print(dr._gpt_line("REV, ±3.5 d", g_r))
    share = g_r["T"]["mean_bps"] / g_i["T"]["mean_bps"] if g_i["T"]["mean_bps"] else float("nan")
    print(f"  T_REV / T_INC = {share:+.0%}    (G_REV / G_INC = {g_r['G']['mean_bps'] / g_i['G']['mean_bps']:+.0%})")
    print("  information, never deciding:")
    print(dr._gpt_line("  REV longs (after a fall)", dr.gpt(rev[rev["side"] > 0])))
    print(dr._gpt_line("  REV shorts (after a rise)", dr.gpt(rev[rev["side"] < 0])))
    print(dr._gpt_line("  REV, the kept ten (§9.10 A)", dr.gpt(pk.split_pairs(rev)[0])))
    print(dr._gpt_line("  REV, window ±12 h", dr.gpt(rev, "12h")))
    print(dr._gpt_line("  REV, window = the whole fold", dr.gpt(rev, "fold")))
    w1 = word_1(g_r)
    print(f"  T_REV's lower bound > 0 -> {g_r['T']['lo95_bps'] > 0} ({g_r['T']['lo95_bps']:+.2f})")
    print(f"  {'on ' + pooled + ' the word would read' if stage == 'explore' else '==> statistic 1'}: {w1}"
          + ("  — RECORDED, NOT THE VERDICT" if stage == "explore" else ""))

    print("\n" + "=" * 100)
    print(f"2. DOES THE MODEL ADD — D = incumbent − REV, net per unit of notional at per-pair cost ({pooled} pooled)")
    print("=" * 100)
    n_i, n_r = net_rate(inc), net_rate(rev)
    d_net, d_gross = contrast(inc, rev), contrast(inc, rev, net=False)
    print(_rate("incumbent, net", n_i))
    print(_rate("REV, net", n_r))
    print(_diff("D, net  (statistic 2)", d_net))
    print(_diff("D, gross", d_gross))
    per_seed = {}
    for sn in ("s1", "s2", "s3"):
        a = inc[inc["seed"].map(ms._seed_number) == sn]
        b = rev[rev["seed"].map(ms._seed_number) == sn]
        per_seed[sn] = contrast(a, b)["diff_bps"]
    print("  seed-numbers (the incumbent's seed; REV is the same on each): "
          + " / ".join(f"{k} {v:+.2f}" for k, v in per_seed.items()))
    g = bc.daily_guard(inc, rev, windows)
    print(f"  net P&L per calendar day ({g['days']} days): incumbent {g['avg']:+.2f}, REV {g['own']:+.2f}, "
          f"difference {g['d']:+.2f} [{g['lo95']:+.2f}, {g['hi95']:+.2f}]")
    print(f"  REV's own net lower bound > 0 -> {n_r['lo95_bps'] > 0} ({n_r['lo95_bps']:+.2f})")
    w2 = word_2(d_net)
    print(f"  {'on ' + pooled + ' the word would read' if stage == 'explore' else '==> statistic 2'}: {w2}"
          + ("  — RECORDED, NOT THE VERDICT" if stage == "explore" else ""))
    print("  🔴 D leans against the model by the fold models' training-size penalty, about 14 bps (§7.2).")
    if stage == "explore":
        k = np.sqrt(d_net["clusters"] / pk.CONFIRM_CLUSTERS) if d_net["clusters"] else float("nan")
        print(f"  forecast for F2+F3 ({pk.CONFIRM_CLUSTERS} days): SE of T_REV {g_r['T']['se_bps'] * k:.2f} "
              f"(MDE at z 1.96: {1.96 * g_r['T']['se_bps'] * k:.2f}); SE of D {d_net['se_bps'] * k:.2f} "
              f"(MDE {1.96 * d_net['se_bps'] * k:.2f})")

    print("\n" + "=" * 100)
    print("DESCRIBED, NO VERDICT")
    print("=" * 100)
    print("  REV's trades by pair (count, share of notional):")
    by = rev.assign(pair=rev["pair"].astype(str)).groupby("pair")["size"].agg(["count", "sum"])
    tot = float(by["sum"].sum())
    print("    " + "; ".join(f"{p} {int(c):,} ({s_ / tot:.0%})" for p, (c, s_) in by.sort_values("count", ascending=False).iterrows()))
    print(f"  REV: {int((rev['side'] > 0).sum()):,} long / {int((rev['side'] < 0).sum()):,} short")
    print("\n  variants of REV (G, net and T per unit of notional; D = incumbent − variant, net) — none a candidate:")
    for name in VARIANTS:
        v = pd.concat(variants[name], ignore_index=True)
        gv, nv, dv = dr.gpt(v), net_rate(v), contrast(inc, v)
        print(f"    {name:<28} n={len(v):>7,}  G {gv['G']['mean_bps']:+7.2f}  net {nv['mean_bps']:+7.2f} "
              f"[{nv['lo95_bps']:+.2f}, {nv['hi95_bps']:+.2f}]  T {gv['T']['mean_bps']:+7.2f} "
              f"[{gv['T']['lo95_bps']:+.2f}, {gv['T']['hi95_bps']:+.2f}]  D {dv['diff_bps']:+7.2f} "
              f"[{dv['lo95_bps']:+.2f}, {dv['hi95_bps']:+.2f}]")
    lag = pd.concat(variants["signal one bar stale"], ignore_index=True)
    w1_lag, w2_lag = word_1(dr.gpt(lag)), word_2(contrast(inc, lag))
    print(f"    the bounce caveat: with the signal one bar stale the words would read \"{w1_lag}\" and "
          f"\"{w2_lag}\"" + ("" if (w1_lag, w2_lag) == (w1, w2) else "  <- DIFFERENT: write the result with both"))

    print("\n  Amendment 1 — each arm without the one exit day that carries the most (described; no word):")
    for nm, t in (("REV", rev), ("incumbent", inc)):
        day = largest_day(t)
        i2, r2 = drop_day(inc, day), drop_day(rev, day)
        own = r2 if nm == "REV" else i2
        go, no = dr.gpt(own), net_rate(own)
        share = float(t.loc[(pd.to_datetime(t["exit_ts"], unit="ns", utc=True).dt.floor("D") == day).to_numpy(),
                            "signed_ret"].sum() / t["signed_ret"].sum())
        print(f"    {nm}'s largest day {pd.Timestamp(day).date()} ({share:+.0%} of its summed gross): without it "
              f"{nm} G {go['G']['mean_bps']:+.2f}, net {no['mean_bps']:+.2f} [{no['lo95_bps']:+.2f}, {no['hi95_bps']:+.2f}], "
              f"T {go['T']['mean_bps']:+.2f} [{go['T']['lo95_bps']:+.2f}, {go['T']['hi95_bps']:+.2f}]")
        print(_diff(f"    D, net, both arms without it", contrast(i2, r2)))
    day = largest_day(lag)
    l2 = drop_day(lag, day)
    print(f"    the one-bar-stale variant's largest day {pd.Timestamp(day).date()}: without it G "
          f"{dr.gpt(l2)['G']['mean_bps']:+.2f}, net {net_rate(l2)['mean_bps']:+.2f}")
    print(_diff("    D vs that variant, without it", contrast(drop_day(inc, day), l2)))

    print("\n  the incumbent's own ledger against the last day's move (no re-simulation):")
    h = inc[inc["has_r24"]]
    print(f"    trades with an r24: {len(h):,} of {len(inc):,}")
    ag, wi = h[h["against"]], h[~h["against"]]
    print(_rate("  side AGAINST the pair's r24", _g_only(ag)) + f"   ({len(ag) / max(len(h), 1):.0%} of them)")
    print(_rate("  side WITH the pair's r24", _g_only(wi)))
    it = h[h["in_top"]]
    print(f"    entry bar inside REV's top 2 %: {len(it):,} ({len(it) / max(len(h), 1):.1%}); of those, side against "
          f"r24: {int(it['against'].sum()):,}")
    print(_rate("  those trades (gross)", _g_only(it)))
    print(_rate("  the rest (gross)", _g_only(h[~h["in_top"]])))
    print(_rate("  its bars with REV's side (gross)", _g_only(h, "rev_signed")))
    print(_rate("  its bars with the model's side", _g_only(h)))
    return 0
