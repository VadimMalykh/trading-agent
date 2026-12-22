"""WALKFORWARD_PROTOCOL §9.12 — X31 and X31-B on the served recipe's folds (M3_ERA=walkforward_x8).

  A (X31)    the matched random-entry control: each incumbent trade against the EXPECTED signed
             return of a position of the same pair, side, size and 240-minute hold entered at a
             bar drawn uniformly from the pair's bars in [t − 3.5 d, t + 3.5 d). Per unit of
             notional, day-clustered: G (the certified gross), P (the control), T = G − P.
  B (X31-B)  the rule without short entries (`sides="long"`, re-simulated) minus the incumbent,
             net per unit of notional at the per-pair measured cost.

Everything here is fixed by §9.12 before any number was read: the window, the minimum bars,
the statistic, the verdict words, B's arm, gate and confirmation z. Changing any of them is a
new registration, not a re-run.

Memory discipline, as pairkey: one fold dump at a time.
"""
from __future__ import annotations

import gc

import numpy as np
import pandas as pd

from . import backtest, dumps, metrics, regime
from . import basketcall as bc
from . import magsize as ms
from . import pairkey as pk
from . import walkforward as wf

EXPLORE_FOLDS = ("F0", "F1")
CONFIRM_FOLDS = ("F2", "F3")
HORIZON = 240
DAY_NS = 86_400 * dumps.NS
HALF_WINDOW_NS = int(3.5 * DAY_NS)          # §9.12 A: [t − 3.5 d, t + 3.5 d)
HALF_12H_NS = DAY_NS // 2                   # reported
MIN_BARS = 288                              # a control needs a day of bars at least
MAX_NO_CONTROL = 0.05
MC_DRAWS = 200
MC_SEED = 20261222
Z_CONFIRM_B = bc.Z_CONFIRM                  # 2.241, §9.11's count of two
# §9.10's recorded incumbent — check (1)
RECORDED_INC = {"F0": 2080, "F1": 1441, "F2": 2090, "F3": 2064}
RECORDED_SIDES = {("F0", "F1"): (2666, 855), ("F2", "F3"): (3778, 376)}
WINDOWS = {"7d": HALF_WINDOW_NS, "12h": HALF_12H_NS, "fold": None}


# --------------------------------------------------------------------------------------
# A — the control
# --------------------------------------------------------------------------------------

def window_bounds(ts: np.ndarray, t: np.ndarray, half_ns: int | None) -> tuple[np.ndarray, np.ndarray]:
    """Index range [lo, hi) of the sorted `ts` inside [t − half, t + half); the whole array
    when `half_ns` is None (the buy-and-hold line)."""
    if half_ns is None:
        return np.zeros(len(t), np.int64), np.full(len(t), len(ts), np.int64)
    return (np.searchsorted(ts, t - half_ns, side="left").astype(np.int64),
            np.searchsorted(ts, t + half_ns, side="left").astype(np.int64))


def window_mean(ts: np.ndarray, ret: np.ndarray, t: np.ndarray, half_ns: int | None) -> tuple[np.ndarray, np.ndarray]:
    """Mean of `ret` over the bars of each window, and the number of bars it holds. A NaN
    return is not a bar."""
    ok = ~np.isnan(ret)
    cs = np.concatenate([[0.0], np.cumsum(np.where(ok, ret, 0.0))])
    cn = np.concatenate([[0], np.cumsum(ok)]).astype(np.int64)
    lo, hi = window_bounds(ts, t, half_ns)
    n = cn[hi] - cn[lo]
    with np.errstate(invalid="ignore", divide="ignore"):
        m = np.where(n > 0, (cs[hi] - cs[lo]) / np.maximum(n, 1), np.nan)
    return m, n


def _pair_series(d: dumps.Dump) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    h = d.at(HORIZON)[["pair", "ts", "fwd_ret"]]
    out = {}
    for p, g in h.groupby(h["pair"].astype(str), sort=False):
        g = g.sort_values("ts", kind="mergesort")
        out[p] = (g["ts"].to_numpy(np.int64), g["fwd_ret"].to_numpy(np.float64))
    return out


def add_controls(d: dumps.Dump, trades: pd.DataFrame) -> pd.DataFrame:
    """The trades with, per window in WINDOWS, `ctrl_<w>` = side · size · (window mean of the
    pair's 240m fwd_ret) and `nb_<w>` = the bars in the window; plus `mc_7d`, a seeded
    MC_DRAWS-column Monte-Carlo control for the harness check (kept as its row mean and the
    per-draw values in `attrs`)."""
    t = trades.copy().reset_index(drop=True)
    series = _pair_series(d)
    for w in WINDOWS:
        t[f"ctrl_{w}"] = np.nan
        t[f"nb_{w}"] = 0
    rng = np.random.default_rng(MC_SEED)
    mc = np.full((len(t), MC_DRAWS), np.nan)
    pair = t["pair"].astype(str).to_numpy()
    sz = (t["side"].to_numpy(np.float64) * t["size"].to_numpy(np.float64))
    entry = t["entry_ts"].to_numpy(np.int64)
    for p in np.unique(pair):
        rows = np.flatnonzero(pair == p)
        ts_p, ret_p = series[p]
        for w, half in WINDOWS.items():
            m, n = window_mean(ts_p, ret_p, entry[rows], half)
            t.loc[rows, f"ctrl_{w}"] = sz[rows] * m
            t.loc[rows, f"nb_{w}"] = n
        lo, hi = window_bounds(ts_p, entry[rows], HALF_WINDOW_NS)
        width = np.maximum(hi - lo, 1)
        draw = lo[:, None] + np.floor(rng.random((len(rows), MC_DRAWS)) * width[:, None]).astype(np.int64)
        mc[rows] = sz[rows, None] * ret_p[np.minimum(draw, len(ret_p) - 1)]
    t.attrs["mc"] = mc
    return t


def _ratio(day: np.ndarray, gross: np.ndarray, size: np.ndarray, z: float = 1.96) -> dict:
    return wf.notional_ratio_bps(wf._ledger(day, gross, size, "trade"), 0.0, z=z)


def gpt(t: pd.DataFrame, window: str = "7d", z: float = 1.96) -> dict:
    """G, P and T = G − P per unit of notional, day-clustered on exit days, over the trades
    that have a control (window bars ≥ MIN_BARS). T's SE is taken on signed return − control."""
    has = (t[f"nb_{window}"].to_numpy() >= MIN_BARS)
    u = t[has]
    day = bc_day(u)
    s, c, size = (u["signed_ret"].to_numpy(np.float64), u[f"ctrl_{window}"].to_numpy(np.float64),
                  u["size"].to_numpy(np.float64))
    return {"n": int(has.sum()), "no_control": int((~has).sum()),
            "G": _ratio(day, s, size, z), "P": _ratio(day, c, size, z), "T": _ratio(day, s - c, size, z)}


def bc_day(t: pd.DataFrame) -> np.ndarray:
    return pd.to_datetime(t["exit_ts"], unit="ns", utc=True).dt.floor("D").to_numpy()


def verdict_a(r: dict) -> str:
    g, t = r["G"], r["T"]
    if not t["lo95_bps"] > 0:
        return "NOT DISTINGUISHED FROM DRIFT"
    return "TIMING" if t["mean_bps"] >= g["mean_bps"] / 2.0 else "TIMING, BUT HALF OR MORE IS DRIFT"


def mc_check(t: pd.DataFrame, mc: np.ndarray) -> dict:
    """The exact P against a seeded Monte-Carlo control: per draw, Σ control / Σ size over the
    trades with a control; the exact P must sit within three standard errors of the draws' mean."""
    has = (t["nb_7d"].to_numpy() >= MIN_BARS)
    size = t["size"].to_numpy(np.float64)[has]
    exact = float(t["ctrl_7d"].to_numpy(np.float64)[has].sum() / size.sum()) * metrics.BPS
    reps = np.nansum(mc[has], axis=0) / size.sum() * metrics.BPS
    se = float(reps.std(ddof=1) / np.sqrt(reps.size))
    return {"exact": exact, "mc": float(reps.mean()), "se": se,
            "ok": bool(abs(reps.mean() - exact) <= 3.0 * se)}


def fold_identity(d: dumps.Dump) -> tuple[bool, float]:
    """Check (2), third clause: with the window at the whole fold the control's mean at every
    bar of a pair is that pair's mean fwd_ret."""
    worst = 0.0
    for p, (ts_p, ret_p) in _pair_series(d).items():
        m, _ = window_mean(ts_p, ret_p, ts_p, None)
        worst = max(worst, float(np.nanmax(np.abs(m - np.nanmean(ret_p)))))
    return worst < 1e-12, worst


# --------------------------------------------------------------------------------------
# B — the rule without short entries
# --------------------------------------------------------------------------------------

def long_fields(sized_fields: dict) -> dict:
    f = dict(sized_fields)
    f["sides"] = "long"
    return f


def check_long(inc: pd.DataFrame, lng: pd.DataFrame) -> tuple[bool, str]:
    """Check (3): LONG holds no short; on every (seed, pair) where the incumbent has no short,
    LONG's trades are the incumbent's exactly."""
    if (lng["side"] <= 0).any():
        return False, "LONG holds a short"
    key = ["seed", "pair"]
    a = inc.assign(pair=inc["pair"].astype(str))
    b = lng.assign(pair=lng["pair"].astype(str))
    has_short = set(map(tuple, a.loc[a["side"] < 0, key].drop_duplicates().to_numpy()))
    n_same = n_groups = 0
    for k, g in a.groupby(key, sort=False):
        if k in has_short:
            continue
        n_groups += 1
        h = b[(b["seed"] == k[0]) & (b["pair"] == k[1])]
        ok, _ = ms._check_identical(g, h)
        n_same += int(ok)
    untouched = n_same == n_groups
    return untouched, (f"no short in LONG; {n_same} of {n_groups} (seed, pair) groups without an "
                       f"incumbent short are identical")


def decompose(inc: pd.DataFrame, lng: pd.DataFrame) -> dict:
    """The deleted-rows view, reported beside the contrast: the incumbent's shorts and longs,
    LONG's freed longs (not in the incumbent) and the incumbent longs LONG did not take."""
    key = ["seed", "pair", "entry_ts"]
    a = inc.assign(pair=inc["pair"].astype(str))
    b = lng.assign(pair=lng["pair"].astype(str))
    in_inc = b.merge(a[key].assign(_in=True), on=key, how="left")["_in"].notna().to_numpy()
    in_lng = a.merge(b[key].assign(_in=True), on=key, how="left")["_in"].notna().to_numpy()

    def rate(t):
        r = wf.notional_ratio_bps(pk.ledger_net_pair_cost(t), 0.0)
        return r["n"], r["mean_bps"], r["lo95_bps"], r["hi95_bps"]

    return {"inc shorts": rate(a[a["side"] < 0]), "inc longs": rate(a[a["side"] > 0]),
            "freed longs (LONG only)": rate(b[~in_inc]),
            "inc longs LONG did not take": rate(a[(a["side"] > 0).to_numpy() & ~in_lng])}


def contrast_b(lng: pd.DataFrame, inc: pd.DataFrame, z: float = 1.96) -> dict:
    return wf.paired_notional_diff_bps(pk.ledger_net_pair_cost(lng), pk.ledger_net_pair_cost(inc), z=z)


def per_seed_b(lng: pd.DataFrame, inc: pd.DataFrame) -> dict:
    out = {}
    for s in ("s1", "s2", "s3"):
        a = lng[lng["seed"].map(ms._seed_number) == s]
        b = inc[inc["seed"].map(ms._seed_number) == s]
        out[s] = contrast_b(a, b)["diff_bps"] if len(a) and len(b) else float("nan")
    return out


def gate_explore_b(d: dict, seeds: dict) -> bool:
    return bool(d["diff_bps"] > 0 and np.median(list(seeds.values())) > 0)


def gate_confirm_b(d_z: dict, seeds: dict) -> bool:
    return bool(d_z["lo95_bps"] > 0 and np.median(list(seeds.values())) > 0)


# --------------------------------------------------------------------------------------
# One fold-seed
# --------------------------------------------------------------------------------------

def score_seed(d: dumps.Dump, sized_fields: dict, with_b: bool) -> dict:
    seed = d.seed
    regimes = {seed: regime.build(d.df)}
    inc = backtest.run([d], backtest.PolicySpec(label="incumbent SIZED", **sized_fields), regimes).trades
    out = {"incumbent": add_controls(d, inc)}
    out["mc"] = out["incumbent"].attrs.pop("mc")
    out["fold_identity"] = fold_identity(d)
    if with_b:
        out["long"] = backtest.run([d], backtest.PolicySpec(label="LONG", **long_fields(sized_fields)),
                                   regimes).trades
    ts = d.at(HORIZON)["ts"].to_numpy(np.int64)
    out["window"] = (int(ts.min()), int(ts.max()))
    return out


# --------------------------------------------------------------------------------------
# The report
# --------------------------------------------------------------------------------------

def _gpt_line(name: str, r: dict) -> str:
    g, p, t = r["G"], r["P"], r["T"]
    share = p["mean_bps"] / g["mean_bps"] if g["mean_bps"] else float("nan")
    return (f"  {name:<26} n={r['n']:>6,}  G {g['mean_bps']:+7.2f} [{g['lo95_bps']:+.2f}, {g['hi95_bps']:+.2f}]  "
            f"P {p['mean_bps']:+7.2f} [{p['lo95_bps']:+.2f}, {p['hi95_bps']:+.2f}]  "
            f"T {t['mean_bps']:+7.2f} [{t['lo95_bps']:+.2f}, {t['hi95_bps']:+.2f}] se {t['se_bps']:.2f}  "
            f"P/G {share:+.0%}  ({t['clusters']} days)")


def report(sized_fields: dict, stage: str, exploration_recorded: bool = False,
           questions: str | None = None) -> int:
    wf.require_walkforward_era()
    print("=" * 96)
    print(f"§9.12 — X31 (A: THE RANDOM-ENTRY CONTROL) AND X31-B (B: WITHOUT SHORT ENTRIES) — stage {stage.upper()}")
    print("=" * 96)
    print(wf.registry_state())
    if dumps.ERA != "walkforward_x8":
        print(f"\n🔴 refusing: §9.12 is registered on era 'walkforward_x8', not {dumps.ERA!r}.")
        return 2
    if dumps.missing_runs():
        print(f"\n🔴 refusing: {dumps.missing_runs()} not recorded.")
        return 2
    if stage == "explore":
        folds, qs = EXPLORE_FOLDS, ("A", "B")
        print("\nF0 and F1 only (§9.0 rule 2). A is recorded and gates nothing; B's gate decides whether")
        print("F2/F3 may be read for B. F2/F3 are not loaded.")
    elif stage == "confirm":
        qs = tuple(q for q in (questions or "").upper().replace(",", " ").split() if q)
        if not exploration_recorded or qs not in (("A",), ("A", "B")):
            print("\n🔴 refusing: --stage confirm reads F2+F3. Pass --exploration-recorded and --questions A")
            print("   (or A,B if B's exploration gate PASSED and is written into §9.12).")
            return 2
        folds = CONFIRM_FOLDS
        print(f"\n🔴 F2 + F3 are being read for §9.12, questions {', '.join(qs)}. This happens once.")
    else:
        raise SystemExit(f"stage must be explore or confirm, got {stage!r}")
    with_b = "B" in qs

    print("\n" + "=" * 96)
    print("CHECKS AND PER-FOLD ROWS")
    print("=" * 96)
    arms: dict[str, list] = {"incumbent": [], "long": []}
    windows, per_fold_a = [], {}
    for fold in folds:
        got: dict[str, list] = {"incumbent": [], "long": []}
        mcs = []
        lo_ns = hi_ns = None
        for seed, rid in ms._fold_runs(fold):
            d = dumps.load(rid, seed=seed)              # one dump at a time — memory
            r = score_seed(d, sized_fields, with_b)
            ok_id, worst = r["fold_identity"]
            print(f"  {seed}: whole-fold control == the pair's mean fwd_ret: {'PASS' if ok_id else 'FAIL'} "
                  f"(max |Δ| {worst:.1e})")
            if not ok_id:
                return 3
            got["incumbent"].append(r["incumbent"])
            mcs.append(r["mc"])
            if with_b:
                got["long"].append(r["long"])
            lo_ns = r["window"][0] if lo_ns is None else min(lo_ns, r["window"][0])
            hi_ns = r["window"][1] if hi_ns is None else max(hi_ns, r["window"][1])
            del d, r
            gc.collect()
        inc = pd.concat(got["incumbent"], ignore_index=True)
        mc = np.concatenate(mcs, axis=0)
        print(f"\n  --- {fold} ---")
        ok = len(inc) == RECORDED_INC[fold]
        print(f"  CHECK 1 (the incumbent == §9.10's recorded ledger): {'PASS' if ok else 'FAIL'} — "
              f"{len(inc):,} vs {RECORDED_INC[fold]:,} trades")
        if not ok:
            return 3
        c = mc_check(inc, mc)
        print(f"  CHECK 2 (exact P vs a seeded {MC_DRAWS}-draw control): {'PASS' if c['ok'] else 'FAIL'} — "
              f"exact {c['exact']:+.3f}, drawn {c['mc']:+.3f} ± {c['se']:.3f}")
        if not c["ok"]:
            return 3
        r_a = gpt(inc)
        share = r_a["no_control"] / len(inc)
        print(f"  trades with no control (window under {MIN_BARS} bars): {r_a['no_control']} of {len(inc):,} ({share:.2%})")
        if share > MAX_NO_CONTROL:
            print(f"  🔴 exceeds §9.12's {MAX_NO_CONTROL:.0%}; stop and revisit the registration.")
            return 3
        per_fold_a[fold] = r_a
        print(_gpt_line(f"A  {fold}, ±3.5 d", r_a))
        if with_b:
            lng = pd.concat(got["long"], ignore_index=True)
            ok, msg = check_long(inc, lng)
            print(f"  CHECK 3 (LONG): {'PASS' if ok else 'FAIL'} — {msg}")
            if not ok:
                return 3
            d_b = contrast_b(lng, inc)
            g_b = bc.daily_guard(lng, inc, [(lo_ns, hi_ns)])
            print(f"  B  {fold}: LONG n {len(lng):,} vs incumbent {len(inc):,} "
                  f"({int((inc['side'] < 0).sum())} shorts); LONG − incumbent {d_b['diff_bps']:+.2f} "
                  f"[{d_b['lo95_bps']:+.2f}, {d_b['hi95_bps']:+.2f}] ({d_b['clusters']} clusters); per day LONG "
                  f"{g_b['avg']:+.1f}, incumbent {g_b['own']:+.1f}, D {g_b['d']:+.1f} [{g_b['lo95']:+.1f}, {g_b['hi95']:+.1f}]")
            arms["long"].append(lng)
        arms["incumbent"].append(inc)
        windows.append((lo_ns, hi_ns))
        del got, mcs, mc
        gc.collect()

    inc = pd.concat(arms["incumbent"], ignore_index=True)
    n_long, n_short = int((inc["side"] > 0).sum()), int((inc["side"] < 0).sum())
    ok = (n_long, n_short) == RECORDED_SIDES[tuple(folds)]
    print(f"\n  CHECK 1 (long / short, pooled): {'PASS' if ok else 'FAIL'} — {n_long:,} / {n_short:,} vs "
          f"{RECORDED_SIDES[tuple(folds)][0]:,} / {RECORDED_SIDES[tuple(folds)][1]:,}")
    if not ok:
        return 3

    print("\n" + "=" * 96)
    print(f"A. THE RANDOM-ENTRY CONTROL — bps per unit of notional, day-clustered on exit days ({'+'.join(folds)} pooled)")
    print("=" * 96)
    r_a = gpt(inc)
    print(_gpt_line("incumbent, ±3.5 d", r_a))
    for s in ("s1", "s2", "s3"):
        print(_gpt_line(f"  seed-number {s}", gpt(inc[inc["seed"].map(ms._seed_number) == s])))
    print("  information, never deciding:")
    print(_gpt_line("  longs", gpt(inc[inc["side"] > 0])))
    if n_short:
        print(_gpt_line("  shorts", gpt(inc[inc["side"] < 0])))
    print(_gpt_line("  the kept ten (§9.10 A)", gpt(pk.split_pairs(inc)[0])))
    print(_gpt_line("  window ±12 h", gpt(inc, "12h")))
    print(_gpt_line("  window = the whole fold", gpt(inc, "fold")))
    net = wf.notional_ratio_bps(pk.ledger_net_pair_cost(inc), 0.0)
    print(f"  G net of the per-pair cost: {net['mean_bps']:+.2f} [{net['lo95_bps']:+.2f}, {net['hi95_bps']:+.2f}]")
    word = verdict_a(r_a)
    t_, g_ = r_a["T"], r_a["G"]
    print(f"  T's lower bound > 0 -> {t_['lo95_bps'] > 0} ({t_['lo95_bps']:+.2f}); T ≥ G/2 -> "
          f"{t_['mean_bps'] >= g_['mean_bps'] / 2} ({t_['mean_bps']:+.2f} vs {g_['mean_bps'] / 2:+.2f})")
    if stage == "explore":
        print(f"  on F0+F1 the words would read: {word} — RECORDED, NOT THE VERDICT; gates nothing")
    else:
        print(f"  ==> A: {word}")

    if with_b:
        lng = pd.concat(arms["long"], ignore_index=True)
        print("\n" + "=" * 96)
        print(f"B. WITHOUT SHORT ENTRIES — LONG − incumbent, net bps per unit of notional at per-pair cost "
              f"({'+'.join(folds)} pooled)")
        print("=" * 96)
        d = contrast_b(lng, inc)
        dz = contrast_b(lng, inc, z=Z_CONFIRM_B)
        seeds = per_seed_b(lng, inc)
        med = float(np.median(list(seeds.values())))
        print(f"  pooled: {d['diff_bps']:+.2f}  95% [{d['lo95_bps']:+.2f}, {d['hi95_bps']:+.2f}]  "
              f"z={Z_CONFIRM_B} [{dz['lo95_bps']:+.2f}, {dz['hi95_bps']:+.2f}]  se {d['se_bps']:.2f}  "
              f"clusters {d['clusters']}  (LONG n {len(lng):,}, incumbent n {len(inc):,})")
        print("  seed-numbers: " + " / ".join(f"{s} {v:+.2f}" for s, v in seeds.items()) + f"  -> median {med:+.2f}")
        print("  information, never deciding (net per notional at per-pair cost):")
        for name, (n, m, lo, hi) in decompose(inc, lng).items():
            print(f"    {name:<28} n {n:>6,}  {m:+8.2f} [{lo:+.2f}, {hi:+.2f}]")
        g = bc.daily_guard(lng, inc, windows)
        print(f"    net P&L per calendar day ({g['days']} days): LONG {g['avg']:+.2f}, incumbent {g['own']:+.2f}, "
              f"D {g['d']:+.2f} [{g['lo95']:+.2f}, {g['hi95']:+.2f}]")
        if stage == "explore":
            n_c = d["clusters"]
            se_conf = d["se_bps"] * np.sqrt(n_c / pk.CONFIRM_CLUSTERS) if n_c else float("nan")
            print(f"  forecast for the confirmation shape: SE {se_conf:.2f} -> MDE (z {Z_CONFIRM_B}) "
                  f"{Z_CONFIRM_B * se_conf:.2f}")
            print(f"  exploration gate: pooled > 0 -> {d['diff_bps'] > 0}; median seed-number > 0 -> {med > 0}")
            print("  ==> B: " + ("GATE PASSED — record it in §9.12, then --stage confirm --exploration-recorded "
                                 "--questions A,B" if gate_explore_b(d, seeds)
                                 else "GATE NOT PASSED — closes here; F2/F3 are not read for B (confirm with --questions A)"))
        else:
            ok = gate_confirm_b(dz, seeds)
            print(f"  lower bound at z {Z_CONFIRM_B} > 0 -> {dz['lo95_bps'] > 0} ({dz['lo95_bps']:+.2f}); "
                  f"median seed-number > 0 -> {med > 0}")
            print("  ==> B: " + ("CONFIRMED" if ok else "NOT CONFIRMED"))
    return 0
