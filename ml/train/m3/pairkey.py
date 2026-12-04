"""WALKFORWARD_PROTOCOL §9.10 — X25: where the call is expressed and what keys its size.

Three questions on the incumbent's own trades, on the served recipe's folds
(M3_ERA=walkforward_x8). Each is ONE change against the incumbent SIZED arm:

  A  the same trades without BTCUSDT and ETHUSDT (an exact subset — serial per pair, no cap),
     read net of the per-pair measured round-trip cost the live rule charges;
  B  the incumbent's ladder mapping keyed on the trade's own 240m confidence, quintiles taken
     among the fold-seed's GATED bars;
  C  the incumbent's ladder mapping keyed on Deribit's BTC volatility index (DVOL): the close
     of the last hourly candle that ENDED at or before the bar's ts, quintiles over the
     fold-seed's whole bar population — the incumbent's own construction.

Everything here is fixed by §9.10 before any number was read: the dropped set, the two keys,
the mapping, the statistic, the gates, the confirmation z. Changing any of them is a new
registration, not a re-run.

Memory discipline, as magsize: one fold dump at a time.
"""
from __future__ import annotations

import gc
import hashlib
import json
import os
import time
import urllib.request

import numpy as np
import pandas as pd

from . import backtest, dumps, metrics, regime
from . import magsize as ms
from . import walkforward as wf

EXPLORE_FOLDS = ("F0", "F1")
CONFIRM_FOLDS = ("F2", "F3")
QUESTIONS = ("A", "B", "C")
NAMES = {"A": "A  without BTC and ETH", "B": "B  ladder on confidence", "C": "C  ladder on DVOL"}
COST = metrics.TAKER_COST_BPS

# §9.10 A: the dropped set, fixed by §9.3's argument. No other pair on any outcome.
DROPPED = ("BTCUSDT", "ETHUSDT")

# §9.10 A: the per-pair round-trip cost the live rule charges — apps/.../exec_cost.ex
# `@measured` (M3_4_RESULTS §1, C_taker) + 2.0 bps of fee correction (verified 5.0 against the
# measured 4.0, two sides). tests/test_pairkey.py checks this table against that file.
FEE_CORRECTION_BPS = 2.0
PAIR_COST_BPS = {
    "BTCUSDT": 8.017 + FEE_CORRECTION_BPS, "ETHUSDT": 8.057 + FEE_CORRECTION_BPS,
    "HYPEUSDT": 9.125 + FEE_CORRECTION_BPS, "SOLUSDT": 9.242 + FEE_CORRECTION_BPS,
    "ZECUSDT": 9.448 + FEE_CORRECTION_BPS, "DOGEUSDT": 9.538 + FEE_CORRECTION_BPS,
    "1000PEPEUSDT": 11.263 + FEE_CORRECTION_BPS, "WLDUSDT": 14.060 + FEE_CORRECTION_BPS,
    "XRPUSDT": 9.075 + FEE_CORRECTION_BPS, "LINKUSDT": 10.754 + FEE_CORRECTION_BPS,
    "AVAXUSDT": 11.401 + FEE_CORRECTION_BPS, "ADAUSDT": 13.733 + FEE_CORRECTION_BPS,
}

# §9.10: three questions registered together -> each confirmation at 98.33 % two-sided.
Z_CONFIRM = 2.394
# §10.8's recorded exit-day clusters of the incumbent on F2+F3 of this era, for the MDE
# forecast. A constant so the explore stage never opens an F2/F3 dump (§9.0 rule 2).
CONFIRM_CLUSTERS = 304
FALLBACK_MAX = 0.10                 # as §9.6 Amendment 1: a sanity stop for a broken key
DVOL_MIN_HOURS = 0.99               # §9.10 check 3

DVOL_PATH = os.path.join("output", "dvol", "btc_dvol_1h.csv")
DVOL_URL = "https://www.deribit.com/api/v2/public/get_volatility_index_data"
DVOL_FETCH_START = "2024-09-01"     # before F3's window opens (2024-10-17)
DVOL_FETCH_END = "2026-09-15"       # after F0's window closes (2026-09-09)
HOUR_NS = 3600 * dumps.NS
HOUR_MS = 3_600_000


# --------------------------------------------------------------------------------------
# C's key — the DVOL series
# --------------------------------------------------------------------------------------

def fetch_dvol(path: str = DVOL_PATH, start: str = DVOL_FETCH_START,
               end: str = DVOL_FETCH_END) -> int:
    """Deribit's hourly BTC DVOL candles over [start, end) -> CSV (ts_ms, open, high, low,
    close), ascending, one row per hour. The endpoint returns at most 1,000 candles, the
    latest ones in the range, and a `continuation` (the end_timestamp for the next call)."""
    s_ms = int(pd.Timestamp(start, tz="UTC").value // 1_000_000)
    e_ms = int(pd.Timestamp(end, tz="UTC").value // 1_000_000)
    rows: dict[int, list[float]] = {}
    cur_end, calls = e_ms, 0
    while cur_end is not None and cur_end > s_ms:
        url = (f"{DVOL_URL}?currency=BTC&start_timestamp={s_ms}&end_timestamp={cur_end}"
               f"&resolution=3600")
        with urllib.request.urlopen(urllib.request.Request(url), timeout=30) as r:
            res = json.loads(r.read().decode())["result"]
        calls += 1
        for t, o, h, l, c in res["data"]:
            rows[int(t)] = [float(o), float(h), float(l), float(c)]
        cont = res.get("continuation")
        if not res["data"] or cont is None or int(cont) >= cur_end:
            break
        cur_end = int(cont)
        time.sleep(0.2)
    if not rows:
        raise SystemExit("DVOL fetch returned no rows")
    df = pd.DataFrame([(t, *v) for t, v in sorted(rows.items())],
                      columns=["ts_ms", "open", "high", "low", "close"])
    df = df[(df["ts_ms"] >= s_ms) & (df["ts_ms"] < e_ms)].reset_index(drop=True)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df.to_csv(path, index=False)
    sha = hashlib.sha256(open(path, "rb").read()).hexdigest()
    first = pd.to_datetime(df["ts_ms"].iloc[0], unit="ms", utc=True)
    last = pd.to_datetime(df["ts_ms"].iloc[-1], unit="ms", utc=True)
    print(f"DVOL: {len(df):,} hourly candles {first:%Y-%m-%d %H:%M} -> {last:%Y-%m-%d %H:%M} UTC "
          f"in {calls} calls -> {path}\n  sha256 {sha}")
    return 0


def load_dvol(path: str = DVOL_PATH) -> pd.DataFrame:
    if not os.path.exists(path):
        raise SystemExit(f"{path} missing — run `m3 pairkey --fetch-dvol` first (§9.10)")
    df = pd.read_csv(path).sort_values("ts_ms", kind="mergesort").reset_index(drop=True)
    if df["ts_ms"].duplicated().any():
        raise SystemExit(f"{path}: duplicated hours")
    return df


def dvol_key(ts_ns: np.ndarray, dvol: pd.DataFrame) -> np.ndarray:
    """§9.10 C: for each bar ts, the CLOSE of the last hourly candle that ENDED at or before
    ts (candle start + 1 h <= ts). NaN before the series' first candle has ended."""
    end_ns = dvol["ts_ms"].to_numpy(np.int64) * 1_000_000 + HOUR_NS
    close = dvol["close"].to_numpy(np.float64)
    ts = np.asarray(ts_ns, np.int64)
    idx = np.searchsorted(end_ns, ts, side="right") - 1      # last candle with end <= ts
    out = np.full(ts.size, np.nan)
    ok = idx >= 0
    out[ok] = close[idx[ok]]
    return out


def dvol_coverage(dvol: pd.DataFrame, lo_ns: int, hi_ns: int) -> dict:
    """§9.10 check 3: the share of the hours of [lo, hi] the series holds, and its longest
    gap inside that window."""
    lo_ms, hi_ms = lo_ns // 1_000_000, hi_ns // 1_000_000
    t = dvol["ts_ms"].to_numpy(np.int64)
    inside = t[(t >= lo_ms - HOUR_MS) & (t <= hi_ms)]
    expected = max(1, int((hi_ms - lo_ms) // HOUR_MS) + 1)
    gap_h = float(np.diff(inside).max() / HOUR_MS) if inside.size > 1 else float("inf")
    return {"present": int(inside.size), "expected": expected,
            "share": min(1.0, inside.size / expected), "longest_gap_h": gap_h}


# --------------------------------------------------------------------------------------
# B's key — the confidence ladder among the gated bars
# --------------------------------------------------------------------------------------

def conf_overlay(d: dumps.Dump, reg: pd.DataFrame, thr: float) -> pd.DataFrame:
    """§9.10 B: (pair, ts, xsize). The population is the incumbent's own selected BARS —
    240m confidence >= the fold-seed's cut `thr` (tie-inclusive, as backtest.run) and a
    regime value present — and the size is (q + 1) / 3, q the quintile of the bar's
    confidence in that population. Bars outside it carry NaN and can never be entered."""
    sig = d.at(ms.SIGNAL_HORIZON)[["pair", "ts", "conf"]]
    hold = d.at(ms.SIGNAL_HORIZON)[["pair", "ts", "fwd_ret"]]
    bars = sig.merge(hold[["pair", "ts"]], on=["pair", "ts"], how="inner")
    bars = bars.merge(reg[["pair", "ts", ms.KEY_INCUMBENT]], on=["pair", "ts"], how="left")
    gated = (bars["conf"].to_numpy(np.float64) >= thr) & bars[ms.KEY_INCUMBENT].notna().to_numpy()
    conf = bars["conf"].to_numpy(np.float64)
    size = np.full(len(bars), np.nan)
    if gated.any():
        size[gated] = ms.ladder(conf[gated], pd.Series(conf[gated]))
    return pd.DataFrame({"pair": bars["pair"].to_numpy(), "ts": bars["ts"].to_numpy(np.int64),
                         "xsize": size})


# --------------------------------------------------------------------------------------
# The arms of one fold-seed
# --------------------------------------------------------------------------------------

def split_pairs(trades: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """§9.10 A: (kept, dropped) — the incumbent's trades off and on the DROPPED pairs."""
    is_drop = trades["pair"].astype(str).isin(DROPPED).to_numpy()
    return trades[~is_drop].reset_index(drop=True), trades[is_drop].reset_index(drop=True)


def check_partition(inc: pd.DataFrame, kept: pd.DataFrame, dropped: pd.DataFrame) -> tuple[bool, str]:
    n_ok = len(kept) + len(dropped) == len(inc)
    ds = abs(float(kept["size"].sum() + dropped["size"].sum() - inc["size"].sum()))
    dp = abs(float(kept["signed_ret"].sum() + dropped["signed_ret"].sum() - inc["signed_ret"].sum()))
    clean = not kept["pair"].astype(str).isin(DROPPED).any()
    ok = n_ok and ds < 1e-9 and dp < 1e-9 and clean
    return ok, f"{len(kept)} + {len(dropped)} = {len(inc)} trades, |ΔΣ size| {ds:.1e}, |ΔΣ signed_ret| {dp:.1e}"


def score_seed(d: dumps.Dump, sized_fields: dict, dvol: pd.DataFrame | None,
               questions: tuple[str, ...]) -> dict:
    """Every arm of one fold-seed: incumbent, the harness-check arm, flat, and the arms of
    the requested questions — same dump, same entries."""
    seed = d.seed
    reg = regime.build(d.df)
    regimes = {seed: reg}
    sized = backtest.PolicySpec(label="incumbent SIZED", **sized_fields)
    xspec = backtest.PolicySpec(label="keyed", **ms.x3_fields(sized_fields))
    flat = backtest.PolicySpec(label="flat (same entries)", **ms.flat_fields(sized_fields))
    res_inc = backtest.run([d], sized, regimes)
    inc = res_inc.trades
    out = {"incumbent": inc, "flat": backtest.run([d], flat, regimes).trades}
    ov_check = ms.overlay_for(reg, None, ms.KEY_INCUMBENT)
    out["check"] = backtest.run([d], xspec, regimes,
                                overlay={seed: ov_check.drop(columns="fallback")}).trades
    out["fallback_C"] = (0, 0)
    if "A" in questions:
        out["A"], out["A_dropped"] = split_pairs(inc)
    if "B" in questions:
        ov_b = conf_overlay(d, reg, res_inc.thresholds[seed])
        out["B"] = backtest.run([d], xspec, regimes, overlay={seed: ov_b}).trades
    if "C" in questions:
        if dvol is None:
            raise SystemExit("question C needs the DVOL series")
        key = dvol_key(reg["ts"].to_numpy(np.int64), dvol)
        ov_c = ms.overlay_for(reg, key, "dvol")
        t_c = backtest.run([d], xspec, regimes, overlay={seed: ov_c.drop(columns="fallback")}).trades
        out["C"] = t_c
        fb = t_c.merge(ov_c[["pair", "ts", "fallback"]], left_on=["pair", "entry_ts"],
                       right_on=["pair", "ts"], how="left")
        out["fallback_C"] = (int(fb["fallback"].fillna(True).sum()), int(len(t_c)))
    out["window"] = (int(reg["ts"].min()), int(reg["ts"].max()))
    return out


# --------------------------------------------------------------------------------------
# The statistics
# --------------------------------------------------------------------------------------

def _day(t: pd.DataFrame) -> np.ndarray:
    return pd.to_datetime(t["exit_ts"], unit="ns", utc=True).dt.floor("D").to_numpy()


def ledger_net_pair_cost(t: pd.DataFrame) -> pd.DataFrame:
    """A ledger whose `gross` is already net of the per-pair measured cost (× size), so
    `notional_ratio_bps(·, 0.0)` and `paired_notional_diff_bps` read it net (§9.10 A)."""
    if t.empty:
        return pd.DataFrame({"day": [], "gross": [], "notional": [], "kind": []})
    c = t["pair"].astype(str).map(PAIR_COST_BPS)
    if c.isna().any():
        raise SystemExit(f"no measured cost for {sorted(t.loc[c.isna(), 'pair'].astype(str).unique())}")
    size = t["size"].to_numpy(np.float64)
    net = t["signed_ret"].to_numpy(np.float64) - c.to_numpy(np.float64) / metrics.BPS * size
    return wf._ledger(_day(t), net, size, "trade")


def contrast(q: str, arm: pd.DataFrame, inc: pd.DataFrame, z: float = 1.96) -> dict:
    """§9.10: arm − incumbent per unit of notional. A is read net of the per-pair cost; for
    B and C the fee cancels and the gross ledgers are used, as §9.6."""
    if q == "A":
        return wf.paired_notional_diff_bps(ledger_net_pair_cost(arm), ledger_net_pair_cost(inc), z=z)
    return wf.paired_notional_diff_bps(ms._ledger(arm), ms._ledger(inc), z=z)


def per_seed(q: str, arm: pd.DataFrame, inc: pd.DataFrame) -> dict:
    out = {}
    for s in ("s1", "s2", "s3"):
        a = arm[arm["seed"].map(ms._seed_number) == s]
        b = inc[inc["seed"].map(ms._seed_number) == s]
        out[s] = contrast(q, a, b)["diff_bps"] if len(a) and len(b) else float("nan")
    return out


def gate_explore(d: dict, seeds: dict) -> bool:
    return bool(d["diff_bps"] > 0 and np.median(list(seeds.values())) > 0)


def gate_confirm(d_z: dict, seeds: dict) -> bool:
    return bool(d_z["lo95_bps"] > 0 and np.median(list(seeds.values())) > 0)


def _pair_table(inc: pd.DataFrame) -> str:
    rows = []
    for p, g in inc.groupby(inc["pair"].astype(str)):
        r = wf.notional_ratio_bps(ledger_net_pair_cost(g), 0.0)
        rows.append((p, len(g), int((g["side"] > 0).sum()), r["mean_bps"], r["lo95_bps"], r["hi95_bps"]))
    rows.sort(key=lambda x: x[3])
    return "\n".join(f"    {p:<13} n={n:>5,}  long {lg:>5,}  net/notional {m:+8.2f} [{lo:+.2f}, {hi:+.2f}]"
                     for p, n, lg, m, lo, hi in rows)


# --------------------------------------------------------------------------------------
# The report
# --------------------------------------------------------------------------------------

def report(sized_fields: dict, stage: str, exploration_recorded: bool = False,
           questions: str | None = None) -> int:
    wf.require_walkforward_era()
    print("=" * 96)
    print(f"§9.10 — X25: THE TRADED SET AND THE LADDER KEY, ON THE INCUMBENT'S OWN TRADES — stage {stage.upper()}")
    print("=" * 96)
    print(wf.registry_state())
    if dumps.ERA != "walkforward_x8":
        print(f"\n🔴 refusing: §9.10 is registered on era 'walkforward_x8', not {dumps.ERA!r}.")
        return 2
    if dumps.missing_runs():
        print(f"\n🔴 refusing: {dumps.missing_runs()} not recorded.")
        return 2
    if stage == "explore":
        folds, qs = EXPLORE_FOLDS, QUESTIONS
        print("\nF0 and F1 only (§9.0 rule 2). Every entry is the incumbent's. Decides only which")
        print("questions may read F2/F3. F2/F3 are not loaded.")
    elif stage == "confirm":
        qs = tuple(q for q in (questions or "").upper().replace(",", " ").split() if q)
        if not exploration_recorded or not qs or any(q not in QUESTIONS for q in qs):
            print("\n🔴 refusing: --stage confirm reads F2+F3. Pass --exploration-recorded and")
            print("   --questions <letters whose exploration gate PASSED and is written into §9.10>.")
            return 2
        folds = CONFIRM_FOLDS
        print(f"\n🔴 F2 + F3 are being read for §9.10, questions {', '.join(qs)}. This happens once.")
    else:
        raise SystemExit(f"stage must be explore or confirm, got {stage!r}")

    dvol = load_dvol() if "C" in qs else None
    print(f"\nA is read net of the per-pair measured cost (ExecCost + {FEE_CORRECTION_BPS:.1f}); for B and C "
          f"the fee cancels. Confirmation z = {Z_CONFIRM}.")

    print("\n" + "=" * 96)
    print("A. THE ARMS — same dumps, same entries; per fold")
    print("=" * 96)
    arms: dict[str, list] = {k: [] for k in ("incumbent", "flat", "A", "A_dropped", "B", "C")}
    for fold in folds:
        got: dict[str, list] = {k: [] for k in arms}
        got["check"] = []
        fb_n = tr_n = 0
        lo_ns, hi_ns = None, None
        for seed, rid in ms._fold_runs(fold):
            d = dumps.load(rid, seed=seed)              # one dump at a time — memory
            r = score_seed(d, sized_fields, dvol, qs)
            for k in got:
                if k in r:
                    got[k].append(r[k])
            fb_n += r["fallback_C"][0]
            tr_n += r["fallback_C"][1]
            lo_ns = r["window"][0] if lo_ns is None else min(lo_ns, r["window"][0])
            hi_ns = r["window"][1] if hi_ns is None else max(hi_ns, r["window"][1])
            del d, r
            gc.collect()
        f = {k: pd.concat(v, ignore_index=True) for k, v in got.items() if v}
        inc = f["incumbent"]
        print(f"\n  --- {fold} ---")
        ok, msg = ms._check_identical(f["check"], inc)
        print(f"  CHECK 1 (btc_absret_1d through the overlay path == incumbent SIZED): "
              f"{'PASS' if ok else 'FAIL'} — {msg}")
        if not ok:
            print("  🔴 the harness is wrong; nothing below may be read until this passes.")
            return 3
        if "A" in qs:
            ok, msg = check_partition(inc, f["A"], f["A_dropped"])
            print(f"  CHECK 2 (A + dropped == incumbent): {'PASS' if ok else 'FAIL'} — {msg}")
            if not ok:
                return 3
        if "C" in qs:
            cov = dvol_coverage(dvol, lo_ns, hi_ns)
            ok = cov["share"] >= DVOL_MIN_HOURS
            print(f"  CHECK 3 (DVOL hours over the fold window): {'PASS' if ok else 'FAIL'} — "
                  f"{cov['present']:,} of {cov['expected']:,} ({cov['share']:.2%}), longest gap "
                  f"{cov['longest_gap_h']:.0f} h")
            if not ok:
                return 3
            share = fb_n / tr_n if tr_n else 0.0
            print(f"  C fallback trades (no key -> incumbent size): {fb_n} of {tr_n} ({share:.2%})")
            if share > FALLBACK_MAX:
                print(f"  🔴 exceeds §9.10's {FALLBACK_MAX:.0%}; stop and revisit the registration.")
                return 3
        print(ms._arm_line("incumbent SIZED", inc, None))
        print(ms._arm_line("flat (same entries)", f["flat"], inc))
        for q in qs:
            print(ms._arm_line(NAMES[q], f[q], inc))
            if q == "A":
                d_a = contrast("A", f["A"], inc)
                print(f"  {'':<22} vs incumbent NET OF PER-PAIR COST: {d_a['diff_bps']:+.2f} "
                      f"[{d_a['lo95_bps']:+.2f}, {d_a['hi95_bps']:+.2f}]")
        for k in arms:
            if k in f:
                arms[k].append(f[k])
        del f, got
        gc.collect()

    pooled = {k: pd.concat(v, ignore_index=True) for k, v in arms.items() if v}
    inc_all, flat_all = pooled["incumbent"], pooled["flat"]

    print("\n" + "=" * 96)
    print(f"B. THE CONTRASTS — arm − incumbent, net bps per unit of notional, day-clustered on exit "
          f"days ({'+'.join(folds)} pooled)")
    print("=" * 96)
    e = wf.paired_notional_diff_bps(ms._ledger(inc_all), ms._ledger(flat_all))
    print(f"  E, the ladder's own worth here (incumbent − flat, same entries): {e['diff_bps']:+.2f} "
          f"[{e['lo95_bps']:+.2f}, {e['hi95_bps']:+.2f}]   incumbent n {len(inc_all):,}, "
          f"long {int((inc_all['side'] > 0).sum()):,} / short {int((inc_all['side'] < 0).sum()):,}")
    verdicts = {}
    for q in qs:
        arm = pooled[q]
        d = contrast(q, arm, inc_all)
        dz = contrast(q, arm, inc_all, z=Z_CONFIRM)
        seeds = per_seed(q, arm, inc_all)
        med = float(np.median(list(seeds.values())))
        print(f"\n  {NAMES[q]}")
        print(f"    pooled: {d['diff_bps']:+.2f}  95% [{d['lo95_bps']:+.2f}, {d['hi95_bps']:+.2f}]  "
              f"z={Z_CONFIRM} [{dz['lo95_bps']:+.2f}, {dz['hi95_bps']:+.2f}]  se {d['se_bps']:.2f}  "
              f"clusters {d['clusters']}  (arm n {len(arm):,})")
        print("    seed-numbers: " + " / ".join(f"{s} {v:+.2f}" for s, v in seeds.items())
              + f"  -> median {med:+.2f}")
        if q == "A":
            u = wf.paired_notional_diff_bps(ms._ledger(arm), ms._ledger(inc_all))
            dr = wf.notional_ratio_bps(ledger_net_pair_cost(pooled["A_dropped"]), 0.0)
            kp = wf.notional_ratio_bps(ledger_net_pair_cost(arm), 0.0)
            ia = wf.notional_ratio_bps(ledger_net_pair_cost(inc_all), 0.0)
            print(f"    at a uniform cost (information): {u['diff_bps']:+.2f} [{u['lo95_bps']:+.2f}, {u['hi95_bps']:+.2f}]")
            print(f"    net per notional at per-pair cost: incumbent {ia['mean_bps']:+.2f}; kept ten "
                  f"{kp['mean_bps']:+.2f} [{kp['lo95_bps']:+.2f}, {kp['hi95_bps']:+.2f}]; "
                  f"DROPPED BTC+ETH (n {dr['n']:,}) {dr['mean_bps']:+.2f} [{dr['lo95_bps']:+.2f}, {dr['hi95_bps']:+.2f}]")
            if stage == "explore":
                print("    per pair, incumbent trades, net of per-pair cost (INFORMATION ONLY — never selected):")
                print(_pair_table(inc_all))
        else:
            vf = wf.paired_notional_diff_bps(ms._ledger(arm), ms._ledger(flat_all))
            print(f"    arm − flat (information): {vf['diff_bps']:+.2f} [{vf['lo95_bps']:+.2f}, {vf['hi95_bps']:+.2f}]; "
                  f"mean size arm {arm['size'].mean():.3f} vs incumbent {inc_all['size'].mean():.3f}")
        if stage == "explore":
            n_c = d["clusters"]
            se_conf = d["se_bps"] * np.sqrt(n_c / CONFIRM_CLUSTERS) if n_c else float("nan")
            passed = gate_explore(d, seeds)
            print(f"    forecast for the confirmation shape: SE {se_conf:.2f} -> MDE (z {Z_CONFIRM}) "
                  f"{Z_CONFIRM * se_conf:.2f}  (clusters here {n_c}, F2+F3 recorded {CONFIRM_CLUSTERS})")
            print(f"    exploration gate: pooled > 0 -> {d['diff_bps'] > 0}; median seed-number > 0 -> {med > 0}")
            verdicts[q] = "GATE PASSED" if passed else "GATE NOT PASSED — closes here; F2/F3 not read for it"
        else:
            ok = gate_confirm(dz, seeds)
            print(f"    lower bound at z {Z_CONFIRM} > 0 -> {dz['lo95_bps'] > 0} ({dz['lo95_bps']:+.2f}); "
                  f"median seed-number > 0 -> {med > 0}")
            verdicts[q] = "CONFIRMED" if ok else "NOT CONFIRMED"

    print("\n" + "=" * 96)
    print("C. THE VERDICTS, under §9.10 as written")
    print("=" * 96)
    for q in qs:
        print(f"  {NAMES[q]:<26} ==> {verdicts[q]}")
    if stage == "explore":
        passed = [q for q in qs if verdicts[q] == "GATE PASSED"]
        print("\n  record the checks, the tables, the MDE forecasts and each verdict in §9.10"
              + (f"; then --stage confirm --exploration-recorded --questions {','.join(passed)}"
                 if passed else "; no question reads F2/F3"))
    return 0
