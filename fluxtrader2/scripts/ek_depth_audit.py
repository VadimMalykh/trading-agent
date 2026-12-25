"""Decision EK's audit (2026-12-25): what an order of 10,000 … 250,000 USDT paid in the ORDER BOOK of the weekend book's 29 US stock
perpetuals, in the entry bar and the exit bar of the weekends already read — measured on HISTORY, from the public archive.

Why it exists. Decision EI (2026-12-23/24) said the one number between R124's result and a decision to trade it is depth, that
"nothing in hand says" what size the book takes and that "a day not recorded cannot be had later" — and built a live recorder
whose first four weekends end 2027-01-19. That sentence missed a file this project already uses for the coins (decision CX1,
`ft2/cxcost.py`; DATA.md §depth): the archive's daily `bookDepth` — the USDT resting within ±0.2 %, ±1 % … ±5 % of the mid, each
side, every 30 s. A listing from the serve host (2026-12-25) shows it for every one of the 29 names from its listing day on. It is
not a ladder (a band's total, no level inside it), so it gives an ESTIMATE and a hard BOUND, not the walked price; the live recorder
keeps the ladder and gives the truth for the estimate from its first weekend.

LABEL-FREE. Read: the plan of the read cells — `symbol, saturday, t1, ta, side` of `output/tradfi/<reg>/cells.parquet`, those five
columns alone (`side` is the rule's own choice from the feature at T1; no price, move or label column is loaded) — and the archive's
`bookDepth` files of the two UTC days of each cell's entry bar [t1, t1 + 5 min) and exit bar (A) [ta, ta + 5 min). No price of any
bar, no return, no position re-priced: R109's and R124's cells stay SPENT — this is a count of resting dollars, and no lead, exit,
fifth, beta, group, size, side or cost RULE is chosen on them.

Fixed in this file BEFORE it runs on any depth file (committed first):
  cells     `--reg r109` (default): R109's 442 cells on its 18 weekends, 2026-05-16 … 09-12. No file of a day at or after 2026-09-15
            is listed for fetching (asserted). `--reg r124` (R124's 406 cells on F6's fourteen read weekends) REFUSES unless
            FT2_EK_F6_WORD carries Vadim's word — F6's days are R108's ("NOTHING further on F6's cells or days, by anyone's word").
  a leg     one (cell, bar, book side). Per 30-s snapshot inside the bar: U02, U1 = the USDT resting within 0.2 % and 1 % of the mid
            on that side; `cxcost.est_impact(N, U02, U1, h = 0)` — the resting dollars spread evenly from the mid to 20 bps and
            from 20 to 100 bps; bps beyond the half-spread; h = 0 because no quote exists for these weekends (it overstates a
            little: the true touch is 0.9 bps from the mid at the median, R124). The leg's value = the MEDIAN over the bar's
            snapshots (R110's convention for a quoted width, the paper book's for a walked cost); a leg with fewer than 5 snapshots
            is "no depth"; a leg whose order is larger than U1 in more than half its snapshots is CENSORED.
  sizes     N = 10,000 (the registered order), 25,000, 50,000, 100,000, 250,000 USDT a position.
  position  a cell with side ≠ 0. Its round trip = the entry leg on the side it crosses (BUY → the asks, SELL → the bids) + the exit
            leg on the other side. The hedge legs (beta × N / 28 a name) are not walked, as in the paper book.
  two columns   `raw` = the estimate; `cal` = raw / k, k the estimate-over-truth factor by fill fraction N / U02 that CX1 measured
            on the twelve COINS against their real ladder (`output/cxcost/validity.csv`; the estimate under-reads a small order by
            up to a third there). Whether k holds for a stock perpetual is NOT known until the live ladder's first weekend.
  the words — per size, on the positions' round trips, taking the HIGHER of raw and cal (marks mine, set against R124's +27.0 net):
            CHEAP        median ≤ 5 bps, 90th percentile ≤ 15, censored or no-depth positions ≤ 5 %
            AT A PRICE   median ≤ 15 bps, censored or no-depth ≤ 10 %
            NOT TAKEN    anything else
  beside    the share of position legs with N ≤ U02 (there the leg pays UNDER 20 bps whatever the book's shape — the bound);
            the proxy's `imp_10000` that R109 charged on the same leg-days (`tradfi.cost_rows`, r109 only) against the estimate
            at 10,000; U02 by name and by weekend.

    cd ~/fluxtrader2 && source ~/ft2-venv/bin/activate && PYTHONPATH=. python scripts/ek_depth_audit.py [--reg r109] [--selftest]
→ output/ekdepth/<reg>/{legs.parquet, positions.parquet, ek_depth.json}; the zips under data/raw/external/binance_depth_weekend/
"""
import hashlib
import json
import os
import sys
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from ft2 import archive, cxcost
from ft2 import tradfi as T

ROOT = Path("data/raw/external/binance_depth_weekend")          # this audit's own root — not R110's, not the coins', not the live recorder's
OUT = Path("output/ekdepth")
SIZES = [10_000, 25_000, 50_000, 100_000, 250_000]
BAR = pd.Timedelta(minutes=5)
MIN_SNAPS = 5
COLS = ["symbol", "saturday", "t1", "ta", "side"]               # the ONLY columns of a cells file this script loads
BANDS = {"bid": (-0.2, -1.0), "ask": (0.2, 1.0)}
WORDS = (("CHEAP", 5.0, 15.0, 0.05), ("AT A PRICE", 15.0, np.inf, 0.10))


def plan(reg: str) -> pd.DataFrame:
    c = pd.read_parquet(T.OUT / reg / "cells.parquet", columns=COLS)
    c["symbol"] = c.symbol.astype(str)
    c["saturday"] = pd.to_datetime(c.saturday).dt.date
    if reg == "r109":
        assert (c.ta + BAR).max() < T.END, "an R109 cell's exit bar at or after 2026-09-15"
    elif reg == "r124":
        if not os.environ.get("FT2_EK_F6_WORD"):
            raise SystemExit("EK: R124's weekends are F6's days (R108) — FT2_EK_F6_WORD must carry Vadim's word")
        assert (c.t1.min() >= T.END) and ((c.ta + BAR).max() < pd.Timestamp("2026-12-22", tz="UTC")), "R124's cells outside its fourteen weekends"
    else:
        raise SystemExit(f"EK: unknown reg {reg!r}")
    return c.sort_values(["saturday", "symbol"]).reset_index(drop=True)


def days_needed(c: pd.DataFrame) -> dict[str, list[str]]:
    need: dict[str, set] = {}
    for r in c.itertuples():
        for t in (r.t1, r.ta):
            for x in (t, t + BAR - pd.Timedelta(seconds=1)):
                need.setdefault(r.symbol, set()).add(f"{x:%Y-%m-%d}")
    return {s: sorted(d) for s, d in need.items()}


def fetch(need: dict[str, list[str]], last_day: str) -> dict:
    counts: dict[str, int] = {}
    def one(sym: str) -> list[str]:
        keys = {k.rsplit("/", 1)[1]: k for k in archive.list_keys(f"data/futures/um/daily/bookDepth/{sym}/") if k.endswith(".zip")}
        out = []
        for d in need[sym]:
            assert d <= last_day, f"{sym} {d}: a day past this run's last"
            nb = f"{sym}-bookDepth-{d}.zip"
            out.append(archive._fetch(keys[nb], ROOT / "bookDepth" / sym / nb) if nb in keys else "missing")
        return out
    with ThreadPoolExecutor(max_workers=8) as ex:
        for res in ex.map(one, sorted(need)):
            for st in res:
                counts[st] = counts.get(st, 0) + 1
    return counts


def depth_day(sym: str, day: str, root: Path = ROOT) -> pd.DataFrame | None:
    """One file → a frame indexed by the snapshot's UTC time, columns −1.0, −0.2, 0.2, 1.0 (USDT resting inside the band); None: no file."""
    zp = root / "bookDepth" / sym / f"{sym}-bookDepth-{day}.zip"
    if not (zp.exists() and zp.with_suffix(".zip.ok").exists()):
        return None
    with zipfile.ZipFile(zp) as z:
        d = pd.read_csv(z.open(z.namelist()[0]))
    return bands_frame(d)


def bands_frame(d: pd.DataFrame) -> pd.DataFrame | None:
    w = d.pivot_table(index="timestamp", columns="percentage", values="notional", aggfunc="last")
    need = [-1.0, -0.2, 0.2, 1.0]
    if any(x not in w.columns for x in need):
        return None
    w = w[need].dropna()
    w.index = pd.to_datetime(w.index, utc=True)
    return w.sort_index()


def leg(w: pd.DataFrame | None, t: pd.Timestamp, band: str, k: pd.Series) -> dict:
    """One leg: the bar [t, t + 5 min), one side of the book. Medians over the bar's snapshots (module docstring)."""
    out = {"n_snap": 0, "u02": np.nan, "u1": np.nan, **{f"{c}_{n}": np.nan for n in SIZES for c in ("raw", "cal", "f")}, **{f"cens_{n}": False for n in SIZES}}
    if w is None:
        return out
    x = w[(w.index >= t) & (w.index < t + BAR)]
    out["n_snap"] = len(x)
    if len(x) < MIN_SNAPS:
        return out
    c02, c1 = BANDS[band]
    u02, u1 = x[c02].to_numpy(dtype="float64"), x[c1].to_numpy(dtype="float64")
    out["u02"], out["u1"] = float(np.median(u02)), float(np.median(u1))
    for n in SIZES:
        e = cxcost.est_impact(n, u02, u1, 0.0)
        with np.errstate(divide="ignore"):
            f = np.where(u02 > 0, n / u02, np.inf)
        out[f"f_{n}"] = float(np.median(f))
        if np.isfinite(e).sum() * 2 <= len(e):                     # larger than the ±1 % band in half the snapshots or more
            out[f"cens_{n}"] = True
            continue
        out[f"raw_{n}"] = float(np.nanmedian(e))
        out[f"cal_{n}"] = float(np.nanmedian(e / cxcost._k_of(f, k)))
    return out


def legs_table(c: pd.DataFrame, k: pd.Series, root: Path = ROOT, loader=depth_day) -> pd.DataFrame:
    cache: dict = {}
    def day(sym, t):
        key = (sym, f"{t:%Y-%m-%d}")
        if key not in cache:
            cache[key] = loader(sym, key[1], root)
        return cache[key]
    rows = []
    for r in c.itertuples():
        for bar, t in (("e", r.t1), ("A", r.ta)):
            for band in ("bid", "ask"):
                crossed = (r.side > 0 and ((bar == "e" and band == "ask") or (bar == "A" and band == "bid"))) or \
                          (r.side < 0 and ((bar == "e" and band == "bid") or (bar == "A" and band == "ask")))
                rows.append({"symbol": r.symbol, "saturday": r.saturday, "bar": bar, "band": band, "t": t, "side": r.side,
                             "position_leg": bool(crossed), **leg(day(r.symbol, t), t, band, k)})
    return pd.DataFrame(rows)


def positions(L: pd.DataFrame) -> pd.DataFrame:
    p = L[L.position_leg]
    g = p.groupby(["symbol", "saturday"])
    out = pd.DataFrame({"legs": g.size(), "side": g.side.first(), "snaps_min": g.n_snap.min(), "u02_min": g.u02.min()})
    for n in SIZES:
        out[f"raw_{n}"] = g[f"raw_{n}"].sum(min_count=2)             # NaN unless both legs have a value
        out[f"cal_{n}"] = g[f"cal_{n}"].sum(min_count=2)
        out[f"cens_{n}"] = g[f"cens_{n}"].any()
        out[f"in02_{n}"] = g[f"f_{n}"].apply(lambda v: bool(len(v) == 2 and v.notna().all() and (v <= 1.0).all()))   # both legs inside the ±0.2 % band: each pays under 20 bps
    return out.reset_index()


def _q(v, qs=(0.1, 0.5, 0.9, 0.95)) -> dict:
    v = np.asarray(v, dtype="float64")
    v = v[np.isfinite(v)]
    return {"n": int(len(v)), **({f"p{int(q * 100)}": round(float(np.quantile(v, q)), 2) for q in qs} if len(v) else {}),
            **({"mean": round(float(v.mean()), 2)} if len(v) else {})}


def word(P: pd.DataFrame, n: int) -> tuple[str, dict]:
    bad = float((P[f"raw_{n}"].isna()).mean()) if len(P) else 1.0    # censored or no depth on either leg
    raw, cal = _q(P[f"raw_{n}"]), _q(P[f"cal_{n}"])
    hi50 = max(raw.get("p50", np.inf), cal.get("p50", np.inf))
    hi90 = max(raw.get("p90", np.inf), cal.get("p90", np.inf))
    w = "NOT TAKEN"
    for name, m50, m90, mbad in WORDS:
        if hi50 <= m50 and hi90 <= m90 and bad <= mbad:
            w = name
            break
    return w, {"positions": int(len(P)), "no_value_share": round(bad, 4), "raw": raw, "cal": cal, "high_p50": round(hi50, 2), "high_p90": round(hi90, 2),
               "both_legs_inside_02_share": round(float(P[f"in02_{n}"].mean()), 4) if len(P) else None}


def tables(L: pd.DataFrame, P: pd.DataFrame) -> dict:
    out: dict = {"cells": int(L.groupby(["symbol", "saturday"]).ngroups), "legs": int(len(L)), "legs_no_depth": int((L.n_snap < MIN_SNAPS).sum()),
                 "positions": int(len(P)), "weekends": int(L.saturday.nunique()), "names": int(L.symbol.nunique())}
    ok = L[L.n_snap >= MIN_SNAPS]
    out["band_usd"] = {f"{bar}_{band}": {"u02": _q(g.u02), "u1": _q(g.u1)} for (bar, band), g in ok.groupby(["bar", "band"])}
    out["all_legs"] = {str(n): {"raw": _q(ok[f"raw_{n}"]), "cal": _q(ok[f"cal_{n}"]), "censored_share": round(float(ok[f"cens_{n}"].mean()), 4),
                                "inside_02_share": round(float((ok[f"f_{n}"] <= 1.0).mean()), 4)} for n in SIZES}
    out["positions_round_trip"] = {}
    for n in SIZES:
        w, d = word(P, n)
        out["positions_round_trip"][str(n)] = {"word": w, **d}
    out["by_name"] = {s: {"cells": int(g.groupby("saturday").ngroups), "u02_p50": round(float(g.u02.median()), 0),
                          **{f"leg_raw_{n}": round(float(g[f"raw_{n}"].median()), 2) for n in SIZES},
                          **{f"cens_{n}": round(float(g[f"cens_{n}"].mean()), 3) for n in SIZES}} for s, g in ok.groupby("symbol")}
    out["by_weekend"] = {str(s): {"names": int(g.symbol.nunique()), "u02_p50": round(float(g.u02.median()), 0),
                                  **{f"leg_raw_{n}": round(float(g[f"raw_{n}"].median()), 2) for n in (10_000, 50_000, 250_000)}} for s, g in ok.groupby("saturday")}
    return out


def proxy_rows(L: pd.DataFrame) -> dict:
    """R109's own charge on the same leg-days: `tradfi.cost_rows` on the bars before 2026-09-15, picked as `tradfi.price` picks them."""
    perp = T._load_perp(sorted(L.symbol.unique()))
    cr = T.cost_rows(perp)
    imp = f"imp_{T.NOTIONAL}"
    I, med = cr.set_index(["symbol", "day"])[imp], cr.groupby("symbol")[imp].median()
    p = L[L.position_leg & (L.n_snap >= MIN_SNAPS)].copy()
    p["proxy"] = [float(I.get((s, (t + BAR).normalize()), med.get(s, np.nan))) for s, t in zip(p.symbol, p.t)]
    m = p[np.isfinite(p.proxy) & np.isfinite(p[f"raw_{T.NOTIONAL}"])]
    return {"position_legs": int(len(m)), "proxy_imp_10000": _q(m.proxy), "est_raw_10000": _q(m[f"raw_{T.NOTIONAL}"]), "est_cal_10000": _q(m[f"cal_{T.NOTIONAL}"]),
            "ratio_of_medians_raw": round(float(m[f"raw_{T.NOTIONAL}"].median() / m.proxy.median()), 3),
            "ratio_of_medians_cal": round(float(m[f"cal_{T.NOTIONAL}"].median() / m.proxy.median()), 3)}


def selftest() -> None:
    """Planted books, no network: the window, the median, the side a position crosses, the censoring, the estimator's own value."""
    t1, ta = pd.Timestamp("2026-06-07 22:00", tz="UTC"), pd.Timestamp("2026-06-08 01:00", tz="UTC")
    def book(day, at, bid02, ask02, bid1, ask1, outside=1.0):
        ts = pd.date_range(f"{day} 00:00:01", f"{day} 23:59:31", freq="30s", tz="UTC")
        inside = (ts >= at) & (ts < at + BAR)
        w = pd.DataFrame({-1.0: np.where(inside, bid1, outside), -0.2: np.where(inside, bid02, outside),
                          0.2: np.where(inside, ask02, outside), 1.0: np.where(inside, ask1, outside)}, index=ts)
        return w
    store = {("AAA", "2026-06-07"): book("2026-06-07", t1, 100_000, 200_000, 400_000, 800_000),
             ("AAA", "2026-06-08"): book("2026-06-08", ta, 50_000, 20_000, 60_000, 30_000),
             ("BBB", "2026-06-07"): book("2026-06-07", t1, 100_000, 200_000, 400_000, 800_000)}
    c = pd.DataFrame({"symbol": ["AAA", "BBB"], "saturday": [pd.Timestamp("2026-06-06").date()] * 2, "t1": [t1] * 2, "ta": [ta] * 2, "side": [1.0, -1.0]})
    k = pd.Series(1.0, index=cxcost.F_LABELS)
    L = legs_table(c, k, loader=lambda s, d, root: store.get((s, d)))
    a = L[L.symbol == "AAA"].set_index(["bar", "band"])
    assert a.loc[("e", "ask"), "n_snap"] == 10 and a.loc[("e", "ask"), "u02"] == 200_000                # the bar's ten snapshots, not the day's
    assert abs(a.loc[("e", "ask"), "raw_10000"] - 10_000 * 20 / (2 * 200_000)) < 1e-12                  # N · 20 / (2 · U02)
    assert a.loc[("e", "ask"), "position_leg"] and a.loc[("A", "bid"), "position_leg"]                  # a BUY crosses the asks in, the bids out
    assert not a.loc[("e", "bid"), "position_leg"] and not a.loc[("A", "ask"), "position_leg"]
    assert abs(a.loc[("A", "bid"), "raw_10000"] - 10_000 * 20 / (2 * 50_000)) < 1e-12
    assert a.loc[("A", "ask"), "cens_50000"] and np.isnan(a.loc[("A", "ask"), "raw_50000"])             # 50,000 > the ±1 % band's 30,000
    far = (20_000 * 10 + 5_000 * (20 + 5_000 * 80 / (2 * 10_000))) / 25_000                             # 25,000 through 20,000 + part of the next 10,000
    assert abs(a.loc[("A", "ask"), "raw_25000"] - far) < 1e-9
    b = L[L.symbol == "BBB"].set_index(["bar", "band"])
    assert b.loc[("e", "bid"), "position_leg"] and b.loc[("A", "ask"), "position_leg"]                  # a SELL: the bids in, the asks out
    assert b.loc[("A", "ask"), "n_snap"] == 0 and np.isnan(b.loc[("A", "ask"), "raw_10000"])            # no file for BBB's exit day → no depth
    P = positions(L).set_index("symbol")
    assert abs(P.loc["AAA", "raw_10000"] - (0.5 + 2.0)) < 1e-12 and np.isnan(P.loc["BBB", "raw_10000"])
    assert P.loc["AAA", "in02_10000"] and not P.loc["AAA", "in02_100000"]
    w, d = word(P.reset_index(), 10_000)
    assert w == "NOT TAKEN" and d["no_value_share"] == 0.5                                               # one of two positions has no value
    w, d = word(P.reset_index()[lambda x: x.symbol == "AAA"], 10_000)
    assert w == "CHEAP" and d["high_p50"] == 2.5
    k2 = pd.Series(0.5, index=cxcost.F_LABELS)
    L2 = legs_table(c.iloc[:1], k2, loader=lambda s, d, root: store.get((s, d)))
    assert abs(L2.set_index(["bar", "band"]).loc[("e", "ask"), "cal_10000"] - 1.0) < 1e-12              # cal = raw / k
    try:
        os.environ.pop("FT2_EK_F6_WORD", None)
        plan("r124")
    except SystemExit as e:
        assert "FT2_EK_F6_WORD" in str(e)
    except FileNotFoundError:
        pass
    assert not P.loc["BBB", "in02_10000"]                                                               # a missing leg is never "inside"
    print("selftest passed")


def main() -> None:
    if "--selftest" in sys.argv:
        return selftest()
    reg = sys.argv[sys.argv.index("--reg") + 1] if "--reg" in sys.argv else "r109"
    out = OUT / reg
    out.mkdir(parents=True, exist_ok=True)
    c = plan(reg)
    k = pd.read_csv(cxcost.OUT / "validity.csv", index_col=0)["k"]
    need = days_needed(c)
    last = max(d for v in need.values() for d in v)
    print(f"EK depth audit [{reg}]: {len(c)} cells, {c.saturday.nunique()} weekends ({c.saturday.min()} … {c.saturday.max()}), {c.symbol.nunique()} names, "
          f"positions {int((c.side != 0).sum())}; files asked {sum(len(v) for v in need.values())}, the last day {last}", flush=True)
    print("fetch:", fetch(need, last), flush=True)
    L = legs_table(c, k)
    P = positions(L)
    res = {"reg": reg, "run_utc": f"{pd.Timestamp.now(tz='UTC'):%Y-%m-%d %H:%M}", "sizes": SIZES, "k_coins": {i: round(float(v), 4) for i, v in k.items() if v < 1e6},
           **tables(L, P)}
    if reg == "r109":
        res["proxy_vs_estimate_10000"] = proxy_rows(L)
    L.to_parquet(out / "legs.parquet", index=False)
    P.to_parquet(out / "positions.parquet", index=False)
    (out / "ek_depth.json").write_text(json.dumps(res, indent=1, default=str))
    print(f"cells {res['cells']}, legs {res['legs']} (no depth {res['legs_no_depth']}), positions {res['positions']}")
    print("\nthe USDT resting inside the band, by bar and side (10th / 50th / 90th percentile over legs):")
    for key, v in res["band_usd"].items():
        print(f"  {key:6s} ±0.2 %: {v['u02'].get('p10', 0):>12,.0f} {v['u02'].get('p50', 0):>12,.0f} {v['u02'].get('p90', 0):>12,.0f}    ±1 %: "
              f"{v['u1'].get('p10', 0):>12,.0f} {v['u1'].get('p50', 0):>12,.0f} {v['u1'].get('p90', 0):>12,.0f}")
    print("\nevery leg (all cells, both sides), bps beyond the half-spread:")
    for n in SIZES:
        v = res["all_legs"][str(n)]
        print(f"  {n:>7,}: raw p50 {v['raw'].get('p50')} p90 {v['raw'].get('p90')} p95 {v['raw'].get('p95')} | cal p50 {v['cal'].get('p50')} p90 {v['cal'].get('p90')} "
              f"| censored {v['censored_share']:.1%} | inside ±0.2 % {v['inside_02_share']:.1%}")
    print("\nTHE POSITIONS' ROUND TRIP (entry leg + exit leg, the side each crosses), bps:")
    for n in SIZES:
        v = res["positions_round_trip"][str(n)]
        print(f"  {n:>7,}: {v['word']:<10s} raw p50 {v['raw'].get('p50')} p90 {v['raw'].get('p90')} mean {v['raw'].get('mean')} | cal p50 {v['cal'].get('p50')} "
              f"p90 {v['cal'].get('p90')} mean {v['cal'].get('mean')} | no value {v['no_value_share']:.1%} | both legs inside ±0.2 % {v['both_legs_inside_02_share']:.1%}")
    if "proxy_vs_estimate_10000" in res:
        v = res["proxy_vs_estimate_10000"]
        print(f"\nat 10,000, a position leg: the proxy R109 charged p50 {v['proxy_imp_10000'].get('p50')} (mean {v['proxy_imp_10000'].get('mean')}); the estimate raw p50 "
              f"{v['est_raw_10000'].get('p50')} (mean {v['est_raw_10000'].get('mean')}), cal p50 {v['est_cal_10000'].get('p50')} (mean {v['est_cal_10000'].get('mean')})")
    print("\nby name (the median leg; ±0.2 % band's USDT, then raw bps at each size):")
    for s, v in sorted(res["by_name"].items(), key=lambda kv: -kv[1]["u02_p50"]):
        print(f"  {s:13s} cells {v['cells']:>2d}  u02 {v['u02_p50']:>10,.0f}  " + "  ".join(f"{v[f'leg_raw_{n}']:>6}" for n in SIZES))
    print("\nby weekend (median leg): names, ±0.2 % USDT, raw bps at 10,000 / 50,000 / 250,000")
    for s, v in res["by_weekend"].items():
        print(f"  {s}  {v['names']:>2d}  {v['u02_p50']:>10,.0f}  {v['leg_raw_10000']:>6}  {v['leg_raw_50000']:>6}  {v['leg_raw_250000']:>6}")
    for f in ("legs.parquet", "positions.parquet", "ek_depth.json"):
        print("md5", f, hashlib.md5((out / f).read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
