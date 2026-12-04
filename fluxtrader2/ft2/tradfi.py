"""Decision DK1 (2026-12-04, docs/PLAN.md P8): the stock / ETF / commodity perpetuals around the hours their cash market is shut — the AUDIT.

LABEL-FREE: nothing here relates a quantity known before a moment to a price after it. The audit reads, per name and closure, the
perpetual's and the index's bars from the closure's start to T1 = two hours before the reopening, and prints counts and spreads of
that one move. No bar after T1 enters any number. Every read stops at END (2026-09-15 00:00 UTC, the end of F5); F6's days are never
fetched (the index bars: monthly files to 2026-08, daily files 2026-09-01 … 14).

The exchange's rules (its FAQ "Perpetual Futures on Traditional Assets", fetched from the work VM 2026-12-04, lastUpdateTime that day;
raw under data/raw/external/binance_tradfi_rules/):
  - US stocks run 24/5 for the index: regular, pre-market and after-hours, overnight — vendor prices, smoothed. Only weekends, holidays
    and the daily maintenance are "closed".
  - In closed hours the index was FIXED at its last value until 2026-05-08 21:00 UTC (commodities) / 2026-05-16 00:00 UTC (equities);
    since then it is the perpetual's own order book (impact mid, EWMA-smoothed, its movement limited) — "Orderbook EWMA mode".
  - The mark stays within ±3 % of the index on weekends and holidays (equities; ±5 % otherwise), ±3 % at all times (commodities).
  - Leaving the closed mode the index blends to the vendors' price within a minute.

  ft2 tradfi cal      the closure calendar per underlying type (printed; `closures()` is the table)
  ft2 tradfi fetch    the 36 names' 5m index bars from the archive (the work VM) → data/raw/external/binance_tradfi/
  ft2 tradfi ingest   → data/tradfi_index_5m.parquet (rows before END only)
  ft2 tradfi audit    the label-free tables → output/tradfi/audit.json, audit_cells.parquet (features to T1 only)
"""
from __future__ import annotations

import io
import json
import zipfile
from datetime import date, datetime, time, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

HERE = Path(__file__).parent
TYPES = HERE / "f5_contract_types.csv"
RAW = Path("data/raw/external/binance_tradfi")
INDEX = Path("data/tradfi_index_5m.parquet")
CANDLES = Path("data/candles_5m_archive.parquet")
OUT = Path("output/tradfi")
END = pd.Timestamp("2026-09-15", tz="UTC")          # the end of F5: no bar at or after it is read
LAST_MONTH = "2026-08"                               # the last MONTHLY index file fetched; September by daily files to END − 1 day
LEAD = pd.Timedelta(hours=2)                         # T1 = the reopening − LEAD, fixed before any bar was read
NY, SEOUL = ZoneInfo("America/New_York"), ZoneInfo("Asia/Seoul")
# the index's closed-hours mode changed (the FAQ's own dates): before = FIXED, from = the order book's EWMA
ORDERBOOK_FROM = {"EQUITY": pd.Timestamp("2026-05-16 00:00", tz="UTC"), "KR_EQUITY": pd.Timestamp("2026-05-16 00:00", tz="UTC"),
                  "COMMODITY": pd.Timestamp("2026-05-08 21:00", tz="UTC")}
# full-day closures of the US stock market, 2025-12 … 2027-03 (NYSE's published calendar)
US_HOLIDAYS = {date(2025, 12, 25), date(2026, 1, 1), date(2026, 1, 19), date(2026, 2, 16), date(2026, 4, 3), date(2026, 5, 25), date(2026, 6, 19),
               date(2026, 7, 3), date(2026, 9, 7), date(2026, 11, 26), date(2026, 12, 25), date(2027, 1, 1), date(2027, 1, 18), date(2027, 2, 15),
               date(2027, 3, 26)}
# Korea: only what the audit's span needs (2026-06 … 09-14); the list is re-read against the exchange's holiday calendar before any
# sentence on later days
KR_HOLIDAYS = {date(2026, 6, 3), date(2026, 8, 17)}


def names() -> pd.DataFrame:
    """The stock / ETF / commodity perpetuals of F5's lists: symbol, utype (EQUITY | COMMODITY | KR_EQUITY), onboard (UTC)."""
    d = pd.read_csv(TYPES)
    d = d[d.contract_type == "TRADIFI_PERPETUAL"].copy()
    d["onboard"] = pd.to_datetime(d.onboard_date, unit="ms", utc=True)
    return d.rename(columns={"underlying_type": "utype"})[["symbol", "utype", "onboard"]].sort_values("onboard").reset_index(drop=True)


def _utc(d: date, t: time, tz: ZoneInfo) -> pd.Timestamp:
    return pd.Timestamp(datetime.combine(d, t, tzinfo=tz)).tz_convert("UTC")


def closures(utype: str, start: date, end: date) -> pd.DataFrame:
    """One row a weekend whose Saturday lies in [start, end]: `close` (the last moment the index has an outside price), `reopen` (the
    first), both UTC, and `holiday` (the closure is longer than a plain weekend). EQUITY: Friday 20:00 → Sunday 20:00 New York (the
    after-hours' end to the overnight session's start), a holiday Friday or Monday joined on. COMMODITY: Friday 17:00 → Sunday 18:00 New
    York (the FAQ's own hours; holidays shorten the commodity week only in part and are not modelled). KR_EQUITY: Friday 15:20 → Monday
    09:00 Seoul, a holiday Friday or Monday joined on."""
    rows = []
    d = start + timedelta(days=(5 - start.weekday()) % 7)          # the first Saturday
    while d <= end:
        fri, mon = d - timedelta(days=1), d + timedelta(days=2)
        if utype == "EQUITY":
            c = fri - timedelta(days=1) if fri in US_HOLIDAYS else fri
            r = mon if mon in US_HOLIDAYS else d + timedelta(days=1)
            close, reopen, hol = _utc(c, time(20), NY), _utc(r, time(20), NY), (fri in US_HOLIDAYS or mon in US_HOLIDAYS)
        elif utype == "COMMODITY":
            close, reopen, hol = _utc(fri, time(17), NY), _utc(d + timedelta(days=1), time(18), NY), False
        elif utype == "KR_EQUITY":
            c = fri - timedelta(days=1) if fri in KR_HOLIDAYS else fri
            r = mon + timedelta(days=1) if mon in KR_HOLIDAYS else mon
            close, reopen, hol = _utc(c, time(15, 20), SEOUL), _utc(r, time(9), SEOUL), (fri in KR_HOLIDAYS or mon in KR_HOLIDAYS)
        else:
            raise ValueError(utype)
        rows.append({"saturday": d, "close": close, "reopen": reopen, "holiday": hol})
        d += timedelta(days=7)
    return pd.DataFrame(rows)


def cells_plan(nm: pd.DataFrame | None = None, end: pd.Timestamp = END) -> pd.DataFrame:
    """Every (name, weekend) with the name trading a full day before the closure and the reopening + 12 h before `end`: no price."""
    nm = names() if nm is None else nm
    out = []
    for r in nm.itertuples():
        c = closures(r.utype, r.onboard.date(), end.date())
        c = c[(c.close >= r.onboard + pd.Timedelta(days=1)) & (c.reopen + pd.Timedelta(hours=12) <= end)].copy()
        c["symbol"], c["utype"] = r.symbol, r.utype
        c["mode"] = np.where(c.close >= ORDERBOOK_FROM[r.utype], "orderbook", "fixed")
        out.append(c)
    return pd.concat(out, ignore_index=True)


# ---------------------------------------------------------------------------------------------------------------- the index bars
def fetch() -> None:
    from . import archive
    nm, tot = names(), {}
    for r in nm.itertuples():
        months = archive.months_between(r.onboard.date(), date(int(LAST_MONTH[:4]), int(LAST_MONTH[5:]), 1))
        months = [m for m in months if m <= LAST_MONTH]
        a = archive.fetch_monthly("indexPriceKlines", r.symbol, sub="5m", months=months, root=RAW)
        b = archive.fetch_daily("indexPriceKlines", r.symbol, date(2026, 9, 1), (END - pd.Timedelta(days=1)).date(), sub="5m", root=RAW)
        for k in a:
            tot[k] = tot.get(k, 0) + a[k] + b[k]
        print(f"{r.symbol:12s} months {a} | days {b}", flush=True)
    print("total", tot)
    if tot.get("err", 0) or tot.get("bad", 0):
        raise SystemExit(2)


def _zip_frame(p: Path) -> pd.DataFrame:
    with zipfile.ZipFile(p) as z:
        raw = z.read(z.namelist()[0])
    head = raw[:20].decode("ascii", "replace")
    d = pd.read_csv(io.BytesIO(raw), header=0 if head[:1].isalpha() else None, usecols=[0, 1, 2, 3, 4])
    d.columns = ["open_time", "open", "high", "low", "close"]
    return d


def ingest() -> None:
    parts = []
    for r in names().itertuples():
        fs = sorted((RAW / "indexPriceKlines" / r.symbol).glob(f"{r.symbol}-5m-*.zip"))
        d = pd.concat([_zip_frame(f) for f in fs], ignore_index=True)
        d["open_time"] = pd.to_datetime(d.open_time, unit="ms", utc=True)
        d = d[d.open_time < END].drop_duplicates("open_time").sort_values("open_time")
        d.insert(0, "symbol", r.symbol)
        parts.append(d)
        print(f"{r.symbol:12s} files {len(fs):3d} rows {len(d):6d} {d.open_time.min()} → {d.open_time.max()}", flush=True)
    out = pd.concat(parts, ignore_index=True)
    assert out.open_time.max() < END
    out.to_parquet(INDEX, index=False)
    print("wrote", INDEX, len(out), "rows", out.symbol.nunique(), "names")


# ---------------------------------------------------------------------------------------------------------------- the audit
def _at(s: pd.Series, t: pd.Timestamp, tol: pd.Timedelta = pd.Timedelta(minutes=30)) -> float:
    """The close of the last 5m bar that ENDS at or before t (its open_time ≤ t − 5 min), not older than `tol`."""
    i = s.index.searchsorted(t - pd.Timedelta(minutes=5), side="right") - 1
    if i < 0 or t - pd.Timedelta(minutes=5) - s.index[i] > tol:
        return np.nan
    return float(s.iloc[i])


def cells(plan: pd.DataFrame, perp: pd.DataFrame, index: pd.DataFrame) -> pd.DataFrame:
    """Per (name, weekend): the perpetual's and the index's log move in bps from the closure's start to T1 = reopen − LEAD, the
    perpetual's distance from the index at T1, the dollar volume traded in between and the share of the index's 5m bars that did not
    move in it. Nothing after T1 is touched: each series is cut at T1 before any number is taken."""
    P = {k: g.set_index("open_time").sort_index() for k, g in perp.groupby("symbol")}
    X = {k: g.set_index("open_time").close.sort_index() for k, g in index.groupby("symbol")}
    rows = []
    for r in plan.itertuples():
        t0, t1 = r.close, r.reopen - LEAD
        p, x = P.get(r.symbol), X.get(r.symbol)
        row = {"symbol": r.symbol, "utype": r.utype, "saturday": r.saturday, "mode": r.mode, "holiday": r.holiday, "close": t0, "t1": t1}
        if p is not None:
            p = p[p.index < t1]                                    # the cut: no bar that ends after T1
            row["p0"], row["p1"] = _at(p.close, t0), _at(p.close, t1)
            w = p[(p.index >= t0)]
            row["dollar_vol"], row["bars"] = float(w.quote_volume.sum()), len(w)
        if x is not None:
            x = x[x.index < t1]
            row["i0"], row["i1"] = _at(x, t0), _at(x, t1)
            w = x[x.index >= t0 + pd.Timedelta(minutes=10)]
            row["index_still"] = float((w.diff().abs() < 1e-12).iloc[1:].mean()) if len(w) > 2 else np.nan
        rows.append(row)
    c = pd.DataFrame(rows)
    for a, b, k in (("p0", "p1", "move"), ("i0", "i1", "index_move"), ("i1", "p1", "gap")):
        if a in c and b in c:
            c[k] = np.log(c[b] / c[a]) * 1e4
    return c


def own(c: pd.DataFrame, col: str = "move", min_group: int = 3) -> pd.Series:
    """A name's move less the mean of the OTHER names of its type on that weekend (at least `min_group` of them, else NaN)."""
    g = c.groupby(["utype", "saturday"])[col]
    n, s = g.transform("count"), g.transform("sum")
    return ((c[col] - (s - c[col]) / (n - 1)).where((n - 1 >= min_group) & c[col].notna())).rename("own")


def _spread(v: pd.Series) -> dict:
    v = v.dropna()
    if len(v) < 5:
        return {"n": int(len(v))}
    q = v.abs().quantile([0.5, 0.9, 0.99])
    return {"n": int(len(v)), "sd": round(float(v.std()), 1), "abs_p50": round(float(q[0.5]), 1), "abs_p90": round(float(q[0.9]), 1),
            "abs_p99": round(float(q[0.99]), 1), "share_over_250": round(float((v.abs() > 250).mean()), 3)}


def audit() -> None:
    import pyarrow.dataset as ds
    OUT.mkdir(parents=True, exist_ok=True)
    nm = names()
    plan = cells_plan(nm)
    f = (ds.field("symbol").isin(list(nm.symbol))) & (ds.field("open_time") < END.to_pydatetime())
    perp = ds.dataset(CANDLES).to_table(columns=["symbol", "open_time", "close", "quote_volume"], filter=f).to_pandas()
    perp["symbol"] = perp.symbol.astype(str)
    index = pd.read_parquet(INDEX, columns=["symbol", "open_time", "close"])
    assert perp.open_time.max() < END and index.open_time.max() < END
    c = cells(plan, perp, index)
    c["own"] = own(c)
    c.to_parquet(OUT / "audit_cells.parquet", index=False)
    rec = {"written": pd.Timestamp.now(tz="UTC").isoformat(timespec="seconds"), "end": str(END), "lead_h": LEAD.total_seconds() / 3600,
           "names": len(nm), "cells": len(c), "tables": {}}
    print(f"names {len(nm)}; name-weekends {len(c)}; with both prices {int(c.move.notna().sum())}; distinct weekends {c.saturday.nunique()}")
    for (mode, ut), g in c.groupby(["mode", "utype"]):
        t = {"names": int(g.symbol.nunique()), "weekends": int(g.saturday.nunique()), "cells": int(len(g)), "holiday_cells": int(g.holiday.sum()),
             "move": _spread(g.move), "own_move": _spread(g.own), "index_move": _spread(g.index_move), "gap_at_t1": _spread(g.gap),
             "index_still_median": round(float(g.index_still.median()), 3) if g.index_still.notna().any() else None,
             "dollar_vol_median_musd": round(float(g.dollar_vol.median() / 1e6), 2), "dollar_vol_p10_musd": round(float(g.dollar_vol.quantile(0.1) / 1e6), 2)}
        if g.move.notna().sum() > 10 and g.index_move.notna().sum() > 10:
            t["corr_move_index_move"] = round(float(g[["move", "index_move"]].corr().iloc[0, 1]), 3)
        gm = g.groupby("saturday").move.mean()
        t["group_move_sd"] = round(float(gm.std()), 1) if len(gm) > 2 else None
        rec["tables"][f"{mode}/{ut}"] = t
        print(f"\n== {mode} / {ut}: {json.dumps(t)}")
    per = c.groupby(["symbol", "mode"]).agg(cells=("move", "count"), sd=("move", "std"), own_sd=("own", "std"),
                                            vol_musd=("dollar_vol", lambda v: v.median() / 1e6)).round(1)
    print("\nper name and mode (cells, sd of the move, sd of its own part, median weekend dollar volume in millions):")
    print(per.to_string())
    rec["per_name"] = {f"{k[0]}/{k[1]}": v for k, v in per.to_dict("index").items()}
    (OUT / "audit.json").write_text(json.dumps(rec, indent=1, default=str))
    print("\nwrote", OUT / "audit.json")


def cal() -> None:
    nm = names()
    plan = cells_plan(nm)
    print(plan.groupby(["mode", "utype"]).agg(cells=("symbol", "size"), names=("symbol", "nunique"), weekends=("saturday", "nunique"),
                                              holiday=("holiday", "sum")).to_string())
    for ut in ("EQUITY", "COMMODITY", "KR_EQUITY"):
        c = closures(ut, date(2025, 12, 11), END.date())
        print(f"\n{ut}: {len(c)} weekends; the first, the clock change, the holidays:")
        print(pd.concat([c.head(1), c[c.saturday.isin([date(2026, 3, 7), date(2026, 3, 14)])], c[c.holiday]]).to_string(index=False))


ACTIONS = {"cal": cal, "fetch": fetch, "ingest": ingest, "audit": audit}


def main(action: str) -> None:
    ACTIONS[action]()


# ================================================================================================ R109 — the read (PLAN §8, registered 2026-12-04)
REG = "R109"
R109 = OUT / "r109"
FIFTH, MIN_N = 5, 10                     # k = n // FIFTH a side, a weekend needs n >= MIN_N cells
BETA_DAYS, BETA_MIN_DAYS, BETA_CLIP = 20, 10, 4.0
DRAWS, SEED = 2000, 109
FEE_BPS, HEDGE_BPS, NOTIONAL = 5.0, 4.0, 10_000
EXIT_A = pd.Timedelta(hours=1)           # (A): the bar that opens at the reopening + 1 h
P_BAR, T_BAR = 0.025, 2.0
FUNDING = Path("data/funding_archive.parquet")
AUDIT_CELLS_MD5 = "8ef5fc842d147d9684fadc5efc017336"


def exit_b(reopen: pd.Timestamp) -> pd.Timestamp:
    """10:00 New York on the first day the US market trades after the closure (the reopening is 20:00 New York of the day before)."""
    d = reopen.tz_convert(NY).date() + timedelta(days=1)
    while d.weekday() >= 5 or d in US_HOLIDAYS:
        d += timedelta(days=1)
    return _utc(d, time(10), NY)


def _bar_close(s: pd.Series, t: pd.Timestamp) -> float:
    """The close of the 5m bar that OPENS at t (NaN if there is none)."""
    try:
        return float(s.loc[t])
    except KeyError:
        return np.nan


def hourly(perp: pd.DataFrame) -> pd.DataFrame:
    """Hourly log returns per name on the UTC hour grid: the close of the bar that opens at hh:55 against the one an hour before; an
    hour that is not whole, or follows a missing hour, has none. Index = the hour's END, columns = names."""
    c = perp[perp.open_time.dt.minute == 55]
    w = c.pivot(index="open_time", columns="symbol", values="close").sort_index()
    w.index = w.index + pd.Timedelta(minutes=5)
    r = np.log(w).diff()
    r[(w.index.to_series().diff() != pd.Timedelta(hours=1)).to_numpy()] = np.nan
    return r


def open_hours(idx: pd.DatetimeIndex, cal: pd.DataFrame) -> np.ndarray:
    """True for an hour (given by its END) that lies wholly outside every closure [close, reopen)."""
    ok = np.ones(len(idx), dtype=bool)
    start = idx - pd.Timedelta(hours=1)
    for c in cal.itertuples():
        ok &= ~((idx > c.close) & (start < c.reopen))
    return ok


def beta_window(hr: pd.DataFrame, cal: pd.DataFrame, t0: pd.Timestamp) -> pd.DataFrame:
    """The hourly returns of the open hours of the BETA_DAYS New York weekdays (Monday–Friday, not a holiday) that end with t0's own."""
    h = hr[hr.index <= t0]
    h = h[open_hours(h.index, cal)]
    day = pd.Series((h.index - pd.Timedelta(hours=1)).tz_convert(NY).date, index=h.index)
    good = day.map(lambda d: d.weekday() < 5 and d not in US_HOLIDAYS)
    h, day = h[good.to_numpy()], day[good.to_numpy()]
    keep = sorted(set(day))[-BETA_DAYS:]
    m = day.isin(keep).to_numpy()
    out = h[m].copy()
    out.attrs["day"] = day[m]
    return out


def betas(win: pd.DataFrame, names_: list[str]) -> dict:
    """Per name: the slope of its hourly return on the equal-weight mean of the OTHER names' (those with at least BETA_MIN_DAYS
    weekdays of returns in the window), clipped; a name short of days has none. Two passes: who has the days, then the slopes."""
    day = win.attrs["day"]
    have = [s for s in names_ if s in win.columns and day[win[s].notna().to_numpy()].nunique() >= BETA_MIN_DAYS]
    out = {}
    for s in have:
        others = [o for o in have if o != s]
        if not others:
            continue
        g = win[others].mean(axis=1)
        m = win[s].notna() & g.notna()
        y, x = win.loc[m, s].to_numpy(), g[m].to_numpy()
        if len(y) < 20 or x.var() <= 0:
            continue
        out[s] = float(np.clip(np.cov(x, y, bias=True)[0, 1] / x.var(), -BETA_CLIP, BETA_CLIP))
    return out


def cost_rows(perp: pd.DataFrame, coef: Path | None = None) -> pd.DataFrame:
    """`cost.wide`'s rows for these names by its own formulas (`cost.regimes`' day features, `cost._tick`, `cost._pooled_pred`, CY1's
    frozen coefficients, the spread never under the day's tick) — on the bars handed in, which stop at END: `ft2 costwide` itself
    reads every day of the candle table, F6's September days among them, and is not run."""
    from . import cost
    b = {k: np.asarray(v, dtype="float64") for k, v in json.loads(Path(coef or cost.CY1_COEF).read_text())["coef"].items()}
    c = perp.sort_values(["symbol", "open_time"]).copy()
    c["day"] = cost._day(c["open_time"])
    g = c.groupby(["symbol", "day"], observed=True)
    d = pd.DataFrame({"range_bps": g.apply(lambda x: ((x["high"] - x["low"]) / x["close"]).mean() * 1e4, include_groups=False),
                      "dollar_vol": g.apply(lambda x: (x["volume"] * x["close"]).sum(), include_groups=False),
                      "px": g["close"].mean(), "bars": g.size(), "tick_bps": g.apply(cost._tick, include_groups=False)}).reset_index()
    d = d[(d["bars"] >= 200) & (d["range_bps"] > 0) & (d["dollar_vol"] > 0) & (d["tick_bps"] > 0)].copy()
    d["spread_cal_bps"] = np.maximum(cost._pooled_pred(b["spread_cal_bps"], d), d["tick_bps"].to_numpy())
    d[f"imp_{NOTIONAL}"] = cost._pooled_pred(b[f"imp_{NOTIONAL}"], d)
    d["leg"] = d["spread_cal_bps"] / 2 + d[f"imp_{NOTIONAL}"]
    d["day"] = pd.to_datetime(d["day"], utc=True)
    return d


def build_cells(plan: pd.DataFrame, perp: pd.DataFrame, cal: pd.DataFrame, raw: bool = False) -> pd.DataFrame:
    """Per (name, weekend) that ENTERS: the move T0 → T1 (m), the beta, the others' mean move (g), x = m − beta·g, and — the LABELS,
    read only here — the name's log move from the entry bar to each exit bar, less beta × the others' mean move over the same bars
    (hA, hB, bps; unsigned). `raw`: no beta and no others (beta 0) — the described rows of the commodities and the Korean pair."""
    P = {k: g.set_index("open_time").close.sort_index() for k, g in perp.groupby("symbol")}
    hr = None if raw else hourly(perp)
    out = []
    for sat, w in plan.groupby("saturday"):
        t0, reopen = w.close.iloc[0], w.reopen.iloc[0]
        t1 = reopen - LEAD
        ta, tb = reopen + EXIT_A, exit_b(reopen)
        bt = {s: 0.0 for s in w.symbol} if raw else betas(beta_window(hr, cal, t0), list(w.symbol))
        rows = []
        for s in w.symbol:
            p = P.get(s)
            if p is None or s not in bt:
                continue
            r = {"symbol": s, "saturday": sat, "holiday": bool(w.holiday.iloc[0]), "t0": t0, "t1": t1, "ta": ta, "tb": tb, "beta": bt[s],
                 "p0": _at(p, t0), "p1": _at(p, t1), "pe": _bar_close(p, t1), "pa": _bar_close(p, ta), "pb": _bar_close(p, tb)}
            if all(np.isfinite(r[k]) and r[k] > 0 for k in ("p0", "p1", "pe", "pa", "pb")):
                rows.append(r)
        c = pd.DataFrame(rows)
        if c.empty:
            continue
        c["m"] = np.log(c.p1 / c.p0) * 1e4
        c["rA"], c["rB"] = np.log(c.pa / c.pe) * 1e4, np.log(c.pb / c.pe) * 1e4
        n = len(c)
        for col, o in (("m", "g"), ("rA", "gA"), ("rB", "gB")):
            c[o] = (c[col].sum() - c[col]) / (n - 1) if n > 1 else np.nan
        if raw:
            c["x"], c["hA"], c["hB"] = c.m, c.rA, c.rB
        else:
            c["x"], c["hA"], c["hB"] = c.m - c.beta * c.g, c.rA - c.beta * c.gA, c.rB - c.beta * c.gB
        c["n"] = n
        out.append(c)
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def price(c: pd.DataFrame, legs: pd.DataFrame, funding: pd.DataFrame) -> pd.DataFrame:
    """Per cell and book: the two legs' half-spread + impact (the proxy's rows of the entry's and the exit's UTC day; a day without a
    row takes the name's median row) and the funding settled inside the hold, in bps of a LONG's cost (a short receives it)."""
    L = legs.set_index(["symbol", "day"]).leg
    med = legs.groupby("symbol").leg.median()
    F = {k: g.set_index("ts").rate.sort_index() for k, g in funding.groupby("symbol")}
    c = c.copy()
    te = c.t1 + pd.Timedelta(minutes=5)
    for b, tx in (("A", c.ta + pd.Timedelta(minutes=5)), ("B", c.tb + pd.Timedelta(minutes=5))):
        leg, fund = [], []
        for s, a, z in zip(c.symbol, te, tx):
            leg.append(sum(L.get((s, t.normalize()), med.get(s, np.nan)) for t in (a, z)))
            f = F.get(s)
            fund.append(float(f[(f.index > a) & (f.index <= z)].sum()) * 1e4 if f is not None else 0.0)
        c[f"legs{b}"], c[f"fund{b}"] = leg, fund
    return c


def sides(x: np.ndarray, wk: np.ndarray) -> np.ndarray:
    """The rule: per weekend with n >= MIN_N cells, −1 (SELL) for the k = n // FIFTH highest x, +1 (BUY) for the k lowest, else 0."""
    s = np.zeros(len(x))
    for w in np.unique(wk):
        i = np.flatnonzero(wk == w)
        if len(i) < MIN_N:
            continue
        k = len(i) // FIFTH
        o = i[np.argsort(x[i], kind="stable")]
        s[o[:k]], s[o[-k:]] = 1.0, -1.0
    return s


def book(c: pd.DataFrame, b: str, s: np.ndarray) -> dict:
    """The positions' returns in bps: gross = side × h; fee = gross − 2 fees; net = fee − the two legs − side × funding − the hedge."""
    on = s != 0
    gross = s[on] * c[f"h{b}"].to_numpy()[on]
    fee = gross - 2 * FEE_BPS
    net = fee - c[f"legs{b}"].to_numpy()[on] - s[on] * c[f"fund{b}"].to_numpy()[on] - HEDGE_BPS
    return {"on": on, "gross": gross, "fee": fee, "net": net, "week": c.saturday.to_numpy()[on]}


def _tw(v: np.ndarray, wk: np.ndarray) -> tuple[float, float, int]:
    m = pd.Series(v).groupby(wk).mean()
    se = float(m.std(ddof=1) / np.sqrt(len(m))) if len(m) > 1 else np.nan
    return float(m.mean()), se, int(len(m))


def stats(c: pd.DataFrame, b: str, order: list, draws: int = DRAWS, seed: int = SEED) -> dict:
    """One book's registered numbers. The MDE comes FIRST, from the shuffle alone (the labels' spread; the real x is not used)."""
    rng = np.random.default_rng(seed)
    x, wk = c.x.to_numpy(), c.saturday.to_numpy()
    idx = {w: np.flatnonzero(wk == w) for w in np.unique(wk)}
    dg, dn, ds_ = np.empty(draws), np.empty(draws), np.empty(draws)
    for j in range(draws):
        xs = x.copy()
        for i in idx.values():
            xs[i] = x[rng.permutation(i)]
        d = book(c, b, sides(xs, wk))
        dg[j], dn[j], ds_[j] = d["gross"].mean(), d["net"].mean(), _tw(d["net"], d["week"])[1]
    out = {"book": b, "draws": draws, "null_sd_gross": float(dg.std(ddof=1)), "null_mean_gross": float(dg.mean()), "null_mean_net": float(dn.mean())}
    out["mde"] = 2.8 * float(np.median(ds_))
    print(f"  book {b}: MDE (2.8 × the weekend standard error of the net mean, the median over {draws} shuffles — no real x) = {out['mde']:.1f} bps a position; the shuffle's sd of the gross mean {out['null_sd_gross']:.1f}", flush=True)
    k = book(c, b, sides(x, wk))
    wm, wse, nw = _tw(k["net"], k["week"])
    half = {w: (0 if i < len(order) / 2 else 1) for i, w in enumerate(order)}
    hv = np.array([half[w] for w in k["week"]])
    out.update({"positions": int(k["on"].sum()), "weekends": nw, "M_gross": float(k["gross"].mean()), "M_fee": float(k["fee"].mean()), "M_net": float(k["net"].mean()),
                "weekend_mean_net": wm, "se_w": wse, "t_w": wm / wse if wse and wse > 0 else np.nan,
                "u_net": float((k["net"].mean() - dn.mean()) / dn.std(ddof=1)), "p_net": float((dn >= k["net"].mean()).mean()),
                "u_gross": float((k["gross"].mean() - dg.mean()) / dg.std(ddof=1)), "p_gross": float((dg >= k["gross"].mean()).mean()),
                "half1_gross": float(k["gross"][hv == 0].mean()) if (hv == 0).any() else np.nan,
                "half2_gross": float(k["gross"][hv == 1].mean()) if (hv == 1).any() else np.nan})
    out["verdict"] = verdict(out)
    return out


def verdict(s: dict) -> str:
    if s["M_net"] > 0 and s["p_net"] <= P_BAR and s["t_w"] >= T_BAR and s["half1_gross"] > 0 and s["half2_gross"] > 0:
        return "CLEARS"
    if s["p_gross"] <= P_BAR and s["M_net"] <= 0:
        return "UNDER THE BAR"
    return "NOT DETECTABLE"


def _load_perp(symbols: list[str]) -> pd.DataFrame:
    import pyarrow.dataset as ds
    f = (ds.field("symbol").isin(symbols)) & (ds.field("open_time") < END.to_pydatetime())
    p = ds.dataset(CANDLES).to_table(columns=["symbol", "open_time", "high", "low", "close", "volume", "quote_volume"], filter=f).to_pandas()
    p["symbol"] = p.symbol.astype(str)
    p = p.drop_duplicates(["symbol", "open_time"], keep="last").sort_values(["symbol", "open_time"]).reset_index(drop=True)
    assert p.open_time.max() < END                                   # validity (2)
    return p


def _desc(c: pd.DataFrame, s: np.ndarray, cols=("A", "B")) -> dict:
    on = s != 0
    return {"cells": int(len(c)), "positions": int(on.sum()), "weekends": int(pd.Series(c.saturday.to_numpy()[on]).nunique()),
            **{f"M_gross_{b}": round(float((s[on] * c[f"h{b}"].to_numpy()[on]).mean()), 1) if on.any() else None for b in cols}}


def read() -> None:
    """R109, ONCE: validity, the cells, the MDE, then the two books and the described rows → output/tradfi/r109/."""
    import hashlib
    import os
    from scipy.stats import spearmanr
    commit = os.environ.get("FT2_COMMIT", "")
    if not commit:
        raise SystemExit("R109: FT2_COMMIT is not set — launch from a clean tree with the commit's id (validity (0))")
    if (R109 / "read.json").exists():
        raise SystemExit("R109 is READ — output/tradfi/r109/read.json exists; it is read once")
    R109.mkdir(parents=True, exist_ok=True)
    md5 = hashlib.md5((OUT / "audit_cells.parquet").read_bytes()).hexdigest()
    if md5 != AUDIT_CELLS_MD5:
        raise SystemExit(f"R109 VOID: the audit's cells file is {md5}, registered {AUDIT_CELLS_MD5}")
    nm = names()
    plan_all = cells_plan(nm)
    perp = _load_perp(list(nm.symbol))
    eq = list(nm.symbol[nm.utype == "EQUITY"])
    cal = closures("EQUITY", date(2025, 12, 1), END.date())
    plan = plan_all[(plan_all.utype == "EQUITY") & (plan_all["mode"] == "orderbook")]
    pe = perp[perp.symbol.isin(eq)]
    c = build_cells(plan, pe, cal)
    # validity (1): the feature's move is the audit's, cell for cell
    a = pd.read_parquet(OUT / "audit_cells.parquet")
    j = c.merge(a[["symbol", "saturday", "move"]], on=["symbol", "saturday"], how="left")
    worst = float((j.m - j.move).abs().max())
    if not (j.move.notna().all() and worst < 1e-9):
        raise SystemExit(f"R109 VOID: the feature's move differs from the audit's (max {worst})")
    order = sorted(plan.saturday.unique())
    print(f"{REG}: commit {commit}; cells planned {len(plan)} on {len(order)} weekends; ENTER {len(c)} ({c.symbol.nunique()} names, {c.saturday.nunique()} weekends; "
          f"per weekend {c.groupby('saturday').size().min()} … {c.groupby('saturday').size().max()}); validity (1) PASS (max |Δ| {worst:.1e}), (2) PASS", flush=True)
    print(f"  beta: median {c.beta.median():.2f}, 5 % {c.beta.quantile(0.05):.2f}, 95 % {c.beta.quantile(0.95):.2f}, clipped {int((c.beta.abs() >= BETA_CLIP).sum())}", flush=True)
    legs = cost_rows(pe)
    fund = pd.read_parquet(FUNDING, columns=["symbol", "ts", "rate"])
    fund = fund[fund.symbol.astype(str).isin(eq) & (fund.ts < END)].assign(symbol=lambda d: d.symbol.astype(str))
    c = price(c, legs, fund)
    print(f"  cost rows {len(legs)} name-days; a leg's half-spread + impact at {NOTIONAL:,}: median {legs.leg.median():.1f} bps, 90 % {legs.leg.quantile(0.9):.1f}; "
          f"cells without a cost row: {int(c[['legsA', 'legsB']].isna().any(axis=1).sum())}", flush=True)
    if c[["legsA", "legsB"]].isna().any().any():
        raise SystemExit("R109 VOID: a cell without a cost row")
    c["side"] = sides(c.x.to_numpy(), c.saturday.to_numpy())
    c.to_parquet(R109 / "cells.parquet", index=False)
    print("the MDE, before M:", flush=True)
    res = {b: stats(c, b, order) for b in ("A", "B")}
    for b, s in res.items():
        print(f"  book {b} — **{s['verdict']}**: net of all {s['M_net']:+.1f} bps a position (fee only {s['M_fee']:+.1f}, gross {s['M_gross']:+.1f}) on {s['positions']} positions, {s['weekends']} weekends; "
              f"t_w {s['t_w']:+.2f} (se {s['se_w']:.1f}); shuffle: net u {s['u_net']:+.2f} p {s['p_net']:.4f}, gross u {s['u_gross']:+.2f} p {s['p_gross']:.4f}; halves gross {s['half1_gross']:+.1f} / {s['half2_gross']:+.1f}", flush=True)
    rank = {"CLEARS": 2, "UNDER THE BAR": 1, "NOT DETECTABLE": 0}
    line = max(res.values(), key=lambda s: rank[s["verdict"]])["verdict"]
    # ---- the described rows: no gate
    s0 = sides(c.x.to_numpy(), c.saturday.to_numpy())
    d = {}
    for b in ("A", "B"):
        d[f"rank_corr_x_h{b}"] = round(float(spearmanr(c.x, c[f"h{b}"]).statistic), 4)
        d[f"rank_corr_by_weekend_h{b}"] = round(float(np.mean([spearmanr(g.x, g[f"h{b}"]).statistic for _, g in c.groupby("saturday") if len(g) >= MIN_N])), 4)
    for lab, m in (("holiday_weekends", c.holiday.to_numpy()), ("plain_weekends", ~c.holiday.to_numpy())):
        d[lab] = _desc(c[m].reset_index(drop=True), s0[m])
    vol = a.set_index(["symbol", "saturday"]).dollar_vol.reindex(pd.MultiIndex.from_frame(c[["symbol", "saturday"]])).to_numpy()
    hi = vol >= np.nanmedian(vol[s0 != 0])
    d["positions_more_dollars_traded"], d["positions_fewer_dollars_traded"] = _desc(c[hi].reset_index(drop=True), s0[hi]), _desc(c[~hi].reset_index(drop=True), s0[~hi])
    plain = c.assign(x=c.m - c.g, hA=c.rA - c.gA, hB=c.rB - c.gB)
    d["plain_group_mean_own_part"] = _desc(plain, sides(plain.x.to_numpy(), plain.saturday.to_numpy()))
    fx = build_cells(plan_all[(plan_all.utype == "EQUITY") & (plan_all["mode"] == "fixed")], pe, cal)
    d["fixed_mode_cells"] = _desc(fx, sides(fx.x.to_numpy(), fx.saturday.to_numpy())) if len(fx) else {"cells": 0}
    for ut, cols in (("COMMODITY", ("A", "B")), ("KR_EQUITY", ("A",))):
        pl = plan_all[(plan_all.utype == ut) & (plan_all["mode"] == "orderbook")]
        r = build_cells(pl, perp[perp.symbol.isin(list(nm.symbol[nm.utype == ut]))], cal, raw=True)
        d[f"{ut.lower()}_raw_fade"] = _desc(r, -np.sign(r.x.to_numpy()), cols) if len(r) else {"cells": 0}
    rec = {"registration": REG, "read_at": pd.Timestamp.now(tz="UTC").isoformat(timespec="seconds"), "commit": commit, "verdict": line, "books": res,
           "cells_planned": int(len(plan)), "cells_entered": int(len(c)), "weekends": [str(w) for w in order], "audit_cells_md5": md5,
           "beta": {"median": float(c.beta.median()), "p05": float(c.beta.quantile(0.05)), "p95": float(c.beta.quantile(0.95))},
           "leg_bps_median": float(legs.leg.median()), "described": d}
    (R109 / "read.json").write_text(json.dumps(rec, indent=1, default=str))
    print(f"\n{REG} READ — the line: **{line}**")
    print("described (no gate):", json.dumps(d, indent=1, default=str))


ACTIONS["read"] = read
