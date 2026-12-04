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
