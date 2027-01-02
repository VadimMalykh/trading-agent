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
  ft2 tradfi wkaudit  decision DM2 (2026-12-08): the WEEKDAY distance of the stock perpetuals from the vendors' index, label-free → audit_weekday.json
  ft2 tradfi wkcheck | wkread   R112 (registered 2027-01-02): that distance faded for an hour as a taker — the label-free check, then ONE read. The last section.
  ft2 tradfi read     R109 (read ONCE 2026-12-04; refuses a second run)
  ft2 tradfi confirm  R110: R109's book (A) ONCE on F6's 26 weekends — the last step of `scripts/r91_chain.sh read`, after R106; refuses before
                      the session (2027-04-01 10:00 UTC) and without R106's row. The section at the end of this file.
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
# sentence on later days. 2026-07-17 (Constitution Day) added 2026-12-22 — R120's Result (i): the two stocks' own daily bars have no
# bar on it. R109's described Korean row took that weekend's close as Friday's (one of its 30 cells; read, never re-run); R110 takes the
# EQUITY rows only and `closures("EQUITY")` does not read this set.
KR_HOLIDAYS = {date(2026, 6, 3), date(2026, 7, 17), date(2026, 8, 17)}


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


# ------------------------------------------------------------------ decision DM2 (2026-12-08, PLAN P8): the WEEKDAY distance from the vendors' price
# LABEL-FREE like the audit above: per stock name and 5m bar of a weekday on which the US market trades, the perpetual's close against the
# index's close AT THE SAME BAR — a spread and counts; no bar is related to a later one. On a weekday the index is the vendors' price
# ("pre-market, regular, after-hours, and overnight"), so the distance is the perpetual's error against an outside price. The rule was
# written in decision DM BEFORE the count: the 90th percentile of the absolute distance under DEAD_P90 in every part of the New York day
# → dead by count; otherwise a registration is drafted. Bars before END only.
PARTS = ("overnight", "premarket", "regular", "afterhours")      # New York: 20:00–04:00, 04:00–09:30, 09:30–16:00, 16:00–20:00
DEAD_P90 = 15.0


def weekday_part(open_time: pd.DatetimeIndex) -> np.ndarray:
    """The part of the New York day a 5m bar OPENS in, or "" when the stock's own market gives the index no price: the session of a bar
    is its New York date, the next date from 20:00 on (the overnight session belongs to the day it leads into); a session on a Saturday,
    a Sunday or a full-day US holiday is shut. So Friday 20:00 → Sunday 20:00 is shut, as `closures("EQUITY", …)` has it, a holiday
    Friday or Monday joined on — and a holiday in mid-week is shut from the evening before (the FAQ: "holidays"; not checked to the bar)."""
    ny = pd.DatetimeIndex(open_time).tz_convert(NY)
    m = np.asarray(ny.hour * 60 + ny.minute)
    sess = ny.normalize().tz_localize(None) + pd.to_timedelta((m >= 1200).astype(int), unit="D")
    shut = np.asarray(sess.dayofweek >= 5) | np.asarray(sess.isin([pd.Timestamp(d) for d in US_HOLIDAYS]))
    part = np.select([(m >= 1200) | (m < 240), m < 570, m < 960], PARTS[:3], default=PARTS[3])
    return np.where(shut, "", part)


def weekday_cells(perp: pd.DataFrame, index: pd.DataFrame, nm: pd.DataFrame) -> pd.DataFrame:
    """Per (EQUITY name, 5m bar of an open part, the name trading a day or more): `dist` = ln(perpetual's close / index's close) in bps at
    that bar; `dev` = dist less the mean of the name's distances over the 24 h BEFORE the bar (a standing premium is not an error);
    `still` = the index did not move from the bar before; the bar's dollar volume. Nothing later than the bar enters its row."""
    eq = nm[nm.utype == "EQUITY"]
    d = perp.merge(index.rename(columns={"close": "index"}), on=["symbol", "open_time"]).merge(eq[["symbol", "onboard"]], on="symbol")
    d = d.sort_values(["symbol", "open_time"]).reset_index(drop=True)
    d["dist"] = np.log(d.close / d["index"]) * 1e4
    g = d.groupby("symbol", sort=False)
    step = g.open_time.diff() == pd.Timedelta(minutes=5)
    d["still"] = ((g["index"].diff().abs() < 1e-12) & step).where(step)
    back = d.set_index("open_time").groupby("symbol", sort=False).dist.rolling("24h", closed="left", min_periods=144).mean()
    d["dev"] = d.dist - back.to_numpy()
    d["part"] = weekday_part(pd.DatetimeIndex(d.open_time))
    d = d[(d.part != "") & (d.open_time >= d.onboard + pd.Timedelta(days=1))]
    return d[["symbol", "open_time", "part", "dist", "dev", "still", "quote_volume"]].reset_index(drop=True)


def _dist_row(g: pd.DataFrame, col: str) -> dict:
    v = g[col].dropna()
    q = v.abs().quantile([0.5, 0.9, 0.99])
    return {"sd": round(float(v.std()), 1), "abs_p50": round(float(q[0.5]), 1), "abs_p90": round(float(q[0.9]), 1), "abs_p99": round(float(q[0.99]), 1),
            "share_over_20": round(float((v.abs() > 20).mean()), 4), "share_over_40": round(float((v.abs() > 40).mean()), 4)}


def weekday_tables(c: pd.DataFrame) -> dict:
    """The audit's tables from `weekday_cells`: per part of the day the distance's and the deviation's spread, the name-hours beyond 20 and
    40 bps (an hour's MEDIAN absolute distance), the share of bars with a still index, the median dollars a name-hour; per name the 90th
    percentile by part; and the rule's word on the plain distance."""
    out = {"bars": int(len(c)), "names": int(c.symbol.nunique()), "days": int(c.open_time.dt.floor("D").nunique()), "parts": {}}
    hr = c.assign(hour=c.open_time.dt.floor("h"), a=c.dist.abs()).groupby(["symbol", "part", "hour"]).agg(a=("a", "median"), usd=("quote_volume", "sum"))
    for p in PARTS:
        g = c[c.part == p]
        if len(g) < 100:
            out["parts"][p] = {"bars": int(len(g))}
            continue
        h = hr.xs(p, level="part")
        out["parts"][p] = {"bars": int(len(g)), "names": int(g.symbol.nunique()), "dist": _dist_row(g, "dist"), "dev": _dist_row(g, "dev"),
                           "index_still": round(float(g.still.mean()), 3), "name_hours": int(len(h)), "name_hours_over_20": int((h.a > 20).sum()),
                           "name_hours_over_40": int((h.a > 40).sum()), "usd_name_hour_median_musd": round(float(h.usd.median() / 1e6), 3)}
    per = c.assign(a=c.dist.abs()).groupby(["symbol", "part"]).a.quantile(0.9).unstack("part").reindex(columns=list(PARTS)).round(1)
    out["per_name_abs_p90"] = {s: {p: (None if pd.isna(v) else float(v)) for p, v in r.items()} for s, r in per.to_dict("index").items()}
    p90 = [out["parts"][p]["dist"]["abs_p90"] for p in PARTS if "dist" in out["parts"][p]]
    out["rule"] = {"dead_p90": DEAD_P90, "largest_part_p90": max(p90) if p90 else None,
                   "word": "NO BARS" if not p90 else "DEAD BY COUNT" if max(p90) < DEAD_P90 else "A LINE: a registration is drafted"}
    return out


def audit_weekday() -> None:
    import pyarrow.dataset as ds
    OUT.mkdir(parents=True, exist_ok=True)
    nm = names()
    eq = list(nm[nm.utype == "EQUITY"].symbol)
    f = (ds.field("symbol").isin(eq)) & (ds.field("open_time") < END.to_pydatetime())
    perp = ds.dataset(CANDLES).to_table(columns=["symbol", "open_time", "close", "quote_volume"], filter=f).to_pandas()
    perp["symbol"] = perp.symbol.astype(str)
    index = pd.read_parquet(INDEX, columns=["symbol", "open_time", "close"])
    index = index[index.symbol.isin(eq)]
    assert perp.open_time.max() < END and index.open_time.max() < END
    c = weekday_cells(perp, index, nm)
    c.to_parquet(OUT / "audit_weekday_cells.parquet", index=False)
    t = weekday_tables(c)
    t.update(written=pd.Timestamp.now(tz="UTC").isoformat(timespec="seconds"), end=str(END), first=str(c.open_time.min()), last=str(c.open_time.max()))
    print(f"names {t['names']}; days {t['days']}; bars {t['bars']}; {t['first']} → {t['last']}")
    for p in PARTS:
        print(f"\n== {p}: {json.dumps(t['parts'][p])}")
    print("\nper name, the 90th percentile of the absolute distance by part (bps):")
    print(pd.DataFrame(t["per_name_abs_p90"]).T.to_string())
    print(f"\nthe rule (written before the count): the largest part's 90th percentile {t['rule']['largest_part_p90']} against {DEAD_P90} → {t['rule']['word']}")
    (OUT / "audit_weekday.json").write_text(json.dumps(t, indent=1, default=str))
    print("wrote", OUT / "audit_weekday.json")


def cal() -> None:
    nm = names()
    plan = cells_plan(nm)
    print(plan.groupby(["mode", "utype"]).agg(cells=("symbol", "size"), names=("symbol", "nunique"), weekends=("saturday", "nunique"),
                                              holiday=("holiday", "sum")).to_string())
    for ut in ("EQUITY", "COMMODITY", "KR_EQUITY"):
        c = closures(ut, date(2025, 12, 11), END.date())
        print(f"\n{ut}: {len(c)} weekends; the first, the clock change, the holidays:")
        print(pd.concat([c.head(1), c[c.saturday.isin([date(2026, 3, 7), date(2026, 3, 14)])], c[c.holiday]]).to_string(index=False))


ACTIONS = {"cal": cal, "fetch": fetch, "ingest": ingest, "audit": audit, "wkaudit": audit_weekday}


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


def beta_window(hr: pd.DataFrame, cal: pd.DataFrame, t0: pd.Timestamp, tz: ZoneInfo = NY, holidays: set | frozenset = US_HOLIDAYS) -> pd.DataFrame:
    """The hourly returns of the open hours of the BETA_DAYS New York weekdays (Monday–Friday, not a holiday) that end with t0's own.
    `tz`, `holidays` (added for R121, the defaults are R109's and R110's calls): another market's home calendar in New York's place."""
    h = hr[hr.index <= t0]
    h = h[open_hours(h.index, cal)]
    day = pd.Series((h.index - pd.Timedelta(hours=1)).tz_convert(tz).date, index=h.index)
    good = day.map(lambda d: d.weekday() < 5 and d not in holidays)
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


def sides(x: np.ndarray, wk: np.ndarray, min_n: int | None = None) -> np.ndarray:
    """The rule: per weekend with n >= MIN_N cells, −1 (SELL) for the k = n // FIFTH highest x, +1 (BUY) for the k lowest, else 0.
    `min_n` (added for R121: the floor 5 in place of 10; None = MIN_N, R109's and R110's calls)."""
    min_n = MIN_N if min_n is None else min_n
    s = np.zeros(len(x))
    for w in np.unique(wk):
        i = np.flatnonzero(wk == w)
        if len(i) < min_n:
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


# ================================================================================================ R110 — the confirmation on F6's weekends (PLAN §8, registered 2026-12-04)
# `ft2 tradfi confirm`: R109's book (A), unchanged, ONCE on F6's 26 weekends, in R91's session after R106's read. Everything above this
# line is as at the read (33d3049) and is not edited: the feature, the beta, the rule and the statistic are `build_cells`, `sides`, `book`
# and `stats` themselves. New here: the names (F6's own contract-type file), the bars and funding in their OWN root (fetched in the session
# only — never `candles_5m_archive`), the pricing at the quote recorder's widths, the two validity checks, R110's bar.
#   - A quote is "inside a bar" by its `poll_ms` (the recorder's clock when the request was sent — DATA.md's known-at stamp), bar open ≤
#     poll < bar open + 5 min. A bar without a quote of the name, or a weekend before RECORDER_FROM, takes the proxy's half-spread.
#   - `book` subtracts the flat HEDGE_BPS itself, so the cell's own hedge enters through the legs column: legsA = the two legs + the hedge
#     − HEDGE_BPS. The hedge is 2 × |beta| × the mean of the OTHER cells' quoted half-spreads of that weekend, pooled over the entry and
#     the exit bar; HEDGE_BPS where no other cell has a quote.
#   - Validity (2) is a person's judgement: a FAQ text that differs from 2026-12-04's STOPS the run before any F6 bar of these names is
#     fetched (exit 3, nothing spent); it is relaunched with FT2_R110_FAQ=none (no dated change of the equities' closed-hours index or
#     band inside F6) or FT2_R110_FAQ=YYYY-MM-DD (the weekends from that Saturday on are described only).
REG110 = "R110"
R110 = OUT / "r110"
FOLD110 = "F6 — the stock perpetuals' weekends"       # the ledger's row, as registered
QUOTES = Path("data/raw/external/binance_quotes_live")
RULES = Path("data/raw/external/binance_tradfi_rules")
FAQ_CODE, FAQ_1204, FAQ_1204_MD5 = "fe7dcdf24f1943d98b368f5f9f744398", RULES / "faq_tradfi_20261204.txt", "e32b08f2"       # the md5's first eight (PLAN P8 (clxxiv))
R109_READ_MD5, R109_GROSS_A = "de31dca39919027df33efd2026151a66", 90.506
RECORDER_FROM = date(2026, 11, 21)        # the first Saturday whose Sunday evening the recorder holds (live since 2026-11-17)
WEEKENDS110, HOLIDAY110 = 26, {date(2026, 12, 26), date(2027, 1, 2), date(2027, 1, 16), date(2027, 2, 13)}
T110, P110, MIN_GATE_WEEKENDS = 1.645, 0.05, 13
BAR = pd.Timedelta(minutes=5)
FAQ_WATCH = ("price index", "index price", "deviation", "constraint", "closed", "closure", "weekend", "holiday", "ewma", "orderbook", "order book", "mark price", "±",
             "trading hours", "market hours")


def _f6_span() -> tuple[pd.Timestamp, pd.Timestamp]:
    from . import allbook
    return allbook.F6_START, allbook.F6_END


def f6_names(types: Path | str | None = None) -> pd.DataFrame:
    """R110's Cells line: the rows of F6's own contract-type file with contract type TRADIFI_PERPETUAL and underlying type exactly EQUITY
    (`f6.lists` writes the file from exchangeInfo at the read: a name delisted before the session has no row and is out)."""
    if types is None:
        from . import f6
        types = f6.TYPES_CSV
    d = pd.read_csv(types)
    d = d[(d.contract_type == "TRADIFI_PERPETUAL") & (d.underlying_type == "EQUITY")].copy()
    d["onboard"] = pd.to_datetime(d.onboard_date, unit="ms", utc=True)
    return d.rename(columns={"underlying_type": "utype"})[["symbol", "utype", "onboard"]].sort_values("onboard").reset_index(drop=True)


def f6_plan(nm: pd.DataFrame, start: pd.Timestamp | None = None, end: pd.Timestamp | None = None) -> pd.DataFrame:
    """Every (name, weekend) of the fold: the closure starts at or after its start, book (A)'s exit bar closes before its end, the name
    trading a day before the closure (`cells_plan`). No price."""
    if start is None or end is None:
        start, end = _f6_span()
    p = cells_plan(nm, end=end)
    return p[(p.close >= start) & (p.reopen + EXIT_A + BAR <= end)].reset_index(drop=True)


def f6_fetch(nm: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp) -> dict:
    """Validity (3): the names' 5m bars (monthly files from the month the first betas reach back to, the last month by daily files to the
    fold's last day) and their funding months → RAW, this line's own root. A failed or corrupt file is exit 2 — nothing is read yet."""
    from . import archive
    last = (end - pd.Timedelta(days=1)).date()
    months = [m for m in archive.months_between((start - pd.Timedelta(days=45)).date(), last) if m < f"{last:%Y-%m}"]
    fmonths = archive.months_between(start.date(), last)
    per, tot = {}, {}
    for r in nm.itertuples():
        a = archive.fetch_monthly("klines", r.symbol, sub="5m", months=months, root=RAW)
        b = archive.fetch_daily("klines", r.symbol, last.replace(day=1), last, sub="5m", root=RAW)
        f = archive.fetch_monthly("fundingRate", r.symbol, months=fmonths, root=RAW)
        per[r.symbol] = {"months": a, "days": b, "funding": f}
        for x in (a, b, f):
            for k, v in x.items():
                tot[k] = tot.get(k, 0) + v
        print(f"{r.symbol:14s} months {a} | days {b} | funding {f}", flush=True)
    rep = {"months": [months[0], months[-1]], "days": [str(last.replace(day=1)), str(last)], "funding_months": [fmonths[0], fmonths[-1]], "totals": tot, "per_name": per}
    print("fetch totals", tot, flush=True)
    if tot.get("err", 0) or tot.get("bad", 0):
        raise SystemExit(2)
    return rep


def _ok_zips(folder: Path, pattern: str) -> list[Path]:
    return [f for f in sorted(folder.glob(pattern)) if f.with_suffix(".zip.ok").exists()]


def _load_f6(symbols: list[str], end: pd.Timestamp, root: Path | None = None) -> pd.DataFrame:
    """The names' 5m bars from this line's own root, a bar once, nothing at or after `end`."""
    from . import data
    root = RAW if root is None else root
    parts = []
    for s in symbols:
        p, n = data.kline_part(s, [s], files=_ok_zips(root / "klines" / s, f"{s}-5m-*.zip"))
        if n:
            parts.append(p.assign(symbol=s))
    if not parts:
        raise SystemExit(f"{REG110} VOID: no 5m bar of any name under {root / 'klines'}")
    p = pd.concat(parts, ignore_index=True)
    p = p[p.open_time < end].sort_values(["symbol", "open_time"]).reset_index(drop=True)
    assert p.open_time.max() < end
    return p[["symbol", "open_time", "high", "low", "close", "volume", "quote_volume"]]


def _load_f6_funding(symbols: list[str], end: pd.Timestamp, root: Path | None = None) -> pd.DataFrame:
    root = RAW if root is None else root
    parts = []
    for s in symbols:
        for f in _ok_zips(root / "fundingRate" / s, "*.zip"):
            d = pd.read_csv(f)
            parts.append(pd.DataFrame({"symbol": s, "ts": pd.to_datetime(d["calc_time"], unit="ms", utc=True).dt.round("s"), "rate": d["last_funding_rate"].astype(float)}))
    if not parts:
        return pd.DataFrame({"symbol": pd.Series(dtype=str), "ts": pd.Series(dtype="datetime64[ns, UTC]"), "rate": pd.Series(dtype=float)})
    out = pd.concat(parts, ignore_index=True)
    return out[out.ts < end].drop_duplicates(["symbol", "ts"], keep="last").sort_values(["symbol", "ts"]).reset_index(drop=True)


# ---------------------------------------------------------------------------------------------------------------- the recorder's quotes
def quote_windows(plan: pd.DataFrame, recorder_from: date = RECORDER_FROM) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    """Per recorder weekend: half an hour before the entry bar … five minutes after exit (A)'s bar, and exit (B)'s bar."""
    out = []
    for w in plan.drop_duplicates("saturday").itertuples():
        if w.saturday >= recorder_from:
            tb = exit_b(w.reopen)
            out += [(w.reopen - LEAD - pd.Timedelta(minutes=30), w.reopen + EXIT_A + 2 * BAR), (tb, tb + BAR)]
    return out


def load_quotes(symbols: list[str], windows: list, root: Path | None = None) -> tuple[dict, dict]:
    """The recorder's rows of these names with `poll_ms` inside a window: name → frame indexed by the poll's time (bid, ask, their sizes,
    mid, the half-spread in bps of mid, each side's touch in USDT). Rows with a non-positive or crossed touch are dropped. A day file that
    is absent, or ends in a broken gzip member, is named in the second value — its bars take the proxy."""
    import gzip
    import zlib
    root = QUOTES if root is None else root
    want = set(symbols)
    W = sorted((int(a.value // 10**6), int(b.value // 10**6)) for a, b in windows)
    days = sorted({d for a, b in windows for d in pd.date_range(a.floor("D"), (b - pd.Timedelta(milliseconds=1)).floor("D"), freq="D")})
    rows, info = [], {"day_files": 0, "missing_files": [], "broken_files": [], "rows": 0}
    for d in days:
        p = root / f"quotes_{d:%Y%m%d}.csv.gz"
        if not p.exists():
            info["missing_files"].append(p.name)
            continue
        info["day_files"] += 1
        lo = int(d.value // 10**6)
        w = [(a, b) for a, b in W if a < lo + 86_400_000 and b > lo]
        stop = max(b for _, b in w)
        try:
            with gzip.open(p, "rt") as f:
                for ln in f:
                    x = ln.rstrip("\n").split(",")
                    if len(x) != 7 or x[1] not in want:
                        continue
                    try:
                        t = int(x[0])
                        if t >= stop:                              # the file is written in the polls' order
                            break
                        if any(a <= t < b for a, b in w):
                            rows.append((t, x[1], float(x[2]), float(x[3]), float(x[4]), float(x[5])))
                    except ValueError:
                        continue
        except (EOFError, OSError, zlib.error) as e:
            info["broken_files"].append(f"{p.name}: {e!r}"[:160])
    q = pd.DataFrame(rows, columns=["poll_ms", "symbol", "bid", "bid_qty", "ask", "ask_qty"])
    q = q[(q.bid > 0) & (q.ask > 0) & (q.ask >= q.bid)].copy()
    info["rows"] = int(len(q))
    q["poll"] = pd.to_datetime(q.poll_ms, unit="ms", utc=True)
    q["mid"] = (q.ask + q.bid) / 2
    q["half"] = (q.ask - q.bid) / 2 / q.mid * 1e4
    q["bid_usd"], q["ask_usd"] = q.bid * q.bid_qty, q.ask * q.ask_qty
    return {k: g.set_index("poll").sort_index()[["mid", "half", "bid_usd", "ask_usd"]] for k, g in q.groupby("symbol")}, info


def quote_bar(Q: dict, s: str, t: pd.Timestamp) -> dict | None:
    """The name's quotes polled inside the 5m bar that opens at t: the median half-spread and each side's median touch; None without one."""
    q = Q.get(s)
    if q is None:
        return None
    i, j = q.index.searchsorted(t, side="left"), q.index.searchsorted(t + BAR, side="left")
    if j <= i:
        return None
    w = q.iloc[i:j]
    return {"half": float(w.half.median()), "bid_usd": float(w.bid_usd.median()), "ask_usd": float(w.ask_usd.median()), "n": int(j - i)}


def quote_mid(Q: dict, s: str, t: pd.Timestamp, since: pd.Timestamp | None = None) -> float:
    """The mid of the name's last recorded quote polled at or before t (a row is written when the quote changes, so the last one stands)
    and not before `since` — the weekend's own window: a quote of another weekend is not this one's."""
    q = Q.get(s)
    if q is None:
        return np.nan
    i = q.index.searchsorted(t, side="right") - 1
    if i < 0 or (since is not None and q.index[i] < since):
        return np.nan
    return float(q.mid.iloc[i])


# ---------------------------------------------------------------------------------------------------------------- the pricing and the bar
def price110(c: pd.DataFrame, legs: pd.DataFrame, funding: pd.DataFrame, Q: dict, recorder_from: date = RECORDER_FROM) -> pd.DataFrame:
    """R110's Pricing line on R109's `price`. `legs{b}_proxy` = R109's two legs, untouched. Per bar (e = entry, A, B = the exits): `half_*`
    the quoted half-spread (NaN: none), `leg_*` = the quoted half-spread + the proxy's impact, or the proxy's whole leg where there is no
    quote. `legs110{b}` the two legs, `hedge{b}` the cell's hedge, `legs{b}` = what `book` reads (see the section's head)."""
    imp = f"imp_{NOTIONAL}"
    L = legs.set_index(["symbol", "day"])[["leg", imp]]
    med = legs.groupby("symbol")[["leg", imp]].median()
    c = price(c.reset_index(drop=True), legs, funding).rename(columns={"legsA": "legsA_proxy", "legsB": "legsB_proxy"})
    rec = [s >= recorder_from for s in c.saturday]
    for k, t in (("e", c.t1), ("A", c.ta), ("B", c.tb)):
        qb = [quote_bar(Q, s, x) if r else None for s, x, r in zip(c.symbol, t, rec)]
        for col in ("half", "bid_usd", "ask_usd"):
            c[f"{col}_{k}"] = [q[col] if q else np.nan for q in qb]
        pl, pi = [], []
        for s, x in zip(c.symbol, t + BAR):
            key = (s, x.normalize())
            if key in L.index:
                pl.append(float(L.at[key, "leg"])); pi.append(float(L.at[key, imp]))
            else:                                                  # `price`'s own fallback: the name's median row
                pl.append(float(med["leg"].get(s, np.nan))); pi.append(float(med[imp].get(s, np.nan)))
        c[f"leg_{k}"] = np.where(c[f"half_{k}"].notna(), c[f"half_{k}"] + np.asarray(pi), np.asarray(pl))
    beta, he = c.beta.abs().to_numpy(), c.half_e.to_numpy()
    for b in ("A", "B"):
        hx, h = c[f"half_{b}"].to_numpy(), np.full(len(c), HEDGE_BPS)
        for i in c.groupby("saturday").indices.values():
            for j, row in enumerate(i):
                o = np.concatenate([np.delete(he[i], j), np.delete(hx[i], j)])
                o = o[np.isfinite(o)]
                if len(o):
                    h[row] = 2 * beta[row] * o.mean()
        c[f"legs110{b}"], c[f"hedge{b}"] = c.leg_e + c[f"leg_{b}"], h
        c[f"legs{b}"] = c[f"legs110{b}"] + h - HEDGE_BPS
        c[f"qlegs{b}"] = c.half_e.notna().astype(int) + c[f"half_{b}"].notna().astype(int)
    return c


def cells110(plan: pd.DataFrame, perp: pd.DataFrame, cal: pd.DataFrame, legs: pd.DataFrame, funding: pd.DataFrame, Q: dict | None = None,
             recorder_from: date = RECORDER_FROM) -> pd.DataFrame:
    """The session's ONE path from bars to priced cells with their sides — run on R109's sample first (validity (1)), then on F6."""
    c = build_cells(plan, perp, cal)
    if c.empty:
        return c
    c = price110(c, legs, funding, Q or {}, recorder_from)
    c["side"] = sides(c.x.to_numpy(), c.saturday.to_numpy())
    return c


def verdict110(s: dict) -> str:
    """R110's Bar line: one book, its own bar."""
    if s["M_net"] > 0 and s["t_w"] >= T110 and s["p_net"] <= P110:
        return "CONFIRMED"
    if s["t_w_gross"] >= T110 and s["p_gross"] <= P110 and s["M_net"] <= 0:
        return "UNDER THE COST"
    return "NOT CONFIRMED"


def gate110(c: pd.DataFrame, order: list, draws: int | None = None) -> dict:
    """R109's statistic (`stats`: the MDE first, from the shuffles alone) on book (A), read against R110's bar."""
    s = stats(c, "A", order, draws=DRAWS if draws is None else draws)
    s.pop("verdict", None)                                         # R109's bar is not this block's
    k = book(c, "A", sides(c.x.to_numpy(), c.saturday.to_numpy()))
    gm, gse, _ = _tw(k["gross"], k["week"])
    s["t_w_gross"] = gm / gse if gse and gse > 0 else np.nan
    s["verdict"] = verdict110(s)
    return s


# ---------------------------------------------------------------------------------------------------------------- the two validity checks
def r109_rerun() -> tuple[dict, pd.DataFrame]:
    """Validity (1), before any F6 bar: `cells110` — the path F6 is read with — on R109's own sample (F5's names, the bars before END, no
    quote) must return `read.json`'s gross mean of book (A) to 1e-6. Printed beside, not a condition: the net mean (the pricing reduces
    to R109's where there is no quote). A mismatch voids R110 alone."""
    import hashlib
    p = R109 / "read.json"
    md5 = hashlib.md5(p.read_bytes()).hexdigest() if p.exists() else None
    if md5 != R109_READ_MD5:
        raise SystemExit(f"{REG110} VOID (validity (1)): {p} is {md5}, R109's read is {R109_READ_MD5}")
    want = json.loads(p.read_text())["books"]["A"]
    nm = names()
    eq = list(nm.symbol[nm.utype == "EQUITY"])
    plan = cells_plan(nm)
    plan = plan[(plan.utype == "EQUITY") & (plan["mode"] == "orderbook")]
    pe = _load_perp(eq)
    fund = pd.read_parquet(FUNDING, columns=["symbol", "ts", "rate"])
    fund = fund[fund.symbol.astype(str).isin(eq) & (fund.ts < END)].assign(symbol=lambda d: d.symbol.astype(str))
    c = cells110(plan, pe, closures("EQUITY", date(2025, 12, 1), END.date()), cost_rows(pe), fund)
    k = book(c, "A", c.side.to_numpy())
    rep = {"read_json_md5": md5, "cells": int(len(c)), "positions": int(k["on"].sum()), "weekends": int(c.saturday.nunique()), "M_gross": float(k["gross"].mean()),
           "M_gross_read": float(want["M_gross"]), "M_net": float(k["net"].mean()), "M_net_read": float(want["M_net"])}
    rep["pass"] = bool(abs(rep["M_gross"] - rep["M_gross_read"]) <= 1e-6 and abs(rep["M_gross_read"] - R109_GROSS_A) < 1e-3)
    print(f"validity (1): the session's path on R109's sample — book (A) gross {rep['M_gross']:+.6f} against the read's {rep['M_gross_read']:+.6f} on {rep['positions']} positions, "
          f"{rep['weekends']} weekends ({rep['cells']} cells); beside: net {rep['M_net']:+.4f} against {rep['M_net_read']:+.4f} — {'PASS' if rep['pass'] else 'FAIL'}", flush=True)
    if not rep["pass"]:
        raise SystemExit(f"{REG110} VOID (validity (1)): the session code does not reproduce R109's gross mean — nothing of F6 was fetched or read")
    return rep, c


def faq_fetch() -> str | None:
    """The FAQ as the exchange answers now, by DK1's own fetcher (`scripts/dk1_rules.py`; the work VM — binance.com does not answer from the
    laptop): the raw answer and its text are saved beside 2026-12-04's under RULES."""
    import runpy
    return runpy.run_path(str(HERE.parent / "scripts" / "dk1_rules.py"), run_name="dk1_rules")["article"](FAQ_CODE, "faq_tradfi")


def _norm(text: str) -> list[str]:
    return [" ".join(ln.split()) for ln in text.splitlines() if ln.strip()]


def faq_diff(old: str, new: str) -> dict:
    """The two texts line by line (blank lines and runs of spaces aside). `watched`: the changed lines that speak of the index, the band or
    the closed hours — a pointer for the reader, who judges the whole diff."""
    import difflib
    a, b = _norm(old), _norm(new)
    if a == b:
        return {"changed": False, "changed_lines": 0, "watched_lines": 0, "diff": ""}
    d = list(difflib.unified_diff(a, b, "the FAQ of 2026-12-04", "the FAQ at the session", n=1, lineterm=""))
    ch = [ln for ln in d if ln[:1] in "+-" and ln[:3] not in ("+++", "---")]
    hit = lambda ln: any(w in ln.lower() for w in FAQ_WATCH)       # noqa: E731
    return {"changed": True, "changed_lines": len(ch), "watched_lines": sum(map(hit, ch)), "diff": "\n".join(("» " if ln in ch and hit(ln) else "  ") + ln for ln in d)}


def faq_check(word: str | None = None, fetch=None) -> dict:
    """Validity (2). The text unchanged since 2026-12-04 → every weekend is read. Changed, or not fetched: the diff is printed and the run
    STOPS (exit 3) until a person's word is given in FT2_R110_FAQ — `none`, or the Saturday from which the weekends are described only.
    Returns the record with `cut` (a date or None)."""
    import hashlib
    import os
    word = (os.environ.get("FT2_R110_FAQ", "") if word is None else word).strip()
    rec = {"word": word or None, "old_file": str(FAQ_1204), "old_md5": None, "changed": None, "cut": None}
    old = FAQ_1204.read_text() if FAQ_1204.exists() else None
    if old is not None:
        rec["old_md5"] = hashlib.md5(FAQ_1204.read_bytes()).hexdigest()
        rec["old_md5_as_recorded"] = rec["old_md5"].startswith(FAQ_1204_MD5)
    try:
        new = (faq_fetch if fetch is None else fetch)()
    except Exception as e:                                         # noqa: BLE001
        new, rec["fetch_error"] = None, repr(e)[:300]
    if old is not None and rec["old_md5_as_recorded"] and new:
        rec.update(faq_diff(old, new))
        rec["new_md5"] = hashlib.md5(new.encode()).hexdigest()
        if rec["changed"]:
            R110.mkdir(parents=True, exist_ok=True)
            (R110 / "faq_diff.txt").write_text(rec.pop("diff"))
            print(f"validity (2): the FAQ's text CHANGED since 2026-12-04 — {rec['changed_lines']} lines, {rec['watched_lines']} of them on the index / the band / the closed hours (»):\n"
                  + (R110 / "faq_diff.txt").read_text(), flush=True)
        else:
            rec.pop("diff")
    if word:
        rec["cut"] = None if word.lower() == "none" else date.fromisoformat(word)
        rec["basis"] = "a person's word in FT2_R110_FAQ"
    elif rec["changed"] is False:
        rec["basis"] = "the text is 2026-12-04's"
    else:
        why = "the text changed" if rec["changed"] else f"no comparison was possible (the 2026-12-04 file as recorded: {rec.get('old_md5_as_recorded')}; fetch: {rec.get('fetch_error', 'empty' if not new else 'ok')})"
        print(f"{REG110} STOPPED before any F6 bar of these names is fetched — validity (2): {why}. Nothing is spent. Read the diff (R110's Validity line: a dated change of the "
              f"equities' closed-hours index or band inside F6), then relaunch with FT2_R110_FAQ=none or FT2_R110_FAQ=YYYY-MM-DD (the first Saturday described only).", flush=True)
        raise SystemExit(3)
    print(f"validity (2): {rec['basis']}; the weekends from {rec['cut']} are described only" if rec["cut"] else f"validity (2): {rec['basis']}; every weekend is read", flush=True)
    return rec


# ---------------------------------------------------------------------------------------------------------------- the described rows
def _mrow(c: pd.DataFrame, b: str = "A") -> dict:
    on = c.side.to_numpy() != 0
    if not on.any():
        return {"cells": int(len(c)), "positions": 0}
    k = book(c, b, c.side.to_numpy())
    m, se, nw = _tw(k["net"], k["week"])
    return {"cells": int(len(c)), "positions": int(on.sum()), "weekends": nw, "M_gross": round(float(k["gross"].mean()), 1), "M_fee": round(float(k["fee"].mean()), 1),
            "M_net": round(float(k["net"].mean()), 1), "t_w": round(m / se, 2) if se and se > 0 else None}


def described110(c: pd.DataFrame, Q: dict, c109: pd.DataFrame | None = None, cut: date | None = None, recorder_from: date = RECORDER_FROM) -> dict:
    """R110's Described line — no gate. `c`: every entered cell of F6 with its side."""
    d = {}
    sat = c.saturday.to_numpy()
    rec = np.array([s >= recorder_from for s in sat])
    sub = lambda m: c[m].reset_index(drop=True)                    # noqa: E731
    d["recorder_weekends"], d["weekends_before_the_recorder"] = _mrow(sub(rec)), _mrow(sub(~rec))
    d["proxy_cost_throughout"] = _mrow(c.assign(legsA=c.legsA_proxy))
    d["holiday_weekends"], d["plain_weekends"] = _mrow(sub(c.holiday.to_numpy())), _mrow(sub(~c.holiday.to_numpy()))
    if cut is not None:
        d["weekends_from_the_rule_change"] = _mrow(sub(np.array([s >= cut for s in sat])))
    p = c[c.side != 0].reset_index(drop=True)
    s = p.side.to_numpy()
    # the book without the hedge: k long, k short, each name's own move and its own two legs
    gu = s * p.rA.to_numpy()
    nu = gu - 2 * FEE_BPS - p.legs110A.to_numpy() - s * p.fundA.to_numpy()
    m, se, _ = _tw(nu, p.saturday.to_numpy())
    d["without_the_hedge"] = {"positions": int(len(p)), "M_gross": round(float(gu.mean()), 1), "M_net": round(float(nu.mean()), 1), "t_w": round(m / se, 2) if se and se > 0 else None}
    # the legs: priced from a quote or from the proxy; the touch on the side the leg crosses (a SELL hits the bid, a BUY lifts the ask)
    pr = p[np.array([x >= recorder_from for x in p.saturday])]
    sr = pr.side.to_numpy()
    touch = np.concatenate([np.where(sr < 0, pr.bid_usd_e, pr.ask_usd_e), np.where(sr < 0, pr.ask_usd_A, pr.bid_usd_A)])
    have = np.isfinite(touch)
    d["legs"] = {"legs": int(2 * len(p)), "on_recorder_weekends": int(2 * len(pr)), "priced_from_a_quote": int(have.sum()),
                 "half_spread_bps_median_quoted": round(float(np.nanmedian(np.concatenate([pr.half_e, pr.half_A]))), 2) if have.any() else None,
                 "touch_under_notional_share": round(float((touch[have] < NOTIONAL).mean()), 3) if have.any() else None,
                 "hedge_bps_median_recorder": round(float(pr.hedgeA.median()), 2) if len(pr) else None}
    # where the gross is made, from the recorder's mid-quotes: entry bar's close → the reopening − 1 min → + 1 min → the exit bar's close
    cr = c[rec].reset_index(drop=True)
    if len(cr):
        reopen = cr.ta - EXIT_A
        T = [cr.t1 + BAR, reopen - pd.Timedelta(minutes=1), reopen + pd.Timedelta(minutes=1), cr.ta + BAR]
        M = np.array([[quote_mid(Q, s_, t, a) for s_, t, a in zip(cr.symbol, ts, cr.t1 - pd.Timedelta(minutes=30))] for ts in T])
        seg = np.diff(np.log(M), axis=0) * 1e4                     # 3 × cells
        ok = np.isfinite(seg).all(axis=0)
        H = np.full_like(seg, np.nan)
        for i in cr.groupby("saturday").indices.values():
            i = i[ok[i]]
            if len(i) > 1:
                for a in range(3):
                    v = seg[a, i]
                    H[a, i] = v - cr.beta.to_numpy()[i] * (v.sum() - v) / (len(i) - 1)
        onr = (cr.side.to_numpy() != 0) & np.isfinite(H).all(axis=0)
        if onr.any():
            g = cr.side.to_numpy()[onr] * H[:, onr]
            bars = cr.side.to_numpy()[onr] * cr.hA.to_numpy()[onr]
            d["where_the_gross_is_made"] = {"positions_with_mids": int(onr.sum()), "before_the_reopening_minute": round(float(g[0].mean()), 1),
                                            "within_a_minute_of_it": round(float(g[1].mean()), 1), "after": round(float(g[2].mean()), 1),
                                            "sum_from_mids": round(float(g.sum(axis=0).mean()), 1), "same_positions_from_the_bars": round(float(bars.mean()), 1)}
        else:
            d["where_the_gross_is_made"] = {"positions_with_mids": 0}
    d["book_B_exit"] = _mrow(c[c.legsB.notna()].reset_index(drop=True), "B")
    if c109 is not None and len(c109):
        ka, kb = book(c109, "A", c109.side.to_numpy()), book(c, "A", c.side.to_numpy())
        g, n, w = np.concatenate([ka["gross"], kb["gross"]]), np.concatenate([ka["net"], kb["net"]]), np.concatenate([ka["week"], kb["week"]])
        m, se, nw = _tw(n, w)
        d["pooled_with_R109"] = {"positions": int(len(g)), "weekends": nw, "M_gross": round(float(g.mean()), 1), "M_net": round(float(n.mean()), 1), "t_w": round(m / se, 2) if se and se > 0 else None}
    return d


# ---------------------------------------------------------------------------------------------------------------- the session's step
def confirm() -> None:
    """R110, ONCE, in R91's session after R106's read: the guards, the names and the count, validity (1) and (2), the fetch, the cells,
    the MDE, then M against the bar, the ledger's row, the described rows → output/tradfi/r110/."""
    import os
    from . import backtest as bt
    from . import f6
    commit = os.environ.get("FT2_COMMIT", "")
    if not commit:
        raise SystemExit(f"{REG110}: FT2_COMMIT is not set — launch from a clean tree with the commit's id (validity (0))")
    if (R110 / "read.json").exists():
        raise SystemExit(f"{REG110} is READ — {R110 / 'read.json'} exists; it is read once")
    f6._after("tradfi confirm")
    r = pd.read_csv(bt.READS) if bt.READS.exists() else pd.DataFrame(columns=["registration", "fold"])
    if (r["registration"] == REG110).any():
        raise SystemExit(f"{REG110} has its row in {bt.READS}: F6's weekends are read once")
    if not ((r["registration"] == "R106") & (r["fold"] == "F6")).any():
        raise SystemExit(f"{REG110} is read after R106: no (R106, F6) row in {bt.READS}")
    lists = f6.frozen()
    start, end = f6.START, f6.END
    nm = f6_names()
    if nm.empty:
        raise SystemExit(f"{REG110} VOID: no TRADIFI_PERPETUAL / EQUITY row in {f6.TYPES_CSV}")
    cal = closures("EQUITY", date(2025, 12, 1), end.date())
    fold_w = cal[(cal.close >= start) & (cal.reopen + EXIT_A + BAR <= end)]
    if len(fold_w) != WEEKENDS110 or set(fold_w.saturday[fold_w.holiday]) != HOLIDAY110:
        raise SystemExit(f"{REG110} VOID: the calendar gives {len(fold_w)} weekends in F6 (holiday {sorted(map(str, fold_w.saturday[fold_w.holiday]))}), registered {WEEKENDS110}")
    plan = f6_plan(nm, start, end)
    order = sorted(plan.saturday.unique())
    R110.mkdir(parents=True, exist_ok=True)
    print(f"{REG110}: commit {commit}; lists {lists}; {len(nm)} names ({', '.join(nm.symbol)}); cells planned {len(plan)} on {len(order)} weekends ({order[0]} … {order[-1]}) — "
          "printed before any bar of theirs is fetched", flush=True)
    v1, c109 = r109_rerun()                                        # validity (1): VOID (exit 2) before any F6 bar
    v2 = faq_check()                                               # validity (2): STOPS (exit 3) on a changed text without a person's word
    gate_w = [w for w in order if v2["cut"] is None or w < v2["cut"]]
    fetch = f6_fetch(nm, start, end)                               # validity (3): in the session only, after R106's row
    perp = _load_f6(list(nm.symbol), end)
    legs, fund = cost_rows(perp), _load_f6_funding(list(nm.symbol), end)
    Q, qinfo = load_quotes(list(nm.symbol), quote_windows(plan))
    print(f"  bars {len(perp)} rows of {perp.symbol.nunique()} names, {perp.open_time.min()} → {perp.open_time.max()}; funding rows {len(fund)} of {fund.symbol.nunique()} names; "
          f"quotes: {json.dumps(qinfo)} on {len(Q)} names", flush=True)
    c = cells110(plan, perp, cal, legs, fund, Q)
    if c.empty or not (c.side != 0).any():
        raise SystemExit(f"{REG110} VOID: no weekend with {MIN_N} entered cells")
    if c.legsA.isna().any():
        raise SystemExit(f"{REG110} VOID: {int(c.legsA.isna().sum())} cells without a cost row")
    c, fund, v5 = fund_count110(c, plan, perp, cal, legs, fund, Q, gate_w, start, end)        # validity (5) (the AMENDMENT of 2026-12-22): STOPS (exit 3) before M on a hole that stays
    c.to_parquet(R110 / "cells.parquet", index=False)
    n_w = c.groupby("saturday").size()
    print(f"  ENTER {len(c)} cells ({c.symbol.nunique()} names, {c.saturday.nunique()} weekends; per weekend {n_w.min()} … {n_w.max()}); beta median {c.beta.median():.2f}; a leg's proxy "
          f"half-spread + impact at {NOTIONAL:,}: median {legs.leg.median():.1f} bps; legs with a quote: {int(c.qlegsA.sum())} of {2 * len(c)}; gate weekends {len(gate_w)} of {len(order)}", flush=True)
    g = c[c.saturday.isin(gate_w)].reset_index(drop=True)
    if len(gate_w) < MIN_GATE_WEEKENDS or not (g.side != 0).any():
        res, line = None, "NOT READ"
        print(f"the gate is NOT READ: {len(gate_w)} weekends before the rule change (under {MIN_GATE_WEEKENDS})", flush=True)
    else:
        print("the MDE, before M:", flush=True)
        res = gate110(g, gate_w)
        line = res["verdict"]
        print(f"  book A — **{line}**: net of all {res['M_net']:+.1f} bps a position (net of fee {res['M_fee']:+.1f}, gross {res['M_gross']:+.1f}) on {res['positions']} positions, "
              f"{res['weekends']} weekends; t_w {res['t_w']:+.2f} (se {res['se_w']:.1f}; gross t_w {res['t_w_gross']:+.2f}); shuffle: net u {res['u_net']:+.2f} p {res['p_net']:.4f}, "
              f"gross u {res['u_gross']:+.2f} p {res['p_gross']:.4f}; halves gross {res['half1_gross']:+.1f} / {res['half2_gross']:+.1f}", flush=True)
    now = f"{pd.Timestamp.now('UTC'):%Y-%m-%d %H:%M} UTC"
    bt.READS.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"read_at": [now], "registration": REG110, "fold": FOLD110, "strategy": "tradfi_weekend_fade_A",
                  "params": json.dumps({"lead_h": LEAD.total_seconds() / 3600, "fifth": FIFTH, "min_n": MIN_N, "verdict": line, "commit": commit})}).to_csv(
        bt.READS, mode="a", header=not bt.READS.exists(), index=False)
    rec = {"registration": REG110, "read_at": now, "commit": commit, "verdict": line, "book_A": res, "lists_md5": lists, "names": list(nm.symbol), "cells_planned": int(len(plan)),
           "cells_entered": int(len(c)), "weekends": [str(w) for w in order], "gate_weekends": [str(w) for w in gate_w], "validity_1": v1, "validity_2": v2, "validity_5": v5,
           "fetch": {k: v for k, v in fetch.items() if k != "per_name"}, "quotes": qinfo, "leg_bps_median_proxy": float(legs.leg.median())}
    (R110 / "read.json").write_text(json.dumps(rec, indent=1, default=str))        # the gate's record first: a failure below cannot lose it
    try:
        rec["described"] = described110(c, Q, c109, v2["cut"])
    except Exception as e:                                         # noqa: BLE001 — the described rows carry no gate
        rec["described_error"] = repr(e)[:400]
    (R110 / "read.json").write_text(json.dumps(rec, indent=1, default=str))
    print(f"\n{REG110} READ — **{line}**; the ledger's row ({REG110}, {FOLD110}) is written")
    print("described (no gate):", json.dumps(rec.get("described", rec.get("described_error")), indent=1, default=str))


ACTIONS["confirm"] = confirm


# ================================================================================================ R120 — the Korean pair's weeknights (PLAN §8, registered 2026-12-22)
# `ft2 tradfi kread`: ONCE. Everything above this line is as at R110's code and is not edited. The feature is the label-free count's
# (`scripts/ea1_night_audit.py`, commit 43ae812), line for line — validity (1) holds it to that file's numbers. New here: the nightly
# calendar, the labels (the entry bar → the exit bar, read only in `kcells`), the book with a REAL hedge leg in EWYUSDT, the permutation of
# x across the nights WITHIN each name.
#   - Validity (3) is a person's reading of Seoul's holiday list: FT2_R120_HOLIDAYS must be set — "none", or ISO dates (comma-separated) of
#     Seoul market holidays in 2026-06-04 … 09-13 beyond `KR_HOLIDAYS` and 2026-07-17. A night whose close or reopening falls on one is
#     dropped and NAMED before M.
#   - The fund's leg has |beta| × the name's notional: its fee, its half-spread + impact and its funding are scaled by |beta|.
REG120 = "R120"
R120 = OUT / "r120"
KR_PAIR, KR_FUND = ("SAMSUNGUSDT", "SKHYNIXUSDT"), "EWYUSDT"
KR_EXTRA_HOLIDAYS = {date(2026, 7, 17)}            # Constitution Day: listed as a public day off, not verified — its eve is out by the registration
K_FIRST, K_LAST = date(2026, 6, 4), date(2026, 9, 13)
K_BETA_SPAN, K_BETA_MIN = pd.Timedelta(days=28), 100
K_THRESH, K_FEE, K_P_BAR, K_SEED = 100.0, 5.0, 0.05, 120
EA1_CELLS, EA1_CELLS_MD5 = OUT / "ea1_night_cells.parquet", "82fefa299f8850e7901b152d134f4609"
PLAN_MD = Path("docs/PLAN.md")


def knights(extra: set | frozenset = frozenset()) -> pd.DataFrame:
    """The weeknight closures: Seoul trading day d (Mon–Thu) 15:20 → d + 1 09:00 Seoul, both days trading days; `extra` = further holidays
    (validity (3)). Columns day, t0, reopen, t1 (UTC)."""
    hol = KR_HOLIDAYS | KR_EXTRA_HOLIDAYS | set(extra)
    rows, d = [], K_FIRST
    while d + timedelta(days=1) <= K_LAST:
        n = d + timedelta(days=1)
        if d.weekday() < 4 and d not in hol and n not in hol:
            t0, ro = _utc(d, time(15, 20), SEOUL), _utc(n, time(9), SEOUL)
            rows.append({"day": d, "t0": t0, "reopen": ro, "t1": ro - LEAD})
        d = n
    return pd.DataFrame(rows)


def kcells(plan: pd.DataFrame, perp: pd.DataFrame, cal: pd.DataFrame, pair=KR_PAIR, fund: str = KR_FUND) -> pd.DataFrame:
    """Per (name, night) that ENTERS: m, f (the name's and the fund's log move T0 → T1, bps), beta, x = m − beta·f — each from bars cut at
    T1, exactly as the count took them — and the LABELS, read only here: r, rf = the name's and the fund's log move from the close of the
    bar that opens at T1 to the close of the bar that opens at the reopening + EXIT_A; h = r − beta·rf."""
    hr = hourly(perp)
    hr_open = hr[open_hours(hr.index, cal)]
    P = {k: g.set_index("open_time").sort_index() for k, g in perp.groupby("symbol")}
    rows = []
    for n in plan.itertuples():
        fp = P[fund][P[fund].index < n.t1]
        f = np.log(_at(fp.close, n.t1) / _at(fp.close, n.t0)) * 1e4
        tx = n.reopen + EXIT_A
        fe, fa = _bar_close(P[fund].close, n.t1), _bar_close(P[fund].close, tx)
        for s in pair:
            p = P[s][P[s].index < n.t1]                              # the cut: no bar that ends after T1
            m = np.log(_at(p.close, n.t1) / _at(p.close, n.t0)) * 1e4
            w = hr_open[(hr_open.index > n.t0 - K_BETA_SPAN) & (hr_open.index <= n.t0)][[s, fund]].dropna()
            beta = float(np.clip(np.cov(w[fund], w[s], bias=True)[0, 1] / w[fund].var(), -BETA_CLIP, BETA_CLIP)) if len(w) >= K_BETA_MIN and w[fund].var() > 0 else np.nan
            pe, pa = _bar_close(P[s].close, n.t1), _bar_close(P[s].close, tx)
            row = {"symbol": s, "day": n.day, "t0": n.t0, "t1": n.t1, "tx": tx, "m": m, "f": f, "beta": beta, "x": m - beta * f,
                   "r": np.log(pa / pe) * 1e4, "rf": np.log(fa / fe) * 1e4}
            if all(np.isfinite(row[k]) for k in ("m", "f", "beta", "x", "r", "rf")):
                rows.append(row)
    c = pd.DataFrame(rows)
    if len(c):
        c["h"] = c.r - c.beta * c.rf
    return c


def ksides(x: np.ndarray, thresh: float = K_THRESH) -> np.ndarray:
    """The rule: −1 (SELL the name) where x ≥ thresh, +1 (BUY) where x ≤ −thresh, else 0."""
    return np.where(np.abs(x) >= thresh, -np.sign(x), 0.0)


def kprice(c: pd.DataFrame, legs: pd.DataFrame, funding: pd.DataFrame, fund: str = KR_FUND) -> pd.DataFrame:
    """Per cell: `legs_n`, `legs_f` = the half-spread + impact of the entry's and the exit's UTC day summed, for the name and for the fund
    (NaN where a day has no row — validity (4)); `fund_n`, `fund_f` = the funding settled in (entry, exit], bps of a LONG's cost;
    `nset_n`, `nset_f` = the settlements counted."""
    L = legs.set_index(["symbol", "day"]).leg
    F = {k: g.set_index("ts").rate.sort_index() for k, g in funding.groupby("symbol")}
    c = c.copy()
    te, tz = c.t1 + pd.Timedelta(minutes=5), c.tx + pd.Timedelta(minutes=5)
    out = {k: [] for k in ("legs_n", "legs_f", "fund_n", "fund_f", "nset_n", "nset_f")}
    for s, a, z in zip(c.symbol, te, tz):
        for tag, name in (("n", s), ("f", fund)):
            out[f"legs_{tag}"].append(sum(L.get((name, t.normalize()), np.nan) for t in (a, z)))
            f = F.get(name)
            w = f[(f.index > a) & (f.index <= z)] if f is not None else pd.Series(dtype="float64")
            out[f"fund_{tag}"].append(float(w.sum()) * 1e4)
            out[f"nset_{tag}"].append(int(len(w)))
    for k, v in out.items():
        c[k] = v
    return c


def kbook(c: pd.DataFrame, s: np.ndarray, fee: float = K_FEE, hedged: bool = True) -> dict:
    """The positions' returns in bps of the name's notional. Hedged: gross = side × h; the fee 2 × fee × (1 + |beta|); the legs the name's
    + |beta| × the fund's; the funding side × (the name's − beta × the fund's). Unhedged: gross = side × r and the name's leg alone."""
    on = s != 0
    d, sd = c[on], s[on]
    b = d.beta.to_numpy() if hedged else np.zeros(int(on.sum()))
    gross = sd * (d.r.to_numpy() - b * d.rf.to_numpy())
    feec = 2 * fee * (1 + np.abs(b))
    net = gross - feec - d.legs_n.to_numpy() - np.abs(b) * d.legs_f.to_numpy() - sd * (d.fund_n.to_numpy() - b * d.fund_f.to_numpy())
    return {"on": on, "gross": gross, "fee": gross - feec, "net": net, "night": d.day.to_numpy()}


def kperm(c: pd.DataFrame, rng) -> np.ndarray:
    """x permuted across the nights WITHIN each name."""
    x, sym = c.x.to_numpy().copy(), c.symbol.to_numpy()
    for s in np.unique(sym):
        i = np.flatnonzero(sym == s)
        x[i] = x[rng.permutation(i)]
    return x


def kstats(c: pd.DataFrame, order: list, thresh: float = K_THRESH, fee: float = K_FEE, draws: int = DRAWS, seed: int = K_SEED, hedged: bool = True) -> dict:
    """The registered numbers. The MDE comes FIRST, from the permutations alone (the labels' spread; the real pairing of x is not used)."""
    rng = np.random.default_rng(seed)
    dg, dn, ds_ = np.full(draws, np.nan), np.full(draws, np.nan), np.full(draws, np.nan)
    for j in range(draws):
        d = kbook(c, ksides(kperm(c, rng), thresh), fee, hedged)
        if d["on"].any():
            dg[j], dn[j], ds_[j] = d["gross"].mean(), d["net"].mean(), _tw(d["net"], d["night"])[1]
    out = {"thresh": thresh, "fee": fee, "hedged": hedged, "draws": draws, "null_mean_gross": float(np.nanmean(dg)), "null_mean_net": float(np.nanmean(dn)),
           "null_sd_gross": float(np.nanstd(dg, ddof=1)), "null_sd_net": float(np.nanstd(dn, ddof=1)), "mde": 2.8 * float(np.nanmedian(ds_))}
    print(f"  |x| ≥ {thresh:g}: MDE (2.8 × the night standard error of the net mean, the median over {draws} permutations — no real pairing) = {out['mde']:.1f} bps a position; "
          f"the permutation's net mean {out['null_mean_net']:+.1f} (sd {out['null_sd_net']:.1f})", flush=True)
    k = kbook(c, ksides(c.x.to_numpy(), thresh), fee, hedged)
    nm_, nse, nn = _tw(k["net"], k["night"])
    half = {w: (0 if i < len(order) / 2 else 1) for i, w in enumerate(order)}
    hv = np.array([half[w] for w in k["night"]])
    out.update({"positions": int(k["on"].sum()), "nights": nn, "M_gross": float(k["gross"].mean()), "M_fee": float(k["fee"].mean()), "M_net": float(k["net"].mean()),
                "night_mean_net": nm_, "se_n": nse, "t_n": nm_ / nse if nse and nse > 0 else np.nan,
                "u_net": float((k["net"].mean() - np.nanmean(dn)) / np.nanstd(dn, ddof=1)), "p_net": float((dn >= k["net"].mean()).mean()),
                "u_gross": float((k["gross"].mean() - np.nanmean(dg)) / np.nanstd(dg, ddof=1)), "p_gross": float((dg >= k["gross"].mean()).mean()),
                "half1_gross": float(k["gross"][hv == 0].mean()) if (hv == 0).any() else np.nan,
                "half2_gross": float(k["gross"][hv == 1].mean()) if (hv == 1).any() else np.nan,
                "sells": int((ksides(c.x.to_numpy(), thresh) < 0).sum()), "buys": int((ksides(c.x.to_numpy(), thresh) > 0).sum())})
    out["verdict"] = kverdict(out)
    return out


def kverdict(s: dict) -> str:
    if s["M_net"] > 0 and s["p_net"] <= K_P_BAR and s["t_n"] >= T_BAR and s["half1_gross"] > 0 and s["half2_gross"] > 0:
        return "CLEARS"
    if s["p_gross"] <= K_P_BAR and s["M_net"] <= 0:
        return "UNDER THE BAR"
    return "NOT DETECTABLE"


def _krow(c: pd.DataFrame, s: np.ndarray, fee: float = K_FEE, hedged: bool = True) -> dict:
    if not (s != 0).any():
        return {"positions": 0}
    k = kbook(c, s, fee, hedged)
    nm_, nse, nn = _tw(k["net"], k["night"])
    return {"positions": int(k["on"].sum()), "nights": nn, "M_gross": round(float(k["gross"].mean()), 1), "M_net": round(float(k["net"].mean()), 1),
            "t_n": round(nm_ / nse, 2) if nse and nse > 0 else None}


def kdescribed(c: pd.DataFrame) -> dict:
    """The described rows, no gate — each the registration's own."""
    from scipy.stats import spearmanr
    x = c.x.to_numpy()
    s0 = ksides(x)
    d = {f"thresh_{int(t)}": _krow(c, ksides(x, t)) for t in (75.0, 150.0)}
    for s in sorted(c.symbol.unique()):
        m = (c.symbol == s).to_numpy()
        d[f"name_{s}"] = _krow(c[m].reset_index(drop=True), s0[m])
    raw = -np.sign(c.m.to_numpy())
    d["raw_move_faded_every_cell_unhedged"] = {"cells": int(len(c)), "M_gross": round(float((raw * c.r.to_numpy()).mean()), 1)}
    d["without_the_hedge_leg"] = _krow(c, s0, hedged=False)
    d["fee_4_a_side"] = _krow(c, s0, fee=4.0)
    d["every_cell_sold"] = _krow(c, -np.ones(len(c)))
    d["rank_corr_x_h_all_cells"] = round(float(spearmanr(c.x, c.h).statistic), 4)
    return d


def kread() -> None:
    """R120, ONCE: the guards, validity, the cells, the MDE, then the book and the described rows → output/tradfi/r120/."""
    import hashlib
    import os
    commit = os.environ.get("FT2_COMMIT", "")
    if not commit:
        raise SystemExit("R120: FT2_COMMIT is not set — launch from a clean tree with the commit's id (validity (0))")
    if "### R120 — REGISTERED" not in PLAN_MD.read_text(encoding="utf-8"):
        raise SystemExit("R120: docs/PLAN.md does not carry '### R120 — REGISTERED' — a DRAFT is not read")
    if (R120 / "read.json").exists():
        raise SystemExit("R120 is READ — output/tradfi/r120/read.json exists; it is read once")
    hol = os.environ.get("FT2_R120_HOLIDAYS", "")
    if not hol:
        raise SystemExit("R120: FT2_R120_HOLIDAYS is not set — validity (3): 'none', or the ISO dates of Seoul's further market holidays, comma-separated")
    extra = set() if hol == "none" else {date.fromisoformat(h.strip()) for h in hol.split(",")}
    md5 = hashlib.md5(EA1_CELLS.read_bytes()).hexdigest()
    if md5 != EA1_CELLS_MD5:
        raise SystemExit(f"R120 VOID: the count's cells file is {md5}, registered {EA1_CELLS_MD5}")
    R120.mkdir(parents=True, exist_ok=True)
    base, plan = knights(), knights(extra)
    dropped = sorted(set(base.day) - set(plan.day))
    perp = _load_perp(list(KR_PAIR) + [KR_FUND])                                   # validity (2): cut at END, asserted
    cal = closures("EQUITY", date(2026, 3, 1), date(2026, 9, 20))
    c = kcells(plan, perp, cal)
    a = pd.read_parquet(EA1_CELLS)
    j = c.merge(a[["symbol", "day", "m", "f", "beta", "x"]], on=["symbol", "day"], how="left", suffixes=("", "_a"))
    worst = float(max((j[k] - j[f"{k}_a"]).abs().max() for k in ("m", "f", "beta", "x")))
    if not (j.x_a.notna().all() and worst < 1e-9):
        raise SystemExit(f"R120 VOID: the feature differs from the count's (max {worst}; cells without a count row {int(j.x_a.isna().sum())})")
    order = sorted(c.day.unique())
    print(f"{REG120}: commit {commit}; nights planned {len(base)}, dropped by validity (3) {len(dropped)} {[str(d) for d in dropped]}; cells planned {2 * len(plan)}; "
          f"ENTER {len(c)} on {len(order)} nights; validity (1) PASS (max |Δ| {worst:.1e}), (2) PASS (last bar {perp.open_time.max()}), (3) holidays given: {hol}", flush=True)
    legs = cost_rows(perp)
    fund = pd.read_parquet(FUNDING, columns=["symbol", "ts", "rate"])
    fund = fund[fund.symbol.astype(str).isin(list(KR_PAIR) + [KR_FUND]) & (fund.ts < END)].assign(symbol=lambda d: d.symbol.astype(str))
    c = kprice(c, legs, fund)
    c["side"] = ksides(c.x.to_numpy())
    pos = c[c.side != 0]
    bad_cost = int(pos[["legs_n", "legs_f"]].isna().any(axis=1).sum())
    bad_fund = int(((pos.nset_n < 1) | (pos.nset_f < 1)).sum())
    print(f"  positions {len(pos)} on {pos.day.nunique()} nights (sells {int((pos.side < 0).sum())}, buys {int((pos.side > 0).sum())}); a leg's half-spread + impact at {NOTIONAL:,}: "
          f"the names' median {legs[legs.symbol.isin(KR_PAIR)].leg.median():.1f} bps, the fund's {legs[legs.symbol == KR_FUND].leg.median():.1f}; positions without a cost row {bad_cost}, "
          f"without a funding settlement on a leg {bad_fund}; beta median {pos.beta.median():.2f}", flush=True)
    if bad_cost or bad_fund:
        raise SystemExit("R120 VOID: validity (4) — a position without a cost row or a funding settlement on a leg")
    c.to_parquet(R120 / "cells.parquet", index=False)
    print("the MDE, before M:", flush=True)
    res = kstats(c, order)
    print(f"  **{res['verdict']}**: net of all {res['M_net']:+.1f} bps a position (net of fee {res['M_fee']:+.1f}, gross {res['M_gross']:+.1f}) on {res['positions']} positions, {res['nights']} nights; "
          f"t_n {res['t_n']:+.2f} (se {res['se_n']:.1f}); permutation: net u {res['u_net']:+.2f} p {res['p_net']:.4f}, gross u {res['u_gross']:+.2f} p {res['p_gross']:.4f}; "
          f"halves gross {res['half1_gross']:+.1f} / {res['half2_gross']:+.1f}", flush=True)
    rec = {"registration": REG120, "read_at": pd.Timestamp.now(tz="UTC").isoformat(timespec="seconds"), "commit": commit, "verdict": res["verdict"], "book": res,
           "nights_planned": int(len(base)), "nights_dropped": [str(d) for d in dropped], "holidays_given": hol, "cells_entered": int(len(c)), "nights": [str(d) for d in order],
           "ea1_cells_md5": md5, "leg_bps_median_names": float(legs[legs.symbol.isin(KR_PAIR)].leg.median()), "leg_bps_median_fund": float(legs[legs.symbol == KR_FUND].leg.median())}
    (R120 / "read.json").write_text(json.dumps(rec, indent=1, default=str))          # the gate's record first
    try:
        rec["described"] = kdescribed(c)
    except Exception as e:                                         # noqa: BLE001 — the described rows carry no gate
        rec["described_error"] = repr(e)[:400]
    (R120 / "read.json").write_text(json.dumps(rec, indent=1, default=str))
    print(f"\n{REG120} READ — **{res['verdict']}**")
    print("described (no gate):", json.dumps(rec.get("described", rec.get("described_error")), indent=1, default=str))


ACTIONS["kread"] = kread


# ================================================================================================ R121 — the Korean and Hong Kong weeknights on F6 (PLAN §8, registered 2026-12-22)
# `ft2 tradfi nread`: R109's book on F6's Korean and Hong Kong weeknights, in two steps — the exploration half E (T0 before 2026-12-22
# 00:00 UTC) first; the confirmation half C is loaded and read ONLY if E's line is CLEARS. In R91's session, after R110's read. Above this
# line two functions gained a parameter with R109's value as its default (`beta_window`: tz, holidays; `sides`: min_n) and KR_HOLIDAYS
# gained 2026-07-17; nothing else is edited. How the registration's lines are read where they leave a choice — written before any bar:
#   - Cells. The names: the KR_EQUITY / HK_EQUITY rows of the 2026-12-22 contract list (ft2/r121_contracts_20261222.csv, the rows of the
#     saved exchangeInfo file md5 d26aff04…) and of exchangeInfo as it answers in the session. A name listed after 2026-12-22 STOPS the
#     run (exit 3, nothing fetched) until a person has NAMED what is out: FT2_R121_NEW=none | SYM (a fund or a leveraged product: out) |
#     SYM=PRIMARY (a second contract on PRIMARY's stock: out on every night PRIMARY is a cell), comma-separated.
#   - The twin rule. A night's cells are built WITHOUT the second contracts first; a second contract comes back only on a night its
#     primary is not a cell, and then the primary is not among "the others" of that night's betas either.
#   - The home calendar. FT2_R121_HOLIDAYS_KR / _HK (validity (3): a person's reading of two stocks' own daily bar dates —
#     scripts/r121_days.py prints the two words): the market's weekday holidays 2026-08-01 … 2027-03-16, or "none". A night needs d and
#     d + 1 both trading days. The beta's hours are `beta_window`'s with the home zone and holidays and with the home market's weekend and
#     holiday closures (`n_closures`: every gap longer than a night) in the US weekends' place; the nights' own hours stay in.
#   - The hours are the registration's (the exchange's FAQ), fixed; a day the home exchange itself opens late is not modelled.
#   - Pricing. A leg = the quoted median half-spread of its bar + the proxy's impact (the day's row, else the name's median row — R110's
#     rule) where the recorder holds a quote; without a quote the proxy's row of the bar's UTC day, and NO fallback: validity (5) voids the
#     half on a position with neither. Funding: the settlements in (entry, exit]; the name's funding rows must reach both sides of the hold.
#   - The statistic clusters by the home day d (both markets' T0 fall on that UTC date); the shuffle is within a market's night.
#   - E's frame stops at the close of E's last exit bar (2026-12-22 02:35 UTC) — asserted before C's first T0. That day has no proxy row
#     in E's run: the last night's exit legs need the recorder's quotes of 2026-12-22 (check the file is there before the run).
#   - One ledger row, written with E's line. A second run goes on to C only if `e_read.json` says CLEARS and C is unread; else it refuses.
REG121 = "R121"
R121 = OUT / "r121"
RAW121 = Path("data/raw/external/binance_tradfi_asia")          # validity (4): these names' own root — never `candles_5m_archive`, never R110's
FOLD121 = "F6 — the Korean and Hong Kong stock perpetuals' weeknights"       # the ledger's row, as registered
SPLIT121 = pd.Timestamp("2026-12-22", tz="UTC")
MIN_N121, SEED121 = 5, 121
T_E121, T_C121, P121, MIN_DATES121 = 2.0, 1.645, 0.05, 25
NIGHTS121 = {"E": 54, "C": 47}                                   # the registration's count before holidays, each market
REC121_FROM = date(2026, 11, 17)                                 # the recorder's first day
LIST121, LIST121_MD5, LIST121_SRC_MD5 = HERE / "r121_contracts_20261222.csv", "ade1340308b627b61d15c006baec2fdf", "d26aff04f56a36f60a8db720d3c37423"
MARKETS121 = {"KR_EQUITY": ("KR", SEOUL, time(15, 20), time(9, 0)), "HK_EQUITY": ("HK", ZoneInfo("Asia/Hong_Kong"), time(16, 0), time(9, 30)),
              "TW_EQUITY": ("TW", ZoneInfo("Asia/Taipei"), time(13, 25), time(9, 0)), "CN_EQUITY": ("CN", ZoneInfo("Asia/Shanghai"), time(14, 57), time(9, 30))}
GATE121 = ("KR_EQUITY", "HK_EQUITY")                             # Taiwan and mainland China: described rows only
OUT121 = {"KODEX200USDT": "an index fund", "CSOPSKHYNIX2LUSDT": "a leveraged product", "CSOPSAMSUNG2LUSDT": "a leveraged product"}
TWINS121 = {"HK0700USDT": "TENCENTUSDT", "HK1810USDT": "XIAOMIUSDT"}       # the second contract → the one that stays
HOL121_SPAN = (date(2026, 8, 1), date(2027, 3, 16))


def _stop121(why: str) -> None:
    """A person's word is missing: exit 3 — not a void, nothing fetched, nothing spent; the step is relaunched with the word."""
    print(f"{REG121} STOPPED before any bar of these names is fetched — {why} Nothing is spent.", flush=True)
    raise SystemExit(3)


def n_holidays(env: dict | None = None) -> dict:
    """Validity (3): per market the weekday holidays a person read from two of its stocks' own daily bar dates — FT2_R121_HOLIDAYS_<KR|HK|
    TW|CN> = "none" or ISO dates, comma-separated, inside HOL121_SPAN. Korea's and Hong Kong's are needed (exit 3 without); Taiwan's and
    China's are optional (None: their described rows are not made)."""
    import os
    env = os.environ if env is None else env
    out = {}
    for ut, (code, *_) in MARKETS121.items():
        w = (env.get(f"FT2_R121_HOLIDAYS_{code}") or "").strip()
        if not w:
            if ut in GATE121:
                _stop121(f"validity (3): FT2_R121_HOLIDAYS_{code} is not set ('none', or the market's weekday holidays {HOL121_SPAN[0]} … {HOL121_SPAN[1]} as ISO dates; "
                         "scripts/r121_days.py prints the word from two stocks' own daily bar dates).")
            out[ut] = None
            continue
        days = set() if w.lower() == "none" else {date.fromisoformat(x.strip()) for x in w.split(",") if x.strip()}
        bad = sorted(d for d in days if d.weekday() >= 5 or not HOL121_SPAN[0] <= d <= HOL121_SPAN[1])
        if bad:
            raise SystemExit(f"{REG121}: FT2_R121_HOLIDAYS_{code} holds {[str(d) for d in bad]} — a weekend day or a day outside {HOL121_SPAN[0]} … {HOL121_SPAN[1]}")
        out[ut] = days | (KR_HOLIDAYS if ut == "KR_EQUITY" else set())
    return out


def _open_days(hol: set | frozenset, start: date, end: date) -> list[date]:
    return [d for d in (start + timedelta(days=i) for i in range((end - start).days + 1)) if d.weekday() < 5 and d not in hol]


def n_closures(utype: str, hol: set | frozenset, start: date, end: date) -> pd.DataFrame:
    """The home market's closures longer than a night: from the close of a trading day to the open of the next one whenever a weekend or
    a holiday lies between — `open_hours`' calendar for the betas."""
    _, tz, tc, to = MARKETS121[utype]
    days = _open_days(hol, start, end)
    return pd.DataFrame([{"close": _utc(a, tc, tz), "reopen": _utc(b, to, tz)} for a, b in zip(days, days[1:]) if (b - a).days > 1], columns=["close", "reopen"])


def n_nights(utype: str, hol: set | frozenset = frozenset(), start: pd.Timestamp | None = None, end: pd.Timestamp | None = None, split: pd.Timestamp = SPLIT121) -> pd.DataFrame:
    """The Fold line: a home trading day d, Monday … Thursday, with d + 1 a trading day — T0 = d's close, the open of d + 1, T1 = the
    open − LEAD, tx = the open + EXIT_A (the exit bar opens there). Half E: start ≤ T0 < split; half C: T0 ≥ split and the exit bar closed
    by `end`. No price."""
    if start is None or end is None:
        start, end = _f6_span()
    code, tz, tc, to = MARKETS121[utype]
    rows, d = [], (start - pd.Timedelta(days=1)).date()
    while d <= end.date():
        n = d + timedelta(days=1)
        if d.weekday() < 4 and d not in hol and n not in hol:
            t0, ro = _utc(d, tc, tz), _utc(n, to, tz)
            half = "E" if start <= t0 < split else ("C" if t0 >= split and ro + EXIT_A + BAR <= end else None)
            if half:
                rows.append({"utype": utype, "day": d, "t0": t0, "reopen": ro, "t1": ro - LEAD, "tx": ro + EXIT_A, "half": half, "grp": f"{code}|{d}"})
        d = n
    return pd.DataFrame(rows, columns=["utype", "day", "t0", "reopen", "t1", "tx", "half", "grp"])


def n_session_list() -> pd.DataFrame:
    """exchangeInfo as it answers in the session (the work VM): the stock-type contracts, saved beside the 2026-12-22 file."""
    import urllib.request
    with urllib.request.urlopen("https://fapi.binance.com/fapi/v1/exchangeInfo", timeout=60) as r:
        S = json.loads(r.read())["symbols"]
    rows = [{"symbol": s["symbol"], "contract_type": s.get("contractType"), "underlying_type": s.get("underlyingType"), "onboard_date": s.get("onboardDate"),
             "status": s.get("status")} for s in S if s.get("contractType") == "TRADIFI_PERPETUAL"]
    RULES.mkdir(parents=True, exist_ok=True)
    (RULES / f"exchangeinfo_tradfi_{pd.Timestamp.now('UTC'):%Y%m%d}_r121.json").write_text(json.dumps(rows, indent=0))
    return pd.DataFrame(rows, columns=["symbol", "contract_type", "underlying_type", "onboard_date", "status"])


def n_names(session: pd.DataFrame | None = None, word: str | None = None, frozen: Path | str | None = None) -> tuple[pd.DataFrame, dict]:
    """The Cells line's names: the Asian stock rows of the 2026-12-22 list or of the session's, whatever their status → symbol, utype,
    onboard, new (listed after 2026-12-22), out (the reason a name is never a cell, else ""), twin (the contract whose cell puts this one
    out, else ""). A new Korean or Hong Kong name without a person's word (FT2_R121_NEW) stops the run."""
    import os
    cols = ["symbol", "contract_type", "underlying_type", "onboard_date"]
    d = pd.read_csv(LIST121 if frozen is None else frozen)[cols].assign(new=False)
    if session is not None and len(session):
        s = session[(session.contract_type == "TRADIFI_PERPETUAL") & session.underlying_type.isin(list(MARKETS121)) & ~session.symbol.isin(set(d.symbol))]
        d = pd.concat([d, s[cols].assign(new=True)], ignore_index=True)
    d = d[(d.contract_type == "TRADIFI_PERPETUAL") & d.underlying_type.isin(list(MARKETS121))].copy()
    out, twin = dict(OUT121), dict(TWINS121)
    new = sorted(d.symbol[d.new])
    new_gate = sorted(d.symbol[d.new & d.underlying_type.isin(GATE121)])
    word = (os.environ.get("FT2_R121_NEW", "") if word is None else word).strip()
    if new_gate and not word:
        _stop121(f"the Cells line: {len(new_gate)} Korean / Hong Kong contracts were listed after 2026-12-22 ({', '.join(new_gate)}). Read what each is, then relaunch with "
                 "FT2_R121_NEW=none (every one a plain stock, in) or with the ones that are out NAMED: SYM (a fund, a leveraged product) or SYM=PRIMARY (a second contract "
                 "on PRIMARY's stock), comma-separated.")
    if word and word.lower() != "none":
        for e in (x.strip() for x in word.split(",")):
            if not e:
                continue
            sym, _, prim = e.partition("=")
            if sym not in new:
                raise SystemExit(f"{REG121}: FT2_R121_NEW names {sym}, not a contract listed after 2026-12-22 ({new}) — the 2026-12-22 list's exclusions are the registration's")
            if prim and prim not in set(d.symbol):
                raise SystemExit(f"{REG121}: FT2_R121_NEW gives {sym} the primary {prim}, which is not in the list")
            if prim:
                twin[sym] = prim
            else:
                out[sym] = "named in the session (FT2_R121_NEW)"
    d["onboard"] = pd.to_datetime(d.onboard_date.astype("int64"), unit="ms", utc=True)
    d["out"], d["twin"] = d.symbol.map(out).fillna(""), d.symbol.map(twin).fillna("")
    d = d.rename(columns={"underlying_type": "utype"})[["symbol", "utype", "onboard", "new", "out", "twin"]].sort_values(["utype", "onboard", "symbol"]).reset_index(drop=True)
    return d, {"new": new, "word": word or None}


def n_fetch(symbols: list[str], start: pd.Timestamp, end: pd.Timestamp, root: Path | None = None) -> dict:
    """Validity (4): the names' 5m bars (monthly files from the month the first betas reach back to, the last month by daily files) and
    their funding months → this line's own root, in the session only. A failed or corrupt file is exit 2 — nothing is read yet."""
    from . import archive
    root = RAW121 if root is None else root
    last = (end - pd.Timedelta(days=1)).date()
    months = [m for m in archive.months_between((start - pd.Timedelta(days=45)).date(), last) if m < f"{last:%Y-%m}"]
    fmonths = archive.months_between(start.date(), last)
    per, tot = {}, {}
    for s in symbols:
        a = archive.fetch_monthly("klines", s, sub="5m", months=months, root=root)
        b = archive.fetch_daily("klines", s, last.replace(day=1), last, sub="5m", root=root)
        f = archive.fetch_monthly("fundingRate", s, months=fmonths, root=root)
        per[s] = {"months": a, "days": b, "funding": f}
        for x in (a, b, f):
            for k, v in x.items():
                tot[k] = tot.get(k, 0) + v
        print(f"{s:18s} months {a} | days {b} | funding {f}", flush=True)
    rep = {"root": str(root), "months": [months[0], months[-1]], "days": [str(last.replace(day=1)), str(last)], "funding_months": [fmonths[0], fmonths[-1]], "totals": tot, "per_name": per}
    print("fetch totals", tot, flush=True)
    if tot.get("err", 0) or tot.get("bad", 0):
        raise SystemExit(2)
    return rep


def ncells(nights: pd.DataFrame, perp: pd.DataFrame, names_: list[str], hol: set | frozenset, utype: str, twins: dict | None = None, raw: bool = False,
           min_n: int = MIN_N121) -> pd.DataFrame:
    """Per (name, night of the market) that ENTERS: beta (hours up to T0 only), m = the log move T0 → T1 from bars ENDING at or before
    each, g = the other cells' mean m, x = m − beta·g — and the LABELS, read only here: r = the name's own log move from the close of the
    bar that opens at T1 to the close of the bar that opens at tx (the open + 1 h); gr, h = the others' mean r and r − beta·gr (a described
    row's label). A cell needs its beta, the four bars and traded volume in the entry and the exit bar; a night needs `min_n` cells.
    `twins` (second contract → primary): see the section's head. `raw`: no beta, no others (x = m) — the mainland-Chinese described row."""
    _, tz, _, _ = MARKETS121[utype]
    twins = {s: p for s, p in (twins or {}).items() if s in names_}
    sub = perp[perp.symbol.isin(names_)]
    P = {k: g.set_index("open_time").close.sort_index() for k, g in sub.groupby("symbol")}
    V = {k: g.set_index("open_time").volume.sort_index() for k, g in sub.groupby("symbol")}
    if not len(nights) or not P:
        return pd.DataFrame()
    hr = None if raw else hourly(sub)
    cal = None if raw else n_closures(utype, hol, nights.day.min() - timedelta(days=90), nights.day.max() + timedelta(days=7))

    def build(n, cands: list[str]) -> list[dict]:
        cands = [s for s in cands if s in P]
        if not cands:
            return []
        bt = {s: 0.0 for s in cands} if raw else betas(beta_window(hr.reindex(columns=cands), cal, n.t0, tz, hol), cands)
        rows = []
        for s in cands:
            if s not in bt:
                continue
            r = {"symbol": s, "beta": bt[s], "p0": _at(P[s], n.t0), "p1": _at(P[s], n.t1), "pe": _bar_close(P[s], n.t1), "px": _bar_close(P[s], n.tx),
                 "ve": _bar_close(V[s], n.t1), "vx": _bar_close(V[s], n.tx)}
            if all(np.isfinite(r[k]) and r[k] > 0 for k in ("p0", "p1", "pe", "px", "ve", "vx")):
                rows.append(r)
        return rows

    prim = [s for s in names_ if s not in twins]
    out = []
    for n in nights.itertuples():
        rows = build(n, prim)
        inn = {r["symbol"] for r in rows}
        back = [s for s, p in twins.items() if p not in inn]
        if back:                                                   # a second contract whose primary is not a cell tonight
            gone = {twins[s] for s in back}
            rows = build(n, [s for s in prim if s not in gone] + back)
        if len(rows) < max(min_n, 1):
            continue
        c = pd.DataFrame(rows)
        k = len(c)
        c["m"], c["r"] = np.log(c.p1 / c.p0) * 1e4, np.log(c.px / c.pe) * 1e4
        for col, o in (("m", "g"), ("r", "gr")):
            c[o] = (c[col].sum() - c[col]) / (k - 1) if k > 1 else 0.0
        c["x"], c["h"] = c.m - c.beta * c.g, c.r - c.beta * c.gr
        for col in ("utype", "day", "t0", "reopen", "t1", "tx", "half", "grp"):
            c[col] = getattr(n, col)
        c["n"] = k
        out.append(c)
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def n_fund_ok(idx: pd.DatetimeIndex, a: pd.Timestamp, z: pd.Timestamp) -> bool:
    """AMENDMENT 2 (iii), half E's funding clause (R122's amended form): the name has a stamp within one funding interval before the
    entry (the interval = the last step between its stamps at or before it), and no stamp due inside the hold (a, z] by that interval is
    missing. A frame that ends with the half's last exit bar can satisfy it; "a stamp after the exit" it could not."""
    b = idx[idx <= a]
    if len(b) < 2:
        return False
    step = b[-1] - b[-2]
    if step <= pd.Timedelta(0) or a - b[-1] > step:
        return False
    due = b[-1] + step
    while due <= z:
        if due > a and not ((idx >= due - pd.Timedelta(seconds=1)) & (idx <= due + pd.Timedelta(seconds=1))).any():
            return False
        due += step
    return True


def nprice(c: pd.DataFrame, legs: pd.DataFrame, funding: pd.DataFrame, Q: dict | None = None, rec_from: date = REC121_FROM, fund_rule: str = "both") -> pd.DataFrame:
    """The Pricing line. Per bar (e = entry, x = exit): `half_*` the recorder's median half-spread (NaN: none) and each side's touch;
    `leg_*` = the quoted half-spread + the proxy's impact (the day's row, else the name's median row), or without a quote the proxy's leg
    of the bar's UTC day — NaN where the day has no row (validity (5)); `legp_*` the proxy alone with R109's median fallback (a described
    row). `fund` = the funding settled in (entry, exit], bps of a LONG's cost; `nset` the settlements; `fund_ok`: the name's funding rows
    reach both sides of the hold (`fund_rule` "both", the registration's — half C) or satisfy `n_fund_ok` ("interval" — half E, AMENDMENT 2)."""
    imp = f"imp_{NOTIONAL}"
    L = legs.set_index(["symbol", "day"])[["leg", imp]]
    med = legs.groupby("symbol")[["leg", imp]].median()
    F = {k: g.set_index("ts").rate.sort_index() for k, g in funding.groupby("symbol")}
    Q = Q or {}
    c = c.reset_index(drop=True).copy()
    rec = [d >= rec_from for d in c.day]
    for k, t in (("e", c.t1), ("x", c.tx)):
        qb = [quote_bar(Q, s, x) if r else None for s, x, r in zip(c.symbol, t, rec)]
        for col in ("half", "bid_usd", "ask_usd"):
            c[f"{col}_{k}"] = [q[col] if q else np.nan for q in qb]
        row, pimp, pmed = [], [], []
        for s, x in zip(c.symbol, t + BAR):
            key = (s, x.normalize())
            has = key in L.index
            row.append(float(L.at[key, "leg"]) if has else np.nan)
            pimp.append(float(L.at[key, imp]) if has else float(med[imp].get(s, np.nan)))
            pmed.append(float(L.at[key, "leg"]) if has else float(med["leg"].get(s, np.nan)))
        c[f"leg_{k}"] = np.where(c[f"half_{k}"].notna(), c[f"half_{k}"] + np.asarray(pimp), np.asarray(row))
        c[f"legp_{k}"] = pmed
    c["legs"], c["legs_proxy"] = c.leg_e + c.leg_x, c.legp_e + c.legp_x
    c["qlegs"] = c.half_e.notna().astype(int) + c.half_x.notna().astype(int)
    fund, nset, ok = [], [], []
    for s, a, z in zip(c.symbol, c.t1 + BAR, c.tx + BAR):
        f = F.get(s)
        if f is None or not len(f):
            fund.append(0.0); nset.append(0); ok.append(False)
            continue
        w = f[(f.index > a) & (f.index <= z)]
        fund.append(float(w.sum()) * 1e4); nset.append(int(len(w)))
        ok.append(n_fund_ok(f.index, a, z) if fund_rule == "interval" else bool(f.index[0] <= a and f.index[-1] >= z))
    c["fund"], c["nset"], c["fund_ok"] = fund, nset, ok
    return c


def nbook(c: pd.DataFrame, s: np.ndarray, fee: float = FEE_BPS, legs: str = "legs", label: str = "r") -> dict:
    """The positions' returns in bps — NO other leg: gross = side × the name's own move; fee = gross − 2 fees; net = fee − the two legs −
    side × funding."""
    on = s != 0
    gross = s[on] * c[label].to_numpy()[on]
    f = gross - 2 * fee
    return {"on": on, "gross": gross, "fee": f, "net": f - c[legs].to_numpy()[on] - s[on] * c.fund.to_numpy()[on], "date": c.day.to_numpy()[on]}


def nsides(c: pd.DataFrame, x: np.ndarray | None = None, min_n: int = MIN_N121) -> np.ndarray:
    """R109's `sides` per market's night (the fifth unchanged, the floor `min_n`)."""
    return sides(c.x.to_numpy() if x is None else x, pd.factorize(c.grp)[0], min_n)


def nstats(c: pd.DataFrame, order: list, draws: int | None = None, seed: int = SEED121, min_n: int = MIN_N121) -> dict:
    """The Statistic line on one half's gate cells. The MDE comes FIRST, from the shuffles alone (x shuffled within each market's night —
    the labels' spread; the real pairing is not used). t_n: the mean of the date means over their standard error."""
    draws = DRAWS if draws is None else draws
    rng = np.random.default_rng(seed)
    x, gi = c.x.to_numpy(), pd.factorize(c.grp)[0]
    idx = [np.flatnonzero(gi == g) for g in np.unique(gi)]
    dg, dn, ds_ = np.full(draws, np.nan), np.full(draws, np.nan), np.full(draws, np.nan)
    for j in range(draws):
        xs = x.copy()
        for i in idx:
            xs[i] = x[rng.permutation(i)]
        d = nbook(c, sides(xs, gi, min_n))
        dg[j], dn[j], ds_[j] = d["gross"].mean(), d["net"].mean(), _tw(d["net"], d["date"])[1]
    out = {"draws": draws, "null_mean_gross": float(dg.mean()), "null_mean_net": float(dn.mean()), "null_sd_gross": float(dg.std(ddof=1)), "null_sd_net": float(dn.std(ddof=1)),
           "mde": 2.8 * float(np.nanmedian(ds_))}
    print(f"  MDE (2.8 × the date standard error of the net mean, the median over {draws} shuffles within a market's night — no real x) = {out['mde']:.1f} bps a position; "
          f"the shuffle's net mean {out['null_mean_net']:+.1f} (sd {out['null_sd_net']:.1f})", flush=True)
    k = nbook(c, sides(x, gi, min_n))
    nm_, nse, nd = _tw(k["net"], k["date"])
    gm, gse, _ = _tw(k["gross"], k["date"])
    half = {w: (0 if i < len(order) / 2 else 1) for i, w in enumerate(order)}
    hv = np.array([half[w] for w in k["date"]])
    out.update({"positions": int(k["on"].sum()), "dates": nd, "M_gross": float(k["gross"].mean()), "M_fee": float(k["fee"].mean()), "M_net": float(k["net"].mean()),
                "date_mean_net": nm_, "se_n": nse, "t_n": nm_ / nse if nse and nse > 0 else np.nan, "t_n_gross": gm / gse if gse and gse > 0 else np.nan,
                "u_net": float((k["net"].mean() - dn.mean()) / dn.std(ddof=1)), "p_net": float((dn >= k["net"].mean()).mean()),
                "u_gross": float((k["gross"].mean() - dg.mean()) / dg.std(ddof=1)), "p_gross": float((dg >= k["gross"].mean()).mean()),
                "half1_gross": float(k["gross"][hv == 0].mean()) if (hv == 0).any() else np.nan,
                "half2_gross": float(k["gross"][hv == 1].mean()) if (hv == 1).any() else np.nan})
    return out


def verdict121(s: dict, half: str) -> str:
    """The Bar line. E: CLEARS | UNDER THE BAR | NOT DETECTABLE. C (read only after E CLEARS): CONFIRMED | NOT CONFIRMED."""
    if half == "C":
        return "CONFIRMED" if s["M_net"] > 0 and s["t_n"] >= T_C121 and s["p_net"] <= P121 else "NOT CONFIRMED"
    if s["M_net"] > 0 and s["p_net"] <= P121 and s["t_n"] >= T_E121 and s["half1_gross"] > 0 and s["half2_gross"] > 0:
        return "CLEARS"
    if s["p_gross"] <= P121 and s["M_net"] <= 0:
        return "UNDER THE BAR"
    return "NOT DETECTABLE"


def faq_check121(word: str | None = None, fetch=None) -> dict:
    """Validity (2). The FAQ's text unchanged since 2026-12-04 (2026-12-22's was identical) → every night is read. Changed, or not
    fetched: the diff is written and the run STOPS (exit 3) until a person's word is in FT2_R121_FAQ — `none` (no dated change of the
    Korean or Hong Kong closed-hours index, hours or band inside F6), or `KR=YYYY-MM-DD` / `HK=YYYY-MM-DD` (comma-separated): that
    market's nights from that home day on are described only. Returns the record with `cut` (market → date)."""
    import hashlib
    import os
    word = (os.environ.get("FT2_R121_FAQ", "") if word is None else word).strip()
    rec = {"word": word or None, "old_file": str(FAQ_1204), "changed": None, "cut": {}}
    old = FAQ_1204.read_text() if FAQ_1204.exists() and hashlib.md5(FAQ_1204.read_bytes()).hexdigest().startswith(FAQ_1204_MD5) else None
    try:
        new = (faq_fetch if fetch is None else fetch)()
    except Exception as e:                                         # noqa: BLE001
        new, rec["fetch_error"] = None, repr(e)[:300]
    if old is not None and new:
        df = faq_diff(old, new)
        rec.update({k: v for k, v in df.items() if k != "diff"})
        rec["new_md5"] = hashlib.md5(new.encode()).hexdigest()
        if df["changed"]:
            R121.mkdir(parents=True, exist_ok=True)
            (R121 / "faq_diff.txt").write_text(df["diff"])
            print(f"validity (2): the FAQ's text CHANGED since 2026-12-04 — {df['changed_lines']} lines, {df['watched_lines']} of them on the index / the band / the closed hours (»):\n"
                  + df["diff"], flush=True)
    codes = {v[0]: k for k, v in MARKETS121.items() if k in GATE121}
    if word:
        if word.lower() != "none":
            for e in (x.strip() for x in word.split(",")):
                code, _, day = e.partition("=")
                if code not in codes:
                    raise SystemExit(f"{REG121}: FT2_R121_FAQ entry {e!r} — expected none, KR=YYYY-MM-DD or HK=YYYY-MM-DD")
                rec["cut"][codes[code]] = date.fromisoformat(day)
        rec["basis"] = "a person's word in FT2_R121_FAQ"
    elif rec["changed"] is False:
        rec["basis"] = "the text is 2026-12-04's"
    else:
        _stop121("validity (2): " + ("the FAQ's text changed" if rec["changed"] else f"no comparison was possible (the 2026-12-04 file as recorded: {old is not None}; fetch: "
                 f"{rec.get('fetch_error', 'empty' if not new else 'ok')})") + ". Read the diff (a dated change of the Korean or Hong Kong closed-hours index, hours or band inside F6), "
                 "then relaunch with FT2_R121_FAQ=none, or KR=YYYY-MM-DD / HK=YYYY-MM-DD (that market's nights from that day are described only).")
    print(f"validity (2): {rec['basis']}; " + ("; ".join(f"{MARKETS121[k][0]}'s nights from {v} are described only" for k, v in rec["cut"].items()) or "every night is read"), flush=True)
    return rec


def n_quote_windows(nights: pd.DataFrame, rec_from: date = REC121_FROM) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    """Per recorder night of a market: half an hour before the entry bar … five minutes after the exit bar."""
    return [(n.t1 - pd.Timedelta(minutes=30), n.tx + 2 * BAR) for n in nights.drop_duplicates("grp").itertuples() if n.day >= rec_from]


# ---------------------------------------------------------------------------------------------------------------- the described rows
def _nrow(c: pd.DataFrame, s: np.ndarray, fee: float = FEE_BPS, legs: str = "legs", label: str = "r") -> dict:
    if not len(c) or not (s != 0).any():
        return {"cells": int(len(c)), "positions": 0}
    k = nbook(c, s, fee, legs, label)
    m, se, nd = _tw(k["net"], k["date"])
    return {"cells": int(len(c)), "positions": int(k["on"].sum()), "dates": nd, "M_gross": round(float(k["gross"].mean()), 1), "M_fee": round(float(k["fee"].mean()), 1),
            "M_net": round(float(np.nanmean(k["net"])), 1), "t_n": round(m / se, 2) if se and se > 0 else None}


def ndescribed(c: pd.DataFrame, Q: dict | None = None, rec_from: date = REC121_FROM) -> dict:
    """The Described line's rows on one half's cells (with `side`, and `gate` where a rule change cut a market) — no gate."""
    from scipy.stats import spearmanr
    Q = Q or {}
    d = {}
    s = c.side.to_numpy()
    sub = lambda m: (c[m].reset_index(drop=True), s[m])            # noqa: E731
    for ut in GATE121:
        d[MARKETS121[ut][0]] = _nrow(*sub((c.utype == ut).to_numpy()))
    rec = np.array([x >= rec_from for x in c.day])
    d["nights_from_the_recorder"], d["nights_before_the_recorder"] = _nrow(*sub(rec)), _nrow(*sub(~rec))
    d["proxy_cost_throughout"] = _nrow(c, s, legs="legs_proxy")
    d["fee_4_a_side"] = _nrow(c, s, fee=4.0)
    d["r109_hedged_label_no_hedge_cost"] = _nrow(c, s, label="h")
    for t in (100.0, 75.0, 150.0):
        d[f"r120_rule_{int(t)}"] = _nrow(c, ksides(c.x.to_numpy(), t))
    d["rank_corr_x_move"] = round(float(spearmanr(c.x, c.r).statistic), 4)
    d["rank_corr_x_hedged_move"] = round(float(spearmanr(c.x, c.h).statistic), 4)
    if "gate" in c.columns and (~c.gate).any():
        d["nights_from_the_rule_change"] = _nrow(*sub(~c.gate.to_numpy()))
    # the legs on recorder nights: the touch on the side the leg crosses (a SELL hits the bid going in and lifts the ask coming out)
    p = c[(s != 0) & rec].reset_index(drop=True)
    sr = p.side.to_numpy()
    touch = np.concatenate([np.where(sr < 0, p.bid_usd_e, p.ask_usd_e), np.where(sr < 0, p.ask_usd_x, p.bid_usd_x)]) if len(p) else np.array([])
    have = np.isfinite(touch)
    d["legs"] = {"legs": int(2 * (s != 0).sum()), "on_recorder_nights": int(2 * len(p)), "priced_from_a_quote": int(have.sum()),
                 "half_spread_bps_median_quoted": round(float(np.nanmedian(np.concatenate([p.half_e, p.half_x]))), 2) if have.any() else None,
                 "touch_under_notional_share": round(float((touch[have] < NOTIONAL).mean()), 3) if have.any() else None}
    # where the gross is made, from the recorder's mid-quotes: the entry bar's close → the open − 1 min → + 1 min → the exit bar's close
    if len(p):
        one = pd.Timedelta(minutes=1)
        T = [p.t1 + BAR, p.reopen - one, p.reopen + one, p.tx + BAR]
        M = np.array([[quote_mid(Q, s_, t, a) for s_, t, a in zip(p.symbol, ts, p.t1 - pd.Timedelta(minutes=30))] for ts in T], dtype="float64")
        seg = np.diff(np.log(M), axis=0) * 1e4
        ok = np.isfinite(seg).all(axis=0)
        d["where_the_gross_is_made"] = {"positions_with_mids": int(ok.sum())}
        if ok.any():
            g = sr[ok] * seg[:, ok]
            d["where_the_gross_is_made"].update({"before_the_opening_minute": round(float(g[0].mean()), 1), "within_a_minute_of_it": round(float(g[1].mean()), 1),
                                                 "after": round(float(g[2].mean()), 1), "sum_from_mids": round(float(g.sum(axis=0).mean()), 1),
                                                 "same_positions_from_the_bars": round(float((sr[ok] * p.r.to_numpy()[ok]).mean()), 1)})
    return d


def n_side_rows(half: str, nm: pd.DataFrame, perp: pd.DataFrame, hol: dict, start: pd.Timestamp, end: pd.Timestamp) -> dict:
    """The Taiwanese names (R109's feature among them; the highest x sold, the lowest bought) and the mainland-Chinese (the raw move
    faded) on one half's nights: gross and net of the fee only — rows, nothing licensed."""
    d = {}
    for ut, key, raw, min_n in (("TW_EQUITY", "taiwan", False, 3), ("CN_EQUITY", "mainland_china_raw_fade", True, 1)):
        if hol.get(ut) is None:
            d[key] = f"not made: FT2_R121_HOLIDAYS_{MARKETS121[ut][0]} was not given"
            continue
        names_ = list(nm.symbol[(nm.utype == ut) & (nm.out == "")])
        nights = n_nights(ut, hol[ut], start, end)
        c = ncells(nights[nights.half == half], perp, names_, hol[ut], ut, raw=raw, min_n=min_n)
        if c.empty:
            d[key] = {"cells": 0}
            continue
        if raw:
            s = -np.sign(c.x.to_numpy())
        else:
            s, x = np.zeros(len(c)), c.x.to_numpy()
            for i in c.groupby("grp").indices.values():
                o = i[np.argsort(x[i], kind="stable")]
                s[o[0]], s[o[-1]] = 1.0, -1.0
        on = s != 0
        g = s[on] * c.r.to_numpy()[on]
        d[key] = {"cells": int(len(c)), "positions": int(on.sum()), "nights": int(c.grp[on].nunique()), "names": sorted(c.symbol.unique()),
                  "M_gross": round(float(g.mean()), 1) if on.any() else None, "M_fee": round(float(g.mean() - 2 * FEE_BPS), 1) if on.any() else None}
    return d


def n_ewy_row(nights: pd.DataFrame, names_: list[str], perp: pd.DataFrame, fundp: pd.DataFrame) -> dict:
    """The Korean names with EWYUSDT as the outside price — R120's feature and rule (`kcells`, `ksides`) on one half's Korean nights:
    gross with the fund's leg, without it, and net of both legs' fee."""
    pair = tuple(s for s in names_ if s in set(perp.symbol))
    both = pd.concat([perp[perp.symbol.isin(pair)], fundp[fundp.symbol == KR_FUND]], ignore_index=True)
    c = kcells(nights, both, closures("EQUITY", date(2026, 6, 1), nights.day.max() + timedelta(days=14)), pair=pair, fund=KR_FUND)
    if c.empty:
        return {"cells": 0}
    s = ksides(c.x.to_numpy())
    on = s != 0
    if not on.any():
        return {"cells": int(len(c)), "positions": 0}
    b = c.beta.to_numpy()[on]
    gh, gu = s[on] * c.h.to_numpy()[on], s[on] * c.r.to_numpy()[on]
    return {"cells": int(len(c)), "positions": int(on.sum()), "nights": int(c.day[on].nunique()), "M_gross_hedged": round(float(gh.mean()), 1),
            "M_gross_unhedged": round(float(gu.mean()), 1), "M_fee_hedged": round(float((gh - 2 * K_FEE * (1 + np.abs(b))).mean()), 1)}


# ---------------------------------------------------------------------------------------------------------------- the session's step
def n_half_cells(half: str, nm: pd.DataFrame, nights: pd.DataFrame, perp: pd.DataFrame, legs: pd.DataFrame, fund: pd.DataFrame, Q: dict, hol: dict, cut: dict) -> tuple:
    """One half from bars to its priced cells with their sides — the names and the cells PRINTED; counts only, no return. Returns (cells,
    the gate's cells, its positions, the gate's dates, positions without a cost, positions failing the funding clause)."""
    parts = []
    for ut in GATE121:
        k = nm[(nm.utype == ut) & (nm.out == "")]
        parts.append(ncells(nights[(nights.utype == ut) & (nights.half == half)], perp, list(k.symbol), hol[ut], ut, twins=dict(zip(k.symbol[k.twin != ""], k.twin[k.twin != ""]))))
    parts = [p for p in parts if len(p)]
    if not parts:
        raise SystemExit(f"{REG121} VOID (half {half}): no market's night with {MIN_N121} cells")
    c = nprice(pd.concat(parts, ignore_index=True), legs, fund, Q, fund_rule="interval" if half == "E" else "both")
    c["side"] = nsides(c)
    c["gate"] = [cut.get(u) is None or d < cut[u] for u, d in zip(c.utype, c.day)]
    _A3.clear()
    if half == "E":                                                # AMENDMENT 3: a change of interval is not a hole — the exchange's own call says which
        c, fund, a3 = n_fund3(c, legs, fund, Q)
        _A3.update(a3)
    for ut in GATE121:
        code, m = MARKETS121[ut][0], c[c.utype == ut]
        planned = nights[(nights.utype == ut) & (nights.half == half)]
        out_n = sorted(set(planned.day) - set(m.day))
        print(f"  half {half}, {code}: {len(m)} cells of {m.symbol.nunique()} names on {m.day.nunique()} of {len(planned)} nights"
              + (f" (per night {m.groupby('day').size().min()} … {m.groupby('day').size().max()})" if len(m) else "")
              + f"; names: {', '.join(sorted(m.symbol.unique()))}; nights without {MIN_N121} cells: {[str(d) for d in out_n]}", flush=True)
        for day, g in m.groupby("day"):
            print(f"    {code} {day}: " + " ".join(sorted(g.symbol)), flush=True)
    g = c[c.gate].reset_index(drop=True)
    pos = g[g.side != 0]
    n_dates = int(pos.day.nunique())
    print(f"  half {half}: gate cells {len(g)} of {len(c)}; positions {len(pos)} on {n_dates} dates (sells {int((pos.side < 0).sum())}, buys {int((pos.side > 0).sum())}); beta median "
          f"{g.beta.median():.2f}; legs priced from a quote {int(pos.qlegs.sum())} of {2 * len(pos)}; positions with no settlement in the hold {int((pos.nset < 1).sum())}", flush=True)
    return c, g, pos, n_dates, int(pos.legs.isna().sum()), int((~pos.fund_ok).sum())


def n_half(half: str, nm: pd.DataFrame, nights: pd.DataFrame, perp: pd.DataFrame, legs: pd.DataFrame, fund: pd.DataFrame, Q: dict, hol: dict, cut: dict) -> tuple:
    """One half from bars to its line: `n_half_cells`, then validity (5) and the 25-date floor on the gate's positions, the MDE, M.
    Returns (cells, statistics or None, line)."""
    c, g, pos, n_dates, bad_cost, bad_fund = n_half_cells(half, nm, nights, perp, legs, fund, Q, hol, cut)
    if n_dates < MIN_DATES121:
        print(f"  half {half} is NOT READ: {n_dates} dates under the gate (fewer than {MIN_DATES121})", flush=True)
        return c, None, "NOT READ"
    if bad_cost or bad_fund:
        raise SystemExit(f"{REG121} VOID (validity (5), half {half}): {bad_cost} positions without a cost row or quotes at both bars, {bad_fund} whose name's funding rows do not "
                         f"{'satisfy the amended clause (a stamp within one interval before the entry, none due inside the hold missing by the call of AMENDMENT 3)' if half == 'E' else 'reach both sides of the hold'}"
                         " — a hole is never read as zero")
    print(f"the MDE, before M (half {half}):", flush=True)
    s = nstats(g, sorted(g.day.unique()))
    s["verdict"] = verdict121(s, half)
    print(f"  half {half} — **{s['verdict']}**: net of all {s['M_net']:+.1f} bps a position (net of fee {s['M_fee']:+.1f}, gross {s['M_gross']:+.1f}) on {s['positions']} positions, "
          f"{s['dates']} dates; t_n {s['t_n']:+.2f} (se {s['se_n']:.1f}; gross t_n {s['t_n_gross']:+.2f}); shuffle: net u {s['u_net']:+.2f} p {s['p_net']:.4f}, gross u {s['u_gross']:+.2f} "
          f"p {s['p_gross']:.4f}; halves gross {s['half1_gross']:+.1f} / {s['half2_gross']:+.1f}", flush=True)
    return c, s, s["verdict"]


# ---- AMENDMENTS 1 and 2 (PLAN §8, 2026-12-22): half E is read EARLY — on or after 2026-12-23 00:30 UTC, in a session of its own, without
# R110's row — from a frame that ends with its last exit bar (2026-12-22 02:35 UTC). The archive's files stop where no later hour comes
# with them (monthly 5m and funding files to 2026-11, daily 5m files to 2026-12-21); the last day's bars and December's settlements come
# from the exchange's calls with that end time. E's funding clause is `n_fund_ok`; a label-free `ncheck` comes before the read. Half C is
# as registered: April, after R110, only if E's line reads CLEARS, its own fetch then.
E121_FROM = pd.Timestamp("2026-12-23 00:30", tz="UTC")           # AMENDMENT 2 (i)
E121_STOP = pd.Timestamp("2026-12-22 02:35", tz="UTC")           # the close of E's last exit bar: nothing after it is fetched before April
E121_LAST_ARCHIVE_DAY, E121_LAST_MONTH = date(2026, 12, 21), "2026-11"


def _n_now() -> pd.Timestamp:
    return pd.Timestamp.now("UTC")


def _n_session_open() -> bool:
    """R91's session has begun (the clock `f6._after` reads): C may be read, and E too if it never was."""
    from . import allbook as ab
    from . import f6
    return bool(_n_now() >= max(ab.F6_END, f6.SESSION))


def n_fetch_rest(symbols: list[str], root: Path | None = None, get=None) -> dict:
    """AMENDMENT 2 (ii): per name, the 5m bars that open 2026-12-22 00:00 … 02:30 UTC (`klines`) and December's settlements up to 02:35
    UTC (`fundingRate`), each call with its end time — one JSON a name and kind. A failed call, or a row outside the window, is an
    error: never an empty file in a failed call's place."""
    import time as _time
    from . import archive
    root = RAW121 if root is None else root
    get = archive._get if get is None else get
    ms = lambda t: int(pd.Timestamp(t).value // 10**6)
    day0, dec0 = E121_STOP.normalize(), pd.Timestamp("2026-12-01", tz="UTC")
    last_open = E121_STOP - BAR
    tot = {"ok": 0, "skip": 0, "err": 0}
    for sub in ("klinesRest", "fundingRest"):
        (root / sub).mkdir(parents=True, exist_ok=True)
    for s in symbols:
        jobs = ((root / "klinesRest" / f"{s}-5m-20261222_0000_0235.json",
                 f"https://fapi.binance.com/fapi/v1/klines?symbol={s}&interval=5m&startTime={ms(day0)}&endTime={ms(last_open)}&limit=1000",
                 lambda rows: [[int(r[0]), r[1], r[2], r[3], r[4], r[5], int(r[6]), r[7]] for r in rows], lambda r: ms(day0) <= int(r[0]) <= ms(last_open)),
                (root / "fundingRest" / f"{s}-20261201_20261222_0235.json",
                 f"https://fapi.binance.com/fapi/v1/fundingRate?symbol={s}&startTime={ms(dec0)}&endTime={ms(E121_STOP)}&limit=1000",
                 lambda rows: [{"fundingTime": int(r["fundingTime"]), "fundingRate": r["fundingRate"]} for r in rows], lambda r: ms(dec0) <= int(r["fundingTime"]) <= ms(E121_STOP)))
        for f, url, keep, inside in jobs:
            if f.exists():
                tot["skip"] += 1
                continue
            try:
                rows = json.loads(get(url))
                assert isinstance(rows, list) and len(rows) < 1000 and all(inside(r) for r in rows)
                f.write_text(json.dumps(keep(rows)))
                tot["ok"] += 1
            except Exception as e:                                 # noqa: BLE001
                print(f"  err {f.name}: {e!r}", flush=True)
                tot["err"] += 1
            _time.sleep(0.2)
    return tot


def n_fetch_e(symbols: list[str], start: pd.Timestamp, root: Path | None = None) -> dict:
    """Validity (4) as amended, half E: monthly 5m files from the month the first betas reach back to through 2026-11, daily 5m files
    2026-12-01 … 21, the funding months through 2026-11 — then `n_fetch_rest`. No file that holds an hour after 2026-12-22 02:35 UTC
    is asked for. A failed or corrupt file or call is exit 2 — nothing is read yet."""
    from . import archive
    root = RAW121 if root is None else root
    months = [m for m in archive.months_between((start - pd.Timedelta(days=45)).date(), E121_LAST_ARCHIVE_DAY) if m <= E121_LAST_MONTH]
    fmonths = [m for m in archive.months_between(start.date(), E121_LAST_ARCHIVE_DAY) if m <= E121_LAST_MONTH]
    per, tot = {}, {}
    for s in symbols:
        a = archive.fetch_monthly("klines", s, sub="5m", months=months, root=root)
        b = archive.fetch_daily("klines", s, E121_LAST_ARCHIVE_DAY.replace(day=1), E121_LAST_ARCHIVE_DAY, sub="5m", root=root)
        f = archive.fetch_monthly("fundingRate", s, months=fmonths, root=root)
        per[s] = {"months": a, "days": b, "funding": f}
        for x in (a, b, f):
            for k, v in x.items():
                tot[k] = tot.get(k, 0) + v
        print(f"{s:18s} months {a} | days {b} | funding {f}", flush=True)
    rest = n_fetch_rest(symbols, root)
    rep = {"root": str(root), "months": [months[0], months[-1]], "days": [str(E121_LAST_ARCHIVE_DAY.replace(day=1)), str(E121_LAST_ARCHIVE_DAY)],
           "funding_months": [fmonths[0], fmonths[-1]], "totals": tot, "the_calls_of_the_last_day": rest, "per_name": per}
    print("fetch totals", tot, "| the last day's bars and December's settlements by the calls", rest, flush=True)
    if tot.get("err", 0) or tot.get("bad", 0) or rest["err"]:
        raise SystemExit(2)
    return rep


def n_load_e(symbols: list[str], stop: pd.Timestamp, root: Path | None = None) -> pd.DataFrame:
    """Half E's bars: the archive's files and the last day's call, a bar once, nothing that opens at or after `stop`."""
    root = RAW121 if root is None else root
    parts = [_load_f6(symbols, stop, root)]
    for s in symbols:
        for f in sorted((root / "klinesRest").glob(f"{s}-5m-*.json")):
            rows = json.loads(f.read_text())
            if rows:
                parts.append(pd.DataFrame({"symbol": s, "open_time": pd.to_datetime([r[0] for r in rows], unit="ms", utc=True), "high": [float(r[2]) for r in rows],
                                           "low": [float(r[3]) for r in rows], "close": [float(r[4]) for r in rows], "volume": [float(r[5]) for r in rows],
                                           "quote_volume": [float(r[7]) for r in rows]}))
    p = pd.concat(parts, ignore_index=True)
    p["symbol"] = p.symbol.astype(str)
    p = p[p.open_time < stop].drop_duplicates(["symbol", "open_time"], keep="last").sort_values(["symbol", "open_time"]).reset_index(drop=True)
    assert p.open_time.max() + BAR <= stop
    return p[["symbol", "open_time", "high", "low", "close", "volume", "quote_volume"]]


def n_funding_e(symbols: list[str], stop: pd.Timestamp, root: Path | None = None) -> pd.DataFrame:
    """Half E's settlements: the archive's months and December's call, nothing stamped after `stop`."""
    root = RAW121 if root is None else root
    end = stop + pd.Timedelta(seconds=1)
    parts = [_load_f6_funding(symbols, end, root)]
    for s in symbols:
        for f in sorted((root / "fundingRest").glob(f"{s}-*.json")):
            rows = json.loads(f.read_text())
            if rows:
                parts.append(pd.DataFrame({"symbol": s, "ts": pd.to_datetime([r["fundingTime"] for r in rows], unit="ms", utc=True).round("s"),
                                           "rate": [float(r["fundingRate"]) for r in rows]}))
    parts = [x for x in parts if len(x)] or parts[:1]
    out = pd.concat(parts, ignore_index=True)
    return out[out.ts < end].drop_duplicates(["symbol", "ts"], keep="last").sort_values(["symbol", "ts"]).reset_index(drop=True)


# ---- AMENDMENT 3 (PLAN §8, REGISTERED 2026-12-23 04:00 UTC after the check of 00:39 UTC did not pass on two positions): half E's funding
# clause tells a CHANGE OF INTERVAL from a hole. A stamp due inside the hold by the interval before the entry and absent from the frame is
# MISSING only if the exchange's own `fundingRate` call — 24 hours before the entry to the hold's end, never past 2026-12-22 02:35 UTC —
# returns a stamp inside the hold that the frame lacks. The call's stamps inside the hold = the frame's (± 1 s): the position stands,
# priced with the settlements that exist. A stamp the call has and the frame lacks is merged, one row a stamp, the cells priced again and
# the sides asserted unmoved. A call that does not answer is exit 3 — nothing read — never a pass. The clause's first half is unchanged.
# What the text left to the code: only GATE positions are asked about (a cell without a side is in no number); the call is kept, one
# JSON a position, under <root>/fundingCall3/ and a file already there is read, not asked again (the read sees what the check saw); only
# the call's stamps INSIDE the hold are merged — a call's stamp before the entry that the frame lacks is counted and printed, not
# merged (it is in no hold's funding); a frame stamp inside the hold that the call does not return leaves the position failing.
A3_TOL = pd.Timedelta(seconds=1)
_A3: dict = {}                                                    # the last half-E run's record, for e_check.json / e_read.json


def n_fund_first_ok(idx: pd.DatetimeIndex, a: pd.Timestamp) -> bool:
    """The clause's first half, unchanged: two stamps at or before the entry, the last of them within one interval (their step) of it."""
    b = idx[idx <= a]
    return bool(len(b) >= 2 and b[-1] - b[-2] > pd.Timedelta(0) and a - b[-1] <= b[-1] - b[-2])


def n_fund3_call(symbol: str, a: pd.Timestamp, z: pd.Timestamp, root: Path | None = None, get=None) -> list[dict]:
    """The exchange's settlements of one name from 24 h before the entry to the hold's end, never past `E121_STOP` →
    <root>/fundingCall3/<name>-<entry>.json. A failed call, or a row outside the window, raises: never an empty file in its place."""
    from . import archive
    root = RAW121 if root is None else root
    get = archive._get if get is None else get
    ms = lambda x: int(pd.Timestamp(x).value // 10**6)             # noqa: E731
    lo, hi = ms(a - pd.Timedelta(hours=24)), ms(min(z, E121_STOP))
    f = root / "fundingCall3" / f"{symbol}-{a:%Y%m%d_%H%M}.json"
    if f.exists():
        return json.loads(f.read_text())
    rows = json.loads(get(f"https://fapi.binance.com/fapi/v1/fundingRate?symbol={symbol}&startTime={lo}&endTime={hi}&limit=1000"))
    assert isinstance(rows, list) and len(rows) < 1000 and all(lo <= int(r["fundingTime"]) <= hi for r in rows), "the call's rows are not the window's"
    rows = [{"fundingTime": int(r["fundingTime"]), "fundingRate": r["fundingRate"]} for r in rows]
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(rows))
    return rows


def n_fund3(c: pd.DataFrame, legs: pd.DataFrame, fund: pd.DataFrame, Q: dict, root: Path | None = None, get=None) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """AMENDMENT 3 on half E's priced cells (with `side` and `gate`): each gate position failing `n_fund_ok` is put to the exchange's own
    call. Returns the cells (`fund_ok` true where the position stands; priced again if a stamp was merged; `fund_a3` marks the standing
    ones), the funding table and the record. Stamps only — no return, no price."""
    c = c.copy()
    c["fund_a3"] = False
    bad = c[c.gate & (c.side != 0) & ~c.fund_ok]
    rec = {"failing_before_the_call": int(len(bad)), "standing_an_interval_changed": [], "merged_stamps": [], "still_failing": [], "positions": []}
    if not len(bad):
        return c, fund, rec
    F = {k: pd.DatetimeIndex(g.ts).sort_values() for k, g in fund.groupby("symbol")}
    near = lambda x, other: bool(len(other)) and bool((abs(other - x) <= A3_TOL).any())      # noqa: E731
    txt = lambda xs: [f"{x:%Y-%m-%d %H:%M:%S}" for x in xs]        # noqa: E731
    stand, new = [], []
    for r in bad.itertuples():
        a, z, lab = r.t1 + BAR, r.tx + BAR, f"{r.symbol} {r.day}"
        idx = F.get(r.symbol, pd.DatetimeIndex([], tz="UTC"))
        if not n_fund_first_ok(idx, a):
            rec["still_failing"].append(lab)
            rec["positions"].append({"position": lab, "why": "no stamp within one interval before the entry (the clause's first half, unchanged) — the call is not asked"})
            print(f"  AMENDMENT 3 — {lab}: STILL FAILING, no stamp within one interval before the entry", flush=True)
            continue
        try:
            rows = n_fund3_call(r.symbol, a, z, root, get)
        except Exception as e:                                     # noqa: BLE001 — a call that does not answer is never a pass
            print(f"{REG121} STOPPED before any return is computed — AMENDMENT 3: the exchange's fundingRate call for {lab} did not answer ({e!r}). Nothing is read, nothing is "
                  "spent; relaunch.", flush=True)
            raise SystemExit(3)
        cts = pd.DatetimeIndex(pd.to_datetime([x["fundingTime"] for x in rows], unit="ms", utc=True).round("s"))
        rate = dict(zip(cts, [float(x["fundingRate"]) for x in rows]))
        ch, fh = cts[(cts > a) & (cts <= z)], idx[(idx > a) & (idx <= z)]
        lacking = [x for x in ch if not near(x, fh)]              # the call has it, the frame lacks it: MISSING — merged
        frame_only = [x for x in fh if not near(x, ch)]
        before = [x for x in cts[cts <= a] if not near(x, idx)]
        new += [(r.symbol, x, rate[x]) for x in lacking]
        row = {"position": lab, "entry": f"{a:%Y-%m-%d %H:%M}", "exit": f"{z:%Y-%m-%d %H:%M}", "the_calls_stamps": txt(cts), "the_frames_stamps_inside_the_hold": txt(fh),
               "the_calls_stamps_inside_the_hold": txt(ch), "merged": txt(lacking), "in_the_frame_and_not_in_the_call": txt(frame_only),
               "the_calls_stamps_before_the_entry_the_frame_lacks_not_merged": txt(before)}
        if frame_only:
            row["why"] = "the frame holds a stamp inside the hold that the exchange's call does not return"
            rec["still_failing"].append(lab)
        else:
            row["why"] = ("the call's stamps inside the hold are the frame's: the interval changed, nothing is missing" if not lacking
                          else "the call returned stamps the frame lacked: merged, the cell priced again")
            stand.append(r.Index)
            rec["standing_an_interval_changed" if not lacking else "merged_stamps"].append(lab)
        rec["positions"].append(row)
        print(f"  AMENDMENT 3 — {lab} (hold {row['entry']} → {row['exit']}): the call's stamps {row['the_calls_stamps']}; inside the hold — the frame {row['the_frames_stamps_inside_the_hold']}, "
              f"the call {row['the_calls_stamps_inside_the_hold']}; merged {row['merged']}; {row['why']}", flush=True)
    if new:
        add = pd.DataFrame(new, columns=["symbol", "ts", "rate"])
        fund = pd.concat([fund, add], ignore_index=True).drop_duplicates(["symbol", "ts"], keep="first").sort_values(["symbol", "ts"]).reset_index(drop=True)
        side, gate, sym, day = c.side.to_numpy().copy(), c.gate.to_numpy().copy(), c.symbol.to_numpy().copy(), c.day.to_numpy().copy()
        c = nprice(c, legs, fund, Q, fund_rule="interval")
        assert len(c) == len(side) and (c.symbol.to_numpy() == sym).all() and (c.day.to_numpy() == day).all() and (nsides(c) == side).all(), "funding is in no feature: the sides moved"
        c["side"], c["gate"], c["fund_a3"] = side, gate, False
    c.loc[stand, "fund_ok"] = True
    c.loc[stand, "fund_a3"] = True
    print(f"  AMENDMENT 3: {len(bad)} gate positions failed the clause before the exchange's call; standing (an interval changed) {len(rec['standing_an_interval_changed'])}, standing "
          f"after a merge {len(rec['merged_stamps'])}, still failing {len(rec['still_failing'])}", flush=True)
    return c, fund, rec


def _n_guards() -> tuple:
    """The guards every launch passes first: the commit, the heading, what was read already. Returns (commit, E's line or None)."""
    import os
    commit = os.environ.get("FT2_COMMIT", "")
    if not commit:
        raise SystemExit(f"{REG121}: FT2_COMMIT is not set — launch from a clean tree with the commit's id (validity (0))")
    if f"### {REG121} — REGISTERED" not in PLAN_MD.read_text(encoding="utf-8"):
        raise SystemExit(f"{REG121}: docs/PLAN.md does not carry '### {REG121} — REGISTERED' — a DRAFT is not read")
    e_path, c_path = R121 / "e_read.json", R121 / "c_read.json"
    if c_path.exists():
        raise SystemExit(f"{REG121} is READ — {c_path} exists; each half is read once")
    e_line = json.loads(e_path.read_text()).get("verdict") if e_path.exists() else None
    if e_line is not None and e_line != "CLEARS":
        raise SystemExit(f"{REG121} is READ — E's line is {e_line}: C's gate is NOT READ and no return of C's nights is computed")
    if e_line is None and _n_now() < E121_FROM:
        raise SystemExit(f"{REG121}: half E is read on or after {E121_FROM:%Y-%m-%d %H:%M} UTC (AMENDMENT 2 (i): the recorder's day file of 2026-12-22 closed) — nothing of these "
                         "names is fetched before it")
    return commit, e_line


def _n_setup(commit: str, stages: list) -> dict:
    """The words and the calendar, before any bar of these names is fetched: the frozen list, the holidays (exit 3 without them), the
    session's contract list (exit 3 on a name nobody has named), the nights with the ones dropped NAMED, validity (2)'s FAQ (exit 3)."""
    import hashlib
    from . import f6
    start, end = f6.START, f6.END
    if hashlib.md5(LIST121.read_bytes()).hexdigest() != LIST121_MD5:
        raise SystemExit(f"{REG121} VOID: {LIST121} is not the 2026-12-22 list as frozen ({LIST121_MD5})")
    hol = n_holidays()                                             # exit 3 without a person's word — before anything is fetched
    try:
        session = n_session_list()
    except Exception as e:                                         # noqa: BLE001 — the exchange did not answer: not a void, nothing is fetched yet
        _stop121(f"the session's contract list could not be fetched ({e!r}); relaunch.")
    nm, ninfo = n_names(session)                                   # exit 3 on a new name nobody has named
    gate_nm = nm[nm.utype.isin(GATE121)]
    print(f"{REG121}: commit {commit}; stages {stages}; the list of 2026-12-22 md5 {LIST121_MD5[:8]}… (of exchangeInfo {LIST121_SRC_MD5[:8]}…); listed after it: {ninfo['new']} "
          f"(FT2_R121_NEW: {ninfo['word']})", flush=True)
    for ut in MARKETS121:
        k = nm[nm.utype == ut]
        print(f"  {MARKETS121[ut][0]}{'' if ut in GATE121 else ' (described rows only)'}: in — {', '.join(k.symbol[(k.out == '') & (k.twin == '')])}; second contracts — "
              f"{', '.join(f'{a} (out when {b} is a cell)' for a, b in zip(k.symbol[k.twin != ''], k.twin[k.twin != ''])) or 'none'}; OUT — "
              f"{', '.join(f'{a} ({b})' for a, b in zip(k.symbol[k.out != ''], k.out[k.out != ''])) or 'none'}", flush=True)
    plain = {ut: n_nights(ut, frozenset(), start, end) for ut in GATE121}
    nights = pd.concat([n_nights(ut, hol[ut], start, end) for ut in GATE121], ignore_index=True)
    for ut in GATE121:
        cnt = plain[ut].half.value_counts().to_dict()
        if cnt != NIGHTS121:
            raise SystemExit(f"{REG121} VOID: the calendar gives {cnt} weeknights before holidays for {ut}, registered {NIGHTS121}")
        mine = nights[nights.utype == ut]
        print(f"  {MARKETS121[ut][0]}: holidays given {sorted(map(str, hol[ut]))}; nights E {int((mine.half == 'E').sum())} of {NIGHTS121['E']}, C {int((mine.half == 'C').sum())} of "
              f"{NIGHTS121['C']}; NOT nights (validity (3)): {sorted(str(d) for d in set(plain[ut].day) - set(mine.day))}", flush=True)
    print("  — the names and the nights are printed before any bar of theirs is fetched", flush=True)
    v2 = faq_check121()                                            # exit 3 on a changed text without a person's word
    return {"start": start, "end": end, "hol": hol, "nm": nm, "ninfo": ninfo, "nights": nights, "v2": v2, "syms": sorted(nm.symbol[nm.out == ""]),
            "gsyms": sorted(gate_nm.symbol[gate_nm.out == ""])}


def _n_e_frames(S: dict) -> dict:
    """Half E's fetch and frames (validity (4) as amended; validity (1): C's bars are not loaded by E's run)."""
    nights = S["nights"]
    hn = nights[nights.half == "E"]
    stop = hn.tx.max() + BAR
    assert stop <= E121_STOP, f"E's last exit bar closes {stop}, after {E121_STOP}"
    fetch = n_fetch_e(S["syms"], S["start"])
    perp = n_load_e(S["syms"], stop)
    first_c = nights.t0[nights.half == "C"].min()
    assert perp.open_time.max() + BAR <= stop and (pd.isna(first_c) or perp.open_time.max() < first_c), "E's frame reaches C's nights"
    fund = n_funding_e(S["syms"], stop)
    assert not len(fund) or fund.ts.max() <= stop, "E's funding reaches past its last exit bar"
    legs = cost_rows(perp[perp.symbol.isin(S["gsyms"])])
    Q, qinfo = load_quotes(S["gsyms"], n_quote_windows(hn))
    print(f"half E: bars {len(perp)} rows of {perp.symbol.nunique()} names, {perp.open_time.min()} → {perp.open_time.max()}; funding rows {len(fund)} of {fund.symbol.nunique()} names, the last "
          f"{fund.ts.max() if len(fund) else None}; quotes: {json.dumps(qinfo)} on {len(Q)} names", flush=True)
    return {"hn": hn, "stop": stop, "fetch": fetch, "perp": perp, "fund": fund, "legs": legs, "Q": Q, "qinfo": qinfo}


def ncheck() -> None:
    """AMENDMENT 2 (iv), before half E's read: the words, the fetch, the cells and positions a market-night, the cost rows or quotes of
    every leg, the funding clause — COUNTS only. No return, no label and no mean is printed or written. → output/tradfi/r121/e_check.json"""
    from . import backtest as bt
    commit, e_line = _n_guards()
    if e_line is not None:
        raise SystemExit(f"{REG121}: half E is READ ({e_line}) — the check belongs before it")
    led = pd.read_csv(bt.READS) if bt.READS.exists() else pd.DataFrame(columns=["registration", "fold"])
    if (led["registration"] == REG121).any():
        raise SystemExit(f"{REG121}: the ledger has a ({REG121}) row and there is no e_read.json — a half-written E is a person's to settle")
    S = _n_setup(commit, ["E (the label-free check)"])
    R121.mkdir(parents=True, exist_ok=True)
    X = _n_e_frames(S)
    c, g, pos, n_dates, bad_cost, bad_fund = n_half_cells("E", S["nm"], S["nights"], X["perp"], X["legs"], X["fund"], X["Q"], S["hol"], S["v2"]["cut"])
    last = pos[pos.day == pos.day.max()]
    per = {MARKETS121[ut][0]: {"cells": int((c.utype == ut).sum()), "nights": int(c.day[c.utype == ut].nunique()), "positions": int((pos.utype == ut).sum()),
                               "names": sorted(c.symbol[c.utype == ut].unique())} for ut in GATE121}
    rep = {"registration": REG121, "half": "E", "checked_at": f"{_n_now():%Y-%m-%d %H:%M} UTC", "commit": commit, "holidays": {k: sorted(map(str, v)) for k, v in S["hol"].items() if v is not None},
           "new_names": S["ninfo"], "validity_2": S["v2"], "fetch": {k: v for k, v in X["fetch"].items() if k != "per_name"}, "quotes": X["qinfo"],
           "frame_last_bar": str(X["perp"].open_time.max()), "funding_last_stamp": str(X["fund"].ts.max()) if len(X["fund"]) else None,
           "nights_planned": int(len(X["hn"])), "cells": int(len(c)), "gate_cells": int(len(g)), "positions": int(len(pos)), "gate_dates": n_dates, "markets": per,
           "legs_priced_from_a_quote": int(pos.qlegs.sum()), "legs": int(2 * len(pos)), "last_night": str(pos.day.max()) if len(pos) else None,
           "last_nights_legs_from_a_quote": int(last.qlegs.sum()), "last_nights_legs": int(2 * len(last)),
           "positions_without_a_cost_row_or_quotes": bad_cost, "positions_failing_the_funding_clause": bad_fund, "funding_amendment_3": dict(_A3)}
    rep["pass"] = bool(n_dates >= MIN_DATES121 and bad_cost == 0 and bad_fund == 0)
    (R121 / "e_check.json").write_text(json.dumps(rep, indent=1, default=str))
    print(json.dumps(rep, indent=1, default=str))
    print(f"\n{REG121} half E check (no return read): {'PASS' if rep['pass'] else 'NOT PASSED — the read would void or not be read; nothing is spent'}", flush=True)


def nread() -> None:
    """R121: the guards, the names and the nights, validity (2) — then E (early by AMENDMENTS 1 and 2, or in R91's session if it never
    was read; always after a passed `ncheck`, from the frame that ends with its last exit bar); C only in R91's session, after R110's
    read, and only if E's line reads CLEARS. → output/tradfi/r121/."""
    import os
    from . import backtest as bt
    from . import f6
    commit, e_line = _n_guards()
    e_path, c_path = R121 / "e_read.json", R121 / "c_read.json"
    stages = ["C"] if e_line == "CLEARS" else (["E", "C"] if _n_session_open() else ["E"])
    led = pd.read_csv(bt.READS) if bt.READS.exists() else pd.DataFrame(columns=["registration", "fold"])
    if "C" in stages:                                              # C is April's: R91's session, after R110's read
        f6._after("tradfi nread")
        if not (led["registration"] == REG110).any() and os.environ.get("FT2_R121_R110", "").strip().lower() != "void":
            raise SystemExit(f"{REG121} is read after R110: no ({REG110}) row in {bt.READS} (FT2_R121_R110=void is a person's word that R110 was voided in this session)")
    has_row = bool((led["registration"] == REG121).any())
    if has_row != (stages == ["C"]):
        raise SystemExit(f"{REG121}: the ledger {'has' if has_row else 'has no'} ({REG121}) row and {e_path} {'does not exist' if e_line is None else 'says ' + e_line} — "
                         "E is read once; a half-written E is a person's to settle, not a relaunch's")
    S = _n_setup(commit, stages)
    nm, ninfo, nights, hol, v2, syms, gsyms, start, end = (S[k] for k in ("nm", "ninfo", "nights", "hol", "v2", "syms", "gsyms", "start", "end"))
    if "E" in stages:
        chk = json.loads((R121 / "e_check.json").read_text()) if (R121 / "e_check.json").exists() else None
        if chk is None or not chk.get("pass"):
            raise SystemExit(f"{REG121}: the label-free check ({R121 / 'e_check.json'}) is missing or did not pass — AMENDMENT 2 (iv): `ft2 tradfi ncheck` comes BEFORE the read")
        print(f"  the label-free check of {chk['checked_at']} at {chk['commit']} passed: {chk['positions']} positions on {chk['gate_dates']} dates", flush=True)
    R121.mkdir(parents=True, exist_ok=True)
    for half in stages:
        hn = nights[nights.half == half]
        if half == "E":
            X = _n_e_frames(S)
            stop, perp, legs, fund, Q, qinfo, fetch = (X[k] for k in ("stop", "perp", "legs", "fund", "Q", "qinfo", "fetch"))
        else:
            stop = end
            fetch = n_fetch(syms, start, end)                      # validity (4): C's bars and funding in R91's session only, after R110
            fund = _load_f6_funding(syms, end, RAW121)
            perp = _load_f6(syms, stop, RAW121)
            legs = cost_rows(perp[perp.symbol.isin(gsyms)])
            Q, qinfo = load_quotes(gsyms, n_quote_windows(hn))
            print(f"half {half}: bars {len(perp)} rows of {perp.symbol.nunique()} names, {perp.open_time.min()} → {perp.open_time.max()}; funding rows {len(fund)} of {fund.symbol.nunique()} names; "
                  f"quotes: {json.dumps(qinfo)} on {len(Q)} names", flush=True)
        c, res, line = n_half(half, nm, nights, perp, legs, fund, Q, hol, v2["cut"])
        c.to_parquet(R121 / f"{half.lower()}_cells.parquet", index=False)
        now = f"{_n_now():%Y-%m-%d %H:%M} UTC"
        rec = {"registration": REG121, "half": half, "read_at": now, "commit": commit, "verdict": line, "book": res, "names": gsyms, "new_names": ninfo, "holidays": {k: sorted(map(str, v)) for k, v in hol.items() if v is not None},
               "nights_planned": int(len(hn)), "cells_entered": int(len(c)), "validity_2": v2, "fetch": {k: v for k, v in fetch.items() if k != "per_name"}, "quotes": qinfo,
               "frame_last_bar": str(perp.open_time.max()), "leg_bps_median_proxy": float(legs.leg.median())}
        if half == "E":
            rec["funding_amendment_3"] = dict(_A3)
        path = e_path if half == "E" else c_path
        path.write_text(json.dumps(rec, indent=1, default=str))    # the gate's record first: a failure below cannot lose it
        if half == "E":
            bt.READS.parent.mkdir(parents=True, exist_ok=True)
            pd.DataFrame({"read_at": [now], "registration": REG121, "fold": FOLD121, "strategy": "tradfi_night_fade",
                          "params": json.dumps({"lead_h": LEAD.total_seconds() / 3600, "fifth": FIFTH, "min_n": MIN_N121, "E": line, "commit": commit})}).to_csv(
                bt.READS, mode="a", header=not bt.READS.exists(), index=False)
        d = {}
        for name, fn in (("rows", lambda: ndescribed(c, Q)), ("side_markets", lambda: n_side_rows(half, nm, perp, hol, start, end)),
                         ("korea_with_the_fund", lambda: _n_ewy(hn, nm, perp, stop, end) if "C" in stages else f"not made: {KR_FUND}'s F6 bars are R110's until its read (AMENDMENT 1 (e))")):
            try:
                d[name] = fn()
            except Exception as e:                                 # noqa: BLE001 — the described rows carry no gate
                d[name] = f"not made: {e!r}"[:400]
        rec["described"] = d
        path.write_text(json.dumps(rec, indent=1, default=str))
        print(f"\n{REG121} half {half} READ — **{line}**" + (f"; the ledger's row ({REG121}, {FOLD121}) is written" if half == "E" else ""))
        print("described (no gate):", json.dumps(d, indent=1, default=str), flush=True)
        if half == "E" and line != "CLEARS":
            print(f"E does not clear: C's gate is NOT READ and no return of C's nights is computed — {REG121} is closed by its Licenses line", flush=True)
            break
        if half == "E" and "C" not in stages:
            print(f"E CLEARS: C is read in R91's session (on or after 2027-04-01 10:00 UTC), after R110's read — not before", flush=True)


def _n_ewy(hn: pd.DataFrame, nm: pd.DataFrame, perp: pd.DataFrame, stop: pd.Timestamp, end: pd.Timestamp) -> dict | str:
    """The fund's F6 bars are R110's (an EQUITY name): taken from R110's root where its session fetched them, fetched into this line's
    root only after R110's read; otherwise the row is not made."""
    kr = hn[hn.utype == "KR_EQUITY"]
    names_ = list(nm.symbol[(nm.utype == "KR_EQUITY") & (nm.out == "")])
    fundp = None
    for root in (RAW, RAW121):
        if _ok_zips(root / "klines" / KR_FUND, f"{KR_FUND}-5m-*.zip"):
            fundp = _load_f6([KR_FUND], stop, root)
            break
    if fundp is None:
        if not (R110 / "read.json").exists():
            return f"not made: {KR_FUND}'s F6 bars are R110's until its read"
        n_fetch([KR_FUND], hn.t0.min().normalize() - pd.Timedelta(days=45), end)
        fundp = _load_f6([KR_FUND], stop, RAW121)
    return n_ewy_row(kr, names_, perp, fundp)


ACTIONS.update({"nread": nread, "ncheck": ncheck})


# ================================================================================================ R123 — R109's book (A) on the US stock perpetuals outside its list (PLAN §8, registered 2026-12-22 10:07 UTC)
# `ft2 tradfi wfetch | wcheck | wread`: R109's rule, not a token changed, on the 126 EQUITY perpetuals of the 2026-12-22 contract list
# that are not in F5's list and traded a day before at least one of R109's 18 weekends. `build_cells`, `price`, `sides`, `book` and
# `stats` are called as they are; nothing above this line is edited. New here, and how the registration's lines are read:
#   - The names: `r123_names_20261222.csv` (md5 checked), none of them in `f5_contract_types.csv`; the plan = `cells_plan` in order-book
#     mode, asserted at 126 names / 1,418 rows / 18 weekends. R109's 29 names are in no frame of the read (not cells, not "the others").
#   - The bars and funding live in their OWN root (`binance_tradfi_wide`), never `candles_5m_archive`: monthly 5m files 2026-03 … 08,
#     daily files 2026-09-01 … 14, the funding months 2026-03 … 08. September's funding comes from the exchange's `fundingRate` call
#     with endTime = 2026-09-14 23:59:59.999 — the archive's monthly September file holds F6's days, and nothing of F6 is fetched.
#   - The one new line: a plan row enters only if the name's bar that opens at T1 and the one that opens at the reopening + 1 h both
#     have volume > 0 — dropped BEFORE `build_cells`, so a dropped name is not among "the others" of that weekend either.
#   - Validity (1): the same function (`w_cells`, the volume line off — R109 had none) on R109's 29 names and bars must return +90.506.
#   - Validity (4): `price` gives a day without a cost row the name's median row (R109's rule) — a position with NO row at all (NaN)
#     voids; and `price` reads a name without funding rows as zero, so the read counts, per position, a funding stamp at or before the
#     entry bar's close and one at or after the exit bar's close: a position without both voids the read.
#   - The bar's "gross passes both": the weekend t of the gross mean ≥ 1.645 and the shuffle's gross p ≤ 0.05 (R110's reading).
#   - `wcheck` builds the cells (the labels are computed inside `build_cells`) and prints COUNTS only — no return, no label, no mean.
REG123 = "R123"
R123 = OUT / "r123"
RAW123 = Path("data/raw/external/binance_tradfi_wide")
NAMES123 = HERE / "r123_names_20261222.csv"
NAMES123_MD5 = "0861766f4ebaba6e37644ddf8b7c0ed6"
PLAN123 = {"names": 126, "cells": 1418, "weekends": 18}
T123, P123, MIN_WEEKENDS123 = 1.645, 0.05, 12
MONTHS123 = ["2026-03", "2026-04", "2026-05", "2026-06", "2026-07", "2026-08"]
SEP123 = (date(2026, 9, 1), date(2026, 9, 14))
OLD123 = 30                                                       # described: listed this many days or more before the closure


def _reg123() -> None:
    import os
    if not os.environ.get("FT2_COMMIT", ""):
        raise SystemExit(f"{REG123}: FT2_COMMIT is not set — launch from a clean tree with the commit's id (validity (0))")
    if (R123 / "read.json").exists():
        raise SystemExit(f"{REG123} is READ — {R123 / 'read.json'} exists; it is read once")
    if f"### {REG123} — REGISTERED" not in PLAN_MD.read_text() and f"— REGISTERED 2026-12-22 10:07 UTC" not in PLAN_MD.read_text():
        raise SystemExit(f"{REG123}: {PLAN_MD} carries no '### {REG123} — REGISTERED' heading — a draft is not coded against, fetched for or read")


def w_names(path: Path | str | None = None) -> pd.DataFrame:
    """The Cells line's names: the frozen file's rows (TRADIFI_PERPETUAL, EQUITY), none of them a row of F5's list."""
    import hashlib
    p = NAMES123 if path is None else Path(path)
    if path is None and hashlib.md5(p.read_bytes()).hexdigest() != NAMES123_MD5:
        raise SystemExit(f"{REG123} VOID: {p} is not the registered names file ({NAMES123_MD5})")
    d = pd.read_csv(p)
    d = d[(d.contract_type == "TRADIFI_PERPETUAL") & (d.underlying_type == "EQUITY")].copy()
    d["onboard"] = pd.to_datetime(d.onboard_date, unit="ms", utc=True)
    nm = d.rename(columns={"underlying_type": "utype"})[["symbol", "utype", "onboard"]].sort_values(["onboard", "symbol"]).reset_index(drop=True)
    both = sorted(set(nm.symbol) & set(pd.read_csv(TYPES).symbol))
    if both:
        raise SystemExit(f"{REG123} VOID: {both} are rows of F5's list — R109's names are in no number of this block")
    return nm


def w_plan(nm: pd.DataFrame, frozen: bool = True) -> pd.DataFrame:
    """R109's 18 weekends for these names (`cells_plan`, order-book mode). With the registered file the counts are the registration's."""
    p = cells_plan(nm)
    p = p[p["mode"] == "orderbook"].sort_values(["saturday", "symbol"]).reset_index(drop=True)
    got = {"names": int(p.symbol.nunique()), "cells": int(len(p)), "weekends": int(p.saturday.nunique())}
    if frozen and got != PLAN123:
        raise SystemExit(f"{REG123} VOID: the plan is {got}, registered {PLAN123}")
    return p


def w_fetch_sep_funding(symbols: list[str], root: Path | None = None, get=None) -> dict:
    """September's settlements to 2026-09-14 23:59:59.999 UTC from the exchange's own call (the monthly archive file would bring F6's
    days): one JSON a name under <root>/fundingRest/. A name whose call fails is an error — never an empty file."""
    import time as _time
    from . import archive
    root = RAW123 if root is None else root
    get = archive._get if get is None else get
    a = int(pd.Timestamp(SEP123[0], tz="UTC").value // 10**6)
    z = int(END.value // 10**6) - 1
    tot = {"ok": 0, "skip": 0, "err": 0}
    (root / "fundingRest").mkdir(parents=True, exist_ok=True)
    for s in symbols:
        f = root / "fundingRest" / f"{s}-2026-09-01_14.json"
        if f.exists():
            tot["skip"] += 1
            continue
        try:
            rows = json.loads(get(f"https://fapi.binance.com/fapi/v1/fundingRate?symbol={s}&startTime={a}&endTime={z}&limit=1000"))
            assert isinstance(rows, list) and all(a <= int(r["fundingTime"]) <= z + 1000 for r in rows) and len(rows) < 1000
        except Exception as e:                                     # noqa: BLE001
            print(f"  err fundingRate {s}: {e!r}", flush=True)
            tot["err"] += 1
            continue
        f.write_text(json.dumps([{"fundingTime": int(r["fundingTime"]), "fundingRate": r["fundingRate"]} for r in rows]))
        tot["ok"] += 1
        _time.sleep(0.25)
    return tot


def w_fetch(nm: pd.DataFrame, root: Path | None = None) -> dict:
    """The names' 5m bars (monthly 2026-03 … 08, daily 2026-09-01 … 14) and funding (the months, then September by the call) → their
    own root. A failed or corrupt file is exit 2 — nothing is read yet. No file of a day at or after 2026-09-15 is asked for."""
    from . import archive
    root = RAW123 if root is None else root
    per, tot = {}, {}
    for r in nm.itertuples():
        a = archive.fetch_monthly("klines", r.symbol, sub="5m", months=MONTHS123, root=root)
        b = archive.fetch_daily("klines", r.symbol, SEP123[0], SEP123[1], sub="5m", root=root)
        f = archive.fetch_monthly("fundingRate", r.symbol, months=MONTHS123, root=root)
        per[r.symbol] = {"months": a, "days": b, "funding": f}
        for x in (a, b, f):
            for k, v in x.items():
                tot[k] = tot.get(k, 0) + v
        print(f"{r.symbol:14s} months {a} | days {b} | funding {f}", flush=True)
    sep = w_fetch_sep_funding(list(nm.symbol), root)
    rep = {"root": str(root), "months": MONTHS123, "days": [str(SEP123[0]), str(SEP123[1])], "totals": tot, "september_funding": sep, "per_name": per}
    print("fetch totals", tot, "| September's funding by the call", sep, flush=True)
    if tot.get("err", 0) or tot.get("bad", 0) or sep["err"]:
        raise SystemExit(2)
    return rep


def w_funding(symbols: list[str], root: Path | None = None) -> pd.DataFrame:
    """The archive's months and September's call as one table (symbol, ts, rate), nothing at or after END."""
    root = RAW123 if root is None else root
    parts = [_load_f6_funding(symbols, END, root)]
    for s in symbols:
        for f in sorted((root / "fundingRest").glob(f"{s}-*.json")):
            rows = json.loads(f.read_text())
            if rows:
                parts.append(pd.DataFrame({"symbol": s, "ts": pd.to_datetime([r["fundingTime"] for r in rows], unit="ms", utc=True).round("s"),
                                           "rate": [float(r["fundingRate"]) for r in rows]}))
    out = pd.concat([p for p in parts if len(p)], ignore_index=True) if any(len(p) for p in parts) else parts[0]
    return out[out.ts < END].drop_duplicates(["symbol", "ts"], keep="last").sort_values(["symbol", "ts"]).reset_index(drop=True)


def w_volume(plan: pd.DataFrame, perp: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """The one new line: a plan row stays only with volume > 0 in the bar that opens at T1 and in the one that opens at the reopening
    + 1 h (exit (A)'s). The archive keeps flat bars; a bar that is not there has no volume."""
    V = {k: g.set_index("open_time").volume for k, g in perp.groupby("symbol")}
    keep, nobar = [], 0
    for r in plan.itertuples():
        v = V.get(r.symbol)
        if v is None:
            keep.append(False)
            nobar += 1
            continue
        keep.append(bool(float(v.get(r.reopen - LEAD, 0.0)) > 0 and float(v.get(r.reopen + EXIT_A, 0.0)) > 0))
    keep = np.array(keep, dtype=bool)
    info = {"plan_rows": int(len(plan)), "dropped": int((~keep).sum()), "of_them_names_without_any_bar": nobar,
            "share_dropped": round(float((~keep).mean()), 4) if len(plan) else None}
    return plan[keep].reset_index(drop=True), info


def w_cells(plan: pd.DataFrame, perp: pd.DataFrame, legs: pd.DataFrame, funding: pd.DataFrame, vol_line: bool = True) -> tuple[pd.DataFrame, dict]:
    """The read's ONE path from a plan and bars to priced cells with their sides: (the volume line,) `build_cells`, `price`, `sides` —
    R109's read, call for call. Run on R109's sample first (validity (1), the volume line off), then on the 126 names."""
    info = {}
    if vol_line:
        plan, info = w_volume(plan, perp)
    c = build_cells(plan, perp, closures("EQUITY", date(2025, 12, 1), END.date()))
    if c.empty:
        return c, info
    c = price(c, legs, funding)
    c["side"] = sides(c.x.to_numpy(), c.saturday.to_numpy())
    return c, info


def w_r109() -> tuple[dict, pd.DataFrame]:
    """Validity (1), before any of the 126 is priced: `w_cells` on R109's 29 names and bars returns `read.json`'s gross of book (A)."""
    import hashlib
    p = R109 / "read.json"
    md5 = hashlib.md5(p.read_bytes()).hexdigest() if p.exists() else None
    if md5 != R109_READ_MD5:
        raise SystemExit(f"{REG123} VOID (validity (1)): {p} is {md5}, R109's read is {R109_READ_MD5}")
    want = json.loads(p.read_text())["books"]["A"]
    nm = names()
    eq = list(nm.symbol[nm.utype == "EQUITY"])
    plan = cells_plan(nm)
    plan = plan[(plan.utype == "EQUITY") & (plan["mode"] == "orderbook")]
    pe = _load_perp(eq)
    fund = pd.read_parquet(FUNDING, columns=["symbol", "ts", "rate"])
    fund = fund[fund.symbol.astype(str).isin(eq) & (fund.ts < END)].assign(symbol=lambda d: d.symbol.astype(str))
    c, _ = w_cells(plan, pe, cost_rows(pe), fund, vol_line=False)
    k = book(c, "A", c.side.to_numpy())
    rep = {"read_json_md5": md5, "cells": int(len(c)), "positions": int(k["on"].sum()), "weekends": int(c.saturday.nunique()), "M_gross": float(k["gross"].mean()),
           "M_gross_read": float(want["M_gross"]), "M_net": float(k["net"].mean()), "M_net_read": float(want["M_net"])}
    rep["pass"] = bool(abs(rep["M_gross"] - rep["M_gross_read"]) <= 1e-6 and abs(rep["M_gross_read"] - R109_GROSS_A) < 1e-3)
    print(f"validity (1): the read's path on R109's sample — book (A) gross {rep['M_gross']:+.6f} against the read's {rep['M_gross_read']:+.6f} on {rep['positions']} positions, "
          f"{rep['weekends']} weekends ({rep['cells']} cells); beside: net {rep['M_net']:+.4f} against {rep['M_net_read']:+.4f} — {'PASS' if rep['pass'] else 'FAIL'}", flush=True)
    if not rep["pass"]:
        raise SystemExit(f"{REG123} VOID (validity (1)): the read's code does not reproduce R109's gross mean — none of the 126 names was priced")
    return rep, c


def w_holes(c: pd.DataFrame, legs: pd.DataFrame, funding: pd.DataFrame) -> dict:
    """Validity (4), stamps and rows only: per POSITION, a cost row (none at all = NaN from `price`; the day's own row or the name's
    median is counted beside) and a funding stamp at or before the entry bar's close and one at or after exit (A)'s bar's close."""
    pos = c[c.side != 0]
    L = set(zip(legs.symbol, legs.day))
    F = {k: pd.DatetimeIndex(g.ts) for k, g in funding.groupby("symbol")}
    no_cost, no_fund, exact, total = [], [], 0, 0
    for r in pos.itertuples():
        te, tx = r.t1 + BAR, r.ta + BAR
        if not np.isfinite(r.legsA):
            no_cost.append(f"{r.symbol} {r.saturday}")
        for t in (te, tx):
            total += 1
            exact += (r.symbol, t.normalize()) in L
        f = F.get(r.symbol)
        if f is None or not ((f <= te).any() and (f >= tx).any()):
            no_fund.append(f"{r.symbol} {r.saturday}")
    return {"positions": int(len(pos)), "no_cost_row": no_cost, "no_funding_on_both_sides": no_fund, "legs": total, "legs_with_the_days_own_cost_row": int(exact),
            "legs_at_the_names_median_row": int(total - exact), "names_with_funding_rows": int(len(F)), "pass": not no_cost and not no_fund}


def verdict123(s: dict) -> str:
    """R123's Bar line: one book, one sign."""
    if s["M_net"] > 0 and s["t_w"] >= T123 and s["p_net"] <= P123:
        return "REPLICATES"
    if s["t_w_gross"] >= T123 and s["p_gross"] <= P123 and s["M_net"] <= 0:
        return "UNDER THE COST"
    return "DOES NOT REPLICATE"


def gate123(c: pd.DataFrame, order: list, draws: int | None = None) -> dict:
    """R109's statistic (`stats`, book (A), its own seed: the MDE first, from the shuffles alone), read against R123's bar."""
    s = gate110(c, order, draws)
    s["verdict"] = verdict123(s)
    return s


def _w_frames(nm: pd.DataFrame, root: Path | None = None) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    root = RAW123 if root is None else root
    have = [s for s in nm.symbol if _ok_zips(root / "klines" / s, f"{s}-5m-*.zip")]
    perp = _load_f6(have, END, root)
    assert perp.open_time.max() < END                              # validity (2)
    return perp, cost_rows(perp), w_funding(list(nm.symbol), root)


def _w_counts(c: pd.DataFrame) -> dict:
    n = c.groupby("saturday").size()
    p = c[c.side != 0].groupby("saturday").size()
    return {"cells": int(len(c)), "names": int(c.symbol.nunique()), "weekends_with_cells": int(len(n)), "positions": int((c.side != 0).sum()),
            "weekends_with_a_book": int(len(p)), "cells_a_weekend": {str(k): int(v) for k, v in n.items()}, "positions_a_weekend": {str(k): int(v) for k, v in p.items()}}


def wfetch() -> None:
    """R123's fetch, on the work VM: after the registration's commit and not before."""
    _reg123()
    nm = w_names()
    w_plan(nm)
    R123.mkdir(parents=True, exist_ok=True)
    rep = w_fetch(nm)
    (R123 / "fetch.json").write_text(json.dumps(rep, indent=1, default=str))


def wcheck() -> None:
    """Validity (3), label-free: the fetch, the names with bars, the volume line's share, the cells and positions a weekend, the cost
    rows and the funding stamps of every position — COUNTS only. No return, no label and no mean is printed or written."""
    import os
    _reg123()
    nm = w_names()
    plan = w_plan(nm)
    perp, legs, fund = _w_frames(nm)
    last = perp.groupby("symbol").open_time.agg(["min", "max", "size"])
    c, vol = w_cells(plan, perp, legs, fund)
    cnt = _w_counts(c)
    holes = w_holes(c, legs, fund)
    fetch = json.loads((R123 / "fetch.json").read_text()) if (R123 / "fetch.json").exists() else None
    rep = {"registration": REG123, "checked_at": pd.Timestamp.now(tz="UTC").isoformat(timespec="seconds"), "commit": os.environ["FT2_COMMIT"], "plan": PLAN123,
           "fetch_totals": None if fetch is None else {"klines_and_funding": fetch["totals"], "september_funding": fetch["september_funding"]},
           "names_with_bars": int(perp.symbol.nunique()), "names_without_bars": sorted(set(nm.symbol) - set(perp.symbol)),
           "bars": int(len(perp)), "first_bar": str(perp.open_time.min()), "last_bar": str(perp.open_time.max()),
           "names_whose_last_bar_is_before_2026-09-14": sorted(last.index[last["max"] < END - pd.Timedelta(days=1)]),
           "volume_line": vol, "entering": cnt, "plan_rows_that_do_not_enter_after_the_volume_line": int(vol["plan_rows"] - vol["dropped"] - cnt["cells"]),
           "validity_4": holes, "validity_5_weekends_with_a_book": cnt["weekends_with_a_book"]}
    rep["pass"] = bool(fetch is not None and holes["pass"] and cnt["weekends_with_a_book"] >= MIN_WEEKENDS123)
    R123.mkdir(parents=True, exist_ok=True)
    (R123 / "check.json").write_text(json.dumps(rep, indent=1, default=str))
    print(json.dumps(rep, indent=1, default=str))
    print(f"\n{REG123} check (no return read): {'PASS' if rep['pass'] else 'NOT PASSED — the read would void or not be read; nothing is spent'}", flush=True)


def _w_dollars(c: pd.DataFrame, perp: pd.DataFrame) -> np.ndarray:
    """Per cell: the dollars traded from the close to the reopening (quote volume of the bars inside)."""
    Q = {k: g.set_index("open_time").quote_volume.sort_index() for k, g in perp.groupby("symbol")}
    return np.array([float(Q[r.symbol].loc[r.t0:r.t1 + LEAD - BAR].sum()) for r in c.itertuples()])


def w_described(c: pd.DataFrame, perp: pd.DataFrame, nm: pd.DataFrame, order: list, c109: pd.DataFrame) -> dict:
    """No gate. Every row is the registered book's own positions cut another way (`_mrow`: gross, net of fee, net of all, weekend t)."""
    from scipy.stats import spearmanr
    d = {}
    first = set(order[: (len(order) + 1) // 2])
    h = c.saturday.isin(first).to_numpy()
    d["first_half_of_the_weekends"], d["second_half"] = _mrow(c[h].reset_index(drop=True)), _mrow(c[~h].reset_index(drop=True))
    hol = c.holiday.to_numpy()
    d["holiday_weekends"], d["plain_weekends"] = _mrow(c[hol].reset_index(drop=True)), _mrow(c[~hol].reset_index(drop=True))
    age = (c.t0 - c.symbol.map(nm.set_index("symbol").onboard)).dt.days.to_numpy()
    d[f"listed_{OLD123}_days_or_more_before_the_closure"], d["younger"] = _mrow(c[age >= OLD123].reset_index(drop=True)), _mrow(c[age < OLD123].reset_index(drop=True))
    usd = _w_dollars(c, perp)
    on = c.side.to_numpy() != 0
    hi = usd >= np.median(usd[on])
    d["positions_more_weekend_dollars"], d["positions_fewer_weekend_dollars"] = _mrow(c[hi].reset_index(drop=True)), _mrow(c[~hi].reset_index(drop=True))
    d["weekend_dollars_a_position_median"] = round(float(np.median(usd[on])), 0)
    d["book_B_exit"] = _mrow(c, "B")
    d["rank_corr_x_hA"] = round(float(spearmanr(c.x, c.hA).statistic), 4)
    d["rank_corr_by_weekend_hA"] = round(float(np.mean([spearmanr(g.x, g.hA).statistic for _, g in c.groupby("saturday") if len(g) >= MIN_N])), 4)
    d["leg_bps_median_of_the_positions"] = round(float(c.legsA[on].median() / 2), 1)
    d["R109s_156_positions"] = _mrow(c109)
    cols = ["symbol", "saturday", "hA", "legsA", "fundA", "side"]
    d["pooled_with_R109 (two samples of the same weeks — not a statistic of either)"] = _mrow(pd.concat([c109[cols], c[cols]], ignore_index=True))
    return d


def wread() -> None:
    """R123, ONCE: validity (0)–(5), the MDE, book (A) against the bar, then the described rows → output/tradfi/r123/. No ledger row."""
    import os
    _reg123()
    commit = os.environ["FT2_COMMIT"]
    chk = json.loads((R123 / "check.json").read_text()) if (R123 / "check.json").exists() else None
    if chk is None or not chk.get("pass"):
        raise SystemExit(f"{REG123}: the label-free check ({R123 / 'check.json'}) is missing or did not pass — validity (3) comes BEFORE the read")
    nm = w_names()
    plan = w_plan(nm)
    order = sorted(plan.saturday.unique())
    print(f"{REG123}: commit {commit}; {len(nm)} names, {len(plan)} plan rows on {len(order)} weekends (the registration's); the check of {chk['checked_at']} at {chk['commit']} passed", flush=True)
    v1, c109 = w_r109()
    perp, legs, fund = _w_frames(nm)
    print(f"validity (2): the last bar read {perp.open_time.max()} — before {END:%Y-%m-%d} (asserted); {perp.symbol.nunique()} names with bars", flush=True)
    c, vol = w_cells(plan, perp, legs, fund)
    cnt = _w_counts(c)
    print(f"  the volume line dropped {vol['dropped']} of {vol['plan_rows']} plan rows; ENTER {cnt['cells']} cells ({cnt['names']} names) on {cnt['weekends_with_cells']} weekends; "
          f"positions {cnt['positions']} on {cnt['weekends_with_a_book']} weekends", flush=True)
    holes = w_holes(c, legs, fund)
    print(f"validity (4): positions without a cost row {len(holes['no_cost_row'])}, without funding on both sides of the hold {len(holes['no_funding_on_both_sides'])}; "
          f"legs at the day's own cost row {holes['legs_with_the_days_own_cost_row']} of {holes['legs']}", flush=True)
    if not holes["pass"]:
        raise SystemExit(f"{REG123} VOID (validity (4)): {holes['no_cost_row'][:5]} {holes['no_funding_on_both_sides'][:5]} — a hole is never read as zero; no return was read")
    R123.mkdir(parents=True, exist_ok=True)
    rec = {"registration": REG123, "read_at": pd.Timestamp.now(tz="UTC").isoformat(timespec="seconds"), "commit": commit, "names_md5": NAMES123_MD5, "plan": PLAN123,
           "validity_1": v1, "volume_line": vol, "entering": cnt, "validity_4": holes, "weekends": [str(w) for w in order]}
    if cnt["weekends_with_a_book"] < MIN_WEEKENDS123:
        rec["verdict"] = "NOT READ"
        (R123 / "read.json").write_text(json.dumps(rec, indent=1, default=str))
        print(f"\n{REG123} — **NOT READ** (validity (5)): {cnt['weekends_with_a_book']} weekends with a book, {MIN_WEEKENDS123} needed; no return was read")
        return
    c.to_parquet(R123 / "cells.parquet", index=False)
    print("the MDE, before M:", flush=True)
    s = gate123(c, order)
    line = s["verdict"]
    print(f"  book (A) — **{line}**: net of all {s['M_net']:+.1f} bps a position (fee only {s['M_fee']:+.1f}, gross {s['M_gross']:+.1f}) on {s['positions']} positions, {s['weekends']} weekends; "
          f"t_w {s['t_w']:+.2f} (se {s['se_w']:.1f}), the gross's t_w {s['t_w_gross']:+.2f}; shuffle: net u {s['u_net']:+.2f} p {s['p_net']:.4f}, gross u {s['u_gross']:+.2f} p {s['p_gross']:.4f}; "
          f"halves gross {s['half1_gross']:+.1f} / {s['half2_gross']:+.1f}", flush=True)
    rec.update({"verdict": line, "book_A": s, "beta": {"median": float(c.beta.median()), "p05": float(c.beta.quantile(0.05)), "p95": float(c.beta.quantile(0.95))},
                "leg_bps_median": float(legs.leg.median())})
    (R123 / "read.json").write_text(json.dumps(rec, indent=1, default=str))
    print(f"\n{REG123} READ — the line: **{line}**", flush=True)
    try:
        rec["described"] = w_described(c, perp, nm, order, c109)
    except Exception as e:                                         # noqa: BLE001 — the described rows carry no gate
        rec["described_error"] = repr(e)[:400]
    (R123 / "read.json").write_text(json.dumps(rec, indent=1, default=str))
    print("described (no gate):", json.dumps(rec.get("described", rec.get("described_error")), indent=1, default=str), flush=True)


ACTIONS.update({"wfetch": wfetch, "wcheck": wcheck, "wread": wread})


# ================================================================================================ R110 — AMENDMENT (the EQUITY names outside F6's list, described rows only) — PLAN §8, registered 2026-12-22 12:45 UTC
# `ft2 tradfi xread`: ONCE, in R91's session, a soft step after `f6_r121`. DESCRIBED rows — no gate, no bar, no verdict word, no ledger
# row. Nothing above this line is edited: `w_volume`, `build_cells`, `price110`, `sides`, `book` and `n_fund_ok` are called as they are.
# What the registration left to the code, written before any bar, quote or funding row of these names on an F6 day:
#   - The names: `r110x_contracts_20261222.csv` (the 215 TRADIFI_PERPETUAL / EQUITY / USDT rows of the exchangeInfo saved 2026-12-22,
#     md5 d26aff04…) and the same rows of exchangeInfo as it answers in the session, whatever the status, LESS every symbol of F6's
#     contract-type file. A failed call voids the step before any bar (it can be relaunched: nothing is spent).
#   - The fetch, into this block's own root: monthly 5m files from the month the first betas reach back to, the last month by daily
#     files to the fold's last day, the funding months before the last one, and the last month's settlements by the exchange's
#     `fundingRate` call with endTime = F6's end − 1 ms. No file of a day at or after F6's end is asked for.
#   - The two lines that drop a plan row BEFORE the feature, in this order: R123's volume line, then the funding clause (`n_fund_ok` on
#     the hold of book (A): the entry bar's close → exit (A)'s bar's close). A dropped name is not among "the others" of that weekend.
#   - Validity (1): the same path with both lines off and no quote (R109 had neither) on R109's sample must return +90.506.
#   - Validity (2): the FAQ is not fetched again — the cut is R110's own (`r110/read.json`), or FT2_R110_FAQ after a void of R110.
#   - The order: R110's row in the ledger first (after a VOID of R110: FT2_R110X_R110=void, a person's word).
#   - The standing quote: for a leg with no recorder row inside its bar, the name's last row polled before the bar's close and not
#     before the weekend's window (entry − 30 min). The reprice puts that row at the bar's open and calls `price110` again — the legs
#     and the hedge then read it as the bar's quote. The sides do not move (no quote is in the feature).
#   - Row (6)'s "showed at the touch": the leg's quote inside its bar, else its standing quote; a leg with neither is in "the rest".
#   - The counts (validity (5)) are printed and written BEFORE any return is computed into a row; `cells.parquet` and `read.json` are
#     written together at the end, so a crash in between leaves nothing that was looked at.
REGX = "R110's AMENDMENT (the names outside F6's list)"
HEAD_X = "R110 — AMENDMENT (the EQUITY names outside F6's list, described rows only) — REGISTERED"
RX = OUT / "r110x"
RAWX = Path("data/raw/external/binance_tradfi_outside")
LISTX, LISTX_MD5 = HERE / "r110x_contracts_20261222.csv", "d4560b1dbc2df44b941f10fe261280f9"
R123_BESIDE = {"positions": 418, "weekends": 17, "M_gross": 106.2, "M_fee": 96.2, "M_net": 63.5, "se_w": 9.2, "t_w": 7.29}        # R123's Result, as written
XCOLS = ["symbol", "contract_type", "underlying_type", "quote", "onboard_date", "status"]


def _regx() -> str:
    import os
    commit = os.environ.get("FT2_COMMIT", "")
    if not commit:
        raise SystemExit(f"{REGX}: FT2_COMMIT is not set — launch from a clean tree with the commit's id (validity (0))")
    if (RX / "read.json").exists():
        raise SystemExit(f"{REGX} is READ — {RX / 'read.json'} exists; it is read once")
    if HEAD_X not in PLAN_MD.read_text(encoding="utf-8"):
        raise SystemExit(f"{REGX}: {PLAN_MD} does not carry '{HEAD_X}' — a DRAFT is not fetched for or read")
    return commit


def x_session_list(get=None) -> pd.DataFrame:
    """exchangeInfo as it answers in the session: the stock-type contracts, saved under RULES. A failed call raises."""
    from . import archive
    S = json.loads((archive._get if get is None else get)("https://fapi.binance.com/fapi/v1/exchangeInfo"))["symbols"]
    rows = [{"symbol": s["symbol"], "contract_type": s.get("contractType"), "underlying_type": s.get("underlyingType"), "quote": s.get("quoteAsset"),
             "onboard_date": s.get("onboardDate"), "status": s.get("status")} for s in S if s.get("contractType") == "TRADIFI_PERPETUAL"]
    RULES.mkdir(parents=True, exist_ok=True)
    (RULES / f"exchangeinfo_tradfi_{pd.Timestamp.now('UTC'):%Y%m%d}_r110x.json").write_text(json.dumps(rows, indent=0))
    return pd.DataFrame(rows, columns=XCOLS)


def x_names(session: pd.DataFrame | None = None, types: Path | str | None = None, frozen: Path | str | None = None) -> tuple[pd.DataFrame, dict]:
    """The Cells line's names: the EQUITY / USDT stock perpetuals of the 2026-12-22 list or of the session's, whatever the status, that
    are NOT a row of F6's contract-type file → symbol, utype, onboard, new (listed after 2026-12-22); and the counts."""
    import hashlib
    p = LISTX if frozen is None else Path(frozen)
    if frozen is None and hashlib.md5(p.read_bytes()).hexdigest() != LISTX_MD5:
        raise SystemExit(f"{REGX} VOID: {p} is not the registered list ({LISTX_MD5})")
    if types is None:
        from . import f6
        types = f6.TYPES_CSV
    d = pd.read_csv(p)[XCOLS].assign(new=False)
    if session is not None and len(session):
        d = pd.concat([d, session[~session.symbol.isin(set(d.symbol))][XCOLS].assign(new=True)], ignore_index=True)
    d = d[(d.contract_type == "TRADIFI_PERPETUAL") & (d.underlying_type == "EQUITY") & (d.quote == "USDT")].copy()
    inside = set(pd.read_csv(types).symbol)
    info = {"stock_perpetuals_in_usdt": int(len(d)), "of_them_listed_after_2026-12-22": int(d.new.sum()), "of_them_rows_of_F6s_file": sorted(set(d.symbol) & inside)}
    d = d[~d.symbol.isin(inside)].copy()
    d["onboard"] = pd.to_datetime(d.onboard_date.astype("int64"), unit="ms", utc=True)
    nm = d.rename(columns={"underlying_type": "utype"})[["symbol", "utype", "onboard", "new"]].sort_values(["onboard", "symbol"]).reset_index(drop=True)
    info["outside_F6s_list"] = int(len(nm))
    return nm, info


def x_fetch_rest_funding(symbols: list[str], a: pd.Timestamp, end: pd.Timestamp, root: Path | None = None, get=None) -> dict:
    """The last month's settlements from `a` to `end` − 1 ms by the exchange's own call (the archive's monthly file of that month holds
    the days after F6's end): one JSON a name under <root>/fundingRest/. A name whose call fails is an error — never an empty file."""
    import time as _time
    from . import archive
    root = RAWX if root is None else root
    get = archive._get if get is None else get
    lo, hi = int(a.value // 10**6), int(end.value // 10**6) - 1
    tot = {"ok": 0, "skip": 0, "err": 0}
    (root / "fundingRest").mkdir(parents=True, exist_ok=True)
    for s in symbols:
        f = root / "fundingRest" / f"{s}-{a:%Y%m%d}_{end - pd.Timedelta(days=1):%Y%m%d}.json"
        if f.exists():
            tot["skip"] += 1
            continue
        try:
            rows = json.loads(get(f"https://fapi.binance.com/fapi/v1/fundingRate?symbol={s}&startTime={lo}&endTime={hi}&limit=1000"))
            assert isinstance(rows, list) and all(lo <= int(r["fundingTime"]) <= hi for r in rows) and len(rows) < 1000
        except Exception as e:                                     # noqa: BLE001
            print(f"  err fundingRate {s}: {e!r}", flush=True)
            tot["err"] += 1
            continue
        f.write_text(json.dumps([{"fundingTime": int(r["fundingTime"]), "fundingRate": r["fundingRate"]} for r in rows]))
        tot["ok"] += 1
        _time.sleep(0.25)
    return tot


def x_fetch(nm: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp, root: Path | None = None) -> dict:
    """Validity (3): the names' 5m bars (monthly files, the last month by daily files to the fold's last day) and funding (the months
    before the last, then the last month by the call) → this block's own root. A failed or corrupt file is exit 2 — nothing is read yet."""
    from . import archive
    root = RAWX if root is None else root
    last = (end - pd.Timedelta(days=1)).date()
    months = [m for m in archive.months_between((start - pd.Timedelta(days=45)).date(), last) if m < f"{last:%Y-%m}"]
    fmonths = [m for m in archive.months_between(start.date(), last) if m < f"{last:%Y-%m}"]
    per, tot = {}, {}
    for r in nm.itertuples():
        a = archive.fetch_monthly("klines", r.symbol, sub="5m", months=months, root=root)
        b = archive.fetch_daily("klines", r.symbol, last.replace(day=1), last, sub="5m", root=root)
        f = archive.fetch_monthly("fundingRate", r.symbol, months=fmonths, root=root)
        per[r.symbol] = {"months": a, "days": b, "funding": f}
        for x in (a, b, f):
            for k, v in x.items():
                tot[k] = tot.get(k, 0) + v
        print(f"{r.symbol:14s} months {a} | days {b} | funding {f}", flush=True)
    rest = x_fetch_rest_funding(list(nm.symbol), pd.Timestamp(last.replace(day=1), tz="UTC"), end, root)
    asked_late = int(sum(m >= f"{end:%Y-%m}" for m in months + fmonths) + (last >= end.date()))
    rep = {"root": str(root), "months": [months[0], months[-1]], "days": [str(last.replace(day=1)), str(last)], "funding_months": [fmonths[0], fmonths[-1]],
           "totals": tot, "last_months_funding_by_the_call": rest, "files_of_a_day_at_or_after_the_folds_end_asked_for": asked_late, "per_name": per}
    print("fetch totals", tot, "| the last month's funding by the call", rest, f"| files of a day at or after {end:%Y-%m-%d} asked for (must be 0): {asked_late}", flush=True)
    if tot.get("err", 0) or tot.get("bad", 0) or rest["err"] or asked_late:
        raise SystemExit(2)
    return rep


def x_funding(symbols: list[str], end: pd.Timestamp, root: Path | None = None) -> pd.DataFrame:
    """The archive's months and the last month's call as one table (symbol, ts, rate), a stamp once, nothing at or after `end`."""
    root = RAWX if root is None else root
    parts = [_load_f6_funding(symbols, end, root)]
    for s in symbols:
        for f in sorted((root / "fundingRest").glob(f"{s}-*.json")):
            rows = json.loads(f.read_text())
            if rows:
                parts.append(pd.DataFrame({"symbol": s, "ts": pd.to_datetime([r["fundingTime"] for r in rows], unit="ms", utc=True).round("s"),
                                           "rate": [float(r["fundingRate"]) for r in rows]}))
    out = pd.concat([p for p in parts if len(p)], ignore_index=True) if any(len(p) for p in parts) else parts[0]
    return out[out.ts < end].drop_duplicates(["symbol", "ts"], keep="last").sort_values(["symbol", "ts"]).reset_index(drop=True)


def x_fund_line(plan: pd.DataFrame, funding: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Validity (4): a plan row stays only if its name has a stamp within one funding interval before the entry bar's close and no stamp
    due inside book (A)'s hold is missing (`n_fund_ok`) — stamps only, no price. Dropped BEFORE the feature, counted, never zero."""
    F = {k: pd.DatetimeIndex(g.ts).sort_values() for k, g in funding.groupby("symbol")}
    keep = np.array([(r.symbol in F) and n_fund_ok(F[r.symbol], r.reopen - LEAD + BAR, r.reopen + EXIT_A + BAR) for r in plan.itertuples()], dtype=bool)
    gone = plan[~keep]
    info = {"plan_rows": int(len(plan)), "dropped": int((~keep).sum()), "names_without_any_funding_row": sorted(set(plan.symbol) - set(F)),
            "dropped_rows_a_name": {k: int(v) for k, v in gone.groupby("symbol").size().sort_values(ascending=False).head(20).items()}}
    return plan[keep].reset_index(drop=True), info


def x_build(plan: pd.DataFrame, perp: pd.DataFrame, cal: pd.DataFrame, funding: pd.DataFrame, vol_line: bool = True, fund_line: bool = True) -> tuple[pd.DataFrame, dict]:
    """(The volume line, the funding line,) `build_cells` — the cells before any price of theirs."""
    info = {}
    if vol_line:
        plan, info["volume_line"] = w_volume(plan, perp)
    if fund_line:
        plan, info["funding_line"] = x_fund_line(plan, funding)
    return build_cells(plan, perp, cal), info


def x_price(c0: pd.DataFrame, legs: pd.DataFrame, funding: pd.DataFrame, Q: dict | None = None, recorder_from: date = RECORDER_FROM) -> pd.DataFrame:
    """R110's pricing and R109's sides on built cells — `cells110`'s two last calls."""
    if c0.empty:
        return c0
    c = price110(c0, legs, funding, Q or {}, recorder_from)
    c["side"] = sides(c.x.to_numpy(), c.saturday.to_numpy())
    return c


def x_r109() -> dict:
    """Validity (1), before any of these names is priced: this block's path (both lines off, no quote) on R109's 29 names and bars."""
    import hashlib
    p = R109 / "read.json"
    md5 = hashlib.md5(p.read_bytes()).hexdigest() if p.exists() else None
    if md5 != R109_READ_MD5:
        raise SystemExit(f"{REGX} VOID (validity (1)): {p} is {md5}, R109's read is {R109_READ_MD5}")
    want = json.loads(p.read_text())["books"]["A"]
    nm = names()
    eq = list(nm.symbol[nm.utype == "EQUITY"])
    plan = cells_plan(nm)
    plan = plan[(plan.utype == "EQUITY") & (plan["mode"] == "orderbook")]
    pe = _load_perp(eq)
    fund = pd.read_parquet(FUNDING, columns=["symbol", "ts", "rate"])
    fund = fund[fund.symbol.astype(str).isin(eq) & (fund.ts < END)].assign(symbol=lambda d: d.symbol.astype(str))
    c0, _ = x_build(plan, pe, closures("EQUITY", date(2025, 12, 1), END.date()), fund, vol_line=False, fund_line=False)
    c = x_price(c0, cost_rows(pe), fund)
    k = book(c, "A", c.side.to_numpy())
    rep = {"read_json_md5": md5, "cells": int(len(c)), "positions": int(k["on"].sum()), "weekends": int(c.saturday.nunique()), "M_gross": float(k["gross"].mean()),
           "M_gross_read": float(want["M_gross"])}
    rep["pass"] = bool(abs(rep["M_gross"] - rep["M_gross_read"]) <= 1e-6 and abs(rep["M_gross_read"] - R109_GROSS_A) < 1e-3)
    print(f"validity (1): this block's path on R109's sample — book (A) gross {rep['M_gross']:+.6f} against the read's {rep['M_gross_read']:+.6f} on {rep['positions']} positions, "
          f"{rep['weekends']} weekends — {'PASS' if rep['pass'] else 'FAIL'}", flush=True)
    if not rep["pass"]:
        raise SystemExit(f"{REGX} VOID (validity (1)): the code does not reproduce R109's gross mean — none of these names was fetched or priced")
    return rep


def x_cut() -> tuple[date | None, str]:
    """Validity (2): R110's own FAQ word — the Saturday from which the weekends are printed apart, or None."""
    import os
    p = R110 / "read.json"
    if p.exists():
        cut = (json.loads(p.read_text()).get("validity_2") or {}).get("cut")
        return (date.fromisoformat(str(cut)[:10]) if cut else None), "R110's read"
    word = os.environ.get("FT2_R110_FAQ", "").strip()
    if word and word.lower() != "none":
        return date.fromisoformat(word), "FT2_R110_FAQ"
    return None, "no word (R110 has no read.json; FT2_R110_FAQ is not a date)"


def x_standing(Q: dict, c0: pd.DataFrame, recorder_from: date = RECORDER_FROM) -> tuple[dict, pd.DataFrame]:
    """Row (4). Per recorder-weekend cell and bar (e = entry, A = exit (A)) WITHOUT a row polled inside the bar: the name's last row
    polled before the bar's close and not before the weekend's window (entry − 30 min) — the recorder writes a row only when the quote's
    stamp changes, so that row still stands. Returns the quotes with each such row repeated at its bar's open (for `price110`), and one
    line a leg: symbol, saturday, bar, found, age_s (the bar's close − the poll), half, bid_usd, ask_usd."""
    add, rows = {}, []
    for r in c0.itertuples():
        if r.saturday < recorder_from:
            continue
        q = Q.get(r.symbol)
        for k, t in (("e", r.t1), ("A", r.ta)):
            if quote_bar(Q, r.symbol, t) is not None:
                continue
            row = {"symbol": r.symbol, "saturday": r.saturday, "bar": k, "found": False, "age_s": np.nan, "half": np.nan, "bid_usd": np.nan, "ask_usd": np.nan}
            if q is not None:
                i = q.index.searchsorted(t + BAR, side="left") - 1
                if i >= 0 and q.index[i] >= r.t1 - pd.Timedelta(minutes=30):
                    last = q.iloc[i]
                    row.update(found=True, age_s=float((t + BAR - q.index[i]).total_seconds()), half=float(last.half), bid_usd=float(last.bid_usd), ask_usd=float(last.ask_usd))
                    add.setdefault(r.symbol, {})[t] = (float(last.mid), float(last.half), float(last.bid_usd), float(last.ask_usd))
            rows.append(row)
    Q2 = dict(Q)
    for s, v in add.items():
        extra = pd.DataFrame.from_dict(v, orient="index", columns=["mid", "half", "bid_usd", "ask_usd"])
        extra.index = pd.DatetimeIndex(extra.index, name=Q[s].index.name)
        Q2[s] = pd.concat([Q[s], extra]).sort_index()
    st = pd.DataFrame(rows, columns=["symbol", "saturday", "bar", "found", "age_s", "half", "bid_usd", "ask_usd"])
    return Q2, st


def _xq(v) -> dict | None:
    v = np.asarray(v, dtype=float)
    v = v[np.isfinite(v)]
    return {f"p{int(k * 100):02d}": round(float(np.quantile(v, k)), 2) for k in (0.25, 0.5, 0.75)} if len(v) else None


def _xrow(c: pd.DataFrame) -> dict:
    """One printed row of book (A): positions, weekends, the means a position (gross, net of fee, net of all), the weekend standard error
    of the net and its t, the gross's t. Numbers, no word."""
    on = c.side.to_numpy() != 0 if len(c) else np.zeros(0, dtype=bool)
    if not on.any():
        return {"cells": int(len(c)), "positions": 0}
    k = book(c, "A", c.side.to_numpy())
    m, se, nw = _tw(k["net"], k["week"])
    gm, gse, _ = _tw(k["gross"], k["week"])
    ok = lambda a, b: round(a / b, 2) if b and b > 0 else None     # noqa: E731
    return {"cells": int(len(c)), "positions": int(on.sum()), "weekends": nw, "M_gross": round(float(k["gross"].mean()), 1), "M_fee": round(float(k["fee"].mean()), 1),
            "M_net": round(float(k["net"].mean()), 1), "se_w": round(se, 1) if np.isfinite(se) else None, "t_w": ok(m, se), "t_w_gross": ok(gm, gse)}


def _xtouch(p: pd.DataFrame, k: str) -> np.ndarray:
    """The USD at the touch on the side the order takes: at the entry a SELL hits the bid and a BUY lifts the ask; at the exit the reverse."""
    s = p.side.to_numpy()
    sell_takes, buy_takes = ("bid_usd", "ask_usd") if k == "e" else ("ask_usd", "bid_usd")
    return np.where(s < 0, p[f"{sell_takes}_{k}"].to_numpy(), p[f"{buy_takes}_{k}"].to_numpy())


def _xshare(v: np.ndarray, under: float) -> float | None:
    v = v[np.isfinite(v)]
    return round(float((v < under).mean()), 3) if len(v) else None


def x_rows(c: pd.DataFrame, c_st: pd.DataFrame, st: pd.DataFrame, perp: pd.DataFrame, cut: date | None = None, r110: dict | None = None,
           recorder_from: date = RECORDER_FROM) -> dict:
    """The registration's rows (1)–(6). `c`: every entered cell, priced as registered, with its side; `c_st`: the same cells priced with
    the standing quote in place of the proxy (the same order of rows); `st`: `x_standing`'s lines."""
    d = {}
    sub = lambda m, f=c: f[np.asarray(m, dtype=bool)].reset_index(drop=True)       # noqa: E731
    sat = c.saturday.to_numpy()
    rec = np.array([s >= recorder_from for s in sat])
    # (1)
    d["1_book_A_on_all_weekends"] = _xrow(c)
    d["1_beside_R123_same_rule_R109s_weekends"] = R123_BESIDE
    d["1_beside_R110s_own_rows_never_pooled"] = r110
    # (2)
    d["2_recorder_weekends"], d["2_weekends_before_the_recorder"] = _xrow(sub(rec)), _xrow(sub(~rec))
    hol = c.holiday.to_numpy()
    d["2_holiday_weekends"], d["2_plain_weekends"] = _xrow(sub(hol)), _xrow(sub(~hol))
    if cut is not None:
        late = np.array([s >= cut for s in sat])
        d["2_weekends_from_the_rule_change"], d["2_weekends_before_the_rule_change"] = _xrow(sub(late)), _xrow(sub(~late))
    p = c[c.side != 0].reset_index(drop=True)
    s = p.side.to_numpy()
    gu = s * p.rA.to_numpy()
    nu = gu - 2 * FEE_BPS - p.legs110A.to_numpy() - s * p.fundA.to_numpy()
    m, se, _ = _tw(nu, p.saturday.to_numpy())
    d["2_without_the_hedge"] = {"positions": int(len(p)), "M_gross": round(float(gu.mean()), 1), "M_net": round(float(nu.mean()), 1), "se_w": round(se, 1) if np.isfinite(se) else None,
                                "t_w": round(m / se, 2) if se and se > 0 else None}
    in123, in_f5 = set(pd.read_csv(NAMES123).symbol), set(pd.read_csv(TYPES).symbol)
    g123, g109 = c.symbol.isin(in123).to_numpy(), c.symbol.isin(in_f5).to_numpy()
    d["2_R123s_126_names"], d["2_names_listed_after_R109s_weekends"] = _xrow(sub(g123)), _xrow(sub(~g123 & ~g109))
    d["2_R109s_names_that_F6s_list_does_not_hold"] = _xrow(sub(g109))
    # (3)
    pr = p[np.array([x >= recorder_from for x in p.saturday], dtype=bool)].reset_index(drop=True)
    for k, lab in (("e", "3_entry_legs_on_recorder_weekends"), ("A", "3_exit_legs_on_recorder_weekends")):
        t = _xtouch(pr, k) if len(pr) else np.zeros(0)
        have = int(np.isfinite(pr[f"half_{k}"]).sum()) if len(pr) else 0
        d[lab] = {"legs": int(len(pr)), "with_a_quote_inside_the_bar": have, "share": round(have / len(pr), 3) if len(pr) else None,
                  "half_spread_bps": _xq(pr[f"half_{k}"]) if len(pr) else None, "touch_usd": _xq(t), "touch_under_10000_share": _xshare(t, NOTIONAL),
                  "touch_under_1000_share": _xshare(t, 1000.0)}
    # (4)
    side_of = {(a, b): v for a, b, v in zip(p.symbol, p.saturday, p.side)}
    sp = st[[(a, b) in side_of for a, b in zip(st.symbol, st.saturday)]].copy() if len(st) else st
    if len(sp):
        sv = np.array([side_of[(a, b)] for a, b in zip(sp.symbol, sp.saturday)])
        entry = (sp.bar == "e").to_numpy()
        sp["touch"] = np.where((sv < 0) == entry, sp.bid_usd, sp.ask_usd)                  # the side the order takes (a SELL: the bid at the entry, the ask at the exit)
    for k, lab in (("e", "4_entry_legs_without_a_quote_inside_the_bar"), ("A", "4_exit_legs_without_a_quote_inside_the_bar")):
        g = sp[sp.bar == k] if len(sp) else sp
        f = g[g.found] if len(g) else g
        d[lab] = {"legs": int(len(g)), "with_a_standing_quote": int(len(f)), "age_s": _xq(f.age_s) if len(f) else None, "half_spread_bps": _xq(f.half) if len(f) else None,
                  "touch_usd": _xq(f.touch) if len(f) else None, "touch_under_10000_share": _xshare(f.touch.to_numpy(), NOTIONAL) if len(f) else None,
                  "touch_under_1000_share": _xshare(f.touch.to_numpy(), 1000.0) if len(f) else None}
    d["4_book_A_with_the_standing_quote_in_place_of_the_proxy"] = _xrow(c_st)
    d["4_the_same_on_recorder_weekends"] = _xrow(sub(rec, c_st))
    # (5)
    V = {k: g.set_index("open_time").quote_volume.sort_index() for k, g in perp.groupby("symbol")}
    ue = np.array([float(V[a].get(t, np.nan)) for a, t in zip(p.symbol, p.t1)])
    ux = np.array([float(V[a].get(t, np.nan)) for a, t in zip(p.symbol, p.ta)])
    lo = np.minimum(ue, ux)
    d["5_dollars_traded_in_the_fill_bars"] = {"positions": int(len(p)), "entry_bar_usd": _xq(ue), "exit_bar_usd": _xq(ux), "share_entry_bar_under_the_order": _xshare(ue, NOTIONAL),
                                              "share_either_bar_under_the_order": _xshare(lo, NOTIONAL), "share_either_bar_under_100000": _xshare(lo, 100_000.0)}
    # (6)
    ps = c_st[c_st.side != 0].reset_index(drop=True)                                       # the same positions; its quote columns: inside the bar, else standing
    rs = np.array([x >= recorder_from for x in ps.saturday], dtype=bool)
    te, tx = _xtouch(ps, "e"), _xtouch(ps, "A")
    both = rs & np.isfinite(te) & np.isfinite(tx) & (te >= NOTIONAL) & (tx >= NOTIONAL)
    d["6_both_legs_showed_the_order_at_the_touch"], d["6_the_rest_on_recorder_weekends"] = _xrow(sub(both, p)), _xrow(sub(rs & ~both, p))
    d["6_positions_with_a_leg_without_any_quote"] = int((rs & ~(np.isfinite(te) & np.isfinite(tx))).sum())
    return d


def xread() -> None:
    """R110's AMENDMENT, ONCE, in R91's session after R110's row: the guards, the names and the counts, validity (1) and (2), the fetch,
    the cells, the counts-only print, then the rows → output/tradfi/r110x/. No gate, no ledger row."""
    import os
    from . import backtest as bt
    from . import f6
    commit = _regx()
    f6._after("tradfi xread")
    r = pd.read_csv(bt.READS) if bt.READS.exists() else pd.DataFrame(columns=["registration", "fold"])
    word = os.environ.get("FT2_R110X_R110", "").strip().lower()
    if not (r["registration"] == REG110).any() and word != "void":
        raise SystemExit(f"{REGX} is read after R110: no {REG110} row in {bt.READS} (after a VOID of R110: FT2_R110X_R110=void in the launch line, a person's word)")
    lists = f6.frozen()
    start, end = f6.START, f6.END
    cal = closures("EQUITY", date(2025, 12, 1), end.date())
    fold_w = cal[(cal.close >= start) & (cal.reopen + EXIT_A + BAR <= end)]
    if len(fold_w) != WEEKENDS110:
        raise SystemExit(f"{REGX} VOID: the calendar gives {len(fold_w)} weekends in F6, registered {WEEKENDS110}")
    try:
        session = x_session_list()
    except Exception as e:                                         # noqa: BLE001
        raise SystemExit(f"{REGX} VOID before any bar: exchangeInfo did not answer ({e!r}) — nothing is spent; relaunch")
    nm, ninfo = x_names(session)
    if nm.empty:
        raise SystemExit(f"{REGX} VOID: no US stock perpetual outside {f6.TYPES_CSV}")
    plan = f6_plan(nm, start, end)
    order = sorted(plan.saturday.unique())
    RX.mkdir(parents=True, exist_ok=True)
    print(f"{REGX}: commit {commit}; lists {lists}; {json.dumps(ninfo)}; {len(nm)} names outside F6's list; cells planned {len(plan)} on {len(order)} weekends "
          f"({order[0]} … {order[-1]}) — printed before any bar of theirs is fetched\n  names: {', '.join(nm.symbol)}", flush=True)
    v1 = x_r109()
    cut, basis = x_cut()
    print(f"validity (2): {basis}; " + (f"the weekends from {cut} are printed apart" if cut else "no dated rule change — no weekend is printed apart"), flush=True)
    fetch = x_fetch(nm, start, end)
    have = [s for s in nm.symbol if _ok_zips(RAWX / "klines" / s, f"{s}-5m-*.zip")]
    perp = _load_f6(have, end, RAWX)
    legs, fund = cost_rows(perp), x_funding(list(nm.symbol), end, RAWX)
    Q, qinfo = load_quotes(list(nm.symbol), quote_windows(plan))
    c0, lines = x_build(plan, perp, cal, fund)
    if c0.empty:
        raise SystemExit(f"{REGX} VOID: no cell enters")
    c = x_price(c0, legs, fund, Q)
    on = c.side.to_numpy() != 0
    if not on.any():
        raise SystemExit(f"{REGX} VOID: no weekend with {MIN_N} entered cells")
    if c.legsA[on].isna().any():
        raise SystemExit(f"{REGX} VOID: {int(c.legsA[on].isna().sum())} positions without a cost row")
    Q2, st = x_standing(Q, c0)
    c_st = x_price(c0, legs, fund, Q2)
    assert (c_st.symbol.to_numpy() == c.symbol.to_numpy()).all() and (c_st.side.to_numpy() == c.side.to_numpy()).all()
    n_w, p_w = c.groupby("saturday").size(), c[on].groupby("saturday").size()
    recp = on & np.array([s >= RECORDER_FROM for s in c.saturday])
    counts = {"registration": HEAD_X, "counted_at": pd.Timestamp.now(tz="UTC").isoformat(timespec="seconds"), "commit": commit, "names": ninfo,
              "names_with_bars": int(perp.symbol.nunique()), "names_without_bars": sorted(set(nm.symbol) - set(perp.symbol)), "bars": int(len(perp)),
              "first_bar": str(perp.open_time.min()), "last_bar": str(perp.open_time.max()), "plan_rows": int(len(plan)), "weekends_planned": int(len(order)),
              "volume_line": lines["volume_line"], "funding_line": lines["funding_line"], "cells": int(len(c)), "names_with_a_cell": int(c.symbol.nunique()),
              "weekends_with_cells": int(len(n_w)), "positions": int(on.sum()), "weekends_with_a_book": int(len(p_w)),
              "cells_a_weekend": {str(k): int(v) for k, v in n_w.items()}, "positions_a_weekend": {str(k): int(v) for k, v in p_w.items()},
              "legs_on_recorder_weekends": int(2 * recp.sum()), "of_them_with_a_quote_inside_the_bar": int(c.qlegsA[recp].sum()),
              "of_them_with_a_quote_inside_the_bar_or_standing": int(c_st.qlegsA[recp].sum()), "quotes": qinfo,
              "fetch": {k: v for k, v in fetch.items() if k != "per_name"}}
    (RX / "counts.json").write_text(json.dumps(counts, indent=1, default=str))
    print("counts (validity (5): no return is read yet):", json.dumps(counts, indent=1, default=str), flush=True)
    r110 = None
    if (R110 / "read.json").exists():
        j = json.loads((R110 / "read.json").read_text())
        b = j.get("book_A") or {}
        r110 = {"verdict": j.get("verdict"), **{k: b.get(k) for k in ("positions", "weekends", "M_gross", "M_fee", "M_net", "se_w", "t_w", "t_w_gross")}}
    rows = x_rows(c, c_st, st, perp, cut, r110)
    rec = {"registration": HEAD_X, "read_at": pd.Timestamp.now(tz="UTC").isoformat(timespec="seconds"), "commit": commit, "lists_md5": lists, "names": list(nm.symbol),
           "weekends": [str(w) for w in order], "validity_1": v1, "validity_2": {"cut": cut, "basis": basis}, "counts": counts, "rows": rows,
           "note": "DESCRIBED rows: no gate, no verdict, nothing licensed; no row is a candidate (the registration's Licenses line)"}
    c.to_parquet(RX / "cells.parquet", index=False)
    (RX / "read.json").write_text(json.dumps(rec, indent=1, default=str))
    print(f"\n{REGX} READ — described rows, no gate, no verdict, no ledger row:", json.dumps(rows, indent=1, default=str), flush=True)


ACTIONS["xread"] = xread


# ================================================================================================ R110 — AMENDMENT (the funding count before M) — PLAN §8, registered 2026-12-22
# One validity line, (5), in R110's step: `confirm` calls `fund_count110` after the cells are built and BEFORE `cells.parquet`, the MDE
# and M. `price` gives 0.0 to a name with no funding rows and sums whatever stamps a file holds — a hole would enter M unseen. Here:
#   - per POSITION (a cell with a side), `n_fund_ok` on book (A)'s hold (the entry bar's close → exit (A)'s bar's close); the count and
#     the names are printed;
#   - if any fails: those names' settlements from F6's start to F6's end − 1 ms by the exchange's `fundingRate` call (pages of 1,000,
#     one JSON a name under R110's root), merged with the archive's rows — the archive's row stands where the call has the same stamp
#     (within a minute) —, the cells priced again by `cells110` (the sides are asserted unmoved) and the count taken again;
#   - a position of a GATE weekend that still fails STOPS the step (exit 3): no cells file, no MDE, no M, no ledger row. There is no
#     relaunch word: what follows is a question to Vadim. A position of a described-only weekend that still fails is counted and named.
# What the text left to the code: the call's pages; the minute's tolerance of "one row a stamp"; a call that fails leaves the count as
# it was (the stop follows from the count, never from a guess).
def f6_fund_holes(c: pd.DataFrame, funding: pd.DataFrame) -> list[tuple]:
    """The positions whose name fails the funding clause on book (A)'s hold — stamps only, no price: (symbol, saturday)."""
    F = {k: pd.DatetimeIndex(g.ts).sort_values() for k, g in funding.groupby("symbol")}
    return [(r.symbol, r.saturday) for r in c[c.side != 0].itertuples()
            if r.symbol not in F or not n_fund_ok(F[r.symbol], r.t1 + BAR, r.ta + BAR)]


def f6_fund_call(symbols: list[str], start: pd.Timestamp, end: pd.Timestamp, root: Path | None = None, get=None) -> dict:
    """The names' settlements from `start` to `end` − 1 ms by the exchange's own call, in pages of 1,000 → <root>/fundingRest/<name>-f6.json.
    A name whose call fails, or answers with a row outside the window, is an error — never an empty file."""
    import time as _time
    from . import archive
    root = RAW if root is None else root
    get = archive._get if get is None else get
    lo, hi = int(start.value // 10**6), int(end.value // 10**6) - 1
    tot = {"ok": 0, "skip": 0, "err": 0}
    (root / "fundingRest").mkdir(parents=True, exist_ok=True)
    for s in symbols:
        f = root / "fundingRest" / f"{s}-f6.json"
        if f.exists():
            tot["skip"] += 1
            continue
        try:
            out, a = [], lo
            for _ in range(60):
                rows = json.loads(get(f"https://fapi.binance.com/fapi/v1/fundingRate?symbol={s}&startTime={a}&endTime={hi}&limit=1000"))
                assert isinstance(rows, list) and all(a <= int(r["fundingTime"]) <= hi for r in rows)
                out += rows
                if len(rows) < 1000:
                    break
                a = max(int(r["fundingTime"]) for r in rows) + 1
                _time.sleep(0.25)
            else:
                raise RuntimeError("more than 60 pages")
        except Exception as e:                                     # noqa: BLE001
            print(f"  err fundingRate {s}: {e!r}", flush=True)
            tot["err"] += 1
            continue
        f.write_text(json.dumps([{"fundingTime": int(r["fundingTime"]), "fundingRate": r["fundingRate"]} for r in out]))
        tot["ok"] += 1
        _time.sleep(0.25)
    return tot


def f6_fund_merge(funding: pd.DataFrame, symbols: list[str], end: pd.Timestamp, root: Path | None = None) -> pd.DataFrame:
    """The archive's rows and the call's as one table, one row a stamp: a call's row within a minute of an archive row of the same
    name is the same settlement and is dropped. Nothing at or after `end`."""
    root = RAW if root is None else root
    parts = [funding]
    for s in symbols:
        f = root / "fundingRest" / f"{s}-f6.json"
        rows = json.loads(f.read_text()) if f.exists() else []
        if not rows:
            continue
        new = pd.DataFrame({"symbol": s, "ts": pd.to_datetime([r["fundingTime"] for r in rows], unit="ms", utc=True).round("s"), "rate": [float(r["fundingRate"]) for r in rows]})
        new = new[new.ts < end].drop_duplicates("ts", keep="last")
        have = pd.DatetimeIndex(funding.ts[funding.symbol == s]).sort_values()
        if len(have) and len(new):
            nts = pd.DatetimeIndex(new.ts)
            j = have.searchsorted(nts)
            gap = lambda k: np.abs(np.asarray((nts - have[np.clip(k, 0, len(have) - 1)]).total_seconds(), dtype=float))        # noqa: E731
            new = new[np.minimum(gap(j - 1), gap(j)) > 60]
        parts.append(new)
    out = pd.concat([p for p in parts if len(p)], ignore_index=True) if any(len(p) for p in parts) else funding
    return out[out.ts < end].sort_values(["symbol", "ts"]).reset_index(drop=True)


# AMENDMENT (the funding count: a changed interval), REGISTERED 2026-12-23 08:15 UTC: after the call and the merge a position that still
# fails the clause is NOT a hole when the clause's first half holds and the name's call answered — the call returned every settlement
# of the fold, so a stamp due by the earlier interval and absent from the merged table was never made: the interval changed. The
# position stands, priced with the settlements that exist, and is named in `validity_5`. What the text left to the code: "the name's
# call answered" = its file <root>/fundingRest/<name>-f6.json is on the disk (a failed call never writes one).
def f6_fund_changed(c: pd.DataFrame, funding: pd.DataFrame, holes: list[tuple], root: Path | None = None) -> list[tuple]:
    """Of the positions still failing after the call: those whose first half holds and whose name's call answered — stamps only."""
    root = RAW if root is None else root
    F = {k: pd.DatetimeIndex(g.ts).sort_values() for k, g in funding.groupby("symbol")}
    t1 = {(r.symbol, r.saturday): r.t1 for r in c[c.side != 0].itertuples()}
    return [h for h in holes if h[0] in F and (root / "fundingRest" / f"{h[0]}-f6.json").exists() and n_fund_first_ok(F[h[0]], t1[h] + BAR)]


def fund_count110(c: pd.DataFrame, plan: pd.DataFrame, perp: pd.DataFrame, cal: pd.DataFrame, legs: pd.DataFrame, fund: pd.DataFrame, Q: dict, gate_w: list,
                  start: pd.Timestamp, end: pd.Timestamp) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """R110's validity (5), before the MDE and M. Returns the cells (priced again if a hole was repaired), the funding table and the record."""
    lab = lambda h: [f"{s} {w}" for s, w in h]                     # noqa: E731
    holes = f6_fund_holes(c, fund)
    rec = {"positions": int((c.side != 0).sum()), "failing_before_the_call": lab(holes), "call": None, "failing_after_the_call": []}
    print(f"validity (5): {rec['positions']} positions; failing the funding clause: {len(holes)}" + (f" — {', '.join(sorted({s for s, _ in holes}))}" if holes else ""), flush=True)
    if not holes:
        return c, fund, rec
    who = sorted({s for s, _ in holes})
    rec["call"] = f6_fund_call(who, start, end)
    fund = f6_fund_merge(fund, who, end)
    c2 = cells110(plan, perp, cal, legs, fund, Q)
    assert len(c2) == len(c) and (c2.symbol.to_numpy() == c.symbol.to_numpy()).all() and (c2.side.to_numpy() == c.side.to_numpy()).all()     # funding is in no feature
    holes = f6_fund_holes(c2, fund)
    changed = f6_fund_changed(c2, fund, holes)                     # the amendment of 2026-12-23: an interval that changed is not a hole
    rec["standing_an_interval_changed"] = lab(changed)
    holes = [h for h in holes if h not in set(changed)]
    rec["failing_after_the_call"] = lab(holes)
    gate = [h for h in holes if h[1] in set(gate_w)]
    rec["failing_after_the_call_on_gate_weekends"] = lab(gate)
    print(f"validity (5): the exchange's call for {len(who)} names {rec['call']}; standing, an interval changed (no stamp the call has is missing): {len(changed)}"
          + (f" — {', '.join(lab(changed)[:20])}" if changed else "") + f"; failing after it: {len(holes)} ({len(gate)} on gate weekends)"
          + (f" — {', '.join(lab(holes)[:20])}" if holes else ""), flush=True)
    if gate:
        print(f"{REG110} STOPPED before M — validity (5): {len(gate)} positions of the gate have a funding hole the exchange's call did not fill. Nothing is spent: no cells file, "
              "no MDE, no M, no ledger row. There is no relaunch word — this is a question for Vadim.", flush=True)
        raise SystemExit(3)
    return c2, fund, rec


# ================================================================================================ R124 — R109's book on its own 29 names, the 14 passed weekends of F6, EARLY (PLAN §8, registered 2026-12-23 22:25 UTC)
# `ft2 tradfi echeck | eread`, on the work VM, in two launches (`scripts/r124_chain.sh fetch | read`): the label-free counts are read
# by a person before the ONE read. Nothing above this line is edited: `f6_plan`, `w_volume`, `cells110`, `fund_count110`, `gate110`,
# `described110`, `load_quotes` and `x_fetch_rest_funding` are called as they are. R110's step (`confirm`), its root and its files are
# not touched. What the registration left to the code, written before any bar, quote or funding row of these names on an F6 day:
#   - The names: the EQUITY rows of `f5_contract_types.csv` (md5 checked) — R109's 29. The plan = `f6_plan` between F6's start and the
#     cut (2026-12-22 00:00 UTC), asserted at 29 names / 406 rows / 14 weekends (2026-09-19 … 12-19, none joined to a holiday).
#   - The fetch, into this block's OWN root (`binance_tradfi_early`), never R110's (`binance_tradfi`): monthly 5m files 2026-08 … 11,
#     daily files 2026-12-01 … 21, the funding months 2026-09 … 11, December's settlements by the exchange's call with endTime =
#     the cut − 1 ms. No file of a day at or after the cut is asked for; a bar, a funding row or a file at or after it VOIDS (never
#     filtered away in silence).
#   - `fund_count110` writes the call's answer under the module's `RAW` — R110's root, where a file `<name>-f6.json` that stops at
#     the cut would be taken in April for the fold's whole answer. Here it is called inside `_root124`, which points `RAW` at this
#     block's root for the call and puts it back; the test holds that nothing lands in R110's root. Its stop (exit 3) is this
#     block's VOID (validity (5)): no file, no M, no ledger row.
#   - December's funding file is read by its own name only: the call's `<name>-f6.json` (written by a count that found a hole)
#     enters through `fund_count110`'s merge and nowhere else, so the check and the read walk the same path.
#   - Validity (1): the same path, the volume line off and no quote (R109 had neither), on R109's sample → +90.506.
#   - Validity (2): the FAQ is fetched in `echeck`, BEFORE the fetch; a changed text, or none, STOPS it (exit 3) — the word
#     FT2_R124_FAQ=none is Vadim's alone (the registration: "a question for Vadim"). The read takes the check's record.
#   - The bar's "gross passes both": the weekend t of the gross mean ≥ 2.0 and the shuffle's gross p ≤ 0.05.
#   - NOT READ (fewer than 12 weekends with a book) is a word of the bar: `read.json` and the ledger's row are written, no return.
#   - `echeck` prints COUNTS only (validity (1)'s line is R109's own sample, read 2026-12-04) — no return, no label, no mean of F6.
REG124 = "R124"
R124 = OUT / "r124"
RAW124 = Path("data/raw/external/binance_tradfi_early")          # this block's own root — never R110's `RAW`
FOLD124 = "F6 — the stock perpetuals' passed weekends, early"   # the ledger's row, as registered
CUT124 = pd.Timestamp("2026-12-22", tz="UTC")                   # no bar, quote or funding row at or after it enters any frame
TYPES_MD5 = "ba761b2090f4844a6f607ed0142c37d7"                  # ft2/f5_contract_types.csv, frozen 2026-11-11
PLAN124 = {"names": 29, "cells": 406, "weekends": 14}
SATS124 = (date(2026, 9, 19), date(2026, 12, 19))
T124, P124, MIN_WEEKENDS124 = 2.0, 0.05, 12
MONTHS124, FMONTHS124 = ["2026-08", "2026-09", "2026-10", "2026-11"], ["2026-09", "2026-10", "2026-11"]
DAYS124 = (date(2026, 12, 1), date(2026, 12, 21))


def _reg124() -> str:
    import os
    from . import backtest as bt
    commit = os.environ.get("FT2_COMMIT", "")
    if not commit:
        raise SystemExit(f"{REG124}: FT2_COMMIT is not set — launch from a clean tree with the commit's id (validity (0))")
    if (R124 / "read.json").exists():
        raise SystemExit(f"{REG124} is READ — {R124 / 'read.json'} exists; it is read once")
    if not any(ln.startswith(f"### {REG124} — REGISTERED") for ln in PLAN_MD.read_text().splitlines()):
        raise SystemExit(f"{REG124}: {PLAN_MD} carries no '### {REG124} — REGISTERED' heading — a draft is not coded against, fetched for or read")
    r = pd.read_csv(bt.READS) if bt.READS.exists() else pd.DataFrame(columns=["registration", "fold"])
    if (r["registration"] == REG124).any():
        raise SystemExit(f"{REG124} has its row in {bt.READS}: these weekends are read once")
    return commit


def e_names() -> pd.DataFrame:
    """The Cells line's names: the EQUITY rows of F5's frozen contract-type file — R109's own 29."""
    import hashlib
    md5 = hashlib.md5(TYPES.read_bytes()).hexdigest()
    if md5 != TYPES_MD5:
        raise SystemExit(f"{REG124} VOID: {TYPES} is {md5}, the registered file is {TYPES_MD5}")
    nm = names()
    return nm[nm.utype == "EQUITY"].reset_index(drop=True)


def e_plan(nm: pd.DataFrame, frozen: bool = True) -> pd.DataFrame:
    """The Fold line: every (name, weekend) whose closure starts at or after F6's start and whose exit (A) bar closes at or before
    the cut (`f6_plan`, R110's own). With the registered names the counts are the registration's."""
    start, end = _f6_span()
    assert start < CUT124 < end
    p = f6_plan(nm, start, CUT124)
    sat = sorted(p.saturday.unique())
    got = {"names": int(p.symbol.nunique()), "cells": int(len(p)), "weekends": len(sat)}
    if (sat[0], sat[-1]) != SATS124 or len(sat) != PLAN124["weekends"] or bool(p.holiday.any()) or not (p["mode"] == "orderbook").all():
        raise SystemExit(f"{REG124} VOID: the calendar gives {len(sat)} weekends {sat[0]} … {sat[-1]} (holiday-joined: {int(p.drop_duplicates('saturday').holiday.sum())}), "
                         f"registered {PLAN124['weekends']}, {SATS124[0]} … {SATS124[1]}, none")
    if frozen and got != PLAN124:
        raise SystemExit(f"{REG124} VOID: the plan is {got}, registered {PLAN124}")
    assert (p.reopen + EXIT_A + BAR <= CUT124).all() and max(exit_b(r) for r in p.reopen.unique()) + BAR <= CUT124
    return p


def e_fetch(nm: pd.DataFrame, root: Path | None = None) -> dict:
    """Validity (3): the names' 5m bars (monthly 2026-08 … 11, daily 2026-12-01 … 21) and funding (the months 2026-09 … 11, then
    December to the cut − 1 ms by the exchange's call) → this block's own root. A failed or corrupt file is exit 2 — nothing is read."""
    from . import archive
    root = RAW124 if root is None else root
    per, tot = {}, {}
    for r in nm.itertuples():
        a = archive.fetch_monthly("klines", r.symbol, sub="5m", months=MONTHS124, root=root)
        b = archive.fetch_daily("klines", r.symbol, DAYS124[0], DAYS124[1], sub="5m", root=root)
        f = archive.fetch_monthly("fundingRate", r.symbol, months=FMONTHS124, root=root)
        per[r.symbol] = {"months": a, "days": b, "funding": f}
        for x in (a, b, f):
            for k, v in x.items():
                tot[k] = tot.get(k, 0) + v
        print(f"{r.symbol:14s} months {a} | days {b} | funding {f}", flush=True)
    rest = x_fetch_rest_funding(list(nm.symbol), pd.Timestamp(DAYS124[0], tz="UTC"), CUT124, root)
    asked_late = int(sum(m >= f"{CUT124:%Y-%m}" for m in MONTHS124 + FMONTHS124) + (DAYS124[1] >= CUT124.date()))
    rep = {"root": str(root), "months": MONTHS124, "days": [str(DAYS124[0]), str(DAYS124[1])], "funding_months": FMONTHS124, "totals": tot,
           "decembers_funding_by_the_call": rest, "files_of_a_day_at_or_after_the_cut_asked_for": asked_late, "per_name": per}
    print("fetch totals", tot, "| December's funding by the call", rest, f"| files of a day at or after {CUT124:%Y-%m-%d} asked for (must be 0): {asked_late}", flush=True)
    if tot.get("err", 0) or tot.get("bad", 0) or rest["err"] or asked_late:
        raise SystemExit(2)
    return rep


def e_late_files(root: Path | None = None) -> list[str]:
    """The files under this block's root whose name carries a day at or after the cut, or the cut's month whole."""
    import re
    root = RAW124 if root is None else root
    late = []
    for f in sorted(root.rglob("*.zip")) if root.exists() else []:
        m = re.search(r"(\d{4}-\d{2})(-\d{2})?\.zip$", f.name)
        if m and (m.group(1) + (m.group(2) or "-99")) >= f"{CUT124:%Y-%m-%d}":
            late.append(f.name)
    return late


def e_funding(symbols: list[str], root: Path | None = None) -> pd.DataFrame:
    """The archive's months and December's call (its own file, by name) as one table (symbol, ts, rate), one row a stamp: a call's
    row within a minute of an archive row of the same name is the same settlement. NOT cut here — `e_frames` counts what lies late."""
    root = RAW124 if root is None else root
    parts = [_load_f6_funding(symbols, pd.Timestamp("2100-01-01", tz="UTC"), root)]
    for s in symbols:
        f = root / "fundingRest" / f"{s}-{DAYS124[0]:%Y%m%d}_{DAYS124[1]:%Y%m%d}.json"
        rows = json.loads(f.read_text()) if f.exists() else []
        if rows:
            parts.append(pd.DataFrame({"symbol": s, "ts": pd.to_datetime([r["fundingTime"] for r in rows], unit="ms", utc=True).round("s"),
                                       "rate": [float(r["fundingRate"]) for r in rows]}))
    out = pd.concat([p for p in parts if len(p)], ignore_index=True) if any(len(p) for p in parts) else parts[0]
    out = out.sort_values(["symbol", "ts"], kind="stable").reset_index(drop=True)        # the archive's rows come first: they stand
    near = (out.symbol == out.symbol.shift()) & ((out.ts - out.ts.shift()) <= pd.Timedelta(seconds=60))
    return out[~near].reset_index(drop=True)


def e_frames(nm: pd.DataFrame, plan: pd.DataFrame, root: Path | None = None) -> tuple:
    """The bars, the proxy's cost rows, the funding table and the recorder's quotes of these names — and validity (3)'s count: bars,
    funding rows, quotes and files at or after the cut. Any of them > 0 VOIDS: nothing past the cut was asked for."""
    root = RAW124 if root is None else root
    sy = list(nm.symbol)
    perp = _load_f6(sy, pd.Timestamp("2100-01-01", tz="UTC"), root)
    fund = e_funding(sy, root)
    win = quote_windows(plan)
    assert all(b <= CUT124 for _, b in win)
    Q, qinfo = load_quotes(sy, win)
    late = {"bars": int((perp.open_time >= CUT124).sum()), "funding_rows": int((fund.ts >= CUT124).sum()),
            "quotes": int(sum((q.index >= CUT124).sum() for q in Q.values())), "files": e_late_files(root)}
    print(f"validity (3): at or after {CUT124:%Y-%m-%d %H:%M} UTC — bars {late['bars']}, funding rows {late['funding_rows']}, quotes {late['quotes']}, files {len(late['files'])} "
          f"(each must be 0); the last bar {perp.open_time.max()}, the last funding stamp {fund.ts.max() if len(fund) else None}", flush=True)
    if late["bars"] or late["funding_rows"] or late["quotes"] or late["files"]:
        raise SystemExit(f"{REG124} VOID (validity (3)): {late} — something at or after the cut is in this block's root or frames")
    return perp, cost_rows(perp), fund, Q, qinfo, late


def e_cells(plan: pd.DataFrame, perp: pd.DataFrame, cal: pd.DataFrame, legs: pd.DataFrame, fund: pd.DataFrame, Q: dict | None = None,
            vol_line: bool = True) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """The read's ONE path from a plan and bars to priced cells with their sides: (R123's volume line — a row dropped BEFORE the
    feature,) then `cells110`, R110's own. Returns the cells, the plan that entered `cells110` and the volume line's count."""
    info = {}
    if vol_line:
        plan, info = w_volume(plan, perp)
    return cells110(plan, perp, cal, legs, fund, Q), plan, info


def e_r109() -> tuple[dict, pd.DataFrame]:
    """Validity (1), before any F6 bar is priced: `e_cells` (the volume line off, no quote) on R109's sample returns `read.json`'s
    gross mean of book (A) to 1e-6."""
    import hashlib
    p = R109 / "read.json"
    md5 = hashlib.md5(p.read_bytes()).hexdigest() if p.exists() else None
    if md5 != R109_READ_MD5:
        raise SystemExit(f"{REG124} VOID (validity (1)): {p} is {md5}, R109's read is {R109_READ_MD5}")
    want = json.loads(p.read_text())["books"]["A"]
    nm = names()
    eq = list(nm.symbol[nm.utype == "EQUITY"])
    plan = cells_plan(nm)
    plan = plan[(plan.utype == "EQUITY") & (plan["mode"] == "orderbook")]
    pe = _load_perp(eq)
    fund = pd.read_parquet(FUNDING, columns=["symbol", "ts", "rate"])
    fund = fund[fund.symbol.astype(str).isin(eq) & (fund.ts < END)].assign(symbol=lambda d: d.symbol.astype(str))
    c, _, _ = e_cells(plan, pe, closures("EQUITY", date(2025, 12, 1), END.date()), cost_rows(pe), fund, None, vol_line=False)
    k = book(c, "A", c.side.to_numpy())
    rep = {"read_json_md5": md5, "cells": int(len(c)), "positions": int(k["on"].sum()), "weekends": int(c.saturday.nunique()), "M_gross": float(k["gross"].mean()),
           "M_gross_read": float(want["M_gross"]), "M_net": float(k["net"].mean()), "M_net_read": float(want["M_net"])}
    rep["pass"] = bool(abs(rep["M_gross"] - rep["M_gross_read"]) <= 1e-6 and abs(rep["M_gross_read"] - R109_GROSS_A) < 1e-3)
    print(f"validity (1): the read's path on R109's sample (read 2026-12-04) — book (A) gross {rep['M_gross']:+.6f} against the read's {rep['M_gross_read']:+.6f} on "
          f"{rep['positions']} positions, {rep['weekends']} weekends ({rep['cells']} cells); beside: net {rep['M_net']:+.4f} against {rep['M_net_read']:+.4f} — "
          f"{'PASS' if rep['pass'] else 'FAIL'}", flush=True)
    if not rep["pass"]:
        raise SystemExit(f"{REG124} VOID (validity (1)): the read's code does not reproduce R109's gross mean — no F6 bar of these names was priced")
    return rep, c


def e_faq(word: str | None = None, fetch=None) -> dict:
    """Validity (2), BEFORE the fetch. The FAQ's text unchanged since 2026-12-04 → go on. Changed, or not fetched: the diff is written
    under this block's folder and the step STOPS (exit 3) — nothing fetched, nothing spent, a question for Vadim; his answer that no
    dated change of the equities' closed-hours index or band lies inside the 14 weekends is the word FT2_R124_FAQ=none."""
    import hashlib
    import os
    word = (os.environ.get("FT2_R124_FAQ", "") if word is None else word).strip()
    rec = {"word": word or None, "old_file": str(FAQ_1204), "changed": None}
    old = FAQ_1204.read_text() if FAQ_1204.exists() and hashlib.md5(FAQ_1204.read_bytes()).hexdigest().startswith(FAQ_1204_MD5) else None
    try:
        new = (faq_fetch if fetch is None else fetch)()
    except Exception as e:                                         # noqa: BLE001
        new, rec["fetch_error"] = None, repr(e)[:300]
    if old is not None and new:
        df = faq_diff(old, new)
        rec.update({k: v for k, v in df.items() if k != "diff"})
        rec["new_md5"] = hashlib.md5(new.encode()).hexdigest()
        if df["changed"]:
            R124.mkdir(parents=True, exist_ok=True)
            (R124 / "faq_diff.txt").write_text(df["diff"])
            print(f"validity (2): the FAQ's text CHANGED since 2026-12-04 — {df['changed_lines']} lines, {df['watched_lines']} of them on the index / the band / the closed hours (»):\n"
                  + df["diff"], flush=True)
    if word:
        if word.lower() != "none":
            raise SystemExit(f"{REG124}: FT2_R124_FAQ is {word!r} — the one word is `none` (Vadim's, after he has read the diff)")
        rec["basis"] = "Vadim's word in FT2_R124_FAQ"
    elif rec["changed"] is False:
        rec["basis"] = "the text is 2026-12-04's"
    else:
        why = "the FAQ's text changed" if rec["changed"] else (f"no comparison was possible (the 2026-12-04 file as recorded: {old is not None}; fetch: "
                                                              f"{rec.get('fetch_error', 'empty' if not new else 'ok')})")
        print(f"{REG124} STOPPED before the fetch — validity (2): {why}. Nothing is fetched or spent. A dated change of the equities' closed-hours index or band inside "
              f"{SATS124[0]} … {SATS124[1]} is a question for Vadim; his word that there is none: FT2_R124_FAQ=none.", flush=True)
        raise SystemExit(3)
    print(f"validity (2): {rec['basis']}; every weekend is read", flush=True)
    return rec


def _root124(fn, *a):
    """Call `fn` with the module's `RAW` pointed at this block's root (see the section's head), and put it back."""
    global RAW
    old, RAW = RAW, RAW124
    try:
        return fn(*a)
    finally:
        RAW = old


def e_fund_count(c: pd.DataFrame, plan: pd.DataFrame, perp: pd.DataFrame, cal: pd.DataFrame, legs: pd.DataFrame, fund: pd.DataFrame, Q: dict, order: list) -> tuple:
    """R110's validity (5) with both its amended sentences, as it is, on these cells: every weekend is a gate weekend; the call's
    window is F6's start → the cut − 1 ms; the call's files land in this block's root. Its stop is this block's VOID."""
    start, _ = _f6_span()
    try:
        return _root124(fund_count110, c, plan, perp, cal, legs, fund, Q, order, start, CUT124)
    except SystemExit as e:
        if e.code != 3:
            raise
        raise SystemExit(f"{REG124} VOID (validity (5)): a position fails the funding count after the exchange's call (the line above is `fund_count110`'s own; R110 is not "
                         "touched) — never read as zero; no return was read, no file written, nothing spent") from None


def verdict124(s: dict) -> str:
    """R124's Bar line: one book, its own stricter t."""
    if s["M_net"] > 0 and s["t_w"] >= T124 and s["p_net"] <= P124:
        return "CONFIRMED EARLY"
    if s["t_w_gross"] >= T124 and s["p_gross"] <= P124 and s["M_net"] <= 0:
        return "UNDER THE COST"
    return "NOT CONFIRMED EARLY"


def gate124(c: pd.DataFrame, order: list, draws: int | None = None) -> dict:
    """R109's statistic (`stats`, book (A), its own seed: the MDE first, from the shuffles alone), read against R124's bar."""
    s = gate110(c, order, draws)
    s["verdict"] = verdict124(s)
    return s


def e_counts(c: pd.DataFrame, perp: pd.DataFrame) -> dict:
    """Validity (4)'s counts on the entered cells — stamps, rows and traded dollars; no return, no label."""
    pos = c[c.side != 0]
    rec = np.array([s >= RECORDER_FROM for s in pos.saturday], dtype=bool)
    V = {k: g.set_index("open_time").quote_volume for k, g in perp.groupby("symbol")}
    de = np.array([float(V[r.symbol].get(r.t1, np.nan)) for r in pos.itertuples()])
    dx = np.array([float(V[r.symbol].get(r.ta, np.nan)) for r in pos.itertuples()])
    out = _w_counts(c)
    out.update({"cells_without_a_cost_row": int(c.legsA.isna().sum()), "positions_without_a_cost_row": int(pos.legsA.isna().sum()),
                "recorder_weekends_with_a_book": int(pos.saturday[rec].nunique()), "legs_on_recorder_weekends": int(2 * rec.sum()),
                "of_them_priced_from_a_quote": int(pos.qlegsA[rec].sum()), "legs_priced_by_the_proxy_row": int(2 * len(pos) - pos.qlegsA[rec].sum()),
                "positions_whose_entry_bar_traded_under_the_order": int((de < NOTIONAL).sum()),
                "share_of_positions_whose_entry_bar_traded_under_the_order": round(float((de < NOTIONAL).mean()), 4) if len(pos) else None,
                "share_of_positions_whose_exit_bar_traded_under_the_order": round(float((dx < NOTIONAL).mean()), 4) if len(pos) else None,
                "entry_bar_usdt_median": round(float(np.median(de)), 0) if len(pos) else None, "entry_bar_usdt_p10": round(float(np.quantile(de, 0.1)), 0) if len(pos) else None})
    return out


def echeck() -> None:
    """R124's first launch: the guards, the names and the plan (printed before any bar is fetched), validity (1) and (2), the fetch
    into this block's own root, then validity (3) and (4) — the label-free counts, the funding count with the exchange's call
    among them. COUNTS only: no return, no label and no mean of an F6 weekend is printed or written. It may be run again."""
    commit = _reg124()
    nm = e_names()
    plan = e_plan(nm)
    order = sorted(plan.saturday.unique())
    R124.mkdir(parents=True, exist_ok=True)
    print(f"{REG124} check: commit {commit}; {len(nm)} names ({', '.join(nm.symbol)}); cells planned {len(plan)} on {len(order)} weekends ({order[0]} … {order[-1]}); "
          f"the cut {CUT124:%Y-%m-%d %H:%M} UTC — printed before any bar of theirs on an F6 day is fetched", flush=True)
    v1, _ = e_r109()
    v2 = e_faq()                                                   # STOPS (exit 3) before the fetch
    fetch = e_fetch(nm)
    (R124 / "fetch.json").write_text(json.dumps(fetch, indent=1, default=str))
    perp, legs, fund, Q, qinfo, late = e_frames(nm, plan)
    cal = closures("EQUITY", date(2025, 12, 1), CUT124.date())
    c, plan_v, vol = e_cells(plan, perp, cal, legs, fund, Q)
    ext = perp.groupby("symbol").open_time.agg(["min", "max", "size"])
    rep = {"registration": REG124, "checked_at": pd.Timestamp.now(tz="UTC").isoformat(timespec="seconds"), "commit": commit, "plan": PLAN124, "cut": str(CUT124),
           "validity_1": {k: v1[k] for k in ("pass", "cells", "positions", "weekends", "read_json_md5")}, "validity_2": v2,
           "fetch_totals": {"klines_and_funding": fetch["totals"], "decembers_funding_by_the_call": fetch["decembers_funding_by_the_call"],
                            "files_of_a_day_at_or_after_the_cut_asked_for": fetch["files_of_a_day_at_or_after_the_cut_asked_for"]},
           "validity_3_at_or_after_the_cut": late, "names_with_bars": int(perp.symbol.nunique()), "names_without_bars": sorted(set(nm.symbol) - set(perp.symbol)),
           "bars": int(len(perp)), "first_bar": str(perp.open_time.min()), "last_bar": str(perp.open_time.max()),
           "names_whose_last_bar_is_not_the_cuts_last": sorted(ext.index[ext["max"] < CUT124 - BAR]), "bars_a_name_min_max": [int(ext["size"].min()), int(ext["size"].max())],
           "funding_rows": int(len(fund)), "names_with_funding_rows": int(fund.symbol.nunique()), "quotes": {**qinfo, "names": len(Q)}, "volume_line": vol}
    if c.empty or not (c.side != 0).any():
        rep.update({"entering": {"cells": int(len(c)), "positions": 0, "weekends_with_a_book": 0}, "validity_5": None, "pass": False})
    else:
        rep["entering"] = e_counts(c, perp)
        rep["plan_rows_that_do_not_enter_after_the_volume_line"] = int(len(plan_v) - len(c))
        try:
            _, _, rep["validity_5"] = e_fund_count(c, plan_v, perp, cal, legs, fund, Q, order)
            v5 = True
        except SystemExit as e:
            rep["validity_5"], v5 = str(e)[:300], False
        rep["pass"] = bool(v1["pass"] and v5 and rep["entering"]["positions_without_a_cost_row"] == 0 and rep["entering"]["weekends_with_a_book"] >= MIN_WEEKENDS124)
    (R124 / "check.json").write_text(json.dumps(rep, indent=1, default=str))
    print("the label-free counts:\n" + json.dumps({k: v for k, v in rep.items() if k != "validity_1"}, indent=1, default=str))
    print(f"\n{REG124} check (no return of an F6 weekend read): {'PASS' if rep['pass'] else 'NOT PASSED — the read would void or not be read; nothing is spent'}", flush=True)


def e_described(c: pd.DataFrame, Q: dict, c109: pd.DataFrame, perp: pd.DataFrame, order: list) -> dict:
    """R124's Described line — no gate: R110's own rows on these cells, the two halves of the 14 by date, R109's positions beside."""
    d = described110(c, Q, c109, None)
    for k in ("holiday_weekends", "plain_weekends"):               # none of the 14 is joined to a holiday
        d.pop(k, None)
    first = set(order[: (len(order) + 1) // 2])
    h = c.saturday.isin(first).to_numpy()
    d["first_half_of_the_weekends"], d["second_half"] = _mrow(c[h].reset_index(drop=True)), _mrow(c[~h].reset_index(drop=True))
    d["R109s_156_positions"] = _mrow(c109)
    d["pooled_with_R109 (two samples, by weekend — not a statistic of either)"] = d.pop("pooled_with_R109", None)
    e = e_counts(c, perp)
    d["entry_bars"] = {k: e[k] for k in ("share_of_positions_whose_entry_bar_traded_under_the_order", "share_of_positions_whose_exit_bar_traded_under_the_order",
                                         "entry_bar_usdt_median", "entry_bar_usdt_p10")}
    return d


def eread() -> None:
    """R124, ONCE: the guards, the passed check, validity (1), (3) and (5), the MDE, then book (A) against the bar, the ledger's row,
    the described rows → output/tradfi/r124/. A void writes no file and spends nothing."""
    from . import backtest as bt
    commit = _reg124()
    chk = json.loads((R124 / "check.json").read_text()) if (R124 / "check.json").exists() else None
    if chk is None or not chk.get("pass"):
        raise SystemExit(f"{REG124}: the label-free check ({R124 / 'check.json'}) is missing or did not pass — validity (4) comes BEFORE the read")
    nm = e_names()
    plan = e_plan(nm)
    order = sorted(plan.saturday.unique())
    print(f"{REG124}: commit {commit}; {len(nm)} names, {len(plan)} plan rows on {len(order)} weekends ({order[0]} … {order[-1]}); the check of {chk['checked_at']} at "
          f"{chk['commit']} passed; validity (2) by the check: {chk['validity_2'].get('basis')}", flush=True)
    v1, c109 = e_r109()                                            # validity (1): before any F6 bar is priced
    perp, legs, fund, Q, qinfo, late = e_frames(nm, plan)          # validity (3)
    cal = closures("EQUITY", date(2025, 12, 1), CUT124.date())
    c, plan_v, vol = e_cells(plan, perp, cal, legs, fund, Q)
    if c.empty or not (c.side != 0).any():
        raise SystemExit(f"{REG124} VOID: no weekend with {MIN_N} entered cells")
    nocost = int(c.legsA[c.side != 0].isna().sum())
    if nocost:
        raise SystemExit(f"{REG124} VOID (validity (5)): {nocost} positions without a cost row — never read as zero; no return was read")
    c, fund, v5 = e_fund_count(c, plan_v, perp, cal, legs, fund, Q, order)       # validity (5): VOID on a hole that stays
    cnt = e_counts(c, perp)
    print(f"  the volume line dropped {vol['dropped']} of {vol['plan_rows']} plan rows; ENTER {cnt['cells']} cells ({cnt['names']} names) on {cnt['weekends_with_cells']} weekends; "
          f"positions {cnt['positions']} on {cnt['weekends_with_a_book']} weekends; legs with a quote {cnt['of_them_priced_from_a_quote']} of {cnt['legs_on_recorder_weekends']} on "
          f"the recorder's weekends; beta median {c.beta.median():.2f}", flush=True)
    now = f"{pd.Timestamp.now('UTC'):%Y-%m-%d %H:%M} UTC"
    rec = {"registration": REG124, "read_at": now, "commit": commit, "names": list(nm.symbol), "plan": PLAN124, "cut": str(CUT124), "weekends": [str(w) for w in order],
           "validity_1": v1, "validity_2": chk["validity_2"], "validity_3_at_or_after_the_cut": late, "volume_line": vol, "entering": cnt, "validity_5": v5, "quotes": qinfo,
           "leg_bps_median_proxy": float(legs.leg.median())}
    if cnt["weekends_with_a_book"] < MIN_WEEKENDS124:
        s, line = None, "NOT READ"
        print(f"validity (6): {cnt['weekends_with_a_book']} weekends with a book, {MIN_WEEKENDS124} needed — no return is read", flush=True)
    else:
        c.to_parquet(R124 / "cells.parquet", index=False)
        print("the MDE, before M:", flush=True)
        s = gate124(c, order)
        line = s["verdict"]
        print(f"  book (A) — **{line}**: net of all {s['M_net']:+.1f} bps a position (net of fee {s['M_fee']:+.1f}, gross {s['M_gross']:+.1f}) on {s['positions']} positions, "
              f"{s['weekends']} weekends; t_w {s['t_w']:+.2f} (se {s['se_w']:.1f}; the gross's t_w {s['t_w_gross']:+.2f}); shuffle: net u {s['u_net']:+.2f} p {s['p_net']:.4f}, "
              f"gross u {s['u_gross']:+.2f} p {s['p_gross']:.4f}; halves gross {s['half1_gross']:+.1f} / {s['half2_gross']:+.1f}; the bar: t_w ≥ {T124}, p ≤ {P124}", flush=True)
    bt.READS.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"read_at": [now], "registration": REG124, "fold": FOLD124, "strategy": "tradfi_weekend_fade_A",
                  "params": json.dumps({"lead_h": LEAD.total_seconds() / 3600, "fifth": FIFTH, "min_n": MIN_N, "t_bar": T124, "verdict": line, "commit": commit})}).to_csv(
        bt.READS, mode="a", header=not bt.READS.exists(), index=False)
    rec.update({"verdict": line, "book_A": s})
    (R124 / "read.json").write_text(json.dumps(rec, indent=1, default=str))         # the gate's record first: a failure below cannot lose it
    print(f"\n{REG124} READ — **{line}**; the ledger's row ({REG124}, {FOLD124}) is written", flush=True)
    if s is not None:
        try:
            rec["described"] = e_described(c, Q, c109, perp, order)
        except Exception as e:                                     # noqa: BLE001 — the described rows carry no gate
            rec["described_error"] = repr(e)[:400]
        (R124 / "read.json").write_text(json.dumps(rec, indent=1, default=str))
        print("described (no gate):", json.dumps(rec.get("described", rec.get("described_error")), indent=1, default=str), flush=True)


ACTIONS.update({"echeck": echeck, "eread": eread})


# ================================================================================================ R110 — AMENDMENT (a weekend at the limit, described rows only) — PLAN §8, registered 2026-12-25
# `ft2 tradfi limread`: ONCE, in R91's session, a soft step after `f6_r110x` (the chain's `f6_r110lim`). DESCRIBED rows — no gate, no
# ledger row, no word of R110's changed. On a long closure the crowd can push a stock perpetual to where the exchange's rules stop it;
# the book is then one-sided (found on the Labor Day weekend of R109's sample, decision EK): the bars print, a best quote can look
# tight, and half of a position's trades cannot be done. From the archive's `bookDepth` (the USDT within ±1 % of the mid, every 30 s):
#   - a POSITION has NO MARKET when, in its entry bar or its exit bar (A), the side it must cross (a BUY: the asks in, the bids out; a
#     SELL: the bids in, the asks out) holds — the median over the bar's snapshots — less than the order (10,000) or less than a tenth
#     of the opposite side; a bar with fewer than five snapshots is "no depth": counted and named, never marked;
#   - a WEEKEND is AT THE LIMIT when a quarter or more of its cells have a bar with either side under a tenth of the other;
#   - the rows: the counts; R110's own M, weekend mean and t_w again without the positions with no market and again without the
#     weekends at the limit; a count alone for `f6_r110x`'s cells and for R121's half C if those steps ran.
# What the text left to the code — and ONE clause of it this code does not follow, said in PLAN's "Code" paragraph: the text says "called
# in `confirm` after the ledger row". It is a step of its own instead, and `confirm` is not edited by a character: (a) row (3) needs
# cells that exist only after `f6_r121` and `f6_r110x`, which run after `confirm`; (b) nothing above R124's section of this file is
# edited before R110's read (the standing line of 2026-12-24). The step refuses without R110's `read.json`, its cells and its ledger
# row, and asserts at its end that those three files are byte for byte what it found.
#   - row (2)'s word: without the weekends at the limit the registered statistic is run again on the weekends left (`gate110`; NOT READ
#     under 13); without the positions the sides of the weekend are NOT re-ranked (the marked positions are taken out, nothing takes
#     their place) and the shuffle is not re-run — that row carries M, t_w and whether M > 0 at t_w ≥ 1.645, no word of the bar.
REGL = "R110's AMENDMENT (a weekend at the limit)"
HEAD_L = "R110 — AMENDMENT (a weekend at the limit, described rows only) — REGISTERED"
RL = OUT / "r110lim"
RAWL = Path("data/raw/external/binance_depth_weekend")           # this amendment's own root (decision EK's audit made it) — never R110's `RAW`
LIM_TENTH, LIM_SNAPS, LIM_SHARE = 0.1, 5, 0.25
LIM_BANDS = [-1.0, -0.2, 0.2, 1.0]


def depth_bands(d: pd.DataFrame) -> pd.DataFrame | None:
    """One `bookDepth` file's frame (`timestamp, percentage, depth, notional`) → indexed by the snapshot's UTC time, columns −1.0, −0.2,
    0.2, 1.0: the USDT resting inside each band. None when a band is missing."""
    w = d.pivot_table(index="timestamp", columns="percentage", values="notional", aggfunc="last")
    if any(x not in w.columns for x in LIM_BANDS):
        return None
    w = w[LIM_BANDS].dropna()
    w.index = pd.to_datetime(w.index, utc=True)
    return w.sort_index()


def depth_window(w: pd.DataFrame, t: pd.Timestamp) -> pd.DataFrame:
    """The snapshots of the 5-minute bar that opens at t."""
    return w[(w.index >= t) & (w.index < t + BAR)]


def depth_days(c: pd.DataFrame, t_exit: str = "ta") -> dict[str, list[str]]:
    """Per name the UTC days of every cell's entry bar and exit bar."""
    need: dict[str, set] = {}
    for s, a, z in zip(c.symbol.astype(str), c.t1, c[t_exit]):
        for t in (a, z):
            for x in (t, t + BAR - pd.Timedelta(seconds=1)):
                need.setdefault(s, set()).add(f"{x:%Y-%m-%d}")
    return {s: sorted(d) for s, d in need.items()}


def depth_fetch(need: dict[str, list[str]], root: Path | None = None) -> dict:
    """The archive's daily `bookDepth` zips of `need` into `root` (checksum + .ok marker; a file already there is skipped)."""
    from concurrent.futures import ThreadPoolExecutor
    from . import archive
    root = RAWL if root is None else root
    counts: dict[str, int] = {}

    def one(sym: str) -> list[str]:
        keys = {k.rsplit("/", 1)[1]: k for k in archive.list_keys(f"data/futures/um/daily/bookDepth/{sym}/") if k.endswith(".zip")}
        return [archive._fetch(keys[nb], root / "bookDepth" / sym / nb) if (nb := f"{sym}-bookDepth-{d}.zip") in keys else "missing" for d in need[sym]]
    with ThreadPoolExecutor(max_workers=8) as ex:
        for res in ex.map(one, sorted(need)):
            for st in res:
                counts[st] = counts.get(st, 0) + 1
    return counts


def depth_day(sym: str, day: str, root: Path | None = None) -> pd.DataFrame | None:
    """One fetched file → `depth_bands`' frame; None: no file (or one without the bands)."""
    import zipfile
    root = RAWL if root is None else root
    zp = root / "bookDepth" / sym / f"{sym}-bookDepth-{day}.zip"
    if not (zp.exists() and zp.with_suffix(".zip.ok").exists()):
        return None
    with zipfile.ZipFile(zp) as z:
        return depth_bands(pd.read_csv(z.open(z.namelist()[0])))


def limit_marks(c: pd.DataFrame, load=None, key: str = "saturday", t_exit: str = "ta", order: float = NOTIONAL) -> pd.DataFrame:
    """One row a cell: per bar (e = entry, x = exit) the snapshots and the median USDT within 1 % on each side; `one_sided` (a bar with
    depth in which either side holds under a tenth of the other), `no_depth` (a bar with fewer than five snapshots), and for a position
    `no_market` (a bar with depth in which the side it must cross holds less than the order or less than a tenth of the other side)."""
    load = depth_day if load is None else load                    # looked up at the call: the session's root, a test's planted books
    cache: dict = {}

    def bar(sym: str, t: pd.Timestamp) -> tuple[int, float, float]:
        k = (sym, f"{t:%Y-%m-%d}")
        if k not in cache:
            cache[k] = load(sym, k[1])
        w = cache[k]
        if w is None:
            return 0, np.nan, np.nan
        x = depth_window(w, t)
        return (len(x), float(x[-1.0].median()), float(x[1.0].median())) if len(x) >= LIM_SNAPS else (len(x), np.nan, np.nan)
    rows = []
    for s, k, a, z, side in zip(c.symbol.astype(str), c[key], c.t1, c[t_exit], c.side):
        r = {"symbol": s, key: k, "side": float(side), "one_sided": False, "no_depth": False, "no_market": False}
        for tag, t, crossed in (("e", a, "ask" if side > 0 else "bid"), ("x", z, "bid" if side > 0 else "ask")):
            n, bid, ask = bar(s, t)
            r[f"n_{tag}"], r[f"bid_{tag}"], r[f"ask_{tag}"] = n, bid, ask
            if n < LIM_SNAPS:
                r["no_depth"] = True
                continue
            r["one_sided"] |= bool(min(bid, ask) < LIM_TENTH * max(bid, ask))
            if side != 0:
                mine, other = (ask, bid) if crossed == "ask" else (bid, ask)
                r["no_market"] |= bool(mine < order or mine < LIM_TENTH * other)
        rows.append(r)
    return pd.DataFrame(rows)


def limit_counts(m: pd.DataFrame, key: str = "saturday") -> dict:
    """Row (1): the counts — a count alone, no return."""
    pos = m[m.side != 0]
    share = m.groupby(key).one_sided.mean()
    return {"cells": int(len(m)), "positions": int(len(pos)), "no_market": int(pos.no_market.sum()),
            "no_market_positions": [[r.symbol, str(getattr(r, key))] for r in pos[pos.no_market].itertuples()],
            "no_depth": int((pos.no_depth & ~pos.no_market).sum()),
            "no_depth_positions": [[r.symbol, str(getattr(r, key))] for r in pos[pos.no_depth & ~pos.no_market].itertuples()],
            "at_the_limit": [str(k) for k in share.index[share >= LIM_SHARE]],
            "one_sided_cells": {str(k): int(v) for k, v in m.groupby(key).one_sided.sum().items() if v > 0}}


def _lrow(g: pd.DataFrame, s: np.ndarray) -> dict:
    if not (s != 0).any():
        return {"positions": 0}
    k = book(g, "A", s)
    m, se, nw = _tw(k["net"], k["week"])
    t = m / se if se and se > 0 else np.nan
    return {"positions": int((s != 0).sum()), "weekends": nw, "M_net": round(float(k["net"].mean()), 1), "M_gross": round(float(k["gross"].mean()), 1),
            "weekend_mean_net": round(m, 1), "se_w": round(se, 1) if np.isfinite(se) else None, "t_w": round(t, 2) if np.isfinite(t) else None,
            "above_zero_at_the_bars_t": bool(k["net"].mean() > 0 and np.isfinite(t) and t >= T110)}


def limit_rows(c: pd.DataFrame, m: pd.DataFrame, gate_w: list, registered: str | None, draws: int | None = None) -> dict:
    """Row (2), on the GATE's weekends: R110's M as registered, without the positions with no market (the sides not re-ranked), and
    without the weekends at the limit (the registered statistic again). Described — the verdict is the registered M's."""
    g = c[c.saturday.isin(gate_w)].reset_index(drop=True)
    k = m.set_index(["symbol", "saturday"])
    marked = np.array([bool(k.no_market.get((s, w), False)) for s, w in zip(g.symbol.astype(str), g.saturday)])
    lim = set(limit_counts(m)["at_the_limit"])
    s = g.side.to_numpy(dtype="float64")
    out = {"registered": {"word": registered, **_lrow(g, s)}, "without_no_market_positions": {"taken_out": int((marked & (s != 0)).sum()), **_lrow(g, np.where(marked, 0.0, s))}}
    keep = np.array([str(w) not in lim for w in g.saturday])
    left = [w for w in gate_w if str(w) not in lim]
    r = {"weekends_taken_out": sorted(lim & {str(w) for w in gate_w}), **_lrow(g[keep].reset_index(drop=True), s[keep])}
    if not r["weekends_taken_out"]:
        r["word"] = registered
    elif len(left) < MIN_GATE_WEEKENDS or not (s[keep] != 0).any():
        r["word"] = "NOT READ"
    else:
        r["word"] = gate110(g[keep].reset_index(drop=True), left, draws)["verdict"]
    out["without_weekends_at_the_limit"] = r
    conf = registered == "CONFIRMED"
    differs = (r["word"] != registered) or (out["without_no_market_positions"].get("above_zero_at_the_bars_t", False) != conf and out["without_no_market_positions"]["taken_out"] > 0)
    out["differs"] = bool(differs)
    if differs:
        out["sentence"] = (f"{registered} with a weekend that was not a market in it — without the weekends at the limit: {r['word']}; without the positions with no market: "
                           f"M {out['without_no_market_positions'].get('M_net')} at t_w {out['without_no_market_positions'].get('t_w')}. What is licensed is a question for Vadim.")
    return out


def _lim_count(path: Path, name: str, key: str, t_exit: str) -> dict | str:
    """Row (3): a count alone on another step's saved cells — five columns of them, no label."""
    if not path.exists():
        return "not run"
    c = pd.read_parquet(path, columns=["symbol", key, "t1", t_exit, "side"])
    fetch = depth_fetch(depth_days(c, t_exit))
    return {"cells_file": str(path), "fetch": fetch, **limit_counts(limit_marks(c, key=key, t_exit=t_exit), key)}


def limread() -> None:
    """R110's AMENDMENT (a weekend at the limit), ONCE, in R91's session after R110's read: the guards, the depth files of R110's
    cells, the marks, the rows → output/tradfi/r110lim/. No gate, no ledger row; R110's files are not touched."""
    import hashlib
    import os
    from . import backtest as bt
    from . import f6
    commit = os.environ.get("FT2_COMMIT", "")
    if not commit:
        raise SystemExit(f"{REGL}: FT2_COMMIT is not set — launch from a clean tree with the commit's id")
    if (RL / "read.json").exists():
        raise SystemExit(f"{REGL} is READ — {RL / 'read.json'} exists; it is read once")
    if HEAD_L not in PLAN_MD.read_text(encoding="utf-8"):
        raise SystemExit(f"{REGL}: {PLAN_MD} does not carry '{HEAD_L}' — a DRAFT is not fetched for or read")
    f6._after("tradfi limread")
    r = pd.read_csv(bt.READS) if bt.READS.exists() else pd.DataFrame(columns=["registration", "fold"])
    held = [R110 / "read.json", R110 / "cells.parquet", bt.READS]
    if not (r["registration"] == REG110).any() or not all(p.exists() for p in held[:2]):
        raise SystemExit(f"{REGL} is read after R110: its row in {bt.READS}, {held[0]} and {held[1]} must exist — the rows are printed AFTER the verdict, never before")
    before = [hashlib.md5(p.read_bytes()).hexdigest() for p in held]
    rec110 = json.loads(held[0].read_text())
    c = pd.read_parquet(held[1])
    gate_w = [w for w in sorted(c.saturday.unique()) if str(w) in set(rec110.get("gate_weekends", []))]
    RL.mkdir(parents=True, exist_ok=True)
    fetch = depth_fetch(depth_days(c))
    m = limit_marks(c)
    counts = limit_counts(m)
    print(f"{REGL}: commit {commit}; R110's word as registered: {rec110.get('verdict')}; depth files {fetch}; row (1), the counts: {json.dumps(counts)}", flush=True)
    rec = {"registration": REGL, "read_at": f"{pd.Timestamp.now('UTC'):%Y-%m-%d %H:%M} UTC", "commit": commit, "r110_verdict": rec110.get("verdict"), "r110_read_md5": before[0],
           "fetch": fetch, "order": NOTIONAL, "tenth": LIM_TENTH, "min_snapshots": LIM_SNAPS, "limit_share": LIM_SHARE, "row_1": counts}
    try:
        rec["row_2"] = limit_rows(c, m, gate_w, rec110.get("verdict")) if rec110.get("book_A") else "R110's gate was NOT READ"
    except Exception as e:                                         # noqa: BLE001 — described rows carry no gate
        rec["row_2_error"] = repr(e)[:400]
    rec["row_3"] = {}
    for name, path, key, t_exit in (("f6_r110x", RX / "cells.parquet", "saturday", "ta"), ("f6_r121 half C", R121 / "c_cells.parquet", "day", "tx")):
        try:
            rec["row_3"][name] = _lim_count(path, name, key, t_exit)
        except Exception as e:                                     # noqa: BLE001
            rec["row_3"][name] = {"error": repr(e)[:400]}
    m.to_parquet(RL / "marks.parquet", index=False)
    (RL / "read.json").write_text(json.dumps(rec, indent=1, default=str))
    after = [hashlib.md5(p.read_bytes()).hexdigest() for p in held]
    assert after == before, f"{REGL}: a file of R110's changed during the step — {[str(p) for p, a, b in zip(held, after, before) if a != b]}"
    print(f"\n{REGL} READ — described rows, no gate, no ledger row; R110's word stands as registered ({rec110.get('verdict')}):",
          json.dumps({k: rec.get(k) for k in ("row_2", "row_2_error", "row_3") if k in rec}, indent=1, default=str), flush=True)


ACTIONS["limread"] = limread


# ================================================================================================ R129 — the US stock perpetuals' WEEKNIGHTS before F6 (PLAN §8, registered 2026-12-28)
# `ft2 tradfi wncheck | wnread`: R109's rule on an ordinary night — a US trading day d (Monday … Thursday) whose next day trades,
# T0 = 16:00 New York on d, the open O = 09:30 on d + 1. Nothing above this line is edited: the beta (`beta_window`, `betas`), the rule
# (`sides`), the book's arithmetic (`book`), the cost rows (`cost_rows`) and E's bar (`verdict`) are R109's own functions.
#   - Two books, each with its own feature: (A) x at T1 = O − 2 h, in at the close of the bar that opens at T1, out at the close of the
#     bar that opens at O + 1 h; (B) x at O, in at the close of the bar that opens at O, out at the close of the bar that opens at 15:55.
#   - One cell set for both books: a beta, bars at T0, T1, O and both entries, both exit bars present, traded dollars in all four
#     entry / exit bars, and no dividend adjustment (two funding stamps within a minute of each other) between T0 and the last exit.
#   - A POSITION whose hold has a funding hole (`wn_fund_ok`) is out — after the ranking, in the real book and in every shuffle alike.
#   - Half E (T0 before 2026-07-01) is read from a frame that ENDS with E's last exit bar; C's labels are computed only for a book that
#     cleared E. `wncheck` is label-free except for E's MDE (the labels' spread under shuffled x — R109's own "before M" number); C's MDE
#     needs C's labels and is printed only if C is read (the registration's Validity (3) and its Bar pull against each other there: the
#     stricter one is kept).
REG129 = "R129"
R129 = OUT / "r129"
SPLIT129 = pd.Timestamp("2026-07-01", tz="UTC")
WN_FIRST = date(2026, 1, 28)                                     # the first listing day of the 29
WN_CLOSE, WN_OPEN, WN_LAST = time(16, 0), time(9, 30), time(15, 55)
WN_MARGIN = pd.Timedelta(hours=12)                               # the last exit bar closes this long before END (R109's margin)
WN_TWIN = pd.Timedelta(minutes=1)                                # two funding stamps this close = the exchange's dividend settlement
WN_TOL = pd.Timedelta(seconds=5)
SEED129 = 129
T_C129, P_C129 = 1.645, 0.05
PLAN129 = {"nights": 80, "cells": 1805, "positions": 630, "E_nights": 40, "C_nights": 40}      # decision ER's count (onboard dates, no bar)
LEV129 = ("SOXLUSDT", "SOXSUSDT", "KORUUSDT")                    # the leveraged funds the record names (DK (clxxix)); described only
BOOKS129 = ("A", "B")


def _reg129() -> str:
    import os
    commit = os.environ.get("FT2_COMMIT", "")
    if not commit:
        raise SystemExit(f"{REG129}: FT2_COMMIT is not set — launch from a clean tree with the commit's id (validity (0))")
    if (R129 / "read.json").exists():
        raise SystemExit(f"{REG129} is READ — {R129 / 'read.json'} exists; it is read once")
    if not any(ln.startswith(f"### {REG129} — REGISTERED") for ln in PLAN_MD.read_text().splitlines()):
        raise SystemExit(f"{REG129}: {PLAN_MD} carries no '### {REG129} — REGISTERED' heading — a draft is not coded against or read")
    return commit


def wn_nights(end: pd.Timestamp = END) -> pd.DataFrame:
    """The Folds line, no price: one row a night — day (d), t0, open, each book's T1 / entry bar / exit bar (their OPEN times), the half."""
    days = _open_days(US_HOLIDAYS, WN_FIRST, end.date())
    rows = []
    for a, b in zip(days, days[1:]):
        if (b - a).days != 1:                                      # a weekend or a holiday lies between: not a night
            continue
        t0, o, last = _utc(a, WN_CLOSE, NY), _utc(b, WN_OPEN, NY), _utc(b, WN_LAST, NY)
        if last + BAR + WN_MARGIN > end:
            continue
        rows.append({"day": a, "night": str(a), "t0": t0, "open": o, "t1A": o - LEAD, "teA": o - LEAD, "txA": o + EXIT_A, "t1B": o, "teB": o, "txB": last,
                     "half": "E" if t0 < SPLIT129 else "C"})
    return pd.DataFrame(rows)


def wn_plan(nm: pd.DataFrame, nights: pd.DataFrame) -> pd.DataFrame:
    """Every (name, night) with the name trading a full day before T0 (R109's line); the beta's ten weekdays cut further in `wn_cells`."""
    out = []
    for r in nm.itertuples():
        n = nights[nights.t0 >= r.onboard + pd.Timedelta(days=1)].copy()
        n["symbol"] = r.symbol
        out.append(n)
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def wn_dividend(idx: pd.DatetimeIndex, a: pd.Timestamp, z: pd.Timestamp) -> bool:
    """Two funding stamps within a minute of each other in (a, z]: the exchange's special settlement on an ex-dividend evening."""
    i = idx[(idx > a) & (idx <= z)]
    return len(i) > 1 and bool(((i[1:] - i[:-1]) <= WN_TWIN).any())


def wn_fund_ok(idx: pd.DatetimeIndex, a: pd.Timestamp, z: pd.Timestamp) -> bool:
    """No funding hole around the hold (a, z]: the name's interval = the median step of its last eight stamps at or before a (steps under
    half an hour — a dividend's twin — apart); a stamp within one interval before a; every stamp due by that interval inside (a, z] is there."""
    b = idx[idx <= a]
    if len(b) < 3:
        return False
    d = np.asarray((b[-8:][1:] - b[-8:][:-1]).total_seconds())
    d = d[d >= 1800]
    if not len(d):
        return False
    step = pd.Timedelta(seconds=float(np.median(d)))
    if a - b[-1] > step + WN_TOL:
        return False
    due = b[-1] + step
    while due <= z:
        if due > a and not ((idx >= due - WN_TOL) & (idx <= due + WN_TOL)).any():
            return False
        due += step
    return True


def wn_cells(plan: pd.DataFrame, perp: pd.DataFrame, cal: pd.DataFrame, fund: pd.DataFrame, labels: bool = True) -> tuple[pd.DataFrame, list]:
    """Per (name, night) that ENTERS: beta, each book's m (T0 → its T1), g (the others' mean), x = m − beta·g, and — with `labels`, read
    only there — the hedged move entry → exit, h<book> (bps, unsigned), with its unhedged part r<book>. Without `labels` no exit PRICE is
    looked up (the exit bar's presence and dollars come from the volume column). Also returns what did not enter, with the reason."""
    P = {k: g.set_index("open_time").close.sort_index() for k, g in perp.groupby("symbol")}
    V = {k: g.set_index("open_time").quote_volume.sort_index() for k, g in perp.groupby("symbol")}
    F = {k: pd.DatetimeIndex(g.ts.sort_values()) for k, g in fund.groupby("symbol")}
    hr = hourly(perp)
    out, dropped = [], []
    for night, w in plan.groupby("night", sort=True):
        n0 = w.iloc[0]
        bt = betas(beta_window(hr, cal, n0.t0), list(w.symbol))
        rows = []
        for s in w.symbol:
            p, v = P.get(s), V.get(s)
            if p is None or s not in bt:
                dropped.append({"symbol": s, "night": night, "why": "no beta"})
                continue
            f = F.get(s)
            if f is not None and wn_dividend(f, n0.t0, n0.txB + BAR):
                dropped.append({"symbol": s, "night": night, "why": "dividend adjustment"})
                continue
            r = {"symbol": s, "night": night, "saturday": night, "day": n0.day, "half": n0.half, "beta": bt[s], "t0": n0.t0,
                 "p0": _at(p, n0.t0), "p1A": _at(p, n0.t1A), "p1B": _at(p, n0.t1B)}
            for b in BOOKS129:
                te, tx = n0[f"te{b}"], n0[f"tx{b}"]
                r.update({f"te{b}": te, f"tx{b}": tx, f"pe{b}": _bar_close(p, te), f"ve{b}": _bar_close(v, te), f"vx{b}": _bar_close(v, tx)})
                if labels:
                    r[f"px{b}"] = _bar_close(p, tx)
            need = ["p0", "p1A", "p1B"] + [f"{k}{b}" for b in BOOKS129 for k in (("pe", "ve", "vx", "px") if labels else ("pe", "ve", "vx"))]
            if all(np.isfinite(r[k]) and r[k] > 0 for k in need):
                rows.append(r)
            else:
                dropped.append({"symbol": s, "night": night, "why": "a bar missing or untraded"})
        c = pd.DataFrame(rows)
        if c.empty:
            continue
        n = len(c)
        for b in BOOKS129:
            c[f"m{b}"] = np.log(c[f"p1{b}"] / c.p0) * 1e4
            c[f"g{b}"] = (c[f"m{b}"].sum() - c[f"m{b}"]) / (n - 1) if n > 1 else np.nan
            c[f"x{b}"] = c[f"m{b}"] - c.beta * c[f"g{b}"]
            if labels:
                c[f"r{b}"] = np.log(c[f"px{b}"] / c[f"pe{b}"]) * 1e4
                c[f"h{b}"] = c[f"r{b}"] - c.beta * ((c[f"r{b}"].sum() - c[f"r{b}"]) / (n - 1) if n > 1 else np.nan)
        c["n"] = n
        out.append(c)
    return (pd.concat(out, ignore_index=True) if out else pd.DataFrame()), dropped


def wn_price(c: pd.DataFrame, legs: pd.DataFrame, fund: pd.DataFrame) -> pd.DataFrame:
    """Per cell and book: the two legs' half-spread + impact (R109's rows of the entry's and the exit's UTC day; a day without one takes
    the name's median, counted in nocost<book>), the funding settled inside the hold in bps of a LONG's cost, and fok<book> — no funding
    hole around the hold. A name without funding rows has fok False: its positions are out, never priced at zero."""
    L = legs.set_index(["symbol", "day"]).leg
    med = legs.groupby("symbol").leg.median()
    F = {k: g.set_index("ts").rate.sort_index() for k, g in fund.groupby("symbol")}
    c = c.copy()
    for b in BOOKS129:
        leg, fnd, fok, miss = [], [], [], []
        for s, a, z in zip(c.symbol, c[f"te{b}"] + BAR, c[f"tx{b}"] + BAR):
            keys = [(s, t.normalize()) for t in (a, z)]
            miss.append(sum(k not in L.index for k in keys))
            leg.append(sum(float(L[k]) if k in L.index else float(med.get(s, np.nan)) for k in keys))
            f = F.get(s)
            fnd.append(float(f[(f.index > a) & (f.index <= z)].sum()) * 1e4 if f is not None else np.nan)
            fok.append(bool(f is not None and wn_fund_ok(f.index, a, z)))
        c[f"legs{b}"], c[f"fund{b}"], c[f"fok{b}"], c[f"nocost{b}"] = leg, fnd, fok, miss
    return c


def wn_sides(c: pd.DataFrame, b: str, x: np.ndarray | None = None, turn: float = 1.0) -> np.ndarray:
    """R109's `sides` per night on the book's own x; then a position with a funding hole is out. `turn` (added for R130: −1.0 turns
    the side round — BUY the k highest x, SELL the k lowest; 1.0 = R129's fade, every R129 call)."""
    s = sides(c[f"x{b}"].to_numpy() if x is None else x, c.saturday.to_numpy())
    if turn != 1.0:
        s = np.where(s != 0, turn * s, 0.0)
    s[~c[f"fok{b}"].to_numpy()] = 0.0
    return s


def wn_stats(c: pd.DataFrame, b: str, order: list, draws: int = DRAWS, seed: int = SEED129, mde_only: bool = False, turn: float = 1.0) -> dict:
    """One book's registered numbers on one half — R109's `stats` with the book's own x and the funding mask. The MDE comes FIRST, from
    the shuffle alone (the labels' spread; the real x is not used); `mde_only` stops there."""
    rng = np.random.default_rng(seed)
    x, wk = c[f"x{b}"].to_numpy(), c.saturday.to_numpy()
    idx = {w: np.flatnonzero(wk == w) for w in np.unique(wk)}
    dg, dn, ds_ = np.full(draws, np.nan), np.full(draws, np.nan), np.full(draws, np.nan)
    for j in range(draws):
        xs = x.copy()
        for i in idx.values():
            xs[i] = x[rng.permutation(i)]
        d = book(c, b, wn_sides(c, b, xs, turn))
        if d["on"].any():
            dg[j], dn[j], ds_[j] = d["gross"].mean(), d["net"].mean(), _tw(d["net"], d["week"])[1]
    out = {"book": b, "draws": draws, "null_sd_gross": float(np.nanstd(dg, ddof=1)), "null_mean_gross": float(np.nanmean(dg)), "null_mean_net": float(np.nanmean(dn)),
           "mde": 2.8 * float(np.nanmedian(ds_))}
    print(f"  book {b}: MDE (2.8 × the night standard error of the net mean, the median over {draws} shuffles — no real x) = {out['mde']:.1f} bps a position; "
          f"the shuffle's sd of the gross mean {out['null_sd_gross']:.1f}", flush=True)
    if mde_only:
        return out
    k = book(c, b, wn_sides(c, b, turn=turn))
    wm, wse, nw = _tw(k["net"], k["week"])
    half = {w: (0 if i < len(order) / 2 else 1) for i, w in enumerate(order)}
    hv = np.array([half[w] for w in k["week"]])
    out.update({"positions": int(k["on"].sum()), "nights": nw, "M_gross": float(k["gross"].mean()), "M_fee": float(k["fee"].mean()), "M_net": float(k["net"].mean()),
                "night_mean_net": wm, "se_d": wse, "t_w": wm / wse if wse and wse > 0 else np.nan,
                "u_net": float((k["net"].mean() - np.nanmean(dn)) / np.nanstd(dn, ddof=1)), "p_net": float((dn >= k["net"].mean()).mean()),
                "u_gross": float((k["gross"].mean() - np.nanmean(dg)) / np.nanstd(dg, ddof=1)), "p_gross": float((dg >= k["gross"].mean()).mean()),
                "half1_gross": float(k["gross"][hv == 0].mean()) if (hv == 0).any() else np.nan,
                "half2_gross": float(k["gross"][hv == 1].mean()) if (hv == 1).any() else np.nan})
    return out


def verdict129c(s: dict) -> str:
    return "CONFIRMED" if s["M_net"] > 0 and s["t_w"] >= T_C129 and s["p_net"] <= P_C129 else "NOT CONFIRMED"


def wn_frames(cut: pd.Timestamp | None = None) -> tuple:
    """The 29 names, R109's own inputs: the 5m bars, the funding rows, the weekend calendar for the betas' open hours. `cut`: nothing
    that opens after it (bars) or is stamped after its bar's close (funding) is kept — E's run ends with E's last exit bar."""
    nm = names()
    nm = nm[nm.utype == "EQUITY"].reset_index(drop=True)
    perp = _load_perp(list(nm.symbol))
    fund = pd.read_parquet(FUNDING, columns=["symbol", "ts", "rate"])
    fund = fund[fund.symbol.astype(str).isin(set(nm.symbol)) & (fund.ts < END)].assign(symbol=lambda d: d.symbol.astype(str))
    if cut is not None:
        perp, fund = perp[perp.open_time <= cut].reset_index(drop=True), fund[fund.ts <= cut + BAR].reset_index(drop=True)
        assert perp.open_time.max() <= cut
    return nm, perp, fund, closures("EQUITY", date(2025, 12, 1), END.date())


def wn_counts(c: pd.DataFrame) -> dict:
    """Label-free counts on priced cells (no label column is touched): a half's nights, cells and, per book, the positions, the holes,
    the cost rows and the entry / exit bars' dollars beside the order."""
    out = {}
    for h, ch in c.groupby("half"):
        ch = ch.reset_index(drop=True)
        size = ch.groupby("night").size()
        row = {"nights_with_cells": int(len(size)), "nights_that_enter (n >= 10)": int((size >= MIN_N).sum()), "cells": int(len(ch)),
               "cells_on_entering_nights": int(size[size >= MIN_N].sum()), "names": int(ch.symbol.nunique()),
               "n_a_night_min_median_max": [int(size.min()), float(size.median()), int(size.max())], "first_night": str(size.index.min()), "last_night": str(size.index.max())}
        for b in BOOKS129:
            raw = sides(ch[f"x{b}"].to_numpy(), ch.saturday.to_numpy())
            s = wn_sides(ch, b)
            pos, hole = ch[s != 0], ch[(raw != 0) & (s == 0)]
            de, dx = pos[f"ve{b}"].to_numpy(), pos[f"vx{b}"].to_numpy()
            row[f"book_{b}"] = {"positions": int(len(pos)), "nights": int(pos.night.nunique()), "positions_a_night_mean": round(len(pos) / max(pos.night.nunique(), 1), 2),
                                "positions_out_for_a_funding_hole": [f"{r.symbol} {r.night}" for r in hole.itertuples()],
                                "legs_on_the_names_median_cost_row": int(pos[f"nocost{b}"].sum()),
                                "leg_bps_median_p90": [round(float((pos[f"legs{b}"] / 2).median()), 2), round(float((pos[f"legs{b}"] / 2).quantile(0.9)), 2)] if len(pos) else None,
                                "entry_bar_usdt_median_p10": [round(float(np.median(de))), round(float(np.quantile(de, 0.1)))] if len(pos) else None,
                                "exit_bar_usdt_median_p10": [round(float(np.median(dx))), round(float(np.quantile(dx, 0.1)))] if len(pos) else None,
                                "share_of_entry_bars_under_the_order": round(float((de < NOTIONAL).mean()), 4) if len(pos) else None,
                                "share_of_exit_bars_under_the_order": round(float((dx < NOTIONAL).mean()), 4) if len(pos) else None}
        out[h] = row
    return out


def wncheck() -> None:
    """R129's Validity (3): the label-free check, read by a person before the read. Both halves' cells are built WITHOUT labels (no exit
    price is looked up); then E's MDE alone, from E's labels under shuffled x on a frame that ends with E's last exit bar. It may be run
    again; it writes no return and no mean."""
    commit = _reg129()
    R129.mkdir(parents=True, exist_ok=True)
    nights = wn_nights()
    nm, perp, fund, cal = wn_frames()
    plan = wn_plan(nm, nights)
    ext = perp.groupby("symbol").open_time.agg(["min", "max", "size"])
    fx = fund.groupby("symbol").ts.agg(["min", "max", "size"])
    print(f"{REG129} check: commit {commit}; {len(nm)} names; nights {len(nights)} ({nights.day.min()} … {nights.day.max()}; E {int((nights.half == 'E').sum())}, "
          f"C {int((nights.half == 'C').sum())}); plan rows {len(plan)}; bars {len(perp):,} to {perp.open_time.max()}; funding rows {len(fund):,}", flush=True)
    c, dropped = wn_cells(plan, perp, cal, fund, labels=False)
    assert not ({f"{k}{b}" for k in ("px", "r", "h") for b in BOOKS129} & set(c.columns))                # no label in the frame
    legs = cost_rows(perp)
    c = wn_price(c, legs, fund)
    why = pd.Series([d["why"] for d in dropped]).value_counts().to_dict() if dropped else {}
    rep = {"registration": REG129, "checked_at": pd.Timestamp.now(tz="UTC").isoformat(timespec="seconds"), "commit": commit, "plan": PLAN129,
           "names": int(len(nm)), "names_with_bars": int(perp.symbol.nunique()), "names_without_bars": sorted(set(nm.symbol) - set(perp.symbol)),
           "first_bar_latest_name": str(ext["min"].max()), "last_bar_min_max": [str(ext["max"].min()), str(ext["max"].max())],
           "names_with_funding_rows": int(fund.symbol.nunique()), "names_without_funding_rows": sorted(set(nm.symbol) - set(fund.symbol)),
           "funding_last_stamp_min": str(fx["max"].min()) if len(fx) else None,
           "plan_rows_that_do_not_enter": why, "dividend_adjusted_cells": [f"{d['symbol']} {d['night']}" for d in dropped if d["why"] == "dividend adjustment"],
           "cost_rows": int(len(legs)), "halves": wn_counts(c)}
    tot = sum(v["nights_that_enter (n >= 10)"] for v in rep["halves"].values())
    rep["entering_against_the_plan"] = {"nights": [tot, PLAN129["nights"]], "cells_on_entering_nights": [sum(v["cells_on_entering_nights"] for v in rep["halves"].values()), PLAN129["cells"]]}
    # E's MDE: E's labels alone, a frame that ends with E's last exit bar
    ne = nights[nights.half == "E"]
    cut = ne.txB.max()
    nm_e, perp_e, fund_e, _ = wn_frames(cut)
    ce, _ = wn_cells(plan[plan.half == "E"], perp_e, cal, fund_e, labels=True)
    ce = wn_price(ce, cost_rows(perp_e), fund_e)
    ce = ce[ce.groupby("night").symbol.transform("size") >= MIN_N].reset_index(drop=True)
    print("E's MDE — the labels' spread under shuffled x, before any mean:", flush=True)
    rep["mde_E"] = {b: {k: round(v, 2) for k, v in wn_stats(ce, b, sorted(ce.night.unique()), mde_only=True).items() if k in ("mde", "null_sd_gross")} for b in BOOKS129}
    rep["pass"] = bool(not rep["names_without_bars"] and not rep["names_without_funding_rows"] and all(v[f"book_{b}"]["positions"] > 0 for v in rep["halves"].values() for b in BOOKS129))
    (R129 / "check.json").write_text(json.dumps(rep, indent=1, default=str))
    print("the label-free counts:\n" + json.dumps(rep, indent=1, default=str))
    print(f"\n{REG129} check (no return read; E's MDE from shuffles alone): {'PASS' if rep['pass'] else 'NOT PASSED — nothing is spent'}", flush=True)


def _wn_rows(c: pd.DataFrame, b: str, turn: float = 1.0) -> dict:
    """The Described line on a half that has been read — no gate."""
    from scipy.stats import spearmanr
    s = wn_sides(c, b, turn=turn)
    on = s != 0
    k = book(c, b, s)
    lev = c.symbol.isin(LEV129).to_numpy()
    dol = c[f"ve{b}"].to_numpy()
    hi = dol >= np.nanmedian(dol[on])

    def gross(m):
        m = m & on
        return {"positions": int(m.sum()), "M_gross": round(float((s[m] * c[f"h{b}"].to_numpy()[m]).mean()), 1) if m.any() else None}

    d = {"net_at_a_fee_of_4.0_a_side": round(float(k["net"].mean() + 2 * (FEE_BPS - 4.0)), 1),
         "unhedged_label_gross": round(float((s[on] * c[f"r{b}"].to_numpy()[on]).mean()), 1),
         "leveraged_funds (SOXL, SOXS, KORU)": gross(lev), "the_other_names": gross(~lev),
         "entry_bars_with_more_dollars": gross(hi), "with_fewer": gross(~hi),
         "by_month_gross": {m: gross((c.night.str[:7] == m).to_numpy()) for m in sorted(c.night.str[:7].unique())},
         "rank_corr_x_h": round(float(spearmanr(c[f"x{b}"], c[f"h{b}"]).statistic), 4)}
    if b == "A":                                                   # the part of (A)'s move made before 09:30 and after it
        pre = np.log(c.p1B / c.peA).to_numpy() * 1e4
        d["gross_unhedged_before_0930"], d["gross_unhedged_after_0930"] = round(float((s[on] * pre[on]).mean()), 1), round(float((s[on] * (c.rA.to_numpy() - pre)[on]).mean()), 1)
    return d


def _wn_half(half: str, nights: pd.DataFrame, books: tuple) -> tuple[dict, pd.DataFrame]:
    """One half's read: its own frame (E's ends with E's last exit bar), the cells with labels, the pricing, the registered numbers."""
    cut = nights[nights.half == "E"].txB.max() if half == "E" else None
    nm, perp, fund, cal = wn_frames(cut)
    plan = wn_plan(nm, nights[nights.half == half])
    c, dropped = wn_cells(plan, perp, cal, fund, labels=True)
    c = wn_price(c, cost_rows(perp), fund)
    c = c[c.groupby("night").symbol.transform("size") >= MIN_N].reset_index(drop=True)
    assert set(c.half) == {half} and (half != "E" or c.txB.max() <= cut)
    order = sorted(c.night.unique())
    print(f"half {half}: cells that enter {len(c)} on {len(order)} nights ({order[0]} … {order[-1]}), {c.symbol.nunique()} names; beta median {c.beta.median():.2f}; "
          f"a leg's cost row median {float((c.legsA / 2).median()):.1f} bps; the MDE, before M:", flush=True)
    res = {}
    for b in books:
        s = wn_stats(c, b, order)
        s["verdict"] = verdict(s) if half == "E" else verdict129c(s)
        res[b] = s
        print(f"  half {half} book {b} — **{s['verdict']}**: net of all {s['M_net']:+.1f} bps a position (fee only {s['M_fee']:+.1f}, gross {s['M_gross']:+.1f}) on {s['positions']} positions, "
              f"{s['nights']} nights; t_d {s['t_w']:+.2f} (se {s['se_d']:.1f}); shuffle: net u {s['u_net']:+.2f} p {s['p_net']:.4f}, gross u {s['u_gross']:+.2f} p {s['p_gross']:.4f}; "
              f"halves gross {s['half1_gross']:+.1f} / {s['half2_gross']:+.1f}", flush=True)
    for b in BOOKS129:
        c[f"side{b}"] = wn_sides(c, b)
    return {"books": res, "cells": int(len(c)), "nights": [str(n) for n in order], "described": {b: _wn_rows(c, b) for b in books}}, c


def wnread() -> None:
    """R129, ONCE: E's two books; then C — ONLY for a book that cleared E. → output/tradfi/r129/."""
    commit = _reg129()
    chk = R129 / "check.json"
    if not chk.exists() or not json.loads(chk.read_text()).get("pass"):
        raise SystemExit(f"{REG129}: no passed label-free check at {chk} — run `ft2 tradfi wncheck` and have it read first (validity (3))")
    nights = wn_nights()
    print(f"{REG129}: commit {commit}; the check of {json.loads(chk.read_text())['checked_at']} (commit {json.loads(chk.read_text())['commit']}); half E first", flush=True)
    e, ce = _wn_half("E", nights, BOOKS129)
    ce.to_parquet(R129 / "e_cells.parquet", index=False)
    cleared = tuple(b for b in BOOKS129 if e["books"][b]["verdict"] == "CLEARS")
    rec = {"registration": REG129, "read_at": pd.Timestamp.now(tz="UTC").isoformat(timespec="seconds"), "commit": commit, "E": e, "cleared_E": list(cleared)}
    rank = {"CLEARS": 2, "UNDER THE BAR": 1, "NOT DETECTABLE": 0}
    line = max((e["books"][b]["verdict"] for b in BOOKS129), key=lambda v: rank[v])
    if cleared:
        print(f"\nhalf C — read for the book(s) that cleared E: {', '.join(cleared)}", flush=True)
        cc, cf = _wn_half("C", nights, cleared)
        cf.to_parquet(R129 / "c_cells.parquet", index=False)
        rec["C"] = cc
        line = "CONFIRMED" if any(cc["books"][b]["verdict"] == "CONFIRMED" for b in cleared) else "CLEARS E, NOT CONFIRMED"
    else:
        rec["C"] = "NOT READ — no book cleared E; C's labels were not computed"
        print("\nhalf C: NOT READ — no book cleared E; C's labels were not computed", flush=True)
    rec["verdict"] = line
    (R129 / "read.json").write_text(json.dumps(rec, indent=1, default=str))
    print(f"\n{REG129} READ — the line: **{line}**")
    print("described (no gate):", json.dumps({"E": e["described"], **({"C": rec["C"]["described"]} if cleared else {})}, indent=1, default=str))


ACTIONS["wncheck"], ACTIONS["wnread"] = wncheck, wnread


# ---------------------------------------------------------------------------------------------------------------------------------------
# R130 (PLAN §8, registered 2026-12-28 21:48 UTC; decision ES) — R129's rule with the side TURNED ROUND, once, on R129's unread half C.
#   - Vadim's word on R130's text sets R129's "no other … side" aside for half C alone, once. Half E is SPENT: no label of an E night is
#     computed here (E's bars enter only as the ten weekdays behind the betas of C's first nights, as they did in R129's check).
#   - The side is ONE parameter (`turn`) of `wn_sides` / `wn_stats` / `_wn_rows`; its default is R129's, so R129's calls are unchanged.
#   - Validity (2) runs BEFORE any mean: the cells, the nights and each book's positions must equal R129's label-free check for C and the
#     registration's own numbers (1,103 cells on 40 nights; 395 positions a book). A mismatch voids: nothing is written, nothing spent.
#   - The bar: a book CONFIRMS at net > 0, p <= 0.025 (the shuffle, one-sided, THIS sign), t_d >= 2.0 and a positive gross in both halves
#     of C's nights; UNDER THE BAR: the gross passes p <= 0.025 and the net <= 0; otherwise NOT DETECTABLE.
REG130 = "R130"
R130 = OUT / "r130"
TURN130 = -1.0
SEED130 = 130
T_130, P_130 = 2.0, 0.025
PLAN130 = {"cells": 1103, "nights": 40, "positions_A": 395, "positions_B": 395}       # the registration's Validity (2), from R129's check


def _reg130() -> str:
    import os
    commit = os.environ.get("FT2_COMMIT", "")
    if not commit:
        raise SystemExit(f"{REG130}: FT2_COMMIT is not set — launch from a clean tree with the commit's id (validity (0))")
    if (R130 / "read.json").exists():
        raise SystemExit(f"{REG130} is READ — {R130 / 'read.json'} exists; it is read once")
    if not any(ln.startswith(f"### {REG130} — REGISTERED") for ln in PLAN_MD.read_text().splitlines()):
        raise SystemExit(f"{REG130}: {PLAN_MD} carries no '### {REG130} — REGISTERED' heading — a draft is not coded against or read")
    return commit


def verdict130(s: dict) -> str:
    if s["M_net"] > 0 and s["p_net"] <= P_130 and s["t_w"] >= T_130 and s["half1_gross"] > 0 and s["half2_gross"] > 0:
        return "CONFIRMS"
    if s["p_gross"] <= P_130 and s["M_net"] <= 0:
        return "UNDER THE BAR"
    return "NOT DETECTABLE"


def wcread() -> None:
    """R130, ONCE: half C alone, both books, the side turned round. → output/tradfi/r130/."""
    commit = _reg130()
    chk = R129 / "check.json"
    if not chk.exists() or not json.loads(chk.read_text()).get("pass"):
        raise SystemExit(f"{REG130}: no passed label-free check of R129 at {chk} — validity (2) compares C's cells with it")
    ck = json.loads(chk.read_text())
    want = ck["halves"]["C"]
    exp = {"cells": want["cells_on_entering_nights"], "nights": want["nights_that_enter (n >= 10)"], **{f"positions_{b}": want[f"book_{b}"]["positions"] for b in BOOKS129}}
    if PLAN130 is not None and exp != PLAN130:
        raise SystemExit(f"{REG130}: VOID before M — the check at {chk} says {exp} for half C, the registration {PLAN130} (validity (2))")
    nights = wn_nights()
    nc = nights[nights.half == "C"].reset_index(drop=True)
    nm, perp, fund, cal = wn_frames()
    assert perp.open_time.max() < END and fund.ts.max() < END                                    # validity (3): nothing of F6
    print(f"{REG130}: commit {commit}; R129's check of {ck['checked_at']} (commit {ck['commit']}); half C alone, the side turned round (BUY the highest x, SELL the lowest); "
          f"bars {len(perp):,} to {perp.open_time.max()}", flush=True)
    c, dropped = wn_cells(wn_plan(nm, nc), perp, cal, fund, labels=True)
    c = wn_price(c, cost_rows(perp), fund)
    c = c[c.groupby("night").symbol.transform("size") >= MIN_N].reset_index(drop=True)
    assert set(c.half) == {"C"} and c.t0.min() >= SPLIT129 and (c.txB + BAR <= END).all()
    order = sorted(c.night.unique())
    got = {"cells": int(len(c)), "nights": int(len(order)), **{f"positions_{b}": int((wn_sides(c, b, turn=TURN130) != 0).sum()) for b in BOOKS129}}
    print(f"validity (2), before any mean — the cells against the check: {got} against {exp}", flush=True)
    if got != exp:
        raise SystemExit(f"{REG130}: VOID before M — half C's cells {got} are not the check's {exp} (validity (2)); nothing is written, nothing is spent")
    R130.mkdir(parents=True, exist_ok=True)
    print(f"half C: cells that enter {len(c)} on {len(order)} nights ({order[0]} … {order[-1]}), {c.symbol.nunique()} names; beta median {c.beta.median():.2f}; "
          f"a leg's cost row median {float((c.legsA / 2).median()):.1f} bps; the MDE, before M:", flush=True)
    res, described = {}, {}
    for b in BOOKS129:
        s = wn_stats(c, b, order, seed=SEED130, turn=TURN130)
        s["verdict"] = verdict130(s)
        res[b] = s
        print(f"  half C book {b}, turned — **{s['verdict']}**: net of all {s['M_net']:+.1f} bps a position (fee only {s['M_fee']:+.1f}, gross {s['M_gross']:+.1f}) on {s['positions']} positions, "
              f"{s['nights']} nights; t_d {s['t_w']:+.2f} (se {s['se_d']:.1f}); shuffle: net u {s['u_net']:+.2f} p {s['p_net']:.4f}, gross u {s['u_gross']:+.2f} p {s['p_gross']:.4f}; "
              f"halves gross {s['half1_gross']:+.1f} / {s['half2_gross']:+.1f}", flush=True)
    for b in BOOKS129:
        d = _wn_rows(c, b, TURN130)
        k = book(c, b, wn_sides(c, b))                                                           # the registered R129 side on C: this book's mirror
        wm, wse, _ = _tw(k["net"], k["week"])
        d["the_fade_on_C (R129's side, the mirror)"] = {"positions": int(k["on"].sum()), "M_gross": round(float(k["gross"].mean()), 1), "M_net": round(float(k["net"].mean()), 1),
                                                        "t_d": round(wm / wse, 2) if wse and wse > 0 else None}
        described[b] = d
        c[f"side{b}"] = wn_sides(c, b, turn=TURN130)
    c.to_parquet(R130 / "c_cells.parquet", index=False)
    rank = {"CONFIRMS": 2, "UNDER THE BAR": 1, "NOT DETECTABLE": 0}
    line = max((res[b]["verdict"] for b in BOOKS129), key=lambda v: rank[v])
    rec = {"registration": REG130, "read_at": pd.Timestamp.now(tz="UTC").isoformat(timespec="seconds"), "commit": commit, "turn": TURN130, "seed": SEED130,
           "check_of_R129": {"checked_at": ck["checked_at"], "commit": ck["commit"]}, "validity_2": {"cells": got, "check": exp},
           "dropped": pd.Series([d["why"] for d in dropped]).value_counts().to_dict() if dropped else {},
           "C": {"books": res, "cells": int(len(c)), "nights": [str(n) for n in order], "described": described}, "verdict": line}
    (R130 / "read.json").write_text(json.dumps(rec, indent=1, default=str))
    print(f"\n{REG130} READ — the line: **{line}**")
    print("described (no gate):", json.dumps(described, indent=1, default=str))


ACTIONS["wcread"] = wcread


# ---------------------------------------------------------------------------------------------------------------------------------------
# R112 (PLAN §8, REGISTERED 2027-01-02 06:05 UTC on Vadim's "register"; drafted 2026-12-08 after decision DM2's audit) — the WEEKDAY
# distance of a US stock perpetual from the vendors' index, faded for an hour as a taker.
#   - The feature is the audit's (`weekday_cells`: dist, dev), called as it is; validity (1) sets every row against the audit's file.
#   - A SIGNAL: |dev| >= 30 at a bar within 300 bps of the index. SELL the rich, BUY the cheap: in at the close of the NEXT bar, out at
#     the close of the bar that opens 60 minutes after the entry bar; one position a name at a time (the next signal that can open one
#     is a bar that opens at the signal + 65 min or later); a signal that makes no position takes nothing.
#   - NO position (label-free data lines, counted in the check): the exit bar opens past the half; the entry or exit bar missing or in a
#     shut part, untraded, or beyond 300 bps; a dividend settlement from 24 h before the signal to the exit's close; a funding hole.
#   - `wk_plan` looks up NO price and no distance after the signal (the 300-bps line apart): the check is built from it alone. Prices
#     enter in `wk_labels`, which only `wkread` calls.
#   - The first half (signal, entry and exit bars open before 2026-07-01 00:00 UTC) is read from a frame that ENDS there; the held-out
#     half's returns are computed only when the first half CLEARS.
REG112 = "R112"
R112 = OUT / "r112"
SPLIT112 = pd.Timestamp("2026-07-01", tz="UTC")
WK_SIGNAL, WK_FAR = 30.0, 300.0
WK_HOLD, WK_EARLY, WK_BACK = pd.Timedelta(minutes=60), pd.Timedelta(minutes=15), pd.Timedelta(hours=24)
WK_AUDIT = OUT / "audit_weekday_cells.parquet"
WK_AUDIT_MD5 = "85e714703787d2a09c96833513a5463b"
WK_EPS = 1e-9
T_112 = 2.0
FEE112_ROW = 4.0                                                 # the fee page of 2026-12-11: described, never the gate
LEV112 = ("KORUUSDT", "SNXXUSDT", "SOXLUSDT", "SOXSUSDT")        # the audit's (clxxxv) and R129's list: described apart
WK_WHY = ("the name holds a position", "the exit bar opens past the half", "the entry or exit bar is missing or in a shut part",
          "the entry or exit bar did not trade", "the entry or exit bar stands beyond 300 bps", "a dividend settlement", "a funding hole")
WK_COLS = ["symbol", "ts", "te", "tx", "part", "dev", "dist", "g", "side", "ve", "vx", "day"]


def _reg112() -> str:
    import os
    commit = os.environ.get("FT2_COMMIT", "")
    if not commit:
        raise SystemExit(f"{REG112}: FT2_COMMIT is not set — launch from a clean tree with the commit's id (validity (0))")
    if (R112 / "read.json").exists():
        raise SystemExit(f"{REG112} is READ — {R112 / 'read.json'} exists; it is read once")
    if not any(ln.startswith(f"### {REG112} — REGISTERED") for ln in PLAN_MD.read_text().splitlines()):
        raise SystemExit(f"{REG112}: {PLAN_MD} carries no '### {REG112} — REGISTERED' heading — a draft is not coded against or read")
    return commit


def wk_session(open_time) -> np.ndarray:
    """The New York session date of a bar — `weekday_part`'s: the next date from 20:00 on."""
    ny = pd.DatetimeIndex(open_time).tz_convert(NY)
    m = np.asarray(ny.hour * 60 + ny.minute)
    return np.asarray((ny.normalize().tz_localize(None) + pd.to_timedelta((m >= 1200).astype(int), unit="D")).date)


def wk_frames(cut: pd.Timestamp | None = None) -> tuple:
    """The 29 names' 5m bars, index bars and funding rows before END; `cut`: no bar that opens at or after it, no funding stamp after it."""
    nm, perp, fund, _ = wn_frames()
    index = pd.read_parquet(INDEX, columns=["symbol", "open_time", "close"])
    index = index.assign(symbol=index.symbol.astype(str))
    index = index[index.symbol.isin(set(nm.symbol)) & (index.open_time < END)].reset_index(drop=True)
    if cut is not None:
        perp, index = perp[perp.open_time < cut].reset_index(drop=True), index[index.open_time < cut].reset_index(drop=True)
        fund = fund[fund.ts <= cut + WN_TOL].reset_index(drop=True)
    return nm, perp, index, fund


def wk_audit_equal(c: pd.DataFrame, stop: pd.Timestamp | None = None) -> dict:
    """Validity (1): the cells' dist and dev against the audit's file, row for row (those that open before `stop`), to 1e-9."""
    import hashlib
    md5 = hashlib.md5(WK_AUDIT.read_bytes()).hexdigest()
    a = pd.read_parquet(WK_AUDIT, columns=["symbol", "open_time", "dist", "dev"])
    a = a.assign(symbol=a.symbol.astype(str))
    if stop is not None:
        a = a[a.open_time < stop]
    m = a.merge(c[["symbol", "open_time", "dist", "dev"]], on=["symbol", "open_time"], how="outer", suffixes=("_a", ""), indicator=True)
    both = m[m["_merge"] == "both"]
    nan_off = int((both.dev.isna() != both.dev_a.isna()).sum())
    d_dist = float((both.dist - both.dist_a).abs().max()) if len(both) else np.nan
    d_dev = float((both.dev - both.dev_a).abs().max()) if both.dev.notna().any() else 0.0
    out = {"audit_md5": md5, "audit_md5_is_the_registered": md5 == WK_AUDIT_MD5, "rows_audit": int(len(a)), "rows_now": int(len(c)),
           "rows_only_in_the_audit": int((m["_merge"] == "left_only").sum()), "rows_only_now": int((m["_merge"] == "right_only").sum()),
           "dev_missing_on_one_side": nan_off, "max_abs_diff_dist": d_dist, "max_abs_diff_dev": d_dev}
    out["ok"] = bool(out["audit_md5_is_the_registered"] and len(a) > 0 and len(a) == len(c) == len(both) and nan_off == 0 and d_dist <= WK_EPS and d_dev <= WK_EPS)
    return out


def wk_plan(c: pd.DataFrame, fund: pd.DataFrame, lo: float = WK_SIGNAL, hi: float = np.inf, start: pd.Timestamp | None = None,
            stop: pd.Timestamp | None = None) -> tuple[pd.DataFrame, dict]:
    """The rule WITHOUT a price: per name, in time order, each signal (lo <= |dev| < hi at a bar within 300 bps, its bar opening in
    [start, stop)) either opens a position — entry bar = the next, exit bar = the one that opens 60 min after the entry bar — or is
    counted under the first reason that stops it (`WK_WHY`, in that order). Returns the positions and the counts."""
    F = {k: pd.DatetimeIndex(g.ts.sort_values()) for k, g in fund.groupby("symbol")}
    why = {k: 0 for k in WK_WHY}
    rows, n_sig = [], 0
    for s, g in c.groupby("symbol", sort=True):
        g = g.sort_values("open_time")
        t = pd.DatetimeIndex(g.open_time)
        dist, dev, vol, part = g.dist.to_numpy(), g.dev.to_numpy(), g.quote_volume.to_numpy(), g.part.to_numpy()
        near = np.abs(dist) <= WK_FAR
        sig = np.flatnonzero(np.isfinite(dev) & (np.abs(dev) >= lo) & (np.abs(dev) < hi) & near)
        if start is not None:
            sig = sig[np.asarray(t[sig] >= start)]
        if stop is not None:
            sig = sig[np.asarray(t[sig] < stop)]
        ie_, ix_ = t.get_indexer(t[sig] + BAR), t.get_indexer(t[sig] + BAR + WK_HOLD)
        f, free = F.get(s), None
        n_sig += len(sig)
        for i, ie, ix in zip(sig, ie_, ix_):
            ts_ = t[i]
            te, tx = ts_ + BAR, ts_ + BAR + WK_HOLD
            if free is not None and ts_ < free:
                why[WK_WHY[0]] += 1
            elif stop is not None and tx >= stop:
                why[WK_WHY[1]] += 1
            elif ie < 0 or ix < 0:
                why[WK_WHY[2]] += 1
            elif not (vol[ie] > 0 and vol[ix] > 0):
                why[WK_WHY[3]] += 1
            elif not (near[ie] and near[ix]):
                why[WK_WHY[4]] += 1
            elif f is not None and wn_dividend(f, ts_ - WK_BACK, tx + BAR):
                why[WK_WHY[5]] += 1
            elif f is None or not wn_fund_ok(f, te + BAR, tx + BAR):
                why[WK_WHY[6]] += 1
            else:
                sg = float(np.sign(dev[i]))
                rows.append({"symbol": s, "ts": ts_, "te": te, "tx": tx, "part": part[i], "dev": float(dev[i]), "dist": float(dist[i]), "g": sg, "side": -sg,
                             "ve": float(vol[ie]), "vx": float(vol[ix])})
                free = tx
    p = pd.DataFrame(rows, columns=WK_COLS[:-1])
    p["day"] = wk_session(p.te) if len(p) else []
    return p, {"signals": int(n_sig), "signals_without_a_position": why, "positions": int(len(p))}


def wk_price(p: pd.DataFrame, legs: pd.DataFrame, fund: pd.DataFrame) -> pd.DataFrame:
    """Per position: the two legs' half-spread + impact (`cost_rows` of the entry's and the exit's UTC day; a day without a row takes the
    name's median, counted in `nocost`) and the funding settled in (entry close, exit close], bps of a LONG's cost. No price is read."""
    L = legs.set_index(["symbol", "day"]).leg
    med = legs.groupby("symbol").leg.median()
    F = {k: g.set_index("ts").rate.sort_index() for k, g in fund.groupby("symbol")}
    leg, fnd, miss = [], [], []
    for s, a, z in zip(p.symbol, p.te + BAR, p.tx + BAR):
        keys = [(s, t.normalize()) for t in (a, z)]
        miss.append(sum(k not in L.index for k in keys))
        leg.append(sum(float(L[k]) if k in L.index else float(med.get(s, np.nan)) for k in keys))
        f = F.get(s)
        fnd.append(float(f[(f.index > a) & (f.index <= z)].sum()) * 1e4 if f is not None else np.nan)
    return p.assign(legs=leg, fund=fnd, nocost=miss)


def wk_labels(p: pd.DataFrame, c: pd.DataFrame, perp: pd.DataFrame, index: pd.DataFrame) -> pd.DataFrame:
    """THE LABELS — read only here: the perpetual's and the index's closes at the entry and the exit bar, the perpetual's close at the bar
    that opens 15 min after the entry bar, the deviation at the entry and the exit bar; r, ri, r15 = the log moves from the entry, bps."""
    p = p.copy()
    p["t15"] = p.te + WK_EARLY
    for col, key, src, val in (("pe", "te", perp, "close"), ("px", "tx", perp, "close"), ("p15", "t15", perp, "close"), ("ie", "te", index, "close"),
                               ("ix", "tx", index, "close"), ("dev_e", "te", c, "dev"), ("dev_x", "tx", c, "dev")):
        m = p[["symbol", key]].merge(src[["symbol", "open_time", val]], left_on=["symbol", key], right_on=["symbol", "open_time"], how="left")
        assert len(m) == len(p)
        p[col] = m[val].to_numpy()
    assert len(p) == 0 or (np.isfinite(p[["pe", "px", "ie", "ix"]].to_numpy()).all() and (p[["pe", "px", "ie", "ix"]].to_numpy() > 0).all())
    p["r"], p["ri"], p["r15"] = np.log(p.px / p.pe) * 1e4, np.log(p.ix / p.ie) * 1e4, np.log(p.p15 / p.pe) * 1e4
    return p


def wk_returns(p: pd.DataFrame, fee: float = FEE_BPS) -> pd.DataFrame:
    """gross = side × the perpetual's move; net of fee = gross − two fees; net of all = that − the two legs − side × the funding."""
    gross = p.side * p.r
    return p.assign(gross=gross, net_fee=gross - 2 * fee, net=gross - 2 * fee - p.legs - p.side * p.fund)


def wk_mde(p: pd.DataFrame) -> float:
    """2.8 × sqrt(Σ d²) / D over the daily means d of the net: the standard error under a zero mean — it needs no sign."""
    d = p.groupby("day").net.mean()
    return 2.8 * float(np.sqrt((d ** 2).sum())) / len(d) if len(d) else np.nan


def wk_stats(p: pd.DataFrame) -> dict:
    """The registered numbers of one half, from positions with labels, prices and returns."""
    gm, gse, _ = _tw(p.gross.to_numpy(), p.day.to_numpy())
    nm_, nse, nd = _tw(p.net.to_numpy(), p.day.to_numpy())
    order = sorted(p.day.unique())
    first = set(order[: (len(order) + 1) // 2])
    h1 = p.day.isin(first).to_numpy()
    base = float((p.g * p.dev_e).mean())
    return {"positions": int(len(p)), "days": nd, "names": int(p.symbol.nunique()), "M_gross": float(p.gross.mean()), "M_fee": float(p.net_fee.mean()), "M_net": float(p.net.mean()),
            "day_mean_net": nm_, "se_d": nse, "t_d": nm_ / nse if nse and nse > 0 else np.nan,
            "day_mean_gross": gm, "se_d_gross": gse, "t_d_gross": gm / gse if gse and gse > 0 else np.nan,
            "half1_gross": float(p.gross[h1].mean()) if h1.any() else np.nan, "half2_gross": float(p.gross[~h1].mean()) if (~h1).any() else np.nan,
            "decomposition": {"distance_at_entry (g × dev), mean bps": round(base, 2),
                              "share_closed_by_the_perpetual": round(float((-p.g * p.r).mean()) / base, 3) if base else None,
                              "share_closed_by_the_index": round(float((p.g * p.ri).mean()) / base, 3) if base else None,
                              "share_still_open_at_the_exit": round(float((p.g * p.dev_x).mean()) / base, 3) if base and p.dev_x.notna().all() else None}}


def verdict112(s: dict) -> str:
    if s["M_net"] > 0 and s["t_d"] >= T_112 and s["half1_gross"] > 0 and s["half2_gross"] > 0:
        return "CLEARS"
    if s["M_gross"] <= 0 and s["t_d_gross"] <= -T_112:
        return "THE PERPETUAL LEADS"
    return "NOT DETECTABLE"


def wk_counts(p: pd.DataFrame, cnt: dict) -> dict:
    """Label-free counts on a plan with its cost rows: no price, no return."""
    out = dict(cnt)
    if not len(p):
        return out
    per_day = p.groupby("day").size()
    out.update({"days": int(len(per_day)), "names": int(p.symbol.nunique()), "first_signal": str(p.ts.min()), "last_exit_bar": str(p.tx.max()),
                "positions_a_day_median_max": [float(per_day.median()), int(per_day.max())],
                "share_of_positions_on_the_ten_busiest_days": round(float(per_day.nlargest(10).sum() / len(p)), 3),
                "by_part": {k: int(v) for k, v in p.part.value_counts().items()}, "sells_buys": [int((p.side < 0).sum()), int((p.side > 0).sum())],
                "by_name": {k: int(v) for k, v in p.symbol.value_counts().items()},
                "abs_dev_at_the_signal_p50_p90": [round(float(p.dev.abs().median()), 1), round(float(p.dev.abs().quantile(0.9)), 1)],
                "leg_bps_median_p90": [round(float((p.legs / 2).median()), 2), round(float((p.legs / 2).quantile(0.9)), 2)],
                "legs_on_the_names_median_cost_row": int(p.nocost.sum()), "positions_with_a_settlement_inside_the_hold": int((p.fund != 0).sum()),
                "entry_bar_usdt_median_p10": [round(float(p.ve.median())), round(float(p.ve.quantile(0.1)))],
                "exit_bar_usdt_median_p10": [round(float(p.vx.median())), round(float(p.vx.quantile(0.1)))],
                "share_of_entry_bars_under_the_order": round(float((p.ve < NOTIONAL).mean()), 4),
                "share_of_exit_bars_under_the_order": round(float((p.vx < NOTIONAL).mean()), 4)})
    return out


def wkcheck() -> None:
    """R112's label-free check (added at the registration, line 9), read whole before the read; it may be run again. Validity (1) on every
    row of the audit's file; per half the signals, what each data line removes, the positions and their bars' dollars. No price at or
    after an entry is looked up: `wk_plan` and `wk_price` alone."""
    commit = _reg112()
    R112.mkdir(parents=True, exist_ok=True)
    nm, perp, index, fund = wk_frames()
    assert perp.open_time.max() < END and index.open_time.max() < END and fund.ts.max() < END
    c = weekday_cells(perp, index, nm)
    v1 = wk_audit_equal(c)
    legs = cost_rows(perp)
    print(f"{REG112} check: commit {commit}; {len(nm)} names; bars {len(perp):,} to {perp.open_time.max()}; index bars {len(index):,}; funding rows {len(fund):,}; "
          f"cells {len(c):,} ({c.open_time.min()} … {c.open_time.max()})", flush=True)
    halves = {}
    for h, a, z in (("first", None, SPLIT112), ("held_out", SPLIT112, None)):
        p, cnt = wk_plan(c, fund, start=a, stop=z)
        assert not ({"pe", "px", "r", "ri", "gross", "net", "dev_e", "dev_x"} & set(p.columns))                # no label in the frame
        halves[h] = wk_counts(wk_price(p, legs, fund), cnt)
    rep = {"registration": REG112, "checked_at": pd.Timestamp.now(tz="UTC").isoformat(timespec="seconds"), "commit": commit, "split": str(SPLIT112),
           "names": int(len(nm)), "names_without_bars": sorted(set(nm.symbol) - set(perp.symbol)), "names_without_index_bars": sorted(set(nm.symbol) - set(index.symbol)),
           "names_without_funding_rows": sorted(set(nm.symbol) - set(fund.symbol)), "cells": int(len(c)), "cells_before_the_split": int((c.open_time < SPLIT112).sum()),
           "cost_rows": int(len(legs)), "validity_1": v1, "halves": halves}
    rep["pass"] = bool(v1["ok"] and not rep["names_without_bars"] and not rep["names_without_index_bars"] and not rep["names_without_funding_rows"]
                       and halves["first"]["positions"] > 0)
    (R112 / "check.json").write_text(json.dumps(rep, indent=1, default=str))
    print("the label-free counts:\n" + json.dumps(rep, indent=1, default=str))
    print(f"\n{REG112} check (no return read): {'PASS' if rep['pass'] else 'NOT PASSED — nothing is spent'}", flush=True)


def _wk_row(p: pd.DataFrame) -> dict:
    if not len(p):
        return {"positions": 0}
    m, se, nd = _tw(p.net.to_numpy(), p.day.to_numpy())
    return {"positions": int(len(p)), "days": nd, "M_gross": round(float(p.gross.mean()), 1), "M_net": round(float(p.net.mean()), 1),
            "t_d": round(m / se, 2) if se and se > 0 else None}


def wk_described(p: pd.DataFrame, c: pd.DataFrame, perp: pd.DataFrame, index: pd.DataFrame, legs: pd.DataFrame, fund: pd.DataFrame,
                 start: pd.Timestamp | None, stop: pd.Timestamp | None) -> dict:
    """The Described line on a half that has been read — no gate, none a candidate."""
    d = {f"net_at_a_fee_of_{FEE112_ROW}_a_side": round(float(p.net.mean() + 2 * (FEE_BPS - FEE112_ROW)), 1),
         "by_part": {k: _wk_row(p[p.part == k]) for k in PARTS}, "other_signals (each its own chain of positions)": {}}
    for name, lo, hi in (("20 <= |dev| < 30", 20.0, 30.0), ("|dev| >= 40", 40.0, np.inf)):
        q, _ = wk_plan(c, fund, lo=lo, hi=hi, start=start, stop=stop)
        d["other_signals (each its own chain of positions)"][name] = _wk_row(wk_returns(wk_price(wk_labels(q, c, perp, index), legs, fund)))
    e = p[p.r15.notna()]
    d["the_holds_first_15_minutes"] = {"positions": int(len(e)), "M_gross_to_15_min": round(float((e.side * e.r15).mean()), 1) if len(e) else None,
                                       "M_gross_of_the_same_positions": round(float(e.gross.mean()), 1) if len(e) else None}
    hr = c.assign(hour=c.open_time.dt.floor("h")).groupby(["symbol", "hour"]).quote_volume.sum().groupby("symbol").median()
    rich = set(hr[hr >= hr.median()].index)
    d["names_by_median_dollars_a_name_hour"] = {"the_half_with_more": _wk_row(p[p.symbol.isin(rich)]), "the_half_with_fewer": _wk_row(p[~p.symbol.isin(rich)])}
    d["leveraged_funds (KORU, SNXX, SOXL, SOXS)"] = _wk_row(p[p.symbol.isin(LEV112)])
    d["the_other_names"] = _wk_row(p[~p.symbol.isin(LEV112)])
    return d


def _wk_half(label: str, p: pd.DataFrame, c: pd.DataFrame, perp: pd.DataFrame, index: pd.DataFrame, fund: pd.DataFrame) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    """One half's read from its plan: the labels, the pricing, the MDE BEFORE M, the registered numbers, the word."""
    legs = cost_rows(perp)
    p = wk_returns(wk_price(wk_labels(p, c, perp, index), legs, fund))
    mde = wk_mde(p)
    print(f"{label}: {len(p)} positions on {p.day.nunique()} days, {p.symbol.nunique()} names; a leg's cost row median {float((p.legs / 2).median()):.1f} bps; "
          f"the MDE, before M (2.8 × the day standard error under a zero mean — no sign): {mde:.1f} bps a position", flush=True)
    s = wk_stats(p)
    s["mde"] = mde
    s["verdict"] = verdict112(s)
    print(f"  {label} — **{s['verdict']}**: net of all {s['M_net']:+.1f} bps a position (fee only {s['M_fee']:+.1f}, gross {s['M_gross']:+.1f}); t_d {s['t_d']:+.2f} (se {s['se_d']:.1f}); "
          f"gross t_d {s['t_d_gross']:+.2f}; halves gross {s['half1_gross']:+.1f} / {s['half2_gross']:+.1f}; the decomposition {json.dumps(s['decomposition'])}", flush=True)
    return s, p, legs


def wkread() -> None:
    """R112, ONCE: the first half from a frame that ends at 2026-07-01; the held-out half ONLY if the first CLEARS. → output/tradfi/r112/."""
    commit = _reg112()
    chk = R112 / "check.json"
    if not chk.exists() or not json.loads(chk.read_text()).get("pass"):
        raise SystemExit(f"{REG112}: no passed label-free check at {chk} — run `ft2 tradfi wkcheck` and have it read first")
    ck = json.loads(chk.read_text())
    nm, perp, index, fund = wk_frames(SPLIT112)
    assert perp.open_time.max() < SPLIT112 and index.open_time.max() < SPLIT112 and fund.ts.max() <= SPLIT112 + WN_TOL          # validity (2)
    c = weekday_cells(perp, index, nm)
    v1 = wk_audit_equal(c, stop=SPLIT112)
    print(f"{REG112}: commit {commit}; the check of {ck['checked_at']} (commit {ck['commit']}); the first half's frame ends at {perp.open_time.max()}; "
          f"validity (1), before any mean: {json.dumps(v1)}", flush=True)
    if not v1["ok"]:
        raise SystemExit(f"{REG112}: VOID before M — the cells are not the audit's file (validity (1)); nothing is written, nothing is spent")
    p, cnt = wk_plan(c, fund, stop=SPLIT112)
    want = ck["halves"]["first"]["positions"]
    if len(p) != want:
        raise SystemExit(f"{REG112}: VOID before M — the first half's plan holds {len(p)} positions, the check {want}; nothing is written, nothing is spent")
    assert (p.tx < SPLIT112).all() and (p.ts < p.te).all() and (p.te < p.tx).all()                                          # validity (2)
    R112.mkdir(parents=True, exist_ok=True)
    first, p, legs = _wk_half("the first half (before 2026-07-01)", p, c, perp, index, fund)
    rec = {"registration": REG112, "read_at": pd.Timestamp.now(tz="UTC").isoformat(timespec="seconds"), "commit": commit,
           "check": {"checked_at": ck["checked_at"], "commit": ck["commit"]}, "validity_1": v1, "first": {**first, "counts": cnt}, "verdict": first["verdict"]}
    (R112 / "read.json").write_text(json.dumps(rec, indent=1, default=str))                       # the read is spent from here on
    p.to_parquet(R112 / "first_positions.parquet", index=False)
    rec["first"]["described"] = wk_described(p, c, perp, index, legs, fund, None, SPLIT112)
    line = first["verdict"]
    if line == "CLEARS":
        print("\nthe held-out half — read because the first half CLEARS", flush=True)
        nm2, perp2, index2, fund2 = wk_frames()
        assert perp2.open_time.max() < END and index2.open_time.max() < END
        c2 = weekday_cells(perp2, index2, nm2)
        v2 = wk_audit_equal(c2)
        p2, cnt2 = wk_plan(c2, fund2, start=SPLIT112)
        if not v2["ok"] or len(p2) != ck["halves"]["held_out"]["positions"]:
            rec["held_out"] = f"NOT READ — validity: the cells against the audit {v2['ok']}, the plan {len(p2)} against the check's {ck['halves']['held_out']['positions']}"
            line = "CLEARS THE FIRST HALF; THE HELD-OUT HALF VOID BEFORE M"
        else:
            assert (p2.ts >= SPLIT112).all()
            second, p2, legs2 = _wk_half("the held-out half (2026-07-01 … 09-14)", p2, c2, perp2, index2, fund2)
            p2.to_parquet(R112 / "held_out_positions.parquet", index=False)
            second["described"] = wk_described(p2, c2, perp2, index2, legs2, fund2, SPLIT112, None)
            rec["held_out"] = {**second, "counts": cnt2}
            line = "CLEARS IN BOTH HALVES" if second["verdict"] == "CLEARS" else "CLEARS THE FIRST HALF, NOT THE HELD-OUT"
    else:
        rec["held_out"] = "NOT READ — the first half did not clear; no price of the held-out half was looked up"
        print("\nthe held-out half: NOT READ — the first half did not clear; no price of it was looked up", flush=True)
    rec["verdict"] = line
    (R112 / "read.json").write_text(json.dumps(rec, indent=1, default=str))
    print(f"\n{REG112} READ — the line: **{line}**")
    print("described (no gate):", json.dumps({"first": rec["first"]["described"], **({"held_out": rec["held_out"]["described"]} if isinstance(rec["held_out"], dict) else {})},
                                             indent=1, default=str))


ACTIONS["wkcheck"], ACTIONS["wkread"] = wkcheck, wkread
