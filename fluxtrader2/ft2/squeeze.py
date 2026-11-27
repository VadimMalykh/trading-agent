"""Decision DC1 (docs/PLAN.md P8, 2026-11-28): the ONE-DAY SQUEEZE studied on the training span F1+F2 (the screener's ranks 1–120 there).

This file holds the LABEL-FREE count only — `ft2 squeeze count`. It opens timestamps and null flags: no price, no return, no
forecast, no model file. The read's code is written after the registration's commit (R103 is a DRAFT until Vadim's word).

A NAME-DAY is (coin, day d): the coin is on the frozen F1+F2 member list or next-sixty list in the 30-day block that holds d. The
study's clock is the one-day book's: in at d 00:05 UTC, out at (d+1) 00:05. The count says, per fold and list, how many name-days have
  entry / exit   a 5m bar at d 00:05 and at (d+1) 00:05 (the outcome exists);
  path           ≥ 280 of the 288 bars from d 00:05 to (d+1) 00:00 (the stop's part can walk the day);
  each input known at d 00:00 — the day before whole (≥ 280 bars of d−1), ≥ 20 whole days among the 30 before d (the turnover's
                 month), a funding settlement in (d−1 00:00, d 00:00], open interest at d 00:00 and at (d−1) 00:00 (a non-null
                 row in the last 15 minutes)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import data, folds, next60data as nd, universe

OUT = Path("output/squeeze")
LISTS = {"members": universe.MEMBERS_CSV, "next sixty": nd.LISTS["f12"]}
SPLIT = pd.Timestamp("2024-01-01", tz="UTC")                 # F1 | F2
PATH_MIN, MONTH, MONTH_MIN = 280, 30, 20
OI_WINDOW = pd.Timedelta(minutes=15)
DAY = pd.Timedelta(days=1)
CHECKS = ("entry", "exit", "path", "day_before", "month", "funding", "oi_now", "oi_before")


def name_days() -> pd.DataFrame:
    """One row a (list, fold, symbol, day). A block reaches from its start to the next block's start, 30 days at most, and never past
    its own fold's end (F1's last block is cut at 2024-01-01; F2's blocks start again at its embargoed start, 2024-01-03); a day is
    kept if its exit bar, (d+1) 00:05, is inside the fold."""
    parts = []
    for k, p in LISTS.items():
        m = pd.read_csv(p)
        m["block"] = pd.to_datetime(m["block"], utc=True)
        starts = sorted(m["block"].unique())
        for i, a in enumerate(starts):
            a = pd.Timestamp(a)
            fold = "F1" if a < SPLIT else "F2"
            b = min(a + nd.BLOCK, folds.bounds(fold)[1], *([pd.Timestamp(starts[i + 1])] if i + 1 < len(starts) else []))
            days = pd.date_range(a.floor("D"), b - pd.Timedelta(seconds=1), freq="D")
            days = days[days + DAY + pd.Timedelta(minutes=5) < folds.bounds(fold)[1]]
            syms = m.loc[m["block"] == a, "symbol"].astype(str).to_numpy()
            parts.append(pd.DataFrame({"list": k, "fold": fold, "symbol": np.repeat(syms, len(days)), "day": np.tile(days, len(syms))}))
    D = pd.concat(parts, ignore_index=True)
    D["day"] = _ns(D["day"])
    return D


def _ns(x) -> pd.DatetimeIndex:
    return pd.DatetimeIndex(pd.to_datetime(x, utc=True)).as_unit("ns")


def eligible(D: pd.DataFrame, bars: pd.DataFrame, fund: pd.DataFrame, oi: pd.DataFrame) -> pd.DataFrame:
    """`D` with one boolean a check. `bars`: (symbol, open_time) of the 5m table; `fund`: (symbol, ts) of the settlements; `oi`:
    (symbol, ts) of the metrics rows whose open interest is not null. Timestamps only."""
    D = D.copy()
    D["symbol"], D["day"] = D["symbol"].astype(str), _ns(D["day"])
    b = pd.DataFrame({"symbol": bars["symbol"].astype(str).to_numpy(), "t": _ns(bars["open_time"])})
    at5 = b[(b["t"] - b["t"].dt.floor("D")) == pd.Timedelta(minutes=5)].assign(day=lambda x: x["t"].dt.floor("D"))[["symbol", "day"]].drop_duplicates()
    D = D.merge(at5.assign(entry=True), on=["symbol", "day"], how="left")
    D = D.merge(at5.assign(day=at5["day"] - DAY, exit=True), on=["symbol", "day"], how="left")
    b["pday"] = (b["t"] - pd.Timedelta(minutes=5)).dt.floor("D")                 # the path's day: d 00:05 … (d+1) 00:00
    n_path = b.groupby(["symbol", "pday"]).size().rename("n_path").reset_index().rename(columns={"pday": "day"})
    D = D.merge(n_path, on=["symbol", "day"], how="left")
    b["cday"] = b["t"].dt.floor("D")                                             # the calendar day: the inputs' days
    whole = (b.groupby(["symbol", "cday"]).size() >= PATH_MIN).rename("whole").reset_index()
    parts = []
    for s, g in whole.groupby("symbol", sort=False):
        days = pd.date_range(g["cday"].min(), g["cday"].max() + DAY, freq="D")
        w = g.set_index("cday")["whole"].reindex(days, fill_value=False).astype(float)
        parts.append(pd.DataFrame({"symbol": s, "day": days, "day_before": w.shift(1).fillna(0).to_numpy() > 0, "n_month": w.shift(1).rolling(MONTH, min_periods=1).sum().fillna(0).to_numpy()}))
    W = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=["symbol", "day", "day_before", "n_month"])
    W["day"] = _ns(W["day"])
    D = D.merge(W, on=["symbol", "day"], how="left")
    f = pd.DataFrame({"symbol": fund["symbol"].astype(str).to_numpy(), "t": _ns(fund["ts"]).floor("min")})   # the archive's stamp carries milliseconds
    f["day"] = (f["t"] - pd.Timedelta(seconds=1)).dt.floor("D") + DAY            # a settlement in (d−1 00:00, d 00:00] is known at d 00:00
    D = D.merge(f[["symbol", "day"]].drop_duplicates().assign(funding=True), on=["symbol", "day"], how="left")
    o = pd.DataFrame({"symbol": oi["symbol"].astype(str).to_numpy(), "t": _ns(oi["ts"])})
    o["day"] = o["t"].dt.ceil("D")                                               # the 00:00 it is the latest row for
    o = o[o["day"] - o["t"] <= OI_WINDOW][["symbol", "day"]].drop_duplicates()
    D = D.merge(o.assign(oi_now=True), on=["symbol", "day"], how="left")
    D = D.merge(o.assign(day=o["day"] + DAY, oi_before=True), on=["symbol", "day"], how="left")
    D["path"], D["month"] = D["n_path"].fillna(0) >= PATH_MIN, D["n_month"].fillna(0) >= MONTH_MIN
    for k in CHECKS:
        D[k] = D[k].fillna(False).astype(bool)
    D["outcome"] = D["entry"] & D["exit"]
    D["stop_part"] = D["outcome"] & D["path"]
    D["guard_part"] = D["outcome"] & D[["day_before", "month", "funding", "oi_now", "oi_before"]].all(axis=1)
    return D.drop(columns=["n_path", "n_month"])


def table(E: pd.DataFrame) -> pd.DataFrame:
    cols = ["outcome", "stop_part", "guard_part", *CHECKS]
    rows = []
    for (lst, fold), g in [*E.groupby(["list", "fold"], sort=True), *((("both lists", f), g) for f, g in E.groupby("fold", sort=True)), (("both lists", "F1+F2"), E)]:
        rows.append({"list": lst, "fold": fold, "names": g["symbol"].nunique(), "days": g["day"].nunique(), "name_days": len(g), **{k: int(g[k].sum()) for k in cols}})
    return pd.DataFrame(rows)


def _read(path: Path, tcol: str, names: list[str], a: pd.Timestamp, b: pd.Timestamp, notnull: str | None = None) -> pd.DataFrame:
    import pyarrow.dataset as ds
    f = ds.field("symbol").isin(names) & (ds.field(tcol) >= a.to_pydatetime()) & (ds.field(tcol) < b.to_pydatetime())
    if notnull:
        f = f & ds.field(notnull).is_valid()
    return ds.dataset(path).to_table(filter=f, columns=["symbol", tcol]).to_pandas()


def count() -> pd.DataFrame:
    D = name_days()
    names = sorted(D["symbol"].unique())
    a, b = D["day"].min() - pd.Timedelta(days=MONTH + 1), D["day"].max() + 2 * DAY
    bars = _read(data.PROC / "candles_5m_archive.parquet", "open_time", names, a, b)
    fund = _read(data.PROC / "funding_archive.parquet", "ts", names, a, b).rename(columns={"ts": "ts"})
    oi = _read(data.PROC / "metrics.parquet", "ts", names, a, b, notnull="oi")
    E = eligible(D, bars, fund, oi)
    T = table(E)
    OUT.mkdir(parents=True, exist_ok=True)
    E.to_parquet(OUT / "name_days.parquet", index=False)
    T.to_csv(OUT / "count.csv", index=False)
    none = sorted(set(names) - set(E.loc[E["outcome"], "symbol"]))
    text = "\n".join(["# Decision DC1 — the label-free count of the squeeze study's name-days (F1+F2, the screener's ranks 1–120)\n",
                      f"generated {pd.Timestamp.now('UTC'):%Y-%m-%d %H:%M} UTC · timestamps and null flags only: no price, no return, no forecast. {len(names)} names; first day {D['day'].min().date()}, "
                      f"last {D['day'].max().date()}. `outcome` = a bar at d 00:05 and at (d+1) 00:05; `stop_part` = outcome and ≥ {PATH_MIN} bars on the day's path; `guard_part` = outcome and every input "
                      "known at d 00:00 (the last five columns).\n", T.to_markdown(index=False), "\n", f"Names with no name-day that has an outcome: {none or 'none'}\n"])
    (OUT / "count.md").write_text(text)
    (OUT / "count.json").write_text(json.dumps({"names": len(names), "rows": {"bars": len(bars), "funding": len(fund), "oi": len(oi)}, "names_without_outcome": none}, indent=1))
    print(text, flush=True)
    return T


def main(action: str) -> None:
    {"count": count}[action]()
