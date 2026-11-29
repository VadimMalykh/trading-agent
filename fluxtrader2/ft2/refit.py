"""R105 (PLAN §8; P8 block DE3) — the refit's ten new inputs, as PURE builders: frames in, frames out, no file read except the frozen sector map.

Every builder returns a frame on (grid × names) whose value at t uses nothing stamped after t; `allgbm.build` then enters each like the 33 (the
percentile rank among the bar's member cells). The loaders (the year of daily highs before a market's start, the caps joined by coin id, the open
interest's notional) and the harness (`ft2 refit dev`) are written after these, each Data line counted first. No label, no forecast, no fit here.

Stated where the code is narrower than the registration's sentence:
  `dist_high` — "the trailing 364 days" is the 364 WHOLE UTC days before t's day plus t's day so far (364 … 365 days), so that the year before a
               market's start needs daily maxima only.
  `range_1d`  — "its own median at the same hour over the 28 days before" needs ≥ 14 of those 28 values, else absent.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from . import coinbase

SECTOR_CSV = Path(__file__).resolve().parent / "sector_map.csv"       # frozen 2026-11-29, md5 9510cbdda8243bd5ca18355653527957
UNRANKED = 10**6
SECREL = {"secrel_1h": 12, "secrel_4h": 48, "secrel_1d": 288}          # 5m bars
MIN_SECTOR_PEERS = 3                                                    # OTHER member cells of the sector at the bar
HIGH_DAYS, HIGH_MIN_LIFE = 364, 90
RANGE_BARS, RANGE_DAYS, RANGE_MIN = 288, 28, 14
COST_LAG, CAP_LAG, TURN_DAYS = 1, 7, 30                                 # whole UTC days
CANDLE_BUILT = (*SECREL, "dist_high", "range_1d", "age")                # step S2, in this order
SIZE_COST = ("cost_leg", "cap_rank", "turn_cap", "oi_cap")              # step S3, in this order
DAY = pd.Timedelta(days=1)


def sector_labels(names: list[str], path: Path | str = SECTOR_CSV) -> np.ndarray:
    """The sector of each contract's base from the frozen map; "" = unmapped: no row, an unresolved base, sector "other", or an UNRANKED coin taken
    from a SHARED ticker (`rank` 1000000 and `candidates` > 1 — many of those are another coin; R105's clause)."""
    T = pd.read_csv(path).set_index("base")
    bad = (~T["resolved"].astype(bool)) | (T["sector"] == "other") | ((T["rank"] >= UNRANKED) & (T["candidates"] > 1))
    s = T["sector"].where(~bad, "")
    return np.array([s.get(coinbase.base(n), "") for n in names], dtype=object)


def secrel(close: pd.DataFrame, grid: pd.DatetimeIndex, names: list[str], cell: np.ndarray, sector: np.ndarray) -> dict[str, pd.DataFrame]:
    """The name's log return over the window minus the mean return of the OTHER member cells of its sector at the bar (≥ 3 of them, else absent).
    `cell`: grid × names, the bar's members; `sector`: one label a name, "" = unmapped (absent, and nobody's peer)."""
    lc = np.log(close.reindex(columns=names).where(lambda x: x > 0))
    out = {}
    for k, bars in SECREL.items():
        r = (lc - lc.shift(bars)).reindex(grid).to_numpy(dtype=float)
        r = np.where(cell & np.isfinite(r), r, np.nan)
        o = np.full(r.shape, np.nan)
        for s in sorted(set(sector) - {""}):
            j = np.flatnonzero(sector == s)
            x = r[:, j]
            ok = ~np.isnan(x)
            n = ok.sum(1, keepdims=True)
            tot = np.nansum(x, 1, keepdims=True)
            with np.errstate(invalid="ignore", divide="ignore"):
                others = (tot - np.where(ok, x, 0.0)) / (n - 1)
            o[:, j] = np.where(ok & (n - 1 >= MIN_SECTOR_PEERS), x - others, np.nan)
        out[k] = pd.DataFrame(o, index=grid, columns=names)
    return out


def _day(ix: pd.DatetimeIndex) -> pd.DatetimeIndex:
    return ix.floor("D")


def daily_max_close(close: pd.DataFrame) -> pd.DataFrame:
    """The highest 5m close of each UTC day (a bar belongs to the day its close time falls in) — the loader computes the same on the year before."""
    return close.groupby(_day(close.index)).max()


def dist_high(close: pd.DataFrame, grid: pd.DatetimeIndex, names: list[str], daily_max: pd.DataFrame, first_bar: pd.Series) -> pd.DataFrame:
    """log(close ÷ the highest 5m close of the 364 whole UTC days before t's day and of t's day up to t); the high of the name's life if it has
    90 … 363 days of it, absent under 90. `daily_max`: UTC day × names, the days the window needs before `close` begins (a day in both takes the
    larger); `first_bar`: the perpetual's first bar, a name."""
    c = close.reindex(columns=names)
    own = daily_max_close(c)
    if daily_max is not None and len(daily_max):                                      # a day in both: the larger (each is a maximum over that day's closes)
        ext = daily_max.reindex(columns=names)
        ext.index = _day(pd.DatetimeIndex(ext.index))
        days = own.index.union(ext.index)
        D = pd.DataFrame(np.fmax(own.reindex(days).to_numpy(dtype=float), ext.reindex(days).to_numpy(dtype=float)), index=days, columns=names)
    else:
        D = own
    D = D.reindex(pd.date_range(D.index.min(), D.index.max(), freq="D"))
    before = D.shift(1).rolling(HIGH_DAYS, min_periods=1).max()                       # the 364 whole days before the row's day
    today = c.groupby(_day(c.index)).cummax().reindex(grid)                           # t's day up to t
    hi = np.fmax(before.reindex(_day(grid)).to_numpy(dtype=float), today.to_numpy(dtype=float))
    x = c.reindex(grid).to_numpy(dtype=float)
    life = (grid.to_numpy()[:, None] - pd.DatetimeIndex(first_bar.reindex(names)).to_numpy()[None, :]) / np.timedelta64(1, "D")
    with np.errstate(invalid="ignore", divide="ignore"):
        o = np.where((life >= HIGH_MIN_LIFE) & (x > 0) & (hi > 0), np.log(x / hi), np.nan)
    return pd.DataFrame(o, index=grid, columns=names)


def range_1d(high: pd.DataFrame, low: pd.DataFrame, close: pd.DataFrame, grid: pd.DatetimeIndex, names: list[str]) -> pd.DataFrame:
    """(the highest high − the lowest low) ÷ the close over the trailing 24 hours, against its own median at the same hour over the 28 days before."""
    h, l, c = (x.reindex(columns=names) for x in (high, low, close))
    r = (h.rolling(RANGE_BARS, min_periods=RANGE_BARS).max() - l.rolling(RANGE_BARS, min_periods=RANGE_BARS).min()) / c.where(c > 0)
    hours = pd.date_range(r.index.min().ceil("h"), r.index.max().floor("h"), freq="h")
    H = r.reindex(hours)
    med = pd.concat([H[H.index.hour == k].shift(1).rolling(RANGE_DAYS, min_periods=RANGE_MIN).median() for k in range(24)]).sort_index()
    return (H / med.where(med > 0)).reindex(grid)


def age(grid: pd.DatetimeIndex, names: list[str], first_bar: pd.Series) -> pd.DataFrame:
    """Days since the perpetual's first bar (absent before it)."""
    d = (grid.to_numpy()[:, None] - pd.DatetimeIndex(first_bar.reindex(names)).to_numpy()[None, :]) / np.timedelta64(1, "D")
    return pd.DataFrame(np.where(d >= 0, d, np.nan), index=grid, columns=names)


def lag_daily(daily: pd.DataFrame, grid: pd.DatetimeIndex, names: list[str], lag_days: int) -> pd.DataFrame:
    """The row of the UTC day `lag_days` whole days before t's day (lag 1 at any t of day d: day d − 1, complete before t); a missing day is absent,
    never carried forward."""
    D = daily.reindex(columns=names)
    D.index = _day(pd.DatetimeIndex(D.index))
    o = D.reindex(_day(grid) - lag_days * DAY)
    o.index = grid
    return o


def cost_leg(spread_bps: pd.DataFrame, impact_bps: pd.DataFrame, grid: pd.DatetimeIndex, names: list[str]) -> pd.DataFrame:
    """Half the spread + the impact at 10,000 from the name's own cost row of the last whole UTC day before t."""
    return lag_daily(spread_bps / 2 + impact_bps, grid, names, COST_LAG)


def size_inputs(cap: pd.DataFrame, dv: pd.DataFrame, oi_notional: pd.DataFrame, grid: pd.DatetimeIndex, names: list[str]) -> dict[str, pd.DataFrame]:
    """`cap_rank`: the cap of the UTC day seven days before t; `turn_cap`: the median daily dollar volume of the 30 whole days before t ÷ it;
    `oi_cap`: the open interest's notional known at t ÷ it. `cap`: UTC day × names (USD); `dv`: the market's 5m dollar volume; `oi_notional`:
    any index ≤ grid's, USD, known at its stamp. No cap that day: all three absent."""
    c = lag_daily(cap.where(cap > 0), grid, names, CAP_LAG)
    daily = dv.reindex(columns=names).groupby(_day(dv.index)).sum(min_count=1)
    daily = daily.reindex(pd.date_range(daily.index.min(), daily.index.max(), freq="D"))
    turn = lag_daily(daily.rolling(TURN_DAYS, min_periods=TURN_DAYS // 2).median(), grid, names, 1)
    oi = oi_notional.reindex(columns=names).reindex(grid)
    return {"cap_rank": c, "turn_cap": turn / c, "oi_cap": oi / c}
