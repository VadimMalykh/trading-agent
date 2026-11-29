"""R105 (PLAN §8) — the LOADERS that feed `refit`'s pure builders, and the two `allgbm` sources that call them.

A source is `fn(M, grid, names, cut=None) -> {feature: frame}` like `allgbm.SOURCES`' (it reads `allgbm.CTX` for the build's end and member
list). `cut` is the causal check's: everything stamped after it is dropped from EVERY input file before the builders run — the harness
rebuilds each source on the market cut at a midpoint and holds the values at or before it identical (0.0).

Nothing dated at or after 2026-09-15 is used: the cost rows and the free year's caps are filtered when the file is read, TradingView's
caps and the daily maxima on the next line after it, and every frame is asserted.

Stated where the code is narrower than the registration's sentence (each written before any fit):
  the cap      `tv_cryptocap`'s valid series to 2025-11-27, `supply_year` from 2025-11-28 — whose file begins 2025-11-29: that one day has no
               cap. A base `supply_year` resolved to an UNRANKED coin of a SHARED ticker is absent (the sector map's clause), and so is a
               base whose free-year cap disagrees with its valid TradingView series by more than 2× (the median ratio over their common
               days before 2026-09-15; label-free) — another coin's cap is worse than none. DOT and BEAT have no cap in the file: absent.
  `oi_cap`     "the open interest known at t × the close": the archive's `oi` (contracts) by `audit.features`' rule — the row stamped ts
               is used from ts + 5 min, carried at most 15 min — times the market's close at t.
  `first_bar`  the open time of the name's first 1d kline (`refitdata`), a UTC midnight.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from . import allgbm as ag
from . import audit, coinbase, cost, data, refit, refitdata, universe
from . import backtest as bt
from .ceiling import BAR, NOTIONAL

CUT = pd.Timestamp("2026-09-15", tz="UTC")
TV_CAPS, TV_MAP = Path("output/tv1/caps_wide.parquet"), Path("output/tv1/series_by_base.csv")
YEAR, YEAR_COINS = Path("output/supply/year.parquet"), Path("output/supply/year_coins.csv")
TV_LAST = pd.Timestamp("2025-11-27", tz="UTC")               # TradingView's series to this day; the free year after it
AGREE = 2.0                                                  # a free-year series more than this factor from the base's valid TradingView series: another coin
FILES_MD5 = {"output/tv1/caps_wide.parquet": "32768093272dbd81bd994dd279681c2b", "output/tv1/series_by_base.csv": "beb7c8f9c5397c74a6afb29dbb248cce",
             "output/supply/year.parquet": "ad0249000f7e3fc889974a90a1647506", "output/supply/year_coins.csv": "bdfd73092292516885995c1b36ceb1ed",
             "data/refit_daily_max.parquet": "40690f97a101ef0cc1bffb7de4bc22bf", "data/refit_first_bar.csv": "5c5ef71f994a7d01b51bbbe316e59d2c"}
DAY = pd.Timedelta(days=1)


def _end(cut: pd.Timestamp | None) -> pd.Timestamp:
    e = min(ag.CTX["end"], CUT)
    return e if cut is None else min(e, cut)


def _utc_days(ix) -> pd.DatetimeIndex:
    ix = pd.DatetimeIndex(pd.to_datetime(ix, utc=True))
    return ix.floor("D")


# ---- the loaders: each returns frames whose every row is dated before `end` ------------------------------------------------------------
def cost_frames(names: list[str], end: pd.Timestamp) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(spread_cal_bps, imp_10000) as UTC day × name, the rows `backtest.load_costs` would take (the twelve from `cost_daily`, their days
    before the tape from `cost_daily_pre`, every other name from `cost_daily_wide`), days strictly before `end`'s day."""
    cols, flt = ["symbol", "day", "spread_cal_bps", f"imp_{NOTIONAL}"], [("day", "<", end.floor("D"))]
    rd = lambda p: pd.read_parquet(p, columns=cols, filters=flt).assign(symbol=lambda x: x["symbol"].astype(str))      # noqa: E731
    d = rd(cost.DAILY)
    if cost.DAILY_PRE.exists():
        pre = rd(cost.DAILY_PRE)
        d = pd.concat([pre[pre["day"] < cost.TAPE_START], d[d["day"] >= cost.TAPE_START]], ignore_index=True)
    if cost.DAILY_WIDE.exists():
        w = rd(cost.DAILY_WIDE)
        d = pd.concat([d, w[~w["symbol"].isin(set(d["symbol"]))]], ignore_index=True)
    d = d[d["symbol"].isin(set(names)) & (d["day"] < end.floor("D"))]
    piv = lambda c: d.pivot(index="day", columns="symbol", values=c).reindex(columns=names)      # noqa: E731
    return piv("spread_cal_bps"), piv(f"imp_{NOTIONAL}")


def cap_by_base(end: pd.Timestamp, tv_caps: Path = TV_CAPS, tv_map: Path = TV_MAP, year: Path = YEAR, year_coins: Path = YEAR_COINS) -> tuple[pd.DataFrame, dict]:
    """UTC day × base: the market cap (USD), days before min(`end`, 2026-09-15); and what was dropped."""
    lim = min(end, CUT).floor("D")
    caps = pd.read_parquet(tv_caps)
    caps.index = _utc_days(caps.index)
    caps = caps[caps.index < CUT.floor("D")]                                          # nothing of F6 past this line
    m = pd.read_csv(tv_map)
    m = m[m["tv"].notna() & m["valid"].astype(bool) & m["tv"].isin(caps.columns)].drop_duplicates("base")
    tv = caps[list(m["tv"])].set_axis(list(m["base"]), axis=1)
    tv = tv.where(tv > 0)
    y = pd.read_parquet(year, columns=["base", "day", "market_cap"], filters=[("day", "<", CUT.floor("D"))])
    y["day"] = _utc_days(y["day"])
    Y = y[y["market_cap"] > 0].pivot(index="day", columns="base", values="market_cap")
    c = pd.read_csv(year_coins)
    shared_unranked = sorted(set(c[(c["rank"] >= refit.UNRANKED) & (c["candidates"] > 1)]["base"]) & set(Y.columns))
    both = [b for b in Y.columns if b in tv.columns]
    common = Y.index.intersection(tv.index)
    with np.errstate(invalid="ignore", divide="ignore"):
        ratio = (Y.loc[common, both] / tv.loc[common, both]).median()
    disagree = sorted(ratio.index[(ratio > AGREE) | (ratio < 1 / AGREE)])
    Y = Y.drop(columns=sorted(set(shared_unranked) | set(disagree)))
    C = pd.concat([tv[tv.index <= TV_LAST], Y[Y.index > TV_LAST]]).sort_index()
    C = C[C.index < lim]
    assert not len(C) or C.index.max() < CUT
    return C, {"tv_series": int(tv.shape[1]), "year_bases": int(Y.shape[1]), "year_dropped_unranked_shared": shared_unranked, "year_dropped_disagree_with_tv": disagree,
               "year_checked_against_tv": len(both)}


def cap_frame(names: list[str], end: pd.Timestamp, **paths) -> pd.DataFrame:
    """UTC day × name: the cap of the name's base (a 1000× contract and its coin share one)."""
    C, _ = cap_by_base(end, **paths)
    out = pd.DataFrame({n: C[b] if (b := coinbase.base(n)) in C.columns else np.nan for n in names}, index=C.index)
    return out.reindex(columns=names)


def oi_contracts(index5: pd.DatetimeIndex, names: list[str], end: pd.Timestamp) -> pd.DataFrame:
    """The archive's open interest (contracts) on the market's 5m index: the row stamped ts used from ts + 5 min (never past `end`), carried ≤ 3 bars."""
    m = data.load("metrics", columns=["symbol", "ts", "oi"], symbols=names)
    m = m[(m["ts"] + BAR <= end) & (m["ts"] >= index5[0] - DAY)]
    m["symbol"] = m["symbol"].astype(str)
    return m.pivot(index="ts", columns="symbol", values="oi").shift(freq=BAR).reindex(index=index5, columns=names).ffill(limit=3)


def fund_window(names: list[str], grid: pd.DatetimeIndex, last: pd.Timestamp, end: pd.Timestamp, hold: int = ag.HOLD, latency: int = bt.LATENCY,
                funding: pd.DataFrame | None = None) -> tuple[np.ndarray, np.ndarray]:
    """grid × names: (the funding of the label's own bars, bps — the sum of the rates stamped in (t + latency bars, t + latency + hold bars],
    what a long pays and a short receives; the number of those events). NaN where the label's last bar is past `last` (no label there)."""
    f = data.load("funding_archive", columns=["symbol", "ts", "rate"], symbols=names) if funding is None else funding
    f = f[f["ts"] < end]
    sym = f["symbol"].astype(str).to_numpy()
    a = (grid + latency * BAR).asi8
    b = (grid + (latency + hold) * BAR).asi8
    out, cnt = np.full((len(grid), len(names)), np.nan), np.zeros((len(grid), len(names)))
    ok = b <= last.value
    for j, s in enumerate(names):
        e = f[sym == s].sort_values("ts")
        ts = pd.DatetimeIndex(e["ts"]).asi8
        c = np.concatenate([[0.0], np.cumsum(e["rate"].to_numpy(dtype=float) * 1e4)])
        lo, hi = np.searchsorted(ts, a, "right"), np.searchsorted(ts, b, "right")
        out[:, j] = np.where(ok, c[hi] - c[lo], np.nan)
        cnt[:, j] = hi - lo
    return out, cnt


# ---- the two sources -------------------------------------------------------------------------------------------------------------------
def src_candle_built(M: bt.Market, grid: pd.DatetimeIndex, names: list[str], cut: pd.Timestamp | None = None) -> dict[str, pd.DataFrame]:
    """S2's six: `secrel_1h / 4h / 1d`, `dist_high`, `range_1d`, `age`."""
    end = _end(cut)
    assert M.index[-1] <= CUT
    cell = audit.member_mask(universe.members(ag.CTX["members"]), np.asarray(names), grid)
    D, first = refitdata.load()
    D = D[D.index < end.floor("D")]                                                   # whole days before the end's day
    F = refit.secrel(M.close, grid, names, cell, refit.sector_labels(names))
    F["dist_high"] = refit.dist_high(M.close, grid, names, D.reindex(columns=names), first)
    F["range_1d"] = refit.range_1d(M.high, M.low, M.close, grid, names)
    F["age"] = refit.age(grid, names, first)
    assert tuple(F) == refit.CANDLE_BUILT, list(F)
    return F


def src_size_cost(M: bt.Market, grid: pd.DatetimeIndex, names: list[str], cut: pd.Timestamp | None = None) -> dict[str, pd.DataFrame]:
    """S3's four: `cost_leg`, `cap_rank`, `turn_cap`, `oi_cap`."""
    end = _end(cut)
    assert M.index[-1] <= CUT
    sp, im = cost_frames(names, end)
    cap = cap_frame(names, end)
    assert (not len(sp) or sp.index.max() < CUT) and (not len(cap) or cap.index.max() < CUT)
    oi = oi_contracts(M.index, names, end).reindex(grid) * M.close.reindex(index=grid, columns=names)
    F = {"cost_leg": refit.cost_leg(sp, im, grid, names)}
    F |= refit.size_inputs(cap, M.dv, oi, grid, names)
    assert tuple(F) == refit.SIZE_COST, list(F)
    return F


NEW_SOURCES = {"candle_built": src_candle_built, "size_cost": src_size_cost}


def causal(B: dict, sources: dict | None = None) -> float:
    """The new sources rebuilt on the market cut at the grid's midpoint, every input file cut there too: the largest difference (or the count
    of cells present in one and absent in the other) at the cells at or before it. 0.0 = causal."""
    sources = NEW_SOURCES if sources is None else sources
    M, grid, names = B["M"], B["grid"], B["names"]
    mid = grid[len(grid) // 2]
    g = grid[grid <= mid]
    Mc = M.until(mid + pd.Timedelta(1, "ns"))
    d = 0.0
    for fn in sources.values():
        full, again = fn(M, grid, names), fn(Mc, g, names, cut=mid)
        for k in full:
            a, b = full[k].reindex(index=g, columns=names), again[k].reindex(index=g, columns=names)
            both = a.notna() & b.notna()
            x = (a - b).abs().where(both).max().max()
            d = max(d, float(x) if np.isfinite(x) else 0.0, float((a.isna() != b.isna()).sum().sum()))
    return d
