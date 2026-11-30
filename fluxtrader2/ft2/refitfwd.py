"""R106 (docs/PLAN.md §8, registered 2026-11-29) — R105's frozen file on F6 as DESCRIBED rows, NO gate: `ft2 refit forward`.

The LAST read of R91's session (on or after 2027-03-18), after R91, R93, R98, R99 and R104's rows. It licenses nothing and moves no bar.

The session has ONE F6 build (the file takes R89's 33 inputs — none of R105's ten new ones is in it) and three models on it:
  `forecast_file(B)`   R105's file scored on that build's scorable cells → output/refit/r106/forecast.parquet (the form R89's read saves).
  `forward(...)`       (a) R89's statistic for this file on F6's coin cells and the paired daily IC difference against R89's file and
                       R98's (R105's statistic (I): the day's share of the fold's pooled correlation; Newey–West 2 daily lags);
                       (b) R99's rule UNCHANGED on this file's forecast, a taker on the rebuilt cost rows (`allbook.forward` with R99's
                       parameters) — the mean hedged net a position, its se, the two halves; the share of its position-days R99's own
                       book also holds; the paired daily difference of the two books' hedged net;
                       (c) the same positions with R104's +20 % stop (`squeeze.stop_rows`).
The shared function prints R91's verdict word for (b)'s mean: here it is NOT a gate and is not carried into the rows.
Written after R105's file was frozen; tested on planted frames only — no F6 bar is read before the session.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from . import allbook as ab
from . import allgbm as ag
from . import backtest as bt
from . import refitdev as rd
from .ceiling import _ic_pooled, day_lags, hac

REG, NAME = "R106", "r106"
OUT = Path("output/refit/r106")
FIRST = ("R91", "R93", "R98", "R99")                         # their (·, F6) ledger rows come first
STOP = 0.20


def _md5(p: Path | str) -> str:
    return hashlib.md5(Path(p).read_bytes()).hexdigest()


def guard(registration: str = REG) -> None:
    """The block exists without DRAFT; F6 has ended; R91, R93, R98 and R99 have read it; R106 has not; the file is R105's."""
    m = re.search(rf"^### {registration} .*$", bt.PLAN.read_text(), flags=re.M) if bt.PLAN.exists() else None
    if not m:
        raise SystemExit(f"no '### {registration} ' block in {bt.PLAN}: write the registration before the read")
    if "DRAFT" in m.group(0):
        raise SystemExit(f"{registration}'s heading says DRAFT")
    if pd.Timestamp.now("UTC") < ab.F6_END:
        raise SystemExit(f"{registration} is read once, after F6's last bar ({ab.F6_END:%Y-%m-%d}); a look is the read")
    r = pd.read_csv(bt.READS) if bt.READS.exists() else pd.DataFrame(columns=["registration", "fold"])
    for first in FIRST:
        if not ((r["registration"] == first) & (r["fold"] == "F6")).any():
            raise SystemExit(f"{registration} is the session's last read: no ({first}, F6) row in {bt.READS}")
    if ((r["registration"] == registration) & (r["fold"] == "F6")).any():
        raise SystemExit(f"{registration} has already read F6 ({bt.READS}): once")
    if _md5(rd.MODEL_FILE) != rd.MODEL_MD5:
        raise SystemExit(f"{rd.MODEL_FILE} is not R105's frozen file ({rd.MODEL_MD5})")


def forecast_file(B: dict, out: Path | None = None) -> Path:
    """R105's file scored on the session's F6 build (`allgbm.build`'s dict): the 33 inputs by name, the scorable cells, saved as R89's
    read saves a forecast (t, symbol, f, z). Nothing is fitted."""
    import lightgbm as lgb
    if _md5(rd.MODEL_FILE) != rd.MODEL_MD5:
        raise SystemExit(f"{rd.MODEL_FILE} is not R105's frozen file ({rd.MODEL_MD5})")
    names_ = [k for _, k in B["src_of"]]
    recipe = json.loads(rd.RECIPE_FILE.read_text())
    cols = [names_.index(k) for k in recipe["inputs"]]
    model = lgb.Booster(model_file=str(rd.MODEL_FILE))
    assert model.num_feature() == len(cols) == 33 and recipe["inputs"] == ag.R89_FEATURES
    f = ag.trees_score(model, B["X"], B["scorable"], cols)
    grid, names = B["grid"], B["names"]
    o = pd.DataFrame({"t": np.repeat(grid.to_numpy(), len(names)), "symbol": np.tile(np.asarray(names), len(grid)), "f": f.ravel(), "z": B["z"].ravel()})
    out = OUT / "forecast.parquet" if out is None else Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    o[~np.isnan(o["f"])].to_parquet(out, index=False)
    return out


# ---- (a) ---------------------------------------------------------------------------------------------------------------------------------
def _wide(fc: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray, pd.DatetimeIndex]:
    fc = fc.assign(t=pd.to_datetime(fc["t"], utc=True))
    F, Z = fc.pivot(index="t", columns="symbol", values="f").sort_index(), fc.pivot(index="t", columns="symbol", values="z").sort_index()
    Z = Z.reindex(index=F.index, columns=F.columns)
    days = pd.DatetimeIndex(F.index).floor("D")
    return F.to_numpy(float), Z.to_numpy(float), (days - days[0]).days.to_numpy(), pd.DatetimeIndex(days.unique())


def daily_ic(fc: pd.DataFrame) -> pd.Series:
    """R105's statistic (I) on a saved forecast: each day's share of the pooled uncentred correlation of f with z re-centred at the bar on
    the cells that have a forecast; its mean is `allgbm.ic_row`'s IC. Indexed by UTC day."""
    f, z, day, days = _wide(fc)
    zr = ag.centre(z, ~np.isnan(f) & ~np.isnan(z))
    ok = ~np.isnan(zr)
    d = np.repeat(day[:, None], f.shape[1], 1)
    s = _ic_pooled(f[ok], zr[ok], d[ok], min_cells=1)
    first = days[0]
    return pd.Series(s, index=pd.date_range(first, periods=len(s), freq="D")).dropna()


def ic_rows(mine: pd.DataFrame, others: dict[str, pd.DataFrame]) -> dict:
    """(a): this file's IC on its cells (R89's statistic) and, against each other file, the paired daily difference (mine − theirs)."""
    f, z, day, _ = _wide(mine)
    out = {"this_file": ag.ic_row(f, z, day), "paired": {}}
    a = daily_ic(mine)
    cells = set(zip(pd.to_datetime(mine["t"], utc=True), mine["symbol"].astype(str)))
    for k, fc in others.items():
        same = cells == set(zip(pd.to_datetime(fc["t"], utc=True), fc["symbol"].astype(str)))
        b = daily_ic(fc)
        d = (a - b).dropna()
        m, se, n = hac(d.to_numpy(), rd.NW_LAGS)
        out["paired"][k] = {"same_cells": bool(same), "mean": m, "se": se, "t": m / se if se else np.nan, "days": n, "their_ic": float(b.mean())}
    return out


# ---- (b) ---------------------------------------------------------------------------------------------------------------------------------
def position_days(fills: pd.DataFrame) -> set:
    """The (symbol, UTC day) pairs a book holds a position on — the entry stamp's day and each whole day of the hold after it."""
    f = fills[fills["net_bps"].notna()]
    e = pd.DatetimeIndex(pd.to_datetime(f["entry_t"], utc=True)).floor("D")
    n = np.maximum(np.round((pd.DatetimeIndex(pd.to_datetime(f["exit_t"], utc=True)) - pd.DatetimeIndex(pd.to_datetime(f["entry_t"], utc=True))) / pd.Timedelta(days=1)).astype(int), 1)
    return {(s, d + pd.Timedelta(days=int(k))) for s, d, m in zip(f["symbol"].astype(str), e, n) for k in range(m)}


def shared_share(mine: pd.DataFrame, theirs: pd.DataFrame) -> float:
    a, b = position_days(mine), position_days(theirs)
    return len(a & b) / len(a) if a else float("nan")


def paired_books(mine: pd.DataFrame, theirs: pd.DataFrame) -> dict:
    """The two books' mean (hedged net − the hedge's cost) a position by ENTRY day, paired on the days both enter; mine − theirs, HAC with
    the cap's lags (`allbook.hedged_stats`' own)."""
    day = lambda f: (f.dropna(subset=["net_bps"]).assign(d=lambda x: pd.DatetimeIndex(pd.to_datetime(x["t"], utc=True)).floor("D")).groupby("d")["hedged_net_bps"].mean() - ab.HEDGE_BPS)      # noqa: E731
    d = (day(mine) - day(theirs)).dropna()
    m, se, n = hac(d.to_numpy(), day_lags(ab.CAP_BARS))
    return {"mean": m, "se": se, "t": m / se if se else np.nan, "days": n}


def forward(fc105: Path | str | None = None, fc89: Path | str | None = None, fc98: Path | str | None = None, guarded: bool = True) -> dict:
    """The rows, once. The three forecasts are the session's saved files: R105's (`forecast_file`), R89's (R91's read) and R98's."""
    from . import squeeze as sq
    if guarded:
        guard()
    OUT.mkdir(parents=True, exist_ok=True)
    fc105, fc89, fc98 = Path(fc105 or OUT / "forecast.parquet"), Path(fc89 or "output/allgbm/r91/forecast.parquet"), Path(fc98 or "output/allgbm/r98/forecast_f6.parquet")
    rd_ = lambda p: (lambda d: d[(pd.to_datetime(d["t"], utc=True) >= ab.F6_START) & (pd.to_datetime(d["t"], utc=True) < ab.F6_END)])(pd.read_parquet(p))      # noqa: E731
    rows: dict = {"registration": REG, "decides": "nothing: described rows, no gate", "model_md5": _md5(rd.MODEL_FILE), "forecasts_md5": {p.name + "@" + p.parent.name: _md5(p) for p in (fc105, fc89, fc98)}}
    rows["a"] = ic_rows(rd_(fc105), {"R89's file": rd_(fc89), "R98's file": rd_(fc98)})
    (OUT / "rows.json").write_text(json.dumps(rows, indent=1, default=str))
    g = ab.forward(fc105, NAME, REG, guard=guard if guarded else False, rule=ab.positions99, left="left_tenth", check=ab.check99,
                   strategy="refit forward: R99's rule on R105's file — DESCRIBED rows, no gate",
                   params={"tenth": ab.TENTH, "band": ab.TENTH, "hour_utc": 0, "fund_entry": ab.FUND_ENTRY, "fund_exit": ab.FUND_EXIT, "cap_bars": ab.CAP_BARS, "hedge_bps": ab.HEDGE_BPS,
                           "model_md5": rd.MODEL_MD5})
    mine, theirs = pd.read_parquet(ab.OUT / NAME / "fills.parquet"), pd.read_parquet(ab.OUT / ab.NAME99 / "fills.parquet")
    rows["b"] = {"positions": g["trades"], "mean_hedged_net_bps": g["mean"], "se": g["se"], "first_half": g["first_half"], "last_half": g["last_half"],
                 "share_of_position_days_r99_also_holds": shared_share(mine, theirs), "paired_daily_difference_against_r99": paired_books(mine, theirs)}
    (OUT / "rows.json").write_text(json.dumps(rows, indent=1, default=str))
    try:                                                                             # (c): a failure voids this row only
        f = mine[mine["gross_bps"].notna() & (mine["side"] < 0)].reset_index(drop=True)
        P = sq.position_days(f)
        bars, _, _ = sq._load(P[["symbol", "day"]])
        fs, _, chk = sq.stop_rows(f, bars, levels=(STOP,))
        if not (chk["entry_is_the_books"] and chk["exit_is_the_books"] and chk["walk_ok"]):
            raise ValueError("the position-days' marks are not the book's prices, or a fill is not after its trigger")
        rows["c"] = {"checks": chk, "table": sq.s_table(fs, levels=(STOP,)).to_dict("records")}
    except Exception as e:                                                           # noqa: BLE001
        rows["c_void"] = repr(e)
    (OUT / "rows.json").write_text(json.dumps(rows, indent=1, default=str))
    a, b = rows["a"], rows["b"]
    md = [f"# {REG} — R105's file on F6: DESCRIBED rows, no gate (`ft2 refit forward`)\n", f"generated {pd.Timestamp.now('UTC'):%Y-%m-%d %H:%M} UTC · the file {rows['model_md5']}\n",
          f"\n## (a) the forecast: IC {a['this_file']['ic']:+.4f} (se {a['this_file']['se']:.4f}, t {a['this_file']['t']:+.2f}) on {a['this_file']['cells']:,} cells, {a['this_file']['days']} days\n",
          pd.DataFrame([{"against": k, **v} for k, v in a["paired"].items()]).round(5).to_markdown(index=False), "\n",
          f"\n## (b) R99's rule on this forecast, a taker: hedged net {b['mean_hedged_net_bps']:+.1f} bps a position (se {b['se']:.1f}; halves {b['first_half']:+.1f} / {b['last_half']:+.1f}) on {b['positions']} positions; "
          f"{b['share_of_position_days_r99_also_holds']:.0%} of its position-days are R99's too; against R99's book by entry day {b['paired_daily_difference_against_r99']['mean']:+.1f} "
          f"(se {b['paired_daily_difference_against_r99']['se']:.1f}) on {b['paired_daily_difference_against_r99']['days']} days\n",
          "\n## (c) the same positions with the +20 % stop\n", pd.DataFrame(rows["c"]["table"]).to_markdown(index=False) if "c" in rows else f"VOID — {rows['c_void']}", "\n"]
    (OUT / "read.md").write_text("\n".join(md))
    print("\n".join(md), flush=True)
    return rows
