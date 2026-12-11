"""Decision DW (docs/PLAN.md P8, 2026-12-11): a resting order AWAY from the touch — the LABEL-FREE count.

The idea DW puts to Vadim (R116, a DRAFT): on every 5-minute bar a BUY rests a fixed distance d UNDER the name's last 5-minute close
(a SELL the same distance above it). It fills only when the bar trades strictly THROUGH that price — a wick, a forced flush —, and a
fill of that kind needs no fill RULE: a print beyond P means every order resting at P was taken first, whatever queue stood there
(R92's THROUGH, "the order was certainly filled"). Every maker read of this record rested AT the touch at a bar's close and was
bracketed by its fill rule (R107: −8.1 … +6.9); none rested away from it.

This module is the COUNT only, written before the registration has a number in it: how many such fills the members of F1+F2 hold at
each distance, on how many days, and how they bunch — by day, by bar, by name, by hour. It reads a bar's LOW (HIGH) against a price
fixed from the bar before; it never reads what the price did AFTER a fill (no close of the fill bar as an outcome, no later bar) — a
feature's count, DK1's and DM2's kind. `audit` is the one action; it carries no gate, no word and no ledger row.

the order   for bar b (the 5m bar whose close is stamped t_b) and a name that is a member of the bar's block: P = c[b−1] × (1 − d) for
            a BUY, c[b−1] × (1 + d) for a SELL, c[b−1] the close of the bar immediately before (absent → no order).
the fill    BUY: low[b] < P strictly; SELL: high[b] > P strictly.
one a name  a filled name holds its position to the close of bar b+1 (the draft's exit): no order of that side rests in bar b+1;
            the next one rests in bar b+2. The two sides are counted apart.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import folds

OUT = Path("output/deepbid")
LEVELS = (0.010, 0.015, 0.020, 0.030, 0.050)   # the distances counted — fixed here, before any count
HOLD = 1                                        # bars after the fill bar during which the name holds its position (exit at the close of b+1)
SPAN = (folds.bounds("F1")[0], folds.bounds("F2")[1])   # 2023-05-03 00:00 → 2024-09-01 00:00 UTC, bars by their CLOSE time
CROWD = 10                                      # a bar in which at least this many names fill = a market-wide flush (described)


def candidates(close: np.ndarray, low: np.ndarray, high: np.ndarray, member: np.ndarray, d: float, side: str) -> np.ndarray:
    """bar × name: an order of `side` rested in the bar AND the bar traded strictly through it (before the one-a-name rule)."""
    prev = np.vstack([np.full((1, close.shape[1]), np.nan), close[:-1]])
    ok = member & np.isfinite(prev)
    if side == "buy":
        return ok & np.isfinite(low) & (low < prev * (1.0 - d))
    if side == "sell":
        return ok & np.isfinite(high) & (high > prev * (1.0 + d))
    raise ValueError(side)


def orders(close: np.ndarray, extreme: np.ndarray, member: np.ndarray) -> np.ndarray:
    """bar × name: an order could rest (a member, the bar before has a close, the bar itself has a low / high)."""
    prev = np.vstack([np.full((1, close.shape[1]), np.nan), close[:-1]])
    return member & np.isfinite(prev) & np.isfinite(extreme)


def one_a_name(cand: np.ndarray, hold: int = HOLD) -> np.ndarray:
    """Drop a candidate that falls within `hold` bars after an ACCEPTED fill of the same name (the position is still open)."""
    out = np.zeros_like(cand, dtype=bool)
    for j in range(cand.shape[1]):
        last = -10 ** 9
        for b in np.flatnonzero(cand[:, j]):
            if b - last > hold:
                out[b, j] = True
                last = b
    return out


def describe(fill: np.ndarray, at_risk: np.ndarray, idx: pd.DatetimeIndex, cols: list[str]) -> dict:
    """Counts only. `idx` is the bars' CLOSE time; a bar belongs to the UTC day and hour in which it OPENS."""
    opened = idx - pd.Timedelta(minutes=5)
    day = np.asarray(opened.strftime("%Y-%m-%d"))
    n = int(fill.sum())
    per_bar = fill.sum(axis=1)
    per_day = pd.Series(per_bar).groupby(day).sum()
    risk_day = pd.Series(at_risk.sum(axis=1)).groupby(day).sum()
    days = int((risk_day > 0).sum())
    srt = np.sort(per_day.to_numpy())[::-1]
    per_name = pd.Series(fill.sum(axis=0), index=cols).sort_values(ascending=False)
    f1_end = pd.Timestamp(folds.FOLDS["F1"][1], tz="UTC")
    in_f1 = np.asarray(idx <= f1_end)
    hours = pd.Series(per_bar).groupby(np.asarray(opened.hour)).sum().reindex(range(24), fill_value=0)
    return {
        "fills": n, "orders": int(at_risk.sum()), "fill_share_bps_of_orders": round(1e4 * n / max(int(at_risk.sum()), 1), 3),
        "days": days, "days_with_a_fill": int((per_day > 0).sum()),
        "fills_a_day_mean": round(n / max(days, 1), 2), "fills_a_day_median": float(np.median(per_day.reindex(risk_day.index[risk_day > 0], fill_value=0))),
        "fills_a_day_max": int(srt[0]) if len(srt) else 0, "max_day": str(per_day.idxmax()) if n else None,
        "share_top10_days": round(float(srt[:10].sum() / n), 4) if n else None,
        "share_top1pct_days": round(float(srt[:max(days // 100, 1)].sum() / n), 4) if n else None,
        "names_with_a_fill": int((per_name > 0).sum()), "names": len(cols),
        "share_top5_names": round(float(per_name.iloc[:5].sum() / n), 4) if n else None,
        "share_in_crowded_bars": round(float(per_bar[per_bar >= CROWD].sum() / n), 4) if n else None, "crowded_bars": int((per_bar >= CROWD).sum()),
        "F1": int(fill[in_f1].sum()), "F2": int(fill[~in_f1].sum()),
        "by_utc_hour": [int(v) for v in hours.to_numpy()],
    }


def count(close: pd.DataFrame, low: pd.DataFrame, high: pd.DataFrame, member: pd.DataFrame, levels=LEVELS, span=SPAN) -> dict:
    """The table: side × distance. Orders rest only in bars whose close time lies in (span[0], span[1] − HOLD bars]."""
    idx = close.index
    cols = list(close.columns)
    c, lo, hi = (x.to_numpy(dtype=float) for x in (close, low, high))
    last_order = span[1] - (HOLD + 0) * pd.Timedelta(minutes=5)             # the exit bar (b + HOLD) must close at or before the span's end
    inside = np.asarray((idx > span[0]) & (idx <= last_order))
    m = member.to_numpy(dtype=bool) & inside[:, None]
    out = {"span": [str(span[0]), str(span[1])], "levels": list(levels), "hold_bars": HOLD, "names": len(cols), "bars": int(inside.sum()), "table": {}}
    for side, ext in (("buy", lo), ("sell", hi)):
        risk = orders(c, ext, m)
        for d in levels:
            fill = one_a_name(candidates(c, lo, hi, m, d, side))
            out["table"][f"{side}_{d:.3f}"] = describe(fill, risk, idx, cols)
    return out


def audit() -> None:
    import hashlib
    from . import cb_ext
    from .universe import MEMBERS_CSV
    mem = pd.read_csv(MEMBERS_CSV, usecols=["block", "symbol"])
    syms = sorted(mem["symbol"].astype(str).unique())
    P = cb_ext.member_panel(syms, start=SPAN[0] - pd.Timedelta(days=1), end=SPAN[1])
    M, _ = cb_ext.membership(P["close"].index, list(P["close"].columns))
    res = count(P["close"], P["low"], P["high"], M)
    res["members_md5"] = hashlib.md5(Path(MEMBERS_CSV).read_bytes()).hexdigest()
    res["note"] = "label-free: a bar's low / high against a price fixed from the bar before; nothing after a fill is read"
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "audit.json").write_text(json.dumps(res, indent=1))
    print(f"deepbid audit — F1+F2 members, {res['names']} names, {res['bars']} bars, span {res['span'][0]} → {res['span'][1]}")
    print(f"{'side_d':>11} {'orders':>11} {'fills':>7} {'bps':>6} {'days':>5} {'d>0':>5} {'mean/d':>7} {'med':>5} {'max':>5} {'top10d':>7} {'crowd':>6} {'names':>6} {'top5n':>6} {'F1':>6} {'F2':>6}")
    for k, v in res["table"].items():
        print(f"{k:>11} {v['orders']:>11} {v['fills']:>7} {v['fill_share_bps_of_orders']:>6} {v['days']:>5} {v['days_with_a_fill']:>5} {v['fills_a_day_mean']:>7} "
              f"{v['fills_a_day_median']:>5} {v['fills_a_day_max']:>5} {v['share_top10_days']!s:>7} {v['share_in_crowded_bars']!s:>6} {v['names_with_a_fill']:>6} "
              f"{v['share_top5_names']!s:>6} {v['F1']:>6} {v['F2']:>6}")
    print("md5", hashlib.md5((OUT / "audit.json").read_bytes()).hexdigest())


def main(action: str) -> None:
    {"audit": audit}[action]()
