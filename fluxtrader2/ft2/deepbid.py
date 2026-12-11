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



# ======================================================================================================================================
# R116 (docs/PLAN.md §8, REGISTERED 2026-12-11 12:35 UTC on Vadim's "Yes, let's go with all three as recommended"; decision DW1) — the read.
# Written AFTER the registration's commit (40e3549). The count above is untouched. READ ONCE: `read` refuses a DRAFT heading, a missing
# FT2_COMMIT, an existing ledger row or read.json. Order inside `read`: the fills (a bar's low / high against the order — no outcome),
# validity (1)–(4), the two ledger rows, and only then the exits' prices.
#
# the tick    the smallest positive difference between distinct closes of the name's 288 bars before b (a multiple of the true tick).
#             Read to six significant digits: the difference of two floats carries noise far below any tick, and a noisy tick moves
#             an order that sits ON the grid one tick away.
# the order   BUY at c[b−1] × 0.98 rounded DOWN to the tick, SELL at c[b−1] × 1.02 rounded UP; rests for bar b; none while the name's
#             position of that side is open.
# the fill    low[b] < P (high[b] > P) strictly — with a relative margin of 1e-9 so that float noise cannot turn a touch into a through.
# the exit    the close of bar b+1; absent → the first close within the three bars after it; none → void.
# the price   2.0 in; 5.0 + 2 × (half the spread + the impact at 10,000 of the exit bar's UTC day) out — a name-day without a cost row
#             takes the 90th percentile leg of its block's member name-days; funding settled in (the fill bar's open, the exit].
# the word    per side, clustered by the UTC day in which the fill bar opens (`backtest.trade_stats`, lag 1): CLEARS / UNDER COST / NOT SEEN.
REG = "R116"
OUT_R = OUT / "r116"
D_GATE = 0.020
FEE_IN, FEE_OUT = 2.0, 5.0                 # bps: the maker's entry, the taker's exit
LEG_MULT = 2.0                             # the exit's cost leg, twice the day's median book
NOTIONAL = 10_000
EXIT_WAIT = 3                              # bars after b+1 in which a missing close may still be found
TICK_BARS = 288
T_BAR, N_BAR = 2.24, 5.0                   # two sides at 0.0125 one-sided; the net mean a fill, bps
MDE_K116 = 2.24 + 0.84
MIN_FILLS, VOID_MAX = 15_000, 0.01         # validity (2), (3)
EPS = 1e-9
AUDIT_FILLS = {"buy": 18_198, "sell": 18_250}
AUDIT_MD5 = "d32d82c20600eb8a7b3978abca5c1382"
F1_END = pd.Timestamp(folds.FOLDS["F1"][1], tz="UTC")
SIGN = {"buy": 1.0, "sell": -1.0}
FIVE = pd.Timedelta(minutes=5)
LEDGER = {"buy": "R116-buy", "sell": "R116-sell"}
FOLD_LABEL = "F1+F2"


def tick_before(col: np.ndarray, b: int, bars: int = TICK_BARS) -> float:
    """The smallest positive difference between distinct closes of the `bars` bars before b; NaN when there is none."""
    w = col[max(b - bars, 0):b]
    u = np.unique(w[np.isfinite(w)])
    if len(u) < 2:
        return np.nan
    return float(f"{np.diff(u).min():.6g}")          # the float noise of a difference (100.01 − 100.00 = 0.010000000000005) is not a tick


def round_to_tick(x: float, tick: float, side: str) -> float:
    k = x / tick
    n = np.rint(k)
    if abs(k - n) > EPS * max(1.0, abs(k)):              # not on the grid: DOWN for a buy, UP for a sell
        n = np.floor(k) if side == "buy" else np.ceil(k)
    return float(n * tick)


def positions(close: np.ndarray, low: np.ndarray, high: np.ndarray, member: np.ndarray, d: float, side: str, *, anchor_lag: int = 1,
              plain: bool = False, exit_wait: int = EXIT_WAIT, hold: int = HOLD) -> pd.DataFrame:
    """The fills of one side as rows (j, b, P, exit_b, void) — NO price after the fill is read here (`exit_b` is found from which bars
    HAVE a close). `plain`: the count's own rule — no tick rounding, the position closed at b+1 whatever — for validity (1).
    `hold`: the exit bar is b+hold (R116: 1; R119: 12) — the first close in b+hold … b+hold+exit_wait, else void; the name carries no
    order through its exit bar."""
    if side not in SIGN:
        raise ValueError(side)
    T, J = close.shape
    anchor = np.full_like(close, np.nan)
    anchor[anchor_lag:] = close[:-anchor_lag]
    buy = side == "buy"
    ext = low if buy else high
    have = np.isfinite(close)
    raw = member & np.isfinite(anchor) & np.isfinite(ext)
    raw &= (ext < anchor * (1.0 - d)) if buy else (ext > anchor * (1.0 + d))
    rows = []
    for j in range(J):
        busy = -1
        for b in np.flatnonzero(raw[:, j]):
            if b <= busy:
                continue
            x = anchor[b, j] * ((1.0 - d) if buy else (1.0 + d))
            if plain:
                rows.append((j, int(b), x, int(b) + HOLD, False))
                busy = b + HOLD
                continue
            tk = tick_before(close[:, j], b)
            if not np.isfinite(tk) or tk <= 0:
                continue                                                      # no tick known → no order
            P = round_to_tick(x, tk, side)
            if P <= 0 or not ((ext[b, j] < P * (1.0 - EPS)) if buy else (ext[b, j] > P * (1.0 + EPS))):
                continue                                                      # the rounded order was only touched, or not reached
            e = next((k for k in range(b + hold, min(b + hold + 1 + exit_wait, T)) if have[k, j]), -1)
            if e < 0:
                rows.append((j, int(b), P, min(int(b) + hold + exit_wait, T - 1), True))
                busy = b + hold + exit_wait
            else:
                rows.append((j, int(b), P, int(e), False))
                busy = e
    return pd.DataFrame(rows, columns=["j", "b", "P", "exit_b", "void"]).astype({"j": int, "b": int, "P": float, "exit_b": int, "void": bool})


class Costs:
    """(symbol, UTC day) → the taker leg in bps at 10,000 (and at 2,500); a name-day without a row → its block's 90th percentile."""

    def __init__(self, w: pd.DataFrame, mem: pd.DataFrame):
        w = w.copy()
        w["symbol"], w["day"] = w["symbol"].astype(str), pd.to_datetime(w["day"], utc=True).dt.normalize()
        if "leg25" not in w:
            w["leg25"] = np.nan
        self.leg = {(s, d.value): float(v) for s, d, v in zip(w["symbol"], w["day"], w["leg"]) if np.isfinite(v)}
        self.leg25 = {(s, d.value): float(v) for s, d, v in zip(w["symbol"], w["day"], w["leg25"]) if np.isfinite(v)}
        m = mem.copy()
        m["block"] = pd.to_datetime(m["block"], utc=True)
        self.starts = pd.DatetimeIndex(sorted(m["block"].unique()))
        self.p90, self.p90_25 = [], []
        for i, s in enumerate(self.starts):
            names = set(m.loc[m["block"] == s, "symbol"].astype(str))
            g = w[w["symbol"].isin(names) & (w["day"] >= s.normalize())]
            if i + 1 < len(self.starts):
                g = g[g["day"] < self.starts[i + 1]]
            self.p90.append(float(g["leg"].quantile(0.9)) if g["leg"].notna().any() else np.nan)
            self.p90_25.append(float(g["leg25"].quantile(0.9)) if g["leg25"].notna().any() else np.nan)

    def get(self, sym: str, t: pd.Timestamp) -> tuple[float, float, bool]:
        """(leg at 10,000, leg at 2,500, the row is the name's own)."""
        k = (sym, t.normalize().value)
        if k in self.leg:
            return self.leg[k], self.leg25.get(k, np.nan), True
        i = max(int(self.starts.searchsorted(t, side="right")) - 1, 0)
        return self.p90[i], self.p90_25[i], False


def price(p: pd.DataFrame, idx: pd.DatetimeIndex, cols: list[str], close: np.ndarray, costs: Costs, funding: dict, side: str,
          fold_end: pd.Timestamp | None = None, fold_names: tuple[str, str] = ("F1", "F2")) -> pd.DataFrame:
    """The fills priced. `gross` = side × (exit / P − 1); `net` = gross − 2.0 − 5.0 − 2 × leg − side × funding (a long pays a positive rate)."""
    p = p.copy()
    s = SIGN[side]
    p["side"] = side
    p["symbol"] = [cols[j] for j in p["j"]]
    p["t_fill"] = idx[p["b"].to_numpy()]                                     # the fill bar's CLOSE time
    p["t_exit"] = idx[p["exit_b"].to_numpy()]
    p["day"] = (p["t_fill"] - FIVE).dt.normalize()                           # the UTC day in which the fill bar opens
    p["exit_px"] = np.where(p["void"], np.nan, close[p["exit_b"].to_numpy(), p["j"].to_numpy()])
    legs, legs25, own, fund = [], [], [], []
    for sym, a, z in zip(p["symbol"], p["t_fill"], p["t_exit"]):
        l10, l25, o = costs.get(sym, z - FIVE)                               # the exit bar's own UTC day
        legs.append(l10), legs25.append(l25), own.append(o)
        f = funding.get(sym)
        a0 = a - FIVE                                                        # the fill bar's open
        fund.append(float(f[1][f[0].searchsorted(a0, side="right"):f[0].searchsorted(z, side="right")].sum()) * 1e4 if f is not None else 0.0)
    p["leg"], p["leg25"], p["leg_own"], p["fund"] = legs, legs25, own, fund
    p["gross"] = s * (p["exit_px"] / p["P"] - 1.0) * 1e4
    p["net"] = p["gross"] - FEE_IN - FEE_OUT - LEG_MULT * p["leg"] - s * p["fund"]
    p["fold"] = np.where(p["t_fill"] <= (F1_END if fold_end is None else fold_end), fold_names[0], fold_names[1])
    return p


def day_stats(x, day, days: pd.DatetimeIndex) -> dict:
    """The mean a fill with a day-clustered interval (`backtest.trade_stats`: days without a fill count, HAC lag 1)."""
    from . import backtest as bt
    x = np.asarray(x, dtype=float)
    r = bt.trade_stats(x, np.ones(len(x)), pd.DatetimeIndex(day), days, 1)
    r["t"] = float(r["mean"] / r["se"]) if np.isfinite(r["se"]) and r["se"] > 0 else np.nan
    return r


def side_stats(p: pd.DataFrame, days: pd.DatetimeIndex, fold_names: tuple[str, str] = ("F1", "F2"), mde_k: float = MDE_K116) -> dict:
    """G, N, the MDE, N without the ten days holding the most fills, N by fold — the gate's numbers for one side."""
    q = p[~p["void"]]
    G, N = day_stats(q["gross"], q["day"], days), day_stats(q["net"], q["day"], days)
    top = pd.DatetimeIndex(q.groupby("day").size().sort_values(ascending=False, kind="stable").index[:10])
    r = q[~q["day"].isin(top)]
    N10 = day_stats(r["net"], r["day"], days.difference(top))
    by = lambda col: {f: float(q.loc[q["fold"] == f, col].mean()) if (q["fold"] == f).any() else np.nan for f in fold_names}
    return {"fills": int(len(q)), "G": G, "N": N, "mde": float(mde_k * N["se"]) if np.isfinite(N["se"]) else np.nan, "N_minus10": N10,
            "top10_days": [str(d.date()) for d in top], "N_by_fold": by("net"), "G_by_fold": by("gross")}


def word(s: dict) -> str:
    N, G = s["N"], s["G"]
    clears = (N["mean"] >= N_BAR and np.isfinite(N["t"]) and N["t"] >= T_BAR and s["N_by_fold"]["F1"] > 0 and s["N_by_fold"]["F2"] > 0
              and s["N_minus10"]["mean"] > 0)
    if clears:
        return "CLEARS"
    if G["mean"] > 0 and np.isfinite(G["t"]) and G["t"] >= T_BAR:
        return "UNDER COST"
    return "NOT SEEN"


def _short(st: dict) -> dict:
    return {"n": st["n"], "mean": round(st["mean"], 2), "se": round(st["se"], 2), "t": round(st["t"], 2)}


def described(P: dict, raw: dict, idx: pd.DatetimeIndex, cols: list[str], days: pd.DatetimeIndex, costs: Costs, funding: dict, btc: pd.Series | None) -> dict:
    """Rows (a)–(i) of the registration: deciding nothing. `P`: side → the registered priced fills; `raw`: close, low, high, member."""
    c, lo, hi, m = raw["close"], raw["low"], raw["high"], raw["member"]
    out: dict = {}
    for side, p in P.items():
        s, q = SIGN[side], p[~p["void"]].reset_index(drop=True)
        o: dict = {}
        b, j, e = q["b"].to_numpy(), q["j"].to_numpy(), q["exit_b"].to_numpy()
        day = pd.DatetimeIndex(q["day"])
        gross, net, leg, fund = (q[k].to_numpy(dtype=float) for k in ("gross", "net", "leg", "fund"))
        cost = FEE_IN + FEE_OUT + LEG_MULT * leg + s * fund
        # (a) the other distances, the same rule
        o["a_distances"] = {}
        for d in LEVELS:
            if d == D_GATE:
                continue
            x = price(positions(c, lo, hi, m, d, side), idx, cols, c, costs, funding, side)
            x = x[~x["void"]]
            o["a_distances"][f"{d:.3f}"] = {"fills": int(len(x)), "G": _short(day_stats(x["gross"], x["day"], days)), "N": _short(day_stats(x["net"], x["day"], days))}
        # (b) other exits on the registered fills (the same costs)
        o["b_exits"] = {}
        for name, k in (("own_close", 0), ("b+3", 3), ("b+12", 12)):
            kk = np.minimum(b + k, len(idx) - 1)
            px = np.where(b + k <= len(idx) - 1, c[kk, j], np.nan)
            g = s * (px / q["P"].to_numpy() - 1.0) * 1e4
            ok = np.isfinite(g)
            o["b_exits"][name] = {"G": _short(day_stats(g[ok], day[ok], days)), "N": _short(day_stats((g - cost)[ok], day[ok], days))}
        # (c) crowded bars; BTC's same-bar move beyond 1 % (absolute)
        crowded = q["b"].map(q.groupby("b").size()).to_numpy() >= CROWD
        split = lambda parts: {lab: {"fills": int(k.sum()), "G": round(float(gross[k].mean()), 2), "N": round(float(net[k].mean()), 2)} for lab, k in parts if k.any()}
        o["c_crowded"] = split((("ten_or_more", crowded), ("rest", ~crowded)))
        if btc is not None:
            r = (btc / btc.shift(1) - 1.0).reindex(idx).to_numpy()[b]
            big = np.abs(r) >= 0.01
            o["c_btc_bar_1pct"] = split((("beyond", big), ("rest", ~big & np.isfinite(r)), ("no_btc_bar", ~np.isfinite(r))))
        # (d) by UTC hour of the fill bar's open
        hr = np.asarray((pd.DatetimeIndex(q["t_fill"]) - FIVE).hour)
        o["d_by_hour"] = {int(h): {"fills": int((hr == h).sum()), "N": round(float(net[hr == h].mean()), 2)} for h in range(24) if (hr == h).any()}
        # (e) the order priced from c[b−2]
        x = price(positions(c, lo, hi, m, D_GATE, side, anchor_lag=2), idx, cols, c, costs, funding, side)
        x = x[~x["void"]]
        o["e_anchor_b_minus_2"] = {"fills": int(len(x)), "G": _short(day_stats(x["gross"], x["day"], days)), "N": _short(day_stats(x["net"], x["day"], days))}
        # (f) the exit leg × 1 and × 3; the position at 2,500
        base = gross - FEE_IN - FEE_OUT - s * fund
        o["f_leg_x1"], o["f_leg_x3"] = _short(day_stats(base - 1.0 * leg, day, days)), _short(day_stats(base - 3.0 * leg, day, days))
        l25 = q["leg25"].to_numpy(dtype=float)
        k25 = np.isfinite(l25)
        o["f_at_2500"] = {**_short(day_stats((base - LEG_MULT * l25)[k25], day[k25], days)), "fills_with_a_2500_leg": int(k25.sum())} if k25.any() else {"void": "no leg at 2,500"}
        # (g) the twenty worst and best fills; the net sum and its ten best / worst days
        show = q.sort_values("net")[["symbol", "t_fill", "gross", "net"]]
        fmt = lambda x: [{"symbol": a, "t_fill": str(t), "gross": round(g_, 1), "net": round(n_, 1)} for a, t, g_, n_ in x.itertuples(index=False)]
        o["g_worst20"], o["g_best20"] = fmt(show.head(20)), fmt(show.tail(20).iloc[::-1])
        dsum = q.groupby("day")["net"].sum().sort_values(ascending=False)
        o["g_net_sum"] = {"total_bps": round(float(dsum.sum()), 1), "ten_best_days_bps": round(float(dsum.iloc[:10].sum()), 1), "ten_worst_days_bps": round(float(dsum.iloc[-10:].sum()), 1)}
        # (h) positions open at once; the resting orders a bar; at most ten open at once, first come
        open_ = np.zeros(len(idx) + 2)
        np.add.at(open_, b, 1)
        np.add.at(open_, e + 1, -1)
        o["h_max_open"] = int(np.cumsum(open_).max())
        prev = np.vstack([np.full((1, c.shape[1]), np.nan), c[:-1]])
        n_orders = (m & np.isfinite(prev)).sum(axis=1)
        act = n_orders[n_orders > 0]
        o["h_resting_orders_a_bar"] = {"median": float(np.median(act)), "max": int(act.max()), "notional_median_usdt": float(np.median(act)) * NOTIONAL}
        keep, live = np.zeros(len(q), dtype=bool), []
        for i in np.lexsort((j, b)):
            live = [x for x in live if x >= b[i]]                            # positions whose exit bar has not closed before bar b
            if len(live) < 10:
                keep[i] = True
                live.append(e[i])
        o["h_cap10"] = {"fills": int(keep.sum()), "N": _short(day_stats(net[keep], day[keep], days))}
        # (i) the name's own part: less the other members' mean move over the same two bars (c[b−1] → the exit)
        others = np.full(len(q), np.nan)
        for u, (bb, jj, ee) in enumerate(zip(b, j, e)):
            k = m[bb] & np.isfinite(c[bb - 1]) & np.isfinite(c[ee])
            k[jj] = False
            if k.any():
                others[u] = float((c[ee, k] / c[bb - 1, k] - 1.0).mean()) * 1e4
        own = gross - s * others
        ok = np.isfinite(own)
        o["i_own_part"] = {"G_own": _short(day_stats(own[ok], day[ok], days)), "others_move_mean_bps": round(float(np.nanmean(others)), 2)}
        out[side] = o
    return out


def md5_of(path) -> str:
    import hashlib
    return hashlib.md5(Path(path).read_bytes()).hexdigest()


def _guard_reg(reg: str, rows: set, out: Path) -> str:
    import os
    import re
    from . import backtest as bt
    mm = re.search(rf"^### {reg} .*$", bt.PLAN.read_text(), flags=re.M) if bt.PLAN.exists() else None
    if not mm:
        raise SystemExit(f"no '### {reg} ' block in {bt.PLAN}: write the registration before the read")
    if "DRAFT" in mm.group(0):
        raise SystemExit(f"{reg}'s heading says DRAFT: no read before Vadim's word on its text")
    r = pd.read_csv(bt.READS) if bt.READS.exists() else pd.DataFrame(columns=["registration", "fold"])
    if r["registration"].astype(str).isin(rows).any() or (out / "read.json").exists():
        raise SystemExit(f"{reg} has been read ({bt.READS} or {out / 'read.json'}): once")
    commit = os.environ.get("FT2_COMMIT", "")
    if not commit:
        raise SystemExit(f"{reg}: FT2_COMMIT is not set — launch from a clean tree with the commit's id (validity (0))")
    return commit


def _guard() -> str:
    return _guard_reg(REG, set(LEDGER.values()), OUT_R)


def _load():
    from . import cb_ext, cost, data
    from .universe import MEMBERS_CSV
    mem = pd.read_csv(MEMBERS_CSV, usecols=["block", "symbol"])
    syms = sorted(mem["symbol"].astype(str).unique())
    Pn = cb_ext.member_panel(syms, start=SPAN[0] - pd.Timedelta(days=1), end=SPAN[1])            # the count's own panel
    M, _ = cb_ext.membership(Pn["close"].index, list(Pn["close"].columns))
    w = pd.read_parquet(cost.DAILY_WIDE)
    w["symbol"] = w["symbol"].astype(str)
    w = w[w["symbol"].isin(syms)].copy()
    w["leg"] = w["spread_cal_bps"] / 2 + w[f"imp_{NOTIONAL}"]
    w["leg25"] = (w["spread_cal_bps"] / 2 + w["imp_2500"]) if "imp_2500" in w else np.nan
    f = data.load("funding_archive", columns=["symbol", "ts", "rate"], symbols=syms)
    f["symbol"], f["ts"] = f["symbol"].astype(str), pd.to_datetime(f["ts"], utc=True)
    funding = {k: (pd.DatetimeIndex(x["ts"]), x["rate"].to_numpy(dtype="float64")) for k, x in f.sort_values("ts").groupby("symbol")}
    try:
        btc = cb_ext.member_panel(["BTCUSDT"], start=SPAN[0] - pd.Timedelta(days=1), end=SPAN[1])["close"]["BTCUSDT"]
    except Exception:                                                                             # a described row's series: its absence voids nothing
        btc = None
    return mem, Pn, M, w, funding, btc, md5_of(MEMBERS_CSV), md5_of(cost.DAILY_WIDE)


def read() -> None:
    from . import backtest as bt
    commit = _guard()
    OUT_R.mkdir(parents=True, exist_ok=True)
    mem, Pn, M, w, funding, btc, mem_md5, cost_md5 = _load()
    idx, cols = Pn["close"].index, list(Pn["close"].columns)
    c, lo, hi = (Pn[k].to_numpy(dtype=float) for k in ("close", "low", "high"))
    assert idx.max() <= SPAN[1], "a bar that closes after F2's end was loaded"
    inside = np.asarray((idx > SPAN[0]) & (idx <= SPAN[1] - HOLD * FIVE))
    m = M.to_numpy(dtype=bool) & inside[:, None]
    days = pd.DatetimeIndex(sorted(set((idx[inside] - FIVE).normalize())))
    V: dict = {"commit": commit, "members_md5": mem_md5, "cost_md5": cost_md5, "names": len(cols), "bars": int(inside.sum()), "days": len(days)}
    void = lambda why: ((OUT_R / "validity.json").write_text(json.dumps(V, indent=1, default=str)), (_ for _ in ()).throw(SystemExit(f"{REG} VOID: {why} — before the ledger row, nothing spent")))
    V["index_steps_not_5m"] = int((np.diff(idx.asi8[inside]) != FIVE.value).sum())               # a hole in the grid: "the bar before" would be older
    print(f"{REG}: commit {commit}; members {mem_md5}; cost rows {cost_md5}; {len(cols)} names, {V['bars']} bars, {len(days)} days; "
          f"steps of the bar grid that are not five minutes: {V['index_steps_not_5m']}", flush=True)
    # validity (1): the count's own rule gives the audit's fills, exactly
    audit_path = OUT / "audit.json"
    V["audit_md5"] = md5_of(audit_path) if audit_path.exists() else None
    plain = {s: int(len(positions(c, lo, hi, m, D_GATE, s, plain=True))) for s in SIGN}
    V["1_plain_fills"] = plain
    ok1 = plain == AUDIT_FILLS and V["audit_md5"] == AUDIT_MD5
    print(f"  validity (1) {'PASS' if ok1 else 'FAIL'}: the count's rule gives BUY {plain['buy']:,} / SELL {plain['sell']:,} (the audit {AUDIT_FILLS['buy']:,} / {AUDIT_FILLS['sell']:,}); audit.json {V['audit_md5']}", flush=True)
    if not ok1:
        void("validity (1)")
    # the registered fills — a bar's low / high against the rounded order; which later bars HAVE a close; no price after a fill
    F = {s: positions(c, lo, hi, m, D_GATE, s) for s in SIGN}
    costs = Costs(w, mem)
    V["2_fills"] = {s: int(len(F[s])) for s in SIGN}
    V["3_void"] = {s: int(F[s]["void"].sum()) for s in SIGN}
    V["3_exit_after_b1"] = {s: int(((F[s]["exit_b"] - F[s]["b"]) > 1).sum()) for s in SIGN}
    last_exit = max(idx[int(F[s]["exit_b"].max())] for s in SIGN)
    V["3_last_exit"] = str(last_exit)
    print(f"  validity (2): the registered fills BUY {V['2_fills']['buy']:,} / SELL {V['2_fills']['sell']:,} (under {MIN_FILLS:,} → described only); "
          f"(3) void {V['3_void']}, an exit later than b+1 {V['3_exit_after_b1']}, the last exit {last_exit}", flush=True)
    gated = {s: V["2_fills"][s] >= MIN_FILLS for s in SIGN}
    if last_exit > SPAN[1] or any(V["3_void"][s] > VOID_MAX * max(V["2_fills"][s], 1) for s in SIGN):
        void("validity (3)")
    own = {}
    for s in SIGN:                                                           # validity (4): a cost row or the block's fallback for every fill
        got = [costs.get(cols[j], idx[e] - FIVE) for j, e in zip(F[s]["j"], F[s]["exit_b"])]
        own[s] = float(np.mean([g[2] for g in got])) if got else np.nan
        if any(not np.isfinite(g[0]) for g in got):
            void(f"validity (4): a fill of {s} without a cost leg")
    V["4_own_cost_row_share"] = own
    print(f"  validity (4) PASS: a cost leg for every fill; the name's own row on {own['buy']:.3f} / {own['sell']:.3f} of them, the block's 90th percentile on the rest", flush=True)
    # ---- the ledger rows, then the outcomes: a void from here leaves the rows standing ----
    bt.READS.parent.mkdir(parents=True, exist_ok=True)
    now = pd.Timestamp.now(tz="UTC").strftime("%Y-%m-%d %H:%M UTC")
    pd.DataFrame({"read_at": now, "registration": [LEDGER[s] for s in SIGN], "fold": FOLD_LABEL,
                  "strategy": "deepbid: an order resting 2 % from the last 5m close on F1+F2's members, a strict trade-through, a taker's exit at the next bar's close",
                  "params": json.dumps({"d": D_GATE, "fee_in": FEE_IN, "fee_out": FEE_OUT, "leg_mult": LEG_MULT, "t_bar": T_BAR, "n_bar": N_BAR, "commit": commit})}).to_csv(
        bt.READS, mode="a", header=not bt.READS.exists(), index=False)
    V["ledger_rows_at"] = now
    (OUT_R / "validity.json").write_text(json.dumps(V, indent=1, default=str))
    print(f"  the ledger rows ({', '.join(LEDGER.values())}; {FOLD_LABEL}) appended at {now}; the exits are read now", flush=True)
    P = {s: price(F[s], idx, cols, c, costs, funding, s) for s in SIGN}
    rec: dict = {"reg": REG, "commit": commit, "validity": V, "sides": {}, "gated": gated}
    for s in SIGN:
        st = side_stats(P[s], days)
        print(f"  {s.upper()}: {st['fills']:,} fills; the MDE of the net mean {st['mde']:.2f} bps a fill (se {st['N']['se']:.2f}, {len(days)} days)", flush=True)
        st["word"] = word(st) if gated[s] else "DESCRIBED ONLY (validity (2))"
        print(f"    G {st['G']['mean']:+.2f} (se {st['G']['se']:.2f}, t {st['G']['t']:+.2f});  N {st['N']['mean']:+.2f} (se {st['N']['se']:.2f}, t {st['N']['t']:+.2f});  "
              f"N by fold F1 {st['N_by_fold']['F1']:+.2f} / F2 {st['N_by_fold']['F2']:+.2f};  N without the ten largest days {st['N_minus10']['mean']:+.2f} (t {st['N_minus10']['t']:+.2f})", flush=True)
        nofund = sorted(set(P[s]["symbol"]) - set(funding))
        st["funding"] = {"fills_with_a_settlement": int((P[s]["fund"] != 0).sum()), "names_without_a_funding_row": nofund}
        print(f"    parts a fill: fee {FEE_IN + FEE_OUT:.1f}, the exit leg × {LEG_MULT:g} {LEG_MULT * P[s]['leg'].mean():.2f}, funding {SIGN[s] * P[s]['fund'].mean():+.3f} "
              f"({st['funding']['fills_with_a_settlement']} fills hold through a settlement; names with fills and no funding row at all: {len(nofund)} {nofund[:8]})", flush=True)
        print(f"{REG} {s.upper()}: {st['word']}", flush=True)
        rec["sides"][s] = st
    pd.concat(list(P.values()), ignore_index=True).to_parquet(OUT_R / "positions.parquet", index=False)
    rec["positions_md5"] = md5_of(OUT_R / "positions.parquet")
    try:
        rec["described"] = described(P, {"close": c, "low": lo, "high": hi, "member": m}, idx, cols, days, costs, funding, btc)
    except Exception as e:                                                   # a described row cannot void the read
        rec["described"] = {"void": repr(e)}
    print("described, no gate:", json.dumps(rec["described"], indent=1, default=float), flush=True)
    rec["written"] = pd.Timestamp.now(tz="UTC").isoformat(timespec="seconds")
    (OUT_R / "read.json").write_text(json.dumps(rec, indent=1, default=float))
    print("wrote", OUT_R / "read.json", flush=True)


# ======================================================================================================================================
# R119 (docs/PLAN.md §8, REGISTERED 2026-12-11 19:20 UTC on Vadim's "Register as drafted (Recommended)"; decision DX1) — ONE sentence on
# F3+F4's members: R116's BUY order and fill to the letter, ONE position a name for the hour, a taker's exit at the close of bar b+12.
# Written AFTER the registration's commit (1500bab). What R116's read computes is untouched: `positions`, `price` and `side_stats` gained
# parameters whose defaults are R116's (its sixteen tests pass unchanged). READ ONCE: `confirm` refuses a DRAFT heading, a missing
# FT2_COMMIT, a ledger row or read.json. Order inside `confirm`: validity (1) on F1+F2 (fills only, no price after a fill), (2) the
# panel, the fills (a bar's low against the order; which later bars HAVE a close), (3)–(6), the ledger row, and only then the exits.
#
# How the code reads what the text leaves open:
#   (4) "volume-less"            a bar whose dollar volume (the panel's `dv` = volume × close) is not above zero.
#   (4) "void cells under 1 %"   the read is void at a void share of 1 % or more; "over 1 % of fills → void" is strict.
#   (6) "within the 8 hours before the fill bar's open"   a settlement stamped in [open − 8 h, open], both ends in.
#   the fallback leg             the 90th percentile of the block's member name-days INSIDE the span: the cost rows are cut to the
#                                span's days before the percentile (the last block would otherwise take F5's days in).
#   the statistic's days         the UTC days in which an order bar opens; a fill belongs to the day its fill bar opens in (R116's).
#   the fold                     F3 = the fill bar closes at or before 2025-05-01 00:00, F4 after (R116's rule at F1's end).
REG9, OUT_9, LEDGER9, FOLD9 = "R119", OUT / "r119", "R119", "F3+F4"
HOLD9 = 12                                                   # the exit bar: b+12, sixty minutes after the fill bar's close
SPAN9 = (folds.bounds("F3")[0], folds.bounds("F4")[1])       # (2024-09-03 00:00, 2026-01-01 00:00] UTC, bars by their CLOSE time
F3_END = pd.Timestamp(folds.FOLDS["F3"][1], tz="UTC")
FOLDS9 = ("F3", "F4")
T_BAR9 = 1.645                                               # one sentence, one side, 0.05 one-sided
MDE_K9 = 1.645 + 0.84
MIN_FILLS9 = 5_000                                           # validity (3): under it the sentence is described only
SHARE_MAX = 0.01                                             # validity (4), (6)
FUND_LOOK = pd.Timedelta(hours=8)
LIST9_MD5 = "9625d74d2cd79b080de0d1b158095248"               # ft2/screen_members_f34.csv, as registered
COST9_MD5 = "c0f0c89c0b258fb9315f7dd6f1b3d56c"               # data/cost_daily_wide.parquet, as registered
R116_POS_MD5 = "e8d95c33eb232642b0848bc8fd09baa7"            # output/deepbid/r116/positions.parquet
R116_BUY_FILLS = 17_743
PANEL9 = {"names": 216, "bars": 139_680, "days": 485}        # the precheck's panel (validity (2))
STOPPED9 = ("MATICUSDT", "EOSUSDT", "FTMUSDT", "BNXUSDT", "HIFIUSDT", "AIAUSDT")
FLUSH_DAYS = ("2025-10-10", "2025-10-11")


def word9(s: dict) -> str:
    N, G = s["N"], s["G"]
    if (N["mean"] >= N_BAR and np.isfinite(N["t"]) and N["t"] >= T_BAR9 and s["N_by_fold"][FOLDS9[0]] > 0 and s["N_by_fold"][FOLDS9[1]] > 0
            and s["N_minus10"]["mean"] > 0):
        return "CONFIRMS"
    if G["mean"] > 0 and np.isfinite(G["t"]) and G["t"] >= T_BAR9:
        return "UNDER COST"
    return "DOES NOT CONFIRM"


def reproduce116(Pn: dict, M: pd.DataFrame, saved: pd.DataFrame) -> dict:
    """Validity (1): the general code on F1+F2's panel with the exit at b+1 against R116's saved BUY fills — the name, the fill bar, P
    and the exit bar of every row. Only a bar's low, the closes before it and WHICH later bars have a close are read."""
    idx, cols = Pn["close"].index, list(Pn["close"].columns)
    c, lo, hi = (Pn[k].to_numpy(dtype=float) for k in ("close", "low", "high"))
    inside = np.asarray((idx > SPAN[0]) & (idx <= SPAN[1] - HOLD * FIVE))
    p = positions(c, lo, hi, M.to_numpy(dtype=bool) & inside[:, None], D_GATE, "buy", hold=1)
    got = pd.DataFrame({"symbol": [cols[j] for j in p["j"]], "t_fill": idx[p["b"].to_numpy()], "P": p["P"].to_numpy(),
                        "t_exit": idx[p["exit_b"].to_numpy()], "void": p["void"].to_numpy()})
    key = ["symbol", "t_fill"]
    got, want = got.sort_values(key).reset_index(drop=True), saved.sort_values(key).reset_index(drop=True)
    out = {"rows": int(len(got)), "saved_rows": int(len(want)), "void": int(got["void"].sum()), "same_name_and_bar": False, "same_exit_bar": False,
           "same_P": False, "max_rel_dP": None}
    if len(got) == len(want):
        stamp = lambda x: pd.DatetimeIndex(x).tz_convert("UTC")
        out["same_name_and_bar"] = bool((got["symbol"].to_numpy(dtype=str) == want["symbol"].to_numpy(dtype=str)).all() and (stamp(got["t_fill"]) == stamp(want["t_fill"])).all())
        out["same_exit_bar"] = bool((stamp(got["t_exit"]) == stamp(want["t_exit"])).all() and (got["void"].to_numpy() == want["void"].to_numpy()).all())
        a, b = got["P"].to_numpy(dtype=float), want["P"].to_numpy(dtype=float)
        out["same_P"] = bool(np.array_equal(a, b))
        out["max_rel_dP"] = float(np.max(np.abs(a / b - 1.0))) if len(a) else 0.0
    out["same"] = bool(out["same_name_and_bar"] and out["same_exit_bar"] and out["same_P"])
    return out


def described9(p: pd.DataFrame, raw: dict, idx: pd.DatetimeIndex, cols: list[str], days: pd.DatetimeIndex, costs: Costs, funding: dict,
               btc: pd.Series | None, mem: pd.DataFrame) -> dict:
    """Rows (a)–(h) of R119's registration and no other: deciding nothing. `p`: the gate's priced fills; `raw`: close, low, high, member."""
    c, lo, hi, m = raw["close"], raw["low"], raw["high"], raw["member"]
    T = len(idx)
    q = p[~p["void"]].reset_index(drop=True)
    b, j, e = q["b"].to_numpy(), q["j"].to_numpy(), q["exit_b"].to_numpy()
    day = pd.DatetimeIndex(q["day"])
    gross, net, leg, fund = (q[k].to_numpy(dtype=float) for k in ("gross", "net", "leg", "fund"))
    cost = FEE_IN + FEE_OUT + LEG_MULT * leg + fund
    mean2 = lambda k: {"fills": int(k.sum()), "G": round(float(gross[k].mean()), 2), "N": round(float(net[k].mean()), 2)}
    split = lambda parts: {lab: mean2(k) for lab, k in parts if k.any()}
    o: dict = {}
    # (a) the twin of the row seen on F1+F2: R116's fills (a name blocked for one bar only), the exit at b+12, R116's costs (its exit
    #     leg and the funding of its ten-minute window)
    t = price(positions(c, lo, hi, m, D_GATE, "buy"), idx, cols, c, costs, funding, "buy", fold_end=F3_END, fold_names=FOLDS9)
    t = t[~t["void"]].reset_index(drop=True)
    tb, tj, tday = t["b"].to_numpy(), t["j"].to_numpy(), pd.DatetimeIndex(t["day"])
    px = np.where(tb + HOLD9 <= T - 1, c[np.minimum(tb + HOLD9, T - 1), tj], np.nan)
    g = (px / t["P"].to_numpy() - 1.0) * 1e4
    tcost = (FEE_IN + FEE_OUT + LEG_MULT * t["leg"] + t["fund"]).to_numpy(dtype=float)
    ok = np.isfinite(g)
    refill = int((t.sort_values(["j", "b"]).groupby("j")["b"].diff() <= HOLD9).sum()) if len(t) else 0      # fills within twelve bars of the name's fill before
    o["a_twin_r116_fills_exit_b12"] = {"fills": int(ok.sum()), "fills_within_12_bars_of_the_names_fill_before": refill,
                                       "G": _short(day_stats(g[ok], tday[ok], days)), "N": _short(day_stats((g - tcost)[ok], tday[ok], days))}
    # (b) the exits at b+1 and b+3 on the gate's fills (the gate's own costs)
    o["b_exits"] = {}
    for name, k in (("b+1", 1), ("b+3", 3)):
        px = np.where(b + k <= T - 1, c[np.minimum(b + k, T - 1), j], np.nan)
        g = (px / q["P"].to_numpy() - 1.0) * 1e4
        ok = np.isfinite(g)
        o["b_exits"][name] = {"fills": int(ok.sum()), "G": _short(day_stats(g[ok], day[ok], days)), "N_at_the_gates_costs": _short(day_stats((g - cost)[ok], day[ok], days))}
    # (c) bars in which ten or more names fill; BTC's same-bar move beyond 1 % (absolute)
    crowded = q["b"].map(q.groupby("b").size()).to_numpy() >= CROWD
    o["c_crowded"] = split((("ten_or_more", crowded), ("rest", ~crowded)))
    if btc is not None:
        r = (btc / btc.shift(1) - 1.0).reindex(idx).to_numpy()[b]
        big = np.abs(r) >= 0.01
        o["c_btc_bar_1pct"] = split((("beyond", big), ("rest", ~big & np.isfinite(r)), ("no_btc_bar", ~np.isfinite(r))))
    # (d) by fold and by block (the block of the fill bar's close)
    fold = q["fold"].to_numpy()
    fdays = {FOLDS9[0]: days[days < F3_END], FOLDS9[1]: days[days >= F3_END]}
    o["d_by_fold"] = {f: {"fills": int((fold == f).sum()), "G": _short(day_stats(gross[fold == f], day[fold == f], fdays[f])),
                          "N": _short(day_stats(net[fold == f], day[fold == f], fdays[f]))} for f in FOLDS9 if (fold == f).any()}
    starts = pd.DatetimeIndex(sorted(pd.to_datetime(mem["block"], utc=True).unique()))
    blk = np.maximum(starts.searchsorted(pd.DatetimeIndex(q["t_fill"]), side="right") - 1, 0)
    o["d_by_block"] = {str(starts[i].date()): mean2(blk == i) for i in range(len(starts)) if (blk == i).any()}
    # (e) the exit leg × 1 and × 3; the position at 2,500
    base = gross - FEE_IN - FEE_OUT - fund
    o["e_leg_x1"], o["e_leg_x3"] = _short(day_stats(base - 1.0 * leg, day, days)), _short(day_stats(base - 3.0 * leg, day, days))
    l25 = q["leg25"].to_numpy(dtype=float)
    k25 = np.isfinite(l25)
    o["e_at_2500"] = {**_short(day_stats((base - LEG_MULT * l25)[k25], day[k25], days)), "fills_with_a_2500_leg": int(k25.sum())} if k25.any() else {"void": "no leg at 2,500"}
    # (f) the twenty worst and best fills; the net sum, its ten best and ten worst days; 2025-10-10 and 2025-10-11 by themselves
    show = q.sort_values("net")[["symbol", "t_fill", "gross", "net"]]
    fmt = lambda x: [{"symbol": a, "t_fill": str(t_), "gross": round(g_, 1), "net": round(n_, 1)} for a, t_, g_, n_ in x.itertuples(index=False)]
    o["f_worst20"], o["f_best20"] = fmt(show.head(20)), fmt(show.tail(20).iloc[::-1])
    dsum = q.groupby("day")["net"].sum().sort_values(ascending=False)
    o["f_net_sum"] = {"total_bps": round(float(dsum.sum()), 1), "ten_best_days_bps": round(float(dsum.iloc[:10].sum()), 1), "ten_worst_days_bps": round(float(dsum.iloc[-10:].sum()), 1),
                      "ten_best_days": [str(d.date()) for d in dsum.index[:10]], "ten_worst_days": [str(d.date()) for d in dsum.index[-10:]]}
    o["f_flush_days"] = {}
    for d in FLUSH_DAYS:
        k = np.asarray(day == pd.Timestamp(d, tz="UTC"))
        o["f_flush_days"][d] = {**mean2(k), "net_sum_bps": round(float(net[k].sum()), 1)} if k.any() else {"fills": 0}
    # (g) the most positions open at once; with at most ten open at once, first come
    open_ = np.zeros(T + 2)
    np.add.at(open_, b, 1)
    np.add.at(open_, e + 1, -1)
    o["g_max_open"] = int(np.cumsum(open_).max()) if len(q) else 0
    keep, live = np.zeros(len(q), dtype=bool), []
    for i in np.lexsort((j, b)):
        live = [x for x in live if x >= b[i]]                                # positions whose exit bar has not closed before bar b
        if len(live) < 10:
            keep[i] = True
            live.append(e[i])
    o["g_cap10"] = {"fills": int(keep.sum()), "G": _short(day_stats(gross[keep], day[keep], days)), "N": _short(day_stats(net[keep], day[keep], days))}
    # (h) without the six stopped contracts
    k = ~q["symbol"].isin(STOPPED9).to_numpy()
    o["h_without_the_stopped"] = {"fills": int(k.sum()), "fills_dropped": int((~k).sum()), "G": _short(day_stats(gross[k], day[k], days)), "N": _short(day_stats(net[k], day[k], days))}
    return o


def _guard9() -> str:
    return _guard_reg(REG9, {LEDGER9}, OUT_9)


def _load9() -> dict:
    from . import cb_ext, cost, data
    from .universe import F34_MEMBERS_CSV, MEMBERS_CSV
    day1 = pd.Timedelta(days=1)
    # F1+F2, for validity (1) alone: R116's own panel and membership; of its saved file the fills' four columns (no price after a fill)
    s12 = sorted(pd.read_csv(MEMBERS_CSV, usecols=["block", "symbol"])["symbol"].astype(str).unique())
    P12 = cb_ext.member_panel(s12, start=SPAN[0] - day1, end=SPAN[1])
    M12, _ = cb_ext.membership(P12["close"].index, list(P12["close"].columns))
    P12 = {k: P12[k] for k in ("close", "low", "high")}
    saved_path = OUT_R / "positions.parquet"
    saved = pd.read_parquet(saved_path, columns=["side", "symbol", "t_fill", "P", "t_exit", "void"])
    saved = saved[saved["side"] == "buy"].drop(columns="side")
    # F3+F4
    mem = pd.read_csv(F34_MEMBERS_CSV, usecols=["block", "symbol"])
    syms = sorted(mem["symbol"].astype(str).unique())
    Pn = cb_ext.member_panel(syms, start=SPAN9[0] - day1, end=SPAN9[1])
    M, _ = cb_ext.membership(Pn["close"].index, list(Pn["close"].columns), F34_MEMBERS_CSV)
    w = pd.read_parquet(cost.DAILY_WIDE)
    w["symbol"], w["day"] = w["symbol"].astype(str), pd.to_datetime(w["day"], utc=True).dt.normalize()
    w = w[w["symbol"].isin(syms) & (w["day"] >= SPAN9[0].normalize()) & (w["day"] < SPAN9[1])].copy()      # the span's days only: nothing of F5
    w["leg"] = w["spread_cal_bps"] / 2 + w[f"imp_{NOTIONAL}"]
    w["leg25"] = (w["spread_cal_bps"] / 2 + w["imp_2500"]) if "imp_2500" in w else np.nan
    f = data.load("funding_archive", columns=["symbol", "ts", "rate"], symbols=syms)
    f["symbol"], f["ts"] = f["symbol"].astype(str), pd.to_datetime(f["ts"], utc=True)
    f = f[f["ts"] <= SPAN9[1]]
    funding = {k: (pd.DatetimeIndex(x["ts"]), x["rate"].to_numpy(dtype="float64")) for k, x in f.sort_values("ts").groupby("symbol")}
    try:
        btc = cb_ext.member_panel(["BTCUSDT"], start=SPAN9[0] - day1, end=SPAN9[1])["close"]["BTCUSDT"]
    except Exception:                                                                             # a described row's series: its absence voids nothing
        btc = None
    return {"P12": P12, "M12": M12, "saved": saved, "saved_md5": md5_of(saved_path), "mem": mem, "Pn": Pn, "M": M, "w": w, "funding": funding, "btc": btc,
            "members_md5": md5_of(F34_MEMBERS_CSV), "cost_md5": md5_of(cost.DAILY_WIDE)}


def confirm() -> None:
    from . import backtest as bt
    commit = _guard9()
    OUT_9.mkdir(parents=True, exist_ok=True)
    L = _load9()
    V: dict = {"commit": commit}

    def void(why: str):
        (OUT_9 / "validity.json").write_text(json.dumps(V, indent=1, default=str))
        raise SystemExit(f"{REG9} VOID: {why} — before the ledger row, nothing spent")

    print(f"{REG9}: commit {commit}; validity (0): the heading is not a draft, no ({LEDGER9}, ·) ledger row, no {OUT_9 / 'read.json'}", flush=True)
    # validity (1): the general code with the exit at b+1 on F1+F2's panel gives R116's registered BUY fills, row for row
    v1 = reproduce116(L["P12"], L["M12"], L["saved"])
    V["1_r116_buy_fills"] = {**v1, "saved_md5": L["saved_md5"]}
    ok1 = v1["same"] and v1["rows"] == v1["saved_rows"] == R116_BUY_FILLS and L["saved_md5"] == R116_POS_MD5
    print(f"  validity (1) {'PASS' if ok1 else 'FAIL'}: F1+F2 with the exit at b+1 gives {v1['rows']:,} BUY fills (R116's saved {v1['saved_rows']:,}, registered {R116_BUY_FILLS:,}); "
          f"the name and the fill bar equal: {v1['same_name_and_bar']}, the exit bar: {v1['same_exit_bar']}, P: {v1['same_P']} (the largest relative difference {v1['max_rel_dP']}); "
          f"R116's positions.parquet {L['saved_md5']}", flush=True)
    if not ok1:
        void("validity (1)")
    L.pop("P12"), L.pop("M12"), L.pop("saved")
    # validity (2): F3+F4's panel as prechecked
    Pn, mem, funding = L["Pn"], L["mem"], L["funding"]
    idx, cols = Pn["close"].index, list(Pn["close"].columns)
    c, lo, hi, dv = (Pn[k].to_numpy(dtype=float) for k in ("close", "low", "high", "dv"))
    in_span = np.asarray((idx > SPAN9[0]) & (idx <= SPAN9[1]))
    inside = np.asarray((idx > SPAN9[0]) & (idx <= SPAN9[1] - HOLD9 * FIVE))                      # orders stop twelve bars before the span's end
    m = L["M"].to_numpy(dtype=bool) & inside[:, None]
    days = pd.DatetimeIndex(sorted(set((idx[inside] - FIVE).normalize())))
    V["2_panel"] = {"names": len(cols), "bars": int(in_span.sum()), "days": len(set((idx[in_span] - FIVE).normalize())), "order_bars": int(inside.sum()), "order_days": len(days),
                    "last_bar": str(idx.max()), "steps_not_5m": int((np.asarray(idx[1:] - idx[:-1]) != FIVE.to_timedelta64()).sum()),
                    "members_md5": L["members_md5"], "cost_md5": L["cost_md5"]}
    v2 = V["2_panel"]
    ok2 = (all(v2[k] == PANEL9[k] for k in PANEL9) and v2["steps_not_5m"] == 0 and idx.max() <= SPAN9[1] and v2["members_md5"] == LIST9_MD5 and v2["cost_md5"] == COST9_MD5)
    print(f"  validity (2) {'PASS' if ok2 else 'FAIL'}: {v2['names']} names, {v2['bars']:,} bars, {v2['days']} days (the precheck {PANEL9['names']} / {PANEL9['bars']:,} / {PANEL9['days']}); "
          f"steps of the bar grid that are not five minutes: {v2['steps_not_5m']}; the last bar closes {v2['last_bar']}; orders rest in {v2['order_bars']:,} bars on {v2['order_days']} days; "
          f"the list {v2['members_md5']}; the cost rows {v2['cost_md5']}", flush=True)
    if not ok2:
        void("validity (2)")
    # the fills — a bar's low against the rounded order; which later bars HAVE a close; no price after a fill
    F = positions(c, lo, hi, m, D_GATE, "buy", hold=HOLD9)
    n = int(len(F))
    b, j, e, dead = F["b"].to_numpy(), F["j"].to_numpy(), F["exit_b"].to_numpy(), F["void"].to_numpy()
    names = np.asarray(cols, dtype=object)[j] if n else np.asarray([], dtype=object)
    gated = n >= MIN_FILLS9
    V["3_fills"] = n
    print(f"  validity (3): {n:,} fills on {len(set(names))} names (under {MIN_FILLS9:,} → the sentence is described only: {'no' if gated else 'YES'})", flush=True)
    if n == 0:
        void("validity (3): no fill at all")
    # validity (4): the exits inside the span; void cells; fills that touch a volume-less bar (a stopped contract)
    last_exit = idx[int(e[~dead].max())] if (~dead).any() else idx[0]
    vless_prev = ~(dv[b - 1, j] > 0)
    vless_exit = ~dead & ~(dv[e, j] > 0)
    vless = vless_prev | vless_exit
    V["4"] = {"last_exit": str(last_exit), "void": int(dead.sum()), "void_share": float(dead.mean()), "exit_after_b12": int((~dead & (e - b > HOLD9)).sum()),
              "volume_less_bar_before": int(vless_prev.sum()), "volume_less_exit_bar": int(vless_exit.sum()), "volume_less_fills": int(vless.sum()), "volume_less_share": float(vless.mean()),
              "volume_less_by_name": {str(k): int(v) for k, v in pd.Series(names[vless]).value_counts().items()},
              "void_by_name": {str(k): int(v) for k, v in pd.Series(names[dead]).value_counts().items()}}
    ok4 = last_exit <= SPAN9[1] and V["4"]["void_share"] < SHARE_MAX and V["4"]["volume_less_share"] <= SHARE_MAX
    print(f"  validity (4) {'PASS' if ok4 else 'FAIL'}: the last exit closes {last_exit}; void cells {V['4']['void']} ({100 * V['4']['void_share']:.3f} %) {V['4']['void_by_name']}; an exit later than b+12: "
          f"{V['4']['exit_after_b12']}; fills whose bar before is volume-less {V['4']['volume_less_bar_before']}, whose exit bar is {V['4']['volume_less_exit_bar']} — "
          f"{V['4']['volume_less_fills']} fills ({100 * V['4']['volume_less_share']:.3f} %) {V['4']['volume_less_by_name']}", flush=True)
    if not ok4:
        void("validity (4)")
    # validity (5): a cost leg for every fill
    costs = Costs(L["w"], mem)
    got = [costs.get(cols[jj], idx[ee] - FIVE) for jj, ee in zip(j, e)]
    V["5_own_cost_row_share"] = float(np.mean([g[2] for g in got]))
    ok5 = all(np.isfinite(g[0]) for g in got)
    print(f"  validity (5) {'PASS' if ok5 else 'FAIL'}: a cost leg for {sum(np.isfinite(g[0]) for g in got):,} of {n:,} fills; the name's own row on {100 * V['5_own_cost_row_share']:.2f} %, "
          f"the block's 90th percentile on {100 * (1 - V['5_own_cost_row_share']):.2f} %", flush=True)
    if not ok5:
        void("validity (5)")
    # validity (6): funding known — a settlement of the name stamped within the 8 hours before the fill bar's open
    unknown = np.zeros(n, dtype=bool)
    for i, (sym, bb) in enumerate(zip(names, b)):
        f, a0 = funding.get(sym), idx[bb] - FIVE
        unknown[i] = f is None or int(f[0].searchsorted(a0, side="right")) - int(f[0].searchsorted(a0 - FUND_LOOK, side="left")) <= 0
    V["6"] = {"funding_unknown": int(unknown.sum()), "share": float(unknown.mean()), "by_name": {str(k): int(v) for k, v in pd.Series(names[unknown]).value_counts().items()}}
    ok6 = V["6"]["share"] <= SHARE_MAX
    print(f"  validity (6) {'PASS' if ok6 else 'FAIL'}: funding unknown on {V['6']['funding_unknown']} fills ({100 * V['6']['share']:.3f} %) {V['6']['by_name']}", flush=True)
    if not ok6:
        void("validity (6)")
    # ---- the ledger row, then the outcomes: a void from here leaves the row standing ----
    bt.READS.parent.mkdir(parents=True, exist_ok=True)
    now = pd.Timestamp.now(tz="UTC").strftime("%Y-%m-%d %H:%M UTC")
    pd.DataFrame({"read_at": [now], "registration": [LEDGER9], "fold": [FOLD9],
                  "strategy": ["deepbid: a BUY resting 2 % under the last 5m close on F3+F4's members, a strict trade-through, one position a name, a taker's exit at the close of the twelfth bar after the fill"],
                  "params": [json.dumps({"d": D_GATE, "hold_bars": HOLD9, "fee_in": FEE_IN, "fee_out": FEE_OUT, "leg_mult": LEG_MULT, "t_bar": T_BAR9, "n_bar": N_BAR, "commit": commit})]}).to_csv(
        bt.READS, mode="a", header=not bt.READS.exists(), index=False)
    V["ledger_row_at"] = now
    (OUT_9 / "validity.json").write_text(json.dumps(V, indent=1, default=str))
    print(f"  the ledger row ({LEDGER9}, {FOLD9}) appended at {now}; the exits are read now", flush=True)
    P = price(F, idx, cols, c, costs, funding, "buy", fold_end=F3_END, fold_names=FOLDS9)
    P["funding_unknown"], P["volume_less"] = unknown, vless
    st = side_stats(P, days, fold_names=FOLDS9, mde_k=MDE_K9)
    print(f"  {st['fills']:,} fills priced; the MDE of the net mean {st['mde']:.2f} bps a fill (se {st['N']['se']:.2f}, {len(days)} days)", flush=True)
    st["word"] = word9(st) if gated else "DESCRIBED ONLY (validity (3))"
    print(f"    G {st['G']['mean']:+.2f} (se {st['G']['se']:.2f}, t {st['G']['t']:+.2f});  N {st['N']['mean']:+.2f} (se {st['N']['se']:.2f}, t {st['N']['t']:+.2f});  "
          f"N by fold {FOLDS9[0]} {st['N_by_fold'][FOLDS9[0]]:+.2f} / {FOLDS9[1]} {st['N_by_fold'][FOLDS9[1]]:+.2f};  N without the ten largest days {st['N_minus10']['mean']:+.2f} "
          f"(t {st['N_minus10']['t']:+.2f}; the days {st['top10_days']})", flush=True)
    live = P[~P["void"]]
    st["parts"] = {"fee": FEE_IN + FEE_OUT, "exit_leg_x2": float(LEG_MULT * live["leg"].mean()), "funding": float(live["fund"].mean()), "fills_through_a_settlement": int((live["fund"] != 0).sum())}
    print(f"    parts a fill: fee {st['parts']['fee']:.1f}, the exit leg × {LEG_MULT:g} {st['parts']['exit_leg_x2']:.2f}, funding {st['parts']['funding']:+.3f} "
          f"({st['parts']['fills_through_a_settlement']} fills hold through a settlement)", flush=True)
    print(f"{REG9}: {st['word']}", flush=True)
    rec: dict = {"reg": REG9, "commit": commit, "validity": V, "gated": gated, "gate": st}
    P.to_parquet(OUT_9 / "positions.parquet", index=False)
    rec["positions_md5"] = md5_of(OUT_9 / "positions.parquet")
    try:
        rec["described"] = described9(P, {"close": c, "low": lo, "high": hi, "member": m}, idx, cols, days, costs, funding, L["btc"], mem)
    except Exception as ex:                                                  # a described row cannot void the read
        rec["described"] = {"void": repr(ex)}
    print("described, no gate:", json.dumps(rec["described"], indent=1, default=float), flush=True)
    rec["written"] = pd.Timestamp.now(tz="UTC").isoformat(timespec="seconds")
    (OUT_9 / "read.json").write_text(json.dumps(rec, indent=1, default=float))
    print("wrote", OUT_9 / "read.json", flush=True)


def main(action: str) -> None:
    {"audit": audit, "read": read, "confirm": confirm}[action]()
