"""R111 (PLAN §8, registered 2026-12-08 21:43 UTC; decision DM1): a coin's return BY PART OF THE DAY on the screener's F1+F2 members.

The question: if over the last 28 days a name did better than its peers in ONE eight-hour session (00–08, 08–16, 16–24 UTC) than in
the other two, does it do better than its peers in that session tomorrow — by enough to pay a taker who holds it for the session?

  ft2 daypart read    R111, ONCE (the work VM; FT2_COMMIT=<the commit's id>): validity, the cells, the MDE, the IC and the book, the
                      described rows → output/daypart/r111/ (read.json, cells.parquet). A second run is refused.

What the registration left to the code — written in PLAN §8 "R111 — Code" BEFORE any session return was read:
  the place     u = (rank − ½) / n − ½ among the block's members with both bars of the session (ties averaged);
  the block     a day's block is the block at its 00:05 instant; the peers on the 28 past days are that block's members;
  the days      F1 from 2023-05-03, F2 from 2024-01-03 (the 2-day embargo); a session belongs to the day it starts in;
  the money     simple returns (PLAN §3 "the unit of money"), the feature in log moves; a HELD position is carried at the same
                notional — fee and cost leg only at the instants it trades; the funding of every session it is in;
  a cost row    the name's row of the instant's UTC day, else its latest earlier row, else its first later one (counted, printed);
  the IC        on the sessions the book trades (n ≥ MIN_N cells); p = (1 + draws at or beyond the real) / (draws + 1).
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from . import folds

REG = "R111"
OUT = Path("output/daypart/r111")
SESSIONS = (0, 8, 16)                    # the sessions' starts, UTC hours
BAR = pd.Timedelta(minutes=5)            # an instant = the close of the 5m bar that opens at the boundary
WINDOW, MIN_DAYS = 28, 20
TENTH, MIN_N, MIN_MEDIAN = 10, 30, 40
FEE_BPS, NOTIONAL = 5.0, 10_000
DRAWS, SEED = 1000, 111
T_BAR, P_BAR = 2.0, 0.025
STAND_LAG = 90                           # the STANDING form: the 28 days that end 90 days before
END = folds.bounds("F2")[1]              # 2024-09-01 00:00 UTC: no bar that closes after it is read


# ------------------------------------------------------------------------------------------------ the feature
def instants(first: pd.Timestamp, last: pd.Timestamp) -> pd.DatetimeIndex:
    """Every session's start instant from `first`'s day to `last`'s, in order: day + 00:05, 08:05, 16:05."""
    days = pd.date_range(first.normalize(), last.normalize(), freq="D", tz="UTC")
    return pd.DatetimeIndex([d + pd.Timedelta(hours=h) + BAR for d in days for h in SESSIONS])


def session_moves(close: pd.DataFrame, lead: pd.Timedelta = pd.Timedelta(0)) -> tuple[pd.DatetimeIndex, np.ndarray, np.ndarray]:
    """(the instants; LOG move and SIMPLE return of each session, rows = sessions in order, columns = `close`'s). Session j runs from
    instant j (+ `lead`: the described late entry) to instant j + 1; a session without both bars is NaN. `close` is indexed by the
    bar's CLOSE time (`cb_ext.member_panel`)."""
    inst = instants(close.index.min(), close.index.max())
    a = close.reindex(inst + lead).to_numpy(dtype="float64")[:-1]
    b = close.reindex(inst).to_numpy(dtype="float64")[1:]
    with np.errstate(invalid="ignore", divide="ignore"):
        ret = b / a - 1.0
    return inst[:-1], np.log1p(ret), ret


def places(r: np.ndarray) -> np.ndarray:
    """Per row: (rank − ½) / n − ½ among the finite entries, ties averaged; NaN stays NaN."""
    u = np.full(r.shape, np.nan)
    for j in range(r.shape[0]):
        ok = np.isfinite(r[j])
        n = int(ok.sum())
        if n:
            u[j, ok] = (rankdata(r[j, ok]) - 0.5) / n - 0.5
    return u


def feature(u3: np.ndarray, lag: int = 0, window: int = WINDOW, min_days: int = MIN_DAYS) -> tuple[np.ndarray, np.ndarray]:
    """u3[day, session, name] → (x, plain): for day d the mean place in session s over the days d − window − lag … d − 1 − lag that
    have all three sessions (at least `min_days` of them), `plain`; and x = that less the mean of the other two sessions' means.
    Day d's own sessions never enter."""
    valid = np.isfinite(u3).all(axis=1)                                   # day × name
    z = np.where(valid[:, None, :], u3, 0.0)
    cs = np.concatenate([np.zeros((1, *z.shape[1:])), np.cumsum(z, axis=0)])
    cn = np.concatenate([np.zeros((1, valid.shape[1])), np.cumsum(valid, axis=0)])
    nd = u3.shape[0]
    hi = np.clip(np.arange(nd) - lag, 0, nd)                              # the window is the days [lo, hi)
    lo = np.clip(hi - window, 0, nd)
    s, n = cs[hi] - cs[lo], cn[hi] - cn[lo]
    with np.errstate(invalid="ignore", divide="ignore"):
        plain = np.where((n >= min_days)[:, None, :], s / n[:, None, :], np.nan)
    x = plain - (plain.sum(axis=1, keepdims=True) - plain) / 2.0
    return x, plain


def build_cells(close: pd.DataFrame, mem: pd.DataFrame, scored: list[tuple[pd.Timestamp, pd.Timestamp]] | None = None) -> pd.DataFrame:
    """Every cell: (day, s, symbol) with the name a member of the day's block, the feature and both bars of the session.
    Columns: x, x_plain, x_stand (the STANDING form), r (log), ret (simple), r7 / ret7 (the entry an hour late), t_in, t_out.
    `mem`: (block, symbol) rows; `scored`: the [start, end) spans whose days are kept (default: F1 and F2, embargoed)."""
    inst, R, RET = session_moves(close)
    _, R7, RET7 = session_moves(close, lead=pd.Timedelta(hours=1))
    nd = len(inst) // 3
    inst, R, RET, R7, RET7 = inst[:nd * 3], R[:nd * 3], RET[:nd * 3], R7[:nd * 3], RET7[:nd * 3]
    days = inst[::3] - BAR
    cols = np.asarray(close.columns, dtype=str)
    starts = pd.DatetimeIndex(sorted(pd.to_datetime(mem["block"], utc=True).unique()))
    blk = starts.searchsorted(inst[::3], side="right") - 1                 # the block at the day's 00:05 instant
    spans = scored or [folds.bounds(f) for f in folds.EXPLORATION]
    keep = np.zeros(nd, bool)
    for a, b in spans:
        keep |= (days >= a) & (days < b)
    out = []
    for b in np.unique(blk[(blk >= 0) & keep]):
        names = sorted(set(mem.loc[pd.to_datetime(mem["block"], utc=True) == starts[b], "symbol"].astype(str)) & set(cols))
        j = pd.Index(cols).get_indexer(names)
        u3 = places(R[:, j]).reshape(nd, 3, len(names))
        x, plain = feature(u3)
        xs, _ = feature(u3, lag=STAND_LAG)
        for d in np.flatnonzero((blk == b) & keep):
            for s in range(3):
                q = d * 3 + s
                ok = np.isfinite(x[d, s]) & np.isfinite(R[q, j])
                if ok.any():
                    out.append(pd.DataFrame({"day": days[d], "s": s, "symbol": np.asarray(names)[ok], "block": starts[b], "x": x[d, s][ok],
                                             "x_plain": plain[d, s][ok], "x_stand": xs[d, s][ok], "r": R[q, j][ok], "ret": RET[q, j][ok],
                                             "r7": R7[q, j][ok], "ret7": RET7[q, j][ok], "t_in": inst[q], "t_out": inst[q] + pd.Timedelta(hours=8)}))
    c = pd.concat(out, ignore_index=True)
    c["q"] = ((c["day"] - c["day"].min()) / pd.Timedelta(days=1)).astype(int) * 3 + c["s"]      # the session's running number
    return c


# ------------------------------------------------------------------------------------------------ the rule and the money
def sides(c: pd.DataFrame, col: str = "x") -> np.ndarray:
    """Per session with n ≥ MIN_N cells: +1 (BUY) for the k = n // TENTH highest `col`, −1 (SELL) for the k lowest, else 0."""
    s = np.zeros(len(c))
    v = c[col].to_numpy()
    for _, i in c.groupby("q").indices.items():
        i = i[np.isfinite(v[i])]
        if len(i) >= MIN_N:
            k = len(i) // TENTH
            o = i[np.argsort(v[i], kind="stable")]
            s[o[-k:]], s[o[:k]] = 1.0, -1.0
    return s


def leg_lookup(legs: pd.DataFrame):
    """(symbol, instant) → (the cost leg in bps, how the row was found: 'day' | 'earlier' | 'later'). `legs`: symbol, day, leg."""
    T = {k: (pd.DatetimeIndex(g["day"]).as_unit("ns"), g["leg"].to_numpy(dtype="float64")) for k, g in legs.sort_values("day").groupby("symbol")}

    def get(sym: str, t: pd.Timestamp) -> tuple[float, str]:
        if sym not in T:
            return np.nan, "none"
        d, v = T[sym]
        i = d.searchsorted(t.normalize(), side="right") - 1
        if i >= 0:
            return float(v[i]), "day" if d[i] == t.normalize() else "earlier"
        return float(v[0]), "later"
    return get


def price(c: pd.DataFrame, legs: pd.DataFrame, funding: pd.DataFrame, side: str = "side") -> pd.DataFrame:
    """The positions (rows with a side) priced: `gross` = side × ret in bps; `new` / `last` = the position trades at the session's
    start / end (a name held the same way through a boundary does not); `fee`, `leg` = what it pays at those instants; `fund` = the
    funding settled in (t_in, t_out] as a LONG's cost; `net_fee`, `net` (of all) and `net_rt` (every position re-traded at every
    boundary)."""
    p = c[c[side] != 0].sort_values(["symbol", "q"]).reset_index(drop=True).copy()
    g = p.groupby("symbol")
    p["new"] = ~((g["q"].shift(1) == p["q"] - 1) & (g[side].shift(1) == p[side]))
    p["last"] = ~((g["q"].shift(-1) == p["q"] + 1) & (g[side].shift(-1) == p[side]))
    get = leg_lookup(legs)
    F = {k: (pd.DatetimeIndex(x["ts"]), x["rate"].to_numpy(dtype="float64")) for k, x in funding.sort_values("ts").groupby("symbol")}
    li, lo, how, fund = [], [], [], []
    for sym, a, z in zip(p["symbol"], p["t_in"], p["t_out"]):
        (x, h1), (y, h2) = get(sym, a), get(sym, z)
        li.append(x), lo.append(y), how.append(h1 if h1 == h2 else f"{h1}/{h2}")
        f = F.get(sym)
        fund.append(float(f[1][f[0].searchsorted(a, side="right"):f[0].searchsorted(z, side="right")].sum()) * 1e4 if f is not None else 0.0)
    p["leg_in"], p["leg_out"], p["leg_how"], p["fund"] = li, lo, how, fund
    p["gross"] = p[side] * p["ret"] * 1e4
    trades = p["new"].astype(float) + p["last"].astype(float)
    p["fee"] = FEE_BPS * trades
    p["leg"] = p["leg_in"] * p["new"] + p["leg_out"] * p["last"]
    p["net_fee"] = p["gross"] - p["fee"]
    p["net"] = p["gross"] - p["fee"] - p["leg"] - p[side] * p["fund"]
    p["net_rt"] = p["gross"] - 2 * FEE_BPS - p["leg_in"] - p["leg_out"] - p[side] * p["fund"]
    return p


# ------------------------------------------------------------------------------------------------ the statistics
def _daily_t(v: pd.Series, day: pd.Series) -> dict:
    d = v.groupby(day).mean()
    se = float(d.std(ddof=1) / np.sqrt(len(d))) if len(d) > 1 else np.nan
    return {"mean": float(v.mean()), "daily_mean": float(d.mean()), "se": se, "t": float(d.mean() / se) if se and se > 0 else np.nan, "days": int(len(d))}


def ic_sessions(c: pd.DataFrame, col: str = "x", ycol: str = "r", min_n: int = MIN_N) -> pd.DataFrame:
    """Per session with ≥ min_n cells holding both values: the rank correlation of `col` with `ycol` across them (the cells' mean move
    taken off changes no rank)."""
    rows = []
    x, y = c[col].to_numpy(), c[ycol].to_numpy()
    for q, i in c.groupby("q").indices.items():
        i = i[np.isfinite(x[i]) & np.isfinite(y[i])]
        if len(i) >= min_n:
            a, b = rankdata(x[i]), rankdata(y[i])
            sa, sb = a.std(), b.std()
            rows.append({"q": q, "day": c["day"].iat[i[0]], "s": int(c["s"].iat[i[0]]), "n": len(i),
                         "ic": float(((a - a.mean()) * (b - b.mean())).mean() / (sa * sb)) if sa > 0 and sb > 0 else np.nan})
    return pd.DataFrame(rows)


def shuffle(c: pd.DataFrame, draws: int = DRAWS, seed: int = SEED) -> tuple[np.ndarray, np.ndarray]:
    """x shuffled across the names WITHIN each session, `draws` times: (the IC of each draw — the mean over sessions; the gross mean a
    position of the book each draw would have traded, bps). The same sessions and the same k as the real book."""
    rng = np.random.default_rng(seed)
    x, r, ret = c["x"].to_numpy(), c["r"].to_numpy(), c["ret"].to_numpy()
    ic, gross, ns, npos = np.zeros(draws), np.zeros(draws), 0, 0
    for _, i in c.groupby("q").indices.items():
        n = len(i)
        if n < MIN_N:
            continue
        k = n // TENTH
        o = np.argsort(np.argsort(x[i], kind="stable"), kind="stable").astype(float)       # 0 … n − 1, the real book's order
        P = rng.permuted(np.tile(o, (draws, 1)), axis=1)
        b = rankdata(r[i])
        b = (b - b.mean()) / b.std() if b.std() > 0 else np.zeros(n)
        ic += ((P - o.mean()) / o.std()) @ b / n
        gross += ((P >= n - k) * ret[i]).sum(axis=1) - ((P < k) * ret[i]).sum(axis=1)
        ns, npos = ns + 1, npos + 2 * k
    return ic / max(ns, 1), gross / max(npos, 1) * 1e4


def _p(real: float, null: np.ndarray) -> float:
    return float((1 + (null >= real).sum()) / (len(null) + 1))


def verdict(ic: dict, m: dict, folds_ic: dict, folds_gross: dict) -> str:
    """The registered bar. `ic` / `m`: {'t', 'p', …} of the IC and of the net-of-all M (`m['p']` is the GROSS mean's p, `m['mean']` the
    net of all); the folds' IC and gross means."""
    if m["mean"] > 0 and m["t"] >= T_BAR and m["p"] <= P_BAR and all(v > 0 for v in folds_gross.values()):
        return "CLEARS"
    if ic["t"] >= T_BAR and ic["p"] <= P_BAR and all(v > 0 for v in folds_ic.values()):
        return "SEEN, UNDER COST"
    if ic["t"] <= -T_BAR and ic["p"] >= 1 - P_BAR:
        return "THE OPPOSITE SIGN"
    return "NOT DETECTABLE"


def _fold(day: pd.Series) -> np.ndarray:
    return np.where(day < folds.bounds("F2", embargoed=False)[0], "F1", "F2")


def summarize(c: pd.DataFrame, legs: pd.DataFrame, funding: pd.DataFrame, draws: int = DRAWS, say=print) -> tuple[dict, pd.DataFrame]:
    """The MDE first, then the IC and the book, the verdict. Returns (the record, the priced positions)."""
    c = c.copy()
    c["side"] = sides(c)
    I = ic_sessions(c)
    p = price(c, legs, funding)
    ic = _daily_t(I["ic"], I["day"])
    m = {k: _daily_t(p[k], p["day"]) for k in ("gross", "net_fee", "net", "net_rt")}
    say(f"the MDE, before the IC and M: IC {2.8 * ic['se']:.4f} (se {ic['se']:.4f}, {ic['days']} days, {len(I)} sessions); "
        f"M {2.8 * m['net']['se']:.1f} bps a position (se {m['net']['se']:.1f}, {len(p)} positions)")
    null_ic, null_g = shuffle(c, draws)
    ic["mean"] = float(I["ic"].mean())
    ic["p"] = _p(ic["mean"], null_ic)
    m["net"]["p"] = m["gross"]["p"] = _p(m["gross"]["mean"], null_g)
    f_ic = {f: float(v) for f, v in I["ic"].groupby(_fold(I["day"])).mean().items()}
    f_g = {f: float(v) for f, v in p["gross"].groupby(_fold(p["day"])).mean().items()}
    f_n = {f: float(v) for f, v in p["net"].groupby(_fold(p["day"])).mean().items()}
    word = verdict(ic, m["net"], f_ic, f_g)
    rec = {"cells": int(len(c)), "sessions": int(len(I)), "positions": int(len(p)), "ic": ic, "m": m, "folds": {"ic": f_ic, "gross": f_g, "net": f_n},
           "null": {"ic_sd": float(null_ic.std()), "gross_sd": float(null_g.std()), "draws": int(draws)},
           "held": {"share_new": float(p["new"].mean()), "share_last": float(p["last"].mean())}, "verdict": word}
    return rec, p


def described(c: pd.DataFrame, p: pd.DataFrame, legs: pd.DataFrame, funding: pd.DataFrame, lists: dict[str, set] | None = None) -> dict:
    """No gate, no verdict: the registration's described rows."""
    out = {}
    I = ic_sessions(c)
    out["by_session"] = {str(s): {"ic": float(I.loc[I["s"] == s, "ic"].mean()), "gross": float(p.loc[p["s"] == s, "gross"].mean()),
                                  "net": float(p.loc[p["s"] == s, "net"].mean()), "positions": int((p["s"] == s).sum())} for s in range(3)}
    I7 = ic_sessions(c, ycol="r7")
    g7 = (p["side"] * p["ret7"] * 1e4)
    out["late_entry_7h"] = {"ic": float(I7["ic"].mean()), "gross": float(g7.mean()), "net_retraded": float((g7 - 2 * FEE_BPS - p["leg_in"] - p["leg_out"] - p["side"] * p["fund"]).mean())}
    wk = lambda d: d.dt.dayofweek >= 5
    out["weekend"] = {"ic": float(I.loc[wk(I["day"]), "ic"].mean()), "gross": float(p.loc[wk(p["day"]), "gross"].mean()), "net": float(p.loc[wk(p["day"]), "net"].mean())}
    out["weekday"] = {"ic": float(I.loc[~wk(I["day"]), "ic"].mean()), "gross": float(p.loc[~wk(p["day"]), "gross"].mean()), "net": float(p.loc[~wk(p["day"]), "net"].mean())}
    for name, col in (("plain_same_session_mean", "x_plain"), ("standing_form", "x_stand")):
        Ia = ic_sessions(c, col=col)
        ca = c.assign(side=sides(c, col))
        pa = ca[ca["side"] != 0]
        out[name] = {"ic": float(Ia["ic"].mean()) if len(Ia) else None, "ic_t": _daily_t(Ia["ic"], Ia["day"])["t"] if len(Ia) else None, "sessions": int(len(Ia)),
                     "gross": float((pa["side"] * pa["ret"] * 1e4).mean()) if len(pa) else None, "positions": int(len(pa))}
    cut = float(p["leg_in"].median())
    out["by_cost_row"] = {"median_leg": cut, "cheap": {"gross": float(p.loc[p["leg_in"] <= cut, "gross"].mean()), "net": float(p.loc[p["leg_in"] <= cut, "net"].mean())},
                          "dear": {"gross": float(p.loc[p["leg_in"] > cut, "gross"].mean()), "net": float(p.loc[p["leg_in"] > cut, "net"].mean())}}
    for name, s in (lists or {}).items():
        for tag, sub in (("with", c[c["symbol"].isin(s)]), ("without", c[~c["symbol"].isin(s)])):
            Ia = ic_sessions(sub, min_n=10)
            out[f"{name}_{tag}"] = {"ic": float(Ia["ic"].mean()) if len(Ia) else None, "ic_t": _daily_t(Ia["ic"], Ia["day"])["t"] if len(Ia) else None,
                                    "names": int(sub["symbol"].nunique()), "sessions": int(len(Ia))}
    return out


# ------------------------------------------------------------------------------------------------ the read
def _load() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    from . import cb_ext, cost, data
    from .universe import MEMBERS_CSV
    mem = pd.read_csv(MEMBERS_CSV, usecols=["block", "symbol"])
    syms = sorted(mem["symbol"].astype(str).unique())
    close = cb_ext.member_panel(syms, end=END)["close"]
    w = pd.read_parquet(cost.DAILY_WIDE, columns=["symbol", "day", "spread_cal_bps", f"imp_{NOTIONAL}", "spread_src"])
    w["symbol"], w["day"] = w["symbol"].astype(str), pd.to_datetime(w["day"], utc=True)
    w = w[w["symbol"].isin(syms) & (w["day"] < END)].copy()
    w["leg"] = w["spread_cal_bps"] / 2 + w[f"imp_{NOTIONAL}"]
    f = data.load("funding_archive", columns=["symbol", "ts", "rate"], symbols=syms)
    f["symbol"] = f["symbol"].astype(str)
    f["ts"] = pd.to_datetime(f["ts"], utc=True)
    return mem, close, w[np.isfinite(w["leg"])], f[f["ts"] < END]


def _twelve_ic() -> dict:
    from . import cb_ext
    from .krw import TWELVE
    close = cb_ext.member_panel(list(TWELVE), end=END)["close"]
    mem = pd.DataFrame({"block": pd.Timestamp("2023-04-01", tz="UTC"), "symbol": list(close.columns)})
    c = build_cells(close, mem)
    I = ic_sessions(c, min_n=6)
    return {"names": int(c["symbol"].nunique()), "sessions": int(len(I)), "ic": float(I["ic"].mean()), "ic_t": _daily_t(I["ic"], I["day"])["t"]}


def read() -> None:
    import hashlib
    commit = os.environ.get("FT2_COMMIT", "")
    if not commit:
        raise SystemExit(f"{REG}: FT2_COMMIT is not set — launch from a clean tree with the commit's id (validity (0))")
    if (OUT / "read.json").exists():
        raise SystemExit(f"{REG} is READ — {OUT / 'read.json'} exists; it is read once")
    OUT.mkdir(parents=True, exist_ok=True)
    mem, close, legs, funding = _load()
    assert close.index.max() <= END, "a bar that closes after F2's end was loaded"                    # validity (3)
    assert folds.bounds("F2")[1] <= pd.Timestamp("2026-09-15", tz="UTC")
    c = build_cells(close, mem)
    # validity (1): a name-day's three session moves sum to its 00:05 → 00:05 move
    day = c.pivot_table(index=["day", "symbol"], columns="s", values="r").dropna()
    dd, jj = day.index.get_level_values(0), close.columns.get_indexer(day.index.get_level_values(1))
    ud = pd.DatetimeIndex(dd.unique())
    A, B = close.reindex(ud + BAR).to_numpy(), close.reindex(ud + pd.Timedelta(days=1) + BAR).to_numpy()
    p0, p1 = A[ud.get_indexer(dd), jj], B[ud.get_indexer(dd), jj]
    worst = float(np.nanmax(np.abs(day.sum(axis=1).to_numpy() - np.log(p1 / p0))))
    per = c.groupby("q").size()
    print(f"{REG}: commit {commit}; members {mem['symbol'].nunique()} on {mem['block'].nunique()} blocks; bars {close.index.min()} → {close.index.max()}; "
          f"CELLS {len(c)} ({c['symbol'].nunique()} names, {c['day'].nunique()} days, {len(per)} sessions; a session {int(per.min())} … {int(per.max())}, "
          f"median {int(per.median())}); validity (1) {'PASS' if worst < 1e-9 else 'FAIL'} (max |Δ| {worst:.1e}, {len(day)} name-days), (3) PASS", flush=True)
    if not worst < 1e-9:
        raise SystemExit(f"{REG} VOID: validity (1)")
    if per.median() < MIN_MEDIAN:
        raise SystemExit(f"{REG} VOID: validity (4) — {int(per.median())} cells at the median session")
    nobars, norow = sorted(set(mem["symbol"].astype(str)) - set(close.columns)), sorted(set(c["symbol"]) - set(legs["symbol"]))
    print(f"  members without a bar in the panel: {len(nobars)} {nobars[:8]}; names with cells and no cost row at all: {len(norow)} {norow[:8]}", flush=True)
    if norow:
        raise SystemExit(f"{REG} VOID: a name without any cost row")
    from . import cost
    src = pd.read_parquet(cost.DAILY_WIDE, columns=["symbol", "spread_src"])
    src = src[src["symbol"].astype(str).isin(set(c["symbol"]))]["spread_src"].value_counts().to_dict()
    print(f"  cost rows {len(legs)} name-days (sources {src}); a leg at {NOTIONAL:,}: median {legs['leg'].median():.1f} bps, 90 % {legs['leg'].quantile(0.9):.1f}", flush=True)
    rec, p = summarize(c, legs, funding, say=lambda s: print("  " + s, flush=True))
    assert not p[["leg_in", "leg_out"]].isna().any().any()
    c["side"] = sides(c)
    c.to_parquet(OUT / "cells.parquet", index=False)
    p.to_parquet(OUT / "positions.parquet", index=False)
    how = p["leg_how"].value_counts().to_dict()
    ic, m = rec["ic"], rec["m"]
    print(f"  IC {ic['mean']:+.4f} (t_d {ic['t']:+.2f}, se {ic['se']:.4f}, p {ic['p']:.4f}); F1 {rec['folds']['ic'].get('F1', float('nan')):+.4f} / F2 {rec['folds']['ic'].get('F2', float('nan')):+.4f}", flush=True)
    for k, lab in (("gross", "gross"), ("net_fee", "net of fee"), ("net", "NET OF ALL"), ("net_rt", "every position re-traded")):
        print(f"  M {lab}: {m[k]['mean']:+.1f} bps a position (t_d {m[k]['t']:+.2f}, se {m[k]['se']:.1f})" + (f", the gross p {m[k]['p']:.4f}" if "p" in m[k] else ""), flush=True)
    print(f"  folds, gross {rec['folds']['gross']}; net {rec['folds']['net']}; positions that trade at the start {rec['held']['share_new']:.2f}, at the end {rec['held']['share_last']:.2f}; cost rows found {how}", flush=True)
    print(f"{REG}: {rec['verdict']}", flush=True)
    lists = {}
    for name, path in (("krw_market", "krw_members_r64.csv"), ("coinbase_product", "cb_members_r62.csv")):      # a row of the file = the name has that market
        lists[name] = set(pd.read_csv(Path(__file__).parent / path)["symbol"].astype(str))
    rec["described"] = described(c, p, legs, funding, lists)
    try:
        rec["described"]["the_twelve"] = _twelve_ic()
    except Exception as e:                                                                             # a described row cannot void the read
        rec["described"]["the_twelve"] = {"void": repr(e)}
    print("described, no gate:", json.dumps(rec["described"], indent=1, default=float), flush=True)
    rec.update(reg=REG, commit=commit, written=pd.Timestamp.now(tz="UTC").isoformat(timespec="seconds"), validity={"1_max_abs": worst, "4_median_cells": int(per.median())},
               cost_sources=src, leg_how=how, cells_md5=hashlib.md5((OUT / "cells.parquet").read_bytes()).hexdigest())
    (OUT / "read.json").write_text(json.dumps(rec, indent=1, default=float))
    print("wrote", OUT / "read.json", flush=True)


def main(action: str) -> None:
    {"read": read}[action]()
