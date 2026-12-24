"""R125 (PLAN §8, registered 2026-12-24 20:22 UTC on Vadim's "EJ1"): the LAST FREE HOUR before a roll step of the oil and gas
perpetuals' index. `ft2 roll check` (the validity lines and the noise, label-free: no perpetual price of a window day between its
stamp and T − 5 min is turned into a number) and `ft2 roll read` (ONCE → output/roll/r125/).

The exchange moves the index of CLUSDT / NATGASUSDT / BZUSDT from one futures month to the next on the 5th … 9th trading day of a
month, a fifth a day, in the maintenance hour (T = 17:00 New York). Decision EJ's audit (scripts/ej_roll_audit.py) found the whole
step in the price five minutes before T, and the side the step favours charged for it in funding all day. Per (name, window day of
Monday … Thursday) — the audit script's `plan()`, imported, not copied:
  - S = the name's last funding stamp at or before T − 30 min, f = its rate in bps.
  - the cell ENTERS if |f| ≥ 5 and the perpetual's 5m bars ending at S + 5 min and at T − 5 min both traded.
  - LONG if f > 0 (the longs were charged: the index is about to step up), SHORT if f < 0; in at the close of the bar that ends at
    S + 5 min, out at the close of the bar that ends at T − 5 min. Return = side × (exit / entry − 1).
  - costs: a taker both ways (5 bps a side) and two legs of the candle proxy (`tradfi.cost_rows`) of the entry's UTC day. No funding:
    a stamp strictly inside a hold, or a stamp due before the exit and absent from the file, VOIDS the run (validity (3)).
A bar is named by its open time everywhere below: "the bar that ends at S + 5 min" opens at S; the one that ends at T − 5 min at T − 10 min.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from . import tradfi as T

REG = "R125"
FOLD = "F5's span — the oil and gas perpetuals' roll days (one sample, no fold of its own)"       # the ledger's row
OUT = Path("output/roll")
R125 = OUT / "r125"
AUDIT_PY = Path(__file__).resolve().parent.parent / "scripts" / "ej_roll_audit.py"
AUDIT_ROWS, AUDIT_ROWS_MD5 = OUT / "ej_roll_rows.csv", "75863fb4fce4083f4a87615b3201b943"
PLAN_MD = Path("docs/PLAN.md")
NAMES = ["CLUSDT", "NATGASUSDT", "BZUSDT"]
FLOOR, FEE_SIDE, NOTIONAL = 5.0, 5.0, 10_000
M5, M10, M30 = pd.Timedelta(minutes=5), pd.Timedelta(minutes=10), pd.Timedelta(minutes=30)
DRAWS, SEED, T_BAR, P_BAR = 2000, 125, 2.0, 0.05
LABELS = ("entry", "exit", "ix_entry", "ix_exit", "pre", "ix_pre", "through")


def audit():
    """scripts/ej_roll_audit.py as a module — its `plan()` and its calendar are the registration's, used unchanged."""
    spec = importlib.util.spec_from_file_location("ej_roll_audit", AUDIT_PY)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def plans() -> dict:
    """The audit's plan split three ways: the GATE's days (window, Monday … Thursday), the window's Fridays, the other Mon … Thu days."""
    pl = audit().plan()
    return {"gate": pl[pl.window & ~pl.friday].reset_index(drop=True), "friday": pl[pl.window & pl.friday].reset_index(drop=True),
            "other": pl[~pl.window & ~pl.friday].reset_index(drop=True)}


def stamp(f: pd.Series, t: pd.Timestamp) -> tuple:
    """S = the last stamp at or before T − 30 min, its rate in bps, and the name's interval there (S less the stamp before it).
    `f`: the name's rates indexed by their stamps, sorted."""
    b = f[f.index <= t - M30]
    if not len(b):
        return pd.NaT, np.nan, pd.NaT
    return b.index[-1], float(b.iloc[-1]) * 1e4, (b.index[-1] - b.index[-2]) if len(b) > 1 else pd.NaT


def cells(pl: pd.DataFrame, P: dict, X: dict, F: dict, names: list[str] = NAMES, floor: float = FLOOR, labels: bool = True) -> pd.DataFrame:
    """Per (name, day of `pl`): S, f, the reason the cell is out (or ""), the funding checks, the dollars of the two fill bars, the
    premium at T − 5 min by the audit's own formula — and, only with `labels`, the prices: entry, exit, the index beside each, the bar
    before the stamp, the bar ending at R + 10 min. P: per name the perpetual's 5m frame by open time (close, quote_volume);
    X: the index's 5m close; F: the funding rates by stamp."""
    out = []
    for s in names:
        p, x, f = P.get(s), X.get(s), F.get(s)
        for r in pl.itertuples():
            row = {"symbol": s, "day": r.day, "t": r.t, "r": r.r, "why_out": "", "S": pd.NaT, "f": np.nan}
            if p is not None and x is not None:                                     # known before the read: the audit's own number
                cut = p[p.index < r.t - M5]
                row["prem_audit"] = float(np.log(T._at(cut.close, r.t - M5) / T._at(x, r.t - M5)) * 1e4)
            S, fb, step = stamp(f, r.t) if f is not None else (pd.NaT, np.nan, pd.NaT)
            if pd.isna(S):
                row["why_out"] = "no funding stamp at or before T − 30 min"
                out.append(row)
                continue
            eb, xb = S.floor("5min"), r.t - M10                                   # the entry bar and the exit bar, by open time
            te, tx = eb + M5, xb + M5                                             # the hold: (te, tx)
            row.update({"S": S, "f": fb, "entry_bar": eb, "exit_bar": xb, "stamp_off_grid_s": float((S - eb).total_seconds()),
                        "stamps_in_hold": int(((f.index > te) & (f.index < tx)).sum()),
                        "stamp_hole": bool(pd.isna(step) or S + step < tx)})    # a stamp was due before the exit and the file has none
            if not abs(fb) >= floor:
                row["why_out"] = f"|f| under {floor:g} bps"
            elif p is None or not (eb in p.index and xb in p.index and p.quote_volume[eb] > 0 and p.quote_volume[xb] > 0 and eb < xb):
                row["why_out"] = "the entry or the exit bar did not trade"
            if row["why_out"]:
                out.append(row)
                continue
            row.update({"dv_entry": float(p.quote_volume[eb]), "dv_exit": float(p.quote_volume[xb])})
            if labels:
                row.update({"entry": float(p.close[eb]), "exit": float(p.close[xb]),
                            "ix_entry": T._at(x, te) if x is not None else np.nan, "ix_exit": T._at(x, tx) if x is not None else np.nan,
                            "pre": T._at(p.close, eb - M5), "ix_pre": T._at(x, eb - M5) if x is not None else np.nan,
                            "through": T._at(p.close, r.r + M10)})
            out.append(row)
    return pd.DataFrame(out) if out else pd.DataFrame(columns=["symbol", "day", "why_out", "f"])


def price(c: pd.DataFrame, legs: pd.DataFrame) -> pd.DataFrame:
    """`leg`: the proxy's half-spread + impact at 10,000 of the entry's UTC day (NaN without a row)."""
    L = legs.set_index(["symbol", "day"]).leg if len(legs) else pd.Series(dtype="float64")
    c = c.copy()
    c["leg"] = [float(L.get((s, e.normalize()), np.nan)) for s, e in zip(c.symbol, c.entry_bar)]
    return c


def sides(f: np.ndarray, long: bool = False) -> np.ndarray:
    """+1 where the longs were charged at the stamp (f > 0), −1 where the shorts were. `long`: every cell long (the non-window days)."""
    f = np.asarray(f, dtype="float64")
    return np.ones(len(f)) if long else np.sign(f)


def book(c: pd.DataFrame, exit_col: str = "exit", long: bool = False) -> dict:
    """Returns in bps a position: gross = side × (exit / entry − 1); fee = gross − two taker fees; net = fee − two legs."""
    sd = sides(c.f.to_numpy(), long)
    gross = sd * (c[exit_col].to_numpy() / c.entry.to_numpy() - 1) * 1e4
    fee = gross - 2 * FEE_SIDE
    return {"gross": gross, "fee": fee, "net": fee - 2 * c.leg.to_numpy(), "date": c.day.to_numpy(), "side": sd}


def _td(v: np.ndarray, dates: np.ndarray) -> tuple[float, float, int]:
    m = pd.Series(v).groupby(dates).mean()
    se = float(m.std(ddof=1) / np.sqrt(len(m))) if len(m) > 1 else np.nan
    return float(m.mean()), se, int(len(m))


def flip_p(date_means: np.ndarray, draws: int = DRAWS, seed: int = SEED) -> float:
    """One-sided: the share of draws in which the mean of the date means, each with a random sign, is at least the observed mean."""
    rng = np.random.default_rng(seed)
    sg = rng.choice([-1.0, 1.0], size=(draws, len(date_means)))
    return float(((sg * date_means).mean(axis=1) >= date_means.mean()).mean())


def verdict(s: dict) -> str:
    if s["M_net"] > 0 and s["t_d"] >= T_BAR and s["p"] <= P_BAR and s["half1_gross"] > 0 and s["half2_gross"] > 0:
        return "CLEARS"
    if s["t_d_gross"] >= T_BAR and s["M_net"] <= 0:
        return "UNDER THE BAR"
    return "NOT DETECTABLE"


def stats(c: pd.DataFrame, quiet: bool = False) -> dict:
    """The registered numbers on the entering cells; the MDE is printed before M."""
    if not len(c):
        return {"positions": 0, "verdict": "NOT DETECTABLE"}
    k = book(c)
    dm, se, nd = _td(k["net"], k["date"])
    out = {"positions": int(len(c)), "dates": nd, "longs": int((k["side"] > 0).sum()), "shorts": int((k["side"] < 0).sum()), "mde": 2.8 * se}
    if not quiet:
        print(f"  the MDE (2.8 × the date standard error of the net mean) = {out['mde']:.1f} bps a position, on {out['positions']} positions and {nd} dates", flush=True)
    gm, gse, _ = _td(k["gross"], k["date"])
    order = sorted(set(k["date"]))
    first = set(order[: (len(order) + 1) // 2])
    h = np.array([d in first for d in k["date"]])
    net_dates = pd.Series(k["net"]).groupby(k["date"]).mean().to_numpy()
    out.update({"M_gross": float(k["gross"].mean()), "M_fee": float(k["fee"].mean()), "M_net": float(k["net"].mean()), "date_mean_net": dm, "se_d": se,
                "t_d": dm / se if se and se > 0 else np.nan, "t_d_gross": gm / gse if gse and gse > 0 else np.nan, "p": flip_p(net_dates),
                "half1_gross": float(k["gross"][h].mean()) if h.any() else np.nan, "half2_gross": float(k["gross"][~h].mean()) if (~h).any() else np.nan})
    out["verdict"] = verdict(out)
    return out


def _row(c: pd.DataFrame, exit_col: str = "exit", long: bool = False) -> dict:
    c = c[c[exit_col].notna()] if len(c) else c
    if not len(c):
        return {"positions": 0}
    k = book(c, exit_col, long)
    dm, se, nd = _td(k["net"], k["date"])
    gm, gse, _ = _td(k["gross"], k["date"])
    return {"positions": int(len(c)), "dates": nd, "M_gross": round(float(k["gross"].mean()), 1), "M_net": round(float(k["net"].mean()), 1),
            "sd_gross": round(float(k["gross"].std(ddof=1)), 1) if len(c) > 1 else None,
            "t_d_gross": round(gm / gse, 2) if gse and gse > 0 else None, "t_d": round(dm / se, 2) if se and se > 0 else None}


def described(c: pd.DataFrame, fri: pd.DataFrame, other: pd.DataFrame) -> dict:
    """The registration's described rows — no gate, none a candidate. c: the entering gate cells; fri: the window's Fridays by the
    same rule; other: the non-window Mon … Thu days, every cell (no floor), LONG."""
    d = {"by_name": {s: _row(g) for s, g in c.groupby("symbol")},
         "floor_10": _row(c[c.f.abs() >= 10]), "floor_20": _row(c[c.f.abs() >= 20])}
    sd = sides(c.f.to_numpy())
    pe, px, pp = (np.log(c.entry / c.ix_entry) * 1e4).to_numpy(), (np.log(c.exit / c.ix_exit) * 1e4).to_numpy(), (np.log(c.pre / c.ix_pre) * 1e4).to_numpy()

    def m(v):
        return round(float(np.nanmean(v)), 1)
    d["premium_for_the_position"] = {"before_the_stamp": m(sd * pp), "at_the_entry": m(sd * pe), "at_the_exit": m(sd * px),
                                     "jump_across_the_stamp": m(sd * (pe - pp)), "walk_entry_to_exit": m(sd * (px - pe)),
                                     "index_move_entry_to_exit": m(sd * np.log(c.ix_exit / c.ix_entry).to_numpy() * 1e4),
                                     "by_name": {s: {"at_the_entry": m((sides(g.f.to_numpy()) * np.log(g.entry / g.ix_entry) * 1e4)),
                                                     "at_the_exit": m((sides(g.f.to_numpy()) * np.log(g.exit / g.ix_exit) * 1e4)),
                                                     "jump_across_the_stamp": m(sides(g.f.to_numpy()) * (np.log(g.entry / g.ix_entry) - np.log(g.pre / g.ix_pre)) * 1e4)}
                                                 for s, g in c.groupby("symbol")}}
    d["held_through_the_hour_to_R_plus_10"] = _row(c, "through")
    d["window_fridays"] = _row(fri) if len(fri) else {"positions": 0}
    d["non_window_days_long"] = {"all": _row(other, long=True), **{s: _row(g, long=True) for s, g in other.groupby("symbol")}} if len(other) else {"positions": 0}
    return d


def noise(gate: pd.DataFrame, other: pd.DataFrame) -> dict:
    """The label-free noise (validity (7)): the same clock's move on the names' NON-window days. Each name takes the side most of its
    entering gate cells have (the stamps' — no price); sd_date = the sd over non-window dates of the date's mean signed move; the MDE
    it implies on the gate's dates = 2.8 × sd_date / √dates."""
    if not len(other) or not len(gate):
        return {"n": 0}
    maj = {s: float(np.sign(np.sign(g.f).sum()) or 1.0) for s, g in gate.groupby("symbol")}
    o = other[other.symbol.isin(maj)].copy()
    o["mv"] = (o.exit / o.entry - 1) * 1e4 * o.symbol.map(maj)
    by = o.groupby("day").mv.mean()
    nd = int(gate.day.nunique())
    return {"days": int(len(by)), "side_by_name": maj, "sd_by_name": {s: round(float(g.mv.std(ddof=1)), 1) for s, g in o.groupby("symbol")},
            "mean_by_name_long": {s: round(float((g.mv * maj[s]).mean()), 1) for s, g in o.groupby("symbol")},
            "abs_p50_by_name": {s: round(float(g.mv.abs().median()), 1) for s, g in o.groupby("symbol")},
            "sd_date": round(float(by.std(ddof=1)), 1), "gate_dates": nd, "se_implied": round(float(by.std(ddof=1) / np.sqrt(nd)), 1),
            "mde_implied": round(float(2.8 * by.std(ddof=1) / np.sqrt(nd)), 1)}


# ------------------------------------------------------------------------------------------------------------ the loaders (the VM)
def _load() -> tuple[dict, dict, dict, pd.DataFrame]:
    perp = T._load_perp(NAMES)
    index = pd.read_parquet(T.INDEX)
    index["symbol"] = index.symbol.astype(str)
    index = index[index.symbol.isin(NAMES) & (index.open_time < T.END)]
    fund = pd.read_parquet(T.FUNDING, columns=["symbol", "ts", "rate"])
    fund["symbol"] = fund.symbol.astype(str)
    fund = fund[fund.symbol.isin(NAMES) & (fund.ts < T.END)]
    assert perp.open_time.max() < T.END and index.open_time.max() < T.END and fund.ts.max() < T.END       # validity (2)
    P = {k: g.set_index("open_time").sort_index() for k, g in perp.groupby("symbol")}
    X = {k: g.drop_duplicates("open_time").set_index("open_time").close.sort_index() for k, g in index.groupby("symbol")}
    F = {k: g.drop_duplicates("ts").set_index("ts").rate.sort_index() for k, g in fund.groupby("symbol")}
    return P, X, F, perp


def _prepare(labels: bool):
    pls = plans()
    assert pls["gate"].r.max() + M10 < T.END and len(pls["gate"]) == 24, len(pls["gate"])
    P, X, F, perp = _load()
    legs = T.cost_rows(perp)
    cl = cells(pls["gate"], P, X, F, labels=labels)
    ent = price(cl[cl.why_out == ""].reset_index(drop=True), legs)
    return pls, P, X, F, legs, cl, ent


def _validity(pls: dict, cl: pd.DataFrame, ent: pd.DataFrame) -> list[str]:
    """Validity (1), (3), (4), (5), printed before M; returns the failures."""
    bad = []
    md5 = hashlib.md5(AUDIT_ROWS.read_bytes()).hexdigest()
    if md5 != AUDIT_ROWS_MD5:
        bad.append(f"{AUDIT_ROWS} is {md5}, the audit's is {AUDIT_ROWS_MD5}")
    a = pd.read_csv(AUDIT_ROWS, parse_dates=["day"])
    a = a[a.symbol.isin(NAMES) & a.window & ~a.friday].assign(day=lambda d: d.day.dt.date)
    mine, theirs = set(zip(cl.symbol, cl.day)), set(zip(a.symbol, a.day))
    j = cl.merge(a[["symbol", "day", "prem"]], on=["symbol", "day"], how="inner")
    j = j[j.prem.notna() & j.prem_audit.notna()]
    raw = float((j.prem_audit - j.prem).abs().max()) if len(j) else np.nan
    same = float((j.prem_audit.map(lambda v: float(f"{v:.3f}")) - j.prem).abs().max()) if len(j) else np.nan
    print(f"validity (1): the gate's (name, day) cells {len(mine)}, the audit file's window rows of Monday … Thursday {len(theirs)}, in both {len(mine & theirs)}; the premium at T − 5 min "
          f"on {len(j)} rows both hold: max |Δ| {same:.1e} against the file's three decimals (the unrounded number differs by at most {raw:.1e}); (2) PASS (asserted)", flush=True)
    if mine != theirs:
        bad.append(f"validity (1): the window days differ from the audit's ({sorted(mine ^ theirs)[:6]})")
    if not (len(j) and same < 1e-9):
        bad.append(f"validity (1): the premium at T − 5 min differs from the audit's (max {same})")
    out = cl[cl.why_out != ""]
    print(f"validity (4): cells {len(cl)}; OUT {len(out)}:", flush=True)
    for why, g in out.groupby("why_out"):
        print(f"   {why}: " + ", ".join(f"{s} {d}" + (f" ({f:+.1f})" if np.isfinite(f) else "") for s, d, f in zip(g.symbol, g.day, g.f)), flush=True)
    st = cl[cl.S.notna()]
    hours = sorted({f"{s:%H:%M:%S}" for s in st.S})
    print(f"validity (3): a stamp at or before T − 30 min on {len(st)} of {len(cl)} cells; the stamps' UTC times {hours}; off the 5-minute grid on {int((st.stamp_off_grid_s != 0).sum())}; "
          f"a stamp strictly inside the hold on {int((st.stamps_in_hold > 0).sum())}; a stamp due before the exit and absent on {int(st.stamp_hole.sum())}", flush=True)
    if len(st) < len(cl) or (st.stamps_in_hold > 0).any() or st.stamp_hole.any():
        bad.append("validity (3): a cell without its stamp, a stamp inside a hold, or a stamp due before the exit and absent from the file")
    by = {s: int(n) for s, n in ent.groupby("symbol").size().items()}
    thin_e, thin_x = int((ent.dv_entry < NOTIONAL).sum()), int((ent.dv_exit < NOTIONAL).sum())
    print(f"ENTER {len(ent)} on {ent.day.nunique()} dates {by} (longs {int((ent.f > 0).sum())}, shorts {int((ent.f < 0).sum())}); |f|: median {ent.f.abs().median():.1f}, min {ent.f.abs().min():.1f}; "
          f"validity (5): without a cost row {int(ent.leg.isna().sum())}; the leg's proxy by name (median bps): "
          f"{ {s: round(float(g.leg.median()), 1) for s, g in ent.groupby('symbol')} }; the fill bars' dollars, median by name: entry "
          f"{ {s: round(float(g.dv_entry.median())) for s, g in ent.groupby('symbol')} }, exit { {s: round(float(g.dv_exit.median())) for s, g in ent.groupby('symbol')} }; "
          f"a fill bar that traded less than the {NOTIONAL:,} order: entry {thin_e}, exit {thin_x}", flush=True)
    if ent.leg.isna().any():
        bad.append("validity (5): a position without a cost row")
    return bad


def _guards() -> str:
    commit = os.environ.get("FT2_COMMIT", "")
    if not commit:
        raise SystemExit(f"{REG}: FT2_COMMIT is not set — launch from a clean tree with the commit's id (validity (0))")
    if f"### {REG} — REGISTERED" not in PLAN_MD.read_text(encoding="utf-8"):
        raise SystemExit(f"{REG}: docs/PLAN.md does not carry '### {REG} — REGISTERED' — a DRAFT is not read, a READ one not again")
    if (R125 / "read.json").exists():
        raise SystemExit(f"{REG} is READ — {R125 / 'read.json'} exists; it is read once")
    return commit


def _other(pls: dict, P: dict, X: dict, F: dict, legs: pd.DataFrame) -> pd.DataFrame:
    o = cells(pls["other"], P, X, F, floor=0.0)
    return price(o[o.why_out == ""].reset_index(drop=True), legs)


def check() -> None:
    """Validity (7): the counts, the cost rows and the NOISE, label-free — no window day's price between its stamp and T − 5 min."""
    commit = _guards()
    print(f"{REG} check: commit {commit}", flush=True)
    pls, P, X, F, legs, cl, ent = _prepare(labels=False)
    assert not any(k in cl for k in LABELS)
    bad = _validity(pls, cl, ent)
    n = noise(ent, _other(pls, P, X, F, legs))
    print("the noise — the same clock (S + 5 min → T − 5 min) on the names' NON-window days of Monday … Thursday, bps:", json.dumps(n, default=str), flush=True)
    print("check:", "PASS" if not bad else f"WOULD VOID — {bad}")


def read() -> None:
    """R125, ONCE: the guards, validity, the MDE, then M against the bar, the ledger's row, the described rows → output/roll/r125/."""
    from . import backtest as bt
    commit = _guards()
    print(f"{REG}: commit {commit}", flush=True)
    pls, P, X, F, legs, cl, ent = _prepare(labels=True)
    bad = _validity(pls, cl, ent)
    if bad:
        raise SystemExit(f"{REG} VOID before M: {bad}")
    R125.mkdir(parents=True, exist_ok=True)
    ent.to_parquet(R125 / "cells.parquet", index=False)
    cl.drop(columns=[k for k in LABELS if k in cl]).to_csv(R125 / "rows.csv", index=False)
    print("the MDE, before M:", flush=True)
    res = stats(ent)
    print(f"  **{res['verdict']}**: net of all {res['M_net']:+.1f} bps a position (net of fees {res['M_fee']:+.1f}, gross {res['M_gross']:+.1f}) on {res['positions']} positions, {res['dates']} dates; "
          f"t_d {res['t_d']:+.2f} (se {res['se_d']:.1f}; gross t_d {res['t_d_gross']:+.2f}); sign-flip p {res['p']:.4f}; halves gross {res['half1_gross']:+.1f} / {res['half2_gross']:+.1f}", flush=True)
    now = f"{pd.Timestamp.now('UTC'):%Y-%m-%d %H:%M} UTC"
    rec = {"registration": REG, "read_at": now, "commit": commit, "verdict": res["verdict"], "book": res, "cells": int(len(cl)), "entered": int(len(ent)),
           "out": {w: [f"{s} {d}" for s, d in zip(g.symbol, g.day)] for w, g in cl[cl.why_out != ""].groupby("why_out")}}
    (R125 / "read.json").write_text(json.dumps(rec, indent=1, default=str))            # the gate's record first
    bt.READS.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"read_at": [now], "registration": REG, "fold": FOLD, "strategy": "roll_last_free_hour",
                  "params": json.dumps({"floor_bps": FLOOR, "fee_side": FEE_SIDE, "t_bar": T_BAR, "verdict": res["verdict"], "commit": commit})}).to_csv(
        bt.READS, mode="a", header=not bt.READS.exists(), index=False)
    try:
        fri = cells(pls["friday"], P, X, F)
        rec["described"] = described(ent, price(fri[fri.why_out == ""].reset_index(drop=True), legs), _other(pls, P, X, F, legs))
    except Exception as e:                                                             # noqa: BLE001 — the described rows carry no gate
        rec["described_error"] = repr(e)[:400]
    (R125 / "read.json").write_text(json.dumps(rec, indent=1, default=str))
    print(f"\n{REG} READ — **{res['verdict']}**; the ledger's row ({REG}) is written")
    print("described (no gate):", json.dumps(rec.get("described", rec.get("described_error")), indent=1, default=str))


ACTIONS = {"check": check, "read": read}


def main(action: str) -> None:
    ACTIONS[action]()
