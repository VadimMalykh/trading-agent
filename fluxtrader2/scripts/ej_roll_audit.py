"""Decision EJ's audit (2026-12-24): the monthly ROLL of the oil and gas perpetuals' index — is the step already in the perpetual's price?

The exchange's rule (read first, `scripts/ej_dividend_rules.py` → faq_commodity_roll_20261224.txt): the index of a commodity perpetual
is a blend of the near and the far futures month, w_near falling 1.0 → 0.0 by 0.2 at the maintenance hour (17:00 New York) of the
5th … 9th trading day of the month; "the new weights are not effective until the next regular trading session" (18:00; Friday's on
Sunday 18:00). The article names no payment between longs and shorts. So on each of five days a month the INDEX moves, at a known
minute, by a fifth of the spread between two futures months — a number anyone can compute from the futures' quotes before 17:00.

LABEL-FREE. Per name and weekday d, with T = d 17:00 New York and R = the reopening (18:00; a Friday's: Sunday 18:00):
  step   ln(index at the bar ending R + 10 min / index at the bar ending T − 5 min), bps        — the INDEX alone
  prem   ln(perpetual / index), both at the bar ending T − 5 min, bps                            — ONE bar, the planned entry
  dv_pre, dv_maint   dollars traded in [T − 60 min, T − 5 min) and in [T, R)                      — volumes, no price
No perpetual price of a bar that ends after T − 5 min is read; no return of the perpetual is computed. Nothing at or after
2026-09-15 is read (tradfi._load_perp and the index file both cut there; asserted).

Fixed in this file BEFORE it runs on any bar (committed first):
  names     the five COMMODITY rows of ft2/f5_contract_types.csv. ROLLED by the article's own schedule table: CLUSDT ("WTIOIL") and
            NATGASUSDT. BZUSDT (Brent: named in the article's text, absent from its table) is reported apart and is NOT in the rule.
            XAUUSDT, XAGUSDT: the control (no roll is stated for them).
  days      weekdays 2026-04-02 … 2026-09-14 outside tradfi.US_HOLIDAYS. A month's WINDOW = its 5th … 9th such day; the same
            function must give the article's six stated windows of 2026-10 … 2027-03 (asserted before any bar is loaded).
  the rule  on the ROLLED names' window steps of Monday … Thursday with |step| ≥ 30 bps:
              rem = |step| − sign(step) · prem      (the part of the step NOT in the perpetual's price five minutes before the hour)
            fewer than 12 such steps, or fewer than 3 (name, month) rolls among them, or a median rem under 25 bps → DEAD (the
            perpetual leads; what is left does not cover a taker's two crossings). Otherwise NOT DEAD: a registration is drafted for
            Vadim's word — whether the perpetual then ARRIVES at the index is that read's label and is not looked at here.
  Fridays   a window's Friday step lands across the weekend — R109's commodity cells (described there, "out of the gate"): listed
            apart, never in the rule.

    cd ~/fluxtrader2 && source ~/ft2-venv/bin/activate && PYTHONPATH=. python scripts/ej_roll_audit.py
→ output/roll/ej_roll_rows.csv, output/roll/ej_roll_audit.json
"""
import hashlib
import json
from datetime import date, time, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from ft2 import tradfi as T

ROLLED, APART, CONTROL = ["CLUSDT", "NATGASUSDT"], ["BZUSDT"], ["XAUUSDT", "XAGUSDT"]
NAMES = ROLLED + APART + CONTROL
FIRST, LAST = date(2026, 4, 2), date(2026, 9, 14)
MIN_STEP, MIN_N, MIN_ROLLS, MIN_REM = 30.0, 12, 3, 25.0
M5, M10, M60 = pd.Timedelta(minutes=5), pd.Timedelta(minutes=10), pd.Timedelta(minutes=60)
OUT = Path("output/roll")
ARTICLE = {(2026, 10): (date(2026, 10, 7), date(2026, 10, 13)), (2026, 11): (date(2026, 11, 6), date(2026, 11, 12)),
           (2026, 12): (date(2026, 12, 7), date(2026, 12, 11)), (2027, 1): (date(2027, 1, 8), date(2027, 1, 14)),
           (2027, 2): (date(2027, 2, 5), date(2027, 2, 11)), (2027, 3): (date(2027, 3, 5), date(2027, 3, 11))}


def trading_days(y: int, m: int) -> list[date]:
    d, out = date(y, m, 1), []
    while d.month == m:
        if d.weekday() < 5 and d not in T.US_HOLIDAYS:
            out.append(d)
        d += timedelta(days=1)
    return out


def window(y: int, m: int) -> list[date]:
    return trading_days(y, m)[4:9]


def plan() -> pd.DataFrame:
    rows = []
    for m in range(FIRST.month, LAST.month + 1):
        win = set(window(2026, m))
        for d in trading_days(2026, m):
            if FIRST <= d <= LAST:
                t = T._utc(d, time(17), T.NY)
                r = T._utc(d + timedelta(days=2 if d.weekday() == 4 else 0), time(18), T.NY)
                rows.append({"day": d, "month": m, "t": t, "r": r, "window": d in win, "friday": d.weekday() == 4,
                             "phase": sorted(win).index(d) + 1 if d in win else 0})
    return pd.DataFrame(rows)


def dist(v) -> dict:
    v = pd.Series(v, dtype=float).dropna()
    if not len(v):
        return {"n": 0}
    a = v.abs()
    return {"n": int(len(v)), "mean": round(float(v.mean()), 2), "sd": round(float(v.std()), 2) if len(v) > 1 else None,
            "abs_p50": round(float(a.median()), 2), "abs_p90": round(float(a.quantile(.9)), 2), "abs_max": round(float(a.max()), 2)}


def main() -> None:
    for k, (a, z) in ARTICLE.items():                                # the calendar against the article's own six windows
        w = window(*k)
        assert (w[0], w[-1]) == (a, z), (k, w)
    pl = plan()
    assert pl.r.max() + M10 < T.END
    perp = T._load_perp(NAMES)
    index = pd.read_parquet(T.INDEX)
    index["symbol"] = index.symbol.astype(str)
    index = index[index.symbol.isin(NAMES) & (index.open_time < T.END)]
    assert perp.open_time.max() < T.END and index.open_time.max() < T.END
    fund = pd.read_parquet(T.FUNDING, columns=["symbol", "ts", "rate"])
    fund["symbol"] = fund.symbol.astype(str)
    fund = fund[fund.symbol.isin(NAMES) & (fund.ts < T.END)]
    P = {k: g.set_index("open_time").sort_index() for k, g in perp.groupby("symbol")}
    X = {k: g.set_index("open_time").close.sort_index() for k, g in index.groupby("symbol")}
    F = {k: g.ts.sort_values() for k, g in fund.groupby("symbol")}
    onboard = T.names().set_index("symbol").onboard
    rows = []
    for s in NAMES:
        for r in pl.itertuples():
            if r.t - pd.Timedelta(days=1) < onboard[s]:
                continue
            e = r.t - M5
            p = P[s][P[s].index < e]                                 # the cut: no perpetual bar that ends after T − 5 min, for the price
            i0, i1, p0 = T._at(X[s], e), T._at(X[s], r.r + M10), T._at(p.close, e)
            v = P[s].quote_volume
            f = F.get(s)
            rows.append({"symbol": s, "day": r.day, "month": r.month, "window": r.window, "friday": r.friday, "phase": r.phase,
                         "mode": "orderbook" if r.t >= T.ORDERBOOK_FROM["COMMODITY"] else "fixed",
                         "step": np.log(i1 / i0) * 1e4, "prem": np.log(p0 / i0) * 1e4,
                         "dv_pre": float(v[(v.index >= r.t - M60) & (v.index < e)].sum()), "dv_maint": float(v[(v.index >= r.t) & (v.index < r.r)].sum()),
                         "fund_stamps_in_hold": int(((f > e) & (f <= r.r + M10)).sum()) if f is not None else None})
    c = pd.DataFrame(rows)
    c["rem"] = c.step.abs() - np.sign(c.step) * c.prem
    c["share"] = np.sign(c.step) * c.prem / c.step.abs()
    OUT.mkdir(parents=True, exist_ok=True)
    c.to_csv(OUT / "ej_roll_rows.csv", index=False, float_format="%.3f")

    def kind(g):
        return {"window Mon-Thu": g[g.window & ~g.friday], "window Friday": g[g.window & g.friday], "other Mon-Thu": g[~g.window & ~g.friday], "other Friday": g[~g.window & g.friday]}
    table = {s: {k: {"step": dist(v.step), "prem": dist(v.prem)} for k, v in kind(g).items()} for s, g in c.groupby("symbol")}
    q = c[c.symbol.isin(ROLLED) & c.window & ~c.friday & (c.step.abs() >= MIN_STEP) & c.prem.notna()]
    n, rolls = int(len(q)), int(q.groupby(["symbol", "month"]).ngroups)
    med = float(q.rem.median()) if n else None
    dead = n < MIN_N or rolls < MIN_ROLLS or med < MIN_REM
    rule = {"steps": n, "rolls": rolls, "median_rem_bps": med, "median_share_in_price": float(q.share.median()) if n else None,
            "median_abs_step": float(q.step.abs().median()) if n else None, "rem": dist(q.rem), "share": dist(q.share),
            "same_sign_as_step": float((np.sign(q.prem) == np.sign(q.step)).mean()) if n else None,
            "by_name": {s: {"steps": int(len(g)), "median_abs_step": float(g.step.abs().median()), "median_rem": float(g.rem.median()), "median_share": float(g.share.median()),
                            "dv_pre_musd_p50": float(g.dv_pre.median() / 1e6), "dv_maint_musd_p50": float(g.dv_maint.median() / 1e6)} for s, g in q.groupby("symbol")},
            "by_mode": {k: {"steps": int(len(g)), "median_rem": float(g.rem.median()), "median_share": float(g.share.median())} for k, g in q.groupby("mode")},
            "by_phase": {int(k): {"steps": int(len(g)), "median_abs_step": float(g.step.abs().median()), "median_rem": float(g.rem.median())} for k, g in q.groupby("phase")},
            "verdict": "DEAD" if dead else "NOT DEAD"}
    w = c[c.window & c.symbol.isin(ROLLED + APART)]
    listing = {f"{s} {m:02d}": [{"day": str(r.day), "phase": int(r.phase), "fri": bool(r.friday), "step": round(float(r.step), 1), "prem": round(float(r.prem), 1)} for r in g.itertuples()]
               for (s, m), g in w.groupby(["symbol", "month"])}
    off = c[~c.window & ~c.friday & (c.step.abs() >= MIN_STEP)]
    res = {"days_planned": int(len(pl)), "window_days": int(pl.window.sum()), "rows": int(len(c)), "rows_without_a_number": int(c.step.isna().sum() + c.prem.isna().sum()),
           "table": table, "rule": rule, "rolls_listed": listing,
           "steps_ge_30_outside_a_window_mon_thu": {s: [(str(r.day), round(float(r.step), 1)) for r in g.itertuples()] for s, g in off.groupby("symbol")},
           "funding": {s: {"stamps": int(len(F[s])), "utc_hours": sorted({int(h) for h in F[s].dt.hour}), "odd_seconds": int((F[s].dt.second != 0).sum()),
                           "stamps_inside_a_hold": int(c[c.symbol == s].fund_stamps_in_hold.sum())} for s in NAMES if s in F},
           "last_bar_read": str(perp.open_time.max()), "last_index_bar_read": str(index.open_time.max())}
    js = json.dumps(res, indent=1)
    (OUT / "ej_roll_audit.json").write_text(js)
    print(js)
    for f in ("ej_roll_rows.csv", "ej_roll_audit.json"):
        print(f, hashlib.md5((OUT / f).read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
