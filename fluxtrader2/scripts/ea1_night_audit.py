"""Decision EA1's label-free count (2026-12-22): the SPREAD of the Korean pair's weeknight move, known at T1 — nothing after T1.

Run on the work VM from ~/fluxtrader2:  PYTHONPATH=. python scripts/ea1_night_audit.py
Writes output/tradfi/ea1_night_audit.json and ea1_night_cells.parquet (the feature only: no bar that ends after T1 of its night).

Everything below is fixed in this file BEFORE it runs on any bar (committed first):
  names     SAMSUNGUSDT, SKHYNIXUSDT (the KR_EQUITY rows of ft2/f5_contract_types.csv); the outside price EWYUSDT's perpetual.
  nights    a weeknight closure: Seoul trading day d (Mon–Thu) 15:20 → d+1 09:00 Seoul, d and d+1 both trading days; trading days =
            weekdays not in tradfi.KR_HOLIDAYS and not 2026-07-17 (Constitution Day: listed as a public day off, NOT verified against
            the exchange — its eve is dropped as doubtful); d from 2026-06-04, the reopening before 2026-09-14.
  T1        the reopening − tradfi.LEAD (2 h). Every series is cut at T1 before any number of that night is taken.
  m, f      the name's / EWYUSDT's log move T0 → T1 in bps (tradfi._at: the last 5m bar ending at or before each).
  beta      the slope of the name's hourly log return on EWYUSDT's over the hours that END in (T0 − 28 d, T0] and lie outside EWYUSDT's
            own closures (tradfi.closures("EQUITY")); at least 100 paired hours, else no cell; clipped to [−4, 4].
  x         m − beta · f — the night's OWN move, known at T1.
Printed: counts, the spread of m, f, x, |x|'s share beyond 25 / 50 / 75 / 100 / 150 bps, the pair's correlation of x by night, beta's
spread, the dollars traded T0 → T1, the perpetual's distance from its index at T1. No later bar, no return after T1, no position.
"""
import json
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from ft2 import tradfi as T

KR = ["SAMSUNGUSDT", "SKHYNIXUSDT"]
FUND = "EWYUSDT"
EXTRA_HOLIDAYS = {date(2026, 7, 17)}
FIRST, LAST = date(2026, 6, 4), date(2026, 9, 13)
BETA_SPAN, BETA_MIN, CLIP = pd.Timedelta(days=28), 100, 4.0
OUT = Path("output/tradfi")


def nights() -> pd.DataFrame:
    hol = T.KR_HOLIDAYS | EXTRA_HOLIDAYS
    rows, d = [], FIRST
    while d + timedelta(days=1) <= LAST:
        n = d + timedelta(days=1)
        if d.weekday() < 4 and d not in hol and n not in hol:
            t0, ro = T._utc(d, T.time(15, 20), T.SEOUL), T._utc(n, T.time(9), T.SEOUL)
            rows.append({"day": d, "t0": t0, "reopen": ro, "t1": ro - T.LEAD})
        d = n
    return pd.DataFrame(rows)


def spread(v) -> dict:
    v = pd.Series(v).dropna()
    a = v.abs()
    return {"n": int(len(v)), "mean": float(v.mean()), "sd": float(v.std()), "abs_p50": float(a.median()), "abs_p75": float(a.quantile(.75)),
            "abs_p90": float(a.quantile(.9)), "abs_p99": float(a.quantile(.99)), "abs_max": float(a.max())}


def main() -> None:
    plan = nights()
    perp = T._load_perp(KR + [FUND])
    index = pd.read_parquet(T.INDEX)
    index["symbol"] = index.symbol.astype(str)
    index = index[index.symbol.isin(KR) & (index.open_time < T.END)]
    hr = T.hourly(perp)
    cal = T.closures("EQUITY", date(2026, 3, 1), date(2026, 9, 20))
    hr_open = hr[T.open_hours(hr.index, cal)]
    P = {k: g.set_index("open_time").sort_index() for k, g in perp.groupby("symbol")}
    X = {k: g.set_index("open_time").close.sort_index() for k, g in index.groupby("symbol")}
    rows = []
    for r in plan.itertuples():
        fp = P[FUND][P[FUND].index < r.t1]
        f = np.log(T._at(fp.close, r.t1) / T._at(fp.close, r.t0)) * 1e4
        for s in KR:
            p = P[s][P[s].index < r.t1]                                  # the cut: no bar that ends after T1
            m = np.log(T._at(p.close, r.t1) / T._at(p.close, r.t0)) * 1e4
            w = hr_open[(hr_open.index > r.t0 - BETA_SPAN) & (hr_open.index <= r.t0)][[s, FUND]].dropna()
            beta = float(np.clip(np.cov(w[FUND], w[s], bias=True)[0, 1] / w[FUND].var(), -CLIP, CLIP)) if len(w) >= BETA_MIN and w[FUND].var() > 0 else np.nan
            x = X[s][X[s].index < r.t1]
            i1 = T._at(x, r.t1)
            rows.append({"symbol": s, "day": r.day, "t0": r.t0, "t1": r.t1, "m": m, "f": f, "beta": beta, "beta_hours": len(w), "x": m - beta * f,
                         "dollar_vol": float(p.quote_volume[p.index >= r.t0].sum()), "gap_t1": np.log(T._at(p.close, r.t1) / i1) * 1e4})
    c = pd.DataFrame(rows)
    ok = c[c.x.notna()]
    wide = ok.pivot(index="day", columns="symbol", values="x")
    res = {"nights_planned": int(len(plan)), "first_night": str(plan.day.min()), "last_night": str(plan.day.max()),
           "cells_planned": int(len(c)), "cells_with_m": int(c.m.notna().sum()), "cells_with_beta": int(len(ok)), "nights_with_a_cell": int(ok.day.nunique()),
           "m": spread(ok.m), "f": spread(ok.drop_duplicates("day").f), "x": spread(ok.x),
           "x_by_name": {s: spread(g.x) for s, g in ok.groupby("symbol")},
           "share_abs_x_ge": {str(k): float((ok.x.abs() >= k).mean()) for k in (25, 50, 75, 100, 150)},
           "cells_abs_x_ge": {str(k): int((ok.x.abs() >= k).sum()) for k in (25, 50, 75, 100, 150)},
           "nights_abs_x_ge": {str(k): int(ok[ok.x.abs() >= k].day.nunique()) for k in (25, 50, 75, 100, 150)},
           "pair_corr_x": float(wide.corr().iloc[0, 1]) if wide.shape[1] == 2 else None, "pair_corr_m": float(ok.pivot(index="day", columns="symbol", values="m").corr().iloc[0, 1]),
           "pair_same_sign_x": float((np.sign(wide[KR[0]]) == np.sign(wide[KR[1]])).mean()),
           "beta": {s: {"p10": float(g.beta.quantile(.1)), "p50": float(g.beta.median()), "p90": float(g.beta.quantile(.9))} for s, g in ok.groupby("symbol")},
           "dollar_vol_musd": {"p10": float(ok.dollar_vol.quantile(.1) / 1e6), "p50": float(ok.dollar_vol.median() / 1e6)},
           "abs_gap_t1": {"n": int(ok.gap_t1.notna().sum()), "p50": float(ok.gap_t1.abs().median()), "p90": float(ok.gap_t1.abs().quantile(.9))},
           "last_bar_read": str(perp.open_time.max())}
    OUT.mkdir(parents=True, exist_ok=True)
    c.to_parquet(OUT / "ea1_night_cells.parquet", index=False)
    (OUT / "ea1_night_audit.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
