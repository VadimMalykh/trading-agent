"""Decision ET (2026-12-29) — a LABEL-FREE count: how many closures (weekends and holidays) and positions would R109's weekend rule have
on the Korean and Hong Kong stock perpetuals over the part of F6 that has passed and is in R121's own root (bars to 2026-12-22 02:30)?

Reads the frozen contract list's onboard dates (`ft2/r121_contracts_20261222.csv`) and the home holidays a person read for R121's check
(`output/tradfi/r121/e_check.json`'s `holidays`, copied below). NO bar, quote, volume or funding row of any name.

A CLOSURE of a market = the close of a home trading day d to the open of the next trading day d', when a weekend or a holiday lies
between (`tradfi.n_closures`' definition). It counts here if d's close is at or after F6's start (2026-09-17 00:00 UTC) and the exit bar
(the one that opens at the open + 1 h) has closed by 2026-12-22 00:00 UTC. A name is a CELL of a closure if it is not one of R121's
named exclusions, its twin is not a cell, and it was listed at least `HIST` home trading days before d (the beta's ten days). A market's
closure ENTERS with n >= 5 cells (R121's floor); positions = 2 * (n // 5).

    docker run --rm -v "$PWD:/workspace/ft2" -w /workspace/ft2 fluxtrader2-analysis:latest python scripts/et_asia_weekend_count.py
"""
from __future__ import annotations

import json
import sys
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ft2 import tradfi  # noqa: E402

F6_START = pd.Timestamp("2026-09-17", tz="UTC")
STOP = tradfi.SPLIT121                          # 2026-12-22 00:00 UTC: R121's own split; its root holds bars to 02:30 of that day
HIST = 10
# R121's check of 2026-12-23 07:37 UTC (`e_check.json` bf49e1ea…), `holidays`: weekday holidays read from two stocks' own daily bar dates
HOL = {"KR_EQUITY": {date(2026, 6, 3), date(2026, 7, 17), date(2026, 8, 17), date(2026, 9, 24), date(2026, 9, 25), date(2026, 10, 5), date(2026, 10, 9)},
       "HK_EQUITY": {date(2026, 10, 1), date(2026, 10, 19)}}


def closures(utype: str) -> pd.DataFrame:
    code, tz, tc, to = tradfi.MARKETS121[utype]
    days = tradfi._open_days(HOL[utype], date(2026, 7, 1), STOP.date())
    rows = []
    for a, b in zip(days, days[1:]):
        if (b - a).days <= 1:
            continue
        t0, ro = tradfi._utc(a, tc, tz), tradfi._utc(b, to, tz)
        if t0 < F6_START or ro + tradfi.EXIT_A + tradfi.BAR > STOP:
            continue
        kind = "weekend" if (a.weekday() == 4 and (b - a).days == 3) else "holiday"
        rows.append({"utype": utype, "code": code, "day": a, "next": b, "t0": t0, "reopen": ro, "hours": (ro - t0).total_seconds() / 3600, "kind": kind,
                     "hist_from": days[max(days.index(a) - HIST, 0)]})
    return pd.DataFrame(rows)


def main() -> None:
    nm, _ = tradfi.n_names()
    nm = nm[nm.utype.isin(tradfi.GATE121)]
    out_rows = []
    for ut in tradfi.GATE121:
        cl = closures(ut)
        names = nm[nm.utype == ut]
        for c in cl.itertuples():
            hist_from = pd.Timestamp(c.hist_from, tz="UTC")
            ok = names[(names.out == "") & (names.onboard <= hist_from)]
            cells = set(ok.symbol)
            cells -= {s for s, p in zip(ok.symbol, ok.twin) if p and p in cells}
            n = len(cells)
            out_rows.append({"market": c.code, "day": str(c.day), "next": str(c.next), "kind": c.kind, "hours": round(c.hours, 1), "t0": str(c.t0), "reopen": str(c.reopen),
                             "n": n, "positions": 2 * (n // tradfi.FIFTH) if n >= tradfi.MIN_N121 else 0})
    d = pd.DataFrame(out_rows)
    print(d.to_string(index=False))
    ent = d[d.positions > 0]
    summ = {"written": "label-free: onboard dates and calendars only", "span": [str(F6_START), str(STOP)], "names_in_the_list": {ut: int((nm.utype == ut).sum()) for ut in tradfi.GATE121},
            "closures": int(len(d)), "closures_that_enter": int(len(ent)), "positions": int(ent.positions.sum()),
            "by_market": {m: {"closures": int(len(g)), "enter": int((g.positions > 0).sum()), "positions": int(g.positions.sum()), "n_min_median_max": [int(g.n.min()), float(g.n.median()), int(g.n.max())]}
                          for m, g in d.groupby("market")},
            "by_kind": {k: {"closures": int(len(g)), "enter": int((g.positions > 0).sum()), "positions": int(g.positions.sum())} for k, g in d.groupby("kind")},
            "utc_dates_of_the_reopening_that_enter": int(ent.reopen.str[:10].nunique()), "calendar_weekends_that_enter": int(ent[ent.kind == "weekend"].day.nunique()),
            "positions_a_reopening_date_mean": round(float(ent.positions.sum() / max(ent.reopen.str[:10].nunique(), 1)), 2), "rows": out_rows}
    p = tradfi.OUT / "et_asia_weekend_count.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(summ, indent=1))
    print(json.dumps({k: v for k, v in summ.items() if k != "rows"}, indent=1))


if __name__ == "__main__":
    main()
