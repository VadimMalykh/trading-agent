"""Decision ER (2026-12-28) — a LABEL-FREE count: how many US weeknights and names would R109's rule have on the stock
perpetuals' ordinary weekdays before F6?

Reads the frozen contract-type file's onboard dates and the code's US calendar. NO bar, quote, volume or funding row of any name.

A NIGHT = a US trading day d, Monday … Thursday, with d + 1 a trading day: T0 = d's close 16:00 New York, the open = 09:30 of d + 1.
The last night's exit must close 12 h or more before 2026-09-15 00:00 UTC (R109's margin). A name is a CELL of a night if it was
listed at least `HIST` US trading days before d (the beta's ten weekdays). A night ENTERS with n >= floor cells; positions = 2 * (n // 5).

    docker run --rm -v "$PWD:/workspace/ft2" -w /workspace/ft2 fluxtrader2-analysis:latest python scripts/er_weeknight_count.py
"""
from __future__ import annotations

import json
import sys
from datetime import date, time, timedelta
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ft2 import tradfi  # noqa: E402

START = date(2026, 1, 28)                       # the first listing day of the 29
END = tradfi.END                                # 2026-09-15 00:00 UTC — nothing at or after it
MARGIN = pd.Timedelta(hours=12)
HIST = 10                                       # US trading days of history a beta needs
OPEN, CLOSE = time(9, 30), time(16, 0)
EXIT_B = time(15, 55)                           # the bar that opens 15:55 closes at 16:00


def nights() -> pd.DataFrame:
    days = [d for d in (START + timedelta(days=i) for i in range((END.date() - START).days + 1))
            if d.weekday() < 5 and d not in tradfi.US_HOLIDAYS]
    rows = []
    for a, b in zip(days, days[1:]):
        if (b - a).days != 1:                   # a weekend or a holiday between: not a night
            continue
        t0, ro = tradfi._utc(a, CLOSE, tradfi.NY), tradfi._utc(b, OPEN, tradfi.NY)
        last = tradfi._utc(b, EXIT_B, tradfi.NY) + pd.Timedelta(minutes=5)      # book (B)'s exit bar closes here
        if last + MARGIN <= END:
            rows.append({"day": a, "t0": t0, "open": ro, "idx": days.index(a)})
    return pd.DataFrame(rows), days


def main() -> None:
    nm = tradfi.names()
    nm = nm[nm.utype == "EQUITY"].reset_index(drop=True)
    assert len(nm) == 29, len(nm)
    N, days = nights()
    first_idx = {r.symbol: next(i for i, d in enumerate(days) if d >= r.onboard.date()) for r in nm.itertuples()}
    out = {"names": len(nm), "nights_all": int(len(N)), "first_night": str(N.day.min()), "last_night": str(N.day.max()), "floors": {}}
    N["n"] = [sum(1 for s, i in first_idx.items() if r.idx - i >= HIST) for r in N.itertuples()]
    N["n_listed"] = [sum(1 for s, i in first_idx.items() if r.idx - i >= 1) for r in N.itertuples()]
    for floor in (10, 5):
        e = N[N.n >= floor].copy()
        e["pos"] = 2 * (e.n // 5)
        e["month"] = [d.strftime("%Y-%m") for d in e.day]
        cum = e.pos.cumsum()
        half = e.day[(cum >= cum.iloc[-1] / 2).values].iloc[0]
        out["floors"][floor] = {
            "nights": int(len(e)), "cells": int(e.n.sum()), "positions": int(e.pos.sum()),
            "first": str(e.day.min()), "last": str(e.day.max()),
            "n_min_median_max": [int(e.n.min()), float(e.n.median()), int(e.n.max())],
            "by_month": {m: {"nights": int(len(g)), "positions": int(g.pos.sum()), "n_median": float(g.n.median())} for m, g in e.groupby("month")},
            "half_of_positions_reached_on": str(half),
        }
        for split in (date(2026, 7, 1), date(2026, 7, 13), date(2026, 7, 20)):
            a, b = e[e.day < split], e[e.day >= split]
            out["floors"][floor][f"split_{split}"] = {"E": [int(len(a)), int(a.pos.sum())], "C": [int(len(b)), int(b.pos.sum())]}
    print(json.dumps(out, indent=1, default=str))
    Path("output/tradfi").mkdir(parents=True, exist_ok=True)
    Path("output/tradfi/er_weeknight_count.json").write_text(json.dumps(out, indent=1, default=str))


if __name__ == "__main__":
    main()
