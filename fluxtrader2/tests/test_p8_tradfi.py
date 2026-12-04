"""Decision DK1's audit (ft2/tradfi.py): the closure calendar and the label-free cells, on planted bars."""
from datetime import date

import numpy as np
import pandas as pd

from ft2 import tradfi as tf


def ts(s):
    return pd.Timestamp(s, tz="UTC")


def test_calendar_clock_change_and_holidays():
    c = tf.closures("EQUITY", date(2026, 3, 1), date(2026, 6, 1)).set_index("saturday")
    assert c.loc[date(2026, 3, 7), "close"] == ts("2026-03-07 01:00") and c.loc[date(2026, 3, 7), "reopen"] == ts("2026-03-09 00:00")   # the clocks change on Sunday 03-08
    assert c.loc[date(2026, 3, 14), "close"] == ts("2026-03-14 00:00") and c.loc[date(2026, 3, 14), "reopen"] == ts("2026-03-16 00:00")
    assert c.loc[date(2026, 4, 4), "close"] == ts("2026-04-03 00:00") and c.loc[date(2026, 4, 4), "holiday"]                             # Good Friday: shut from Thursday 20:00
    assert c.loc[date(2026, 5, 23), "reopen"] == ts("2026-05-26 00:00") and c.loc[date(2026, 5, 23), "holiday"]                          # Memorial Day: shut until Monday 20:00
    assert not c.loc[date(2026, 5, 16), "holiday"]
    m = tf.closures("COMMODITY", date(2026, 1, 1), date(2026, 7, 1)).set_index("saturday")
    assert m.loc[date(2026, 1, 10), "close"] == ts("2026-01-09 22:00") and m.loc[date(2026, 1, 10), "reopen"] == ts("2026-01-11 23:00")
    assert m.loc[date(2026, 6, 6), "close"] == ts("2026-06-05 21:00") and m.loc[date(2026, 6, 6), "reopen"] == ts("2026-06-07 22:00")
    k = tf.closures("KR_EQUITY", date(2026, 8, 1), date(2026, 8, 31)).set_index("saturday")
    assert k.loc[date(2026, 8, 8), "close"] == ts("2026-08-07 06:20") and k.loc[date(2026, 8, 8), "reopen"] == ts("2026-08-10 00:00")
    assert k.loc[date(2026, 8, 15), "reopen"] == ts("2026-08-18 00:00") and k.loc[date(2026, 8, 15), "holiday"]                          # Monday 08-17 a holiday
    assert len(tf.closures("EQUITY", date(2026, 6, 1), date(2026, 6, 30))) == 4


def test_plan_modes_and_bounds():
    nm = pd.DataFrame({"symbol": ["AAA", "GLD"], "utype": ["EQUITY", "COMMODITY"], "onboard": [ts("2026-05-01 14:00"), ts("2026-05-07 23:00")]})
    p = tf.cells_plan(nm, end=ts("2026-06-01"))
    a = p[p.symbol == "AAA"].set_index("saturday")
    assert list(a.index) == [date(2026, 5, 9), date(2026, 5, 16), date(2026, 5, 23)]        # 05-02: under a day after onboarding; 05-30: reopening + 12 h is past the end
    assert a.loc[date(2026, 5, 9), "mode"] == "fixed" and a.loc[date(2026, 5, 16), "mode"] == "orderbook"   # the closure of 05-16 starts at 00:00 that day
    g = p[p.symbol == "GLD"].set_index("saturday")
    assert date(2026, 5, 9) not in g.index                                                  # onboarded less than a day before Friday 21:00
    assert (g["mode"] == "orderbook").all()


def _bars(sym, t0, t1, p0, p1, after):
    idx = pd.date_range(t0 - pd.Timedelta(hours=3), t1 + pd.Timedelta(hours=6), freq="5min", tz="UTC")
    px = np.where(idx < t0, p0, np.where(idx < t1, p1, after))
    return pd.DataFrame({"symbol": sym, "open_time": idx, "close": px, "quote_volume": 1000.0})


def test_cells_stop_at_t1_and_own_part():
    nm = pd.DataFrame({"symbol": list("ABCDE"), "utype": "EQUITY", "onboard": ts("2026-06-01")})
    plan = tf.cells_plan(nm, end=ts("2026-06-16"))
    plan = plan[plan.saturday == date(2026, 6, 13)]
    t0, t1 = plan.close.iloc[0], plan.reopen.iloc[0] - tf.LEAD
    ends = {"A": 101.0, "B": 100.0, "C": 100.0, "D": 100.0, "E": 99.0}
    perp = pd.concat([_bars(s, t0, t1, 100.0, e, after=500.0) for s, e in ends.items()])    # the price after T1 is absurd on purpose
    index = perp[["symbol", "open_time", "close"]].copy()
    index["close"] = 100.0                                                                  # a fixed index
    c = tf.cells(plan, perp, index)
    c["own"] = tf.own(c)
    c = c.set_index("symbol")
    assert abs(c.loc["A", "move"] - np.log(1.01) * 1e4) < 1e-6 and abs(c.loc["E", "move"] - np.log(0.99) * 1e4) < 1e-6
    assert c.move.abs().max() < 150                                                         # nothing of the bars after T1 came in
    assert (c.index_move.abs() < 1e-9).all() and c.index_still.min() == 1.0
    assert abs(c.loc["A", "gap"] - c.loc["A", "move"]) < 1e-6
    others = np.mean([c.loc[s, "move"] for s in "BCDE"])
    assert abs(c.loc["A", "own"] - (c.loc["A", "move"] - others)) < 1e-9
    bars = int((t1 - t0) / pd.Timedelta(minutes=5))
    assert c.loc["A", "bars"] == bars and c.loc["A", "dollar_vol"] == 1000.0 * bars
    two = c.reset_index().iloc[:3].copy()                                                   # three names: two others only → no own part
    assert tf.own(two).isna().all()
