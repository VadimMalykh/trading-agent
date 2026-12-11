"""Decision DW (ft2/deepbid.py): the label-free count of fills of an order resting away from the touch — by hand, on planted bars."""
import numpy as np
import pandas as pd

from ft2 import deepbid as db


def frame(vals, cols):
    idx = pd.date_range("2023-06-01 00:05", periods=len(vals), freq="5min", tz="UTC")
    return pd.DataFrame(np.asarray(vals, dtype=float), index=idx, columns=cols)


def test_a_fill_needs_a_strict_trade_through_of_the_price_fixed_from_the_bar_before():
    close = np.array([[100.0], [100.0], [100.0], [100.0]])
    low = np.array([[99.9], [98.0], [97.9], [np.nan]])           # bar 1 touches 98.0 exactly: NOT a fill at 2 %; bar 2 trades through
    high = np.array([[100.1], [100.1], [102.0], [103.0]])        # bar 2 touches 102.0 exactly; bar 3 trades through
    mem = np.ones_like(close, dtype=bool)
    buy = db.candidates(close, low, high, mem, 0.02, "buy")
    sell = db.candidates(close, low, high, mem, 0.02, "sell")
    assert buy[:, 0].tolist() == [False, False, True, False]      # bar 0 has no bar before it; bar 3 has no low
    assert sell[:, 0].tolist() == [False, False, False, True]


def test_no_order_without_the_bar_before_or_outside_the_block():
    close = np.array([[100.0, 100.0], [np.nan, 100.0], [100.0, 100.0], [100.0, 100.0]])
    low = np.full((4, 2), 90.0)
    high = np.full((4, 2), 100.0)
    mem = np.array([[True, True], [True, True], [True, False], [True, True]])
    c = db.candidates(close, low, high, mem, 0.02, "buy")
    assert c[:, 0].tolist() == [False, True, False, True]         # bar 2: the bar before has no close
    assert c[:, 1].tolist() == [False, True, False, True]         # bar 2: not a member


def test_one_position_a_name_blocks_the_bar_after_a_fill_only():
    cand = np.array([[True], [True], [True], [False], [True], [True]])
    assert db.one_a_name(cand, hold=1)[:, 0].tolist() == [True, False, True, False, True, False]
    assert db.one_a_name(cand, hold=2)[:, 0].tolist() == [True, False, False, False, True, False]


def test_the_count_table_on_a_planted_flush():
    cols = ["AUSDT", "BUSDT", "CUSDT"]
    n = 288 * 3
    close = frame(np.full((n, 3), 100.0), cols)
    low, high = close - 0.1, close + 0.1
    low.iloc[10, 0] = 96.9                                        # A: one wick of 3.1 % on day 1
    low.iloc[300, :] = 94.0                                       # day 2: all three flush 6 % in one bar
    low.iloc[301, 1] = 94.0                                       # B again in the bar after: its position is open — not counted
    high.iloc[700, 2] = 101.6                                     # C: a 1.6 % spike on day 3
    mem = pd.DataFrame(True, index=close.index, columns=cols)
    span = (close.index[0] - pd.Timedelta(minutes=5), close.index[-1] + pd.Timedelta(minutes=5))
    r = db.count(close, low, high, mem, levels=(0.015, 0.03, 0.05), span=span)
    t = r["table"]
    assert t["buy_0.030"]["fills"] == 4 and t["buy_0.050"]["fills"] == 3 and t["buy_0.015"]["fills"] == 4
    assert t["buy_0.030"]["days_with_a_fill"] == 2 and t["buy_0.030"]["fills_a_day_max"] == 3
    assert t["buy_0.030"]["names_with_a_fill"] == 3
    assert t["sell_0.015"]["fills"] == 1 and t["sell_0.030"]["fills"] == 0
    assert t["buy_0.030"]["orders"] == 3 * (n - 1)                # every bar but the first, for each name
    assert sum(t["buy_0.030"]["by_utc_hour"]) == 4


def test_orders_stop_so_that_the_exit_bar_closes_inside_the_span():
    cols = ["AUSDT"]
    close = frame(np.full((6, 1), 100.0), cols)
    low, high = close - 5.0, close + 0.1                          # every bar trades 5 % down
    mem = pd.DataFrame(True, index=close.index, columns=cols)
    span = (close.index[0], close.index[4])                       # bars closing after index[0], exit by index[4] → orders in bars 1..3
    r = db.count(close, low, high, mem, levels=(0.02,), span=span)
    assert r["bars"] == 3 and r["table"]["buy_0.020"]["fills"] == 2   # bars 1 and 3 (bar 2 is blocked by bar 1's open position)
