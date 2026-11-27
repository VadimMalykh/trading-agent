"""Decision DC1's label-free count (`ft2/squeeze.py`) on planted timestamps: a name-day's checks are the docstring's, one at a time."""
import numpy as np
import pandas as pd

from ft2 import squeeze as sq


def _bars(sym, a, b, drop=()):
    t = pd.date_range(a, b, freq="5min", inclusive="left", tz="UTC")
    return pd.DataFrame({"symbol": sym, "open_time": t[~t.isin(pd.DatetimeIndex(drop, tz="UTC"))]})


def test_the_name_days_are_the_two_frozen_lists_blocks_inside_f1_and_f2():
    D = sq.name_days()
    assert set(D["list"]) == {"members", "next sixty"} and set(D["fold"]) == {"F1", "F2"}
    assert D["day"].min() == pd.Timestamp("2023-05-03", tz="UTC") and D["day"].max() == pd.Timestamp("2024-08-30", tz="UTC")       # the exit of 08-30 is 08-31 00:05
    days = set(D["day"])
    assert pd.Timestamp("2023-12-30", tz="UTC") in days and not {pd.Timestamp(x, tz="UTC") for x in ("2023-12-31", "2024-01-01", "2024-01-02")} & days and D["day"].nunique() == 242 + 241
    per = D.groupby(["list", "day"]).size()
    assert (per == 60).all() and not D.duplicated(["list", "symbol", "day"]).any() and len(D) == 2 * 60 * D["day"].nunique()
    both = D.groupby(["symbol", "day"]).size()
    assert (both == 1).all()                                                         # a coin is on one list a block
    assert (D.loc[D["fold"] == "F1", "day"] < sq.SPLIT).all() and (D.loc[D["fold"] == "F2", "day"] >= sq.SPLIT).all()


def test_each_check_is_its_own_and_reads_only_what_is_known_at_midnight():
    d = pd.Timestamp("2024-03-10", tz="UTC")
    D = pd.DataFrame({"list": "members", "fold": "F2", "symbol": ["A", "B", "C", "E"], "day": d})
    full = lambda s, **k: _bars(s, "2024-02-01", "2024-03-12", **k)                  # noqa: E731
    bars = pd.concat([full("A"),
                      full("B", drop=["2024-03-11 00:05"]),                         # no exit bar
                      full("C", drop=pd.date_range("2024-03-10 06:00", periods=12, freq="5min")),   # 276 bars on the path
                      _bars("E", "2024-02-25", "2024-03-12")])                      # 14 whole days before: no month
    fund = pd.DataFrame({"symbol": ["A", "B", "C", "E", "E"], "ts": pd.to_datetime(["2024-03-10 00:00", "2024-03-09 16:00", "2024-03-09 00:00", "2024-03-10 00:00:00.004", "2024-03-10 08:00"], utc=True, format="ISO8601")})
    oi = pd.DataFrame({"symbol": ["A", "A", "B", "B", "C", "C"], "ts": pd.to_datetime(["2024-03-10 00:00", "2024-03-09 00:00", "2024-03-09 23:50", "2024-03-08 23:40", "2024-03-10 00:05", "2024-03-09 00:00"], utc=True)})
    E = sq.eligible(D, bars, fund, oi).set_index("symbol")
    assert E.loc["A", list(sq.CHECKS)].all() and E.loc["A", ["outcome", "stop_part", "guard_part"]].all()
    assert E.loc["B", "entry"] and not E.loc["B", "exit"] and not E.loc["B", "outcome"] and not E.loc["B", "guard_part"]
    assert E.loc["B", "funding"] and E.loc["B", "oi_now"] and not E.loc["B", "oi_before"]        # 23:50 is inside the 15 minutes, 23:40 is not
    assert E.loc["C", "outcome"] and not E.loc["C", "path"] and not E.loc["C", "stop_part"]
    assert not E.loc["C", "funding"] and not E.loc["C", "oi_now"] and E.loc["C", "oi_before"]    # a settlement a day old; a row AFTER midnight is not known at it
    assert E.loc["E", "day_before"] and not E.loc["E", "month"] and E.loc["E", "funding"] and not E.loc["E", "guard_part"] and E.loc["E", "stop_part"]   # 00:00:00.004 is the 00:00 settlement
    T = sq.table(E.reset_index())
    r = T[(T["list"] == "both lists") & (T["fold"] == "F1+F2")].iloc[0]
    assert (r["name_days"], r["outcome"], r["stop_part"], r["guard_part"]) == (4, 3, 2, 1)
    assert np.isin(["entry", "exit", "path", "day_before", "month", "funding", "oi_now", "oi_before"], T.columns).all()
