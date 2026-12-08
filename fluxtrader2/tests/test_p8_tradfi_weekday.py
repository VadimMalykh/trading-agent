"""Decision DM2's audit (ft2/tradfi.py, `ft2 tradfi wkaudit`): the weekday distance of the stock perpetuals from the vendors' index, planted."""
from datetime import date

import numpy as np
import pandas as pd

from ft2 import tradfi as tf


def ts(s):
    return pd.Timestamp(s, tz="UTC")


def test_weekday_part_agrees_with_the_closure_calendar_and_shuts_midweek_holidays():
    idx = pd.date_range("2026-02-27", "2026-04-10", freq="5min", tz="UTC", inclusive="left")      # the clock change 03-08, Good Friday 04-03
    part = tf.weekday_part(idx)
    cl = tf.closures("EQUITY", date(2026, 2, 21), date(2026, 4, 11))
    shut = np.zeros(len(idx), bool)
    for r in cl.itertuples():
        shut |= (idx >= r.close) & (idx < r.reopen)
    assert ((part == "") == shut).all()                                                           # no holiday in mid-week in this span
    at = dict(zip(idx, part))
    assert at[ts("2026-03-04 01:00")] == "overnight" and at[ts("2026-03-04 08:55")] == "overnight"        # winter: 04:00 New York = 09:00 UTC
    assert at[ts("2026-03-04 09:00")] == "premarket" and at[ts("2026-03-04 14:25")] == "premarket"
    assert at[ts("2026-03-04 14:30")] == "regular" and at[ts("2026-03-04 20:55")] == "regular"
    assert at[ts("2026-03-04 21:00")] == "afterhours" and at[ts("2026-03-05 00:55")] == "afterhours"
    assert at[ts("2026-03-11 13:30")] == "regular" and at[ts("2026-03-11 13:25")] == "premarket"           # summer time from 03-08
    assert at[ts("2026-04-02 23:55")] == "afterhours" and at[ts("2026-04-03 00:00")] == ""                 # Good Friday: shut from Thursday 20:00 New York
    xm = pd.date_range("2025-12-24 20:00", "2025-12-26 12:00", freq="5min", tz="UTC")                      # Christmas, a Thursday
    px = dict(zip(xm, tf.weekday_part(xm)))
    assert px[ts("2025-12-25 00:55")] == "afterhours" and px[ts("2025-12-25 01:00")] == "" and px[ts("2025-12-26 00:55")] == ""
    assert px[ts("2025-12-26 01:00")] == "overnight"


def _world(over, regular, weekend=500.0):
    """Two names, three weeks of 5m bars: the index 100; the perpetual off it by ±`over` bps overnight, ±`regular` in the regular hours
    (the sign by the hour), 1 bps elsewhere, and by `weekend` bps whenever the market is shut."""
    idx = pd.date_range("2026-06-01", "2026-06-22", freq="5min", tz="UTC", inclusive="left")
    part = tf.weekday_part(idx)
    sign = np.where(idx.hour % 2 == 0, 1.0, -1.0)
    d = np.select([part == "overnight", part == "regular", part == ""], [over * sign, regular * sign, weekend], default=1.0)
    rows, ix = [], []
    for s in ("AAA", "BBB"):
        rows.append(pd.DataFrame({"symbol": s, "open_time": idx, "close": 100.0 * np.exp(d / 1e4), "quote_volume": 1000.0}))
        ix.append(pd.DataFrame({"symbol": s, "open_time": idx, "close": 100.0 + (np.arange(len(idx)) % 2 if s == "AAA" else 0.0) * 1e-6}))
    nm = pd.DataFrame({"symbol": ["AAA", "BBB", "GOLD"], "utype": ["EQUITY", "EQUITY", "COMMODITY"],
                       "onboard": [ts("2026-05-01"), ts("2026-06-08 12:00"), ts("2026-05-01")]})
    return pd.concat(rows), pd.concat(ix), nm


def test_weekday_cells_and_the_rule_on_planted_distances():
    perp, index, nm = _world(over=30.0, regular=2.0)
    c = tf.weekday_cells(perp, index, nm)
    assert set(c.symbol) == {"AAA", "BBB"} and (c.part != "").all()
    assert c.dist.abs().max() < 31                                                 # no bar of a shut market (500 bps there) came in
    assert c[c.symbol == "BBB"].open_time.min() == ts("2026-06-09 12:00")          # a day after onboarding
    a = c[c.symbol == "AAA"]
    assert np.allclose(a[a.part == "overnight"].dist.abs(), 30.0, atol=1e-3) and np.allclose(a[a.part == "regular"].dist.abs(), 2.0, atol=1e-3)
    assert a.still.mean() < 0.01 and c[c.symbol == "BBB"].still.mean() > 0.99      # AAA's index moves every bar, BBB's never
    t = tf.weekday_tables(c)
    assert t["parts"]["overnight"]["dist"]["abs_p90"] == 30.0 and t["parts"]["regular"]["dist"]["abs_p90"] == 2.0
    assert t["parts"]["overnight"]["dist"]["share_over_20"] == 1.0 and t["parts"]["overnight"]["dist"]["share_over_40"] == 0.0
    assert t["parts"]["overnight"]["name_hours_over_20"] == t["parts"]["overnight"]["name_hours"] and t["parts"]["regular"]["name_hours_over_20"] == 0
    assert t["per_name_abs_p90"]["AAA"]["overnight"] == 30.0 and t["rule"]["word"].startswith("A LINE")
    hours = a[a.part == "regular"].open_time.dt.floor("h").nunique()
    assert t["parts"]["regular"]["name_hours"] >= hours and t["parts"]["regular"]["usd_name_hour_median_musd"] == 0.012

    later = perp.copy()                                                            # nothing later than a bar enters its row
    cut = ts("2026-06-10")
    later.loc[later.open_time >= cut, "close"] *= 1.5
    c2 = tf.weekday_cells(later, index, nm)
    k = ["symbol", "open_time"]
    m = c[c.open_time < cut].merge(c2[c2.open_time < cut], on=k, suffixes=("", "_2"))
    assert len(m) == (c.open_time < cut).sum() and np.allclose(m.dist, m.dist_2) and np.allclose(m.dev.fillna(0), m.dev_2.fillna(0))

    perp, index, nm = _world(over=5.0, regular=2.0)
    assert tf.weekday_tables(tf.weekday_cells(perp, index, nm))["rule"]["word"] == "DEAD BY COUNT"


def test_dev_takes_a_standing_premium_out():
    perp, index, nm = _world(over=1.0, regular=1.0, weekend=1.0)
    perp["close"] *= np.exp(25.0 / 1e4)                                            # every bar 25 bps rich, give or take one
    c = tf.weekday_cells(perp, index, nm)
    t = tf.weekday_tables(c)
    assert t["parts"]["regular"]["dist"]["abs_p90"] >= 24.0 and t["parts"]["regular"]["dev"]["abs_p90"] <= 2.1
