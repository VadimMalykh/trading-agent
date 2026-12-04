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


# ---------------------------------------------------------------------------------------------------------------- R109's read, planted
def test_exit_b_and_sides():
    assert tf.exit_b(ts("2026-06-08 00:00")) == ts("2026-06-08 14:00")            # Sunday 20:00 New York → Monday 10:00
    assert tf.exit_b(ts("2026-09-08 00:00")) == ts("2026-09-08 14:00")            # Labor Day: reopens Monday 20:00 → Tuesday 10:00
    assert tf.exit_b(ts("2026-01-20 01:00")) == ts("2026-01-20 15:00")            # winter, after a holiday Monday
    x = np.array([5.0, -3, 0, 1, 2, 9, -8, 4, 3, -1, 7, 6, 100, -100])
    wk = np.array([1] * 12 + [2] * 2)
    s = tf.sides(x, wk)
    assert list(np.flatnonzero(s == -1)) == [5, 10] and list(np.flatnonzero(s == 1)) == [1, 6]     # 12 names: k = 2; the top two sold, the bottom two bought
    assert (s[12:] == 0).all()                                                    # a weekend of two names has no book


def _walk(rng, idx, sd):
    return np.exp(np.cumsum(rng.normal(0, sd, len(idx))))


def _planted(comeback, seed=3, n=14, weeks=10):
    """n names on 5m bars over `weeks` weekends: each name = beta × a common walk × its own walk on weekdays; over each weekend it gets
    an own jump j_i by T1, and from the entry bar to the exits it gives back `comeback` × j_i."""
    rng = np.random.default_rng(seed)
    start, end = ts("2026-05-18"), ts("2026-08-25")
    idx = pd.date_range(start, end, freq="5min", tz="UTC", inclusive="left")
    common = np.cumsum(rng.normal(0, 4e-4, len(idx)))
    beta = np.linspace(0.5, 3.0, n); beta[-1] = -2.0
    cal = tf.closures("EQUITY", start.date(), end.date())
    cal = cal[(cal.close > start + pd.Timedelta(days=21)) & (cal.reopen + pd.Timedelta(hours=20) < end)].head(weeks)
    logp = np.outer(common, beta) + np.cumsum(rng.normal(0, 5e-5, (len(idx), n)), axis=0)
    jumps = {}
    for c in cal.itertuples():
        t1 = c.reopen - tf.LEAD
        j = rng.normal(0, 0.02, n)
        jumps[c.saturday] = j
        a, b_ = idx.searchsorted(c.close + pd.Timedelta(hours=10)), idx.searchsorted(t1 + pd.Timedelta(minutes=5))   # the jump lands mid-weekend …
        logp[a:] += j
        logp[b_ + 1:] -= comeback * j                                                                                # … and comes back right after the entry bar
    sy = [f"N{i:02d}" for i in range(n)]
    px = np.exp(logp) * 100
    perp = pd.DataFrame({"symbol": np.repeat(sy, len(idx)), "open_time": np.tile(idx, n), "close": px.T.ravel()})
    perp["high"], perp["low"], perp["volume"] = perp.close * 1.0005, perp.close * 0.9995, 50.0
    perp["quote_volume"] = perp.close * perp.volume
    plan = pd.concat([cal.assign(symbol=s, utype="EQUITY", mode="orderbook") for s in sy], ignore_index=True)
    return perp, plan, tf.closures("EQUITY", start.date(), end.date()), beta, jumps


def test_beta_feature_and_no_look_ahead():
    perp, plan, cal, beta, jumps = _planted(0.5)
    c = tf.build_cells(plan, perp, cal)
    assert c.n.eq(14).all() and c.saturday.nunique() >= 5 and len(c) == 14 * c.saturday.nunique()
    b = c.groupby("symbol").beta.mean()
    # the regressor is the OTHERS' mean (whose own beta to the common walk is ≈ 1.3), so a name's slope is its beta over theirs
    for s, bt in zip(sorted(b.index), beta):
        others = (beta.sum() - bt) / 13
        assert abs(b[s] - bt / others) < 0.25, (s, b[s], bt / others)
    assert b["N13"] < -1                                                       # the inverse fund's beta is negative
    # x recovers the planted own jump's ORDER within a weekend
    one = c[c.saturday == c.saturday.min()].sort_values("symbol")
    j = jumps[one.saturday.iloc[0]]
    want = (j - one.beta.to_numpy() * (j.sum() - j) / 13) * 1e4                # the own jump less beta × the others' mean jump
    assert np.corrcoef(one.x, want)[0, 1] > 0.97 and np.abs(one.x - want).mean() < 60
    # nothing after T1 enters the feature or the beta: bars after each weekend's T1 … reopening + 20 h replaced, the feature is unchanged
    p2 = perp.copy()
    for w in plan.drop_duplicates("saturday").itertuples():
        m = (p2.open_time >= w.reopen - tf.LEAD) & (p2.open_time < w.reopen + pd.Timedelta(hours=20))
        p2.loc[m, "close"] *= 1.37
        p2.loc[p2.open_time == w.reopen - tf.LEAD, "close"] *= 1.1 / 1.37      # the entry bar itself moved differently from what follows
    c2 = tf.build_cells(plan, p2, cal)
    first = c.saturday.min()
    assert np.allclose(c[c.saturday == first].x, c2[c2.saturday == first].x) and np.allclose(c[c.saturday == first].beta, c2[c2.saturday == first].beta)
    assert not np.allclose(c[c.saturday == first].hB, c2[c2.saturday == first].hB)


def test_books_planted_comeback_and_null():
    perp, plan, cal, _, _ = _planted(0.5)
    c = tf.build_cells(plan, perp, cal)
    legs = tf.cost_rows(perp)
    fund = pd.DataFrame({"symbol": ["N00"], "ts": [c.t1.iloc[0] + pd.Timedelta(hours=1)], "rate": [0.001]})
    c = tf.price(c, legs, fund)
    assert c.legsA.notna().all() and (c.legsA > 0).all()
    n0 = c[(c.symbol == "N00") & (c.saturday == c.saturday.min())].iloc[0]
    assert abs(n0.fundA - 10.0) < 1e-9 and abs(n0.fundB - 10.0) < 1e-9          # one settlement of 10 bps inside both holds
    order = sorted(c.saturday.unique())
    s = tf.stats(c, "B", order, draws=300)
    assert s["positions"] == c.saturday.nunique() * 2 * 2 and s["M_gross"] > 50 and s["p_gross"] <= 0.01 and s["half1_gross"] > 0 and s["half2_gross"] > 0
    assert s["verdict"] == "CLEARS" and s["mde"] > 0
    k = tf.book(c, "B", tf.sides(c.x.to_numpy(), c.saturday.to_numpy()))
    assert np.allclose(k["fee"], k["gross"] - 10) and (k["net"] < k["fee"]).all()
    perp0, plan0, cal0, _, _ = _planted(0.0, seed=4)
    c0 = tf.price(tf.build_cells(plan0, perp0, cal0), tf.cost_rows(perp0), fund.iloc[:0])
    s0 = tf.stats(c0, "B", sorted(c0.saturday.unique()), draws=300)
    assert s0["verdict"] != "CLEARS" and abs(s0["u_gross"]) < 3


def test_cost_rows_are_costwide_formulas():
    from ft2 import cost
    import json
    perp, _, _, _, _ = _planted(0.0)
    one = perp[perp.symbol == "N03"]
    legs = tf.cost_rows(one)
    day = legs.day.iloc[5]
    x = one[one.open_time.dt.floor("D") == day]
    f = pd.DataFrame({"range_bps": [((x.high - x.low) / x.close).mean() * 1e4], "dollar_vol": [(x.volume * x.close).sum()], "tick_bps": [cost._tick(x)]})
    b = {k: np.asarray(v) for k, v in json.loads(cost.CY1_COEF.read_text())["coef"].items()}
    want = max(cost._pooled_pred(b["spread_cal_bps"], f)[0], f.tick_bps[0]) / 2 + cost._pooled_pred(b["imp_10000"], f)[0]
    assert abs(legs.leg.iloc[5] - want) < 1e-9
