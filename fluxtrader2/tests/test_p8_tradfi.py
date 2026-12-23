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


def _planted(comeback, seed=3, n=14, weeks=10, start="2026-05-18", end="2026-08-25"):
    """n names on 5m bars over `weeks` weekends: each name = beta × a common walk × its own walk on weekdays; over each weekend it gets
    an own jump j_i by T1, and from the entry bar to the exits it gives back `comeback` × j_i."""
    rng = np.random.default_rng(seed)
    start, end = ts(start), ts(end)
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


# ---------------------------------------------------------------------------------------------------------------- R110's session code, planted
import gzip
import hashlib
import json

import pytest

F6ISH = dict(start="2026-08-28", end="2026-12-22", weeks=13)        # weekends 2026-09-19 … 12-12: the clock change, four recorder weekends
REC = date(2026, 11, 21)


def test_f6_names_and_the_26_weekends(tmp_path):
    p = tmp_path / "types.csv"
    p.write_text("symbol,contract_type,underlying_type,onboard_date\nBTCUSDT,PERPETUAL,COIN,1568102400000\nAAAUSDT,TRADIFI_PERPETUAL,EQUITY,1767225600000\n"
                 "GLDUSDT,TRADIFI_PERPETUAL,COMMODITY,1767225600000\nKRXUSDT,TRADIFI_PERPETUAL,KR_EQUITY,1767225600000\nYNGUSDT,TRADIFI_PERPETUAL,EQUITY,1796083200000\n")
    nm = tf.f6_names(p)
    assert list(nm.symbol) == ["AAAUSDT", "YNGUSDT"] and (nm.utype == "EQUITY").all()        # the coins, the commodity and the Korean name are out
    plan = tf.f6_plan(nm)
    a = plan[plan.symbol == "AAAUSDT"]
    assert len(a) == tf.WEEKENDS110 and a.saturday.min() == date(2026, 9, 19) and a.saturday.max() == date(2027, 3, 13)
    assert set(a.saturday[a.holiday]) == tf.HOLIDAY110 and (a["mode"] == "orderbook").all()
    assert int((a.saturday >= tf.RECORDER_FROM).sum()) == 17                                 # the registration's 17 of 26
    assert (a.close >= ts("2026-09-17")).all() and (a.reopen + tf.EXIT_A + tf.BAR <= ts("2027-03-16")).all()
    y = plan[plan.symbol == "YNGUSDT"]                                                       # onboarded 2026-12-01: its first weekend is 12-05
    assert y.saturday.min() == date(2026, 12, 5) and len(y) == 15
    assert len(tf.quote_windows(plan)) == 2 * 17


def _write_quotes(root, rows, members=1):
    """rows: (poll Timestamp, symbol, bid, bid_qty, ask, ask_qty) → the recorder's day files; `members` > 1: a restart's extra gzip members."""
    root.mkdir(parents=True, exist_ok=True)
    by = {}
    for r in sorted(rows, key=lambda r: r[0]):
        by.setdefault(f"{r[0]:%Y%m%d}", []).append(f"{int(r[0].value // 10**6)},{r[1]},{r[2]},{r[3]},{r[4]},{r[5]},{int(r[0].value // 10**6) + 40}\n")
    for day, lines in by.items():
        cut = [len(lines) * i // members for i in range(members + 1)]
        with open(root / f"quotes_{day}.csv.gz", "wb") as f:
            for i in range(members):
                f.write(gzip.compress((("poll_ms,symbol,bid,bid_qty,ask,ask_qty,time_ms\n" if i == 0 else "") + "".join(lines[cut[i]:cut[i + 1]])).encode()))


def test_quote_files_bar_and_mid(tmp_path):
    t = ts("2026-11-22 23:00")
    rows = [(t - pd.Timedelta(seconds=30), "AAA", 99.0, 5, 101.0, 5),                     # before the bar: 100 bps half-spread, not in the median
            (t, "AAA", 99.9, 50, 100.1, 200), (t + pd.Timedelta(seconds=30), "AAA", 99.8, 60, 100.2, 300), (t + pd.Timedelta(seconds=270), "AAA", 99.7, 70, 100.3, 400),
            (t + pd.Timedelta(seconds=60), "AAA", 101.0, 1, 100.0, 1),                    # crossed: dropped
            (t + pd.Timedelta(seconds=90), "ZZZ", 50.0, 1, 50.1, 1),                      # another name
            (t + pd.Timedelta(minutes=5), "AAA", 90.0, 1, 110.0, 1),                      # the next bar
            (t + pd.Timedelta(hours=1, minutes=10), "AAA", 95.0, 1, 105.0, 1),            # the next UTC day, inside the window
            (t + pd.Timedelta(hours=5), "AAA", 1.0, 1, 2.0, 1)]                           # outside every window
    _write_quotes(tmp_path, rows, members=3)
    Q, info = tf.load_quotes(["AAA", "BBB"], [(t - pd.Timedelta(minutes=30), t + pd.Timedelta(hours=2)), (ts("2026-11-25 14:00"), ts("2026-11-25 14:05"))], root=tmp_path)
    assert set(Q) == {"AAA"} and info["day_files"] == 2 and info["missing_files"] == ["quotes_20261125.csv.gz"] and info["rows"] == 6 and not info["broken_files"]
    b = tf.quote_bar(Q, "AAA", t)
    assert b["n"] == 3 and abs(b["half"] - 20.0) < 1e-9                                   # the median of 10, 20, 30 bps
    assert abs(b["bid_usd"] - 99.8 * 60) < 1e-9 and abs(b["ask_usd"] - 100.2 * 300) < 1e-9
    assert tf.quote_bar(Q, "AAA", t + pd.Timedelta(minutes=10)) is None and tf.quote_bar(Q, "BBB", t) is None
    assert tf.quote_mid(Q, "AAA", t + pd.Timedelta(seconds=29)) == 100.0 and tf.quote_mid(Q, "AAA", t + pd.Timedelta(minutes=30)) == 100.0     # the last quote stands
    assert np.isnan(tf.quote_mid(Q, "AAA", t - pd.Timedelta(hours=1))) and np.isnan(tf.quote_mid(Q, "BBB", t))
    assert np.isnan(tf.quote_mid(Q, "AAA", t + pd.Timedelta(days=7), since=t + pd.Timedelta(days=6)))            # last weekend's quote is not this weekend's
    (tmp_path / "quotes_20261122.csv.gz").write_bytes((tmp_path / "quotes_20261122.csv.gz").read_bytes()[:-7])      # a member cut short by a crash
    _, info = tf.load_quotes(["AAA"], [(t - pd.Timedelta(minutes=30), t + pd.Timedelta(minutes=50))], root=tmp_path)
    assert len(info["broken_files"]) == 1


def _quote_rows(perp, plan, half_bps, qty=10.0, recorder_from=REC):
    """30-second quotes of every name over each recorder weekend's windows: mid = the close of the last 5m bar that has closed."""
    P = {k: g.set_index("open_time").close for k, g in perp.groupby("symbol")}
    rows = []
    for a, b in tf.quote_windows(plan, recorder_from):
        polls = pd.date_range(a, b, freq="30s", inclusive="left")
        for s, p in P.items():
            mid = p.reindex(polls - pd.Timedelta(minutes=5), method="ffill").to_numpy()
            rows += [(t, s, m * (1 - half_bps / 1e4), qty, m * (1 + half_bps / 1e4), qty) for t, m in zip(polls, mid) if np.isfinite(m)]
    return rows


def test_price110_is_r109s_without_quotes_and_the_recorders_with(tmp_path):
    perp, plan, cal, _, _ = _planted(0.5, **F6ISH)
    legs = tf.cost_rows(perp)
    fund = pd.DataFrame({"symbol": ["N00"], "ts": [ts("2026-11-23 00:00")], "rate": [0.001]})
    old = tf.price(tf.build_cells(plan, perp, cal), legs, fund)                            # R109's path, as read
    ko = tf.book(old, "A", tf.sides(old.x.to_numpy(), old.saturday.to_numpy()))
    c0 = tf.cells110(plan, perp, cal, legs, fund)                                          # the session's path, no quote
    k0 = tf.book(c0, "A", c0.side.to_numpy())
    assert np.array_equal(k0["gross"], ko["gross"]) and np.allclose(k0["net"], ko["net"], atol=1e-12, rtol=0)        # validity (1)'s premise
    assert np.allclose(c0.legsA, old.legsA, atol=1e-12, rtol=0) and (c0.hedgeA == tf.HEDGE_BPS).all() and (c0.qlegsA == 0).all()
    _write_quotes(tmp_path, _quote_rows(perp, plan, 7.0))
    Q, info = tf.load_quotes(sorted(perp.symbol.unique()), tf.quote_windows(plan, REC), root=tmp_path)
    assert not info["missing_files"]
    c = tf.cells110(plan, perp, cal, legs, fund, Q, REC)
    rec = np.array([s >= REC for s in c.saturday])
    assert rec.any() and (~rec).any()
    assert np.allclose(c.legsA[~rec], c.legsA_proxy[~rec]) and c.half_e[~rec].isna().all()                           # before the recorder: the proxy, the flat hedge
    assert np.allclose(c.half_e[rec], 7.0) and np.allclose(c.half_A[rec], 7.0) and (c.qlegsA[rec] == 2).all()
    imp = legs.set_index(["symbol", "day"])["imp_10000"]
    r = c[rec].iloc[3]
    want = 14.0 + imp[(r.symbol, (r.t1 + tf.BAR).normalize())] + imp[(r.symbol, (r.ta + tf.BAR).normalize())]       # the quoted half-spreads + the proxy's impact
    assert abs(r.legs110A - want) < 1e-9 and abs(r.hedgeA - 2 * abs(r.beta) * 7.0) < 1e-9
    k = tf.book(c, "A", c.side.to_numpy())
    on = c.side.to_numpy() != 0
    assert np.allclose(k["net"], k["fee"] - c.legs110A[on] - c.side[on] * c.fundA[on] - c.hedgeA[on])               # `book` reads the cell's own hedge through the legs
    n0 = c[(c.symbol == "N00") & (c.saturday == date(2026, 11, 21))].iloc[0]
    assert abs(n0.fundA - 10.0) < 1e-9                                                     # the settlement at the reopening lies inside the hold
    # one name's quotes missing in the entry bar: its leg takes the proxy's half-spread, the others' hedge leaves it out
    Q2 = dict(Q); Q2.pop("N05")
    c2 = tf.cells110(plan, perp, cal, legs, fund, Q2, REC)
    m5 = (c2.symbol == "N05") & np.array([s >= REC for s in c2.saturday])
    assert c2.half_e[m5].isna().all() and np.allclose(c2.legs110A[m5], c2.legsA_proxy[m5]) and (c2.hedgeA[m5] != tf.HEDGE_BPS).all()
    d = tf.described110(c, Q, c0.iloc[: len(c0) // 2], recorder_from=REC)
    assert d["recorder_weekends"]["weekends"] + d["weekends_before_the_recorder"]["weekends"] == c.saturday.nunique()
    assert d["legs"]["priced_from_a_quote"] == d["legs"]["on_recorder_weekends"] and d["legs"]["touch_under_notional_share"] == 1.0      # a touch of ≈ 1,000 USDT
    w = d["where_the_gross_is_made"]
    assert w["positions_with_mids"] == d["recorder_weekends"]["positions"] and abs(w["sum_from_mids"] - w["same_positions_from_the_bars"]) < 0.11
    assert w["before_the_reopening_minute"] > 50 and abs(w["within_a_minute_of_it"]) < 20            # the planted comeback follows the entry bar at once
    assert d["proxy_cost_throughout"]["M_gross"] == d["recorder_weekends"]["M_gross"] or d["proxy_cost_throughout"]["positions"] == int(on.sum())
    assert d["without_the_hedge"]["positions"] == int(on.sum()) and d["book_B_exit"]["positions"] == int(on.sum()) and d["pooled_with_R109"]["positions"] > int(on.sum())


def test_r110_bar_planted():
    assert tf.verdict110({"M_net": 5.0, "t_w": 1.7, "p_net": 0.04, "t_w_gross": 3.0, "p_gross": 0.001}) == "CONFIRMED"
    assert tf.verdict110({"M_net": 5.0, "t_w": 1.6, "p_net": 0.01, "t_w_gross": 3.0, "p_gross": 0.001}) == "NOT CONFIRMED"         # under R110's own t
    assert tf.verdict110({"M_net": 5.0, "t_w": 1.9, "p_net": 0.06, "t_w_gross": 3.0, "p_gross": 0.001}) == "NOT CONFIRMED"
    assert tf.verdict110({"M_net": -2.0, "t_w": -0.3, "p_net": 0.6, "t_w_gross": 2.0, "p_gross": 0.01}) == "UNDER THE COST"
    assert tf.verdict110({"M_net": -2.0, "t_w": -0.3, "p_net": 0.6, "t_w_gross": 1.0, "p_gross": 0.01}) == "NOT CONFIRMED"
    assert tf.verdict110({"M_net": 5.0, "t_w": float("nan"), "p_net": 0.0, "t_w_gross": float("nan"), "p_gross": 0.0}) == "NOT CONFIRMED"   # one weekend has no t
    perp, plan, cal, _, _ = _planted(0.5, **F6ISH)
    legs, none = tf.cost_rows(perp), pd.DataFrame({"symbol": [], "ts": [], "rate": []})
    c = tf.cells110(plan, perp, cal, legs, none)
    order = sorted(c.saturday.unique())
    s = tf.gate110(c, order, draws=200)
    assert s["verdict"] == "CONFIRMED" and s["M_gross"] > 50 and s["t_w_gross"] > s["t_w"] > tf.T110 and "mde" in s
    wide = tf.gate110(c.assign(legsA=c.legsA + 400.0), order, draws=200)                   # the same book under a 2 % spread a leg
    assert wide["verdict"] == "UNDER THE COST" and wide["M_net"] < 0
    perp0, plan0, cal0, _, _ = _planted(0.0, seed=4, **F6ISH)
    c0 = tf.cells110(plan0, perp0, cal0, tf.cost_rows(perp0), none)
    assert tf.gate110(c0, sorted(c0.saturday.unique()), draws=200)["verdict"] == "NOT CONFIRMED"


def test_faq_diff_and_the_persons_word(tmp_path, monkeypatch):
    old = "Price Index\nIn closed hours the index follows the order book.\n\nFees\nThe fee is  5 bps.\n"
    assert tf.faq_diff(old, "Price Index\n\nIn closed hours the index   follows the order book.\nFees\nThe fee is 5 bps.")["changed"] is False     # spaces and blank lines aside
    fee = tf.faq_diff(old, old.replace("5 bps", "4 bps"))
    assert fee["changed"] and fee["changed_lines"] == 2 and fee["watched_lines"] == 0
    idx = tf.faq_diff(old, old.replace("follows the order book", "is fixed"))
    assert idx["changed"] and idx["watched_lines"] == 2 and "» -In closed hours" in idx["diff"]
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("FT2_R110_FAQ", raising=False)
    tf.FAQ_1204.parent.mkdir(parents=True)
    tf.FAQ_1204.write_text(old)
    monkeypatch.setattr(tf, "FAQ_1204_MD5", hashlib.md5(old.encode()).hexdigest()[:8])
    same = tf.faq_check(fetch=lambda: old)
    assert same["changed"] is False and same["cut"] is None and same["basis"] == "the text is 2026-12-04's"
    with pytest.raises(SystemExit) as e:                                                   # a changed text and no word: stopped, exit 3
        tf.faq_check(fetch=lambda: old.replace("follows the order book", "is fixed"))
    assert e.value.code == 3 and "is fixed" in (tf.R110 / "faq_diff.txt").read_text()
    with pytest.raises(SystemExit) as e:                                                   # the fetch fails: stopped as well
        tf.faq_check(fetch=lambda: (_ for _ in ()).throw(OSError("no route")))
    assert e.value.code == 3
    assert tf.faq_check("none", fetch=lambda: old.replace("5 bps", "4 bps"))["cut"] is None
    monkeypatch.setenv("FT2_R110_FAQ", "2027-01-09")
    assert tf.faq_check(fetch=lambda: old.replace("follows the order book", "is fixed"))["cut"] == date(2027, 1, 9)
    monkeypatch.setattr(tf, "FAQ_1204_MD5", "00000000")                                    # the 2026-12-04 file is not the recorded one: no comparison
    monkeypatch.delenv("FT2_R110_FAQ")
    with pytest.raises(SystemExit) as e:
        tf.faq_check(fetch=lambda: old)
    assert e.value.code == 3


def _r109_world(tmp_path, monkeypatch, perp, plan):
    """R109's sample as the session finds it on the work VM, planted: the names, the bars before END, the funding table, `read.json`."""
    nm = pd.DataFrame({"symbol": sorted(perp.symbol.unique()), "utype": "EQUITY", "onboard": ts("2026-05-18")})
    cal = tf.closures("EQUITY", date(2025, 12, 1), tf.END.date())
    full = tf.cells_plan(nm)
    c = tf.price(tf.build_cells(full, perp, cal), tf.cost_rows(perp), pd.DataFrame({"symbol": [], "ts": [], "rate": []}))
    k = tf.book(c, "A", tf.sides(c.x.to_numpy(), c.saturday.to_numpy()))
    monkeypatch.chdir(tmp_path)
    tf.R109.mkdir(parents=True)
    (tf.R109 / "read.json").write_text(json.dumps({"books": {"A": {"M_gross": float(k["gross"].mean()), "M_net": float(k["net"].mean())}}}))
    tf.FUNDING.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"symbol": ["N00"], "ts": [ts("2020-01-01")], "rate": [0.0]}).to_parquet(tf.FUNDING)
    monkeypatch.setattr(tf, "R109_READ_MD5", hashlib.md5((tf.R109 / "read.json").read_bytes()).hexdigest())
    monkeypatch.setattr(tf, "R109_GROSS_A", float(k["gross"].mean()))
    monkeypatch.setattr(tf, "names", lambda: nm)
    monkeypatch.setattr(tf, "_load_perp", lambda symbols: perp[perp.symbol.isin(symbols)].reset_index(drop=True))
    return float(k["gross"].mean())


def test_validity_1_reruns_r109s_sample(tmp_path, monkeypatch):
    perp, plan, _, _, _ = _planted(0.5)
    want = _r109_world(tmp_path, monkeypatch, perp, plan)
    rep, c = tf.r109_rerun()
    assert rep["pass"] and abs(rep["M_gross"] - want) < 1e-9 and abs(rep["M_net"] - rep["M_net_read"]) < 1e-9 and len(c) == rep["cells"]
    bad = perp.copy()
    w = plan.drop_duplicates("saturday").iloc[4]
    bad.loc[(bad.symbol == "N02") & (bad.open_time == w.reopen + tf.EXIT_A), "close"] *= 1.2          # one exit bar is not the one R109 read
    monkeypatch.setattr(tf, "_load_perp", lambda symbols: bad[bad.symbol.isin(symbols)].reset_index(drop=True))
    with pytest.raises(SystemExit, match="validity \\(1\\)"):
        tf.r109_rerun()
    (tf.R109 / "read.json").write_text("{}")                                               # not R109's file
    with pytest.raises(SystemExit, match="R109's read is"):
        tf.r109_rerun()


def test_confirm_refuses_before_the_session(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("FT2_COMMIT", raising=False)
    with pytest.raises(SystemExit, match="FT2_COMMIT"):
        tf.confirm()
    monkeypatch.setenv("FT2_COMMIT", "abc1234")
    if pd.Timestamp.now("UTC") < ts("2027-04-01 10:00"):
        with pytest.raises(SystemExit, match="session runs on or after 2027-04-01"):
            tf.confirm()
    assert not (tmp_path / "data").exists() and not (tmp_path / "output").exists()          # nothing fetched, nothing written


def test_confirm_rehearsal_on_a_planted_session(tmp_path, monkeypatch, capsys):
    """The whole step as the chain runs it, on a planted market: R109's sample (its own planted bars), then a planted F6 — the guards,
    both validity checks, the cells, the gate, the ledger's row, the described rows, and the refusal of a second run."""
    from ft2 import backtest as bt
    from ft2 import f6
    old_perp, old_plan, _, _, _ = _planted(0.5)
    _r109_world(tmp_path, monkeypatch, old_perp, old_plan)                                 # chdir(tmp_path) inside
    perp, plan, _, _, _ = _planted(0.5, seed=7, **F6ISH)
    types = tmp_path / "f6_contract_types.csv"
    onboard = int(ts("2026-08-28").value // 10**6)
    types.write_text("symbol,contract_type,underlying_type,onboard_date\n" + "".join(f"{s},TRADIFI_PERPETUAL,EQUITY,{onboard}\n" for s in sorted(perp.symbol.unique()))
                     + "GLDUSDT,TRADIFI_PERPETUAL,COMMODITY,1\nBTCUSDT,PERPETUAL,COIN,1\n")
    monkeypatch.setattr(f6, "TYPES_CSV", types)
    monkeypatch.setattr(f6, "_after", lambda what: None)
    monkeypatch.setattr(f6, "frozen", lambda: {"f6_contract_types.csv": "planted"})
    monkeypatch.setattr(tf, "f6_fetch", lambda nm, a, b: {"totals": {"ok": len(nm)}, "per_name": {}})
    monkeypatch.setattr(tf, "_load_f6", lambda symbols, end: perp[perp.symbol.isin(symbols)][["symbol", "open_time", "high", "low", "close", "volume", "quote_volume"]])
    monkeypatch.setattr(tf, "_load_f6_funding", lambda symbols, end: _funding8(perp))        # every name's 8-hourly stamps: validity (5) (the AMENDMENT of 2026-12-22) counts them
    monkeypatch.setattr(tf, "DRAWS", 200)
    faq = "Price Index\nIn closed hours the index follows the order book.\n"
    tf.FAQ_1204.parent.mkdir(parents=True)
    tf.FAQ_1204.write_text(faq)
    monkeypatch.setattr(tf, "FAQ_1204_MD5", hashlib.md5(faq.encode()).hexdigest()[:8])
    monkeypatch.setattr(tf, "faq_fetch", lambda: faq)
    _write_quotes(tmp_path / tf.QUOTES, _quote_rows(perp, plan, 6.0, recorder_from=tf.RECORDER_FROM), members=2)
    monkeypatch.setenv("FT2_COMMIT", "abc1234")
    monkeypatch.delenv("FT2_R110_FAQ", raising=False)
    monkeypatch.setattr(bt, "READS", tmp_path / "output/backtest/confirmation_reads.csv")
    with pytest.raises(SystemExit, match="after R106"):                                    # the order: no (R106, F6) row yet
        tf.confirm()
    bt.READS.parent.mkdir(parents=True)
    bt.READS.write_text("read_at,registration,fold,strategy,params\n2027-04-01 12:00 UTC,R106,F6,refit,{}\n")
    assert not (tf.R110 / "read.json").exists()
    tf.confirm()
    out = capsys.readouterr().out
    assert out.index("printed before any bar of theirs is fetched") < out.index("validity (1)") < out.index("validity (2)") < out.index("the MDE, before M") < out.index("R110 READ")
    rec = json.loads((tf.R110 / "read.json").read_text())
    assert rec["verdict"] == "CONFIRMED" and rec["book_A"]["M_gross"] > 50 and rec["validity_1"]["pass"] and rec["validity_2"]["changed"] is False
    assert len(rec["names"]) == 14 and len(rec["weekends"]) == 26 and rec["gate_weekends"] == rec["weekends"]       # the fold's 26; the planted bars fill 14 of them
    assert rec["book_A"]["weekends"] == 14 and rec["quotes"]["missing_files"] and rec["quotes"]["day_files"] == 8   # quote files for four weekends; the later ones: no file
    d = rec["described"]
    assert d["recorder_weekends"]["weekends"] == 5 and d["weekends_before_the_recorder"]["weekends"] == 9
    assert d["legs"]["on_recorder_weekends"] - d["legs"]["priced_from_a_quote"] == 8        # 2026-12-19: bars but no quote file — its four positions' legs take the proxy
    assert d["where_the_gross_is_made"]["positions_with_mids"] == 16
    assert d["legs"]["half_spread_bps_median_quoted"] == 6.0 and d["pooled_with_R109"]["weekends"] > 14 and "described_error" not in rec
    led = pd.read_csv(bt.READS)
    assert list(led.registration) == ["R106", "R110"] and led.fold.iloc[1] == tf.FOLD110 and json.loads(led.params.iloc[1])["verdict"] == "CONFIRMED"
    cells = pd.read_parquet(tf.R110 / "cells.parquet")
    assert len(cells) == 14 * 14 and cells.tb.max() < ts("2027-03-16")
    late = cells[cells.saturday == date(2026, 12, 19)]
    assert late.half_e.isna().all() and np.allclose(late.legsA, late.legsA_proxy) and cells[cells.saturday == date(2026, 12, 12)].half_e.notna().all()
    with pytest.raises(SystemExit, match="is READ"):
        tf.confirm()
    (tf.R110 / "read.json").unlink()                                                       # even without the file the ledger refuses
    with pytest.raises(SystemExit, match="read once"):
        tf.confirm()


def test_confirm_stops_on_a_changed_faq_before_any_fetch(tmp_path, monkeypatch):
    from ft2 import backtest as bt
    from ft2 import f6
    old_perp, old_plan, _, _, _ = _planted(0.5)
    _r109_world(tmp_path, monkeypatch, old_perp, old_plan)
    types = tmp_path / "f6_contract_types.csv"
    types.write_text("symbol,contract_type,underlying_type,onboard_date\nAAAUSDT,TRADIFI_PERPETUAL,EQUITY,1767225600000\n")
    monkeypatch.setattr(f6, "TYPES_CSV", types)
    monkeypatch.setattr(f6, "_after", lambda what: None)
    monkeypatch.setattr(f6, "frozen", lambda: {})
    fetched = []
    monkeypatch.setattr(tf, "f6_fetch", lambda *a: fetched.append(1))
    tf.FAQ_1204.parent.mkdir(parents=True)
    tf.FAQ_1204.write_text("The index follows the order book.\n")
    monkeypatch.setattr(tf, "FAQ_1204_MD5", hashlib.md5(tf.FAQ_1204.read_bytes()).hexdigest()[:8])
    monkeypatch.setattr(tf, "faq_fetch", lambda: "From 2027-01-04 the index is fixed in closed hours.\n")
    monkeypatch.setenv("FT2_COMMIT", "abc1234")
    monkeypatch.delenv("FT2_R110_FAQ", raising=False)
    monkeypatch.setattr(bt, "READS", tmp_path / "reads.csv")
    bt.READS.write_text("read_at,registration,fold,strategy,params\n2027-04-01 12:00 UTC,R106,F6,refit,{}\n")
    with pytest.raises(SystemExit) as e:
        tf.confirm()
    assert e.value.code == 3 and not fetched and not (tf.R110 / "read.json").exists() and len(pd.read_csv(bt.READS)) == 1     # nothing fetched, no row: it can be relaunched


# ---------------------------------------------------------------------------------------------------------------- R110's validity (5): the funding count before M
def _funding8(perp, rate=0.0001):
    idx = pd.date_range(perp.open_time.min().floor("8h"), perp.open_time.max().ceil("8h"), freq="8h")
    return pd.DataFrame({"symbol": np.repeat(sorted(perp.symbol.unique()), len(idx)), "ts": np.tile(idx, perp.symbol.nunique()), "rate": rate})


def _f6_session(tmp_path, monkeypatch, fund_of):
    """The planted session of `test_confirm_rehearsal_on_a_planted_session`, with the funding table the test chooses (perp, plan → frame)."""
    from ft2 import backtest as bt
    from ft2 import f6
    old_perp, old_plan, _, _, _ = _planted(0.5)
    _r109_world(tmp_path, monkeypatch, old_perp, old_plan)                                 # chdir(tmp_path) inside
    perp, plan, _, _, _ = _planted(0.5, seed=7, **F6ISH)
    types = tmp_path / "f6_contract_types.csv"
    onboard = int(ts("2026-08-28").value // 10**6)
    types.write_text("symbol,contract_type,underlying_type,onboard_date\n" + "".join(f"{s},TRADIFI_PERPETUAL,EQUITY,{onboard}\n" for s in sorted(perp.symbol.unique())))
    monkeypatch.setattr(f6, "TYPES_CSV", types)
    monkeypatch.setattr(f6, "_after", lambda what: None)
    monkeypatch.setattr(f6, "frozen", lambda: {"f6_contract_types.csv": "planted"})
    monkeypatch.setattr(tf, "f6_fetch", lambda nm, a, b: {"totals": {"ok": len(nm)}, "per_name": {}})
    monkeypatch.setattr(tf, "_load_f6", lambda symbols, end: perp[perp.symbol.isin(symbols)][["symbol", "open_time", "high", "low", "close", "volume", "quote_volume"]])
    fund = fund_of(perp, plan)
    monkeypatch.setattr(tf, "_load_f6_funding", lambda symbols, end: fund)
    monkeypatch.setattr(tf, "DRAWS", 200)
    faq = "Price Index\nIn closed hours the index follows the order book.\n"
    tf.FAQ_1204.parent.mkdir(parents=True)
    tf.FAQ_1204.write_text(faq)
    monkeypatch.setattr(tf, "FAQ_1204_MD5", hashlib.md5(faq.encode()).hexdigest()[:8])
    monkeypatch.setattr(tf, "faq_fetch", lambda: faq)
    monkeypatch.setenv("FT2_COMMIT", "abc1234")
    monkeypatch.delenv("FT2_R110_FAQ", raising=False)
    monkeypatch.setattr(bt, "READS", tmp_path / "output/backtest/confirmation_reads.csv")
    bt.READS.parent.mkdir(parents=True)
    bt.READS.write_text("read_at,registration,fold,strategy,params\n2027-04-01 12:00 UTC,R106,F6,refit,{}\n")
    return perp, plan, fund, bt


def _exchange(perp, asked, jitter_ms=2, step="8h"):
    """The exchange's `fundingRate` call, planted: the name's stamps from startTime to endTime, at most 1,000 a page."""
    idx = pd.date_range(perp.open_time.min().floor("8h"), perp.open_time.max().ceil("8h"), freq=step)
    ms = np.asarray(idx.asi8 // 10**6) + jitter_ms

    def get(url):
        asked.append(url)
        q = dict(kv.split("=") for kv in url.split("?")[1].split("&"))
        rows = [{"symbol": q["symbol"], "fundingTime": int(t), "fundingRate": "0.00010000", "markPrice": "1"} for t in ms if int(q["startTime"]) <= t <= int(q["endTime"])]
        return json.dumps(rows[:1000]).encode()
    return get


def test_the_funding_call_pages_and_one_row_a_stamp(tmp_path):
    perp, _, _, _, _ = _planted(0.0, **F6ISH)
    asked = []
    a, end = ts("2026-09-17"), ts("2026-12-01")
    tot = tf.f6_fund_call(["N00"], a, end, tmp_path, _exchange(perp, asked, step="1h"))        # 75 days of hourly settlements: two pages
    rows = json.loads((tmp_path / "fundingRest" / "N00-f6.json").read_text())
    assert tot == {"ok": 1, "skip": 0, "err": 0} and len(asked) == 2 and len(rows) == 75 * 24 and len({r["fundingTime"] for r in rows}) == len(rows)
    assert f"endTime={int(end.value // 10**6) - 1}" in asked[0] and max(r["fundingTime"] for r in rows) < int(end.value // 10**6)      # nothing at or after the end
    assert tf.f6_fund_call(["N00"], a, end, tmp_path, _exchange(perp, asked))["skip"] == 1
    assert tf.f6_fund_call(["N01"], a, end, tmp_path, lambda url: (_ for _ in ()).throw(OSError("no route"))) == {"ok": 0, "skip": 0, "err": 1}
    assert not (tmp_path / "fundingRest" / "N01-f6.json").exists()                          # a failed call is never an empty file
    arch = pd.DataFrame({"symbol": "N00", "ts": pd.date_range("2026-09-17", "2026-11-30 23:00", freq="1h", tz="UTC"), "rate": 0.0003})
    hole = arch[~arch.ts.isin([ts("2026-10-05 00:00"), ts("2026-10-05 01:00")])]
    m = tf.f6_fund_merge(hole, ["N00", "N01"], end, tmp_path)
    assert len(m) == len(arch) and m.ts.is_unique and m.ts.max() < end
    got = m.set_index("ts").rate
    assert got[ts("2026-10-05 00:00")] == 0.0001 and got[ts("2026-10-05 01:00")] == 0.0001 and (got.drop([ts("2026-10-05 00:00"), ts("2026-10-05 01:00")]) == 0.0003).all()   # the archive's row stands


def test_a_funding_hole_is_repaired_by_the_call_before_m(tmp_path, monkeypatch, capsys):
    from ft2 import archive
    w = {}

    def fund_of(perp, plan):
        w["reopen"] = plan.drop_duplicates("saturday").iloc[3].reopen
        f = _funding8(perp)
        return f[f.ts != w["reopen"].floor("8h")].reset_index(drop=True)                    # the settlement inside one weekend's hold is in no file
    perp, plan, fund, bt = _f6_session(tmp_path, monkeypatch, fund_of)
    asked = []
    monkeypatch.setattr(archive, "_get", _exchange(perp, asked))
    tf.confirm()
    out = capsys.readouterr().out
    assert out.index("validity (2)") < out.index("validity (5)") < out.index("the exchange's call for") < out.index("the MDE, before M") < out.index("R110 READ")
    rec = json.loads((tf.R110 / "read.json").read_text())
    v5 = rec["validity_5"]
    assert rec["verdict"] == "CONFIRMED" and len(v5["failing_before_the_call"]) == 4 and v5["failing_after_the_call"] == [] and v5["call"]["ok"] == 4 and len(asked) == 4
    cells = pd.read_parquet(tf.R110 / "cells.parquet")
    sat = plan.drop_duplicates("saturday").iloc[3].saturday
    hit = cells[(cells.saturday == sat) & (cells.side != 0)]
    assert len(hit) == 4 and np.allclose(hit.fundA, 1.0)                                    # the settlement is paid, not read as zero
    other = cells[(cells.saturday != sat) & (cells.side != 0)]
    assert np.allclose(other.fundA, 1.0)                                                    # one row a stamp: the call's copies of the archive's rows are not paid twice
    assert list(pd.read_csv(bt.READS).registration) == ["R106", "R110"]


def test_a_funding_hole_that_stays_stops_before_m(tmp_path, monkeypatch, capsys):
    from ft2 import archive

    def fund_of(perp, plan):
        f = _funding8(perp)
        return f[f.ts != ts("2026-12-21 00:00")].reset_index(drop=True)                     # the hole: the weekend of 2026-12-19, every name
    perp, plan, fund, bt = _f6_session(tmp_path, monkeypatch, fund_of)
    monkeypatch.setattr(archive, "_get", lambda url: (_ for _ in ()).throw(OSError("no route")))
    with pytest.raises(SystemExit) as e:
        tf.confirm()
    out = capsys.readouterr().out
    assert e.value.code == 3 and "STOPPED before M" in out and "the MDE, before M" not in out
    assert not (tf.R110 / "read.json").exists() and not (tf.R110 / "cells.parquet").exists() and list(pd.read_csv(bt.READS).registration) == ["R106"]       # nothing is spent
    monkeypatch.setenv("FT2_R110_FAQ", "2026-12-19")                                        # that weekend described only (a person's FAQ word): its hole is counted, the gate is read
    tf.confirm()
    rec = json.loads((tf.R110 / "read.json").read_text())
    v5 = rec["validity_5"]
    assert len(rec["gate_weekends"]) == 13 and rec["verdict"] == "CONFIRMED" and len(v5["failing_after_the_call"]) == 4 and v5["failing_after_the_call_on_gate_weekends"] == []
    assert all(x.endswith("2026-12-19") for x in v5["failing_after_the_call"]) and v5["call"]["err"] == 4


def _exchange_of(frame, asked):
    """The exchange's call answering with a table of its own: the name's stamps from startTime to endTime."""
    def get(url):
        asked.append(url)
        q = dict(kv.split("=") for kv in url.split("?")[1].split("&"))
        k = frame[frame.symbol == q["symbol"]]
        ms = np.asarray(pd.DatetimeIndex(k.ts).asi8 // 10**6) + 2
        return json.dumps([{"symbol": q["symbol"], "fundingTime": int(x), "fundingRate": "0.00010000", "markPrice": "1"} for x in ms if int(q["startTime"]) <= x <= int(q["endTime"])][:1000]).encode()
    return get


def test_a_changed_funding_interval_is_not_a_hole_and_a_failed_first_half_still_stops(tmp_path, monkeypatch, capsys):
    """The amendment of 2026-12-23: on one gate weekend the exchange settles HOURLY up to the grid stamp inside the hold and goes back to
    8 hours — a stamp is "due" an hour later that was never made. The call returns what the frame has: the positions stand, priced
    with the settlements that exist. A weekend whose names have no stamp within an interval before the entry still stops the step."""
    from ft2 import archive
    w = {}

    def fund_of(perp, plan):
        r = plan.drop_duplicates("saturday").iloc[3]
        g = r.reopen.floor("8h")
        f = _funding8(perp)
        extra = pd.date_range(g - pd.Timedelta(hours=7), g - pd.Timedelta(hours=1), freq="1h")
        w.update(sat=r.saturday, a=r.reopen - tf.LEAD + tf.BAR, z=r.reopen + tf.EXIT_A + tf.BAR, g=g)
        return pd.concat([f, pd.DataFrame({"symbol": np.repeat(sorted(perp.symbol.unique()), len(extra)), "ts": np.tile(extra, perp.symbol.nunique()), "rate": 0.0001})],
                         ignore_index=True).sort_values(["symbol", "ts"]).reset_index(drop=True)
    perp, plan, fund, bt = _f6_session(tmp_path, monkeypatch, fund_of)
    idx = pd.DatetimeIndex(fund.ts[fund.symbol == fund.symbol.iloc[0]])
    assert not tf.n_fund_ok(idx, w["a"], w["z"]) and tf.n_fund_first_ok(idx, w["a"])           # the clause as registered calls it a hole
    asked = []
    monkeypatch.setattr(archive, "_get", _exchange_of(fund, asked))
    tf.confirm()
    out = capsys.readouterr().out
    rec = json.loads((tf.R110 / "read.json").read_text())
    v5 = rec["validity_5"]
    assert "STOPPED before M" not in out and rec["verdict"] == "CONFIRMED" and len(v5["failing_before_the_call"]) == 4 and v5["call"]["ok"] == 4
    assert len(v5["standing_an_interval_changed"]) == 4 and all(x.endswith(str(w["sat"])) for x in v5["standing_an_interval_changed"])
    assert v5["failing_after_the_call"] == [] and v5["failing_after_the_call_on_gate_weekends"] == []
    cells = pd.read_parquet(tf.R110 / "cells.parquet")
    hit = cells[(cells.saturday == w["sat"]) & (cells.side != 0)]
    n_in = int(((idx > w["a"]) & (idx <= w["z"])).sum())
    assert len(hit) == 4 and n_in in (1, 2) and np.allclose(hit.fundA, float(n_in))           # the settlements that exist, each once — the call's copies are not paid twice
    assert list(pd.read_csv(bt.READS).registration) == ["R106", "R110"]


def test_a_failed_first_half_still_stops_after_an_answered_call(tmp_path, monkeypatch, capsys):
    from ft2 import archive

    def fund_of(perp, plan):
        r = plan.drop_duplicates("saturday").iloc[3]
        a = r.reopen - tf.LEAD + tf.BAR
        f = _funding8(perp)
        return f[~((f.ts <= a) & (f.ts > a - pd.Timedelta(hours=20)))].reset_index(drop=True)   # no stamp within an interval before the entry — in the file or at the exchange
    perp, plan, fund, bt = _f6_session(tmp_path, monkeypatch, fund_of)
    monkeypatch.setattr(archive, "_get", _exchange_of(fund, []))
    with pytest.raises(SystemExit) as e:
        tf.confirm()
    out = capsys.readouterr().out
    assert e.value.code == 3 and "STOPPED before M" in out and "an interval changed (no stamp the call has is missing): 0" in out
    assert not (tf.R110 / "read.json").exists() and list(pd.read_csv(bt.READS).registration) == ["R106"]
