"""R120 (ft2/tradfi.py, `kread`): the Korean pair's weeknights — the calendar, the feature's cut at T1, the rule, the pricing with a real
hedge leg and the permutation, on planted bars."""
from datetime import date

import numpy as np
import pandas as pd
import pytest

from ft2 import tradfi as tf

A, B, F = "AAAUSDT", "BBBUSDT", "FFFUSDT"


def ts(s):
    return pd.Timestamp(s, tz="UTC")


def test_nights_calendar():
    n = tf.knights()
    assert len(n) == 55 and n.day.min() == date(2026, 6, 4) and n.day.max() == date(2026, 9, 10)
    days = set(n.day)
    assert all(d.weekday() < 4 for d in days)                                           # Monday … Thursday evenings only
    assert date(2026, 7, 16) not in days                                                # the eve of 07-17, out by the registration
    assert date(2026, 8, 13) in days and date(2026, 8, 17) not in days and date(2026, 8, 18) in days   # Monday 08-17 a holiday: no night closes on it
    r = n.set_index("day").loc[date(2026, 6, 4)]
    assert r.t0 == ts("2026-06-04 06:20") and r.reopen == ts("2026-06-05 00:00") and r.t1 == ts("2026-06-04 22:00")
    m = tf.knights({date(2026, 6, 10)})
    assert len(m) == 53 and date(2026, 6, 9) not in set(m.day) and date(2026, 6, 10) not in set(m.day)


def planted(fade: float, seed: int = 0, beta=(1.2, 0.8)):
    """5m bars 2026-06-01 → 2026-08-01 for a fund F and two names: each name = beta × the fund's hourly walk + its own hourly noise, and on
    each weeknight an OWN jump placed at 12:00 UTC (inside the night, before T1) of which `fade` comes back in the bar that opens at
    00:00 UTC (Seoul's open)."""
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2026-06-01", "2026-08-01", freq="5min", tz="UTC", inclusive="left")
    hours = idx.floor("h")
    uh = pd.DatetimeIndex(hours.unique())
    fund_h = pd.Series(rng.normal(0, 30e-4, len(uh)), index=uh)
    step = (idx.minute == 0)
    lf = np.cumsum(np.where(step, fund_h.reindex(hours).to_numpy(), 0.0))
    out = {F: lf}
    jumps = {}
    for k, (s, b) in enumerate(zip((A, B), beta)):
        own_h = pd.Series(rng.normal(0, 5e-4, len(uh)), index=uh)
        l = b * lf + np.cumsum(np.where(step, own_h.reindex(hours).to_numpy(), 0.0))
        j = {}
        for n in tf.knights().itertuples():
            if n.reopen >= idx[-1]:
                continue
            x = rng.choice([-1, 1]) * rng.uniform(40e-4, 300e-4)
            l = l + np.where(idx >= n.t0 + pd.Timedelta(hours=5, minutes=40), x, 0.0) - np.where(idx >= n.reopen, fade * x, 0.0)
            j[n.day] = x * 1e4
        out[s], jumps[s] = l, j
    perp = pd.concat([pd.DataFrame({"symbol": s, "open_time": idx, "close": 100 * np.exp(l), "high": 100 * np.exp(l) * 1.0005, "low": 100 * np.exp(l) * 0.9995,
                                    "volume": 1e4, "quote_volume": 1e6}) for s, l in out.items()], ignore_index=True)
    return perp, jumps


def cells_of(perp):
    plan = tf.knights()
    plan = plan[plan.reopen + pd.Timedelta(hours=2) < perp.open_time.max()]
    cal = tf.closures("EQUITY", date(2026, 3, 1), date(2026, 9, 20))
    return tf.kcells(plan, perp, cal, pair=(A, B), fund=F), plan, cal


def test_feature_is_the_own_move_and_is_cut_at_t1():
    perp, jumps = planted(fade=0.5)
    c, plan, cal = cells_of(perp)
    assert len(c) > 40 and c.day.min() > date(2026, 6, 4)                               # the first nights lack 100 paired hours
    for s, b in ((A, 1.2), (B, 0.8)):
        g = c[c.symbol == s]
        assert abs(g.beta.median() - b) < 0.1
        want = g.day.map(jumps[s]).to_numpy()
        assert np.corrcoef(g.x, want)[0, 1] > 0.97 and np.abs(g.x - want).median() < 25
    # a bar after T1 changes the labels and nothing of the feature
    n = plan.iloc[20]
    p2 = perp.copy()
    late = (p2.open_time >= n.t1) & (p2.open_time < n.reopen + pd.Timedelta(hours=2)) & (p2.symbol == A)
    p2.loc[late, "close"] *= 1.03
    c2 = tf.kcells(plan[plan.day == n.day], p2, cal, pair=(A, B), fund=F)
    c1 = c[c.day == n.day].reset_index(drop=True)
    for k in ("m", "f", "beta", "x"):
        assert np.allclose(c1[k], c2[k], atol=1e-12)
    assert abs(c2[c2.symbol == A].r.iloc[0] - c1[c1.symbol == A].r.iloc[0]) < 1e-9     # entry and exit bars both moved 3 %: the label's move is unchanged …
    p3 = perp.copy()
    p3.loc[(p3.open_time == n.reopen + tf.EXIT_A) & (p3.symbol == A), "close"] *= 1.03
    c3 = tf.kcells(plan[plan.day == n.day], p3, cal, pair=(A, B), fund=F)
    assert abs(c3[c3.symbol == A].r.iloc[0] - c1[c1.symbol == A].r.iloc[0] - np.log(1.03) * 1e4) < 1e-6   # … and the exit bar alone moves it
    assert np.allclose(c3.x, c1.x, atol=1e-12)


def test_sides_threshold():
    s = tf.ksides(np.array([-250.0, -100.0, -99.9, 0.0, 99.9, 100.0, 180.0]))
    assert list(s) == [1, 1, 0, 0, 0, -1, -1]
    assert list(tf.ksides(np.array([80.0, -80.0]), 75.0)) == [-1, 1]


def hand_cells():
    return pd.DataFrame({"symbol": [A, A, B], "day": [date(2026, 6, 15), date(2026, 6, 16), date(2026, 6, 15)], "x": [150.0, -120.0, 30.0], "m": [200.0, -100.0, 60.0],
                         "beta": [1.5, 1.0, 0.5], "r": [-60.0, 40.0, 5.0], "rf": [-10.0, 10.0, -10.0], "legs_n": [3.0, 3.0, 3.0], "legs_f": [2.0, 2.0, 2.0],
                         "fund_n": [1.0, 1.0, 1.0], "fund_f": [0.4, 0.4, 0.4], "h": [-45.0, 30.0, 10.0]})


def test_book_arithmetic_both_legs():
    c = hand_cells()
    s = tf.ksides(c.x.to_numpy())
    assert list(s) == [-1, 1, 0]
    k = tf.kbook(c, s)
    # cell 1: SELL, beta 1.5: gross = −(−60 − 1.5·(−10)) = 45; fee 2·5·2.5 = 25; legs 3 + 1.5·2 = 6; funding = −1·(1 − 1.5·0.4) = −0.4 (a short receives the name's, pays the fund's long)
    assert np.allclose(k["gross"], [45.0, 30.0]) and np.allclose(k["fee"], [20.0, 10.0])
    assert np.allclose(k["net"], [45 - 25 - 6 + 0.4, 30 - 20 - 5 - (1 - 0.4)])
    u = tf.kbook(c, s, hedged=False)
    assert np.allclose(u["gross"], [60.0, 40.0]) and np.allclose(u["net"], [60 - 10 - 3 + 1, 40 - 10 - 3 - 1])
    f4 = tf.kbook(c, s, fee=4.0)
    assert np.allclose(f4["net"] - k["net"], [2 * 2.5, 2 * 2.0])


def test_price_rows_and_settlements():
    c = pd.DataFrame({"symbol": [A], "day": [date(2026, 6, 15)], "t1": [ts("2026-06-15 22:00")], "tx": [ts("2026-06-16 01:00")]})
    legs = pd.DataFrame({"symbol": [A, A, F, F], "day": [ts("2026-06-15"), ts("2026-06-16"), ts("2026-06-15"), ts("2026-06-16")], "leg": [1.0, 2.0, 0.5, 0.7]})
    fund = pd.DataFrame({"symbol": [A, A, F], "ts": [ts("2026-06-16 00:00"), ts("2026-06-16 04:00"), ts("2026-06-15 20:00")], "rate": [0.0002, 0.0009, 0.0005]})
    p = tf.kprice(c, legs, fund, fund=F).iloc[0]
    assert p.legs_n == 3.0 and abs(p.legs_f - 1.2) < 1e-12
    assert abs(p.fund_n - 2.0) < 1e-9 and p.nset_n == 1                                 # 00:00 is inside (22:05, 01:05]; 04:00 is not
    assert p.fund_f == 0.0 and p.nset_f == 0                                            # the fund has no settlement in the hold: validity (4) would void
    q = tf.kprice(c, legs[legs.day == ts("2026-06-15")], fund, fund=F).iloc[0]
    assert np.isnan(q.legs_n) and np.isnan(q.legs_f)                                    # a day without a cost row is NaN, never a median


def test_permutation_stays_within_the_name():
    c = pd.DataFrame({"symbol": [A] * 5 + [B] * 5, "x": list(range(1, 6)) + list(range(101, 106))})
    x = tf.kperm(c, np.random.default_rng(1))
    assert sorted(x[:5]) == [1, 2, 3, 4, 5] and sorted(x[5:]) == [101, 102, 103, 104, 105] and list(x) != list(c.x)


def priced(perp):
    c, plan, _ = cells_of(perp)
    c["legs_n"], c["legs_f"], c["fund_n"], c["fund_f"] = 2.0, 2.0, 0.0, 0.0
    return c, sorted(c.day.unique())


def test_planted_fade_clears_and_no_fade_does_not():
    c, order = priced(planted(fade=0.6, seed=3)[0])
    s = tf.kstats(c, order, draws=300)
    assert s["positions"] >= 15 and s["M_gross"] > 60 and s["verdict"] == "CLEARS" and s["p_net"] <= 0.01 and s["mde"] > 0
    assert s["sells"] + s["buys"] == s["positions"]
    c0, order0 = priced(planted(fade=0.0, seed=3)[0])
    s0 = tf.kstats(c0, order0, draws=300)
    assert s0["verdict"] != "CLEARS" and s0["M_net"] < 0 and abs(s0["M_gross"]) < 25
    d = tf.kdescribed(c)
    assert d["thresh_75"]["positions"] >= s["positions"] >= d["thresh_150"]["positions"] and d["rank_corr_x_h_all_cells"] < -0.5
    assert d["fee_4_a_side"]["M_net"] > s["M_net"] and d["every_cell_sold"]["positions"] == len(c)


def test_verdict_lines():
    base = {"M_net": 10.0, "p_net": 0.01, "t_n": 2.5, "half1_gross": 5.0, "half2_gross": 5.0, "p_gross": 0.01}
    assert tf.kverdict(base) == "CLEARS"
    assert tf.kverdict({**base, "t_n": 1.9}) == "NOT DETECTABLE" and tf.kverdict({**base, "half2_gross": -1.0}) == "NOT DETECTABLE"
    assert tf.kverdict({**base, "M_net": -3.0}) == "UNDER THE BAR" and tf.kverdict({**base, "M_net": -3.0, "p_gross": 0.2}) == "NOT DETECTABLE"


def test_read_refuses_without_its_guards(monkeypatch, tmp_path):
    monkeypatch.delenv("FT2_COMMIT", raising=False)
    with pytest.raises(SystemExit, match="FT2_COMMIT"):
        tf.kread()
    monkeypatch.setenv("FT2_COMMIT", "abc")
    draft = tmp_path / "PLAN.md"
    draft.write_text("### R120 — DRAFT 2026-12-22, NOT REGISTERED")
    monkeypatch.setattr(tf, "PLAN_MD", draft)
    with pytest.raises(SystemExit, match="DRAFT is not read"):
        tf.kread()
    draft.write_text("### R120 — REGISTERED 2026-12-22 07:22 UTC")
    monkeypatch.setattr(tf, "R120", tmp_path / "r120")
    monkeypatch.delenv("FT2_R120_HOLIDAYS", raising=False)
    with pytest.raises(SystemExit, match="FT2_R120_HOLIDAYS"):
        tf.kread()
    (tmp_path / "r120").mkdir()
    (tmp_path / "r120" / "read.json").write_text("{}")
    with pytest.raises(SystemExit, match="read once"):
        tf.kread()
