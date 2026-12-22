"""R122 (ft2/delist.py): a delisted perpetual's last hour against the index it is settled at — the T rule, the feature's cut, the
settlement average, the book and the statistic, on planted bars."""
from datetime import date

import numpy as np
import pandas as pd
import pytest

from ft2 import delist as dl


def ts(s):
    return pd.Timestamp(s, tz="UTC")


def test_settle_and_refusal_times():
    c = [ts("2026-01-21 08:30"), ts("2026-01-21 09:00"), ts("2026-01-22 08:30"), ts("2026-01-22 09:00"), ts("2026-01-15 10:30")]
    assert dl.settle_time(c, ts("2026-01-22 09:05")) == ts("2026-01-22 09:00")          # the last traded bar ends five minutes after T
    assert dl.settle_time(c, ts("2026-01-21 09:00")) == ts("2026-01-21 09:00")
    assert pd.isna(dl.settle_time(c, ts("2026-01-27 03:05"))) and pd.isna(dl.settle_time([], ts("2026-01-21 09:00")))   # traded days past the stated time: out
    assert dl.refusal_time(c, ts("2026-01-22 09:00")) == ts("2026-01-22 08:30")
    assert dl.refusal_time([ts("2026-02-10 08:00"), ts("2026-02-10 09:00")], ts("2026-02-10 09:00")) == ts("2026-02-10 08:00")   # refused from T − 60
    assert dl.refusal_time([ts("2026-02-10 09:00")], ts("2026-02-10 09:00")) == ts("2026-02-10 08:30")                         # none stated: the FAQ's
    two = [ts("2025-12-05 08:30"), ts("2025-12-05 09:00"), ts("2025-12-05 09:30")]                                               # two groups, half an hour apart
    assert dl.refusal_time(two, ts("2025-12-05 09:30")) == ts("2025-12-05 09:00") and dl.refusal_time(two, ts("2025-12-05 09:00")) == ts("2025-12-05 08:30")


def planted(T, gap_bps, index_drift_bps=0.0, squeeze=0.0, sym="AAAUSDT", start=None):
    """5m bars to T: the index flat at 1.0 until T − 55 min, then drifting linearly by index_drift_bps, all of it done by T − 30 min; the perpetual gap_bps away
    from the index throughout, with a last-price `squeeze` (a fraction) added in the final 20 minutes. Flat volume-less bars after T."""
    start = start or T - pd.Timedelta(days=2)
    idx = pd.date_range(start, T + pd.Timedelta(hours=6), freq="5min", inclusive="left")
    live = idx < T
    frac = np.clip((idx - (T - pd.Timedelta(minutes=55))) / pd.Timedelta(minutes=25), 0, 1)
    ix = 1.0 + index_drift_bps * 1e-4 * frac
    ix = np.where(live, ix, ix[live][-1])
    px = ix * (1 + gap_bps * 1e-4) * np.where(live & (idx >= T - pd.Timedelta(minutes=20)), 1 + squeeze, 1.0)
    p = pd.DataFrame({"open": px, "high": px * 1.0002, "low": px * 0.9998, "close": px, "volume": np.where(live, 1000.0, 0.0), "quote_volume": np.where(live, 5e4, 0.0)}, index=idx)
    i = pd.DataFrame({"open": ix, "high": ix, "low": ix, "close": ix}, index=idx)
    p.index.name = i.index.name = "open_time"
    return p, i


def one(T, gap, release_before=pd.Timedelta(days=4), times=None, **kw):
    p, i = planted(T, gap, **kw)
    rows = pd.DataFrame({"symbol": ["AAAUSDT"], "release": [T - release_before], "all_times": [times or f"{T - pd.Timedelta(minutes=30):%Y-%m-%d %H:%M};{T:%Y-%m-%d %H:%M}"]})
    return rows, {"AAAUSDT": p}, {"AAAUSDT": i}


T0 = ts("2026-03-10 09:00")


def test_cell_feature_entry_and_settlement_average():
    rows, C, IX = one(T0, +120.0, index_drift_bps=40.0)
    c = dl.cells(rows, C, IX).iloc[0]
    assert c.why_out == "" and c["T"] == T0 and c.feature_bar == ts("2026-03-10 07:55") and c.entry_bar == ts("2026-03-10 08:00")
    assert abs(c.gap - 120.0) < 1e-6 and abs(c.entry - 1.012) < 1e-9
    # the six bars of [08:30, 09:00): the drift is whole by 08:30 → the average is the index after it
    assert abs(c.S - 1.004) < 1e-12
    IX["AAAUSDT"].loc[T0 - pd.Timedelta(minutes=5), ["open", "high", "low", "close"]] = [1.004, 1.028, 1.004, 1.028]     # one bar of the six moves: (open + high + low + close) / 4, one sixth of it
    assert abs(dl.cells(rows, C, IX).iloc[0].S - (1.004 + (0.024 + 0.024) / 4 / 6)) < 1e-12
    # nothing after the feature bar changes the feature; without labels no label column exists
    C2 = {"AAAUSDT": C["AAAUSDT"].copy()}
    C2["AAAUSDT"].loc[C2["AAAUSDT"].index > c.feature_bar, ["open", "high", "low", "close"]] *= 1.5
    c2 = dl.cells(rows, C2, IX, labels=False).iloc[0]
    assert abs(c2.gap - c.gap) < 1e-12 and "S" not in c2.index and "entry" not in c2.index


def test_rows_out_by_the_registered_lines():
    rows, C, IX = one(T0, 80.0, release_before=pd.Timedelta(minutes=40))
    assert dl.cells(rows, C, IX).iloc[0].why_out == "the notice was not out before the feature bar"
    rows, C, IX = one(T0, 80.0, times="2026-03-10 08:00;2026-03-10 09:00")
    assert dl.cells(rows, C, IX).iloc[0].why_out == "new positions refused before T − 30 min"
    rows, C, IX = one(T0, 80.0, times="2026-03-04 08:30;2026-03-04 09:00")
    assert dl.cells(rows, C, IX).iloc[0].why_out.startswith("no stated time within 10 min")
    rows, C, IX = one(T0, 80.0)
    C["AAAUSDT"].loc[T0 - pd.Timedelta(minutes=60), "volume"] = 0.0
    assert dl.cells(rows, C, IX).iloc[0].why_out == "the feature or the entry bar did not trade"
    rows, C, IX = one(T0, 80.0)
    IX["AAAUSDT"] = IX["AAAUSDT"].drop(T0 - pd.Timedelta(minutes=10))
    assert dl.cells(rows, C, IX).iloc[0].why_out == "an index bar is missing"
    rows, C, IX = one(ts("2026-09-16 09:00"), 80.0)
    assert dl.cells(rows, C, IX).iloc[0].why_out == "from 2026-09-15"


def test_sides_and_book_arithmetic():
    assert list(dl.sides(np.array([120.0, -80.0, 49.9, -49.9, np.nan, 50.0]))) == [-1, 1, 0, 0, 0, -1]
    c = pd.DataFrame({"symbol": ["A", "B", "C"], "date": [date(2026, 1, 1), date(2026, 1, 1), date(2026, 1, 2)], "gap": [100.0, -200.0, 10.0],
                      "entry": [1.01, 0.98, 1.0], "S": [1.0, 1.0, 1.0], "leg": [12.0, 20.0, 5.0], "fund": [30.0, 30.0, 0.0]})
    s = dl.sides(c.gap.to_numpy())
    k = dl.book(c, s)
    g = np.array([-(1 / 1.01 - 1) * 1e4, (1 / 0.98 - 1) * 1e4])
    assert np.allclose(k["gross"], g) and np.allclose(k["fee"], g - 10)
    # the SELL receives the +30 funding (not counted); the BUY pays it
    assert np.allclose(k["net"], [g[0] - 10 - 12, g[1] - 10 - 20 - 30])
    assert np.allclose(dl.book(c, s, all_funding=True)["net"], [g[0] - 10 - 12 + 30, g[1] - 10 - 20 - 30])


def test_price_rows_and_funding_sides():
    c = pd.DataFrame({"symbol": ["A"], "T": [T0]})
    legs = pd.DataFrame({"symbol": ["A"], "day": [ts("2026-03-10")], "leg": [9.0]})
    f = pd.DataFrame({"symbol": ["A", "A", "A"], "ts": [ts("2026-03-10 08:00"), ts("2026-03-10 09:00"), ts("2026-03-10 04:00")], "rate": [0.0010, 0.0002, 0.0001]})
    p = dl.price(c, legs, f).iloc[0]
    assert p.leg == 9.0 and p.nset == 1 and abs(p.fund - 2.0) < 1e-9 and p.fund_before and p.fund_after      # 08:00 is before the entry (08:05); 09:00 = T is inside
    q = dl.price(c, legs.iloc[:0], f[f.ts < ts("2026-03-10 08:30")]).iloc[0]
    assert np.isnan(q.leg) and q.nset == 0 and q.fund_before and not q.fund_after                              # a hole is seen, never read as zero
    # Amendment 1: a dead contract has no stamp after T — the line asks for a fresh stamp before the entry and none due inside the hold
    f4 = pd.DataFrame({"symbol": ["A"] * 3, "ts": [ts("2026-03-10 00:00"), ts("2026-03-10 04:00"), ts("2026-03-10 08:00")], "rate": [0.0001] * 3})
    a = dl.price(c, legs, f4).iloc[0]
    assert a.fund_ok and not a.fund_after and not a.fund_due_at_T and a.nset == 0                             # next due 12:00, after T
    stale = dl.price(c, legs, f4[f4.ts < ts("2026-03-10 08:00")]).iloc[0]
    assert not stale.fund_ok                                                                                   # the 08:00 stamp is missing: 04:00 + 4 h is before the entry
    f1 = pd.DataFrame({"symbol": ["A"] * 3, "ts": [ts("2026-03-10 06:00"), ts("2026-03-10 07:00"), ts("2026-03-10 08:00")], "rate": [0.0001] * 3})
    h = dl.price(c, legs, f1).iloc[0]
    assert h.fund_ok and h.fund_due_at_T                                                                       # hourly: the next is due AT T — named, not a hole inside
    c2 = pd.DataFrame({"symbol": ["A"], "T": [ts("2026-03-10 10:00")]})
    assert not dl.price(c2, legs, f1).iloc[0].fund_ok                                                          # hourly and T = 10:00: the 09:00 stamp is due inside (09:05 entry → no: entry 09:05, last 08:00 is stale)


def many(n=24, gap=150.0, drift_to_perp=0.0, seed=0):
    """n contracts on n/2 dates: alternating above / below their index by `gap` (± noise); the index moves by noise plus
    drift_to_perp × the gap toward the perpetual."""
    rng = np.random.default_rng(seed)
    rows, C, IX = [], {}, {}
    for k in range(n):
        T = ts("2026-01-05 09:00") + pd.Timedelta(days=7 * (k // 2))
        sg = 1 if k % 2 == 0 else -1
        g = sg * gap * rng.uniform(0.7, 1.5)
        p, i = planted(T, g, index_drift_bps=drift_to_perp * g + rng.normal(0, 40), squeeze=0.3 * (sg > 0) * (k % 4 == 0), sym=f"N{k}USDT")
        s = f"N{k}USDT"
        C[s], IX[s] = p, i
        rows.append({"symbol": s, "release": T - pd.Timedelta(days=4), "all_times": f"{T - pd.Timedelta(minutes=30):%Y-%m-%d %H:%M};{T:%Y-%m-%d %H:%M}"})
    rows = pd.DataFrame(rows)
    c = dl.cells(rows, C, IX)
    c["leg"], c["fund"] = 15.0, 0.0
    return rows, C, IX, c


def test_a_paid_gap_clears_and_a_followed_gap_does_not():
    _, _, _, c = many(drift_to_perp=0.0)
    s = dl.stats(c, quiet=True)
    assert s["positions"] == 24 and s["dates"] == 12 and s["sells"] == 12 and s["buys"] == 12
    assert s["verdict"] == "CLEARS" and s["M_gross"] > 100 and s["p"] <= 0.01 and s["mde"] > 0
    _, _, _, c1 = many(drift_to_perp=1.0)                                       # the index walks the whole gap to the perpetual
    s1 = dl.stats(c1, quiet=True)
    assert s1["verdict"] != "CLEARS" and abs(s1["M_gross"]) < 40 and s1["M_net"] < 0
    rows, C, IX, c = many(drift_to_perp=0.5)
    alt = {"entry_ends_T_minus_35": dl.cells(rows, C, IX, feature_end=pd.Timedelta(minutes=40), entry_end=pd.Timedelta(minutes=35)).assign(leg=15.0, fund=0.0)}
    d = dl.described(c, alt)
    assert 0.3 < d["gap_kept"]["share_kept"] < 0.7 and d["gap_kept"]["index_move_for_the_position"] < 0 and d["sells"]["positions"] + d["buys"]["positions"] == 24
    assert d["squeeze_last_price"]["adverse_max"] >= 2900 and d["squeeze_last_price"]["closed_at_5x"] >= 1 and d["squeeze_last_price"]["closed_at_2x_if_last_price_liquidated"] == 0
    assert d["thresh_100"]["positions"] <= 24 <= d["thresh_30"]["positions"] + 0 and d["entry_ends_T_minus_35"]["positions"] > 0
    assert d["one_percent_of_the_hour"]["median_position_usdt"] == 6000                                       # twelve 5m bars of 50,000 → 1 % of 600,000


def test_flip_p_and_verdict_lines():
    assert dl.flip_p(np.array([50.0] * 12)) <= 0.001 and dl.flip_p(np.array([50.0, -50.0] * 6)) > 0.4
    base = {"M_net": 80.0, "t_d": 2.4, "p": 0.01, "half1_gross": 90.0, "half2_gross": 70.0, "t_d_gross": 2.9}
    assert dl.verdict(base) == "CLEARS"
    assert dl.verdict({**base, "t_d": 1.9}) == "NOT DETECTABLE" and dl.verdict({**base, "half1_gross": -1.0}) == "NOT DETECTABLE"
    assert dl.verdict({**base, "M_net": -5.0, "t_d": -0.2}) == "UNDER THE BAR" and dl.verdict({**base, "M_net": -5.0, "t_d": -0.2, "t_d_gross": 1.0}) == "NOT DETECTABLE"


def test_read_refuses_without_its_guards(monkeypatch, tmp_path):
    monkeypatch.delenv("FT2_COMMIT", raising=False)
    with pytest.raises(SystemExit, match="FT2_COMMIT"):
        dl.read()
    monkeypatch.setenv("FT2_COMMIT", "abc")
    plan = tmp_path / "PLAN.md"
    plan.write_text("### R122 — DRAFT 2026-12-22, NOT REGISTERED")
    monkeypatch.setattr(dl, "PLAN_MD", plan)
    with pytest.raises(SystemExit, match="DRAFT is not read"):
        dl.check()
    plan.write_text("### R122 — REGISTERED 2026-12-22 08:27 UTC")
    monkeypatch.setattr(dl, "R122", tmp_path / "r122")
    (tmp_path / "r122").mkdir()
    (tmp_path / "r122" / "read.json").write_text("{}")
    with pytest.raises(SystemExit, match="read once"):
        dl.read()
