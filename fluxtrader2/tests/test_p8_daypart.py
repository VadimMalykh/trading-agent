"""R111 (ft2/daypart.py): the part-of-the-day read — the feature, the rule, the held position's costs, the shuffle and the bar, planted."""
import numpy as np
import pandas as pd
import pytest

from ft2 import daypart as dp


def ts(s):
    return pd.Timestamp(s, tz="UTC")


def world(days=62, names=40, seed=0, drift=60.0):
    """5m closes indexed by the bar's CLOSE time from 2023-04-01: a random walk (10 bps a bar); names 0–7 gain `drift` bps over session
    A and lose half of it in each of B and C, every day; names 8–15 the opposite; the rest are noise."""
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2023-04-01 00:05", periods=days * 288, freq="5min", tz="UTC")
    step = rng.normal(0, 10e-4, (len(idx), names))
    sess = ((idx - pd.Timedelta(minutes=5)).hour // 8).to_numpy()            # the bar that closes at 00:05 belongs to the session before
    sess = np.where((idx.hour * 60 + idx.minute) % 480 == 5, (sess - 1) % 3, sess)
    per_bar = np.where(sess == 0, drift, -drift / 2) * 1e-4 / 96
    step[:, :8] += per_bar[:, None]
    step[:, 8:16] -= per_bar[:, None]
    cols = [f"N{i:02d}USDT" for i in range(names)]
    close = pd.DataFrame(100.0 * np.exp(np.cumsum(step, axis=0)), index=idx, columns=cols)
    mem = pd.DataFrame({"block": "2023-04-01", "symbol": cols})
    return close, mem, [(ts("2023-04-01"), ts("2023-07-01"))]


def test_places_and_the_feature_by_hand():
    u = dp.places(np.array([[3.0, 1.0, 2.0, np.nan], [np.nan, np.nan, np.nan, np.nan]]))
    assert np.allclose(u[0, :3], [2.5 / 3 - 0.5, 0.5 / 3 - 0.5, 1.5 / 3 - 0.5]) and np.isnan(u[0, 3]) and np.isnan(u[1]).all()
    u3 = np.zeros((40, 3, 2))
    u3[:, 0, 0], u3[:, 1:, 0] = 0.4, -0.2                                     # name 0: session A above the others every day
    u3[5:17, 2, 1] = np.nan                                                  # name 1: twelve days without a session C
    x, plain = dp.feature(u3)
    assert np.isnan(x[19]).all() and np.allclose(x[20, :, 0], [0.6, -0.3, -0.3])      # 20 days are needed; x = the session less the other two's mean
    assert np.allclose(plain[30, :, 0], [0.4, -0.2, -0.2])
    assert np.isnan(x[28, :, 1]).all() and np.isfinite(x[37, :, 1]).all()            # 28 days back from 28: 16 whole days; from 37: 20
    u3b = u3.copy()
    u3b[30] = 0.123                                                          # day 30's own sessions never enter day 30's feature
    xb, _ = dp.feature(u3b)
    assert np.allclose(x[30], xb[30], equal_nan=True) and not np.allclose(x[31], xb[31], equal_nan=True)
    xs, _ = dp.feature(u3b, lag=5)
    assert np.allclose(xs[35], x[30], equal_nan=True)                        # the lagged window of day 35 is day 30's window


def test_cells_are_causal_and_the_sessions_sum_to_the_day():
    close, mem, spans = world()
    c = dp.build_cells(close, mem, spans)
    assert c.groupby("q").size().min() >= 30 and c["day"].min() >= ts("2023-04-21")          # twenty whole days before the first cell
    assert (c["t_out"] - c["t_in"] == pd.Timedelta(hours=8)).all() and set(c["t_in"].dt.strftime("%H:%M")) == {"00:05", "08:05", "16:05"}
    d = c.pivot_table(index=["day", "symbol"], columns="s", values="r").dropna()
    day, sym = d.index[777]
    assert abs(d.loc[(day, sym)].sum() - np.log(close.at[day + pd.Timedelta(days=1, minutes=5), sym] / close.at[day + pd.Timedelta(minutes=5), sym])) < 1e-9
    one = c[(c["day"] == ts("2023-05-20")) & (c["s"] == 1)].set_index("symbol")
    later = close.copy()
    later.loc[later.index > one["t_in"].iloc[0]] *= 1.37                                     # every bar after the session's start instant
    c2 = dp.build_cells(later, mem, spans)
    two = c2[(c2["day"] == ts("2023-05-20")) & (c2["s"] == 1)].set_index("symbol")
    assert np.allclose(one["x"], two["x"].reindex(one.index)) and np.allclose(one["x_plain"], two["x_plain"].reindex(one.index))
    late = c[np.isfinite(c["r7"])]
    assert (late["r7"] != late["r"]).all() and len(late) > 0.9 * len(c)                       # the 7-hour move is another move
    nm = mem[mem["symbol"] != "N39USDT"]                                                     # a name outside the block is no cell and no peer
    assert "N39USDT" not in set(dp.build_cells(close, nm, spans)["symbol"])


def test_the_rule_finds_a_planted_habit_and_not_noise():
    close, mem, spans = world()
    c = dp.build_cells(close, mem, spans)
    s = dp.sides(c)
    by = pd.DataFrame({"q": c["q"], "s": s}).groupby("q")["s"]
    assert (by.apply(lambda v: (v > 0).sum()) == 4).all() and (by.apply(lambda v: (v < 0).sum()) == 4).all()      # 40 names: k = 4 a side
    a = c.assign(side=s)
    winners = a["symbol"].isin([f"N{i:02d}USDT" for i in range(8)])
    assert a[(a["s"] == 0) & (a["side"] > 0)]["symbol"].isin([f"N{i:02d}USDT" for i in range(8)]).mean() > 0.9
    assert a[(a["s"] == 1) & winners]["side"].max() <= 0                                     # the session-A names are never bought in B
    none = pd.DataFrame({"symbol": ["N00USDT"], "day": [ts("2023-04-01")], "leg": [0.0]})
    nofund = pd.DataFrame({"symbol": ["N00USDT"], "ts": [ts("2023-04-01")], "rate": [0.0]})
    legs = pd.concat([none.assign(symbol=x) for x in close.columns])
    rec, p = dp.summarize(c, legs, nofund, draws=200, say=lambda _: None)
    assert rec["ic"]["mean"] > 0.1 and rec["ic"]["p"] <= 0.01 and rec["m"]["gross"]["mean"] > 20 and rec["verdict"] == "CLEARS"
    assert (p["fund"] == 0).all() and abs(p["net"].mean() - (p["gross"] - p["fee"]).mean()) < 1e-9
    close0, mem0, _ = world(seed=3, drift=0.0)
    rec0, _ = dp.summarize(dp.build_cells(close0, mem0, spans), legs, nofund, draws=200, say=lambda _: None)
    assert rec0["verdict"] == "NOT DETECTABLE" and abs(rec0["ic"]["t"]) < 3 and 0.02 < rec0["ic"]["p"] < 0.98


def test_a_held_position_pays_once_and_the_funding_has_a_sign():
    t0 = ts("2023-06-01 00:05")
    rows = []
    for q, sym, side, ret in ((0, "AAA", 1, 0.01), (1, "AAA", 1, 0.00), (3, "AAA", 1, 0.02), (0, "BBB", -1, 0.01), (1, "BBB", -1, 0.01), (2, "BBB", 1, 0.00)):
        ti = t0 + pd.Timedelta(hours=8 * q)
        rows.append({"q": q, "s": q % 3, "day": ti.normalize(), "symbol": sym, "side": float(side), "ret": ret, "t_in": ti, "t_out": ti + pd.Timedelta(hours=8)})
    c = pd.DataFrame(rows)
    legs = pd.DataFrame({"symbol": ["AAA", "AAA", "BBB"], "day": [ts("2023-06-01"), ts("2023-06-02"), ts("2023-05-30")], "leg": [3.0, 7.0, 2.0]})
    fund = pd.DataFrame({"symbol": ["AAA", "AAA", "BBB"], "ts": [ts("2023-06-01 00:00"), ts("2023-06-01 08:00:00.003"), ts("2023-06-01 16:00")], "rate": [0.01, 0.0002, 0.0005]})
    p = dp.price(c, legs, fund).set_index(["symbol", "q"])
    assert list(p.loc["AAA", "new"]) == [True, False, True] and list(p.loc["AAA", "last"]) == [False, True, True]     # held 0 → 1; a gap; then alone
    assert list(p.loc["BBB", "new"]) == [True, False, True] and list(p.loc["BBB", "last"]) == [False, True, True]     # the side turns at q = 2
    a0, a1, a3 = p.loc[("AAA", 0)], p.loc[("AAA", 1)], p.loc[("AAA", 3)]
    assert (a0["fee"], a0["leg"]) == (5.0, 3.0) and (a1["fee"], a1["leg"]) == (5.0, 3.0) and (a3["fee"], a3["leg"]) == (10.0, 14.0)   # q = 3 trades twice on 06-02
    assert abs(a0["fund"] - 2.0) < 1e-9 and a1["fund"] == 0.0                                 # the 00:00 settlement is before the entry; 08:00 is inside
    assert abs(a0["net"] - (100.0 - 5.0 - 3.0 - 2.0)) < 1e-9 and abs(a0["net_rt"] - (100.0 - 10.0 - 6.0 - 2.0)) < 1e-9
    b1 = p.loc[("BBB", 1)]
    assert b1["leg_how"] == "earlier" and abs(b1["fund"] - 5.0) < 1e-9 and abs(b1["net"] - (-100.0 - 5.0 - 2.0 + 5.0)) < 1e-9          # a short RECEIVES it
    get = dp.leg_lookup(legs)
    assert get("AAA", ts("2023-06-01 16:05")) == (3.0, "day") and get("AAA", ts("2023-05-20 00:05")) == (3.0, "later") and get("ZZZ", t0)[1] == "none"


def test_the_bar():
    ok = {"t": 2.5, "p": 0.01, "mean": 0.02}
    assert dp.verdict(ok, {"mean": 8.0, "t": 2.1, "p": 0.02}, {"F1": 0.01, "F2": 0.02}, {"F1": 5.0, "F2": 9.0}) == "CLEARS"
    assert dp.verdict(ok, {"mean": 8.0, "t": 2.1, "p": 0.02}, {"F1": 0.01, "F2": 0.02}, {"F1": -1.0, "F2": 9.0}) == "SEEN, UNDER COST"   # a fold's gross negative
    assert dp.verdict(ok, {"mean": -3.0, "t": -1.0, "p": 0.02}, {"F1": 0.01, "F2": 0.02}, {"F1": 5.0, "F2": 9.0}) == "SEEN, UNDER COST"
    assert dp.verdict(ok, {"mean": -3.0, "t": -1.0, "p": 0.02}, {"F1": -0.01, "F2": 0.02}, {"F1": 5.0, "F2": 9.0}) == "NOT DETECTABLE"
    assert dp.verdict({"t": -2.4, "p": 0.99, "mean": -0.02}, {"mean": -9.0, "t": -3.0, "p": 0.99}, {"F1": -0.01, "F2": -0.02}, {"F1": -5.0, "F2": -9.0}) == "THE OPPOSITE SIGN"
    assert dp.verdict({"t": 1.9, "p": 0.01, "mean": 0.02}, {"mean": 1.0, "t": 1.9, "p": 0.01}, {"F1": 0.01, "F2": 0.02}, {"F1": 5.0, "F2": 9.0}) == "NOT DETECTABLE"


def test_read_is_once_and_needs_the_commit(tmp_path, monkeypatch):
    monkeypatch.setattr(dp, "OUT", tmp_path)
    monkeypatch.delenv("FT2_COMMIT", raising=False)
    with pytest.raises(SystemExit, match="FT2_COMMIT"):
        dp.read()
    monkeypatch.setenv("FT2_COMMIT", "abc1234")
    (tmp_path / "read.json").write_text("{}")
    with pytest.raises(SystemExit, match="read once"):
        dp.read()


def test_the_read_end_to_end_on_a_planted_market(tmp_path, monkeypatch, capsys):
    import json
    from ft2 import cost
    close, mem, _ = world(days=75)                                           # 2023-04-01 → 06-14: F1's days from 05-03 are scored
    legs = pd.DataFrame({"symbol": list(close.columns), "day": ts("2023-04-15"), "leg": 4.0})
    fund = pd.DataFrame({"symbol": close.columns[0], "ts": [ts("2023-05-10 08:00")], "rate": [0.0001]})
    wide = pd.DataFrame({"symbol": list(close.columns), "day": ts("2023-04-15"), "spread_src": "proxy_wide_cy1"})
    wide.to_parquet(tmp_path / "wide.parquet")
    monkeypatch.setattr(cost, "DAILY_WIDE", tmp_path / "wide.parquet")
    monkeypatch.setattr(dp, "_load", lambda: (mem, close, legs, fund))
    monkeypatch.setattr(dp, "_twelve_ic", lambda: {"names": 0})
    monkeypatch.setattr(dp, "OUT", tmp_path / "r111")
    monkeypatch.setenv("FT2_COMMIT", "abc1234")
    dp.read()
    out = capsys.readouterr().out
    assert out.index("the MDE, before the IC and M") < out.index("  IC ") < out.index("R111: CLEARS") < out.index("described, no gate")
    rec = json.loads((tmp_path / "r111" / "read.json").read_text())
    assert rec["verdict"] == "CLEARS" and rec["commit"] == "abc1234" and rec["validity"]["1_max_abs"] < 1e-9 and rec["leg_how"] == {"earlier": rec["positions"]}
    d = rec["described"]
    assert set(d) >= {"by_session", "late_entry_7h", "weekend", "weekday", "plain_same_session_mean", "standing_form", "by_cost_row", "krw_market_with", "coinbase_product_without", "the_twelve"}
    assert d["by_session"]["0"]["gross"] > 0 and d["standing_form"]["sessions"] == 0          # no name has 90 + 20 days of history here
    pos = pd.read_parquet(tmp_path / "r111" / "positions.parquet")
    assert abs(pos["net"].mean() - rec["m"]["net"]["mean"]) < 1e-9 and pos["day"].min() >= ts("2023-05-03")
    with pytest.raises(SystemExit, match="read once"):
        dp.read()
