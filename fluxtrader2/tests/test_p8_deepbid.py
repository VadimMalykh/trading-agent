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


# ================================================================================================ R116 — the read's own arithmetic
import json

import pytest

from ft2 import backtest as bt


def flat(n, j=1, px=100.0, wiggle=0.01):
    """n bars × j names at `px`, the close alternating by one tick so that the tick is known (0.01)."""
    c = np.full((n, j), px)
    c[::2] += wiggle
    return c


def test_the_tick_is_the_smallest_gap_between_distinct_closes_of_the_bars_before():
    col = np.array([10.00, 10.05, 10.02, np.nan, 10.02, 10.10, 9.0])
    assert db.tick_before(col, 6) == pytest.approx(0.02)          # 10.00, 10.02, 10.05, 10.10 → 0.02; the bar itself (9.0) is not read
    assert db.tick_before(col, 6, bars=2) == pytest.approx(0.08)  # the two bars before: 10.02, 10.10
    assert np.isnan(db.tick_before(np.array([5.0, 5.0, 5.0]), 3)) and np.isnan(db.tick_before(col, 0))
    assert db.tick_before(np.array([100.01, 100.0, 100.01]), 3) == 0.01 and 100.01 - 100.0 != 0.01     # the float noise of the difference is dropped
    assert db.round_to_tick(100.0 * 0.98, db.tick_before(np.array([100.01, 100.0]), 2), "buy") == pytest.approx(98.0, abs=1e-9)   # on the grid: not a tick lower
    assert db.round_to_tick(43251.7 * 0.98, 0.1, "buy") == pytest.approx(42386.6) and db.round_to_tick(43251.7 * 1.02, 0.1, "sell") == pytest.approx(44116.8)
    assert db.round_to_tick(98.0294, 0.01, "buy") == pytest.approx(98.02) and db.round_to_tick(102.0306, 0.01, "sell") == pytest.approx(102.04)
    assert db.round_to_tick(98.02, 0.01, "buy") == pytest.approx(98.02) and db.round_to_tick(102.04, 0.01, "sell") == pytest.approx(102.04)   # on the grid: unmoved


def test_a_touch_of_the_rounded_order_is_not_a_fill():
    c = flat(40, 3)                                               # closes 100.01 / 100.00 alternating: tick 0.01
    c[29] = 100.03                                                # the bar before the order: P = floor(98.0294 / 0.01) × 0.01 = 98.02
    low, high = c - 0.05, c + 0.05
    low[30] = [98.02, 98.025, 98.01]                              # A touches the rounded order; B is above it (under the raw 98.0294 only); C trades through
    m = np.ones_like(c, dtype=bool)
    p = db.positions(c, low, high, m, 0.02, "buy")
    assert p[["j", "b"]].values.tolist() == [[2, 30]] and p["P"].iloc[0] == pytest.approx(98.02) and p["exit_b"].iloc[0] == 31
    assert len(db.positions(c, low, high, m, 0.02, "buy", plain=True)) == 3          # the count's rule (no tick, the raw 98.0294): all three
    high[30] = [102.04, 102.035, 102.05]                          # the mirror: P = ceil(102.0306 / 0.01) × 0.01 = 102.04
    s = db.positions(c, low, high, m, 0.02, "sell")
    assert s[["j", "b"]].values.tolist() == [[2, 30]] and s["P"].iloc[0] == pytest.approx(102.04)


def test_the_plain_rule_is_the_counts_rule_on_random_bars():
    rng = np.random.default_rng(3)
    n, j = 600, 5
    c = 100 * np.exp(np.cumsum(rng.normal(0, 0.012, (n, j)), axis=0))
    c[rng.random((n, j)) < 0.02] = np.nan
    low, high = c * (1 - np.abs(rng.normal(0, 0.012, (n, j)))), c * (1 + np.abs(rng.normal(0, 0.012, (n, j))))
    m = rng.random((n, j)) < 0.9
    for side in ("buy", "sell"):
        want = int(db.one_a_name(db.candidates(c, low, high, m, 0.02, side)).sum())
        assert want > 20 and len(db.positions(c, low, high, m, 0.02, side, plain=True)) == want


def test_the_exit_is_the_next_close_or_the_first_within_three_bars_or_void_and_no_order_rests_meanwhile():
    c = flat(60, 3)
    low, high = c - 0.05, c + 0.05
    low[30:36] = 90.0                                             # every name trades through in bars 30 … 35
    c[31, 1] = np.nan                                             # B: no close at b+1 → the exit is bar 32
    c[31:35, 2] = np.nan                                          # C: no close in b+1 … b+4 → void
    m = np.ones_like(c, dtype=bool)
    p = db.positions(c, low, high, m, 0.02, "buy").sort_values(["j", "b"])
    a, b_, c_ = (p[p["j"] == k] for k in range(3))
    assert a[["b", "exit_b"]].values.tolist() == [[30, 31], [32, 33], [34, 35]]          # A: no order in the bar its position is open
    assert b_[["b", "exit_b", "void"]].values.tolist()[0] == [30, 32, False] and 31 not in set(b_["b"]) and 32 not in set(b_["b"])
    assert b_["b"].tolist()[1] == 33                              # B: bar 32's order needs c[31] — absent; bar 33 is the next
    assert c_[["b", "exit_b", "void"]].values.tolist()[0] == [30, 34, True] and (c_["b"].iloc[1:] > 34).all()


def _costs(leg=3.0, cols=("AUSDT", "BUSDT"), days=("2023-06-01", "2023-06-02")):
    w = pd.DataFrame([{"symbol": s, "day": d, "leg": leg, "leg25": leg / 2} for s in cols for d in days])
    mem = pd.DataFrame({"block": ["2023-05-03"] * len(cols), "symbol": list(cols)})
    return db.Costs(w, mem)


def test_a_planted_bounce_and_a_planted_continuation_priced_by_hand():
    cols = ["AUSDT", "BUSDT"]
    c = flat(40, 2)
    idx = pd.date_range("2023-06-01 00:05", periods=40, freq="5min", tz="UTC")
    low, high = c - 0.05, c + 0.05
    c[29] = 100.0                                                 # P = 98.00 for both
    low[30] = 97.0
    c[30] = 97.5
    c[31] = [99.0, 96.0]                                          # A bounces to 99.0, B continues to 96.0
    m = np.ones_like(c, dtype=bool)
    m[31:] = False                                                # no later order
    fund = {"AUSDT": (pd.DatetimeIndex(["2023-06-01 02:30", "2023-06-01 02:35", "2023-06-01 02:40", "2023-06-01 02:45"], tz="UTC"), np.array([0.01, 0.0002, 0.0003, 0.01]))}
    p = db.price(db.positions(c, low, high, m, 0.02, "buy"), idx, cols, c, _costs(), fund, "buy").set_index("symbol")
    assert idx[30] == pd.Timestamp("2023-06-01 02:35", tz="UTC")  # the fill bar opens 02:30, closes 02:35; the exit bar closes 02:40
    assert p.loc["AUSDT", "gross"] == pytest.approx((99.0 / 98.0 - 1) * 1e4) and p.loc["BUSDT", "gross"] == pytest.approx((96.0 / 98.0 - 1) * 1e4)
    assert p.loc["AUSDT", "fund"] == pytest.approx(5.0)           # settlements in (02:30, 02:40]: 2 + 3 bps; 02:30 itself and 02:45 are outside
    assert p.loc["AUSDT", "net"] == pytest.approx((99.0 / 98.0 - 1) * 1e4 - 2.0 - 5.0 - 2 * 3.0 - 5.0)
    assert p.loc["BUSDT", "net"] == pytest.approx((96.0 / 98.0 - 1) * 1e4 - 2.0 - 5.0 - 2 * 3.0) and p.loc["BUSDT", "net"] < -200
    assert (p["fold"] == "F1").all() and (p["day"] == pd.Timestamp("2023-06-01", tz="UTC")).all()
    high[30] = 103.0                                              # the mirror: a SELL at 102.00, the short earns when the price falls back
    s = db.price(db.positions(c, low, high, m, 0.02, "sell"), idx, cols, c, _costs(), fund, "sell").set_index("symbol")
    assert s.loc["AUSDT", "gross"] == pytest.approx(-(99.0 / 102.0 - 1) * 1e4)
    assert s.loc["AUSDT", "net"] == pytest.approx(-(99.0 / 102.0 - 1) * 1e4 - 13.0 + 5.0)      # a short RECEIVES a positive rate


def test_a_name_day_without_a_cost_row_takes_its_blocks_ninetieth_percentile():
    rows = [{"symbol": "AUSDT", "day": f"2023-06-{d:02d}", "leg": float(d), "leg25": d / 2} for d in range(1, 12)]      # block 1: legs 1 … 11
    rows += [{"symbol": "AUSDT", "day": "2023-07-05", "leg": 50.0, "leg25": 25.0}, {"symbol": "CUSDT", "day": "2023-06-03", "leg": 999.0, "leg25": 1.0}]
    mem = pd.DataFrame({"block": ["2023-06-01", "2023-06-01", "2023-07-01"], "symbol": ["AUSDT", "BUSDT", "AUSDT"]})    # C is no member: its row is not in the percentile
    k = db.Costs(pd.DataFrame(rows), mem)
    t = lambda s: pd.Timestamp(s, tz="UTC")
    assert k.get("AUSDT", t("2023-06-04 13:00")) == (4.0, 2.0, True)
    leg, leg25, own = k.get("BUSDT", t("2023-06-04 13:00"))
    assert leg == pytest.approx(10.0) and leg25 == pytest.approx(5.0) and own is False       # the 90th percentile of 1 … 11
    assert k.get("BUSDT", t("2023-07-09"))[0] == pytest.approx(50.0)                           # the later block's own percentile


def test_the_day_clustered_error_by_hand_and_the_row_without_the_ten_largest_days():
    rng = np.random.default_rng(5)
    days = pd.date_range("2023-06-01", periods=40, freq="D", tz="UTC")
    n = rng.integers(0, 6, 40)
    n[[3, 7, 11, 13, 17, 19, 23, 29, 31, 37]] = 50 + np.arange(10)                             # ten crowded days
    day = np.repeat(days, n)
    x = rng.normal(5, 60, len(day)) + np.where(np.isin(day, days[[3, 7, 11, 13, 17, 19, 23, 29, 31, 37]]), 40.0, 0.0)
    r = db.day_stats(x, day, days)
    S, N = np.array([x[day == d].sum() for d in days]), n.astype(float)
    mean = S.sum() / N.sum()
    e = S - mean * N
    d0 = e - e.mean()
    v = d0 @ d0 / 40 + 2 * 0.5 * (d0[1:] @ d0[:-1]) / 40                                       # Bartlett, one lag
    se = np.sqrt(v / 40) / N.mean()
    assert r["mean"] == pytest.approx(mean) and r["se"] == pytest.approx(se) and r["t"] == pytest.approx(mean / se) and r["days"] == 40
    p = pd.DataFrame({"day": day, "gross": x + 9, "net": x, "void": False, "fold": np.where(day < days[20], "F1", "F2")})
    s = db.side_stats(p, days)
    keep = ~np.isin(day, days[[3, 7, 11, 13, 17, 19, 23, 29, 31, 37]])
    assert s["N_minus10"]["mean"] == pytest.approx(x[keep].mean()) and s["N_minus10"]["days"] == 30 and s["N_minus10"]["n"] == int(keep.sum())
    assert s["N_by_fold"]["F1"] == pytest.approx(x[day < days[20]].mean()) and s["mde"] == pytest.approx(3.08 * s["N"]["se"])
    assert s["G"]["mean"] == pytest.approx(mean + 9)


def _st(n, tn, g, tg, f1=1.0, f2=1.0, n10=1.0):
    return {"N": {"mean": n, "t": tn}, "G": {"mean": g, "t": tg}, "N_by_fold": {"F1": f1, "F2": f2}, "N_minus10": {"mean": n10}}


def test_the_three_words():
    assert db.word(_st(5.0, 2.24, 20, 5)) == "CLEARS"
    assert db.word(_st(4.9, 9.0, 20, 5)) == "UNDER COST"            # under +5 net
    assert db.word(_st(8.0, 2.23, 20, 5)) == "UNDER COST"           # the net's t under 2.24
    assert db.word(_st(8.0, 3.0, 20, 5, f1=-0.1)) == "UNDER COST"   # one fold negative
    assert db.word(_st(8.0, 3.0, 20, 5, n10=-0.1)) == "UNDER COST"  # carried by the ten largest days
    assert db.word(_st(8.0, 3.0, 20, 5, f2=float("nan"))) == "UNDER COST"
    assert db.word(_st(-3.0, -1.0, 9.0, 2.23)) == "NOT SEEN" and db.word(_st(-3.0, -1.0, -1.0, 3.0)) == "NOT SEEN"


def test_the_guard_refuses_a_draft_a_missing_commit_and_a_second_read(tmp_path, monkeypatch):
    plan, reads, out = tmp_path / "PLAN.md", tmp_path / "reads.csv", tmp_path / "r116"
    monkeypatch.setattr(bt, "PLAN", plan), monkeypatch.setattr(bt, "READS", reads), monkeypatch.setattr(db, "OUT_R", out)
    monkeypatch.delenv("FT2_COMMIT", raising=False)
    plan.write_text("### R115 — REGISTERED\n")
    with pytest.raises(SystemExit, match="no '### R116 ' block"):
        db._guard()
    plan.write_text("### R116 — DRAFT 2026-12-11, NOT REGISTERED\n")
    with pytest.raises(SystemExit, match="DRAFT"):
        db._guard()
    plan.write_text('### R116 — REGISTERED 2026-12-11 12:35 UTC on Vadim\'s "Yes, let\'s go with all three as recommended" — the text as drafted\n')
    with pytest.raises(SystemExit, match="FT2_COMMIT"):
        db._guard()
    monkeypatch.setenv("FT2_COMMIT", "abc1234")
    assert db._guard() == "abc1234"
    pd.DataFrame({"read_at": ["x"], "registration": ["R116-sell"], "fold": ["F1+F2"], "strategy": ["s"], "params": ["{}"]}).to_csv(reads, index=False)
    with pytest.raises(SystemExit, match="once"):
        db._guard()
    reads.unlink(), out.mkdir(), (out / "read.json").write_text("{}")
    with pytest.raises(SystemExit, match="once"):
        db._guard()


def test_the_described_rows_run_on_planted_fills_and_change_no_registered_number():
    rng = np.random.default_rng(11)
    cols = [f"N{i}USDT" for i in range(12)]
    n = 288 * 25
    idx = pd.date_range("2023-06-01 00:05", periods=n, freq="5min", tz="UTC")
    c = np.round(100 * np.exp(np.cumsum(rng.normal(0, 0.004, (n, 12)), axis=0)), 2)
    low, high = c * (1 - np.abs(rng.normal(0, 0.012, (n, 12)))), c * (1 + np.abs(rng.normal(0, 0.012, (n, 12))))
    m = np.ones_like(c, dtype=bool)
    m[0] = m[-14:] = False
    days = pd.DatetimeIndex(sorted(set((idx[1:] - db.FIVE).normalize())))
    costs = _costs(cols=cols, days=[str(d.date()) for d in days])
    P = {s: db.price(db.positions(c, low, high, m, 0.02, s), idx, cols, c, costs, {}, s) for s in ("buy", "sell")}
    before = {s: db.side_stats(P[s], days) for s in P}
    assert all(before[s]["fills"] > 200 for s in P)
    d = db.described(P, {"close": c, "low": low, "high": high, "member": m}, idx, cols, days, costs, {}, pd.Series(c[:, 0], index=idx))
    assert json.loads(json.dumps(d, default=float)) and json.dumps({s: db.side_stats(P[s], days) for s in P}, default=float) == json.dumps(before, default=float)
    b = d["buy"]
    assert set(b["a_distances"]) == {"0.010", "0.015", "0.030", "0.050"} and b["a_distances"]["0.010"]["fills"] > before["buy"]["fills"] > b["a_distances"]["0.050"]["fills"]
    assert b["f_leg_x1"]["mean"] == pytest.approx(before["buy"]["N"]["mean"] + 3.0, abs=0.01) and b["f_leg_x3"]["mean"] == pytest.approx(before["buy"]["N"]["mean"] - 3.0, abs=0.01)
    assert b["f_at_2500"]["mean"] == pytest.approx(before["buy"]["N"]["mean"] + 3.0, abs=0.01)             # the 2,500 leg is half of 3.0, twice
    assert b["h_cap10"]["fills"] <= before["buy"]["fills"] and b["h_max_open"] >= 1 and sum(v["fills"] for v in b["d_by_hour"].values()) == before["buy"]["fills"]
    assert sum(v["fills"] for v in b["c_crowded"].values()) == before["buy"]["fills"] and len(b["g_worst20"]) == 20
    assert b["h_resting_orders_a_bar"]["max"] == 12 and "G_own" in b["i_own_part"]


def _planted_market(seed=21, n_days=30, j=8):
    rng = np.random.default_rng(seed)
    cols = [f"N{i}USDT" for i in range(j)]
    idx = pd.date_range(db.SPAN[0] - pd.Timedelta(days=1) + db.FIVE, db.SPAN[0] + pd.Timedelta(days=n_days), freq="5min")
    n = len(idx)
    c = np.round(100 * np.exp(np.cumsum(rng.normal(0, 0.004, (n, j)), axis=0)), 2)
    low, high = c * (1 - np.abs(rng.normal(0, 0.012, (n, j)))), c * (1 + np.abs(rng.normal(0, 0.012, (n, j))))
    Pn = {k: pd.DataFrame(v, index=idx, columns=cols) for k, v in (("close", c), ("low", low), ("high", high))}
    M = pd.DataFrame(True, index=idx, columns=cols)
    mem = pd.DataFrame({"block": [str(db.SPAN[0].date())] * j, "symbol": cols})
    days = pd.date_range(db.SPAN[0], periods=n_days + 1, freq="D")
    w = pd.DataFrame([{"symbol": s, "day": d, "leg": 3.0, "leg25": 1.5} for s in cols[:-1] for d in days])      # the last name: no row → the fallback
    fund = {cols[0]: (pd.DatetimeIndex(pd.date_range(db.SPAN[0], periods=n_days * 3, freq="8h")), np.full(n_days * 3, 0.0001))}
    return mem, Pn, M, w, fund, Pn["close"][cols[0]], "m" * 32, "c" * 32


def test_the_whole_read_on_a_planted_market_voids_before_the_ledger_and_then_reads_once(tmp_path, monkeypatch, capsys):
    plan, reads, out = tmp_path / "PLAN.md", tmp_path / "bt" / "reads.csv", tmp_path / "deepbid"
    plan.write_text("### R116 — REGISTERED 2026-12-11 12:35 UTC\n")
    monkeypatch.setattr(bt, "PLAN", plan), monkeypatch.setattr(bt, "READS", reads)
    monkeypatch.setattr(db, "OUT", out), monkeypatch.setattr(db, "OUT_R", out / "r116"), monkeypatch.setenv("FT2_COMMIT", "abc1234")
    mk = _planted_market()
    monkeypatch.setattr(db, "_load", lambda: mk)
    out.mkdir()
    (out / "audit.json").write_text("{}")
    with pytest.raises(SystemExit, match=r"validity \(1\)"):                                   # the registration's 18,198 / 18,250 are not this market's
        db.read()
    assert not reads.exists() and not (out / "r116" / "read.json").exists() and (out / "r116" / "validity.json").exists()
    c, lo, hi = (mk[1][k].to_numpy() for k in ("close", "low", "high"))
    idx = mk[1]["close"].index
    m = np.asarray((idx > db.SPAN[0]) & (idx <= db.SPAN[1] - db.FIVE))[:, None] & np.ones_like(c, dtype=bool)
    want = {s: int(db.one_a_name(db.candidates(c, lo, hi, m, 0.02, s)).sum()) for s in ("buy", "sell")}
    monkeypatch.setattr(db, "AUDIT_FILLS", want), monkeypatch.setattr(db, "AUDIT_MD5", db.md5_of(out / "audit.json")), monkeypatch.setattr(db, "MIN_FILLS", 100)
    db.read()
    said = capsys.readouterr().out
    rec = json.loads((out / "r116" / "read.json").read_text())
    led = pd.read_csv(reads)
    assert led["registration"].tolist() == ["R116-buy", "R116-sell"] and (led["fold"] == "F1+F2").all()
    assert said.index("validity (1) PASS") < said.index("validity (2)") < said.index("the ledger rows") < said.index("the MDE of the net mean") < said.index("R116 BUY:")
    assert rec["validity"]["1_plain_fills"] == want and max(rec["validity"]["3_void"].values()) <= 1 and rec["validity"]["index_steps_not_5m"] == 0   # the planted panel ends inside the span: a fill in its last bar has no exit → void, counted
    assert 0.8 < rec["validity"]["4_own_cost_row_share"]["buy"] < 0.95                         # one name of eight prices at the block's percentile
    pos = pd.read_parquet(out / "r116" / "positions.parquet")
    for s in ("buy", "sell"):
        q = pos[(pos["side"] == s) & ~pos["void"]]
        assert rec["sides"][s]["fills"] == len(q) == rec["validity"]["2_fills"][s] - rec["validity"]["3_void"][s] and rec["sides"][s]["N"]["mean"] == pytest.approx(q["net"].mean())
        assert rec["sides"][s]["word"] in ("CLEARS", "UNDER COST", "NOT SEEN") and (q["t_exit"] <= db.SPAN[1]).all() and (q["t_fill"] > db.SPAN[0]).all()
        assert (q["leg"] == 3.0).all() and "void" not in rec["described"] and rec["described"][s]["a_distances"]
    assert (pos.loc[pos["symbol"] == "N0USDT", "fund"] != 0).any() and (pos.loc[pos["symbol"] != "N0USDT", "fund"] == 0).all()
    with pytest.raises(SystemExit, match="once"):
        db.read()
    assert len(pd.read_csv(reads)) == 2


# ================================================================================================ R119 — the hour on F3+F4 (confirm)
def test_r119_the_exit_is_bar_b12_or_the_first_close_within_three_bars_and_no_order_rests_while_the_position_is_open():
    c = flat(80, 3)
    low, high = c - 0.05, c + 0.05
    low[30:50] = 90.0                                             # every name trades through in bars 30 … 49
    c[42, 1] = np.nan                                             # B: no close at b+12 → the exit is bar 43
    c[42:46, 2] = np.nan                                          # C: no close in b+12 … b+15 → void
    m = np.ones_like(c, dtype=bool)
    p = db.positions(c, low, high, m, 0.02, "buy", hold=12).sort_values(["j", "b"])
    a, b_, c_ = (p[p["j"] == k] for k in range(3))
    assert a[["b", "exit_b", "void"]].values.tolist() == [[30, 42, False], [43, 55, False]]      # A: nineteen bars trade through, ONE position; the next order rests in bar 43
    assert b_[["b", "exit_b", "void"]].values.tolist() == [[30, 43, False], [44, 56, False]]     # B: blocked through its exit bar 43
    assert c_[["b", "exit_b", "void"]].values.tolist() == [[30, 45, True], [47, 59, False]]      # C: void; bar 46's order needs c[45] — absent
    assert np.allclose(p["P"], 98.0, rtol=0, atol=1e-9)
    one = db.positions(c, low, high, m, 0.02, "buy")              # R116's rule on the same bars: a name refills two bars later
    assert one[one["j"] == 0]["b"].tolist()[:4] == [30, 32, 34, 36] and len(one) > 3 * len(p)


def test_r119_a_planted_hour_priced_by_hand_its_funding_the_exit_days_leg_and_the_fold_split():
    cols = ["AUSDT", "BUSDT", "CUSDT"]
    c = flat(80, 3)
    idx = pd.date_range("2025-04-30 20:05", periods=80, freq="5min", tz="UTC")
    low, high = c - 0.05, c + 0.05
    low[40, 0], low[47, 1], low[48, 2] = 97.0, 97.0, 97.0         # A fills in the bar 23:20 → 23:25, B in 23:55 → 00:00, C in 00:00 → 00:05
    c[52, 0], c[59, 1], c[60, 2] = 99.5, 96.0, 98.49              # the exits, twelve bars later
    m = np.ones_like(c, dtype=bool)
    w = pd.DataFrame([{"symbol": s, "day": d, "leg": leg, "leg25": leg / 2} for s in cols for d, leg in (("2025-04-30", 3.0), ("2025-05-01", 7.0))])
    costs = db.Costs(w, pd.DataFrame({"block": ["2025-04-07"] * 3, "symbol": cols}))
    fund = {"AUSDT": (pd.DatetimeIndex(["2025-04-30 23:20", "2025-05-01 00:00", "2025-05-01 00:25", "2025-05-01 00:30"], tz="UTC"), np.array([0.01, 0.0002, 0.0003, 0.01]))}
    f = db.positions(c, low, high, m, 0.02, "buy", hold=12)
    assert f[["j", "b", "exit_b"]].values.tolist() == [[0, 40, 52], [1, 47, 59], [2, 48, 60]]
    p = db.price(f, idx, cols, c, costs, fund, "buy", fold_end=db.F3_END, fold_names=db.FOLDS9).set_index("symbol")
    assert idx[40] == pd.Timestamp("2025-04-30 23:25", tz="UTC") and idx[52] == pd.Timestamp("2025-05-01 00:25", tz="UTC")
    assert p.loc["AUSDT", "gross"] == pytest.approx((99.5 / 98.0 - 1) * 1e4)
    assert p.loc["AUSDT", "fund"] == pytest.approx(5.0)           # settlements in (23:20, 00:25]: 2 + 3 bps; 23:20 itself (the fill bar's open) and 00:30 are outside
    assert p.loc["AUSDT", "leg"] == 7.0                           # the EXIT bar's day (it opens 00:20 on 05-01), not the fill's
    assert p.loc["AUSDT", "net"] == pytest.approx((99.5 / 98.0 - 1) * 1e4 - 2.0 - 5.0 - 2 * 7.0 - 5.0)
    assert p.loc["BUSDT", "net"] == pytest.approx((96.0 / 98.0 - 1) * 1e4 - 2.0 - 5.0 - 2 * 7.0)
    assert p["fold"].tolist() == ["F3", "F3", "F4"]               # a fill bar that closes AT 2025-05-01 00:00 is F3's; the next is F4's
    assert [str(d.date()) for d in p["day"]] == ["2025-04-30", "2025-04-30", "2025-05-01"]       # the day in which the fill bar opens
    q = db.price(f, idx, cols, c, costs, fund, "buy")             # R116's default split is untouched
    assert (q["fold"] == "F2").all()


def _st9(n, tn, g, tg, f3=1.0, f4=1.0, n10=1.0):
    return {"N": {"mean": n, "t": tn}, "G": {"mean": g, "t": tg}, "N_by_fold": {"F3": f3, "F4": f4}, "N_minus10": {"mean": n10}}


def test_r119_the_three_words():
    assert db.word9(_st9(5.0, 1.645, 20, 5)) == "CONFIRMS"
    assert db.word9(_st9(4.99, 9.0, 20, 5)) == "UNDER COST"          # under +5 net
    assert db.word9(_st9(8.0, 1.64, 20, 1.645)) == "UNDER COST"      # the net's t under 1.645, the gross's at it
    assert db.word9(_st9(8.0, 3.0, 20, 5, f3=-0.1)) == "UNDER COST" and db.word9(_st9(8.0, 3.0, 20, 5, f4=0.0)) == "UNDER COST"      # one fold not positive
    assert db.word9(_st9(8.0, 3.0, 20, 5, n10=-0.1)) == "UNDER COST"  # carried by the ten largest days
    assert db.word9(_st9(8.0, 3.0, 20, 5, f4=float("nan"))) == "UNDER COST"
    assert db.word9(_st9(8.0, 1.64, 20, 1.64)) == "DOES NOT CONFIRM" and db.word9(_st9(-3.0, -1.0, -1.0, 3.0)) == "DOES NOT CONFIRM"
    assert db.T_BAR9 == 1.645 and db.MDE_K9 == pytest.approx(2.485) and db.HOLD9 == 12 and db.MIN_FILLS9 == 5_000
    assert db.SPAN9 == (pd.Timestamp("2024-09-03", tz="UTC"), pd.Timestamp("2026-01-01", tz="UTC")) and db.F3_END == pd.Timestamp("2025-05-01", tz="UTC")


def test_r119_the_guard_refuses_a_draft_a_missing_commit_and_a_second_read(tmp_path, monkeypatch):
    plan, reads, out = tmp_path / "PLAN.md", tmp_path / "reads.csv", tmp_path / "r119"
    monkeypatch.setattr(bt, "PLAN", plan), monkeypatch.setattr(bt, "READS", reads), monkeypatch.setattr(db, "OUT_9", out)
    monkeypatch.delenv("FT2_COMMIT", raising=False)
    plan.write_text("### R116 — READ ONCE\n")
    with pytest.raises(SystemExit, match="no '### R119 ' block"):
        db._guard9()
    plan.write_text("### R116 — READ ONCE\n### R119 — DRAFT 2026-12-11 ≈ 14:45 UTC, NOT REGISTERED\n")
    with pytest.raises(SystemExit, match="DRAFT"):
        db._guard9()
    plan.write_text('### R116 — READ ONCE\n### R119 — REGISTERED 2026-12-11 19:20 UTC on Vadim\'s "Register as drafted (Recommended)" — the text as it was written\n')
    with pytest.raises(SystemExit, match="FT2_COMMIT"):
        db._guard9()
    monkeypatch.setenv("FT2_COMMIT", "abc1234")
    assert db._guard9() == "abc1234"
    pd.DataFrame({"read_at": ["x"], "registration": ["R116-buy"], "fold": ["F1+F2"], "strategy": ["s"], "params": ["{}"]}).to_csv(reads, index=False)
    assert db._guard9() == "abc1234"                              # R116's rows are not R119's
    pd.DataFrame({"read_at": ["x"], "registration": ["R119"], "fold": ["F3+F4"], "strategy": ["s"], "params": ["{}"]}).to_csv(reads, index=False)
    with pytest.raises(SystemExit, match="once"):
        db._guard9()
    reads.unlink(), out.mkdir(), (out / "read.json").write_text("{}")
    with pytest.raises(SystemExit, match="once"):
        db._guard9()


def _saved116(Pn, M):
    """R116's saved BUY fills as its read wrote them: the registered rule (exit at b+1) on its own panel."""
    idx, cols = Pn["close"].index, list(Pn["close"].columns)
    c, lo, hi = (Pn[k].to_numpy(dtype=float) for k in ("close", "low", "high"))
    inside = np.asarray((idx > db.SPAN[0]) & (idx <= db.SPAN[1] - db.FIVE))
    p = db.positions(c, lo, hi, M.to_numpy(dtype=bool) & inside[:, None], 0.02, "buy")
    return pd.DataFrame({"symbol": [cols[j] for j in p["j"]], "t_fill": idx[p["b"].to_numpy()], "P": p["P"].to_numpy(), "t_exit": idx[p["exit_b"].to_numpy()], "void": p["void"].to_numpy()})


def test_r119_validity_1_compares_every_saved_fill_of_r116_by_name_bar_price_and_exit_bar():
    _, Pn, M, *_ = _planted_market()
    saved = _saved116(Pn, M)
    r = db.reproduce116(Pn, M, saved.sample(frac=1.0, random_state=1))          # the saved file's order does not matter
    assert r["same"] and r["rows"] == r["saved_rows"] == len(saved) > 300 and r["max_rel_dP"] == 0.0
    t = saved.copy()
    t.loc[5, "P"] *= 1.0 + 1e-12
    assert not db.reproduce116(Pn, M, t)["same"] and db.reproduce116(Pn, M, t)["same_name_and_bar"]
    t = saved.copy()
    t.loc[7, "t_exit"] += db.FIVE
    r = db.reproduce116(Pn, M, t)
    assert not r["same"] and r["same_P"] and not r["same_exit_bar"]
    r = db.reproduce116(Pn, M, saved.iloc[1:])
    assert not r["same"] and r["rows"] == r["saved_rows"] + 1


def _planted9(seed=31, n_days=40, j=8):
    rng = np.random.default_rng(seed)
    cols = [f"M{i}USDT" for i in range(j)]
    idx = pd.date_range(db.SPAN9[0] - pd.Timedelta(days=1) + db.FIVE, db.SPAN9[0] + pd.Timedelta(days=n_days), freq="5min")
    n = len(idx)
    c = np.round(100 * np.exp(np.cumsum(rng.normal(0, 0.004, (n, j)), axis=0)), 2)
    low, high = c * (1 - np.abs(rng.normal(0, 0.012, (n, j)))), c * (1 + np.abs(rng.normal(0, 0.012, (n, j))))
    Pn = {k: pd.DataFrame(v, index=idx, columns=cols) for k, v in (("close", c), ("low", low), ("high", high), ("dv", np.full((n, j), 5e4)))}
    M = pd.DataFrame(True, index=idx, columns=cols)
    mem = pd.DataFrame({"block": [str(db.SPAN9[0].date())] * j, "symbol": cols})
    days = pd.date_range(db.SPAN9[0], periods=n_days + 1, freq="D")
    w = pd.DataFrame([{"symbol": s, "day": d, "leg": 3.0, "leg25": 1.5} for s in cols[:-1] for d in days])      # the last name: no row → the block's percentile
    stamps = pd.DatetimeIndex(pd.date_range(db.SPAN9[0] - pd.Timedelta(days=1), periods=(n_days + 1) * 3, freq="8h"))
    fund = {s: (stamps, np.full(len(stamps), 0.0001)) for s in cols}
    return {"mem": mem, "Pn": Pn, "M": M, "w": w, "funding": fund, "btc": Pn["close"][cols[0]], "members_md5": "m" * 32, "cost_md5": "c" * 32}


def test_r119_the_whole_confirm_on_a_planted_world_voids_before_the_ledger_and_then_reads_once(tmp_path, monkeypatch, capsys):
    plan, reads, out = tmp_path / "PLAN.md", tmp_path / "bt" / "reads.csv", tmp_path / "deepbid"
    plan.write_text("### R119 — REGISTERED 2026-12-11 19:20 UTC\n")
    monkeypatch.setattr(bt, "PLAN", plan), monkeypatch.setattr(bt, "READS", reads)
    monkeypatch.setattr(db, "OUT", out), monkeypatch.setattr(db, "OUT_9", out / "r119"), monkeypatch.setenv("FT2_COMMIT", "abc1234")
    _, P12, M12, *_ = _planted_market()
    saved = _saved116(P12, M12)
    W = _planted9()
    world = {**W, "P12": P12, "M12": M12, "saved": saved, "saved_md5": "s" * 32}
    monkeypatch.setattr(db, "_load9", lambda: dict(world))
    monkeypatch.setattr(db, "R116_BUY_FILLS", len(saved)), monkeypatch.setattr(db, "R116_POS_MD5", "s" * 32)
    monkeypatch.setattr(db, "LIST9_MD5", "m" * 32), monkeypatch.setattr(db, "COST9_MD5", "c" * 32), monkeypatch.setattr(db, "MIN_FILLS9", 100)
    nothing = lambda: not reads.exists() and not (out / "r119" / "read.json").exists() and (out / "r119" / "validity.json").exists()
    bad = saved.copy()
    bad.loc[3, "P"] += 0.01
    world["saved"] = bad
    with pytest.raises(SystemExit, match=r"validity \(1\)"):                                   # one saved fill of R116 a tick away
        db.confirm()
    assert nothing()
    world["saved"] = saved
    with pytest.raises(SystemExit, match=r"validity \(2\)"):                                   # the registered panel (216 / 139,680 / 485) is not this market's
        db.confirm()
    assert nothing()
    monkeypatch.setattr(db, "PANEL9", {"names": 8, "bars": 40 * 288, "days": 40})
    dead = {k: v.copy() for k, v in W["Pn"].items()}
    dead["dv"]["M3USDT"] = 0.0
    world["Pn"] = dead
    with pytest.raises(SystemExit, match=r"validity \(4\)"):                                   # one name of eight trades nothing: its fills touch volume-less bars
        db.confirm()
    assert nothing() and set(json.loads((out / "r119" / "validity.json").read_text())["4"]["volume_less_by_name"]) == {"M3USDT"}
    world["Pn"] = W["Pn"]
    world["funding"] = {"M0USDT": W["funding"]["M0USDT"]}
    with pytest.raises(SystemExit, match=r"validity \(6\)"):                                   # seven names without a settlement in the 8 hours before a fill
        db.confirm()
    assert nothing() and "M0USDT" not in json.loads((out / "r119" / "validity.json").read_text())["6"]["by_name"]
    world["funding"] = W["funding"]
    capsys.readouterr()
    db.confirm()
    said = capsys.readouterr().out
    rec = json.loads((out / "r119" / "read.json").read_text())
    led = pd.read_csv(reads)
    assert led["registration"].tolist() == ["R119"] and led["fold"].tolist() == ["F3+F4"] and json.loads(led["params"].iloc[0])["hold_bars"] == 12
    order = [said.index(k) for k in ("validity (1) PASS", "validity (2) PASS", "validity (3)", "validity (4) PASS", "validity (5) PASS", "validity (6) PASS", "the ledger row (R119, F3+F4)",
                                     "the MDE of the net mean", "    G ", "\nR119: ")]
    assert order == sorted(order)
    V, g = rec["validity"], rec["gate"]
    assert V["2_panel"]["order_bars"] == 40 * 288 and V["6"]["funding_unknown"] == 0 and V["4"]["volume_less_fills"] == 0 and 0 < V["4"]["void"] < 0.01 * V["3_fills"]
    assert 0.8 < V["5_own_cost_row_share"] < 0.95                                              # one name of eight prices at the block's percentile
    pos = pd.read_parquet(out / "r119" / "positions.parquet")
    q = pos[~pos["void"]]
    assert g["fills"] == len(q) == V["3_fills"] - V["4"]["void"] and g["N"]["mean"] == pytest.approx(q["net"].mean()) and g["mde"] == pytest.approx(2.485 * g["N"]["se"])
    assert ((q["exit_b"] - q["b"]) == 12).all() and (q["fold"] == "F3").all() and g["word"] in ("UNDER COST", "DOES NOT CONFIRM")      # no F4 fill here: F4's mean is NaN, never CONFIRMS
    for _, x in pos.sort_values(["j", "b"]).groupby("j"):                                      # ONE position a name: the next fill's bar lies after the exit bar
        assert (x["b"].to_numpy()[1:] > x["exit_b"].to_numpy()[:-1]).all()
    assert np.allclose(q["net"], q["gross"] - 7.0 - 2 * q["leg"] - q["fund"], rtol=0, atol=1e-9) and (q["fund"] > 0).any()
    d = rec["described"]
    assert "void" not in d and set(d) == {"a_twin_r116_fills_exit_b12", "b_exits", "c_crowded", "c_btc_bar_1pct", "d_by_fold", "d_by_block", "e_leg_x1", "e_leg_x3", "e_at_2500",
                                           "f_worst20", "f_best20", "f_net_sum", "f_flush_days", "g_max_open", "g_cap10", "h_without_the_stopped"}
    assert d["a_twin_r116_fills_exit_b12"]["fills"] > 2 * g["fills"] and d["a_twin_r116_fills_exit_b12"]["fills_within_12_bars_of_the_names_fill_before"] > 0
    assert d["e_leg_x1"]["mean"] == pytest.approx(g["N"]["mean"] + 3.0, abs=0.01) and d["e_leg_x3"]["mean"] == pytest.approx(g["N"]["mean"] - 3.0, abs=0.01)
    assert d["g_max_open"] <= 8 and d["g_cap10"]["fills"] == g["fills"] and d["h_without_the_stopped"]["fills"] == g["fills"] and set(d["b_exits"]) == {"b+1", "b+3"}
    assert sum(v["fills"] for v in d["c_crowded"].values()) == g["fills"] == d["d_by_fold"]["F3"]["fills"] == sum(v["fills"] for v in d["d_by_block"].values())
    with pytest.raises(SystemExit, match="once"):
        db.confirm()
    assert len(pd.read_csv(reads)) == 1
