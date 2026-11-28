"""R103's read (`ft2/squeeze.py`, PLAN §8) on planted bars only: the guard, the five inputs and their causal check, the stop's walk, the
fit and the flags, the two gates' words, and the whole pass on a small planted world (once; a void keeps nothing)."""
import json

import numpy as np
import pandas as pd
import pytest

from ft2 import squeeze as sq

UTC = "UTC"


def _plan(tmp_path, monkeypatch, heading="### R103 — the ONE-DAY SQUEEZE (REGISTERED 2026-11-28)"):
    plan = tmp_path / "PLAN.md"
    plan.write_text(f"# plan\n\n{heading}\n\nQuestion: …\n")
    monkeypatch.setattr(sq.bt, "PLAN", plan)
    monkeypatch.setattr(sq.bt, "READS", tmp_path / "reads.csv")
    monkeypatch.setattr(sq, "R_OUT", tmp_path / "r103")
    monkeypatch.setattr(sq, "GUARD_FILE", tmp_path / "r103_guard.json")
    monkeypatch.setattr(sq, "OUT", tmp_path)


def _bars(sym, a, b, seed=0, level=100.0):
    """Five-minute bars a ≤ t < b: a slow random walk, the high and the low a hair around the body."""
    t = pd.date_range(a, b, freq="5min", inclusive="left", tz=UTC)
    rng = np.random.default_rng(seed)
    c = level * np.exp(np.cumsum(rng.normal(0, 0.0005, len(t))))
    o = np.r_[level, c[:-1]]
    return pd.DataFrame({"symbol": sym, "open_time": t, "open": o, "high": np.maximum(o, c) * 1.0002, "low": np.minimum(o, c) * 0.9998, "close": c, "volume": rng.uniform(50, 150, len(t))})


def test_the_guard_refuses_a_draft_a_missing_block_and_a_second_read(tmp_path, monkeypatch):
    _plan(tmp_path, monkeypatch, "### R103 — DRAFT (NOT registered) — the ONE-DAY SQUEEZE")
    with pytest.raises(SystemExit, match="DRAFT"):
        sq.guard()
    _plan(tmp_path, monkeypatch, "### R102 — something else")
    with pytest.raises(SystemExit, match="no '### R103 ' block"):
        sq.guard()
    _plan(tmp_path, monkeypatch)
    sq.guard()
    pd.DataFrame({"read_at": ["x"], "registration": ["R103"], "fold": ["F1"], "strategy": ["s"], "params": ["{}"]}).to_csv(sq.bt.READS, index=False)
    with pytest.raises(SystemExit, match="once"):
        sq.guard()


def test_the_five_inputs_by_hand_and_the_causal_check_catches_a_look_ahead():
    d = pd.Timestamp("2024-03-10", tz=UTC)
    bars = pd.concat([_bars("A", "2024-01-20", "2024-03-12", 1), _bars("B", "2024-01-20", "2024-03-12", 2, 5.0)], ignore_index=True)
    fund = pd.DataFrame({"symbol": ["A", "A", "A", "A", "A", "B"], "ts": pd.to_datetime(["2024-03-09 00:00", "2024-03-09 08:00", "2024-03-09 16:00:00.003", "2024-03-10 00:00:00.004", "2024-03-10 08:00", "2024-03-09 12:00"], utc=True, format="ISO8601"),
                         "rate": [9.0, 0.0001, 0.0002, -0.0004, 7.0, 0.0005]})
    oi = pd.DataFrame({"symbol": ["A", "A", "A", "A", "B", "B"], "ts": pd.to_datetime(["2024-03-08 23:50", "2024-03-09 23:40", "2024-03-09 23:55", "2024-03-10 00:05", "2024-03-09 00:00", "2024-03-10 00:00"], utc=True),
                       "oi": [200.0, 999.0, 250.0, 888.0, 40.0, 30.0]})
    K = pd.DataFrame({"symbol": ["A", "B", "A"], "day": [d, d, d - sq.DAY]})
    X = sq.inputs(K, bars, fund, oi)
    a = bars[bars["symbol"] == "A"].set_index("open_time")
    y, m = a.loc[d - sq.DAY:d - sq.FIVE], a.loc[:d - 2 * sq.DAY - sq.FIVE]
    x = X.iloc[0]
    assert x["ret_1d"] == pytest.approx(a.loc[d - sq.FIVE, "close"] / a.loc[d - sq.DAY - sq.FIVE, "close"] - 1, abs=1e-15)
    assert x["range_1d"] == pytest.approx((y["high"].max() - y["low"].min()) / y["open"].iloc[0], abs=1e-15)
    daily = (m["close"] * m["volume"]).groupby(m.index.floor("D")).sum()
    assert len(daily.iloc[-30:]) == 30 and x["n_med"] == 30
    assert x["turn_x"] == pytest.approx((y["close"] * y["volume"]).sum() / daily.iloc[-30:].median(), rel=1e-12)       # d−31 … d−2
    assert x["fund_1d"] == pytest.approx(0.0001 + 0.0002 - 0.0004, abs=1e-18)       # (d−1 00:00, d 00:00]: not the 03-09 00:00 one, not 08:00 of d
    assert x["oi_1d"] == pytest.approx(250.0 / 200.0)                               # 23:55 and 23:50 (inside the 15 minutes); 23:40 and 00:05 are not
    assert X.iloc[1]["oi_1d"] == pytest.approx(30.0 / 40.0) and X.iloc[1]["fund_1d"] == pytest.approx(0.0005) and x["age_ret"] == 1
    assert np.isnan(X.iloc[2]["oi_1d"]) and X.iloc[2]["fund_1d"] == pytest.approx(9.0)   # the day before: the 00:00 settlement of 03-09 is its own
    assert sq.causal_gap(K, bars, fund, oi) == 0.0

    def leaky(K_, bars_, fund_, oi_):                                               # ret_1d reads the bar that OPENS at d 00:00
        out = sq.inputs(K_, bars_, fund_, oi_)
        b = bars_.set_index(["symbol", "open_time"])["close"]
        out["ret_1d"] = [b.get((s, t), np.nan) for s, t in zip(out["symbol"], out["day"])]
        return out
    assert sq.causal_gap(K, bars, fund, oi, inputs_=leaky) == float("inf")
    R = sq.ranked(pd.concat([K, X[list(sq.INPUTS)]], axis=1))
    assert sorted(R.loc[R["day"] == d, "x_ret_1d"]) == [0.0, 0.5] and R.loc[2, "x_oi_1d"] == 0.0     # (0, 1] − ½; a missing input at the middle


def test_the_stop_triggers_after_the_entry_bar_and_fills_one_bar_late():
    t = pd.date_range("2024-03-10 00:00", "2024-03-13 00:10", freq="5min", inclusive="left", tz=UTC)
    b = pd.DataFrame({"symbol": "A", "open_time": t, "open": 100.0, "high": 100.5, "low": 99.5, "close": 100.0, "volume": 1.0}).set_index("open_time")
    T = lambda x: pd.Timestamp(x, tz=UTC)                                            # noqa: E731
    b.loc[T("2024-03-10 00:05"), "high"] = 130.0                                    # the entry bar itself: never a trigger
    b.loc[T("2024-03-10 06:00"), "high"] = 121.0                                    # +20 % touched
    b = b.drop(T("2024-03-10 06:05"))                                               # the next bar is missing: the fill is the next EXISTING bar's open
    b.loc[T("2024-03-10 06:10"), "open"] = 118.0
    b.loc[T("2024-03-11 00:05"), ["open", "close"]] = [109.0, 110.0]                # day 1's exit, day 2's entry
    b.loc[T("2024-03-12 00:00"), "high"] = 140.0                                    # day 2: the LAST bar of the path triggers …
    b.loc[T("2024-03-12 00:05"), ["open", "close"]] = [135.0, 132.0]                # … and fills at the exit bar's open
    S = pd.DataFrame({"symbol": "A", "day": pd.to_datetime(["2024-03-10", "2024-03-11", "2024-03-12"], utc=True), "fold": "F2", "list": "members"})
    W = sq.walk(S, b.reset_index())
    assert list(W["entry"]) == [100.0, 110.0, 132.0] and list(W["exit"]) == [110.0, 132.0, 100.0] and W["r"].iloc[0] == pytest.approx(0.10)
    assert W["trig_t_20"].iloc[0] == T("2024-03-10 06:00") and W["fill_t_20"].iloc[0] == T("2024-03-10 06:10") and W["fill_20"].iloc[0] == 118.0
    assert W["c_20"].iloc[0] == pytest.approx(110.0 / 118.0 - 1)
    assert W["trig_t_20"].iloc[1] == T("2024-03-12 00:00") and W["fill_20"].iloc[1] == 135.0 and W["c_20"].iloc[1] == pytest.approx(132.0 / 135.0 - 1)
    assert pd.isna(W["trig_t_20"].iloc[2]) and np.isnan(W["c_20"].iloc[2])
    assert W["trig_t_10"].iloc[0] == T("2024-03-10 06:00") and pd.isna(W["trig_t_30"].iloc[0]) and pd.isna(W["trig_t_50"].iloc[1])     # 140 / 110 is +27 %
    assert sq.walk_ok(W)
    bad = W.copy()
    bad.loc[0, "fill_t_20"] = bad.loc[0, "trig_t_20"]                               # a fill IN the trigger bar
    assert not sq.walk_ok(bad)
    bad = W.copy()
    bad.loc[0, "trig_t_20"] = T("2024-03-10 00:05")                                 # a trigger in the entry bar
    assert not sq.walk_ok(bad)
    W["fold"] = ["F1", "F2", "F2"]
    r = sq.b_row(W)
    assert r["triggers"] == 2 and r["rate"] == pytest.approx(2 / 3) and r["F1"] == pytest.approx(110 / 118 - 1) and r["F2"] == pytest.approx(132 / 135 - 1)
    assert r["price_bps"] == pytest.approx(-(110 / 118 - 1 + 132 / 135 - 1) / 3 * 1e4)       # the trigger rate × (− the mean continuation)
    with pytest.raises(ValueError, match="twice"):
        sq.walk(S, pd.concat([b.reset_index(), b.reset_index().iloc[[1]]]))


def _days(n_days, start, seed, signal):
    """n_days × 120 name-days: a squeeze day is likelier the higher `range_1d` ranks (signal) or blind to every input (no signal)."""
    rng = np.random.default_rng(seed)
    day = np.repeat(pd.date_range(start, periods=n_days, freq="D", tz=UTC), 120)
    R = pd.DataFrame({"day": day, "symbol": np.tile([f"S{i:03d}" for i in range(120)], n_days), **{k: rng.normal(size=len(day)) for k in sq.INPUTS}})
    R = sq.ranked(R)
    p = np.where(R["x_range_1d"] > 0.4, 0.06, 0.002) if signal else np.full(len(R), 0.008)
    R["squeeze"] = rng.uniform(size=len(R)) < p
    return R


def test_the_guard_is_fitted_once_flags_six_a_day_and_the_gate_says_what_it_saw():
    F1, F2 = _days(200, "2023-05-03", 1, True), _days(200, "2024-01-03", 2, True)
    g = sq.fit_guard(F1[[f"x_{k}" for k in sq.INPUTS]].to_numpy(), F1["squeeze"].to_numpy())
    assert g["inputs"] == list(sq.INPUTS) and g["coef"][2] > 1 and all(abs(c) < g["coef"][2] / 2 for i, c in enumerate(g["coef"]) if i != 2) and g["fit"]["name_days"] == 24_000
    f = sq.flag(F2["day"], F2["symbol"], sq.score(F2, g))
    assert f.sum() == 6 * 200 and (pd.Series(f).groupby(F2["day"].to_numpy()).sum() == 6).all()
    top = F2.assign(s=sq.score(F2, g)).sort_values("s", ascending=False).groupby("day").head(6).index
    assert set(np.flatnonzero(f)) == set(top)
    a = sq.lift(F2["day"], f, F2["squeeze"])
    assert a["share_flagged"] == pytest.approx(0.05) and a["recall"] == pytest.approx(a["caught"] / a["squeeze_days"]) and a["lift"] == pytest.approx(a["recall"] / 0.05)
    assert a["lift_p5"] < a["lift"] < a["lift_p95"] and a["lift"] > 4 and sq.lift(F2["day"], f, F2["squeeze"]) == a           # the draws are seeded
    assert sq.verdict_a(int(F1["squeeze"].sum()), a["squeeze_days"], a) == "SEEN"
    N1, N2 = _days(200, "2023-05-03", 3, False), _days(200, "2024-01-03", 4, False)                                             # nothing to see
    gn = sq.fit_guard(N1[[f"x_{k}" for k in sq.INPUTS]].to_numpy(), N1["squeeze"].to_numpy())
    an = sq.lift(N2["day"], sq.flag(N2["day"], N2["symbol"], sq.score(N2, gn)), N2["squeeze"])
    assert an["lift"] < 2 and sq.verdict_a(int(N1["squeeze"].sum()), an["squeeze_days"], an) == "NOT SEEN"
    assert sq.flag(["d", "d", "d"], ["B", "A", "C"], [1.0, 1.0, 0.5], 1).tolist() == [False, True, False]                       # a tie goes to the earlier symbol
    row = lambda lift, p5, p95: {"lift": lift, "lift_p5": p5, "lift_p95": p95}       # noqa: E731
    assert sq.verdict_a(40, 40, row(3.0, 1.01, 5.0)) == "SEEN" and sq.verdict_a(40, 40, row(3.5, 1.0, 6.0)) == "NOT DETECTABLE"
    assert sq.verdict_a(40, 40, row(2.9, 1.5, 3.1)) == "NOT DETECTABLE" and sq.verdict_a(40, 40, row(1.2, 0.5, 2.99)) == "NOT SEEN"
    assert sq.verdict_a(29, 40, None) == "NOT DETECTABLE BY COUNT" and sq.verdict_a(40, 29, None) == "NOT DETECTABLE BY COUNT" and sq.verdict_a(40, None, None) == "NOT DETECTABLE BY COUNT"


def test_the_clustered_mean_by_hand_and_the_stops_three_words():
    x, g = [0.10, 0.20, -0.10, 0.00, 0.30], ["a", "a", "b", "c", "c"]
    m = np.mean(x)
    e = np.array([0.30 - 2 * m, -0.10 - m, 0.30 - 2 * m])
    r = sq.cmean(x, g)
    assert r["mean"] == pytest.approx(m) and r["clusters"] == 3 and r["se"] == pytest.approx(np.sqrt(3 / 2 * (e ** 2).sum()) / 5) and r["t"] == pytest.approx(r["mean"] / r["se"])
    assert sq.cmean([], [])["n"] == 0 and np.isnan(sq.cmean([1.0, 2.0], ["a", "a"])["se"])
    assert sq.verdict_b(1.645, 0.01, 0.02) == "CONTINUES" and sq.verdict_b(3.0, 0.01, -0.02) == "NEITHER" and sq.verdict_b(1.64, 0.01, 0.02) == "NEITHER"
    assert sq.verdict_b(-1.645, -0.01, -0.02) == "REVERTS" and sq.verdict_b(-3.0, -0.01, 0.02) == "NEITHER" and sq.verdict_b(float("nan"), 0.01, 0.02) == "NEITHER"


def _world(seed=7, n=36, pre=36, per_fold=30):
    """A small planted market: n coins, `pre` days of history, then `per_fold` days of F1 and of F2. A coin whose day before had a wide
    range climbs +45 % between 06:00 and 18:00 on six of ten such days and keeps it."""
    rng = np.random.default_rng(seed)
    start = pd.Timestamp("2023-11-01", tz=UTC)
    f1 = pd.date_range(start + pre * sq.DAY, periods=per_fold, freq="D")
    f2 = pd.date_range(f1[-1] + 3 * sq.DAY, periods=per_fold, freq="D")
    end = f2[-1] + 2 * sq.DAY
    bars, fund, oi, D = [], [], [], []
    for i in range(n):
        s = f"C{i:02d}"
        b = _bars(s, start, end, seed * 100 + i, 10.0 + i).set_index("open_time")
        mult = pd.Series(1.0, index=b.index)
        for d in [*f1, *f2]:
            if rng.uniform() < 0.15:                                                # a wide day BEFORE d …
                b.loc[d - sq.DAY + pd.Timedelta(hours=3), "high"] *= 1.25
                if rng.uniform() < 0.6:                                             # … and then the squeeze on d: a climb, not a step
                    mult *= 1 + 0.45 * np.clip((b.index - (d + pd.Timedelta(hours=6))) / pd.Timedelta(hours=12), 0, 1)
        for k in ("open", "high", "low", "close"):
            b[k] = b[k] * (mult.shift(1).fillna(1.0) if k == "open" else mult)
        b["high"] = np.maximum(b["high"], b[["open", "close"]].max(axis=1))
        bars.append(b.reset_index())
        t8 = pd.date_range(start, end, freq="8h", inclusive="left")
        fund.append(pd.DataFrame({"symbol": s, "ts": t8 + pd.Timedelta(milliseconds=4), "rate": rng.normal(0.0001, 0.0002, len(t8))}))
        oi.append(pd.DataFrame({"symbol": s, "ts": b.index, "oi": rng.uniform(900, 1100, len(b))}))
        D.append(pd.concat([pd.DataFrame({"list": "members" if i < n // 2 else "next sixty", "fold": f, "symbol": s, "day": days}) for f, days in (("F1", f1), ("F2", f2))]))
    return pd.concat(D, ignore_index=True), pd.concat(bars, ignore_index=True), pd.concat(fund, ignore_index=True), pd.concat(oi, ignore_index=True)


def test_the_whole_read_on_a_planted_world_once_and_a_void_keeps_nothing(tmp_path, monkeypatch, capsys):
    _plan(tmp_path, monkeypatch)
    world = _world()
    gate = sq.read(world, expect=False)
    out = capsys.readouterr().out
    v = json.loads((sq.R_OUT / "validity.json").read_text())
    assert v["status"] == "PASS" and v["causal_gap"] == 0.0 and v["walk_ok"] and v["counts"]["name_days"] == 36 * 60 and v["guard"]["written"] <= v["f2_outcome_built"]
    assert gate["a"]["squeeze_days_F1"] >= sq.MIN_SQ and gate["a"]["squeeze_days_F2"] >= sq.MIN_SQ
    assert gate["a"]["verdict"] in ("SEEN", "NOT DETECTABLE") and gate["a"]["lift"] > 2 and gate["a"]["flagged"] == 6 * 30       # the planted wide day is seen
    assert gate["b"]["verdict"] in ("CONTINUES", "NEITHER") and gate["b"]["triggers"] >= 60 and gate["b"]["mean_c"] > 0.02          # the planted squeeze goes on after +20 %
    g = json.loads(sq.GUARD_FILE.read_text())
    assert g["coef"][2] > 0 and sq._md5(sq.GUARD_FILE) == gate["a"]["guard_md5"] == sq._md5(sq.R_OUT / "guard.json")
    led = pd.read_csv(sq.bt.READS)
    assert list(led["registration"]) == ["R103", "R103"] and list(led["fold"]) == ["F1", "F2"]
    assert "R103 (A):" in out and "R103 (B):" in out and "### (d) a blind short" in (sq.R_OUT / "read.md").read_text() and "### (e)" in out and "Traceback" not in out
    days = pd.read_parquet(sq.R_OUT / "days.parquet")
    assert len(days) == v["counts"]["stop_part"] and {"r", "x_ret_1d", "score", "flag", "c_20", "fill_20"} <= set(days.columns)
    with pytest.raises(SystemExit, match="once"):
        sq.read(world, expect=False)

    (tmp_path / "second").mkdir()
    _plan(tmp_path / "second", monkeypatch)
    with pytest.raises(SystemExit) as e:                                            # the planted world is not the registration's counted name-days
        sq.read(world, expect=True)
    assert e.value.code == 2 and not sq.GUARD_FILE.exists() and not (sq.R_OUT / "gate.json").exists() and not sq.bt.READS.exists()
    assert json.loads((sq.R_OUT / "validity.json").read_text())["status"] == "FAIL" and "VOID" in (sq.R_OUT / "read.md").read_text()
    assert "R103 (A)" not in capsys.readouterr().out


def test_few_squeeze_days_fit_nothing_and_keep_no_guard(tmp_path, monkeypatch):
    _plan(tmp_path, monkeypatch)
    monkeypatch.setattr(sq, "MIN_SQ", 10_000)
    gate = sq.read(_world(seed=8, per_fold=20), expect=False)
    assert gate["a"]["verdict"] == "NOT DETECTABLE BY COUNT" and gate["a"]["guard_md5"] is None and "lift" not in gate["a"]
    assert not sq.GUARD_FILE.exists() and not (sq.R_OUT / "guard.json").exists() and gate["b"]["verdict"] in ("CONTINUES", "REVERTS", "NEITHER")


# ---- R104: R103's stop and guard carried forward as described rows --------------------------------------------------------------------
def _flat(sym, a, b, px=100.0):
    t = pd.date_range(a, b, freq="5min", inclusive="left", tz=UTC)
    return pd.DataFrame({"symbol": sym, "open_time": t, "open": px, "high": px * 1.001, "low": px * 0.999, "close": px, "volume": 1.0}).set_index("open_time")


def test_the_stop_on_a_position_is_against_each_days_mark_on_the_books_clock_and_ends_it():
    T = lambda x: pd.Timestamp(x, tz=UTC)                                            # noqa: E731
    b = _flat("A", "2026-10-01", "2026-10-06")
    b.loc[T("2026-10-02 00:00"), "high"] = 130.0                                    # the entry day's MARK bar (it opens at 00:00): never a trigger
    b.loc[T("2026-10-02 23:55"):, ["open", "high", "low", "close"]] = [112.0, 112.1, 111.9, 112.0]       # +12 % by the next mark
    b.loc[T("2026-10-03 09:00"), "high"] = 125.0                                    # +25 % on the ENTRY price, +11.6 % on day two's mark: no trigger
    b.loc[T("2026-10-03 15:00"), "high"] = 135.0                                    # ≥ 112 × 1.20 = 134.4: the trigger, on day two (k = 1)
    b.loc[T("2026-10-03 15:05"), "open"] = 133.0                                    # the fill, one bar late
    b.loc[T("2026-10-04 12:00"), "high"] = 160.0                                    # day three would trigger again: the position has ended
    b.loc[T("2026-10-05 00:00"), "close"] = 120.0                                   # R99's exit: the close stamped 10-05 00:05
    fills = pd.DataFrame({"symbol": ["A"], "side": [-1], "entry_t": [T("2026-10-02 00:05")], "exit_t": [T("2026-10-05 00:05")], "entry_px": [100.0], "exit_px": [120.0], "gross_bps": [-2000.0], "hedged_net_bps": [-2010.0]})
    P = sq.position_days(fills)
    assert list(P["k"]) == [0, 1, 2] and list(P["day"]) == [T("2026-10-02"), T("2026-10-03"), T("2026-10-04")]
    f, Wd, chk = sq.stop_rows(fills, b.reset_index())
    assert chk == {"positions": 1, "position_days": 3, "days_without_a_mark": 0, "entry_is_the_books": True, "exit_is_the_books": True, "walk_ok": True}
    assert list(Wd["entry"]) == [100.0, 112.0, 112.0] and pd.isna(Wd.loc[0, "trig_t_20"]) and Wd.loc[1, "trig_t_20"] == T("2026-10-03 15:00")
    assert f.loc[0, "stopped_20"] and f.loc[0, "stop_day_20"] == 1 and f.loc[0, "fill_20"] == 133.0
    assert f.loc[0, "eff_20"] == pytest.approx((120.0 - 133.0) / 100.0 * 1e4)       # the stop COST 13 % of the notional here: bought at 133, the book left at 120
    assert f.loc[0, "stopped_10"] and f.loc[0, "stop_day_10"] == 0 and not f.loc[0, "stopped_50"] and f.loc[0, "eff_50"] == 0.0     # +10 %: day one's 23:55 bar (112.1 ≥ 110)
    S = sq.s_table(f).set_index("stop")
    assert S.loc["+20%", "stopped"] == 1 and S.loc["+20%", "the worst position, gross bps"] == pytest.approx(-2000.0) and S.loc["+20%", "the same with the stop"] == pytest.approx(-3300.0)
    wrong = fills.assign(entry_px=101.0)                                            # not the book's mark: the row must say so
    assert not sq.stop_rows(wrong, b.reset_index())[2]["entry_is_the_books"]
    with pytest.raises(ValueError, match="whole number of days"):
        sq.position_days(fills.assign(exit_t=T("2026-10-05 01:05")))


def _forward_world(tmp_path, monkeypatch, heading="### R104 — R103's STOP and GUARD (REGISTERED 2026-11-28)", r99=True):
    plan = tmp_path / "PLAN.md"
    plan.write_text(f"# plan\n\n{heading}\n")
    monkeypatch.setattr(sq.bt, "PLAN", plan)
    monkeypatch.setattr(sq.bt, "READS", tmp_path / "reads.csv")
    monkeypatch.setattr(sq, "F_OUT", tmp_path / "r104")
    monkeypatch.setattr(sq, "GUARD_FILE", tmp_path / "guard.json")
    sq.GUARD_FILE.write_text(json.dumps({"registration": "R103", "inputs": list(sq.INPUTS), "coef": [0.8, 1.4, 2.4, 0.0, -0.4], "intercept": -7.0}))
    monkeypatch.setattr(sq, "GUARD_MD5", sq._md5(sq.GUARD_FILE))
    if r99:
        pd.DataFrame({"read_at": ["x"], "registration": ["R99"], "fold": ["F6"], "strategy": ["s"], "params": ["{}"]}).to_csv(sq.bt.READS, index=False)
    D, bars, fund, oi = _world(seed=11, n=24, per_fold=30)
    D = D[D["fold"] == "F2"]
    days = sorted(D["day"].unique())
    lst = tmp_path / "members.csv"
    pd.DataFrame({"block": pd.Timestamp(days[0]).strftime("%Y-%m-%d"), "symbol": sorted(D["symbol"].unique())}).to_csv(lst, index=False)
    close = bars.set_index(["symbol", "open_time"])["close"]
    rng, rows = np.random.default_rng(5), []
    for d in days[:-4]:
        for s in rng.choice(sorted(D["symbol"].unique()), 3, replace=False):
            n = int(rng.integers(1, 4))
            e, x = close[(s, pd.Timestamp(d))], close[(s, pd.Timestamp(d) + n * sq.DAY)]
            rows.append({"symbol": s, "side": -1, "entry_t": pd.Timestamp(d) + sq.FIVE, "exit_t": pd.Timestamp(d) + n * sq.DAY + sq.FIVE, "entry_px": e, "exit_px": x, "gross_bps": -(x / e - 1) * 1e4, "hedged_net_bps": -(x / e - 1) * 1e4 - 20})
    fills, gate = tmp_path / "fills.parquet", tmp_path / "gate.json"
    pd.DataFrame(rows).to_parquet(fills, index=False)
    gate.write_text("{}")
    return dict(world=(bars, fund, oi), fills=fills, gate=gate, start=pd.Timestamp(days[0]), end=pd.Timestamp(days[-1]) + 2 * sq.DAY, lst=lst, hedge_bps=4.0), len(rows), len(days)


def test_the_forward_rows_come_after_r99_once_and_decide_nothing(tmp_path, monkeypatch, capsys):
    kw, n_pos, n_days = _forward_world(tmp_path, monkeypatch)
    out = sq.forward(**kw)
    v = json.loads((sq.F_OUT / "validity.json").read_text())
    assert v["status"] == "PASS" and v["S"]["entry_is_the_books"] and v["S"]["exit_is_the_books"] and v["N"]["causal_gap"] == 0.0 and v["N"]["walk_ok"] and v["positions"] == n_pos
    S = pd.DataFrame(out["S"]).set_index("stop")
    assert list(S.index) == ["+10%", "+15%", "+20%", "+30%", "+50%"] and (S["positions"] == n_pos).all() and S.loc["+20%", "stopped"] >= 1 and S.loc["+10%", "stopped"] >= S.loc["+30%", "stopped"]
    assert (S["the same with the stop"] >= S["the worst position, gross bps"] - 1e-9).all() or S.loc["+20%", "stopped"] > 0
    G = pd.DataFrame(out["G"]).set_index("the entry day")
    assert G["positions"].sum() == n_pos and G["of the book's ten worst"].sum() == 10 and G.loc["flagged", "positions"] >= 1
    assert out["N_A"]["flagged"] == sq.FLAGS_F6 * out["N_A"]["days"] and out["N_A"]["days"] == n_days and out["N_B"]["triggers"] >= 10 and "F6" in out["N_B"]
    assert out["decides"].startswith("nothing") and not sq.bt.READS.read_text().count("R104")          # no ledger row: no gate
    text = (sq.F_OUT / "rows.md").read_text()
    assert "## (S)" in text and "## (G)" in text and "## (N-A)" in text and "## (N-B)" in text and "VOID" not in text and "\\n" not in text
    with pytest.raises(SystemExit, match="once"):
        sq.forward(**kw)


def test_the_forward_guard_refuses_a_draft_a_missing_r99_row_and_another_guard_file(tmp_path, monkeypatch):
    kw, _, _ = _forward_world(tmp_path, monkeypatch, heading="### R104 — DRAFT (NOT registered)")
    with pytest.raises(SystemExit, match="DRAFT"):
        sq.forward(**kw)
    kw, _, _ = _forward_world(tmp_path, monkeypatch, r99=False)
    sq.bt.READS.unlink(missing_ok=True)
    with pytest.raises(SystemExit, match="after R99"):
        sq.forward(**kw)
    kw, _, _ = _forward_world(tmp_path, monkeypatch)
    monkeypatch.setattr(sq, "GUARD_MD5", "0" * 32)
    with pytest.raises(SystemExit, match="frozen guard"):
        sq.forward(**kw)
    assert not (sq.F_OUT / "rows.json").exists()


def test_few_squeeze_days_forward_say_too_few_to_read(tmp_path, monkeypatch):
    kw, _, _ = _forward_world(tmp_path, monkeypatch)
    monkeypatch.setattr(sq, "MIN_SQ", 10_000)
    out = sq.forward(**kw)
    assert out["N_A"]["readable"] is False and "too few to read" in (sq.F_OUT / "rows.md").read_text()
