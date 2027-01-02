"""R112 (ft2/tradfi.py, `wkcheck | wkread`): a US stock perpetual 30 bps or more from its own day's distance to the vendors' index on a
weekday, faded for an hour as a taker — the signal, the one bar of latency, the one-position rule, the halves, the data lines, the
decomposition, the statistic and the bar, a planted comeback that clears both halves, a planted lead that does not and whose held-out
half is never priced, the voids before any mean, the guards — on planted bars."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ft2 import tradfi as tf

NAMES = [f"W{i}USDT" for i in range(6)]
START, STOP = pd.Timestamp("2026-06-01", tz="UTC"), pd.Timestamp("2026-07-25", tz="UTC")
A = 45.0                                                                                          # a planted distance, bps
M5 = pd.Timedelta(minutes=5)


def ts(s):
    return pd.Timestamp(s, tz="UTC")


def frames(lp: dict, li: dict, t: pd.DatetimeIndex, vol: float = 5e4):
    perp = pd.concat([pd.DataFrame({"symbol": s, "open_time": t, "close": np.exp(v), "high": np.exp(v) * 1.0005, "low": np.exp(v) * 0.9995, "volume": 1e3, "quote_volume": vol})
                      for s, v in lp.items()], ignore_index=True)
    index = pd.concat([pd.DataFrame({"symbol": s, "open_time": t, "close": np.exp(v)}) for s, v in li.items()], ignore_index=True)
    stamps = pd.date_range(t[0] - pd.Timedelta(days=3), t[-1] + pd.Timedelta(days=1), freq="4h", tz="UTC")
    fund = pd.concat([pd.DataFrame({"symbol": s, "ts": stamps, "rate": 1e-5}) for s in lp], ignore_index=True)
    nm = pd.DataFrame({"symbol": list(lp), "utype": "EQUITY", "onboard": t[0] - pd.Timedelta(days=30)})
    return nm, perp, index, fund


def planted(kind: str, seed: int = 11):
    """Six names on 5m bars. An event every ~50 bars, its sign drawn: `back` — the perpetual steps A away from the index for four bars
    and returns (its own error); `lead` — the perpetual steps A for good and the index follows four bars later; `on` — the perpetual
    steps A, then 30 more six bars later, the index follows after eight."""
    rng = np.random.default_rng(seed)
    t = pd.date_range(START, STOP, freq="5min", tz="UTC", inclusive="left")
    lp, li = {}, {}
    for s in NAMES:
        base = np.log(100.0) + np.cumsum(rng.normal(0, 1e-5, len(t)))
        p, i = base + rng.normal(0, 1e-5, len(t)), base.copy()
        k = 300 + int(rng.integers(0, 40))
        while k < len(t) - 40:
            sg = rng.choice([-1.0, 1.0]) * A / 1e4
            if kind == "back":
                p[k:k + 4] += sg
            elif kind == "lead":
                p[k:] += sg
                i[k + 4:] += sg
            else:
                p[k:] += sg
                p[k + 6:] += sg * 30.0 / A
                i[k + 8:] += sg * (1 + 30.0 / A)
            k += 45 + int(rng.integers(0, 12))
        lp[s], li[s] = p, i
    return frames(lp, li, t)


def wire(monkeypatch, tmp_path, world):
    nm, perp, index, fund = world
    calls = []

    def fr(cut=None):
        calls.append(cut)
        if cut is None:
            return nm, perp, index, fund
        return nm, perp[perp.open_time < cut].reset_index(drop=True), index[index.open_time < cut].reset_index(drop=True), fund[fund.ts <= cut + tf.WN_TOL].reset_index(drop=True)

    def costs(p, coef=None):
        return p.assign(day=p.open_time.dt.normalize())[["symbol", "day"]].drop_duplicates().assign(leg=1.3)

    audit = tmp_path / "audit_weekday_cells.parquet"
    tf.weekday_cells(perp, index, nm).to_parquet(audit, index=False)
    plan_md = tmp_path / "PLAN.md"
    plan_md.write_text("### R112 — REGISTERED 2027-01-02 (a planted heading)\n")
    monkeypatch.setattr(tf, "wk_frames", fr)
    monkeypatch.setattr(tf, "cost_rows", costs)
    monkeypatch.setattr(tf, "R112", tmp_path / "r112")
    monkeypatch.setattr(tf, "PLAN_MD", plan_md)
    monkeypatch.setattr(tf, "WK_AUDIT", audit)
    monkeypatch.setattr(tf, "WK_AUDIT_MD5", hashlib.md5(audit.read_bytes()).hexdigest())
    monkeypatch.setenv("FT2_COMMIT", "planted")
    return calls


@pytest.fixture(scope="module")
def world_back():
    return planted("back")


@pytest.fixture(scope="module")
def world_lead():
    return planted("lead")


def one(events, vol=None, fund_edit=None, t0="2026-06-08", t1="2026-06-13"):
    """One name, a flat index at 100, the perpetual on it but for the `events` {bar's open time: (bps, bars it lasts)}."""
    t = pd.date_range(t0, t1, freq="5min", tz="UTC", inclusive="left")
    pos = pd.Series(np.arange(len(t)), index=t)
    p = np.full(len(t), np.log(100.0))
    for when, (bps, bars) in events.items():
        k = pos[ts(when)]
        p[k:k + bars] += bps / 1e4
    nm, perp, index, fund = frames({"ONEUSDT": p}, {"ONEUSDT": np.full(len(t), np.log(100.0))}, t)
    if vol:
        for when, v in vol.items():
            perp.loc[perp.open_time == ts(when), "quote_volume"] = v
    if fund_edit:
        fund = fund_edit(fund)
    return nm, perp, index, fund, tf.weekday_cells(perp, index, nm)


def test_the_signal_the_one_bar_of_latency_and_the_hold():
    nm, perp, index, fund, c = one({"2026-06-10 15:00": (40.0, 3), "2026-06-11 15:00": (-40.0, 3), "2026-06-11 18:00": (29.0, 3), "2026-06-12 09:00": (350.0, 2)})
    p, cnt = tf.wk_plan(c, fund)
    assert list(p.ts) == [ts("2026-06-10 15:00"), ts("2026-06-11 15:00")]                          # 29 is no signal; 350 is a vendor's print, no signal
    assert list(p.te) == [ts("2026-06-10 15:05"), ts("2026-06-11 15:05")] and list(p.tx) == [ts("2026-06-10 16:05"), ts("2026-06-11 16:05")]
    assert list(p.side) == [-1.0, 1.0] and list(p.g) == [1.0, -1.0] and np.allclose(p.dev, [40.0, -40.0], atol=0.5)
    assert cnt["signals"] == 6 and cnt["signals_without_a_position"]["the name holds a position"] == 4 and cnt["positions"] == 2
    assert not ({"pe", "px", "r", "dev_e"} & set(p.columns))                                       # the plan carries no price
    q = tf.wk_labels(p, c, perp, index)
    # in at the close of the NEXT bar (still 40 rich), out an hour later (back on the index): the short earns the 40, the long the 40
    assert np.allclose(q.pe, [100 * np.exp(40e-4), 100 * np.exp(-40e-4)]) and np.allclose(q.px, 100.0) and np.allclose(q.r, [-40.0, 40.0])
    assert np.allclose(q.side * q.r, 40.0) and np.allclose(q.ri, 0.0)
    assert np.allclose(q.r15, [-40.0, 40.0])                                                       # 15 minutes after the entry bar it was already back
    assert list(p.day) == [pd.Timestamp("2026-06-10").date(), pd.Timestamp("2026-06-11").date()]


def test_one_position_a_name_at_a_time_to_the_bar():
    # a distance that stands for 14 bars: signals at 15:00 … 16:05; the position of 15:00 exits at the bar that opens 16:05 — which may signal again
    nm, perp, index, fund, c = one({"2026-06-10 15:00": (40.0, 14)})
    p, cnt = tf.wk_plan(c, fund)
    assert list(p.ts) == [ts("2026-06-10 15:00"), ts("2026-06-10 16:05")]
    assert cnt["signals"] == 14 and cnt["signals_without_a_position"]["the name holds a position"] == 12
    # a signal that makes no position takes nothing: the first signal's exit bar did not trade, the next bar's signal opens the position
    nm, perp, index, fund, c = one({"2026-06-10 15:00": (40.0, 3)}, vol={"2026-06-10 16:05": 0.0})
    p, cnt = tf.wk_plan(c, fund)
    assert list(p.ts) == [ts("2026-06-10 15:05")] and cnt["signals_without_a_position"]["the entry or exit bar did not trade"] == 1
    assert cnt["signals_without_a_position"]["the name holds a position"] == 1


def test_the_halves_and_the_shut_hours():
    nm, perp, index, fund, c = one({"2026-06-10 21:40": (40.0, 1), "2026-06-10 23:30": (40.0, 1), "2026-06-11 00:30": (40.0, 1), "2026-06-12 23:30": (40.0, 1)})
    cut = ts("2026-06-11 00:00")
    p, cnt = tf.wk_plan(c, fund, stop=cut)
    # 21:40 exits at the bar that opens 22:45; 23:30 would exit past the half; 00:30 is not this half's signal
    assert list(p.ts) == [ts("2026-06-10 21:40")] and cnt["signals"] == 2 and cnt["signals_without_a_position"]["the exit bar opens past the half"] == 1
    assert tf.wk_plan(c, fund, stop=ts("2026-06-10 22:50"))[1]["positions"] == 1                    # to the bar: the exit bar opens before the cut
    assert tf.wk_plan(c, fund, stop=ts("2026-06-10 22:45"))[1]["positions"] == 0                    # … and at it, it is past the half
    p2, cnt2 = tf.wk_plan(c, fund, start=cut)
    # Friday 23:30 UTC = 19:30 New York: the exit bar opens after 20:00, in the weekend's shut hours — no position
    assert list(p2.ts) == [ts("2026-06-11 00:30")] and cnt2["signals"] == 2
    assert cnt2["signals_without_a_position"]["the entry or exit bar is missing or in a shut part"] == 1
    # the plan of the first half is the same on a frame that ends at the cut
    nm_, perp_, index_, fund_ = nm, perp[perp.open_time < cut], index[index.open_time < cut], fund[fund.ts <= cut + tf.WN_TOL]
    p3, cnt3 = tf.wk_plan(tf.weekday_cells(perp_, index_, nm_), fund_, stop=cut)
    assert p3.equals(p) and cnt3 == cnt


def test_the_data_lines():
    ev = {"2026-06-10 15:00": (40.0, 1)}
    # a bar beyond 300 bps is no price: the exit bar stands 350 off
    nm, perp, index, fund, c = one({**ev, "2026-06-10 16:05": (350.0, 1)})
    assert tf.wk_plan(c, fund)[1]["signals_without_a_position"]["the entry or exit bar stands beyond 300 bps"] == 1
    # a funding hole: the stamp due inside the hold (16:00) is missing
    nm, perp, index, fund, c = one(ev, fund_edit=lambda f: f[f.ts != ts("2026-06-10 16:00")])
    p, cnt = tf.wk_plan(c, fund)
    assert len(p) == 0 and cnt["signals_without_a_position"]["a funding hole"] == 1 and list(p.columns) == tf.WK_COLS
    # a dividend settlement 20 hours before the signal: two stamps within a minute
    twin = lambda f: pd.concat([f, pd.DataFrame({"symbol": "ONEUSDT", "ts": [ts("2026-06-09 20:00:30")], "rate": 1e-3})], ignore_index=True)
    nm, perp, index, fund, c = one(ev, fund_edit=twin)
    assert tf.wk_plan(c, fund)[1]["signals_without_a_position"]["a dividend settlement"] == 1
    nm, perp, index, fund, c = one({"2026-06-11 15:00": (40.0, 1)}, fund_edit=twin)                 # 43 hours before: not this signal's
    assert tf.wk_plan(c, fund)[1]["positions"] == 1
    # a name without funding rows is out, never priced at zero
    nm, perp, index, fund, c = one(ev)
    assert tf.wk_plan(c, fund[fund.symbol == "none"])[1]["signals_without_a_position"]["a funding hole"] == 1
    # a distance of ONE bar is gone at the entry (the bar of latency): a position, and nothing earned
    p, _ = tf.wk_plan(c, fund)
    assert np.allclose(tf.wk_labels(p, c, perp, index).r, 0.0)
    # the pricing: the two legs, the settlement inside the hold (16:00, 0.1 bps) on a long's side
    nm, perp, index, fund, c = one({"2026-06-10 15:00": (40.0, 3)})
    p, _ = tf.wk_plan(c, fund)
    legs = pd.DataFrame({"symbol": "ONEUSDT", "day": [ts("2026-06-10")], "leg": [1.5]})
    q = tf.wk_returns(tf.wk_price(tf.wk_labels(p, c, perp, index), legs, fund))
    assert np.allclose(q.legs, 3.0) and np.allclose(q.fund, 0.1) and list(q.nocost) == [0]
    assert np.allclose(q.gross, 40.0) and np.allclose(q.net_fee, 30.0) and np.allclose(q.net, 40.0 - 10.0 - 3.0 + 0.1)          # the short receives the funding


def test_the_decomposition_says_who_closed_the_distance():
    t = pd.date_range("2026-06-08", "2026-06-13", freq="5min", tz="UTC", inclusive="left")
    k = int(np.flatnonzero(t == ts("2026-06-10 15:00"))[0])
    for who, perp_share, index_share, gross in (("perp", 1.0, 0.0, 40.0), ("index", 0.0, 1.0, 0.0)):
        p, i = np.full(len(t), np.log(100.0)), np.full(len(t), np.log(100.0))
        p[k:] += 40e-4
        if who == "perp":
            p[k + 4:] -= 40e-4                                                                     # the perpetual comes back
        else:
            i[k + 4:] += 40e-4                                                                     # the index goes to it
        nm, perp, index, fund = frames({"ONEUSDT": p}, {"ONEUSDT": i}, t)
        c = tf.weekday_cells(perp, index, nm)
        plan, _ = tf.wk_plan(c, fund)
        assert len(plan) == 1
        q = tf.wk_returns(tf.wk_price(tf.wk_labels(plan, c, perp, index), pd.DataFrame({"symbol": "ONEUSDT", "day": [ts("2026-06-10")], "leg": [1.0]}), fund))
        d = tf.wk_stats(q)["decomposition"]
        assert abs(d["share_closed_by_the_perpetual"] - perp_share) < 0.02 and abs(d["share_closed_by_the_index"] - index_share) < 0.02
        assert abs(d["share_still_open_at_the_exit"]) < 0.02 and abs(q.gross.iloc[0] - gross) < 0.1


def _positions(net_by_day: dict, gross_add: float = 13.0):
    rows = []
    for d, v in net_by_day.items():
        for x in v:
            rows.append({"symbol": "X", "day": pd.Timestamp(d).date(), "net": x, "gross": x + gross_add, "net_fee": x + gross_add - 10.0, "g": 1.0, "dev_e": 35.0, "dev_x": 5.0,
                         "r": -(x + gross_add), "ri": 0.0})
    return pd.DataFrame(rows)


def test_the_statistic_and_the_bar():
    p = _positions({"2026-06-01": [10.0, 30.0], "2026-06-02": [5.0], "2026-06-03": [15.0, 15.0, 15.0], "2026-06-04": [8.0]})
    s = tf.wk_stats(p)
    d = np.array([20.0, 5.0, 15.0, 8.0])
    assert s["positions"] == 7 and s["days"] == 4 and abs(s["M_net"] - 98.0 / 7) < 1e-9 and abs(s["day_mean_net"] - 12.0) < 1e-9
    assert abs(s["se_d"] - d.std(ddof=1) / 2) < 1e-9 and abs(s["t_d"] - 12.0 / (d.std(ddof=1) / 2)) < 1e-9
    assert abs(tf.wk_mde(p) - 2.8 * np.sqrt((d ** 2).sum()) / 4) < 1e-9                             # the zero-mean standard error: no sign in it
    assert abs(tf.wk_mde(p.assign(net=-p.net)) - tf.wk_mde(p)) < 1e-9
    assert abs(s["half1_gross"] - 28.0) < 1e-9 and abs(s["half2_gross"] - (28.0 * 3 + 21.0) / 4) < 1e-9          # the first two days, then the rest
    assert tf.verdict112(s) == "CLEARS"
    assert tf.verdict112({**s, "t_d": 1.99}) == "NOT DETECTABLE" and tf.verdict112({**s, "half2_gross": -0.1}) == "NOT DETECTABLE"
    assert tf.verdict112({**s, "M_net": -1.0}) == "NOT DETECTABLE"                                 # a negative net with a positive gross: inside the cost
    assert tf.verdict112({**s, "M_net": -20.0, "M_gross": -7.0, "t_d_gross": -2.1}) == "THE PERPETUAL LEADS"
    assert tf.verdict112({**s, "M_net": -20.0, "M_gross": -7.0, "t_d_gross": -1.9}) == "NOT DETECTABLE"
    three = tf.wk_stats(_positions({"2026-06-01": [1.0], "2026-06-02": [2.0], "2026-06-03": [3.0]}))          # three days: the first half is two of them
    assert abs(three["half1_gross"] - 14.5) < 1e-9 and abs(three["half2_gross"] - 16.0) < 1e-9
    one_day = tf.wk_stats(_positions({"2026-06-01": [1.0, 2.0]}))
    assert tf.verdict112(one_day) == "NOT DETECTABLE"                                              # no standard error, no word


def test_a_planted_comeback_clears_both_halves(world_back, monkeypatch, tmp_path, capsys):
    calls = wire(monkeypatch, tmp_path, world_back)
    with pytest.raises(SystemExit, match="no passed label-free check"):
        tf.wkread()
    tf.wkcheck()
    ck = json.loads((tmp_path / "r112" / "check.json").read_text())
    assert ck["pass"] and ck["validity_1"]["ok"] and ck["validity_1"]["max_abs_diff_dev"] == 0.0
    assert ck["halves"]["first"]["positions"] > 300 and ck["halves"]["held_out"]["positions"] > 100
    assert ck["halves"]["first"]["last_exit_bar"] < "2026-07-01" and ck["halves"]["held_out"]["first_signal"] >= "2026-07-01"
    assert "M_net" not in json.dumps(ck) and "gross" not in json.dumps(ck)                         # the check writes no return
    out = capsys.readouterr().out
    assert "PASS" in out and "NOT PASSED" not in out
    tf.wkread()
    rec = json.loads((tmp_path / "r112" / "read.json").read_text())
    assert rec["verdict"] == "CLEARS IN BOTH HALVES"
    f, h = rec["first"], rec["held_out"]
    assert f["positions"] == ck["halves"]["first"]["positions"] and h["positions"] == ck["halves"]["held_out"]["positions"]
    assert abs(f["M_gross"] - A) < 2.0 and abs(f["M_net"] - (A - 10.0 - 2.6)) < 2.0 and f["t_d"] > 10      # the planted 45 comes back whole: gross 45, net 45 − 10 − 2.6
    assert f["decomposition"]["share_closed_by_the_perpetual"] > 0.9 and abs(f["decomposition"]["share_closed_by_the_index"]) < 0.1
    d = f["described"]
    assert d["net_at_a_fee_of_4.0_a_side"] == round(f["M_net"] + 2.0, 1)
    assert d["other_signals (each its own chain of positions)"]["|dev| >= 40"]["positions"] > 300
    assert d["other_signals (each its own chain of positions)"]["20 <= |dev| < 30"]["positions"] == 0
    assert abs(d["the_holds_first_15_minutes"]["M_gross_to_15_min"] - A) < 2.0
    assert sum(v["positions"] for v in d["by_part"].values()) == f["positions"]
    assert d["leveraged_funds (KORU, SNXX, SOXL, SOXS)"]["positions"] == 0 and d["the_other_names"]["positions"] == f["positions"]
    assert calls == [None, tf.SPLIT112, None]                                                      # the check; the first half's frame ends at the split; then the whole
    out = capsys.readouterr().out
    assert out.index("the MDE, before M") < out.index("net of all")
    with pytest.raises(SystemExit, match="is READ"):
        tf.wkread()
    with pytest.raises(SystemExit, match="is READ"):
        tf.wkcheck()


def test_a_planted_lead_does_not_clear_and_the_held_out_half_is_never_priced(world_lead, monkeypatch, tmp_path):
    calls = wire(monkeypatch, tmp_path, world_lead)
    tf.wkcheck()
    priced = []
    real = tf.wk_labels
    monkeypatch.setattr(tf, "wk_labels", lambda p, c, perp, index: (priced.append(perp.open_time.max()), real(p, c, perp, index))[1])
    tf.wkread()
    rec = json.loads((tmp_path / "r112" / "read.json").read_text())
    f = rec["first"]
    assert rec["verdict"] == f["verdict"] == "NOT DETECTABLE" and isinstance(rec["held_out"], str) and rec["held_out"].startswith("NOT READ")
    assert abs(f["M_gross"]) < 2.0 and f["M_net"] < -10.0                                          # the perpetual does not come back: the fade pays its costs
    assert f["decomposition"]["share_closed_by_the_index"] > 0.9 and abs(f["decomposition"]["share_closed_by_the_perpetual"]) < 0.1
    assert calls == [None, tf.SPLIT112] and all(t < tf.SPLIT112 for t in priced)                   # no frame past the split after the check, no price past it
    assert not (tmp_path / "r112" / "held_out_positions.parquet").exists()


def test_a_planted_continuation_reads_the_perpetual_leads(monkeypatch, tmp_path):
    wire(monkeypatch, tmp_path, planted("on", seed=5))
    tf.wkcheck()
    tf.wkread()
    rec = json.loads((tmp_path / "r112" / "read.json").read_text())
    assert rec["verdict"] == "THE PERPETUAL LEADS" and rec["first"]["M_gross"] < -20.0 and isinstance(rec["held_out"], str)


def test_the_voids_before_any_mean_and_the_guards(world_lead, monkeypatch, tmp_path, capsys):
    wire(monkeypatch, tmp_path, world_lead)
    tf.wkcheck()
    chk = tmp_path / "r112" / "check.json"
    ck = json.loads(chk.read_text())
    # the plan is not the check's: void, nothing written
    chk.write_text(json.dumps({**ck, "halves": {**ck["halves"], "first": {**ck["halves"]["first"], "positions": ck["halves"]["first"]["positions"] + 1}}}))
    with pytest.raises(SystemExit, match="VOID before M — the first half's plan"):
        tf.wkread()
    chk.write_text(json.dumps(ck))
    # the cells are not the audit's file: a bar of the audit moved by 1e-6 bps
    a = pd.read_parquet(tf.WK_AUDIT)
    a.loc[5000, "dist"] += 1e-6
    a.to_parquet(tf.WK_AUDIT, index=False)
    monkeypatch.setattr(tf, "WK_AUDIT_MD5", hashlib.md5(tf.WK_AUDIT.read_bytes()).hexdigest())
    with pytest.raises(SystemExit, match="VOID before M — the cells are not the audit's file"):
        tf.wkread()
    assert not (tmp_path / "r112" / "read.json").exists() and "net of all" not in capsys.readouterr().out
    # another file under the audit's name: the md5 is not the registered one
    monkeypatch.setattr(tf, "WK_AUDIT_MD5", "0" * 32)
    tf.wkcheck()
    assert not json.loads(chk.read_text())["pass"] and "NOT PASSED" in capsys.readouterr().out
    with pytest.raises(SystemExit, match="no passed label-free check"):
        tf.wkread()
    # the guards: no commit, a draft
    monkeypatch.delenv("FT2_COMMIT", raising=False)
    with pytest.raises(SystemExit, match="FT2_COMMIT"):
        tf.wkcheck()
    monkeypatch.setenv("FT2_COMMIT", "x")
    draft = tmp_path / "draft.md"
    draft.write_text("### R112 — DRAFT 2026-12-08, NOT REGISTERED\n")
    monkeypatch.setattr(tf, "PLAN_MD", draft)
    for fn in (tf.wkcheck, tf.wkread):
        with pytest.raises(SystemExit, match="a draft is not coded against or read"):
            fn()


def test_the_registration_is_in_the_plan_and_the_constants_are_its():
    text = (Path(__file__).resolve().parents[1] / "docs" / "PLAN.md").read_text()                  # not `tf.PLAN_MD`: a relative path, and the suite's cwd moves
    assert any(ln.startswith("### R112 — ") and "REGISTERED 2027-01-02 06:05 UTC" in ln for ln in text.splitlines())
    assert tf.WK_SIGNAL == 30.0 and tf.WK_FAR == 300.0 and tf.WK_HOLD == pd.Timedelta(minutes=60) and tf.SPLIT112 == ts("2026-07-01") and tf.T_112 == 2.0
    assert tf.FEE_BPS == 5.0 and tf.NOTIONAL == 10_000 and tf.WK_AUDIT_MD5.startswith("85e71470")
    assert list(tf.wk_session(pd.DatetimeIndex([ts("2026-06-10 23:55"), ts("2026-06-11 00:00")]))) == [pd.Timestamp("2026-06-10").date(), pd.Timestamp("2026-06-11").date()]
