"""R134 (ft2/pm.py, `check | read`): the prediction market's hourly bets on planted worlds — the hours from the registered list (one
market an hour, the halves), the entry print (a BUY of the side's own token, the 20 USD floor, the earliest stamp, the highest price
in its second), the coin read 15 s BEFORE the stamp and never after, the candle files and the cut, the four-number fit, one bet an
hour-mark, the day-clustered statistic and the two-word bar; and the whole step rehearsed: a draft refused, the label-free check (no
price, outcome or result in it), ONE read — a fair market NOT DETECTABLE, a planted long-shot bias PAYS — a second read refused, a
resolution that is not the candle's VOID."""
import functools
import hashlib
import io
import json
import tarfile
import zipfile

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

from ft2 import pm as o

SIG = 2e-5


@functools.lru_cache(maxsize=4)
def _world(nf=400, nj=700, bias=0.0, seed=1, spread=0.005):
    """A random-walk coin on a 1-second grid and, an hour, one market: at each mark one BUY print a side at the TRUE probability (read
    15 s before the stamp) pulled towards one half by `bias` (favourites cheap, long shots dear) plus a spread — and beside each, a SELL
    and an under-the-floor BUY that must never be an entry. The outcome indexes alternate their labels by hour."""
    rng = np.random.default_rng(seed)
    first, last_end = o.SPLIT_S - nf * 3600, o.SPLIT_S + nj * 3600
    t0 = first - 86400 - 120
    close = 100000 * np.exp(np.cumsum(rng.normal(0, SIG, last_end - t0)))
    K = o.Candles(t0, np.concatenate([[close[0]], close[:-1]]), close)
    hrows, T, R = [], {}, {}
    for i in range(nf + nj):
        hs = first + i * 3600
        he, cond = hs + 3600, f"0x{i:05d}"
        labels = ["UP", "DOWN"] if i % 2 == 0 else ["DOWN", "UP"]
        kept = []
        for w in o.windows(hs):
            for idx, lab in enumerate(labels):
                t = w[0] + int(rng.integers(0, 40))
                s = t - o.LAG
                p = norm.cdf(np.log(K.close_end(s) / K.open_at(hs)) / (SIG * np.sqrt(he - s)))
                ps = p if lab == "UP" else 1 - p
                a = float(np.clip(round(0.5 + (1 - bias) * (ps - 0.5) + spread, 3), 0.001, 0.999))
                kept += [[t, "BUY", idx, a, 500.0], [t, "SELL", idx, 0.999, 5000.0], [w[0], "BUY", idx, 0.5, 1.0]]
        T[cond] = dict(cond=cond, h_end=he, pages=1, rows=len(kept), n_cut=0, closed=True, fail=None, kept=sorted(kept, key=lambda x: x[0]))
        R[cond] = {"labels": dict(enumerate(labels)), "win": labels.index("UP" if K.candle_up(hs) else "DOWN")}
        hrows.append(dict(cond=cond, h_end=he, vol=1.0, v2=bool(i >= nf + nj // 2), listed=nf + nj, h_start=hs, half="FIT" if he <= o.SPLIT_S else "JUDGED", day=hs // 86400,
                          month=pd.Timestamp(hs, unit="s", tz="UTC").strftime("%Y-%m")))
    return pd.DataFrame(hrows), T, R, K


def _patch(monkeypatch, tmp_path, world, heading=True):
    H, T, R, K = world
    (tmp_path / "PLAN.md").write_text(("### R134 — REGISTERED 2027-01-02\n" if heading else "### R134 — DRAFT\n"), encoding="utf-8")
    monkeypatch.setattr(o, "PLAN_MD", tmp_path / "PLAN.md")
    monkeypatch.setattr(o, "OUT", tmp_path / "out")
    monkeypatch.setattr(o, "MIN_MARKS", 500)
    monkeypatch.setattr(o, "hours", lambda spec=None: H.copy())
    monkeypatch.setattr(o, "load_trades", lambda path=None: T)
    monkeypatch.setattr(o, "load_resolution", lambda path=None: R)
    monkeypatch.setattr(o, "load_candles", lambda folder=None: (K, {"files": 1, "first_second": K.t0, "last_second": K.t0 + K.n - 1, "candles_at_or_after_the_cut": 0}))
    monkeypatch.setenv("FT2_COMMIT", "planted")


# ---------------------------------------------------------------------------------------------------------------- the hours
def _tgz(path, rows):
    raw = ("\n".join(json.dumps(r) for r in rows) + "\n").encode()
    with tarfile.open(path, "w:gz") as tf:
        ti = tarfile.TarInfo(o.LIST_MEMBER)
        ti.size = len(raw)
        tf.addfile(ti, io.BytesIO(raw))
    return hashlib.md5(path.read_bytes()).hexdigest()


def test_the_hours_are_the_lists_one_market_an_hour(tmp_path):
    iso = lambda s: pd.Timestamp(s, unit="s", tz="UTC").isoformat()                      # noqa: E731
    S = o.SPLIT_S
    v2 = {"feeType": o.V2, "feesEnabled": True}
    rows = [dict(event_id="7", cond="a", end=iso(S), h_end=iso(S), later=False, vol=5.0, fee={}),                     # ends AT the split: FIT
            dict(event_id="7", cond="a", end=iso(S), h_end=iso(S), later=False, vol=5.0, fee={}),                     # the pager's repeat counts once
            dict(event_id="9", cond="b", end=iso(S + 3600), h_end=iso(S + 3600), later=False, vol=5.0, fee=v2),       # starts AT the split: JUDGED
            dict(event_id="8", cond="c", end=iso(S + 3600), h_end=iso(S + 3600), later=False, vol=9.0, fee={}),       # the same hour, larger volume: wins
            dict(event_id="12", cond="d", end=iso(S + 7200), h_end=iso(S + 7200), later=False, vol=None, fee=v2),
            dict(event_id="3", cond="e", end=iso(S + 7200), h_end=iso(S + 7200), later=False, vol=None, fee={}),      # no volume either: the smaller event id
            dict(event_id="4", cond="f", end=iso(o.CUT_S + 3600), later=True, fee={}),                                 # F6's days: never a cell
            dict(event_id="5", cond="g", end=iso(S), h_end=None, later=False, vol=1.0, fee={}),                       # no hour in the slug
            dict(event_id="6", cond=None, end=iso(S), h_end=iso(S - 3600), later=False, vol=1.0, fee={})]
    md5 = _tgz(tmp_path / "l.tgz", rows)
    H = o.hours((tmp_path / "l.tgz", md5))
    assert list(H.cond) == ["a", "c", "e"] and list(H.half) == ["FIT", "JUDGED", "JUDGED"] and list(H.v2) == [False, False, False]
    assert int(H.listed.iloc[0]) == 5 and list(H.h_start) == [S - 3600, S, S + 3600]
    with pytest.raises(SystemExit, match="validity \\(1\\)"):
        o.hours((tmp_path / "l.tgz", "0" * 32))
    late = rows[:1] + [dict(event_id="1", cond="z", end=iso(o.CUT_S + 3600), h_end=iso(o.CUT_S + 3600), later=False, vol=1.0, fee={})]
    with pytest.raises(SystemExit, match="after 2026-09-15"):
        o.hours((tmp_path / "late.tgz", _tgz(tmp_path / "late.tgz", late)))


# ---------------------------------------------------------------------------------------------------------------- the entry print
def test_the_entry_print_is_the_first_buy_of_the_sides_own_token_over_the_floor():
    w = (1000, 1060)
    kept = [[999, "BUY", 0, 0.60, 100.0],            # before the window
            [1000, "BUY", 0, 0.50, 39.0],            # 19.5 USD: under the floor
            [1001, "SELL", 0, 0.40, 500.0],          # a taker's SELL is not a price a buyer paid
            [1002, "BUY", 1, 0.30, 500.0],           # the other token
            [1005, "BUY", 0, 0.61, 100.0], [1005, "BUY", 0, 0.63, 100.0], [1005, "BUY", 0, 0.62, 100.0],   # one second: the highest price
            [1004, "BUY", 0, None, 100.0],           # a row without a price
            [1003, "BUY", 0, 0.10, 199.0],           # 19.9 USD
            [1060, "BUY", 0, 0.99, 100.0]]           # the window's end is open
    assert o.entry(kept, 0, w) == (1005, 0.63, 100.0) and o.entry(kept, 1, w) == (1002, 0.30, 500.0)
    assert o.entry(kept[:4], 0, w) is None and o.entry([[1000, "BUY", 0, 0.5, 40.0]], 0, w) == (1000, 0.5, 40.0)
    assert o.windows(7200) == [(7200 + 1815, 7200 + 1875), (7200 + 2715, 7200 + 2775)]


# ---------------------------------------------------------------------------------------------------------------- the candles
def test_the_coin_is_read_fifteen_seconds_before_the_stamp_and_never_after():
    rng = np.random.default_rng(0)
    hs = 200_000
    t0 = hs - 86400 - 60
    close = 100.0 * np.exp(np.cumsum(rng.normal(0, SIG, hs + 3600 - t0)))
    flat = float(close[hs - 1 - t0])
    jump = hs + 1830                                                 # the coin jumps 1 % in the second that starts here
    close[hs - t0: jump - t0] = flat
    close[jump - t0:] = flat * 1.01
    op = np.concatenate([[close[0]], close[:-1]])
    K = o.Candles(t0, op, close)
    assert K.open_at(hs) == flat and K.close_end(jump) == flat and K.close_end(jump + 1) == flat * 1.01
    H = pd.DataFrame([dict(cond="c", h_start=hs, h_end=hs + 3600, half="FIT", month="m", day=0, v2=False)])
    T = {"c": dict(closed=True, fail=None, kept=[[jump + 10, "BUY", 0, 0.5, 100.0]])}      # stamped 10 s AFTER the jump
    R = {"c": {"labels": {0: "UP", 1: "DOWN"}, "win": 0}}
    r15, _ = o.build_rows(H, T, R, K)
    assert len(r15) == 1 and r15.z.iloc[0] == 0.0 and r15.left.iloc[0] == 3600 - 1830 - 10 + 15, "at t − 15 s the jump has not happened"
    r5, _ = o.build_rows(H, T, R, K, lag=5)
    assert r5.z.iloc[0] > 3, "a lag of 5 s would see it"
    assert "won" not in r15.columns and "win" not in r15.columns, "the rows carry no outcome until it is joined"
    # a missing second: the latest close up to 5 s older, never a newer one
    c2 = close.copy()
    c2[jump - 6 - t0: jump - 1 - t0] = np.nan
    K2 = o.Candles(t0, op, c2.copy())
    assert K2.close_end(jump - 1) == flat and np.isfinite(K2.close_end(jump - 1, back=5))
    c2[jump - 8 - t0: jump - 1 - t0] = np.nan
    assert np.isnan(o.Candles(t0, op, c2).close_end(jump - 1)) and o.Candles(t0, op, c2).close_end(jump + 1) == flat * 1.01
    assert abs(K.sigma(hs) / SIG - 1) < 0.1 and np.isnan(K.sigma(hs - 3600 * 24)) and K.candle_up(hs) is True
    assert K.missing(hs, hs + 3600) == (3600, 0) and K2.missing(hs, hs + 3600) == (3600, 5) and K.missing(hs + 3000, hs + 4000) == (1000, 400)


def _zip(path, rows):
    with zipfile.ZipFile(path, "w") as z:
        z.writestr(path.stem + ".csv", "\n".join(",".join(str(v) for v in r) for r in rows) + "\n")


def test_the_candle_files_and_the_cut(tmp_path):
    d = tmp_path / "klines"
    d.mkdir()
    base = o.CUT_S - 10
    _zip(d / "BTCUSDT-1s-2026-08.zip", [[(base + i) * 10**6, 100 + i, 101, 99, 100.5 + i, 1, 0, 0, 0, 0, 0, 0] for i in (0, 1, 3)])     # µs stamps
    _zip(d / "BTCUSDT-1s-2026-09-14.zip", [[(base + i) * 10**3, 200 + i, 201, 199, 200.5 + i, 1, 0, 0, 0, 0, 0, 0] for i in (4, 5)])  # ms stamps
    K, info = o.load_candles(d)
    assert K.t0 == base and K.n == 6 and info["files"] == 2 and info["candles_at_or_after_the_cut"] == 0
    assert K.open_at(base + 1) == 101 and K.close_end(base + 6) == 205.5 and np.isnan(K.open_at(base + 2)) and K.close_end(base + 3) == 101.5
    _zip(d / "BTCUSDT-1s-2026-09-15.zip", [[o.CUT_S * 10**3, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0]])
    with pytest.raises(SystemExit, match="validity \\(2\\)"):
        o.load_candles(d)


def test_the_resolution_is_the_venues_clean_one(tmp_path):
    p = tmp_path / "r.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in [
        dict(cond="a", outcomes=["Up", "Down"], outcomePrices=["1", "0"]), dict(cond="b", outcomes=["Down", "Up"], outcomePrices=["1", "0"]),
        dict(cond="c", outcomes=["Up", "Down"], outcomePrices=["0.5", "0.5"]), dict(cond="d", outcomes=["Yes", "No"], outcomePrices=["0", "1"]),
        dict(cond="e", outcomes=None, outcomePrices=None)]) + "\n")
    R = o.load_resolution(p)
    assert R["a"] == {"labels": {0: "UP", 1: "DOWN"}, "win": 0} and R["b"] == {"labels": {0: "DOWN", 1: "UP"}, "win": 0}
    assert R["c"]["win"] is None and R["d"]["labels"] == {} and R["e"] == {"labels": {}, "win": None}
    rows = pd.DataFrame([dict(cond="a", idx=0, half="FIT"), dict(cond="a", idx=1, half="FIT"), dict(cond="b", idx=0, half="JUDGED"), dict(cond="c", idx=0, half="FIT")])
    j = o.join(rows, R, "FIT")
    assert list(j.cond) == ["a", "a"] and list(j.won) == [1.0, 0.0] and list(o.join(rows, R).won) == [1.0, 0.0, 1.0]


# ---------------------------------------------------------------------------------------------------------------- the rule, the statistic
def test_the_fit_one_bet_an_hour_mark_and_the_fee():
    rng = np.random.default_rng(5)
    n = 40000
    a, zs, k = rng.uniform(0.05, 0.95, n), rng.normal(0, 1, n), rng.integers(1, 3, n)
    d = pd.DataFrame({"a": a, "zS": zs, "k": k})
    true = np.array([-0.1, 1.2, 0.3, 0.2])
    y = (rng.uniform(size=n) < 1 / (1 + np.exp(-(o.features(d) @ true)))).astype(float)
    b, se = o.fit(o.features(d), y)
    assert np.abs(b - true).max() < 0.06 and (se > 0).all() and (se < 0.03).all()
    assert o.fee(0.5) == pytest.approx(0.0025) and o.fee(0.9) == pytest.approx(0.0009)
    r = pd.DataFrame({"cond": ["c", "c", "c", "d"], "k": [1, 1, 2, 1], "h_start": [0, 0, 0, 3600], "a": [0.30, 0.60, 0.50, 0.50], "zS": [0.0, 0.0, 0.0, 0.0]})
    bb = np.array([0.0, 0.0, 0.0, 0.0])                                # q = 0.5 everywhere
    x = o.bets(r, bb)
    assert list(zip(x.cond, x.k, x.a)) == [("c", 1, 0.30)], "of two sides the larger e; 0.5 − 0.5 − fee is no bet; 0.5 − 0.6 is none"
    assert x.e.iloc[0] == pytest.approx(0.5 - 0.30 - 0.01 * 0.30 * 0.70)
    edge = pd.DataFrame({"cond": ["e"], "k": [1], "h_start": [0], "a": [0.479], "zS": [0.0]})     # 0.5 − 0.479 − 0.0025 = 0.0185: no bet; at 0.477, 0.0205: a bet
    assert len(o.bets(edge, bb)) == 0 and len(o.bets(edge.assign(a=0.477), bb)) == 1, "the margin is 2 points after the fee"


def test_the_statistic_is_day_clustered_and_the_bar_has_two_words():
    x = pd.DataFrame({"a": [0.5, 0.5, 0.5, 0.5, 0.8, 0.8], "won": [1.0, 1.0, 0.0, 1.0, 1.0, 0.0], "day": [1, 1, 2, 2, 3, 3], "e": [0.03] * 6, "v2": [False] * 3 + [True] * 3})
    s = o.stats(x)
    r = x.won - x.a - o.fee(x.a)
    N = r.mean()
    sd = np.array([(r[x.day == d] - N).sum() for d in (1, 2, 3)])
    assert s["B"] == 6 and s["days"] == 3 and s["N"] == pytest.approx(N * 100) and s["se_d"] == pytest.approx(np.sqrt(3 / 2 * (sd ** 2).sum()) / 6 * 100)
    assert s["t_d"] == pytest.approx(s["N"] / s["se_d"]) and s["return_on_the_money_staked"] == pytest.approx(r.sum() / x.a.sum())
    assert o.mde0(x.a.to_numpy()) == pytest.approx(2.8 * np.sqrt(4 * 0.25 + 2 * 0.16) / 6 * 100) and o.stats(x.iloc[:0]) == {"B": 0}
    good = {"B": 200, "N": 1.0, "t_d": 3.0}
    assert o.verdict(good, {"B": 50, "N": 0.1}) == o.WORD_YES
    for s1, s2 in (({**good, "B": 199}, {"B": 50, "N": 0.1}), ({**good, "t_d": 2.99}, {"B": 50, "N": 0.1}), ({**good, "N": -1.0, "t_d": -3.0}, {"B": 50, "N": 0.1}),
                   (good, {"B": 50, "N": -0.1}), (good, {"B": 0}), ({**good, "t_d": float("nan")}, {"B": 50, "N": 0.1})):
        assert o.verdict(s1, s2) == o.WORD_NO
    assert {o.WORD_YES, o.WORD_NO} == {"PAYS A TAKER IN HISTORY", "NOT DETECTABLE"}


# ---------------------------------------------------------------------------------------------------------------- the whole step
def test_a_draft_is_refused_and_the_read_needs_the_check(tmp_path, monkeypatch):
    _patch(monkeypatch, tmp_path, _world(), heading=False)
    for fn in (o.check, o.read):
        with pytest.raises(SystemExit, match="no '### R134 — REGISTERED' heading"):
            fn()
    _patch(monkeypatch, tmp_path, _world())
    with pytest.raises(SystemExit, match="validity \\(3\\) comes BEFORE the read"):
        o.read()
    monkeypatch.delenv("FT2_COMMIT")
    with pytest.raises(SystemExit, match="FT2_COMMIT"):
        o.check()


def test_rehearsal_a_planted_long_shot_bias_pays_once(tmp_path, monkeypatch, capsys):
    W = _world(bias=0.4)
    _patch(monkeypatch, tmp_path, W)
    o.check()
    out = capsys.readouterr().out
    chk = json.loads((tmp_path / "out" / "check.json").read_text())
    assert chk["pass"] and "PASS" in out and chk["hours"]["FIT"] == 400 and chk["hours"]["JUDGED"] == 700
    assert chk["hour_marks_with_an_entry_size_print"] == {"FIT": 800, "JUDGED": 1400} and chk["markets_paged_to_their_end_share"] == 1.0
    assert chk["seconds_with_a_candle_share"] == 1.0 and chk["validity_2"]["trade_rows_in_a_frame_at_or_after_the_cut"] == 0
    flat = json.dumps(chk)
    assert not any(w in flat for w in ('"won', '"a"', '"N"', '"q"', "price\"", "resolution", "result")), "the check carries no price, outcome or result"
    assert not (tmp_path / "out" / "read.json").exists()
    o.read()
    out = capsys.readouterr().out
    rec = json.loads((tmp_path / "out" / "read.json").read_text())
    assert rec["verdict"] == o.WORD_YES and rec["bets"]["B"] >= 800 and rec["bets"]["N"] > 3 and rec["bets"]["t_d"] > 3
    assert rec["bets_on_the_schedule_in_force_markets"]["N"] > 0 and rec["validity_4"]["share_equal"] == 1.0 and rec["validity_4"]["differ"] == 0
    assert out.index("the four numbers") < out.index("BEFORE N") < out.index("the bets —") and (tmp_path / "out" / "coef.json").exists()
    coef = json.loads((tmp_path / "out" / "coef.json").read_text())
    assert coef["b"] == rec["b"] and coef["fit_rows"] == rec["rows"]["FIT_with_a_resolution"] == 1600
    d = rec["described"]
    assert not any(isinstance(v, str) and v.startswith("FAILED") for v in d.values()), d
    assert d["the_same_rule_on_FIT_in_sample"]["N"] > 3 and set(d["bets_by_mark"]) == {"1", "2"} and set(d["bets_by_side"]) == {"UP", "DOWN"}
    assert d["dollars (the only size fact a trade list holds)"]["entry_print_usd_median"] > 20
    assert d["the_frozen_rule_with_the_coin_read_30_s_before_the_stamp"]["B"] > 0
    bets = pd.read_parquet(tmp_path / "out" / "bets.parquet")
    assert not bets.duplicated(["cond", "k"]).any() and (bets.e >= o.MARGIN).all() and bets.a.between(*o.BAND).all() and (bets.half == "JUDGED").all()
    with pytest.raises(SystemExit, match="is READ"):
        o.read()
    with pytest.raises(SystemExit, match="is READ"):
        o.check()


def test_rehearsal_a_fair_market_is_not_detectable(tmp_path, monkeypatch, capsys):
    _patch(monkeypatch, tmp_path, _world())
    o.check()
    o.read()
    rec = json.loads((tmp_path / "out" / "read.json").read_text())
    assert rec["verdict"] == o.WORD_NO, rec["bets"]
    # the price and the coin's distance say nearly the same thing, so four numbers fitted on a small half still find "bets" in a fair
    # market — and those lose the spread and the fee: no word comes of them
    assert rec["bets"].get("B", 0) < o.MIN_BETS or rec["bets"]["t_d"] < o.T_BAR, rec["bets"]


def test_a_resolution_that_is_not_the_candles_voids_before_any_result(tmp_path, monkeypatch, capsys):
    H, T, R, K = _world()
    R2 = {c: ({"labels": v["labels"], "win": 1 - v["win"]} if i % 10 == 0 else v) for i, (c, v) in enumerate(R.items())}
    _patch(monkeypatch, tmp_path, (H, T, R2, K))
    o.check()
    with pytest.raises(SystemExit, match="validity \\(4\\)"):
        o.read()
    assert not (tmp_path / "out" / "read.json").exists() and not (tmp_path / "out" / "coef.json").exists()
    R3 = {c: ({"labels": {}, "win": None} if i % 20 == 0 else v) for i, (c, v) in enumerate(R.items())}
    _patch(monkeypatch, tmp_path, (H, T, R3, K))
    with pytest.raises(SystemExit, match="validity \\(4\\)"):
        o.read()


def test_the_check_does_not_pass_on_unpaged_markets_or_thin_halves(tmp_path, monkeypatch, capsys):
    H, T, R, K = _world()
    T2 = {c: ({**v, "closed": False} if i % 50 == 0 else v) for i, (c, v) in enumerate(T.items())}          # 2 % not paged to their end
    _patch(monkeypatch, tmp_path, (H, T2, R, K))
    o.check()
    chk = json.loads((tmp_path / "out" / "check.json").read_text())
    assert not chk["pass"] and chk["markets_paged_to_their_end_share"] < 0.99
    with pytest.raises(SystemExit, match="did not pass"):
        o.read()
    _patch(monkeypatch, tmp_path, (H, T, R, K))
    monkeypatch.setattr(o, "MIN_MARKS", 2000)                          # the registered line: 800 FIT hour-marks are too few
    o.check()
    assert not json.loads((tmp_path / "out" / "check.json").read_text())["pass"]
    m = o.marks_count(H, T)
    assert not {"a", "price", "won"} & set(m.columns) and int(m.m1_any.sum()) == len(H)
