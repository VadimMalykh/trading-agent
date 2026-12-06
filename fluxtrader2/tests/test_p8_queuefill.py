"""The queue-aware fill rule from the quote recorder (decision DH3-no) — `ft2/queuefill.py`, a sketch, on made-up frames only.

The rule on small cases worked by hand (the queue ahead eaten first, a print through the level, the cap at a poll, a level that
changed side, the mirror for a sell); the reader of the recorder's day files (several gzip members, a member cut short, a missing
day, a poll that is successful because ANOTHER symbol has a row of it) and its guard (the real folder is closed before F6 is read,
and F7's days outright); the placement (the 00:05:00 poll, a quote that is too old, no poll at s); and the whole sketch on a planted
book behind its guard: three planted kinds of leg — a short queue (every rule fills), a deep queue (the print rules fill, the queue
rule does not), a deep queue that a later poll shows cancelled (the capped rule fills, plain FIFO does not) — against the money
worked by hand."""
import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ft2 import allbook as ab, backtest as bt, ceiling, queuefill as qf
from test_p8_f6 import _clock

UTC = "UTC"
ns = lambda s: int(round(s * 1e9))                                                     # noqa: E731


def _a(*x, dtype=float):
    return np.array(x, dtype=dtype)


def test_the_rule_on_cases_worked_by_hand():
    t, px, q, sell = _a(ns(1), ns(2), ns(3), dtype="int64"), _a(100, 100, 100), _a(30, 30, 90), _a(True, True, True, dtype=bool)
    # a buy of 100 at 100 behind 50: 30 → 20 ahead; 30 → 0 ahead and 10 of the order; 90 → the order is whole at the third print
    assert qf.queue_fill(t, px, q, sell, True, 100.0, 50.0, 100.0) == {"filled": True, "i": 2, "how": "queue", "share": 1.0, "ahead": 0.0}
    r = qf.queue_fill(t[:2], px[:2], q[:2], sell[:2], True, 100.0, 50.0, 100.0)
    assert not r["filled"] and r["share"] == pytest.approx(0.1) and r["ahead"] == 0.0 and r["i"] == -1
    r = qf.queue_fill(t[:1], px[:1], q[:1], sell[:1], True, 100.0, 50.0, 100.0)
    assert not r["filled"] and r["share"] == 0.0 and r["ahead"] == pytest.approx(20.0)
    # a print through the level fills whatever the queue; a print above it is nothing
    assert qf.queue_fill(_a(ns(1), dtype="int64"), _a(99.9), _a(0.01), _a(True, dtype=bool), True, 100.0, 1e9, 100.0)["how"] == "through"
    r = qf.queue_fill(_a(ns(1), dtype="int64"), _a(100.1), _a(1e9), _a(True, dtype=bool), True, 100.0, 5.0, 100.0)
    assert not r["filled"] and r["ahead"] == 5.0
    # the cap at a poll: 1,000 ahead; a poll shows 10 left at the level → 10 ahead; 110 then fills. Without the poll: 890 still ahead
    one = (_a(ns(2), dtype="int64"), _a(100.0), _a(110.0), _a(True, dtype=bool))
    assert qf.queue_fill(*one, True, 100.0, 1000.0, 100.0, _a(ns(1.5), dtype="int64"), _a(100.0), _a(10.0))["how"] == "queue"
    r = qf.queue_fill(*one, True, 100.0, 1000.0, 100.0)
    assert not r["filled"] and r["ahead"] == pytest.approx(890.0)
    # a poll AFTER the print caps nothing the print needed; a print and a poll at one instant: the print first (1000 − 110 = 890, then min(890, 10))
    assert not qf.queue_fill(*one, True, 100.0, 1000.0, 100.0, _a(ns(2.5), dtype="int64"), _a(100.0), _a(10.0))["filled"]
    assert qf.queue_fill(*one, True, 100.0, 1000.0, 100.0, _a(ns(2), dtype="int64"), _a(100.0), _a(10.0))["ahead"] == pytest.approx(10.0)
    # the touch fell below the level: its queue is gone; the touch rose above it: nothing is known, nothing changes
    assert qf.queue_fill(*one, True, 100.0, 1000.0, 100.0, _a(ns(1.5), dtype="int64"), _a(99.9), _a(7.0))["how"] == "queue"
    assert qf.queue_fill(*one, True, 100.0, 1000.0, 100.0, _a(ns(1.5), dtype="int64"), _a(100.1), _a(7.0))["ahead"] == pytest.approx(890.0)
    # a print AT the level by a BUYING aggressor: the level is offered from the other side — nobody rests ahead, the print is the order's
    assert qf.queue_fill(_a(ns(2), dtype="int64"), _a(100.0), _a(100.0), _a(False, dtype=bool), True, 100.0, 1000.0, 100.0)["how"] == "queue"
    # the mirror: a sell of 100 at 100 behind 50 — buying prints at 100 eat the queue, a print above goes through, one below is nothing
    assert qf.queue_fill(t, px, q, ~sell, False, 100.0, 50.0, 100.0)["i"] == 2
    assert qf.queue_fill(_a(ns(1), dtype="int64"), _a(100.1), _a(0.01), _a(False, dtype=bool), False, 100.0, 1e9, 100.0)["how"] == "through"
    assert not qf.queue_fill(_a(ns(1), dtype="int64"), _a(99.9), _a(1e9), _a(False, dtype=bool), False, 100.0, 5.0, 100.0)["filled"]
    assert qf.queue_fill(*one[:3], _a(False, dtype=bool), False, 100.0, 1000.0, 100.0, _a(ns(1.5), dtype="int64"), _a(100.1), _a(7.0))["how"] == "queue"      # the ask rose above the level
    assert set(qf.RULES) == {*ab.RULES93, "q", "qf"} and qf.LAG_MS == 1_000 and qf.PLACE_MAX_MS == 35_000


def _ms(ts: str) -> int:
    return int(pd.Timestamp(ts, tz=UTC).value // 10**6)


def _day_file(root: Path, day: str, members: list[list[str]], tail: bytes = b"") -> Path:
    root.mkdir(parents=True, exist_ok=True)
    p = root / f"quotes_{day.replace('-', '')}.csv.gz"
    p.write_bytes(b"".join(gzip.compress(("poll_ms,symbol,bid,bid_qty,ask,ask_qty,time_ms\n" + "".join(x + "\n" for x in m)).encode()) for m in members) + tail)
    return p


def test_the_reader_of_the_recorders_files_and_its_guard(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    root = tmp_path / "quotes"
    a, b, c, d = _ms("2026-11-25 00:04:30") + 20, _ms("2026-11-25 00:05:00") + 20, _ms("2026-11-25 00:05:30") + 20, _ms("2026-11-25 00:30:00") + 20
    _day_file(root, "2026-11-25", [[f"{a},AAAUSDT,100,5,100.1,7,{a - 9}", f"{a},BBBUSDT,10,50,10.01,70,{a - 8}", f"{b},ZZZUSDT,1,1,1.1,1,{b - 5}"],              # a restart: a second member
                                   [f"{c},AAAUSDT,100,4,100.1,7,{c - 9}", f"{c},BBBUSDT,10.02,1,10.01,1,{c - 1}", "not,a,row", f"{c},AAAUSDT,x,1,2,3,{c}", f"{d},AAAUSDT,101,1,101.1,1,{d - 1}"]])
    w = [(pd.Timestamp("2026-11-25 00:00", tz=UTC), pd.Timestamp("2026-11-25 00:20", tz=UTC)), (pd.Timestamp("2026-11-26 00:00", tz=UTC), pd.Timestamp("2026-11-26 00:20", tz=UTC))]
    T, polls, info = qf.load_touch(["AAAUSDT", "BBBUSDT"], w, root)
    assert list(polls) == [a, b, c] and info["missing_files"] == ["quotes_20261126.csv.gz"] and info["day_files"] == 1 and info["rows"] == 3            # b: only ANOTHER symbol's row, a successful poll all the same
    assert T["AAAUSDT"].to_dict("list") == {"poll_ms": [a, c], "bid": [100.0, 100.0], "bid_qty": [5.0, 4.0], "ask": [100.1, 100.1], "ask_qty": [7.0, 7.0], "time_ms": [a - 9, c - 9]}
    assert len(T["BBBUSDT"]) == 1 and "ZZZUSDT" not in T                              # the crossed row is dropped; the row after the window is not read
    _day_file(root, "2026-11-26", [[f"{a + 86_400_000},AAAUSDT,100,5,100.1,7,1"]], tail=gzip.compress(b"x" * 4000)[:25])
    T, polls, info = qf.load_touch(["AAAUSDT"], w, root)
    assert len(T["AAAUSDT"]) == 3 and len(info["broken_files"]) == 1 and info["broken_files"][0].startswith("quotes_20261126.csv.gz")                       # the rows before the cut are kept, the file is named

    # the real folder: closed before F6's session and before F6 is read; F7's days closed outright
    monkeypatch.setattr(qf, "QUOTES", root)
    with pytest.raises(SystemExit, match="a look is the read"):
        qf.load_touch(["AAAUSDT"], w)
    _clock(monkeypatch, "2027-04-02 10:00")
    with pytest.raises(SystemExit, match=r"no \(R106, F6\) row"):
        qf.load_touch(["AAAUSDT"], w)
    bt.READS.parent.mkdir(parents=True)
    pd.DataFrame({"read_at": "x", "registration": ["R106"], "fold": "F6", "strategy": "s", "params": "{}"}).to_csv(bt.READS, index=False)
    with pytest.raises(SystemExit, match="F7's days"):
        qf.load_touch(["AAAUSDT"], [(pd.Timestamp("2027-03-18 00:00", tz=UTC), pd.Timestamp("2027-03-18 00:20", tz=UTC))])
    assert len(qf.load_touch(["AAAUSDT"], w)[0]["AAAUSDT"]) == 3


def test_the_placement_the_poll_at_s_the_quotes_age_and_the_second_before_the_order_rests():
    day = pd.Timestamp("2026-11-25", tz=UTC)
    s = [day + pd.Timedelta(minutes=5), day + pd.Timedelta(hours=6), day + pd.Timedelta(hours=12), day + pd.Timedelta(hours=18)]
    legs = pd.DataFrame({"id": [0, 1, 2, 3], "leg": ["e", "e", "e", "e"], "symbol": "AAAUSDT", "s": s, "buy": [True, True, True, False]})
    m = [int(x.value // 10**6) for x in s]
    # leg 0: the 00:04:30 poll wrote the name's row (bid 100 × 5); the 00:05:00 poll is successful (another symbol) and changed nothing; three more polls
    # leg 1: no poll within 35 s of 06:00. leg 2: a poll at 12:00, the name's last row 11 minutes old. leg 3: the 18:00:00 poll failed, the 18:00:30 one places
    polls = np.array([m[0] - 30_000 + 40, m[0] + 40, m[0] + 30_040, m[0] + 60_040, m[0] + 90_040, m[1] + 36_000, m[2] - 660_000, m[2] + 40, m[3] - 30_000 + 40, m[3] + 30_040], dtype="int64")
    touch = pd.DataFrame({"poll_ms": [polls[0], polls[6], polls[8]], "bid": [100.0, 100.0, 99.9], "bid_qty": [5.0, 5.0, 3.0], "ask": [100.1, 100.1, 100.0], "ask_qty": [7.0, 7.0, 2.0], "time_ms": [polls[0] - 10, polls[6] - 10, polls[8] - 10]})
    q = ab.NOTIONAL / 100.0
    at = lambda i, sec: s[i].value + ns(sec)                                           # noqa: E731
    # prints: (time, price, qty, the aggressor sold)
    P = [(at(0, -1), 100.0, 1.0, True), (at(0, 0.5), 100.0, 10 * q, True),             # inside the second before the order rests: ignored
         (at(0, 45), 100.0, 5.0 + 0.4 * q, True), (at(0, 100), 100.0, 0.7 * q, True), (at(0, 800), 100.05, 1.0, False),
         (at(3, -1), 100.0, 1.0, False), (at(3, 20), 100.0, 50 * q, False),            # before leg 3's order rests (18:00:31.04): ignored
         (at(3, 40), 100.0, 2.0 + q, False), (at(3, 600), 99.95, 1.0, True)]
    t, px, qty, sell = (np.array([x[k] for x in P], dtype=dt) for k, dt in ((0, "int64"), (1, float), (2, float), (3, bool)))
    R = qf.queue_day(t, px, qty, sell, legs, touch, polls).set_index("id")
    assert list(R["q_sim"]) == [True, False, False, True] and R.loc[1, "q_why"] == "no poll at s" and R.loc[2, "q_why"] == "no quote of the name"
    r0 = R.loc[0]
    assert r0["q_P"] == 100.0 and r0["q_ahead_usd"] == 500.0 and r0["q_age_ms"] == 30_010 and r0["q_place_s"] == pytest.approx(1.04) and r0["q_polls"] == 3
    assert r0["q"] and r0["q_how"] == "queue" and r0["q_s"] == pytest.approx(100.0) and r0["qf"] and r0["qf_s"] == pytest.approx(100.0)            # 5 + 0.4 q at 45 s (0.4 of the order), whole at 100 s
    r3 = R.loc[3]
    assert r3["q_P"] == 100.0 and r3["q_ahead_usd"] == 200.0 and r3["q_place_s"] == pytest.approx(31.04) and r3["q"] and r3["q_s"] == pytest.approx(40.0) and r3["q_polls"] == 0
    assert qf.queue_day(t, px, qty, sell, legs, None, polls)["q_why"].tolist() == ["no quote of the name", "no poll at s", "no quote of the name", "no quote of the name"]


# ---- the whole sketch on a planted book ---------------------------------------------------------------------------------------------------
START, END = pd.Timestamp("2026-11-25", tz=UTC), pd.Timestamp("2026-12-09", tz=UTC)
NAMES = [f"C{i:02d}USDT" for i in range(30)]


def _book(tmp_path, monkeypatch) -> pd.DataFrame:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "data").mkdir()
    rng = np.random.default_rng(5)
    t5 = pd.date_range(START, END, freq="5min")
    dd = pd.date_range(START - pd.Timedelta(days=2), END + pd.Timedelta(days=2), freq="D")
    c5, fund, cost = [], [], []
    for i, s in enumerate(NAMES):
        px = 10 * (i + 1) * np.exp(np.cumsum(rng.normal(0, 8.0, len(t5))) / 1e4)
        c5.append(pd.DataFrame({"symbol": s, "open_time": t5 - ceiling.BAR, "open": px, "high": px * 1.0003, "low": px * 0.9997, "close": px, "volume": 1e4 / px, "quote_volume": 1e4}))
        fund.append(pd.DataFrame({"symbol": s, "ts": pd.date_range(dd[0], t5[-1], freq="8h"), "rate": 1e-4, "interval_h": 8}))
        cost.append(pd.DataFrame({"symbol": s, "day": dd, "spread_cal_bps": 3.0, f"imp_{bt.NOTIONAL}": 1.0, f"maker_adv_{bt.MAKER_H}": np.nan, f"maker_fill_{bt.MAKER_H}": np.nan}))
    C = pd.concat(c5, ignore_index=True)
    C.to_parquet("data/candles_5m_archive.parquet", index=False)
    C[["symbol", "open_time", "high", "low", "close", "volume"]].to_parquet("data/candles_5m.parquet", index=False)
    pd.concat(fund).to_parquet("data/funding_archive.parquet", index=False)
    pd.DataFrame({"symbol": "TWELVEUSDT", "day": dd, "spread_cal_bps": 1.0, f"imp_{bt.NOTIONAL}": 0.5, f"maker_adv_{bt.MAKER_H}": -1.5, f"maker_fill_{bt.MAKER_H}": 0.9}).to_parquet("data/cost_daily.parquet", index=False)
    pd.concat(cost).to_parquet("data/cost_daily_wide.parquet", index=False)
    grid = pd.date_range(START, END - pd.Timedelta(hours=1), freq="h")
    f = np.random.default_rng(1).normal(size=(len(grid), len(NAMES)))                 # a new lowest tenth (three coins) every midnight
    pd.DataFrame({"t": np.repeat(grid.to_numpy(), len(NAMES)), "symbol": np.tile(NAMES, len(grid)), "f": f.ravel(), "z": 0.0}).to_parquet(tmp_path / "fc.parquet", index=False)
    ab.forward(tmp_path / "fc.parquet", "bk", "RX", guard=False, start=START, end=END, rule=ab.positions99, left="left_tenth")
    return pd.read_parquet(ab.OUT / "bk" / "fills.parquet")


def _plant(tmp_path, saved: pd.DataFrame):
    """Per leg, by its position's id mod 3: 0 a short queue · 1 a deep queue · 2 a deep queue a later poll shows cancelled. The touch is
    the bar's own price; 60 s in, 1.5 orders trade at it; the window's last print is 10 bps the wrong way."""
    L = ab.tape_legs(saved, strict=False)
    assert L["ok"].all() and not L.duplicated(["symbol", "s"]).any()
    prints, rows = {}, []
    for g in L.itertuples(index=False):
        s, P, kind = pd.Timestamp(g.s).value, float(g.bar_px), int(g.id) % 3
        q, sm = ab.NOTIONAL / P, pd.Timestamp(g.s).value // 10**6
        away = P * (1.001 if g.buy else 0.999)
        prints.setdefault((g.symbol, pd.Timestamp(g.day)), []).extend([(s - ns(1), P, 1.0, bool(g.buy)), (s + ns(60), P, 1.5 * q, bool(g.buy)), (s + ns(840), away, 1.0, not g.buy)])
        other = P * (1.0005 if g.buy else 0.9995)
        row = lambda poll, size: f"{poll},{g.symbol},{P if g.buy else other!r},{size if g.buy else 1.0!r},{other if g.buy else P!r},{1.0 if g.buy else size!r},{poll - 15}"      # noqa: E731
        rows.append((sm - 30_000 + 25, row(sm - 30_000 + 25, (0.2 if kind == 0 else 50.0) * q)))
        if kind == 2:
            rows.append((sm + 30_025, row(sm + 30_025, 0.1 * q)))
        rows += [(sm + k * 30_000 + 25, f"{sm + k * 30_000 + 25},ZZZUSDT,1,1,1.1,1,{sm + k * 30_000}") for k in range(-1, 30)]                                # every poll is a successful one
    for day, rr in pd.DataFrame(rows, columns=["poll", "line"]).drop_duplicates("line").assign(day=lambda x: pd.to_datetime(x["poll"], unit="ms", utc=True).dt.strftime("%Y-%m-%d")).groupby("day"):
        _day_file(tmp_path / "quotes", day, [rr.sort_values("poll", kind="stable")["line"].tolist()])

    def tape(sym, day):
        p = sorted(prints.get((sym, pd.Timestamp(day)), []))
        if not p:
            return None
        return tuple(np.array([x[k] for x in p], dtype=dt) for k, dt in ((0, "int64"), (1, float), (2, float), (3, bool)))
    return L, tape


def test_the_sketch_on_a_planted_book_three_kinds_of_leg_and_the_money_by_hand(tmp_path, monkeypatch):
    saved = _book(tmp_path, monkeypatch)
    f = saved.dropna(subset=["net_bps"]).reset_index(drop=True)
    kind = (f["id"] % 3).to_numpy()
    assert len(f) >= 9 and set(kind) == {0, 1, 2}
    L0, tape = _plant(tmp_path, saved)
    monkeypatch.setattr(qf, "QUOTES", tmp_path / "quotes")
    with pytest.raises(SystemExit, match="a look is the read"):                       # the real clock: nothing of the recorder's days is opened
        qf.run("bk", tape, start=START, end=END)
    _clock(monkeypatch, "2027-04-02 10:00")
    with pytest.raises(SystemExit, match=r"no \(R106, F6\) row"):
        qf.run("bk", tape, start=START, end=END)
    bt.READS.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"read_at": "x", "registration": ["R106"], "fold": "F6", "strategy": "s", "params": "{}"}).to_csv(bt.READS, index=False)
    rep = qf.run("bk", tape, start=START, end=END)
    assert len(pd.read_csv(bt.READS)) == 1 and rep["positions_with_both_legs_quoted"] == len(f) and rep["files"]["missing_files"] == [] and rep["files"]["name_days_without_prints"] == 0

    L = pd.read_parquet(qf.OUT / "bk" / "legs.parquet")
    k = (L["id"] % 3).to_numpy()
    assert L["sim"].all() and L["q_sim"].all() and len(L) == 2 * len(f)
    assert (L["q"].astype(bool).to_numpy() == (k != 1)).all() and (L["qf"].astype(bool).to_numpy() == (k == 0)).all() and L["at"].all() and L["vola"].all() and not L["thr"].any() and not L["vol"].any()
    assert np.allclose(L["q_P"], L["bar_px"]) and np.allclose(L["P"], L["bar_px"]) and np.allclose(L.loc[k != 1, "q_s"], 60.0) and (L.loc[k != 1, "q_how"] == "queue").all()
    assert np.allclose(L["q_place_s"], 1.025) and (L["q_age_ms"] == 30_015).all() and np.allclose(L["q_ahead_usd"], np.where(k == 0, 0.2, 50.0) * ab.NOTIONAL)
    assert np.allclose(L.loc[k == 1, "q_share"], 0.0) and np.allclose(L["cross_px"], L["bar_px"] * np.where(L["buy"], 1.001, 0.999))

    c = pd.DataFrame(rep["compare"]).set_index("rule")
    sh = {j: float((k == j).mean()) for j in (0, 1, 2)}
    at = c.loc[ab.RULES93["at"]]
    assert at["legs"] == len(L) and at["filled"] == 1.0 and at["queue_filled"] == pytest.approx(1 - sh[1]) and at["agree"] == pytest.approx(1 - sh[1]) and at["rule_only"] == pytest.approx(sh[1]) and at["queue_only"] == 0.0
    thr = c.loc[ab.RULES93["thr"]]
    assert thr["filled"] == 0.0 and thr["agree"] == pytest.approx(sh[1]) and thr["queue_only"] == pytest.approx(1 - sh[1])
    fifo = c.loc[qf.RULES["qf"]]
    assert fifo["filled"] == pytest.approx(sh[0]) and fifo["agree"] == pytest.approx(1 - sh[2]) and fifo["queue_only"] == pytest.approx(sh[2])
    d = rep["diagnostics"]
    assert d["share_with_a_quote"] == 1.0 and d["why_not"] == {} and d["quoted_touch_is_the_prints_touch"] == 1.0 and d["q_and_qf_agree"] == pytest.approx(1 - sh[2]) and d["fills_before_the_second_poll"] == 0.0
    assert d["fills_by_how"] == {"queue": int((k != 1).sum())} and d["quote_age_ms_median"] == 30_015 and d["partly_filled_not_filled"] == 0.0

    # the money by hand. A leg costs c = other cost / (1 + r) as a taker (the planted costs are the same on both days); filled, it trades at
    # the taker's own price for 2 instead of 5 and no other cost: + (3 + c)(1 + r). Not filled, it crosses 10 bps the wrong way.
    r = (f["exit_px"] / f["entry_px"]).to_numpy()
    cst = f["other_cost_bps"].to_numpy() / (1 + r)
    full = (3 + cst) * (1 + r)
    r_x = r * 1.001 / 0.999                                                            # a short: sold 10 bps lower, bought back 10 bps higher
    crossed = -(r_x - 1) * 1e4 - (5 + cst) * (1 + r_x) + f["funding_bps"].to_numpy() - f["net_bps"].to_numpy()
    rows = pd.DataFrame(rep["rows"]).set_index("row")
    assert rows.loc["the taker (the book as saved)", "net"] == pytest.approx(f["net_bps"].mean()) and (rows["positions"] == len(f)).all()
    assert rows.loc[ab.RULES93["at"], "minus_the_taker"] == pytest.approx(full.mean()) and rows.loc[ab.RULES93["thr"], "minus_the_taker"] == pytest.approx(crossed.mean())
    assert rows.loc[qf.RULES["q"], "minus_the_taker"] == pytest.approx(np.where(kind == 1, crossed, full).mean()) and rows.loc[qf.RULES["q"], "fill_e"] == pytest.approx((kind != 1).mean())
    assert rows.loc[qf.RULES["qf"], "minus_the_taker"] == pytest.approx(np.where(kind == 0, full, crossed).mean())
    assert rows.loc[qf.RULES["qf"], "minus_the_taker"] < rows.loc[qf.RULES["q"], "minus_the_taker"] < rows.loc[ab.RULES93["at"], "minus_the_taker"]
    text = (qf.OUT / "bk" / "sketch.md").read_text()
    assert "no gate, no word" in text and "Is a 30-second poll fine enough?" in text and json.loads((qf.OUT / "bk" / "sketch.json").read_text())["decides"].startswith("nothing")
    # a name-day without prints and a day without a quote file leave their legs the taker's, counted by reason
    (tmp_path / "quotes" / f"quotes_{pd.Timestamp(L0['s'].min()):%Y%m%d}.csv.gz").unlink()
    first = L0.loc[L0["s"] == L0["s"].min(), "id"].iloc[0]
    sym2 = L0.loc[(L0["id"] != first), "symbol"].iloc[0]
    L2, info = qf.fates(saved, lambda s, d: None if s == sym2 else tape(s, d), tmp_path / "quotes")
    why = L2.loc[~L2["q_sim"], "q_why"].value_counts().to_dict()
    assert info["name_days_without_prints"] >= 1 and why.get("no prints file", 0) >= 1 and why.get("no poll at s", 0) >= 1 and len(info["missing_files"]) == 1
    assert qf.diagnose(L2)["share_with_a_quote"] < 1.0
