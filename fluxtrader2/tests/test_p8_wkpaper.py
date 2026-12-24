"""Decision EI1 (ft2/wkpaper.py): R109's weekend book on PAPER and the order book's depth, on a planted exchange with a planted clock —
no network. The feature is `tradfi.build_cells`' own to the last digit and asks for no bar at or after T1; the decision is written once,
before the entry bar closes, or named `late`; the depth file holds one sweep every 30 s of the window and survives a broken tail; the
mark's hedged move is `build_cells`' label and its costs are the recorded books walked; nothing is written outside this module's own two
folders; the timer's two evenings (Sunday and Monday, 17:10 New York) hold every weekend left in F6."""
import gzip
import json
from datetime import date
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pytest

from ft2 import tradfi as tf
from ft2 import wkpaper as wk
from test_p8_tradfi import _planted, ts

MID, STEP_BPS, LEVEL_USD, N_LEVELS = 100.0, 1.0, 4_000.0, 60


def ms(t):
    return int(t.value // 10**6)


class Clock:
    def __init__(self, t):
        self.t = t

    def now(self):
        return self.t

    def sleep(self, s):
        self.t += pd.Timedelta(seconds=s)


class Fake:
    """The exchange's public REST, planted: klines from a frame (the bar still forming at the clock's time is served too, as the real
    call does), a book of 60 levels of 4,000 USDT a side one bp apart around a mid of 100 with the name's own half-spread, the funding
    stamps every 8 h, the server's time."""
    weight = "7"

    def __init__(self, perp, clock, drop=(), fail=(), rate=0.0002):
        self.clock, self.drop, self.fail, self.rate, self.calls = clock, set(drop), set(fail), rate, []
        self.names = sorted(perp.symbol.unique())
        self.K = {s: g.sort_values("open_time") for s, g in perp.groupby("symbol")}

    def half(self, s):
        return 0.5 * (self.names.index(s) + 1)

    def get(self, path, params=None, tries=3):
        q = dict(params or {})
        self.calls.append((path, q))
        s = q.get("symbol")
        if s in self.fail:
            raise RuntimeError("HTTP 400")
        if path == "/fapi/v1/time":
            return {"serverTime": ms(self.clock.now()) + 85}
        if path == "/fapi/v1/klines":
            g = self.K[s]
            o = g.open_time.astype("int64") // 10**6
            g = g[(o >= q["startTime"]) & (o <= q["endTime"]) & (o <= ms(self.clock.now()))].head(q["limit"])
            return [[ms(r.open_time), "0", f"{r.high:.8f}", f"{r.low:.8f}", f"{r.close:.10f}", f"{r.volume}", ms(r.open_time) + 299_999, f"{r.quote_volume:.6f}", 5, "0", "0", "0"]
                    for r in g.itertuples() if (s, r.open_time) not in self.drop]
        if path == "/fapi/v1/depth":
            h = self.half(s)
            return {"lastUpdateId": 1, "E": ms(self.clock.now()), "T": ms(self.clock.now()) - 3,
                    "bids": [[f"{MID * (1 - (h + j * STEP_BPS) * 1e-4):.8f}", f"{LEVEL_USD / (MID * (1 - (h + j * STEP_BPS) * 1e-4)):.10f}"] for j in range(N_LEVELS)],
                    "asks": [[f"{MID * (1 + (h + j * STEP_BPS) * 1e-4):.8f}", f"{LEVEL_USD / (MID * (1 + (h + j * STEP_BPS) * 1e-4)):.10f}"] for j in range(N_LEVELS)]}
        if path == "/fapi/v1/fundingRate":
            idx = pd.date_range(pd.Timestamp(q["startTime"], unit="ms", tz="UTC").floor("8h"), pd.Timestamp(q["endTime"], unit="ms", tz="UTC").ceil("8h"), freq="8h")
            return [{"symbol": s, "fundingTime": ms(t) + 2, "fundingRate": f"{self.rate:.8f}"} for t in idx if q["startTime"] <= ms(t) + 2 <= q["endTime"]]
        raise AssertionError(path)


def buy_cost(h, usd):
    """What a BUY of `usd` pays against the mid in the planted book, by hand: whole levels, then the rest of the next."""
    left, qty, j = usd, 0.0, 0
    while left > 1e-9:
        p = MID * (1 + (h + j * STEP_BPS) * 1e-4)
        take = min(left, LEVEL_USD)
        qty += take / p; left -= take; j += 1
    return (usd / qty - MID) / MID * 1e4


@pytest.fixture()
def world(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    perp, plan, cal, _, _ = _planted(0.5)
    nm = pd.DataFrame({"symbol": sorted(perp.symbol.unique()), "utype": "EQUITY", "onboard": ts("2026-05-18")})
    monkeypatch.setattr(wk, "names", lambda: nm)
    c = tf.build_cells(plan, perp, cal)
    sat = sorted(s for s in c.saturday.unique() if not c[c.saturday == s].holiday.any())[2]
    return {"perp": perp, "plan": plan, "cal": cal, "nm": nm, "cells": c[c.saturday == sat].reset_index(drop=True), "all": c, "w": wk.weekend(sat), "tmp": tmp_path}


def test_the_calendar_the_names_and_the_timers_two_evenings():
    w = wk.weekend(date(2026, 12, 26))                                                      # the first weekend it can record: Christmas Friday joined on
    assert (w.close, w.reopen, w.t1, w.ta) == (ts("2026-12-25 01:00"), ts("2026-12-28 01:00"), ts("2026-12-27 23:00"), ts("2026-12-28 02:00")) and w.holiday
    assert (w.dstart, w.dend) == (ts("2026-12-27 22:30"), ts("2026-12-28 02:15"))           # half an hour before the entry bar … ten minutes after the exit bar's close
    assert wk.session(ts("2026-12-27 22:10")).saturday == date(2026, 12, 26)                # the timer's minute: 17:10 New York
    assert wk.session(ts("2026-12-27 21:59")) is None and wk.session(ts("2026-12-28 02:15")) is None and wk.session(ts("2026-12-28 22:10")) is None
    assert wk.session(ts("2027-01-17 22:10")) is None                                       # Sunday before a holiday Monday: the reopening is a day later
    assert wk.session(ts("2027-01-18 22:10")).saturday == date(2027, 1, 16)
    nm = wk.names()
    p = wk.plan_of(w, nm)
    assert len(nm) == 29 and len(p) == 29 and list(p.symbol) == list(nm.symbol) and p.holiday.all() and (p["mode"] == "orderbook").all()
    assert set(nm.symbol) == set(tf.e_names().symbol)                                       # R124's own 29
    # every weekend left in F6 (R110's calendar): T1 is 18:00 New York on a Sunday or a Monday, so the timer's 17:10 there is inside the session, before the depth window
    cal = wk._times(tf.closures("EQUITY", date(2026, 12, 26), date(2027, 3, 13)))
    assert len(cal) == 12
    for r in cal.itertuples():
        t = r.t1.tz_convert(ZoneInfo("America/New_York"))
        assert (t.hour, t.minute) == (18, 0) and t.weekday() in (6, 0)
        fire = r.t1 - pd.Timedelta(minutes=50)
        assert r.start <= fire < r.dstart and wk.session(fire).saturday == r.saturday
        assert wk.session(fire - pd.Timedelta(days=1)) is None                              # the other evening of the pair finds nothing
    assert wk.DEPTH not in (tf.RAW, tf.QUOTES, tf.RAW124) and wk.OUT != tf.R110 and tf.R110 not in wk.OUT.parents


def test_the_feature_is_build_cells_own_and_reads_nothing_at_or_after_t1(world):
    perp, plan, cal, c = world["perp"], world["plan"], world["cal"], world["all"]
    for sat in sorted(c.saturday.unique())[:4]:
        want = c[c.saturday == sat].reset_index(drop=True)
        w = wk.weekend(sat)
        plan_w = wk.plan_of(w, world["nm"])
        assert list(plan_w.symbol) == list(plan[plan.saturday == sat].symbol)
        f = wk.features(plan_w, perp, wk.calendar(w))
        assert list(f.symbol) == list(want.symbol) and (f.n == want.n).all()
        for col in ("beta", "p0", "p1", "m", "g", "x"):
            assert np.allclose(f[col], want[col], rtol=0, atol=1e-9), col
        assert (f.side.to_numpy() == tf.sides(want.x.to_numpy(), want.saturday.to_numpy())).all() and int((f.side != 0).sum()) == 2 * (len(f) // 5)
        late = perp.copy()                                                                  # every bar from T1 on replaced: the feature does not move
        late.loc[late.open_time >= w.t1, "close"] = 1.0
        g = wk.features(plan_w, late, wk.calendar(w))
        assert (g.x.to_numpy() == f.x.to_numpy()).all() and (g.side.to_numpy() == f.side.to_numpy()).all() and (f.last_bar == w.t1 - wk.BAR).all()


def test_bars_are_closed_ones_paged_and_a_failing_name_holds_nobody_up(world):
    perp, w = world["perp"], world["w"]
    sy = list(world["nm"].symbol[:3])
    clock = Clock(w.t1 - pd.Timedelta(minutes=47, seconds=30))                              # a bar is forming
    http = Fake(perp, clock, fail={sy[1]})
    d, err = wk.bars(sy, w.t1 - pd.Timedelta(days=5), w.t1, http, clock.now(), pause=0)
    assert set(err) == {sy[1]} and set(d.symbol) == {sy[0], sy[2]}
    want = perp[perp.symbol.isin([sy[0], sy[2]]) & (perp.open_time >= w.t1 - pd.Timedelta(days=5)) & (perp.open_time + wk.BAR <= clock.now())]
    assert len(d) == len(want) and d.open_time.max() == w.t1 - pd.Timedelta(minutes=55)     # the bar that opened at T1 − 50 min is still forming: not taken
    assert np.allclose(d.close.to_numpy(), want.sort_values(["symbol", "open_time"]).close.to_numpy(), rtol=1e-9)
    pages = [q for p, q in http.calls if p == "/fapi/v1/klines" and q["symbol"] == sy[0]]
    assert len(pages) == 2 and all(q["endTime"] == ms(w.t1) - 1 for q in pages) and pages[0]["limit"] == 1000        # 5 days = 1,440 bars: two pages
    tail, _ = wk.bars([sy[0]], w.t1 - pd.Timedelta(minutes=30), w.t1, http, w.t1 + pd.Timedelta(seconds=8), pause=0)
    assert http.calls[-1][1]["limit"] == 99                                                 # a short tail is the light call


def test_depth_line_walk_and_one_books_cost():
    body = {"lastUpdateId": 9, "E": 5, "T": 4, "bids": [[f"{100 - j}", "200"] for j in range(30)], "asks": [[f"{101 + j}", "1"] for j in range(30)]}
    x = wk.depth_line(1234, "AAAUSDT", body).rstrip("\n").split(",")
    assert x[:7] == ["1234", "AAAUSDT", "9", "5", "4", "30", "30"]
    assert len(x[9].split("|")) == 20 and x[9].startswith("100:200|99:200")                 # 250,000 is reached at the 13th bid: never fewer than twenty levels
    assert len(x[10].split("|")) == 30 and float(x[8]) == sum(101 + j for j in range(30))   # the asks never reach it: every level answered is kept
    assert wk.walk([(100.0, 10.0), (101.0, 10.0)], 1500) == pytest.approx(1500 / (10 + 500 / 101))
    assert wk.walk([(100.0, 10.0), (101.0, 10.0)], 2010.0) == pytest.approx(2010 / 20) and wk.walk([(100.0, 10.0)], 1000.01) is None
    c = wk.snap_cost([(99.0, 50.0), (98.0, 1000.0)], [(101.0, 50.0), (102.0, 1000.0)], sizes=(1000, 10_000))
    assert c["mid"] == 100 and c["half"] == pytest.approx(100.0) and (c["bid_usd"], c["ask_usd"]) == (4950.0, 5050.0)
    assert c["buy_1000"] == pytest.approx(100.0) and c["sell_1000"] == pytest.approx(100.0)                 # inside the touch: the half-spread alone
    assert c["buy_10000"] == pytest.approx((10_000 / (50 + 4950 / 102) - 100) / 100 * 1e4) and c["sell_10000"] > 100
    assert wk.snap_cost([(101.0, 1.0)], [(100.0, 1.0)]) is None and wk.snap_cost([], [(100.0, 1.0)]) is None       # crossed, empty


def test_a_rate_limit_answer_silences_the_connection_for_its_retry_after(monkeypatch):
    sent = []

    class Resp:
        def __init__(self, status, body, headers):
            self.status, self.body, self.headers = status, body, headers

        def read(self):
            return self.body

        def getheader(self, k):
            return self.headers.get(k)

    class Conn:
        answers = []

        def __init__(self, host, timeout=None):
            pass

        def request(self, method, q, headers=None):
            sent.append(q)

        def getresponse(self):
            return Conn.answers.pop(0)

        def close(self):
            pass

    clock = [1000.0]
    monkeypatch.setattr(wk.http.client, "HTTPSConnection", Conn)
    monkeypatch.setattr(wk.time, "time", lambda: clock[0])
    monkeypatch.setattr(wk.time, "sleep", lambda s: None)
    h = wk.Http()
    Conn.answers = [Resp(200, b'{"serverTime": 5}', {"x-mbx-used-weight-1m": "12"}), Resp(429, b"{}", {"Retry-After": "7"})]
    assert h.get("/fapi/v1/time") == {"serverTime": 5} and h.weight == "12"
    with pytest.raises(wk.RateLimited, match="Retry-After 7"):
        h.get("/fapi/v1/depth", {"symbol": "AAAUSDT", "limit": 500})
    assert sent == ["/fapi/v1/time", "/fapi/v1/depth?symbol=AAAUSDT&limit=500"]
    clock[0] += 6.9
    with pytest.raises(wk.RateLimited, match="not sent"):                                   # inside the wait: nothing leaves the host
        h.get("/fapi/v1/time")
    assert len(sent) == 2
    clock[0] += 0.2
    Conn.answers = [Resp(500, b"oops", {}), Resp(200, b"[1]", {}), Resp(418, b"{}", {})]
    assert h.get("/fapi/v1/time") == [1] and len(sent) == 4                                 # another failure reconnects and is tried again
    with pytest.raises(wk.RateLimited, match="not given"):
        h.get("/fapi/v1/time")
    clock[0] += 59
    with pytest.raises(wk.RateLimited, match="not sent"):                                   # no Retry-After named: a minute
        h.get("/fapi/v1/time")
    assert len(sent) == 5


def _decide_phase(world, start_offset=pd.Timedelta(minutes=-50), **fake):
    w = world["w"]
    clock = Clock(w.t1 + start_offset)
    http = Fake(world["perp"], clock, **fake)
    rec = wk._paper_decide(w, world["nm"], http, clock.now, clock.sleep)
    return rec, http, clock


def test_a_weekend_end_to_end_decision_depth_mark(world):
    w, want, tmp = world["w"], world["cells"], world["tmp"]
    folder = tmp / "output" / "wkpaper" / f"{w.saturday:%Y%m%d}"
    # ---- the decision
    rec, http, clock = _decide_phase(world)
    assert rec["status"] == "on_time" and pd.Timestamp(rec["decided_at"]) == w.t1 + wk.DECIDE_LAG and rec["exchange_time"] is not None
    assert (rec["cells"], rec["k"], rec["names_planned"], rec["bar_errors"], rec["names_whose_last_bar_is_not_the_one_ending_at_t1"]) == (14, 2, 14, {}, [])
    sides = tf.sides(want.x.to_numpy(), want.saturday.to_numpy())
    assert rec["sold"] == sorted(want.symbol[sides < 0]) and rec["bought"] == sorted(want.symbol[sides > 0]) and len(rec["sold"]) == len(rec["bought"]) == 2
    kl = [q for p, q in http.calls if p == "/fapi/v1/klines"]
    assert kl and all(q["endTime"] == ms(w.t1) - 1 for q in kl)                             # no bar at or after T1 was asked for
    d = pd.read_csv(folder / "decision.csv")
    assert np.allclose(d.x, want.x, atol=1e-6) and np.allclose(d.beta, want.beta, atol=1e-9) and (d.side.to_numpy() == sides).all()
    saved = pd.read_parquet(folder / "bars_decide.parquet")
    assert saved.open_time.max() == w.t1 - wk.BAR and saved.symbol.nunique() == 14 and saved.open_time.min() == w.close - wk.HIST
    before = (folder / "decision.json").read_bytes(), (folder / "decision.csv").read_bytes()
    n_calls = len(http.calls)
    assert wk._paper_decide(w, world["nm"], http, clock.now, clock.sleep) == rec and len(http.calls) == n_calls         # written once: a restart asks nothing and rewrites nothing
    assert before == ((folder / "decision.json").read_bytes(), (folder / "decision.csv").read_bytes())
    # ---- the depth window: one sweep every 30 s from T1 − 30 min to the exit bar's close + 10 min
    dclock = Clock(w.t1 - pd.Timedelta(minutes=49))
    dhttp = Fake(world["perp"], dclock)
    tot = wk.depth_loop(w, list(world["nm"].symbol), dhttp, dclock.now, dclock.sleep)
    sweeps = int((w.dend - w.dstart) / pd.Timedelta(seconds=30))
    assert sweeps == 450 and tot == {"polls": sweeps, "ok": sweeps * 14, "failed": 0}
    lines = gzip.open(tmp / "data" / "raw" / "external" / "binance_depth_live" / f"depth_{w.saturday:%Y%m%d}.csv.gz", "rt").read().splitlines()
    assert lines[0] == wk.DEPTH_HEADER.strip() and len(lines) == 1 + sweeps * 14
    assert int(lines[1].split(",")[0]) == ms(w.dstart) and int(lines[-1].split(",")[0]) == ms(w.dend) - 30_000
    log = pd.read_csv(tmp / "output" / "wkpaper" / "depth_log.csv")
    assert len(log) == sweeps and (log.ok == 14).all() and (log.failed == 0).all() and (log.poll_ms.diff().dropna() == 30_000).all()
    # ---- the mark
    mclock = Clock(w.dend + pd.Timedelta(seconds=20))
    m = wk.mark(w, Fake(world["perp"], mclock), folder, mclock.now)
    assert np.allclose(m.hA, want.hA, atol=1e-5) and np.allclose(m.rA, want.rA, atol=1e-5) and (m.n_mark == 14).all()            # `build_cells`' label, book (A)
    pos = m[m.side != 0]
    assert len(pos) == 4 and np.allclose(pos.gross, pos.side * pos.hA) and m[m.side == 0].gross.isna().all() and (pos.status == "on_time").all()
    assert (pos.fund == 2.0).all()                                                          # one settlement (00:00 UTC) inside the hold, 2 bps
    hf = {s: 0.5 * (i + 1) for i, s in enumerate(sorted(world["nm"].symbol))}
    for r in pos.itertuples():
        assert r.half_e == pytest.approx(hf[r.symbol]) and r.half_x == pytest.approx(hf[r.symbol])
        others = np.mean([hf[s] for s in hf if s != r.symbol])
        assert r.hedge == pytest.approx(2 * abs(r.beta) * others)                           # R110's hedge: the others' quoted half-spreads, both bars
        for n in wk.SIZES:
            cost = buy_cost(hf[r.symbol], n)                                                # the planted book is symmetric to first order; the sell side by its own walk below
            ce, cx = getattr(r, f"cost_e_{n}"), getattr(r, f"cost_x_{n}")
            assert (cx if r.side < 0 else ce) == pytest.approx(cost, rel=1e-6)              # the BUY leg: a sold name's exit, a bought name's entry
            assert (ce if r.side < 0 else cx) == pytest.approx(cost, rel=2e-3) and ce > hf[r.symbol] and cx > hf[r.symbol]
            assert getattr(r, f"net_{n}") == pytest.approx(r.gross - 2 * tf.FEE_BPS - ce - cx - r.side * r.fund - r.hedge)
        assert r.cost_e_50000 > r.cost_e_25000 > r.cost_e_10000                             # a larger order walks further
    costs = pd.read_csv(folder / "costs.csv")
    assert len(costs) == 28 and (costs.n_snap == 10).all() and set(costs.bar) == {"e", "x"}                 # every name, both bars, ten sweeps a bar
    assert (costs[[f"{s}_{n}_short" for s in ("buy", "sell") for n in wk.SIZES]] == 0).all().all()
    led = pd.read_csv(tmp / "output" / "wkpaper" / "ledger.csv")
    assert len(led) == 4 and set(led.symbol) == set(rec["sold"] + rec["bought"])
    assert wk.mark(w, Fake(world["perp"], mclock), folder, mclock.now) is None and len(pd.read_csv(tmp / "output" / "wkpaper" / "ledger.csv")) == 4      # marked once
    # ---- nothing outside this module's own two folders
    made = sorted({str(p.relative_to(tmp).parents[len(p.relative_to(tmp).parents) - 3]) for p in tmp.rglob("*") if p.is_file()})
    assert made == ["data/raw", "output/wkpaper"] and not (tmp / "data" / "raw" / "external" / "binance_tradfi").exists() and not (tmp / "output" / "tradfi").exists()
    wk.status(); wk.report()


def test_after_the_entry_bar_closed_the_decision_is_late_and_a_restart_inside_it_is_on_time(world):
    rec, http, _ = _decide_phase(world, pd.Timedelta(minutes=2))                            # a restart two minutes into the entry bar: everything by the call
    assert rec["status"] == "on_time" and rec["cells"] == 14 and pd.Timestamp(rec["decided_at"]) == world["w"].t1 + pd.Timedelta(minutes=2)
    assert all(q["endTime"] == ms(world["w"].t1) - 1 for p, q in http.calls if p == "/fapi/v1/klines")
    first = rec["sold"], rec["bought"]
    import shutil
    shutil.rmtree(world["tmp"] / "output")
    rec, _, _ = _decide_phase(world, pd.Timedelta(minutes=5))                               # the entry bar has closed
    assert rec["status"] == "late" and (rec["sold"], rec["bought"]) == first                # the same sides (the bars to T1 do not change) — but not a paper position taken on time


def test_a_name_without_its_exit_bar_is_flagged_and_a_failed_name_at_the_entry_is_out(world):
    w, want = world["w"], world["cells"]
    gone = want.symbol.iloc[3]
    rec, _, _ = _decide_phase(world)
    mclock = Clock(w.dend + pd.Timedelta(seconds=20))
    m = wk.mark(w, Fake(world["perp"], mclock, drop={(gone, w.ta)}), world["tmp"] / "output" / "wkpaper" / f"{w.saturday:%Y%m%d}", mclock.now)
    row = m[m.symbol == gone].iloc[0]
    assert np.isnan(row.pa) and np.isnan(row.hA) and (m.n_mark == 13).all() and m[m.symbol != gone].hA.notna().all()
    assert m.half_e.isna().all() and m[m.side != 0].net_10000.isna().all()                  # no depth file was recorded here: a cost is missing, never a zero
    import shutil
    shutil.rmtree(world["tmp"] / "output")
    out = want.symbol.iloc[0]
    rec, _, _ = _decide_phase(world, fail={out})
    assert rec["cells"] == 13 and set(rec["bar_errors"]) == {out} and out not in rec["sold"] + rec["bought"]


def test_a_failed_history_and_a_failed_decision_are_tried_again(world, monkeypatch):
    w = world["w"]

    class Flaky(Fake):                                                                      # the exchange refuses the first `n` kline calls
        n = 1

        def get(self, path, params=None, tries=3):
            if path == "/fapi/v1/klines" and self.n > 0:
                self.n -= 1
                raise wk.RateLimited("HTTP 429")
            return super().get(path, params, tries)

    clock = Clock(w.t1 - pd.Timedelta(minutes=50))
    rec = wk._paper_decide(w, world["nm"], Flaky(world["perp"], clock), clock.now, clock.sleep)                # the history fails: every bar at T1
    assert rec["status"] == "on_time" and rec["cells"] == 14 and pd.Timestamp(rec["decided_at"]) == w.t1 + wk.DECIDE_LAG
    log = (world["tmp"] / "output" / "wkpaper" / "runs.log").read_text()
    assert "history" in log and "FAILED" in log
    first = rec["sold"], rec["bought"]
    import shutil
    shutil.rmtree(world["tmp"] / "output")
    clock = Clock(w.t1 + pd.Timedelta(seconds=1))
    flaky = Flaky(world["perp"], clock); flaky.n = 2
    rec = wk._paper_decide(w, world["nm"], flaky, clock.now, clock.sleep)                   # two decisions fail, the third is written a minute later
    assert rec["status"] == "on_time" and (rec["sold"], rec["bought"]) == first and pd.Timestamp(rec["decided_at"]) == w.t1 + pd.Timedelta(seconds=61)
    shutil.rmtree(world["tmp"] / "output")
    clock = Clock(w.t1 + pd.Timedelta(seconds=1))
    dead = Flaky(world["perp"], clock); dead.n = 10**6
    wk._paper(w, world["nm"], clock.now, clock.sleep, lambda: dead)                         # the thread's own wrapper: logged, never raised, no mark tried
    log = (world["tmp"] / "output" / "wkpaper" / "runs.log").read_text()
    assert "PAPER FAILED (no decision)" in log and log.count("failed (try") == wk.RETRIES - 1 and not (world["tmp"] / "output" / "wkpaper" / f"{w.saturday:%Y%m%d}").exists()


def test_run_outside_a_session_and_a_pending_mark(world, monkeypatch):
    w = world["w"]
    clock = Clock(w.dend + pd.Timedelta(days=2))                                            # a Wednesday
    made = []
    wk.run(clock.now, clock.sleep, lambda: made.append(1) or Fake(world["perp"], clock))
    assert not made and "no session now" in (world["tmp"] / "output" / "wkpaper" / "runs.log").read_text()
    _decide_phase(world)                                                                    # a run that died after its decision
    assert [p.saturday for p in wk.pending(w.dend - pd.Timedelta(minutes=1))] == [] and [p.saturday for p in wk.pending(clock.now())] == [w.saturday]
    wk.run(clock.now, clock.sleep, lambda: Fake(world["perp"], clock))
    assert (world["tmp"] / "output" / "wkpaper" / f"{w.saturday:%Y%m%d}" / "marks.csv").exists() and wk.pending(clock.now()) == []


def test_a_broken_tail_of_the_depth_file_keeps_what_was_flushed(world):
    w = world["w"]
    clock = Clock(w.t1)
    http = Fake(world["perp"], clock)
    f = wk.DepthFile(w.saturday)
    assert wk.depth_poll(list(world["nm"].symbol), http, f, w.saturday, clock.now) == (14, 0)
    clock.sleep(30)
    bad = Fake(world["perp"], clock, fail={world["nm"].symbol.iloc[0]})
    assert wk.depth_poll(list(world["nm"].symbol), bad, f, w.saturday, clock.now) == (13, 1)                # a failed name is counted, the sweep goes on
    f.close()
    with f.path.open("ab") as h:
        h.write(gzip.compress(b"x" * 4000)[:60])                                            # a kill mid-write
    S = wk.load_depth(f.path)
    assert len(S) == 14 and sum(len(v) for v in S.values()) == 27
    k = wk.bar_cost(S, world["nm"].symbol.iloc[1], w.t1)
    assert k["n_snap"] == 2 and k["half_med"] == pytest.approx(1.0) and k["buy_10000_short"] == 0
    assert wk.bar_cost(S, "NOPE", w.t1) == {"n_snap": 0}
    log = pd.read_csv(world["tmp"] / "output" / "wkpaper" / "depth_log.csv")
    assert list(log.ok) == [14, 13] and list(log.failed) == [0, 1] and "HTTP 400" in log.last_error.iloc[1]
    g = wk.DepthFile(w.saturday); g.close()                                                 # a restart appends: no second header
    assert gzip.open(f.path, "rt").readline() == wk.DEPTH_HEADER
