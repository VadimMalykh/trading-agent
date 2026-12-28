"""Decision EQ (ft2/hlbook.py): Hyperliquid's `xyz` books recorded through the paper job's weekend window, on a planted venue with a
planted clock — no network. The frozen list is 27 markets; outside a session nothing is written; a session holds one sweep every 30 s
of the paper job's own depth window, two answers a market, the bytes as they came; a failed market holds nobody up; a rate-limit answer
ends the sweep and is counted; a restart appends; the status line opens no book file; nothing is written outside this module's two
folders and the paper job's module is not touched."""
import gzip
import hashlib
from datetime import date
from pathlib import Path

import pandas as pd

from ft2 import hlbook as hb
from ft2 import wkpaper as wk

SAT = date(2027, 1, 9)                                             # a plain weekend of F6's twelve


class Clock:
    def __init__(self, t):
        self.t = t

    def now(self):
        return self.t

    def sleep(self, s):
        self.t += pd.Timedelta(seconds=s)


class Venue:
    """A planted venue: an answer of fixed bytes a (market, kind); `fail` markets raise; `limit_at` = the call number that answers 429."""

    def __init__(self, clock, fail=(), limit_at=None, unknown=()):
        self.clock, self.fail, self.limit_at, self.unknown, self.calls = clock, set(fail), limit_at, set(unknown), []

    def body(self, coin, kind):
        return ('{"coin":"%s","time":%d,"levels":[[{"px":"1","sz":"2","n":1}],[{"px":"3","sz":"4","n":1}]],"k":%d}' % (coin, len(self.calls), kind)).encode()

    def book(self, coin, kind, tries=2):
        self.calls.append((coin, kind))
        self.clock.sleep(0.1)
        if self.limit_at is not None and len(self.calls) == self.limit_at:
            raise hb.RateLimited("HTTP 429")
        if coin in self.fail:
            raise RuntimeError("planted failure")
        if coin in self.unknown:
            return b"null"
        return self.body(coin, kind)


def lines(path):
    with gzip.open(path, "rb") as f:
        return [ln.rstrip(b"\n").split(b"\t", 3) for ln in f]


def test_the_frozen_list_and_the_window_are_the_paper_jobs(tmp_path, monkeypatch):
    c = hb.coins()
    assert len(c) == 27 and "xyz:NVDA" in c and "xyz:CBRS" in c and not any("SPY" in x or "QQQ" in x for x in c)
    assert hashlib.md5(hb.NAMES.read_bytes()).hexdigest() == "56de27bb13e9714fbc28e688d88fad22"
    assert hb.STEP == wk.STEP and hb.ROOT != wk.DEPTH and hb.OUT != wk.OUT and "sealed" not in str(hb.ROOT)


def test_outside_a_session_nothing_is_asked_or_written(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    w = wk.weekend(SAT)
    clock = Clock(w.dend + pd.Timedelta(days=2))
    made = []
    hb.run(clock.now, clock.sleep, lambda: made.append(1) or Venue(clock))
    assert not made and "no session now" in (tmp_path / "output/hlbook/runs.log").read_text() and not (tmp_path / "data").exists()


def test_a_session_one_sweep_every_30_s_two_answers_a_market_the_bytes_as_they_came(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    w = wk.weekend(SAT)
    clock = Clock(w.t1 - pd.Timedelta(minutes=50))                 # the timer's minute
    v = Venue(clock)
    hb.run(clock.now, clock.sleep, lambda: v)
    n = int((w.dend - w.dstart).total_seconds() // 30)
    f = tmp_path / "data/raw/external/hl_xyz_book_live" / f"book_{SAT:%Y%m%d}.tsv.gz"
    L = lines(f)
    assert len(L) == n * 27 * 2 and len(v.calls) == n * 54
    first = [int(x[0]) for x in L[::54]]
    assert first[0] == int(w.dstart.value // 10**6) and all(b - a == 30_000 for a, b in zip(first, first[1:])) and first[-1] < int(w.dend.value // 10**6)
    assert {x[2] for x in L} == {b"0", b"4"} and L[0][1] == b"xyz:AAOI" and L[0][3].startswith(b'{"coin":"xyz:AAOI"') and L[1][3].endswith(b'"k":4}')
    log = pd.read_csv(tmp_path / "output/hlbook/poll_log.csv")
    assert len(log) == n and (log.ok == 54).all() and (log.failed == 0).all()
    assert "UNREAD" in (f.parent / "UNREAD.txt").read_text()
    assert sorted(p.name for p in (tmp_path / "output").iterdir()) == ["hlbook"] and sorted(p.name for p in (tmp_path / "data/raw/external").iterdir()) == ["hl_xyz_book_live"]


def test_a_failed_market_an_unknown_one_and_a_rate_limit(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    clock = Clock(pd.Timestamp("2027-01-11 00:00", tz="UTC"))
    names = hb.coins()
    f = hb.BookFile(SAT)
    ok, bad = hb.sweep(names, Venue(clock, fail={"xyz:NVDA"}, unknown={"xyz:TSLA"}), f, SAT, clock.now)
    assert (ok, bad) == (50, 4)                                    # two markets × two kinds lost, the other 25 whole
    ok, bad = hb.sweep(names, Venue(clock, limit_at=11), f, SAT, clock.now)
    assert (ok, bad) == (10, 44)                                   # the sweep ends at the 429; what was answered before it is kept
    f.close()
    g = hb.BookFile(SAT)                                           # a restart appends a member
    assert hb.sweep(names, Venue(clock), g, SAT, clock.now) == (54, 0)
    g.close()
    L = lines(f.path)
    assert len(L) == 50 + 10 + 54 and not any(x[1] in (b"xyz:NVDA", b"xyz:TSLA") for x in L[:50])
    log = pd.read_csv(tmp_path / "output/hlbook/poll_log.csv")
    assert list(log.failed) == [4, 44, 0] and "429" in log.last_error[1]


def test_the_status_line_opens_no_book_file(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    hb.status()
    assert "no weekend yet" in capsys.readouterr().out
    clock = Clock(pd.Timestamp("2027-01-11 00:00", tz="UTC"))
    f = hb.BookFile(SAT)
    hb.sweep(hb.coins(), Venue(clock), f, SAT, clock.now)
    f.close()
    opened = []
    real = gzip.open
    monkeypatch.setattr(gzip, "open", lambda *a, **k: opened.append(a) or real(*a, **k))
    hb.status()
    out = capsys.readouterr().out
    assert "weekends 1" in out and "sweeps 1 answers ok 54 failed 0" in out and "MB" in out and not opened
    src = Path(hb.__file__).read_text()
    assert "json.loads" not in src and '"px"' not in src and "'px'" not in src          # the module parses no answer
