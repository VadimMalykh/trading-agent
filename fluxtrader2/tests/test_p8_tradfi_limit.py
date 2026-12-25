"""R110's AMENDMENT (a weekend at the limit, described rows only) — ft2/tradfi.py, `limread`: the archive's depth bands and the bar's
window, the mark (the side a position must cross; the order; the tenth; fewer than five snapshots), the counts, R110's M again without
the marked positions and without the weekends at the limit, and the whole step on a planted session — after R110's read only, R110's
files byte for byte, no ledger row, once."""
import hashlib
import json
from datetime import date

import numpy as np
import pandas as pd
import pytest

from ft2 import tradfi as tf
from test_p8_tradfi import _f6_session, _funding8, ts

T1, TA = ts("2026-10-04 22:00"), ts("2026-10-05 01:00")


def _raw(day, rows):
    """A `bookDepth` file's frame: every 30 s of `day`, the twelve bands; `rows` = {(start, end): (bid02, bid1, ask02, ask1)}, else 1e6 / 2e6."""
    stamps = pd.date_range(f"{day} 00:00:01", f"{day} 23:59:31", freq="30s")
    out = []
    for t in stamps:
        b02, b1, a02, a1 = 1e6, 2e6, 1e6, 2e6
        for (a, z), v in rows.items():
            if pd.Timestamp(a) <= t < pd.Timestamp(z):
                b02, b1, a02, a1 = v
        for pct, v in ((-5.0, b1 * 3), (-4.0, b1 * 2.5), (-3.0, b1 * 2), (-2.0, b1 * 1.5), (-1.0, b1), (-0.2, b02), (0.2, a02), (1.0, a1), (2.0, a1 * 1.5), (3.0, a1 * 2), (4.0, a1 * 2.5), (5.0, a1 * 3)):
            out.append((f"{t:%Y-%m-%d %H:%M:%S}", pct, v / 100.0, v))
    return pd.DataFrame(out, columns=["timestamp", "percentage", "depth", "notional"])


def test_the_bands_and_the_bars_window():
    d = _raw("2026-10-04", {("2026-10-04 22:00", "2026-10-04 22:05"): (3e6, 3.2e6, 400.0, 500.0)})
    w = tf.depth_bands(d)
    assert list(w.columns) == [-1.0, -0.2, 0.2, 1.0] and len(w) == 2880 and str(w.index.tz) == "UTC"
    x = tf.depth_window(w, T1)
    assert len(x) == 10 and (x[1.0] == 500.0).all() and (x[-1.0] == 3.2e6).all()                    # the bar's ten snapshots, not the day's
    assert len(tf.depth_window(w, T1 - tf.BAR)) == 10 and (tf.depth_window(w, T1 - tf.BAR)[1.0] == 2e6).all()
    assert tf.depth_bands(d[d.percentage != -0.2]) is None                                          # a file without the ±0.2 % band (before 2026-01-15)
    need = tf.depth_days(pd.DataFrame({"symbol": ["A", "A"], "t1": [T1, ts("2026-10-11 23:55")], "ta": [TA, ts("2026-10-12 01:00")]}))
    assert need == {"A": ["2026-10-04", "2026-10-05", "2026-10-11", "2026-10-12"]}


def _books(spec):
    """A loader: spec[(symbol, 'e' | 'x')] = (bid1, ask1) in that bar, or an int = that many snapshots only; everything else 2e6 / 2e6."""
    def load(sym, day, root=None):
        rows = {}
        for (s, tag), v in spec.items():
            t = T1 if tag == "e" else TA
            if s != sym or f"{t:%Y-%m-%d}" != day:
                continue
            if isinstance(v, int):                                                                  # the bar keeps its first v snapshots only
                w = tf.depth_bands(_raw(day, {}))
                bar = tf.depth_window(w, t)
                return w.drop(bar.index[v:])
            rows[(str(t)[:16], str(t + tf.BAR)[:16])] = (v[0], v[0], v[1], v[1])
        return tf.depth_bands(_raw(day, rows))
    return load


def test_the_mark_is_the_side_a_position_must_cross():
    sat = date(2026, 10, 3)
    c = pd.DataFrame({"symbol": list("ABCDEFG"), "saturday": sat, "t1": T1, "ta": TA, "side": [1.0, -1.0, -1.0, 1.0, 1.0, 0.0, 1.0]})
    load = _books({("A", "e"): (3e6, 500.0),            # a BUY into a wall of bids: nothing to buy
                   ("B", "e"): (3e6, 500.0),            # a SELL into the same wall: it can be done — one-sided, not marked
                   ("C", "x"): (1e6, 80_000.0),         # a SELL's exit: the asks hold 0.08 of the bids — the tenth (and more than the order)
                   ("D", "e"): (50_000.0, 9_000.0),     # a BUY: the asks hold less than the order (0.18 of the bids — not the tenth)
                   ("E", "e"): 4,                       # four snapshots in the entry bar: no depth, never marked
                   ("F", "e"): (500.0, 3e6)})           # a cell with no side: one-sided, no position
    m = tf.limit_marks(c, load).set_index("symbol")
    assert list(m.no_market) == [True, False, True, True, False, False, False]
    assert list(m.one_sided) == [True, True, True, False, False, True, False]
    assert list(m.no_depth) == [False, False, False, False, True, False, False] and m.loc["E", "n_e"] == 4 and m.loc["A", "n_e"] == 10
    assert m.loc["A", "ask_e"] == 500.0 and m.loc["A", "bid_e"] == 3e6 and m.loc["C", "ask_x"] == 80_000.0 and m.loc["G", "ask_x"] == 2e6
    flip = tf.limit_marks(c.assign(side=-c.side), load).set_index("symbol")                         # the same books, every position the other way
    assert list(flip.no_market) == [False, True, False, False, False, False, False]                 # A sells into the wall; B must buy out of it
    k = tf.limit_counts(m.reset_index())
    assert k["cells"] == 7 and k["positions"] == 6 and k["no_market"] == 3 and [p[0] for p in k["no_market_positions"]] == ["A", "C", "D"]
    assert k["no_depth"] == 1 and k["no_depth_positions"] == [["E", "2026-10-03"]]
    assert k["at_the_limit"] == ["2026-10-03"] and k["one_sided_cells"] == {"2026-10-03": 4}        # four of seven cells: a quarter or more
    calm = tf.limit_counts(tf.limit_marks(c, _books({("A", "e"): (3e6, 500.0)})))
    assert calm["at_the_limit"] == [] and calm["one_sided_cells"] == {"2026-10-03": 1} and calm["no_market"] == 1    # one of seven: a thin name, not a weekend
    none = tf.limit_marks(c, lambda s, d, root=None: None)                                          # no file at all
    assert none.no_depth.all() and not none.no_market.any() and tf.limit_counts(none)["no_depth"] == 6


def _wall(c, weekend):
    """Books for R110's planted cells: ordinary everywhere, and on `weekend` every name pinned UP (bids 3e6, asks 500) in both bars."""
    w = c[c.saturday == weekend].iloc[0]
    def load(sym, day, root=None):
        rows = {(str(t)[:16], str(t + tf.BAR)[:16]): (3e6, 3e6, 500.0, 500.0) for t in (w.t1, w.ta) if f"{t:%Y-%m-%d}" == day}
        return tf.depth_bands(_raw(day, rows))
    return load


def test_the_step_on_a_planted_session(tmp_path, monkeypatch, capsys):
    perp, plan, fund, bt = _f6_session(tmp_path, monkeypatch, lambda perp, plan: _funding8(perp))
    monkeypatch.setattr(tf, "PLAN_MD", tmp_path / "PLAN.md")
    (tmp_path / "PLAN.md").write_text("**R110 — AMENDMENT (a weekend at the limit, described rows only) — DRAFT 2026-12-25, NOT REGISTERED\n")
    asked = []
    monkeypatch.setattr(tf, "depth_fetch", lambda need, root=None: asked.append(need) or {"ok": sum(len(v) for v in need.values())})
    with pytest.raises(SystemExit, match="DRAFT is not fetched"):                                   # a draft is not read
        tf.limread()
    (tmp_path / "PLAN.md").write_text(tf.HEAD_L + " 2026-12-25\n")
    with pytest.raises(SystemExit, match="is read after R110"):                                     # never before the verdict
        tf.limread()
    assert not asked and not tf.RL.exists()
    tf.confirm()
    capsys.readouterr()
    held = [tf.R110 / "read.json", tf.R110 / "cells.parquet", bt.READS]
    before = [hashlib.md5(p.read_bytes()).hexdigest() for p in held]
    rec110 = json.loads(held[0].read_text())
    c = pd.read_parquet(held[1])
    weekend = sorted(c.saturday.unique())[3]
    monkeypatch.setattr(tf, "depth_day", _wall(c, weekend))
    tf.limread()
    out = capsys.readouterr().out
    assert [hashlib.md5(p.read_bytes()).hexdigest() for p in held] == before                        # R110's read, its cells and the ledger: byte for byte
    assert list(pd.read_csv(bt.READS).registration) == ["R106", "R110"]                             # no ledger row of its own
    rec = json.loads((tf.RL / "read.json").read_text())
    on = c[(c.saturday == weekend) & (c.side != 0)]
    r1, r2 = rec["row_1"], rec["row_2"]
    assert r1["positions"] == int((c.side != 0).sum()) and r1["no_market"] == len(on) and r1["at_the_limit"] == [str(weekend)] and r1["no_depth"] == 0
    assert sorted(p[0] for p in r1["no_market_positions"]) == sorted(on.symbol) and r1["one_sided_cells"] == {str(weekend): 14}
    reg = r2["registered"]
    assert reg["word"] == rec110["verdict"] == rec["r110_verdict"] and reg["positions"] == rec110["book_A"]["positions"] and reg["weekends"] == 14
    assert reg["M_net"] == round(rec110["book_A"]["M_net"], 1) and reg["M_gross"] == round(rec110["book_A"]["M_gross"], 1) and reg["t_w"] == round(rec110["book_A"]["t_w"], 2)
    wp, ww = r2["without_no_market_positions"], r2["without_weekends_at_the_limit"]
    assert wp["taken_out"] == len(on) and wp["positions"] == reg["positions"] - len(on) and wp["weekends"] == 13
    assert ww["weekends_taken_out"] == [str(weekend)] and ww["positions"] == wp["positions"] and ww["M_net"] == wp["M_net"] and ww["weekends"] == 13
    k = tf.book(c[c.saturday != weekend].reset_index(drop=True), "A", c[c.saturday != weekend].side.to_numpy())
    assert ww["M_net"] == round(float(k["net"].mean()), 1) and ww["word"] == "CONFIRMED" and r2["differs"] is False and "sentence" not in r2
    assert rec["row_3"] == {"f6_r110x": "not run", "f6_r121 half C": "not run"}
    m = pd.read_parquet(tf.RL / "marks.parquet")
    assert len(m) == len(c) and int(m.no_market.sum()) == len(on) and set(asked[0]) == set(c.symbol)
    assert "R110's word stands as registered (CONFIRMED)" in out and "no ledger row" in out
    with pytest.raises(SystemExit, match="is READ"):                                                # once
        tf.limread()


def test_the_rows_say_so_when_the_word_does_not_survive(tmp_path, monkeypatch, capsys):
    """The whole comeback planted on ONE weekend, and that weekend at the limit: without it the registered statistic no longer confirms."""
    perp, plan, fund, bt = _f6_session(tmp_path, monkeypatch, lambda perp, plan: _funding8(perp))
    tf.confirm()
    capsys.readouterr()
    c = pd.read_parquet(tf.R110 / "cells.parquet")
    weeks = sorted(c.saturday.unique())
    one = weeks[5]
    c2 = c.copy()
    c2.loc[c2.saturday != one, "hA"] = 0.0                                                          # the comeback on one weekend only, and large
    c2.loc[c2.saturday == one, "hA"] = -c2.side[c2.saturday == one] * -4000.0
    m = tf.limit_marks(c2, _wall(c2, one))
    r = tf.limit_rows(c2, m, weeks, "CONFIRMED", draws=100)
    assert r["registered"]["M_net"] > 0 and r["without_weekends_at_the_limit"]["weekends_taken_out"] == [str(one)]
    assert r["without_weekends_at_the_limit"]["M_net"] < 0 and r["without_weekends_at_the_limit"]["word"] != "CONFIRMED"
    assert r["without_no_market_positions"]["above_zero_at_the_bars_t"] is False and r["differs"] is True
    assert r["sentence"].startswith("CONFIRMED with a weekend that was not a market in it") and "a question for Vadim" in r["sentence"]
    few = tf.limit_rows(c2[c2.saturday.isin(weeks[:13])], m, weeks[:13], "CONFIRMED", draws=100)   # thirteen gate weekends, one at the limit → twelve left
    assert few["without_weekends_at_the_limit"]["word"] == "NOT READ" and few["differs"] is True
    calm = tf.limit_rows(c, tf.limit_marks(c, lambda s, d, root=None: tf.depth_bands(_raw(d, {}))), weeks, "CONFIRMED", draws=100)
    assert calm["differs"] is False and calm["without_no_market_positions"]["taken_out"] == 0 and calm["without_weekends_at_the_limit"]["word"] == "CONFIRMED"
    assert calm["without_weekends_at_the_limit"]["M_net"] == calm["registered"]["M_net"] == calm["without_no_market_positions"]["M_net"]
