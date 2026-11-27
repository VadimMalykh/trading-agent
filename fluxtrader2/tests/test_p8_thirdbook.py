"""R102's own arithmetic (`ft2/thirdbook.py`) on planted cells and fills: the constants are the registration's; (B)'s sentence names its
four outcomes and needs both segments positive; the guard refuses a DRAFT heading and a second read; validity (2) holds the cover's
cells and R89's inputs; the read is ONE silent pass — a failed build or book leaves no forecast, no money file, no gate and no ledger
row; the pooled IC, the third sixty's row, the broad book and the re-priced rows are the hand's."""
import json

import numpy as np
import pandas as pd
import pytest

from ft2 import allbook as ab, allgbm as ag, backtest as bt, histbook as hb, next60 as n6, third60data as t6, thirdbook as tb
from tests.test_p8_histbook import _costs, _fills


class _Model:
    def num_feature(self):
        return 3

    def predict(self, X):
        return X[:, 0]


def _build(bad=None, days=60, names=20):
    def build(seg):
        start = hb.spans()[seg][0]
        grid = pd.date_range(start, periods=24 * days, freq="h")
        rng = np.random.default_rng(len(seg))
        X = rng.normal(size=(len(grid), names, 3))
        z = 0.2 * X[:, :, 0] + rng.normal(size=(len(grid), names))
        sc = np.ones((len(grid), names), dtype=bool)
        sc[:, -1] = False                                                         # a name without a scorable cell: no forecast
        starts = pd.DatetimeIndex([start, start + pd.Timedelta(days=30)])
        v = {"names": names, "rows": len(grid), "features": ["a", "b", "c"], "scorable_cells": int(sc.sum()), "cells_on_an_earlier_list": 0, "max_abs_d_causal": 0.0,
             "labels_ending_after_the_segment": 0, "features_without_a_cell": [], "same_names_as_r89": None, "scorable_as_the_cover": None, "ok": seg != bad}
        return {"seg": seg, "v": v, "grid": grid, "names": [f"S{i:02d}USDT" for i in range(names)], "scorable": sc, "Xs": X[sc], "z": z, "y": z * 100.0,
                "day": (grid.floor("D") - n6.ORIGIN).days.to_numpy(), "has_hourly": np.ones(sc.shape, dtype=bool), "never": np.arange(names) % 2 == 0, "starts": starts,
                "block": np.searchsorted(starts.asi8, grid.asi8, side="right") - 1}
    return build


def _book(means, fail=None):
    def book(seg, span, expect):
        out = ab.OUT / tb.name_of(seg)
        out.mkdir(parents=True, exist_ok=True)
        (out / "validity_book.json").write_text(json.dumps({"status": "FAIL" if seg == fail else "PASS", "priced_share": 1.0, "entries_skipped": {"funding_floor": 2}}))
        if seg == fail:
            print("validity FAIL — planted")
            raise SystemExit(2)
        assert tb.forecast_of(seg).exists()                                       # the book reads the forecast the pass saved
        f = _fills(seg, means[seg], seed=len(seg))
        f.to_parquet(out / "fills.parquet", index=False)
        g = ab.hedged_stats(f, hb._days(span[0], span[1]), span[2])
        (out / "gate.json").write_text(json.dumps({**g, "verdict": "CLEARS"}))
        print("a number that must not be printed before every check")
        return g
    return book


def _world(tmp_path, monkeypatch, heading="### R102 — the frozen TREES and R99's frozen ONE-DAY short book (REGISTERED 2026-11-27 — the text as drafted the same day)"):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "docs").mkdir(exist_ok=True)
    (tmp_path / "docs" / "PLAN.md").write_text(f"## 8\n\n{heading}\n\nQuestion: …\n")
    monkeypatch.setattr(bt, "PLAN", tmp_path / "docs" / "PLAN.md")
    monkeypatch.setattr(bt, "READS", tmp_path / "reads.csv")
    monkeypatch.setattr(ab, "OUT", tmp_path / "allbook")
    monkeypatch.setattr(tb, "OUT", tmp_path / "thirdbook")
    monkeypatch.setattr(hb, "BASE100", tmp_path / "base100.parquet")


def _earlier(tmp_path):
    """R101's three sets of fills and R100 (B)'s base, planted: the broad book's other two universes."""
    for s in ("pre", "f34", "f5"):
        d = tmp_path / "allbook" / f"r101_{s}"
        d.mkdir(parents=True, exist_ok=True)
        _fills(s, 30.0, seed=11, every=12).to_parquet(d / "fills.parquet", index=False)
    base = pd.concat([_fills(s, 20.0, seed=7, every=15).assign(seg=s) for s in ("pre", "f34", "f5")] + [_fills("pre", 0.0).assign(seg="f12")], ignore_index=True)
    base.to_parquet(hb.BASE100, index=False)
    return base


def test_the_constants_the_lists_and_the_builds_arguments_are_the_registrations():
    assert tb.SAMPLE == ("f34", "f5") and tb.APART == "pre" and tb.SCORABLE == {"pre": 114_739, "f34": 693_279, "f5": 339_836} and tb.DAYS_MIN == {"f34": 470, "f5": 245}
    assert (tb.T_BAR, tb.T_BROAD, tb.N_SMALL, tb.COST_MD5) == (1.645, 2.39, 2_500, "af948d10f6ef409c40832cd46a42e2dc")
    assert tb.LISTS == {"pre": t6.LISTS["pre"], "f34": t6.LISTS["f34"], "f5": t6.F5_COINS_CSV} and tb.name_of("f5") == "r102_f5"
    a = tb.seg_args("f5")
    assert a["members"] == t6.F5_COINS_CSV and a["fold_names"] == ("F5",) and tb.seg_args("f34")["fold_names"] == ag.CONF_FOLDS and tb.seg_args("pre")["span"] == ag.PRE_SPAN
    L = tb.earlier_lists()
    assert len(L) == 8 and [p.name for p, _ in L[4:]] == ["screen_next60_pre.csv", "screen_next60_f12.csv", "screen_next60_f34.csv", "screen_next60_f5.csv"]
    assert [e for _, e in L[:4]] == [e for _, e in L[4:]]                          # each next-sixty list ends where its member list does
    S = hb.spans()
    assert [len(hb._days(S[s][0], S[s][1])) for s in tb.SAMPLE] == [485, 255]


def test_the_sentence_names_its_four_outcomes_and_the_license_needs_a_positive_ranking():
    v = tb.verdict102
    assert v(33.0, 20.0, [30.0, 40.0]) == "REPLICATES" and v(1.645, 1.0, [1.0, 1.0]) == "REPLICATES"
    assert v(1.64, 1.0, [1.0, 1.0]) == "LEANS" and v(40.0, 20.0, [50.0, -1.0]) == "LEANS" and v(40.0, 20.0, [50.0, np.nan]) == "LEANS" and v(0.1, 20.0, [1.0, -1.0]) == "LEANS"
    assert v(-1.0, 20.0, [1.0, -3.0]) == "NOT DETECTABLE" and v(0.0, 20.0, [1.0, -1.0]) == "NOT DETECTABLE" and v(-40.0, 20.0, [-30.0, -50.0]) == "FAILS"
    assert v(np.nan, 1.0, [1.0, 1.0]) == "NOT DETECTABLE" and v(5.0, 0.0, [1.0, 1.0]) == "NOT DETECTABLE"
    assert "put before Vadim" in tb.licensed("REPLICATES", 0.01) and tb.licensed("REPLICATES", -0.001).startswith("nothing") and tb.licensed("REPLICATES", np.nan).startswith("nothing")
    assert tb.licensed("LEANS", 0.01).startswith("nothing is built") and "closed" in tb.licensed("FAILS", 0.01) and "closed" in tb.licensed("NOT DETECTABLE", 0.01)


def test_the_guard_refuses_a_draft_and_a_second_read(tmp_path, monkeypatch):
    _world(tmp_path, monkeypatch, heading="### R102 — DRAFT (NOT registered: nothing below runs before Vadim's word on this text) — the frozen TREES")
    with pytest.raises(SystemExit, match="DRAFT"):
        tb.guard()
    bt.PLAN.write_text("### R102 — the frozen TREES (REGISTERED 2026-11-27 — the text as drafted the same day)\n")
    tb.guard()                                                                    # "drafted" in the registered heading is not a DRAFT
    pd.DataFrame({"read_at": ["x"], "registration": ["R101"], "fold": ["F5"], "strategy": ["s"], "params": ["{}"]}).to_csv(bt.READS, index=False)
    tb.guard()                                                                    # another registration's row
    pd.DataFrame({"read_at": ["x"], "registration": ["R102"], "fold": ["F5"], "strategy": ["s"], "params": ["{}"]}).to_csv(bt.READS, mode="a", header=False, index=False)
    with pytest.raises(SystemExit, match="once"):
        tb.guard()
    bt.READS.unlink()
    tb.OUT.mkdir()
    for name in ("a.json", "gate.json"):
        (tb.OUT / name).write_text("{}")
        with pytest.raises(SystemExit, match="once"):
            tb.guard()
        (tb.OUT / name).unlink()
    bt.PLAN.write_text("### R101 — another block\n")
    with pytest.raises(SystemExit, match="registration"):
        tb.guard()


def test_validity_2_and_3_hold_the_covers_cells_the_inputs_and_the_midnight_days():
    good = {"cells_on_an_earlier_list": 0, "max_abs_d_causal": 0.0, "labels_ending_after_the_segment": 0, "features_without_a_cell": [], "same_names_as_r89": True, "scorable_as_the_cover": True}
    assert tb.seg_ok(good) and tb.seg_ok({**good, "max_abs_d_causal": None, "same_names_as_r89": None, "scorable_as_the_cover": None})
    for bad in ({"cells_on_an_earlier_list": 1}, {"max_abs_d_causal": 0.5}, {"labels_ending_after_the_segment": 3}, {"features_without_a_cell": ["wiki_dev"]}, {"same_names_as_r89": False},
                {"scorable_as_the_cover": False}):
        assert not tb.seg_ok({**good, **bad}), bad
    start, end, _ = hb.spans()["f5"]
    t = pd.date_range(start, end - pd.Timedelta(hours=1), freq="h")
    fc = pd.DataFrame({"t": np.repeat(t, 10), "symbol": np.tile([f"S{i}" for i in range(10)], len(t)), "f": 1.0})
    dec = pd.DataFrame({"t": [t[0], t[24]], "hold": [288, 576]})
    c = tb.check("f5", start, end)
    r = c(fc, dec)
    assert r["ok"] and r["decision_days_n10"] == 255 and r["decision_days_floor"] == 245
    assert not c(fc, dec.assign(hold=[288, 300]))["ok"] and not c(fc, dec.assign(t=[t[0], t[25]]))["ok"] and not c(fc[fc["t"] >= t[24]], dec)["ok"]
    assert c(fc[(fc["t"] < t[24 * 100]) | (fc["t"] >= t[24 * 110]) | (fc["symbol"] != "S0")], dec)["ok"]                # ten days of nine names: 245 left — the floor
    assert not c(fc[(fc["t"] < t[24 * 100]) | (fc["t"] >= t[24 * 111]) | (fc["symbol"] != "S0")], dec)["ok"]            # eleven: under it
    short = fc[fc["t"] < t[24 * 50]]
    assert tb.check("pre", start, end, expect=False)(short, dec)["ok"] and tb.check("pre", start, end)(short, dec)["ok"]  # the pre-history, apart: no floor and no span
    assert tb.check("f5", start, end, expect=False)(short, dec)["ok"] and not c(short, dec)["ok"]


def test_the_read_is_one_silent_pass_two_gates_two_ledger_rows_once_and_the_rows_by_hand(tmp_path, monkeypatch, capsys):
    _world(tmp_path, monkeypatch)
    _costs(tmp_path)
    base = _earlier(tmp_path)
    means = {"f34": 45.0, "f5": 60.0}
    g = tb.read(build_=_build(), book_=_book(means), model=_Model(), expect=False, apart_=False)
    out = capsys.readouterr().out
    assert "must not be printed" not in out and "R102 (A):" in out and "R102 (B):" in out and out.index("R102 (A):") > out.index("F5: the market")   # nothing before the last check
    S, B = hb.spans(), {s: _build()(s) for s in tb.SAMPLE}

    # (A): the pooled IC over the two segments, R89's sentence
    F = {s: n6.score(B[s], _Model()) for s in tb.SAMPLE}
    r = n6.pooled_ic([(F[s], B[s]["z"], B[s]["day"]) for s in tb.SAMPLE])
    a = json.loads((tb.OUT / "a.json").read_text())
    assert np.isclose(a["ic"], r["ic"]) and np.isclose(a["se"], r["se"]) and a["verdict"] == "CONFIRMED AT THE TAKER BAR" and a["cells"] == 2 * 24 * 60 * 19
    assert set(a["segments"]) == {"F3+F4", "F5"} and all(x["ic"] > 0.1 for x in a["segments"].values())
    fc = pd.read_parquet(tb.forecast_of("f34"))
    assert len(fc) == 24 * 60 * 19 and "S19USDT" not in set(fc["symbol"]) and a["forecast_md5"]["f34"] == hb._md5(tb.forecast_of("f34"))

    # (B): the third sixty's row and the sentence
    P = {s: _fills(s, means[s], seed=len(s)) for s in tb.SAMPLE}
    rows = [ab.hedged_stats(P[s], hb._days(S[s][0], S[s][1]), S[s][2]) for s in tb.SAMPLE]
    n = np.array([x["trades"] for x in rows], float)
    mean = float((n * [x["mean"] for x in rows]).sum() / n.sum())
    se = float(np.sqrt(((n * [x["se"] for x in rows]) ** 2).sum()) / n.sum())
    assert np.isclose(g["third_sixty"]["mean"], mean) and np.isclose(g["third_sixty"]["se"], se) and g["verdict"] == tb.verdict102(mean, se, [x["mean"] for x in rows]) == "REPLICATES"
    assert "put before Vadim" in g["licenses"] and json.loads((tb.OUT / "validity.json").read_text())["status"] == "PASS"
    led = pd.read_csv(bt.READS)
    assert led["registration"].tolist() == ["R102"] * 2 and led["fold"].tolist() == ["F3+F4", "F5"]
    j = json.loads((ab.OUT / "r102_f5" / "gate.json").read_text())
    assert "verdict" not in j and j["r91s_word_on_this_segment_alone_not_the_gate"] == "CLEARS"
    with pytest.raises(SystemExit, match="once"):
        tb.read(build_=_build(), book_=_book(means), model=_Model(), expect=False, apart_=False)

    # described: two of three positions are on wide names — 2,500 a side a leg of 2 against 4 (+8 / 3 a position), × 1.5 costs −(4 + 4 + 1.5) / 3
    var = pd.read_csv(tb.OUT / "variants.csv").set_index("row")
    assert "2,500" in var.index[1] and "1.5" in var.index[2] and np.isclose(var.iloc[0]["third sixty"], mean)
    assert np.isclose(var.iloc[1]["third sixty"], mean + 8.0 / 3) and np.isclose(var.iloc[2]["third sixty"], mean - (4.0 + 4.0 + 1.5) / 3)
    tiers = pd.read_csv(tb.OUT / "by_tier.csv")
    tog = tiers[tiers["sample"] == "together"].set_index("tier")
    assert np.allclose(tog.loc[["5-15M", "30-60M", "no wide row"], "share"], 1 / 3) and np.isclose(tog.loc["5-15M", "other_cost"], 8.0) and set(tiers["sample"]) == {"F3+F4", "F5", "together"}
    tab = pd.read_csv(tb.OUT / "samples.csv").set_index("sample")
    x = P["f5"]["hedged_net_bps"] - ab.HEDGE_BPS
    assert np.isclose(tab.loc["F5", "USDT a day on 10,000"], x.sum() / 255) and tab.loc["THE THIRD SIXTY (the gate)", "days"] == 485 + 255 and np.isclose(tab.loc["F3+F4", "last part"], rows[0]["last_half"])
    yrs = pd.read_csv(tb.OUT / "by_year.csv")
    assert yrs[["sample", "year"]].values.tolist() == [["F3+F4", 2024], ["F3+F4", 2025], ["F5", 2026]] and yrs["positions"].sum() == g["third_sixty"]["trades"]

    # the broad book: each universe's own row and the three together, day-clustered within a period
    w = pd.read_csv(tb.OUT / "broad_book.csv")
    m101 = {s: _fills(s, 30.0, seed=11, every=12) for s in ("pre", "f34", "f5")}
    in_sample = base[base["seg"].isin(["pre", "f34", "f5"])]
    assert w["positions"].tolist() == [sum(map(len, m101.values())), len(in_sample), int(n.sum()), sum(map(len, m101.values())) + len(in_sample) + int(n.sum())]
    assert np.isclose(w.loc[2, "pooled"], mean) and np.isclose(w.loc[2, "se"], se) and np.isnan(w.loc[2, "PRE"]) and np.isfinite(w.loc[3, "PRE"])
    allx = pd.concat([*m101.values(), in_sample, *P.values()])
    assert np.isclose(w.loc[3, "pooled"], (allx["hedged_net_bps"] - ab.HEDGE_BPS).mean())
    both = pd.concat([m101["f5"], in_sample[in_sample["seg"] == "f5"], P["f5"]], ignore_index=True)
    assert np.isclose(w.loc[3, "F5"], ab.hedged_stats(both, hb._days(S["f5"][0], S["f5"][1]), S["f5"][2])["mean"])
    blocks = pd.read_csv(tb.OUT / "a_by_block.csv")
    assert blocks["seg"].tolist() == ["F3+F4", "F3+F4", "F5", "F5"] and (blocks["names"] == 19).all() and (blocks["ic"] > 0.1).all()
    md = (tb.OUT / "read.md").read_text()
    assert "these rows equal the gate on disk: True" in md and "REPLICATES" in md and "THE BROAD BOOK" in md and "against the 2.39 of the alternative that was not taken" in md


def test_a_failed_build_or_book_leaves_no_forecast_no_money_file_no_gate_and_no_ledger_row(tmp_path, monkeypatch, capsys):
    _world(tmp_path, monkeypatch)
    _earlier(tmp_path)
    means = {"f34": 45.0, "f5": 60.0}
    with pytest.raises(SystemExit) as e:                                         # validity (2) on the second segment: before any forecast
        tb.read(build_=_build(bad="f5"), book_=_book(means), model=_Model(), expect=False, apart_=False)
    assert e.value.code == 2 and "validity (2) failed on F5" in capsys.readouterr().out
    assert not tb.forecast_of("f34").exists() and not (tb.OUT / "a.json").exists() and not bt.READS.exists() and "VOID" in (tb.OUT / "read.md").read_text()
    with pytest.raises(SystemExit) as e:                                         # validity (3) on the second book: the first one's money is removed
        tb.read(build_=_build(), book_=_book(means, fail="f5"), model=_Model(), expect=False, apart_=False)
    out = capsys.readouterr().out
    assert e.value.code == 2 and "must not be printed" not in out and "R102 (A)" not in out and "validity (3) failed on F5" in out
    assert not (tb.OUT / "gate.json").exists() and not (tb.OUT / "a.json").exists() and not bt.READS.exists() and json.loads((tb.OUT / "validity.json").read_text())["status"] == "FAIL"
    assert not tb.forecast_of("f34").exists() and not tb.forecast_of("f5").exists() and not (ab.OUT / "r102_f34" / "fills.parquet").exists() and not (ab.OUT / "r102_f34" / "gate.json").exists()
    assert (ab.OUT / "r101_f34" / "fills.parquet").exists()                      # R101's files are not this read's to remove
    tb.guard()                                                                    # a void read is not a read: the rerun is allowed
    (hb.BASE100).unlink()
    with pytest.raises(SystemExit) as e:                                         # validity (4): an earlier universe's fills are not there
        tb.read(build_=_build(), book_=_book(means), model=_Model(), expect=False, apart_=False)
    assert e.value.code == 2 and "a file is not the registration's" in capsys.readouterr().out and not bt.READS.exists()


def test_the_pre_history_apart_says_what_it_yields_and_costs_the_read_nothing(tmp_path, monkeypatch):
    _world(tmp_path, monkeypatch)
    tb.OUT.mkdir()
    o = tb.apart(_Model(), False, build_=_build(), book_=_book({"pre": 10.0}))
    span = hb.spans()["pre"]
    assert o["sample"] == "PRE" and o["ic"]["ic"] > 0.1 and o["build"]["names"] == 20
    assert np.isclose(o["book"]["mean"], ab.hedged_stats(_fills("pre", 10.0, seed=3), hb._days(span[0], span[1]), span[2])["mean"])
    o = tb.apart(_Model(), False, build_=_build(), book_=_book({"pre": 10.0}, fail="pre"))
    assert o["book"]["void"]["status"] == "FAIL" and "ic" in o
    def broken(seg):
        raise ValueError("no bars")
    o = tb.apart(_Model(), False, build_=broken)
    assert "no bars" in o["failed"] and json.loads((tb.OUT / "apart_pre.json").read_text())["failed"]
