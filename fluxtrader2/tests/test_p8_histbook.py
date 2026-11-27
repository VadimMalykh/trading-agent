"""R101's own arithmetic (`ft2/histbook.py`) on planted fills: the spans and the frozen files are the registration's; the pooled row is
the positions' mean with the samples' se combined as years apart; the sentence names its four outcomes and needs every sample positive;
the guard refuses a DRAFT heading, a second read and a read before DA2; validity (2) holds R88's cells and IC; a sample's book needs
whole-day holds decided at 00:00; a failed book leaves no money file, no gate and no ledger row; the described rows re-price the same
positions by hand-computable amounts."""
import hashlib
import json

import numpy as np
import pandas as pd
import pytest

from ft2 import allbook as ab, allgbm as ag, backtest as bt, cycost as cy, histbook as hb

SYMS = ("AAAUSDT", "BBBUSDT", "BTCUSDT")                      # two wide names and one of the twelve (priced from the tape's own file)


def _fills(seg, mean, seed=0, every=10):
    """One position a symbol on every `every`-th day of the sample's span: a short held a day, the wide names' other cost 8 bps
    (two legs of 4), the twelve's 3; hedged net = gross − 10 − other + 1."""
    start, end, _ = hb.spans()[seg]
    rng = np.random.default_rng(seed)
    days = pd.date_range(start, end - pd.Timedelta(days=2), freq=f"{every}D")
    rows = []
    for d in days:
        for s in SYMS:
            other = 3.0 if s == "BTCUSDT" else 8.0
            gross = mean + hb.ab.HEDGE_BPS + 10.0 + other - 1.0 + rng.normal(0, 30.0)
            rows.append({"id": len(rows), "t": d, "symbol": s, "fold": "F6", "side": -1, "size": 1.0, "exec": "taker", "entry_t": d + pd.Timedelta(minutes=5),
                         "exit_t": d + pd.Timedelta(days=1, minutes=5), "entry_px": 100.0, "exit_px": 100.0, "gross_bps": gross, "mkt_bps": 0.0, "hedged_bps": gross, "fee_bps": 10.0,
                         "other_cost_bps": other, "p_fill": 0.0, "funding_bps": 1.0, "net_bps": gross - 10.0 - other + 1.0, "hedged_net_bps": gross - 10.0 - other + 1.0,
                         "why": "left_tenth", "hold": 288, "signal": -1.0})
    return pd.DataFrame(rows)


def _book(means, fail=None):
    def book(seg, span, expect):
        out = ab.OUT / hb.name_of(seg)
        out.mkdir(parents=True, exist_ok=True)
        (out / "validity_book.json").write_text(json.dumps({"status": "FAIL" if seg == fail else "PASS", "priced_share": 1.0, "entries_skipped": {"funding_floor": 2}}))
        if seg == fail:
            print("validity FAIL — planted")
            raise SystemExit(2)
        f = _fills(seg, means[seg], seed=len(seg))
        f.to_parquet(out / "fills.parquet", index=False)
        g = ab.hedged_stats(f, hb._days(span[0], span[1]), span[2])
        (out / "gate.json").write_text(json.dumps({**g, "verdict": "CLEARS"}))
        print("a number that must not be printed before every sample's validity")
        return g
    return book


def _world(tmp_path, monkeypatch, heading="### R101 — R99's frozen ONE-DAY short book (registered 2026-11-27, the text as drafted)"):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "PLAN.md").write_text(f"## 8\n\n{heading}\n\nQuestion: …\n")
    monkeypatch.setattr(bt, "PLAN", tmp_path / "docs" / "PLAN.md")
    monkeypatch.setattr(bt, "READS", tmp_path / "reads.csv")
    monkeypatch.setattr(ab, "OUT", tmp_path / "allbook")
    monkeypatch.setattr(hb, "OUT", tmp_path / "histbook")
    monkeypatch.setattr(hb, "DA2", tmp_path / "da2.json")
    monkeypatch.setattr(hb, "BASE100", tmp_path / "base100.parquet")
    (tmp_path / "da2.json").write_text(json.dumps({"status": "READ", "verdict": "STANDS"}))


def _costs(tmp_path):
    (tmp_path / "data").mkdir()
    days = pd.date_range("2021-12-01", "2026-09-30", freq="D", tz="UTC")
    wide = lambda sp, i10, i25: pd.concat([pd.DataFrame({"symbol": s, "day": days, "spread_cal_bps": sp, "imp_10000": i10, "imp_2500": i25, "dollar_vol": dv})       # noqa: E731
                                           for s, dv in (("AAAUSDT", 1e7), ("BBBUSDT", 4e7))], ignore_index=True)
    wide(2.0, 3.0, 1.0).to_parquet(tmp_path / "data" / "cost_daily_wide.parquet", index=False)             # a leg of 4 at 10,000, of 2 at 2,500
    wide(4.0, 8.0, 5.0).to_parquet(tmp_path / "data" / "cost_daily_wide_before_cy1.parquet", index=False)  # the old file: a leg of 10
    pd.DataFrame({"symbol": "BTCUSDT", "day": days, "spread_cal_bps": 1.0, "imp_10000": 1.0}).to_parquet(tmp_path / "data" / "cost_daily.parquet", index=False)


def test_the_spans_the_lists_and_the_bars_are_the_registrations():
    S = hb.spans()
    ts = lambda s: pd.Timestamp(s, tz="UTC")                                     # noqa: E731
    assert S["pre"] == (ts("2021-12-10"), ts("2023-04-24"), ts("2022-08-18"))
    assert S["f34"] == (ts("2024-09-03"), ts("2026-01-01"), ts("2025-05-01")) and S["f5"] == (ts("2026-01-03"), ts("2026-09-15"), ts("2026-05-10"))
    assert [len(hb._days(a, b)) for a, b, _ in S.values()] == [500, 485, 255] and hb.DAYS_N10 == {"pre": 500, "f5": 255}
    assert all(hashlib.md5(p.read_bytes()).hexdigest() == m for p, m in hb.LISTS.values()) and hashlib.md5(ag.MODEL_FILE.read_bytes()).hexdigest() == ag.MODEL_MD5
    assert (hb.T_BAR, hb.T_SUGG, hb.N_SMALL, hb.F34_DAYS_MIN) == (2.39, 1.645, 2_500, 470) and (hb.R88_CELLS, hb.R88_SCORABLE, hb.R88_IC, hb.IC_TOL) == (691_191, 692_711, 0.0217, 0.0005)
    assert hb.FORECAST["f5"] == (ab.FORECAST, ab.FORECAST_MD5) and hb.FORECAST["pre"][1] == "e441d9ad74175b156ce934a375c7846d" and hb.name_of("f34") == "r101_f34"


def test_the_pooled_row_is_the_positions_mean_and_the_sentence_names_its_four_outcomes():
    p = hb.pooled([{"trades": 100, "mean": 10.0, "se": 5.0}, {"trades": 200, "mean": 40.0, "se": 10.0}, {"trades": 100, "mean": 20.0, "se": 8.0}])
    assert p["trades"] == 400 and np.isclose(p["mean"], 27.5) and np.isclose(p["se"], np.sqrt(500.0 ** 2 + 2000.0 ** 2 + 800.0 ** 2) / 400) and np.isclose(p["t"], p["mean"] / p["se"])
    assert np.isnan(hb.pooled([{"trades": 100, "mean": 10.0, "se": 5.0}, {"trades": 0, "mean": np.nan, "se": np.nan}])["mean"])
    v = hb.verdict101
    assert v(27.5, 5.5, [10.0, 40.0, 20.0]) == "CLEARS" and v(2.39, 1.0, [1.0, 1.0, 1.0]) == "CLEARS"
    assert v(27.5, 5.5, [10.0, 40.0, -0.1]) == "SUGGESTIVE" and v(27.5, 5.5, [10.0, 40.0, np.nan]) == "SUGGESTIVE"        # the bar met, a sample not positive
    assert v(2.38, 1.0, [1.0, 1.0, 1.0]) == "SUGGESTIVE" and v(1.645, 1.0, [1.0, -5.0, 1.0]) == "SUGGESTIVE"
    assert v(1.64, 1.0, [1.0, 1.0, 1.0]) == "NOT DETECTABLE" and v(-1.0, 1.0, [1.0, 1.0, 1.0]) == "NOT DETECTABLE"
    assert v(-2.0, 1.0, [-1.0, -1.0, -1.0]) == "FAILS" and v(np.nan, 1.0, [1.0, 1.0, 1.0]) == "NOT DETECTABLE" and v(5.0, 0.0, [1.0, 1.0, 1.0]) == "NOT DETECTABLE"


def test_the_guard_refuses_a_draft_a_second_read_and_a_read_before_da2(tmp_path, monkeypatch):
    _world(tmp_path, monkeypatch, heading="### R101 — DRAFT 2026-11-26, NOT REGISTERED until Vadim's word on this text")
    with pytest.raises(SystemExit, match="DRAFT"):
        hb.guard()
    _world_heading = "### R101 — R99's frozen ONE-DAY short book (registered 2026-11-27 — the text as drafted 2026-11-26)"
    bt.PLAN.write_text(f"{_world_heading}\n")
    hb.guard()                                                                    # "drafted" in the registered heading is not a DRAFT
    hb.DA2.write_text(json.dumps({"status": "VOID"}))
    with pytest.raises(SystemExit, match="DA2"):
        hb.guard()
    hb.DA2.unlink()
    with pytest.raises(SystemExit, match="DA2"):
        hb.guard()
    hb.DA2.write_text(json.dumps({"status": "READ"}))
    pd.DataFrame({"read_at": ["x"], "registration": ["R100"], "fold": ["N60"], "strategy": ["s"], "params": ["{}"]}).to_csv(bt.READS, index=False)
    hb.guard()                                                                    # another registration's row
    pd.DataFrame({"read_at": ["x"], "registration": ["R101"], "fold": ["PRE"], "strategy": ["s"], "params": ["{}"]}).to_csv(bt.READS, mode="a", header=False, index=False)
    with pytest.raises(SystemExit, match="once"):
        hb.guard()
    bt.READS.unlink()
    hb.OUT.mkdir()
    (hb.OUT / "gate.json").write_text("{}")
    with pytest.raises(SystemExit, match="once"):
        hb.guard()
    bt.PLAN.write_text("### R100 — another block\n")
    with pytest.raises(SystemExit, match="registration"):
        hb.guard()


def test_validity_2_holds_r88s_cells_its_ic_and_the_midnight_days():
    S = hb.spans()["f34"]
    good = {"scorable_cells": 692_711, "ic_cells": 691_191, "ic": 0.02173, "days_n10": 481, "model_features": 33, "features": 33, "same_names_as_r89": True, "features_without_a_cell": [],
            "max_abs_d_causal": 0.0, "list_md5": hb.LISTS["f34"][1], "model_md5": ag.MODEL_MD5, "first": str(S[0]), "last": str(S[1] - pd.Timedelta(hours=1))}
    assert hb.f34_ok(good) and hb.f34_ok({**good, "ic": 0.02219, "max_abs_d_causal": None}) and hb.f34_ok({**good, "ic": 0.02121, "days_n10": 470})
    for bad in ({"ic": 0.02225}, {"ic": 0.02115}, {"ic": np.nan}, {"ic_cells": 691_190}, {"scorable_cells": 692_712}, {"days_n10": 469}, {"max_abs_d_causal": 1.0}, {"features": 32},
                {"same_names_as_r89": False}, {"features_without_a_cell": ["x"]}, {"list_md5": "0"}, {"model_md5": "0"}, {"last": "2025-12-30 23:00:00+00:00"}):
        assert not hb.f34_ok({**good, **bad}), bad
    t = pd.date_range("2026-03-01", periods=72, freq="h", tz="UTC")
    fc = pd.DataFrame({"t": np.repeat(t, 12), "symbol": np.tile([f"S{i}" for i in range(12)], 72), "f": 1.0})
    fc.loc[(fc["t"] == t[24]) & fc["symbol"].isin(["S0", "S1", "S2"]), "f"] = np.nan                                     # the second midnight: nine names
    assert hb.days_n10(fc) == 2


def test_a_samples_book_is_decided_at_midnight_held_whole_days_and_fills_its_span():
    start, end, _ = hb.spans()["f5"]
    t = pd.date_range(start, end - pd.Timedelta(hours=1), freq="h")
    fc = pd.DataFrame({"t": np.repeat(t, 10), "symbol": np.tile([f"S{i}" for i in range(10)], len(t)), "f": 1.0})
    dec = pd.DataFrame({"t": [t[0], t[24]], "hold": [288, 576]})
    c = hb.check("f5", start, end)
    r = c(fc, dec)
    assert r["ok"] and r["decision_days_n10"] == 255 and r["forecast_fills_the_span"] and r["decisions_at_midnight"] and r["holds_whole_days"]
    assert not c(fc, dec.assign(hold=[288, 300]))["ok"] and not c(fc, dec.assign(t=[t[0], t[25]]))["ok"]
    assert not c(fc[fc["t"] >= t[24]], dec)["ok"] and not c(fc[fc["t"] < t[-24]], dec)["ok"]                             # a day missing at either end
    assert not hb.check("pre", start, end)(fc, dec)["ok"] and hb.check("pre", start, end, expect=False)(fc, dec)["ok"]   # PRE's count is 500
    short = fc[fc["t"] < t[24 * 100]]
    assert hb.check("f34", start, end)(fc, dec)["decision_days_as_registered"] is False and hb.check("f5", start, end)(short, dec)["decision_days_as_registered"] is False


def test_the_read_pools_the_three_books_logs_three_rows_once_and_describes_by_hand(tmp_path, monkeypatch, capsys):
    _world(tmp_path, monkeypatch)
    _costs(tmp_path)
    means = {"pre": 25.0, "f34": 45.0, "f5": 60.0}
    base = pd.concat([_fills(s, 20.0, seed=7, every=15).assign(seg=s) for s in hb.SAMPLES] + [_fills("pre", 0.0).assign(seg="f12")], ignore_index=True)
    base.to_parquet(hb.BASE100, index=False)
    g = hb.read(book_=_book(means), expect=False)
    out = capsys.readouterr().out
    assert "must not be printed" not in out and "R101:" in out
    S = hb.spans()
    F = {s: _fills(s, means[s], seed=len(s)) for s in hb.SAMPLES}
    rows = [ab.hedged_stats(F[s], hb._days(S[s][0], S[s][1]), S[s][2]) for s in hb.SAMPLES]
    n = np.array([r["trades"] for r in rows], float)
    mean = float((n * [r["mean"] for r in rows]).sum() / n.sum())
    se = float(np.sqrt(((n * [r["se"] for r in rows]) ** 2).sum()) / n.sum())
    assert np.isclose(g["pooled"]["mean"], mean) and np.isclose(g["pooled"]["se"], se) and g["verdict"] == hb.verdict101(mean, se, [r["mean"] for r in rows]) == "CLEARS"
    assert json.loads((hb.OUT / "gate.json").read_text())["verdict"] == "CLEARS" and json.loads((hb.OUT / "validity.json").read_text())["status"] == "PASS"
    led = pd.read_csv(bt.READS)
    assert led["registration"].tolist() == ["R101"] * 3 and led["fold"].tolist() == ["PRE", "F3+F4", "F5"]
    j = json.loads((ab.OUT / "r101_pre" / "gate.json").read_text())
    assert "verdict" not in j and j["r91s_word_on_this_sample_alone_not_the_gate"] == "CLEARS"
    with pytest.raises(SystemExit, match="once"):
        hb.read(book_=_book(means), expect=False)

    # the described rows: two of three positions are on wide names — the old file's leg is 10 against 4 (−12 a position), 2,500 a side 2 (+4), × 1.5 costs −4 / −1.5
    var = pd.read_csv(hb.OUT / "variants.csv").set_index("row")
    gate, old, small, half = (var.loc[k] for k in (var.index[0], var.index[1], var.index[2], var.index[3]))
    assert "OLD" in var.index[1] and "2,500" in var.index[2] and "1.5" in var.index[3] and np.isclose(gate["pooled"], mean)
    assert np.isclose(old["pooled"], mean - 8.0) and np.isclose(small["pooled"], mean + 8.0 / 3) and np.isclose(half["pooled"], mean - (4.0 + 4.0 + 1.5) / 3)
    assert np.isclose(old["PRE"], gate["PRE"] - 8.0) and np.isclose(old["PRE se"], gate["PRE se"])                       # a constant shift a name: the se of the wide / twelve mix moves little
    tiers = pd.read_csv(hb.OUT / "by_tier.csv").set_index("tier")
    assert np.allclose(tiers.loc[["5-15M", "30-60M", "no wide row"], "share"], 1 / 3) and np.isclose(tiers.loc["5-15M", "other_cost"], 8.0) and np.isclose(tiers.loc["no wide row", "other_cost"], 3.0)
    tab = pd.read_csv(hb.OUT / "samples.csv").set_index("sample")
    x = F["f5"]["hedged_net_bps"] - ab.HEDGE_BPS
    assert np.isclose(tab.loc["F5", "USDT a day on 10,000"], x.sum() / 255) and tab.loc["POOLED (the gate)", "days"] == 500 + 485 + 255 and np.isclose(tab.loc["F3+F4", "F4"], rows[1]["last_half"])
    yrs = pd.read_csv(hb.OUT / "by_year.csv")
    assert yrs[["sample", "year"]].values.tolist() == [["PRE", 2021], ["PRE", 2022], ["PRE", 2023], ["F3+F4", 2024], ["F3+F4", 2025], ["F5", 2026]] and yrs["positions"].sum() == g["pooled"]["trades"]
    whole = pd.read_csv(hb.OUT / "whole_history.csv")
    in_sample = base[base["seg"].isin(hb.SAMPLES)]
    assert whole["positions"].tolist() == [len(in_sample), len(in_sample) + g["pooled"]["trades"]] and np.isclose(whole.loc[0, "pooled"], (in_sample["hedged_net_bps"] - ab.HEDGE_BPS).mean())
    md = (hb.OUT / "read.md").read_text()
    assert "these rows equal the gate on disk: True" in md and "the positions on coins of the twelve: 0.333" in md and "F3+F4's members alone" in md
    assert np.allclose(hb.legs(pd.read_parquet("data/cost_daily_wide.parquet"), {"BTCUSDT"}).to_numpy(), cy.leg_table(pd.read_parquet("data/cost_daily_wide.parquet"), {"BTCUSDT"}).to_numpy())


def test_a_failed_book_leaves_no_money_file_no_gate_and_no_ledger_row(tmp_path, monkeypatch, capsys):
    _world(tmp_path, monkeypatch)
    with pytest.raises(SystemExit) as e:
        hb.read(book_=_book({"pre": 25.0, "f34": 45.0, "f5": 60.0}, fail="f34"), expect=False)
    assert e.value.code == 2
    out = capsys.readouterr().out
    assert "must not be printed" not in out and "validity (3) failed on F3+F4" in out
    assert not (hb.OUT / "gate.json").exists() and not bt.READS.exists() and json.loads((hb.OUT / "validity.json").read_text())["status"] == "FAIL"
    assert not (ab.OUT / "r101_pre" / "fills.parquet").exists() and not (ab.OUT / "r101_pre" / "gate.json").exists() and "VOID" in (hb.OUT / "read.md").read_text()
    hb.guard()                                                                    # a void read is not a read: the rerun is allowed
    _world(tmp_path / "x", monkeypatch) if (tmp_path / "x").mkdir() is None else None
    (hb.OUT).mkdir(parents=True, exist_ok=True)
    with pytest.raises(SystemExit) as e:                                         # expect=True on a world without the registration's files: validity (1) / (2) / (4)
        hb.read(book_=_book({"pre": 25.0, "f34": 45.0, "f5": 60.0}))
    assert e.value.code == 2 and "a file is not the registration's" in capsys.readouterr().out and not bt.READS.exists()
