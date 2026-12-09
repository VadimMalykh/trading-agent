"""R115's own arithmetic (`ft2/trainspan.py`) on planted cells and planted fills: the span, the files and the bars are the registration's;
the guard refuses a DRAFT heading, a missing FT2_COMMIT and a second read; the builds' label-free reports are held to the registration's
lines; the fit is the pre-history's cells alone with every label ending two days before the scored build's first bar, and the FILE's
forecast equals R105's saved W1 forecast to the bit (a moved bit voids; an absent file → fitted twice); a void BEFORE the ledger row spends
nothing and a void AFTER it leaves the row standing with no money file; the pooled row and the three words by hand; the described rows
re-price the same positions by hand-computable amounts. No market file."""
import hashlib
import json

import numpy as np
import pandas as pd
import pytest

from ft2 import allbook as ab, allgbm as ag, backtest as bt, histbook as hb, refit, refitdev as rd, trainspan as ts

FEATS = [*ag.R89_FEATURES, *refit.CANDLE_BUILT, *refit.SIZE_COST]
NAMES = [f"N{i:02d}USDT" for i in range(30)]
R101 = [{"sample": "PRE", "trades": 1483, "mean": 34.42707994248296, "se": 15.129250594481025}, {"sample": "F3+F4", "trades": 1408, "mean": 22.294984004817024, "se": 23.4843551689761},
        {"sample": "F5", "trades": 509, "mean": 20.580961490913467, "se": 42.07103034078973}]
HEADING = '### R115 — REGISTERED 2026-12-09 17:12 UTC on Vadim\'s "handover/push. R115 in the next session" — the text as drafted'


def cells(tag, start, days=40, n=30, seed=0):
    rng = np.random.default_rng(seed)
    grid = pd.date_range(start, periods=days * 24, freq="h", tz="UTC")
    X = rng.uniform(0, 1, (len(grid), n, len(FEATS))).astype(np.float32)
    raw = 0.3 * (X[:, :, FEATS.index("ret_1d")] - 0.5) + rng.normal(0, 0.5, (len(grid), n))
    sigh = np.full(raw.shape, 100.0)
    y = raw * 100.0
    z = np.clip(y / sigh, -5, 5)
    sc = np.ones(raw.shape, dtype=bool)
    return rd.Cells(tag, grid, NAMES[:n], FEATS, sc, sc.copy(), z, y, sigh, np.zeros(raw.shape), X[sc].reshape(-1, len(FEATS)))


def cache(c, **report):
    """A build as `refitdev.build_one` caches it: the arrays and the label-free report."""
    rd.CACHE.mkdir(parents=True, exist_ok=True)
    np.savez(rd.CACHE / f"{c.tag}.npz", grid=c.grid.asi8, names=np.asarray(c.names, dtype=str), feats=np.asarray(c.feats, dtype=str), scorable=c.scorable, cell=c.cell, z=c.z, y=c.y, sigh=c.sigh,
             fund=c.fund, Xs=c.Xs)
    rep = {"tag": c.tag, "ok": True, "the_33_in_order": True, "max_abs_d_causal_candles": 0.0, "max_abs_d_causal_new": 0.0, "scorable_cells": int(c.scorable.sum()),
           "market_last_bar": str(c.grid[-1] + pd.Timedelta(hours=1)), **report}
    (rd.CACHE / f"{c.tag}.json").write_text(json.dumps(rep))


def fills(mean, seed=0, every=10):
    """One short a symbol on every `every`-th day of the span, held a day: other cost 8 bps (two legs of 4), hedged net = gross − 10 − 8 + 1."""
    start, end, _ = ts.span()
    rng = np.random.default_rng(seed)
    rows = []
    for d in pd.date_range(start, end - pd.Timedelta(days=2), freq=f"{every}D"):
        for s in NAMES[:3]:
            gross = mean + ab.HEDGE_BPS + 10.0 + 8.0 - 1.0 + rng.normal(0, 30.0)
            rows.append({"id": len(rows), "t": d, "symbol": s, "fold": "F6", "side": -1, "size": 1.0, "exec": "taker", "entry_t": d + pd.Timedelta(minutes=5),
                         "exit_t": d + pd.Timedelta(days=1, minutes=5), "entry_px": 100.0, "exit_px": 100.0, "gross_bps": gross, "mkt_bps": 0.0, "hedged_bps": gross, "fee_bps": 10.0,
                         "other_cost_bps": 8.0, "p_fill": 0.0, "funding_bps": 1.0, "net_bps": gross - 10.0 - 8.0 + 1.0, "hedged_net_bps": gross - 10.0 - 8.0 + 1.0,
                         "why": "left_tenth", "hold": 288, "signal": -1.0})
    return pd.DataFrame(rows)


def planted_book(mean, fail=False, seen=None):
    def book(S):
        if seen is not None:
            seen["ledger_rows_when_the_book_starts"] = int((pd.read_csv(bt.READS)["registration"] == "R115").sum()) if bt.READS.exists() else 0
        out = ab.OUT / ts.NAME
        out.mkdir(parents=True, exist_ok=True)
        (out / "validity_book.json").write_text(json.dumps({"status": "FAIL" if fail else "PASS", "priced_share": 1.0, "entries_skipped": {"funding_floor": 2}}))
        if fail:
            print("validity FAIL — planted")
            raise SystemExit(2)
        f = fills(mean)
        f.to_parquet(out / "fills.parquet", index=False)
        g = ab.hedged_stats(f, hb._days(S[0], S[1]), S[2])
        (out / "gate.json").write_text(json.dumps({**g, "verdict": "NOT DETECTABLE"}))
        print("R91's word on the sample alone must not be printed")
        return g
    return book


@pytest.fixture
def world(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "PLAN.md").write_text(f"## 8\n\n{HEADING}\n\nQuestion: …\n")
    monkeypatch.setattr(bt, "PLAN", tmp_path / "docs" / "PLAN.md")
    monkeypatch.setattr(bt, "READS", tmp_path / "reads.csv")
    monkeypatch.setattr(ab, "OUT", tmp_path / "allbook")
    monkeypatch.setattr(ts, "OUT", tmp_path / "trainspan")
    monkeypatch.setattr(hb, "OUT", tmp_path / "histbook")
    monkeypatch.setattr(rd, "OUT", tmp_path / "refit")
    monkeypatch.setattr(rd, "CACHE", tmp_path / "refit" / "cache")
    monkeypatch.setattr(rd, "JOBS", 1)
    monkeypatch.setitem(ag.PARAMS, "n_estimators", 30)
    monkeypatch.setitem(ag.PARAMS, "min_child_samples", 200)
    monkeypatch.setattr(ts, "DAYS_MIN", 30)
    monkeypatch.setenv("FT2_COMMIT", "abc1234")
    ts.OUT.mkdir()
    hb.OUT.mkdir()
    (hb.OUT / "gate.json").write_text(json.dumps({"verdict": "SUGGESTIVE", "pooled": {"mean": 27.33}, "samples": R101}))
    C = {"pre": cells("pre", "2023-03-01", seed=1), "f12": cells("f12", "2023-04-05", seed=2)}      # the pre-history's last days end after the scored build's first bar − 2 days
    for c in C.values():
        cache(c)
    rd.forecast(C, rd.Recipe(), "W1")                                                               # R105's saved forecast of B0, by R105's own function
    (tmp_path / "data").mkdir()
    days = pd.date_range("2023-03-01", "2024-09-30", freq="D", tz="UTC")
    pd.concat([pd.DataFrame({"symbol": s, "day": days, "spread_cal_bps": 2.0, "imp_10000": 3.0, "imp_2500": 1.0, "dollar_vol": 1e7 if i % 2 else 4e7}) for i, s in enumerate(NAMES)],
              ignore_index=True).to_parquet(tmp_path / "data" / "cost_daily_wide.parquet", index=False)    # a leg of 4 at 10,000, of 2 at 2,500
    return C


def test_the_span_the_files_and_the_bars_are_the_registrations():
    stamp = lambda s: pd.Timestamp(s, tz="UTC")                                  # noqa: E731
    S = ts.span()
    assert S == (stamp("2023-05-03"), stamp("2024-09-01"), stamp("2024-01-01")) and len(hb._days(S[0], S[1])) == 487
    assert all(hashlib.md5(p.read_bytes()).hexdigest() == m for p, m in ts.LISTS.values()) and ts.LISTS["f12"][1].startswith("0e55255d") and ts.LISTS["pre"][1].startswith("901782ce")
    assert ts.SCORABLE == {"pre": 714_084, "f12": 696_580} and ts.CUT == stamp("2024-09-01") and (ts.DAYS_MIN, ts.COVER_MIN, ts.T_BAR, ts.T_WEAK, ts.N_SMALL, ts.STOP) == (470, 0.99, 2.39, 1.645, 2_500, 0.20)
    r = ts.RECIPE
    assert r == rd.Recipe() and f"{r.key()}_W1.npy" == ts.W1_NAME and r.inputs() == ag.R89_FEATURES and len(r.inputs()) == 33 and r.label == "r87"
    assert (r.params()["n_estimators"], r.params()["learning_rate"], r.params()["num_leaves"], r.params()["min_child_samples"], ag.SEED) == (300, 0.03, 15, 2000, 87)
    assert rd.WALK["W1"] == (("pre",), "f12") and rd.EMBARGO == pd.Timedelta(days=2)
    assert ts.COST_MD5 == "c0f0c89c0b258fb9315f7dd6f1b3d56c" and ts.R101_GATE_MD5.startswith("d9f39e04") and ts.R101_PRINTED == {"PRE": (1483, 34.4, 15.1), "F3+F4": (1408, 22.3, 23.5), "F5": (509, 20.6, 42.1)}
    assert sum(ts.R101_DAYS.values()) == 1240 and (ts.REG, ts.NAME, ts.LABEL) == ("R115", "r115_f12", "F1+F2")


def test_the_three_words_and_the_pooled_row_by_hand():
    v = ts.verdict115
    assert v(1.0, 2.39) == "REPLICATES" and v(26.0, 3.0) == "REPLICATES"
    assert v(0.0, 2.39) == "UNCHANGED" and v(-5.0, 2.5) == "UNCHANGED" and v(10.0, 2.38) == "UNCHANGED" and v(10.0, 1.645) == "UNCHANGED" and v(-10.0, 1.645) == "UNCHANGED"
    assert v(10.0, 1.644) == "WEAKENED" and v(-10.0, 1.0) == "WEAKENED" and v(-10.0, -3.0) == "WEAKENED"
    assert v(np.nan, 2.5) == "NOT A NUMBER" and v(1.0, np.nan) == "NOT A NUMBER"
    own = {"sample": "F1+F2", "trades": 1300, "mean": 26.0, "se": 21.0}
    p = hb.pooled([*R101, own])
    n = np.array([1483, 1408, 509, 1300.0])
    m, se = np.array([R101[0]["mean"], R101[1]["mean"], R101[2]["mean"], 26.0]), np.array([R101[0]["se"], R101[1]["se"], R101[2]["se"], 21.0])
    assert p["trades"] == 4700 and np.isclose(p["mean"], (n * m).sum() / 4700) and np.isclose(p["se"], np.sqrt(((n * se) ** 2).sum()) / 4700) and np.isclose(p["t"], p["mean"] / p["se"])
    p3 = hb.pooled(R101)                                                         # R101's three alone: the +27.3, t 2.05 the registration's Gate line names as KNOWN
    assert round(p3["mean"], 1) == 27.3 and round(p3["t"], 2) == 2.05


def test_the_guard_refuses_a_draft_no_commit_and_a_second_read(world, monkeypatch):
    assert ts.guard() == "abc1234"                                               # "drafted" in the registered heading is not a DRAFT
    bt.PLAN.write_text("### R115 — DRAFT 2026-12-09, NOT REGISTERED (decision DR1)\n")
    with pytest.raises(SystemExit, match="DRAFT"):
        ts.guard()
    bt.PLAN.write_text("### R114 — another block\n")
    with pytest.raises(SystemExit, match="registration"):
        ts.guard()
    bt.PLAN.write_text(f"{HEADING}\n")
    monkeypatch.delenv("FT2_COMMIT")
    with pytest.raises(SystemExit, match="FT2_COMMIT"):
        ts.guard()
    monkeypatch.setenv("FT2_COMMIT", "abc1234")
    pd.DataFrame({"read_at": ["x"], "registration": ["R101"], "fold": ["PRE"], "strategy": ["s"], "params": ["{}"]}).to_csv(bt.READS, index=False)
    ts.guard()                                                                   # another registration's row
    pd.DataFrame({"read_at": ["x"], "registration": ["R115"], "fold": ["F1+F2"], "strategy": ["s"], "params": ["{}"]}).to_csv(bt.READS, mode="a", header=False, index=False)
    with pytest.raises(SystemExit, match="once"):
        ts.guard()
    bt.READS.unlink()
    (ts.OUT / "gate.json").write_text("{}")
    with pytest.raises(SystemExit, match="once"):
        ts.guard()


def test_the_builds_reports_are_held_to_the_registrations_lines(world, monkeypatch):
    v = ts.builds_validity(expect=False)
    assert v["ok"] and v["builds"]["pre"]["ok"] and v["builds"]["f12"]["scorable_cells"] == 40 * 24 * 30 and v["builds"]["f12"]["no_bar_at_or_after_the_cut"]
    assert not ts.builds_validity(expect=True)["ok"]                             # the planted counts are not the registered 714,084 / 696,580, the names not the lists'
    monkeypatch.setattr(ts, "SCORABLE", {"pre": 28_800, "f12": 28_800})
    assert not ts.builds_validity(expect=True)["builds"]["f12"]["names_of_the_list"]
    for bad in ({"ok": False}, {"the_33_in_order": False}, {"max_abs_d_causal_candles": 1.0}, {"max_abs_d_causal_candles": None}, {"max_abs_d_causal_new": 0.5}, {"scorable_cells": 28_799},
                {"market_last_bar": "2024-09-01 00:05:00+00:00"}):
        cache(world["f12"], **bad)
        assert not ts.builds_validity(expect=False)["ok"], bad
    cache(world["f12"], market_last_bar="2024-09-01 00:00:00+00:00")             # a close stamped at the cut is the last bar before it
    assert ts.builds_validity(expect=False)["ok"]
    late = cells("f12", "2024-08-01", seed=3)                                    # 40 days from 2024-08-01: bars after 2024-09-01
    cache(late, market_last_bar="2024-09-01 00:00:00+00:00")
    assert not ts.builds_validity(expect=False)["builds"]["f12"]["no_bar_at_or_after_the_cut"]
    swapped = cells("f12", "2023-04-05", seed=2)
    swapped.feats[0], swapped.feats[1] = swapped.feats[1], swapped.feats[0]
    cache(swapped)
    assert not ts.builds_validity(expect=False)["builds"]["f12"]["the_33_in_order"]
    (rd.CACHE / "pre.npz").unlink()
    v = ts.builds_validity(expect=False)
    assert not v["ok"] and v["builds"]["pre"] == {"present": False, "ok": False}


def test_the_fit_is_the_pre_historys_cells_alone_and_the_files_forecast_is_r105s_to_the_bit(world):
    C = world
    v, fc, f = ts.fit_forecast(C)
    pre, s = C["pre"], C["f12"]
    cut = s.grid[0] - pd.Timedelta(days=2)
    by_hand = int(((pre.grid + pd.Timedelta(minutes=5 * (1 + 288))) <= cut).sum()) * 30          # the label of a bar ends a day and one 5m bar after it
    assert v["ok"] and v["train_cells"] == by_hand == v["by_build"]["pre"] and list(v["by_build"]) == ["pre"] and by_hand < 40 * 24 * 30 and v["pre_alone"]
    assert pd.Timestamp(v["last_label_end"]) <= cut and v["labels_end_two_days_before"] and v["label_ends_by"] == str(cut)
    assert v["w1_present"] and v["identity_max_abs_d"] == 0.0 and v["file_against_the_fitted_object_max_abs_d"] == 0.0 and v["inputs"] == 33
    assert v["model_md5"] == hashlib.md5((ts.OUT / "model.txt").read_bytes()).hexdigest() and len(f) == 40 * 24 * 30 == len(fc) and v["scored_all_scorable"]
    assert fc["t"].min() == s.grid[0] and set(fc["symbol"]) == set(NAMES) and hb.days_n10(fc) == 40 and np.array_equal(fc["f"].to_numpy(), f)      # row-major: the flat order
    assert set(v["training_cells_without_the_input"]) == set(ag.R89_FEATURES) and max(v["training_cells_without_the_input"].values()) == 0.0
    w1 = rd.OUT / "fc" / ts.W1_NAME
    w = np.load(w1)
    w[7] += 1e-12                                                                # one cell's last bits
    np.save(w1, w)
    v2, _, _ = ts.fit_forecast(C)
    assert not v2["ok"] and v2["identity_max_abs_d"] > 0 and v2["model_md5"] == v["model_md5"]      # the fit itself is reproducible
    w1.unlink()
    v3, _, f3 = ts.fit_forecast(C)                                               # absent: fitted twice, the two files' forecasts agree to 0.0
    assert v3["ok"] and not v3["w1_present"] and v3["identity_max_abs_d"] == 0.0 and v3["model_again_md5"] == v3["model_md5"] and np.array_equal(f3, f)


def test_the_cost_rows_cover_is_counted_on_the_member_name_days(world):
    s = world["f12"]
    v = ts.cost_validity(s, expect=False)
    assert v["ok"] and v["member_name_days"] == 40 * 30 and v["cover"] == 1.0 and not v["names_without_any_row"]
    assert not ts.cost_validity(s, expect=True)["ok"]                            # the planted file is not the registered md5
    w = pd.read_parquet("data/cost_daily_wide.parquet")
    w[w["symbol"] != NAMES[0]].to_parquet("data/cost_daily_wide.parquet", index=False)              # one name of thirty without a row: 96.7 %
    v = ts.cost_validity(s, expect=False)
    assert not v["ok"] and np.isclose(v["cover"], 29 / 30) and v["names_without_any_row"] == [NAMES[0]]
    s.cell[:, 0] = False                                                         # … and no longer a member: its name-days are not asked for
    v = ts.cost_validity(s, expect=False)
    assert v["ok"] and v["member_name_days"] == 40 * 29
    rows, r = ts.r101_rows(expect=False)
    assert r["ok"] and r["rows_as_the_registration_prints_them"] and [x["trades"] for x in rows] == [1483, 1408, 509] and not ts.r101_rows(expect=True)[1]["ok"]      # not the registered md5
    (hb.OUT / "gate.json").write_text(json.dumps({"verdict": "SUGGESTIVE", "samples": [{**R101[0], "mean": 34.6}, *R101[1:]]}))
    assert not ts.r101_rows(expect=False)[1]["rows_as_the_registration_prints_them"]


def test_the_read_writes_its_row_before_the_book_pools_with_r101s_printed_rows_and_describes_by_hand(world, capsys):
    seen: dict = {}
    g = ts.read(book_=planted_book(40.0, seen=seen), expect=False)               # C from the cached builds, as the VM's read loads them
    out = capsys.readouterr().out
    assert seen["ledger_rows_when_the_book_starts"] == 1 and "must not be printed" not in out and "R115:" in out and "validity (0)–(3) PASS" in out
    S = ts.span()
    F = fills(40.0)
    own = ab.hedged_stats(F, hb._days(S[0], S[1]), S[2])
    n = np.array([1483, 1408, 509, own["trades"]], float)
    mean = float((n * [*(r["mean"] for r in R101), own["mean"]]).sum() / n.sum())
    se = float(np.sqrt(((n * [*(r["se"] for r in R101), own["se"]]) ** 2).sum()) / n.sum())
    assert np.isclose(g["pooled"]["mean"], mean) and np.isclose(g["pooled"]["se"], se) and np.isclose(g["own"]["mean"], own["mean"]) and g["verdict"] == ts.verdict115(own["mean"], mean / se)
    assert g["verdict"] in ("REPLICATES", "UNCHANGED") and g["commit"] == "abc1234" and json.loads((ts.OUT / "gate.json").read_text())["verdict"] == g["verdict"]
    led = pd.read_csv(bt.READS)
    assert led["registration"].tolist() == ["R115"] and led["fold"].tolist() == ["F1+F2"] and json.loads(led["params"][0])["commit"] == "abc1234"
    v = json.loads((ts.OUT / "validity.json").read_text())
    assert v["status"] == "PASS" and v["ledger_row_written"] and v["fit"]["identity_max_abs_d"] == 0.0 and v["days_n10"] == 40 and v["costs"]["cover"] == 1.0
    assert json.loads(led["params"][0])["model_md5"] == v["fit"]["model_md5"] == hashlib.md5((ts.OUT / "model.txt").read_bytes()).hexdigest()
    j = json.loads((ab.OUT / ts.NAME / "gate.json").read_text())
    assert "verdict" not in j and j["r91s_word_on_this_sample_alone_not_the_gate"] == "NOT DETECTABLE"
    with pytest.raises(SystemExit, match="once"):
        ts.read(book_=planted_book(40.0), expect=False)

    # the described rows: every position is on a wide name — 2,500 a side a leg of 2 against 4 (+4 a position), × 1.5 costs −4
    var = pd.read_csv(ts.OUT / "variants.csv").set_index("row")
    assert "2,500" in var.index[1] and "1.5" in var.index[2] and np.isclose(var.iloc[0]["mean"], own["mean"]) and np.isclose(var.iloc[1]["mean"], own["mean"] + 4.0) and np.isclose(var.iloc[2]["mean"], own["mean"] - 4.0)
    side = pd.read_csv(ts.OUT / "samples.csv").set_index("sample")
    assert side["days"].tolist() == [500, 485, 255, 487, 1240, 1727] and side.loc["POOLED, the four (the gate)", "positions"] == 3400 + own["trades"]
    assert np.isclose(side.loc["R101's three (known before the read)", "mean"], hb.pooled(R101)["mean"]) and np.isclose(side.loc["F1+F2 (this read)", "F2"], own["last_half"])
    parts = pd.read_csv(ts.OUT / "parts.csv")
    assert np.isclose(parts.loc[0, "USDT a day on 10,000"], (F["hedged_net_bps"] - ab.HEDGE_BPS).sum() / 487) and parts.loc[0, "hold days mean"] == 1.0 and np.isclose(parts.loc[0, "other_cost"], 8.0)
    yrs = pd.read_csv(ts.OUT / "by_year.csv")
    assert yrs["year"].tolist() == [2023, 2024] and yrs["positions"].sum() == own["trades"]
    tiers = pd.read_csv(ts.OUT / "by_tier.csv").set_index("tier")
    assert set(tiers.index) == {"5-15M", "30-60M"} and np.isclose(tiers["share"].sum(), 1.0) and np.isclose(tiers.loc["5-15M", "share"], 1 / 3)      # N01 of N00, N01, N02
    rows = json.loads((ts.OUT / "rows.json").read_text())
    s = world["f12"]
    f = pd.read_parquet(ts.OUT / "forecast.parquet")["f"].to_numpy()
    assert np.isclose(rows["g"]["ic"], ag.ic_row(s.spread(f), s.z, s.day)["ic"]) and rows["g"]["cells"] == 40 * 24 * 30 and rows["g"]["r97_ic_quoted"] == 0.0261
    assert "void" in json.loads((ts.OUT / "stop.json").read_text())             # no bars on disk: (f) voids alone, the read stands
    md = (ts.OUT / "read.md").read_text()
    assert "these rows equal the gate on disk: True" in md and "HINDSIGHT-GENERATED" in md and "F1+F2 alone" in md and "(f) R103's +20 % stop" in md and "VOID — " in md


def test_a_void_before_the_ledger_row_spends_nothing_and_the_rerun_is_allowed(world, capsys, monkeypatch):
    w1 = rd.OUT / "fc" / ts.W1_NAME
    w = np.load(w1)
    np.save(w1, w + 1e-9)
    with pytest.raises(SystemExit) as e:
        ts.read(book_=planted_book(40.0), C=world, expect=False)
    out = capsys.readouterr().out
    assert e.value.code == 2 and "validity (2)" in out and "nothing is spent" in out and not bt.READS.exists() and not (ts.OUT / "gate.json").exists() and not (ts.OUT / "forecast.parquet").exists()
    v = json.loads((ts.OUT / "validity.json").read_text())
    assert v["status"] == "FAIL" and v["ledger_row_written"] is False and "VOID" in (ts.OUT / "read.md").read_text()
    np.save(w1, w)
    monkeypatch.setattr(ts, "DAYS_MIN", 41)                                      # (3): forty days with a 00:00 bar
    with pytest.raises(SystemExit) as e:
        ts.read(book_=planted_book(40.0), C=world, expect=False)
    assert e.value.code == 2 and "validity (3)" in capsys.readouterr().out and not bt.READS.exists()
    monkeypatch.setattr(ts, "DAYS_MIN", 30)
    with pytest.raises(SystemExit) as e:                                         # (1): expect=True on planted builds — the registered counts and md5
        ts.read(book_=planted_book(40.0), C=world)
    assert e.value.code == 2 and "validity (1)" in capsys.readouterr().out and not bt.READS.exists()
    ts.guard()                                                                   # a void before the row is not a read
    g = ts.read(book_=planted_book(40.0), C=world, expect=False)
    assert g["validity"] == "PASS" and len(pd.read_csv(bt.READS)) == 1


def test_a_void_after_the_ledger_row_leaves_it_standing_with_no_money_file(world, capsys):
    with pytest.raises(SystemExit) as e:
        ts.read(book_=planted_book(40.0, fail=True), C=world, expect=False)
    out = capsys.readouterr().out
    assert e.value.code == 2 and "validity (4)" in out and "the read is SPENT" in out and "R115:" not in out
    led = pd.read_csv(bt.READS)
    assert led["registration"].tolist() == ["R115"] and led["fold"].tolist() == ["F1+F2"]
    assert not (ts.OUT / "gate.json").exists() and not (ab.OUT / ts.NAME / "fills.parquet").exists() and not (ab.OUT / ts.NAME / "gate.json").exists()
    v = json.loads((ts.OUT / "validity.json").read_text())
    assert v["status"] == "FAIL" and v["ledger_row_written"] is True and v["book"]["status"] == "FAIL"
    with pytest.raises(SystemExit, match="once"):
        ts.guard()


def test_a_cost_file_that_does_not_cover_voids_after_the_row_and_before_the_book(world, capsys):
    w = pd.read_parquet("data/cost_daily_wide.parquet")
    w[w["symbol"] != NAMES[0]].to_parquet("data/cost_daily_wide.parquet", index=False)
    seen: dict = {}
    with pytest.raises(SystemExit) as e:
        ts.read(book_=planted_book(40.0, seen=seen), C=world, expect=False)
    assert e.value.code == 2 and "validity (5)" in capsys.readouterr().out and seen == {} and len(pd.read_csv(bt.READS)) == 1 and not (ab.OUT / ts.NAME).exists()
