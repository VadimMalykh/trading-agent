"""R108's code on made-up frames — the next sixty's chain in F6's session (`ft2/f6next.py`) and the pooled sentences (`ft2/pooled.py`).

The pieces: the selection to rank 120 with its ranks 1–60 the frozen member list row for row, the coin rows by R91's Cells line, the
lists selected once and only after the member lists are frozen; `tier()` puts R91's Data-line functions on these lists and back; the
pooled statistic is R101's formula, the gate needs t ≥ 2.05 and both folds positive, the guard waits for F7's session, F7's named
registration and both ledger rows.
The REHEARSALS: (1) on test_p8_f6's planted market with the real frozen model file — the tier's build in R100's form behind its guards
(a list that shares a cell with the members is void), its book, the fold's three rows and the record; (2) on a planted TWO-FOLD market
with planted forecasts — the four books, the two records, `pooled.read` behind its real guard: P60 and P120 against the formula, one
ledger row, once; a tier whose fills are not the recorded ones voids P120 alone, a fold's sixty voids both."""
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ft2 import allbook as ab, backtest as bt, ceiling, f6, f6next as fn, pooled, universe
from test_p8_f6 import NAMES, _clock, _daily, _world

UTC = "UTC"


def _freeze_members(tmp_path, monkeypatch, d):
    """The member lists of a planted daily table, frozen in a planted ft2/ as `ft2 f6 lists` leaves them."""
    for k in ("MEMBERS_CSV", "COINS_CSV", "TYPES_CSV"):
        monkeypatch.setattr(f6, k, tmp_path / "ft2" / getattr(f6, k).name)
    for k in ("N60_CSV", "N60_COINS_CSV", "N60_TYPES_CSV"):
        monkeypatch.setattr(fn, k, tmp_path / "ft2" / getattr(fn, k).name)
    (tmp_path / "ft2").mkdir(exist_ok=True)
    m = f6.select(f6.blocks(), d)
    md5 = {f6.MEMBERS_CSV.name: f6.write_list(m, f6.MEMBERS_CSV), f6.COINS_CSV.name: f6.write_list(m, f6.COINS_CSV)}
    pd.DataFrame({"symbol": sorted(set(m["symbol"])), "contract_type": "PERPETUAL"}).to_csv(f6.TYPES_CSV, index=False)
    f6._write("lists", {"md5": {**md5, f6.TYPES_CSV.name: f6._md5(f6.TYPES_CSV)}})
    return m


def test_the_next_sixty_are_ranks_61_to_120_and_the_top_sixty_must_be_the_frozen_list(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    d = _daily(n=130)
    m = fn.select120(f6.blocks(), d)
    assert len(m) == 6 * 120 and sorted(m.loc[m["block"] == f6.START, "rank"]) == list(range(1, 121)) and "BTCUSDT" not in set(m["symbol"])
    first = m[m["block"] == f6.START]
    assert first["liq_musd"].is_monotonic_decreasing and set(first.loc[first["rank"] > 60, "symbol"]) == {f"S{i:02d}USDT" for i in range(10, 70)}      # 130 names, the 60 after the top 60
    assert fn.top_is(m, _write_tmp(tmp_path, f6.select(f6.blocks(), d))) and not fn.top_is(m, _write_tmp(tmp_path, f6.select(f6.blocks(), d).iloc[::-1]))            # row for row, in the list's order
    now, known = {"S69USDT": "PERPETUAL", "S68USDT": f6.TRADFI, "S67USDT": "PERPETUAL"}, {"S67USDT": f6.TRADFI, "S66USDT": "PERPETUAL"}
    nxt, coins, rep = fn.next_rows(m, now, known)
    assert len(nxt) == 6 * 60 and nxt["rank"].min() == 61 and rep["stock_etf_commodity_names"] == ["S67USDT", "S68USDT"] and len(coins) == 6 * 58
    t = nxt.drop_duplicates("symbol").set_index("symbol")["type"]
    assert t["S69USDT"] == "PERPETUAL" and t["S67USDT"] == f6.TRADFI and t["S66USDT"] == "PERPETUAL" and t["S20USDT"] == fn.UNKNOWN            # F5's file first, then the exchange now

    ex = pd.DataFrame({"symbol": list(now), "contract_type": list(now.values()), "underlying_type": "COIN", "onboard_date": 1})
    with pytest.raises(SystemExit, match="a look is the read"):                       # the real clock
        fn.lists(d, ex)
    _clock(monkeypatch, "2027-04-02 10:00")
    with pytest.raises(SystemExit, match="lists` first"):                             # the member lists are selected, frozen and committed first
        fn.lists(d, ex)
    monkeypatch.setattr(universe, "F5_TYPES_CSV", tmp_path / "f5types.csv")
    pd.DataFrame({"symbol": list(known), "contract_type": list(known.values())}).to_csv(tmp_path / "f5types.csv", index=False)
    _freeze_members(tmp_path, monkeypatch, d)
    rep = fn.lists(d, ex)
    assert rep["top_60_is_the_frozen_member_list"] and rep["rows_also_in_the_member_list"] == 0 and rep["coin_rows"] == 6 * 58 and rep["per_block"]["2026-09-17"] == {"next_sixty": 60, "coins": 58}
    text = (fn.OUT / fn.N60_CSV.name).read_text().splitlines()
    assert text[0] == "block,symbol,liq_musd,vol_pct,play,age_days,rank,type" and text[1].startswith("2026-09-17,S69USDT,") and text[1].endswith(",61,PERPETUAL") and len(text) == 361      # CW1's lists' own form
    with pytest.raises(SystemExit, match="once"):
        fn.lists(d, ex)
    with fn.tier():                                                                   # not yet in ft2/: no file of these names is fetched
        with pytest.raises(SystemExit, match="copy, commit and push"):
            f6.frozen()
    for k in ("N60_CSV", "N60_COINS_CSV", "N60_TYPES_CSV"):
        shutil.copy(fn.OUT / getattr(fn, k).name, getattr(fn, k))
    with fn.tier():
        assert f6.frozen() == rep["md5"] and f6.names() == fn.names() and len(fn.names()) == 60
    # a selection whose top sixty is NOT the frozen member list writes nothing (the tier is void)
    shutil.rmtree(fn.OUT)
    _freeze_members(tmp_path, monkeypatch, _daily(n=130, seed=2))
    with pytest.raises(SystemExit):
        fn.lists(d, ex)
    assert not (fn.OUT / "lists.json").exists() and json.loads((fn.OUT / "lists_void.json").read_text())["top_60_is_the_frozen_member_list"] is False


def _write_tmp(tmp_path, m) -> Path:
    p = tmp_path / f"m{len(list(tmp_path.glob('m*.csv')))}.csv"
    f6.write_list(m, p)
    return p


def test_the_tier_puts_r91s_data_line_on_these_lists_and_back_and_the_selfcheck_reads_f5s_frozen_lists(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    before = (f6.OUT, f6.TAG, f6.MEMBERS_CSV, f6.COINS_CSV, f6.TYPES_CSV)
    seen = {}
    monkeypatch.setattr(f6, "klines", lambda: seen.update(out=f6.OUT, tag=f6.TAG, members=f6.MEMBERS_CSV, coins=f6.COINS_CSV) or {"pass": True})
    assert fn.data_step("klines") == {"pass": True} and seen == {"out": fn.OUT, "tag": "f6n", "members": fn.N60_CSV, "coins": fn.N60_COINS_CSV}
    assert (f6.OUT, f6.TAG, f6.MEMBERS_CSV, f6.COINS_CSV, f6.TYPES_CSV) == before and fn.OUT != f6.OUT and fn.TAG != f6.TAG
    with pytest.raises(RuntimeError):
        with fn.tier():
            raise RuntimeError("a step that fails")
    assert (f6.OUT, f6.TAG, f6.MEMBERS_CSV) == before[:3]                             # and back after a failure
    with pytest.raises(SystemExit, match="unknown step"):
        fn.main(["read"])
    # the selfcheck: F5's nine blocks, a planted daily table, the lists it must give back planted as "frozen"
    from ft2 import folds
    starts = [a for a, _ in bt.blocks("F5", pd.Timestamp(folds.FOLDS["F5"][1], tz=UTC), bt.REFIT_DAYS)]
    d = _daily(n=130, first="2025-09-01", last="2026-09-10")
    m = fn.select120(starts, d)
    top, nxt = _write_tmp(tmp_path, m[m["rank"] <= 60].drop(columns="rank")), _write_tmp(tmp_path, m[m["rank"] > 60])
    assert fn.selfcheck(d, nxt, top)["pass"] and len(m) == len(starts) * 120
    bad = _write_tmp(tmp_path, m[m["rank"] > 60].assign(rank=lambda x: x["rank"].where(x["rank"] != 61, 62)))
    with pytest.raises(SystemExit):
        fn.selfcheck(d, bad, top)


def test_the_pooled_statistic_the_gate_and_the_guard(tmp_path, monkeypatch):
    p = pooled.pool([{"trades": 100, "mean": 40.0, "se": 20.0}, {"trades": 300, "mean": 20.0, "se": 10.0}])
    assert p["trades"] == 400 and p["mean"] == pytest.approx(25.0) and p["se"] == pytest.approx(np.sqrt((100 * 20) ** 2 + (300 * 10) ** 2) / 400) and p["t"] == pytest.approx(p["mean"] / p["se"])
    assert pooled.T_BAR == 2.05 and pooled.verdict(41.0, 20.0, [10.0, 50.0]) == "CLEARS" and pooled.verdict(40.9, 20.0, [10.0, 50.0]) == "NOT DETECTABLE"           # t 2.05 / 2.045
    assert pooled.verdict(60.0, 20.0, [-1.0, 90.0]) == "NOT DETECTABLE" and pooled.verdict(-40.0, 20.0, [-30.0, -50.0]) == "FAILS" and pooled.verdict(-39.0, 20.0, [1.0, 1.0]) == "NOT DETECTABLE"
    assert pooled.verdict(np.nan, 1.0, [1.0, 1.0]) == "NOT DETECTABLE" and pooled.sentence({"F6": {"trades": 10, "mean": 30.0, "se": 10.0}, "F7": {"trades": 10, "mean": 30.0, "se": 10.0}})["verdict"] == "CLEARS"
    assert (pooled.F7_START, pooled.F7_END) == (ab.F6_END + pd.Timedelta(days=2), ab.F6_END + pd.Timedelta(days=182)) and pooled.SESSION == pd.Timestamp("2027-10-01 10:00", tz=UTC)
    assert pooled.SPEC["F6"]["sixty"] == ab.OUT / "r99" and pooled.SPEC["F6"]["next"] == ab.OUT / fn.NAME and pooled.F7_REG is None

    monkeypatch.chdir(tmp_path)
    (tmp_path / "docs").mkdir()
    with pytest.raises(SystemExit, match="write the registration"):
        pooled.guard()
    Path("docs/PLAN.md").write_text("### R108 — DRAFT\n")
    with pytest.raises(SystemExit, match="DRAFT"):
        pooled.guard()
    Path("docs/PLAN.md").write_text("### R108 — registered\n")
    with pytest.raises(SystemExit, match="a look is the read"):
        pooled.guard()
    _clock(monkeypatch, "2027-09-20 10:00")                                           # F7's last bar has passed, September's funding file is not published
    with pytest.raises(SystemExit, match="a look is the read"):
        pooled.guard()
    _clock(monkeypatch, "2027-10-02 10:00")
    with pytest.raises(SystemExit, match="not named"):
        pooled.guard()
    monkeypatch.setattr(pooled, "F7_REG", "R111")
    with pytest.raises(SystemExit, match=r"no \(R99, F6\) row"):
        pooled.guard()
    led = lambda *rows: pd.DataFrame({"read_at": "x", "registration": [r for r, _ in rows], "fold": [f for _, f in rows], "strategy": "s", "params": "{}"}).to_csv(  # noqa: E731
        bt.READS, mode="a", header=not bt.READS.exists(), index=False)
    bt.READS.parent.mkdir(parents=True)
    led(("R99", "F6"))
    with pytest.raises(SystemExit, match=r"no \(R111, F7\) row"):
        pooled.guard()
    led(("R111", "F7"))
    pooled.guard()
    led(("R108", "F6+F7"))
    with pytest.raises(SystemExit, match="once"):
        pooled.guard()
    assert pooled.order()["ledger"] == {"(R99, F6)": True, "(R111, F7)": True, "(R108, F6+F7)": True}


# ---- rehearsal 1: the tier's build and book in F6's session, the real model file ---------------------------------------------------------
def test_the_rehearsal_the_tiers_build_in_r100s_form_its_book_the_folds_rows_and_the_record(tmp_path, monkeypatch):
    S = _world(tmp_path, monkeypatch)                                                 # 24 coins with bars, funding, positioning and cost rows over R91's market
    for k in ("N60_CSV", "N60_COINS_CSV", "N60_TYPES_CSV"):
        monkeypatch.setattr(fn, k, tmp_path / "ft2" / getattr(fn, k).name)
    six, nxt = NAMES[:12], NAMES[12:]                                                 # the planted "sixty" and "next sixty": twelve coins each, the tenth is one a day
    rows = lambda names, r0: pd.DataFrame([{"block": b, "symbol": s, "liq_musd": 100.0 - i, "vol_pct": 5.0, "play": 1.0, "age_days": 400 + i, **({"rank": r0 + i, "type": "PERPETUAL"} if r0 else {})}  # noqa: E731
                                           for b in f6.blocks() for i, s in enumerate(names)])
    md5 = {f6.MEMBERS_CSV.name: f6.write_list(rows(six, 0), f6.MEMBERS_CSV), f6.COINS_CSV.name: f6.write_list(rows(six, 0), f6.COINS_CSV)}
    f6._write("lists", {"md5": {**md5, f6.TYPES_CSV.name: f6._md5(f6.TYPES_CSV)}})
    md5n = {fn.N60_CSV.name: f6.write_list(rows(nxt, 61), fn.N60_CSV), fn.N60_COINS_CSV.name: f6.write_list(rows(nxt, 61), fn.N60_COINS_CSV)}
    pd.DataFrame({"symbol": nxt, "contract_type": "PERPETUAL"}).to_csv(fn.N60_TYPES_CSV, index=False)
    fn._write("lists", {"top_60_is_the_frozen_member_list": True, "members_md5": md5, "md5": {**md5n, fn.N60_TYPES_CSV.name: f6._md5(fn.N60_TYPES_CSV)}})
    Path("docs/PLAN.md").write_text(Path("docs/PLAN.md").read_text() + "### R108 — registered\n\n")
    with pytest.raises(SystemExit, match="a look is the read"):                       # the real clock
        fn.build(S)
    _clock(monkeypatch, "2027-04-02 10:00")
    with pytest.raises(SystemExit, match=r"no \(R99, F6\) row"):                      # after R106's rows, never before
        fn.build(S)
    bt.READS.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"read_at": "rehearsal", "registration": ["R99", "R106"], "fold": "F6", "strategy": "by hand", "params": "{}"}).to_csv(bt.READS, index=False)
    with pytest.raises(SystemExit):                                                   # this tier's Data line has no record yet: void before any bar is loaded
        fn.build(S)
    assert json.loads((fn.OUT / "build.json").read_text())["status"] == "FAIL" and not fn.FC.exists()
    for k in ("klines", "funding", "metrics", "mix", "costmerge"):
        fn._write(k, {"pass": True})

    # the sixty's own forecast and book stand in for R91's build and R99 (D)'s read (the same functions, the lists swapped)
    v6 = fn.build_tier(f6.COINS_CSV, fn.N60_CSV, f6.FC["R89"], f6.START, f6.END, f6.MARKET_START, f6.GRIDS_START, S)
    assert v6["status"] == "PASS" and v6["names_scored"] == 12 and v6["scored_member_cells"] == 0
    fn.book_tier(f6.FC["R89"], ab.NAME99, f6.START, f6.END)
    f6._write("build", {"status": "PASS"})

    # a list that shares its cells with the members is void: no forecast
    bad = tmp_path / "bad.csv"
    f6.write_list(rows(six[:2] + nxt[2:], 61), bad)
    vb = fn.build_tier(bad, f6.MEMBERS_CSV, tmp_path / "bad.parquet", f6.START, f6.END, f6.MARKET_START, f6.GRIDS_START, S)
    assert vb["status"] == "FAIL" and vb["scored_member_cells"] > 0 and not (tmp_path / "bad.parquet").exists()

    with pytest.raises(SystemExit, match="build` first"):
        fn.book()
    v = fn.build(S)
    assert v["status"] == "PASS" and v["same_names_as_r89"] and v["features"] == 33 and v["max_abs_d_causal"] == 0.0 and v["span_as_registered"] and v["names_scored"] == 12 and v["blocks"] == 6
    assert v["scored_member_cells"] == 0 and v["whole"]["under_the_floor"] == [] and v["model_as_registered"] and v["lists_md5"] == {**md5n, fn.N60_TYPES_CSV.name: f6._md5(fn.N60_TYPES_CSV)}
    fc = pd.read_parquet(fn.FC)
    assert list(fc.columns) == ["t", "symbol", "f", "z"] and set(fc["symbol"]) == set(nxt) and fc["t"].min() == f6.START and fc["t"].max() < f6.END
    with pytest.raises(SystemExit, match="made once"):
        fn.build(S)
    rec = fn.book()
    assert list(pd.read_csv(bt.READS)["registration"]) == ["R99", "R106"]                                                                   # no ledger row: described, no gate
    vb = json.loads((ab.OUT / fn.NAME / "validity_book.json").read_text())
    assert vb["status"] == "PASS" and vb["decision_days_n10"] == 180 and vb["holds_whole_days"] and vb["registration"] == "R108"
    gj = json.loads((ab.OUT / fn.NAME / "gate.json").read_text())
    assert "verdict" not in gj and "r91s_word_on_this_tier_alone_not_a_sentence_of_r108" in gj and "verdict" not in rec                    # no gate and no word in F6's session
    r = {x["row"]: x for x in rec["rows"]}
    s6, sn = pd.read_parquet(ab.OUT / "r99" / "fills.parquet").dropna(subset=["net_bps"]), pd.read_parquet(ab.OUT / fn.NAME / "fills.parquet").dropna(subset=["net_bps"])
    assert list(r) == ["the sixty: R99 (D) as read", "the next sixty (ranks 61–120)", "the 120 names"] and set(s6["symbol"]) <= set(six) and set(sn["symbol"]) <= set(nxt)
    assert r["the 120 names"]["trades"] == len(s6) + len(sn) and r["the next sixty (ranks 61–120)"]["mean"] == pytest.approx((sn["hedged_net_bps"] - 4).mean())
    assert r["the 120 names"]["mean"] == pytest.approx((pd.concat([s6, sn])["hedged_net_bps"] - 4).mean()) and "verdict" not in r["the next sixty (ranks 61–120)"]
    assert rec["fills_md5"] == {"sixty": f6._md5(ab.OUT / "r99" / "fills.parquet"), "next": f6._md5(ab.OUT / fn.NAME / "fills.parquet")} and rec["validity"] == {"sixty_build": "PASS", "sixty": "PASS", "next": "PASS", "next_build": "PASS"}
    assert json.loads((fn.OUT / fn.RECORD).read_text())["lists_md5"] == v["lists_md5"] and "no gate" in (fn.OUT / "rows.md").read_text()
    with pytest.raises(SystemExit, match="once"):
        fn.book()
    # October's validity on this fold alone, from the record as committed: PASS; a fills file that is not the recorded one voids its tier
    shutil.copy(fn.OUT / fn.RECORD, tmp_path / "ft2" / fn.RECORD)
    spec = {"F6": {**pooled.SPEC["F6"], "record": tmp_path / "ft2" / fn.RECORD}}
    fv = pooled.fold_validity("F6", spec)
    assert fv["sixty_ok"] and fv["next_ok"] and fv["members_lists_as_recorded"] and fv["next_lists_as_recorded"]
    sn.iloc[:-1].to_parquet(ab.OUT / fn.NAME / "fills.parquet", index=False)
    fv = pooled.fold_validity("F6", spec)
    assert fv["sixty_ok"] and not fv["next_ok"] and not fv["next"]["fills_md5_as_recorded"]


# ---- rehearsal 2: the two folds, planted forecasts, the pooled read ----------------------------------------------------------------------
SIX, NXT = [f"S{i:02d}USDT" for i in range(20)], [f"N{i:02d}USDT" for i in range(20)]


def _two_folds(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for d in ("data", "docs", "ft2"):
        (tmp_path / d).mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(3)
    t5 = pd.date_range(ab.F6_START, pooled.F7_END, freq="5min")
    dd = pd.date_range(t5[0] - pd.Timedelta(days=2), t5[-1] + pd.Timedelta(days=2), freq="D")
    c5, fund, cost = [], [], []
    for i, s in enumerate(SIX + NXT):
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
    Path("docs/PLAN.md").write_text("### R99 — registered\n\n### R108 — registered\n\n")
    spec = {"F6": {"start": ab.F6_START, "end": ab.F6_END, "sixty": ab.OUT / "r99", "next": ab.OUT / fn.NAME, "record": tmp_path / "ft2" / "r108_f6.json"},
            "F7": {"start": pooled.F7_START, "end": pooled.F7_END, "sixty": ab.OUT / "r99_f7", "next": ab.OUT / "r108_f7_n60", "record": tmp_path / "ft2" / "r108_f7.json"}}
    for n, (k, s) in enumerate(spec.items()):
        grid = pd.date_range(s["start"], s["end"] - pd.Timedelta(hours=1), freq="h")
        lists = {}
        for j, (tier, names) in enumerate((("sixty", SIX), ("next", NXT))):
            f = np.random.default_rng(10 * n + j).normal(size=(len(grid), len(names))).cumsum(0)
            fc = tmp_path / f"fc_{k}_{tier}.parquet"
            pd.DataFrame({"t": np.repeat(grid.to_numpy(), len(names)), "symbol": np.tile(names, len(grid)), "f": f.ravel(), "z": 0.0}).to_parquet(fc, index=False)
            fn.book_tier(fc, Path(s[tier]).name, s["start"], s["end"])
            lst = tmp_path / "ft2" / f"list_{k}_{tier}.csv"
            lst.write_text("block,symbol\n" + "".join(f"{s['start']:%Y-%m-%d},{x}\n" for x in names))
            lists[tier] = {lst.name: f6._md5(lst)}
        Path(s["record"]).write_text(json.dumps({"registration": "R108", "fold": k, "members_md5": lists["sixty"], "lists_md5": lists["next"], "top_60_is_the_frozen_member_list": True,
                                                 "fills_md5": {t: f6._md5(Path(s[t]) / "fills.parquet") for t in pooled.TIERS},
                                                 "validity": {"sixty_build": "PASS", "sixty": "PASS", "next": "PASS", "next_build": "PASS"}}))
    return spec


def test_the_rehearsal_two_folds_two_tiers_the_pooled_read_once_and_what_a_void_tier_or_fold_does(tmp_path, monkeypatch):
    _clock(monkeypatch, "2027-10-02 10:00")
    spec = _two_folds(tmp_path, monkeypatch)
    monkeypatch.setattr(pooled, "SPEC", spec)
    monkeypatch.setattr(pooled, "F7_REG", "R111")
    bt.READS.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"read_at": "rehearsal", "registration": ["R99", "R111"], "fold": ["F6", "F7"], "strategy": "by hand", "params": "{}"}).to_csv(bt.READS, index=False)
    rep = pooled.read()
    F = {k: {t: pd.read_parquet(Path(s[t]) / "fills.parquet").dropna(subset=["net_bps"]) for t in pooled.TIERS} for k, s in spec.items()}
    x = lambda *fs: pd.concat(fs)["hedged_net_bps"].to_numpy() - 4                    # noqa: E731
    p60, p120 = rep["P60"], rep["P120"]
    assert p60["trades"] == len(F["F6"]["sixty"]) + len(F["F7"]["sixty"]) > 100 and p60["mean"] == pytest.approx(x(F["F6"]["sixty"], F["F7"]["sixty"]).mean())
    assert p120["trades"] == sum(len(f) for d in F.values() for f in d.values()) and p120["mean"] == pytest.approx(x(*(f for d in F.values() for f in d.values())).mean())
    for p, tiers in ((p60, ("sixty",)), (p120, pooled.TIERS)):
        n = np.array([r["trades"] for r in p["folds"].values()], float)
        se = np.array([r["se"] for r in p["folds"].values()])
        assert p["se"] == pytest.approx(np.sqrt(((n * se) ** 2).sum()) / n.sum()) and p["t"] == pytest.approx(p["mean"] / p["se"]) and list(p["folds"]) == ["F6", "F7"]
        for k, r in p["folds"].items():                                               # a fold's row: its tiers' positions in ONE day-clustered HAC
            days = pd.date_range(spec[k]["start"], spec[k]["end"] - pd.Timedelta(1, "ns"), freq="D")
            g = ab.hedged_stats(pd.concat([F[k][t] for t in tiers], ignore_index=True), days)
            assert r["mean"] == pytest.approx(g["mean"]) and r["se"] == pytest.approx(g["se"]) and r["trades"] == g["trades"]
        assert p["verdict"] == pooled.verdict(p["mean"], p["se"], [r["mean"] for r in p["folds"].values()])
    assert p120["folds"]["F6"]["se"] < p60["folds"]["F6"]["se"]                       # two tiers on the same days see further than one
    led = pd.read_csv(bt.READS)
    assert list(zip(led["registration"], led["fold"]))[-1] == ("R108", "F6+F7") and len(led) == 3 and json.loads((pooled.OUT / "gate.json").read_text())["P60"]["verdict"] == p60["verdict"]
    parts = pd.read_csv(pooled.OUT / "parts.csv")
    assert len(parts) == 4 and (parts["share_on_the_twelve"] == 0).all() and "P120 — the 120 names" in (pooled.OUT / "read.md").read_text()
    with pytest.raises(SystemExit, match="once"):
        pooled.read()

    # a void TIER: F7's next sixty is not the file its record names → P120 VOID, P60 as before
    monkeypatch.setattr(pooled, "OUT", tmp_path / "output/pooled/void_tier")
    keep = (Path(spec["F7"]["next"]) / "fills.parquet").read_bytes()
    F["F7"]["next"].iloc[:-1].to_parquet(Path(spec["F7"]["next"]) / "fills.parquet", index=False)
    rep2 = pooled.read(guarded=False)
    assert rep2["P120"] == "VOID" and rep2["P60"]["mean"] == pytest.approx(p60["mean"]) and not rep2["validity"]["F7"]["next_ok"] and rep2["validity"]["F7"]["sixty_ok"] and len(pd.read_csv(bt.READS)) == 3
    (Path(spec["F7"]["next"]) / "fills.parquet").write_bytes(keep)
    # a void FOLD: F6's sixty failed R99's validity → both sentences VOID, nothing summarised
    vb = Path(spec["F6"]["sixty"]) / "validity_book.json"
    vb.write_text(json.dumps({**json.loads(vb.read_text()), "decision_days_n10": 160}))
    monkeypatch.setattr(pooled, "OUT", tmp_path / "output/pooled/void_fold")
    with pytest.raises(SystemExit):
        pooled.read(guarded=False)
    g = json.loads((pooled.OUT / "gate.json").read_text())
    assert g["P60"] == "VOID" and g["P120"] == "VOID" and not (pooled.OUT / "read.md").exists()
