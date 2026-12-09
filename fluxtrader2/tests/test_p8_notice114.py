"""R114 (`ft2/noticeevent.py`, `confirm`) on planted bars, no network: the confirmation on one fold — the dead row named out by validity (9)
and the row before the first member block by the Eligible line; the pre-market checks (the list, the activity count) void BEFORE the ledger
row and spend nothing; the ledger row is appended before the market is loaded and stands after a void; gate (A) on the trimmed mean of the
3-day hold with the two halves by release date; money (B) the sold unit with EVERY cell in — a planted squeeze is closed at the bar after
the first close at or above twice the entry price and takes the plain mean (without it gate (A) confirms and (B) keeps); a cost row missing on the entry
day is the name's latest within 7 days before, and a cell without one voids (B) alone; a cell short of its funding settlements voids the
run with no y; the read is made once."""
import dataclasses
import hashlib
import json

import numpy as np
import pandas as pd
import pytest

from ft2 import backtest as bt
from ft2 import krevent, listing, noticeevent, notices, universe, upgevent

D = lambda s: pd.Timestamp(s, tz="UTC")  # noqa: E731
BAR = pd.Timedelta("5min")
EV = [f"EV{k}USDT" for k in range(1, 9)]
MEM_A = [f"A{k}USDT" for k in range(1, 6)]
MEM_B = [f"B{k}USDT" for k in range(1, 7)]
STOCK = ["STK1USDT", "STK2USDT"]                      # in the full member file only: not these names' peers
DEAD, EARLY, PD1 = "DEAD1USDT", "EARLY1USDT", "PD1USDT"
WEEKS = 20
DAY0 = D("2023-06-05")                                # a Monday
BLOCK_A, BLOCK_B = DAY0 + pd.Timedelta(days=2), DAY0 + pd.Timedelta(days=70)
REL, FALL = -0.10, -0.04
COINS, FULL = "coins.csv", "full.csv"


def _at(day, clock):
    return DAY0 + pd.Timedelta(days=day) + pd.Timedelta(clock)


N0, N1, N2, N3, N4 = _at(1, "08:00:10.100"), _at(9, "07:01:08.922"), _at(11, "09:30:00.412"), _at(80, "08:00:00"), _at(100, "06:29:56.380")
NOTICES = [(300, "tag", N0, [EARLY], None),                                   # before the first member block (day 2): out by the Eligible line
           (301, "tag", N1, ["EV1USDT", "EV2USDT", "EV3USDT"], None),
           (302, "spot_delist", N2, ["EV4USDT", "EV5USDT", DEAD], None),      # DEAD's contract did not trade before the notice: out by validity (9)
           (303, "tag", N3, ["EV6USDT", "EV7USDT"], None),
           (304, "spot_delist", N4, ["EV8USDT", "EV1USDT"], None),
           (201, "perp_delist", _at(30, "09:00:00.100"), [PD1], _at(36, "00:00:00"))]
SPLIT = str((DAY0 + pd.Timedelta(days=40)).date())                              # five cells released before, four from


def _market(squeeze=None, seed=0):
    rng = np.random.default_rng(seed)
    n = WEEKS * 7 * 288
    idx = pd.date_range(DAY0 + BAR, periods=n, freq="5min", name="t")
    cols = [*EV, DEAD, EARLY, PD1, *MEM_A, *MEM_B, *STOCK, "BTCUSDT"]
    r = rng.normal(0, 0.0005, (n, len(cols)))
    hit = None
    for _, _, t0, names, _ in NOTICES:
        i0 = idx.get_loc(upgevent.decision_close(t0))
        for s in names:
            j = cols.index(s)
            r[i0, j] += REL
            r[i0 + 2:i0 + 2 + 288, j] += FALL / 288
            if (s, t0) == squeeze:                                            # a squeeze: the price triples over ten bars, 100 bars after the entry
                r[i0 + 1 + 100:i0 + 1 + 110, j] += np.log(3.0) / 10
                hit = i0 + 1 + 100
    r[:, cols.index(DEAD)] = 0.0
    close = pd.DataFrame(100 * np.exp(np.cumsum(r, axis=0)), index=idx, columns=cols)
    return bt.Market(close, close * 1.001, close * 0.999, pd.DataFrame(1e6, index=idx, columns=cols)), hit


def _costs(M, hole=None, none=()):
    """Every name's leg 10 bps a day. `hole` (name, t0): no row on the entry day or after, a row of 30 three days before. `none`: no row at all."""
    n, k = M.close.shape
    days = pd.date_range(M.index[0].floor("D"), M.index[-1].floor("D"), freq="D")
    leg = np.full((len(days), k), 10.0)
    if hole:
        j, p = list(M.columns).index(hole[0]), days.get_loc(hole[1].floor("D"))
        leg[p - 3, j], leg[p - 2:p + 5, j] = 30.0, np.nan
    for s in none:
        leg[:, list(M.columns).index(s)] = np.nan
    one = np.ones((len(days), k))
    rate = np.where(np.arange(n)[:, None] % 96 == 0, 0.5, 0.0) * np.ones((1, k))
    return bt.Costs(days, leg, one * 0, one, np.cumsum(rate, axis=0), np.cumsum(rate * M.close.to_numpy(), axis=0))


def _plant(tmp_path, monkeypatch, M, C, name="t114"):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("FT2_COMMIT", "abc1234")
    rows = []
    for nid, kind, t0, names, eff in NOTICES:
        for s in names:
            rows.append({"symbol": s, "base": s[:-4], "mult": 1.0, "kind": kind, "t0": t0, "ts_known": t0, "release": t0, "id": nid, "code": f"c{nid}", "fold": "F5",
                         "block": BLOCK_A if t0 < BLOCK_B else BLOCK_B, "perp_first": D("2022-01-01"), "perp_first_source": "archive 5m", "perp_age_days": 500, "member_at_t0": False,
                         "twelve": False, "n_in_notice": len(names), "prior_tag": s == "EV1USDT" and kind == "spot_delist", "effective": eff, "title": f"Notice {nid}"})
    lst = tmp_path / "notices_f5.csv"
    L = pd.DataFrame(rows)[notices.LIST_COLS]
    L.to_csv(lst, index=False)
    out = tmp_path / "output" / "listing"
    monkeypatch.setattr(noticeevent, "OUT", out)
    monkeypatch.setattr(krevent, "OUT", out)
    monkeypatch.setattr(noticeevent, "DRAWS", 2000)
    monkeypatch.setattr(listing, "window", lambda folds: (M.index[0], M.index[-1] + BAR))
    coin = pd.concat([pd.DataFrame({"block": BLOCK_A, "symbol": MEM_A}), pd.DataFrame({"block": BLOCK_B, "symbol": MEM_B})], ignore_index=True)
    full = pd.concat([coin, pd.DataFrame({"block": BLOCK_A, "symbol": STOCK}), pd.DataFrame({"block": BLOCK_B, "symbol": STOCK})], ignore_index=True)
    monkeypatch.setattr(universe, "members", lambda path=None, hindsight=None: full if str(path) == FULL else coin)
    seen = {"guard": [], "ledger_at_market": [], "activity": []}
    monkeypatch.setattr(bt, "READS", tmp_path / "confirmation_reads.csv")

    def guard(folds, registration, reexecute=None):
        seen["guard"].append((tuple(folds), registration))
        r = pd.read_csv(bt.READS) if bt.READS.exists() else pd.DataFrame(columns=["registration", "fold"])
        if len(r[(r["registration"] == registration) & r["fold"].isin(folds)]):
            raise SystemExit(f"{registration} has already read {list(folds)}: a fold is read once per question")
        return list(folds)
    monkeypatch.setattr(bt, "_guard", guard)
    monkeypatch.setattr(bt, "market", lambda syms, end, start=None, needs=(): (seen["ledger_at_market"].append(bt.READS.exists()), M)[1])
    costs = {"now": C}
    monkeypatch.setattr(bt, "load_costs", lambda index, cols, end, cost_mult=1.0, close=None: costs["now"])
    today = pd.read_csv(lst)
    for c in ("t0", "effective"):
        today[c] = pd.to_datetime(today[c], utc=True, format="ISO8601")
    today = today.assign(why="eligible", tick=today["base"])
    monkeypatch.setattr(notices, "events", lambda write=True: today)
    monkeypatch.setattr(notices, "coverage", lambda L: L[["symbol", "t0", "kind"]].assign(before=1.0, alive_1d=1.0, alive_3d=1.0))
    monkeypatch.setattr(notices, "cells", lambda L, cov: L[["symbol"]].assign(cell_1d=L["effective"].notna().to_numpy()))
    dead = {"now": {DEAD}}

    def activity(Lg):
        seen["activity"].append(len(Lg))
        A = Lg[["symbol", "t0", "kind", "fold", "list"]].reset_index(drop=True)
        A["bars_24h_before"], A["traded_24h_before"] = 288, np.where(A["symbol"].isin(dead["now"]), 0, 288)
        return A.assign(live=A["traded_24h_before"] >= notices.LIVE_MIN)
    monkeypatch.setattr(notices, "activity", activity)
    stamps = {s: M.index[::96].as_unit("ns").asi8 for s in M.columns}
    table = {"now": stamps}
    monkeypatch.setattr(noticeevent, "funding_stamps", lambda symbols, table_name=noticeevent.FUNDING_TABLE: {s: v for s, v in table["now"].items() if s in set(symbols)})
    out.mkdir(parents=True, exist_ok=True)
    krevent.fp_paths(name)[0].write_text("symbol,rows\n")
    day = lambda t: f"{t:%Y-%m-%d}"  # noqa: E731
    spec = dataclasses.replace(noticeevent.spec_r114(), list_path=lst, list_md5=hashlib.md5(lst.read_bytes()).hexdigest(), list_rows=len(L), gate_rows=11, named_dead=((DEAD, day(N2)),),
                               named_early=((EARLY, day(N0)),), cells=9, kind_cells={"tag": 5, "spot_delist": 4}, members_csv=COINS, full_members_csv=FULL, min_members=3, split=SPLIT,
                               halves=(f"before {SPLIT}", f"from {SPLIT}"), half_cells=(5, 4))
    return spec, seen, {"dead": dead, "table": table, "stamps": stamps, "costs": costs}, out / name


def test_r114s_registered_constants():
    s = noticeevent.spec_r114()
    assert (s.registration, s.cells, s.kind_cells, s.gate_hold, s.seed, s.min_members, s.stop, s.entry_mult, s.heavy) == ("R114", 73, {"tag": 46, "spot_delist": 27}, 864, 114, 25, 2.0, 2.0, (4.0, 2.0))
    assert s.folds == ("F5",) and s.list_md5 == "9e95005206ab9e55360ed8ea44400c2d" and (s.list_rows, s.gate_rows) == (106, 80) and s.split == "2026-05-01" and s.half_cells == (37, 36)
    assert len(s.named_dead) == 5 and len(s.named_early) == 2 and s.members_csv == universe.F5_COINS_CSV and s.full_members_csv == universe.F5_MEMBERS_CSV and s.list_path == notices.LISTS["f5"]
    L = noticeevent.load_events(s.list_path, s.list_tag)                                                         # the frozen list itself: stamps and kinds, no price
    G = L[L["kind"].isin(noticeevent.GATE_KINDS)].reset_index(drop=True)
    named = {f"{a} {b}" for a, b in (*s.named_dead, *s.named_early)}
    keys = noticeevent._keys(G["symbol"], G["t0"])
    K = G[[k not in named for k in keys]]
    cut = pd.Timestamp(s.split, tz="UTC")
    assert hashlib.md5(s.list_path.read_bytes()).hexdigest() == s.list_md5 and len(L) == 106 and len(G) == 80 and sorted(k for k in keys if k in named) == sorted(named) and (L["list"] == "f5").all()
    assert len(K) == 73 and K["kind"].value_counts().to_dict() == s.kind_cells and K["id"].nunique() == 19 and ((K["release"] < cut).sum(), (K["release"] >= cut).sum()) == s.half_cells and not K["twelve"].any()


def test_a_squeeze_is_closed_at_the_bar_after_twice_the_entry_price_and_takes_the_money_with_every_cell_in(tmp_path, monkeypatch):
    """One squeeze in nine cells: the trimmed POINT estimate leaves it out and stays negative, but the draws that hold its week twice carry it
    into se_trim — on so few cells gate (A) does not confirm either; the money sentence, every cell in, does not keep."""
    M, hit = _market(squeeze=("EV8USDT", N4))
    C = _costs(M, hole=("EV5USDT", N2))
    spec, seen, knobs, out = _plant(tmp_path, monkeypatch, M, C)
    text = noticeevent.confirm("t114", spec=spec)
    V = json.loads((out / "validity.json").read_text())
    assert seen["guard"] == [(("F5",), "R114")] and seen["ledger_at_market"] == [True] and seen["activity"] == [11]               # the ledger row before the market; the 11 gate rows counted
    led = pd.read_csv(tmp_path / "confirmation_reads.csv")
    assert led["registration"].tolist() == ["R114"] and led["fold"].tolist() == ["F5"] and led["strategy"].tolist() == ["notice_sold_3d_stop2"] and json.loads(led["params"][0])["stop"] == 2.0
    assert V["status"] == "PASS" and V["0_guard"]["logged_as"] == "R114" and V["9_status"] == "PASS" and V["8_status"] == "PASS" and V["2_gate_rows"] == 11 and V["3_rows_named_dead"] == 1
    assert V["3_cells"] == 9 and V["3_cells_by_kind"] == {"tag": 5, "spot_delist": 4} and V["3_dropped_as_registered"] and list(V["3_dropped"].values()) == ["before the folds' first member block"]
    assert V["3_halves"] == {spec.halves[0]: 5, spec.halves[1]: 4} and V["3_notices_by_half"] == {spec.halves[0]: 2, spec.halves[1]: 2} and V["3_block_is_the_frozen_block"]
    assert V["5_min_members"] == {"1d": 5, "3d": 5} and V["8_min_settlements_in_the_hold"] == 9 and V["6_money_row_identity"]["unstopped_sold_gross_funding_vs_minus_a"] <= 1e-9 and V["6_k_trim"] == [1, 1]
    fam = pd.read_csv(out / "holds.csv").set_index("hold")
    assert fam.loc["3d", "gate"] and not fam.loc["1d", "gate"] and fam.loc["3d", "n"] == 9 and fam.loc["3d", "k_trim"] == 1 and fam.loc["3d", "M_trim"] < -300 and abs(fam.loc["3d", "u_trim"]) < 2
    assert fam.loc["3d", f"M_trim {spec.halves[0]}"] < 0 and fam.loc["3d", f"M_trim {spec.halves[1]}"] < 0 and fam.loc["3d", f"n {spec.halves[1]}"] == 4 and fam.loc["3d", "M"] > 0      # the plain mean is the squeeze's
    assert "**Verdict (A): NOT CONFIRMED — the gate hold 3d.**" in text and "**Verdict (B): DOES NOT KEEP.** Stopped cells: 1 of 9." in text
    E = pd.read_csv(out / "events.csv").set_index(["symbol", "id"])
    assert len(E) == 9 and DEAD not in E.index.get_level_values(0) and EARLY not in E.index.get_level_values(0)
    e8 = E.loc[("EV8USDT", 304)]
    close, j = M.close.to_numpy(), M.columns.get_loc("EV8USDT")
    ent = M.index.get_loc(upgevent.decision_close(N4)) + bt.LATENCY
    first = ent + 1 + int(np.flatnonzero(close[ent + 1:ent + 864, j] >= 2.0 * close[ent, j])[0])                # the first close at or above twice the entry price …
    assert e8["stopped_registered"] and pd.Timestamp(e8["exit_t_registered"]) == M.index[first + 1] and hit < first < hit + 10   # … and the unit is closed at the NEXT bar
    assert e8["own_registered"] < -10_000 and e8["H_no_stop"] < e8["H_registered"] < -9_000 and e8["y_3d"] > 15_000 and not E["stopped_registered"].drop(("EV8USDT", 304)).any()
    e5 = E.loc[("EV5USDT", 302)]                                                                                # no cost row on its entry day: the latest within 7 days before (30), doubled on the entry day
    assert e5["leg_entry"] == pytest.approx(60.0) and e5["leg_exit"] == pytest.approx(30.0) and e5["cost_days_short"] == 0 and np.isfinite(e5["H_registered"]) and e5["B_source"] == "within 7 d"
    assert E.drop(("EV5USDT", 302))["leg_entry"].eq(20.0).all() and (E["H_registered"].drop(("EV8USDT", 304)) > 50).all()
    ms = pd.read_csv(out / "money.csv").set_index("reading")
    assert list(ms.index) == ["registered", "heavy", "no stop", "no stop, heavy"] and ms["every_cell_priced"].all() and ms.loc["registered", "stopped"] == 1 and ms.loc["no stop", "stopped"] == 0
    assert ms.loc["no stop", "M_H"] < ms.loc["registered", "M_H"] < 0 and ms.loc["heavy", "M_H"] < ms.loc["registered", "M_H"] and ms.loc["registered", "min_hedge_members"] == 5
    assert ms.loc["registered", "M_H"] == pytest.approx(E["H_registered"].mean())                               # every cell in, nothing trimmed
    meta = json.loads((out / "meta.json").read_text())
    assert meta["verdict_A"] == "NOT CONFIRMED" and meta["verdict_B"] == "DOES NOT KEEP" and meta["seed"] == 114 and meta["gate_hold"] == 864 and meta["cells"] == 9 and meta["commit"] == "abc1234"
    sp = pd.read_csv(out / "splits.csv")
    assert {"kind", "spot delisting", "released", "calendar quarter"} <= set(sp["split"]) and "The stopped cells of the registered reading (1;" in text and "THE PERPETUAL'S OWN DELISTING" in text
    assert text.index("The rows read first") < text.index("## Gate (A)") < text.index("## Money (B)") < text.index("## Described")
    with pytest.raises(SystemExit, match="read once"):
        noticeevent.confirm("t114", spec=spec)
    (out / "holds.csv").unlink(), (out / "meta.json").unlink()                                                  # even with the files gone the ledger refuses
    with pytest.raises(SystemExit, match="already read"):
        noticeevent.confirm("t114", spec=spec)


def test_without_a_squeeze_the_money_sentence_keeps_and_a_cell_without_a_cost_row_voids_it_alone(tmp_path, monkeypatch):
    M, _ = _market()
    spec, seen, knobs, out = _plant(tmp_path, monkeypatch, M, _costs(M))
    text = noticeevent.confirm("t114", spec=spec)
    assert "**Verdict (A): CONFIRMED — the gate hold 3d.**" in text and "**Verdict (B): KEEPS.** Stopped cells: 0 of 9." in text
    fam = pd.read_csv(out / "holds.csv").set_index("hold")
    assert fam.loc["3d", "M_trim"] <= -fam.loc["3d", "B"] and abs(fam.loc["3d", "u_trim"]) >= 2 and fam.loc["3d", f"M_trim {spec.halves[0]}"] < 0 and fam.loc["3d", f"M_trim {spec.halves[1]}"] < 0
    assert json.loads((out / "meta.json").read_text())["verdict"] == "(A) CONFIRMED; (B) KEEPS"
    ms = pd.read_csv(out / "money.csv").set_index("reading")
    assert ms.loc["registered", "M_H"] > 100 and ms.loc["registered", "u"] >= 2 and ms.loc["registered", "M_H"] == pytest.approx(ms.loc["no stop", "M_H"])
    assert noticeevent.money_verdict({"every_cell_priced": True, "M_H": 50.0, "u": 1.9, "n": 9, "n_priced": 9}) == "DOES NOT KEEP"
    assert noticeevent.money_verdict({"every_cell_priced": True, "M_H": -50.0, "u": -3.0, "n": 9, "n_priced": 9}) == "DOES NOT KEEP"
    # a second plant: EV3 has no cost row at all — (B) is void, not priced at a constant; (A) stands
    M2, _ = _market()
    spec2, seen2, knobs2, out2 = _plant(tmp_path, monkeypatch, M2, _costs(M2, none=("EV3USDT",)), name="t114b")
    (tmp_path / "confirmation_reads.csv").unlink()
    text = noticeevent.confirm("t114b", spec=spec2)
    E = pd.read_csv(out2 / "events.csv").set_index("symbol")
    assert "**Verdict (A): CONFIRMED" in text and "**Verdict (B): VOID — 1 of the 9 cells have no cost row within 7 days" in text
    assert np.isnan(E.loc["EV3USDT", "H_registered"]) and E.loc["EV3USDT", "cost_days_short"] == 4 and E.loc["EV3USDT", "B_source"] == "R28's 46" and json.loads((out2 / "validity.json").read_text())["status"] == "PASS"


def test_the_pre_market_checks_void_before_the_ledger_row_and_a_void_after_the_market_leaves_it_standing(tmp_path, monkeypatch):
    M, _ = _market()
    spec, seen, knobs, out = _plant(tmp_path, monkeypatch, M, _costs(M))
    led = tmp_path / "confirmation_reads.csv"
    monkeypatch.delenv("FT2_COMMIT")
    with pytest.raises(SystemExit, match="FT2_COMMIT"):
        noticeevent.confirm("t114", spec=spec)
    monkeypatch.setenv("FT2_COMMIT", "abc1234")
    knobs["dead"]["now"] = {DEAD, "EV7USDT"}                                                                    # another row did not trade: void, nothing spent
    text = noticeevent.confirm("t114", spec=spec)
    V = json.loads((out / "validity.json").read_text())
    assert "**VOID" in text and "BEFORE the market was loaded and before the ledger row" in text and V["9_status"] == "FAIL" and not led.exists() and seen["ledger_at_market"] == []
    knobs["dead"]["now"] = set()                                                                                # the named row traded: void
    assert "**VOID" in noticeevent.confirm("t114", spec=spec) and not led.exists()
    knobs["dead"]["now"] = {DEAD}
    assert "**VOID" in noticeevent.confirm("t114", spec=dataclasses.replace(spec, list_md5="0" * 32)) and not led.exists() and seen["ledger_at_market"] == []   # the list is not the registered one
    krevent.fp_paths("t114")[0].unlink()
    assert "**VOID" in noticeevent.confirm("t114", spec=spec) and not led.exists()                              # no fingerprint before the run
    krevent.fp_paths("t114")[0].write_text("symbol,rows\n")
    with pytest.raises(SystemExit) as ex:
        monkeypatch.setattr(noticeevent, "spec_r114", lambda: dataclasses.replace(spec, list_md5="0" * 32))
        noticeevent.main("confirm", "t114")
    assert ex.value.code == 2 and not led.exists() and len(seen["guard"]) == 5                                  # five voids before the ledger row (the launch without the commit's id never reached the guard): F5 not spent
    knobs["table"]["now"] = {s: v for s, v in knobs["stamps"].items() if s != "EV2USDT"}                        # EV2's hold lacks its settlements: void AFTER the market — the row stands
    text = noticeevent.confirm("t114", spec=spec)
    V = json.loads((out / "validity.json").read_text())
    assert "**VOID" in text and "no y of any cell is printed" in text and "stands in the ledger" in text and V["8_status"] == "FAIL" and V["8_cells_short_of_funding"] == [f"EV2USDT {N1:%Y-%m-%d} n 0 gap 72.0h"]
    assert led.exists() and len(pd.read_csv(led)) == 1 and seen["ledger_at_market"] == [True] and not (out / "holds.csv").exists() and not (out / "events.csv").exists() and "y_3d" not in pd.read_csv(out / "events_all.csv")
    knobs["table"]["now"] = knobs["stamps"]
    with pytest.raises(SystemExit, match="already read"):                                                       # F5 is read for R114: a second launch is refused by the ledger
        noticeevent.confirm("t114", spec=spec)
    led.unlink()                                                                                                # (another plant) a cell count off the registered one voids too
    assert "**VOID" in noticeevent.confirm("t114", spec=dataclasses.replace(spec, cells=10)) and not (out / "holds.csv").exists()
    led.unlink()
    assert "**VOID" in noticeevent.confirm("t114", spec=dataclasses.replace(spec, min_members=6)) and not (out / "holds.csv").exists()     # the first block holds five coin members
    led.unlink()
    assert "**VOID" in noticeevent.confirm("t114", spec=dataclasses.replace(spec, named_early=())) and not (out / "holds.csv").exists()   # a drop the registration does not name
    led.unlink()
    assert "**VOID" in noticeevent.confirm("t114", spec=dataclasses.replace(spec, half_cells=(4, 5))) and not (out / "holds.csv").exists()


def test_the_cost_row_of_a_cells_own_name_is_that_days_or_the_latest_within_seven_days_before_never_a_later_one():
    days = pd.date_range("2026-03-01", periods=20, freq="D", tz="UTC")
    idx = pd.date_range("2026-03-01 00:05", periods=20 * 288, freq="5min", tz="UTC")
    leg = np.full((20, 2), np.nan)
    leg[2, 0], leg[14, 0] = 7.0, 99.0                                                                           # name 0: a row on day 2 and one on day 14
    leg[:, 1] = 5.0
    e = np.array([idx.get_loc(D("2026-03-08 12:00")), idx.get_loc(D("2026-03-10 12:00")), idx.get_loc(D("2026-03-08 12:00"))])
    out, short = noticeevent.legs_with_fallback(leg, days, idx, e, np.array([0, 0, 1]), hold=864)
    # cell 0 (entry day 7, exit day 10): days 7, 8, 9 take day 2's row (5, 6, 7 days before); day 10 is 8 days after it — still missing
    assert out[7:10, 0].tolist() == [7.0, 7.0, 7.0] and np.isnan(out[10, 0]) and short.tolist()[0] == 1
    # cell 1 (entry day 9, exit day 12): day 9 by the fallback, days 10 … 12 without a row — day 14's later row is never used
    assert short.tolist()[1] == 3 and np.isnan(out[10:13, 0]).all() and out[14, 0] == 99.0 and short.tolist()[2] == 0 and (out[:, 1] == 5.0).all()
