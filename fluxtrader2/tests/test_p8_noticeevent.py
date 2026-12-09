"""R113 (`ft2/noticeevent.py`) on planted bars, no network: the decision bar is the first 5m bar closing after a release to the millisecond
(off the grid, and exactly on it) and the position enters one bar later; a planted fall over the day after the notice is found NEGATIVE by
the trimmed gate over the family of two holds while the planted RELEASE MOVE (the bars nobody trades) stays out of y and is read on its own
row; the benchmark's members are those of the block that holds t (two member files end to end); the twelve's row (ZEC) is described, never
a cell; a `perp_delist` row is never a cell and is described at 1 day only where its settlement is dated after the exit; two notices' names
in one calendar week are resampled together (the week block carries the dependence) and a week without a cell stays in the sequence; the
label identity with `horizon.labels` and the harness and the trimmed identity; the list or its rule changed voids BEFORE the market is
loaded; an unexpected drop voids with no y on disk; a launch without the commit's id and a second run are refused."""
import hashlib
import json

import numpy as np
import pandas as pd
import pytest

from ft2 import backtest as bt
from ft2 import fundevent, krevent, krlist, listing, noticeevent, notices, universe, upgevent

D = lambda s: pd.Timestamp(s, tz="UTC")  # noqa: E731
BAR = pd.Timedelta("5min")
EV = [f"EV{k}USDT" for k in range(1, 9)]
ZEC = "ZECUSDT"
PD = ["PD1USDT", "PD2USDT", "PD3USDT"]
MEM_A = [f"A{k}USDT" for k in range(1, 6)]            # the first file's members (5)
MEM_B = [f"B{k}USDT" for k in range(1, 7)]            # the second file's (6)
WEEKS = 20
DAY0 = D("2023-06-05")                                # a Monday
BLOCK_A, BLOCK_B = DAY0 + pd.Timedelta(days=2), DAY0 + pd.Timedelta(days=70)
REL, FALL = -0.10, -0.04                              # the planted release move (the decision bar's own return) and the fall over the day after the entry


def _at(day, clock):
    return DAY0 + pd.Timedelta(days=day) + pd.Timedelta(clock)


# (id, kind, t0, names, fold, effective): two notices in ONE calendar week (days 9 and 11), one exactly on the grid, a name noticed twice
N1, N2, N3, N4 = _at(9, "07:01:08.922"), _at(11, "09:30:00.412"), _at(80, "08:00:00"), _at(100, "06:29:56.380")
NOTICES = [(101, "tag", N1, ["EV1USDT", "EV2USDT", "EV3USDT", ZEC], "F1", None),
           (102, "spot_delist", N2, ["EV4USDT", "EV5USDT"], "F2", None),
           (103, "tag", N3, ["EV6USDT", "EV7USDT"], "F3", None),
           (104, "spot_delist", N4, ["EV8USDT", "EV1USDT"], "F4", None),
           (201, "perp_delist", _at(30, "09:00:00.100"), ["PD1USDT"], "F1", _at(36, "00:00:00")),     # settled six days on: described at 1 day
           (202, "perp_delist", _at(40, "09:00:00.100"), ["PD2USDT"], "F2", _at(41, "00:00:00")),     # settled the next day: its 1-day exit is past it — no row
           (203, "perp_delist", _at(50, "09:00:00.100"), ["PD3USDT"], "F2", None)]                    # no date in the title — no row


def _market(weeks=WEEKS, seed=0, fall=FALL, rel=REL):
    rng = np.random.default_rng(seed)
    n = weeks * 7 * 288
    idx = pd.date_range(DAY0 + BAR, periods=n, freq="5min", name="t")
    cols = [*EV, ZEC, *PD, *MEM_A, *MEM_B, "BTCUSDT"]
    r = rng.normal(0, 0.0005, (n, len(cols)))
    for _, _, t0, names, _, _ in NOTICES:
        i0 = idx.get_loc(upgevent.decision_close(t0))
        for s in names:
            j = cols.index(s)
            r[i0, j] += rel                                           # inside the release move (the last bar before t0 → the entry bar), outside y
            r[i0 + 2:i0 + 2 + 288, j] += fall / 288                   # the day after the entry bar
    close = pd.DataFrame(100 * np.exp(np.cumsum(r, axis=0)), index=idx, columns=cols)
    dv = pd.DataFrame(1e6, index=idx, columns=cols)
    return bt.Market(close, close * 1.001, close * 0.999, dv)


def _costs(M):
    n, k = M.close.shape
    days = pd.date_range(M.index[0].floor("D"), M.index[-1].floor("D"), freq="D")
    leg = np.full((len(days), k), 10.0)
    leg[:, list(M.columns).index("EV8USDT")] = np.nan                 # a name without a cost row: R28's 46 for its cell, counted
    one = np.ones((len(days), k))
    rate = np.where(np.arange(n)[:, None] % 96 == 0, 0.5, 0.0) * np.ones((1, k))
    return bt.Costs(days, leg, one * 0, one, np.cumsum(rate, axis=0), np.cumsum(rate * M.close.to_numpy(), axis=0))


def _events(path):
    rows = []
    for nid, kind, t0, names, fold, eff in NOTICES:
        for s in names:
            rows.append({"symbol": s, "base": s[:-4], "mult": 1.0, "kind": kind, "t0": t0, "ts_known": t0, "release": t0, "id": nid, "code": f"c{nid}", "fold": fold,
                         "block": BLOCK_A if fold in ("F1", "F2") else BLOCK_B, "perp_first": D("2022-01-01"), "perp_first_source": "archive 5m", "perp_age_days": 500, "member_at_t0": False,
                         "twelve": s == ZEC, "n_in_notice": len(names), "prior_tag": s in ("EV4USDT", "EV1USDT") and kind == "spot_delist", "effective": eff, "title": f"Notice {nid}"})
    L = pd.DataFrame(rows)[notices.LIST_COLS]
    L.to_csv(path, index=False)
    return L


def _plant(tmp_path, monkeypatch, M, C, name="t113"):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("FT2_COMMIT", "abc1234")
    lst = tmp_path / "notices_f14.csv"
    L = _events(lst)
    out = tmp_path / "output" / "listing"
    monkeypatch.setattr(noticeevent, "OUT", out)
    monkeypatch.setattr(krevent, "OUT", out)
    monkeypatch.setattr(noticeevent, "LIST", lst)
    monkeypatch.setattr(noticeevent, "LIST_MD5", hashlib.md5(lst.read_bytes()).hexdigest())
    monkeypatch.setattr(noticeevent, "LIST_ROWS", len(L))
    monkeypatch.setattr(noticeevent, "GATE_ROWS", 10)
    monkeypatch.setattr(noticeevent, "CELLS", 9)
    monkeypatch.setattr(noticeevent, "KIND_CELLS", {"tag": 5, "spot_delist": 4})
    monkeypatch.setattr(noticeevent, "MIN_MEMBERS", 3)
    monkeypatch.setattr(noticeevent, "DRAWS", 2000)
    monkeypatch.setattr(noticeevent, "EXPECTED_DESCRIBED", {(ZEC, str(N1))})
    monkeypatch.setattr(listing, "window", lambda folds: (M.index[0], M.index[-1] + BAR))
    mem_a, mem_b = pd.DataFrame({"block": BLOCK_A, "symbol": MEM_A}), pd.DataFrame({"block": BLOCK_B, "symbol": MEM_B})
    monkeypatch.setattr(universe, "members", lambda path=None, hindsight=None: mem_a if path is None else mem_b)
    starts = []
    monkeypatch.setattr(bt, "market", lambda syms, end, start=None, needs=(): (starts.append(start), M)[1])
    monkeypatch.setattr(bt, "load_costs", lambda index, cols, end, cost_mult=1.0, close=None: C)
    today = pd.read_csv(lst)
    for c in ("t0", "effective"):
        today[c] = pd.to_datetime(today[c], utc=True, format="ISO8601")
    today = today.assign(why="eligible", tick=today["base"])
    monkeypatch.setattr(notices, "events", lambda write=True: today)
    monkeypatch.setattr(notices, "coverage", lambda L: L[["symbol", "t0", "kind"]].assign(before=1.0, alive_1d=1.0, alive_3d=1.0))   # the bars are all there: the settlement's date decides
    out.mkdir(parents=True)
    krevent.fp_paths(name)[0].write_text("symbol,rows\n")
    return L, today, starts, out / name


def test_the_decision_bar_closes_after_a_release_off_the_grid_and_on_it_and_the_entry_is_a_bar_later(tmp_path, monkeypatch):
    assert upgevent.decision_close(N1) == _at(9, "07:05:00") and upgevent.decision_close(N3) == _at(80, "08:05:00")       # 08:00:00.000 → the bar closing 08:05 (strictly after)
    M = _market()
    C = _costs(M)
    _, _, _, out = _plant(tmp_path, monkeypatch, M, C)
    noticeevent.run("t113")
    E = pd.read_csv(out / "events.csv")
    for c in ("t0", "t", "t_last"):
        E[c] = pd.to_datetime(E[c], utc=True, format="ISO8601")
    assert ((E["t"] > E["t0"]) & (E["t"] - E["t0"] <= BAR) & (E["t_last"] <= E["t0"]) & (E["t"] - E["t_last"] == BAR)).all()
    e = E[(E["symbol"] == "EV6USDT")].iloc[0]                                                                  # the notice exactly on the grid
    assert e["t"] == _at(80, "08:05:00") and e["t_last"] == N3
    close, fv = M.close.to_numpy(), C.fundval
    j, i = M.columns.get_loc("EV6USDT"), M.index.get_loc(e["t"])
    ent, ex = i + bt.LATENCY, i + bt.LATENCY + 288                                                              # entered at the close ONE bar after the decision bar
    a = (close[ex, j] / close[ent, j] - 1) * 1e4 - (fv[ex, j] - fv[ent, j]) / close[ent, j]
    assert e["a_1d"] == pytest.approx(a, abs=1e-9) and M.index[ent] == e["t"] + BAR


def test_a_planted_fall_after_the_notice_is_found_negative_and_the_planted_release_move_stays_out_of_y(tmp_path, monkeypatch):
    M = _market()
    C = _costs(M)
    L, today, starts, out = _plant(tmp_path, monkeypatch, M, C)
    text = noticeevent.run("t113")
    V = json.loads((out / "validity.json").read_text())
    assert V["status"] == "PASS" and V["0_commit"] == "abc1234" and V["2_rederived"]["status"] == "PASS" and V["2_gate_rows"] == 10 and V["3_cells"] == 9
    assert V["3_cells_by_kind"] == {"tag": 5, "spot_delist": 4} and V["3_dropped"] == {} and V["3_block_is_the_frozen_block"] and V["3_notices"] == 4 and V["3_names"] == 8
    assert V["4_label_share"] == {"1d": 1.0, "3d": 1.0} and V["5_min_members"] == {"1d": 5, "3d": 5} and V["5_min_members_release"] == 5 and V["5_min_members_runup"] == 5
    assert max(max(v) for v in V["6_identity_max_abs_diff"].values()) <= 1e-9 and V["6_same_cells"] and V["6_trimmed_identity_max"] <= 1e-9 and V["6_k_trim"] == [1, 1]
    assert V["7_decision_after_t0"] and V["7_decision_within_5min_of_t0"] and V["7_last_bar_at_or_before_t0"]
    assert V["3_own_cost_cells"] == 8 and V["3_at_46"] == ["EV8USDT"]
    assert len(starts) == 1 and starts[0] == M.index[0] - pd.Timedelta(days=noticeevent.PAD_DAYS)
    fam = pd.read_csv(out / "holds.csv").set_index("hold")
    assert list(fam.index) == ["1d", "3d"] and (fam["M_trim"] < -300).all() and (fam["M_trim_F1+F2"] < 0).all() and (fam["M_trim_F3+F4"] < 0).all()
    assert fam.loc["1d", "n_F1+F2"] == 5 and fam.loc["1d", "n_F3+F4"] == 4 and fam.loc["1d", "k_trim"] == fundevent.k_trim(9) == 1
    assert fam.loc["1d", "B"] == pytest.approx((8 * 2 * 2 * (5 + 10.0) + 46.0) / 9) and fam.loc["1d", "p_fw_trim"] == fam.loc["3d", "p_fw_trim"] <= 0.05   # one family-wise p over the two holds
    assert (fam["verdict"] == "CLEARS").all() and "**Verdict: CLEARS — the candidate hold" in text
    E = pd.read_csv(out / "events.csv")
    assert (E["y_1d"] > -600).all() and (E["y_1d"] < -200).all() and (E["release_y"] < -800).all() and (E["runup_y"].abs() < 400).all()                     # the −10 % of the release bar is NOT in y
    assert E.set_index("symbol").loc["EV2USDT", "n_b_1d"] == 5 and E.set_index("symbol").loc["EV6USDT", "n_b_1d"] == 6                                          # the members of the block that holds t
    rel = pd.read_csv(out / "release.csv").set_index("group")
    assert rel.loc["RELEASE MOVE: all", "median"] < -800 and rel.loc["RELEASE MOVE: all", "n"] == 9 and abs(rel.loc["run-up t0 − 24 h: all", "median"]) < 200
    assert {"RELEASE MOVE: tag", "RELEASE MOVE: spot_delist", "run-up: tag", "run-up: spot_delist"} <= set(rel.index) and "at or below −100 bps" in text
    assert text.index("THE RELEASE MOVE") < text.index("## The family") < text.index("## Described")                                                          # the rows read first come first
    sp = pd.read_csv(out / "splits.csv")
    assert sp[(sp["split"] == "kind") & (sp["hold"] == "1d")].set_index("group")["n"].to_dict() == {"tag": 5, "spot_delist": 4}
    assert sp[(sp["split"] == "spot delisting") & (sp["hold"] == "1d")].set_index("group")["n"].to_dict() == {"tagged before": 2, "not tagged before": 2}
    assert set(sp[sp["split"] == "half"]["group"]) == {"F1+F2", "F3+F4"} and set(sp[sp["split"] == "half-year"]["group"]) == {"2023H1", "2023H2"}
    per = pd.read_csv(out / "notices.csv")
    assert len(per) == 4 and per["names"].tolist() == [3, 2, 2, 2] and (per["y_1d"] < 0).all()
    meta = json.loads((out / "meta.json").read_text())
    assert meta["seed"] == 113 and meta["holds"] == [288, 864] and meta["verdict"] == "CLEARS" and meta["commit"] == "abc1234" and not meta["release_little"] and meta["cells"] == 9
    assert "the entry a day later" in text and "SOLD" in text and "proxy_wide_cy1" in text


def test_the_twelves_row_is_described_and_never_a_cell(tmp_path, monkeypatch):
    M = _market()
    C = _costs(M)
    _, _, _, out = _plant(tmp_path, monkeypatch, M, C)
    text = noticeevent.run("t113")
    V = json.loads((out / "validity.json").read_text())
    assert V["3_described"] == [[ZEC, str(N1)]] and V["3_described_as_registered"]
    assert ZEC not in set(pd.read_csv(out / "events.csv")["symbol"])
    d = pd.read_csv(out / "described_rows.csv")
    assert d["symbol"].tolist() == [ZEC] and -600 < d.loc[0, "y_1d"] < -200 and d.loc[0, "release_y"] < -800 and "ZECUSDT 2024-01-04" in text
    monkeypatch.setattr(noticeevent, "DESCRIBED", ())                                                           # were it a cell, the count would be off: void
    (out / "holds.csv").unlink(), (out / "meta.json").unlink()
    assert "**VOID" in noticeevent.run("t113")


def test_a_perpetuals_own_delisting_is_never_a_cell_and_is_described_at_1_day_only_where_its_settlement_is_dated_after_the_exit(tmp_path, monkeypatch):
    M = _market()
    C = _costs(M)
    L, _, _, out = _plant(tmp_path, monkeypatch, M, C)
    allowed = noticeevent.perp_allowed(noticeevent.load_events(noticeevent.LIST))
    assert dict(zip(L["symbol"], allowed))["PD1USDT"] and not dict(zip(L["symbol"], allowed))["PD2USDT"] and not dict(zip(L["symbol"], allowed))["PD3USDT"]
    text = noticeevent.run("t113")
    E = pd.read_csv(out / "events.csv")
    assert set(E["kind"]) == {"tag", "spot_delist"} and not set(PD) & set(E["symbol"]) and not set(PD) & set(pd.read_csv(out / "events_all.csv")["symbol"])
    Ep = pd.read_csv(out / "perp_delist" / "events.csv")
    assert Ep["symbol"].tolist() == ["PD1USDT"] and "y_1d" in Ep and "y_3d" not in Ep and -600 < Ep.loc[0, "y_1d"] < -200
    hp = pd.read_csv(out / "perp_delist" / "holds.csv")
    assert hp["hold"].tolist() == ["1d"] and hp.loc[0, "n"] == 1
    assert "1 of the 3 `perp_delist` rows" in text and "never a gate" in text
    fam = pd.read_csv(out / "holds.csv")
    assert (fam["n"] == 9).all()                                                                                # the gate's n holds no delisted perpetual


def test_two_notices_names_in_one_week_are_resampled_together_and_a_week_without_a_cell_stays_in_the_sequence(monkeypatch):
    monkeypatch.setattr(noticeevent, "DRAWS", 2000)
    rng = np.random.default_rng(1)
    base = D("2024-01-01 07:00")                                                                                # a Monday
    t, y, t1, y1 = [], [], [], []
    for w in range(40):
        v = rng.normal(0, 100)                                                                                  # the week's notices move together: six names, one number
        t += [base + pd.Timedelta(weeks=w, days=1)] * 4 + [base + pd.Timedelta(weeks=w, days=3, hours=2)] * 2   # two notices in the week: four names, then two
        y += [v] * 6
        t1, y1 = [*t1, base + pd.Timedelta(weeks=w, days=1)], [*y1, v]                                          # the same weeks with ONE cell each
    t, y, t1, y1 = pd.DatetimeIndex(t), np.array(y), pd.DatetimeIndex(t1), np.array(y1)
    wk, W = listing.weeks(t)
    assert W == 40 and all(len(set(wk[6 * w:6 * w + 6])) == 1 for w in range(40)) and len(set(wk)) == 40
    h1 = np.arange(len(y)) < len(y) // 2
    fam = noticeevent.family({288: y, 864: 2 * y}, t, h1, ~h1, bar=50.0).set_index("hold")
    one = noticeevent.family({288: y1, 864: 2 * y1}, t1, np.arange(40) < 20, np.arange(40) >= 20, bar=50.0).set_index("hold")
    assert fam.loc["1d", "n"] == 240 and fam.loc["1d", "k_trim"] == 12 and one.loc["1d", "k_trim"] == 2 and fam.loc["1d", "weeks"] == 40
    # a week's six cells enter and leave a draw together: 240 cells carry the noise of 40 weekly cells, to the last digit (the same seed, the same weeks drawn)
    assert fam.loc["1d", "se_trim"] == pytest.approx(one.loc["1d", "se_trim"], rel=1e-12) and fam.loc["1d", "se"] == pytest.approx(one.loc["1d", "se"], rel=1e-12)
    assert fam.loc["1d", "M_trim"] == pytest.approx(one.loc["1d", "M_trim"]) and fam.loc["1d", "p_fw_trim"] == one.loc["1d", "p_fw_trim"]
    assert fam.loc["1d", "se_trim"] > 1.3 * fam.loc["1d", "se_plain"]                                           # … and not of 240 independent ones
    assert fam.loc["1d", "trim_identity"] < 1e-9 and fam.loc["1d", "M_trim"] == pytest.approx(listing.trimmed(y, 12))
    assert fam.loc["1d", "p_fw_trim"] == fam.loc["3d", "p_fw_trim"]
    assert fam.loc["1d", "M_trim_F1+F2"] == pytest.approx(listing.trimmed(y[h1], fundevent.k_trim(120))) and fundevent.k_trim(72) == 4 and fundevent.k_trim(20) == 1 and fundevent.k_trim(52) == 3
    wk2, W2 = listing.weeks(pd.DatetimeIndex([base, base + pd.Timedelta(weeks=3)]))
    assert W2 == 4 and wk2.tolist() == [0, 3]                                                                   # the empty weeks between two notices are in the sequence
    # the verdict's words (R80's rule on the trimmed statistic)
    v = noticeevent.family_verdict
    row = lambda m, se, p, a, b: {"hold": "1d", "M_trim": m, "se_trim": se, "u_trim": m / se, "verdict": krevent.hold_verdict(m, se, m / se, p, a, b, m, 50.0)}   # noqa: E731
    assert v(pd.DataFrame([row(-120, 30, 0.01, -1, -1), row(-20, 40, 0.01, -1, -1)]))[0] == "CLEARS"
    assert v(pd.DataFrame([row(-120, 30, 0.01, -1, +1), row(-20, 40, 0.01, -1, -1)]))[0] == "NOT DETECTABLE"     # a half of the other sign
    assert v(pd.DataFrame([row(-120, 30, 0.20, -1, -1), row(-20, 40, 0.20, -1, -1)]))[0] == "NOT DETECTABLE"     # the family-wise p
    assert v(pd.DataFrame([row(+120, 30, 0.01, +1, +1), row(-20, 40, 0.01, -1, -1)]))[0] == "CLEARS WITH THE OPPOSITE SIGN"
    assert v(pd.DataFrame([row(-10, 10, 0.5, -1, -1), row(5, 20, 0.5, 1, -1)]))[0] == "CLOSED"


def test_a_changed_list_or_rule_voids_before_the_market_is_loaded_an_unexpected_drop_voids_without_a_y_and_the_read_is_made_once(tmp_path, monkeypatch):
    M = _market()
    C = _costs(M)
    L, today, starts, out = _plant(tmp_path, monkeypatch, M, C)
    monkeypatch.delenv("FT2_COMMIT")
    with pytest.raises(SystemExit, match="FT2_COMMIT"):
        noticeevent.run("t113")
    monkeypatch.setenv("FT2_COMMIT", "abc1234")
    moved = today.copy()
    moved.loc[0, "t0"] = moved.loc[0, "t0"] + pd.Timedelta("1h")
    monkeypatch.setattr(notices, "events", lambda write=True: moved)
    text = noticeevent.run("t113")
    V = json.loads((out / "validity.json").read_text())
    assert "**VOID" in text and "BEFORE the market was loaded" in text and V["status"] == "FAIL" and V["2_rederived"]["bad"][0]["why"] == "t0 differs" and starts == []
    monkeypatch.setattr(notices, "events", lambda write=True: today.assign(why=["a follow-up within 7 days of the name's previous notice"] + ["eligible"] * (len(today) - 1)))
    assert "**VOID" in noticeevent.run("t113") and starts == []
    monkeypatch.setattr(notices, "events", lambda write=True: today)
    monkeypatch.setattr(noticeevent, "LIST_MD5", "0" * 32)
    assert "**VOID" in noticeevent.run("t113") and starts == []
    with pytest.raises(SystemExit) as ex:
        noticeevent.main("run", "t113")
    assert ex.value.code == 2 and starts == []                                                                  # four voids and no price read
    monkeypatch.setattr(noticeevent, "LIST_MD5", hashlib.md5(noticeevent.LIST.read_bytes()).hexdigest())
    krevent.fp_paths("t113")[0].unlink()                                                                        # no fingerprint before the run: void, no market
    assert "**VOID" in noticeevent.run("t113") and starts == []
    krevent.fp_paths("t113")[0].write_text("symbol,rows\n")
    monkeypatch.setattr(noticeevent, "CELLS", 10)                                                               # a cell short of the registered count: void after the market, no y on disk
    text = noticeevent.run("t113")
    assert "**VOID" in text and "no y of any cell is printed" in text and len(starts) == 1 and not (out / "holds.csv").exists() and not (out / "events.csv").exists() and "y_1d" not in pd.read_csv(out / "events_all.csv")
    monkeypatch.setattr(noticeevent, "CELLS", 9)
    monkeypatch.setattr(noticeevent, "MIN_MEMBERS", 6)                                                          # the first file's blocks hold five members
    assert "**VOID" in noticeevent.run("t113") and not (out / "holds.csv").exists()
    monkeypatch.setattr(noticeevent, "MIN_MEMBERS", 3)
    assert "**Verdict:" in noticeevent.run("t113") and (out / "holds.csv").exists()                             # a void before any y is not the read
    with pytest.raises(SystemExit, match="read once"):
        noticeevent.run("t113")
    monkeypatch.setattr(krlist, "fingerprint_check", lambda before, after_fn=None: {"pass": False, "changed": [{"symbol": "EV1USDT", "why": "changed"}], "names_before": 1, "names_after": 1})
    with pytest.raises(SystemExit) as ex:
        noticeevent.main("check", "t113")
    assert ex.value.code == 2


def _fund(M, zero=(), double=()):
    """`_costs` with a name's funding absent (the table holds no settlement of it) or doubled."""
    import dataclasses
    n, k = M.close.shape
    rate = np.where(np.arange(n)[:, None] % 96 == 0, 0.5, 0.0) * np.ones((1, k))
    for s in zero:
        rate[:, list(M.columns).index(s)] = 0.0
    for s in double:
        rate[:, list(M.columns).index(s)] *= 2
    return dataclasses.replace(_costs(M), fundcum=np.cumsum(rate, axis=0), fundval=np.cumsum(rate * M.close.to_numpy(), axis=0))


def test_the_reexecution_funding_is_void_while_a_cell_lacks_its_settlements_and_changes_only_the_cells_that_gained_them(tmp_path, monkeypatch):
    """Decision DO-f: the first read priced a cell without its funding (no settlement of the name in the table). The re-execution is made
    only under the tag the plan names and only after a first read; it is VOID while any cell's hold lacks its settlements, VOID when a
    cell's own label moved without a gained settlement (something other than the funding changed), and otherwise reads the same cells
    into its own folder — the first read's untouched — with the gained cell's label lower by exactly the funding a long pays."""
    M = _market()
    hole, full = _fund(M, zero=("EV2USDT",)), _fund(M)
    L, today, starts, out = _plant(tmp_path, monkeypatch, M, hole)
    stamps = {s: M.index[::96].as_unit("ns").asi8 for s in M.columns}                                           # `_costs` settles every 96th bar: one every 8 hours
    table = {"now": {s: v for s, v in stamps.items() if s != "EV2USDT"}}
    monkeypatch.setattr(noticeevent, "funding_stamps", lambda symbols, table_name=noticeevent.FUNDING_TABLE: {s: v for s, v in (table["now"] if table_name == noticeevent.FUNDING_TABLE else {s: v for s, v in stamps.items() if s != "EV2USDT"}).items() if s in set(symbols)})
    with pytest.raises(SystemExit, match="re-executes a read"):                                                 # nothing to re-execute yet
        noticeevent.run("t113", tag="funding")
    assert "**Verdict:" in noticeevent.run("t113")                                                              # the first read, EV2's cell priced without funding
    first_md5 = {f: hashlib.md5((out / f).read_bytes()).hexdigest() for f in ("holds.csv", "events.csv", "noticeevent.md", "meta.json")}
    with pytest.raises(SystemExit, match="names no re-execution"):
        noticeevent.run("t113", tag="again")
    out2 = out.parent / "t113_funding"
    n_before = len(starts)
    text = noticeevent.run("t113", tag="funding")                                                               # no fingerprint of its own yet: void before the market is loaded
    assert "**VOID" in text and "BEFORE the market was loaded" in text and len(starts) == n_before
    krevent.fp_paths("t113_funding")[0].write_text("symbol,rows\n")
    text = noticeevent.run("t113", tag="funding")                                                               # the table still lacks EV2's settlements: void, no y
    V = json.loads((out2 / "validity.json").read_text())
    assert "**VOID" in text and V["8_status"] == "FAIL" and V["8_cells_short_of_funding"] == ["EV2USDT " + f"{N1:%Y-%m-%d}" + " n 0 gap 72.0h"] and not (out2 / "holds.csv").exists()
    table["now"] = stamps                                                                                       # the Data line ran: the table holds EV2's settlements …
    monkeypatch.setattr(bt, "load_costs", lambda index, cols, end, cost_mult=1.0, close=None: _fund(M, double=("EV3USDT",)))
    text = noticeevent.run("t113", tag="funding")                                                               # … but EV3's label moved with no settlement gained: not the funding alone — void
    V = json.loads((out2 / "validity.json").read_text())
    assert "**VOID" in text and V["8_status"] == "FAIL" and V["8_own_label_changed_without_a_gained_settlement"] == [f"EV3USDT {N1:%Y-%m-%d}"] and not (out2 / "holds.csv").exists()
    monkeypatch.setattr(bt, "load_costs", lambda index, cols, end, cost_mult=1.0, close=None: full)
    text = noticeevent.run("t113", tag="funding")
    V = json.loads((out2 / "validity.json").read_text())
    assert "**Verdict:" in text and "THE RE-EXECUTION `funding`" in text and "## Against the first read" in text and V["status"] == "PASS" and V["8_status"] == "PASS"
    assert V["8_min_settlements_in_the_hold"] == 9 and V["8_cells_that_gained_settlements"] == 1 and V["8_cells_without_a_settlement_in_the_first_read"] == 1
    assert V["8_cells_whose_own_label_changed"] == 1 and V["8_cells_whose_benchmark_changed"] == 0 and V["8_first_reads_cells_matched"]
    X = pd.read_csv(out2 / "against_first.csv")
    x = X[X["a_changed"]].iloc[0]
    assert x["symbol"] == "EV2USDT" and x["n_before"] == 0 and x["n_now"] == 9
    close, j, i = M.close.to_numpy(), M.columns.get_loc("EV2USDT"), M.index.get_loc(upgevent.decision_close(N1)) + bt.LATENCY
    paid = (full.fundval[i + 864, j] - full.fundval[i, j]) / close[i, j]                                        # what a long pays over the three days, bps of the size at entry
    assert paid > 0 and x["a_3d"] - x["a_3d_first"] == pytest.approx(-paid, abs=1e-6) and x["y_3d"] - x["y_3d_first"] == pytest.approx(-paid, abs=1e-6)
    others = X[~X["a_changed"]]
    assert len(others) == 8 and np.allclose(others["y_3d"], others["y_3d_first"], atol=1e-9) and np.allclose(others["y_1d"], others["y_1d_first"], atol=1e-9)
    assert first_md5 == {f: hashlib.md5((out / f).read_bytes()).hexdigest() for f in first_md5}                 # the first read stays as it was
    assert json.loads((out2 / "meta.json").read_text())["reexecution"] == "funding" and json.loads((out / "meta.json").read_text())["reexecution"] is None
    with pytest.raises(SystemExit, match="read once"):                                                          # once per tag
        noticeevent.run("t113", tag="funding")


def test_the_reexecution_live_names_the_dead_rows_out_and_is_void_unless_the_rows_that_did_not_trade_are_exactly_the_named(tmp_path, monkeypatch):
    """Decision DP1: a cell of the first read sat on a contract that was not trading at its notice. The re-execution `live` names that row
    out of the gate's cells; it is VOID before the market is loaded while the rows the activity count finds dead are not EXACTLY the named
    ones (another dead row, the named row alive, a named row the list does not hold), VOID with no y while a kept cell lacks its
    settlements, and otherwise reads the kept cells into its own folder — the first read's untouched — every kept cell's numbers the
    first read's but for the funding gained."""
    M = _market()
    hole, full = _fund(M, zero=("EV2USDT",)), _fund(M)
    L, today, starts, out = _plant(tmp_path, monkeypatch, M, hole)
    stamps = {s: M.index[::96].as_unit("ns").asi8 for s in M.columns}
    table = {"now": {s: v for s, v in stamps.items() if s != "EV2USDT"}}
    monkeypatch.setattr(noticeevent, "funding_stamps", lambda symbols, table_name=noticeevent.FUNDING_TABLE: {s: v for s, v in (table["now"] if table_name == noticeevent.FUNDING_TABLE else {s: v for s, v in stamps.items() if s != "EV2USDT"}).items() if s in set(symbols)})
    named = ("EV5USDT", f"{N2:%Y-%m-%d}")
    key = " ".join(named)
    monkeypatch.setattr(noticeevent, "LIVE_OUT", (named,))
    monkeypatch.setattr(noticeevent, "LIVE_CELLS", 8)
    monkeypatch.setattr(noticeevent, "LIVE_KIND_CELLS", {"tag": 5, "spot_delist": 3})
    dead, counted = {"now": {"EV5USDT"}}, []

    def activity(Lg):
        counted.append(len(Lg))
        A = Lg[["symbol", "t0", "kind", "fold", "list"]].reset_index(drop=True)
        A["bars_24h_before"], A["traded_24h_before"] = 288, np.where(A["symbol"].isin(dead["now"]), 0, 288)
        return A.assign(live=A["traded_24h_before"] >= notices.LIVE_MIN)
    monkeypatch.setattr(notices, "activity", activity)
    assert "**Verdict:" in noticeevent.run("t113")                                                              # the first read: nine cells, EV5's among them
    first_md5 = {f: hashlib.md5((out / f).read_bytes()).hexdigest() for f in ("holds.csv", "events.csv", "noticeevent.md", "meta.json")}
    assert counted == [] and "EV5USDT" in set(pd.read_csv(out / "events.csv")["symbol"])                          # the first read counts no activity
    out2, n0 = out.parent / "t113_live", len(starts)
    text = noticeevent.run("t113", tag="live")                                                                  # no fingerprint of its own: void before the market, (9) not reached
    assert "**VOID" in text and "BEFORE the market was loaded" in text and len(starts) == n0 and counted == []
    krevent.fp_paths("t113_live")[0].write_text("symbol,rows\n")
    dead["now"] = {"EV5USDT", "EV7USDT"}                                                                        # another row did not trade: void, no price read
    text = noticeevent.run("t113", tag="live")
    V = json.loads((out2 / "validity.json").read_text())
    assert "**VOID" in text and "validity (9)" in text and V["9_status"] == "FAIL" and len(V["9_rows_that_did_not_trade"]) == 2 and len(starts) == n0 and counted == [10]   # the ten gate rows, ZEC's among them
    dead["now"] = set()                                                                                         # the named row traded: void
    assert "**VOID" in noticeevent.run("t113", tag="live") and json.loads((out2 / "validity.json").read_text())["9_rows_that_did_not_trade"] == [] and len(starts) == n0
    dead["now"] = {"EV5USDT"}
    monkeypatch.setattr(noticeevent, "LIVE_OUT", (named, ("EV9USDT", "2023-06-16")))                            # a named row the list does not hold: void
    V = (noticeevent.run("t113", tag="live"), json.loads((out2 / "validity.json").read_text()))[1]
    assert V["status"] == "FAIL" and V["9_status"] == "FAIL" and V["9_named_rows_found"] == [key] and len(starts) == n0
    monkeypatch.setattr(noticeevent, "LIVE_OUT", (named,))
    text = noticeevent.run("t113", tag="live")                                                                  # (9) passes; EV2's cell still lacks its settlements: void at (8), no y
    V = json.loads((out2 / "validity.json").read_text())
    assert "**VOID" in text and "no y of any cell is printed" in text and V["9_status"] == "PASS" and V["8_status"] == "FAIL" and V["3_cells"] == 8 and len(starts) == n0 + 1
    assert V["8_cells_short_of_funding"] == ["EV2USDT " + f"{N1:%Y-%m-%d}" + " n 0 gap 72.0h"] and not (out2 / "holds.csv").exists() and not (out2 / "events.csv").exists()
    table["now"] = stamps
    monkeypatch.setattr(bt, "load_costs", lambda index, cols, end, cost_mult=1.0, close=None: full)
    monkeypatch.setattr(noticeevent, "LIVE_CELLS", 9)                                                           # the count the plan wrote is the count read, or void
    assert "**VOID" in noticeevent.run("t113", tag="live") and not (out2 / "holds.csv").exists()
    monkeypatch.setattr(noticeevent, "LIVE_CELLS", 8)
    text = noticeevent.run("t113", tag="live")
    V = json.loads((out2 / "validity.json").read_text())
    assert "**Verdict:" in text and "THE RE-EXECUTION `live`" in text and "Named out of the gate's cells" in text and "the first read's 9 cells against this run's 8" in text
    assert V["status"] == "PASS" and V["9_status"] == "PASS" and V["8_status"] == "PASS" and V["9_named_out"] == [key] == V["9_rows_that_did_not_trade"] == V["8_first_reads_cells_not_in_this_run"]
    assert V["2_gate_rows"] == 10 and V["3_rows_named_out"] == 1 and V["3_cells"] == 8 and V["3_cells_by_kind"] == {"tag": 5, "spot_delist": 3} and V["3_described_as_registered"] and V["9_min_traded_bars_among_the_rows_kept"] == 288
    assert V["8_cells_that_gained_settlements"] == 1 and V["8_cells_whose_own_label_changed"] == 1 and V["8_cells_whose_benchmark_changed"] == 0 and V["8_cells_whose_own_bar_changed"] == 0 and V["8_first_reads_cells_matched"]
    E, F = pd.read_csv(out2 / "events.csv"), pd.read_csv(out / "events.csv")
    assert len(E) == 8 and "EV5USDT" not in set(E["symbol"]) and "EV5USDT" not in set(pd.read_csv(out2 / "events_all.csv")["symbol"]) and (pd.read_csv(out2 / "holds.csv")["n"] == 8).all()
    X = pd.read_csv(out2 / "against_first.csv")
    x = X[X["a_changed"]].iloc[0]
    close, j, i = M.close.to_numpy(), M.columns.get_loc("EV2USDT"), M.index.get_loc(upgevent.decision_close(N1)) + bt.LATENCY
    paid = (full.fundval[i + 864, j] - full.fundval[i, j]) / close[i, j]
    assert x["symbol"] == "EV2USDT" and paid > 0 and x["y_3d"] - x["y_3d_first"] == pytest.approx(-paid, abs=1e-6)
    same = E.merge(F, on=["symbol", "t0"], suffixes=("", "_first"))
    same = same[same["symbol"] != "EV2USDT"]
    assert len(same) == 7 and np.allclose(same["y_1d"], same["y_1d_first"], atol=1e-9) and np.allclose(same["y_3d"], same["y_3d_first"], atol=1e-9) and np.allclose(same["B_i"], same["B_i_first"])
    meta = json.loads((out2 / "meta.json").read_text())
    assert meta["reexecution"] == "live" and meta["named_out"] == [key] and meta["cells"] == 8 and meta["seed"] == 113 and json.loads((out / "meta.json").read_text())["named_out"] == []
    assert first_md5 == {f: hashlib.md5((out / f).read_bytes()).hexdigest() for f in first_md5}                 # the first read stays as it was
    with pytest.raises(SystemExit, match="read once"):                                                          # once per tag
        noticeevent.run("t113", tag="live")
