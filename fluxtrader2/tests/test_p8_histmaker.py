"""R107's own arithmetic (`ft2/histmaker.py`) on planted fills and planted fates: the constants are the registration's; the sentence
names its three outcomes; the guard refuses a DRAFT heading, a second read and a fetch after the read; d is the maker's hedged net
minus the taker's on the same position and its parts add up; validity is read on all three samples before any d — a failed sample
voids the sentence, leaves no ledger row and the passing samples described; the fetch is `allbook.tapefetch` on R101's files."""
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from ft2 import allbook as ab, backtest as bt, histbook as hb, histmaker as hm

SYMS = ("AAAUSDT", "BBBUSDT", "BTCUSDT")
LEG = {"AAAUSDT": 4.0, "BBBUSDT": 4.0, "BTCUSDT": 1.5}       # the coin's taker leg, bps a side


def _fills(seg, seed=0, every=10):
    """One short a symbol on every `every`-th day of the sample's span, held a day, priced as R101's taker: 5 bps a side, the coin's
    leg a side, funding +1, the market flat — the arithmetic `allbook.reprice` returns from the two prices."""
    start, end, _ = hb.spans()[seg]
    rng = np.random.default_rng(seed)
    rows = []
    for d in pd.date_range(start, end - pd.Timedelta(days=2), freq=f"{every}D"):
        for s in SYMS:
            r = 1.0 - rng.normal(20.0, 30.0) / 1e4
            gross, fee, other = -(r - 1.0) * 1e4, 5.0 + 5.0 * r, LEG[s] * (1.0 + r)
            rows.append({"id": len(rows), "t": d, "symbol": s, "side": -1, "size": 1.0, "entry_t": d + pd.Timedelta(minutes=5), "exit_t": d + pd.Timedelta(days=1, minutes=5), "entry_px": 100.0,
                         "exit_px": 100.0 * r, "gross_bps": gross, "mkt_bps": 0.0, "hedged_bps": gross, "fee_bps": fee, "other_cost_bps": other, "funding_bps": 1.0, "net_bps": gross - fee - other + 1.0,
                         "hedged_net_bps": gross - fee - other + 1.0, "why": "left_tenth", "hold": 288, "signal": -1.0})
    return pd.DataFrame(rows)


def _costs(seg, f):
    leg = f["symbol"].map(LEG).to_numpy(float)
    return leg, leg


def _fates(f, entry=("vol", "vola", "thr", "at"), exit_=("at",), drift_bps=0.0, noise=0.0, seed=1, clock_off=0.0, unsim=0):
    """Every leg rests at the 00:05 close itself. `entry` / `exit_`: the rules under which that leg fills. An unfilled leg crosses at
    the close moved by `drift_bps` AGAINST the book (+ noise). `clock_off`: the share of legs whose last print is not the close.
    `unsim`: the first positions' entry legs have no print before 00:05."""
    L = ab.tape_legs(f, strict=False)
    rng = np.random.default_rng(seed)
    against = np.where(L["buy"], 1.0, -1.0) * (drift_bps + rng.normal(0.0, noise, len(L))) / 1e4      # a buy pays more, a sell gets less
    R = pd.DataFrame({"id": L["id"], "leg": L["leg"], "symbol": L["symbol"], "s": L["s"], "buy": L["buy"], "sim": True, "P": L["bar_px"], "pre_px": L["bar_px"], "cross_px": L["bar_px"] * (1.0 + against),
                      "src_age_s": 1.0, "sha256": "x"})
    for k in hm.RULES:
        R[k] = np.where(L["leg"] == "e", k in entry, k in exit_)
        R[f"{k}_s"] = np.where(R[k], 60.0, np.nan)
    if clock_off:
        R.loc[rng.random(len(R)) < clock_off, "pre_px"] *= 1.001
    R.loc[(R["leg"] == "e") & (R["id"] < unsim), "sim"] = False
    return R


def _world(tmp_path, monkeypatch, heading="### R107 — the MAKER execution of R99's frozen ONE-DAY short book (REGISTERED 2026-12-01 on Vadim's word)", fates=_fates, drop=None, **kw):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "PLAN.md").write_text(f"## 8\n\n{heading}\n\nQuestion: …\n")
    monkeypatch.setattr(bt, "PLAN", tmp_path / "docs" / "PLAN.md")
    monkeypatch.setattr(bt, "READS", tmp_path / "reads.csv")
    monkeypatch.setattr(ab, "OUT", tmp_path / "allbook")
    monkeypatch.setattr(hm, "OUT", tmp_path / "histmaker")
    monkeypatch.setattr(hm, "TAPE", tmp_path / "tape")
    monkeypatch.setattr(hm.cost, "DAILY_WIDE", tmp_path / "no_wide.parquet")
    F = {}
    for i, seg in enumerate(hm.SAMPLES):
        F[seg] = _fills(seg, seed=i)
        hm.fills_path(seg).parent.mkdir(parents=True)
        F[seg].to_parquet(hm.fills_path(seg), index=False)
        R = fates(F[seg], **kw)
        if drop and seg in drop:                                            # the name-days of the first positions have no file
            R = R[R["id"] >= drop[seg]]
        (hm.TAPE / seg / "ALL").mkdir(parents=True)
        R.to_parquet(hm.TAPE / seg / "ALL" / "x.parquet", index=False)
    return F


def test_the_constants_are_the_registrations():
    assert hm.FILLS_MD5 == {"pre": "be9a0d51298696ff8bb4d8f0528d4a0b", "f34": "3b7ce7449bdf61ba325199105adca4dc", "f5": "790ec0a935c021c9e8a4a51bb091d4e5"}
    assert list(hm.RULES) == list(ab.RULES93) == ["vol", "vola", "thr", "at"] and hm.RULES["vol"] == "VOLUME-BEYOND" and hm.RULES["at"] == "AT-TOUCH"
    assert (hm.PAYS, hm.MIN_FILES, hm.MIN_CLOCK, hm.MIN_BOTH, hm.ARITH) == (5.0, 0.99, 0.99, 0.95, 1e-6)
    assert hm.SAMPLES == ("pre", "f34", "f5") and hm.fills_path("f34") == ab.OUT / "r101_f34" / "fills.parquet" and ab.WAIT_NS == 15 * 60 * 10**9 and ab.MAKER_BPS == 2.0 and ab.TAKER_BPS == 5.0


def test_the_sentence_names_its_three_outcomes():
    v = hm.verdict107
    assert v(5.0, 2.0, [1.0, 0.1, 3.0], 9.0) == "RESTING PAYS"
    assert v(4.99, 1.0, [1.0, 1.0, 1.0], 9.0) == "THE BRACKET DECIDES NOTHING"                  # positive and under 5
    assert v(6.0, 3.1, [1.0, 1.0, 1.0], 9.0) == "THE BRACKET DECIDES NOTHING"                   # not clear of zero
    assert v(6.0, 1.0, [9.0, -0.1, 9.0], 9.0) == "THE BRACKET DECIDES NOTHING"                  # a sample's mean not positive
    assert v(-3.0, 1.0, [-1.0, -1.0, -1.0], 0.0) == v(4.0, 1.0, [1.0, 1.0, 1.0], -0.1) == "RESTING DOES NOT PAY"
    assert v(-3.0, 1.0, [-1.0, -1.0, -1.0], 0.1) == "THE BRACKET DECIDES NOTHING"               # the two rules disagree
    assert v(6.0, 1.0, [1.0, 1.0, 1.0], -2.0) == "RESTING PAYS"                                  # the strict rule decides a PAYS alone
    assert v(np.nan, 1.0, [1.0], 1.0) == v(1.0, 0.0, [1.0], 1.0) == "NOT READ"


def test_the_guard_refuses_a_draft_a_second_read_and_a_fetch_after_the_read(tmp_path, monkeypatch):
    _world(tmp_path, monkeypatch, heading="### R107 — DRAFT 2026-11-30 (nothing fetched) — the MAKER execution")
    for f in (hm.read, hm.fetch, hm.precheck):
        with pytest.raises(SystemExit, match="DRAFT"):
            f()
    bt.PLAN.write_text("## 8\n\n### R106 — another\n")
    with pytest.raises(SystemExit, match="no '### R107 ' block"):
        hm.read()
    bt.PLAN.write_text("## 8\n\n### R107 — the MAKER execution (REGISTERED)\n")
    hm.guard()
    pd.DataFrame({"registration": ["R107"], "fold": ["PRE"]}).to_csv(bt.READS, index=False)
    with pytest.raises(SystemExit, match="once"):
        hm.guard()
    bt.READS.unlink()
    hm.OUT.mkdir()
    (hm.OUT / "gate.json").write_text("{}")
    for f in (hm.read, hm.fetch):
        with pytest.raises(SystemExit, match="once"):
            f()


def test_the_fetch_is_r93s_on_r101s_files_by_md5_into_the_samples_own_folder(tmp_path, monkeypatch):
    _world(tmp_path, monkeypatch)
    seen = []
    monkeypatch.setattr(ab, "tapefetch", lambda workers, **kw: seen.append((workers, kw)) or {"ok": 1})
    hm.fetch(workers=3)
    assert [k["tape"] for _, k in seen] == [hm.TAPE / s for s in hm.SAMPLES] and all(w == 3 and k["strict"] is False for w, k in seen)
    assert [(k["fills"], k["fills_md5"]) for _, k in seen] == [(hm.fills_path(s), hm.FILLS_MD5[s]) for s in hm.SAMPLES]
    hm.fetch("f5")
    assert seen[-1][1]["tape"] == hm.TAPE / "f5" and len(seen) == 4 and json.loads((hm.OUT / "fetch_f5.json").read_text())["ok"] == 1


def test_the_taker_legs_are_the_cost_rows_of_the_entry_and_exit_days(monkeypatch):
    days = pd.date_range("2026-03-25", periods=3, freq="D", tz="UTC")
    seen = {}

    def load(index, cols, end, mult):
        seen.update(cols=list(cols), end=end, n=len(index))
        return SimpleNamespace(days=days, taker_leg=np.array([[1.0, 10.0], [2.0, 20.0], [3.0, 30.0]]))
    monkeypatch.setattr(bt, "load_costs", load)
    f = pd.DataFrame({"symbol": ["BBBUSDT", "AAAUSDT"], "entry_t": [days[0] + pd.Timedelta(minutes=5), days[1] + pd.Timedelta(minutes=5)], "exit_t": [days[2] + pd.Timedelta(minutes=5), days[2] + pd.Timedelta(days=1, minutes=5)]})
    oe, ox = hm.taker_legs("f5", f)
    assert seen["cols"] == ["AAAUSDT", "BBBUSDT"] and seen["end"] == hb.spans()["f5"][1] and seen["n"] == 0
    assert oe.tolist() == [10.0, 2.0] and ox[0] == 30.0 and np.isnan(ox[1])                      # a day without a cost row: NaN — validity (4) then fails


def test_d_is_the_makers_hedged_net_minus_the_takers_and_its_parts_add_up(tmp_path, monkeypatch):
    F = _world(tmp_path, monkeypatch, noise=10.0)
    g = hm.read(costs=_costs, expect=False)
    T = pd.read_parquet(hm.OUT / "positions.parquet")
    f = F["pre"]
    t = T[T["sample"] == "PRE"].set_index("id")
    r = (f["exit_px"] / f["entry_px"]).to_numpy()
    leg = f["symbol"].map(LEG).to_numpy()
    # AT-TOUCH: both legs fill at R101's own prices → the fee falls from 5 + 5r to 2 + 2r and the coin's two legs are saved
    assert t["d_at"].to_numpy() == pytest.approx(3.0 + 3.0 * r + leg * (1.0 + r))
    # VOLUME-BEYOND: the entry fills (3 bps of fee and its leg saved); the exit crosses fifteen minutes on at the window's last print, as a taker
    L = pd.read_parquet(hm.OUT / "legs.parquet")
    x = L[(L["sample"] == "PRE") & (L["leg"] == "x")].set_index("id").reindex(f["id"])
    r2 = (x["cross_px"] / f["entry_px"].to_numpy()).to_numpy()
    assert t["d_vol"].to_numpy() == pytest.approx(-(r2 - r) * 1e4 + (5.0 + 5.0 * r) - (2.0 + 5.0 * r2) + leg * (1.0 + r) - leg * r2)
    for k in hm.RULES:
        assert (T[f"d_{k}"]).to_numpy() == pytest.approx(((T["fee_taker"] - T[f"fee_{k}"]) + (T["other_taker"] - T[f"other_{k}"]) + (T[f"gross_{k}"] - T["gross_taker"])).to_numpy())
    assert T["fill_e_vol"].all() and not T["fill_x_vol"].any() and T["fill_x_at"].all()
    # the pooled row is R101's formula on the three samples' rows; the sentence reads VOLUME-BEYOND and AT-TOUCH
    S = hb.spans()
    rows = [hm.stat(T[T["sample"] == hm.LABEL[s]], T.loc[T["sample"] == hm.LABEL[s], "d_vol"], hb._days(S[s][0], S[s][1]), S[s][2]) for s in hm.SAMPLES]
    p = hb.pooled(rows)
    assert g["D_VB"]["mean"] == pytest.approx(p["mean"]) == pytest.approx(T["d_vol"].mean()) and g["D_VB"]["se"] == pytest.approx(p["se"]) and p["se"] > 0
    assert g["verdict"] == "RESTING PAYS" and g["D_AT"]["mean"] == pytest.approx(T["d_at"].mean()) and g["D_AT"]["mean"] > g["D_VB"]["mean"] >= 5.0
    reads = pd.read_csv(bt.READS)
    assert reads["registration"].tolist() == ["R107"] * 3 and reads["fold"].tolist() == ["PRE", "F3+F4", "F5"]
    md = (hm.OUT / "read.md").read_text()
    assert "**RESTING PAYS**" in md and "it carries no word" in md and "POOLED" in md
    par = pd.read_csv(hm.OUT / "parts.csv")
    assert (par["fee saved"] + par["spread and impact saved"] + par["price (gross, maker − taker)"]).to_numpy() == pytest.approx(par["d"].to_numpy())
    x15 = pd.read_csv(hm.OUT / "costs_x1_5.csv")
    at = x15[(x15["rule"] == "AT-TOUCH") & (x15["sample"] == "POOLED")]["mean"].iloc[0]
    assert at == pytest.approx((T["d_at"] + 0.5 * T["other_taker"]).mean())                      # every leg filled: the taker alone pays the dearer rows
    with pytest.raises(SystemExit, match="once"):
        hm.read(costs=_costs, expect=False)


def test_resting_does_not_pay_when_nothing_fills_and_the_price_runs_and_the_bracket_when_the_rules_disagree(tmp_path, monkeypatch):
    _world(tmp_path, monkeypatch, entry=(), exit_=(), drift_bps=12.0, noise=5.0)
    g = hm.read(costs=_costs, expect=False)
    assert g["verdict"] == "RESTING DOES NOT PAY" and g["D_AT"]["mean"] == pytest.approx(g["D_VB"]["mean"]) and -30.0 < g["D_VB"]["mean"] < -20.0      # two legs, 12 bps each, crossed late


def test_the_bracket_decides_nothing_when_the_kind_rule_gains_and_the_strict_one_loses(tmp_path, monkeypatch):
    _world(tmp_path, monkeypatch, entry=("at",), exit_=("at",), drift_bps=12.0, noise=5.0)
    g = hm.read(costs=_costs, expect=False)
    assert g["verdict"] == "THE BRACKET DECIDES NOTHING" and g["D_AT"]["mean"] > 0 > g["D_VB"]["mean"]


def test_a_leg_without_a_print_is_r101s_own_taker_leg_and_is_counted(tmp_path, monkeypatch):
    F = _world(tmp_path, monkeypatch, entry=("vol", "vola", "thr", "at"), exit_=("vol", "vola", "thr", "at"), noise=5.0, unsim=3)
    hm.read(costs=_costs, expect=False)
    v = json.loads((hm.OUT / "validity.json").read_text())
    assert v["status"] == "PASS" and all(v["samples"][s]["taker_legs_by_reason"] == {"no print before 00:05": 3} for s in hm.SAMPLES)
    assert v["samples"]["pre"]["both_legs_simulated"] == len(F["pre"]) - 3 and v["samples"]["pre"]["legs_at_0005"] == 2 * len(F["pre"])
    t = pd.read_parquet(hm.OUT / "positions.parquet")
    t = t[t["sample"] == "PRE"].set_index("id")
    r = (F["pre"]["exit_px"] / F["pre"]["entry_px"]).to_numpy()
    leg = F["pre"]["symbol"].map(LEG).to_numpy()
    assert t["d_vol"].to_numpy()[:3] == pytest.approx((3.0 + leg[:3]) * r[:3]) and not t["fill_e_vol"].iloc[:3].any()      # only the exit rests: 3 bps of fee and one leg saved, × r


def test_a_name_day_without_a_file_under_the_floor_is_two_taker_legs_and_d_is_zero(tmp_path, monkeypatch):
    F = _world(tmp_path, monkeypatch, noise=5.0, drop={"pre": 1})
    g = hm.read(costs=_costs, expect=False)
    v = json.loads((hm.OUT / "validity.json").read_text())["samples"]["pre"]
    assert g["validity"] == "PASS" and v["taker_legs_by_reason"] == {"no file": 2} and 0.99 <= v["files_share"] < 1.0 and v["both_legs_simulated"] == len(F["pre"]) - 1
    t = pd.read_parquet(hm.OUT / "positions.parquet")
    assert t.loc[(t["sample"] == "PRE") & (t["id"] == 0), [f"d_{k}" for k in hm.RULES]].abs().to_numpy().max() < 1e-9
    L = pd.read_parquet(hm.OUT / "legs.parquet")
    assert L["vol"].dtype == bool and (L["why_taker"] == "no file").sum() == 2
    md = hm.redescribe(costs=_costs, expect=False)                                                    # the rows again from the files, equal to the gate on disk
    assert f"**{g['verdict']}**" in md and "(h) The legs executed as R101's own taker leg" in md
    (hm.OUT / "gate.json").write_text(json.dumps({**g, "D_VB": {**g["D_VB"], "mean": g["D_VB"]["mean"] + 1.0}}, default=str))
    with pytest.raises(SystemExit, match="not the gate's"):
        hm.redescribe(costs=_costs, expect=False)


def test_the_precheck_stops_the_chain_on_a_file_that_is_not_r101s(tmp_path, monkeypatch):
    _world(tmp_path, monkeypatch)
    monkeypatch.setattr(hm, "taker_legs", _costs)
    with pytest.raises(SystemExit, match="nothing is fetched"):
        hm.precheck()                                                       # the planted files' md5 are not the registration's
    monkeypatch.setattr(hm, "FILLS_MD5", {s: hb._md5(hm.fills_path(s)) for s in hm.SAMPLES})
    o = hm.precheck()
    assert all(o[s]["arithmetic_ok"] and o[s]["legs_at_0005"] == o[s]["legs"] == o[s]["name_days"] for s in hm.SAMPLES)
    monkeypatch.setattr(hm, "taker_legs", lambda seg, f: tuple(x + 0.5 for x in _costs(seg, f)))
    with pytest.raises(SystemExit, match="nothing is fetched"):
        hm.precheck()


@pytest.mark.parametrize("kw, why", [({"drop": {"f34": 6}}, "files"), ({"clock_off": 0.05}, "clock"), ({"unsim": 12}, "both")])
def test_a_failed_sample_voids_the_sentence_and_leaves_no_ledger_row(tmp_path, monkeypatch, kw, why, capsys):
    F = _world(tmp_path, monkeypatch, noise=5.0, **kw)
    with pytest.raises(SystemExit) as e:
        hm.read(costs=_costs, expect=False)
    assert e.value.code == 2 and not bt.READS.exists()
    v, g = json.loads((hm.OUT / "validity.json").read_text()), json.loads((hm.OUT / "gate.json").read_text())
    assert v["status"] == "FAIL" and g["verdict"] == "VOID" and "D_VB" not in g
    md = (hm.OUT / "read.md").read_text()
    assert "**VOID**" in md and "RESTING" not in capsys.readouterr().out.split("validity FAIL")[0]
    if why == "files":
        s = v["samples"]
        assert s["f34"]["status"] == "FAIL" and s["f34"]["files_share"] < 0.99 and s["pre"]["status"] == s["f5"]["status"] == "PASS"
        assert "they say nothing" in md and "F3+F4" not in pd.read_csv(hm.OUT / "paired.csv")["sample"].tolist() and "POOLED" not in pd.read_csv(hm.OUT / "paired.csv")["sample"].tolist()
        assert set(pd.read_parquet(hm.OUT / "positions.parquet")["sample"]) == {"PRE", "F5"}
    elif why == "clock":
        assert all(v["samples"][s]["clock_share"] < 0.99 for s in hm.SAMPLES) and "nothing is described" in md and not (hm.OUT / "positions.parquet").exists()
    else:
        assert v["samples"]["f5"]["both_share"] < 0.95 and v["samples"]["f5"]["status"] == "FAIL" and len(F["f5"]) < 12 / 0.05
    with pytest.raises(SystemExit, match="once"):                           # a void is registered as a void before anything runs again
        hm.read(costs=_costs, expect=False)


def test_the_arithmetic_must_return_r101s_net_or_the_read_is_void(tmp_path, monkeypatch):
    _world(tmp_path, monkeypatch, noise=5.0)
    with pytest.raises(SystemExit) as e:
        hm.read(costs=lambda seg, f: tuple(x + (0.01 if seg == "pre" else 0.0) for x in _costs(seg, f)), expect=False)
    v = json.loads((hm.OUT / "validity.json").read_text())
    assert e.value.code == 2 and v["samples"]["pre"]["status"] == "FAIL" and v["samples"]["pre"]["arithmetic_max_abs_diff"] > 1e-6 and v["samples"]["f5"]["status"] == "PASS"


def test_the_registered_md5_is_held_when_expected(tmp_path, monkeypatch):
    _world(tmp_path, monkeypatch, noise=5.0)
    with pytest.raises(SystemExit) as e:
        hm.read(costs=_costs)                                               # the planted files are not R101's
    v = json.loads((hm.OUT / "validity.json").read_text())
    assert e.value.code == 2 and all(v["samples"][s]["fills_md5_as_registered"] is False for s in hm.SAMPLES)
