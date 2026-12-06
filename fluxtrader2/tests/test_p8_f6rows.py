"""The described rows of R91's session (`ft2/f6rows.py`) on a planted market over F6's own dates — no F6 bar exists in this world but
the planted one. The reads run first behind their real guards (R91's `forward`, R93's maker on planted leg fates, R98's `forward`,
R99's `daybook`); then each table is checked against what was planted: the parts add up, costs × 1.5 and the 2,500 column move the
other cost by the planted ratio, the skipped entries' next day is the coin's move minus the basket's, the literal one-day book is one
position a day, the leg table gives back the planted two bps, and nothing is written before a registration's ledger row."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ft2 import allbook as ab, backtest as bt, ceiling, f6, f6rows as fr

UTC = "UTC"
NAMES = [f"{c}{c}{c}USDT" for c in "ABCDEFGHIJKLMNOPQRSTUVWXYZ"] + [f"Z{c}{c}USDT" for c in "ABCD"]      # 30 coins: the tenth is 3 a bar, the fifth 6
LOW = "AAAUSDT"                                                                     # always the lowest forecast, its funding −15 bps a day: never entered, skipped at every bar


def _clock(monkeypatch, when: str) -> None:
    monkeypatch.setattr(pd.Timestamp, "now", classmethod(lambda cls, tz=None: pd.Timestamp(when, tz=tz)))


def _forecast(seed: int, grid: pd.DatetimeIndex) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    e = rng.normal(size=(len(grid), len(NAMES)))
    f = np.zeros_like(e)
    for i in range(1, len(grid)):
        f[i] = 0.97 * f[i - 1] + e[i]
    f[:, 0] = -100.0
    z = rng.normal(size=f.shape) - 0.05 * f
    return pd.DataFrame({"t": np.repeat(grid.to_numpy(), len(NAMES)), "symbol": np.tile(NAMES, len(grid)), "f": f.ravel(), "z": z.ravel()})


def _world(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for d in ("data", "docs", "output/f6"):
        (tmp_path / d).mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(5)
    t5 = pd.date_range(f6.START, f6.END, freq="5min")
    dd = pd.date_range(f6.START - pd.Timedelta(days=2), f6.END + pd.Timedelta(days=2), freq="D")
    c5, fund, cost = [], [], []
    for i, s in enumerate(NAMES):
        px = 10 * (i + 1) * np.exp(np.cumsum(rng.normal(0, 8.0, len(t5))) / 1e4)
        op = np.concatenate([[px[0]], px[:-1]])
        c5.append(pd.DataFrame({"symbol": s, "open_time": t5 - ceiling.BAR, "open": op, "high": np.maximum(op, px) * 1.0003, "low": np.minimum(op, px) * 0.9997, "close": px, "volume": 1e4 / px,
                                "quote_volume": 1e4}))
        fund.append(pd.DataFrame({"symbol": s, "ts": pd.date_range(dd[0], t5[-1], freq="8h"), "rate": -5e-4 if s == LOW else 1e-4, "interval_h": 8}))
        cost.append(pd.DataFrame({"symbol": s, "day": dd, "spread_cal_bps": 3.0, f"imp_{bt.NOTIONAL}": 1.0, f"imp_{fr.CAPACITY}": 0.25, f"maker_adv_{bt.MAKER_H}": np.nan, f"maker_fill_{bt.MAKER_H}": np.nan}))
    C = pd.concat(c5, ignore_index=True)
    C.to_parquet("data/candles_5m_archive.parquet", index=False)
    C[["symbol", "open_time", "high", "low", "close", "volume"]].to_parquet("data/candles_5m.parquet", index=False)
    pd.concat(fund).to_parquet("data/funding_archive.parquet", index=False)
    pd.DataFrame({"symbol": "TWELVEUSDT", "day": dd, "spread_cal_bps": 1.0, f"imp_{bt.NOTIONAL}": 0.5, f"maker_adv_{bt.MAKER_H}": -1.5, f"maker_fill_{bt.MAKER_H}": 0.9}).to_parquet("data/cost_daily.parquet", index=False)
    pd.concat(cost).to_parquet("data/cost_daily_wide.parquet", index=False)
    Path("docs/PLAN.md").write_text("# plan\n\n" + "".join(f"### {r} — registered\n\n" for r in ("R91", "R93", "R98", "R99")))
    grid = pd.date_range(f6.START, f6.END - pd.Timedelta(hours=1), freq="h")
    for k, seed in (("R89", 1), ("R98", 2)):
        f6.FC[k].parent.mkdir(parents=True, exist_ok=True)
        _forecast(seed, grid).to_parquet(f6.FC[k], index=False)
    monkeypatch.setattr(fr, "old_names", lambda: set(NAMES[:15]))
    return C


def _tape(book: str, tape: Path, seed: int = 9) -> pd.DataFrame:
    """Planted fates for every leg of a book: the resting price 2 bps better than the bar's close, the window's last print 1 bp the
    other way, each rule filling its own share (the strict one the least)."""
    L = ab.tape_legs(pd.read_parquet(ab.OUT / book / "fills.parquet"), strict=False)
    L = L[L["ok"]].copy()
    sgn = np.where(L["buy"], 1.0, -1.0)
    L = L.assign(sim=True, pre_px=L["bar_px"], P=L["bar_px"] * (1 - sgn * 2e-4), cross_px=L["bar_px"] * (1 + sgn * 1e-4), src_age_s=1.0, tick=0.01, prints_before=5, prints_in_window=5)
    u = np.random.default_rng(seed).random(len(L))
    for k, q in (("vol", 0.4), ("vola", 0.6), ("thr", 0.7), ("at", 0.8)):
        L[k], L[f"{k}_s"] = u < q, np.where(u < q, 30.0, np.nan)
    for (s, d), g in L.groupby(["symbol", "day"]):
        p = tape / s / f"{d:%Y-%m-%d}.parquet"
        p.parent.mkdir(parents=True, exist_ok=True)
        g.drop(columns=["day", "ok", "bar_px"]).to_parquet(p, index=False)
    return L


def _sec(rep: dict, start: str):
    k = [x for x in rep if x.startswith(start)]
    assert len(k) == 1, (start, list(rep))
    return rep[k[0]]


def test_the_pieces_on_small_frames():
    t0 = pd.Timestamp("2026-10-01", tz=UTC)
    f = pd.DataFrame({"symbol": ["A", "B", "A"], "t": [t0, t0, t0 + pd.Timedelta(hours=5)], "hold": [24, 12, 12], "net_bps": [1.0, 1.0, np.nan]})
    g = pd.DataFrame({"symbol": ["A", "C"], "t": [t0 + pd.Timedelta(hours=1), t0], "hold": [12, 12], "net_bps": [1.0, 1.0]})
    assert fr.held_hours(f) == {("A", t0), ("A", t0 + pd.Timedelta(hours=1)), ("B", t0)}                # an unpriced position holds nothing
    s = fr.shared(f, g)
    assert s["positions"] == 2 and s["their_positions"] == 2 and s["share_of_positions_they_also_opened"] == 0.0 and s["share_of_held_coin_hours_they_also_hold"] == pytest.approx(1 / 3)
    assert fr.shared(f, f)["share_of_positions_they_also_opened"] == 1.0 and fr.shared(f, f)["share_of_held_coin_hours_they_also_hold"] == 1.0
    # the literal one-day book: twenty coins, the tenth is two; the lowest is under the entry floor on day 2 and has no funding row on day 0
    days = pd.date_range(t0, periods=3, freq="D")
    fc = pd.DataFrame({"t": np.repeat(days.append(pd.DatetimeIndex([t0 + pd.Timedelta(hours=1)])), 20), "symbol": np.tile([f"C{j:02d}" for j in range(20)], 4), "f": np.tile(np.arange(20.0), 4)})
    fund = pd.DataFrame({"symbol": ["C00", "C00", "C01"], "ts": [t0 + pd.Timedelta(hours=8), days[2] - pd.Timedelta(hours=8), t0 - pd.Timedelta(hours=8)], "rate": [1e-4, -40 / 3e4, 1e-4], "interval_h": 8})
    d = fr.literal_day(fc, fund)
    assert [(str(t.date()), s) for t, s in zip(d["t"], d["symbol"])] == [("2026-10-01", "C01"), ("2026-10-02", "C00"), ("2026-10-02", "C01"), ("2026-10-03", "C01")]
    assert (d["hold"] == 288).all() and (d["side"] == -1).all() and d["accepted"].all()                 # C01 is sold again each day: no position is carried
    assert len(fr.literal_day(fc[fc["symbol"] < "C09"], fund)) == 0                                     # nine coins a bar: under the rule's floor
    R = fr.Rows("x", "t")
    assert R.add("a", lambda: 1 / 0).startswith("VOID") and R.add("b", lambda: (_ for _ in ()).throw(SystemExit(2))).startswith("VOID")
    assert set(fr.ACTIONS) == {"rows91", "rows93", "rows98", "rows99", "rows99fetch", "rows99e"} and fr.CAPACITY == 2500 and fr.TAPE99C != ab.TAPE99


def test_the_described_rows_of_the_four_registrations_on_a_planted_f6(tmp_path, monkeypatch):
    _world(tmp_path, monkeypatch)
    with pytest.raises(SystemExit, match="a look is the read"):                       # the real clock: nothing before F6's last bar and the session's hour
        fr.rows91()
    _clock(monkeypatch, "2027-04-02 10:00")
    with pytest.raises(SystemExit, match=r"no \(R91, F6\) row"):                      # never before the read
        fr.rows91()
    g91 = ab.forward(f6.FC["R89"])
    with pytest.raises(SystemExit, match=r"no \(R93, F6\) row"):                      # R91's bar-simulated maker is not shown before R93's gate is written
        fr.rows91()
    L = _tape(ab.NAME91, ab.TAPE93)
    g93 = ab.maker93()
    led = pd.read_csv(bt.READS)
    assert list(led["registration"]) == ["R91", "R93"] and g91["trades"] > 100

    # ---- R91 ----
    rep = fr.rows91()
    saved = pd.read_parquet(ab.OUT / "r91" / "fills.parquet")
    assert len(pd.read_csv(bt.READS)) == 2 and (fr.OUT / "r91.md").exists() and json.loads((fr.OUT / "r91.json").read_text()) == rep       # no ledger row is written by a described row
    assert not [k for k, v in rep.items() if isinstance(v, str)], [v for v in rep.values() if isinstance(v, str)]                         # no table VOID
    assert _sec(rep, "the gate as read")[0]["mean"] == pytest.approx(g91["mean"]) and _sec(rep, "(a)")[0]["cells"] == len(NAMES) * 180 * 24
    p = _sec(rep, "(b) per position")[0]
    assert p["positions"] == g91["trades"] and p["gross"] - p["fee"] - p["other_cost"] + p["funding"] == pytest.approx(p["net_unhedged"])
    assert p["net_unhedged"] + p["hedge"] - 4 == pytest.approx(p["hedged_net_minus_4"]) == pytest.approx(g91["mean"]) and p["usdt_a_day"] == pytest.approx(g91["mean"] * g91["trades"] / 180)
    assert p["hold_days_median"] == pytest.approx(saved["hold"].median() / 288) and 0 <= p["share_at_the_cap"] <= p["share_past_one_day"] <= 1
    why = {r["why"]: r["trades"] for r in _sec(rep, "(b) the exits by clause")}
    assert sum(why.values()) == g91["trades"] and set(why) <= {"left_fifth", "cap", "funding", "no_forecast", "span_end"} and why["left_fifth"] > 0
    sk = {r["why"]: r for r in _sec(rep, "(b) the entries the funding floor skipped")}
    assert set(sk) == {"all", "funding_floor"} and sk["all"]["rows"] == 180 * 24 and sk["all"]["name_days"] == 180                         # the lowest coin, at every bar
    M = bt.market(NAMES, f6.END, f6.START)
    px, e = M.close.to_numpy(), np.arange(0, 179 * 288, 12) + 1                       # every hourly bar whose next day ends inside the span: entered one bar later
    r = px[e + 288] / px[e] - 1
    hand = (r[:, 0] - r[:, 1:].mean(1)) * 1e4
    assert len(hand) == 179 * 24 and sk["all"]["mean"] == pytest.approx(hand.mean(), abs=1e-6)
    assert sk["all"]["first_rows_mean"] == pytest.approx(hand[::24].mean(), abs=1e-6)
    c = _sec(rep, "(c)")
    assert [x["row"] for x in c] == ["coins of F1–F5's lists", "coins new in F6"] and c[0]["trades"] + c[1]["trades"] == g91["trades"] and c[0]["trades"] > 0 < c[1]["trades"]
    assert sum(x["trades"] for x in _sec(rep, "(d)")) == g91["trades"] and len(_sec(rep, "(d)")) == 7                                       # 2026-09 … 2027-03
    mk = _sec(rep, "(e)")
    assert mk[0]["mean"] == pytest.approx(g91["mean"]) and 0 < mk[1]["trades"] <= g91["trades"] and mk[1]["fee"] < mk[0]["fee"]             # a filled leg pays the maker's fee
    x15 = _sec(rep, "(f)")
    assert x15[1]["other_cost"] == pytest.approx(1.5 * x15[0]["other_cost"]) and x15[1]["mean"] == pytest.approx(x15[0]["mean"] - 0.5 * x15[0]["other_cost"])
    assert x15[1]["fee"] == pytest.approx(x15[0]["fee"]) and x15[1]["gross"] == pytest.approx(x15[0]["gross"])
    cap = _sec(rep, "the capacity column")
    assert cap[1]["other_cost"] == pytest.approx(cap[0]["other_cost"] * 1.75 / 2.5) and cap[1]["mean"] > cap[0]["mean"] and bt.NOTIONAL == 10_000       # the module's size is put back
    r90 = _sec(rep, "(g)")
    assert r90[0]["trades"] == r90[1]["trades"] + r90[2]["trades"] and r90[1]["trades"] > 100 and r90[0]["net"] == pytest.approx((r90[1]["net"] * r90[1]["trades"] + r90[2]["net"] * r90[2]["trades"]) / r90[0]["trades"])

    # ---- R93 ----
    rep = fr.rows93()
    assert not [v for v in rep.values() if isinstance(v, str) and v.startswith(("VOID", "not read"))]
    rules = _sec(rep, "the four fill rules")
    assert [x["row"] for x in rules] == ["R91's taker (its gate, beside)", *ab.RULES93.values()] and rules[1]["mean"] == pytest.approx(g93["mean"])
    legs = {(x["rule"], x["legs"]): x for x in _sec(rep, "the legs: fill share")}
    assert len(legs) == 4 * 3 and set(k for _, k in legs) == {"all", "entry sell", "exit buy"}                                              # a short sells in and buys out
    a = legs[(ab.RULES93["vol"], "all")]
    assert a["n"] == len(L) and a["fill_share"] == pytest.approx(L["vol"].mean()) and a["filled_better_than_close"] == pytest.approx(2.0) and a["fill_s_median"] == 30.0
    assert a["filled_drift15"] == pytest.approx(3.0, abs=0.01) == pytest.approx(a["unfilled_drift15"], abs=0.01) and legs[(ab.RULES93["at"], "all")]["fill_share"] > a["fill_share"]
    assert _sec(rep, "the legs executed as the taker leg") == [] and sum(x["trades"] for x in _sec(rep, "VOLUME-BEYOND: the coins")) == g93["trades"]
    cap = _sec(rep, "the capacity column")
    assert cap[0]["mean"] == pytest.approx(g93["mean"]) and cap[1]["other_cost"] == pytest.approx(cap[0]["other_cost"] * 1.75 / 2.5) and cap[1]["fee"] == pytest.approx(cap[0]["fee"])
    assert _sec(rep, "the bar-simulated maker")[1]["row"] == "bar-simulated maker"
    legs_file = pd.read_parquet(ab.OUT / "r93" / "legs.parquet")
    legs_file["P"] *= 1.01                                                               # legs that are not the read's: the maker's tables are VOID, the rest stands
    legs_file.to_parquet(ab.OUT / "r93" / "legs.parquet", index=False)
    assert "are not the read's" in _sec(fr.rows93(), "the maker's tables")

    # ---- R98 ----
    with pytest.raises(SystemExit, match=r"no \(R98, F6\) row"):
        fr.rows98()
    g98 = ab.forward(f6.FC["R98"], ab.NAME98, ab.REG98, guard=ab._guard98)
    rep = fr.rows98()
    ic = _sec(rep, "(a)")
    assert [x["file"][:5] for x in ic] == ["R98's", "R89's", "paire"] and ic[2]["same_cells"] and ic[2]["mean"] == pytest.approx(ic[0]["ic"] - ic[1]["ic"], abs=2e-3)
    sh = _sec(rep, "(b) the positions the two books share")[0]
    assert sh["positions"] == g98["trades"] and sh["their_positions"] == g91["trades"] and 0 <= sh["share_of_positions_they_also_opened"] < 1 and 0 <= sh["share_of_held_coin_hours_they_also_hold"] < 1
    assert _sec(rep, "(b) the two books' hedged net")[0]["days"] > 30 and _sec(rep, "(c) R91's rows")[0]["hedged_net_minus_4"] == pytest.approx(g98["mean"])
    assert _sec(rep, "(C′)") == fr.NOT_READ and [x["book"] for x in _sec(rep, "the gates as read")] == ["r91", "r93", "r98", "r98m"]
    saved98 = pd.read_parquet(ab.OUT / "r98" / "fills.parquet")
    saved98.loc[3, "net_bps"] += 1.0                                                  # a book that is not the one the re-pricer gives back: nothing re-priced is written
    saved98.to_parquet(ab.OUT / "r98" / "fills.parquet", index=False)
    with pytest.raises(SystemExit, match="does not give back R98's saved positions"):
        fr.rows98()

    # ---- R99 ----
    with pytest.raises(SystemExit, match=r"no \(R99, F6\) row"):
        fr.rows99()
    g99 = ab.daybook(f6.FC["R89"])
    with pytest.raises(SystemExit, match="rows99` first"):
        fr.rows99e()
    rep = fr.rows99()
    assert list(pd.read_csv(bt.READS)["registration"]) == ["R91", "R93", "R98", "R99"]                                                      # (c)'s books write no ledger row
    p = _sec(rep, "(a) per position")[0]
    assert p["positions"] == g99["trades"] and p["hold_days_median"] >= 1 and p["hedged_net_minus_4"] == pytest.approx(g99["mean"])
    h = _sec(rep, "(a) the halves")[0]
    assert h["first_half"] == pytest.approx(g99["first_half"]) and h["last_half"] == pytest.approx(g99["last_half"])
    assert _sec(rep, "(a) the entries the funding floor skipped") == [{"why": "funding_floor", "entries": 180}]
    lit = _sec(rep, "(b)")
    assert lit[0]["mean"] == pytest.approx(g99["mean"]) and lit[1]["trades"] == 179 * 2 and lit[1]["a_day"] == pytest.approx(179 * 2 / 180)  # the tenth is three, the lowest never passes the floor; the last day has no exit bar
    assert lit[1]["fee"] == pytest.approx(10.0, abs=0.2) and lit[1]["other_cost"] == pytest.approx(5.0, abs=0.1)
    c = _sec(rep, "(c)")[0]
    assert c["book"] == "r99c" and c["trades"] > 50 and "verdict" not in c and (ab.OUT / "r99c" / "gate.json").exists() and c["mean"] != pytest.approx(g99["mean"])
    assert [x["book"] for x in _sec(rep, "(d) the gates as read")] == ["r91", "r93", "r99", "r99m"] and 0 <= _sec(rep, "(d) the share")["share"] <= 1
    assert sum(x["trades"] for x in _sec(rep, "(e)")) == g99["trades"] and _sec(rep, "(f)")[1]["other_cost"] == pytest.approx(1.5 * _sec(rep, "(f)")[0]["other_cost"])
    assert _sec(rep, "(g) for (E)") == fr.NOT_READ

    # (c)'s (E): without the archive's trades R93's validity fails → the row is VOID, nothing else moves; with planted fates it is a row
    rep = fr.rows99e()
    assert _sec(rep, "(c) (E): VOLUME-BEYOND").startswith("VOID") and len(rep) == 1
    _tape(fr.NAME99C, fr.TAPE99C)
    rep = fr.rows99e()
    e = _sec(rep, "(c) (E): VOLUME-BEYOND")[0]
    assert e["book"] == "r99cm" and e["trades"] == c["trades"] and e["mean"] > c["mean"] and len(_sec(rep, "(c) (E): the four fill rules")) == 5
    assert list(pd.read_csv(bt.READS)["registration"]) == ["R91", "R93", "R98", "R99"] and not (ab.OUT / "r99m").exists()
    # R99's own (E), read with planted fates behind its real guard: (g) is a table then
    _tape(ab.NAME99, ab.TAPE99)
    g = ab._guard_second(ab.REG99, ab.NAME99, ab.NAME99M)
    g()
    ab.maker93(ab.NAME99M, ab.REG99, guard=g, book=ab.NAME99, tape=ab.TAPE99)
    rep = fr.rows99()
    assert len(_sec(rep, "(g) for (E): R93's four fill rules")) == 5 and len(_sec(rep, "(g) for (E): the legs")) == 12 and len(_sec(rep, "(E)'s capacity column")) == 2
