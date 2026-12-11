"""R117's own arithmetic (`ft2/quotefill.py`) on planted files and frames: the archive's quote file read from its head with the row
before the window; the queue rule on a quote stream by hand (the placement at the first row, the carried state, no quote, a through,
the queue eaten, a quote that shrinks, the remainder); on rows thinned to the 30-second clock the fates are `queuefill.queue_day`'s
(validity (5)); the blended book by hand; the positions' rule; the three words; the whole read on a planted world — a void before the
ledger row, then read once. No market file, no network."""
import json
import zipfile

import numpy as np
import pandas as pd
import pytest

from ft2 import allbook as ab, backtest as bt, queuefill as qf, quotefill as qt

UTC = "UTC"
DAY = pd.Timestamp("2023-08-11", tz=UTC)
S = DAY + pd.Timedelta(minutes=5)
S_NS, S_MS = S.value, S.value // 10**6


def _zip(path, rows, header=True):
    body = (",".join(qt.QCOLS) + "\n" if header else "") + "".join(",".join(str(x) for x in r) + "\n" for r in rows)
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr(path.stem + ".csv", body)


def test_the_quote_file_is_read_from_its_head_with_the_row_before_the_window(tmp_path):
    d0 = DAY.value // 10**6
    at = [3 * 60_000 + 59_000, 3 * 60_000 + 59_500, 4 * 60_000, 5 * 60_000, 19 * 60_000 + 59_000, 20 * 60_000 + 999, 20 * 60_000 + 1_000] + [21 * 60_000 + i for i in range(30)]
    rows = [(100 + i, 10.0 + i, 1.0, 10.5 + i, 2.0, d0 + t, d0 + t + 3) for i, t in enumerate(at)]
    for header in (True, False):
        zp = tmp_path / f"X-bookTicker-{header}.zip"
        _zip(zp, rows, header)
        q, info = qt.quotes_head(zp, DAY, chunk=3)
        assert q["carry"].tolist() == [True, False, False, False, False] and (q["t_ms"] - d0).tolist() == at[1:6]      # 00:03:59.5 carried; 00:20:01.000 is outside
        assert q["bid"].tolist() == [11.0, 12.0, 13.0, 14.0, 15.0] and q["ask_qty"].tolist() == [2.0] * 5 and info == {"rows_read": 9, "sorted": True}   # the rest of the day is not decompressed
    bad = list(rows)
    bad[2], bad[3] = bad[3], bad[2]
    _zip(tmp_path / "bad.zip", bad)
    assert qt.quotes_head(tmp_path / "bad.zip", DAY, chunk=3)[1]["sorted"] is False
    _zip(tmp_path / "late.zip", rows[7:])                                             # a file that starts after the window: nothing kept, nothing carried
    q, info = qt.quotes_head(tmp_path / "late.zip", DAY, chunk=3)
    assert len(q) == 0 and info["rows_read"] == 3


def _leg(prints, quotes, buy=True):
    pt = np.array([S_NS + int(p[0] * 1e9) for p in prints], dtype="int64")
    t = np.array([S_MS + int(q[0] * 1e3) for q in quotes], dtype="int64")
    return qt.queue_leg(pt, np.array([p[1] for p in prints], float), np.array([p[2] for p in prints], float), np.array([p[3] for p in prints], bool), t,
                        np.array([q[1] for q in quotes], float), np.array([q[2] for q in quotes], float), S_NS, buy)


def test_the_queue_rule_on_a_quote_stream_by_hand():
    quotes = [(-10, 100.0, 50.0), (0.2, 100.0, 40.0), (60, 100.0, 5.0), (120, 99.9, 10.0)]               # the bid and its size: seconds after s
    prints = [(0.5, 100.0, 30.0, True), (10, 100.0, 30.0, True), (61.5, 100.0, 50.0, True), (125, 100.0, 60.0, True), (800, 100.2, 1.0, False)]
    r = _leg(prints, quotes)
    # the first row in [s, s + 35 s): P 100 behind 40, resting from 1.2 s (the print at 0.5 s is before it); 30 eaten → 10 ahead; the row at 60 s (known 61 s) → 5 ahead;
    # the print at 61.5 s: 5 to the queue, 45 to the order; the row at 120 s shows the bid below → nobody ahead; the print at 125 s completes 100 units
    assert r["q_sim"] and r["q_P"] == 100.0 and r["q_ahead_usd"] == 4000.0 and r["q_place"] == "row" and r["q_place_s"] == pytest.approx(1.2) and r["q"] and r["q_how"] == "queue" and r["q_s"] == 125.0
    assert r["q_cross_px"] == 100.2 and r["q_rows"] == 2
    part = _leg(prints[:3] + prints[4:], quotes)                                      # without the completing print: 45 of 100 filled, the remainder crosses at the last print
    assert part["q"] is False and part["q_share"] == pytest.approx(0.45) and part["q_cross_px"] == 100.2
    thr = _leg([(5, 99.9, 1.0, True), (800, 100.2, 1.0, False)], quotes)              # a print beyond the price: filled whatever stood ahead
    assert thr["q"] and thr["q_how"] == "through" and thr["q_s"] == 5.0
    car = _leg(prints, [quotes[0], quotes[2], quotes[3]])                             # no row in [s, s + 35 s): the state at s, carried — P 100 behind 50, resting from 1 s
    assert car["q_place"] == "carried" and car["q_ahead_usd"] == 5000.0 and car["q_place_s"] == 1.0 and car["q_rows"] == 2
    assert _leg(prints, [(-301, 100.0, 50.0), (36, 100.0, 40.0)]) == {"q_sim": False, "q_why": "no quote row in [s − 5 min, s + 35 s)"}
    assert _leg(prints, [(-300, 100.0, 50.0), (36, 100.0, 40.0)])["q_sim"]            # exactly five minutes old: still a quote
    assert _leg([(-5, 100.0, 1.0, True), (900.0, 100.0, 1.0, True)], quotes)["q_why"] == "no print in the window"
    sell = _leg([(3, 100.6, 1.0, False), (800, 100.2, 1.0, True)], [(0.0, 100.5, 7.0)], buy=False)       # the mirror: an ask at 100.5, a print above it
    assert sell["q"] and sell["q_how"] == "through" and sell["q_P"] == 100.5
    t, c = qt.thin(np.array([S_MS - 40_000, S_MS + 100, S_MS + 61_000], dtype="int64"), {"x": np.array([1.0, 2.0, 3.0])})
    assert (t - S_MS).tolist()[:5] == [-30_000, 0, 30_000, 60_000, 90_000] and c["x"].tolist()[:5] == [1.0, 1.0, 2.0, 2.0, 3.0]
    assert (t[-1] - S_MS) == 360_000 and c["x"][-1] == 3.0                             # the last state is carried five minutes, no longer


def _planted_day(seed, n_legs=6):
    """Prints, the recorder's rows (one a poll, only when the quote changed) and legs for `queuefill.queue_day`."""
    rng = np.random.default_rng(seed)
    polls = np.arange(S_MS - 60_000, S_MS + 16 * 60_000, 30_000, dtype="int64")
    mid = 100 + np.cumsum(rng.choice([-1, 0, 1], len(polls), p=[0.04, 0.92, 0.04])) * 0.1
    bid, ask = np.round(mid - 0.05, 2), np.round(mid + 0.05, 2)
    bq, aq = rng.integers(1, 6, len(polls)) * 400.0, rng.integers(1, 6, len(polls)) * 400.0
    T = pd.DataFrame({"poll_ms": polls, "time_ms": polls - 7, "bid": bid, "bid_qty": bq, "ask": ask, "ask_qty": aq})
    chg = (T[["bid", "bid_qty", "ask", "ask_qty"]].diff().abs().sum(axis=1) > 0) | (T.index == 0)
    T = T[chg].reset_index(drop=True)
    n = 70
    pt = np.sort(rng.integers(S_NS - 30 * 10**9, S_NS + 15 * 60 * 10**9, n)).astype("int64")
    k = np.searchsorted(polls * 10**6, pt, "right") - 1
    sell = rng.random(n) < 0.5
    px = np.round(np.where(sell, bid[k], ask[k]) + rng.integers(-1, 2, n) * 0.1 * (rng.random(n) < 0.02), 2)
    qty = rng.integers(1, 8, n) * 10.0
    legs = pd.DataFrame({"id": np.arange(n_legs), "leg": ["e", "x"] * (n_legs // 2), "symbol": "XUSDT", "s": [S] * n_legs, "buy": [i % 2 == 0 for i in range(n_legs)]})
    return pt, px, qty, sell, legs, T, polls


def test_on_rows_thinned_to_thirty_seconds_the_fates_are_queuefills():
    seen = {True: 0, False: 0}
    for seed in range(40):
        pt, px, qty, sell, legs, T, polls = _planted_day(seed)
        want = qf.queue_day(pt, px, qty, sell, legs, T, polls).set_index("id")
        quotes = T.rename(columns={"poll_ms": "t_ms"}).assign(update_id=np.arange(len(T)), carry=False)
        got = qt.leg_fates(legs, pd.DataFrame({"t": pt, "px": px, "qty": qty, "sell": sell}), quotes).set_index("id")
        assert want["q_sim"].all() and got["q30_sim"].all()
        assert got["q30"].tolist() == want["q"].tolist() and got["q30_P"].tolist() == want["q_P"].tolist()
        assert got["q30_share"].to_numpy() == pytest.approx(want["q_share"].to_numpy()) and got["q30_s"].to_numpy() == pytest.approx(want["q_s"].to_numpy(), nan_ok=True)
        assert got["q30_ahead_usd"].to_numpy() == pytest.approx(want["q_ahead_usd"].to_numpy()) and (got["q30_place_s"] == 1.0).all()
        for v in want["q"]:
            seen[bool(v)] += 1
    assert seen[True] > 20 and seen[False] > 20                                       # both fates are planted


def _fills(n_days=40, names=("AUSDT", "BUSDT", "CUSDT"), seed=4):
    rng = np.random.default_rng(seed)
    rows = []
    for i, d in enumerate(pd.date_range("2023-06-01", periods=n_days, freq="D", tz=UTC)):
        for j, s in enumerate(names):
            pe = 100.0 + j + rng.normal(0, 0.5)
            rows.append({"id": len(rows), "t": d, "symbol": s, "side": -1.0, "size": 1.0, "hold": 288, "entry_t": d + pd.Timedelta(minutes=5), "exit_t": d + pd.Timedelta(days=1, minutes=5),
                         "entry_px": round(pe, 2), "exit_px": round(pe * (1 + rng.normal(0, 0.02)), 2), "funding_bps": rng.normal(0, 1.0), "mkt_bps": rng.normal(0, 150.0)})
    f0 = pd.DataFrame(rows)
    oe, ox = np.full(len(f0), 3.0), np.full(len(f0), 4.0)
    five = np.full(len(f0), ab.TAKER_BPS)
    return ab.reprice(f0, f0["entry_px"].to_numpy(), f0["exit_px"].to_numpy(), five, five, oe, ox), oe, ox


def test_validity_3_as_amended_reads_the_print_against_the_quote_of_its_own_instant():
    """Amendment 2 (Vadim's "DY1"): a sale at the bid followed by a better bid before s is ONE story — the registered clause (the quote AT s)
    called it two; a print outside the quote standing at its own millisecond still fails, and so does a leg without a quote."""
    g = pd.DataFrame({"id": [1], "leg": ["e"], "s": [S], "buy": [False]})
    def fates(prints, quotes):
        P = pd.DataFrame({"t": [S_NS + int(x * 1e9) for x, *_ in prints], "px": [r[1] for r in prints], "qty": [r[2] for r in prints], "sell": [r[3] for r in prints]})
        Qd = pd.DataFrame({"t_ms": [S_MS + int(x * 1e3) for x, *_ in quotes], "update_id": range(len(quotes)), "bid": [r[1] for r in quotes], "bid_qty": 5.0,
                           "ask": [r[2] for r in quotes], "ask_qty": 5.0})
        F = qt.leg_fates(g, P, Qd).assign(pre_px=prints[0][1], quotes_sorted=True)
        for c in ("bid_s", "ask_s", "print_inside_own_quote"):
            if c not in F:
                F[c] = np.nan
        return [bool(x.iloc[0]) for x in qt.one_story(F)]
    later = [(0.5, 99.5, 1.0, True), (800, 99.5, 1.0, True)]                          # prints after s, so that the leg is simulated at all
    moved = fates([(-0.7, 99.0, 1.0, True)] + later, [(-2, 99.0, 100.0), (-0.3, 99.5, 100.0)])
    assert moved == [True, False, True]                                               # inside its own quote, outside the quote at s: PASSES as amended
    still = fates([(-0.7, 99.0, 1.0, True)] + later, [(-2, 99.0, 100.0)])
    assert still == [True, True, True]
    apart = fates([(-0.7, 98.0, 1.0, True)] + later, [(-2, 99.0, 100.0), (-0.3, 98.0, 99.0)])
    assert apart == [False, True, False]                                              # outside the quote of its own instant: fails, whatever the quote at s says
    assert fates([(-0.7, 99.0, 1.0, True)] + later, [(-400, 99.0, 100.0), (36, 99.0, 100.0)])[2] is False      # no quote within five minutes: fails


def test_the_blended_book_by_hand_and_the_positions_rule():
    f, oe, ox = _fills(n_days=2, names=("AUSDT",))
    f = f.assign(entry_px=[100.0, 100.0], exit_px=[98.0, 98.0])
    L = pd.DataFrame({"id": [0, 0, 1, 1], "leg": ["e", "x", "e", "x"], "q_sim": [True, True, True, False], "q": [True, True, False, False], "q_share": [1.0, 1.0, 0.4, np.nan],
                      "q_P": [100.1, 97.9, 100.1, np.nan], "q_cross_px": [99.9, 98.1, 99.9, np.nan]})
    b = qt.blended(f, L, oe, ox)
    r0 = 97.9 / 100.1                                                                 # both legs filled at their resting prices, the maker's fee twice, no other cost
    assert b["gross_bps"].iloc[0] == pytest.approx(-(r0 - 1) * 1e4) and b["fee_bps"].iloc[0] == pytest.approx(2 + 2 * r0) and b["other_cost_bps"].iloc[0] == 0.0
    pe1 = 0.4 * 100.1 + 0.6 * 99.9                                                    # the entry: 40 % at the resting price, the remainder crosses; the exit: R115's own taker leg
    r1 = 98.0 / pe1
    assert b["entry_px"].iloc[1] == pytest.approx(pe1) and b["exit_px"].iloc[1] == 98.0 and b["gross_bps"].iloc[1] == pytest.approx(-(r1 - 1) * 1e4)
    assert b["fee_bps"].iloc[1] == pytest.approx(0.4 * 2 + 0.6 * 5 + 5 * r1) and b["other_cost_bps"].iloc[1] == pytest.approx(0.6 * 3.0 + 4.0 * r1)
    assert b["fill_e"].tolist() == [True, False] and b["fill_x"].tolist() == [True, False] and b["share_e"].tolist() == [1.0, 0.4]
    assert b["hedged_net_bps"].iloc[1] == pytest.approx(b["gross_bps"].iloc[1] - b["fee_bps"].iloc[1] - b["other_cost_bps"].iloc[1] + f["funding_bps"].iloc[1] + f["mkt_bps"].iloc[1])
    none = qt.blended(f, L.assign(q_sim=False), oe, ox)                               # nothing simulated: R115's own numbers
    assert none["net_bps"].to_numpy() == pytest.approx(ab.reprice(f, f["entry_px"].to_numpy(), f["exit_px"].to_numpy(), np.full(2, 5.0), np.full(2, 5.0), oe, ox)["net_bps"].to_numpy())
    # the positions' rule: both legs' days inside the name's folder
    g, _, _ = _fills(n_days=4)
    listing = pd.DataFrame({"symbol": ["AUSDT", "BUSDT"], "first": ["2023-06-01", "2023-06-02"], "last": ["2023-06-03", "2023-06-05"]})
    p = qt.positions(g, listing)
    assert sorted(zip(p["symbol"], p["t"].dt.day)) == [("AUSDT", 1), ("AUSDT", 2), ("BUSDT", 2), ("BUSDT", 3), ("BUSDT", 4)]     # A's exit of the 3rd is the 4th: outside; C has no folder
    assert qt.counts(p, qt.legs_of(p)) == {"positions": 5, "names": 2, "entry_days": 4, "leg_name_days": 7}


def test_the_three_words():
    assert qt.verdict(5.0, 2.0, 1.0, 1.0) == "RESTING PAYS" and qt.verdict(4.9, 1.0, 1.0, 1.0) == "UNDECIDED" and qt.verdict(6.0, 3.1, 1.0, 1.0) == "UNDECIDED"
    assert qt.verdict(6.0, 1.0, -0.1, 9.0) == "UNDECIDED" and qt.verdict(0.0, 1.0, 1.0, 1.0) == "RESTING DOES NOT PAY" and qt.verdict(-3.0, 9.0, 1.0, -1.0) == "RESTING DOES NOT PAY"
    assert qt.verdict(np.nan, 1.0, 1.0, 1.0) == "NOT READ" and qt.verdict(6.0, 1.0, np.nan, 1.0) == "UNDECIDED"


def _plant_files(f, root, seed=8):
    """Per leg name-day: the day's prints (00:00 → 00:25), the quote rows, and the three stored files as `fetch` writes them."""
    rng = np.random.default_rng(seed)
    L = qt.legs_of(f)
    for (sym, day), g in L.groupby(["symbol", "day"], sort=True):
        d_ns, base = pd.Timestamp(day).value, float(g["bar_px"].iloc[0])
        tq = np.sort(rng.integers(3 * 60_000, 21 * 60_000, 600)) + d_ns // 10**6
        mid = base + np.cumsum(rng.choice([-1, 0, 1], 600, p=[0.004, 0.992, 0.004])) * 0.01       # a quote that seldom moves: the last print before s is inside it
        quotes = pd.DataFrame({"update_id": np.arange(600), "bid": np.round(mid - 0.01, 2), "bid_qty": rng.integers(1, 9, 600) * 30.0, "ask": np.round(mid + 0.01, 2),
                               "ask_qty": rng.integers(1, 9, 600) * 30.0, "t_ms": tq, "carry": False})
        quotes = quotes[(quotes["t_ms"] >= d_ns // 10**6 + qt.WIN0_MS - 30_000) & (quotes["t_ms"] < d_ns // 10**6 + qt.WIN1_MS)].reset_index(drop=True)
        t = np.sort(rng.integers(0, 25 * 60 * 10**9, 500)).astype("int64") + d_ns
        k = np.clip(np.searchsorted(tq * 10**6, t, "right") - 1, 0, 599)
        sell = rng.random(500) < 0.5
        px = np.where(sell, np.round(mid - 0.01, 2)[k], np.round(mid + 0.01, 2)[k])
        qty = rng.integers(1, 9, 500) * 25.0
        fates = ab.tape_day(t, px, qty, sell, g).assign(sha256="a" * 64, sha256_quotes="b" * 64, quote_rows_read=600, quotes_sorted=True)
        P = qt.paths(str(sym), day, root)
        P["fates"].parent.mkdir(parents=True, exist_ok=True)
        fates.to_parquet(P["fates"], index=False), qt.prints_window(t, px, qty, sell, day).to_parquet(P["prints"], index=False), quotes.to_parquet(P["quotes"], index=False)
    return L


def test_the_whole_read_on_a_planted_world_voids_before_the_ledger_and_then_reads_once(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    f, oe, ox = _fills()
    plan, reads = tmp_path / "PLAN.md", tmp_path / "bt" / "reads.csv"
    monkeypatch.setattr(bt, "PLAN", plan), monkeypatch.setattr(bt, "READS", reads)
    for k, v in (("FILLS", tmp_path / "fills.parquet"), ("LISTING", tmp_path / "listing.csv"), ("OUT", tmp_path / "out"), ("DATA", tmp_path / "quotes")):
        monkeypatch.setattr(qt, k, v)
    f.to_parquet(qt.FILLS, index=False)
    pd.DataFrame({"symbol": ["AUSDT", "BUSDT", "CUSDT"], "first": ["2023-05-16"] * 3, "last": ["2024-03-30"] * 3}).to_csv(qt.LISTING, index=False)
    costs = lambda g: (np.full(len(g), 3.0), np.full(len(g), 4.0))                    # noqa: E731
    plan.write_text("### R117 — DRAFT 2026-12-11, NOT REGISTERED\n")
    monkeypatch.delenv("FT2_COMMIT", raising=False)
    with pytest.raises(SystemExit, match="DRAFT"):
        qt.read(costs, expect=False)
    plan.write_text("### R117 — REGISTERED 2026-12-11 12:35 UTC\n")
    with pytest.raises(SystemExit, match="FT2_COMMIT"):
        qt.read(costs, expect=False)
    monkeypatch.setenv("FT2_COMMIT", "abc1234")
    L = _plant_files(f, qt.DATA)
    nd = L.drop_duplicates(["symbol", "day"])
    assert len(nd) == 41 * 3
    hidden = [qt.paths(s, d)["quotes"] for s, d in nd[["symbol", "day"]].head(4).itertuples(index=False)]       # four of 123 name-days without a quote file: under 98 %
    for p in hidden:
        p.rename(p.with_suffix(".hidden"))
    with pytest.raises(SystemExit):
        qt.read(costs, expect=False)
    v = json.loads((qt.OUT / "validity.json").read_text())
    assert v["status"] == "FAIL" and v["files_share"] == pytest.approx(119 / 123) and len(v["name_days_without"]) == 4 and not reads.exists() and not (qt.OUT / "gate.json").exists()
    for p in hidden[:2]:                                                               # two stay absent: 121 of 123 ≥ 98 %, their legs are the taker's
        p.with_suffix(".hidden").rename(p)
    capsys.readouterr()
    g = qt.read(costs, expect=False)
    said = capsys.readouterr().out
    assert said.index("validity PASS") < said.index("the ledger row (R117") < said.index("Validity PASS. **D =")
    led = pd.read_csv(reads)
    assert led["registration"].tolist() == ["R117"] and led["fold"].iloc[0] == qt.FOLD
    T, Lg = pd.read_parquet(qt.OUT / "positions.parquet"), pd.read_parquet(qt.OUT / "legs.parquet")
    assert g["verdict"] in qt.WORDS and g["trades"] == len(f) == len(T) and g["mean"] == pytest.approx(T["d_q"].mean()) and g["se"] > 0 and g["validity"]["arithmetic_max_abs_diff"] <= 1e-9
    assert g["first_half"] == pytest.approx(T["d_q"].mean()) and np.isnan(g["last_half"])                         # every planted position is before 2024-01-01
    assert g["validity"]["taker_legs_by_reason"] == {"no file": int((Lg["why_taker"] == "no file").sum())} and (Lg["why_taker"] == "no file").sum() >= 2
    assert g["validity"]["reported_only"]["last_print_inside_the_quote_of_its_own_instant_share"] == 1.0 and g["validity"]["reported_only"]["legs_with_a_stored_print_before_s"] > 200
    assert g["validity"]["one_story_share"] >= 0.95 and g["validity"]["last_print_inside_its_own_quote_share"] >= 0.95 and "last_print_inside_the_quote_at_s_share" in g["validity"]["reported_only"] and Lg["q_sim"].sum() == len(Lg) - (Lg["why_taker"] != "").sum() and 0 < Lg.loc[Lg["q_sim"], "q"].mean() < 1
    k = T["fill_e_q"] & T["fill_x_q"]                                                 # both legs filled in full: the maker's fee twice, no spread or impact
    assert k.any() and (T.loc[k, "other_q"] == 0).all() and T.loc[k, "fee_q"].between(3.5, 4.5).all()
    taker_only = T["id"].isin(Lg.loc[Lg["why_taker"] == "no file", "id"]) & ~T["id"].isin(Lg.loc[Lg["q_sim"], "id"])
    assert (T.loc[taker_only, "d_q"].abs() < 1e-9).all()                              # a position with no file on either leg is R115's own
    md = (qt.OUT / "read.md").read_text()
    assert all(h in md for h in ("## (a) d per rule", "## (b) d's parts", "## (c) the quoted half-spread", "## (d) what a recorder", "## (e) by year", "## (f) the level")) and "VOLUME-BEYOND" in md
    assert "VOID —" not in md, md[md.index("VOID —") - 200:md.index("VOID —") + 400]     # no described row fell over on the planted world
    with pytest.raises(SystemExit, match="once"):
        qt.read(costs, expect=False)
    assert len(pd.read_csv(reads)) == 1


def test_the_fetch_reduces_both_archives_and_resumes(tmp_path, monkeypatch):
    from ft2 import archive
    monkeypatch.chdir(tmp_path)
    f, _, _ = _fills(n_days=2, names=("AUSDT",))
    plan = tmp_path / "PLAN.md"
    plan.write_text("### R117 — REGISTERED 2026-12-11 12:35 UTC\n")
    monkeypatch.setattr(bt, "PLAN", plan), monkeypatch.setattr(bt, "READS", tmp_path / "reads.csv"), monkeypatch.setattr(archive, "ROOT", tmp_path / "raw")
    for k, v in (("FILLS", tmp_path / "fills.parquet"), ("LISTING", tmp_path / "listing.csv"), ("OUT", tmp_path / "out"), ("DATA", tmp_path / "quotes")):
        monkeypatch.setattr(qt, k, v)
    f.to_parquet(qt.FILLS, index=False)
    pd.DataFrame({"symbol": ["AUSDT"], "first": ["2023-05-16"], "last": ["2024-03-30"]}).to_csv(qt.LISTING, index=False)
    with pytest.raises(SystemExit, match="not the registration's"):                  # the files are held to the registration's md5
        qt.fetch(workers=1)
    monkeypatch.setattr(qt, "FILLS_MD5", qt._md5(qt.FILLS)), monkeypatch.setattr(qt, "LISTING_MD5", qt._md5(qt.LISTING))
    asked = []

    def fake(key, dest):                                                             # the archive: a day of prints, a day of quotes; 2023-06-03 has no quote file
        asked.append(key)
        day = pd.Timestamp(key.rsplit("-", 3)[-3] + "-" + key.rsplit("-", 3)[-2] + "-" + key.rsplit("-", 3)[-1][:2], tz=UTC)
        d0 = day.value // 10**6
        if "bookTicker" in key and day.day == 3:
            return "err"
        dest.parent.mkdir(parents=True, exist_ok=True)
        if "aggTrades" in key:
            rows = [(i, 100.0 + 0.01 * (i % 3), 5.0, i, i, d0 + i * 1_000, "true" if i % 2 else "false") for i in range(0, 1500)]
            body = "agg_trade_id,price,quantity,first_trade_id,last_trade_id,transact_time,is_buyer_maker\n" + "".join(",".join(str(x) for x in r) + "\n" for r in rows)
            with zipfile.ZipFile(dest, "w") as z:
                z.writestr("a.csv", body)
        else:
            _zip(dest, [(i, 99.99, 50.0, 100.02, 60.0, d0 + i * 500, d0 + i * 500) for i in range(0, 4000)])
        dest.with_suffix(".zip.ok").touch()
        return "ok"
    monkeypatch.setattr(archive, "_fetch", fake)
    out = qt.fetch(workers=1)
    assert out == {"ok": 2, "err_bookTicker": 1} and len(asked) == 6 and not list((tmp_path / "raw").rglob("*.zip"))[2:]       # the fetched zips are deleted (the one without its pair stays for the retry)
    P = qt.paths("AUSDT", pd.Timestamp("2023-06-01", tz=UTC))
    q, pr, fa = (pd.read_parquet(P[k]) for k in ("quotes", "prints", "fates"))
    d0 = pd.Timestamp("2023-06-01", tz=UTC).value // 10**6
    assert q["carry"].sum() == 1 and q["t_ms"].iloc[0] == d0 + qt.WIN0_MS - 500 and q["t_ms"].iloc[-1] == d0 + qt.WIN1_MS - 500 and len(q) == 1 + (qt.WIN1_MS - qt.WIN0_MS) // 500
    assert pr["t"].min() == (d0 + qt.WIN0_MS) * 10**6 and pr["t"].max() == (d0 + qt.WIN1_MS - 1000) * 10**6 and len(fa) == 1 and fa["sim"].all()
    assert len(fa["sha256"].iloc[0]) == 64 and fa["quotes_sorted"].all() and fa["quote_rows_read"].iloc[0] == 4000        # one chunk holds this small file (the head-only stop is the first test's)
    assert qt.fetch(workers=1) == {"skip": 2, "err_bookTicker": 1}                    # resumable: done name-days are skipped, the missing one is asked again
    F = qt.frames(lambda g: (np.full(len(g), 3.0), np.full(len(g), 4.0)), expect=False)
    assert F["validity"]["name_days_without"] == ["AUSDT 2023-06-03"] and F["L"]["q_sim"].sum() == 3 and (F["L"]["why_taker"] == "no file").sum() == 1
