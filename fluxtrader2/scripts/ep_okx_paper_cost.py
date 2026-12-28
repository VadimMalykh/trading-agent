"""Decision EP, "EP1 (a)" (PLAN P8; Vadim's "both", 2026-12-28 11:15 UTC): what the paper book's own positions of ONE weekend would have
cost through OKX's order books — COSTS ONLY, after the fact, beside the cost the recorder measured on this exchange.

What it asks OKX for: the history LISTING (module 4, the 400-level order book) and the listed files of the positions' names for the two
UTC days of the entry bar and the exit bar. What it never asks for or reads: an OKX bar, trade, funding rate, mark or index price — and
of the paper record only `marks.csv`'s symbol, side, t1, ta and this exchange's measured cost columns (no close, no return, no net).
No rule is chosen on these positions (the 12-24 handoff's Never list): this is a second cost column for the January size decision.

Fixed in this file BEFORE it runs on any OKX file of a weekend from 2026-12-26 (committed first):
  licence     it refuses unless PLAN carries the set-aside sentence of his word ("R108's sentence is set aside for OKX's order-book
              COSTS of the paper book's own positions"); it refuses a Saturday before 2026-12-26 (R127's cells are SPENT).
  positions   `output/wkpaper/<saturday>/marks.csv`, side ≠ 0; the OKX contract by `ft2/r126_okx_names_20261225.csv`.
  the cut     00:00 UTC of the day after the exit bar's day, handed to `okxwk`'s functions as their `end`: no line at or after it is
              read (`past_end` printed). It refuses before that instant. A file not yet listed → "NOT YET LISTED", nothing scanned.
  a leg       `okxwk.scan_all` / `leg_table` as they are: the book rebuilt at the bar's open + 30 s × 0 … 9, the median walked cost
              against the mid (half-spread inside) over the states where the walk completes; fewer than 5 states = no row; more than
              half the states short of the order = no market (`okxwk._side_cost`).
  round trip  a BUY: the asks in the entry bar + the bids in the exit bar; a SELL: the bids, then the asks. Sizes 10,000 / 25,000 /
              50,000 USDT. Beside it this exchange's `cost_e_N + cost_x_N` from the same marks (the recorder's walk, same definition).
  after       the raw files are deleted (their names, listed sizes and byte counts stay in the .json beside each; states are cached).

  PYTHONPATH=. python scripts/ep_okx_paper_cost.py 2026-12-26      (work VM — okx.com does not resolve from the laptop; copy the
                                                                    weekend's marks.csv under output/wkpaper/<yyyymmdd>/ first)
  PYTHONPATH=. python scripts/ep_okx_paper_cost.py --selftest
"""
from __future__ import annotations

import json
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ft2 import okxwk as o, tradfi as tf, wkpaper as W  # noqa: E402

LICENCE = "R108's sentence is set aside for OKX's order-book COSTS of the paper book's own positions"
FIRST = date(2026, 12, 26)                                 # the paper book's first weekend; everything before it is R126's / R127's
RAW = Path("data/raw/external/okx_wkpaper")                # a root of its own
SIZES = W.SIZES


def positions(marks: pd.DataFrame, nm: pd.DataFrame) -> pd.DataFrame:
    """The weekend's positions with their OKX contract and the reopening the two bars hang on — nothing of a price is carried."""
    cols = ["symbol", "saturday", "side", "t1", "ta"] + [f"cost_{b}_{n}" for n in SIZES for b in ("e", "x")]
    p = marks.loc[marks.side != 0, cols].copy()
    p["t1"], p["ta"] = pd.to_datetime(p.t1, utc=True), pd.to_datetime(p.ta, utc=True)
    p["reopen"] = p.t1 + tf.LEAD
    assert (p.ta == p.reopen + tf.EXIT_A).all(), "the marks' exit bar is not the reopening + 1 h"
    m = dict(zip(nm.binance, nm.symbol))
    assert p.symbol.isin(m).all(), f"no OKX contract for {sorted(set(p.symbol) - set(m))}"
    p["binance"], p["symbol"] = p.symbol, p.symbol.map(m)
    return p.reset_index(drop=True)


def cost_rows(p: pd.DataFrame, legs: pd.DataFrame, scans: list[dict] | None = None) -> pd.DataFrame:
    """One row a position: OKX's round trip on its own side per size (NaN where a leg has no row or no market), this exchange's beside."""
    L = legs.set_index(["symbol", "bar"])
    S = {(r["symbol"], r["day"]): r for r in (scans or [])}
    rows = []
    for r in p.itertuples():
        e, a = L.loc[(r.symbol, "e")], L.loc[(r.symbol, "a")]
        first, second = ("buy", "sell") if r.side > 0 else ("sell", "buy")
        row = {"binance": r.binance, "okx": r.symbol, "side": int(r.side), "n_e": int(e.n_states), "n_a": int(a.n_states),
               "okx_half_e": e.half, "okx_half_a": a.half}
        for n in SIZES:
            ce, nme = o._side_cost(np.array([e.n_states]), np.array([e[f"{first}_{n}"]]), np.array([e[f"{first}_{n}_short"]]))
            ca, nma = o._side_cost(np.array([a.n_states]), np.array([a[f"{second}_{n}"]]), np.array([a[f"{second}_{n}_short"]]))
            row[f"okx_{n}"] = float(ce[0] + ca[0])
            row[f"no_market_{n}"] = bool(nme[0] or nma[0])
            row[f"binance_{n}"] = float(getattr(r, f"cost_e_{n}") + getattr(r, f"cost_x_{n}"))
        for b, t in (("e", r.t1), ("a", r.ta)):
            sc = S.get((r.symbol, str(t.date())))
            row[f"one_sided_{b}"] = None if sc is None else f"{sc.get('one_sided')}/{sc.get('snapshots')}"
        rows.append(row)
    return pd.DataFrame(rows)


def summary(c: pd.DataFrame) -> dict:
    out = {"positions": int(len(c))}
    for n in SIZES:
        ok = c[np.isfinite(c[f"okx_{n}"])]
        out[str(n)] = {"okx_valued": int(len(ok)), "no_market": int(c[f"no_market_{n}"].sum()),
                       "okx_mean": round(float(ok[f"okx_{n}"].mean()), 2) if len(ok) else None, "okx_median": round(float(ok[f"okx_{n}"].median()), 2) if len(ok) else None,
                       "binance_mean_same_positions": round(float(ok[f"binance_{n}"].mean()), 2) if len(ok) else None,
                       "binance_mean_all": round(float(c[f"binance_{n}"].mean()), 2)}
    return out


def selftest() -> None:
    nm = pd.DataFrame({"symbol": ["AAA-USDT-SWAP", "BBB-USDT-SWAP", "CCC-USDT-SWAP"], "binance": ["AAAUSDT", "BBBUSDT", "CCCUSDT"]})
    t1, ta = "2026-12-27 23:00:00+00:00", "2026-12-28 02:00:00+00:00"
    marks = pd.DataFrame({"symbol": ["AAAUSDT", "BBBUSDT", "CCCUSDT"], "saturday": ["2026-12-26"] * 3, "side": [1, -1, 0], "t1": [t1] * 3, "ta": [ta] * 3,
                          **{f"cost_{b}_{n}": [1.0, 2.0, np.nan] for n in SIZES for b in ("e", "x")}})
    p = positions(marks, nm)
    assert list(p.symbol) == ["AAA-USDT-SWAP", "BBB-USDT-SWAP"] and (p.reopen == pd.Timestamp("2026-12-28 01:00", tz="UTC")).all()
    plan = p[["symbol", "saturday", "reopen"]]
    cut = pd.Timestamp("2026-12-29", tz="UTC")
    bd = o.bar_days(plan, cut)
    assert sorted(bd.t.astype(str).unique()) == [t1, ta] and sorted(map(str, bd.day.unique())) == ["2026-12-27", "2026-12-28"]
    legs = pd.DataFrame([{"symbol": s, "bar": b, "n_states": 10, "half": 1.0,
                          **{f"{side}_{n}": v + (n / 10_000) for n in SIZES for side, v in (("buy", bv), ("sell", sv))},
                          **{f"{side}_{n}_short": 0 for n in SIZES for side in ("buy", "sell")}}
                         for s, b, bv, sv in (("AAA-USDT-SWAP", "e", 3.0, 30.0), ("AAA-USDT-SWAP", "a", 50.0, 5.0), ("BBB-USDT-SWAP", "e", 70.0, 7.0), ("BBB-USDT-SWAP", "a", 9.0, 90.0))])
    legs.loc[(legs.symbol == "BBB-USDT-SWAP") & (legs.bar == "a"), "buy_50000_short"] = 6          # the short's exit runs out of book at 50,000
    c = cost_rows(p, legs)
    assert abs(c.okx_10000[0] - (3.0 + 1 + 5.0 + 1)) < 1e-9 and abs(c.okx_10000[1] - (7.0 + 1 + 9.0 + 1)) < 1e-9          # the long: buy then sell; the short: sell then buy
    assert np.isnan(c.okx_50000[1]) and bool(c.no_market_50000[1]) and not bool(c.no_market_50000[0])
    assert c.binance_25000[0] == 2.0 and c.binance_25000[1] == 4.0
    s = summary(c)
    assert s["50000"]["okx_valued"] == 1 and s["50000"]["no_market"] == 1 and s["10000"]["binance_mean_all"] == 3.0
    try:
        main_checks(date(2026, 12, 19), plan_text=LICENCE)
        raise AssertionError("a spent weekend was not refused")
    except SystemExit as e:
        assert "SPENT" in str(e)
    try:
        main_checks(date(2026, 12, 26), plan_text="nothing")
        raise AssertionError("ran without the licence sentence")
    except SystemExit as e:
        assert "licence" in str(e)
    print("selftest: PASS")


def main_checks(sat: date, plan_text: str | None = None) -> None:
    text = o.PLAN_MD.read_text() if plan_text is None else plan_text
    if LICENCE not in text:
        raise SystemExit("EP1: the licence sentence of his word is not in PLAN — nothing is asked of OKX")
    if sat < FIRST:
        raise SystemExit(f"EP1: {sat} is before {FIRST} — R126's and R127's cells are SPENT, never re-priced")


def main() -> None:
    if "--selftest" in sys.argv:
        return selftest()
    sat = date.fromisoformat(sys.argv[1])
    main_checks(sat)
    tag = f"{sat:%Y%m%d}"
    folder = W.OUT / tag
    p = positions(pd.read_csv(folder / "marks.csv"), o.names())
    cut = pd.Timestamp(p.ta.max().date(), tz="UTC") + pd.Timedelta(days=1)
    now = pd.Timestamp.now(tz="UTC")
    if now < cut:
        raise SystemExit(f"EP1: the exit bar's day is not over (the cut {cut}, now {now:%Y-%m-%d %H:%M})")
    plan = p[["symbol", "saturday", "reopen"]]
    root = RAW / tag
    print(f"EP1 OKX cost [{sat}]: {len(p)} positions ({int((p.side > 0).sum())} bought, {int((p.side < 0).sum())} sold), bars {p.t1.iloc[0]:%m-%d %H:%M} and {p.ta.iloc[0]:%m-%d %H:%M} UTC, the cut {cut:%Y-%m-%d}", flush=True)
    f = o.fetch_books(plan, root=root, end=cut)
    print("files:", {k: v for k, v in f.items() if k != "errors"}, f["errors"][:3], flush=True)
    if f["unlisted"] or f["errors"]:
        raise SystemExit("EP1: NOT YET LISTED (or a file failed) — nothing scanned; run again when OKX lists both days")
    scans = o.scan_all(plan, root=root, end=cut)
    legs = o.leg_table(plan, scans, end=cut)
    c = cost_rows(p, legs, scans)
    s = {"saturday": str(sat), "run_utc": f"{now:%Y-%m-%d %H:%M}", "cut": str(cut), "files": {k: v for k, v in f.items() if k != "errors"},
         "lines": int(sum(r["lines"] for r in scans)), "past_end": int(sum(r["past_end"] for r in scans)), "broken": [r["symbol"] for r in scans if r.get("broken")],
         "summary": summary(c)}
    c.to_csv(folder / "okx_cost.csv", index=False)
    (folder / "okx_cost.json").write_text(json.dumps(s, indent=1))
    pd.set_option("display.width", 250)
    print(c.round(2).to_string(index=False))
    print(json.dumps(s["summary"], indent=1))
    freed = 0
    for g in (root / "books").glob("*/*.tar.gz"):                  # the raw files go; the .json beside each keeps name, listed size, bytes
        freed += g.stat().st_size
        g.unlink()
    print(f"raw files deleted: {freed / 2**20:,.0f} MB; states cached under {root}/states; written {folder}/okx_cost.csv, okx_cost.json")


if __name__ == "__main__":
    main()
