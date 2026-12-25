"""R127 (docs/PLAN.md §8, REGISTERED 2026-12-25 18:29 UTC): R126's rule and pricing, not a token changed, on OKX's own prices of the same
29 US stock perpetuals on the 14 weekends R124 already read on this exchange (Saturdays 2026-09-19 … 2026-12-19). An EXPLORATION of a
second venue for size: its own registration, NO ledger row, NOT a confirmation of R109, R124 or R110.

  ft2 okxf6 fetch   the names' 5m bars 2026-09-15 … 2026-12-21, funding and the order-book files of every planned cell's two bars
                    → data/raw/external/okx_wk_f6/
  ft2 okxf6 check   validity (4), label-free: counts and walked costs only — no return, no label, no mean of a move
  ft2 okxf6 read    ONCE → output/okxwk_f6/ (refuses a draft, a second run, a missing or failed check)

Everything that prices is `okxwk`'s (R126's), called as it is: the bars' loader, the book-state scan, the leg table, `attach_costs`,
`with_funding`, `fund_holes`, `book126`, `stats126`, `cost_tables`, validity (1) and (2). What this module adds, written AFTER the
registration's commit (c7397cc) and BEFORE any bar, book line or funding rate of OKX from 2026-09-15 was fetched:

  - The cut: 2026-12-22 00:00 UTC (R124's own). It is handed to every `okxwk` function that asserts or counts against a cut (`end`);
    R126's own default is untouched. No request names a time at or after it; a bar, funding row or book line at or after it is
    counted and the count must be 0.
  - The plan: `okxwk.not_premarket(tradfi.f6_plan(names, 2026-09-15, 2026-12-22))` — 406 rows, 29 names, 14 weekends, asserted (the
    listing of 2026-12-25 counted the same and found all 812 name-day book files).
  - The bars: the new ones (open ≥ 2026-09-15) are fetched to this block's root; R126's held bars (open < 2026-09-15, its root) are
    read beside them — the betas of the first weekends reach back twenty New York weekdays. A bar of R126's root at or after
    2026-09-15, or one of this root before it, is an assertion.
  - Funding: the names' monthly files 2026-09, 10 and 11 (a monthly file is a UTC+8 month: November's ends 2026-11-30 08:00 UTC) and
    the all-names daily files 2026-12-01 … 12-21 (a daily file holds the stamps D−1 16:00, D 00:00 and D 08:00 UTC: the file of
    12-21 ends 12-21 08:00, after the last exit bar's close at 02:05; the file of 12-22 is never asked for). A daily file with a
    stamp at or after the cut is not written (held back) and the fetch fails.
  - The bar (the registered heading: AS DRAFTED): CARRIES OVER TO OKX = the gross mean of all the rule's positions > 0 with its
    weekend t ≥ 2.0 and its shuffle p ≤ 0.05, AND M (the net of all at 10,000 of the positions with a market) > 0, AND no more than
    a tenth of the positions without a market. M's own t and p are printed and gate nothing. `stats126` computes every number;
    its own `verdict` key is R126's bar and is DROPPED here — this block's word is `verdict127`.
  - Validity (6): at least 12 weekends with a book.
  - Described: the rows of the registration's Described line; "beside this exchange" reads R124's saved cells
    (`output/tradfi/r124/cells.parquet`), "beside R126" its `read.json` — a row that cannot be computed says FAILED and the rest stand.
"""
from __future__ import annotations

import json
import hashlib
import os
import time
import urllib.error
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from . import okxwk as o
from . import tradfi as tf

REG = "R127"
HEAD = f"### {REG} — REGISTERED"
START = tf.END                                                     # 2026-09-15 00:00 UTC: the first bar of this block
CUT = pd.Timestamp("2026-12-22", tz="UTC")                         # nothing at or after it is asked for or read
RAW = Path("data/raw/external/okx_wk_f6")
OUT = Path("output/okxwk_f6")
PLAN127 = {"names": 29, "cells": 406, "weekends": 14}
T127, P127, MIN_WEEKENDS = 2.0, 0.05, 12
MONTHS = ("2026-09", "2026-10", "2026-11")
DEC = (date(2026, 12, 1), date(2026, 12, 21))
R124_CELLS = tf.R124 / "cells.parquet"


def _reg() -> str:
    commit = os.environ.get("FT2_COMMIT", "")
    if not commit:
        raise SystemExit(f"{REG}: FT2_COMMIT is not set — launch from a clean tree with the commit's id (validity (0))")
    if (OUT / "read.json").exists():
        raise SystemExit(f"{REG} is READ — {OUT / 'read.json'} exists; it is read once")
    if HEAD not in o.PLAN_MD.read_text(encoding="utf-8"):
        raise SystemExit(f"{REG}: {o.PLAN_MD} carries no '{HEAD}' heading — a draft is not coded against, fetched for or read")
    return commit


def plan_of(nm: pd.DataFrame, frozen: bool = True) -> pd.DataFrame:
    """R124's 14 closures for OKX's 29 contracts: begin at or after 2026-09-15, the exit bar closed before 2026-12-22."""
    p = o.not_premarket(tf.f6_plan(nm, start=START, end=CUT)).sort_values(["saturday", "symbol"]).reset_index(drop=True)
    got = o._count(p)
    if frozen and got != PLAN127:
        raise SystemExit(f"{REG} VOID: the plan is {got}, registered {PLAN127}")
    return p


# ---------------------------------------------------------------------------------------------------------------- the fetch
def fetch_funding(nm: pd.DataFrame, root: Path | None = None, get=None) -> dict:
    """The names' monthly files 2026-09 … 11 and the all-names daily files 2026-12-01 … 12-21. A file with a stamp at or after the cut
    is not written."""
    root = RAW if root is None else root
    get = o._get if get is None else get
    d = root / "funding"
    d.mkdir(parents=True, exist_ok=True)
    tot = {"ok": 0, "skip": 0, "none": [], "err": [], "held_back": []}
    jobs = [(f"{r.symbol}-fundingrates-{m}.zip", f"{o.STATIC}/monthly/{m.replace('-', '')}/{r.symbol}-fundingrates-{m}.zip") for r in nm.itertuples() for m in MONTHS]
    jobs += [(f"allswap-fundingrates-{day}.zip", f"{o.STATIC}/daily/{day:%Y%m%d}/allswap-fundingrates-{day}.zip") for day in pd.date_range(DEC[0], DEC[1]).date]
    for name, url in jobs:
        f = d / name
        if f.exists():
            tot["skip"] += 1
            continue
        try:
            b = get(url)
            rows = o._fund_rows(b)
        except urllib.error.HTTPError as e:
            (tot["none"] if e.code == 404 else tot["err"]).append(name)
            continue
        except Exception as e:                                     # noqa: BLE001
            tot["err"].append(f"{name}: {e!r}"[:160])
            continue
        if rows.ts.max() >= CUT:
            tot["held_back"].append(name)
            continue
        f.write_bytes(b)
        tot["ok"] += 1
        time.sleep(0.05)
    return tot


def fetch() -> None:
    """Validity (2) first, then the bars from 2026-09-15 to the cut, the funding files, the books."""
    commit = _reg()
    nm = o.names()
    plan = plan_of(nm)
    OUT.mkdir(parents=True, exist_ok=True)
    rules = o.rules_check(root=RAW)
    from concurrent.futures import ThreadPoolExecutor

    def one(r):
        try:
            out = o.fetch_bars(r.symbol, START, root=RAW, end=CUT)
        except Exception as e:                                     # noqa: BLE001
            out = {"err": repr(e)[:200]}
        print(f"bars {r.symbol:18s} {out}", flush=True)
        return r.symbol, out

    with ThreadPoolExecutor(4) as ex:
        bars = dict(ex.map(one, list(nm.itertuples())))
    fund = fetch_funding(nm)
    print("funding", {k: (v if isinstance(v, int) else len(v)) for k, v in fund.items()}, fund["none"][:8], fund["err"][:5], fund["held_back"], flush=True)
    books = o.fetch_books(plan, root=RAW, end=CUT)
    print("books", {k: v for k, v in books.items() if k not in ("errors", "unlisted")}, "unlisted", books["unlisted"][:10], "errors", books["errors"][:5], flush=True)
    rep = {"registration": REG, "fetched_at": pd.Timestamp.now(tz="UTC").isoformat(timespec="seconds"), "commit": commit, "plan": PLAN127, "validity_2": rules, "bars": bars, "funding": fund, "books": books}
    (OUT / "fetch.json").write_text(json.dumps(rep, indent=1, default=str))
    if any("err" in v for v in bars.values()) or fund["err"] or fund["none"] or fund["held_back"] or books["err"] or books["unlisted"]:
        raise SystemExit(2)


# ---------------------------------------------------------------------------------------------------------------- the frames
def _frames(nm: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, int]:
    """R126's held bars (before 2026-09-15) and this block's (from it), one frame; this block's funding rows; the funding rows at or
    after the cut (validity (3))."""
    sym = list(nm.symbol)
    old, new = o.load_bars(sym, root=o.RAW, end=CUT), o.load_bars(sym, root=RAW, end=CUT)
    assert old.empty or old.open_time.max() < START, "a bar of R126's root at or after 2026-09-15"
    assert new.empty or new.open_time.min() >= START, "a bar of this block's root before 2026-09-15"
    perp = pd.concat([old, new], ignore_index=True).sort_values(["symbol", "open_time"]).reset_index(drop=True)
    fund, past = o.load_funding(sym, root=RAW, end=CUT)
    return perp, fund, past


def priced(plan: pd.DataFrame, perp: pd.DataFrame, fund: pd.DataFrame, legs: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """`okxwk.priced`, statement for statement, the beta calendar reaching to this block's cut."""
    c, vol = o.cells_of(plan, perp, end=CUT)
    if c.empty:
        return c, vol
    c = o.attach_costs(o.with_funding(c, fund), legs)
    c["side"] = tf.sides(c.x.to_numpy(), c.saturday.to_numpy())
    c["fund_hole"] = o.fund_holes(c, fund)
    return c, vol


def _scans(plan: pd.DataFrame) -> tuple[list[dict], pd.DataFrame]:
    scans = o.scan_all(plan, root=RAW, end=CUT)
    return scans, o.leg_table(plan, scans, end=CUT)


# ---------------------------------------------------------------------------------------------------------------- the check
def check() -> None:
    """Validity (4), label-free — read by a person before the read. Counts, stamps and walked costs only."""
    import tempfile
    commit = _reg()
    nm = o.names()
    plan = plan_of(nm)
    fetch_rep = json.loads((OUT / "fetch.json").read_text()) if (OUT / "fetch.json").exists() else None
    perp, fund, fund_past = _frames(nm)
    last = perp.groupby("symbol").open_time.agg(["min", "max", "size"])
    new = perp[perp.open_time >= START]
    with tempfile.TemporaryDirectory() as td:
        st = o.selftest_states(Path(td))
    scans, legs = _scans(plan)
    c, vol = priced(plan, perp, fund, legs)
    cnt = o._counts(c)
    pos = c[c.side != 0]
    Qv = {k: g.set_index("open_time").quote_volume for k, g in perp.groupby("symbol")}
    entry_usd = np.array([float(Qv[r.symbol].get(r.t1, 0.0)) for r in pos.itertuples()])
    bd = o.bar_days(plan, CUT)
    one = sorted(f"{r['symbol']} {r['day']} ({r['one_sided']} of {r['snapshots']})" for r in scans if r["snapshots"] and r["one_sided"] > r["snapshots"] / 2)
    fstep = {}
    for _, g in fund.groupby("symbol"):
        d = g.ts.diff().dropna().dt.total_seconds() / 3600
        for v, m in d.round(2).value_counts().items():
            fstep[str(v)] = fstep.get(str(v), 0) + int(m)
    seam = perp.groupby("symbol").open_time.apply(lambda t: bool((t == START - o.BAR).any() and (t == START).any()))
    rep = {"registration": REG, "checked_at": pd.Timestamp.now(tz="UTC").isoformat(timespec="seconds"), "commit": commit, "plan": PLAN127, "cut": str(CUT),
           "fetch": None if fetch_rep is None else {"at": fetch_rep["fetched_at"], "commit": fetch_rep["commit"], "validity_2": {k: v for k, v in fetch_rep["validity_2"].items() if k != "diff"},
                                                    "bars_with_an_error": [k for k, v in fetch_rep["bars"].items() if "err" in v], "funding": fetch_rep["funding"], "books": fetch_rep["books"]},
           "planted_file_rebuilt": st,
           "bars": {"names": int(perp.symbol.nunique()), "rows": int(len(perp)), "rows_from_2026-09-15": int(len(new)), "first": str(perp.open_time.min()), "last": str(perp.open_time.max()),
                    "names_whose_last_bar_is_before_2026-12-21": sorted(last.index[last["max"] < CUT - pd.Timedelta(days=1)]),
                    "names_without_both_bars_at_the_seam (2026-09-14 23:55 and 09-15 00:00)": sorted(seam.index[~seam]),
                    "bars_with_volume_0_share_from_2026-09-15": round(float((new.volume <= 0).mean()), 4) if len(new) else None},
           "validity_3_the_cut": {"bars_at_or_after_2026-12-22": int((perp.open_time >= CUT).sum()), "funding_rows_at_or_after": fund_past,
                                  "book_lines_at_or_after": int(sum(r["past_end"] for r in scans)), "book_files_of_a_day_at_or_after": int((pd.to_datetime(bd.day) >= CUT.tz_localize(None)).sum())},
           "book_files": {"name_days": len(scans), "missing": sorted(f"{r['symbol']} {r['day']}" for r in scans if r.get("missing")), "broken": sorted(f"{r['symbol']} {r['day']}: {r['broken']}" for r in scans if r["broken"]),
                          "lines": int(sum(r["lines"] for r in scans)), "snapshots_a_file [min, median, max]": [int(np.min([r["snapshots"] for r in scans])), float(np.median([r["snapshots"] for r in scans])), int(np.max([r["snapshots"] for r in scans]))],
                          "crossed_or_empty_snapshots": int(sum(r["crossed_snapshots"] for r in scans))},
           "volume_line": vol, "entering": cnt, "plan_rows_that_do_not_enter_after_the_volume_line": int(vol["plan_rows"] - vol["dropped"] - cnt["cells"]),
           "positions_whose_entry_bar_traded_less_than_10000_usdt": {"count": int((entry_usd < tf.NOTIONAL).sum()), "share": round(float((entry_usd < tf.NOTIONAL).mean()), 4) if len(pos) else None,
                                                                     "entry_bar_usdt [median, 10 %]": [round(float(np.median(entry_usd)), 0), round(float(np.quantile(entry_usd, 0.1)), 0)] if len(pos) else None},
           "states_a_leg": {"legs": int(len(legs)), "with_10": int((legs.n_states == o.STATES).sum()), "with_5_to_9": int(((legs.n_states >= o.MIN_STATES) & (legs.n_states < o.STATES)).sum()),
                            "with_fewer_than_5": int((legs.n_states < o.MIN_STATES).sum()), "cells_without_a_cost_row": int(c.norow.sum()),
                            "POSITIONS_without_a_cost_row": sorted(f"{r.symbol} {r.saturday}" for r in pos[pos.norow].itertuples())},
           "one_sided_name_days (a side's dollars within 1 % under a tenth of the other's at more than half the day's snapshots)": one,
           "funding": {"rows": int(len(fund)), "names": int(fund.symbol.nunique()), "first": str(fund.ts.min()), "last": str(fund.ts.max()), "spacings_h": fstep,
                       "cells_with_a_hole": int(c.fund_hole.sum()), "POSITIONS_with_a_hole": sorted(f"{r.symbol} {r.saturday}" for r in pos[pos.fund_hole].itertuples()),
                       "settlements_inside_a_positions_hold": {str(k): int(v) for k, v in pd.Series([int(((fund.ts[fund.symbol == r.symbol] > r.t1 + o.BAR) & (fund.ts[fund.symbol == r.symbol] <= r.ta + o.BAR)).sum()) for r in pos.itertuples()]).value_counts().items()}},
           "walked_cost_bps": o.cost_tables(c, legs), "validity_6_weekends_with_a_book": cnt["weekends_with_a_book"]}
    rep["walked_cost_bps_by_weekend_positions_round_trip_at_10000 [median]"] = {str(k): round(float(np.nanmedian(np.where(g.side > 0, g[f"costL_{tf.NOTIONAL}"], g[f"costS_{tf.NOTIONAL}"]))), 1) for k, g in pos.groupby("saturday")}
    fr = fetch_rep or {"funding": {"err": [1]}, "books": {"err": 1}}
    rep["pass"] = bool(fetch_rep is not None and st["pass"] and not rep["fetch"]["bars_with_an_error"] and not fr["funding"]["err"] and not fr["funding"].get("none") and not fr["funding"].get("held_back")
                       and not fr["books"]["err"] and not fr["books"].get("unlisted") and not any(rep["validity_3_the_cut"].values()) and not rep["states_a_leg"]["POSITIONS_without_a_cost_row"]
                       and not rep["funding"]["POSITIONS_with_a_hole"] and cnt["weekends_with_a_book"] >= MIN_WEEKENDS)
    OUT.mkdir(parents=True, exist_ok=True)
    legs.to_parquet(OUT / "legs.parquet", index=False)
    rep["legs_md5"] = hashlib.md5((OUT / "legs.parquet").read_bytes()).hexdigest()
    (OUT / "check.json").write_text(json.dumps(rep, indent=1, default=str))
    print(json.dumps(rep, indent=1, default=str))
    print(f"\n{REG} check (no return read): {'PASS' if rep['pass'] else 'NOT PASSED — the read would void or not be read; nothing is spent'}", flush=True)


# ---------------------------------------------------------------------------------------------------------------- the bar and the described rows
def verdict127(s: dict) -> str:
    """R127's Bar line, as drafted: the gross gated, the net required positive, M's own t and p gating nothing."""
    if s["no_market_share"] > o.NO_MARKET_MAX:
        return "NOT TRADEABLE AS PRICED"
    gross = bool(s["M_gross"] > 0 and s["t_w_gross"] >= T127 and s["p_gross"] <= P127)
    if gross and s["M_net"] > 0:
        return "CARRIES OVER TO OKX"
    if gross:
        return "UNDER THE COST"
    return "NOT DETECTABLE"


def described(c: pd.DataFrame, nm: pd.DataFrame, order: list, s10: dict, costs: dict) -> dict:
    """No gate, none a candidate. Each row is tried on its own: one that fails says so and the rest stand."""
    from scipy.stats import spearmanr
    d = {}

    def put(key, fn):
        try:
            d[key] = fn()
        except Exception as e:                                     # noqa: BLE001
            d[key] = f"FAILED: {e!r}"[:300]

    sub = lambda m: c[m].reset_index(drop=True)                    # noqa: E731
    base = c.symbol.map(nm.set_index("symbol").base)
    for n in o.SIZES[1:]:
        put(f"at_{n}", lambda n=n: o._row(c, n))
    put("at_10000_again (the gate's own positions)", lambda: o._row(c))
    first = set(order[: (len(order) + 1) // 2])
    h = c.saturday.isin(first).to_numpy()
    put("first_half_of_the_weekends", lambda: o._row(sub(h)))
    put("second_half", lambda: o._row(sub(~h)))
    thin = base.isin(o.THIN).to_numpy()
    put("positions_on_the_six_thin_names", lambda: o._row(sub(thin)))
    put("positions_on_the_other_names", lambda: o._row(sub(~thin)))

    def beside():
        c124 = pd.read_parquet(R124_CELLS)
        b = c.assign(binance=c.symbol.map(nm.set_index("symbol").binance))
        j = b.merge(c124[["symbol", "saturday", "x", "hA", "side", "pe", "pa"]].rename(columns={"symbol": "binance", "x": "x_b", "hA": "hA_b", "side": "side_b", "pe": "pe_b", "pa": "pa_b"}), on=["binance", "saturday"], how="inner")
        on = j.side != 0
        same = on & (j.side == j.side_b)
        on124 = c124.side != 0
        out = {"cells_in_both_frames": int(len(j)), "okx_positions_in_both": int(on.sum()), "of_them_the_same_side_on_this_exchange": int(same.sum()),
               "of_them_the_opposite_side": int((on & (j.side == -j.side_b)).sum()), "this_exchange_positions_in_both": int((j.side_b != 0).sum()),
               "rank_corr_x_pooled": round(float(spearmanr(j.x, j.x_b).statistic), 4),
               "rank_corr_x_by_weekend_mean": round(float(np.mean([spearmanr(g.x, g.x_b).statistic for _, g in j.groupby("saturday") if len(g) >= tf.MIN_N])), 4),
               "okx_positions_gross_on_okx_bps": round(float((j.side[on] * j.hA[on]).mean()), 1), "the_same_positions_gross_on_this_exchange_bps": round(float((j.side[on] * j.hA_b[on]).mean()), 1),
               "R124s_own_positions_on_this_exchange": {"positions": int(on124.sum()), "M_gross": round(float((c124.side[on124] * c124.hA[on124]).mean()), 1)}}
        for key, a, b_ in (("okx_close_less_this_exchanges_at_the_entry_bar_bps [median, median |.|, 90 % |.|]", "pe", "pe_b"), ("at_the_exit_bar_bps [median, median |.|, 90 % |.|]", "pa", "pa_b")):
            g = np.log(j[a] / j[b_]).to_numpy() * 1e4
            out[key] = [round(float(np.median(g)), 1), round(float(np.median(np.abs(g))), 1), round(float(np.quantile(np.abs(g), 0.9)), 1)]
        k = o.book126(c, c.side.to_numpy())
        wk_net = pd.Series(k["net"]).groupby(pd.Series(k["week"]).astype(str).to_numpy()).mean()
        wk_gross = pd.Series(k["gross_all"]).groupby(pd.Series(k["week_all"]).astype(str).to_numpy()).mean()
        g124 = (c124.side[on124] * c124.hA[on124]).groupby(c124.saturday[on124].astype(str)).mean()
        out["by_weekend [okx net of all, okx gross, this exchange's gross of R124's own positions]"] = {w: [round(float(wk_net.get(w, np.nan)), 1), round(float(wk_gross.get(w, np.nan)), 1), round(float(g124.get(w, np.nan)), 1)] for w in sorted(set(wk_gross.index) | set(g124.index))}
        out["okx_weekends_with_a_positive_net"] = int((wk_net > 0).sum())
        return out

    put("beside_this_exchange (R124's saved cells; a gap between venues is a row, not a trade)", beside)

    def r126():
        r = json.loads((o.OUT / "read.json").read_text())
        a = r["book_A"]
        key = "positions_round_trip [median, 90 %, mean]"
        return {"R126 (18 weekends to 2026-09-12)": {"positions": a["positions"], "M_gross": round(a["M_gross"], 1), "M_net": round(a["M_net"], 1), "t_w": round(a["t_w"], 2), "se_w": round(a["se_w"], 1),
                                                     "round_trip_cost": r["walked_cost_bps"][key], "hedge": r["walked_cost_bps"]["hedge_a_position [median, 90 %, mean]"]},
                "R127 (14 weekends from 2026-09-19)": {"positions": s10["positions"], "M_gross": round(s10["M_gross"], 1), "M_net": round(s10["M_net"], 1), "t_w": round(s10["t_w"], 2), "se_w": round(s10["se_w"], 1),
                                                       "round_trip_cost": costs[key], "hedge": costs["hedge_a_position [median, 90 %, mean]"]},
                "note": "two samples side by side, not a statistic of either"}

    put("beside_R126", r126)
    return d


# ---------------------------------------------------------------------------------------------------------------- the read
def read() -> None:
    """R127, ONCE: validity (0)–(6), the MDE, book (A) against the bar, then the described rows → output/okxwk_f6/. No ledger row."""
    commit = _reg()
    chk = json.loads((OUT / "check.json").read_text()) if (OUT / "check.json").exists() else None
    if chk is None or not chk.get("pass"):
        raise SystemExit(f"{REG}: the label-free check ({OUT / 'check.json'}) is missing or did not pass — validity (4) comes BEFORE the read")
    nm = o.names()
    plan = plan_of(nm)
    order = sorted(plan.saturday.unique())
    print(f"{REG}: commit {commit}; {len(nm)} names, {len(plan)} plan rows on {len(order)} weekends; the check of {chk['checked_at']} at {chk['commit']} passed; "
          f"validity (2) at the fetch: {chk['fetch']['validity_2']}", flush=True)
    r1, _ = o.v1()
    perp, fund, fund_past = _frames(nm)
    scans, legs = _scans(plan)
    past = {"bars": int((perp.open_time >= CUT).sum()), "funding_rows": fund_past, "book_lines": int(sum(r["past_end"] for r in scans))}
    print(f"validity (3): at or after 2026-12-22 — {past}; the last bar read {perp.open_time.max()}", flush=True)
    if any(past.values()):
        raise SystemExit(f"{REG} VOID (validity (3)): {past} — no return was read")
    c, vol = priced(plan, perp, fund, legs)
    cnt = o._counts(c)
    pos = c[c.side != 0]
    print(f"  the volume line dropped {vol['dropped']} of {vol['plan_rows']} plan rows; ENTER {cnt['cells']} cells ({cnt['names']} names) on {cnt['weekends_with_cells']} weekends; "
          f"positions {cnt['positions']} on {cnt['weekends_with_a_book']} weekends", flush=True)
    holes = {"positions_without_a_cost_row": sorted(f"{r.symbol} {r.saturday}" for r in pos[pos.norow].itertuples()), "positions_with_a_funding_hole": sorted(f"{r.symbol} {r.saturday}" for r in pos[pos.fund_hole].itertuples())}
    print(f"validity (5): positions without a cost row {len(holes['positions_without_a_cost_row'])}, with a funding hole {len(holes['positions_with_a_funding_hole'])}", flush=True)
    if any(holes.values()):
        raise SystemExit(f"{REG} VOID (validity (5)): {holes} — a hole is never read as zero; no return was read")
    OUT.mkdir(parents=True, exist_ok=True)
    rec = {"registration": REG, "read_at": pd.Timestamp.now(tz="UTC").isoformat(timespec="seconds"), "commit": commit, "names_md5": o.NAMES_MD5, "plan": PLAN127, "cut": str(CUT), "fee_bps_a_side": tf.FEE_BPS,
           "validity_1": r1, "validity_2_at_the_fetch": chk["fetch"]["validity_2"], "validity_3": past, "validity_5": holes, "volume_line": vol, "entering": cnt, "weekends": [str(w) for w in order],
           "check": {"at": chk["checked_at"], "commit": chk["commit"], "legs_md5": chk.get("legs_md5")}}
    if cnt["weekends_with_a_book"] < MIN_WEEKENDS:
        rec["verdict"] = "NOT READ"
        (OUT / "read.json").write_text(json.dumps(rec, indent=1, default=str))
        print(f"\n{REG} — **NOT READ** (validity (6)): {cnt['weekends_with_a_book']} weekends with a book, {MIN_WEEKENDS} needed; no return was read")
        return
    c.to_parquet(OUT / "cells.parquet", index=False)
    print("the MDE, before M:", flush=True)
    s = o.stats126(c, order)
    s.pop("verdict")                                               # R126's bar (a t on the net): not this block's
    line = s["verdict"] = verdict127(s)
    print(f"  book (A) — **{line}**: the gross {s['M_gross']:+.1f} bps a position, its t_w {s['t_w_gross']:+.2f}, shuffle u {s['u_gross']:+.2f} p {s['p_gross']:.4f} (the gate); "
          f"net of all M {s['M_net']:+.1f} (fee only {s['M_fee']:+.1f}) on {s['positions_with_a_market']} positions with a market of {s['positions']} ({s['no_market']} without, {s['no_market_share']:.1%}), "
          f"{s['weekends']} weekends; M's own t_w {s['t_w']:+.2f} (se {s['se_w']:.1f}), shuffle u {s['u_net']:+.2f} p {s['p_net']:.4f} — printed, gating nothing; "
          f"halves gross {s['half1_gross']:+.1f} / {s['half2_gross']:+.1f}", flush=True)
    costs = o.cost_tables(c, legs)
    rec.update({"verdict": line, "book_A": s, "beta": {"median": float(c.beta.median()), "p05": float(c.beta.quantile(0.05)), "p95": float(c.beta.quantile(0.95))}, "walked_cost_bps": costs})
    (OUT / "read.json").write_text(json.dumps(rec, indent=1, default=str))
    print(f"\n{REG} READ — the line: **{line}**", flush=True)
    rec["described"] = described(c, nm, order, s, costs)
    (OUT / "read.json").write_text(json.dumps(rec, indent=1, default=str))
    print("described (no gate):", json.dumps(rec["described"], indent=1, default=str), flush=True)


ACTIONS = {"fetch": fetch, "check": check, "read": read}


def main(action: str) -> None:
    ACTIONS[action]()
