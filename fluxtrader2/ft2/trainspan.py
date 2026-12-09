"""R115 (docs/PLAN.md §8, registered 2026-12-09 17:12 UTC on Vadim's "handover/push. R115 in the next session" and his "yes go"; decision
DR1): R99's frozen ONE-DAY short book read ONCE on the TRAINING SPAN — F1+F2's members, 2023-05-03 → 2024-08-31 — through ONE file of the
frozen RECIPE fitted on the PRE-HISTORY ALONE, so that every scored day lies after every fitted one. The registration is the specification;
this maps it to code. Written after the registration's commit (bde81fd), tested on planted cells and planted fills only.

Nothing of the rule, the recipe or the pricing is written here: the fit is R105's walk step W1 by its own functions (`refitdev.train_set`,
`fit`, `predict` with `Recipe()` — the baseline B0: R89's 33 inputs, R87's label, `allgbm.PARAMS`), on R105's cached builds; the positions
are `allbook.positions99`, the book `allbook.forward` on F1+F2's span, the statistic `allbook.hedged_stats`, the pooled row
`histbook.pooled` over R101's three rows AS ITS gate.json PRINTED THEM (no position of R101 is priced again) and F1+F2's.

  read      BEFORE the ledger row (a void here spends nothing, exit 2): (0) `guard`; (1) the two lists' md5 and the two builds' label-free
            reports; (2) the fit — the pre-history's cells alone, every label ending ≥ 2 days before F1+F2's first grid bar; the FILE's
            md5; the file's forecast equal to R105's saved W1 forecast, max |Δ| 0.0 (absent: fitted twice); (3) ≥ 470 days with a 00:00
            bar on n ≥ 10. THEN the ledger row (R115, F1+F2); then (5) the cost file's md5 and cover, R101's gate.json; (4) the book and
            its validity — a void here leaves the row standing and no money number. Then the three words, `describe`.
            → output/trainspan/r115/ (model.txt, forecast.parquet, validity.json, gate.json, rows.json, read.md), output/allbook/r115_f12/
  describe  the described rows (a)–(h) from the saved files (deciding nothing; no guard — it reads no cell the read has not).

Stated where the code decides what the registration's sentence leaves open (each written before any fit; PLAN §8 "R115 — Code"):
  the span        `folds.bounds("F1")[0]` → `folds.bounds("F2")[1]`, the parts split at F2's first instant — R101's form for F3+F4. The day
                  series of the statistic is the span's calendar days (487: R101's `_days`), of which 485 hold a grid bar (F2's two
                  embargo days hold none; a position open over them is kept, as R101's was over F4's). The heading's "483" is R103's
                  count of days whose exit bar is inside its fold.
  the ledger row  written HERE before the book, fold "F1+F2"; `allbook.forward` runs with `guard=False` (its own row would say "F6").
  "the file"      the forecast that is traded is the SAVED FILE's (`lightgbm.Booster(model_file=…)`), and validity (2)'s identity is
                  checked on it; the fitted object's own forecast is compared beside it (reported, expected 0.0).
  "no bar at or after 2024-09-01"   the grids' last bar is before it; the builds' `market_last_bar` — a close's stamp — is at most it
                  (`refitdev.build_one`'s own reading of a cut)."""
from __future__ import annotations

import contextlib
import hashlib
import io
import json
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd

from . import allbook as ab, allgbm as ag, backtest as bt, cost, cxcost as cx, cycost as cy, folds, histbook as hb, refitdev as rd, universe

REG = "R115"
OUT = Path("output/trainspan/r115")
NAME, LABEL, PARTS = "r115_f12", "F1+F2", ("F1", "F2")
LISTS = {"pre": (universe.PRE_MEMBERS_CSV, "901782ce7a03fa4970c1dd471f31fd6b"), "f12": (universe.MEMBERS_CSV, "0e55255d37412d3b63a021d3c8a732ab")}
SCORABLE = {"pre": ag.R97_SCORABLE, "f12": 696_580}
CUT = pd.Timestamp("2024-09-01", tz="UTC")                   # nothing of F3 … F6 is opened
RECIPE = rd.Recipe()                                         # B0: the pre-history in, the 33, R87's label, 300 trees
W1_NAME = "pre1_s20_s30_r87_big0_n0_W1.npy"                  # R105's saved forecast of B0 on F1+F2 (`refitdev.forecast`)
DAYS_MIN = 470
COST_MD5 = "c0f0c89c0b258fb9315f7dd6f1b3d56c"                # data/cost_daily_wide.parquet after decision DO's Data line
COVER_MIN = 0.99
R101_GATE_MD5 = "d9f39e0422a1f37f61fa5ccab927e2ec"           # output/histbook/r101/gate.json (the registration prints d9f39e04…)
R101_PRINTED = {"PRE": (1483, 34.4, 15.1), "F3+F4": (1408, 22.3, 23.5), "F5": (509, 20.6, 42.1)}      # the Statistic line's rows
R101_DAYS = {"PRE": 500, "F3+F4": 485, "F5": 255}
T_BAR, T_WEAK = 2.39, 1.645
N_SMALL = 2_500
STOP = 0.20
R97_IC, R87_IC = 0.0261, 0.0110                              # quoted beside (g), not recomputed
MONEY = ("gate.json", "fills.parquet")


def _md5(p: Path | str) -> str:
    h = hashlib.md5()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def _now() -> str:
    return f"{pd.Timestamp.now('UTC'):%Y-%m-%d %H:%M} UTC"


def span() -> tuple[pd.Timestamp, pd.Timestamp, pd.Timestamp]:
    """(the first decision instant, the instant after the last day, where F1 and F2 split)."""
    return folds.bounds("F1")[0], folds.bounds("F2")[1], folds.bounds("F2", embargoed=False)[0]


# ---- validity (0): the guard -----------------------------------------------------------------------------------------------------------
def guard() -> str:
    """The block exists without DRAFT in its heading; no (R115, ·) ledger row and no gate on disk — once; FT2_COMMIT names the code."""
    m = re.search(rf"^### {REG} .*$", bt.PLAN.read_text(), flags=re.M) if bt.PLAN.exists() else None
    if not m:
        raise SystemExit(f"no '### {REG} ' block in {bt.PLAN}: write the registration before the read")
    if "DRAFT" in m.group(0):
        raise SystemExit(f"{REG}'s heading says DRAFT: no read before Vadim's word on its text")
    r = pd.read_csv(bt.READS) if bt.READS.exists() else pd.DataFrame(columns=["registration", "fold"])
    if (r["registration"].astype(str) == REG).any() or (OUT / "gate.json").exists():
        raise SystemExit(f"{REG} has been read ({bt.READS} or {OUT / 'gate.json'}): once")
    commit = os.environ.get("FT2_COMMIT", "")
    if not commit:
        raise SystemExit(f"{REG}: FT2_COMMIT is not set — launch from a clean tree with the commit's id (validity (0))")
    return commit


# ---- validity (1): the lists and the builds (label-free) --------------------------------------------------------------------------------
def builds_validity(expect: bool = True) -> dict:
    """The two lists' md5; R105's two cached builds and their label-free reports: ok, the 33 in order, the causal checks 0.0, the
    registered scorable counts, no bar at or after 2024-09-01. `expect=False` (the planted tests): the md5 and the counts are recorded,
    not compared."""
    v: dict = {"lists_md5": {t: _md5(p) for t, (p, _) in LISTS.items()}, "builds": {}}
    ok = not expect or all(v["lists_md5"][t] == LISTS[t][1] for t in LISTS)
    for tag in ("pre", "f12"):
        jp, zp = rd.CACHE / f"{tag}.json", rd.CACHE / f"{tag}.npz"
        if not (jp.exists() and zp.exists()):
            v["builds"][tag], ok = {"present": False, "ok": False}, False
            continue
        j = json.loads(jp.read_text())
        with np.load(zp) as d:
            grid, feats, names, sc = pd.to_datetime(d["grid"], utc=True), [str(x) for x in d["feats"]], [str(x) for x in d["names"]], int(d["scorable"].sum())
        last_bar = pd.Timestamp(j["market_last_bar"]) if j.get("market_last_bar") else None
        b = {"present": True, "npz_md5": _md5(zp), "report_ok": bool(j.get("ok")), "the_33_in_order": bool(feats[:33] == ag.R89_FEATURES and j.get("the_33_in_order")),
             "causal_candles": j.get("max_abs_d_causal_candles"), "causal_new": j.get("max_abs_d_causal_new"), "scorable_cells": sc, "scorable_in_report": j.get("scorable_cells"),
             "scorable_registered": SCORABLE[tag], "names": len(names), "names_of_the_list": bool(set(names) <= set(universe.screen_symbols(LISTS[tag][0]))),
             "first": str(grid[0]), "last": str(grid[-1]), "market_last_bar": str(last_bar), "no_bar_at_or_after_the_cut": bool(grid[-1] < CUT and last_bar is not None and last_bar <= CUT)}
        b["ok"] = bool(b["report_ok"] and b["the_33_in_order"] and b["causal_candles"] == 0.0 and b["causal_new"] == 0.0 and b["no_bar_at_or_after_the_cut"] and sc == j.get("scorable_cells")
                       and (not expect or (sc == SCORABLE[tag] and b["names_of_the_list"])))
        v["builds"][tag] = b
        ok = ok and b["ok"]
    v["ok"] = bool(ok)
    return v


# ---- validity (2): the fit, the file, its forecast ---------------------------------------------------------------------------------------
def fit_forecast(C: dict) -> tuple[dict, pd.DataFrame, np.ndarray]:
    """R105's walk step W1 of B0 to the letter: the pre-history's usable cells whose label ends at or before F1+F2's first grid bar − 2
    days, `refitdev.fit`; the file saved and its md5 taken BEFORE it scores; the FILE's forecast on F1+F2's scorable cells against
    R105's saved one (absent: a second fit's file). No statistic of the fit is computed. → (validity, the forecast table, the flat forecast)."""
    import lightgbm as lgb
    r, s, c = RECIPE, C["f12"], C["pre"]
    cut = s.grid[0] - rd.EMBARGO
    X, y, n = rd.train_set(C, r, ("pre",), cut)
    lab = c.label(r.label)
    m = ~np.isnan(lab) & (c.t_end <= cut.value)
    Xs = s.Xs[:, [s.feats.index(k) for k in r.inputs()]]
    print(f"  fit {r.key()} W1: {len(y):,} cells × {X.shape[1]} inputs {n}", flush=True)

    def one(path: Path) -> tuple[np.ndarray, np.ndarray, str]:
        model = rd.fit(X, y, r)
        model.booster_.save_model(str(path))
        md5 = _md5(path)                                                   # frozen before it scores anything
        return lgb.Booster(model_file=str(path)).predict(Xs), rd.predict(model, Xs, r), md5

    f, f_mem, md5 = one(OUT / "model.txt")
    v = {"recipe": r.key(), "inputs": len(r.inputs()), "params": {k: x for k, x in r.params().items()}, "train_cells": int(len(y)), "by_build": n,
         "pre_alone": bool(list(n) == ["pre"] and n["pre"] == int(m.sum()) == len(y)), "label_ends_by": str(cut),
         "last_label_end": str(pd.Timestamp(int(c.t_end[m].max()), tz="UTC")) if m.any() else None, "labels_end_two_days_before": bool(m.any() and c.t_end[m].max() <= cut.value),
         "model_md5": md5, "scored_cells": int(len(f)), "scored_all_scorable": bool(len(f) == len(s.gi) and np.isfinite(f).all()),
         "file_against_the_fitted_object_max_abs_d": float(np.abs(f - f_mem).max()),
         "training_cells_without_the_input": {k: round(float(np.isnan(X[:, i]).mean()), 4) for i, k in enumerate(r.inputs())},      # described (h); label-free
         "scored_cells_without_the_input": {k: round(float(np.isnan(Xs[:, i]).mean()), 4) for i, k in enumerate(r.inputs())}}
    w1 = rd.OUT / "fc" / W1_NAME
    v["w1_present"] = w1.exists()
    if w1.exists():
        w = np.load(w1)
        v["w1_md5"], v["identity_against"] = _md5(w1), str(w1)
        v["identity_max_abs_d"] = float(np.abs(f - w).max()) if w.shape == f.shape else None
    else:                                                                  # the registration's fallback: fitted twice, said in the Result's first line
        f2, _, md5b = one(OUT / "model_again.txt")
        v["model_again_md5"], v["identity_against"] = md5b, "a second fit (R105's W1 file is not on disk)"
        v["identity_max_abs_d"] = float(np.abs(f - f2).max())
    v["ok"] = bool(v["pre_alone"] and v["labels_end_two_days_before"] and v["scored_all_scorable"] and v["identity_max_abs_d"] == 0.0)
    F = s.spread(f)
    o = pd.DataFrame({"t": s.grid.repeat(len(s.names)), "symbol": np.tile(np.asarray(s.names, dtype=object), len(s.grid)), "f": F.ravel()})
    return v, o[~np.isnan(o["f"])].reset_index(drop=True), f


# ---- validity (5): the cost file and R101's rows -----------------------------------------------------------------------------------------
def cost_validity(s, expect: bool = True) -> dict:
    """The rebuilt wide file's md5 and the share of F1+F2's member name-days (the member cells of every 00:00 grid bar) with a cost row."""
    p = Path(cost.DAILY_WIDE)
    if not p.exists():
        return {"cost_md5": None, "ok": False}
    w = pd.read_parquet(p, columns=["symbol", "day", "spread_cal_bps", f"imp_{cy.N}"])
    have = pd.DataFrame({"symbol": w["symbol"].astype(str).to_numpy(), "day": pd.DatetimeIndex(pd.to_datetime(w["day"], utc=True)).as_unit("ns"),
                         "leg": (w["spread_cal_bps"] / 2 + w[f"imp_{cy.N}"]).to_numpy()}).dropna().drop_duplicates(["symbol", "day"])
    mid = np.flatnonzero((s.grid.hour == 0) & (s.grid.minute == 0))
    gi, ni = np.nonzero(s.cell[mid])
    need = pd.DataFrame({"symbol": np.asarray(s.names, dtype=object)[ni], "day": s.grid[mid][gi].as_unit("ns")})
    got = need.merge(have, on=["symbol", "day"], how="left")["leg"].notna()
    v = {"cost_md5": _md5(p), "member_name_days": int(len(need)), "with_a_cost_row": int(got.sum()), "cover": float(got.mean()) if len(need) else 0.0,
         "names_without_any_row": sorted(set(need["symbol"]) - set(have["symbol"]))}
    v["ok"] = bool(v["cover"] >= COVER_MIN and (not expect or v["cost_md5"] == COST_MD5))
    return v


def r101_rows(expect: bool = True) -> tuple[list[dict], dict]:
    """R101's three samples as its gate.json printed them: (trades, mean, se) a sample — the file read, nothing priced."""
    p = hb.OUT / "gate.json"
    if not p.exists():
        return [], {"gate_md5": None, "ok": False}
    g = json.loads(p.read_text())
    rows = [{"sample": r["sample"], "trades": int(r["trades"]), "mean": float(r["mean"]), "se": float(r["se"])} for r in g["samples"]]
    as_printed = bool([r["sample"] for r in rows] == list(R101_PRINTED) and all(
        (r["trades"], round(r["mean"], 1), round(r["se"], 1)) == R101_PRINTED[r["sample"]] for r in rows))
    v = {"gate_md5": _md5(p), "rows_as_the_registration_prints_them": as_printed, "r101_word": g.get("verdict"), "r101_pooled": g.get("pooled")}
    v["ok"] = bool(len(rows) == 3 and (not expect or (v["gate_md5"] == R101_GATE_MD5 and as_printed)))
    return rows, v


# ---- validity (4): the book ----------------------------------------------------------------------------------------------------------------
def check(start: pd.Timestamp, end: pd.Timestamp):
    """`allbook.forward`'s further validity: every decision at 00:00, every hold a whole number of days (the days and the span beside)."""
    def f(fc: pd.DataFrame, dec: pd.DataFrame) -> dict:
        t = pd.DatetimeIndex(dec["t"])
        at, whole = bool((t == t.floor("D")).all()), bool((dec["hold"] % ab.HOLD == 0).all())
        first, last = fc["t"].min(), fc["t"].max()
        return {"sample": LABEL, "forecast_first": str(first), "forecast_last": str(last), "decision_days_n10": hb.days_n10(fc),
                "forecast_fills_the_span": bool(len(fc) and first.floor("D") == start and last.floor("D") == end - pd.Timedelta(days=1)),
                "decisions_at_midnight": at, "holds_whole_days": whole, "ok": bool(at and whole)}
    return f


def book(S: tuple) -> dict:
    """The read's book by the registration's Rule and Pricing lines: `allbook.forward` with R99's rule on F1+F2's span, a taker; no
    ledger row of its own (this module wrote (R115, F1+F2) before it)."""
    start, end, mid = S
    return ab.forward(OUT / "forecast.parquet", name=NAME, registration=f"{REG} ({LABEL})", guard=False, start=start, end=end, mid=mid, rule=ab.positions99, left="left_tenth",
                      check=check(start, end))


def _unmoney() -> None:
    for k in MONEY:
        (ab.OUT / NAME / k).unlink(missing_ok=True)
        (OUT / k).unlink(missing_ok=True)


def _void(v: dict, why: str, spent: bool) -> None:
    _unmoney()
    OUT.mkdir(parents=True, exist_ok=True)
    tail = "the ledger row stands — the read is SPENT" if spent else "before the ledger row — nothing is spent"
    (OUT / "validity.json").write_text(json.dumps({**v, "status": "FAIL", "why": why, "ledger_row_written": spent}, indent=1, default=str))
    (OUT / "read.md").write_text(f"# {REG} — **VOID**: {why}; {tail}; no money number was printed or kept (`validity.json`)\n")
    print(f"validity FAIL — {why}; {tail}; wrote {OUT}/", flush=True)
    raise SystemExit(2)


# ---- the pooled row and the three words -------------------------------------------------------------------------------------------------
def verdict115(own_mean: float, pooled_t: float) -> str:
    """The registration's ONE sentence: REPLICATES if F1+F2's own mean > 0 AND the pooled t ≥ 2.39; WEAKENED if the pooled t < 1.645;
    UNCHANGED otherwise."""
    if not (np.isfinite(own_mean) and np.isfinite(pooled_t)):
        return "NOT A NUMBER"
    if own_mean > 0 and pooled_t >= T_BAR:
        return "REPLICATES"
    return "WEAKENED" if pooled_t < T_WEAK else "UNCHANGED"


def gate_rows(fills: pd.DataFrame, S: tuple, r101: list[dict]) -> tuple[dict, dict, str]:
    """(F1+F2's row by `allbook.hedged_stats`, the pooled row over R101's three printed rows and it, the word)."""
    own = {"sample": LABEL, **ab.hedged_stats(fills, hb._days(S[0], S[1]), S[2])}
    p = hb.pooled([*r101, own])
    return own, p, verdict115(own["mean"], p["t"])


def read(book_=None, expect: bool = True, C: dict | None = None) -> dict:
    commit = guard()
    OUT.mkdir(parents=True, exist_ok=True)
    S = span()
    v: dict = {"registration": REG, "commit": commit, "started": _now(), "span": [str(S[0]), str(S[1])], "ledger_row_written": False}
    # ---- before the ledger row: a void here spends nothing ----
    v["files"] = builds_validity(expect)
    if not v["files"]["ok"]:
        _void(v, "validity (1): a list or a build is not the registration's", spent=False)
    C = C or {t: rd.Cells.load(t) for t in ("pre", "f12")}
    v["fit"], fc, f = fit_forecast(C)
    if not v["fit"]["ok"]:
        _void(v, "validity (2): the fit is not the pre-history's alone, or the file's forecast is not R105's W1 forecast to the bit", spent=False)
    fc.to_parquet(OUT / "forecast.parquet", index=False)
    v["forecast_md5"], v["forecast_rows"], v["days_n10"], v["days_n10_floor"] = _md5(OUT / "forecast.parquet"), int(len(fc)), hb.days_n10(fc), DAYS_MIN
    if v["days_n10"] < DAYS_MIN:
        _void(v, f"validity (3): {v['days_n10']} days with a 00:00 bar on ≥ {ab.MIN_N} names, under {DAYS_MIN}", spent=False)
    print(f"{REG} validity (0)–(3) PASS: the file {v['fit']['model_md5']} on {v['fit']['train_cells']:,} cells; its forecast against {v['fit']['identity_against']}: max |Δ| "
          f"{v['fit']['identity_max_abs_d']}; {v['days_n10']} days with a 00:00 bar on ≥ {ab.MIN_N} names", flush=True)
    # ---- the ledger row, then the book: a void from here leaves the row standing ----
    bt.READS.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"read_at": _now(), "registration": REG, "fold": [LABEL], "strategy": "trainspan: R99's one-day short book on F1+F2 through the pre-history-only fit of the frozen recipe, taker, the pooled word",
                  "params": json.dumps({"tenth": ab.TENTH, "hour_utc": 0, "fund_entry": ab.FUND_ENTRY, "fund_exit": ab.FUND_EXIT, "cap_bars": ab.CAP_BARS, "hedge_bps": ab.HEDGE_BPS, "t_replicates": T_BAR,
                                        "t_weakened": T_WEAK, "model_md5": v["fit"]["model_md5"], "forecast_md5": v["forecast_md5"], "commit": commit})}).to_csv(
        bt.READS, mode="a", header=not bt.READS.exists(), index=False)
    v["ledger_row_written"], v["ledger_row_at"] = True, _now()
    v["costs"] = cost_validity(C["f12"], expect)
    r101, v["r101"] = r101_rows(expect)
    if not (v["costs"]["ok"] and v["r101"]["ok"]):
        _void(v, "validity (5): the cost file or R101's gate.json is not the registration's, or the cost rows cover under 99 % of the member name-days", spent=True)
    print(f"{LABEL}: the market, the costs, the book…", flush=True)
    vb = ab.OUT / NAME / "validity_book.json"
    try:
        with contextlib.redirect_stdout(io.StringIO()):                     # `forward` prints R91's word on the sample alone: not this gate
            (book_ or book)(S)
    except SystemExit:
        v["book"] = json.loads(vb.read_text()) if vb.exists() else None
        _void(v, f"validity (4): the book's validity failed (`{vb}`)", spent=True)
    except BaseException:
        _unmoney()
        raise
    v["book"] = json.loads(vb.read_text())
    fills = pd.read_parquet(ab.OUT / NAME / "fills.parquet")
    own, p, word = gate_rows(fills, S, r101)
    if word == "NOT A NUMBER":
        _void(v, "validity (4): the book holds no priced position — the statistic is not a number", spent=True)
    v["status"] = "PASS"
    (OUT / "validity.json").write_text(json.dumps(v, indent=1, default=str))
    g = {"registration": REG, "verdict": word, "own": own, "pooled": p, "r101_samples": r101, "bars": {"t_replicates": T_BAR, "t_weakened": T_WEAK},
         "own_mean_under_one_se": bool(own["mean"] < own["se"]), "validity": "PASS", "commit": commit}
    (OUT / "gate.json").write_text(json.dumps(g, indent=1, default=str))
    q = ab.OUT / NAME / "gate.json"                                          # `forward` wrote R91's word on the sample alone: not this registration's gate
    j = json.loads(q.read_text())
    j["r91s_word_on_this_sample_alone_not_the_gate"] = j.pop("verdict", None)
    q.write_text(json.dumps(j, indent=1, default=str))
    s = C["f12"]
    rows = {"g": {**ag.ic_row(s.spread(f), s.z, s.day), "r97_ic_quoted": R97_IC, "r87_held_out_ic_quoted": R87_IC},
            "h": {"training_cells_without_the_input": v["fit"]["training_cells_without_the_input"], "scored_cells_without_the_input": v["fit"]["scored_cells_without_the_input"]}}
    (OUT / "rows.json").write_text(json.dumps(rows, indent=1, default=str))
    print(f"{REG}: {word} — {LABEL} hedged net − {ab.HEDGE_BPS:g} = {own['mean']:+.1f} bps a position (se {own['se']:.1f}, t {own['t']:+.2f}) on {own['trades']} positions; "
          f"pooled with R101's three {p['mean']:+.1f} (se {p['se']:.1f}, t {p['t']:+.2f}; the bars {T_BAR} / {T_WEAK}) on {p['trades']} positions", flush=True)
    describe()
    return g


# ---- the described rows (deciding nothing) -------------------------------------------------------------------------------------------
def by_tier(f: pd.DataFrame, w: pd.DataFrame | None) -> pd.DataFrame:
    """The positions by the entry day's turnover tier (the wide file's dollar volume; a name-day it does not hold is in the last row)."""
    f = f.dropna(subset=["net_bps"]).copy()
    f["symbol"], f["day"] = f["symbol"].astype(str), pd.DatetimeIndex(pd.to_datetime(f["entry_t"], utc=True)).floor("D").as_unit("ns")
    if w is None:
        f["dollar_vol"] = np.nan
    else:
        w = w[["symbol", "day", "dollar_vol"]].assign(symbol=lambda x: x["symbol"].astype(str), day=lambda x: pd.DatetimeIndex(pd.to_datetime(x["day"], utc=True)).as_unit("ns"))
        f = f.merge(w.drop_duplicates(["symbol", "day"]), on=["symbol", "day"], how="left")
    f["tier"] = pd.cut(f["dollar_vol"], cx.TIER_EDGES, labels=cx.TIER_LABELS, right=False).astype(object).where(f["dollar_vol"].notna(), "no wide row")
    f["x"], f["G"] = f["hedged_net_bps"] - ab.HEDGE_BPS, f["hedged_bps"] + f["funding_bps"]
    g = f.groupby("tier").agg(positions=("x", "size"), G=("G", "mean"), other_cost=("other_cost_bps", "mean"), net=("x", "mean")).reindex([*cx.TIER_LABELS, "no wide row"]).dropna(subset=["positions"])
    return g.assign(share=lambda x: x["positions"] / x["positions"].sum()).reset_index()


def stop_rows(f: pd.DataFrame, bars: pd.DataFrame | None = None) -> dict:
    """(f): R103's +20 % stop on these positions in R104's form (`squeeze.stop_rows`, the book's own clock). A failure voids this row only."""
    from . import squeeze as sq
    try:
        f = f[f["gross_bps"].notna() & (f["side"] < 0)].reset_index(drop=True)
        if bars is None:
            bars, _, _ = sq._load(sq.position_days(f)[["symbol", "day"]])
        fs, _, chk = sq.stop_rows(f, bars, levels=(STOP,))
        if not (chk["entry_is_the_books"] and chk["exit_is_the_books"] and chk["walk_ok"]):
            raise ValueError("the position-days' marks are not the book's prices, or a fill is not after its trigger")
        return {"checks": chk, "table": sq.s_table(fs, levels=(STOP,)).to_dict("records")}
    except Exception as e:                                                   # noqa: BLE001
        return {"void": repr(e)}


def describe(bars: pd.DataFrame | None = None) -> str:
    S = span()
    days = hb._days(S[0], S[1])
    F = pd.read_parquet(ab.OUT / NAME / "fills.parquet")
    g = json.loads((OUT / "gate.json").read_text())
    r101 = g["r101_samples"]
    own, p, word = gate_rows(F, S, r101)
    same = bool(word == g["verdict"] and np.isclose(p["mean"], g["pooled"]["mean"]) and np.isclose(p["se"], g["pooled"]["se"]) and np.isclose(own["mean"], g["own"]["mean"]))
    vb = json.loads((ab.OUT / NAME / "validity_book.json").read_text())
    rows = json.loads((OUT / "rows.json").read_text()) if (OUT / "rows.json").exists() else {}
    f = F.dropna(subset=["net_bps"])
    x = f["hedged_net_bps"] - ab.HEDGE_BPS

    # (a) the money's parts, the exits, the skipped entries, F1 / F2, the years, USDT a day
    parts, why, _ = ab.book_rows(F, days, S[2])
    parts = parts.assign(**{"hold days mean": float(f["hold"].mean() / ab.HOLD) if len(f) else np.nan, "entries skipped": json.dumps(vb.get("entries_skipped", {})), "priced share": vb.get("priced_share"),
                            "USDT a day on 10,000": float(x.sum() / len(days))})
    years = pd.DataFrame(hb.by_year(F, days, LABEL))

    # (b) the four samples side by side: the one-day book's whole history on the sixty
    p3 = hb.pooled(r101)
    side = [{"sample": r["sample"], "days": R101_DAYS.get(r["sample"]), "positions": r["trades"], "mean": r["mean"], "se": r["se"], "t": r["mean"] / r["se"]} for r in r101]
    side.append({"sample": f"{LABEL} (this read)", "days": len(days), "positions": own["trades"], "mean": own["mean"], "se": own["se"], "t": own["t"], PARTS[0]: own["first_half"], PARTS[1]: own["last_half"]})
    side.append({"sample": "R101's three (known before the read)", "days": sum(R101_DAYS.values()), "positions": p3["trades"], "mean": p3["mean"], "se": p3["se"], "t": p3["t"]})
    side.append({"sample": "POOLED, the four (the gate)", "days": sum(R101_DAYS.values()) + len(days), "positions": p["trades"], "mean": p["mean"], "se": p["se"], "t": p["t"]})
    side = pd.DataFrame(side)

    # (c) 2,500 a side, (d) the spread and impact × 1.5 — F1+F2's positions alone (R101's are not priced again)
    stat = lambda label, ff: {"row": label, **{k: v for k, v in ab.hedged_stats(ff, days, S[2]).items() if k in ("trades", "mean", "se", "t", "first_half", "last_half")}}      # noqa: E731
    var, arith = [stat("the read: 10,000 a side, the rebuilt rows", F)], {}
    w = pd.read_parquet(cost.DAILY_WIDE) if Path(cost.DAILY_WIDE).exists() else None
    keep = cy.tape_symbols() if Path(cost.DAILY).exists() else set()
    label_c = f"(c) {N_SMALL:,} a side (the rebuilt rows' imp_{N_SMALL})"
    if w is None or f"imp_{N_SMALL}" not in w:
        arith[label_c] = "not available: the cost file or its column is not on disk"
    else:
        G, a = cy.reprice(F, hb.legs(w, keep), hb.legs(w, keep, N_SMALL), keep)
        arith[label_c] = {"wide_positions": a["wide_positions"], "stored_cost_reproduced_max_dev_bps": a["old_file_max_dev_bps"], "unmatched": a["old_file_unmatched"] + a["new_file_unmatched"],
                          "other_cost_stored": a["other_old_mean"], "other_cost_here": a["other_new_mean"], "ok": a["ok"]}
        if a["ok"]:
            var.append(stat(label_c, G))
    var.append(stat("(d) the spread and impact × 1.5", hb.shifted(F, -0.5 * F["other_cost_bps"].to_numpy(dtype="float64"))))
    var = pd.DataFrame(var)

    tiers = by_tier(F, w)                                                    # (e)
    stop = stop_rows(F, bars)                                                # (f)
    ic, h = rows.get("g"), rows.get("h")                                     # (g), (h): computed by the read from the cells
    late = pd.DataFrame([{"input": k, "training cells without it": a, "F1+F2's scored cells without it": h["scored_cells_without_the_input"].get(k)}
                         for k, a in h["training_cells_without_the_input"].items() if a > 0 or h["scored_cells_without_the_input"].get(k, 0) > 0]) if h else pd.DataFrame()

    for name, d in (("samples", side), ("parts", parts), ("by_exit", why), ("by_year", years), ("variants", var), ("by_tier", tiers), ("inputs_absent", late)):
        d.to_csv(OUT / f"{name}.csv", index=False)
    (OUT / "stop.json").write_text(json.dumps(stop, indent=1, default=str))
    show = lambda d_, k_=2: d_.round(k_).to_markdown(index=False)                # noqa: E731
    md = [f"# {REG} — R99's frozen one-day short book, read once on the training span ({LABEL}'s members) through the pre-history-only fit (taker, the rebuilt cost rows)\n",
          f"generated {_now()} · validity PASS (`validity.json`) · HINDSIGHT-GENERATED: a tainted historical estimate, never a confirmation · these rows equal the gate on disk: {same}\n",
          "\nWords: a *position* is one coin sold short at 00:05 UTC with 10,000 USDT and bought back at a later 00:05. The number is what it earns against the equal-weight basket of the sample's other "
          "coins, after the fee (5 bps a side), the coin's own half-spread and impact, its funding and 4 bps for the hedge's legs — bps of 10,000, so 1 bp = 1 USDT a position. se: day-clustered.\n",
          f"\n## The gate — **{word}**: the pooled mean {p['mean']:+.1f} bps a position (se {p['se']:.1f}, t {p['t']:+.2f}; REPLICATES needs t ≥ {T_BAR} and {LABEL}'s own mean > 0, WEAKENED is t < {T_WEAK}) "
          f"on {p['trades']:,} positions; R101's three alone were {p3['mean']:+.1f} (se {p3['se']:.1f}, t {p3['t']:+.2f})\n",
          *([f"\n**{LABEL}'s own mean is under one of its se ({own['mean']:+.1f} against {own['se']:.1f}) — the registration's sentence for a REPLICATES.**\n"] if word == "REPLICATES" and g["own_mean_under_one_se"] else []),
          f"\n## Printed apart, deciding nothing — {LABEL} alone: {own['mean']:+.1f} bps a position (se {own['se']:.1f}, t {own['t']:+.2f}) on {own['trades']:,} positions; "
          f"{PARTS[0]} {own['first_half']:+.1f}, {PARTS[1]} {own['last_half']:+.1f}\n",
          "\n## Described (decides nothing)\n", "\n### (b) The four samples side by side — the one-day book's whole history on the sixty\n", show(side), "\n",
          "\n### (a) The money's parts (bps a position)\n", show(parts), "\n", "\n### (a) By exit clause\n", show(why), "\n", "\n### (a) By calendar year\n", show(years), "\n",
          f"\n### (c), (d) The same positions on other costs ({LABEL} alone)\n", show(var), "\n", "```\n", json.dumps(arith, indent=1, default=str), "\n```\n",
          "\n### (e) By the entry day's turnover tier\n", show(tiers, 3), "\n",
          "\n### (f) R103's +20 % stop on these positions (R104's form; gross)\n", (pd.DataFrame(stop["table"]).round(1).to_markdown(index=False) + f"\n\nchecks: {json.dumps(stop['checks'], default=str)}") if "table" in stop else f"VOID — {stop['void']}", "\n",
          "\n### (g) The file's IC on F1+F2 by R87's statistic\n",
          (f"IC {ic['ic']:+.4f} (se {ic['se']:.4f}, t {ic['t']:+.2f}) on {ic['cells']:,} cells, {ic['days']} days — R97 turned round (R97, the frozen file on the pre-history: {R97_IC:+.4f}); "
           f"R87's own held-out IC on these cells, quoted, not recomputed: {R87_IC:+.4f}") if ic else "not available: `rows.json` is not on disk", "\n",
          "\n### (h) The inputs absent from a share of the training cells (the pre-history) — the late sources\n", show(late, 4) if len(late) else "every input has a value on every cell", "\n",
          f"\nThe folder `output/allbook/{NAME}/` holds the fills, the skipped entries and the book's validity; its `gate.json` carries R91's word on the sample alone, renamed — not this gate.\n"]
    (OUT / "read.md").write_text("\n".join(md))
    print("\n".join(md), flush=True)
    return "\n".join(md)


def main(action: str) -> None:
    {"read": read, "describe": describe}[action]()
