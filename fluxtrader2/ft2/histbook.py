"""R101 (docs/PLAN.md §8, registered 2026-11-27 on Vadim's "R101"; P8 decision DA1): R99's frozen ONE-DAY short book read ONCE on the
members' HISTORY — the pre-history's members (PRE), F3+F4's members, F5's coins — as a taker on the rebuilt cost rows (DA2: STANDS).

Nothing of the rule is written here: the positions are `allbook.positions99` (R99's rule, the function R100 (B)'s base was checked
equal to), each sample's book is `allbook.forward` on the sample's span, the per-sample statistic `allbook.hedged_stats`. This module
adds the guard, the files' validity, F3+F4's forecast of the FROZEN file (R88's row reproduced, or the read is void), the pooled row,
the gate's words and the described rows. Written after the registration's commit (6c39a54), tested on planted fills only.

  score     validity (0), then F3+F4's members scored with the frozen file — validity (2): R88's cells and its IC, the 00:00 days
            → output/histbook/r101/forecast_f34.parquet, validity_f34.json (exit 2 when it fails: no forecast is kept)
  read      validity (0), (1), (2), (4); the three books, each with validity (3), computed SILENTLY — a sample's failure removes
            every sample's money file and exits 2 before a number is printed; then the gate, the ledger rows, `describe`
            → output/histbook/r101/gate.json, validity.json, read.md; output/allbook/r101_<sample>/
  describe  the described rows from the saved fills (deciding nothing; no guard — it reads no cell the read has not)."""
from __future__ import annotations

import contextlib
import hashlib
import io
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from . import allbook as ab, allgbm as ag, backtest as bt, cost, cxcost as cx, cycost as cy, folds

REG = "R101"
OUT = Path("output/histbook/r101")
HERE = Path(__file__).parent
SAMPLES = ("pre", "f34", "f5")
LABEL = {"pre": "PRE", "f34": "F3+F4", "f5": "F5"}
PARTS = {"pre": ("FP", "F0"), "f34": ("F3", "F4"), "f5": ("F5 to 2026-05-09", "F5 from 2026-05-10")}
LISTS = {"pre": (HERE / "screen_members_pre.csv", "901782ce7a03fa4970c1dd471f31fd6b"), "f34": (HERE / "screen_members_f34.csv", "9625d74d2cd79b080de0d1b158095248"),
         "f5": (HERE / "screen_members_f5_coins.csv", "816f8ab9f53b54ca3070e1937fee14ef")}
FORECAST = {"pre": (Path("output/allgbm/r97/forecast.parquet"), "e441d9ad74175b156ce934a375c7846d"), "f34": (OUT / "forecast_f34.parquet", None), "f5": (ab.FORECAST, ab.FORECAST_MD5)}
DAYS_N10 = {"pre": 500, "f5": 255}                            # counted from the saved forecast files before the registration (00:00 rows only)
F34_DAYS_MIN = 470                                            # validity (2): of R88's 482 days
R88_CELLS, R88_SCORABLE, R88_IC, IC_TOL = 691_191, 692_711, 0.0217, 0.0005      # R88's printed trees row (cells with a label; its scorable cells; the IC) and (2)'s tolerance
COST_MD5, COST_OLD_MD5 = "6e32193b91ab104bca35a035e507f948", "b4d2224a0e25a5039ccf87a798352587"
DA2 = Path("output/dacost/da2.json")
T_BAR, T_SUGG = 2.39, ab.T_ONE_SIDED
N_SMALL = 2_500
BASE100 = cy.OUT / "fills" / "r100_h1_d10_raw.parquet"       # R100 (B)'s base on the rebuilt rows (CY1's re-execution)
MONEY = ("gate.json", "fills.parquet")


def _md5(p: Path | str) -> str:
    h = hashlib.md5()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def spans() -> dict[str, tuple[pd.Timestamp, pd.Timestamp, pd.Timestamp]]:
    """Per sample: the first decision instant, the instant after its last day, where its two described parts split."""
    a, b, mid = ab.pre_span()
    f5a, f5b = folds.bounds("F5")
    return {"pre": (a, b, mid), "f34": (folds.bounds("F3")[0], folds.bounds("F4")[1], folds.bounds("F4", embargoed=False)[0]), "f5": (f5a, f5b, (f5a + (f5b - f5a) / 2).floor("D"))}


def _days(start: pd.Timestamp, end: pd.Timestamp) -> pd.DatetimeIndex:
    return pd.date_range(start, end - pd.Timedelta(1, "ns"), freq="D")


def name_of(seg: str) -> str:
    return f"r101_{seg}"


# ---- validity (0): the guard ---------------------------------------------------------------------------------------------------------
def guard() -> None:
    """The block exists without DRAFT in its heading; no (R101, ·) ledger row and no gate on disk — once; DA2 has been read."""
    m = re.search(rf"^### {REG} .*$", bt.PLAN.read_text(), flags=re.M) if bt.PLAN.exists() else None
    if not m:
        raise SystemExit(f"no '### {REG} ' block in {bt.PLAN}: write the registration before the read")
    if "DRAFT" in m.group(0):
        raise SystemExit(f"{REG}'s heading says DRAFT: no read before Vadim's word on its text")
    r = pd.read_csv(bt.READS) if bt.READS.exists() else pd.DataFrame(columns=["registration", "fold"])
    if (r["registration"].astype(str) == REG).any() or (OUT / "gate.json").exists():
        raise SystemExit(f"{REG} has been read ({bt.READS} or {OUT / 'gate.json'}): once")
    if not DA2.exists() or json.loads(DA2.read_text()).get("status") != "READ":
        raise SystemExit(f"{REG} is read after DA2: {DA2} does not say READ")


# ---- validity (2): F3+F4's forecast of the frozen file -------------------------------------------------------------------------------
def days_n10(fc: pd.DataFrame) -> int:
    """The days whose 00:00 UTC bar holds a forecast on at least `allbook.MIN_N` names."""
    m = ab.midnight(fc.dropna(subset=["f"]))
    return int((m.groupby("t")["symbol"].nunique() >= ab.MIN_N).sum())


def f34_ok(v: dict) -> bool:
    """Validity (2) on the scoring's own numbers: R88's cells exactly, its IC within the tolerance, the 00:00 days, and R88's build checks."""
    return bool(v["scorable_cells"] == R88_SCORABLE and v["ic_cells"] == R88_CELLS and np.isfinite(v["ic"]) and abs(v["ic"] - R88_IC) <= IC_TOL and v["days_n10"] >= F34_DAYS_MIN
                and v["model_features"] == v["features"] and v["same_names_as_r89"] and not v["features_without_a_cell"] and v["max_abs_d_causal"] in (None, 0.0)
                and v["list_md5"] == LISTS["f34"][1] and v["model_md5"] == ag.MODEL_MD5 and v["first"] == str(spans()["f34"][0]) and v["last"] == str(spans()["f34"][1] - pd.Timedelta(hours=1)))


def score(sources: dict | None = None) -> dict:
    """F3+F4's members scored with the frozen file on R88's own build of them (`allgbm.build`, the 33 inputs). The forecast is kept only
    if validity (2) passes."""
    import lightgbm as lgb
    guard()
    OUT.mkdir(parents=True, exist_ok=True)
    sources = ag.SOURCES if sources is None else sources
    members = LISTS["f34"][0]
    model = lgb.Booster(model_file=str(ag.MODEL_FILE))                     # the FILE is the model: nothing is fitted here
    B = ag.build(members, ag.CONF_FOLDS, sources, folds.bounds(ag.CONF_FOLDS[-1])[1], ag.CONF_START, ag.CONF_GRIDS)
    names_ = [k for _, k in B["src_of"]]
    cols = [i for i, k in enumerate(names_) if k not in ag.DROP88]
    used = [names_[i] for i in cols]
    cov = B["cover"].set_index("feature")
    grid, names = B["grid"], B["names"]
    f = ag.trees_score(model, B["X"], B["scorable"], cols)
    r = ag.ic_row(f, B["z"], B["day"])
    o = pd.DataFrame({"t": np.repeat(grid.to_numpy(), len(names)), "symbol": np.tile(np.asarray(names), len(grid)), "f": f.ravel(), "z": B["z"].ravel()})
    o = o[~np.isnan(o["f"])]
    v = {"registration": REG, "list_md5": _md5(members), "model_md5": _md5(ag.MODEL_FILE), "model_features": int(model.num_feature()), "features": len(used), "same_names_as_r89": used == ag.R89_FEATURES,
         "features_without_a_cell": [k for k in used if int(cov.loc[k, "cells"]) == 0], "max_abs_d_causal": ag._causal(B, sources), "names_scored": len(names), "rows": int(len(grid)),
         "first": str(grid[0]), "last": str(grid[-1]), "scorable_cells": int(B["scorable"].sum()), "ic_cells": int(r["cells"]), "ic_days": int(r["days"]), "ic": float(r["ic"]), "se": float(r["se"]),
         "r88": {"scorable_cells": R88_SCORABLE, "ic_cells": R88_CELLS, "ic": R88_IC, "tolerance": IC_TOL}, "days_n10": days_n10(o), "days_n10_floor": F34_DAYS_MIN}
    v["status"] = "PASS" if f34_ok(v) else "FAIL"
    if v["status"] == "PASS":
        o.to_parquet(FORECAST["f34"][0], index=False)
        v["forecast_md5"] = _md5(FORECAST["f34"][0])
    (OUT / "validity_f34.json").write_text(json.dumps(v, indent=1, default=str))
    print(f"{REG} validity (2): {v['status']} — {v['ic_cells']:,} cells with a label (R88: {R88_CELLS:,}), {v['scorable_cells']:,} scorable (R88: {R88_SCORABLE:,}), IC {v['ic']:+.4f} (R88: {R88_IC:+.4f} ± {IC_TOL}), "
          f"{v['days_n10']} days with a 00:00 bar on ≥ {ab.MIN_N} names (floor {F34_DAYS_MIN}); wrote {OUT}/", flush=True)
    if v["status"] != "PASS":
        print("validity FAIL — the read is void: no forecast is kept, no book is priced", flush=True)
        raise SystemExit(2)
    return v


# ---- validity (1), (2), (4): the files -------------------------------------------------------------------------------------------------
def files_validity(expect: bool = True) -> dict:
    """The three lists, the model file, F5's and PRE's saved forecasts, F3+F4's regenerated one against its own validity file, the
    rebuilt cost file and the old one beside it. `expect=False` (the planted tests): the checksums are recorded, not compared."""
    f34 = json.loads((OUT / "validity_f34.json").read_text()) if (OUT / "validity_f34.json").exists() else {}
    v = {"lists_md5": {s: _md5(LISTS[s][0]) for s in SAMPLES}, "model_md5": _md5(ag.MODEL_FILE), "forecast_md5": {s: _md5(FORECAST[s][0]) if Path(FORECAST[s][0]).exists() else None for s in SAMPLES},
         "f34_validity": f34.get("status"), "f34_forecast_md5_as_scored": f34.get("forecast_md5"),
         "cost_md5": _md5(cost.DAILY_WIDE) if Path(cost.DAILY_WIDE).exists() else None, "cost_old_md5": _md5(cy.BEFORE) if Path(cy.BEFORE).exists() else None, "da2": json.loads(DA2.read_text()).get("verdict") if DA2.exists() else None}
    v["ok"] = bool(not expect or (all(v["lists_md5"][s] == LISTS[s][1] for s in SAMPLES) and v["model_md5"] == ag.MODEL_MD5 and all(v["forecast_md5"][s] == FORECAST[s][1] for s in ("pre", "f5"))
                                  and v["f34_validity"] == "PASS" and v["forecast_md5"]["f34"] is not None and v["forecast_md5"]["f34"] == v["f34_forecast_md5_as_scored"]
                                  and v["cost_md5"] == COST_MD5 and v["cost_old_md5"] == COST_OLD_MD5 and v["da2"] == "STANDS"))
    return v


# ---- validity (3): a sample's book ---------------------------------------------------------------------------------------------------
def check(seg: str, start: pd.Timestamp, end: pd.Timestamp, expect: bool = True):
    """`allbook.forward`'s further validity for a sample: the forecast fills the sample's span, the 00:00 days with n ≥ 10 are the
    registration's count (F3+F4: its floor), every decision at 00:00, every hold a whole number of days."""
    def f(fc: pd.DataFrame, dec: pd.DataFrame) -> dict:
        days = days_n10(fc)
        t = pd.DatetimeIndex(dec["t"])
        at, whole = bool((t == t.floor("D")).all()), bool((dec["hold"] % ab.HOLD == 0).all())
        first, last = fc["t"].min(), fc["t"].max()
        span = bool(len(fc) and first.floor("D") == start and last.floor("D") == end - pd.Timedelta(days=1))
        counted = days == DAYS_N10[seg] if seg in DAYS_N10 else days >= F34_DAYS_MIN
        return {"sample": LABEL[seg], "forecast_first": str(first), "forecast_last": str(last), "forecast_fills_the_span": span, "decision_days_n10": days, "decision_days_as_registered": bool(counted) if expect else None,
                "decisions_at_midnight": at, "holds_whole_days": whole, "ok": bool(at and whole and (not expect or (span and counted)))}
    return f


def book(seg: str, span: tuple, expect: bool = True) -> dict:
    """One sample's read by the registration's Code line: `allbook.forward` with R99's rule on the sample's span, no ledger row of its own."""
    start, end, mid = span
    return ab.forward(FORECAST[seg][0], name=name_of(seg), registration=f"{REG} ({LABEL[seg]})", guard=False, start=start, end=end, mid=mid, rule=ab.positions99, left="left_tenth",
                      check=check(seg, start, end, expect))


def _unmoney() -> None:
    for seg in SAMPLES:
        for k in MONEY:
            (ab.OUT / name_of(seg) / k).unlink(missing_ok=True)


# ---- the pooled row and the gate -------------------------------------------------------------------------------------------------------
def pooled(rows: list[dict]) -> dict:
    """The mean over the samples' positions together; se = √Σ(n_s · se_s)² / Σ n_s — the samples are years apart."""
    n, m, se = (np.array([r[k] for r in rows], dtype=float) for k in ("trades", "mean", "se"))
    N = n.sum()
    if not N or not (np.isfinite(m).all() and np.isfinite(se).all()):
        return {"trades": int(N), "mean": np.nan, "se": np.nan, "t": np.nan, "lo": np.nan, "hi": np.nan}
    mean, s = float((n * m).sum() / N), float(np.sqrt(((n * se) ** 2).sum()) / N)
    return {"trades": int(N), "mean": mean, "se": s, "t": mean / s if s else np.nan, "lo": mean - 1.96 * s, "hi": mean + 1.96 * s}


def verdict101(mean: float, se: float, means: list[float]) -> str:
    """The registration's ONE sentence, one-sided, on the pooled row and the three samples' means."""
    if not (np.isfinite(mean) and np.isfinite(se) and se > 0):
        return "NOT DETECTABLE"
    t, each = mean / se, all(np.isfinite(x) and x > 0 for x in means)
    if mean > 0 and t >= T_BAR and each:
        return "CLEARS"
    if mean > 0 and (T_SUGG <= t < T_BAR or (t >= T_BAR and not each)):
        return "SUGGESTIVE"
    return "FAILS" if mean + 1.96 * se < 0 else "NOT DETECTABLE"


def gate_rows(F: dict[str, pd.DataFrame], S: dict) -> tuple[list[dict], dict, str]:
    """(the three samples' rows by `allbook.hedged_stats`, the pooled row, the gate's word) on fills by sample."""
    rows = [{"sample": LABEL[s], **ab.hedged_stats(F[s], _days(S[s][0], S[s][1]), S[s][2])} for s in SAMPLES]
    p = pooled(rows)
    return rows, p, verdict101(p["mean"], p["se"], [r["mean"] for r in rows])


def _void(v: dict, why: str) -> None:
    _unmoney()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "validity.json").write_text(json.dumps({**v, "status": "FAIL", "why": why}, indent=1, default=str))
    (OUT / "read.md").write_text(f"# {REG} — **VOID**: {why}; no money number was printed or kept (`validity.json`)\n")
    print(f"validity FAIL — {why}; the read is void; wrote {OUT}/", flush=True)
    raise SystemExit(2)


def read(book_=None, expect: bool = True) -> dict:
    guard()
    OUT.mkdir(parents=True, exist_ok=True)
    S = spans()
    v = {"registration": REG, "files": files_validity(expect), "books": {}}
    if not v["files"]["ok"]:
        _void(v, "validity (1) / (2) / (4): a file is not the registration's")
    for seg in SAMPLES:                                                    # silently: a later sample's failure must not leave an earlier one's number printed
        print(f"{LABEL[seg]}: the market, the costs, the book…", flush=True)
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                (book_ or book)(seg, S[seg], expect)
        except SystemExit:
            p = ab.OUT / name_of(seg) / "validity_book.json"
            v["books"][seg] = json.loads(p.read_text()) if p.exists() else None
            _void(v, f"validity (3) failed on {LABEL[seg]} (`{p}`)")
        except BaseException:
            _unmoney()
            raise
        v["books"][seg] = json.loads((ab.OUT / name_of(seg) / "validity_book.json").read_text())
    v["status"] = "PASS"
    (OUT / "validity.json").write_text(json.dumps(v, indent=1, default=str))

    F = {s: pd.read_parquet(ab.OUT / name_of(s) / "fills.parquet") for s in SAMPLES}
    rows, p, word = gate_rows(F, S)
    g = {"registration": REG, "verdict": word, "pooled": p, "samples": rows, "bars": {"t_clears": T_BAR, "t_suggestive": T_SUGG}, "validity": "PASS"}
    (OUT / "gate.json").write_text(json.dumps(g, indent=1, default=str))
    for s in SAMPLES:                                                      # `forward` wrote R91's word on the sample alone: not this registration's gate
        q = ab.OUT / name_of(s) / "gate.json"
        j = json.loads(q.read_text())
        j["r91s_word_on_this_sample_alone_not_the_gate"] = j.pop("verdict", None)
        q.write_text(json.dumps(j, indent=1, default=str))
    bt.READS.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"read_at": f"{pd.Timestamp.now('UTC'):%Y-%m-%d %H:%M} UTC", "registration": REG, "fold": [LABEL[s] for s in SAMPLES], "strategy": "histbook: R99's one-day short book on the members' history, taker, the pooled gate",
                  "params": json.dumps({"tenth": ab.TENTH, "hour_utc": 0, "fund_entry": ab.FUND_ENTRY, "fund_exit": ab.FUND_EXIT, "cap_bars": ab.CAP_BARS, "hedge_bps": ab.HEDGE_BPS, "t_clears": T_BAR,
                                        "cost_md5": v["files"]["cost_md5"], "forecast_md5": v["files"]["forecast_md5"]})}).to_csv(bt.READS, mode="a", header=not bt.READS.exists(), index=False)
    print(f"{REG}: {word} — pooled hedged net − {ab.HEDGE_BPS:g} = {p['mean']:+.1f} bps a position (se {p['se']:.1f}, t {p['t']:+.2f}) on {p['trades']} positions; "
          + "; ".join(f"{r['sample']} {r['mean']:+.1f} (se {r['se']:.1f}, {r['trades']})" for r in rows), flush=True)
    describe()
    return g


# ---- the described rows (deciding nothing) -------------------------------------------------------------------------------------------
def legs(w: pd.DataFrame, keep: set[str], n: int = cy.N) -> pd.Series:
    """`cycost.leg_table` at a notional: half the calibrated spread + the impact at `n`, by (symbol, day), the wide file's own names."""
    w = w[~w["symbol"].astype(str).isin(keep)]
    return pd.Series((w["spread_cal_bps"] / 2 + w[f"imp_{n}"]).to_numpy(), index=pd.MultiIndex.from_arrays([w["symbol"].astype(str).to_numpy(), pd.DatetimeIndex(pd.to_datetime(w["day"], utc=True)).as_unit("ns")]))


def shifted(f: pd.DataFrame, delta: np.ndarray) -> pd.DataFrame:
    g = f.copy()
    for c in ("net_bps", "hedged_net_bps"):
        g[c] = g[c].to_numpy(dtype="float64") + delta
    return g


def variant(label: str, F: dict[str, pd.DataFrame], S: dict) -> dict:
    rows, p, word = gate_rows(F, S)
    return {"row": label, **{r["sample"]: r["mean"] for r in rows}, **{f"{r['sample']} se": r["se"] for r in rows}, "pooled": p["mean"], "se": p["se"], "t": p["t"], "the gate's words on this row": word}


def by_year(f: pd.DataFrame, days: pd.DatetimeIndex, label: str) -> list[dict]:
    t, out = pd.DatetimeIndex(f["t"]), []
    for y in sorted(set(days.year)):
        d = days[days.year == y]
        s = ab.hedged_stats(f[t.year == y], d, d[0])
        out.append({"sample": label, "year": int(y), "days": len(d), "positions": s["trades"], "mean": s["mean"], "se": s["se"], "t": s["t"]})
    return out


def by_tier(F: dict[str, pd.DataFrame], w: pd.DataFrame | None) -> pd.DataFrame:
    """The positions by the entry day's turnover tier (the wide file's dollar volume; a name it does not hold is in the last row)."""
    f = pd.concat([F[s].dropna(subset=["net_bps"]).assign(sample=LABEL[s]) for s in SAMPLES], ignore_index=True)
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


def describe() -> str:
    S = spans()
    F = {s: pd.read_parquet(ab.OUT / name_of(s) / "fills.parquet") for s in SAMPLES}
    g = json.loads((OUT / "gate.json").read_text())
    days = {s: _days(S[s][0], S[s][1]) for s in SAMPLES}
    rows, p, word = gate_rows(F, S)
    same = bool(word == g["verdict"] and np.isclose(p["mean"], g["pooled"]["mean"]) and np.isclose(p["se"], g["pooled"]["se"]))
    x = {s: (F[s].dropna(subset=["net_bps"])["hedged_net_bps"] - ab.HEDGE_BPS) for s in SAMPLES}

    # (a) the money's parts, the exits, the skipped entries, the halves, the years, USDT a day
    parts, why, years, table = [], [], [], []
    for s in SAMPLES:
        pr, bw, _ = ab.book_rows(F[s], days[s], S[s][2])
        vb = json.loads((ab.OUT / name_of(s) / "validity_book.json").read_text())
        f = F[s].dropna(subset=["net_bps"])
        r = next(r for r in rows if r["sample"] == LABEL[s])
        table.append({"sample": LABEL[s], "days": len(days[s]), "positions": r["trades"], "a day": r["trades"] / len(days[s]), "mean": r["mean"], "se": r["se"], "t": r["t"], "lo": r["lo"], "hi": r["hi"],
                      PARTS[s][0]: r["first_half"], PARTS[s][1]: r["last_half"], "USDT a day on 10,000": float(x[s].sum() / len(days[s]))})
        parts.append({"sample": LABEL[s], "hold days mean": float(f["hold"].mean() / ab.HOLD) if len(f) else np.nan, **pr.iloc[0].to_dict(), "entries skipped": json.dumps(vb.get("entries_skipped", {})),
                      "priced share": vb.get("priced_share")})
        why.append(bw.assign(sample=LABEL[s]))
        years += by_year(F[s], days[s], LABEL[s])
    n_days = sum(len(days[s]) for s in SAMPLES)
    table.append({"sample": "POOLED (the gate)", "days": n_days, "positions": p["trades"], "a day": p["trades"] / n_days, "mean": p["mean"], "se": p["se"], "t": p["t"], "lo": p["lo"], "hi": p["hi"],
                  "USDT a day on 10,000": float(sum(x[s].sum() for s in SAMPLES) / n_days)})
    table, parts, why, years = pd.DataFrame(table), pd.DataFrame(parts), pd.concat(why, ignore_index=True), pd.DataFrame(years)

    # (b) the old cost file, (c) 2,500 a side, (d) costs × 1.5
    keep = cy.tape_symbols() if Path(cost.DAILY).exists() else set()
    w_new = pd.read_parquet(cost.DAILY_WIDE) if Path(cost.DAILY_WIDE).exists() else None
    w_old = pd.read_parquet(cy.BEFORE) if Path(cy.BEFORE).exists() else None
    var, arith = [variant("the gate: 10,000 a side, the rebuilt rows", F, S)], {}
    for label, wf, n in ((f"(b) the OLD cost file ({cy.BEFORE})", w_old, cy.N), (f"(c) {N_SMALL:,} a side (the rebuilt rows' imp_{N_SMALL}; the twelve's own legs unchanged)", w_new, N_SMALL)):
        if w_new is None or wf is None or f"imp_{n}" not in wf:
            arith[label] = "not available: a cost file is not on disk"
            continue
        stored, other = legs(w_new, keep), legs(wf, keep, n)
        G, ok = {}, True
        for s in SAMPLES:
            G[s], a = cy.reprice(F[s], stored, other, keep)
            arith.setdefault(label, {})[LABEL[s]] = {"wide_positions": a["wide_positions"], "stored_cost_reproduced_max_dev_bps": a["old_file_max_dev_bps"], "unmatched": a["old_file_unmatched"] + a["new_file_unmatched"],
                                                    "other_cost_stored": a["other_old_mean"], "other_cost_here": a["other_new_mean"], "ok": a["ok"]}
            ok &= a["ok"]
        if ok:
            var.append(variant(label, G, S))
    var.append(variant("(d) the spread and impact × 1.5", {s: shifted(F[s], -0.5 * F[s]["other_cost_bps"].to_numpy(dtype="float64")) for s in SAMPLES}, S))
    var = pd.DataFrame(var)

    # (e) by tier, (g) the twelve
    tiers = by_tier(F, w_new)
    allf = pd.concat([F[s].dropna(subset=["net_bps"]) for s in SAMPLES], ignore_index=True)
    twelve = float(allf["symbol"].astype(str).isin(keep).mean()) if len(allf) and keep else np.nan

    # (f) R100 (B)'s base beside, and the one-day short book's whole history: members + the next sixty, day-clustered within a period
    whole = []
    if BASE100.exists():
        b = pd.read_parquet(BASE100)
        per, both = [], []
        for s in SAMPLES:
            bs = b[b["seg"] == s]
            t = pd.DatetimeIndex(pd.to_datetime(pd.concat([bs["t"], F[s]["t"]]), utc=True)).floor("D")
            d = pd.date_range(min(t.min(), days[s][0]), max(t.max(), days[s][-1]), freq="D")
            per.append({"sample": LABEL[s], **ab.hedged_stats(bs, d, S[s][2])})
            both.append({"sample": LABEL[s], **ab.hedged_stats(pd.concat([F[s], bs], ignore_index=True), d, S[s][2])})
        for label, rr in (("R100 (B)'s base: the next sixty, the rebuilt rows", per), ("the members and the next sixty together (120 names)", both)):
            q = pooled(rr)
            whole.append({"row": label, **{r["sample"]: r["mean"] for r in rr}, "positions": q["trades"], "pooled": q["mean"], "se": q["se"], "t": q["t"]})
    whole = pd.DataFrame(whole)

    f34 = next(r for r in rows if r["sample"] == "F3+F4")
    weak = bool(word == "CLEARS" and f34["mean"] < f34["se"])
    for name, d in (("samples", table), ("parts", parts), ("by_exit", why), ("by_year", years), ("variants", var), ("by_tier", tiers), ("whole_history", whole)):
        d.to_csv(OUT / f"{name}.csv", index=False)
    show = lambda d_, k_=2: d_.round(k_).to_markdown(index=False)                # noqa: E731
    md = [f"# {REG} — R99's frozen one-day short book, read once on the members' history (taker, the rebuilt cost rows)\n",
          f"generated {pd.Timestamp.now('UTC'):%Y-%m-%d %H:%M} UTC · validity PASS (`validity.json`, `validity_f34.json`) · these rows equal the gate on disk: {same}\n",
          "\nWords: a *position* is one coin sold short at 00:05 UTC with 10,000 USDT and bought back at a later 00:05. The number is what it earns against the equal-weight basket of the sample's other "
          "coins, after the fee (5 bps a side), the coin's own half-spread and impact, its funding and 4 bps for the hedge's legs — bps of 10,000, so 1 bp = 1 USDT a position. se: day-clustered.\n",
          f"\n## The gate — **{word}**: the pooled mean {p['mean']:+.1f} bps a position (se {p['se']:.1f}, t {p['t']:+.2f}; the bar {T_BAR}, each sample positive) on {p['trades']:,} positions; "
          + "; ".join(f"{r['sample']} {r['mean']:+.1f} (se {r['se']:.1f}, t {r['t']:+.2f})" for r in rows) + "\n",
          *([f"\n**F3+F4's own mean is under one of its se ({f34['mean']:+.1f} against {f34['se']:.1f}) — the registration's sentence for a pooled CLEARS.**\n"] if weak else []),
          show(table), "\n",
          f"\n## Printed apart, deciding nothing — F3+F4's members alone: {f34['mean']:+.1f} bps a position (se {f34['se']:.1f}, t {f34['t']:+.2f}) on {f34['trades']:,} positions; "
          f"F3 {f34['first_half']:+.1f}, F4 {f34['last_half']:+.1f}\n",
          "\n## Described (decides nothing)\n", "\n### (a) The money's parts (bps a position)\n", show(parts), "\n", "\n### (a) By exit clause\n", show(why), "\n", "\n### (a) By calendar year\n", show(years), "\n",
          "\n### (b), (c), (d) The same positions on other costs\n", show(var), "\n", "```\n", json.dumps(arith, indent=1, default=str), "\n```\n",
          "\n### (e) By the entry day's turnover tier (the three samples together)\n", show(tiers, 3), "\n",
          "\n### (f) The next sixty beside, and the one-day short book's whole history\n", show(whole) if len(whole) else "not available: R100 (B)'s re-priced fills are not on disk", "\n",
          f"\n### (g) The share of the positions on coins of the twelve: {twelve:.3f}\n",
          "\nThe per-sample folders `output/allbook/r101_<sample>/` hold the fills, the skipped entries and the book's validity; their `gate.json` carries R91's word on the sample alone, renamed — not this gate.\n"]
    (OUT / "read.md").write_text("\n".join(md))
    print("\n".join(md), flush=True)
    return "\n".join(md)


def main(action: str) -> None:
    {"score": score, "read": read, "describe": describe}[action]()
