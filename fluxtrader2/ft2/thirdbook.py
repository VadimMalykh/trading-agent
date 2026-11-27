"""R102 (docs/PLAN.md §8, registered 2026-11-27 on Vadim's "R102"; P8 decision DB1): the frozen trees and R99's frozen ONE-DAY short book
read ONCE on the THIRD SIXTY (the screener's ranks 121–180; F3+F4 and F5's coins) — (A) the ranking, (B) the money after a taker's
costs; the gate on the third sixty ALONE.

Nothing of the model or the rule is written here: a segment's cells are `allgbm.build` with the third list as the members (so every
input is a rank among the bar's third-sixty cells and the label is against their mean — `next60`'s (A)), the forecast is the FROZEN
file's, the positions are `allbook.positions99`, a segment's book is `allbook.forward`, its statistic `allbook.hedged_stats`. This
module adds the guard, the validity, the two gates' words, the broad book's row and the described rows. Written after the
registration's commit (bc415e8), tested on planted cells and fills only.

  read      ONE silent pass: validity (0), (1), (4); the two builds with validity (2); the forecasts; the two books with validity (3).
            A failure anywhere removes every forecast and money file and exits 2 — no IC and no money number is printed or kept
            before the last check. Then (A)'s gate, (B)'s gate, the ledger rows (R102, F3+F4) and (R102, F5), `describe`.
            → output/thirdbook/r102/{validity,a,gate}.json, forecast_<seg>.parquet, read.md; output/allbook/r102_<seg>/
  describe  the described rows from the saved files (deciding nothing); the pre-history's third sixty apart (`apart`, inside `read`)."""
from __future__ import annotations

import contextlib
import io
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from . import allbook as ab, allgbm as ag, backtest as bt, cost, cxcost as cx, cycost as cy, folds, histbook as hb, next60 as n6, third60data as t6, universe

REG = "R102"
OUT = Path("output/thirdbook/r102")
SAMPLE, APART = ("f34", "f5"), "pre"
LABEL = {"pre": "PRE", "f34": "F3+F4", "f5": "F5"}
PARTS = {"f34": ("F3", "F4"), "f5": ("F5 to 2026-05-09", "F5 from 2026-05-10")}
LISTS = {"pre": t6.LISTS["pre"], "f34": t6.LISTS["f34"], "f5": t6.F5_COINS_CSV}
SCORABLE = {"pre": 114_739, "f34": 693_279, "f5": 339_836}                        # the cover's (2026-11-27, `output/allgbm/cover_third60_*/`)
LABEL_END = {"pre": pd.Timestamp("2023-05-01", tz="UTC"), "f34": pd.Timestamp("2026-01-01", tz="UTC"), "f5": pd.Timestamp("2026-09-15", tz="UTC")}
DAYS_MIN = {"f34": 470, "f5": 245}                                                # validity (3): of 483 and 255 decision days
COST_MD5 = "af948d10f6ef409c40832cd46a42e2dc"                                     # CY1's rebuilt file plus DB1's rows
T_BAR = ab.T_ONE_SIDED                                                            # 1.645: (B)'s bar on the third sixty alone
T_BROAD = 2.39                                                                    # printed beside the broad book's row; decides nothing
N_SMALL = 2_500
FILLS101 = {s: ("r101_" + s) for s in ("pre", "f34", "f5")}                       # under `allbook.OUT`
MONEY = ("gate.json", "fills.parquet")
UNIVERSES = ("the members (R101)", "the next sixty (R100 (B)'s base)", "the third sixty (R102)")


def name_of(seg: str) -> str:
    return f"r102_{seg}"


def forecast_of(seg: str) -> Path:
    return OUT / f"forecast_{seg}.parquet"


def earlier_lists() -> list[tuple[Path, pd.Timestamp]]:
    """The member lists and the next-sixty lists, each with the instant its segment ends: no scored cell may be one of theirs."""
    ends = (universe.PRE_END, folds.bounds("F2")[1], folds.bounds("F4")[1], folds.bounds("F5")[1])
    nxt = (n6.LISTS["pre"], n6.LISTS["f12"], n6.LISTS["f34"], n6.HERE / "screen_next60_f5.csv")
    return [*n6.member_lists(), *zip(nxt, ends)]


def seg_args(seg: str) -> dict:
    """`allgbm.build`'s arguments for a segment — the cover's own (`next60data.cover` on the third lists)."""
    return {"pre": dict(members=LISTS["pre"], fold_names=(), end=universe.PRE_END, start=ag.PRE_START, grids_start=ag.PRE_GRIDS, span=ag.PRE_SPAN),
            "f34": dict(members=LISTS["f34"], fold_names=ag.CONF_FOLDS, end=folds.bounds("F4")[1], start=ag.CONF_START, grids_start=ag.CONF_GRIDS, span=None),
            "f5": dict(members=LISTS["f5"], fold_names=("F5",), end=folds.bounds("F5")[1], start=ag.F5_START, grids_start=ag.F5_GRIDS, span=None)}[seg]


# ---- validity (0): the guard ---------------------------------------------------------------------------------------------------------
def guard() -> None:
    """The block exists without DRAFT in its heading; no (R102, ·) ledger row, no (A) or gate file on disk — once."""
    m = re.search(rf"^### {REG} .*$", bt.PLAN.read_text(), flags=re.M) if bt.PLAN.exists() else None
    if not m:
        raise SystemExit(f"no '### {REG} ' block in {bt.PLAN}: write the registration before the read")
    if "DRAFT" in m.group(0):
        raise SystemExit(f"{REG}'s heading says DRAFT: no read before Vadim's word on its text")
    r = pd.read_csv(bt.READS) if bt.READS.exists() else pd.DataFrame(columns=["registration", "fold"])
    if (r["registration"].astype(str) == REG).any() or (OUT / "gate.json").exists() or (OUT / "a.json").exists():
        raise SystemExit(f"{REG} has been read ({bt.READS} or {OUT}): once")


# ---- validity (1), (4): the files ----------------------------------------------------------------------------------------------------
def files_validity(expect: bool = True) -> dict:
    """The third lists and the model file by md5, the cost file by md5, R101's and R100 (B)'s saved fills present. `expect=False`
    (the planted tests): the checksums are recorded, not compared."""
    lists = {p.name: hb._md5(p) for p in (*t6.LISTS.values(), t6.F5_COINS_CSV)} if expect else {}
    fills = {**{k: (ab.OUT / v / "fills.parquet").exists() for k, v in FILLS101.items()}, "r100_base": Path(hb.BASE100).exists()}
    v = {"lists_md5": lists, "model_md5": hb._md5(ag.MODEL_FILE), "cost_md5": hb._md5(cost.DAILY_WIDE) if Path(cost.DAILY_WIDE).exists() else None, "earlier_fills_present": fills}
    v["ok"] = bool(all(fills.values()) and (not expect or (lists == t6.LISTS_MD5 and v["model_md5"] == ag.MODEL_MD5 and v["cost_md5"] == COST_MD5)))
    return v


# ---- validity (2): a segment's build -------------------------------------------------------------------------------------------------
def build_seg(seg: str, sources: dict | None = None, expect: bool = True, lists: list | None = None) -> dict:
    """One segment's cells with validity (2) and what the scoring needs (`next60.build_seg`'s form on the third lists)."""
    sources = ag.SOURCES if sources is None else sources
    a = seg_args(seg)
    B = ag.build(a["members"], a["fold_names"], sources, a["end"], a["start"], a["grids_start"], a["span"])
    names_ = [k for _, k in B["src_of"]]
    cols = [i for i, k in enumerate(names_) if k not in ag.DROP88]
    used = [names_[i] for i in cols]
    cov = B["cover"].set_index("feature")
    absent = [k for k in used if int(cov.loc[k, "cells"]) == 0]
    grid, names, sc = B["grid"], B["names"], B["scorable"]
    lists = earlier_lists() if lists is None else lists
    mc = n6.member_cells(lists, names, grid)
    late = int((~np.isnan(B["z"]) & B["cell"] & np.asarray(B["t_end"] > LABEL_END[seg])[:, None]).sum())
    v = {"names": len(names), "rows": int(len(grid)), "first": str(grid[0]), "last": str(grid[-1]), "features": used, "same_names_as_r89": used == ag.R89_FEATURES if expect else None,
         "scorable_cells": int(sc.sum()), "scorable_as_the_cover": int(sc.sum()) == SCORABLE[seg] if expect else None, "cells_on_an_earlier_list": int((sc & mc).sum()),
         "max_abs_d_causal": ag._causal(B, sources), "labels_ending_after_the_segment": late, "features_without_a_cell": absent}
    v["ok"] = seg_ok(v)
    hourly = [names_.index(k) for k in n6.HOURLY if k in names_]
    has_hourly = (~np.isnan(B["X"][:, :, hourly])).any(-1) if hourly else np.zeros(sc.shape, dtype=bool)
    ever = n6._ever_members(lists)
    out = {"seg": seg, "v": v, "grid": grid, "names": names, "scorable": sc, "Xs": B["X"][sc][:, cols], "z": B["z"], "y": B["y"], "day": (grid.floor("D") - n6.ORIGIN).days.to_numpy(),
           "has_hourly": has_hourly, "never": np.array([c not in ever for c in names]), "starts": B["starts"], "block": B["block"]}
    del B
    return out


def seg_ok(v: dict) -> bool:
    """Validity (2) of a sample segment: R89's 33 inputs by name and order, each with a cell, the cover's scorable cells exactly, the
    candle features causal, no cell of an earlier list, no label past the segment."""
    return bool(v["cells_on_an_earlier_list"] == 0 and v["max_abs_d_causal"] in (None, 0.0) and v["labels_ending_after_the_segment"] == 0 and not v["features_without_a_cell"]
                and all(v[k] in (None, True) for k in ("same_names_as_r89", "scorable_as_the_cover")))


def frame(S: dict, f: np.ndarray) -> pd.DataFrame:
    o = pd.DataFrame({"t": np.repeat(S["grid"].to_numpy(), len(S["names"])), "symbol": np.tile(np.asarray(S["names"]), len(S["grid"])), "f": f.ravel(), "z": S["z"].ravel()})
    return o[~np.isnan(o["f"])]


# ---- (A): the ranking ----------------------------------------------------------------------------------------------------------------
def gate_a(S: dict, F: dict) -> dict:
    """R87's pooled IC over the two segments together and R89's sentence with both segments > 0 (`next60.pooled_ic`, `verdict100`)."""
    r = n6.pooled_ic([(F[k], S[k]["z"], S[k]["day"]) for k in SAMPLE])
    per = {k: ag.ic_row(F[k], S[k]["z"], S[k]["day"] - S[k]["day"].min()) for k in SAMPLE}
    return {"verdict": n6.verdict100(r["ic"], r["se"], r["t"], [per[k]["ic"] for k in SAMPLE]), **{k: (float(x) if isinstance(x, (float, np.floating)) else x) for k, x in r.items()},
            "segments": {LABEL[k]: per[k] for k in SAMPLE}, "bars": {"taker": ag.BAR_TAKER, "maker": ag.BAR_MAKER, "t_one_sided": ag.T_ONE_SIDED}}


def a_rows(S: dict, F: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Described (f): (A) by segment (`next60._seg_rows`) and by block."""
    rows, blocks = [], []
    for k, s in S.items():
        rows += n6._seg_rows(s, F[k])[0]
        day = s["day"] - s["day"].min()
        for b in np.unique(s["block"]):
            blocks.append({"seg": LABEL[k], "block": str(pd.Timestamp(s["starts"][b]).date()), "names": int(s["scorable"][s["block"] == b].any(0).sum()), **ag.ic_row(F[k], s["z"], day, s["block"] == b)})
    return pd.DataFrame(rows), pd.DataFrame(blocks)


# ---- (B): the books ------------------------------------------------------------------------------------------------------------------
def check(seg: str, start: pd.Timestamp, end: pd.Timestamp, expect: bool = True):
    """`allbook.forward`'s further validity for a segment: every decision at 00:00, every hold whole days, the forecast fills the
    span and the 00:00 days with n ≥ 10 reach the registration's floor."""
    def f(fc: pd.DataFrame, dec: pd.DataFrame) -> dict:
        days = hb.days_n10(fc)
        t = pd.DatetimeIndex(dec["t"])
        at, whole = bool((t == t.floor("D")).all()), bool((dec["hold"] % ab.HOLD == 0).all())
        first, last = fc["t"].min(), fc["t"].max()
        span = bool(len(fc) and first.floor("D") == start and last.floor("D") == end - pd.Timedelta(days=1))
        enough = days >= DAYS_MIN[seg] if seg in DAYS_MIN else None
        return {"sample": LABEL[seg], "forecast_first": str(first), "forecast_last": str(last), "forecast_fills_the_span": span, "decision_days_n10": days, "decision_days_floor": DAYS_MIN.get(seg),
                "decisions_at_midnight": at, "holds_whole_days": whole, "ok": bool(at and whole and (not expect or seg not in DAYS_MIN or (span and enough)))}
    return f


def book(seg: str, span: tuple, expect: bool = True) -> dict:
    start, end, mid = span
    return ab.forward(forecast_of(seg), name=name_of(seg), registration=f"{REG} ({LABEL[seg]})", guard=False, start=start, end=end, mid=mid, rule=ab.positions99, left="left_tenth",
                      check=check(seg, start, end, expect))


def verdict102(mean: float, se: float, means: list[float]) -> str:
    """(B)'s ONE sentence, one-sided, on the third sixty alone."""
    if not (np.isfinite(mean) and np.isfinite(se) and se > 0):
        return "NOT DETECTABLE"
    t, each = mean / se, all(np.isfinite(x) and x > 0 for x in means)
    if mean > 0:
        return "REPLICATES" if t >= T_BAR and each else "LEANS"
    return "FAILS" if mean + 1.96 * se < 0 else "NOT DETECTABLE"


def gate_rows(F: dict, S: dict, segs=SAMPLE) -> tuple[list[dict], dict, str]:
    rows = [{"sample": LABEL[s], **ab.hedged_stats(F[s], hb._days(S[s][0], S[s][1]), S[s][2])} for s in segs]
    p = hb.pooled(rows)
    return rows, p, verdict102(p["mean"], p["se"], [r["mean"] for r in rows])


def licensed(word: str, ic: float) -> str:
    """The Licenses line's sentence for the two gates' words."""
    if word == "REPLICATES":
        return ("the paper book of this rule on the screener's top 180 is put before Vadim; a registration extending R99's March read to F6's next and third sixty may be written for his word"
                if np.isfinite(ic) and ic > 0 else "nothing: (B) replicates with (A)'s pooled IC not positive — money without a ranking is not this model's")
    if word == "LEANS":
        return "nothing is built; the broad book's row is quoted as described"
    return "the rule's history is the 120 names; the third tier is closed for it"


def _unmoney(segs=(*SAMPLE, APART)) -> None:
    for seg in segs:
        forecast_of(seg).unlink(missing_ok=True)
        for k in MONEY:
            (ab.OUT / name_of(seg) / k).unlink(missing_ok=True)


def _void(v: dict, why: str) -> None:
    _unmoney()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "validity.json").write_text(json.dumps({**v, "status": "FAIL", "why": why}, indent=1, default=str))
    (OUT / "read.md").write_text(f"# {REG} — **VOID**: {why}; no IC and no money number was printed or kept (`validity.json`)\n")
    print(f"validity FAIL — {why}; the read is void; wrote {OUT}/", flush=True)
    raise SystemExit(2)


def read(build_=None, book_=None, model=None, expect: bool = True, apart_: bool = True) -> dict:
    guard()
    OUT.mkdir(parents=True, exist_ok=True)
    spans = hb.spans()
    v = {"registration": REG, "files": files_validity(expect), "segments": {}, "books": {}}
    if not v["files"]["ok"]:
        _void(v, "validity (1) / (4): a file is not the registration's")
    if model is None:
        import lightgbm as lgb
        model = lgb.Booster(model_file=str(ag.MODEL_FILE))                 # the FILE is the model: nothing is fitted
    v["model_features"] = int(model.num_feature())
    S, F = {}, {}
    try:
        for seg in SAMPLE:
            print(f"{LABEL[seg]}: the cells…", flush=True)
            with contextlib.redirect_stdout(io.StringIO()):
                S[seg] = build_(seg) if build_ else build_seg(seg, expect=expect)
            v["segments"][seg] = {a: b for a, b in S[seg]["v"].items() if a != "features"}
            if not S[seg]["v"]["ok"] or v["model_features"] != len(S[seg]["v"]["features"]):
                _void(v, f"validity (2) failed on {LABEL[seg]}")
        for seg in SAMPLE:                                                 # the forecasts: files for the books, no number printed
            F[seg] = n6.score(S[seg], model)
            frame(S[seg], F[seg]).to_parquet(forecast_of(seg), index=False)
        for seg in SAMPLE:                                                 # silently: a later segment's failure must not leave a number printed
            print(f"{LABEL[seg]}: the market, the costs, the book…", flush=True)
            try:
                with contextlib.redirect_stdout(io.StringIO()):
                    (book_ or book)(seg, spans[seg], expect)
            except SystemExit:
                p = ab.OUT / name_of(seg) / "validity_book.json"
                v["books"][seg] = json.loads(p.read_text()) if p.exists() else None
                _void(v, f"validity (3) failed on {LABEL[seg]} (`{p}`)")
            v["books"][seg] = json.loads((ab.OUT / name_of(seg) / "validity_book.json").read_text())
    except SystemExit:
        raise
    except BaseException:
        _unmoney()
        raise
    v["status"] = "PASS"
    (OUT / "validity.json").write_text(json.dumps(v, indent=1, default=str))

    a = gate_a(S, F)
    a["forecast_md5"] = {seg: hb._md5(forecast_of(seg)) for seg in SAMPLE}
    (OUT / "a.json").write_text(json.dumps(a, indent=1, default=str))
    B = {s: pd.read_parquet(ab.OUT / name_of(s) / "fills.parquet") for s in SAMPLE}
    rows, p, word = gate_rows(B, spans)
    g = {"registration": REG, "verdict": word, "third_sixty": p, "segments": rows, "bar": T_BAR, "a_verdict": a["verdict"], "a_ic": a["ic"], "licenses": licensed(word, a["ic"]), "validity": "PASS"}
    (OUT / "gate.json").write_text(json.dumps(g, indent=1, default=str))
    for s in SAMPLE:                                                       # `forward` wrote R91's word on the segment alone: not this registration's gate
        q = ab.OUT / name_of(s) / "gate.json"
        j = json.loads(q.read_text())
        j["r91s_word_on_this_segment_alone_not_the_gate"] = j.pop("verdict", None)
        q.write_text(json.dumps(j, indent=1, default=str))
    bt.READS.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"read_at": f"{pd.Timestamp.now('UTC'):%Y-%m-%d %H:%M} UTC", "registration": REG, "fold": [LABEL[s] for s in SAMPLE],
                  "strategy": "thirdbook: the frozen trees (A) and R99's one-day short book (B) on the third sixty, taker; the gate on the third sixty alone",
                  "params": json.dumps({"tenth": ab.TENTH, "hour_utc": 0, "fund_entry": ab.FUND_ENTRY, "fund_exit": ab.FUND_EXIT, "cap_bars": ab.CAP_BARS, "hedge_bps": ab.HEDGE_BPS, "t_bar": T_BAR,
                                        "model_md5": v["files"]["model_md5"], "cost_md5": v["files"]["cost_md5"], "forecast_md5": a["forecast_md5"]})}).to_csv(
        bt.READS, mode="a", header=not bt.READS.exists(), index=False)
    print(f"{REG} (A): {a['verdict']} — pooled IC {a['ic']:+.4f} (se {a['se']:.4f}, t {a['t']:+.2f}; " + ", ".join(f"{k} {x['ic']:+.4f}" for k, x in a["segments"].items()) + ")", flush=True)
    print(f"{REG} (B): {word} — the third sixty's hedged net − {ab.HEDGE_BPS:g} = {p['mean']:+.1f} bps a position (se {p['se']:.1f}, t {p['t']:+.2f}) on {p['trades']} positions; "
          + "; ".join(f"{r['sample']} {r['mean']:+.1f} (se {r['se']:.1f}, {r['trades']})" for r in rows), flush=True)
    try:                                                                   # the described rows decide nothing: a defect in them must not cost the read
        tab, blocks = a_rows(S, F)
        tab.to_csv(OUT / "a_rows.csv", index=False)
        blocks.to_csv(OUT / "a_by_block.csv", index=False)
    except Exception:                                                      # noqa: BLE001
        import traceback
        traceback.print_exc()
    del S, F
    if apart_:
        apart(model, expect)
    describe()
    return g


# ---- described (e): the pre-history's third sixty, apart -----------------------------------------------------------------------------
def apart(model, expect: bool = True, build_=None, book_=None) -> dict:
    """The pre-history's third sixty — in no gate and no pooled row: the IC and R99's book, whatever they yield. A failure here is said
    and costs the read nothing."""
    o: dict = {"sample": LABEL[APART]}
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            s = build_(APART) if build_ else build_seg(APART, expect=False)
        f = n6.score(s, model)
        o["ic"] = ag.ic_row(f, s["z"], s["day"] - s["day"].min())
        o["build"] = {k: s["v"][k] for k in ("names", "scorable_cells", "features_without_a_cell", "cells_on_an_earlier_list")}
        frame(s, f).to_parquet(forecast_of(APART), index=False)
        span = hb.spans()[APART]
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                (book_ or book)(APART, span, False)
            fl = pd.read_parquet(ab.OUT / name_of(APART) / "fills.parquet")
            o["book"] = ab.hedged_stats(fl, hb._days(span[0], span[1]), span[2])
        except SystemExit:
            p = ab.OUT / name_of(APART) / "validity_book.json"
            o["book"] = {"void": json.loads(p.read_text()) if p.exists() else None}
    except Exception as e:                                                 # noqa: BLE001
        import traceback
        traceback.print_exc()
        o["failed"] = repr(e)
    (OUT / "apart_pre.json").write_text(json.dumps(o, indent=1, default=str))
    return o


# ---- the broad book and the described rows (deciding nothing) --------------------------------------------------------------------------
def broad(F: dict, S: dict) -> pd.DataFrame:
    """The three universes together: R101's saved fills, R100 (B)'s base re-priced, this read's — day-clustered across the universes
    within a period, pooled over the periods; and each universe's own row."""
    base = pd.read_parquet(hb.BASE100)
    U = {UNIVERSES[0]: {s: pd.read_parquet(ab.OUT / FILLS101[s] / "fills.parquet") for s in FILLS101}, UNIVERSES[1]: {s: base[base["seg"] == s] for s in FILLS101}, UNIVERSES[2]: F}
    out = []
    for label, parts in (*U.items(), ("the three together (180 names; 120 on the pre-history)", None)):
        rr = []
        for s in FILLS101:
            fs = [u[s] for u in U.values() if s in u] if parts is None else ([parts[s]] if s in parts else [])
            if not fs:
                continue
            f = pd.concat(fs, ignore_index=True)
            t = pd.DatetimeIndex(pd.to_datetime(f["t"], utc=True)).floor("D")
            days = hb._days(S[s][0], S[s][1])
            d = pd.date_range(min(t.min(), days[0]), max(t.max(), days[-1]), freq="D") if len(t) else days
            rr.append({"sample": LABEL[s], **ab.hedged_stats(f, d, S[s][2])})
        q = hb.pooled(rr)
        out.append({"row": label, **{r["sample"]: r["mean"] for r in rr}, "positions": q["trades"], "pooled": q["mean"], "se": q["se"], "t": q["t"]})
    return pd.DataFrame(out)


def variant(label: str, F: dict, S: dict) -> dict:
    rows, p, word = gate_rows(F, S)
    return {"row": label, **{r["sample"]: r["mean"] for r in rows}, **{f"{r['sample']} se": r["se"] for r in rows}, "third sixty": p["mean"], "se": p["se"], "t": p["t"], "the gate's words on this row": word}


def by_tier(F: dict, w: pd.DataFrame | None) -> pd.DataFrame:
    """The positions by the entry day's turnover tier (the wide file's dollar volume), per segment and together."""
    f = pd.concat([F[s].dropna(subset=["net_bps"]).assign(sample=LABEL[s]) for s in SAMPLE], ignore_index=True)
    f["symbol"], f["day"] = f["symbol"].astype(str), pd.DatetimeIndex(pd.to_datetime(f["entry_t"], utc=True)).floor("D").as_unit("ns")
    if w is None:
        f["dollar_vol"] = np.nan
    else:
        w = w[["symbol", "day", "dollar_vol"]].assign(symbol=lambda x: x["symbol"].astype(str), day=lambda x: pd.DatetimeIndex(pd.to_datetime(x["day"], utc=True)).as_unit("ns"))
        f = f.merge(w.drop_duplicates(["symbol", "day"]), on=["symbol", "day"], how="left")
    f["tier"] = pd.cut(f["dollar_vol"], cx.TIER_EDGES, labels=cx.TIER_LABELS, right=False).astype(object).where(f["dollar_vol"].notna(), "no wide row")
    f["x"], f["G"] = f["hedged_net_bps"] - ab.HEDGE_BPS, f["hedged_bps"] + f["funding_bps"]
    order = [*cx.TIER_LABELS, "no wide row"]
    parts = []
    for label, d in (*((LABEL[s], f[f["sample"] == LABEL[s]]) for s in SAMPLE), ("together", f)):
        g = d.groupby("tier").agg(positions=("x", "size"), G=("G", "mean"), other_cost=("other_cost_bps", "mean"), net=("x", "mean")).reindex(order).dropna(subset=["positions"])
        parts.append(g.assign(share=lambda x: x["positions"] / x["positions"].sum()).reset_index().assign(sample=label))
    return pd.concat(parts, ignore_index=True)[["sample", "tier", "positions", "share", "G", "other_cost", "net"]]


def describe() -> str:
    S = hb.spans()
    F = {s: pd.read_parquet(ab.OUT / name_of(s) / "fills.parquet") for s in SAMPLE}
    g, a = json.loads((OUT / "gate.json").read_text()), json.loads((OUT / "a.json").read_text())
    days = {s: hb._days(S[s][0], S[s][1]) for s in SAMPLE}
    rows, p, word = gate_rows(F, S)
    same = bool(word == g["verdict"] and np.isclose(p["mean"], g["third_sixty"]["mean"]) and np.isclose(p["se"], g["third_sixty"]["se"]))
    x = {s: (F[s].dropna(subset=["net_bps"])["hedged_net_bps"] - ab.HEDGE_BPS) for s in SAMPLE}

    # (a) the money's parts, the exits, the skipped entries, the halves, the years, USDT a day
    parts, why, years, table = [], [], [], []
    for s in SAMPLE:
        pr, bw, _ = ab.book_rows(F[s], days[s], S[s][2])
        vb = json.loads((ab.OUT / name_of(s) / "validity_book.json").read_text())
        f = F[s].dropna(subset=["net_bps"])
        r = next(r for r in rows if r["sample"] == LABEL[s])
        table.append({"sample": LABEL[s], "days": len(days[s]), "positions": r["trades"], "a day": r["trades"] / len(days[s]), "mean": r["mean"], "se": r["se"], "t": r["t"], "lo": r["lo"], "hi": r["hi"],
                      "first part": r["first_half"], "last part": r["last_half"], "the parts": " / ".join(PARTS[s]), "USDT a day on 10,000": float(x[s].sum() / len(days[s]))})
        parts.append({"sample": LABEL[s], "hold days mean": float(f["hold"].mean() / ab.HOLD) if len(f) else np.nan, **pr.iloc[0].to_dict(), "entries skipped": json.dumps(vb.get("entries_skipped", {})),
                      "priced share": vb.get("priced_share")})
        why.append(bw.assign(sample=LABEL[s]))
        years += hb.by_year(F[s], days[s], LABEL[s])
    n_days = sum(len(days[s]) for s in SAMPLE)
    table.append({"sample": "THE THIRD SIXTY (the gate)", "days": n_days, "positions": p["trades"], "a day": p["trades"] / n_days, "mean": p["mean"], "se": p["se"], "t": p["t"], "lo": p["lo"], "hi": p["hi"],
                  "USDT a day on 10,000": float(sum(x[s].sum() for s in SAMPLE) / n_days)})
    table, parts, why, years = pd.DataFrame(table), pd.DataFrame(parts), pd.concat(why, ignore_index=True), pd.DataFrame(years)

    # (b) 2,500 a side, (c) costs × 1.5
    keep = cy.tape_symbols() if Path(cost.DAILY).exists() else set()
    w = pd.read_parquet(cost.DAILY_WIDE) if Path(cost.DAILY_WIDE).exists() else None
    var, arith = [variant("the gate: 10,000 a side, the rebuilt rows", F, S)], {}
    label = f"(b) {N_SMALL:,} a side (the rebuilt rows' imp_{N_SMALL})"
    if w is None or f"imp_{N_SMALL}" not in w:
        arith[label] = "not available: the cost file is not on disk"
    else:
        stored, other = hb.legs(w, keep), hb.legs(w, keep, N_SMALL)
        G, ok = {}, True
        for s in SAMPLE:
            G[s], r_ = cy.reprice(F[s], stored, other, keep)
            arith.setdefault(label, {})[LABEL[s]] = {"wide_positions": r_["wide_positions"], "stored_cost_reproduced_max_dev_bps": r_["old_file_max_dev_bps"], "unmatched": r_["old_file_unmatched"] + r_["new_file_unmatched"],
                                                    "other_cost_stored": r_["other_old_mean"], "other_cost_here": r_["other_new_mean"], "ok": r_["ok"]}
            ok &= r_["ok"]
        if ok:
            var.append(variant(label, G, S))
    var.append(variant("(c) the spread and impact × 1.5", {s: hb.shifted(F[s], -0.5 * F[s]["other_cost_bps"].to_numpy(dtype="float64")) for s in SAMPLE}, S))
    var = pd.DataFrame(var)
    tiers = by_tier(F, w)                                                  # (d)
    try:
        whole = broad(F, S)
    except Exception as e:                                                 # noqa: BLE001
        whole = pd.DataFrame({"row": [f"not available: {e!r}"]})
    pre = json.loads((OUT / "apart_pre.json").read_text()) if (OUT / "apart_pre.json").exists() else {"not run": True}
    tab_a = pd.read_csv(OUT / "a_rows.csv") if (OUT / "a_rows.csv").exists() else pd.DataFrame({"described": ["not available"]})
    blk_a = pd.read_csv(OUT / "a_by_block.csv") if (OUT / "a_by_block.csv").exists() else pd.DataFrame({"described": ["not available"]})

    for name, d in (("samples", table), ("parts", parts), ("by_exit", why), ("by_year", years), ("variants", var), ("by_tier", tiers), ("broad_book", whole)):
        d.to_csv(OUT / f"{name}.csv", index=False)
    show = lambda d_, k_=2: d_.round(k_).to_markdown(index=False)                # noqa: E731
    bt_ = whole.iloc[-1] if "t" in whole else None
    md = [f"# {REG} — the frozen trees and R99's frozen one-day short book, read once on the THIRD SIXTY (the screener's ranks 121–180; taker, the rebuilt cost rows)\n",
          f"generated {pd.Timestamp.now('UTC'):%Y-%m-%d %H:%M} UTC · validity PASS (`validity.json`) · these rows equal the gate on disk: {same}\n",
          "\nWords: a *position* is one coin sold short at 00:05 UTC with 10,000 USDT and bought back at a later 00:05. The number is what it earns against the equal-weight basket of the segment's other "
          "third-sixty coins, after the fee (5 bps a side), the coin's own half-spread and impact, its funding and 4 bps for the hedge's legs — bps of 10,000, so 1 bp = 1 USDT a position. se: day-clustered.\n",
          f"\n## (A) the ranking — **{a['verdict']}**: pooled IC {a['ic']:+.4f} (se {a['se']:.4f}, t {a['t']:+.2f}) on {int(a['cells']):,} cells, {int(a['days'])} days; "
          + ", ".join(f"{k} {x['ic']:+.4f} (t {x['t']:+.2f})" for k, x in a["segments"].items()) + f"; bars: {ag.BAR_MAKER} / taker {ag.BAR_TAKER}, t ≥ {ag.T_ONE_SIDED}\n",
          f"\n## (B) the gate, the third sixty ALONE — **{word}**: {p['mean']:+.1f} bps a position (se {p['se']:.1f}, t {p['t']:+.2f}; the bar {T_BAR}, both segments positive) on {p['trades']:,} positions; "
          + "; ".join(f"{r['sample']} {r['mean']:+.1f} (se {r['se']:.1f}, t {r['t']:+.2f})" for r in rows) + f"\n\n**By the Licenses line:** {g['licenses']}.\n",
          show(table), "\n",
          "\n## Printed under the gate, deciding nothing — THE BROAD BOOK (day-clustered across the universes within a period, pooled over the periods)\n", show(whole), "\n",
          *([f"\nThe three together: t {bt_['t']:+.2f} against the {T_BROAD} of the alternative that was not taken — a described row.\n"] if bt_ is not None else []),
          "\n## Described (decides nothing)\n", "\n### (a) The money's parts (bps a position)\n", show(parts), "\n", "\n### (a) By exit clause\n", show(why), "\n", "\n### (a) By calendar year\n", show(years), "\n",
          "\n### (b), (c) The same positions on other costs\n", show(var), "\n", "```\n", json.dumps(arith, indent=1, default=str), "\n```\n",
          "\n### (d) By the entry day's turnover tier\n", show(tiers, 3), "\n",
          "\n### (e) The pre-history's third sixty — APART, in no gate and no pooled row\n", "```\n", json.dumps(pre, indent=1, default=str), "\n```\n",
          "\n### (f) (A) by segment\n", show(tab_a, 4), "\n", "\n### (f) (A) by block\n", show(blk_a, 4), "\n",
          "\nThe per-segment folders `output/allbook/r102_<seg>/` hold the fills, the skipped entries and the book's validity; their `gate.json` carries R91's word on the segment alone, renamed — not this gate.\n"]
    (OUT / "read.md").write_text("\n".join(md))
    print("\n".join(md), flush=True)
    return "\n".join(md)


def main(action: str) -> None:
    {"read": read, "describe": describe}[action]()
