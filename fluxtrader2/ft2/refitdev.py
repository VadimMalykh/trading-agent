"""R105 (docs/PLAN.md §8) — the harness: `ft2 refit build` then `ft2 refit dev`. The registration is the specification; this maps it to code.

build   the eight builds (the members' four as R97 / R98 built them, the next sixty's four as R100 built them), each by `allgbm.build` with
        the nine old sources + the two new ones (`refitsrc.NEW_SOURCES`), cached under output/refit/r105/cache/. Its report is LABEL-FREE:
        counts, covers, the causal checks. No forecast, no fit, no statistic of a label.
dev     validity first (a FAIL: nothing is fitted) — the lists' md5, the 33 in order, R89's IC reproduced by a fit on F1+F2 scored on F5's
        coins, R98's 1,683,926 cells, every build causal, nothing at or after 2026-09-15; then B0 and the six steps in the registered order,
        the keep rule, the recipe, the ONE final fit, the ledger rows. A second run is refused.

Stated where the code decides what the registration's sentence leaves open (each written before any fit):
  statistic (I)   "the day's IC (R53's (A) on one day)": the day's share of the fold's pooled uncentred correlation (`ceiling._ic_pooled`,
                  the label re-centred at each bar on the cells that have a forecast) — each scored fold with its OWN normaliser, so a fold's
                  mean difference is exactly the difference of the two files' IC on that fold; the folds' days are then pooled in time order.
  statistic (T)   the day's row is the grid's 00:00 bar; the move is the simple return between the closes the label uses (the 00:05 bar's
                  and the next day's); "the other members": every other member cell with that move at the bar; n counts the member cells
                  with a forecast, the move and the funding; ties in the forecast go to the earlier name of the sorted list.
  after S1 KEPT   the pre-history is out of every later fit, W1 has nothing to fit on: later steps are scored on W2 and W3 and must be
                  positive on BOTH (the stricter reading of "two of the three"); the next sixty's pre-history cells stay out with it.
  S4 (b)          "the lowest tenth of the bar's member cells": the ⌊n / 10⌋ lowest of R87's re-centred label among the bar's usable cells.
  R89's IC        "reproduces": to the printed four decimals (|Δ| < 5e-5); the exact difference and the model's md5 are reported beside it.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from . import allgbm as ag
from . import backtest as bt
from . import folds, next60, refit, universe
from . import refitsrc as rs
from .ceiling import _ic_pooled, hac

REG = "R105"
OUT = Path("output/refit/r105")
CACHE = OUT / "cache"
CUT = rs.CUT
EMBARGO = pd.Timedelta(days=2)                               # a training label ends at least this long before the scored fold begins
NW_LAGS = 2
T_KEEP, T_KEEP_S4 = 2.00, 2.24
BIG = dict(n_estimators=600, num_leaves=31)                  # S5
JOBS = 8
R89_IC, IC_TOL = 0.04110748494906185, 5e-5
R98_CELLS = 1_683_926
MEMBER_TAGS, NEXT_TAGS = ("pre", "f12", "f34", "f5"), ("n_pre", "n_f12", "n_f34", "n_f5")
SCORABLE = {"pre": ag.R97_SCORABLE, "f12": 696_580, "f34": 692_711, "f5": ag.R89_SCORABLE, **{f"n_{k}": v for k, v in next60.SCORABLE.items()}}
WALK = {"W1": (("pre",), "f12"), "W2": (("pre", "f12"), "f34"), "W3": (("pre", "f12", "f34"), "f5")}
NEW = (*refit.CANDLE_BUILT, *refit.SIZE_COST)
LEDGER_FOLDS = ("PRE", "F1+F2", "F3+F4", "F5")
MODEL_FILE = Path(__file__).with_name("r105_model.txt")         # FROZEN 2026-11-29 22:03 UTC: the run's one file (no step kept — B0's recipe fitted to 2026-09-15 on 2,396,570 cells)
MODEL_MD5 = "656ad82839a772ee60a5ace7c3ac05af"
RECIPE_FILE = Path(__file__).with_name("de3_recipe.json")
RECIPE_MD5 = "0b9b0195736d88ad6cd0acd229cdd7e3"


def _md5(p: Path | str) -> str:
    h = hashlib.md5()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def build_args(tag: str) -> dict:
    if tag.startswith("n_"):
        return next60.seg_args(tag[2:])
    if tag == "pre":
        return dict(members=universe.PRE_MEMBERS_CSV, fold_names=(), end=universe.PRE_END, start=ag.PRE_START, grids_start=ag.PRE_GRIDS, span=ag.PRE_SPAN)
    p = {q["tag"]: q for q in ag.refit_parts()}[{"f12": "F1+F2", "f34": "F3+F4", "f5": "F5"}[tag]]
    return dict(members=p["members"], fold_names=p["folds"], end=p["end"], start=p["start"], grids_start=p["grids"], span=None)


def lists_md5() -> dict:
    from .universe import F34_MEMBERS_CSV, F5_COINS_CSV, MEMBERS_CSV, PRE_MEMBERS_CSV
    got = {Path(p).name: _md5(p) for p in (PRE_MEMBERS_CSV, MEMBERS_CSV, F34_MEMBERS_CSV, F5_COINS_CSV, *next60.LISTS.values())}
    want = {"screen_members_pre.csv": ag.PRE_MD5, **ag.R98_LISTS, **next60.LISTS_MD5}
    return {"got": got, "as_registered": len(got) == 8 and all(want.get(k) == v for k, v in got.items())}


# ---- build: the cells, cached ------------------------------------------------------------------------------------------------------------
def build_one(tag: str) -> dict:
    """One build with the eleven sources; the arrays the ladder needs → CACHE/<tag>.npz; the label-free report → CACHE/<tag>.json."""
    from . import forecast
    CACHE.mkdir(parents=True, exist_ok=True)
    sources = {**ag.SOURCES, **rs.NEW_SOURCES}
    a = build_args(tag)
    B = ag.build(a["members"], a["fold_names"], sources, a["end"], a["start"], a["grids_start"], a["span"])
    M, grid, names, sc = B["M"], B["grid"], B["names"], B["scorable"]
    assert M.index[-1] <= CUT and grid[-1] < CUT, "a bar at or after 2026-09-15"
    all_names = [k for _, k in B["src_of"]]
    keep = [i for i, k in enumerate(all_names) if k not in ag.DROP88]
    used = [all_names[i] for i in keep]
    sig = forecast._derive(M.close)["sig"]["1w"].reindex(index=grid, columns=names).to_numpy()
    sigh = np.where(sig > 0, sig, np.nan) * np.sqrt(ag.HOLD)
    with np.errstate(invalid="ignore", divide="ignore"):
        z_again = np.clip(B["y"] / sigh, -ag.Z_CLIP, ag.Z_CLIP)
    both = ~np.isnan(z_again) & ~np.isnan(B["z"])
    fund, cnt = rs.fund_window(names, grid, M.index[-1], ag.CTX["end"])
    lab = sc & ~np.isnan(B["y"])
    cov = B["cover"].set_index("feature")
    v = {"tag": tag, "members": Path(a["members"]).name if a["members"] else "screen_members.csv", "names": len(names), "rows": int(len(grid)), "first": str(grid[0]), "last": str(grid[-1]),
         "market_last_bar": str(M.index[-1]), "features": used, "the_33_in_order": used[:33] == ag.R89_FEATURES, "the_ten_in_order": tuple(used[33:]) == NEW,
         "scorable_cells": int(sc.sum()), "scorable_as_registered": int(sc.sum()) == SCORABLE[tag], "usable_cells": int(B["usable"].sum()),
         "max_abs_d_causal_candles": ag._causal(B, sources), "max_abs_d_causal_new": rs.causal(B),
         "z_rebuilt_max_abs_d": float(np.abs(z_again - B["z"])[both].max()) if both.any() else None, "z_rebuilt_same_cells": bool((np.isnan(z_again) == np.isnan(B["z"])).all()),
         "cover_of_the_ten": {k: round(float(cov.loc[k, "cover"]), 4) for k in NEW}, "names_with_the_ten": {k: int(cov.loc[k, "names"]) for k in NEW},
         "features_without_a_cell": [k for k in used if int(cov.loc[k, "cells"]) == 0],
         "label_cells_without_a_funding_payment": float((lab & (cnt == 0)).sum() / max(lab.sum(), 1)), "names_without_a_funding_row": int((cnt.sum(0) == 0).sum())}
    v["ok"] = bool(v["the_33_in_order"] and v["the_ten_in_order"] and v["scorable_as_registered"] and v["max_abs_d_causal_candles"] in (None, 0.0) and v["max_abs_d_causal_new"] == 0.0
                   and v["z_rebuilt_max_abs_d"] == 0.0 and v["z_rebuilt_same_cells"])
    np.savez(CACHE / f"{tag}.npz", grid=grid.asi8, names=np.asarray(names, dtype=str), feats=np.asarray(used, dtype=str), scorable=sc, cell=B["cell"], z=B["z"], y=B["y"], sigh=sigh,
             fund=fund, Xs=B["X"][sc][:, keep].astype(np.float32))
    B["cover"].to_csv(CACHE / f"{tag}_cover.csv", index=False)
    (CACHE / f"{tag}.json").write_text(json.dumps(v, indent=1, default=str))
    print(json.dumps({k: x for k, x in v.items() if k != "features"}, indent=1, default=str), flush=True)
    return v


def build(only: str | None = None) -> dict:
    """Every build not yet cached (a killed chain resumes at the build it died in); then the report."""
    for tag in ([only] if only else [*MEMBER_TAGS, *NEXT_TAGS]):
        if (CACHE / f"{tag}.json").exists() and (CACHE / f"{tag}.npz").exists():
            print(f"{tag}: cached", flush=True)
            continue
        print(f"== {tag} ==", flush=True)
        build_one(tag)
    done = {t: json.loads((CACHE / f"{t}.json").read_text()) for t in (*MEMBER_TAGS, *NEXT_TAGS) if (CACHE / f"{t}.json").exists()}
    rep = {"builds": {t: {k: x for k, x in v.items() if k != "features"} for t, v in done.items()}, "all_built": len(done) == 8, "all_ok": len(done) == 8 and all(v["ok"] for v in done.values()),
           "lists": lists_md5(), "files_md5": {p: _md5(p) for p in rs.FILES_MD5}, "sector_map_md5": _md5(refit.SECTOR_CSV)}
    rep["files_as_recorded"] = rep["files_md5"] == rs.FILES_MD5
    (OUT / "build.json").write_text(json.dumps(rep, indent=1, default=str))
    tab = pd.DataFrame({t: v["cover_of_the_ten"] for t, v in done.items()})
    (OUT / "build.md").write_text("\n".join([f"# {REG} — the builds (label-free): the cover of the ten new inputs on each build's scorable cells\n", tab.round(3).to_markdown(), "\n",
                                             "```", json.dumps(rep, indent=1, default=str), "```\n"]))
    print(tab.round(3).to_string(), flush=True)
    print(f"all built {rep['all_built']}, all ok {rep['all_ok']}, lists as registered {rep['lists']['as_registered']}, files as recorded {rep['files_as_recorded']}", flush=True)
    return rep


# ---- the cells of one build, as the ladder reads them ------------------------------------------------------------------------------------
class Cells:
    """A cached build. Flat arrays run over the scorable cells in row-major order (`gi`, `ni`: the bar and the name of each)."""

    def __init__(self, tag: str, grid, names, feats, scorable, cell, z, y, sigh, fund, Xs):
        self.tag, self.grid, self.names, self.feats = tag, pd.DatetimeIndex(grid), list(names), list(feats)
        self.scorable, self.cell, self.z, self.y, self.sigh, self.fund, self.Xs = scorable, cell, z, y, sigh, fund, Xs
        self.gi, self.ni = np.nonzero(scorable)
        assert len(self.gi) == len(Xs)
        self.t_end = (self.grid + pd.Timedelta(minutes=5 * (bt.LATENCY + ag.HOLD))).asi8[self.gi]
        self.day = (self.grid.floor("D") - self.grid[0].floor("D")).days.to_numpy()
        self._lab: dict[str, np.ndarray] = {}

    @classmethod
    def load(cls, tag: str) -> "Cells":
        d = np.load(CACHE / f"{tag}.npz")
        return cls(tag, pd.to_datetime(d["grid"], utc=True), d["names"], d["feats"], d["scorable"], d["cell"], d["z"], d["y"], d["sigh"], d["fund"], d["Xs"])

    def label(self, kind: str) -> np.ndarray:
        """The training target of each scorable cell (NaN = not usable): `r87` R87's re-centred label; `net` the same with the funding of
        the label's own bars taken out of the move before the division; `tenth` 1 where R87's label is among the bar's ⌊n / 10⌋ lowest."""
        if kind not in self._lab:
            zres = np.where(self.scorable, ag.centre(self.z, self.cell), np.nan)
            if kind == "r87":
                out = zres
            elif kind == "net":
                with np.errstate(invalid="ignore", divide="ignore"):
                    zn = np.clip((self.y - self.fund) / self.sigh, -ag.Z_CLIP, ag.Z_CLIP)
                out = np.where(self.scorable, ag.centre(zn, self.cell), np.nan)
            elif kind == "tenth":
                ok = ~np.isnan(zres)
                rank = pd.DataFrame(zres).rank(axis=1, method="first").to_numpy()
                out = np.where(ok, (rank <= (ok.sum(1) // 10)[:, None]).astype(float), np.nan)
            else:
                raise ValueError(kind)
            self._lab[kind] = out[self.gi, self.ni]
        return self._lab[kind]

    def spread(self, flat: np.ndarray) -> np.ndarray:
        f = np.full(self.scorable.shape, np.nan)
        f[self.gi, self.ni] = flat
        return f


@dataclasses.dataclass(frozen=True)
class Recipe:
    pre: bool = True              # the pre-history in the fit (S1 KEPT → False)
    s2: bool = False              # + the six candle-built inputs
    s3: bool = False              # + the four size / cost inputs
    label: str = "r87"            # r87 | net (S4 a) | tenth (S4 b)
    big: bool = False             # S5
    next60: bool = False          # S6

    def key(self) -> str:
        return f"pre{int(self.pre)}_s2{int(self.s2)}_s3{int(self.s3)}_{self.label}_big{int(self.big)}_n{int(self.next60)}"

    def inputs(self) -> list[str]:
        return [*ag.R89_FEATURES, *(refit.CANDLE_BUILT if self.s2 else ()), *(refit.SIZE_COST if self.s3 else ())]

    def params(self) -> dict:
        p = {**ag.PARAMS, "n_jobs": JOBS, **(BIG if self.big else {})}
        return {**p, "objective": "binary"} if self.label == "tenth" else p


def train_tags(r: Recipe, tags: tuple[str, ...]) -> list[str]:
    t = [x for x in tags if r.pre or x != "pre"]
    return [*t, *(f"n_{x}" for x in t)] if r.next60 else t


def train_set(C: dict[str, Cells], r: Recipe, tags: tuple[str, ...], label_ends_by: pd.Timestamp, strict: bool = False) -> tuple[np.ndarray, np.ndarray, dict]:
    """The usable cells of `tags` whose label ends at or before `label_ends_by` (`strict`: strictly before — the final fit's form)."""
    Xs, ys, n = [], [], {}
    for tag in train_tags(r, tags):
        c = C[tag]
        cols = [c.feats.index(k) for k in r.inputs()]
        y = c.label(r.label)
        m = ~np.isnan(y) & ((c.t_end < label_ends_by.value) if strict else (c.t_end <= label_ends_by.value))
        Xs.append(c.Xs[m][:, cols])
        ys.append(y[m])
        n[tag] = int(m.sum())
    return np.concatenate(Xs), np.concatenate(ys), n


def fit(X: np.ndarray, y: np.ndarray, r: Recipe):
    import lightgbm as lgb
    return (lgb.LGBMClassifier if r.label == "tenth" else lgb.LGBMRegressor)(**r.params()).fit(X, y)


def predict(model, X: np.ndarray, r: Recipe) -> np.ndarray:
    return -model.predict_proba(X)[:, 1] if r.label == "tenth" else model.predict(X)


def forecast(C: dict[str, Cells], r: Recipe, walk: str, log: list | None = None) -> np.ndarray:
    """The recipe's forecast on every scorable cell of the walk step's scored build (flat); cached on disk — a resumed run does not refit."""
    tags, scored = WALK[walk]
    p = OUT / "fc" / f"{r.key()}_{walk}.npy"
    if p.exists():
        return np.load(p)
    s = C[scored]
    X, y, n = train_set(C, r, tags, s.grid[0] - EMBARGO)
    print(f"  fit {r.key()} {walk}: {len(y):,} cells × {X.shape[1]} inputs {n}", flush=True)
    f = predict(fit(X, y, r), s.Xs[:, [s.feats.index(k) for k in r.inputs()]], r)
    p.parent.mkdir(parents=True, exist_ok=True)
    np.save(p, f)
    if log is not None:
        log.append({"recipe": r.key(), "walk": walk, "train_cells": int(len(y)), "by_build": n, "inputs": X.shape[1], "scored_cells": int(len(f))})
    return f


# ---- the two statistics, by UTC day of a scored fold ---------------------------------------------------------------------------------------
def day_ic(c: Cells, f_flat: np.ndarray) -> np.ndarray:
    """(I): each day's share of the fold's pooled uncentred correlation of the forecast with R87's label re-centred at the bar on the cells
    that have a forecast (`allgbm.ic_row`'s numbers, day by day): its mean over the days IS the fold's IC. One value a day of the fold."""
    f = c.spread(f_flat)
    zr = ag.centre(c.z, ~np.isnan(f) & ~np.isnan(c.z))
    ok = ~np.isnan(zr)
    d = np.repeat(c.day[:, None], f.shape[1], 1)
    return _ic_pooled(f[ok], zr[ok], d[ok], min_cells=1)


def day_tenth(c: Cells, f_flat: np.ndarray) -> np.ndarray:
    """(T): at each day's 00:00 bar the ⌊n / 10⌋ lowest forecasts among the member cells, each sold at the label's entry close and bought back
    a day later, MINUS the equal-weight basket of the other member cells over the same bars, PLUS the funding a short receives — bps, the
    mean over the tenth, before spread, impact and fees. One value a day of the fold (NaN: no 00:00 bar, or fewer than ten cells)."""
    f = c.spread(f_flat)
    r = np.expm1(c.y / 1e4) * 1e4
    out = np.full(int(c.day.max()) + 1, np.nan)
    for g in np.flatnonzero((c.grid.hour == 0) & (c.grid.minute == 0)):
        mem = c.cell[g] & np.isfinite(r[g])
        have = mem & np.isfinite(f[g]) & np.isfinite(c.fund[g])
        k = int(have.sum()) // 10
        if k < 1 or mem.sum() < 2:
            continue
        j = np.flatnonzero(have)
        pick = j[np.argsort(f[g, j], kind="stable")[:k]]
        others = (r[g, mem].sum() - r[g, pick]) / (mem.sum() - 1)
        out[c.day[g]] = float(np.mean(-r[g, pick] + others + c.fund[g, pick]))
    return out


STAT = {"I": day_ic, "T": day_tenth}


def paired(C: dict[str, Cells], cand: Recipe, cur: Recipe, walks: list[str], stat: str, log: list | None = None) -> dict:
    """The candidate's daily statistic minus the current recipe's on each walk step's scored fold; the folds' days pooled in time order."""
    diffs, by_fold = [], {}
    for w in walks:
        c = C[WALK[w][1]]
        d = STAT[stat](c, forecast(C, cand, w, log)) - STAT[stat](c, forecast(C, cur, w, log))
        d = d[~np.isnan(d)]
        diffs.append(d)
        by_fold[w] = {"days": int(len(d)), "mean": float(d.mean()) if len(d) else np.nan}
    m, se, n = hac(np.concatenate(diffs), NW_LAGS)
    return {"statistic": stat, "mean": m, "se": se, "t": m / se if se else np.nan, "days": n, "folds": by_fold, "folds_positive": int(sum(v["mean"] > 0 for v in by_fold.values()))}


def kept(row: dict, t_bar: float, need_pos: int) -> bool:
    """The keep rule, the same for every step: t ≥ the bar AND the difference positive on at least `need_pos` of the scored folds."""
    return bool(np.isfinite(row["t"]) and row["t"] >= t_bar and row["folds_positive"] >= need_pos)


def ladder(C: dict[str, Cells], state: dict | None = None, save=None) -> dict:
    """B0, then S1 … S6 in the registered order; a kept step becomes part of the recipe the next step is compared against. `state` (a
    resumed run's) holds the finished steps; `save(state)` is called after each."""
    state = state or {"steps": [], "fits": []}
    done = {s["step"]: s for s in state["steps"]}
    cur, walks = Recipe(), ["W1", "W2", "W3"]

    def run(step: str, cands: dict[str, Recipe], stat: str, t_bar: float, on: list[str], need: int) -> Recipe | None:
        if step in done:
            s = done[step]
        else:
            rows = {k: paired(C, r, cur, on, stat, state["fits"]) for k, r in cands.items()}
            ok = {k: kept(v, t_bar, need) for k, v in rows.items()}
            win = max((k for k in ok if ok[k]), key=lambda k: rows[k]["mean"], default=None)
            s = {"step": step, "against": cur.key(), "walks": on, "t_bar": t_bar, "folds_needed": need, "candidates": {k: {**rows[k], "recipe": cands[k].key(), "passes": ok[k]} for k in cands},
                 "kept": win}
            state["steps"].append(s)
            done[step] = s
            if save:
                save(state)
        for k, v in s["candidates"].items():
            print(f"{step} {k}: ({v['statistic']}) mean {v['mean']:+.5f} se {v['se']:.5f} t {v['t']:+.2f} on {v['days']} days; folds "
                  + ", ".join(f"{w} {x['mean']:+.5f}" for w, x in v["folds"].items()) + f" → {'KEPT' if s['kept'] == k else 'NOT KEPT'}", flush=True)
        return cands[s["kept"]] if s["kept"] else None

    R = dataclasses.replace
    got = run("S1", {"pre-history out": R(cur, pre=False)}, "I", T_KEEP, ["W2", "W3"], 2)
    if got:
        cur, walks = got, ["W2", "W3"]
    need = 2                                                  # two of the three; both of the two once the pre-history is out
    for step, cands, stat, bar in (("S2", lambda c: {"+ six candle-built": R(c, s2=True)}, "I", T_KEEP), ("S3", lambda c: {"+ four size / cost": R(c, s3=True)}, "I", T_KEEP),
                                   ("S4", lambda c: {"(a) label net of funding": R(c, label="net"), "(b) lowest-tenth classifier": R(c, label="tenth")}, "T", T_KEEP_S4),
                                   ("S5", lambda c: {"600 trees, 31 leaves": R(c, big=True)}, "I", T_KEEP), ("S6", lambda c: {"+ the next sixty in the fit": R(c, next60=True)}, "I", T_KEEP)):
        got = run(step, cands(cur), stat, bar, walks, need)
        cur = got or cur
    state["recipe"] = dataclasses.asdict(cur)
    if save:
        save(state)
    return state


# ---- validity, the final fit, the run ----------------------------------------------------------------------------------------------------
def _guard() -> None:
    m = re.search(rf"^### {REG} .*$", bt.PLAN.read_text(), flags=re.M) if bt.PLAN.exists() else None
    if not m:
        raise SystemExit(f"no '### {REG} ' block in {bt.PLAN}: write the registration before the run")
    if "DRAFT" in m.group(0):
        raise SystemExit(f"{REG}'s heading says DRAFT")
    r = pd.read_csv(bt.READS) if bt.READS.exists() else pd.DataFrame(columns=["registration", "fold"])
    if (r["registration"] == REG).any():
        raise SystemExit(f"{REG} has its ledger rows ({bt.READS}): the development is run once")


def validity(C: dict[str, Cells], rep: dict) -> dict:
    """Before any step counts. The one fit here is R89's own (F1+F2's cells whose label ends before F3, the 33) scored on F5's coins."""
    f3 = folds.bounds("F3")[0]
    c12, c5 = C["f12"], C["f5"]
    r0 = Recipe()
    cols = [c12.feats.index(k) for k in r0.inputs()]
    y = c12.label("r87")
    m = ~np.isnan(y) & (c12.t_end < f3.value)
    model = fit(c12.Xs[m][:, cols], y[m], r0)
    model.booster_.save_model(str(OUT / "validity_r89_model.txt"))
    f = c5.spread(model.predict(c5.Xs[:, [c5.feats.index(k) for k in r0.inputs()]]))
    ic = ag.ic_row(f, c5.z, c5.day)["ic"]
    cells = {t: int((~np.isnan(C[t].label("r87")) & (C[t].t_end < CUT.value)).sum()) for t in ("f12", "f34", "f5")}
    v = {"registration": REG, "builds_ok": rep["all_ok"], "lists_as_registered": rep["lists"]["as_registered"], "files_as_recorded": rep["files_as_recorded"],
         "builds_not_ok": [t for t, b in rep["builds"].items() if not b["ok"]],
         "r89_fit_cells": int(m.sum()), "r89_fit_cells_as_r88": int(m.sum()) == ag.R88_TRAIN_CELLS, "r89_ic": float(ic), "r89_ic_printed": R89_IC, "r89_ic_d": float(ic - R89_IC),
         "r89_ic_reproduced": bool(abs(ic - R89_IC) < IC_TOL), "r89_model_md5": _md5(OUT / "validity_r89_model.txt"), "r89_model_md5_same": _md5(OUT / "validity_r89_model.txt") == ag.MODEL_MD5,
         "cells_f1_to_f5": cells, "cells_total": int(sum(cells.values())), "cells_as_r98": int(sum(cells.values())) == R98_CELLS,
         "last_grid_bar": max(str(c.grid[-1]) for c in C.values()), "nothing_at_or_after_the_cut": all(c.grid[-1] < CUT for c in C.values()), "cap_lag_days": refit.CAP_LAG}
    v["status"] = "PASS" if (v["builds_ok"] and v["lists_as_registered"] and v["files_as_recorded"] and v["r89_fit_cells_as_r88"] and v["r89_ic_reproduced"] and v["cells_as_r98"]
                             and v["nothing_at_or_after_the_cut"] and v["cap_lag_days"] >= 7) else "FAIL"
    return v


def final_fit(C: dict[str, Cells], r: Recipe) -> dict:
    """The recipe fitted ONCE on every usable cell of its training lists whose label ends before 2026-09-15 — the file, its md5, the counts;
    no statistic of this fit is computed."""
    X, y, n = train_set(C, r, MEMBER_TAGS, CUT, strict=True)
    model = fit(X, y, r)
    model.booster_.save_model(str(OUT / "model.txt"))
    return {"train_cells": int(len(y)), "by_build": n, "inputs": r.inputs(), "params": {k: v for k, v in r.params().items()}, "model_md5": _md5(OUT / "model.txt"),
            "fitted_at": f"{pd.Timestamp.now('UTC'):%Y-%m-%d %H:%M} UTC"}


def table(state: dict) -> pd.DataFrame:
    rows = []
    for s in state["steps"]:
        for k, v in s["candidates"].items():
            rows.append({"step": s["step"], "candidate": k, "statistic": "(I) daily IC" if v["statistic"] == "I" else "(T) lowest tenth, bps", "mean": v["mean"], "se": v["se"], "t": v["t"],
                         "t_bar": s["t_bar"], "days": v["days"], "folds": ", ".join(f"{w} {'+' if x['mean'] > 0 else '−'}" for w, x in v["folds"].items()),
                         "verdict": "KEPT" if s["kept"] == k else "NOT KEPT"})
    return pd.DataFrame(rows)


def dev() -> dict:
    _guard()
    OUT.mkdir(parents=True, exist_ok=True)
    rep = json.loads((OUT / "build.json").read_text())
    if not rep["all_built"]:
        raise SystemExit("the builds are not all cached: `ft2 refit build` first")
    C = {t: Cells.load(t) for t in (*MEMBER_TAGS, *NEXT_TAGS)}
    sp = OUT / "ladder_state.json"
    state = json.loads(sp.read_text()) if sp.exists() else None
    if state is None or "validity" not in state:
        v = validity(C, rep)
        (OUT / "validity.json").write_text(json.dumps(v, indent=1, default=str))
        print(json.dumps(v, indent=1, default=str), flush=True)
        if v["status"] != "PASS":
            print("validity FAIL — nothing is fitted", flush=True)
            raise SystemExit(2)
        state = {"steps": [], "fits": [], "validity": v}
    save = lambda s: sp.write_text(json.dumps(s, indent=1, default=str))      # noqa: E731
    save(state)
    state = ladder(C, state, save)
    r = Recipe(**state["recipe"])
    tab = table(state)
    tab.to_csv(OUT / "ladder.csv", index=False)
    if "final" not in state:
        state["final"] = final_fit(C, r)
        save(state)
    recipe = {"registration": REG, "date": f"{pd.Timestamp.now('UTC'):%Y-%m-%d}", "kept_steps": [f"{s['step']} {s['kept']}" for s in state["steps"] if s["kept"]], "recipe": state["recipe"],
              "inputs": r.inputs(), "params": state["final"]["params"], "label": r.label, "forecast": "minus the probability of the lowest tenth" if r.label == "tenth" else "the model's output",
              "training_lists": train_tags(r, MEMBER_TAGS), "train_cells": state["final"]["train_cells"], "model_md5": state["final"]["model_md5"]}
    (OUT / "de3_recipe.json").write_text(json.dumps(recipe, indent=1, default=str))
    md = [f"# {REG} — DEVELOPMENT — not evidence: the refit's recipe by the declared ladder on the spent cells (`ft2 refit dev`)\n",
          f"generated {pd.Timestamp.now('UTC'):%Y-%m-%d %H:%M} UTC · every cell here has been read before; these numbers choose a recipe and are never quoted as evidence\n",
          "\n## Validity — **PASS**\n", "```", json.dumps(state["validity"], indent=1, default=str), "```\n",
          "\n## The ladder (candidate minus the recipe as it stood; paired by UTC day, Newey–West 2 daily lags, one-sided)\n", tab.round(5).to_markdown(index=False), "\n",
          "\n## The recipe and the file\n", "```", json.dumps(recipe, indent=1, default=str), "```\n", "\n## The fits\n", pd.DataFrame(state["fits"]).to_markdown(index=False), "\n"]
    (OUT / "read.md").write_text("\n".join(md))
    bt.READS.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"read_at": state["final"]["fitted_at"], "registration": REG, "fold": list(LEDGER_FOLDS), "strategy": "refit dev: DEVELOPMENT (the ladder on spent cells, then the one fit) — not a read",
                  "params": json.dumps({"recipe": r.key(), "model_md5": state["final"]["model_md5"]})}).to_csv(bt.READS, mode="a", header=not bt.READS.exists(), index=False)
    print(tab.round(5).to_string(index=False), flush=True)
    print(f"{REG}: recipe {r.key()}; fitted on {state['final']['train_cells']:,} cells; model.txt md5 {state['final']['model_md5']}; wrote {OUT}/", flush=True)
    return state


def main(action: str, only: str | None = None) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    if action == "build":
        build(only)
    else:
        dev()
