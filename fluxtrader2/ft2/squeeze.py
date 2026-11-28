"""Decision DC1 (docs/PLAN.md P8, 2026-11-28): the ONE-DAY SQUEEZE studied on the training span F1+F2 (the screener's ranks 1–120 there).

`ft2 squeeze count` is the LABEL-FREE count: timestamps and null flags only — no price, no return, no forecast, no model file.
`ft2 squeeze read` is R103's ONE read (PLAN §8, registered 2026-11-28; the code below the count, written after the registration's
commit): (A) one guard of five inputs known at d 00:00, fitted on F1, frozen in `ft2/r103_guard.json` BEFORE F2's outcome column is
built, read once on F2; (B) the stop at +20 %, the continuation after a one-bar-late fill. ONE silent pass: validity first, a failure
anywhere removes the guard's file and every number before anything is printed (exit 2).

A NAME-DAY is (coin, day d): the coin is on the frozen F1+F2 member list or next-sixty list in the 30-day block that holds d. The
study's clock is the one-day book's: in at d 00:05 UTC, out at (d+1) 00:05. The count says, per fold and list, how many name-days have
  entry / exit   a 5m bar at d 00:05 and at (d+1) 00:05 (the outcome exists);
  path           ≥ 280 of the 288 bars from d 00:05 to (d+1) 00:00 (the stop's part can walk the day);
  each input known at d 00:00 — the day before whole (≥ 280 bars of d−1), ≥ 20 whole days among the 30 before d (the turnover's
                 month), a funding settlement in (d−1 00:00, d 00:00], open interest at d 00:00 and at (d−1) 00:00 (a non-null
                 row in the last 15 minutes)."""
from __future__ import annotations

import hashlib
import json
import re
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from . import backtest as bt, data, folds, next60data as nd, universe

OUT = Path("output/squeeze")
LISTS = {"members": universe.MEMBERS_CSV, "next sixty": nd.LISTS["f12"]}
SPLIT = pd.Timestamp("2024-01-01", tz="UTC")                 # F1 | F2
PATH_MIN, MONTH, MONTH_MIN = 280, 30, 20
OI_WINDOW = pd.Timedelta(minutes=15)
DAY = pd.Timedelta(days=1)
CHECKS = ("entry", "exit", "path", "day_before", "month", "funding", "oi_now", "oi_before")


def name_days() -> pd.DataFrame:
    """One row a (list, fold, symbol, day). A block reaches from its start to the next block's start, 30 days at most, and never past
    its own fold's end (F1's last block is cut at 2024-01-01; F2's blocks start again at its embargoed start, 2024-01-03); a day is
    kept if its exit bar, (d+1) 00:05, is inside the fold."""
    parts = []
    for k, p in LISTS.items():
        m = pd.read_csv(p)
        m["block"] = pd.to_datetime(m["block"], utc=True)
        starts = sorted(m["block"].unique())
        for i, a in enumerate(starts):
            a = pd.Timestamp(a)
            fold = "F1" if a < SPLIT else "F2"
            b = min(a + nd.BLOCK, folds.bounds(fold)[1], *([pd.Timestamp(starts[i + 1])] if i + 1 < len(starts) else []))
            days = pd.date_range(a.floor("D"), b - pd.Timedelta(seconds=1), freq="D")
            days = days[days + DAY + pd.Timedelta(minutes=5) < folds.bounds(fold)[1]]
            syms = m.loc[m["block"] == a, "symbol"].astype(str).to_numpy()
            parts.append(pd.DataFrame({"list": k, "fold": fold, "symbol": np.repeat(syms, len(days)), "day": np.tile(days, len(syms))}))
    D = pd.concat(parts, ignore_index=True)
    D["day"] = _ns(D["day"])
    return D


def _ns(x) -> pd.DatetimeIndex:
    return pd.DatetimeIndex(pd.to_datetime(x, utc=True)).as_unit("ns")


def eligible(D: pd.DataFrame, bars: pd.DataFrame, fund: pd.DataFrame, oi: pd.DataFrame) -> pd.DataFrame:
    """`D` with one boolean a check. `bars`: (symbol, open_time) of the 5m table; `fund`: (symbol, ts) of the settlements; `oi`:
    (symbol, ts) of the metrics rows whose open interest is not null. Timestamps only."""
    D = D.copy()
    D["symbol"], D["day"] = D["symbol"].astype(str), _ns(D["day"])
    b = pd.DataFrame({"symbol": bars["symbol"].astype(str).to_numpy(), "t": _ns(bars["open_time"])})
    at5 = b[(b["t"] - b["t"].dt.floor("D")) == pd.Timedelta(minutes=5)].assign(day=lambda x: x["t"].dt.floor("D"))[["symbol", "day"]].drop_duplicates()
    D = D.merge(at5.assign(entry=True), on=["symbol", "day"], how="left")
    D = D.merge(at5.assign(day=at5["day"] - DAY, exit=True), on=["symbol", "day"], how="left")
    b["pday"] = (b["t"] - pd.Timedelta(minutes=5)).dt.floor("D")                 # the path's day: d 00:05 … (d+1) 00:00
    n_path = b.groupby(["symbol", "pday"]).size().rename("n_path").reset_index().rename(columns={"pday": "day"})
    D = D.merge(n_path, on=["symbol", "day"], how="left")
    b["cday"] = b["t"].dt.floor("D")                                             # the calendar day: the inputs' days
    whole = (b.groupby(["symbol", "cday"]).size() >= PATH_MIN).rename("whole").reset_index()
    parts = []
    for s, g in whole.groupby("symbol", sort=False):
        days = pd.date_range(g["cday"].min(), g["cday"].max() + DAY, freq="D")
        w = g.set_index("cday")["whole"].reindex(days, fill_value=False).astype(float)
        parts.append(pd.DataFrame({"symbol": s, "day": days, "day_before": w.shift(1).fillna(0).to_numpy() > 0, "n_month": w.shift(1).rolling(MONTH, min_periods=1).sum().fillna(0).to_numpy()}))
    W = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=["symbol", "day", "day_before", "n_month"])
    W["day"] = _ns(W["day"])
    D = D.merge(W, on=["symbol", "day"], how="left")
    f = pd.DataFrame({"symbol": fund["symbol"].astype(str).to_numpy(), "t": _ns(fund["ts"]).floor("min")})   # the archive's stamp carries milliseconds
    f["day"] = (f["t"] - pd.Timedelta(seconds=1)).dt.floor("D") + DAY            # a settlement in (d−1 00:00, d 00:00] is known at d 00:00
    D = D.merge(f[["symbol", "day"]].drop_duplicates().assign(funding=True), on=["symbol", "day"], how="left")
    o = pd.DataFrame({"symbol": oi["symbol"].astype(str).to_numpy(), "t": _ns(oi["ts"])})
    o["day"] = o["t"].dt.ceil("D")                                               # the 00:00 it is the latest row for
    o = o[o["day"] - o["t"] <= OI_WINDOW][["symbol", "day"]].drop_duplicates()
    D = D.merge(o.assign(oi_now=True), on=["symbol", "day"], how="left")
    D = D.merge(o.assign(day=o["day"] + DAY, oi_before=True), on=["symbol", "day"], how="left")
    D["path"], D["month"] = D["n_path"].fillna(0) >= PATH_MIN, D["n_month"].fillna(0) >= MONTH_MIN
    for k in CHECKS:
        D[k] = D[k].fillna(False).astype(bool)
    D["outcome"] = D["entry"] & D["exit"]
    D["stop_part"] = D["outcome"] & D["path"]
    D["guard_part"] = D["outcome"] & D[["day_before", "month", "funding", "oi_now", "oi_before"]].all(axis=1)
    return D.drop(columns=["n_path", "n_month"])


def table(E: pd.DataFrame) -> pd.DataFrame:
    cols = ["outcome", "stop_part", "guard_part", *CHECKS]
    rows = []
    for (lst, fold), g in [*E.groupby(["list", "fold"], sort=True), *((("both lists", f), g) for f, g in E.groupby("fold", sort=True)), (("both lists", "F1+F2"), E)]:
        rows.append({"list": lst, "fold": fold, "names": g["symbol"].nunique(), "days": g["day"].nunique(), "name_days": len(g), **{k: int(g[k].sum()) for k in cols}})
    return pd.DataFrame(rows)


def _read(path: Path, tcol: str, names: list[str], a: pd.Timestamp, b: pd.Timestamp, notnull: str | None = None, columns: tuple = ()) -> pd.DataFrame:
    import pyarrow.dataset as ds
    f = ds.field("symbol").isin(names) & (ds.field(tcol) >= a.to_pydatetime()) & (ds.field(tcol) < b.to_pydatetime())
    if notnull:
        f = f & ds.field(notnull).is_valid()
    return ds.dataset(path).to_table(filter=f, columns=["symbol", tcol, *columns]).to_pandas()


def count() -> pd.DataFrame:
    D = name_days()
    names = sorted(D["symbol"].unique())
    a, b = D["day"].min() - pd.Timedelta(days=MONTH + 1), D["day"].max() + 2 * DAY
    bars = _read(data.PROC / "candles_5m_archive.parquet", "open_time", names, a, b)
    fund = _read(data.PROC / "funding_archive.parquet", "ts", names, a, b).rename(columns={"ts": "ts"})
    oi = _read(data.PROC / "metrics.parquet", "ts", names, a, b, notnull="oi")
    E = eligible(D, bars, fund, oi)
    T = table(E)
    OUT.mkdir(parents=True, exist_ok=True)
    E.to_parquet(OUT / "name_days.parquet", index=False)
    T.to_csv(OUT / "count.csv", index=False)
    none = sorted(set(names) - set(E.loc[E["outcome"], "symbol"]))
    text = "\n".join(["# Decision DC1 — the label-free count of the squeeze study's name-days (F1+F2, the screener's ranks 1–120)\n",
                      f"generated {pd.Timestamp.now('UTC'):%Y-%m-%d %H:%M} UTC · timestamps and null flags only: no price, no return, no forecast. {len(names)} names; first day {D['day'].min().date()}, "
                      f"last {D['day'].max().date()}. `outcome` = a bar at d 00:05 and at (d+1) 00:05; `stop_part` = outcome and ≥ {PATH_MIN} bars on the day's path; `guard_part` = outcome and every input "
                      "known at d 00:00 (the last five columns).\n", T.to_markdown(index=False), "\n", f"Names with no name-day that has an outcome: {none or 'none'}\n"])
    (OUT / "count.md").write_text(text)
    (OUT / "count.json").write_text(json.dumps({"names": len(names), "rows": {"bars": len(bars), "funding": len(fund), "oi": len(oi)}, "names_without_outcome": none}, indent=1))
    print(text, flush=True)
    return T



# ======================================================================================================================================
# R103 (PLAN §8, registered 2026-11-28) — the read. Nothing above this line opens a price.
# ======================================================================================================================================
REG = "R103"
R_OUT = OUT / "r103"
GUARD_FILE = Path("ft2/r103_guard.json")                     # the guard IS this file: written on F1 before F2's outcome is built
LISTS_MD5 = {"members": "0e55255d37412d3b63a021d3c8a732ab", "next sixty": "4837edbeb23039da9dc56be6bd8d92ac"}
COUNTED = {"name_days": 57_960, "stop_part": 57_929, "guard_part": 57_750, "guard_F1": 28_955, "guard_F2": 28_795}   # the count of 2026-11-27
INPUTS = ("ret_1d", "turn_x", "range_1d", "fund_1d", "oi_1d")
SQUEEZE, SQUEEZES = 0.30, (0.30, 0.50, 1.00)                 # the gate's level; the described ones beside
STOP, STOPS = 0.20, (0.20, 0.10, 0.15, 0.30, 0.50)           # the gate's level first
FLAGS, FLAGS_DESCRIBED = 6, (2, 12)                          # 5 % of 120 a day; 2 % and 10 % described
LIFT_BAR, MIN_SQ, DRAWS, SEED = 3.0, 30, 2000, 103
T_BAR = 1.645
FIVE = pd.Timedelta(minutes=5)
LOOKBACK = pd.Timedelta(days=45)                             # the causal check's window of bars before d 00:00
STRATEGY = "squeeze: the one-day squeeze on F1+F2's ranks 1-120, no model - (A) the guard fitted on F1 read on F2, (B) the stop at +20 %"


def _md5(p: Path | str) -> str:
    return hashlib.md5(Path(p).read_bytes()).hexdigest()


def _now() -> str:
    return f"{pd.Timestamp.now('UTC'):%Y-%m-%d %H:%M:%S} UTC"


def _sid(x, names: list[str]) -> np.ndarray:
    return pd.Categorical(x, categories=names).codes.astype(np.int64)


def _tag(s: float) -> str:
    return f"{round(s * 100)}"


def _col(x) -> pd.Series:
    return pd.Series(x).reset_index(drop=True)


def guard() -> None:
    """The block exists without DRAFT in its heading; no (R103, ·) ledger row and no gate file on disk — once."""
    m = re.search(rf"^### {REG} .*$", bt.PLAN.read_text(), flags=re.M) if bt.PLAN.exists() else None
    if not m:
        raise SystemExit(f"no '### {REG} ' block in {bt.PLAN}: write the registration before the read")
    if "DRAFT" in m.group(0):
        raise SystemExit(f"{REG}'s heading says DRAFT: no read before Vadim's word on its text")
    r = pd.read_csv(bt.READS) if bt.READS.exists() else pd.DataFrame(columns=["registration", "fold"])
    if (r["registration"].astype(str) == REG).any() or (R_OUT / "gate.json").exists():
        raise SystemExit(f"{REG} has been read ({bt.READS} or {R_OUT}): once")


# ---- (A): the five inputs known at d 00:00 -------------------------------------------------------------------------------------------
def inputs(K: pd.DataFrame, bars: pd.DataFrame, fund: pd.DataFrame, oi: pd.DataFrame) -> pd.DataFrame:
    """One row a name-day of `K` (symbol, day), in K's order: the five inputs, each from rows known at d 00:00.
      ret_1d    the close of the last bar that opened before d 00:00 over the close of the last bar that opened before (d−1) 00:00, − 1
      turn_x    Σ close × volume of day d−1 (a whole day) over the median of the same on the whole days among d−31 … d−2
      range_1d  (the high − the low) / the first open of day d−1 (a whole day)
      fund_1d   Σ the rates settled in (d−1 00:00, d 00:00], the stamp floored to the minute
      oi_1d     the open interest's last non-null row in [d 00:00 − 15 min, d 00:00] over the same a day earlier
    A whole day has ≥ 280 bars. `age_ret` (bars back to the older of ret_1d's two closes; 1 = the bar before midnight) and `n_med` (the
    days under the median) are label-free notes for validity's record."""
    K = pd.DataFrame({"symbol": K["symbol"].astype(str).to_numpy(), "day": _ns(K["day"])})
    names = sorted(K["symbol"].unique())
    K["sid"] = _sid(K["symbol"], names)
    b = pd.DataFrame({"sid": _sid(bars["symbol"], names), "t": _ns(bars["open_time"]), **{k: bars[k].to_numpy(float) for k in ("open", "high", "low", "close", "volume")}})
    b = b[b["sid"] >= 0].sort_values("t", kind="stable").reset_index(drop=True)

    def last_close(at):
        q = pd.DataFrame({"sid": K["sid"].to_numpy(), "at": pd.DatetimeIndex(at), "i": np.arange(len(K))}).sort_values("at", kind="stable")
        m = pd.merge_asof(q, b[["sid", "t", "close"]], left_on="at", right_on="t", by="sid", allow_exact_matches=False).sort_values("i")
        return m["close"].to_numpy(), ((m["at"] - m["t"]) / FIVE).to_numpy()
    c1, a1 = last_close(K["day"])
    c0, a0 = last_close(K["day"] - DAY)
    with np.errstate(divide="ignore", invalid="ignore"):
        K["ret_1d"] = c1 / c0 - 1
    K["age_ret"] = np.fmax(a1, a0)

    b["cday"] = b["t"].dt.floor("D")
    b["turn"] = b["close"] * b["volume"]
    A = b.groupby(["sid", "cday"], sort=False).agg(n=("close", "size"), o=("open", "first"), h=("high", "max"), l=("low", "min"), turn=("turn", "sum")).reset_index()
    A = A[A["n"] >= PATH_MIN]
    y = K[["sid", "day"]].merge(A.assign(day=A["cday"] + DAY), on=["sid", "day"], how="left")
    with np.errstate(divide="ignore", invalid="ignore"):
        K["range_1d"] = ((y["h"] - y["l"]) / y["o"]).to_numpy()
    K["turn_x"], K["n_med"] = np.nan, 0.0
    if len(A):
        days = pd.date_range(A["cday"].min(), max(K["day"].max(), A["cday"].max()), freq="D")
        T = A.pivot(index="cday", columns="sid", values="turn").reindex(index=days, columns=range(len(names)))
        last, med, cnt = T.shift(1).to_numpy(), T.shift(2).rolling(MONTH, min_periods=1).median().to_numpy(), T.shift(2).rolling(MONTH, min_periods=1).count().to_numpy()
        ix = days.get_indexer(pd.DatetimeIndex(K["day"]))
        ok, j = ix >= 0, K["sid"].to_numpy()
        with np.errstate(divide="ignore", invalid="ignore"):
            K.loc[ok, "turn_x"] = last[ix[ok], j[ok]] / med[ix[ok], j[ok]]
        K.loc[ok, "n_med"] = cnt[ix[ok], j[ok]]

    f = pd.DataFrame({"sid": _sid(fund["symbol"], names), "t": _ns(fund["ts"]).floor("min"), "rate": fund["rate"].to_numpy(float)})
    f = f[f["sid"] >= 0].sort_values("t", kind="stable")
    f["day"] = (f["t"] - pd.Timedelta(seconds=1)).dt.floor("D") + DAY
    F = f.groupby(["sid", "day"])["rate"].sum(min_count=1).rename("fund_1d").reset_index()
    K["fund_1d"] = K[["sid", "day"]].merge(F, on=["sid", "day"], how="left")["fund_1d"].to_numpy()

    o = pd.DataFrame({"sid": _sid(oi["symbol"], names), "t": _ns(oi["ts"]), "oi": oi["oi"].to_numpy(float)})
    o = o[(o["sid"] >= 0) & o["oi"].notna()]
    o["day"] = o["t"].dt.ceil("D")
    o = o[o["day"] - o["t"] <= OI_WINDOW].sort_values("t", kind="stable").drop_duplicates(["sid", "day"], keep="last")[["sid", "day", "oi"]]
    now = K[["sid", "day"]].merge(o, on=["sid", "day"], how="left")["oi"].to_numpy()
    before = K[["sid", "day"]].merge(o.assign(day=o["day"] + DAY), on=["sid", "day"], how="left")["oi"].to_numpy()
    with np.errstate(divide="ignore", invalid="ignore"):
        K["oi_1d"] = now / before
    return K[["symbol", "day", *INPUTS, "age_ret", "n_med"]]


def causal_gap(K: pd.DataFrame, bars: pd.DataFrame, fund: pd.DataFrame, oi: pd.DataFrame, inputs_=None) -> float:
    """Validity (2): the largest |difference| between the inputs on everything and the inputs of each day d recomputed with every bar
    that opens at or after d 00:00 and every funding / open-interest row stamped after d 00:00 REMOVED (a settlement and an open-interest
    row AT d 00:00 are the inputs' own). 0.0 = identical; a value on one side only = inf."""
    fn = inputs_ or inputs
    K = pd.DataFrame({"symbol": K["symbol"].astype(str).to_numpy(), "day": _ns(K["day"])})
    full = fn(K, bars, fund, oi)
    tb, tf, to = _ns(bars["open_time"]).asi8, _ns(fund["ts"]).floor("min").asi8, _ns(oi["ts"]).asi8
    ob, of, oo = np.argsort(tb, kind="stable"), np.argsort(tf, kind="stable"), np.argsort(to, kind="stable")
    bars, fund, oi, tb, tf, to = bars.iloc[ob], fund.iloc[of], oi.iloc[oo], tb[ob], tf[of], to[oo]
    gap, back, two = 0.0, LOOKBACK.value, (2 * DAY).value
    for d, g in K.groupby("day", sort=True):
        x = d.value
        part = fn(g, bars.iloc[np.searchsorted(tb, x - back, "left"):np.searchsorted(tb, x, "left")], fund.iloc[np.searchsorted(tf, x - two, "left"):np.searchsorted(tf, x, "right")],
                  oi.iloc[np.searchsorted(to, x - two, "left"):np.searchsorted(to, x, "right")])
        for k in INPUTS:
            a, c = full.loc[g.index, k].to_numpy(float), part[k].to_numpy(float)
            na, nc = np.isnan(a), np.isnan(c)
            if (na != nc).any():
                return float("inf")
            m = ~na
            if m.any():
                with np.errstate(invalid="ignore"):
                    gap = max(gap, float(np.where(a[m] == c[m], 0.0, np.abs(a[m] - c[m])).max()))
    return gap


def ranked(X: pd.DataFrame) -> pd.DataFrame:
    """Each input ranked across the day's name-days to (0, 1], minus one half (`x_…`); an input that is not finite sits at the middle."""
    R = X.copy()
    for k in INPUTS:
        v = R[k].where(np.isfinite(R[k]))
        R[f"x_{k}"] = (v.groupby(R["day"]).rank(pct=True) - 0.5).fillna(0.0)
    return R


# ---- the outcome and (B)'s walk ------------------------------------------------------------------------------------------------------
def walk(S: pd.DataFrame, bars: pd.DataFrame, levels=STOPS, entry_tod: pd.Timedelta = FIVE) -> pd.DataFrame:
    """One row a name-day of `S` (symbol, day), in S's order. `entry` = the close of the bar that opens at d 00:05, `exit` = the same at
    (d+1) 00:05, r = exit / entry − 1. For a level s: the first bar from d 00:10 to (d+1) 00:00 whose high ≥ entry × (1 + s) triggers
    (`trig_t_…`, `trig_high_…`); the fill is the NEXT existing bar's open (`fill_t_…`, `fill_…`); c = exit / fill − 1.
    `entry_tod` is the entry bar's OPEN time of day: R103's 00:05 (its close is the price at 00:10 by the clock); R104's (S) passes
    00:00 — the book's own mark, the close the backtester stamps 00:05 — and every bar above moves five minutes earlier with it."""
    K = pd.DataFrame({"symbol": S["symbol"].astype(str).to_numpy(), "day": _ns(S["day"])})
    names = sorted(K["symbol"].unique())
    K["sid"] = _sid(K["symbol"], names)
    b = pd.DataFrame({"sid": _sid(bars["symbol"], names), "t": _ns(bars["open_time"]), **{k: bars[k].to_numpy(float) for k in ("open", "high", "close")}})
    b = b[b["sid"] >= 0].sort_values(["sid", "t"], kind="stable").reset_index(drop=True)
    same = (b["sid"].shift(-1) == b["sid"]).to_numpy()
    b["nt"], b["nopen"] = b["t"].shift(-1).where(same), b["open"].shift(-1).where(same)
    eb = b.loc[(b["t"] - b["t"].dt.floor("D")) == entry_tod, ["sid", "t", "close"]]
    eb = eb.assign(day=eb["t"].dt.floor("D"))[["sid", "day", "close"]]
    K = K.merge(eb.rename(columns={"close": "entry"}), on=["sid", "day"], how="left")
    K = K.merge(eb.assign(day=eb["day"] - DAY).rename(columns={"close": "exit"}), on=["sid", "day"], how="left")
    K["r"] = K["exit"] / K["entry"] - 1
    b["day"] = (b["t"] - entry_tod).dt.floor("D")
    P = b.merge(K[["sid", "day", "entry"]], on=["sid", "day"])
    P = P[P["t"] >= P["day"] + entry_tod + FIVE].sort_values(["sid", "t"], kind="stable")  # never the entry bar
    for s in levels:
        h = P[P["high"] >= P["entry"] * (1 + s)].drop_duplicates(["sid", "day"], keep="first")
        g = _tag(s)
        K = K.merge(h[["sid", "day", "t", "high", "nt", "nopen"]].rename(columns={"t": f"trig_t_{g}", "high": f"trig_high_{g}", "nt": f"fill_t_{g}", "nopen": f"fill_{g}"}), on=["sid", "day"], how="left")
        K[f"c_{g}"] = K["exit"] / K[f"fill_{g}"] - 1
    if len(K) != len(S):
        raise ValueError("a bar is in the table twice: the walk's rows are not the name-days")
    return K.drop(columns="sid")


def walk_ok(W: pd.DataFrame, levels=STOPS, entry_tod: pd.Timedelta = FIVE, whole: bool = True) -> bool:
    """Validity (4): an entry and an exit on every row (`whole`); every fill after its trigger bar and no later than the exit bar; no
    trigger in the entry bar."""
    ok = bool(np.isfinite(W["entry"]).all() and np.isfinite(W["exit"]).all() and (W["entry"] > 0).all()) if whole else True
    for s in levels:
        g = _tag(s)
        h = W[W[f"trig_t_{g}"].notna()]
        ok = ok and bool((h[f"fill_t_{g}"] > h[f"trig_t_{g}"]).all() and (h[f"trig_t_{g}"] >= h["day"] + entry_tod + FIVE).all() and (h[f"fill_t_{g}"] <= h["day"] + DAY + entry_tod).all()
                         and np.isfinite(h[f"fill_{g}"]).all() and (h[f"fill_{g}"] > 0).all() and (h[f"trig_high_{g}"] >= h["entry"] * (1 + s)).all())
    return ok


# ---- (A): the guard ------------------------------------------------------------------------------------------------------------------
def fit_guard(X: np.ndarray, y: np.ndarray) -> dict:
    """The ONE fit: a logistic regression of "squeeze day" on the five ranked inputs, L2 at C = 1, an intercept."""
    from sklearn.linear_model import LogisticRegression
    m = LogisticRegression(C=1.0, fit_intercept=True, solver="lbfgs", max_iter=10_000, tol=1e-10).fit(np.asarray(X, float), np.asarray(y, bool))
    return {"registration": REG, "inputs": list(INPUTS), "coef": [float(c) for c in m.coef_[0]], "intercept": float(m.intercept_[0]),
            "fit": {"fold": "F1", "name_days": int(len(y)), "squeeze_days": int(np.sum(y)), "level": SQUEEZE, "penalty": "l2", "C": 1.0}}


def score(R: pd.DataFrame, g: dict) -> np.ndarray:
    return R[[f"x_{k}" for k in g["inputs"]]].to_numpy(float) @ np.asarray(g["coef"], float) + g["intercept"]


def flag(day, symbol, s, k: int = FLAGS) -> np.ndarray:
    """The k highest scores of each day (a tie goes to the earlier symbol)."""
    o = pd.DataFrame({"day": _col(day), "symbol": np.asarray(symbol, dtype=str), "s": np.asarray(s, float)}).sort_values(["day", "s", "symbol"], ascending=[True, False, True], kind="stable")
    return (o.groupby("day", sort=False).cumcount() < k).sort_index().to_numpy()


def lift(day, flagged, squeeze, draws: int = DRAWS, seed: int = SEED) -> dict:
    """The recall (the share of the squeeze days that were flagged), the lift = recall / the share of name-days flagged, and the lift's
    5th and 95th percentile over `draws` bootstrap draws of the days."""
    f, q = np.asarray(flagged, bool), np.asarray(squeeze, bool)
    T = pd.DataFrame({"day": _col(day), "n": 1.0, "k": f.astype(float), "sq": q.astype(float), "hit": (f & q).astype(float)}).groupby("day").sum().to_numpy()
    n, k, sq, hit = T.sum(axis=0)
    rng = np.random.default_rng(seed)
    B = T[rng.integers(0, len(T), (draws, len(T)))].sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        rec = B[:, 3] / B[:, 2]
        L = rec / (B[:, 1] / B[:, 0])
        out = {"name_days": int(n), "days": int(len(T)), "flagged": int(k), "squeeze_days": int(sq), "caught": int(hit), "recall": float(hit / sq) if sq else float("nan"),
               "share_flagged": float(k / n), "lift": float(hit / sq / (k / n)) if sq and k else float("nan")}
    ok = np.isfinite(L)
    out.update({"lift_p5": float(np.percentile(L[ok], 5)) if ok.any() else float("nan"), "lift_p95": float(np.percentile(L[ok], 95)) if ok.any() else float("nan"),
                "recall_p5": float(np.percentile(rec[ok], 5)) if ok.any() else float("nan"), "recall_p95": float(np.percentile(rec[ok], 95)) if ok.any() else float("nan"), "draws": int(draws), "draws_without_a_squeeze_day": int((~ok).sum())})
    return out


def verdict_a(n1: int, n2: int | None, a: dict | None) -> str:
    if n1 < MIN_SQ or n2 is None or n2 < MIN_SQ:
        return "NOT DETECTABLE BY COUNT"
    if a["lift"] >= LIFT_BAR and a["lift_p5"] > 1:
        return "SEEN"
    if a["lift_p95"] < LIFT_BAR:
        return "NOT SEEN"
    return "NOT DETECTABLE"


# ---- (B): the continuation -----------------------------------------------------------------------------------------------------------
def cmean(x, g) -> dict:
    """The mean, its standard error clustered by `g` (the sandwich with G / (G − 1)), t."""
    x = np.asarray(x, float)
    if not len(x):
        return {"n": 0, "clusters": 0, "mean": float("nan"), "se": float("nan"), "t": float("nan")}
    m = x.mean()
    e = pd.Series(x - m).groupby(_col(g)).sum().to_numpy()
    G = len(e)
    se = float(np.sqrt(G / (G - 1) * (e ** 2).sum()) / len(x)) if G > 1 else float("nan")
    return {"n": int(len(x)), "clusters": int(G), "mean": float(m), "se": se, "t": float(m / se) if se and np.isfinite(se) else float("nan")}


def verdict_b(t: float, m1: float, m2: float) -> str:
    if np.isfinite(t) and t >= T_BAR and m1 > 0 and m2 > 0:
        return "CONTINUES"
    if np.isfinite(t) and t <= -T_BAR and m1 < 0 and m2 < 0:
        return "REVERTS"
    return "NEITHER"


def b_row(W: pd.DataFrame, s: float = STOP, parts: tuple = ("F1", "F2")) -> dict:
    """(B) at a level: the continuation over the name-days that triggered, clustered by day; each fold's mean; the stop's price in bps a
    position = the trigger rate × (− the mean continuation), with its clustered se over every name-day (negative = the stop saves)."""
    g = _tag(s)
    h = W[W[f"trig_t_{g}"].notna()]
    p = cmean(h[f"c_{g}"], h["day"])
    f = {k: (float(h.loc[h["fold"] == k, f"c_{g}"].mean()) if (h["fold"] == k).any() else float("nan")) for k in parts}
    price = cmean(np.where(W[f"trig_t_{g}"].notna(), -W[f"c_{g}"].fillna(0.0), 0.0) * 1e4, W["day"])
    return {"level": s, "name_days": int(len(W)), "triggers": p["n"], "rate": p["n"] / len(W) if len(W) else float("nan"), "days_with_a_trigger": p["clusters"], "mean_c": p["mean"], "se": p["se"], "t": p["t"],
            **f, **{f"triggers_{k}": int((h["fold"] == k).sum()) for k in parts},
            "price_bps": price["mean"], "price_se": price["se"], "price_lo": price["mean"] - T_BAR * price["se"], "price_hi": price["mean"] + T_BAR * price["se"]}


# ---- the read ------------------------------------------------------------------------------------------------------------------------
def _load(D: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    names = sorted(D["symbol"].unique())
    a, b = D["day"].min() - pd.Timedelta(days=MONTH + 3), D["day"].max() + 2 * DAY
    bars = _read(data.PROC / "candles_5m_archive.parquet", "open_time", names, a, b, columns=("open", "high", "low", "close", "volume"))
    fund = _read(data.PROC / "funding_archive.parquet", "ts", names, a, b, columns=("rate",))
    oi = _read(data.PROC / "metrics.parquet", "ts", names, a, b, notnull="oi", columns=("oi",))
    for x in (bars, fund, oi):
        x["symbol"] = x["symbol"].astype(str).astype("category")
    return bars, fund, oi


def _unkeep() -> None:
    for p in (GUARD_FILE, R_OUT / "guard.json", R_OUT / "gate.json", R_OUT / "days.parquet", R_OUT / "read.md"):
        Path(p).unlink(missing_ok=True)


def _void(v: dict, why: str) -> None:
    _unkeep()
    R_OUT.mkdir(parents=True, exist_ok=True)
    (R_OUT / "validity.json").write_text(json.dumps({**v, "status": "FAIL", "why": why}, indent=1, default=str))
    (R_OUT / "read.md").write_text(f"# {REG} — **VOID**: {why}; no number was printed or kept (`validity.json`)\n")
    print(f"validity FAIL — {why}; the read is void; wrote {R_OUT}/", flush=True)
    raise SystemExit(2)


def read(world: tuple | None = None, expect: bool = True) -> dict:
    """ONE pass. `world` = (D, bars, fund, oi) replaces the frozen lists and the tables (the planted tests; `expect=False` drops the
    comparisons with the registration's md5s and counts)."""
    guard()
    R_OUT.mkdir(parents=True, exist_ok=True)
    v: dict = {"registration": REG, "started": _now()}
    try:
        R, W, g, v = _pass(world, expect, v)
    except SystemExit:
        raise
    except BaseException:
        _unkeep()
        raise
    # ---- the gates ----
    G2 = R[R["fold"] == "F2"]
    n1, n2 = int(R.loc[R["fold"] == "F1", "squeeze"].sum()), int(G2["squeeze"].sum())
    a = lift(G2["day"], G2["flag"], G2["squeeze"]) if g is not None and n2 >= MIN_SQ else None
    word_a = verdict_a(n1, n2, a)
    if word_a == "NOT DETECTABLE BY COUNT":                                # no guard: the file does not stay
        GUARD_FILE.unlink(missing_ok=True)
        (R_OUT / "guard.json").unlink(missing_ok=True)
    b = b_row(W)
    word_b = verdict_b(b["t"], b["F1"], b["F2"])
    gate = {"registration": REG, "validity": "PASS", "a": {"verdict": word_a, "squeeze_days_F1": n1, "squeeze_days_F2": n2, "level": SQUEEZE, "flags_a_day": FLAGS, "bar": LIFT_BAR, **(a or {}),
                                                            "guard_md5": v.get("guard", {}).get("md5") if word_a != "NOT DETECTABLE BY COUNT" else None},
            "b": {"verdict": word_b, "bar": T_BAR, **b}}
    (R_OUT / "gate.json").write_text(json.dumps(gate, indent=1, default=str))
    bt.READS.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"read_at": f"{pd.Timestamp.now('UTC'):%Y-%m-%d %H:%M} UTC", "registration": REG, "fold": ["F1", "F2"], "strategy": STRATEGY,
                  "params": json.dumps({"squeeze": SQUEEZE, "stop": STOP, "flags_a_day": FLAGS, "lift_bar": LIFT_BAR, "t_bar": T_BAR, "draws": DRAWS, "seed": SEED, "lists_md5": v["lists_md5"],
                                        "guard_md5": gate["a"]["guard_md5"]})}).to_csv(bt.READS, mode="a", header=not bt.READS.exists(), index=False)
    lines = [f"{REG} validity PASS — name-days {v['counts']}; the inputs' causal gap {v['causal_gap']}; the guard's file {v.get('guard', {}).get('md5')} written {v.get('guard', {}).get('written')}, "
             f"F2's outcome built {v.get('f2_outcome_built')}; the stop walk ok",
             f"{REG} (A): {word_a} — squeeze days (r ≥ +{SQUEEZE:.0%}) F1 {n1}, F2 {n2}" + ("" if a is None else
             f"; on F2 the guard flagged {a['flagged']} of {a['name_days']} name-days ({a['share_flagged']:.2%}) and caught {a['caught']} of {a['squeeze_days']} squeeze days: recall {a['recall']:.1%} "
             f"({a['recall_p5']:.1%} … {a['recall_p95']:.1%}), LIFT {a['lift']:.2f} (5th … 95th percentile {a['lift_p5']:.2f} … {a['lift_p95']:.2f}; the bar {LIFT_BAR:g} with the 5th above 1)"),
             f"{REG} (B): {word_b} — the +{STOP:.0%} stop triggered on {b['triggers']} of {b['name_days']} name-days ({b['rate']:.2%}; F1 {b['triggers_F1']}, F2 {b['triggers_F2']}); the continuation after the "
             f"one-bar-late fill {b['mean_c'] * 1e4:+.1f} bps (se {b['se'] * 1e4:.1f}, t {b['t']:+.2f}; F1 {b['F1'] * 1e4:+.1f}, F2 {b['F2'] * 1e4:+.1f}); the stop's price {b['price_bps']:+.2f} bps a position "
             f"({b['price_lo']:+.2f} … {b['price_hi']:+.2f}; negative = the stop saves)"]
    print("\n".join(lines), flush=True)
    text = "\n\n".join([f"# {REG} — the one-day squeeze on F1+F2 (ranks 1–120, no model): (A) **{word_a}**, (B) **{word_b}**", f"generated {_now()} · `gate.json`, `validity.json`, `days.parquet` beside this file", *lines])
    (R_OUT / "read.md").write_text(text + "\n")
    try:                                                                   # the described rows decide nothing: a defect in them must not cost the read
        W.merge(R.drop(columns=["list", "fold", "r"]), on=["symbol", "day"], how="left").to_parquet(R_OUT / "days.parquet", index=False)
        d = describe(R, W, g if word_a != "NOT DETECTABLE BY COUNT" else None)
        (R_OUT / "read.md").write_text(text + "\n\n" + d + "\n")
        print(d, flush=True)
    except Exception:                                                      # noqa: BLE001
        import traceback
        traceback.print_exc()
    return gate


def _pass(world, expect: bool, v: dict):
    """Validity (1)–(4) and everything the gates need, silently. Returns R (the guard's name-days: inputs, ranks, r, squeeze, score, flag),
    W (the stop's name-days: the walk), the guard (or None) and the validity record."""
    v["lists_md5"] = {k: _md5(p) for k, p in LISTS.items()}
    if expect and v["lists_md5"] != LISTS_MD5:
        _void(v, "validity (1): a list is not the registration's")
    D = name_days() if world is None else world[0].copy()
    bars, fund, oi = _load(D) if world is None else world[1:]
    print(f"{_now()} loaded: {len(bars):,} bars, {len(fund):,} settlements, {len(oi):,} open-interest rows", flush=True)
    E = eligible(D, bars, fund, oi)
    v["counts"] = {"name_days": int(len(E)), "stop_part": int(E["stop_part"].sum()), "guard_part": int(E["guard_part"].sum()),
                   "guard_F1": int((E["guard_part"] & (E["fold"] == "F1")).sum()), "guard_F2": int((E["guard_part"] & (E["fold"] == "F2")).sum())}
    p = OUT / "name_days.parquet"
    if expect and p.exists():                                              # the counted file itself, row by row
        old = pd.read_parquet(p)
        old["day"], old["symbol"] = _ns(old["day"]), old["symbol"].astype(str)
        m = E.merge(old, on=["list", "fold", "symbol", "day"], suffixes=("", "_counted"))
        v["same_as_counted_file"] = bool(len(m) == len(E) == len(old) and all((m[k].to_numpy(bool) == m[f"{k}_counted"].to_numpy(bool)).all() for k in ("outcome", "stop_part", "guard_part", *CHECKS)))
    if expect and (v["counts"] != COUNTED or v.get("same_as_counted_file") is False):
        _void(v, "validity (1): the name-days are not the counted ones")
    key = ["list", "fold", "symbol", "day"]
    G = E.loc[E["guard_part"], key].reset_index(drop=True)
    S = E.loc[E["stop_part"], key].reset_index(drop=True)
    X = inputs(G, bars, fund, oi)
    print(f"{_now()} the inputs; the causal check…", flush=True)
    v["causal_gap"] = causal_gap(G, bars, fund, oi)
    v["inputs_not_finite"] = {k: int((~np.isfinite(X[k])).sum()) for k in INPUTS}
    v["ret_1d_close_older_than_an_hour"] = int((X["age_ret"] > 12).sum())
    v["turn_x_days_under_the_median_min"] = float(X["n_med"].min()) if len(X) else None
    if v["causal_gap"] != 0.0:
        _void(v, "validity (2): an input changes when the rows at or after d 00:00 are removed")
    R = ranked(pd.concat([G, X[list(INPUTS)]], axis=1))
    # ---- F1's outcome, the fit, the file — and only then F2's outcome ----
    is1 = S["fold"] == "F1"
    W1 = walk(S[is1], bars)
    r1 = R[["symbol", "day"]].merge(W1[["symbol", "day", "r"]], on=["symbol", "day"], how="left")["r"].to_numpy()
    f1 = (R["fold"] == "F1").to_numpy()
    if not np.isfinite(r1[f1]).all():
        _void(v, "validity (1): a guard name-day of F1 has no outcome")
    n1 = int((r1[f1] >= SQUEEZE).sum())
    g = None
    if n1 >= MIN_SQ:
        g = fit_guard(R.loc[f1, [f"x_{k}" for k in INPUTS]].to_numpy(float), r1[f1] >= SQUEEZE)
        GUARD_FILE.write_text(json.dumps(g, indent=1) + "\n")
        g = json.loads(GUARD_FILE.read_text())                             # the FILE is the guard
        shutil.copyfile(GUARD_FILE, R_OUT / "guard.json")
        v["guard"] = {"md5": _md5(GUARD_FILE), "written": _now(), "file": str(GUARD_FILE)}
        print(f"{v['guard']['written']} the guard's file {GUARD_FILE} md5 {v['guard']['md5']} — written before F2's outcome column is built", flush=True)
    v["f2_outcome_built"] = _now()
    if g is not None and not (GUARD_FILE.exists() and _md5(GUARD_FILE) == v["guard"]["md5"]):
        _void(v, "validity (3): the guard's file is not the one logged before F2's outcome")
    W2 = walk(S[~is1], bars)
    W = pd.concat([S[is1].reset_index(drop=True).join(W1.drop(columns=["symbol", "day"])), S[~is1].reset_index(drop=True).join(W2.drop(columns=["symbol", "day"]))], ignore_index=True)
    v["walk_ok"] = walk_ok(W)
    if not v["walk_ok"]:
        _void(v, "validity (4): a stop fill is not after its trigger bar, or a trigger is in the entry bar")
    R["r"] = R[["symbol", "day"]].merge(W[["symbol", "day", "r"]], on=["symbol", "day"], how="left")["r"].to_numpy()
    if not np.isfinite(R["r"]).all():
        _void(v, "validity (1): a guard name-day has no outcome")
    R["squeeze"] = R["r"] >= SQUEEZE
    R["score"], R["flag"] = np.nan, False
    if g is not None:
        R["score"] = score(R, g)
        f2 = (R["fold"] == "F2").to_numpy()
        R.loc[f2, "flag"] = flag(R.loc[f2, "day"], R.loc[f2, "symbol"], R.loc[f2, "score"])
    v["status"] = "PASS"
    (R_OUT / "validity.json").write_text(json.dumps(v, indent=1, default=str))
    return R, W, g, v


# ---- the described rows: deciding nothing --------------------------------------------------------------------------------------------
def describe(R: pd.DataFrame, W: pd.DataFrame, g: dict | None) -> str:
    out = ["## Described — deciding nothing"]
    # (a) the squeeze days
    rows = []
    for (fold, lst), x in [*W.groupby(["fold", "list"], sort=True), *(((f, "both lists"), x) for f, x in W.groupby("fold", sort=True)), (("F1+F2", "both lists"), W)]:
        rows.append({"fold": fold, "list": lst, "name_days": len(x), **{f"≥ +{q:.0%}": int((x["r"] >= q).sum()) for q in SQUEEZES}, "share ≥ +30 %": f"{(x['r'] >= SQUEEZE).mean():.3%}"})
    out += ["### (a) the squeeze days (every name-day with an outcome)", pd.DataFrame(rows).to_markdown(index=False)]
    q = W[W["r"] >= SQUEEZE]
    per = q.groupby("day").size()
    out.append(f"On the same day: {len(q)} squeeze days fall on {len(per)} days; the most on one day {int(per.max()) if len(per) else 0}; "
               f"{int(per[per >= 3].sum()) if len(per) else 0} of them on days with three or more.")
    mo = W.assign(month=W["day"].dt.strftime("%Y-%m"), sq=W["r"] >= SQUEEZE).groupby("month")["sq"].sum().astype(int)
    out.append("By month: " + ", ".join(f"{k} {n}" for k, n in mo.items()))
    # (b) the guard
    G2 = R[R["fold"] == "F2"]
    if g is not None and len(G2):
        rows = []
        for k in (FLAGS_DESCRIBED[0], FLAGS, FLAGS_DESCRIBED[1]):
            a = lift(G2["day"], flag(G2["day"], G2["symbol"], G2["score"], k), G2["squeeze"])
            rows.append({"flag": f"the guard, {k} a day", "share flagged": f"{a['share_flagged']:.2%}", "caught": a["caught"], "recall": f"{a['recall']:.1%}", "lift": f"{a['lift']:.2f}", "5th … 95th": f"{a['lift_p5']:.2f} … {a['lift_p95']:.2f}"})
        for k, c in zip(g["inputs"], g["coef"]):
            a = lift(G2["day"], flag(G2["day"], G2["symbol"], np.sign(c) * G2[f"x_{k}"], FLAGS), G2["squeeze"])
            rows.append({"flag": f"{k} alone ({'high' if c >= 0 else 'low'}, the coefficient's side), {FLAGS} a day", "share flagged": f"{a['share_flagged']:.2%}", "caught": a["caught"], "recall": f"{a['recall']:.1%}", "lift": f"{a['lift']:.2f}",
                         "5th … 95th": f"{a['lift_p5']:.2f} … {a['lift_p95']:.2f}"})
        out += ["### (b) the guard on F2", pd.DataFrame(rows).to_markdown(index=False),
                "The coefficients (on ranks in (−½, ½]): " + ", ".join(f"{k} {c:+.3f}" for k, c in zip(g["inputs"], g["coef"])) + f"; the intercept {g['intercept']:+.3f}; fitted on F1's {g['fit']['name_days']} name-days, {g['fit']['squeeze_days']} squeeze days.",
                f"What the guard takes from a short on F2: the flagged name-days' mean r {G2.loc[G2['flag'], 'r'].mean() * 1e4:+.1f} bps (median {G2.loc[G2['flag'], 'r'].median() * 1e4:+.1f}, {int(G2['flag'].sum())} name-days; "
                f"share that fell {(G2.loc[G2['flag'], 'r'] < 0).mean():.1%}) against the unflagged {G2.loc[~G2['flag'], 'r'].mean() * 1e4:+.1f} (median {G2.loc[~G2['flag'], 'r'].median() * 1e4:+.1f}, share that fell {(G2.loc[~G2['flag'], 'r'] < 0).mean():.1%})."]
    # (c) the stop at the other levels, the other fills, the hour, the list
    rows = []
    for s in sorted(STOPS):
        b = b_row(W, s)
        rows.append({"stop": f"+{s:.0%}", "triggers": b["triggers"], "rate": f"{b['rate']:.2%}", "continuation bps": f"{b['mean_c'] * 1e4:+.1f}", "se": f"{b['se'] * 1e4:.1f}", "t": f"{b['t']:+.2f}", "F1": f"{b['F1'] * 1e4:+.1f}", "F2": f"{b['F2'] * 1e4:+.1f}",
                     "the stop's price, bps a position": f"{b['price_bps']:+.2f} ({b['price_lo']:+.2f} … {b['price_hi']:+.2f})"})
    out += ["### (c) the stop at each level (the gate's is +20 %)", pd.DataFrame(rows).to_markdown(index=False)]
    t = _tag(STOP)
    h = W[W[f"trig_t_{t}"].notna()]
    if len(h):
        at_level, at_high = cmean(h["exit"] / (h["entry"] * (1 + STOP)) - 1, h["day"]), cmean(h["exit"] / h[f"trig_high_{t}"] - 1, h["day"])
        slip = (h[f"fill_{t}"] / (h["entry"] * (1 + STOP)) - 1)
        out.append(f"The fill at +{STOP:.0%}: at the trigger price the continuation is {at_level['mean'] * 1e4:+.1f} bps (se {at_level['se'] * 1e4:.1f}); at the trigger bar's high {at_high['mean'] * 1e4:+.1f} (se {at_high['se'] * 1e4:.1f}); "
                   f"the one-bar-late fill stands {slip.mean() * 1e4:+.1f} bps above the trigger price on average (median {slip.median() * 1e4:+.1f}, the worst {slip.max() * 1e4:+.1f}).")
        hr = h[f"trig_t_{t}"].dt.hour.value_counts().reindex(range(24), fill_value=0)
        out.append("The hour of the trigger (UTC): " + ", ".join(f"{i:02d} {n}" for i, n in hr.items()))
        out.append("By list: " + "; ".join(f"{k}: {len(x)} triggers, continuation {x[f'c_{t}'].mean() * 1e4:+.1f} bps" for k, x in h.groupby("list", sort=True)))
        out.append("Where the triggered name-days ended (r at the next 00:05): " + ", ".join(f"{lab} {int(n)}" for lab, n in zip(("under 0", "0 … +20 %", "+20 … +30 %", "≥ +30 %"), np.histogram(h["r"], bins=[-np.inf, 0, STOP, SQUEEZE, np.inf])[0])))
    # (d) a blind short with and without the stop
    rows = []
    for s in (None, *sorted(STOPS)):
        if s is None:
            x, lab = -W["r"], "no stop"
        else:
            tg = _tag(s)
            x, lab = -np.where(W[f"trig_t_{tg}"].notna(), W[f"fill_{tg}"] / W["entry"] - 1, W["r"]), f"stop +{s:.0%}"
        x = pd.Series(np.asarray(x, float))
        rows.append({"a blind short's day, gross": lab, "mean bps": f"{x.mean() * 1e4:+.2f}", "median bps": f"{x.median() * 1e4:+.1f}", "the worst 0.1 % (bps)": f"{x.quantile(0.001) * 1e4:+.0f}", "the worst name-day (bps)": f"{x.min() * 1e4:+.0f}"})
    out += ["### (d) a blind short of every name-day, in at 00:05 and out at the next 00:05 or at the stop's fill (gross of costs and funding, in notional)", pd.DataFrame(rows).to_markdown(index=False)]
    # (e) the guard's flag against the stop
    if g is not None and len(h):
        m = h.merge(R[["symbol", "day", "flag", "fold"]].rename(columns={"fold": "gfold"}), on=["symbol", "day"], how="left")
        m = m[m["gfold"] == "F2"]
        fl, rest = m[m["flag"] == True], m[m["flag"] != True]  # noqa: E712
        out += ["### (e) F2's triggered name-days by the guard's flag",
                f"Flagged: {len(fl)} triggers, continuation {fl[f'c_{t}'].mean() * 1e4:+.1f} bps; the rest: {len(rest)} triggers, {rest[f'c_{t}'].mean() * 1e4:+.1f} bps."]
    return "\n\n".join(out)


# ======================================================================================================================================
# R104 (PLAN §8, registered 2026-11-28) — R103's stop and guard carried forward to F6 as DESCRIBED rows, no gate, beside R99's read.
# Nothing here runs before R99's (D) row is in the ledger; nothing here is logged there; a failure voids these rows only.
# ======================================================================================================================================
REG4 = "R104"
F_OUT = OUT / "r104"
GUARD_MD5 = "cc8350cc330bdc6abc05762a33e1396a"               # ft2/r103_guard.json as R103's read froze it: never refitted
F6_LIST = Path("ft2/screen_members_f6_coins.csv")            # as R91's session freezes it
FLAGS_F6 = 3                                                 # 5 % of the sixty members a day
ZERO = pd.Timedelta(0)


def guard_forward(fills: Path, gate: Path) -> None:
    """The block exists without DRAFT in its heading; (R99, F6) is in the ledger and its (D) gate and fills are on disk; the guard's
    file is R103's; these rows have not been written."""
    m = re.search(rf"^### {REG4} .*$", bt.PLAN.read_text(), flags=re.M) if bt.PLAN.exists() else None
    if not m:
        raise SystemExit(f"no '### {REG4} ' block in {bt.PLAN}: write the registration before the rows")
    if "DRAFT" in m.group(0):
        raise SystemExit(f"{REG4}'s heading says DRAFT: nothing before Vadim's word on its text")
    r = pd.read_csv(bt.READS) if bt.READS.exists() else pd.DataFrame(columns=["registration", "fold"])
    if not ((r["registration"].astype(str) == "R99") & (r["fold"].astype(str) == "F6")).any() or not Path(gate).exists() or not Path(fills).exists():
        raise SystemExit(f"{REG4}'s rows come after R99's (D): no (R99, F6) ledger row, or no {gate} / {fills}")
    if not GUARD_FILE.exists() or _md5(GUARD_FILE) != GUARD_MD5:
        raise SystemExit(f"{GUARD_FILE} is not R103's frozen guard ({GUARD_MD5})")
    if (F_OUT / "rows.json").exists():
        raise SystemExit(f"{REG4}'s rows are written ({F_OUT}): once")


def forward_name_days(lst: Path | str, start: pd.Timestamp, end: pd.Timestamp, fold: str = "F6") -> pd.DataFrame:
    """The member name-days of a forward span: each block's coins from the block's start to the next block's (30 days at most), the day
    kept if it is inside [start, end) and R103's exit bar, the one that opens at (d+1) 00:05, is before `end`."""
    m = pd.read_csv(lst)
    m["block"] = pd.to_datetime(m["block"], utc=True)
    starts, parts = sorted(m["block"].unique()), []
    for i, a in enumerate(starts):
        a = pd.Timestamp(a)
        b = min(a + nd.BLOCK, end, *([pd.Timestamp(starts[i + 1])] if i + 1 < len(starts) else []))
        days = pd.date_range(max(a.floor("D"), start), b - pd.Timedelta(seconds=1), freq="D")
        days = days[days + DAY + FIVE < end]
        syms = m.loc[m["block"] == a, "symbol"].astype(str).to_numpy()
        parts.append(pd.DataFrame({"list": "members", "fold": fold, "symbol": np.repeat(syms, len(days)), "day": np.tile(days, len(syms))}))
    D = pd.concat(parts, ignore_index=True)
    D["day"] = _ns(D["day"])
    return D


def position_days(fills: pd.DataFrame) -> pd.DataFrame:
    """R99's positions cut into their days on the BOOK's clock. The backtester stamps a bar by its close (t = open time + 5 min): a
    position entered at the stamp d 00:05 is marked at the close of the bar that OPENS at d 00:00. One row a (position, day k): `day`
    = the mark bar's open, d + k."""
    f = fills.reset_index(drop=True)
    e, x = _ns(f["entry_t"]) - FIVE, _ns(f["exit_t"]) - FIVE
    n = ((x - e) / DAY).to_numpy()
    if not (np.isfinite(n).all() and (n >= 1).all() and (n == np.round(n)).all() and ((e - e.floor("D")) == ZERO).all()):
        raise ValueError("a position is not a whole number of days from a 00:05 stamp")
    n = n.astype(int)
    pos = np.repeat(np.arange(len(f)), n)
    k = np.concatenate([np.arange(i) for i in n]) if len(n) else np.array([], int)
    return pd.DataFrame({"pos": pos, "k": k, "symbol": f["symbol"].astype(str).to_numpy()[pos], "day": _ns(pd.DatetimeIndex(e)[pos] + pd.to_timedelta(k, unit="D"))})


def stop_rows(fills: pd.DataFrame, bars: pd.DataFrame, levels=STOPS) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """(S): on the FIRST day of a position whose 5m high, after the day's mark bar, reaches the mark × (1 + s) the short is bought back
    at the next existing bar's open and the position ends. Per position and level: `stopped_…`, `fill_…`, and the stop's gross effect
    `eff_…` = (R99's exit price − the fill) / the entry price in bps (positive = the stop saved; 0 if never stopped). Returns the
    positions, the position-days' walk, and the checks."""
    f = fills.reset_index(drop=True).copy()
    P = position_days(f)
    Wd = walk(P[["symbol", "day"]], bars, levels, entry_tod=ZERO)
    Wd = pd.concat([P[["pos", "k"]], Wd], axis=1)
    first, last = Wd[Wd["k"] == 0].set_index("pos"), Wd.sort_values(["pos", "k"]).groupby("pos").tail(1).set_index("pos")
    rel = lambda a, b: np.abs(np.asarray(a, float) / np.asarray(b, float) - 1)      # noqa: E731
    chk = {"positions": int(len(f)), "position_days": int(len(P)), "days_without_a_mark": int(Wd["entry"].isna().sum()),
           "entry_is_the_books": bool((rel(first["entry"].reindex(f.index), f["entry_px"]) < 1e-9).all()), "exit_is_the_books": bool((rel(last["exit"].reindex(f.index), f["exit_px"]) < 1e-9).all()),
           "walk_ok": walk_ok(Wd, levels, entry_tod=ZERO, whole=False)}
    for s in levels:
        g = _tag(s)
        h = Wd[Wd[f"trig_t_{g}"].notna()].sort_values(["pos", "k"]).drop_duplicates("pos", keep="first").set_index("pos")
        f[f"stopped_{g}"] = f.index.isin(h.index)
        f[f"stop_day_{g}"] = h["k"].reindex(f.index).to_numpy()
        f[f"fill_{g}"] = h[f"fill_{g}"].reindex(f.index).to_numpy()
        f[f"eff_{g}"] = np.where(f[f"stopped_{g}"], (f["exit_px"] - f[f"fill_{g}"]) / f["entry_px"] * 1e4, 0.0)
    return f, Wd, chk


def s_table(f: pd.DataFrame, levels=STOPS) -> pd.DataFrame:
    rows, day = [], _ns(f["entry_t"]).floor("D")
    for s in sorted(levels):
        g = _tag(s)
        e = cmean(f[f"eff_{g}"], day)
        gross = -(f["exit_px"] / f["entry_px"] - 1) * 1e4                            # a short's gross, bps of the notional
        rows.append({"stop": f"+{s:.0%}", "positions": len(f), "stopped": int(f[f"stopped_{g}"].sum()), "the stop's gross effect, bps a position": e["mean"], "se": e["se"],
                     "the worst position, gross bps": float(gross.min()) if len(f) else float("nan"), "the same with the stop": float((gross + f[f"eff_{g}"]).min()) if len(f) else float("nan"),
                     "the stopped positions' mean effect": float(f.loc[f[f"stopped_{g}"], f"eff_{g}"].mean()) if f[f"stopped_{g}"].any() else float("nan")})
    return pd.DataFrame(rows)


def g_rows(f: pd.DataFrame, R: pd.DataFrame, hedge_bps: float) -> pd.DataFrame:
    """(G): R99's positions by the guard's flag on their ENTRY day (R99's own hedged net − the hedge's bps; nothing re-priced)."""
    k = pd.DataFrame({"symbol": f["symbol"].astype(str).to_numpy(), "day": _ns(f["entry_t"]).floor("D")}).merge(R[["symbol", "day", "flag"]], on=["symbol", "day"], how="left")["flag"]
    lab = np.where(k.isna(), "no inputs that day", np.where(k == True, "flagged", "not flagged"))  # noqa: E712
    x = f["hedged_net_bps"].to_numpy(float) - hedge_bps
    worst = set(np.argsort(x)[:10])
    rows = []
    for name in ("flagged", "not flagged", "no inputs that day"):
        m = lab == name
        rows.append({"the entry day": name, "positions": int(m.sum()), "hedged net − hedge, mean bps": float(np.nanmean(x[m])) if m.any() else float("nan"), "median": float(np.nanmedian(x[m])) if m.any() else float("nan"),
                     "of the book's ten worst": int(sum(1 for i in worst if m[i]))})
    return pd.DataFrame(rows)


def forward(world: tuple | None = None, fills: Path | str | None = None, gate: Path | str | None = None, start: pd.Timestamp | None = None, end: pd.Timestamp | None = None,
            lst: Path | str = F6_LIST, hedge_bps: float | None = None, guarded: bool = True) -> dict:
    """R104's rows, after R99's (D). `world` = (bars, fund, oi) replaces the tables (the planted tests)."""
    from . import allbook as ab
    fills, gate = Path(fills or ab.OUT / ab.NAME99 / "fills.parquet"), Path(gate or ab.OUT / ab.NAME99 / "gate.json")
    start, end, hedge_bps = start or ab.F6_START, end or ab.F6_END, ab.HEDGE_BPS if hedge_bps is None else hedge_bps
    if guarded:
        guard_forward(fills, gate)
    F_OUT.mkdir(parents=True, exist_ok=True)
    f = pd.read_parquet(fills)
    f = f[f["gross_bps"].notna() & (f["side"] < 0)].reset_index(drop=True)
    g = json.loads(GUARD_FILE.read_text())
    v: dict = {"registration": REG4, "started": _now(), "fills_md5": _md5(fills), "guard_md5": _md5(GUARD_FILE), "positions": int(len(f))}
    D = forward_name_days(lst, start, end)
    bars, fund, oi = _load(pd.concat([D[["symbol", "day"]], pd.DataFrame({"symbol": f["symbol"].astype(str), "day": _ns(f["entry_t"]).floor("D")})], ignore_index=True)) if world is None else world
    out, text = {"registration": REG4, "decides": "nothing: described rows, no gate"}, [f"# {REG4} — R103's stop and guard on F6: DESCRIBED rows, no gate (beside R99's read)", f"generated {_now()} · R99's fills {v['fills_md5']} · the guard {v['guard_md5']}"]
    # ---- (S): the stop on the book's own shorts, the book's clock ----
    try:
        fs, Wd, chk = stop_rows(f, bars)
        v["S"] = chk
        if not (chk["entry_is_the_books"] and chk["exit_is_the_books"] and chk["walk_ok"]):
            raise ValueError("validity (2): the position-days' marks are not the book's prices, or a fill is not after its trigger")
        S = s_table(fs)
        fs.to_parquet(F_OUT / "positions.parquet", index=False)
        out["S"] = S.to_dict("records")
        text += ["## (S) the stop on R99's own shorts (gross; the mark is each day's 00:05 close by the book's stamp; the position ends at the first stop)", S.to_markdown(index=False, floatfmt="+.1f"),
                 f"{chk['position_days']} position-days; {chk['days_without_a_mark']} without a mark bar (not watched)."]
    except Exception as e:                                                           # noqa: BLE001 — a failure voids this row only
        v["S_void"] = repr(e)
        text.append(f"## (S) VOID — {e!r}")
    # ---- (G), (N-A), (N-B): the member name-days, R103's clock and code, three flags a day ----
    try:
        E = eligible(D, bars, fund, oi)
        key = ["list", "fold", "symbol", "day"]
        G, Sd = E.loc[E["guard_part"], key].reset_index(drop=True), E.loc[E["stop_part"], key].reset_index(drop=True)
        v["N"] = {"name_days": int(len(E)), "stop_part": int(len(Sd)), "guard_part": int(len(G))}
        X = inputs(G, bars, fund, oi)
        v["N"]["causal_gap"] = causal_gap(G, bars, fund, oi)
        if v["N"]["causal_gap"] != 0.0:
            raise ValueError("validity (1): an input changes when the rows at or after d 00:00 are removed")
        R = ranked(pd.concat([G, X[list(INPUTS)]], axis=1))
        R["score"] = score(R, g)
        R["flag"] = flag(R["day"], R["symbol"], R["score"], FLAGS_F6)
        W = Sd.join(walk(Sd, bars).drop(columns=["symbol", "day"]))
        v["N"]["walk_ok"] = walk_ok(W)
        if not v["N"]["walk_ok"]:
            raise ValueError("validity (2): a stop fill is not after its trigger bar, or a trigger is in the entry bar")
        R["r"] = R[["symbol", "day"]].merge(W[["symbol", "day", "r"]], on=["symbol", "day"], how="left")["r"].to_numpy()
        R = R[np.isfinite(R["r"])].reset_index(drop=True)
        R["squeeze"] = R["r"] >= SQUEEZE
        Gr = g_rows(f, R, hedge_bps)
        out["G"] = Gr.to_dict("records")
        text += [f"## (G) R99's shorts by the frozen guard's flag on the entry day ({FLAGS_F6} flags a day over the members with every input)", Gr.to_markdown(index=False, floatfmt="+.1f")]
        n_sq = int(R["squeeze"].sum())
        a = lift(R["day"], R["flag"], R["squeeze"])
        out["N_A"] = {"squeeze_days": n_sq, "readable": n_sq >= MIN_SQ, **a}
        text += ["## (N-A) the guard on F6's member name-days, blind to the model",
                 f"{a['name_days']} name-days in {a['days']} days, {n_sq} squeeze days (r ≥ +{SQUEEZE:.0%}); {a['flagged']} flagged ({a['share_flagged']:.2%}), {a['caught']} caught"
                 + (f": recall {a['recall']:.1%}, lift {a['lift']:.2f} (5th … 95th percentile {a['lift_p5']:.2f} … {a['lift_p95']:.2f})." if n_sq >= MIN_SQ else f" — under {MIN_SQ} squeeze days: too few to read.")]
        b = b_row(W, STOP, parts=("F6",))
        blind = pd.DataFrame([{"a blind short's day, gross": lab, "mean bps": x.mean() * 1e4, "the worst 0.1 % (bps)": x.quantile(0.001) * 1e4, "the worst name-day (bps)": x.min() * 1e4}
                              for lab, x in (("no stop", -W["r"]), (f"stop +{STOP:.0%}", pd.Series(-np.where(W[f"trig_t_{_tag(STOP)}"].notna(), W[f"fill_{_tag(STOP)}"] / W["entry"] - 1, W["r"]))))])
        out["N_B"] = {**b, "blind": blind.to_dict("records")}
        text += ["## (N-B) the +20 % stop on F6's member name-days, blind to the model",
                 f"triggered on {b['triggers']} of {b['name_days']} name-days ({b['rate']:.2%}); the continuation after the one-bar-late fill {b['mean_c'] * 1e4:+.1f} bps (se {b['se'] * 1e4:.1f}, t {b['t']:+.2f}); "
                 f"the stop's price {b['price_bps']:+.2f} bps a position ({b['price_lo']:+.2f} … {b['price_hi']:+.2f}; negative = the stop saves).", blind.to_markdown(index=False, floatfmt="+.1f")]
        W.merge(R.drop(columns=["list", "fold", "r"]), on=["symbol", "day"], how="left").to_parquet(F_OUT / "name_days.parquet", index=False)
    except Exception as e:                                                           # noqa: BLE001
        v["N_void"] = repr(e)
        text.append(f"## (G), (N-A), (N-B) VOID — {e!r}")
    v["status"] = "PASS" if "S_void" not in v and "N_void" not in v else "PARTLY VOID"
    (F_OUT / "validity.json").write_text(json.dumps(v, indent=1, default=str))
    (F_OUT / "rows.json").write_text(json.dumps(out, indent=1, default=str))
    (F_OUT / "rows.md").write_text("\n\n".join(text) + "\n")
    print("\n\n".join(text), flush=True)
    return out


def main(action: str) -> None:
    {"count": count, "read": read, "forward": forward}[action]()
