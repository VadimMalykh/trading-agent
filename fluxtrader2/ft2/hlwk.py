"""R133 (docs/PLAN.md §8, REGISTERED 2026-12-31 17:40 UTC on Vadim's "register"): R109's weekend rule on Hyperliquid `xyz`'s SEALED
hourly bars — the 27 names of the first sealed root and the two index perpetuals of the second (SP500 for SPY, XYZ100 for QQQ) on
R109's summer weekends that the seal holds. GROSS ONLY, two words, NO ledger row: an exploration on a third venue's prices, not a
confirmation of R109, R124 or R126.

  ft2 hlwk check   validity (1)–(3), label-free: the seals, the cut, the bars a name, the plan, the cells and positions a weekend, the
                   volume line's drops, the entry and exit hours' dollars — counts, clocks and dollars only; no price, x or return
  ft2 hlwk read    ONCE → output/hlwk/ (refuses a draft, a second run, a missing or failed check)

`tradfi`'s `closures`, `cells_plan`, `beta_window`, `betas`, `sides` and `_tw` are called as they are; nothing in `tradfi` or `okxwk`
is edited. What the registration left to the code, written BEFORE any sealed file was opened:

  - The seals (validity (1)): each root's `MD5SUMS` has the registered md5, every listed file has its line's md5 and the root holds
    no other bar file — checked before any file is parsed.
  - The names: the file names of the two `MD5SUMS` (`xyz_<BASE>_1h.json`). The first root's 27 bases and SPY, QQQ must be R109's 29
    EQUITY bases; the second root's SP500 and XYZ100 stand in for SPY and QQQ. A name's symbol here is `xyz:<BASE>`.
  - The plan, from the bars' OPENING TIMES alone (the field `t`, as the sealing scripts read it), before a price is parsed:
    `tradfi.cells_plan` with a name's first sealed bar as its `onboard` — a closure enters the plan when it begins a day or more
    after that bar and its reopening + 12 h is before 2026-09-15. The check prints the count; the read must find the same plan.
  - The cut (validity (2)): the count of bars that open at or after 2026-09-15 00:00 UTC is printed and must be 0; none enters a frame.
  - A bar: Hyperliquid's `candleSnapshot` row — `t` the opening time (ms), `o` and `c` the hour's first and last trade price, `v` the
    hour's volume in units of the name. An hour's DOLLARS = v × c (EL's line). An hour the venue served no bar for has no price and
    no volume.
  - The volume line (R123's, on the hour): a plan row stays only with volume > 0 in the bar that opens at T1 and in the one that
    opens at the reopening + 1 h — dropped BEFORE the feature, so the row is in no beta's "others" and no others' mean.
  - The hourly returns for the beta: the log change of the hourly close on the UTC hour grid, indexed by the hour's END; an hour
    that follows a missing hour has none (`tradfi.hourly`'s rule, on bars that are already hourly). `beta_window` and `betas` then
    run as they are: the open hours of the 20 New York weekdays before the closure, at least 10 of them, the slope clipped at ±4.
  - A cell ENTERS with a beta and the rule's four bars: the bar that closes at T0, the bar that closes at T1, the bar that opens at
    T1 (the entry) and the bar that opens at the reopening + 1 h (the exit). x = the log move from the close of the first to the
    close of the second, less beta × the other cells' mean move. IN at the OPEN of the entry bar, OUT at the OPEN of the exit bar;
    h = the log move in → out less beta × the others' mean move over the same bars. The same two bars' CLOSES give the described
    book (hC). Sides: `tradfi.sides` (n ≥ 10 a weekend, k = n // 5 a side).
  - The statistic: G = the mean of side × h over the positions; t_w = the mean of the weekend means over their standard error;
    u, p = G's place among 2,000 draws with x shuffled across the names within each weekend (seed 133), one-sided. The MDE = 2.8 ×
    the weekend standard error of the gross mean, the median over the shuffles — printed BEFORE G. The loop is `tradfi.stats`'
    own, without its cost columns: a planted test holds the gross numbers equal to `tradfi.stats`' with the same seed.
  - The bar: IN HYPERLIQUID'S PRICES = G > 0 and t_w ≥ 2.0 and p ≤ 0.05; otherwise NOT DETECTABLE. No third word.
  - Validity (5): fewer than 12 weekends with ten cells → NOT READ (recorded, no return computed for a row of the Result).
  - The described rows read R109's and R126's saved cells as they are (their md5 checked); a row that fails says so and the rest
    stand. The price of a stand-in is an index's, not the fund's: the rows that set Hyperliquid's PRICE beside this exchange's
    leave the two stand-ins out.
"""
from __future__ import annotations

import hashlib
import json
import os
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from . import tradfi as tf

REG = "R133"
HEAD = f"### {REG} — REGISTERED"
ROOTS = ((Path("data/raw/external/hl_xyz_1h_sealed"), "099b89fc863e920126bc21dff224890b"),
         (Path("data/raw/external/hl_xyz_idx_1h_sealed"), "a282ec08029cd10a03793bb4ca4c2aac"))
STAND_IN = {"SP500": "SPY", "XYZ100": "QQQ"}                      # the venue lists neither fund: its index perpetuals stand in
OUT = Path("output/hlwk")
PLAN_MD = Path("docs/PLAN.md")
END = tf.END                                                       # 2026-09-15 00:00 UTC: no bar that opens at or after it
END_MS = int(END.value // 10**6)
H = pd.Timedelta(hours=1)
T133, P133, MIN_WEEKENDS = 2.0, 0.05, 12
DRAWS, SEED = 2000, 133
THIN_USD = 100_000                                                 # the described dollars' line
R109_CELLS = (tf.R109 / "cells.parquet", "91d108f20b553fbd33b4a7c6d6e6448a")
R126_CELLS = (Path("output/okxwk/cells.parquet"), "4663965342f233cbaf95543eb97c8b82")
WORD_IN, WORD_NO = "IN HYPERLIQUID'S PRICES", "NOT DETECTABLE"


def _reg() -> str:
    """Validity (0) and the draft's guard: a commit id, the REGISTERED heading, not read before."""
    commit = os.environ.get("FT2_COMMIT", "")
    if not commit:
        raise SystemExit(f"{REG}: FT2_COMMIT is not set — launch from a clean tree with the commit's id (validity (0))")
    if (OUT / "read.json").exists():
        raise SystemExit(f"{REG} is READ — {OUT / 'read.json'} exists; it is read once")
    if HEAD not in PLAN_MD.read_text(encoding="utf-8"):
        raise SystemExit(f"{REG}: {PLAN_MD} carries no '{HEAD}' heading — a draft is not coded against, opened or read")
    return commit


# ---------------------------------------------------------------------------------------------------------------- the seals, the names
def sealed(roots=None) -> list[dict]:
    """Validity (1), BEFORE a file is parsed: per root the manifest's md5, every listed file's md5, no other bar file in the root.
    → [{root, file, base, path}, …] in the manifests' order."""
    out = []
    for root, want in (ROOTS if roots is None else roots):
        root = Path(root)
        man = root / "MD5SUMS"
        got = hashlib.md5(man.read_bytes()).hexdigest() if man.exists() else None
        if got != want:
            raise SystemExit(f"{REG} VOID (validity (1)): {man} is {got}, registered {want} — no file was parsed")
        listed = []
        for ln in man.read_text().splitlines():
            if not ln.strip():
                continue
            md5, f = ln.split()
            p = root / f
            if not p.exists() or hashlib.md5(p.read_bytes()).hexdigest() != md5:
                raise SystemExit(f"{REG} VOID (validity (1)): {p} is not its manifest's line — no file was parsed")
            if not (f.startswith("xyz_") and f.endswith("_1h.json")):
                raise SystemExit(f"{REG} VOID (validity (1)): {f} is not a bar file's name")
            listed.append(f)
            out.append({"root": str(root), "file": f, "base": f[4:-8], "path": p})
        extra = sorted(set(x.name for x in root.glob("*.json")) ^ set(listed))
        if extra:
            raise SystemExit(f"{REG} VOID (validity (1)): {root} and its manifest differ by {extra}")
    return out


def names(files: list[dict], types: Path | str | None = None) -> pd.DataFrame:
    """One row a sealed file: symbol (`xyz:<BASE>`), base, binance (R109's symbol of the stock, or of the fund a stand-in stands for),
    okx, stand_in. The first root's bases and the two funds must be R109's 29 EQUITY bases, the second root's the two stand-ins."""
    f5 = pd.read_csv(tf.TYPES if types is None else types)
    want = set(f5[(f5.contract_type == "TRADIFI_PERPETUAL") & (f5.underlying_type == "EQUITY")].symbol)
    first, second = str(Path(files[0]["root"])), str(Path(files[-1]["root"]))
    rows = []
    for x in files:
        stand = x["base"] in STAND_IN
        if stand != (x["root"] == second and first != second):
            raise SystemExit(f"{REG} VOID: {x['file']} is in the wrong root for a {'stand-in' if stand else 'name'}")
        b = STAND_IN.get(x["base"], x["base"])
        rows.append({"symbol": f"xyz:{x['base']}", "base": x["base"], "binance": f"{b}USDT", "okx": f"{b}-USDT-SWAP", "stand_in": stand, "utype": "EQUITY", "path": x["path"]})
    d = pd.DataFrame(rows)
    if set(d.binance) != want or d.binance.duplicated().any() or set(d.base[d.stand_in]) != set(STAND_IN):
        raise SystemExit(f"{REG} VOID: the sealed names are not R109's 29 stocks with the two stand-ins ({sorted(set(d.binance) ^ want)})")
    return d


# ---------------------------------------------------------------------------------------------------------------- the opening times, the plan
def times(path: Path) -> np.ndarray:
    """A sealed file's opening times (ms), the one field read — the sealing scripts' own line."""
    return np.array([int(b["t"]) for b in json.loads(Path(path).read_bytes())], dtype="int64")


def clock_rows(nm: pd.DataFrame) -> pd.DataFrame:
    """Per name, from the opening times alone: bars, bars before the cut, the first and last hour, the hours missing inside, and the
    count at or after 2026-09-15 (validity (2))."""
    rows = []
    for r in nm.itertuples():
        t = times(r.path)
        b = np.sort(t[t < END_MS])
        first = pd.Timestamp(b[0], unit="ms", tz="UTC") if len(b) else pd.NaT
        last = pd.Timestamp(b[-1], unit="ms", tz="UTC") if len(b) else pd.NaT
        rows.append({"symbol": r.symbol, "bars": int(len(t)), "bars_before_the_cut": int(len(b)), "at_or_after_the_cut": int((t >= END_MS).sum()), "first": first, "last": last,
                     "repeated": int(len(t) - len(np.unique(t))), "off_the_hour": int((t % 3_600_000 != 0).sum()),
                     "hours_missing_inside": int((b[-1] - b[0]) // 3_600_000 + 1 - len(np.unique(b))) if len(b) else 0})
    return pd.DataFrame(rows)


def plan_of(nm: pd.DataFrame, clocks: pd.DataFrame) -> pd.DataFrame:
    """`tradfi.cells_plan` with a name's first sealed bar as its onboarding: the closures that begin a day or more after it and reopen
    12 h or more before the cut. A name without a bar is in no row. No price."""
    c = clocks.dropna(subset=["first"])
    on = nm.merge(c[["symbol", "first"]], on="symbol").rename(columns={"first": "onboard"})[["symbol", "utype", "onboard"]]
    if on.empty:
        return pd.DataFrame(columns=["saturday", "close", "reopen", "holiday", "symbol", "utype", "mode"])
    p = tf.cells_plan(on.sort_values(["onboard", "symbol"]).reset_index(drop=True), end=END)
    return p[p["mode"] == "orderbook"].sort_values(["saturday", "symbol"]).reset_index(drop=True)


def plan_count(p: pd.DataFrame) -> dict:
    return {"names": int(p.symbol.nunique()), "rows": int(len(p)), "weekends": int(p.saturday.nunique()),
            "rows_a_weekend": {str(k): int(v) for k, v in p.groupby("saturday").size().items()}}


# ---------------------------------------------------------------------------------------------------------------- the bars
def load_bars(nm: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """(symbol, open_time, open, close, volume, usd) of every sealed bar that opens before the cut, and what was left out."""
    out, info = [], {"at_or_after_the_cut": 0, "not_1h": 0, "price_not_positive": 0}
    for r in nm.itertuples():
        j = json.loads(Path(r.path).read_bytes())
        if not j:
            continue
        d = pd.DataFrame({"t": [int(b["t"]) for b in j], "open": [float(b["o"]) for b in j], "close": [float(b["c"]) for b in j], "volume": [float(b["v"]) for b in j],
                          "i": [str(b.get("i", "1h")) for b in j]})
        info["at_or_after_the_cut"] += int((d.t >= END_MS).sum())
        info["not_1h"] += int((d.i != "1h").sum())
        d = d[(d.t < END_MS) & (d.i == "1h")]
        bad = ~((d.open > 0) & (d.close > 0))
        info["price_not_positive"] += int(bad.sum())
        d = d[~bad]
        out.append(pd.DataFrame({"symbol": r.symbol, "open_time": pd.to_datetime(d.t, unit="ms", utc=True), "open": d.open.to_numpy(), "close": d.close.to_numpy(),
                                 "volume": d.volume.to_numpy(), "usd": (d.volume * d.close).to_numpy()}))
    if not out:
        return pd.DataFrame(columns=["symbol", "open_time", "open", "close", "volume", "usd"]), info
    p = pd.concat(out, ignore_index=True).drop_duplicates(["symbol", "open_time"], keep="last").sort_values(["symbol", "open_time"]).reset_index(drop=True)
    assert p.open_time.max() < END, "a bar at or after the cut in the frame — validity (2)"
    return p, info


def hourly_h(bars: pd.DataFrame) -> pd.DataFrame:
    """Hourly log returns per name on the UTC hour grid, indexed by the hour's END; an hour that follows a missing hour has none."""
    w = bars.pivot(index="open_time", columns="symbol", values="close").sort_index()
    w.index = w.index + H
    r = np.log(w).diff()
    r[(w.index.to_series().diff() != H).to_numpy()] = np.nan
    return r


def volume_line(plan: pd.DataFrame, bars: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """R123's line on the hour: a plan row stays only with volume > 0 in the bar that opens at T1 and in the one that opens at the
    reopening + 1 h. A bar that is not there has no volume."""
    V = {k: g.set_index("open_time").volume for k, g in bars.groupby("symbol")}
    keep, nobar = [], 0
    for r in plan.itertuples():
        v = V.get(r.symbol)
        if v is None:
            keep.append(False)
            nobar += 1
            continue
        keep.append(bool(float(v.get(r.reopen - tf.LEAD, 0.0)) > 0 and float(v.get(r.reopen + tf.EXIT_A, 0.0)) > 0))
    keep = np.array(keep, dtype=bool)
    info = {"plan_rows": int(len(plan)), "dropped": int((~keep).sum()), "of_them_names_without_any_bar": nobar,
            "share_dropped": round(float((~keep).mean()), 4) if len(plan) else None,
            "dropped_a_weekend": {str(k): int(v) for k, v in plan[~keep].groupby("saturday").size().items()}}
    return plan[keep].reset_index(drop=True), info


# ---------------------------------------------------------------------------------------------------------------- the cells
def _get(s: pd.Series | None, t: pd.Timestamp) -> float:
    if s is None:
        return np.nan
    try:
        return float(s.loc[t])
    except KeyError:
        return np.nan


def entering(plan: pd.DataFrame, bars: pd.DataFrame, cal: pd.DataFrame, raw: bool = False) -> tuple[pd.DataFrame, dict]:
    """The rows that ENTER, with the rule's prices and no feature: a beta (`raw`: none asked, beta 0) and the four bars. Beside, the
    count of rows that fall out and why (a name is counted at its first failing line)."""
    C = {k: g.set_index("open_time").close for k, g in bars.groupby("symbol")}
    O = {k: g.set_index("open_time").open for k, g in bars.groupby("symbol")}
    U = {k: g.set_index("open_time").usd for k, g in bars.groupby("symbol")}
    hr = None if raw else hourly_h(bars)
    rows, why = [], {"no_beta": 0, "no_bar_closing_at_T0": 0, "no_bar_closing_at_T1": 0, "no_entry_bar": 0, "no_exit_bar": 0}
    for sat, w in plan.groupby("saturday"):
        t0, reopen = w.close.iloc[0], w.reopen.iloc[0]
        t1, ta = reopen - tf.LEAD, reopen + tf.EXIT_A
        bt = {s: 0.0 for s in w.symbol} if raw else tf.betas(tf.beta_window(hr, cal, t0), list(w.symbol))
        for s in w.symbol:
            if s not in bt:
                why["no_beta"] += 1
                continue
            r = {"symbol": s, "saturday": sat, "holiday": bool(w.holiday.iloc[0]), "t0": t0, "t1": t1, "ta": ta, "beta": bt[s],
                 "p0": _get(C.get(s), t0 - H), "p1": _get(C.get(s), t1 - H), "pe": _get(O.get(s), t1), "pa": _get(O.get(s), ta),
                 "pe_c": _get(C.get(s), t1), "pa_c": _get(C.get(s), ta), "usd_e": _get(U.get(s), t1), "usd_a": _get(U.get(s), ta)}
            bad = next((k for k, lab in (("p0", "no_bar_closing_at_T0"), ("p1", "no_bar_closing_at_T1"), ("pe", "no_entry_bar"), ("pa", "no_exit_bar")) if not (np.isfinite(r[k]) and r[k] > 0)), None)
            if bad is not None:
                why[{"p0": "no_bar_closing_at_T0", "p1": "no_bar_closing_at_T1", "pe": "no_entry_bar", "pa": "no_exit_bar"}[bad]] += 1
                continue
            rows.append(r)
    return pd.DataFrame(rows), why


def build_cells_h(plan: pd.DataFrame, bars: pd.DataFrame, cal: pd.DataFrame, raw: bool = False) -> pd.DataFrame:
    """R109's `build_cells` on hourly bars: m (T0 → T1, closes), g (the others' mean), x = m − beta·g; the LABELS, read only here —
    rA (the entry bar's open → the exit bar's open) and rC (their closes), each less beta × the others' mean over the same bars."""
    e, _ = entering(plan, bars, cal, raw)
    if e.empty:
        return e
    out = []
    for _, c in e.groupby("saturday", sort=True):
        c = c.copy()
        c["m"] = np.log(c.p1 / c.p0) * 1e4
        c["rA"], c["rC"] = np.log(c.pa / c.pe) * 1e4, np.log(c.pa_c / c.pe_c) * 1e4
        n = len(c)
        for col, o in (("m", "g"), ("rA", "gA"), ("rC", "gC")):
            c[o] = (c[col].sum() - c[col]) / (n - 1) if n > 1 else np.nan
        c["x"], c["hA"], c["hC"] = c.m - c.beta * c.g, c.rA - c.beta * c.gA, c.rC - c.beta * c.gC
        c["n"] = n
        out.append(c)
    return pd.concat(out, ignore_index=True)


def cells_of(plan: pd.DataFrame, bars: pd.DataFrame, raw: bool = False) -> tuple[pd.DataFrame, dict]:
    """The read's ONE path from a plan and bars to cells: the volume line, then the hourly builder; the sides by `tradfi.sides`."""
    plan, vol = volume_line(plan, bars)
    c = build_cells_h(plan, bars, tf.closures("EQUITY", date(2025, 12, 1), END.date()), raw)
    if not c.empty and not raw:
        c["side"] = tf.sides(c.x.to_numpy(), c.saturday.to_numpy())
    return c, vol


# ---------------------------------------------------------------------------------------------------------------- the statistic
def verdict133(s: dict) -> str:
    """R133's Bar line: two words."""
    return WORD_IN if (s["G"] > 0 and s["t_w"] >= T133 and s["p"] <= P133) else WORD_NO


def stats133(c: pd.DataFrame, order: list, col: str = "hA", draws: int | None = None, seed: int | None = None, quiet: bool = False) -> dict:
    """`tradfi.stats`' loop on the gross alone. The MDE comes FIRST, from the shuffles (the labels' spread; the real x is not used)."""
    draws, seed = DRAWS if draws is None else draws, SEED if seed is None else seed
    rng = np.random.default_rng(seed)
    x, wk, h = c.x.to_numpy(), c.saturday.to_numpy(), c[col].to_numpy()
    idx = {w: np.flatnonzero(wk == w) for w in np.unique(wk)}
    dg, ds_ = np.empty(draws), np.empty(draws)
    for j in range(draws):
        xs = x.copy()
        for i in idx.values():
            xs[i] = x[rng.permutation(i)]
        s = tf.sides(xs, wk)
        on = s != 0
        g = s[on] * h[on]
        dg[j], ds_[j] = g.mean(), tf._tw(g, wk[on])[1]
    out = {"book": col, "draws": draws, "seed": seed, "null_sd": float(dg.std(ddof=1)), "null_mean": float(dg.mean()), "mde": 2.8 * float(np.median(ds_))}
    if not quiet:
        print(f"  the MDE (2.8 × the weekend standard error of the gross mean, the median over {draws} shuffles — no real x) = {out['mde']:.1f} bps a position; "
              f"the shuffle's sd of the gross mean {out['null_sd']:.1f}", flush=True)
    s = tf.sides(x, wk)
    on = s != 0
    g = s[on] * h[on]
    wm, wse, nw = tf._tw(g, wk[on])
    half = {w: (0 if i < len(order) / 2 else 1) for i, w in enumerate(order)}
    hv = np.array([half[w] for w in wk[on]])
    wmeans = pd.Series(g).groupby(wk[on]).mean()
    out.update({"positions": int(on.sum()), "weekends": nw, "weekends_positive": int((wmeans > 0).sum()), "G": float(g.mean()), "weekend_mean": wm, "se_w": wse,
                "t_w": wm / wse if wse and wse > 0 else np.nan, "u": float((g.mean() - dg.mean()) / dg.std(ddof=1)), "p": float((dg >= g.mean()).mean()),
                "half1": float(g[hv == 0].mean()) if (hv == 0).any() else np.nan, "half2": float(g[hv == 1].mean()) if (hv == 1).any() else np.nan})
    out["verdict"] = verdict133(out)
    return out


def _row(c: pd.DataFrame, s: np.ndarray | None = None, col: str = "hA") -> dict:
    """A described row: the sides handed in (or the registered book's own) on some cut of the cells — the gross, by weekend."""
    s = c.side.to_numpy() if s is None else s
    on = s != 0
    if not on.any():
        return {"cells": int(len(c)), "positions": 0}
    g = s[on] * c[col].to_numpy()[on]
    m, se, nw = tf._tw(g, c.saturday.to_numpy()[on])
    return {"cells": int(len(c)), "positions": int(on.sum()), "weekends": nw, "G": round(float(g.mean()), 1), "t_w": None if not (se and se > 0) else round(m / se, 2)}


# ---------------------------------------------------------------------------------------------------------------- the frames
def _open(commit: str) -> dict:
    """The seals, the names, the clocks and the plan — everything that needs no price."""
    files = sealed()
    nm = names(files)
    clocks = clock_rows(nm)
    plan = plan_of(nm, clocks)
    return {"commit": commit, "nm": nm, "clocks": clocks, "plan": plan, "count": plan_count(plan), "past": int(clocks.at_or_after_the_cut.sum())}


def _weekend_counts(e: pd.DataFrame) -> dict:
    n = e.groupby("saturday").size() if len(e) else pd.Series(dtype=int)
    pos = {str(k): int(2 * (v // tf.FIFTH)) if v >= tf.MIN_N else 0 for k, v in n.items()}
    return {"cells": int(len(e)), "names": int(e.symbol.nunique()) if len(e) else 0, "weekends_with_cells": int(len(n)), "weekends_with_ten_cells": int((n >= tf.MIN_N).sum()),
            "cells_a_weekend": {str(k): int(v) for k, v in n.items()}, "positions_a_weekend (2 × ⌊n / 5⌋ where n ≥ 10)": pos, "positions": int(sum(pos.values()))}


def _usd(v) -> dict:
    v = np.asarray(v, dtype="float64")
    v = v[np.isfinite(v)]
    if not len(v):
        return {"n": 0}
    return {"n": int(len(v)), "median": round(float(np.median(v)), 0), "p10": round(float(np.quantile(v, 0.1)), 0), "share_under_100000": round(float((v < THIN_USD).mean()), 4)}


def check() -> None:
    """Validity (1)–(3), label-free — read by a person before the read. Counts, clocks and dollars only: no price, no x, no return
    is printed or written (the entering rows' prices are dropped inside this function)."""
    commit = _reg()
    S = _open(commit)
    nm, clocks, plan = S["nm"], S["clocks"], S["plan"]
    print(f"{REG} check: commit {commit}; validity (1) PASS — both manifests and {len(nm)} files equal their md5; names {int((~nm.stand_in).sum())} + {int(nm.stand_in.sum())} stand-ins", flush=True)
    print(f"validity (2): bars that open at or after 2026-09-15 00:00 UTC: {S['past']}", flush=True)
    print(f"the plan, from the opening times alone: {S['count']}", flush=True)
    early = clocks.dropna(subset=["first"])
    rep = {"registration": REG, "checked_at": pd.Timestamp.now(tz="UTC").isoformat(timespec="seconds"), "commit": commit,
           "validity_1_seals": {"roots": [str(r) for r, _ in ROOTS], "files": int(len(nm)), "pass": True},
           "validity_2_bars_at_or_after_2026-09-15": S["past"],
           "names": {"with_bars": int(len(early)), "without_any_bar": sorted(clocks.symbol[clocks["first"].isna()]),
                     "first_bar_on_or_before_2026-05-31": int((early["first"] < pd.Timestamp("2026-06-01", tz="UTC")).sum()),
                     "first_bar_later": {r.symbol: str(r.first) for r in early[early["first"] >= pd.Timestamp("2026-06-01", tz="UTC")].itertuples()}},
           "bars_a_name": {r.symbol: {"bars": r.bars, "first": str(r.first), "last": str(r.last), "hours_missing_inside": r.hours_missing_inside, "repeated": r.repeated, "off_the_hour": r.off_the_hour}
                           for r in clocks.itertuples()},
           "plan": S["count"]}
    bars, left = load_bars(nm)
    kept, vol = volume_line(plan, bars)
    cal = tf.closures("EQUITY", date(2025, 12, 1), END.date())
    e, why = entering(kept, bars, cal)
    usd_e, usd_a, stand = (e.usd_e.to_numpy(), e.usd_a.to_numpy(), e.symbol.isin(nm.symbol[nm.stand_in]).to_numpy()) if len(e) else (np.array([]), np.array([]), np.array([], dtype=bool))
    e = e[["symbol", "saturday"]] if len(e) else e                 # the prices go no further
    cnt = _weekend_counts(e)
    rep.update({"bars": {"rows_before_the_cut": int(len(bars)), "left_out": left, "bars_with_volume_0": int((bars.volume <= 0).sum()), "share": round(float((bars.volume <= 0).mean()), 4) if len(bars) else None},
                "volume_line": vol, "rows_that_do_not_enter_after_the_volume_line": why, "entering": cnt,
                "dollars_of_the_entry_hour_a_cell": {"names": _usd(usd_e[~stand]), "stand_ins": _usd(usd_e[stand])},
                "dollars_of_the_exit_hour_a_cell": {"names": _usd(usd_a[~stand]), "stand_ins": _usd(usd_a[stand])},
                "validity_5_weekends_with_ten_cells": cnt["weekends_with_ten_cells"]})
    rep["pass"] = bool(S["past"] == 0 and left["at_or_after_the_cut"] == 0 and cnt["weekends_with_ten_cells"] >= MIN_WEEKENDS)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "check.json").write_text(json.dumps(rep, indent=1, default=str))
    print(json.dumps(rep, indent=1, default=str))
    print(f"\n{REG} check (no price, x or return read): {'PASS' if rep['pass'] else 'NOT PASSED — the read would void or not be read; nothing is spent'}", flush=True)


def _saved(spec) -> pd.DataFrame:
    p, md5 = spec
    got = hashlib.md5(Path(p).read_bytes()).hexdigest()
    if md5 is not None and got != md5:
        raise ValueError(f"{p} is {got}, the saved cells are {md5}")
    return pd.read_parquet(p)


def described(c: pd.DataFrame, nm: pd.DataFrame, plan: pd.DataFrame, bars: pd.DataFrame, order: list) -> dict:
    """No gate, none a candidate. Each row is tried on its own: one that fails says so and the rest stand."""
    from scipy.stats import spearmanr
    d = {}

    def put(key, fn):
        try:
            d[key] = fn()
        except Exception as e:                                     # noqa: BLE001
            d[key] = f"FAILED: {e!r}"[:300]

    sub = lambda m: c[m].reset_index(drop=True)                    # noqa: E731
    key = nm.set_index("symbol")
    stand = c.symbol.isin(nm.symbol[nm.stand_in]).to_numpy()
    q3 = lambda g: [round(float(np.median(g)), 1), round(float(np.median(np.abs(g))), 1), round(float(np.quantile(np.abs(g), 0.9)), 1)]   # noqa: E731

    put("the_same_book_in_and_out_at_the_two_bars_closes (an hour later at each end)", lambda: {**_row(c, col="hC"), "stats": {k: v for k, v in stats133(c, order, col="hC", quiet=True).items() if k in ("G", "t_w", "p", "u", "mde")}})

    def beside(spec, col, label):
        o = _saved(spec)
        j = c.assign(other=c.symbol.map(key[col])).merge(
            o[["symbol", "saturday", "x", "hA", "side", "p0", "p1", "pe", "pa"]].rename(columns={"symbol": "other", "x": "x_o", "hA": "hA_o", "side": "side_o", "p0": "p0_o", "p1": "p1_o", "pe": "pe_o", "pa": "pa_o"}),
            on=["other", "saturday"], how="inner")
        on, same = (j.side != 0), (j.side != 0) & (j.side == j.side_o)
        wk = sorted(set(c.saturday))
        oo = o[o.saturday.isin(wk)]
        out = {"cells_in_both_frames": int(len(j)), "hyperliquid_positions_in_both": int(on.sum()), "of_them_the_same_name_and_side": int(same.sum()),
               "of_them_the_opposite_side": int((on & (j.side == -j.side_o)).sum()), f"{label}_positions_in_both": int((j.side_o != 0).sum()),
               f"{label}_positions_on_these_weekends": int((oo.side != 0).sum()),
               "rank_corr_x_pooled": round(float(spearmanr(j.x, j.x_o).statistic), 4),
               "rank_corr_x_by_weekend_mean": round(float(np.mean([spearmanr(g.x, g.x_o).statistic for _, g in j.groupby("saturday") if len(g) >= tf.MIN_N])), 4),
               "hyperliquid_positions_gross_on_hyperliquid": round(float((j.side[on] * j.hA[on]).mean()), 1) if on.any() else None,
               f"the_same_cells_and_sides_gross_on_{label}": round(float((j.side[on] * j.hA_o[on]).mean()), 1) if on.any() else None,
               "common_positions_gross_on_hyperliquid": round(float((j.side[same] * j.hA[same]).mean()), 1) if same.any() else None,
               f"common_positions_gross_on_{label}": round(float((j.side_o[same] * j.hA_o[same]).mean()), 1) if same.any() else None,
               f"{label}s_own_positions_gross_on_these_weekends": round(float((oo.side[oo.side != 0] * oo.hA[oo.side != 0]).mean()), 1) if (oo.side != 0).any() else None}
        return out, j

    def b109():
        out, j = beside(R109_CELLS, "binance", "this_exchange")
        j = j[~j.symbol.isin(nm.symbol[nm.stand_in])]              # an index's price is not the fund's
        for lab, a, b_ in (("at_T0", "p0", "p0_o"), ("at_T1", "p1", "p1_o"), ("at_the_entry (the hour's open against the 5m bar's close, five minutes apart)", "pe", "pe_o"),
                           ("at_the_exit (the same five minutes)", "pa", "pa_o")):
            out[f"hyperliquids_price_less_this_exchanges_{lab}_bps [median, median |.|, 90 % |.|] (the 27 names)"] = q3(np.log(j[a] / j[b_]).to_numpy() * 1e4)
        return out

    put("beside_this_exchange (R109's saved cells; a gap between venues is a row, not a trade)", b109)
    put("beside_okx (R126's saved cells)", lambda: beside(R126_CELLS, "okx", "okx")[0])

    def dollars():
        pos = c[c.side != 0]
        return {"entry_hour_a_position": _usd(pos.usd_e), "exit_hour_a_position": _usd(pos.usd_a), "entry_hour_a_position_on_a_name": _usd(pos.usd_e[~pos.symbol.isin(nm.symbol[nm.stand_in])])}

    put("dollars (the only cost-side fact these files hold)", dollars)

    def no_stand_ins():
        cc, _ = cells_of(plan[~plan.symbol.isin(nm.symbol[nm.stand_in])].reset_index(drop=True), bars)
        return _row(cc)

    put("the_book_without_the_two_index_stand_ins (rebuilt: they are in no beta's others and no mean)", no_stand_ins)

    def plain():
        r, _ = cells_of(plan, bars, raw=True)
        r = r.assign(x=r.m - r.g, hA=r.rA - r.gA)
        return {**_row(r, tf.sides(r.x.to_numpy(), r.saturday.to_numpy())), "weekends_in_it": sorted(str(w) for w in set(r.saturday))[:2] + ["…"]}

    put("the_plain_group_mean_own_part (no beta; the 2026-06-06 weekend in it)", plain)
    hol = c.holiday.to_numpy()
    put("holiday_joined_weekends", lambda: _row(sub(hol)))
    put("plain_weekends", lambda: _row(sub(~hol)))
    first = set(order[: (len(order) + 1) // 2])
    h = c.saturday.isin(first).to_numpy()
    put("first_half_of_the_weekends_by_date", lambda: _row(sub(h)))
    put("second_half", lambda: _row(sub(~h)))
    put("positions_on_the_two_stand_ins", lambda: _row(sub(stand)))

    def by_weekend():
        out = {}
        o109, o126 = _saved(R109_CELLS), _saved(R126_CELLS)
        for w in sorted(set(c.saturday)):
            row = {}
            for lab, f in (("hyperliquid", c), ("this_exchange", o109), ("okx", o126)):
                g = f[(f.saturday == w) & (f.side != 0)]
                row[lab] = None if g.empty else round(float((g.side * g.hA).mean()), 1)
                row[f"{lab}_positions"] = int(len(g))
            out[str(w)] = row
        return out

    put("gross_by_weekend_beside_this_exchanges_and_okxs", by_weekend)
    return d


def read() -> None:
    """R133, ONCE: validity (0)–(5), the MDE, the book against the two-word bar, then the described rows → output/hlwk/. No ledger row."""
    commit = _reg()
    chk = json.loads((OUT / "check.json").read_text()) if (OUT / "check.json").exists() else None
    if chk is None or not chk.get("pass"):
        raise SystemExit(f"{REG}: the label-free check ({OUT / 'check.json'}) is missing or did not pass — validity (3) comes BEFORE the read")
    S = _open(commit)
    nm, plan = S["nm"], S["plan"]
    print(f"{REG}: commit {commit}; validity (1) PASS; {len(nm)} sealed files; the plan {S['count']['rows']} rows, {S['count']['names']} names on {S['count']['weekends']} weekends; "
          f"the check of {chk['checked_at']} at {chk['commit']} passed", flush=True)
    if S["count"] != chk["plan"]:
        raise SystemExit(f"{REG} VOID: the plan is {S['count']}, the check's was {chk['plan']} — no price was parsed")
    print(f"validity (2): bars that open at or after 2026-09-15 00:00 UTC: {S['past']}", flush=True)
    if S["past"]:
        raise SystemExit(f"{REG} VOID (validity (2)): {S['past']} bars at or after the cut — no price was parsed")
    bars, left = load_bars(nm)
    if left["at_or_after_the_cut"]:
        raise SystemExit(f"{REG} VOID (validity (2)): {left} — no return was read")
    order = sorted(plan.saturday.unique())
    cal = tf.closures("EQUITY", date(2025, 12, 1), END.date())
    kept, vol = volume_line(plan, bars)
    e, why = entering(kept, bars, cal)
    cnt = _weekend_counts(e[["symbol", "saturday"]] if len(e) else e)
    print(f"  the volume line dropped {vol['dropped']} of {vol['plan_rows']} plan rows; ENTER {cnt['cells']} cells ({cnt['names']} names) on {cnt['weekends_with_cells']} weekends, "
          f"{cnt['weekends_with_ten_cells']} with ten cells; positions {cnt['positions']}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    rec = {"registration": REG, "read_at": pd.Timestamp.now(tz="UTC").isoformat(timespec="seconds"), "commit": commit, "roots": {str(r): m for r, m in ROOTS}, "plan": S["count"],
           "validity_2": {"bars_at_or_after_the_cut": S["past"], **left}, "volume_line": vol, "rows_that_do_not_enter": why, "entering": cnt, "weekends": [str(w) for w in order],
           "check": {"at": chk["checked_at"], "commit": chk["commit"]}, "pricing": "NONE — gross only"}
    if cnt["weekends_with_ten_cells"] < MIN_WEEKENDS:
        rec["verdict"] = "NOT READ"
        (OUT / "read.json").write_text(json.dumps(rec, indent=1, default=str))
        print(f"\n{REG} — **NOT READ** (validity (5)): {cnt['weekends_with_ten_cells']} weekends with ten cells, {MIN_WEEKENDS} needed; no return was read")
        return
    c, _ = cells_of(plan, bars)
    assert len(c) == cnt["cells"], "the cells are not the entering rows"
    c.to_parquet(OUT / "cells.parquet", index=False)
    print("the MDE, before G:", flush=True)
    s = stats133(c, order)
    line = s["verdict"]
    print(f"  the book — **{line}**: G {s['G']:+.1f} bps a position, gross, on {s['positions']} positions, {s['weekends']} weekends ({s['weekends_positive']} positive); "
          f"t_w {s['t_w']:+.2f} (se {s['se_w']:.1f}); shuffle u {s['u']:+.2f} p {s['p']:.4f}; halves {s['half1']:+.1f} / {s['half2']:+.1f}; the MDE {s['mde']:.1f}", flush=True)
    rec.update({"verdict": line, "book": s, "beta": {"median": float(c.beta.median()), "p05": float(c.beta.quantile(0.05)), "p95": float(c.beta.quantile(0.95)), "clipped": int((c.beta.abs() >= tf.BETA_CLIP).sum())}})
    (OUT / "read.json").write_text(json.dumps(rec, indent=1, default=str))
    print(f"\n{REG} READ — the line: **{line}**", flush=True)
    rec["described"] = described(c, nm, plan, bars, order)
    (OUT / "read.json").write_text(json.dumps(rec, indent=1, default=str))
    print("described (no gate):", json.dumps(rec["described"], indent=1, default=str), flush=True)


ACTIONS = {"check": check, "read": read}


def main(action: str) -> None:
    ACTIONS[action]()
