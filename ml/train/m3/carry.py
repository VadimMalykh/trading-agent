"""C1 (docs/CARRY_STUDY.md): funding carry on the twelve — spot long, perpetual short.

Two jobs, CPU, in `ml_analysis` (scripts/m3.sh), no torch, no DB, no model:

  fetch — Binance's public archive, monthly files, sha256-verified, cached, resumable
          (archiveprem's shape): the funding settlements, the perp 1h klines and the spot 1h
          klines of the served pairs, 2023-01 → the last complete month. Three parquets under
          output/archive/carry/.
  read  — the registered accounting: arm A (always on, descriptive) and arm B (the gated rule)
          on an hourly grid, marked daily, and the verdict of §"The statistic and the rule".

Conventions (the registration's, restated where the code needs them):
  * hour index h on a UTC grid starting at a midnight; day d's decision is at hour 24·d + 1;
  * a settlement belongs to the hour its stamp rounds to; `a7` at day d sums the settlements of
    the 168 hours ending at d 00:00 (stamped ≤ 00:30) and is valid only with 7 days of history;
  * a position holds q = 1/S0 coins on each leg; funding settled at hour h pays rate·q·P_h to
    the short for h in (entry, exit]; fees are charged on each leg's traded value;
  * capital = 1; a slot is 1/slots of it; the spot notional of a position is slot ÷ cap_mult.
"""
from __future__ import annotations

import hashlib
import io
import os
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from datetime import date

import numpy as np
import pandas as pd

from .archiveoi import DEFAULT_PAIRS, DL, _get

OUT_DIR = "output/archive/carry"
CACHE = "output/archive/carry_zips"
FETCH_FROM = "2023-01"
SPOT_OF = {"1000PEPEUSDT": ("PEPEUSDT", 1000.0)}       # perp symbol -> (spot symbol, price factor)
RECENT = ("2025-11-01", "2026-10-31")
GATE_WORTH = 0.15
GATE_NOT = 0.08
GAP_FLAG_BPS = 50.0

KLINE_COLS = ["open_time", "open", "high", "low", "close", "volume", "close_time",
              "quote_volume", "count", "taker_buy_volume", "taker_buy_quote_volume", "ignore"]


# --------------------------------------------------------------------------------------
# fetch
# --------------------------------------------------------------------------------------

def _key(kind: str, sym: str, month: str) -> str:
    if kind == "funding":
        return f"data/futures/um/monthly/fundingRate/{sym}/{sym}-fundingRate-{month}.zip"
    if kind == "perp":
        return f"data/futures/um/monthly/klines/{sym}/1h/{sym}-1h-{month}.zip"
    spot = SPOT_OF.get(sym, (sym, 1.0))[0]
    return f"data/spot/monthly/klines/{spot}/1h/{spot}-1h-{month}.zip"


def _cache_path(kind: str, key: str, cache: str) -> str:
    return os.path.join(cache, f"{kind}-{os.path.basename(key)}")   # spot and perp zips share names


def _fetch_one(kind: str, sym: str, month: str, cache: str) -> str:
    key = _key(kind, sym, month)
    path = _cache_path(kind, key, cache)
    if os.path.exists(path + ".ok"):
        return "cached"
    if os.path.exists(path + ".missing"):
        return "missing"
    blob = _get(DL + key)
    if blob is None:
        open(path + ".missing", "w").close()
        return "missing"
    chk = _get(DL + key + ".CHECKSUM")
    if chk is None:
        raise RuntimeError(f"{key}: zip exists but its .CHECKSUM does not")
    want = chk.decode().split()[0].lower()
    got = hashlib.sha256(blob).hexdigest()
    if want != got:
        raise RuntimeError(f"{key}: sha256 mismatch (published {want[:12]}…, got {got[:12]}…)")
    with open(path, "wb") as f:
        f.write(blob)
    open(path + ".ok", "w").close()
    return "ok"


def _stamps(t: np.ndarray) -> pd.DatetimeIndex:
    unit = "us" if (t.size and t.max() > 10 ** 14) else "ms"
    return pd.to_datetime(t, unit=unit, utc=True)


def parse_funding(raw: bytes, sym: str) -> pd.DataFrame:
    """One fundingRate CSV → (symbol, ts, interval_h, rate). Header row optional."""
    head = raw[:32].decode(errors="replace")
    df = pd.read_csv(io.BytesIO(raw), header=0 if head.startswith("calc_time") else None)
    if df.shape[1] != 3:
        raise RuntimeError(f"{sym}: expected 3 funding columns, got {df.shape[1]}")
    df.columns = ["calc_time", "interval_h", "rate"]
    return pd.DataFrame({"symbol": sym, "ts": _stamps(df["calc_time"].to_numpy(np.int64)),
                         "interval_h": df["interval_h"].astype("int64"),
                         "rate": df["rate"].astype("float64")})


def parse_klines(raw: bytes, sym: str, factor: float = 1.0) -> pd.DataFrame:
    """One kline CSV → (symbol, open_time, open, high). Header row optional; ms or µs stamps."""
    head = raw[:64].decode(errors="replace")
    df = pd.read_csv(io.BytesIO(raw), header=0 if head.startswith("open_time") else None)
    if df.shape[1] != len(KLINE_COLS):
        raise RuntimeError(f"{sym}: expected {len(KLINE_COLS)} kline columns, got {df.shape[1]}")
    df.columns = KLINE_COLS
    return pd.DataFrame({"symbol": sym, "open_time": _stamps(df["open_time"].to_numpy(np.int64)),
                         "open": df["open"].astype("float64") * factor,
                         "high": df["high"].astype("float64") * factor})


def fetch(pairs: list[str], start: str = FETCH_FROM, end_month: str | None = None,
          cache: str = CACHE, out_dir: str = OUT_DIR, threads: int = 16) -> dict[str, str]:
    os.makedirs(cache, exist_ok=True)
    os.makedirs(out_dir, exist_ok=True)
    end_month = end_month or str(pd.Period(date.today(), "M") - 1)
    months = [str(p) for p in pd.period_range(pd.Period(start, "M"), pd.Period(end_month, "M"), freq="M")]
    kinds = ("funding", "perp", "spot")
    jobs = [(k, s, m) for k in kinds for s in pairs for m in months]
    print(f"fetch: {len(pairs)} pairs x 3 series, monthly {months[0]} -> {months[-1]} ({len(months)}); "
          f"{len(jobs)} files, cache {cache}")
    counts = {"ok": 0, "cached": 0, "missing": 0}
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=threads) as ex:
        for i, st in enumerate(ex.map(lambda j: _fetch_one(*j, cache), jobs), 1):
            counts[st] += 1
            if i % 400 == 0:
                print(f"  {i}/{len(jobs)} ({time.time() - t0:.0f}s) {counts}", flush=True)
    print(f"  done: {counts} in {time.time() - t0:.0f}s")

    paths = {}
    for kind in kinds:
        frames = []
        for s in pairs:
            for m in months:
                z = _cache_path(kind, _key(kind, s, m), cache)
                if not os.path.exists(z + ".ok"):
                    continue
                with zipfile.ZipFile(z) as zz:
                    with zz.open(zz.namelist()[0]) as f:
                        raw = f.read()
                if kind == "funding":
                    frames.append(parse_funding(raw, s))
                else:
                    frames.append(parse_klines(raw, s, SPOT_OF.get(s, (s, 1.0))[1] if kind == "spot" else 1.0))
        if not frames:
            raise SystemExit(f"fetch: nothing downloaded for {kind}")
        tcol = "ts" if kind == "funding" else "open_time"
        df = pd.concat(frames, ignore_index=True)
        n0 = len(df)
        df = df.drop_duplicates(subset=["symbol", tcol], keep="last").sort_values(["symbol", tcol]).reset_index(drop=True)
        path = os.path.join(out_dir, f"{kind}.parquet")
        df.to_parquet(path, index=False)
        paths[kind] = path
        print(f"\n{kind}: {len(df):,} rows (dups {n0 - len(df)}) -> {path}")
        for s in pairs:
            g = df[df["symbol"] == s]
            if g.empty:
                print(f"  {s:<14} NO ROWS")
                continue
            print(f"  {s:<14}{len(g):>8}  {g[tcol].min():%Y-%m-%d %H:%M} .. {g[tcol].max():%Y-%m-%d %H:%M}")
    return paths


# --------------------------------------------------------------------------------------
# the grid
# --------------------------------------------------------------------------------------

@dataclass
class Grid:
    t0: pd.Timestamp            # hour 0, a UTC midnight
    pairs: list[str]
    spot: np.ndarray            # (pairs, hours) spot 1h open, NaN where missing
    perp: np.ndarray            # perp 1h open
    high: np.ndarray            # perp 1h high
    rate: np.ndarray            # summed funding rate settled in the hour, 0 where none
    first: np.ndarray           # first hour all three series exist, per pair (hours if never)

    @property
    def hours(self) -> int:
        return self.perp.shape[1]


def _hour_idx(ts: pd.Series, t0: pd.Timestamp) -> np.ndarray:
    return ((ts - t0) / pd.Timedelta(hours=1)).round().astype("int64").to_numpy()


def build_grid(funding: pd.DataFrame, perp: pd.DataFrame, spot: pd.DataFrame, pairs: list[str]) -> Grid:
    t0 = min(funding["ts"].min(), perp["open_time"].min(), spot["open_time"].min()).floor("D")
    t1 = perp["open_time"].max()
    H = int((t1 - t0) / pd.Timedelta(hours=1)) + 1
    shape = (len(pairs), H)
    g = Grid(t0, list(pairs), np.full(shape, np.nan), np.full(shape, np.nan), np.full(shape, np.nan),
             np.zeros(shape), np.full(len(pairs), H, dtype=np.int64))
    for i, s in enumerate(pairs):
        f, p, sp = funding[funding["symbol"] == s], perp[perp["symbol"] == s], spot[spot["symbol"] == s]
        if f.empty or p.empty or sp.empty:
            continue
        hp, hs, hf = _hour_idx(p["open_time"], t0), _hour_idx(sp["open_time"], t0), _hour_idx(f["ts"], t0)
        ok = hs < H
        g.perp[i, hp] = p["open"].to_numpy()
        g.high[i, hp] = p["high"].to_numpy()
        g.spot[i, hs[ok]] = sp["open"].to_numpy()[ok]
        okf = hf < H
        np.add.at(g.rate[i], hf[okf], f["rate"].to_numpy()[okf])
        g.first[i] = max(hp.min(), hs.min(), hf.min())
    return g


def _ffill(a: np.ndarray) -> np.ndarray:
    out = a.copy()
    for row in out:
        idx = np.where(np.isfinite(row), np.arange(row.size), 0)
        np.maximum.accumulate(idx, out=idx)
        row[:] = row[idx]
    return out


# --------------------------------------------------------------------------------------
# arm B — the rule
# --------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Params:
    enter: float = 0.15          # a7 at or above → enter
    exit: float = 0.05           # a7 below → exit
    slots: int = 4
    stop_mult: float = 1.5       # perp 1h high ≥ stop_mult × entry → close at the next hour's open
    f_spot: float = 10e-4
    f_perp: float = 5e-4
    slip: float = 2e-4           # per leg
    cap_mult: float = 2.0        # capital per dollar of spot
    trail_h: int = 168
    decision_hour: int = 1


def a7(g: Grid, i: int, day: int, prm: Params) -> float:
    """Annualised trailing funding of pair i known at day's decision; NaN without 7 days of history."""
    h0 = 24 * day                                           # the day's 00:00 — stamped ≤ 00:30
    if h0 >= g.hours or g.first[i] > h0 - prm.trail_h:
        return float("nan")
    return float(g.rate[i, h0 - prm.trail_h + 1:h0 + 1].sum()) * 8760.0 / prm.trail_h


def simulate(g: Grid, prm: Params = Params()) -> dict:
    """Arm B on capital 1. Returns the daily result (day d = the interval ending at d's decision,
    plus the fees of trades made at it), slots in use after each decision, and the trade list."""
    dh = prm.decision_hour
    n_days = (g.hours - dh - 1) // 24 + 1                   # days whose decision hour is on the grid
    n = 1.0 / prm.slots / prm.cap_mult                      # spot notional of one position
    pff = _ffill(g.perp)
    daily = np.zeros(n_days)
    used = np.zeros(n_days, dtype=np.int64)
    tot = {"gap": 0.0, "funding": 0.0, "fees": 0.0}
    held: dict[int, dict] = {}
    trades: list[dict] = []
    entries: list[tuple[int, str]] = []

    def both(i: int, h: int) -> bool:
        return h < g.hours and np.isfinite(g.spot[i, h]) and np.isfinite(g.perp[i, h])

    def accrue(pos: dict, upto: int) -> float:
        i, a = pos["i"], pos["acc"]
        if upto <= a:
            return 0.0
        f = float((g.rate[i, a + 1:upto + 1] * pff[i, a + 1:upto + 1]).sum()) * pos["q"]
        pos["acc"] = upto
        pos["funding"] += f
        return f

    def mark(pos: dict, h: int) -> float:
        i = pos["i"]
        gap = pos["q"] * ((g.spot[i, h] - pos["S0"]) - (g.perp[i, h] - pos["P0"]))
        d = gap - pos["gap"]
        pos["gap"] = gap
        return d

    def close(pos: dict, h: int, reason: str, d: int) -> None:
        i = pos["i"]
        pnl = accrue(pos, h) + mark(pos, h)
        fee = pos["q"] * ((prm.f_spot + prm.slip) * g.spot[i, h] + (prm.f_perp + prm.slip) * g.perp[i, h])
        pos["fees"] += fee
        daily[d] += n * (pnl - fee)
        for k in tot:
            tot[k] += n * pos[k]
        trades.append({"pair": g.pairs[i], "entry_h": pos["h0"], "exit_h": h, "reason": reason,
                       "gap": pos["gap"], "funding": pos["funding"], "fees": pos["fees"],
                       "max_rise": pos["max_rise"]})
        del held[i]

    for d in range(n_days):
        T = 24 * d + dh
        last = d == n_days - 1
        # 1. the interval since the previous decision: stops, funding, the mark
        for i in sorted(held):
            pos = held[i]
            stop_at = None
            for hh in range(max(pos["h0"], T - 24), T):
                hi = g.high[i, hh]
                if np.isfinite(hi):
                    pos["max_rise"] = max(pos["max_rise"], hi / pos["P0"] - 1.0)
                    if hi >= prm.stop_mult * pos["P0"]:
                        x = hh + 1
                        while x < g.hours and not both(i, x):
                            x += 1
                        stop_at = x if x < g.hours else None
                        break
            if stop_at is not None:
                close(pos, stop_at, "stop", d)
            else:
                pnl = accrue(pos, T)
                if both(i, T):
                    pnl += mark(pos, T)
                daily[d] += n * pnl
        # 2. exits by the rule (and everything at the span's last decision)
        for i in sorted(held):
            a = a7(g, i, d, prm)
            if both(i, T) and (last or (np.isfinite(a) and a < prm.exit)):
                close(held[i], T, "end" if last else "rule", d)
        # 3. entries, the highest a7 first; a held position is never replaced
        if not last:
            cands = []
            for i in range(len(g.pairs)):
                if i in held or not both(i, T):
                    continue
                a = a7(g, i, d, prm)
                if np.isfinite(a) and a >= prm.enter:
                    cands.append((-a, g.pairs[i], i))
            for _, _, i in sorted(cands)[:max(0, prm.slots - len(held))]:
                S0, P0 = g.spot[i, T], g.perp[i, T]
                q = 1.0 / S0
                fee = q * ((prm.f_spot + prm.slip) * S0 + (prm.f_perp + prm.slip) * P0)
                held[i] = {"i": i, "h0": T, "acc": T, "S0": S0, "P0": P0, "q": q, "gap": 0.0,
                           "funding": 0.0, "fees": fee, "max_rise": 0.0}
                daily[d] -= n * fee
                entries.append((d, g.pairs[i]))
        used[d] = len(held)
    for i in sorted(held):                                   # a position whose last bars were missing
        pos = held[i]
        for k in tot:
            tot[k] += n * pos[k]
    dates = pd.date_range(g.t0.tz_localize(None), periods=n_days, freq="D")
    return {"daily": pd.Series(daily, index=dates), "used": pd.Series(used, index=dates),
            "trades": pd.DataFrame(trades), "entries": entries, "totals": tot, "params": prm}


def annual(daily: pd.Series, lo: str | None = None, hi: str | None = None) -> float:
    """Simple annualised result on capital over [lo, hi] (dates of the daily series)."""
    s = daily.loc[lo:hi]
    return float(s.sum()) / (len(s) / 365.0) if len(s) else float("nan")


def summary(res: dict) -> dict:
    daily, used, tr, prm = res["daily"], res["used"], res["trades"], res["params"]
    held_before = used.shift(1).fillna(0)                    # slots in use over the interval ending at d
    dep_years = float(held_before.sum()) / prm.slots / 365.0
    cum = daily.cumsum()
    return {
        "full": annual(daily), "recent": annual(daily, *RECENT),
        "by_year": {int(y): annual(s) for y, s in daily.groupby(daily.index.year)},
        "days_in": float((held_before > 0).mean()), "mean_slots": float(held_before.mean()),
        "trips": len(tr), "mean_hold_d": float(((tr["exit_h"] - tr["entry_h"]) / 24).mean()) if len(tr) else 0.0,
        "per_deployed": float(daily.sum()) / dep_years if dep_years > 0 else float("nan"),
        "max_dd": float((cum.cummax() - cum).max()),
        "stops": int((tr["reason"] == "stop").sum()) if len(tr) else 0,
        "max_rise": float(tr["max_rise"].max()) if len(tr) else 0.0,
        **{k: v for k, v in res["totals"].items()},
    }


def verdict(full: float, recent: float) -> str:
    if recent < GATE_NOT:
        return "NOT WORTH BUILDING"
    if full >= GATE_WORTH and recent >= GATE_WORTH:
        return "WORTH BUILDING"
    return "MARGINAL"


# --------------------------------------------------------------------------------------
# arm A — always on, descriptive
# --------------------------------------------------------------------------------------

def always_on(g: Grid) -> pd.DataFrame:
    """Per pair and calendar year: the summed funding rate per dollar of (current) notional,
    annualised over the pair's days in that year, and the share of negative settlements."""
    rows = []
    hours = pd.date_range(g.t0, periods=g.hours, freq="h")
    for i, s in enumerate(g.pairs):
        if g.first[i] >= g.hours:
            continue
        r = pd.Series(g.rate[i, g.first[i]:], index=hours[g.first[i]:])
        for y, x in r.groupby(r.index.year):
            ev = x[x != 0.0]
            rows.append({"pair": s, "year": int(y), "days": len(x) / 24.0,
                         "gross_ann": float(x.sum()) * 8760.0 / len(x),
                         "settlements": len(ev), "neg_share": float((ev < 0).mean()) if len(ev) else float("nan")})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------------
# read
# --------------------------------------------------------------------------------------

def data_checks(g: Grid, funding: pd.DataFrame) -> None:
    print("DATA CHECKS (printed before any result)")
    print(f"  grid {g.t0:%Y-%m-%d} + {g.hours:,} hours -> {g.t0 + pd.Timedelta(hours=g.hours - 1):%Y-%m-%d %H:%M} UTC")
    print("  'covered' = the settlements' own stated intervals summed, against the hours on the grid")
    print(f"  {'pair':<14}{'first day':>12}{'settl.':>8}{'covered h':>11}{'grid h':>9}{'intervals':>18}"
          f"{'perp gaps':>11}{'spot gaps':>11}{'median |gap| bps':>18}")
    for i, s in enumerate(g.pairs):
        if g.first[i] >= g.hours:
            print(f"  {s:<14} NOT IN ALL THREE SERIES — excluded")
            continue
        a = int(g.first[i])
        f = funding[funding["symbol"] == s]
        f = f[_hour_idx(f["ts"], g.t0) >= a]
        iv = ",".join(f"{k}h×{v}" for k, v in f["interval_h"].value_counts().sort_index().items())
        gp = int(np.isnan(g.perp[i, a:]).sum())
        gs = int(np.isnan(g.spot[i, a:]).sum())
        med = float(np.nanmedian(np.abs(g.spot[i, a:] / g.perp[i, a:] - 1.0) * 1e4))
        flag = "  ⚠️ above 50" if med > GAP_FLAG_BPS else ""
        first = f"{g.t0 + pd.Timedelta(hours=a):%Y-%m-%d}"
        print(f"  {s:<14}{first:>12}{len(f):>8}{int(f['interval_h'].sum()):>11}{g.hours - a:>9}{iv:>18}"
              f"{gp:>11}{gs:>11}{med:>18.1f}{flag}")
    print()


def _pct(x: float) -> str:
    return f"{100 * x:+.2f} %"


def read(out_dir: str = OUT_DIR, pairs: list[str] | None = None) -> int:
    pairs = pairs or DEFAULT_PAIRS
    funding = pd.read_parquet(os.path.join(out_dir, "funding.parquet"))
    perp = pd.read_parquet(os.path.join(out_dir, "perp.parquet"))
    spot = pd.read_parquet(os.path.join(out_dir, "spot.parquet"))
    g = build_grid(funding, perp, spot, pairs)
    print("C1 — FUNDING CARRY ON THE TWELVE (docs/CARRY_STUDY.md)\n")
    data_checks(g, funding)

    print("ARM A — always on, descriptive: gross funding per dollar of notional, annualised (share of negative settlements)")
    A = always_on(g)
    years = sorted(A["year"].unique())
    print(f"  {'pair':<14}" + "".join(f"{y:>20}" for y in years))
    for s in g.pairs:
        row = A[A["pair"] == s].set_index("year")
        cells = [f"{100 * row.loc[y, 'gross_ann']:+7.2f} % ({100 * row.loc[y, 'neg_share']:4.1f} %)" if y in row.index else "—" for y in years]
        print(f"  {s:<14}" + "".join(f"{c:>20}" for c in cells))
    med = A.groupby("year")["gross_ann"].median()
    print(f"  {'median pair':<14}" + "".join(f"{_pct(med[y]):>20}" for y in years))
    rec_h0 = int((pd.Timestamp(RECENT[0], tz="UTC") - g.t0) / pd.Timedelta(hours=1))
    rec = [float(g.rate[i, max(rec_h0, g.first[i]):].sum()) * 8760.0 / max(1, g.hours - max(rec_h0, g.first[i]))
           for i in range(len(g.pairs)) if g.first[i] < g.hours]
    print(f"  recent year ({RECENT[0]} -> {RECENT[1]}): median pair {_pct(float(np.median(rec)))}, "
          f"min {_pct(min(rec))}, max {_pct(max(rec))}\n")

    base = Params()
    res = simulate(g, base)
    sm = summary(res)
    print("ARM B — the rule, base cost, two dollars of capital per dollar of spot, idle capital at zero")
    print(f"  S, full span   ({res['daily'].index[0]:%Y-%m-%d} -> {res['daily'].index[-1]:%Y-%m-%d}): {_pct(sm['full'])} a year on capital")
    print(f"  S, recent year ({RECENT[0]} -> {RECENT[1]}): {_pct(sm['recent'])} a year on capital")
    print("  by calendar year: " + ", ".join(f"{y} {_pct(v)}" for y, v in sm["by_year"].items()))
    print(f"  days with any position {100 * sm['days_in']:.1f} %, mean slots in use {sm['mean_slots']:.2f} of {base.slots}; "
          f"{sm['trips']} round trips, mean hold {sm['mean_hold_d']:.1f} days")
    print(f"  per dollar-year deployed: {_pct(sm['per_deployed'])};  worst peak-to-trough on capital: {100 * sm['max_dd']:.2f} %")
    print(f"  margin stops fired: {sm['stops']};  largest rise of the perp above entry inside a hold: {100 * sm['max_rise']:.1f} %")
    print(f"  sums on capital over the span: funding {_pct(sm['funding'])}, gap {_pct(sm['gap'])}, fees {_pct(-sm['fees'])}")
    v = verdict(sm["full"], sm["recent"])
    print(f"\n  VERDICT: {v}   (WORTH iff both >= {100 * GATE_WORTH:.0f} %; NOT WORTH iff the recent year < {100 * GATE_NOT:.0f} %)\n")

    print("DESCRIBED BESIDE B (not gated)")
    slip60 = (60e-4 - 2 * (base.f_spot + base.f_perp)) / 4
    variants = [("slots 2", replace(base, slots=2)), ("slots 6", replace(base, slots=6)),
                ("slots 12", replace(base, slots=12)), ("enter 10 %", replace(base, enter=0.10)),
                ("enter 25 %", replace(base, enter=0.25)), ("cost 60 bps", replace(base, slip=slip60)),
                ("capital 1.5", replace(base, cap_mult=1.5))]
    print(f"  {'variant':<14}{'full':>10}{'recent':>10}{'days in':>10}{'trips':>7}{'deployed':>11}{'max dd':>9}{'stops':>7}")
    for name, prm in [("registered", base)] + variants:
        s2 = summary(simulate(g, prm))
        print(f"  {name:<14}{_pct(s2['full']):>10}{_pct(s2['recent']):>10}{100 * s2['days_in']:>8.1f} %{s2['trips']:>7}"
              f"{_pct(s2['per_deployed']):>11}{100 * s2['max_dd']:>7.2f} %{s2['stops']:>7}")

    tr = res["trades"]
    if len(tr):
        tr = tr.assign(entry=g.t0 + pd.to_timedelta(tr["entry_h"], unit="h"), exit=g.t0 + pd.to_timedelta(tr["exit_h"], unit="h"))
        path = os.path.join(out_dir, "c1_trades.parquet")
        tr.to_parquet(path, index=False)
        res["daily"].to_frame("pnl").to_parquet(os.path.join(out_dir, "c1_daily.parquet"))
        print(f"\n  per pair, the registered rule: " + ", ".join(
            f"{p} {len(x)}×" for p, x in tr.groupby("pair")))
        print(f"  trades -> {path}")
    return 0


# --------------------------------------------------------------------------------------
# C2 — the funding of every USDT-margined perpetual (docs/CARRY_STUDY.md §C2)
# --------------------------------------------------------------------------------------

S3 = "https://s3-ap-northeast-1.amazonaws.com/data.binance.vision"
WIDE_DIR = "output/archive/carry_wide"
WIDE_CACHE = "output/archive/carry_wide_zips"
WIDE_FROM = "2024-01"
VOL_FROM = "2025-11"
WINDOWS = {"2024": ("2024-01-01", "2025-01-01"), "2025": ("2025-01-01", "2026-01-01"),
           "recent": ("2025-11-01", "2026-11-01")}
TIERS = (("1-50", 1, 50), ("51-150", 51, 150), ("151+", 151, 10 ** 9))
STEADY_ANN = 0.20
STEADY_MONTHS = 9
YEAR_MIN_DAYS = 180
MONTH_MIN_DAYS = 20
C2_MEDIAN = 0.05
C2_STEADY_N = 10
C2_NEXT = 0.20


def parse_listing(xml: str) -> tuple[list[str], list[str], str | None]:
    """One S3 listing page → (sub-prefixes, keys, next marker or None)."""
    import re
    from html import unescape
    prefixes = [unescape(x) for x in re.findall(r"<CommonPrefixes><Prefix>([^<]+)</Prefix>", xml)]
    keys = [unescape(x) for x in re.findall(r"<Key>([^<]+)</Key>", xml)]
    nxt = None
    if "<IsTruncated>true</IsTruncated>" in xml:
        m = re.search(r"<NextMarker>([^<]+)</NextMarker>", xml)
        nxt = unescape(m.group(1)) if m else (keys[-1] if keys else prefixes[-1])
    return prefixes, keys, nxt


def _list(prefix: str) -> tuple[list[str], list[str]]:
    from urllib.parse import quote
    prefixes, keys, marker = [], [], None
    while True:
        url = f"{S3}?delimiter=/&prefix={quote(prefix)}" + (f"&marker={quote(marker)}" if marker else "")
        blob = _get(url)
        if blob is None:
            raise RuntimeError(f"listing {prefix}: 404")
        p, k, marker = parse_listing(blob.decode())
        prefixes += p
        keys += k
        if marker is None:
            return prefixes, keys


def wide_symbols() -> list[str]:
    """Every fundingRate directory whose name ends in USDT and holds no underscore."""
    root = "data/futures/um/monthly/fundingRate/"
    names = [p[len(root):].rstrip("/") for p in _list(root)[0]]
    return sorted(n for n in names if n.endswith("USDT") and "_" not in n)


def _fetch_zip(key: str, path: str) -> str:
    from urllib.parse import quote
    if os.path.exists(path + ".ok"):
        return "cached"
    blob = _get(DL + quote(key))
    if blob is None:
        return "missing"
    chk = _get(DL + quote(key) + ".CHECKSUM")
    if chk is None:
        raise RuntimeError(f"{key}: zip exists but its .CHECKSUM does not")
    want, got = chk.decode().split()[0].lower(), hashlib.sha256(blob).hexdigest()
    if want != got:
        raise RuntimeError(f"{key}: sha256 mismatch (published {want[:12]}…, got {got[:12]}…)")
    with open(path, "wb") as f:
        f.write(blob)
    open(path + ".ok", "w").close()
    return "ok"


def parse_volume(raw: bytes, sym: str) -> pd.DataFrame:
    head = raw[:64].decode(errors="replace")
    df = pd.read_csv(io.BytesIO(raw), header=0 if head.startswith("open_time") else None)
    if df.shape[1] != len(KLINE_COLS):
        raise RuntimeError(f"{sym}: expected {len(KLINE_COLS)} kline columns, got {df.shape[1]}")
    df.columns = KLINE_COLS
    return pd.DataFrame({"symbol": sym, "day": _stamps(df["open_time"].to_numpy(np.int64)),
                         "quote_volume": df["quote_volume"].astype("float64")})


def wide_fetch(start: str = WIDE_FROM, vol_from: str = VOL_FROM, end_month: str | None = None,
               cache: str = WIDE_CACHE, out_dir: str = WIDE_DIR, threads: int = 32) -> None:
    os.makedirs(cache, exist_ok=True)
    os.makedirs(out_dir, exist_ok=True)
    end_month = end_month or str(pd.Period(date.today(), "M") - 1)
    syms = wide_symbols()
    print(f"wide-fetch: {len(syms)} symbols; funding {start} -> {end_month}, 1d klines {vol_from} -> {end_month}")

    def month_of(key: str) -> str:
        return key[-11:-4]                                       # …-YYYY-MM.zip

    def keys_of(sym: str) -> list[tuple[str, str, str]]:
        out = []
        for kind, prefix, lo in (("funding", f"data/futures/um/monthly/fundingRate/{sym}/", start),
                                 ("vol", f"data/futures/um/monthly/klines/{sym}/1d/", vol_from)):
            for k in _list(prefix)[1]:
                if k.endswith(".zip") and lo <= month_of(k) <= end_month:
                    out.append((kind, sym, k))
        return out

    t0 = time.time()
    with ThreadPoolExecutor(max_workers=threads) as ex:
        jobs = [j for js in ex.map(keys_of, syms) for j in js]
    print(f"  listed {len(jobs)} files in {time.time() - t0:.0f}s")
    counts = {"ok": 0, "cached": 0, "missing": 0}

    def path_of(j) -> str:
        return os.path.join(cache, f"{j[0]}-{os.path.basename(j[2])}")

    with ThreadPoolExecutor(max_workers=threads) as ex:
        for i, st in enumerate(ex.map(lambda j: _fetch_zip(j[2], path_of(j)), jobs), 1):
            counts[st] += 1
            if i % 4000 == 0:
                print(f"  {i}/{len(jobs)} ({time.time() - t0:.0f}s) {counts}", flush=True)
    print(f"  done: {counts} in {time.time() - t0:.0f}s")

    for kind, parse, name in (("funding", parse_funding, "wide_funding"), ("vol", parse_volume, "wide_volume")):
        frames = []
        for j in jobs:
            if j[0] != kind or not os.path.exists(path_of(j) + ".ok"):
                continue
            with zipfile.ZipFile(path_of(j)) as zz:
                with zz.open(zz.namelist()[0]) as f:
                    frames.append(parse(f.read(), j[1]))
        df = pd.concat(frames, ignore_index=True)
        tcol = "ts" if kind == "funding" else "day"
        df = df.drop_duplicates(subset=["symbol", tcol], keep="last").sort_values(["symbol", tcol]).reset_index(drop=True)
        if kind == "funding":
            df = df[["symbol", "ts", "rate"]]
        path = os.path.join(out_dir, f"{name}.parquet")
        df.to_parquet(path, index=False)
        print(f"{name}: {len(df):,} rows, {df['symbol'].nunique()} symbols, "
              f"{df[tcol].min():%Y-%m-%d} .. {df[tcol].max():%Y-%m-%d} -> {path}")


def _in_window(f: pd.DataFrame, lo: str, hi: str) -> pd.DataFrame:
    """Settlements whose stamp, rounded to the hour, falls in [lo, hi)."""
    t = pd.DatetimeIndex(f["ts"]).round("h")
    keep = np.asarray((t >= pd.Timestamp(lo, tz="UTC")) & (t < pd.Timestamp(hi, tz="UTC")))
    return f.iloc[np.flatnonzero(keep)]


def window_funding(f: pd.DataFrame, lo: str, hi: str, min_days: float) -> pd.DataFrame:
    """Per symbol over [lo, hi): summed rate × 365 ÷ days, days = first-to-last settlement with the
    fencepost restored (n settlements span n − 1 intervals). Index symbol; columns ann, days."""
    x = _in_window(f, lo, hi)
    a = x.groupby("symbol").agg(s=("rate", "sum"), n=("rate", "size"), a=("ts", "min"), b=("ts", "max"))
    a = a[a["n"] >= 2]
    days = (a["b"] - a["a"]) / pd.Timedelta(days=1) * a["n"] / (a["n"] - 1)
    out = pd.DataFrame({"ann": a["s"] * 365.0 / days, "days": days})
    return out[out["days"] >= min_days]


def size_rank(vol: pd.DataFrame, lo: str, hi: str) -> pd.DataFrame:
    """Rank 1 = the largest median daily quote volume over [lo, hi). Index symbol; rank, med_vol."""
    v = vol[(vol["day"] >= pd.Timestamp(lo, tz="UTC")) & (vol["day"] < pd.Timestamp(hi, tz="UTC"))]
    med = v.groupby("symbol")["quote_volume"].median().sort_values(ascending=False)
    return pd.DataFrame({"rank": np.arange(1, len(med) + 1), "med_vol": med.to_numpy()}, index=med.index)


def months_between(lo: str, hi: str) -> list[pd.Period]:
    return list(pd.period_range(pd.Period(lo, "M"), pd.Period(hi, "M") - 1, freq="M"))


def monthly_table(f: pd.DataFrame, lo: str, hi: str) -> pd.DataFrame:
    """symbol × month: annualised funding of months with ≥ MONTH_MIN_DAYS; NaN elsewhere."""
    cols = {}
    for m in months_between(lo, hi):
        cols[str(m)] = window_funding(f, str(m.start_time.date()), str((m + 1).start_time.date()), MONTH_MIN_DAYS)["ann"]
    return pd.DataFrame(cols)


def positive_months(f: pd.DataFrame, lo: str, hi: str) -> pd.Series:
    x = _in_window(f, lo, hi)
    month = x["ts"].dt.round("h").dt.strftime("%Y-%m").to_numpy()
    sums = x.groupby([x["symbol"].to_numpy(), month])["rate"].sum()
    return (sums > 0).groupby(level=0).sum()


def steady_payers(f: pd.DataFrame, lo: str, hi: str) -> pd.DataFrame:
    w = window_funding(f, lo, hi, YEAR_MIN_DAYS)
    w["pos_months"] = positive_months(f, lo, hi).reindex(w.index).fillna(0).astype(int)
    return w[(w["ann"] >= STEADY_ANN) & (w["pos_months"] >= STEADY_MONTHS)].sort_values("ann", ascending=False)


def persistence(mt: pd.DataFrame, universe: pd.Index | None = None) -> pd.DataFrame:
    """Per consecutive month pair: n, the Spearman rank correlation, the next-month funding of the
    tenth that paid most this month, and of everyone (the comparison)."""
    if universe is not None:
        mt = mt.loc[mt.index.intersection(universe)]
    rows = []
    cols = list(mt.columns)
    for a, b in zip(cols[:-1], cols[1:]):
        x = mt[[a, b]].dropna()
        if len(x) < 10:
            continue
        k = max(1, len(x) // 10)
        top = x.sort_values(a, ascending=False).head(k)
        rows.append({"month": a, "next": b, "n": len(x), "spearman": float(x[a].rank().corr(x[b].rank())),
                     "top_now": float(top[a].mean()), "top_next": float(top[b].mean()), "all_next": float(x[b].mean())})
    return pd.DataFrame(rows)


def c2_verdict(median_recent: float, steady_top150: int, top_next_150: float) -> str:
    if median_recent < C2_MEDIAN and steady_top150 < C2_STEADY_N and top_next_150 < C2_NEXT:
        return "CARRY ON BINANCE CLOSED"
    if steady_top150 >= C2_STEADY_N and top_next_150 >= C2_NEXT:
        return "WORTH A COSTED STUDY"
    return "UNCLEAR"


def wide_read(out_dir: str = WIDE_DIR) -> int:
    f = pd.read_parquet(os.path.join(out_dir, "wide_funding.parquet"))
    vol = pd.read_parquet(os.path.join(out_dir, "wide_volume.parquet"))
    lo, hi = WINDOWS["recent"]
    rk = size_rank(vol, lo, hi)
    print("C2 — THE FUNDING OF EVERY USDT-MARGINED PERPETUAL (docs/CARRY_STUDY.md §C2)\n")
    print(f"data: {f['symbol'].nunique()} symbols with settlements, {f['ts'].min():%Y-%m-%d} .. {f['ts'].max():%Y-%m-%d}; "
          f"{len(rk)} symbols ranked by recent-year volume; rates outside ±3 % a settlement: {int((f['rate'].abs() > 0.03).sum())}")
    twelve = window_funding(f[f["symbol"].isin(DEFAULT_PAIRS)], lo, hi, YEAR_MIN_DAYS)["ann"]
    print(f"check against C1: the twelve's recent-year median here {_pct(float(twelve.median()))} on {len(twelve)} pairs "
          f"(C1 printed +1.04 % on twelve, HYPE on five weeks)\n")

    print("1. THE SPREAD ACROSS SYMBOLS — gross funding to a short, a year, per dollar of position")
    print(f"  {'window':<8}{'tier':<9}{'n':>5}{'p25':>10}{'median':>10}{'p75':>10}{'p90':>10}{'>=10 %':>9}{'>=20 %':>9}{'<=-10 %':>9}")
    med_recent = float("nan")
    for name, (a, b) in WINDOWS.items():
        w = window_funding(f, a, b, YEAR_MIN_DAYS)["ann"]
        tiers = [("all", w)] + [(t, w[w.index.isin(rk.index[(rk["rank"] >= r0) & (rk["rank"] <= r1)])]) for t, r0, r1 in TIERS]
        for t, x in tiers:
            if not len(x):
                continue
            q = x.quantile([0.25, 0.5, 0.75, 0.9])
            print(f"  {name:<8}{t:<9}{len(x):>5}{_pct(q[0.25]):>10}{_pct(q[0.5]):>10}{_pct(q[0.75]):>10}{_pct(q[0.9]):>10}"
                  f"{100 * (x >= 0.10).mean():>7.1f} %{100 * (x >= 0.20).mean():>7.1f} %{100 * (x <= -0.10).mean():>7.1f} %")
            if name == "recent" and t == "all":
                med_recent = float(q[0.5])
    print()

    st = steady_payers(f, lo, hi).join(rk, how="left")
    top150 = st[st["rank"] <= 150]
    print(f"2. STEADY PAYERS, recent year (>= {100 * STEADY_ANN:.0f} % a year, positive in >= {STEADY_MONTHS} months, >= {YEAR_MIN_DAYS} days): "
          f"{len(st)} symbols — " + ", ".join(f"{t} {int(((st['rank'] >= r0) & (st['rank'] <= r1)).sum())}" for t, r0, r1 in TIERS)
          + f", unranked {int(st['rank'].isna().sum())}")
    for sym, r in st.head(40).iterrows():
        rank = f"#{int(r['rank'])}" if np.isfinite(r["rank"]) else "unranked"
        volm = f"{r['med_vol'] / 1e6:,.1f}" if np.isfinite(r["med_vol"]) else "—"
        print(f"  {sym:<20}{_pct(r['ann']):>10}  positive months {int(r['pos_months']):>2}  days {r['days']:>5.0f}  size {rank:>9}  median day ${volm} M")
    print()

    mt = monthly_table(f, lo, hi)
    print("3. DOES IT LAST? the tenth that paid most this month, read the next month (a year, gross)")
    out = {}
    for label, uni in (("top 150 by size", rk.index[rk["rank"] <= 150]), ("all symbols", None)):
        p = persistence(mt, uni)
        out[label] = p
        print(f"  {label}")
        print(f"  {'month':<9}{'n':>5}{'rank corr':>11}{'top, this month':>18}{'top, next month':>18}{'everyone, next':>17}")
        for _, r in p.iterrows():
            print(f"  {r['month']:<9}{int(r['n']):>5}{r['spearman']:>11.2f}{_pct(r['top_now']):>18}{_pct(r['top_next']):>18}{_pct(r['all_next']):>17}")
        print(f"  {'mean':<9}{p['n'].mean():>5.0f}{p['spearman'].mean():>11.2f}{_pct(p['top_now'].mean()):>18}"
              f"{_pct(p['top_next'].mean()):>18}{_pct(p['all_next'].mean()):>17}\n")
    top_next = float(out["top 150 by size"]["top_next"].mean())
    v = c2_verdict(med_recent, len(top150), top_next)
    print(f"READING RULE: median symbol {_pct(med_recent)} (bar 5 %), steady payers in the top 150: {len(top150)} (bar 10), "
          f"the top tenth's next month in the top 150: {_pct(top_next)} (bar 20 %)")
    print(f"VERDICT: {v}")
    return 0


# --------------------------------------------------------------------------------------
# cli
# --------------------------------------------------------------------------------------

def add_parser(sub) -> None:
    ap = sub.add_parser("carry", help="C1 (docs/CARRY_STUDY.md): funding carry on the twelve — fetch the "
                        "archive's funding, perp and spot series; read the registered accounting")
    s2 = ap.add_subparsers(dest="job", required=True)
    f = s2.add_parser("fetch")
    f.add_argument("--pairs", default=",".join(DEFAULT_PAIRS))
    f.add_argument("--start", default=FETCH_FROM)
    f.add_argument("--end-month", default=None, help="last monthly file (default: last month)")
    f.add_argument("--threads", type=int, default=16)
    s2.add_parser("read")
    w = s2.add_parser("wide-fetch", help="C2: funding of every USDT-margined perpetual + 1d volume")
    w.add_argument("--threads", type=int, default=32)
    s2.add_parser("wide-read", help="C2: the spread, the steady payers, the persistence, the verdict")
    ap.set_defaults(fn=_main)


def _main(args) -> int:
    if args.job == "fetch":
        pairs = [p.strip().upper() for p in args.pairs.split(",") if p.strip()]
        fetch(pairs, args.start, args.end_month, threads=args.threads)
        return 0
    if args.job == "wide-fetch":
        wide_fetch(threads=args.threads)
        return 0
    if args.job == "wide-read":
        return wide_read()
    return read()
