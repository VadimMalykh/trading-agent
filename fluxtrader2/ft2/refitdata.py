"""R105's Data line (PLAN §8 R105 "The ten": `dist_high` — "a Data line, counted first, if a member's year before its first block is not on
disk"; `age` — the perpetual's first bar) — `ft2 refitdata plan|fetch|table`.

LABEL-FREE: no return, no forecast, no fit. Two small tables, nothing existing is rewritten:

  data/refit_daily_max.parquet   (symbol, day) → max_close, bars: the highest 5m close of each UTC day (a bar belongs to the day its CLOSE
                                 falls in — `refit.daily_max_close`'s convention), for every name of the eight lists (the members' four,
                                 the next sixty's four) from 365 days before its first block in a list to that list's last block.
  data/refit_first_bar.csv       symbol → first_bar: the open time of the name's first 1d kline in the archive's zips on disk (the screens
                                 read them from 2020-01: a name older than that has 2020-01-01, said).

The 5m months the earlier Data lines never fetched (they took 91 days before a block) land in their OWN root, `binance_refit/` — NEVER next
to the slice's zips: a later ingest of `candles_5m_archive` reads every zip under the main root, and a name's new bars inside an old market
window would move the candle inputs of the builds already read (the peers' basket). The slice and every other table stay byte-identical.

No month after 2026-08 is opened (F6 begins 2026-09-15; the days of September the F5 builds need come from the market itself).
"""
from __future__ import annotations

import io
import json
import zipfile
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from . import archive, data, folds, next60, universe

OUT = Path("output/refitdata")
ROOT2 = Path("data/raw/external/binance_refit")
TABLE = data.PROC / "refit_daily_max.parquet"
FIRST = data.PROC / "refit_first_bar.csv"
LAST_MONTH = "2026-08"                                       # no zip of a later month is opened
CUT = pd.Timestamp("2026-09-15", tz="UTC")
YEAR = pd.Timedelta(days=365)
BLOCK = pd.Timedelta(days=30)
BAR = pd.Timedelta(minutes=5)
SEGS = {"pre": (universe.PRE_MEMBERS_CSV, next60.LISTS["pre"], universe.PRE_END), "f12": (universe.MEMBERS_CSV, next60.LISTS["f12"], folds.bounds("F2")[1]),
        "f34": (universe.F34_MEMBERS_CSV, next60.LISTS["f34"], folds.bounds("F4")[1]), "f5": (universe.F5_COINS_CSV, next60.LISTS["f5"], folds.bounds("F5")[1])}


def spans() -> pd.DataFrame:
    """Per (segment, list, symbol): the first block and the instant the list's last block of the name ends (never past the segment's end)."""
    out = []
    for seg, (mem, nxt, end) in SEGS.items():
        for kind, p in (("members", mem), ("next60", nxt)):
            m = pd.read_csv(p)
            a = pd.to_datetime(m["block"], utc=True)
            g = pd.DataFrame({"symbol": m["symbol"].astype(str), "a": a}).groupby("symbol")["a"].agg(["min", "max"])
            out.append(pd.DataFrame({"seg": seg, "list": kind, "symbol": g.index, "a": g["min"].to_numpy(), "b": (g["max"] + BLOCK).clip(upper=end).to_numpy()}))
    R = pd.concat(out, ignore_index=True)
    R["a"], R["b"] = pd.to_datetime(R["a"], utc=True), pd.to_datetime(R["b"], utc=True)
    return R


def need(R: pd.DataFrame | None = None) -> dict[str, list[str]]:
    """{name: the 5m months of [first block − 365 d, the list's end) over every list the name is in}, none after LAST_MONTH."""
    R = spans() if R is None else R
    out: dict[str, set] = {}
    for r in R.itertuples(index=False):
        out.setdefault(r.symbol, set()).update(m for m in archive.months_between((r.a - YEAR).date(), (r.b - pd.Timedelta(seconds=1)).date()) if m <= LAST_MONTH)
    return {s: sorted(v) for s, v in sorted(out.items())}


def _zip(sym: str, month: str) -> Path | None:
    """The month's 5m zip: the main root's (the slice's own file) if it is there and ok, else this line's."""
    for root in (archive.ROOT, ROOT2):
        f = root / "klines" / sym / f"{sym}-5m-{month}.zip"
        if f.exists() and f.with_suffix(".zip.ok").exists():
            return f
    return None


def _write(name: str, rep: dict) -> dict:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{name}.json").write_text(json.dumps(rep, indent=1, default=str))
    return rep


def first_bars(names: list[str]) -> pd.DataFrame:
    """The open time of each name's first 1d kline among the zips on disk (the screens' own files) — no network."""
    def one(sym: str) -> dict:
        fs = sorted((archive.ROOT / "klines" / sym).glob(f"{sym}-1d-*.zip"))
        for f in fs:                                          # the first month with a bar
            if not f.with_suffix(".zip.ok").exists():
                continue
            with zipfile.ZipFile(f) as z:
                df = pd.read_csv(io.BytesIO(z.read(z.namelist()[0])), header=None, dtype=str, usecols=[0])
            t = df[0][df[0].str.isdigit()].astype("int64")
            if len(t):
                return {"symbol": sym, "first_bar": pd.Timestamp(int(t.min()), unit="ms", tz="UTC"), "first_1d_zip": f.name, "zips_1d": len(fs)}
        return {"symbol": sym, "first_bar": pd.NaT, "first_1d_zip": "", "zips_1d": len(fs)}
    with ThreadPoolExecutor(max_workers=8) as ex:
        return pd.DataFrame(list(ex.map(one, names)))


def plan() -> dict:
    """What the lists need against what is on disk — no network. A month before a name's first 1d bar is not counted as needed."""
    R, N = spans(), need()
    F = first_bars(list(N)).set_index("symbol")
    want = have = 0
    per = []
    for s, ms in N.items():
        fb = F.loc[s, "first_bar"]
        ms = [m for m in ms if pd.isna(fb) or m >= f"{fb:%Y-%m}"]
        h = sum(_zip(s, m) is not None for m in ms)
        want, have = want + len(ms), have + h
        per.append({"symbol": s, "first_bar": fb, "months_needed": len(ms), "on_disk": h})
    P = pd.DataFrame(per)
    OUT.mkdir(parents=True, exist_ok=True)
    P.to_csv(OUT / "plan_names.csv", index=False)
    rep = {"names": len(N), "names_by_list": {f"{a}/{b}": int(n) for (a, b), n in R.groupby(["seg", "list"]).size().items()}, "names_without_a_1d_zip": sorted(P[P["first_bar"].isna()]["symbol"]),
           "first_bar_at_the_screens_first_month": int((P["first_bar"] <= pd.Timestamp("2020-01-01", tz="UTC")).sum()),
           "month_files_needed": int(want), "on_disk": int(have), "to_fetch_at_most": int(want - have), "names_with_all_on_disk": int((P["months_needed"] == P["on_disk"]).sum())}
    print(json.dumps(rep, indent=1, default=str), flush=True)
    return _write("plan", rep)


def fetch() -> dict:
    """The months not on disk, into ROOT2. A month the archive does not hold is counted `missing` (a name younger than its year)."""
    N = need()
    F = first_bars(list(N)).set_index("symbol")
    rep = {"names": len(N), "fetch": {}}
    for i, (s, ms) in enumerate(N.items()):
        fb = F.loc[s, "first_bar"]
        todo = [m for m in ms if (pd.isna(fb) or m >= f"{fb:%Y-%m}") and _zip(s, m) is None]
        if todo:
            rep["fetch"][s] = archive.fetch_monthly("klines", s, sub="5m", months=todo, root=ROOT2)
        if i % 50 == 0:
            print(f"  {i}/{len(N)} {s}", flush=True)
    rep["totals"] = {k: int(sum(v[k] for v in rep["fetch"].values())) for k in ("ok", "skip", "bad", "err", "missing")}
    rep["pass"] = rep["totals"]["bad"] == 0 and rep["totals"]["err"] == 0
    print(json.dumps(rep["totals"]), flush=True)
    return _write("fetch", rep)


def day_max(files: list[Path]) -> pd.DataFrame:
    """(day, max_close, bars) from 5m kline zips: a bar belongs to the UTC day its close time (open + 5 min) falls in; a bar in two files once."""
    parts = []
    for f in files:
        with zipfile.ZipFile(f) as z:
            df = pd.read_csv(io.BytesIO(z.read(z.namelist()[0])), header=None, dtype=str, usecols=[0, 4])
        df = df[df[0].str.isdigit()]
        parts.append(pd.DataFrame({"t": pd.to_datetime(df[0].astype("int64"), unit="ms", utc=True) + BAR, "close": df[4].astype(float)}))
    if not parts:
        return pd.DataFrame(columns=["day", "max_close", "bars"])
    d = pd.concat(parts, ignore_index=True).drop_duplicates("t", keep="last")
    d = d[d["close"] > 0]
    assert d["t"].max() < CUT, f"a bar at or after {CUT}"
    g = d.groupby(d["t"].dt.floor("D"))["close"].agg(["max", "size"]).reset_index()
    g.columns = ["day", "max_close", "bars"]
    return g


def table() -> dict:
    """The daily-maximum table from the zips of both roots, and the first bars; md5 of each in the report."""
    import hashlib
    N = need()
    F = first_bars(list(N))

    def one(s: str) -> pd.DataFrame:
        g = day_max([f for m in N[s] if (f := _zip(s, m)) is not None])
        g.insert(0, "symbol", s)
        return g
    with ThreadPoolExecutor(max_workers=8) as ex:
        T = pd.concat(list(ex.map(one, list(N))), ignore_index=True)
    assert T["day"].max() < CUT
    T = T.sort_values(["symbol", "day"]).reset_index(drop=True)
    T.to_parquet(TABLE, index=False)
    F.assign(first_bar=F["first_bar"].dt.strftime("%Y-%m-%d %H:%M:%S")).sort_values("symbol").to_csv(FIRST, index=False)
    R = spans()
    days = T.groupby("symbol")["day"].agg(["min", "max", "size"])
    fb = F.set_index("symbol")["first_bar"]
    cov = []
    for r in R.itertuples(index=False):                       # per list row: the share of the 364 days before the first block held (of the name's life then)
        lo = max(r.a - pd.Timedelta(days=364), fb.get(r.symbol, pd.NaT)) if pd.notna(fb.get(r.symbol, pd.NaT)) else r.a - pd.Timedelta(days=364)
        want = max(int((r.a.floor("D") - lo.ceil("D")).days), 0)
        t = T[(T["symbol"] == r.symbol)]["day"]
        got = int(((t >= lo.ceil("D")) & (t < r.a.floor("D"))).sum())
        cov.append({"seg": r.seg, "list": r.list, "symbol": r.symbol, "first_block": r.a.date(), "days_wanted": want, "days_held": got, "cover": got / want if want else np.nan})
    C = pd.DataFrame(cov)
    C.to_csv(OUT / "cover.csv", index=False)
    md5 = lambda p: hashlib.md5(Path(p).read_bytes()).hexdigest()         # noqa: E731
    rep = {"rows": int(len(T)), "names": int(T["symbol"].nunique()), "first_day": str(T["day"].min().date()), "last_day": str(T["day"].max().date()), "last_month_opened": LAST_MONTH,
           "names_without_a_row": sorted(set(N) - set(days.index)), "names_without_a_first_bar": sorted(F[F["first_bar"].isna()]["symbol"]),
           "cover_of_the_year_before_the_first_block": {f"{a}/{b}": {"rows": int(len(g)), "median": float(g["cover"].median()), "under_0.95": int((g["cover"] < 0.95).sum())}
                                                        for (a, b), g in C.groupby(["seg", "list"])},
           "table_md5": md5(TABLE), "first_bar_md5": md5(FIRST)}
    print(json.dumps(rep, indent=1, default=str), flush=True)
    return _write("table", rep)


def load() -> tuple[pd.DataFrame, pd.Series]:
    """(day × symbol: the day's highest 5m close; symbol → first bar) — the two tables as the builders take them."""
    T = pd.read_parquet(TABLE)
    D = T.pivot(index="day", columns="symbol", values="max_close")
    D.index = pd.DatetimeIndex(D.index).tz_convert("UTC") if pd.DatetimeIndex(D.index).tz is not None else pd.DatetimeIndex(D.index).tz_localize("UTC")
    F = pd.read_csv(FIRST)
    return D, pd.Series(pd.to_datetime(F["first_bar"], utc=True).to_numpy(), index=F["symbol"].astype(str)).dt.tz_localize("UTC")


def main(action: str) -> None:
    {"plan": plan, "fetch": fetch, "table": table}[action]()
