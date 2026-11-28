"""Decision DF1 (PLAN P8, 2026-11-28): a coin's size and float — recorded forward, and the one free year behind.

DE1's audit: no documented free source serves circulating supply or market cap before the last 365 days. So
  live  the files `scripts/supply_live.py` records every day on the serve host (two sources, as answered) → one table, each row stamped
        with its file's fetch minute: the point-in-time series, the only one a study may use as a known-at input;
  year  CoinPaprika's free daily history (the last 365 days of price, volume, market cap) of every base of every frozen list, fetched
        ONCE → the supply implied by market_cap / price. NOT point-in-time: it is what the source says TODAY about those days; the
        recorder's overlap with a later re-fetch is the check of how much it is rewritten.
Label-free: no return is computed, nothing is joined to the backtester. `python -m ft2 supply year|live`."""
from __future__ import annotations

import gzip
import json
import time
from pathlib import Path

import pandas as pd

OUT = Path("output/supply")
RAW_YEAR = Path("data/raw/external/coinpaprika_hist")
RAW_LIVE = Path("data/raw/external/supply_live")
CP_COINS = "https://api.coinpaprika.com/v1/coins"
CP_HIST = "https://api.coinpaprika.com/v1/tickers/{id}/historical?start={start}&interval=1d&limit=5000"
DAYS = 364                    # the free plan refuses a start more than 365 days back, to the second
PAUSE = 66.0                  # the free plan: 60 requests an HOUR (its 402 says so; met at request 80 on 2026-11-28) — 54 an hour leaves room for the recorder
WAIT_402 = 900.0              # the hourly limit met anyway: wait and ask again, the coin is not skipped
UNRANKED = 10 ** 6


def resolve(bases, coins: list[dict]) -> pd.DataFrame:
    """One CoinPaprika coin a base: the best rank among the coins with that ticker (rank 0 = unranked: taken only if no ranked coin has it)."""
    by: dict[str, list[dict]] = {}
    for c in coins:
        by.setdefault(str(c.get("symbol", "")).upper(), []).append(c)
    rows = []
    for b in bases:
        cand = sorted(by.get(str(b).upper(), []), key=lambda c: (int(c.get("rank") or 0) or UNRANKED, str(c.get("id"))))
        top = cand[0] if cand else {}
        rows.append({"base": b, "cp_id": top.get("id"), "name": top.get("name"), "rank": (int(top.get("rank") or 0) or UNRANKED) if cand else None,
                     "candidates": len(cand), "resolved": bool(cand)})
    return pd.DataFrame(rows)


def year_table(res: pd.DataFrame, hist: dict[str, list[dict]]) -> pd.DataFrame:
    """One row a base a day: price, 24 h volume, market cap as the source says today, and the circulating supply they imply."""
    rows = []
    for r in res[res["resolved"]].itertuples():
        for q in hist.get(r.cp_id) or []:
            rows.append({"base": r.base, "cp_id": r.cp_id, "day": q.get("timestamp"), "price": q.get("price"), "volume_24h": q.get("volume_24h"), "market_cap": q.get("market_cap")})
    T = pd.DataFrame(rows, columns=["base", "cp_id", "day", "price", "volume_24h", "market_cap"])
    T["day"] = pd.to_datetime(T["day"], utc=True).dt.floor("D")
    for c in ("price", "volume_24h", "market_cap"):
        T[c] = pd.to_numeric(T[c], errors="coerce")
    ok = (T["price"] > 0) & (T["market_cap"] > 0)
    T["circ_implied"] = (T["market_cap"] / T["price"]).where(ok)
    return T.drop_duplicates(["base", "day"]).sort_values(["base", "day"]).reset_index(drop=True)


def year() -> pd.DataFrame:
    from . import sector, wiki
    RAW_YEAR.mkdir(parents=True, exist_ok=True)
    today = pd.Timestamp.now("UTC")
    cp = RAW_YEAR / "_coins.json"
    if not cp.exists():
        cp.write_text(json.dumps({"fetched": f"{today:%Y-%m-%d %H:%M}", "data": wiki._get(CP_COINS) or []}))
    meta = json.loads(cp.read_text())
    res = resolve(sector.universe()["base"], meta["data"])
    start = f"{pd.Timestamp(meta['fetched'], tz='UTC') - pd.Timedelta(days=DAYS):%Y-%m-%d}"
    ids, failed = list(res["cp_id"].dropna().unique()), []
    for n, i in enumerate(ids):
        f = RAW_YEAR / f"{i}.json"
        if f.exists():
            continue
        time.sleep(PAUSE)
        d, err = None, None
        for _ in range(8):
            try:
                start = f"{pd.Timestamp.now('UTC') - pd.Timedelta(days=DAYS):%Y-%m-%d}"      # the limit slides with the clock: a fetch that crosses midnight asks one day later
                d, err = wiki._get(CP_HIST.format(id=i, start=start), retries=2), None
                break
            except RuntimeError as e:
                err = e
                if "402" not in str(e):
                    break
                time.sleep(WAIT_402)
        if err is not None:
            failed.append(i)
            print(f"{n + 1}/{len(ids)} {i}: FAILED {err}", flush=True)
            continue
        f.write_text(json.dumps({"fetched": f"{pd.Timestamp.now('UTC'):%Y-%m-%d %H:%M}", "start": start, "data": d or []}))
        if (n + 1) % 50 == 0:
            print(f"{pd.Timestamp.now('UTC'):%H:%M:%S} {n + 1}/{len(ids)}", flush=True)
    hist = {i: json.loads((RAW_YEAR / f"{i}.json").read_text())["data"] for i in ids if (RAW_YEAR / f"{i}.json").exists()}
    T = year_table(res, hist)
    OUT.mkdir(parents=True, exist_ok=True)
    T.to_parquet(OUT / "year.parquet", index=False)
    res.to_csv(OUT / "year_coins.csv", index=False)
    per = T.groupby("base").agg(days=("day", "size"), first=("day", "min"), last=("day", "max"), with_supply=("circ_implied", "count"))
    full = int((per["with_supply"] >= DAYS - 5).sum())
    text = "\n".join(["# Decision DF1 — the free year of market cap (label-free; NOT point-in-time: the source's answer of the fetch day)\n",
                      f"fetched {meta['fetched']} UTC from {start} · {len(res)} bases, {int(res['resolved'].sum())} with a CoinPaprika coin "
                      f"({int((res['rank'] >= UNRANKED).sum())} unranked, {int((res['candidates'] > 1).sum())} with a shared ticker), {len(per)} with any history, "
                      f"{int((per['with_supply'] > 0).sum())} with an implied supply on some day, {full} on at least {DAYS - 5} days; failed requests: {failed}\n",
                      "## Bases with no coin or no history\n", res.loc[~res["base"].isin(per.index), ["base", "cp_id", "name", "rank", "candidates"]].to_markdown(index=False), "\n",
                      "## Bases with a history but no market cap on any day\n", per[per["with_supply"] == 0].reset_index()[["base", "days", "first", "last"]].to_markdown(index=False)])
    (OUT / "year.md").write_text(text + "\n")
    print(text[:2500], flush=True)
    return T


def _f(x):
    return pd.to_numeric(x, errors="coerce")


def live_table(folder: Path | None = None) -> pd.DataFrame:
    """Every recorded file → one row a coin a source a fetch; `known_at` is the file's own minute (the run's start)."""
    rows = []
    for p in sorted((folder or RAW_LIVE).glob("*.jsonl.gz")):
        src, stamp = p.name.split(".")[0].rsplit("_", 1)
        at = pd.Timestamp(stamp.rstrip("Z"), tz="UTC")
        with gzip.open(p, "rt") as g:
            for line in g:
                for c in json.loads(line) if line.strip() else []:
                    q = (c.get("quotes") or {}).get("USD") or {}
                    if src == "coinpaprika":
                        price, cap = q.get("price"), q.get("market_cap")
                        rows.append({"known_at": at, "source": src, "id": c.get("id"), "symbol": str(c.get("symbol", "")).upper(), "rank": c.get("rank"), "price": price, "market_cap": cap,
                                     "circulating": c.get("circulating_supply") or (cap / price if price and cap else None), "total": c.get("total_supply"), "max": c.get("max_supply"), "fdv": None})
                    else:
                        rows.append({"known_at": at, "source": src, "id": c.get("id"), "symbol": str(c.get("symbol", "")).upper(), "rank": c.get("market_cap_rank"), "price": c.get("current_price"),
                                     "market_cap": c.get("market_cap"), "circulating": c.get("circulating_supply"), "total": c.get("total_supply"), "max": c.get("max_supply"), "fdv": c.get("fully_diluted_valuation")})
    T = pd.DataFrame(rows, columns=["known_at", "source", "id", "symbol", "rank", "price", "market_cap", "circulating", "total", "max", "fdv"])
    for c in ("rank", "price", "market_cap", "circulating", "total", "max", "fdv"):
        T[c] = _f(T[c])
    return T


def live() -> pd.DataFrame:
    T = live_table()
    OUT.mkdir(parents=True, exist_ok=True)
    T.to_parquet(OUT / "live.parquet", index=False)
    print(T.groupby(["source", "known_at"]).agg(coins=("id", "size"), with_supply=("circulating", "count")).tail(10).to_string(), flush=True)
    return T


def main(action: str) -> None:
    {"year": year, "live": live}[action]()
