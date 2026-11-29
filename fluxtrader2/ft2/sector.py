"""Decision DE2 (docs/PLAN.md P8, 2026-11-28): the SECTOR MAP — one frozen label a coin, built LABEL-FREE.

No price, no return, no bar is opened here. The universe is the twelve and every symbol of a frozen screener list (`ft2/screen_*.csv`); a symbol's base
(`coinbase.base`) is resolved to a CoinGecko coin by its ticker, the largest by market-cap rank winning a shared ticker; the coin's
CATEGORY names (CoinGecko's keyless `/coins/{id}`) are mapped to one of ten sectors by the rule below — written into PLAN before the
fetch: the first sector, in `RULE`'s order, one of whose patterns matches any category name; no match → "other".

Said before it is built: the categories are TODAY's, assigned in hindsight ("AI" on a 2023 coin is a 2024 label), and a ticker's largest
coin today may not be the coin Binance listed. The file carries its fetch date and is a static label — never an event, never a signal
by itself. `ft2 sector fetch` (the work VM; resumable) saves the raw answers; `ft2 sector build` applies the rule to them. The same
answers hold today's circulating / total / max supply — kept for decision DE1's audit as a snapshot, not a history."""
from __future__ import annotations

import json
import re
import time
from pathlib import Path

import pandas as pd

from . import coinbase as cb

OUT = Path("output/sector")
RAW = Path("data/raw/external/coingecko_coin")
LISTS = "ft2/screen_*.csv"
CG_COIN = "https://api.coingecko.com/api/v3/coins/{id}?localization=false&tickers=false&market_data=true&community_data=false&developer_data=false&sparkline=false"
PAUSE = 13.0                 # keyless: throttled above about five requests a minute (the DE1 probe of 2026-11-28: 429 at one request a 7 s)
UNRANKED = 10**6
# The rule, in order (PLAN P8 decision DE, "DE2's RULE", written before the fetch). Patterns are matched case-insensitively against
# each category NAME. Ecosystem / portfolio / index tags ("Solana Ecosystem", "Binance Launchpool", …) match nothing.
# AMENDED ONCE, 2026-11-29, on the category NAMES alone (the two tables of `sector_map.md` after the fetch: the names no pattern matched and the
# resolved coins left in "other" — no price, no return): the patterns after each "# +" were added; none was moved or removed. Ecosystem, portfolio,
# index, launchpad and tokenized-asset tags still match nothing. Nothing after this (PLAN P8, "DE2's RULE").
RULE: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("meme", (r"\bmeme",
              r"themed\b", r"musk-inspired", r"brc-20", r"inscriptions", r"the boy.s club")),                                              # +
    ("ai", (r"artificial intelligence", r"\bai\b",
            r"\bdefai\b", r"robotics")),                                                                                                 # +
    ("gaming", (r"\bgam(e|ing)", r"gamefi", r"metaverse", r"play to earn", r"\bnft",
                r"\brpg\b", r"\bmmo\b", r"fan token", r"\bsports\b", r"entertainment", r"gambl", r"collectibles", r"move to earn", r"quest-to-earn", r"guild",
                r"breeding", r"\bmusic\b")),                                                                                             # +
    ("exchange", (r"(?<!de)centralized exchange", r"exchange-based", r"\bcex\b")),
    ("l2", (r"layer 2", r"\bl2\b", r"rollup", r"sidechain",
            r"layer 3", r"\bl3\b")),                                                                                                     # +
    ("defi", (r"decentralized finance", r"\bdefi\b", r"decentralized exchange", r"\bdex\b", r"lending", r"derivatives", r"perpetuals", r"yield", r"liquid staking", r"restaking",
              r"real world assets", r"\brwa\b", r"automated market maker", r"\bamm\b", r"stablecoin protocol", r"synthetic",
              r"btcfi", r"lsdfi", r"lrtfi", r"prediction market", r"stablecoin", r"fixed interest", r"insurance", r"seigniorage", r"trading bots")),   # +
    ("infra", (r"oracle", r"infrastructure", r"storage", r"depin", r"interoperability", r"data availability", r"cross-chain", r"bridge", r"wallet", r"identity", r"\bzero knowledge", r"analytics",
               r"identifier", r"cybersecurity", r"internet of things", r"big data", r"abstraction", r"\bintent", r"modular blockchain", r"\bmev\b", r"name service",
               r"software as a service", r"appchain")),                                                                                  # +
    ("l1", (r"layer 1", r"\bl1\b", r"smart contract platform", r"layer 0",
            r"proof of stake", r"\bpos\b", r"directed acyclic graph", r"parallelized evm")),                                             # +
    ("payment", (r"payment", r"privacy", r"store of value", r"proof of work", r"\bpow\b", r"bitcoin fork", r"remittance",
                 r"neobank", r"masternodes")),                                                                                           # +
)
SECTORS = (*[k for k, _ in RULE], "other")


def sector_of(categories) -> tuple[str, str]:
    """(sector, the category name that decided it) — the first sector in RULE's order with a pattern in any category name."""
    names = [c for c in (categories or []) if isinstance(c, str) and c.strip()]
    for sector, pats in RULE:
        for c in names:
            if any(re.search(p, c, flags=re.I) for p in pats):
                return sector, c
    return "other", ""


def universe() -> pd.DataFrame:
    """One row a base: the twelve and every symbol of every frozen screener list."""
    from .wiki import TWELVE
    rows: dict[str, set] = {}
    for s in TWELVE:
        rows.setdefault(cb.base(s), set()).add(s)
    for p in sorted(Path().glob(LISTS)):
        for s in pd.read_csv(p, usecols=["symbol"])["symbol"].astype(str).unique():
            rows.setdefault(cb.base(s), set()).add(s)
    return pd.DataFrame([{"base": b, "symbols": " ".join(sorted(v))} for b, v in sorted(rows.items())])


def resolve(bases, lst: list[dict], ranked: list[dict]) -> pd.DataFrame:
    """base → the CoinGecko coin with that ticker and the best market-cap rank (`candidates` = how many coins share the ticker;
    `rank` = 10**6 when none of them is ranked — the first by id then, flagged by the rank)."""
    rank = {c["id"]: int(c.get("market_cap_rank") or UNRANKED) for c in ranked if isinstance(c, dict) and "id" in c}
    by: dict[str, list] = {}
    for c in lst:
        if isinstance(c, dict) and isinstance(c.get("symbol"), str):
            by.setdefault(c["symbol"].upper(), []).append((rank.get(c["id"], UNRANKED), c["id"], c.get("name", "")))
    rows = []
    for b in bases:
        cand = sorted(by.get(b.upper(), []))
        rows.append({"base": b, "gecko_id": cand[0][1] if cand else None, "name": cand[0][2] if cand else None, "rank": cand[0][0] if cand else None, "candidates": len(cand)})
    return pd.DataFrame(rows)


def table(res: pd.DataFrame, coins: dict[str, dict], fetched: str) -> pd.DataFrame:
    """The map: one row a base — its coin, its sector, the deciding category, every category, today's supply fields."""
    rows = []
    for r in res.itertuples(index=False):
        c = coins.get(r.gecko_id) if r.gecko_id else None
        cats = [x for x in ((c or {}).get("categories") or []) if isinstance(x, str)]
        sec, why = sector_of(cats) if c else ("other", "")
        md = (c or {}).get("market_data") or {}
        usd = lambda k: (md.get(k) or {}).get("usd") if isinstance(md.get(k), dict) else None      # noqa: E731
        rows.append({"base": r.base, "gecko_id": r.gecko_id, "name": r.name, "rank": r.rank, "candidates": r.candidates, "resolved": c is not None, "sector": sec, "by": why,
                     "categories": " | ".join(cats), "circulating_supply": md.get("circulating_supply"), "total_supply": md.get("total_supply"), "max_supply": md.get("max_supply"),
                     "market_cap_usd": usd("market_cap"), "fdv_usd": usd("fully_diluted_valuation"), "fetched": fetched})
    return pd.DataFrame(rows)


def fetch() -> None:
    from . import wiki
    today = pd.Timestamp.now("UTC")
    RAW.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    lp, mp = RAW / "_list.json", RAW / "_markets.json"
    if not lp.exists():
        lp.write_text(json.dumps({"fetched": f"{today:%Y-%m-%d}", "data": wiki._get(wiki.CG_LIST) or []}))
    if not mp.exists():
        ranked = []
        for p in range(1, wiki.CG_PAGES + 1):
            time.sleep(PAUSE)
            page = wiki._get(wiki.CG_MARKETS.format(p=p)) or []
            ranked.extend(page)
            if len(page) < 250:
                break
        mp.write_text(json.dumps({"fetched": f"{today:%Y-%m-%d}", "data": ranked}))
    res = resolve(universe()["base"], json.loads(lp.read_text())["data"], json.loads(mp.read_text())["data"])
    ids, failed = [i for i in res["gecko_id"].dropna().unique()], []
    for n, i in enumerate(ids):
        f = RAW / f"{i}.json"
        if f.exists():
            continue
        time.sleep(PAUSE)
        try:
            c = wiki._get(CG_COIN.format(id=i))
        except RuntimeError as e:
            failed.append(i)
            print(f"{n + 1}/{len(ids)} {i}: FAILED {e}", flush=True)
            continue
        f.write_text(json.dumps({"fetched": f"{pd.Timestamp.now('UTC'):%Y-%m-%d}", "data": c}))
        if (n + 1) % 25 == 0:
            print(f"{pd.Timestamp.now('UTC'):%H:%M:%S} {n + 1}/{len(ids)}", flush=True)
    print(f"fetched: {len(ids) - len(failed)} of {len(ids)} coins; failed {failed}", flush=True)
    build()


def build() -> pd.DataFrame:
    lst, ranked = json.loads((RAW / "_list.json").read_text()), json.loads((RAW / "_markets.json").read_text())
    U = universe()
    res = resolve(U["base"], lst["data"], ranked["data"])
    coins = {}
    for i in res["gecko_id"].dropna().unique():
        f = RAW / f"{i}.json"
        if f.exists():
            d = json.loads(f.read_text())["data"]
            if isinstance(d, dict):
                coins[i] = d
    T = table(res, coins, lst["fetched"]).merge(U, on="base", how="left")
    OUT.mkdir(parents=True, exist_ok=True)
    T.to_csv(OUT / "sector_map_full.csv", index=False)
    T[["base", "symbols", "gecko_id", "name", "rank", "candidates", "resolved", "sector", "by", "fetched"]].to_csv(OUT / "sector_map.csv", index=False)
    cats = pd.Series([c for s in T["categories"] for c in s.split(" | ") if c]).value_counts().rename_axis("category").reset_index(name="coins")
    cats["sector"] = [sector_of([c])[0] for c in cats["category"]]
    cats.to_csv(OUT / "categories.csv", index=False)
    by = T.groupby("sector").size().reindex(SECTORS, fill_value=0)
    text = "\n".join(["# Decision DE2 — the sector map (label-free: no price, no return)\n",
                      f"generated {pd.Timestamp.now('UTC'):%Y-%m-%d %H:%M} UTC · the categories fetched {lst['fetched']} · {len(T)} bases, {int(T['resolved'].sum())} with a CoinGecko coin, "
                      f"{int((T['rank'] >= UNRANKED).sum())} of them unranked, {int((T['candidates'] > 1).sum())} with a shared ticker; {int(((T['sector'] == 'other') & T['resolved']).sum())} resolved coins in no sector\n",
                      by.rename("bases").to_frame().T.to_markdown(index=False), "\n", "## The categories no pattern matches (the 40 most frequent)\n",
                      cats[cats["sector"] == "other"].head(40).to_markdown(index=False), "\n", "## Resolved coins left in 'other'\n",
                      T.loc[(T["sector"] == "other") & T["resolved"], ["base", "name", "rank", "categories"]].to_markdown(index=False), "\n", "## Bases with no CoinGecko coin, or an unranked one\n",
                      T.loc[~T["resolved"] | (T["rank"] >= UNRANKED), ["base", "symbols", "gecko_id", "name", "candidates"]].to_markdown(index=False)])
    (OUT / "sector_map.md").write_text(text + "\n")
    print(text[:3000], flush=True)
    return T


def main(action: str) -> None:
    {"fetch": fetch, "build": build}[action]()
