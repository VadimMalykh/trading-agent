"""Decision DB1 (2026-11-27), step (i): the THIRD SIXTY — ranks 121–180 of the screener's unchanged rule on the pre-history, F3+F4 and F5
(the lists `ft2/screen_third60_{pre,f34,f5}.csv`, F5's PERPETUAL rows `screen_third60_f5_coins.csv`) —
`ft2 third60data plan|klines|funding|metrics|mix|cover|costcount`.

Nothing here reads a label, a forecast or an IC, and the frozen model file is not loaded.

the count   `ranked` (the screener's rule to rank 180) and `same` (ranks 1–60 = the frozen member lists, ranks 61–120 = the frozen
            next-sixty lists with the same rank — the count's validity); `scripts/db_count.py` prints the count and writes the candidates.
the Data    `ft2/next60data.py`'s own functions pointed at the third lists (`pointed`): what a list row needs, the tables written a name
line        at a time, every old (symbol, stamp) row checked back against `data/<table>_before_db1.parquet`, the features-only cover
            (`allgbm.cover`, the list as the members → output/allgbm/cover_third60_<seg>/).
costcount   from the lists and the cost file alone: the name-days of each segment with a cost row, their shares by turnover tier
            (CX1's edges) and the tier's median taker leg at 10,000 — the third sixty beside the members and the next sixty.
"""
from __future__ import annotations

import contextlib
from pathlib import Path

import numpy as np
import pandas as pd

from . import cxcost, next60data as nd, universe

HERE = Path(__file__).parent
K = universe.SCREEN_K
BAND = (2 * K + 1, 3 * K)                                    # ranks 121 … 180
OUT = Path("output/third60data")
LISTS = {"pre": HERE / "screen_third60_pre.csv", "f34": HERE / "screen_third60_f34.csv", "f5": HERE / "screen_third60_f5.csv"}
F5_COINS_CSV = HERE / "screen_third60_f5_coins.csv"          # the F5 list's PERPETUAL rows — a filter of the frozen list, nothing chosen
LISTS_MD5 = {"screen_third60_pre.csv": "091794e18b6a12d832e5137b7555eec0", "screen_third60_f34.csv": "eae127c46e809ad9495037f581ca5afb",
             "screen_third60_f5.csv": "b90b898a57def572d87effb1bb6d6b53", "screen_third60_f5_coins.csv": "04343cb2e384ee4df33511ca6b51b81d"}   # frozen 2026-11-27 from scripts/db_count.py
TAG = "db1"
COVER = "cover_third60"
UNIVERSES = {"members": {"pre": universe.PRE_MEMBERS_CSV, "f34": universe.F34_MEMBERS_CSV, "f5": universe.F5_COINS_CSV},
             "next sixty": {"pre": nd.LISTS["pre"], "f34": nd.LISTS["f34"], "f5": nd.F5_COINS_CSV},
             "third sixty": {"pre": LISTS["pre"], "f34": LISTS["f34"], "f5": F5_COINS_CSV}}
N = 10_000


# ---- the count -----------------------------------------------------------------------------------------------------------------------
def ranked(d: pd.DataFrame, starts: list[pd.Timestamp], exclude: set[str], k: int = K) -> pd.DataFrame:
    """The screener's unchanged rule taken to rank 3k a block, with the rank (1 = the largest median daily quote volume)."""
    m = universe.characteristics(d, starts, exclude, 3 * k)
    m["rank"] = m.groupby("block")["liq_musd"].rank(ascending=False, method="first").astype(int)
    return m


def same(m: pd.DataFrame, lo: int, hi: int, frozen: Path | str, with_rank: bool) -> bool:
    """The ranks lo … hi of `m` are the frozen list's rows: the same (block, symbol) — and the same rank where the list carries one."""
    f = pd.read_csv(frozen)
    f["block"] = pd.to_datetime(f["block"], utc=True)
    cols = ["block", "symbol", "rank"] if with_rank else ["block", "symbol"]
    x = m[(m["rank"] >= lo) & (m["rank"] <= hi)]
    return bool(len(x) == len(f) and set(map(tuple, x[cols].to_numpy())) == set(map(tuple, f[cols].to_numpy())))


def band(m: pd.DataFrame, types: dict[str, str], k: int = K) -> pd.DataFrame:
    """The third sixty of `m` (rank > 2k) with the contract type; the block as a date string — the frozen list's columns."""
    x = m[m["rank"] > 2 * k].copy()
    x["type"] = x["symbol"].map(lambda s: types.get(s) or "UNKNOWN (not listed today)")
    return x.assign(block=x["block"].dt.strftime("%Y-%m-%d")).reset_index(drop=True)


# ---- the Data line: next60data's functions on the third lists ------------------------------------------------------------------------
@contextlib.contextmanager
def pointed():
    """`next60data` pointed at the third lists, its own output folder, before-copy tag and cover name — and back."""
    conf = {"LISTS": LISTS, "F5_COINS_CSV": F5_COINS_CSV, "OUT": OUT, "TAG": TAG, "COVER": COVER}
    old = {k: getattr(nd, k) for k in conf}
    for k, v in conf.items():
        setattr(nd, k, v)
    try:
        yield nd
    finally:
        for k, v in old.items():
            setattr(nd, k, v)


def names() -> list[str]:
    with pointed():
        return nd.names()


# ---- the cost rows -------------------------------------------------------------------------------------------------------------------
def list_rows(path: Path | str, seg: str) -> pd.DataFrame:
    """A list's rows as (seg, symbol, a, b): the block [a, a + 30 days) cut at the segment's end."""
    m = pd.read_csv(path)
    a = pd.to_datetime(m["block"], utc=True)
    R = pd.DataFrame({"seg": seg, "symbol": m["symbol"].astype(str).to_numpy(), "a": a.to_numpy(), "b": np.minimum(a + nd.BLOCK, nd.ENDS[seg]).to_numpy()})
    R["a"], R["b"] = pd.to_datetime(R["a"], utc=True), pd.to_datetime(R["b"], utc=True)
    return R


def name_days(R: pd.DataFrame) -> pd.DataFrame:
    """One row a (seg, symbol, day) of the list rows' blocks."""
    parts = [pd.DataFrame({"seg": r.seg, "symbol": r.symbol, "day": pd.date_range(pd.Timestamp(r.a).floor("D"), pd.Timestamp(r.b) - pd.Timedelta(seconds=1), freq="D")})
             for r in R.itertuples(index=False)]
    D = pd.concat(parts, ignore_index=True)
    D["day"] = pd.DatetimeIndex(pd.to_datetime(D["day"], utc=True)).as_unit("ns")
    return D


def cost_tiers(R: pd.DataFrame, w: pd.DataFrame) -> pd.DataFrame:
    """Per segment: the name-days, those with a cost row, the names without any, the shares by turnover tier (of the priced name-days)
    and each tier's median taker leg at 10,000 (half the spread + the impact) — the cost file's own columns, no price, no label."""
    w = w[["symbol", "day", "dollar_vol", "spread_cal_bps", f"imp_{N}"]].assign(symbol=lambda x: x["symbol"].astype(str),
                                                                               day=lambda x: pd.DatetimeIndex(pd.to_datetime(x["day"], utc=True)).as_unit("ns"))
    D = name_days(R).merge(w.drop_duplicates(["symbol", "day"]), on=["symbol", "day"], how="left")
    D["leg"] = D["spread_cal_bps"] / 2 + D[f"imp_{N}"]
    D["tier"] = pd.cut(D["dollar_vol"], cxcost.TIER_EDGES, labels=cxcost.TIER_LABELS, right=False)
    rows = []
    for seg, g in D.groupby("seg", sort=False):
        has = g["dollar_vol"].notna()
        priced = set(g.loc[has, "symbol"])
        row = {"seg": seg, "names": g["symbol"].nunique(), "name_days": len(g), "with_cost_row": int(has.sum()), "share_priced": float(has.mean()),
               "names_without_any": len(set(g["symbol"]) - priced), "turnover_p50_musd": float(g["dollar_vol"].median() / 1e6), "leg_p50": float(g["leg"].median())}
        for t in cxcost.TIER_LABELS:
            x = g[g["tier"] == t]
            row[f"share_{t}"] = len(x) / max(int(has.sum()), 1)
            row[f"leg_{t}"] = float(x["leg"].median()) if len(x) else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def costcount(wide: Path | str = "data/cost_daily_wide.parquet") -> pd.DataFrame:
    w = pd.read_parquet(wide, columns=["symbol", "day", "dollar_vol", "spread_cal_bps", f"imp_{N}"])
    T = pd.concat([cost_tiers(pd.concat([list_rows(p, seg) for seg, p in lists.items()], ignore_index=True), w).assign(universe=u) for u, lists in UNIVERSES.items()], ignore_index=True)
    T = T[["universe", *[c for c in T.columns if c != "universe"]]]
    OUT.mkdir(parents=True, exist_ok=True)
    T.to_csv(OUT / "costcount.csv", index=False, float_format="%.4f")
    text = "\n".join(["# Decision DB1 — the cost rows of the third sixty (ranks 121–180) beside the members' and the next sixty's\n",
                      f"generated {pd.Timestamp.now('UTC'):%Y-%m-%d %H:%M} UTC · `{wide}` · the lists and the cost file alone: no price, no label. A name-day is a day of a list row's "
                      f"block; the tier is the cost row's daily turnover; the leg is half the spread + the impact at {N:,} USDT, bps (the fee is not in it).\n",
                      T.round(3).to_markdown(index=False), "\n"])
    (OUT / "costcount.md").write_text(text)
    print(text, flush=True)
    return T


def main(action: str, seg: str | None = None) -> None:
    if action == "costcount":
        costcount()
        return
    with pointed():
        nd.main(action, seg)
