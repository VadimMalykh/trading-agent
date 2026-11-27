"""Decision DB1's count (2026-11-27): the THIRD SIXTY — ranks 121–180 of the screener's unchanged rule, per block of the pre-history,
F3+F4 and F5 (`scripts/cw_count.py`'s code one rank band further; F1+F2, the model's own fit months, are not counted).

Validity, both or the count is VOID (exit 2, nothing written): ranks 1–60 are the frozen member lists row for row; ranks 61–120 are the
frozen next-sixty lists row for row with the same rank. Counted: rows and names a segment, the blocks holding 60 / fewer / fewer than
ten (R99's rule sells a tenth of at least ten names), the tier's turnover against the members' and the next sixty's, the names never
on an earlier list, F5's contract types, and which names already have 5m candles, `metrics`, funding and cost rows on this VM.

Daily bars before each block start only (the screener's own inputs). No 5m bar, no label, no forecast, no price after a block start.

    cd ~/fluxtrader2 && source ~/ft2-venv/bin/activate && PYTHONPATH=. python scripts/db_count.py
→ output/db_count/count.md, third60_<segment>.csv, third60_F5_coins.csv (candidates; nothing is frozen by this script)
"""
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import cw_count as cw  # noqa: E402

from ft2 import archive, next60data as nd, third60data as t6, universe  # noqa: E402
from ft2.__main__ import PAIRS  # noqa: E402
from ft2.backtest import REFIT_DAYS  # noqa: E402

OUT = Path("output/db_count")
K = t6.K
SEGMENTS = {"PRE": (None, universe.PRE_MEMBERS_CSV, nd.LISTS["pre"]), "F3+F4": (("F3", "F4"), universe.F34_MEMBERS_CSV, nd.LISTS["f34"]),
            "F5": (("F5",), universe.F5_MEMBERS_CSV, nd.LISTS["f5"])}


def _i(v):
    return int(v) if pd.notna(v) else None


def main():
    all_starts = {seg: cw.starts_of(fn) for seg, (fn, _, _) in SEGMENTS.items()}
    last = max(max(v) for v in all_starts.values())
    months = archive.months_between(universe.SCREEN_FROM, (last - pd.Timedelta(days=1)).date())
    syms = universe.candidates()
    print(f"{len(syms)} USDT perpetuals listed by the archive; 1d klines {months[0]} .. {months[-1]}", flush=True)
    with ThreadPoolExecutor(max_workers=8) as ex:
        d = pd.concat(list(ex.map(lambda s: universe._daily_1d(s, months), syms)), ignore_index=True)
    M = {seg: t6.ranked(d, all_starts[seg], set(PAIRS)) for seg in SEGMENTS}
    valid = {seg: {"ranks 1-60 = the frozen members": t6.same(M[seg], 1, K, mem, False), "ranks 61-120 = the frozen next sixty": t6.same(M[seg], K + 1, 2 * K, nxt, True)}
             for seg, (_, mem, nxt) in SEGMENTS.items()}
    print(json.dumps(valid, indent=1), flush=True)
    if not all(v for x in valid.values() for v in x.values()):
        print("db_count: the rule's ranks 1–120 are NOT the frozen lists — VOID, nothing written", flush=True)
        raise SystemExit(2)

    OUT.mkdir(parents=True, exist_ok=True)
    have = {k: cw.symbols_in(k) for k in ("candles_5m_archive", "candles_5m", "metrics", "funding_archive", "cost_daily_wide")}
    have["candles"] = have.pop("candles_5m_archive") | have.pop("candles_5m")
    listed = {seg: set(pd.read_csv(mem)["symbol"]) | set(pd.read_csv(nxt)["symbol"]) for seg, (_, mem, nxt) in SEGMENTS.items()}
    ever = set().union(*listed.values(), set(pd.read_csv(universe.MEMBERS_CSV)["symbol"]), set(pd.read_csv(nd.LISTS["f12"])["symbol"]))
    f5_types = pd.read_csv(universe.F5_TYPES_CSV).set_index("symbol")["contract_type"].to_dict()
    types = {**cw.contract_types(), **f5_types}

    lines = ["# Decision DB1's count — the third sixty (ranks 121–180 by the screener's unchanged rule)\n",
             f"generated {pd.Timestamp.now('UTC'):%Y-%m-%d %H:%M} UTC · {len(syms)} candidates · daily bars before each block start only; no 5m bar, no label · "
             "validity: ranks 1–60 and 61–120 equal to the frozen lists on every segment\n"]
    rows, need, alln = [], {}, set()
    for seg in SEGMENTS:
        m = M[seg]
        third = t6.band(m, types)
        third.to_csv(OUT / f"third60_{seg.replace('+', '')}.csv", index=False, float_format="%.6g")
        coin = third[third["type"] == "PERPETUAL"] if seg == "F5" else third
        if seg == "F5":
            coin.reset_index(drop=True).to_csv(OUT / "third60_F5_coins.csv", index=False, float_format="%.6g")
        starts = pd.DatetimeIndex(all_starts[seg])
        blk = pd.to_datetime(third["block"], utc=True)
        n_all = blk.value_counts().reindex(starts, fill_value=0)
        n_coin = pd.to_datetime(coin["block"], utc=True).value_counts().reindex(starts, fill_value=0)
        g = third.assign(block=blk).groupby("block")
        per = g.agg(n=("symbol", "size"), liq_rank121=("liq_musd", "max"), liq_p50=("liq_musd", "median"), liq_rank180=("liq_musd", "min"), vol_p50=("vol_pct", "median"),
                    age_p50=("age_days", "median")).reindex(starts)
        per["n"] = n_all.to_numpy()
        per["coins"] = n_coin.to_numpy()
        ref = {}
        for tag, lo, hi in (("members", 1, K), ("next sixty", K + 1, 2 * K)):
            x = m[(m["rank"] >= lo) & (m["rank"] <= hi)].groupby("block").agg(liq=("liq_musd", "median"), vol=("vol_pct", "median"), age=("age_days", "median"))
            ref[tag] = x.median()
            per[f"{tag} liq_p50"] = x["liq"].reindex(starts).to_numpy()
        names = sorted(set(third["symbol"]))
        alln |= set(coin["symbol"])
        need[seg] = {k: sorted(set(coin["symbol"]) - v) for k, v in have.items()}
        full = per["n"] == K
        rows.append({"segment": seg, "blocks": len(starts), "rows": len(third), "blocks of 60": int(full.sum()), "blocks under 60": int((~full).sum()), "blocks under 10": int((per["n"] < 10).sum()),
                     "empty blocks": int((per["n"] == 0).sum()), "names": len(names), "never on an earlier list (any segment)": len(set(names) - ever),
                     "never on this segment's lists": len(set(names) - listed[seg]), "rows of names never on an earlier list": int((~third["symbol"].isin(ever)).sum()),
                     "liq p50 (M USDT)": round(per["liq_p50"].median(), 1), "liq of rank 121": round(per["liq_rank121"].median(), 1), "liq of rank 180 (full blocks)": round(per.loc[full, "liq_rank180"].median(), 1),
                     "next sixty's liq p50": round(ref["next sixty"]["liq"], 1), "members' liq p50": round(ref["members"]["liq"], 1), "vol p50 %": round(per["vol_p50"].median(), 2),
                     "next sixty's vol p50 %": round(ref["next sixty"]["vol"], 2), "members' vol p50 %": round(ref["members"]["vol"], 2), "age p50 d": _i(per["age_p50"].median()),
                     "next sixty's age p50 d": _i(ref["next sixty"]["age"]), "members' age p50 d": _i(ref["members"]["age"]),
                     "coin rows": len(coin), "coin names": coin["symbol"].nunique(), "coin blocks under 10": int((per["coins"] < 10).sum()), "min coin rows a block": int(per["coins"].min()),
                     "TRADIFI rows": int((third["type"] == "TRADIFI_PERPETUAL").sum()), "type unknown rows": int(third["type"].str.startswith("UNKNOWN").sum()),
                     "coin names without candles": len(need[seg]["candles"]), "without metrics": len(need[seg]["metrics"]), "without funding": len(need[seg]["funding_archive"]),
                     "without a cost row": len(need[seg]["cost_daily_wide"]), "upper bound of hourly coin cells": len(coin) * REFIT_DAYS * 24})
        lines += [f"\n## {seg} — per block\n", per.round(2).reset_index(names="block").assign(block=lambda x: x["block"].dt.date).to_markdown(index=False), "\n"]
    T = pd.DataFrame(rows).set_index("segment").T
    lines[2:2] = ["\n## The segments\n", T.to_markdown(), "\n"]
    lines += ["\n## What a Data line would fetch\n", f"{len(alln)} distinct coin names over the three segments; without 5m candles on this VM: {len(alln - have['candles'])}; "
              f"without metrics: {len(alln - have['metrics'])}; without funding rows: {len(alln - have['funding_archive'])}; without a cost row: {len(alln - have['cost_daily_wide'])}. "
              "(A name with rows may still lack the months a list row needs — the Data line's `plan` counts the files.)\n"]
    (OUT / "count.md").write_text("\n".join(lines))
    (OUT / "need.json").write_text(json.dumps(need, indent=1))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
