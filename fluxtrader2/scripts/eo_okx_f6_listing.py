# EO1 (PLAN P8, decision EO; Vadim's word "EO1", 2026-12-25): a LISTING of OKX's public archive for the weekends R124 already read on
# this exchange (2026-09-19 … 2026-12-19) — written BEFORE a registration on them is drafted, so that the draft's Cells line is counted
# against what the archive holds (the lesson of R126's SPCX stop).
#
# What it asks OKX for: file NAMES and SIZES (the history listing, module 4 = 400-level order books; HEAD requests on the funding files'
# static addresses — no body is downloaded) and today's instrument rows (status fields). What it never asks for: a bar, a trade, a book
# line, a funding rate, a mark or index price. It writes counts, names and sizes to output/eo_listing/ and prints them.
#
#   FT2_EO1_WORD=EO1 PYTHONPATH=. python scripts/eo_okx_f6_listing.py        (on the work VM: okx.com does not resolve from the laptop)
import json
import os
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

from ft2 import okxwk as o
from ft2 import tradfi as tf

START = tf.END                                            # 2026-09-15 00:00 UTC: the first closure at or after it is the weekend of 09-19
CUT = pd.Timestamp("2026-12-22", tz="UTC")                # R124's own cut: its last weekend is 2026-12-19
OUT = Path("output/eo_listing")
STATUS = ("instId", "state", "listTime", "expTime", "preMktSwTime", "contTdSwTime", "ctVal", "ctMult", "ctValCcy", "tickSz", "lotSz", "ruleType", "openType", "instFamily")


def head(url: str) -> tuple[int, int]:
    """(HTTP status, Content-Length) of a HEAD request — the file's body is not asked for."""
    for k in range(4):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=o.UA, method="HEAD"), timeout=30) as r:
                return r.status, int(r.headers.get("Content-Length") or 0)
        except urllib.error.HTTPError as e:
            if e.code in (403, 404):
                return e.code, 0
        except Exception:                                 # noqa: BLE001
            pass
        time.sleep(1.5 * (k + 1))
    return -1, 0


def listed(job):
    s, day = job
    name = f"{s}-L2orderbook-400lv-{day}.tar.gz"
    for k in range(3):
        try:
            time.sleep(0.25)
            d = o._api(f"/api/v5/public/market-data-history?module=4&instType=SWAP&instFamilyList={s[:-5]}&dateAggrType=daily"
                       f"&begin={o._ms(pd.Timestamp(day, tz='UTC'))}&end={o._ms(pd.Timestamp(day, tz='UTC'))}")
            got = [float(g.get("sizeMB") or 0) for x in d for det in x.get("details", []) for g in det.get("groupDetails", []) if g.get("filename") == name]
            return {"symbol": s, "day": str(day), "listed": bool(got), "size_mb": got[0] if got else None}
        except urllib.error.HTTPError as e:
            if e.code == 400:                             # the listing's answer for a range it holds nothing of (SPCX's May, 2026-12-25)
                return {"symbol": s, "day": str(day), "listed": False, "size_mb": None, "http": 400}
            err = f"HTTP {e.code}"
        except Exception as e:                            # noqa: BLE001
            err = repr(e)[:120]
    return {"symbol": s, "day": str(day), "listed": None, "error": err}


def main() -> None:
    if os.environ.get("FT2_EO1_WORD") != "EO1":
        sys.exit("EO1's listing touches OKX's file list for F6's past weekends: it runs on Vadim's word only (FT2_EO1_WORD=EO1)")
    nm = o.names()
    plan = tf.f6_plan(nm, start=START, end=CUT).sort_values(["saturday", "symbol"]).reset_index(drop=True)
    plan = o.not_premarket(plan)
    wk = plan.groupby("saturday").size()
    rows = []
    for r in plan.itertuples():
        for b, t in (("e", r.reopen - tf.LEAD), ("a", r.reopen + tf.EXIT_A)):
            a, z = t - pd.Timedelta(seconds=902), t + pd.Timedelta(seconds=o.STEP_S * (o.STATES - 1))
            assert a.date() == z.date() == t.date() and pd.Timestamp(t.date(), tz="UTC") + pd.Timedelta(days=1) <= CUT, f"{r.symbol} {t}: the bar's window leaves its day or the cut"
            rows.append({"symbol": r.symbol, "saturday": r.saturday, "bar": b, "t": t, "day": t.date()})
    bd = pd.DataFrame(rows)
    jobs = bd[["symbol", "day"]].drop_duplicates().sort_values(["day", "symbol"]).to_records(index=False).tolist()
    print(f"plan: {len(plan)} rows, {plan.symbol.nunique()} names, {len(wk)} weekends {wk.index.min()} … {wk.index.max()}; a weekend: {wk.tolist()}; holiday-joined: "
          f"{sorted(str(s) for s in plan[plan.holiday].saturday.unique())}; name-days {len(jobs)}; bar hours UTC {sorted(set(bd.t.dt.hour))}", flush=True)
    with ThreadPoolExecutor(4) as ex:
        res = list(ex.map(listed, jobs))
    L = pd.DataFrame(res)
    ok = L[L.listed == True]                              # noqa: E712
    miss, err = L[L.listed == False], L[L.listed.isna()]  # noqa: E712
    print(f"order-book files (400 levels): listed {len(ok)} of {len(L)}; NOT listed {len(miss)}; no answer {len(err)}; listed size {ok.size_mb.sum() / 1024:.1f} GB "
          f"(a file MB: min {ok.size_mb.min():.1f}, median {ok.size_mb.median():.1f}, max {ok.size_mb.max():.1f})", flush=True)
    for d_, what in ((miss, "NOT LISTED"), (err, "NO ANSWER")):
        if len(d_):
            print(f"  {what}:", d_[["symbol", "day"]].to_records(index=False).tolist(), flush=True)
    small = ok[ok.size_mb < 1.0]
    print(f"  listed files under 1 MB: {small[['symbol', 'day', 'size_mb']].to_records(index=False).tolist()}", flush=True)
    by_day = ok.groupby("day").size_mb.agg(["size", "sum"]).round(0)
    print("  a day: files, MB —", {k: [int(v["size"]), int(v["sum"])] for k, v in by_day.iterrows()}, flush=True)
    # the funding files: the names' monthly files of the months the holds fall in, and the all-names daily files of the last month
    months = ["2026-09", "2026-10", "2026-11", "2026-12"]
    fm = {m: {} for m in months}
    for m in months:
        for s in nm.symbol:
            fm[m][s] = head(f"{o.STATIC}/monthly/{m.replace('-', '')}/{s}-fundingrates-{m}.zip")
            time.sleep(0.03)
        st = pd.Series({s: v[0] for s, v in fm[m].items()})
        print(f"funding, monthly file {m}: 200 for {int((st == 200).sum())} of {len(st)} names; other answers {st[st != 200].to_dict()}", flush=True)
    fd = {}
    for day in pd.date_range("2026-09-14", "2026-12-23").date:
        fd[str(day)] = head(f"{o.STATIC}/daily/{day:%Y%m%d}/allswap-fundingrates-{day}.zip")
        time.sleep(0.03)
    st = pd.Series({k: v[0] for k, v in fd.items()})
    print(f"funding, daily all-names files 2026-09-14 … 12-23: 200 for {int((st == 200).sum())} of {len(st)} days; other answers {st[st != 200].to_dict()}", flush=True)
    # today's instrument rows: status fields only
    ins = {x["instId"]: {k: x.get(k) for k in STATUS} for x in o._api("/api/v5/public/instruments?instType=SWAP") if x.get("instId") in set(nm.symbol)}
    frozen = pd.read_csv(o.NAMES).set_index("symbol")
    odd = {}
    for s in nm.symbol:
        x = ins.get(s)
        if x is None:
            odd[s] = "NOT in today's instrument list"
            continue
        f = frozen.loc[s]
        why = []
        if x["state"] != "live":
            why.append(f"state {x['state']}")
        if x.get("expTime"):
            why.append(f"expTime {x['expTime']}")
        if x.get("preMktSwTime"):
            why.append(f"preMktSwTime {pd.Timestamp(int(x['preMktSwTime']), unit='ms', tz='UTC')}")
        if x.get("contTdSwTime"):
            why.append(f"contTdSwTime {x['contTdSwTime']}")
        if int(x["listTime"]) != int(f.list_time_ms) or float(x["ctVal"]) != float(f.ct_val) or float(x["ctMult"]) != float(f.ct_mult) or float(x["tickSz"]) != float(f.tick_sz) or float(x["lotSz"]) != float(f.lot_sz):
            why.append(f"differs from the frozen names file: {x}")
        if why:
            odd[s] = why
    print(f"instrument rows today: {len(ins)} of {len(nm)} names; rows with anything to say: {json.dumps(odd, default=str)}", flush=True)
    listed_after = nm[nm.onboard >= START]
    print(f"names listed on OKX at or after 2026-09-15: {listed_after.symbol.tolist()}; the last listing: {nm.onboard.max()}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    rec = {"at": pd.Timestamp.now(tz="UTC").isoformat(timespec="seconds"), "commit": os.environ.get("FT2_COMMIT", ""), "start": str(START), "cut": str(CUT),
           "plan": {"rows": int(len(plan)), "names": int(plan.symbol.nunique()), "weekends": [str(k) for k in wk.index], "cells_a_weekend": wk.tolist(),
                    "holiday_joined": sorted(str(s) for s in plan[plan.holiday].saturday.unique())},
           "book_files": {"name_days": len(L), "listed": int(len(ok)), "not_listed": miss[["symbol", "day"]].to_dict("records"), "no_answer": err.to_dict("records"),
                          "listed_gb": round(float(ok.size_mb.sum() / 1024), 2), "rows": L.to_dict("records")},
           "funding_monthly": fm, "funding_daily": fd, "instruments": ins, "instruments_odd": odd}
    (OUT / "okx_f6_listing.json").write_text(json.dumps(rec, indent=1, default=str))
    print("wrote", OUT / "okx_f6_listing.json")


if __name__ == "__main__":
    main()
