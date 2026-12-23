"""Decision EG (2), "EG2-a" (2026-12-23): how often does `n_fund_ok` — R110's funding count in April — call a CHANGE OF INTERVAL a hole?

History only, STAMPS only: R109's plan rows (the US stock perpetuals' order-book weekends before 2026-09-15, F5's 29 names), each row's
book (A) hold (the entry bar's close → exit (A)'s bar's close), the name's funding stamps from `data/funding_archive.parquet`. Per row
`tradfi.n_fund_ok`; a failing row whose first half holds is put to the exchange's own `fundingRate` call (24 h before the entry → the
hold's end, all before 2026-09-15 — asserted) and classed: the call's stamps inside the hold are the frame's → an interval changed,
nothing missing; the call has a stamp the frame lacks → a real hole. Beside it, per name: the steps between its stamps and the runs of
steps that are not its usual one, and how many of those runs touch a weekend's closure. No bar, price, return, side, rate or mean is
loaded, computed or printed; nothing of F6's days; no registered file is written or changed. → output/tradfi/eg2_interval_count.json

  python -u scripts/eg2_interval_count.py        (on the work VM: binance.com does not answer from the laptop)
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from ft2 import archive
from ft2 import tradfi as T

TOL = pd.Timedelta(seconds=1)


def main() -> None:
    assert T.END == pd.Timestamp("2026-09-15", tz="UTC"), T.END
    nm = T.names()
    plan = T.cells_plan(nm)
    plan = plan[(plan.utype == "EQUITY") & (plan["mode"] == "orderbook")].reset_index(drop=True)
    eq = sorted(plan.symbol.unique())
    fund = pd.read_parquet(T.FUNDING, columns=["symbol", "ts"])
    fund = fund[fund.symbol.astype(str).isin(eq) & (fund.ts < T.END)].assign(symbol=lambda d: d.symbol.astype(str), ts=lambda d: d.ts.dt.round("s"))
    assert fund.ts.max() < T.END
    F = {k: pd.DatetimeIndex(g.ts.drop_duplicates()).sort_values() for k, g in fund.groupby("symbol")}
    print(f"plan rows {len(plan)} of {len(eq)} names on {plan.saturday.nunique()} weekends; funding stamps {len(fund)} of {len(F)} names, {fund.ts.min()} → {fund.ts.max()}", flush=True)
    ms = lambda x: int(pd.Timestamp(x).value // 10**6)             # noqa: E731
    txt = lambda xs: [f"{x:%Y-%m-%d %H:%M:%S}" for x in xs]        # noqa: E731
    near = lambda x, other: bool(len(other)) and bool((abs(other - x) <= TOL).any())      # noqa: E731
    rows, n_ok = [], 0
    for r in plan.itertuples():
        a, z = r.reopen - T.LEAD + T.BAR, r.reopen + T.EXIT_A + T.BAR
        idx = F.get(r.symbol, pd.DatetimeIndex([], tz="UTC"))
        if T.n_fund_ok(idx, a, z):
            n_ok += 1
            continue
        row = {"symbol": r.symbol, "saturday": str(r.saturday), "entry": f"{a:%Y-%m-%d %H:%M}", "exit": f"{z:%Y-%m-%d %H:%M}", "stamps_before_entry": txt(idx[idx <= a][-4:]),
               "stamps_inside_the_hold": txt(idx[(idx > a) & (idx <= z)]), "next_after": txt(idx[idx > z][:2])}
        if not T.n_fund_first_ok(idx, a):
            row["class"] = "the first half fails (no stamp within one interval before the entry)"
        else:
            lo, hi = ms(a - pd.Timedelta(hours=24)), ms(z)
            assert hi < ms(T.END)
            try:
                call = json.loads(archive._get(f"https://fapi.binance.com/fapi/v1/fundingRate?symbol={r.symbol}&startTime={lo}&endTime={hi}&limit=1000"))
                cts = pd.DatetimeIndex(pd.to_datetime([int(x["fundingTime"]) for x in call], unit="ms", utc=True).round("s"))
                ch, fh = cts[(cts > a) & (cts <= z)], idx[(idx > a) & (idx <= z)]
                lacking = [x for x in ch if not near(x, fh)]
                row["the_calls_stamps"], row["the_call_has_and_the_frame_lacks"] = txt(cts), txt(lacking)
                row["class"] = "a real hole: the call has a stamp the frame lacks" if lacking else "an interval changed: the call's stamps inside the hold are the frame's"
            except Exception as e:                                 # noqa: BLE001
                row["class"] = f"the call did not answer: {e!r}"[:200]
        rows.append(row)
        print(json.dumps(row), flush=True)
    per = {}
    win = sorted({(r.close, r.reopen + T.EXIT_A + T.BAR) for r in plan.itertuples()})
    for s, idx in F.items():
        d = pd.Series(idx[1:] - idx[:-1])
        usual = d.mode().iloc[0]
        odd = (d != usual).to_numpy()
        runs, k = [], 0
        while k < len(odd):
            if odd[k]:
                j = k
                while j + 1 < len(odd) and odd[j + 1]:
                    j += 1
                runs.append((idx[k], idx[j + 1]))
                k = j + 1
            else:
                k += 1
        per[s] = {"stamps": int(len(idx)), "first": f"{idx.min():%Y-%m-%d}", "usual_step": str(usual), "steps": {str(a): int(b) for a, b in d.value_counts().head(6).items()},
                  "runs_of_unusual_steps": len(runs), "runs_touching_a_weekend_closure_to_exit_A": int(sum(any(a0 <= w1 and b0 >= w0 for w0, w1 in win) for a0, b0 in runs)),
                  "the_runs": [f"{a0:%Y-%m-%d %H:%M} → {b0:%Y-%m-%d %H:%M}" for a0, b0 in runs][:12]}
    cls = pd.Series([r["class"] for r in rows]).value_counts().to_dict() if rows else {}
    out = {"plan_rows": int(len(plan)), "names": len(eq), "weekends": int(plan.saturday.nunique()), "rows_passing_n_fund_ok": n_ok, "rows_failing": len(rows), "failing_by_class": cls,
           "names_with_a_run_of_unusual_steps": int(sum(v["runs_of_unusual_steps"] > 0 for v in per.values())), "runs_of_unusual_steps": int(sum(v["runs_of_unusual_steps"] for v in per.values())),
           "runs_touching_a_weekend": int(sum(v["runs_touching_a_weekend_closure_to_exit_A"] for v in per.values())), "failing_rows": rows, "per_name": per}
    Path("output/tradfi").mkdir(parents=True, exist_ok=True)
    Path("output/tradfi/eg2_interval_count.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k not in ("failing_rows", "per_name")}, indent=1))
    print(json.dumps(per, indent=1))
    print("EG2_COUNT_DONE", flush=True)


if __name__ == "__main__":
    main()
