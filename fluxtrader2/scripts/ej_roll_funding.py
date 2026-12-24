"""Decision EJ, the count AFTER the audit's verdict (2026-12-24): the roll audit read DEAD — the perpetual's price holds the index's
step five minutes before the maintenance hour. If the price leads for hours, the premium it carries is charged as FUNDING to the side
the step favours, and the other side is paid for holding a price that does not come back (the index goes to it). This counts what
the funding stamps were on window days. DESCRIBED, written after a verdict was seen: whatever it shows is hindsight-generated and
no candidate by itself.

Funding rates only (the archive's settled rate per stamp, public before each stamp as the predicted rate) — no price, no return.
Per name: the mean / median rate in bps by the stamp's UTC hour, on (a) stamps that fall from a window day's 17:00 New York − 21 h
to its 17:00 + 7 h (the day before the step and the first stamp after it), (b) every other stamp; and, per window step, the ONE
stamp that follows the reopening (the first stamp at or after R) beside that step's size (output/roll/ej_roll_rows.csv).
Nothing at or after 2026-09-15.

    cd ~/fluxtrader2 && source ~/ft2-venv/bin/activate && PYTHONPATH=. python scripts/ej_roll_funding.py
→ output/roll/ej_roll_funding.json
"""
import hashlib
import json
from datetime import time
from pathlib import Path

import numpy as np
import pandas as pd

from ft2 import tradfi as T

NAMES = ["CLUSDT", "NATGASUSDT", "BZUSDT", "XAUUSDT", "XAGUSDT"]
OUT = Path("output/roll")


def main() -> None:
    rows = pd.read_csv(OUT / "ej_roll_rows.csv", parse_dates=["day"])
    fund = pd.read_parquet(T.FUNDING, columns=["symbol", "ts", "rate"])
    fund["symbol"] = fund.symbol.astype(str)
    fund = fund[fund.symbol.isin(NAMES) & (fund.ts < T.END) & (fund.ts >= pd.Timestamp("2026-04-02", tz="UTC"))].copy()
    fund["bps"] = fund.rate * 1e4
    assert fund.ts.max() < T.END
    res = {}
    for s in NAMES:
        f = fund[fund.symbol == s].sort_values("ts").reset_index(drop=True)
        w = rows[(rows.symbol == s) & rows.window & ~rows.friday]
        near = np.zeros(len(f), bool)
        after = []
        for r in w.itertuples():
            t = T._utc(r.day.date(), time(17), T.NY)
            rr = t + pd.Timedelta(hours=1)
            near |= ((f.ts > t - pd.Timedelta(hours=21)) & (f.ts <= t + pd.Timedelta(hours=7))).to_numpy()
            nxt = f[f.ts >= rr].head(1)
            prv = f[f.ts <= t].tail(1)
            if len(nxt) and len(prv):
                after.append({"day": str(r.day.date()), "step": round(float(r.step), 1), "prem": round(float(r.prem), 1),
                              "stamp_before": str(prv.ts.iloc[0])[11:16], "fund_before": round(float(prv.bps.iloc[0]), 2),
                              "stamp_after": str(nxt.ts.iloc[0])[11:16], "fund_after": round(float(nxt.bps.iloc[0]), 2)})
        f["near"] = near
        f["hour"] = f.ts.dt.hour
        by = {("window" if k else "other") + f" {h:02d}h": {"n": int(len(g)), "mean": round(float(g.bps.mean()), 2), "median": round(float(g.bps.median()), 2),
                                                           "min": round(float(g.bps.min()), 2), "max": round(float(g.bps.max()), 2)}
              for (k, h), g in f.groupby(["near", "hour"])}
        a = pd.DataFrame(after)
        res[s] = {"stamps": int(len(f)), "by_hour": by,
                  "after_step": {"n": int(len(a)), "mean_fund_after": round(float(a.fund_after.mean()), 2), "mean_fund_before": round(float(a.fund_before.mean()), 2),
                                 "mean_fund_after_signed_by_step": round(float((np.sign(a.step) * a.fund_after).mean()), 2),
                                 "mean_fund_before_signed_by_step": round(float((np.sign(a.step) * a.fund_before).mean()), 2),
                                 "mean_abs_step": round(float(a.step.abs().mean()), 1)} if len(a) else {"n": 0},
                  "steps": after}
    js = json.dumps(res, indent=1)
    (OUT / "ej_roll_funding.json").write_text(js)
    print(js)
    print("ej_roll_funding.json", hashlib.md5((OUT / "ej_roll_funding.json").read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
