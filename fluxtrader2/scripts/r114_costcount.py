"""R114, before the read — a LABEL-FREE count for its money sentence (B): for each of the 73 cells, on every calendar day from the entry
day to the 3-day exit day, does the cost file hold the name's own row of that day, or one within the 7 days before (the rule
`noticeevent.legs_with_fallback` prices by)? Reads the frozen list's stamps and the cost files' (symbol, day, spread, impact) — no bar,
no price, nothing of a label. A cell with a day without a row would leave (B) VOID by the registration ("not priced at a constant").
    python -u scripts/r114_costcount.py        # on the work VM, PYTHONPATH=.
"""
import numpy as np
import pandas as pd

from ft2 import backtest as bt
from ft2 import krevent, noticeevent, upgevent
from ft2.ceiling import BAR

s = noticeevent.spec_r114()
L = noticeevent.load_events(s.list_path, s.list_tag)
G = L[L["kind"].isin(noticeevent.GATE_KINDS)].reset_index(drop=True)
named = {f"{a} {b}" for a, b in (*s.named_dead, *s.named_early)}
K = G[[k not in named for k in noticeevent._keys(G["symbol"], G["t0"])]].reset_index(drop=True)
d = pd.read_parquet(bt.DAILY)
d["symbol"] = d["symbol"].astype(str)
if bt.DAILY_WIDE.exists():                         # `backtest.load_costs`' rule: the wide proxy for names without a tape
    w = pd.read_parquet(bt.DAILY_WIDE)
    w["symbol"] = w["symbol"].astype(str)
    d = pd.concat([d, w[~w["symbol"].isin(set(d["symbol"]))]], ignore_index=True)
d = d[d["symbol"].isin(set(K["symbol"]))].copy()
d["leg"] = d["spread_cal_bps"] / 2 + d[f"imp_{bt.NOTIONAL}"]
d = d[np.isfinite(d["leg"])]
d["day"] = pd.to_datetime(d["day"], utc=True).dt.floor("D")
by = {sym: set(g["day"]) for sym, g in d.groupby("symbol")}
rows = []
for r in K.itertuples(index=False):
    e = upgevent.decision_close(r.t0) + BAR * bt.LATENCY
    days = pd.date_range(e.floor("D"), (e + BAR * s.gate_hold).floor("D"), freq="D")
    have = by.get(r.symbol, set())
    own = sum(x in have for x in days)
    fb = sum((x in have) or any((x - pd.Timedelta(days=k)) in have for k in range(1, krevent.FALLBACK_DAYS + 1)) for x in days)
    rows.append({"symbol": r.symbol, "t0": f"{r.t0:%Y-%m-%d}", "kind": r.kind, "days": len(days), "own_day_rows": own, "rows_with_the_fallback": fb, "entry_day_row": days[0] in have})
X = pd.DataFrame(rows)
print(f"cells {len(X)} (tag {(X['kind'] == 'tag').sum()}, spot delisting {(X['kind'] == 'spot_delist').sum()}); a row on the entry day itself: {int(X['entry_day_row'].sum())}; "
      f"a row on every day of the hold: {int((X['own_day_rows'] == X['days']).sum())}; every day covered with the 7-day fallback: {int((X['rows_with_the_fallback'] == X['days']).sum())}")
short = X[X["rows_with_the_fallback"] < X["days"]]
print("cells with a day without a row (money (B) would be void):", "none" if short.empty else "\n" + short.to_string(index=False))
