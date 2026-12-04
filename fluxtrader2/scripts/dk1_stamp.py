# Run on the work VM from ~/fluxtrader2 after `ft2 tradfi audit`: PYTHONPATH=. python scripts/dk1_stamp.py
# DK1 (i), the calendar checked against the FIXED-mode index: per closure, WHEN the index first moves after the planned close
# (a stamp, no price printed) against the planned reopening. Fixed-mode cells only.
import pandas as pd, numpy as np
from ft2 import tradfi as tf
c = pd.read_parquet("output/tradfi/audit_cells.parquet"); c = c[c["mode"] == "fixed"]
plan = tf.cells_plan(); plan = plan[plan["mode"] == "fixed"]
x = pd.read_parquet(tf.INDEX, columns=["symbol", "open_time", "close"])
X = {k: g.set_index("open_time").close.sort_index() for k, g in x.groupby("symbol")}
rows = []
for r in plan.itertuples():
    s = X[r.symbol]; s = s[(s.index >= r.close - pd.Timedelta(hours=1)) & (s.index <= r.reopen + pd.Timedelta(hours=6))]
    ch = s.diff().abs() > 1e-12
    last_before = ch[ch.index < r.close + pd.Timedelta(hours=3)]
    last_move = last_before[last_before].index.max() if last_before.any() else pd.NaT       # the last bar that moved near the close
    aft = ch[ch.index > r.close + pd.Timedelta(hours=3)]
    first_move = aft[aft].index.min() if aft.any() else pd.NaT
    rows.append({"utype": r.utype, "saturday": r.saturday, "holiday": r.holiday, "symbol": r.symbol,
                 "froze_vs_close_min": (last_move + pd.Timedelta(minutes=5) - r.close) / pd.Timedelta(minutes=1),
                 "moved_vs_reopen_min": (first_move - r.reopen) / pd.Timedelta(minutes=1)})
d = pd.DataFrame(rows)
print("fixed cells", len(d), "| index_still min", c.index_still.min(), "share < 1:", (c.index_still < 1).mean().round(3))
for (ut, h), g in d.groupby(["utype", "holiday"]):
    print(f"\n{ut} holiday={h}: cells {len(g)}, weekends {g.saturday.nunique()}")
    print("  the index's last move, minutes after the planned close:", g.froze_vs_close_min.value_counts().sort_index().head(8).to_dict())
    print("  the index's first move, minutes after the planned reopening:", g.moved_vs_reopen_min.value_counts().sort_index().head(8).to_dict())
print("\nby weekend where the first move is not at the planned reopening (± 5 min):")
o = d[(d.moved_vs_reopen_min.abs() > 5) | (d.froze_vs_close_min.abs() > 5)]
print(o.groupby(["utype", "saturday", "holiday"]).agg(n=("symbol", "size"), froze=("froze_vs_close_min", "median"), moved=("moved_vs_reopen_min", "median")).to_string())
