"""R115, label-free, before the launch: validity (1) as the read will run it, and (5)'s three comparisons — the cost file's md5 and its cover
of the member name-days, R101's gate.json. Reads the builds' grid, names and member mask only: no label, no forecast, no price."""
import json
import types

import numpy as np
import pandas as pd

from ft2 import refitdev as rd, trainspan as ts

v = ts.builds_validity()
print(json.dumps(v, indent=1, default=str))
with np.load(rd.CACHE / "f12.npz") as d:
    s = types.SimpleNamespace(grid=pd.to_datetime(d["grid"], utc=True), names=[str(x) for x in d["names"]], cell=d["cell"])
c = ts.cost_validity(s)
print(json.dumps(c, indent=1, default=str))
rows, r = ts.r101_rows()
print(json.dumps({k: x for k, x in r.items() if k != "r101_pooled"}, indent=1, default=str))
mid = (s.grid.hour == 0) & (s.grid.minute == 0)
print("00:00 grid bars:", int(mid.sum()), "of them with >= 10 member cells:", int((s.cell[mid].sum(1) >= 10).sum()), "| first", s.grid[0], "last", s.grid[-1])
print("PRECHECK", "PASS" if (v["ok"] and c["ok"] and r["ok"]) else "FAIL")
