# Label-free look at the bookDepth files of the Labor Day weekend (depth only): is the band's reference the book's mid?
import zipfile, sys
import numpy as np, pandas as pd
from pathlib import Path
R = Path("data/raw/external/binance_depth_weekend/bookDepth")
def day(sym, d):
    with zipfile.ZipFile(R / sym / f"{sym}-bookDepth-{d}.zip") as z:
        x = pd.read_csv(z.open(z.namelist()[0]))
    w = x.pivot_table(index="timestamp", columns="percentage", values="notional", aggfunc="last")
    w.index = pd.to_datetime(w.index, utc=True)
    return w
pd.set_option("display.width", 250)
for sym in ("NVDAUSDT", "SOXSUSDT", "SPYUSDT"):
    for d in ("2026-09-07", "2026-09-08"):
        w = day(sym, d)
        h = w.resample("2h").median()[[-5.0, -1.0, -0.2, 0.2, 1.0, 5.0]]
        print(sym, d, "snapshots", len(w), "distinct rows", len(w.drop_duplicates()))
        print((h / 1000).round(1).to_string())
# across the whole sample of fetched files: per file, the share of snapshots where one side's ±1 % band is under a tenth of the other's
rows = []
for p in sorted(R.glob("*/*.zip")):
    sym, d = p.parent.name, p.stem[-10:]
    w = day(sym, d)
    a, b = w[1.0].to_numpy(), w[-1.0].to_numpy()
    lop = (np.minimum(a, b) < 0.1 * np.maximum(a, b)).mean()
    flat = ((w[-0.2] >= 0.98 * w[-1.0]) | (w[0.2] >= 0.98 * w[1.0])).mean()
    rows.append((d, sym, lop, flat))
r = pd.DataFrame(rows, columns=["day", "symbol", "lopsided", "flat"])
g = r.groupby("day").agg(files=("symbol", "size"), lopsided_mean=("lopsided", "mean"), flat_mean=("flat", "mean"), names_lopsided_over_half=("lopsided", lambda v: int((v > 0.5).sum())))
print(g.round(3).to_string())
