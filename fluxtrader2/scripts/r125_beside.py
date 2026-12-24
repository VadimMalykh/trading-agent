"""R125, beside the registration (2026-12-24, AFTER the verdict): a description of the read's own cells — the date means, the premium's
jump across the stamp against the stamp's rate, the walk after it. Not a registered row, no gate, no candidate.

    ./scripts/ft2.sh --shell → python scripts/r125_beside.py     (reads output/roll/r125/cells.parquet)
"""
import numpy as np, pandas as pd
c = pd.read_parquet("output/roll/r125/cells.parquet")
sd = np.sign(c.f)
c["gross"] = sd * (c.exit / c.entry - 1) * 1e4
c["ix"] = sd * np.log(c.ix_exit / c.ix_entry) * 1e4
c["walk"] = sd * (np.log(c.exit / c.ix_exit) - np.log(c.entry / c.ix_entry)) * 1e4
c["jump"] = sd * (np.log(c.entry / c.ix_entry) - np.log(c.pre / c.ix_pre)) * 1e4
c["net"] = c.gross - 10 - 2 * c.leg
d = c.groupby("day")[["gross", "net", "ix", "walk"]].mean()
print(d.round(1).to_string())
print("date sd gross", round(d.gross.std(), 1), "net", round(d.net.std(), 1), "median date gross", round(d.gross.median(), 1), "median date net", round(d.net.median(), 1), "dates net>0", int((d.net > 0).sum()), "of", len(d))
for s, g in c.groupby("symbol"):
    print(s, "gross q10/50/90", g.gross.quantile([.1, .5, .9]).round(1).tolist(), "walk mean/sd", round(g.walk.mean(), 1), round(g.walk.std(), 1), "jump mean/median/sd", round(g.jump.mean(), 1), round(g.jump.median(), 1), round(g.jump.std(), 1), "|f| mean", round(g.f.abs().mean(), 1), "share jump>0", round((g.jump > 0).mean(), 2))
print("all: walk t by date", round(c.groupby("day").walk.mean().mean() / (c.groupby("day").walk.mean().std() / np.sqrt(c.day.nunique())), 2), "jump mean", round(c.jump.mean(), 1), "|f| mean", round(c.f.abs().mean(), 1), "corr jump,|f|", round(np.corrcoef(c.jump, c.f.abs())[0, 1], 2), "costs mean", round((10 + 2 * c.leg).mean(), 1), "dv_exit<10k", c[c.dv_exit < 10000][["symbol", "day", "dv_exit"]].values.tolist())
