# R103's hand check: a few name-days recomputed from the raw tables by plain loops, against days.parquet.
import numpy as np, pandas as pd, pyarrow.dataset as ds
D = pd.read_parquet("output/squeeze/r103/days.parquet")
five, day = pd.Timedelta(minutes=5), pd.Timedelta(days=1)
trig = D[D["trig_t_20"].notna()]
picks = [D.loc[D["r"].idxmax()], trig.loc[(trig["fill_20"] / trig["entry"]).idxmax()], *[r for _, r in trig.sample(3, random_state=1).iterrows()], D[D["flag"] == True].sample(1, random_state=2).iloc[0]]
worst = 0.0
for p in picks:
    s, d = p["symbol"], p["day"]
    f = (ds.field("symbol") == s) & (ds.field("open_time") >= (d - 40 * day).to_pydatetime()) & (ds.field("open_time") < (d + 2 * day).to_pydatetime())
    b = ds.dataset("data/candles_5m_archive.parquet").to_table(filter=f).to_pandas().sort_values("open_time")
    b["open_time"] = pd.to_datetime(b["open_time"], utc=True)
    b = b.set_index("open_time")
    entry, exit_ = b.loc[d + five, "close"], b.loc[d + day + five, "close"]
    path = b.loc[d + 2 * five:d + day]
    tt = ft = fill = None
    for i, (t, row) in enumerate(path.iterrows()):
        if row["high"] >= entry * 1.2:
            tt = t
            nxt = b.loc[b.index > t].iloc[0]
            ft, fill = nxt.name, nxt["open"]
            break
    c = exit_ / fill - 1 if fill else np.nan
    y = b.loc[d - day:d - five]
    ret = b.loc[:d - five, "close"].iloc[-1] / b.loc[:d - day - five, "close"].iloc[-1] - 1
    rng = (y["high"].max() - y["low"].min()) / y["open"].iloc[0]
    row = {"symbol": s, "day": str(d.date()), "list": p["list"], "r": exit_ / entry - 1, "r_file": p["r"], "trig": tt, "trig_file": p["trig_t_20"], "fill": fill, "fill_file": p["fill_20"], "c": c, "c_file": p["c_20"],
           "ret_1d": ret, "ret_file": p.get("ret_1d"), "range_1d": rng, "range_file": p.get("range_1d"), "flag": p.get("flag")}
    print({k: (round(float(v), 6) if isinstance(v, (float, np.floating)) else str(v)) for k, v in row.items()})
    for a, c_ in (("r", "r_file"), ("fill", "fill_file"), ("c", "c_file"), ("ret_1d", "ret_file"), ("range_1d", "range_file")):
        x, z = row[a], row[c_]
        if x is None or (isinstance(z, float) and np.isnan(z)) or z is None:
            continue
        worst = max(worst, abs(float(x) - float(z)))
    assert (tt is None and pd.isna(p["trig_t_20"])) or tt == p["trig_t_20"]
print("largest |difference| hand − file:", worst)
bad = D[(D["guard_part"] if "guard_part" in D else True) & D["x_turn_x"].notna() & ~np.isfinite(D["turn_x"])]
print("turn_x not finite:", bad[["symbol", "day", "turn_x", "r"]].to_string(index=False))
bad = D[D["x_oi_1d"].notna() & ~np.isfinite(D["oi_1d"])]
print("oi_1d not finite:", bad[["symbol", "day", "oi_1d", "r"]].to_string(index=False))
G2 = D[(D["fold"] == "F2") & D["x_ret_1d"].notna()]
print("F2 squeeze days caught:", G2[(G2["r"] >= 0.3) & (G2["flag"] == True)][["symbol", "day", "r"]].round(3).to_string(index=False))
print("flags a day min/max:", G2.groupby("day")["flag"].sum().agg(["min", "max"]).tolist(), "days", G2["day"].nunique())
