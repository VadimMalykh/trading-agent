"""R123, AFTER the read (2026-12-22), by hand — NOT a registered row, no gate, no candidate: how thin are the bars the book's fills are
priced at? Per position of R123 (and of R109, beside): the dollars traded in the entry bar and in exit (A)'s bar, the bars with a trade
in the two hours before T1, and the book's own gross / net cut by whether BOTH bars traded the position's 10,000 USDT. The cut uses the
bars' own volume — a number not known before the order — so it describes the fills' realism and is not a rule.
    PYTHONPATH=. python scripts/r123_fills.py        (the work VM: R123's root and the candle archive)"""
import json

import numpy as np
import pandas as pd

from ft2 import tradfi as tf

H2 = pd.Timedelta(hours=2)


def table(c: pd.DataFrame, perp: pd.DataFrame) -> dict:
    Q = {k: g.set_index("open_time").quote_volume.sort_index() for k, g in perp.groupby("symbol")}
    p = c[c.side != 0].copy()
    p["usd_e"] = [float(Q[s].get(t, np.nan)) for s, t in zip(p.symbol, p.t1)]
    p["usd_x"] = [float(Q[s].get(t, np.nan)) for s, t in zip(p.symbol, p.ta)]
    p["live"] = [int((Q[s].loc[t - H2:t - tf.BAR] > 0).sum()) for s, t in zip(p.symbol, p.t1)]
    p["gross"] = p.side * p.hA
    p["net"] = p.gross - 2 * tf.FEE_BPS - p.legsA - p.side * p.fundA - tf.HEDGE_BPS
    lo = np.minimum(p.usd_e, p.usd_x)
    q = lambda v: {f"p{int(k * 100):02d}": round(float(np.nanquantile(v, k)), 0) for k in (0.05, 0.25, 0.5, 0.75, 0.95)}
    out = {"positions": int(len(p)), "entry_bar_usd": q(p.usd_e), "exit_bar_usd": q(p.usd_x), "bars_with_a_trade_of_the_24_before_T1": q(p.live),
           "share_entry_bar_under_10k": round(float((p.usd_e < 10_000).mean()), 3), "share_either_bar_under_10k": round(float((lo < 10_000).mean()), 3),
           "share_either_bar_under_100k": round(float((lo < 100_000).mean()), 3), "half_leg_bps_median": round(float(p.legsA.median() / 2), 1)}
    for lab, m in (("both_bars_10k_or_more", lo >= 10_000), ("a_bar_under_10k", lo < 10_000), ("both_bars_100k_or_more", lo >= 100_000)):
        g = p[m]
        out[lab] = {"positions": int(len(g)), "weekends": int(g.saturday.nunique()), "M_gross": round(float(g.gross.mean()), 1) if len(g) else None,
                    "M_net": round(float(g.net.mean()), 1) if len(g) else None,
                    "t_w_net": (lambda t: round(t[0] / t[1], 2) if t[1] and t[1] > 0 else None)(tf._tw(g.net.to_numpy(), g.saturday.to_numpy())) if len(g) else None}
    return out


def main() -> None:
    nm = tf.w_names()
    c = pd.read_parquet(tf.R123 / "cells.parquet")
    perp = tf._load_f6(list(nm.symbol), tf.END, tf.RAW123)
    _, c109 = tf.w_r109()
    old = tf.names()
    p109 = tf._load_perp(list(old.symbol[old.utype == "EQUITY"]))
    rep = {"note": "made after R123's read, by hand; not registered; the cuts use the bars' own volume (not known before the order)",
           "R123": table(c, perp), "R109": table(c109, p109)}
    (tf.R123 / "fills_described.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
