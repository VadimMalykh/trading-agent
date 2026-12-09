"""X28 (NEXT_TRAINING_PLAN §2) — the control's basket call and the registered statistic, on
planted rows, against a hand computation.

Run: `./scripts/m3.sh tests/test_basket.py` (ml_analysis).

What it asserts:
  1. The basket call at a bar is the mean of the members' p_up (side long iff above 0.5,
     confidence the distance from 0.5) and the basket return the mean of their fwd_ret.
  2. The label applies the unchanged ±0.6 % band to the basket return.
  3. A bar with fewer than nine members is dropped, and its pair rows with it.
  4. The statistic takes the top-coverage bars by confidence, tie-inclusive, and scores
     only the bars whose label is not flat.
  5. The secondary is the pooled mean of side × each member's own fwd_ret, in bps.
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

from m3 import basket as B  # noqa: E402

PAIRS = [f"P{i}USDT" for i in range(12)]


def _rows(bars):
    """bars: list of (ts, {pair: (p_up, fwd_ret)})."""
    out = []
    for ts, members in bars:
        for p, (pu, fr) in members.items():
            out.append({"ts": ts, "pair": p, "p_up": pu, "fwd_ret": fr})
    return pd.DataFrame(out)


def test_call_label_members():
    full = {p: (0.60, 0.010) for p in PAIRS}                      # mean p_up 0.60, ret +1.0 % → up
    mixed = {p: (0.30 if i < 6 else 0.50, -0.02 if i < 6 else 0.0) for i, p in enumerate(PAIRS)}  # 0.40, −1.0 % → down
    edge = {p: (0.55, 0.0059) for p in PAIRS}                     # just inside the band → flat
    thin = {p: (0.90, 0.05) for p in PAIRS[:8]}                   # eight members → dropped
    nine = {p: (0.45, 0.02) for p in PAIRS[:9]}                   # nine members → kept, short, label up
    b, pr = B.basket_frame(_rows([(1, full), (2, mixed), (3, edge), (4, thin), (5, nine)]))
    assert b["ts"].tolist() == [1, 2, 3, 5], b["ts"].tolist()
    assert b["n"].tolist() == [12, 12, 12, 9]
    assert np.allclose(b["p_up"], [0.60, 0.40, 0.55, 0.45])
    assert b["side"].tolist() == [1, -1, 1, -1]
    assert np.allclose(b["conf"], [0.10, 0.10, 0.05, 0.05])
    assert np.allclose(b["fwd_ret"], [0.010, -0.010, 0.0059, 0.02])
    assert b["y"].tolist() == [1, -1, 0, 1]
    assert set(pr["ts"]) == {1, 2, 3, 5} and len(pr) == 12 * 3 + 9


def test_statistic_and_secondary():
    # 20 bars, twelve members each; confidence descending with ts. Top 25 % = 5 bars; a tie at
    # the cut brings a sixth in.
    confs = [0.30, 0.25, 0.20, 0.15, 0.10, 0.10] + [0.01] * 14
    sides = [1, 1, -1, 1, -1, -1] + [1] * 14                      # the two tied bars share a side so the tie is exact
    rets = [0.02, -0.02, -0.02, 0.001, 0.02, 0.02] + [0.0] * 14   # right, wrong, right, flat, wrong, wrong
    bars = []
    for i, (c, s, r) in enumerate(zip(confs, sides, rets)):
        bars.append((i, {p: (0.5 + s * c, r) for p in PAIRS}))
    b, pr = B.basket_frame(_rows(bars))
    v = B.stat_at(b, 0.25)
    assert v["n_gated"] == 6 and v["n_dir"] == 5, v
    assert abs(v["dir_acc"] - 2 / 5) < 1e-12, v
    # secondary at 10 % = 2 bars: side +1 on +2 %, side +1 on −2 % → mean 0; at 15 % = 3 bars: (2 − 2 + 2) / 3 %
    s2 = B.traded_gross_bps(b, pr, 0.10)
    assert s2["n_bars"] == 2 and s2["n_pair_trades"] == 24 and abs(s2["gross_bps"]) < 1e-6, s2
    s3 = B.traded_gross_bps(b, pr, 0.15)
    assert s3["n_bars"] == 3 and abs(s3["gross_bps"] - 200 / 3) < 1e-4, s3


def test_secondary_uses_each_members_own_return():
    # one gated bar, long; members' own returns differ — the secondary is their mean, per pair
    members = {p: (0.9, 0.01 * (i + 1)) for i, p in enumerate(PAIRS)}
    quiet = [(t, {p: (0.5, 0.0) for p in PAIRS}) for t in range(1, 10)]
    b, pr = B.basket_frame(_rows([(0, members)] + quiet))
    s = B.traded_gross_bps(b, pr, 0.10)
    assert s["n_pair_trades"] == 12 and abs(s["gross_bps"] - np.mean([100 * (i + 1) for i in range(12)])) < 1e-3, s


if __name__ == "__main__":
    for fn in (test_call_label_members, test_statistic_and_secondary, test_secondary_uses_each_members_own_return):
        fn()
        print(f"ok  {fn.__name__}")
    print("3 passed")
