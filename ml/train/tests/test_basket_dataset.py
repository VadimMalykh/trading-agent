"""X28 (NEXT_TRAINING_PLAN §2) — the market-level series, on planted frames, without a database.

Run inside the trainer image (nothing on the host):
    docker compose --profile ml run --rm --no-deps ml_trainer python tests/test_basket_dataset.py

What it asserts (config.BASKET / SPLIT_AT; data/dataset.build_basket_bundle):
  1. Both knobs are off by default, and building the basket leaves the per-pair bundle's
     samples, labels and index arrays exactly as they were (unset = today's samples).
  2. The basket's value of every column at a bar is the hand mean of the members' z-scored
     values; before a listing the mean is over the pairs that exist.
  3. Membership steps at each listing (9 → 10 → 11 → 12); a bar with eight members is
     dropped from the series and counted; a bar with eleven is kept.
  4. The basket's forward return is the mean of the members' own forward returns, the label
     the unchanged fixed band on it; a bar where any member lacks a forward return is not a
     sample; a sample needs seq_len basket bars before it.
  5. SPLIT_AT reproduces a given boundary: before it train, at or after it validation, a
     timestamp is never cut in two.
  6. The second z-score is fitted on the basket's training bars only, a train-constant
     column stays zero, and the series rebuilt from the stored statistics (eval's path) is
     the training one bit for bit.
  7. The lazy dataset serves the basket window feats[t - seq_len : t] with the label at t.
  8. A non-fixed label mode and unordered bar times are refused.
"""
import contextlib
import io
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

import config  # noqa: E402
from data import dataset as D  # noqa: E402

COLS = ["f1", "f2", "has_book", "const"]
PAIRS = [f"P{i:02d}USDT" for i in range(12)]
G = 400
SEQ = 8
HORIZONS = [5, 10]                 # 1 and 2 bars at 5m
KEYS = ["5", "10"]
T0 = pd.Timestamp("2025-12-13 00:00", tz="UTC")
GRID = pd.date_range(T0, periods=G, freq="5min")
LISTED_AT = {9: 60, 10: 90, 11: 130}     # pair index -> first bar
MISSING = {0: 30, 11: 200}               # pair index -> a bar with no row
SPLIT_BAR = 300
SPLIT_ISO = GRID[SPLIT_BAR].strftime("%Y-%m-%dT%H:%M:%SZ")


def _frames():
    rng = np.random.default_rng(28)
    market = rng.normal(0, 0.003, G)
    out = {}
    for i, p in enumerate(PAIRS):
        own = rng.normal(0, 0.002, G)
        close = 100.0 * (1 + i) * np.exp(np.cumsum(market + own))
        df = pd.DataFrame(
            {
                "f1": rng.normal(5.0 * i, 1.0 + i, G),
                "f2": rng.normal(-1.0, 0.5, G) + 0.01 * np.arange(G),
                "has_book": (np.arange(G) >= 100).astype(float),
                "const": 3.0,
                "close": close,
            },
            index=GRID,
        )
        df = df.iloc[LISTED_AT.get(i, 0):]
        if i in MISSING:
            df = df.drop(index=GRID[MISSING[i]])
        out[p] = df
    return out


FRAMES = _frames()


def _fake_frame(pair, candle_interval, max_rows=None, feature_cols=None):
    return FRAMES[pair][list(feature_cols) + ["close"]].copy()


D.build_feature_frame = _fake_frame


def _quiet(fn, *a, **k):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        out = fn(*a, **k)
    return out, buf.getvalue()


def _per_pair():
    b, _ = _quiet(D.build_m2_index_bundle, pairs=PAIRS, seq_len=SEQ, horizons_minutes=HORIZONS,
                  candle_interval="5m", feature_cols=COLS)
    return b


def _normalised_per_pair():
    b = _per_pair()
    ns = D.split_at_ns(SPLIT_ISO)
    tr, _va = D.split_at_indices(b.times, ns)
    stats, _ = _quiet(D.fit_norm_from_bundle, b, tr)
    _quiet(D.apply_norm_to_bundle, b, stats)
    return b, stats, ns


def _basket():
    b, stats, ns = _normalised_per_pair()
    bk, line = _quiet(D.build_basket_bundle, b, ns)
    return b, stats, ns, bk, line


def _hand(b):
    """time -> list of (series, row) for the members at that time."""
    at = {}
    for ser in b.series:
        for r, t in enumerate(ser.times):
            at.setdefault(int(t), []).append((ser, r))
    return at


def test_defaults_off_and_per_pair_untouched():
    assert config.BASKET == 0 and config.SPLIT_AT == "" and config.BASKET_MIN_MEMBERS == 9
    fresh = _per_pair()
    b, _stats, ns = _normalised_per_pair()
    before = (b.pair_i.copy(), b.t_i.copy(), b.times.copy(),
              [s.feats.copy() for s in b.series], [dict((k, v.copy()) for k, v in s.labels.items()) for s in b.series])
    _quiet(D.build_basket_bundle, b, ns)
    assert np.array_equal(b.pair_i, before[0]) and np.array_equal(b.t_i, before[1]) and np.array_equal(b.times, before[2])
    for s, f, lab in zip(b.series, before[3], before[4]):
        assert np.array_equal(s.feats, f)
        assert all(np.array_equal(s.labels[k], lab[k]) for k in KEYS)
    # and the per-pair sample index is what a bundle built with no basket call holds
    assert np.array_equal(fresh.pair_i, b.pair_i) and np.array_equal(fresh.t_i, b.t_i)
    assert len(b.series) == 12 and b.meta["n_samples"] == int(b.pair_i.shape[0])


def test_column_is_hand_mean_of_zscored_members():
    b, _stats, _ns, bk, _ = _basket()
    ser = bk.series[0]
    assert ser.pair == "BASKET" and len(bk.series) == 1
    at = _hand(b)
    for row, t in enumerate(ser.times):
        members = at[int(t)]
        hand = np.mean([s.feats[r].astype(np.float64) for s, r in members], axis=0)
        assert np.allclose(ser.feats[row], hand, atol=1e-6), (row, ser.feats[row], hand)
    # before the first listing the mean is over the nine pairs that exist
    t10 = int(GRID[10].value)
    assert len(at[t10]) == 9 and {s.pair for s, _ in at[t10]} == set(PAIRS[:9])


def test_membership_steps_and_the_thin_bar():
    _b, _stats, _ns, bk, line = _basket()
    info, ser = bk.meta["basket"], bk.series[0]
    fmt = lambda i: GRID[i].strftime("%Y-%m-%d %H:%M")  # noqa: E731
    assert info["first_bar_with_n_members"] == {9: fmt(0), 10: fmt(60), 11: fmt(90), 12: fmt(130)}, info
    assert info["bars_dropped_under_min"] == 1 and info["n_bars"] == G - 1
    assert int(GRID[30].value) not in set(ser.times.tolist())          # eight members → not a basket bar
    assert int(GRID[200].value) in set(ser.times.tolist())             # eleven members → kept
    assert info["members"] == PAIRS and info["min_members"] == 9 and info["weighting"] == "equal"
    assert line.startswith("Basket: BASKET") and "dropped under 9: 1" in line
    assert f"val samples {info['val_samples']:,}" in line and line.count("\n") == 1


def test_label_is_the_band_on_the_mean_forward_return():
    b, _stats, _ns, bk, _ = _basket()
    ser = bk.series[0]
    at = _hand(b)
    th = b.meta["flat_thresholds"]
    seen, lacking, expect_idx = set(), 0, []
    for row, t in enumerate(ser.times):
        members = at[int(t)]
        lacks = any(s.labels[k][r] < 0 for s, r in members for k in KEYS)
        lacking += lacks
        if not lacks and row >= SEQ:
            expect_idx.append(row)
        for k in KEYS:
            if lacks:
                assert ser.labels[k][row] == -1
                continue
            r_hand = float(np.mean([np.float64(s.returns[k][r]) for s, r in members]))
            assert abs(float(ser.returns[k][row]) - np.float32(r_hand)) < 1e-9
            y = 2 if r_hand > th[k] else (0 if r_hand < -th[k] else 1)
            assert ser.labels[k][row] == y, (row, k, r_hand, ser.labels[k][row])
            seen.add((k, y))
    assert seen == {(k, y) for k in KEYS for y in (0, 1, 2)}, seen     # every class planted
    assert lacking >= 2                                                 # the tail lacks a forward return
    assert bk.t_i.tolist() == expect_idx and np.array_equal(bk.times, ser.times[expect_idx])
    assert bk.pair_i.tolist() == [0] * len(expect_idx) and bk.meta["n_samples"] == len(expect_idx)


def test_split_at_reproduces_a_boundary():
    want = pd.Timestamp("2025-12-14 09:40", tz="UTC").value
    assert D.split_at_ns("2025-12-14T09:40:00Z") == want
    assert D.split_at_ns("2025-12-14 09:40") == want                    # a naive stamp is UTC
    assert D.split_at_ns("2025-12-14T13:40:00+04:00") == want
    # twelve pairs' samples at the boundary timestamp all land in validation — never cut in two
    times = np.array([want - 300_000_000_000] * 12 + [want] * 12 + [want + 300_000_000_000] * 12, dtype=np.int64)
    rng = np.random.default_rng(0)
    perm = rng.permutation(times.shape[0])
    tr, va = D.split_at_indices(times[perm], want)
    assert tr.shape[0] == 12 and va.shape[0] == 24
    assert times[perm][tr].max() < want and times[perm][va].min() == want
    # on the basket: the first validation sample is the split bar itself
    _b, _stats, ns, bk, _ = _basket()
    tr, va = D.split_at_indices(bk.times, ns)
    assert bk.times[va].min() == GRID[SPLIT_BAR].value and bk.times[tr].max() == GRID[SPLIT_BAR - 1].value
    info = bk.meta["basket"]
    assert info["train_samples"] == tr.shape[0] and info["val_samples"] == va.shape[0]
    assert info["val_members_per_sample"] == {12: va.shape[0]}


def test_second_zscore_and_the_rebuild_from_stored_statistics():
    _b, member_stats, ns, bk, _ = _basket()
    tr, _va = D.split_at_indices(bk.times, ns)
    raw = bk.series[0].feats.copy()
    stats, _ = _quiet(D.fit_norm_from_bundle, bk, tr)
    _quiet(D.apply_norm_to_bundle, bk, stats)
    ser = bk.series[0]
    ci = COLS.index("const")
    assert ci in stats["BASKET"]["degenerate_cols"] and np.all(ser.feats[:, ci] == 0.0)
    # fitted on the training bars only: the block the fit reads has mean 0 and sd 1
    t_hi = int(bk.t_i[tr].max()) + 1
    t_lo = max(0, int(bk.t_i[tr].min()) - SEQ)
    for name in ("f1", "f2"):
        c = COLS.index(name)
        assert abs(float(ser.feats[t_lo:t_hi, c].mean())) < 1e-4, name
        assert abs(float(ser.feats[t_lo:t_hi, c].std()) - 1.0) < 1e-3, name
        hand = (raw[:, c] - np.float32(stats["BASKET"]["mean"][c])) / np.float32(stats["BASKET"]["std"][c])
        assert np.allclose(ser.feats[:, c], hand, atol=1e-6)
    # eval's path: a fresh per-pair bundle, the STORED statistics, the same series
    again = _per_pair()
    _quiet(D.apply_norm_to_bundle, again, member_stats)
    bk2, _ = _quiet(D.build_basket_bundle, again, ns)
    _quiet(D.apply_norm_to_bundle, bk2, stats)
    assert np.array_equal(bk2.series[0].feats, ser.feats)
    assert np.array_equal(bk2.t_i, bk.t_i) and np.array_equal(bk2.times, bk.times)
    assert all(np.array_equal(bk2.series[0].labels[k], ser.labels[k]) for k in KEYS)
    assert all(np.array_equal(bk2.series[0].returns[k], ser.returns[k]) for k in KEYS)


def test_lazy_dataset_serves_the_basket_window():
    _b, _stats, ns, bk, _ = _basket()
    _tr, va = D.split_at_indices(bk.times, ns)
    ds = D.LazyMultiHorizonDataset(bk, va, KEYS, label_set="eval")
    ser = bk.series[0]
    for i in (0, len(ds) - 1):
        x, y = ds[i]
        t = int(bk.t_i[va[i]])
        assert x.shape == (SEQ, len(COLS)) and np.array_equal(x.numpy(), ser.feats[t - SEQ:t])
        for k in KEYS:
            assert int(y[k]) == int(ser.labels[k][t])
            assert abs(float(y[f"ret_{k}"]) - float(ser.returns[k][t])) < 1e-12
        assert int(y["__pair_idx"]) == 0
    assert ser.close.shape[0] == ser.feats.shape[0] and np.all(ser.close > 0)


def test_refusals():
    b, _stats, ns = _normalised_per_pair()
    old = D.LABEL_MODE
    D.LABEL_MODE = "volnorm"
    try:
        D.build_basket_bundle(b, ns)
    except SystemExit as e:
        assert "LABEL_MODE=fixed" in str(e)
    else:
        raise AssertionError("a non-fixed label mode must be refused")
    finally:
        D.LABEL_MODE = old
    b.series[3].times = b.series[3].times[::-1].copy()
    try:
        D.build_basket_bundle(b, ns)
    except SystemExit as e:
        assert "strictly increasing" in str(e)
    else:
        raise AssertionError("unordered bar times must be refused")


if __name__ == "__main__":
    fns = (test_defaults_off_and_per_pair_untouched, test_column_is_hand_mean_of_zscored_members,
           test_membership_steps_and_the_thin_bar, test_label_is_the_band_on_the_mean_forward_return,
           test_split_at_reproduces_a_boundary, test_second_zscore_and_the_rebuild_from_stored_statistics,
           test_lazy_dataset_serves_the_basket_window, test_refusals)
    for fn in fns:
        fn()
        print(f"ok  {fn.__name__}")
    print(f"{len(fns)} passed")
