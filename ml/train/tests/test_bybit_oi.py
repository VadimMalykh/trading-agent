"""X27 (NEXT_TRAINING_PLAN §2) — Bybit's open interest summed into the loader's series, on
planted data, without a database.

Runs in either image: `./scripts/m3.sh tests/test_bybit_oi.py` (ml_analysis) or
`docker compose --profile ml run --rm --no-deps ml_trainer python tests/test_bybit_oi.py`.

What it asserts:
  1. BYBIT_OI unset: the loader returns today's series, row for row.
  2. The sum is as-of with the 5-minute shift: a Bybit row stamped T is absent from a
     Binance row at T + 4:59 and present at T + 5:00; rows and their order are unchanged.
  3. The archive -> collector seam holds, and both sides of it carry the sum.
  4. A hole in Bybit's series (under 24 h) carries the last known value forward.
  5. All or nothing: a pair whose Bybit history starts late, lacks > 1 % of its stamps or
     has a hole over 24 h is Binance's series exactly.
  6. BYBIT_OI without the archive at shift 5 is refused.
  7. The parquet builder keeps a pair's leading zero rows (a contract at its listing) and
     refuses a zero after the first positive row, a negative and a missing value.
"""
import contextlib
import io
import os
import sys
import tempfile

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

from data import db  # noqa: E402

SYM = "TESTUSDT"
M5 = pd.Timedelta(minutes=5)
T0 = pd.Timestamp("2026-07-01 00:00", tz="UTC")
TMP = tempfile.mkdtemp()


def _archive(n=600):
    """Binance's archive as published: stamp = bucket START. Values 1000, 1001, ..."""
    return pd.DataFrame({"symbol": SYM, "ts": T0 + np.arange(n) * M5, "open_interest": 1000.0 + np.arange(n)})


def _bybit(n=700, start=T0 - 50 * M5, drop=()):
    """Bybit rows stamped on the 5-minute grid; value 5000 + 10·k identifies the row."""
    d = pd.DataFrame({"symbol": SYM, "ts": start + np.arange(n) * M5, "open_interest": 5000.0 + 10.0 * np.arange(n)})
    return d.drop(index=list(drop)).reset_index(drop=True)


def _set(archive, bybit, collector=None, shift=5.0, bybit_shift=5.0):
    ap, bp = os.path.join(TMP, "metrics_um_5m_aaaaaaaa.parquet"), os.path.join(TMP, "bybit_oi_5m_bbbbbbbb.parquet")
    if archive is not None:
        archive.to_parquet(ap)
    if bybit is not None:
        bybit.to_parquet(bp)
    db.ARCHIVE_OI = ap if archive is not None else ""
    db.ARCHIVE_OI_SHIFT_MIN = float(shift)
    db.BYBIT_OI = bp if bybit is not None else ""
    db.BYBIT_OI_SHIFT_MIN = float(bybit_shift)
    db._archive_oi_cache = db._bybit_oi_cache = None
    empty = pd.DataFrame({"ts": pd.Series([], dtype="datetime64[ns, UTC]"), "open_interest": pd.Series([], dtype=float)})
    db._read_sql = lambda sql, params=None: (empty if collector is None else collector).copy()


def _load():
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        out = db.load_open_interest(SYM)
    return out, buf.getvalue()


def test_unset_is_todays_series():
    _set(_archive(), None)
    base, log = _load()
    assert "Bybit OI" not in log and db.bybit_oi_sha() is None
    _set(_archive(), _bybit())
    summed, log = _load()
    assert "Bybit OI: TESTUSDT summed 600 rows" in log and "sha8=bbbbbbbb, shift_min=5" in log
    assert list(summed["ts"]) == list(base["ts"])
    assert (summed["open_interest"] > base["open_interest"]).all()
    _set(_archive(), None)
    again, _ = _load()
    assert again.equals(base)
    print("PASS unset: the loader's series is untouched, row for row")


def test_asof_with_the_shift():
    # Collector polls at true time, placed around one Bybit stamp T.
    T = T0 + 300 * M5
    polls = pd.DataFrame({"ts": [T + pd.Timedelta(seconds=s) for s in (299, 300, 599, 600)],
                          "open_interest": [1.0, 2.0, 3.0, 4.0]})
    by = _bybit()
    _set(_archive(n=250), by, collector=polls)
    out, _ = _load()
    tail = out.tail(4).reset_index(drop=True)
    assert list(tail["ts"]) == list(polls["ts"])
    val = lambda stamp: float(by.loc[by["ts"] == stamp, "open_interest"].iloc[0])  # noqa: E731
    got = (tail["open_interest"] - polls["open_interest"]).to_numpy()
    # T + 4:59 -> the row stamped T − 5 min; T + 5:00 -> the row stamped T; likewise one bar on.
    assert np.allclose(got, [val(T - M5), val(T), val(T), val(T + M5)]), got
    print("PASS as-of: a Bybit row stamped T is absent at T + 4:59 and present at T + 5:00")


def test_seam_and_both_sides_summed():
    arch = _archive(n=400)
    c0 = T0 + 200 * M5 + pd.Timedelta(seconds=90)
    polls = pd.DataFrame({"ts": pd.date_range(c0, periods=300, freq="60s"), "open_interest": 7.0})
    _set(arch, None, collector=polls)
    base, _ = _load()
    _set(arch, _bybit(), collector=polls)
    out, log = _load()
    assert list(out["ts"]) == list(base["ts"]) and out["ts"].is_monotonic_increasing
    n_arch = int((base["ts"] < c0).sum())
    assert 0 < n_arch < len(base) and f"{n_arch} archive rows" in log
    add = (out["open_interest"] - base["open_interest"]).to_numpy()
    assert (add[:n_arch] >= 5000).all() and (add[n_arch:] >= 5000).all()
    assert (np.diff(add) >= 0).all()                       # the planted Bybit series only rises
    print("PASS seam: archive rows before the collector's first, the collector's after; both summed")


def test_carry_forward_across_a_hole():
    _set(_archive(n=2000), _bybit(n=2100, drop=range(100, 112)))   # 1 hour, 0.6 % of the window
    out, log = _load()
    assert "summed" in log and "longest gap 1.1 h" in log, log
    full = _bybit(n=2100)
    held = float(full["open_interest"].iloc[99])
    known_hole = out[(out["ts"] >= full["ts"].iloc[100] + M5) & (out["ts"] < full["ts"].iloc[112] + M5)]
    base = 1000.0 + ((known_hole["ts"] - M5 - T0) / M5).to_numpy()
    assert len(known_hole) == 12 and np.allclose(known_hole["open_interest"].to_numpy() - base, held)
    print("PASS hole: the last known Bybit value is carried forward")


def test_all_or_nothing():
    cases = {"starts late": (600, _bybit(start=T0 + 20 * M5)),
             "lacks more than 1 %": (600, _bybit(drop=range(60, 660, 60))),   # 10 single stamps of 600
             "a hole of 25 h": (2000, _bybit(n=2100, drop=range(400, 700)))}
    for name, (n, by) in cases.items():
        _set(_archive(n=n), None)
        base, _ = _load()
        _set(_archive(n=n), by)
        out, log = _load()
        assert "EXCLUDED" in log and "summed" not in log, (name, log)
        assert out.equals(base), name
    print("PASS all or nothing: a late start, > 1 % missing, or a hole over 24 h -> Binance's series exactly")


def test_inclusion_rule_by_hand():
    step = 300 * 10**9
    known = np.arange(0, 1000) * step
    ok, _, st = db.bybit_inclusion(known, 10 * step, 900 * step)
    assert ok and st["missing"] == 0.0 and abs(st["longest_gap_h"] - 1 / 12) < 1e-9
    assert not db.bybit_inclusion(known, -step, 900 * step)[0]                 # Binance starts first
    assert db.bybit_inclusion(known, 0, 900 * step)[0]                          # the same instant is fine
    assert not db.bybit_inclusion(np.array([], dtype=np.int64), 0, step)[0]
    holed = np.delete(known, np.arange(500, 500 + 289))                         # 24 h 05 min of stamps
    ok, reason, st = db.bybit_inclusion(holed, 0, 999 * step)
    assert not ok                                                                # 28.9 % missing fires first
    long = np.arange(0, 60000) * step
    holed = np.delete(long, np.arange(500, 500 + 289))                          # 0.48 % missing, 24.2 h
    ok, reason, st = db.bybit_inclusion(holed, 0, 59999 * step)
    assert not ok and "hole" in reason and st["missing"] < 0.01, (reason, st)
    holed = np.delete(long, np.arange(500, 500 + 287))                          # exactly 24.0 h: allowed
    assert db.bybit_inclusion(holed, 0, 59999 * step)[0]
    # A stale tail counts as a hole: Bybit ends 25 h before Binance does.
    assert not db.bybit_inclusion(long[:-300], 0, 59999 * step)[0]
    print("PASS rule: first-row, missing-share and longest-gap arithmetic")


def test_refused_without_the_archive_at_shift_5():
    for kw in ({"shift": 0.0}, {"bybit_shift": 0.0}):
        _set(_archive(), _bybit(), **kw)
        try:
            _load()
            raise AssertionError(f"not refused: {kw}")
        except ValueError as e:
            assert "BYBIT_OI needs" in str(e)
    _set(None, _bybit())
    try:
        _load()
        raise AssertionError("not refused without ARCHIVE_OI")
    except ValueError:
        pass
    _set(None, None)
    print("PASS guard: BYBIT_OI is refused without the archive at shift 5")


def test_build_zero_rows():
    from m3 import bybitoi

    def _csv(values):
        d = tempfile.mkdtemp()
        ts = (T0.value // 10**6) + np.arange(len(values)) * 300_000
        pd.DataFrame({"ts_ms": ts, "open_interest": values}).to_csv(os.path.join(d, f"{SYM}.csv"), index=False)
        open(os.path.join(d, f"{SYM}.done"), "w").write("x")
        return d, os.path.join(d, "o", "bybit_oi_5m.parquet")

    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        final = bybitoi.build(*_csv([0.0, 0.0, 7.0, 8.0]))
    got = pd.read_parquet(final)
    assert list(got["open_interest"]) == [0.0, 0.0, 7.0, 8.0], "leading zeros are kept as fetched"
    assert "2 leading zero row(s)" in buf.getvalue()
    for bad in ([5.0, 0.0, 6.0], [5.0, -1.0, 6.0], [5.0, np.nan, 6.0], [0.0, 5.0, 0.0]):
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                bybitoi.build(*_csv(bad))
            raise AssertionError(f"not refused: {bad}")
        except SystemExit as e:
            assert SYM in str(e), e
    print("PASS build: leading zeros kept, an interior zero / negative / missing value refused")


if __name__ == "__main__":
    test_unset_is_todays_series()
    test_asof_with_the_shift()
    test_seam_and_both_sides_summed()
    test_carry_forward_across_a_hole()
    test_all_or_nothing()
    test_inclusion_rule_by_hand()
    test_refused_without_the_archive_at_shift_5()
    test_build_zero_rows()
    print("PASS test_bybit_oi")
