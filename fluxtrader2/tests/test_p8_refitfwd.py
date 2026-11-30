"""R106's code (`ft2/refitfwd.py`) on planted frames: the guard's order, the file scored by name, the paired daily IC, the two books'
shared position-days and paired difference. No market file, no F6 bar."""
import json

import numpy as np
import pandas as pd
import pytest

from ft2 import allbook as ab
from ft2 import allgbm as ag
from ft2 import backtest as bt
from ft2 import refitdev as rd
from ft2 import refitfwd as fw

U = lambda s: pd.Timestamp(s, tz="UTC")      # noqa: E731


def test_the_guard_wants_the_block_f6_ended_the_four_reads_before_it_and_no_row_of_its_own(tmp_path, monkeypatch):
    plan, reads = tmp_path / "PLAN.md", tmp_path / "reads.csv"
    monkeypatch.setattr(bt, "PLAN", plan)
    monkeypatch.setattr(bt, "READS", reads)
    plan.write_text("### R106 — DRAFT rows\n")
    with pytest.raises(SystemExit, match="DRAFT"):
        fw.guard()
    plan.write_text("### R106 — R105's file on F6 as DESCRIBED rows (REGISTERED)\n")
    monkeypatch.setattr(ab, "F6_END", pd.Timestamp.now("UTC") + pd.Timedelta(days=1))
    with pytest.raises(SystemExit, match="after F6's last bar"):
        fw.guard()
    monkeypatch.setattr(ab, "F6_END", pd.Timestamp.now("UTC") - pd.Timedelta(days=1))
    row = lambda regs: pd.DataFrame({"read_at": "x", "registration": regs, "fold": "F6", "strategy": "s", "params": "{}"}).to_csv(reads, index=False)      # noqa: E731
    row(["R91", "R93", "R98"])
    with pytest.raises(SystemExit, match=r"no \(R99, F6\) row"):
        fw.guard()
    row(["R91", "R93", "R98", "R99"])
    fw.guard()                                                   # the frozen file's md5 is checked too: it is the repo's
    monkeypatch.setattr(rd, "MODEL_MD5", "0" * 32)
    with pytest.raises(SystemExit, match="not R105's frozen file"):
        fw.guard()
    monkeypatch.undo()
    assert fw.FIRST == ("R91", "R93", "R98", "R99") and fw.STOP == 0.20 and fw.REG == "R106"


def test_the_file_is_scored_by_input_name_on_the_scorable_cells_and_saved_as_a_forecast(tmp_path):
    rng = np.random.default_rng(0)
    grid = pd.date_range("2026-10-01", periods=6, freq="h", tz="UTC")
    names = ["AUSDT", "BUSDT", "CUSDT"]
    order = [*ag.R89_FEATURES[::-1], "extra_one"]                                 # the build's columns in another order, one more
    X = rng.uniform(0, 1, (len(grid), len(names), len(order))).astype(np.float32)
    sc = np.ones((len(grid), len(names)), dtype=bool)
    sc[2, 1] = False
    B = {"src_of": [("s", k) for k in order], "X": X, "scorable": sc, "grid": grid, "names": names, "z": rng.normal(0, 1, sc.shape)}
    p = fw.forecast_file(B, tmp_path / "fc.parquet")
    o = pd.read_parquet(p)
    assert len(o) == sc.sum() and list(o.columns) == ["t", "symbol", "f", "z"]
    import lightgbm as lgb
    cols = [order.index(k) for k in ag.R89_FEATURES]
    want = lgb.Booster(model_file=str(rd.MODEL_FILE)).predict(X[0, 0][cols][None, :])[0]
    got = o[(pd.to_datetime(o["t"], utc=True) == grid[0]) & (o["symbol"] == "AUSDT")]["f"].iloc[0]
    assert got == pytest.approx(want, abs=1e-12)


def _fc(seed, days=30, n=20, k=0.3):
    rng = np.random.default_rng(seed)
    t = pd.date_range("2026-10-01", periods=days * 24, freq="h", tz="UTC")
    z = np.random.default_rng(99).normal(0, 1, (len(t), n))                       # the same outcome under every forecast
    f = k * z + rng.normal(0, 1, z.shape)
    return pd.DataFrame({"t": np.repeat(t.to_numpy(), n), "symbol": np.tile([f"N{i:02d}USDT" for i in range(n)], len(t)), "f": f.ravel(), "z": z.ravel()})


def test_the_paired_daily_ic_is_the_difference_of_the_two_files_ics_and_zero_against_itself():
    mine, other = _fc(1, k=0.4), _fc(2, k=0.1)
    r = fw.ic_rows(mine, {"same": mine.copy(), "weaker": other, "fewer": other.iloc[:-5]})
    f, z, day, _ = fw._wide(mine)
    assert r["this_file"]["ic"] == pytest.approx(ag.ic_row(f, z, day)["ic"]) and fw.daily_ic(mine).mean() == pytest.approx(r["this_file"]["ic"], abs=1e-12)
    assert r["paired"]["same"]["mean"] == 0.0 and r["paired"]["same"]["same_cells"]
    w = r["paired"]["weaker"]
    assert w["mean"] == pytest.approx(r["this_file"]["ic"] - w["their_ic"], abs=1e-12) and w["mean"] > 0 and w["t"] > 2 and w["days"] == 30
    assert not r["paired"]["fewer"]["same_cells"]


def _fills(rows):
    return pd.DataFrame([{"symbol": s, "t": U(d), "entry_t": U(d) + pd.Timedelta(minutes=5), "exit_t": U(d) + pd.Timedelta(minutes=5) + pd.Timedelta(days=n), "net_bps": x, "hedged_net_bps": x}
                         for s, d, n, x in rows])


def test_the_shared_position_days_and_the_two_books_paired_by_entry_day():
    mine = _fills([("AUSDT", "2026-10-01", 2, 10.0), ("BUSDT", "2026-10-01", 1, 30.0), ("CUSDT", "2026-10-02", 1, -20.0)] + [("AUSDT", f"2026-10-{d:02d}", 1, 8.0) for d in range(5, 28)])
    theirs = _fills([("AUSDT", "2026-10-02", 1, 5.0), ("DUSDT", "2026-10-01", 1, 0.0), ("CUSDT", "2026-10-02", 1, -20.0)] + [("AUSDT", f"2026-10-{d:02d}", 1, 2.0) for d in range(5, 28)])
    assert fw.position_days(mine) >= {("AUSDT", U("2026-10-01")), ("AUSDT", U("2026-10-02")), ("BUSDT", U("2026-10-01"))}
    assert fw.shared_share(mine, theirs) == pytest.approx((1 + 1 + 23) / (2 + 1 + 1 + 23))      # A's second day, C's day, the 23 later days
    p = fw.paired_books(mine, theirs)
    d = [(10.0 + 30.0) / 2 - 0.0, -20.0 - (5.0 - 20.0) / 2] + [6.0] * 23
    assert p["days"] == 25 and p["mean"] == pytest.approx(np.mean(d))
    assert json.dumps(p)                                         # plain numbers: the rows are written as JSON
