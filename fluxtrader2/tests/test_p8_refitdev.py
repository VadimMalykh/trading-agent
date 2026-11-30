"""R105's harness (`ft2/refitdev.py`) on planted cells: the two statistics by hand, the keep rule, the three labels, the embargo of a training
cell, the ladder end to end with a planted new input (kept) and a resumed run, the guard. No market file."""
import dataclasses
import json

import numpy as np
import pandas as pd
import pytest

from ft2 import allgbm as ag
from ft2 import backtest as bt
from ft2 import refit, refitdev as rd

FEATS = [*ag.R89_FEATURES, *refit.CANDLE_BUILT, *refit.SIZE_COST]
STARTS = {"pre": "2022-01-01", "f12": "2023-01-01", "f34": "2024-01-01", "f5": "2025-01-01"}


def cells(tag, start, days=40, n=30, seed=0, new=0.8, fund=0.0):
    rng = np.random.default_rng(seed)
    grid = pd.date_range(start, periods=days * 24, freq="h", tz="UTC")
    X = rng.uniform(0, 1, (len(grid), n, len(FEATS))).astype(np.float32)
    raw = 0.3 * (X[:, :, FEATS.index("ret_1d")] - 0.5) + new * (X[:, :, FEATS.index("secrel_1d")] - 0.5) + rng.normal(0, 0.5, (len(grid), n))
    sigh = np.full(raw.shape, 100.0)
    y = raw * 100.0
    z = np.clip(y / sigh, -5, 5)
    sc = np.ones(raw.shape, dtype=bool)
    return rd.Cells(tag, grid, [f"N{i:02d}USDT" for i in range(n)], FEATS, sc, sc.copy(), z, y, sigh, np.full(raw.shape, fund), X[sc].reshape(-1, len(FEATS)))


def world(**kw):
    C = {t: cells(t, s, seed=i, **kw) for i, (t, s) in enumerate(STARTS.items())}
    C |= {f"n_{t}": cells(f"n_{t}", s, seed=10 + i, **kw) for i, (t, s) in enumerate(STARTS.items())}
    return C


@pytest.fixture
def small(tmp_path, monkeypatch):
    monkeypatch.setattr(rd, "OUT", tmp_path)
    monkeypatch.setattr(rd, "JOBS", 1)
    monkeypatch.setitem(ag.PARAMS, "n_estimators", 30)
    monkeypatch.setitem(ag.PARAMS, "min_child_samples", 200)
    monkeypatch.setitem(rd.BIG, "n_estimators", 40)
    return tmp_path


def test_the_daily_ic_averages_to_the_folds_ic_and_the_paired_mean_is_the_difference_of_two_ics():
    c = cells("f5", "2025-01-01")
    rng = np.random.default_rng(1)
    f1 = c.label("r87") * 0.2 + rng.normal(0, 1, len(c.gi))
    f2 = rng.normal(0, 1, len(c.gi))
    d1, d2 = rd.day_ic(c, f1), rd.day_ic(c, f2)
    assert len(d1) == 40 and np.nanmean(d1) == pytest.approx(ag.ic_row(c.spread(f1), c.z, c.day)["ic"], abs=1e-12)
    assert np.nanmean(d1 - d2) == pytest.approx(ag.ic_row(c.spread(f1), c.z, c.day)["ic"] - ag.ic_row(c.spread(f2), c.z, c.day)["ic"], abs=1e-12)


def test_the_tenth_statistic_by_hand_on_one_midnight_bar():
    c = cells("f5", "2025-01-01", days=2, n=20, fund=0.0)
    c.fund[:] = 0.0
    c.fund[0, 3], c.fund[0, 7] = 4.0, -2.0
    f = np.tile(np.arange(20, dtype=float), (len(c.grid), 1))
    f[0, 3], f[0, 7] = -5.0, -4.0                               # the two lowest of twenty at the first midnight bar
    out = rd.day_tenth(c, f[c.gi, c.ni])
    r = np.expm1(c.y[0] / 1e4) * 1e4
    by_hand = np.mean([-r[i] + (r.sum() - r[i]) / 19 + c.fund[0, i] for i in (3, 7)])
    assert out[0] == pytest.approx(by_hand, abs=1e-9) and len(out) == 2
    c.y[24, 0] = np.nan                                         # the second midnight: a member without the move is neither picked nor in the basket
    out = rd.day_tenth(c, f[c.gi, c.ni])
    r = np.expm1(c.y[24] / 1e4) * 1e4
    assert out[1] == pytest.approx(-r[1] + (np.nansum(r) - r[1]) / 18, abs=1e-9)       # 19 cells → ⌊19 / 10⌋ = 1: the lowest forecast with a move


def test_the_keep_rule_needs_the_t_and_the_folds():
    row = {"t": 2.1, "folds_positive": 2}
    assert rd.kept(row, 2.00, 2) and not rd.kept(row, 2.24, 2) and not rd.kept({**row, "folds_positive": 1}, 2.00, 2) and not rd.kept({"t": np.nan, "folds_positive": 3}, 2.00, 2)
    assert rd.T_KEEP == 2.00 and rd.T_KEEP_S4 == 2.24 and rd.NW_LAGS == 2 and rd.BIG == {"n_estimators": 600, "num_leaves": 31} and rd.EMBARGO == pd.Timedelta(days=2)


def test_the_three_labels():
    c = cells("f5", "2025-01-01", days=3, n=25, fund=0.0)
    c.scorable[5, 2] = False
    c.gi, c.ni = np.nonzero(c.scorable)
    c.Xs = c.Xs[: len(c.gi)]
    r87, net, tenth = c.label("r87"), c.label("net"), c.label("tenth")
    assert np.allclose(r87, ag.centre(c.z, c.cell)[c.gi, c.ni]) and np.array_equal(r87, net)          # no funding: the net label IS R87's
    t = c.spread(tenth)
    assert (np.nansum(t, 1) == np.where(np.arange(len(c.grid)) == 5, 24 // 10, 25 // 10)).all() and np.isnan(t[5, 2])
    lowest = np.argsort(np.where(c.scorable[0], ag.centre(c.z, c.cell)[0], np.inf))[:2]
    assert set(np.flatnonzero(t[0] == 1)) == set(lowest)
    c2 = cells("f5", "2025-01-01", days=3, n=25, fund=0.0)
    c2.fund[:, 0] = 50.0                                        # one name pays 50 bps over each label: its move net of it is half a sigma lower
    zn = np.clip((c2.y - c2.fund) / c2.sigh, -5, 5)
    assert np.allclose(c2.label("net"), ag.centre(zn, c2.cell)[c2.gi, c2.ni]) and not np.allclose(c2.label("net"), c2.label("r87"))


def test_a_training_cells_label_ends_two_days_before_the_scored_fold_and_the_recipe_chooses_lists_and_inputs():
    C = world(days=10)
    C["f12"] = cells("f12", "2022-01-08", days=10, seed=5)          # overlaps the end of `pre`: the embargo must cut
    r = rd.Recipe()
    X, y, n = rd.train_set(C, r, ("pre",), C["f12"].grid[0] - rd.EMBARGO)
    last_ok = C["f12"].grid[0] - rd.EMBARGO - pd.Timedelta(minutes=5 * (bt.LATENCY + ag.HOLD))
    assert n == {"pre": int((C["pre"].grid <= last_ok).sum()) * 30} and X.shape == (len(y), 33)
    assert rd.train_tags(dataclasses.replace(r, next60=True), ("pre", "f12")) == ["pre", "f12", "n_pre", "n_f12"]
    assert rd.train_tags(dataclasses.replace(r, next60=True, pre=False), ("pre", "f12")) == ["f12", "n_f12"]
    assert len(dataclasses.replace(r, s2=True).inputs()) == 39 and len(dataclasses.replace(r, s2=True, s3=True).inputs()) == 43 and dataclasses.replace(r, s3=True).inputs()[33:] == list(refit.SIZE_COST)
    assert dataclasses.replace(r, big=True).params()["num_leaves"] == 31 and dataclasses.replace(r, label="tenth").params()["objective"] == "binary" and r.params()["n_estimators"] == ag.PARAMS["n_estimators"]
    _, _, strict = rd.train_set(C, r, ("f5",), C["f5"].grid[-1] + pd.Timedelta(minutes=5 * (bt.LATENCY + ag.HOLD)), strict=True)
    assert strict["f5"] == (len(C["f5"].grid) - 1) * 30             # strictly before: the last bar's label ends AT the instant


def test_the_ladder_keeps_a_planted_new_input_leaves_an_identical_label_out_and_resumes_without_refitting(small):
    C = world()
    saved = []
    state = rd.ladder(C, None, lambda s: saved.append(json.loads(json.dumps(s, default=str))))
    steps = {s["step"]: s for s in state["steps"]}
    assert list(steps) == ["S1", "S2", "S3", "S4", "S5", "S6"] and steps["S1"]["walks"] == ["W2", "W3"] and steps["S4"]["t_bar"] == 2.24
    assert steps["S2"]["kept"] == "+ six candle-built" and state["recipe"]["s2"] and steps["S2"]["candidates"]["+ six candle-built"]["t"] > 5
    a = steps["S4"]["candidates"]["(a) label net of funding"]
    assert a["mean"] == 0.0 and not a["passes"]                  # no funding planted: the same label, the same forecast, nothing to keep
    assert steps["S3"]["against"] == rd.Recipe(pre=state["recipe"]["pre"], s2=True).key()          # a kept step is in the recipe the next is compared against
    n_fits = len(list((small / "fc").glob("*.npy")))
    assert n_fits == len(state["fits"]) and n_fits >= 17
    half = {"steps": saved[2]["steps"], "fits": saved[2]["fits"]}                                  # a run killed after S3
    again = rd.ladder(C, half, None)
    assert again["recipe"] == state["recipe"] and [s["kept"] for s in again["steps"]] == [s["kept"] for s in state["steps"]]
    assert len(list((small / "fc").glob("*.npy"))) == n_fits                                      # nothing was fitted twice
    tab = rd.table(state)
    assert list(tab["step"]) == ["S1", "S2", "S3", "S4", "S4", "S5", "S6"] and (tab["verdict"] == "KEPT").sum() == sum(s["kept"] is not None for s in state["steps"])
    fin = rd.final_fit(C, rd.Recipe(**state["recipe"]))
    assert fin["train_cells"] == sum(fin["by_build"].values()) and (small / "model.txt").exists() and len(fin["inputs"]) >= 39


def test_the_guard_refuses_a_draft_a_missing_block_and_a_second_run(tmp_path, monkeypatch):
    plan, reads = tmp_path / "PLAN.md", tmp_path / "reads.csv"
    monkeypatch.setattr(bt, "PLAN", plan)
    monkeypatch.setattr(bt, "READS", reads)
    plan.write_text("### R104 — x\n")
    with pytest.raises(SystemExit, match="no '### R105 ' block"):
        rd._guard()
    plan.write_text("### R105 — DRAFT of the ladder\n")
    with pytest.raises(SystemExit, match="DRAFT"):
        rd._guard()
    plan.write_text("### R105 — the refit's RECIPE (REGISTERED)\n")
    rd._guard()
    pd.DataFrame({"read_at": ["x"], "registration": ["R105"], "fold": ["PRE"], "strategy": ["s"], "params": ["{}"]}).to_csv(reads, index=False)
    with pytest.raises(SystemExit, match="run once"):
        rd._guard()


def test_the_frozen_file_and_recipe_are_the_run_of_2026_11_29():
    import hashlib
    assert hashlib.md5(rd.MODEL_FILE.read_bytes()).hexdigest() == rd.MODEL_MD5 == "656ad82839a772ee60a5ace7c3ac05af"
    assert hashlib.md5(rd.RECIPE_FILE.read_bytes()).hexdigest() == rd.RECIPE_MD5
    r = json.loads(rd.RECIPE_FILE.read_text())
    assert r["kept_steps"] == [] and r["inputs"] == ag.R89_FEATURES and r["model_md5"] == rd.MODEL_MD5 and r["train_cells"] == 2_396_570
    assert rd.Recipe(**r["recipe"]) == rd.Recipe() and r["training_lists"] == ["pre", "f12", "f34", "f5"]
    import lightgbm as lgb
    assert lgb.Booster(model_file=str(rd.MODEL_FILE)).num_feature() == 33
