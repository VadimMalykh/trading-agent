"""P8, R113 — the exchange's own WARNING on a name whose perpetual trades (the Monitoring Tag extended to its token, or the token's spot
delisting): the perpetual SOLD at the first 5m bar closing after the notice, held 1 and 3 days against the screener's members — does it
keep falling behind its peers? `ft2 noticeevent fingerprint|run|check` (PLAN §8 R113 is the registration, decision DN1; this file is its
code and changes nothing of it — R83's `govevent.py` with the event table swapped).

events     the FROZEN `ft2/notices_f14.csv` (decision DN1's audit, DATA.md `notices`; md5 as registered, 119 rows): symbol, kind, t0 = the
           article's release (= ts_known), fold, block, twelve, prior_tag, effective. THE GATE'S CELLS are the `tag` and `spot_delist`
           rows (73); ZECUSDT 2024-01-04 is one of the twelve — described, never a cell: 72 cells. The `perp_delist` rows are NEVER cells.
entry      the decision bar is the FIRST 5m bar that closes strictly after t0 (the bar closing at floor(t0, 5 min) + 5 min); the position is
           entered one bar later (the harness's latency) — 5 … 10 minutes after the notice.
market     ONE market, F1's start (less a pad for the run-up row) → F4's end (2026-01-01): nothing of F5 can be read. The benchmark's
           members are those of the block that holds t — `ft2/screen_members.csv` on F1+F2's days, `ft2/screen_members_f34.csv` on
           F3+F4's (the two files' blocks laid end to end; validity (3) checks each row's block against the frozen list's `block`).
label      R80's: a = what a long earns before trading costs with the funding it pays (`listing.label_at` = `horizon.labels`' number);
           b = the mean over the block's members, the name itself left out (`listing.excess`); y = a − b. A sold position earns −y.
statistic  THE GATE ON THE 10 % TRIMMED MEAN (R77's, `fundevent.bootstrap_trimmed`: k = round(0.05 n) out at each end — 4 on 72; blocks of 6
           calendar weeks, 10,000 draws, seed 113), the family-wise p two-sided over the TWO holds (288 and 864 bars); the fold condition is
           F1+F2's cells against F3+F4's (k 1 on 20, 3 on 52). The plain mean and its bootstrap beside, deciding nothing. The sign NEGATIVE.
bar        R70's: B = the mean over the cells of B_i = 2 × the name's own taker round trip on its entry day (`krevent.bars_per_event`; the
           7-day fallback, else R28's 46, counted).
rows read  first, no gate: THE RELEASE MOVE (y from the close of the last 5m bar closing at or before t0 to the entry bar — the 5 … 10
first      minutes nobody here trades) and THE RUN-UP (y over t0 − 24 h → that same last bar before t0).
validity   (0) FT2_COMMIT given, the read not made before; (1) the archive slice's fingerprint before (`fingerprint`) and after (`check`);
           (2) the list's md5 and 119 rows, every row re-derived by `notices.events()` — checked BEFORE the market is loaded; (3) exactly
           ZECUSDT 2024-01-04 described, 72 cells (tag 41, spot delisting 31), no other drop, every row's block the frozen one; (4) bars
           ≥ 95 % from t to the 3-day exit and y on every cell at both holds; (5) members ≥ 40 at both holds and on both rows read first;
           (6) the label identity with `horizon.labels` and the harness, the trimmed identity with `listing.trimmed`; (7) every decision
           bar closes strictly after its t0 (and within 5 minutes of it).
described  decides nothing: tag against spot delisting, a delisted name tagged before against one not, the halves and the half-years, per
           notice, the distribution, the money of a sold position, the harness rows, ZEC's row, the reference rows; THE PERPETUAL'S OWN
           DELISTING at 1 day only, on the rows `notices.cells` allows (the title dates the settlement, the 1-day exit before that day).
re-run     THE RE-EXECUTION `funding` (PLAN §3's rule, §8 "R113 — the re-execution `funding`", decision DO-f; `run --tag funding`): the first
           read priced 13 of its 72 cells without their funding — `funding_archive` held no settlement of those names in the hold, and a
           name without a row pays zero silently. After the Data line (`ft2 notices funding --fetch`) the read is made again exactly as
           registered into `output/listing/r113_funding/`, the first read's folder untouched, with validity (8): every cell holds ≥ 9
           settlements between its entry and its 3-day exit with no stretch over 8 hours without one, and the name's own label `a`
           differs from the first read's ONLY on cells whose settlements the table gained (the price part is the first read's to 1e-6).
           It ran VOID at (8): IDEXUSDT 2025-07-07 holds no settlement — the contract was dead at its notice, as were six other cells.
           THE RE-EXECUTION `live` (§8 "R113 — the re-execution `live`", decision DP1; `run --tag live`): the seven rows on contracts that
           did not trade in the 24 hours before their notice are NAMED OUT of the gate's cells (`LIVE_OUT`; 72 → 65 cells, tag 36, spot
           delisting 29), the list's file untouched, everything else as registered, into `output/listing/r113_live/`. Validity (9), BEFORE
           the market is loaded: `notices.activity`'s rows that did not trade are EXACTLY the seven named. Validity (8) on the 65: the
           settlements as above, every cell among the first read's saved cells and the first read's cells not in this run exactly the
           seven, the own label changed only where settlements were gained; the benchmark's and the bar's changes recorded beside. It
           tests nothing — the cell set is changed after the cells were seen: it corrects the record's numbers.
R114       THE CONFIRMATION on F5's frozen rows (PLAN §8 R114, decision DO2; `fingerprint --name r114`, `confirm`, `check --name r114`):
           `ft2/notices_f5.csv` (106 rows; 80 tag and spot-delisting rows, seven named out — five dead at the notice by validity (9), two
           before F5's first coin-member block — 73 cells), the market F5 alone, the benchmark the COIN members of F5's blocks (≥ 25),
           ONE gate hold (3 days), seed 114. GATE (A): CONFIRMED if M_trim ≤ −B, |u_trim| ≥ 2 and the trimmed means of the cells released
           before and from 2026-05-01 are both < 0 (`upgevent.confirm_verdict`). MONEY (B): the sold unit through `listing.sold_trades`
           with every cell in — the entry day's legs × 2 the name's cost row (that day's, else its latest within 7 days before; none →
           (B) void), hedged with the coin members, closed at the bar after the first 5m close at or above 2.0 × the entry price — KEEPS
           if the mean H > 0 at u ≥ 2 on the same week-block bootstrap. Validity (0): `backtest._guard(("F5",), "R114")` and the ledger
           row appended BEFORE the market is loaded — and AFTER (1), (2) and (9), which read no price: a failure of those spends nothing.
           (8): every cell's hold holds ≥ 9 settlements with no stretch over 8 h. Once: a second `confirm` is refused.
"""
from __future__ import annotations

import dataclasses
import json
import os
import sys
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

from . import backtest as bt
from . import data, fundevent, horizon, krevent, krw, listing, notices, universe
from .ceiling import BAR
from .upgevent import confirm_verdict, entries, label_pair

NAME = "r113"
REG = "R113"
DECISION = "DN1"
TITLE = "R113 — the exchange's warning notice on a name (Monitoring Tag extended / the token's spot delisting): the perpetual sold at the first bar after the notice, 1 and 3 days against the members (`ft2 noticeevent run`)"
OUT = listing.OUT                                  # output/listing
LIST = notices.LISTS["f14"]
LIST_MD5 = "aa140c9ec3d133fbe3fb76835a6d2f64"      # as frozen 2026-12-08 (commit 390f20b) and registered (PLAN §8 R113)
LIST_ROWS = 119
GATE_KINDS = ("tag", "spot_delist")                # the gate's cells; the mild notice and the hard one
OTHER_KIND = "perp_delist"                         # never a cell: described at 1 day on the rows `notices.cells` allows
GATE_ROWS = 73
CELLS = 72
KIND_CELLS = {"tag": 41, "spot_delist": 31}
FOLDS = ("F1", "F4")                               # ONE market: F1's start → F4's end
HALVES = {"F1+F2": ("F1", "F2"), "F3+F4": ("F3", "F4")}   # the fold condition's two halves
MEMBER_FILES = (None, universe.F34_MEMBERS_CSV)    # F1+F2's blocks (`universe.MEMBERS_CSV`), then F3+F4's
HOLDS = (288, 864)                                 # 1 and 3 days — the family
PERP_HOLD = 288                                    # the perpetual's own delisting: described at 1 day only
LATE = 288                                         # reference row: the entry a day later
RUNUP = 288                                        # the run-up row: t0 − 24 h → the last bar closing at or before t0
TAKER_BPS = 5.0
BLOCK_WEEKS, DRAWS, SEED = 6, 10_000, 113
TRIM_FRAC = fundevent.TRIM_FRAC                    # the 10 % trimmed mean: 5 % out at each end
MIN_MEMBERS, MIN_BARS = 40, 0.95
PAD_DAYS = 2                                       # the market from F1's start minus this (the run-up row of an early notice; the first cell is 2023-08-15)
DESCRIBED = tuple(krw.TWELVE)                      # the twelve's rows are described, never cells
EXPECTED_DESCRIBED = {("ZECUSDT", "2024-01-04 07:00:09.013000+00:00")}
EXPECTED_DROPPED: set = set()                      # any drop voids
RELEASE_LITTLE = -100.0                            # the median release move above this: the notice is not an event for the perpetual (recorded beside the verdict)
BTC = "BTCUSDT"
COUNTS = {"F5's frozen rows (`ft2/notices_f5.csv`, md5 9e95005206ab9e55360ed8ea44400c2d; untouched here)": 106, "of them tag": 50, "spot delisting": 30, "the perpetual's delisting": 26,
          "F5's tag and spot-delisting notices": 20}
DATE_COLS = ("t0", "ts_known", "release", "block", "perp_first", "effective")
Q = [0.05, 0.25, 0.5, 0.75, 0.95]
# the re-executions the plan names (§3's rule: written in §8 before the run, logged beside the first read, which stays); once per tag
REEXECUTIONS = {"funding": "decision DO-f (2026-12-09): 13 of the first read's 72 cells had no funding settlement in `funding_archive` over their hold; the missing months fetched, the read made again as registered",
                "live": "decision DP1 (2026-12-09): seven of the first read's 72 cells sat on contracts that did not trade in the 24 hours before their notice; the seven named out, the read made again on the 65 with every cell's funding in — it corrects the record and tests nothing"}
# the re-execution `live`: the rows NAMED OUT of the gate's cells (the name, the UTC day of its notice) — the contracts `notices.activity` counted dead on 2026-12-09 (PLAN §8)
LIVE_OUT = (("SRMUSDT", "2023-08-15"), ("BTSUSDT", "2023-11-27"), ("CVXUSDT", "2024-07-01"), ("SNTUSDT", "2024-07-01"), ("STPTUSDT", "2025-03-04"), ("MDTUSDT", "2025-06-05"), ("IDEXUSDT", "2025-07-07"))
LIVE_CELLS = 65
LIVE_KIND_CELLS = {"tag": 36, "spot_delist": 29}
MIN_SETTLEMENTS = 9                                # 3 days at one settlement every 8 hours
MAX_GAP_H = 8.0 + 1 / 60                           # no stretch of the hold longer than this without a settlement (a minute's slack on the stamps)
FUNDING_TABLE = "funding_archive"
FUNDING_BEFORE = "funding_archive_before_do"       # the table as the first read had it (the Data line's copy, `scripts/do_funding.sh`)
A_TOL = 1e-6                                       # bps: the name's own label against the first read's where no settlement was gained


def _days(h: int) -> str:
    return f"{h // 288}d"


# ---- the frozen events ----------------------------------------------------------------------------------------------------------
def load_events(path: Path | str | None = None, tag: str = "f14") -> pd.DataFrame:
    L = pd.read_csv(path or LIST)
    for c in DATE_COLS:
        L[c] = pd.to_datetime(L[c], utc=True, format="ISO8601")
    for c in ("member_at_t0", "twelve", "prior_tag"):
        L[c] = L[c].astype(bool)
    L["list"] = tag                                  # `notices.cells`' key to the market's end (F4's for R113's list, F5's for R114's)
    return L


def members() -> pd.DataFrame:
    """The two member files' blocks laid end to end: `listing.member_mask` takes the last block begun at or before t, so a t in F1+F2
    reads `screen_members.csv` and a t in F3+F4 `screen_members_f34.csv`. No block may be in both."""
    parts = [universe.members(p)[["block", "symbol"]] for p in MEMBER_FILES]
    shared = set(parts[0]["block"]) & set(parts[1]["block"])
    assert not shared, f"noticeevent: a member block in both files: {sorted(shared)}"
    return pd.concat(parts, ignore_index=True)


def block_at(mem: pd.DataFrame, t) -> pd.DatetimeIndex:
    starts = pd.DatetimeIndex(sorted(mem["block"].unique()))
    return starts[np.clip(starts.searchsorted(pd.DatetimeIndex(t), side="right") - 1, 0, None)]


def rederived(L: pd.DataFrame) -> dict:
    """Validity (2): every frozen row's t0, symbol and kind are what `notices.events`' rule gives from `binance_events.parquet` today."""
    try:
        E = notices.events(write=False)
    except Exception as e:                                         # noqa: BLE001 — recorded, and the validity fails
        return {"status": "MISSING", "why": str(e)[:200]}
    E = E[E["symbol"].notna()].copy()
    E["_el"] = (E["why"] != "eligible").astype(int)
    E = E.sort_values("_el").drop_duplicates(["kind", "id", "symbol"]).set_index(["kind", "id", "symbol"])
    bad = []
    for r in L.itertuples(index=False):
        k = (r.kind, int(r.id), r.symbol)
        if k not in E.index:
            bad.append({"kind": r.kind, "id": int(r.id), "symbol": r.symbol, "why": "not a candidate today"})
        elif pd.Timestamp(E.loc[k, "t0"]) != r.t0:
            bad.append({"kind": r.kind, "id": int(r.id), "symbol": r.symbol, "why": "t0 differs", "frozen": str(r.t0), "today": str(E.loc[k, "t0"])})
        elif E.loc[k, "why"] != "eligible":
            bad.append({"kind": r.kind, "id": int(r.id), "symbol": r.symbol, "why": f"not eligible today: {E.loc[k, 'why']}"})
    return {"status": "PASS" if not bad else "FAIL", "rows": int(len(L)), "bad": bad}


def perp_allowed(L: pd.DataFrame) -> np.ndarray:
    """Per frozen row: `notices.cells`' 1-day cell — for a perpetual's delisting, the title dates the settlement and the 1-day exit is
    before that day begins (bar COUNTS and dates; no price)."""
    X = notices.cells(L, notices.coverage(L))
    return X[f"cell_{_days(PERP_HOLD)}"].to_numpy().astype(bool)


# ---- the re-execution `live`: the rows named out, and validity (9) (volume before t0 only — no price, nothing after t0) -----------------------
def _keys(symbols, t0) -> list[str]:
    return [f"{s} {pd.Timestamp(t):%Y-%m-%d}" for s, t in zip(symbols, t0)]


def live_validity(L: pd.DataFrame, named_out: tuple | None = None) -> tuple[dict, np.ndarray]:
    """Validity (9) of the re-execution `live`, on the gate's rows BEFORE the market is loaded: each named row is in the list exactly once,
    and the rows `notices.activity` counts as not trading in the 24 hours before t0 are EXACTLY the named ones — a named row that traded
    or another row that did not voids the run. Returns the validity entries and the mask of the rows named out."""
    named = sorted(f"{s} {d}" for s, d in (LIVE_OUT if named_out is None else named_out))
    keys = _keys(L["symbol"], L["t0"])
    out = np.array([k in set(named) for k in keys], dtype=bool)
    V9 = {"9_named_out": named, "9_named_rows_found": sorted(k for k in keys if k in set(named)), "9_live_rule": f"at least {notices.LIVE_MIN} of the {notices.LIVE_BARS} 5m bars that closed at or before t0 traded"}
    try:
        A = notices.activity(L)
    except Exception as e:                                         # noqa: BLE001 — recorded, and the validity fails
        return {**V9, "9_status": "FAIL", "9_why": str(e)[:200]}, out
    live = A["live"].to_numpy().astype(bool)
    V9["9_rows_that_did_not_trade"] = sorted(k for k, a in zip(_keys(A["symbol"], A["t0"]), live) if not a)
    V9["9_rows_counted"] = int(len(A))
    V9["9_min_traded_bars_among_the_rows_kept"] = int(A["traded_24h_before"].to_numpy()[~out].min()) if (~out).any() else 0
    V9["9_status"] = "PASS" if (len(A) == len(L) and V9["9_named_rows_found"] == named and V9["9_rows_that_did_not_trade"] == named) else "FAIL"
    return V9, out


# ---- the label's funding: the settlements each cell's hold holds (stamps only — no rate, no price) ----------------------------------------
def funding_stamps(symbols, table: str = FUNDING_TABLE) -> dict:
    """Per name: the sorted settlement stamps (ns) of data/<table>.parquet; a name without a row is absent."""
    path = data.PROC / f"{table}.parquet"
    if not path.exists():
        raise FileNotFoundError(str(path))
    f = pd.read_parquet(path, columns=["symbol", "ts"])
    f["symbol"] = f["symbol"].astype(str)
    f = f[f["symbol"].isin(set(symbols))]
    return {s: np.sort(pd.DatetimeIndex(pd.to_datetime(g, utc=True)).as_unit("ns").asi8) for s, g in f.groupby("symbol")["ts"]}


def settlement_cover(symbols, t, stamps: dict, hold: int = max(HOLDS), latency: int = bt.LATENCY) -> pd.DataFrame:
    """Per cell (the name, its decision bar's close t): the settlements with entry < stamp ≤ exit — the ones the label's funding term sums
    (`bt.load_costs` counts a settlement at the first bar closing at or after it) — and the longest stretch of the hold without one, hours."""
    rows = []
    for sym, tt in zip(symbols, pd.DatetimeIndex(t)):
        a, b = (tt + latency * BAR).value, (tt + (latency + hold) * BAR).value
        s = stamps.get(sym, np.array([], dtype="int64"))
        w = s[(s > a) & (s <= b)]
        rows.append({"n": int(len(w)), "gap_h": float(np.diff(np.concatenate([[a], w, [b]])).max() / 3.6e12)})
    return pd.DataFrame(rows, columns=["n", "gap_h"])


def funding_validity(E: pd.DataFrame, first_events: Path, named_out: tuple = ()) -> tuple[dict, pd.DataFrame]:
    """Validity (8) of a re-execution: every cell's hold holds its settlements now, every cell is among the first read's saved cells and
    the first read's cells not in this run are exactly `named_out` (none for `funding`, the seven dead rows for `live`), and the name's
    own label differs from the first read's only where the table gained a settlement inside the hold. Returns the validity entries and
    the per-cell table (the first read's a and y beside this run's — written to disk only after validity passes)."""
    syms, t = E["symbol"].tolist(), pd.DatetimeIndex(E["t"])
    now = settlement_cover(syms, t, funding_stamps(syms))
    try:
        was = settlement_cover(syms, t, funding_stamps(syms, FUNDING_BEFORE))
    except FileNotFoundError as e:
        return {"8_status": "FAIL", "8_why": f"the table as the first read had it is not on disk: {e}"}, pd.DataFrame()
    F = pd.read_csv(first_events)
    F["t0"] = pd.to_datetime(F["t0"], utc=True, format="ISO8601")
    cols = [c for h in HOLDS for c in (f"a_{_days(h)}", f"b_{_days(h)}", f"y_{_days(h)}")]
    X = E[["symbol", "t0", "kind", "fold", *cols, "B_i"]].merge(F[["symbol", "t0", *cols, "B_i"]], on=["symbol", "t0"], how="left", suffixes=("", "_first"), validate="one_to_one")
    X["n_before"], X["n_now"], X["gap_h_now"] = was["n"].to_numpy(), now["n"].to_numpy(), now["gap_h"].to_numpy()
    X["gained"] = X["n_now"] > X["n_before"]
    da = np.max(np.abs(np.column_stack([X[f"a_{_days(h)}"] - X[f"a_{_days(h)}_first"] for h in HOLDS])), axis=1)
    db = np.max(np.abs(np.column_stack([X[f"b_{_days(h)}"] - X[f"b_{_days(h)}_first"] for h in HOLDS])), axis=1)
    X["a_changed"], X["b_changed"] = da > A_TOL, db > A_TOL
    X["bar_changed"] = ~((X["B_i"] - X["B_i_first"]).abs() <= A_TOL)
    left = sorted(set(_keys(F["symbol"], F["t0"])) - set(_keys(E["symbol"], E["t0"])))                 # the first read's cells this run does not hold
    matched = bool(len(F) - len(E) == len(named_out) and left == sorted(f"{s} {d}" for s, d in named_out) and X[[f"{c}_first" for c in cols]].notna().all().all())
    short = X[(X["n_now"] < MIN_SETTLEMENTS) | (X["gap_h_now"] > MAX_GAP_H)]
    stray = X[X["a_changed"] & ~X["gained"]]
    V8 = {"8_min_settlements_in_the_hold": int(X["n_now"].min()) if len(X) else 0, "8_longest_stretch_without_one_h": float(X["gap_h_now"].max()) if len(X) else np.inf,
          "8_cells_short_of_funding": [f"{r.symbol} {r.t0:%Y-%m-%d} n {r.n_now} gap {r.gap_h_now:.1f}h" for r in short.itertuples()],
          "8_cells_that_gained_settlements": int(X["gained"].sum()), "8_cells_without_a_settlement_in_the_first_read": int((X["n_before"] == 0).sum()),
          "8_first_reads_cells_matched": matched, "8_first_reads_cells_not_in_this_run": left, "8_cells_whose_own_label_changed": int(X["a_changed"].sum()),
          "8_own_label_changed_without_a_gained_settlement": [f"{r.symbol} {r.t0:%Y-%m-%d}" for r in stray.itertuples()],
          "8_cells_whose_benchmark_changed": int(X["b_changed"].sum()), "8_cells_whose_own_bar_changed": int(X["bar_changed"].sum())}
    V8["8_status"] = "PASS" if (matched and not len(short) and not len(stray)) else "FAIL"
    return V8, X


# ---- a population through the frame -------------------------------------------------------------------------------------------------
def population(M: bt.Market, C: bt.Costs, mem: pd.DataFrame, L: pd.DataFrame, end: pd.Timestamp, first_block: pd.Timestamp, taker_bps: float,
               holds: tuple[int, ...] = HOLDS) -> dict:
    """The entries, the labels at `holds`, the release move, the run-up, the reference rows and the bars for the rows of one population."""
    longest = max(holds)
    E_all = entries(M, L, end, first_block, longest=longest, described=DESCRIBED)
    E_all["why"] = E_all["why"].str.replace("the 7-day exit", f"the {_days(longest)} exit", regex=False)
    E_all["eligible"] = E_all["why"] == ""
    E = E_all[E_all["eligible"]].reset_index(drop=True)
    close, fv = M.close.to_numpy(), C.fundval
    rows, own = E["row"].to_numpy(), M.columns.get_indexer(E["symbol"])
    t = pd.DatetimeIndex(E["t"])
    mask, mask_late = listing.member_mask(mem, M.columns, t), listing.member_mask(mem, M.columns, t + LATE * BAR)
    btc = np.full(len(E), M.columns.get_loc(BTC))
    A, B, NB, Y, YL, YB = ({} for _ in range(6))
    for h in holds:
        lab = listing.label_at(close, fv, rows, h)
        A[h], B[h], NB[h] = listing.excess(lab, own, mask)
        Y[h] = A[h] - B[h]
        al, bl, _ = listing.excess(listing.label_at(close, fv, rows + LATE, h), own, mask_late)
        YL[h], YB[h] = al - bl, A[h] - lab[np.arange(len(E)), btc]
    last = rows - 1                                                  # the last 5m bar closing at or before t0 (the decision bar closes at floor(t0, 5 min) + 5 min)
    rel = listing.excess(label_pair(close, fv, last, rows + bt.LATENCY), own, mask)          # the release move: that bar's close → the entry bar's
    ru = listing.excess(label_pair(close, fv, last - RUNUP, last), own, mask)                # the run-up: t0 − 24 h → that same bar
    bars = krevent.bars_per_event(C, own, t, taker_bps)
    for h in holds:
        d = _days(h)
        E[f"a_{d}"], E[f"b_{d}"], E[f"n_b_{d}"], E[f"y_{d}"], E[f"y_late_{d}"], E[f"y_btc_{d}"] = A[h], B[h], NB[h], Y[h], YL[h], YB[h]
    E["release_a"], E["release_b"], E["release_y"] = rel[0], rel[1], rel[0] - rel[1]
    E["runup_a"], E["runup_b"], E["runup_y"] = ru[0], ru[1], ru[0] - ru[1]
    E["t_last"] = M.index[np.clip(last, 0, None)] if len(E) else pd.DatetimeIndex([], tz="UTC")
    E["block_at_t"] = block_at(mem, t) if len(E) else pd.DatetimeIndex([], tz="UTC")
    E = pd.concat([E, bars], axis=1)
    return {"E_all": E_all, "E": E, "A": A, "B": B, "NB": NB, "Y": Y, "YL": YL, "YB": YB, "rel": rel, "ru": ru, "rows": rows, "own": own, "t": t, "mask": mask}


# ---- the gate: the trimmed statistic over the family of two holds ---------------------------------------------------------------
def family(Y: dict, t: pd.DatetimeIndex, h1: np.ndarray, h2: np.ndarray, bar: float, seed: int | None = None, holds: tuple[int, ...] = HOLDS,
           halves: tuple[str, str] = tuple(HALVES)) -> pd.DataFrame:
    """Per hold the trimmed statistic with its block bootstrap over calendar weeks (the gate: the family-wise p two-sided over `holds`,
    R70's) and the plain mean with R28's beside; the fold columns are the two halves' trimmed means (k from each half's n)."""
    fa, fb = halves
    wk, W = listing.weeks(t)
    Ymat = np.column_stack([Y[h] for h in holds])
    seed = SEED if seed is None else seed
    bs = listing.bootstrap(Ymat, wk, W, block=BLOCK_WEEKS, draws=DRAWS, seed=seed)
    bt_ = fundevent.bootstrap_trimmed(Ymat, wk, W, TRIM_FRAC, block=BLOCK_WEEKS, draws=DRAWS, seed=seed)
    fam = []
    for k, h in enumerate(holds):
        y = Y[h]
        v = y[np.isfinite(y)]
        kk = int(bt_["k"][k])
        n1, n2 = int(np.isfinite(y[h1]).sum()), int(np.isfinite(y[h2]).sum())
        r = {"hold": _days(h), "n": int(bs["n"][k]), "k_trim": kk, "M_trim": float(bt_["m"][k]), "se_trim": float(bt_["se"][k]), "u_trim": float(bt_["u"][k]), "p_fw_trim": float(bt_["p_fw"]),
             "MDE_trim": 2.8 * float(bt_["se"][k]), f"M_trim_{fa}": listing.trimmed(y[h1], fundevent.k_trim(n1)) if n1 else np.nan, f"M_trim_{fb}": listing.trimmed(y[h2], fundevent.k_trim(n2)) if n2 else np.nan,
             f"n_{fa}": n1, f"n_{fb}": n2, "B": bar, "M": float(bs["m"][k]), "se": float(bs["se"][k]), "u": float(bs["u"][k]), "p_fw": float(bs["p_fw"]), "MDE": 2.8 * float(bs["se"][k]),
             "se_week": float(bs["se_week"][k]), "se_plain": float(bs["se_plain"][k]), f"M_{fa}": float(np.nanmean(y[h1])) if n1 else np.nan, f"M_{fb}": float(np.nanmean(y[h2])) if n2 else np.nan,
             "median": float(np.median(v)) if len(v) else np.nan, "share_below_0": float((v < 0).mean()) if len(v) else np.nan,
             "M_without_k_largest": float(np.sort(v)[:-kk].mean()) if len(v) > kk > 0 else np.nan, "M_without_k_smallest": float(np.sort(v)[kk:].mean()) if len(v) > kk > 0 else np.nan,
             "trim_identity": abs(float(bt_["m"][k]) - listing.trimmed(y, kk)), "draws_kept": int(bt_["draws"]), "weeks": W}
        r["verdict"] = krevent.hold_verdict(r["M_trim"], r["se_trim"], r["u_trim"], r["p_fw_trim"], r[f"M_trim_{fa}"], r[f"M_trim_{fb}"], r["M_trim"], bar)
        fam.append(r)
    return pd.DataFrame(fam)


def family_verdict(fam: pd.DataFrame) -> tuple[str, str | None]:
    """R80's: CLEARS on the clearing hold with the larger |u_trim|; the opposite sign recorded as such; CLOSED only when both holds'
    intervals lie inside ±B; NOT DETECTABLE otherwise."""
    return krevent.family_verdict(fam.assign(u=fam["u_trim"]))


def _stat_rows(E: pd.DataFrame, Y: dict, t: pd.DatetimeIndex, mask: np.ndarray, split: str, group: str, holds: tuple[int, ...] = HOLDS, seed: int | None = None) -> list[dict]:
    """A described sub-population per hold: the same trimmed statistic, its se and u from the same bootstrap on the sub-population's own weeks."""
    out = []
    tt = t[mask]
    for h in holds:
        y = Y[h][mask]
        v = y[np.isfinite(y)]
        r = {"split": split, "group": group, "hold": _days(h), "n": int(len(v)), "notices": int(E.loc[mask, "id"].nunique()), "M_trim": listing.trimmed(v, fundevent.k_trim(len(v))) if len(v) > 2 else np.nan,
             "se_trim": np.nan, "u_trim": np.nan, "M": float(v.mean()) if len(v) else np.nan, "median": float(np.median(v)) if len(v) else np.nan, "share_below_0": float((v < 0).mean()) if len(v) else np.nan,
             "se_plain": float(v.std(ddof=1) / np.sqrt(len(v))) if len(v) > 1 else np.nan}
        if len(v) > 4 and tt.floor("D").nunique() > 1:
            wk, W = listing.weeks(tt)
            b = fundevent.bootstrap_trimmed(y[:, None], wk, W, TRIM_FRAC, block=BLOCK_WEEKS, draws=DRAWS, seed=SEED if seed is None else seed)
            if b["draws"] > 1 and np.isfinite(b["se"][0]) and b["se"][0] > 1e-9 and len(set(wk[np.isfinite(y)])) >= 3:
                r["se_trim"], r["u_trim"] = float(b["se"][0]), float(b["u"][0])
        out.append(r)
    return out


def _desc_row(group: str, v: np.ndarray, extra: dict | None = None) -> dict:
    v = v[np.isfinite(v)]
    r = {"group": group, "n": int(len(v)), "median": float(np.median(v)) if len(v) else np.nan, "mean": float(v.mean()) if len(v) else np.nan,
         **{f"q{int(x * 100):02d}": float(np.quantile(v, x)) if len(v) else np.nan for x in Q}, "share_below_0": float((v < 0).mean()) if len(v) else np.nan,
         "share_le_minus_100": float((v <= RELEASE_LITTLE).mean()) if len(v) else np.nan}
    return {**r, **(extra or {})}


# ---- the run ------------------------------------------------------------------------------------------------------------------------------
def run(name: str = NAME, taker_bps: float = TAKER_BPS, tag: str | None = None) -> str:
    commit = os.environ.get("FT2_COMMIT", "")
    if not commit:
        raise SystemExit(f"{REG}: FT2_COMMIT is not set — launch from a clean tree with the commit's id (validity (0))")
    first = OUT / name
    if tag is not None:
        if tag not in REEXECUTIONS:
            raise SystemExit(f"{REG}: the plan names no re-execution `{tag}` (PLAN §3: written in §8 first) — the ones it names: {sorted(REEXECUTIONS)}")
        if not ((first / "holds.csv").exists() and (first / "events.csv").exists()):
            raise SystemExit(f"{REG}: a re-execution re-executes a read — {first / 'holds.csv'} is not on disk")
        name = f"{name}_{tag}"
    out = OUT / name
    if (out / "holds.csv").exists() or (out / "meta.json").exists():
        raise SystemExit(f"{REG}{'/' + tag if tag else ''} is READ — {out / 'holds.csv'} exists; it is read once")
    out.mkdir(parents=True, exist_ok=True)
    fa, fb = tuple(HALVES)
    L_full = load_events(LIST)
    list_md5 = krevent.md5(LIST)
    L = L_full[L_full["kind"].isin(GATE_KINDS)].reset_index(drop=True)
    fp_before, _ = krevent.fp_paths(name)

    # validity (0) … (2): the list and its rule, BEFORE the market is loaded — a failure here reads no price
    red = rederived(L_full)
    V = {"0_commit": commit, "1_fingerprint_before": "saved" if fp_before.exists() else "MISSING", "1_fingerprint_after": "pending → `ft2 noticeevent check` after the run",
         "2_list_md5": list_md5, "2_list_md5_as_registered": list_md5 == LIST_MD5, "2_list_rows": int(len(L_full)), "2_gate_rows": int(len(L)),
         "2_kinds": L_full["kind"].value_counts().to_dict(), "2_rederived": red}
    head = [f"# {TITLE}{'' if tag is None else f' — THE RE-EXECUTION `{tag}` ({REEXECUTIONS[tag]}); the first read stays beside it in `{first}`'}\n"]
    pre_ok = V["1_fingerprint_before"] == "saved" and V["2_list_md5_as_registered"] and len(L_full) == LIST_ROWS and len(L) == GATE_ROWS and red.get("status") == "PASS"
    cells_n, kind_n, named_out, Lc = CELLS, KIND_CELLS, (), L
    if tag == "live":                                                # the gate's cells are the registered rows less the seven named; validity (9) before any price
        cells_n, kind_n, named_out = LIVE_CELLS, LIVE_KIND_CELLS, tuple(LIVE_OUT)
        if pre_ok:
            V9, out_mask = live_validity(L)
            V.update(V9)
            pre_ok = V9["9_status"] == "PASS"
            Lc = L[~out_mask].reset_index(drop=True)
            head.append(f"\nNamed out of the gate's cells before the market's rows were made ({int(out_mask.sum())} of the {len(L)} tag and spot-delisting rows; validity (9) — the contracts that did not trade in the 24 hours before their notice): {', '.join(V9['9_named_out'])}.\n")
    if not pre_ok:
        V["status"] = "FAIL"
        md = head + [f"\n## Validity: FAIL — BEFORE the market was loaded: no price of any name was read (commit {commit})\n", "\n```\n" + json.dumps(V, indent=1, default=str) + "\n```\n",
                     f"\n**VOID — the list or its rule is not as registered{' (or the rows that did not trade before their notice are not the ones named — validity (9))' if tag == 'live' else ''}; the market was not loaded and nothing is computed.**\n"]
        (out / "validity.json").write_text(json.dumps(V, indent=1, default=str))
        (out / "noticeevent.md").write_text("\n".join(md))
        return "\n".join(md)

    a0, end = listing.window(FOLDS)
    mem = members()
    first_block = mem["block"].min()
    syms = list(dict.fromkeys([*L_full["symbol"], *sorted(set(mem["symbol"])), BTC]))
    M = bt.market(syms, end, a0 - pd.Timedelta(days=PAD_DAYS))
    assert M.index[-1] <= end, "a bar that closes after F4's end was loaded"
    C = bt.load_costs(M.index, M.columns, end, close=M.close)
    close = M.close.to_numpy()
    P = population(M, C, mem, Lc, end, first_block, taker_bps)
    E_all, E, A, NB, Y = P["E_all"], P["E"], P["A"], P["NB"], P["Y"]
    rows, own, t = P["rows"], P["own"], P["t"]
    rel_y, ru_y = (P["rel"][0] - P["rel"][1]), (P["ru"][0] - P["ru"][1])
    bar = float(E["B_i"].mean()) if len(E) else np.nan

    # validity (3) … (7), read first
    span = [float(np.isfinite(close[r:r + bt.LATENCY + max(HOLDS) + 1, c]).mean()) for r, c in zip(rows, own)]
    ident = {}
    for h in HOLDS:
        full = horizon.labels(M, C, h, bt.LATENCY)[1].to_numpy()
        f = listing._priced(M, C, E.rename(columns={"symbol": "contract"}), h, 1, taker_bps)
        ident[h] = (float(np.nanmax(np.abs(full[rows, own] - A[h]))) if len(E) else np.inf, float(np.nanmax(np.abs((f["gross_bps"] + f["funding_bps"]).to_numpy() - A[h]))) if len(E) else np.inf,
                    bool((np.isfinite(full[rows, own]) == np.isfinite(A[h])).all()))
        del full
    D = E_all[E_all["described"]]
    desc_set = {(r.symbol, str(r.t0)) for r in D.itertuples(index=False)}
    drop = E_all[~E_all["eligible"] & ~E_all["described"]]
    drop_set = {(r.symbol, str(r.t0)) for r in drop.itertuples(index=False)}
    kind_cells = E["kind"].value_counts().to_dict()
    blocks_ok = bool((pd.DatetimeIndex(E["block_at_t"]) == pd.DatetimeIndex(E["block"])).all()) if len(E) else False
    V.update({"3_gate_rows": int(len(L)), "3_rows_named_out": int(len(L) - len(Lc)), "3_cells": int(len(E)), "3_cells_by_kind": kind_cells, "3_cells_by_fold": E["fold"].value_counts().sort_index().to_dict(), "3_names": int(E["symbol"].nunique()),
              "3_notices": int(E["id"].nunique()), "3_described": sorted(desc_set), "3_described_as_registered": desc_set == EXPECTED_DESCRIBED,
              "3_dropped": {f"{s} {t0}": w for s, t0, w in zip(drop["symbol"], drop["t0"].astype(str), drop["why"])}, "3_dropped_as_registered": drop_set == EXPECTED_DROPPED,
              "3_block_is_the_frozen_block": blocks_ok,
              "3_B_source": E["B_source"].value_counts().to_dict(), "3_own_cost_cells": int((E["B_source"] != "R28's 46").sum()) if len(E) else 0,
              "3_at_46": sorted(E[E["B_source"] == "R28's 46"]["symbol"].unique().tolist()) if len(E) else [],
              "4_min_share_of_bars": float(min(span)) if span else 0.0, "4_cells_under_95pct_bars": int(sum(s < MIN_BARS for s in span)),
              "4_label_share": {_days(h): float(np.isfinite(Y[h]).mean()) if len(E) else 0.0 for h in HOLDS},
              "5_min_members": {_days(h): int(NB[h].min()) if len(E) else 0 for h in HOLDS},
              "5_min_members_release": int(P["rel"][2].min()) if len(E) else 0, "5_min_members_runup": int(P["ru"][2].min()) if len(E) else 0,
              "5_rows_read_first_with_a_number": {"release": int(np.isfinite(rel_y).sum()), "runup": int(np.isfinite(ru_y).sum())},
              "6_identity_max_abs_diff": {_days(h): ident[h][:2] for h in HOLDS}, "6_same_cells": all(ident[h][2] for h in HOLDS),
              "7_decision_after_t0": bool((t > pd.DatetimeIndex(E["t0"])).all()) if len(E) else False,
              "7_decision_within_5min_of_t0": bool(((t - pd.DatetimeIndex(E["t0"])) <= BAR).all()) if len(E) else False,
              "7_last_bar_at_or_before_t0": bool((pd.DatetimeIndex(E["t_last"]) <= pd.DatetimeIndex(E["t0"])).all()) if len(E) else False,
              "market": [str(M.index[0]), str(M.index[-1])], "market_end_is_F4s": bool(M.index[-1] <= end)})
    X8 = None
    if tag is not None:                                              # validity (8): the settlements in every cell's hold, and what changed against the first read
        V8, X8 = funding_validity(E, first / "events.csv", named_out) if len(E) else ({"8_status": "FAIL", "8_why": "no cell"}, None)
        V.update(V8)
    V["status"] = "PASS" if (V.get("8_status", "PASS") == "PASS" and V.get("9_status", "PASS") == "PASS" and len(E) == cells_n and kind_cells == kind_n and V["3_described_as_registered"] and V["3_dropped_as_registered"] and blocks_ok
                             and V["4_cells_under_95pct_bars"] == 0 and min(V["4_label_share"].values()) == 1.0
                             and min(V["5_min_members"].values()) >= MIN_MEMBERS and V["5_min_members_release"] >= MIN_MEMBERS and V["5_min_members_runup"] >= MIN_MEMBERS
                             and max(max(v) for v in V["6_identity_max_abs_diff"].values()) <= 1e-9 and V["6_same_cells"]
                             and V["7_decision_after_t0"] and V["7_decision_within_5min_of_t0"] and V["7_last_bar_at_or_before_t0"] and V["market_end_is_F4s"]) else "FAIL"
    E_all.drop(columns=["title"]).to_csv(out / "events_all.csv", index=False)
    md = head + [f"generated {pd.Timestamp.now('UTC'):%Y-%m-%d %H:%M} UTC · commit {commit} · unit {bt.UNIT}, charged on {bt.CHARGED} · market {M.index[0]:%Y-%m-%d} → {M.index[-1]:%Y-%m-%d %H:%M}, {len(M.columns)} names · the list `{LIST.name}` md5 {list_md5}, the gate's kinds {list(GATE_KINDS)} ({len(L)} rows)\n",
                 f"\n## Validity: {V['status']} (the fingerprint after the run is `ft2 noticeevent check`'s)\n", "\n```\n" + json.dumps(V, indent=1, default=str) + "\n```\n",
                 "\nRows by what became of them:\n", E_all["why"].replace("", "cell").value_counts().rename("rows").to_frame().to_markdown(), "\n"]
    if V["status"] != "PASS":
        md += ["\n**VOID — the validity rows and the family are not computed; no y of any cell is printed.**\n"]
        (out / "validity.json").write_text(json.dumps(V, indent=1, default=str))
        (out / "noticeevent.md").write_text("\n".join(md))
        return "\n".join(md)
    h1, h2 = E["fold"].isin(HALVES[fa]).to_numpy(), E["fold"].isin(HALVES[fb]).to_numpy()
    fam = family(Y, t, h1, h2, bar)
    verdict, cand = family_verdict(fam)
    V["6_trimmed_identity_max"] = float(fam["trim_identity"].max())
    V["6_k_trim"] = fam["k_trim"].tolist()
    if V["6_trimmed_identity_max"] > 1e-9:
        verdict, cand, V["status"] = "VOID", None, "FAIL"
    (out / "validity.json").write_text(json.dumps(V, indent=1, default=str))

    # the validity-of-mechanism rows — read first, no gate
    kinds = E["kind"].to_numpy()
    vrows = [_desc_row("RELEASE MOVE: all", rel_y, {"median_a": float(np.nanmedian(E["release_a"])), "median_b": float(np.nanmedian(E["release_b"]))}),
             _desc_row("run-up t0 − 24 h: all", ru_y, {"median_a": float(np.nanmedian(E["runup_a"])), "median_b": float(np.nanmedian(E["runup_b"]))})]
    for k in GATE_KINDS:
        vrows.append(_desc_row(f"RELEASE MOVE: {k}", rel_y[kinds == k]))
        vrows.append(_desc_row(f"run-up: {k}", ru_y[kinds == k]))
    vr = pd.DataFrame(vrows)
    vr.to_csv(out / "release.csv", index=False)
    little = bool(vr.loc[0, "median"] > RELEASE_LITTLE)
    md += ["\n## The validity-of-mechanism rows — THE RELEASE MOVE (the last 5m bar closing at or before t0 → the entry bar) and THE RUN-UP (t0 − 24 h → that same bar), against the members; read first, decides nothing\n",
           vr.round(1).to_markdown(index=False), "\n",
           f"\n{'The median release move is above −100 bps: by the registration the notice is not an event for the perpetual and NOT DETECTABLE is the likely word whatever the sign.' if little else 'The median release move is at or below −100 bps: the notice moves the perpetual in the minutes nobody here trades.'}\n"]

    # the family
    W = int(fam["weeks"].iloc[0])
    fam.to_csv(out / "holds.csv", index=False)
    mde = ", ".join(f"{r.hold} {r.MDE_trim:.0f}" for r in fam.itertuples())
    md += [f"\n## The family — y = a − b, bps of the position; {len(E)} cells of {E['id'].nunique()} notices in {W} weeks ({int(pd.Series(listing.weeks(t)[0]).nunique())} with a cell); B {bar:.1f} (the mean of the names' own doubled round trips; own row on {V['3_own_cost_cells']} cells, R28's 46 on {len(E) - V['3_own_cost_cells']}); {DRAWS:,} draws of {BLOCK_WEEKS}-week blocks, seed {SEED}; the sign NEGATIVE; THE GATE ON THE 10 % TRIMMED MEAN (k = {fam['k_trim'].tolist()} out at each end; CLEARS at H if M_trim ≤ −B, |u_trim| ≥ 2, the family-wise p ≤ 0.05, {fa}'s and {fb}'s trimmed means < 0; CLOSED if at both holds |M_trim| + 1.96 se_trim < B; the plain mean, the median, the share below zero and M without the k largest / smallest beside, deciding nothing)\n",
           fam.round(3).to_markdown(index=False), "\n", f"\n**Verdict: {verdict}{(' — the candidate hold ' + cand) if cand else ''}.** MDE (2.8 se_trim): {mde}.\n",
           f"\nn in {fa} {int(h1.sum())}, in {fb} {int(h2.sum())}; names {E['symbol'].nunique()}; tag {int((kinds == 'tag').sum())}, spot delisting {int((kinds == 'spot_delist').sum())}.\n"]
    (out / "noticeevent.md").write_text("\n".join(md))                # the read is on disk before anything is described
    if X8 is not None:                                               # the re-execution against the first read — the same cells, what the funding changed
        try:
            X8.to_csv(out / "against_first.csv", index=False)
            F1 = pd.read_csv(first / "holds.csv")
            keep = ["hold", "n", "M_trim", "se_trim", "u_trim", "p_fw_trim", f"M_trim_{fa}", f"M_trim_{fb}", "B", "M", "se", "u", "median", "share_below_0", "verdict"]
            both = pd.concat([F1[keep].assign(read="the first read"), fam[keep].assign(read=f"the re-execution `{tag}`")], ignore_index=True).sort_values(["hold", "read"], kind="mergesort")
            n_first = int(F1["n"].iloc[0])
            what = f"the same {len(E)} cells; what the funding changed" if n_first == len(E) else f"the first read's {n_first} cells against this run's {len(E)} (the {n_first - len(E)} named out are not cells here); what naming them out and the funding changed"
            on_same = []
            for h in HOLDS:                                          # the first read's saved numbers on THIS run's cells: arithmetic, no bootstrap — what the funding alone changed
                d = _days(h)
                y0, y1 = X8[f"y_{d}_first"].to_numpy(), X8[f"y_{d}"].to_numpy()
                kk = fundevent.k_trim(len(y1))
                on_same.append({"hold": d, "n": len(y1), "k_trim": kk, "M_trim_first_read": listing.trimmed(y0, kk), "M_trim_now": listing.trimmed(y1, kk), "M_first_read": float(np.mean(y0)), "M_now": float(np.mean(y1)),
                                "median_first_read": float(np.median(y0)), "median_now": float(np.median(y1)), "largest_change_of_y": float(np.max(np.abs(y1 - y0)))})
            ch = X8[X8["a_changed"]].sort_values("t0")
            chc = ["symbol", "t0", "kind", "fold", "n_before", "n_now", *[c for h in HOLDS for c in (f"a_{_days(h)}_first", f"a_{_days(h)}", f"y_{_days(h)}_first", f"y_{_days(h)}")]]
            md += [f"\n## Against the first read (`{first}`) — {what}\n", both[["read", *keep]].round(3).to_markdown(index=False), "\n",
                   f"\nThe first read's saved y on this run's {len(E)} cells beside this run's (arithmetic on the saved cells, no bootstrap — the funding's part alone):\n", pd.DataFrame(on_same).round(1).to_markdown(index=False), "\n",
                   f"\nThe cells whose own label changed ({len(ch)}; every one gained settlements — validity (8)); the first read's a and y beside this run's, bps; a's change is the funding a long pays over the hold with its sign turned:\n",
                   ch[chc].assign(t0=ch["t0"].dt.strftime("%Y-%m-%d")).round(1).to_markdown(index=False) if len(ch) else "none", "\n",
                   f"\nThe own bar B_i changed on {int(X8['bar_changed'].sum())} cells against the first read's (the cost file has gained rows since).\n",
                   f"\nThe benchmark changed on {int(X8['b_changed'].sum())} cells (a member whose own settlements the table gained); the largest change of b {float(np.nanmax(np.abs(np.column_stack([X8[f'b_{_days(h)}'] - X8[f'b_{_days(h)}_first'] for h in HOLDS])))):.3f} bps.\n"]
        except Exception:                                            # noqa: BLE001 — a described table: the failure is written, the verdict above stands
            md += ["\n## Against the first read — FAILED (the verdict above stands)\n", "\n```\n" + traceback.format_exc() + "\n```\n"]
        (out / "noticeevent.md").write_text("\n".join(md))

    E.drop(columns=["title"]).to_csv(out / "events.csv", index=False)   # every cell's numbers on disk before anything is described
    try:
        # described — decides nothing
        desc, sold, ref, net = [], [], [], []
        C2 = bt.load_costs(M.index, M.columns, end, cost_mult=2.0, close=M.close)
        Ec = E.rename(columns={"symbol": "contract"})
        for h in HOLDS:
            y, d = Y[h], _days(h)
            v = y[np.isfinite(y)]
            fl = listing._priced(M, C, Ec, h, 1, taker_bps)
            desc.append({"hold": d, "median": np.median(v), "share_below_0": (v < 0).mean(), **{f"q{int(x * 100):02d}": np.quantile(v, x) for x in Q}, "min": v.min(), "max": v.max(),
                         "mean_a": np.nanmean(A[h]), "mean_b": np.nanmean(P["B"][h]), "median_a": np.nanmedian(A[h]), "median_b": np.nanmedian(P["B"][h]), "funding_part_of_a": float(np.nanmean(fl["funding_bps"]))})
            sold.append({"hold": d, "mean_sold": -v.mean(), "trimmed_sold": -listing.trimmed(v, fundevent.k_trim(len(v))), "mean_sold_loss_capped_at_size": np.maximum(-v, -1e4).mean(), "largest_single_loss": float(v.max()),
                         "cells_y_over_5000": int((v > 5000).sum()), "share_y_over_5000": float((v > 5000).mean())})
            ref.append({"hold": d, "M_entry_a_day_later": float(np.nanmean(P["YL"][h])), "M_trim_entry_a_day_later": listing.trimmed(P["YL"][h], fundevent.k_trim(int(np.isfinite(P["YL"][h]).sum()))),
                        "median_entry_a_day_later": float(np.nanmedian(P["YL"][h])), "M_against_BTC": float(np.nanmean(P["YB"][h])), "M_trim_against_BTC": listing.trimmed(P["YB"][h], fundevent.k_trim(int(np.isfinite(P["YB"][h]).sum()))),
                        "median_against_BTC": float(np.nanmedian(P["YB"][h])), "M_a_alone": float(np.nanmean(A[h])), "M_trim_a_alone": listing.trimmed(A[h], fundevent.k_trim(int(np.isfinite(A[h]).sum()))), "median_a_alone": float(np.nanmedian(A[h]))})
            for mult, CC in ((1, C), (2, C2)):
                f = listing._priced(M, CC, Ec, h, -1, taker_bps)
                net.append({"hold": d, "side": "sold", "cost": f"×{mult}", "n_priced": int(f["net_bps"].notna().sum()), "gross": f["gross_bps"].mean(), "fee": f["fee_bps"].mean(), "spread_impact": f["other_cost_bps"].mean(),
                            "funding": f["funding_bps"].mean(), "net": f["net_bps"].mean(), "net_median": f["net_bps"].median()})
        ycols = [f"y_{_days(h)}" for h in HOLDS]
        half = np.where(h1, fa, fb)
        hy = (t.year.astype(str) + "H" + np.where(t.month <= 6, "1", "2")).to_numpy()
        spot = kinds == "spot_delist"
        prior = E["prior_tag"].to_numpy().astype(bool)
        srows = []
        for k in GATE_KINDS:
            srows += _stat_rows(E, Y, t, kinds == k, "kind", k)
        srows += _stat_rows(E, Y, t, spot & prior, "spot delisting", "tagged before") + _stat_rows(E, Y, t, spot & ~prior, "spot delisting", "not tagged before")
        for g in (fa, fb):
            srows += _stat_rows(E, Y, t, half == g, "half", g)
        for g in sorted(set(hy)):
            srows += _stat_rows(E, Y, t, hy == g, "half-year", g)
        splits = pd.DataFrame(srows)
        splits.to_csv(out / "splits.csv", index=False)
        per = E.groupby("id").agg(t0=("t0", "first"), kind=("kind", "first"), names=("symbol", "size"), release_y=("release_y", "mean"), **{c: (c, "mean") for c in ycols}).sort_values("t0").reset_index()
        per.to_csv(out / "notices.csv", index=False)
        per_sum = {d: {"notices": int(per[c].notna().sum()), "below_0": int((per[c] < 0).sum()), "mean_of_notice_means": float(per[c].mean()), "median_of_notice_means": float(per[c].median())} for d, c in zip([_days(h) for h in HOLDS], ycols)}
        last_h = _days(max(HOLDS))
        ext = pd.concat([E.nsmallest(5, f"y_{last_h}"), E.nlargest(5, f"y_{last_h}")])[["symbol", "t", "kind", "prior_tag", "release_y", "runup_y", *ycols]].round(0)
        hours = t.hour.value_counts().sort_index().rename("cells").to_frame()
        bdist = {"B": bar, "B_i_min": float(E["B_i"].min()), "B_i_median": float(E["B_i"].median()), "B_i_q90": float(E["B_i"].quantile(0.9)), "B_i_max": float(E["B_i"].max()), "R28_constant": krevent.BAR_R28,
                 **{f"source: {k}": int(v) for k, v in E["B_source"].value_counts().items()}, "cost file": "cost_daily_wide.parquet — every wide row the regression proxy `proxy_wide_cy1`"}
        corr = {_days(h): float(pd.Series(rel_y).corr(pd.Series(Y[h]))) for h in HOLDS}
        # the twelve's row (ZECUSDT 2024-01-04): every number the cells have, no gate
        drow = None
        if len(D):
            Ld = L[[(s, str(x)) in desc_set for s, x in zip(L["symbol"], L["t0"])]].reset_index(drop=True)
            Pd = population(M, C, mem, Ld, end, first_block, taker_bps)
            Ed = Pd["E_all"][Pd["E_all"]["described"]].reset_index(drop=True)
            if len(Ed):
                rd, od = Ed["row"].to_numpy(), M.columns.get_indexer(Ed["symbol"])
                md_mask = listing.member_mask(mem, M.columns, pd.DatetimeIndex(Ed["t"]))
                drow = Ed[["symbol", "t0", "t", "kind"]].copy()
                for h in HOLDS:
                    ad, bd, _ = listing.excess(listing.label_at(close, C.fundval, rd, h), od, md_mask)
                    drow[f"y_{_days(h)}"] = ad - bd
                rl = listing.excess(label_pair(close, C.fundval, rd - 1, rd + bt.LATENCY), od, md_mask)
                rr = listing.excess(label_pair(close, C.fundval, rd - 1 - RUNUP, rd - 1), od, md_mask)
                drow["release_y"], drow["runup_y"], drow["B_i"] = rl[0] - rl[1], rr[0] - rr[1], krevent.bars_per_event(C, od, pd.DatetimeIndex(Ed["t"]), taker_bps)["B_i"].to_numpy()
                drow.to_csv(out / "described_rows.csv", index=False)
        # the perpetual's own delisting — described at 1 day only, on the rows `notices.cells` allows; never a gate
        perp_md = []
        Lp_all = L_full[L_full["kind"] == OTHER_KIND]
        try:
            allowed = perp_allowed(L_full)[(L_full["kind"] == OTHER_KIND).to_numpy()]
            why_perp = None
        except Exception as e:                                           # noqa: BLE001 — a described row: its absence is said, the read stands
            allowed, why_perp = np.zeros(len(Lp_all), dtype=bool), str(e)[:200]
        Lp = Lp_all[allowed].reset_index(drop=True)
        if len(Lp):
            Pp = population(M, C, mem, Lp, end, first_block, taker_bps, holds=(PERP_HOLD,))
            Ep, yp = Pp["E"], Pp["Y"][PERP_HOLD]
            po = out / OTHER_KIND
            po.mkdir(exist_ok=True)
            Pp["E_all"].drop(columns=["title"]).to_csv(po / "events_all.csv", index=False)
            Ep.drop(columns=["title"]).to_csv(po / "events.csv", index=False)
            prow = _stat_rows(Ep, Pp["Y"], Pp["t"], np.ones(len(Ep), dtype=bool), OTHER_KIND, "the rows with a dated settlement after the 1-day exit", holds=(PERP_HOLD,)) if len(Ep) else []
            pr = pd.DataFrame(prow)
            pr.to_csv(po / "holds.csv", index=False)
            ry = Ep["release_y"].to_numpy() if len(Ep) else np.array([])
            perp_md = [f"\n## THE PERPETUAL'S OWN DELISTING — described at {_days(PERP_HOLD)} only, never a gate: {len(Lp)} of the {len(Lp_all)} `{OTHER_KIND}` rows have a title that dates the settlement and a {_days(PERP_HOLD)} exit before that day begins; {len(Ep)} with a label ({Ep['id'].nunique() if len(Ep) else 0} notices; rows out: {Pp['E_all'][~Pp['E_all']['eligible']]['why'].value_counts().to_dict()}); B {float(Ep['B_i'].mean()) if len(Ep) else float('nan'):.1f}\n",
                       pr.round(1).to_markdown(index=False) if len(pr) else "no row", "\n",
                       f"\nthe release move's median {float(np.nanmedian(ry)) if len(ry) else float('nan'):.1f}, the run-up's {float(np.nanmedian(Ep['runup_y'])) if len(Ep) else float('nan'):.1f}; y's median {float(np.nanmedian(yp)) if len(Ep) else float('nan'):.1f}, the share below zero {float((yp[np.isfinite(yp)] < 0).mean()) if np.isfinite(yp).any() else float('nan'):.2f}\n"]
        else:
            perp_md = [f"\n## THE PERPETUAL'S OWN DELISTING — no described row ({'the count of rows failed: ' + why_perp if why_perp else 'no row allowed by `notices.cells`'})\n"]
        md += ["\n## Described — decides nothing\n",
               "\nTAG against SPOT DELISTING; a delisted name tagged before against one not; the halves; the calendar half-years — the same trimmed statistic with its se and u (the sub-population's own weeks), the plain mean, the median:\n", splits.round(1).to_markdown(index=False), "\n",
               f"\nPer notice (`notices.csv`: the {len(per)} instants' means): {json.dumps(per_sum, default=float)}\n", "\n" + per.round(0).to_markdown(index=False) + "\n",
               "\nThe distribution of y, and a and b apart:\n", pd.DataFrame(desc).round(1).to_markdown(index=False), "\n",
               "\nThe money of a SOLD position (−y; the trimmed beside; a loss capped at the position's size is a different rule, shown beside; a stop is not written in):\n", pd.DataFrame(sold).round(3).to_markdown(index=False), "\n",
               f"\nEach position through the harness as a taker, SOLD (fee {taker_bps} bps a leg, the name's own legs from `cost_daily_wide` — the proxy `proxy_wide_cy1` — and with them doubled; no benchmark):\n", pd.DataFrame(net).round(1).to_markdown(index=False), "\n",
               f"\nThe five smallest and the five largest y at {last_h}:\n", ext.to_markdown(index=False), "\n",
               "\nThe hour of t (UTC):\n", hours.to_markdown(), "\n",
               "\nThe release move against the drift (the correlation of release_y with y per hold; a fact, not a rule):\n", "\n```\n" + json.dumps(corr, indent=1) + "\n```\n",
               "\nThe bar: B_i's distribution and its sources:\n", "\n```\n" + json.dumps(bdist, indent=1) + "\n```\n",
               "\nThe described row (the twelve's — ZECUSDT 2024-01-04; every number the cells have, no gate):\n", "none" if drow is None else drow.round(1).to_markdown(index=False), "\n",
               "\nCounts recorded, not priced:\n", "\n```\n" + json.dumps(COUNTS, indent=1, default=str) + "\n```\n",
               "\n## Reference rows — no verdict (the entry a day later; against BTC; a alone)\n", pd.DataFrame(ref).round(1).to_markdown(index=False), "\n",
               *perp_md]
    except Exception:                                                # noqa: BLE001 — a described row never costs the read: the failure is written, the verdict above stands
        md += ["\n## Described — FAILED after the read was written (the verdict above stands; every cell's numbers are in events.csv)\n", "\n```\n" + traceback.format_exc() + "\n```\n"]
    (out / "meta.json").write_text(json.dumps({"registration": REG, "decision": DECISION, "reexecution": tag, "commit": commit, "unit": bt.UNIT, "charged": bt.CHARGED, "holds": HOLDS, "bar": bar, "bar_mult": krevent.BAR_MULT, "bar_r28": krevent.BAR_R28,
                                                "block_weeks": BLOCK_WEEKS, "draws": DRAWS, "seed": SEED, "trim_frac": TRIM_FRAC, "frozen": int(len(L_full)), "gate_rows": int(len(L)), "cells": int(len(E)), "weeks": W,
                                                "named_out": [f"{s} {d}" for s, d in named_out], "taker_bps": taker_bps, "list_md5": list_md5, "verdict": verdict, "candidate_hold": cand, "release_little": little, "halves": {k: list(v) for k, v in HALVES.items()},
                                                "pad_days": PAD_DAYS, "market": [str(M.index[0]), str(M.index[-1])]}, indent=1))
    text = "\n".join(md)
    (out / "noticeevent.md").write_text(text)
    return text


# ---- R114 — the confirmation on F5's frozen rows (PLAN §8 R114, registered 2026-12-09 14:46 UTC on Vadim's "register R114"; decision DO2) ------------
# R113's `run` above is NOT routed through this Spec: its three runs are on record and each refuses a second, so its path stays byte for byte
# by not being edited. R114 is `confirm(spec_r114())`, built from the same pieces (`population`, the label, the trimmed bootstrap, the rows
# read first, validity (8)'s `settlement_cover`, validity (9)'s `live_validity`).
NAME114, REG114, DECISION114 = "r114", "R114", "DO2"
TITLE114 = "R114 — the confirmation read of R113's candidate on F5's frozen notice rows: the perpetual sold at the first bar after the Monitoring Tag or the spot-delisting notice of its token, THREE DAYS against the F5 block's coin members; gate (A) on the 10 % trimmed mean of that hold, money sentence (B) the sold unit with every cell in and a stop at 2.0 × the entry price (`ft2 noticeevent confirm`)"
LIST114 = notices.LISTS["f5"]
LIST114_MD5 = "9e95005206ab9e55360ed8ea44400c2d"   # as frozen 2026-12-08 and registered (PLAN §8 R114)
LIST114_ROWS, GATE_ROWS114 = 106, 80
DEAD114 = (("IDEXUSDT", "2026-03-18"), ("SXPUSDT", "2026-03-18"), ("MDTUSDT", "2026-04-09"), ("QUICKUSDT", "2026-04-30"), ("GLMRUSDT", "2026-08-11"))   # named out: no 5m bar traded in the 24 h before t0
EARLY114 = (("DUSDT", "2026-01-02"), ("FLOWUSDT", "2026-01-02"))                                   # named out: before F5's first coin-member block (2026-01-03)
CELLS114, KIND_CELLS114 = 73, {"tag": 46, "spot_delist": 27}
FOLDS114 = ("F5",)
GATE_HOLD114 = 864                                 # 3 days — R113's candidate; the 1-day row is described
SEED114 = 114
MIN_MEMBERS114 = 25                                # b is the mean of at least this many coin members
SPLIT114 = "2026-05-01"                            # the fold condition's stand-in: the notices released before / from this day
HALVES114 = ("before 2026-05-01", "from 2026-05-01")
HALF_CELLS114 = (37, 36)
STOP114, ENTRY_MULT114, HEAVY114 = 2.0, 2.0, (4.0, 2.0)   # the stop at 2.0 × the entry price; the entry day's legs × 2; the heavy reading × 4 / × 2
STRATEGY114 = "notice_sold_3d_stop2"
PAD_DAYS114 = 2


@dataclasses.dataclass(frozen=True)
class Spec:
    registration: str
    decision: str
    title: str
    list_path: Path
    list_tag: str                                  # `notices.cells`' key to the market's end
    list_md5: str
    list_rows: int
    gate_rows: int
    named_dead: tuple                              # (name, the notice's UTC day): out by validity (9)
    named_early: tuple                             # out by the Eligible line: before the fold's first member block
    cells: int
    kind_cells: dict
    folds: tuple
    members_csv: Path                              # the benchmark's members (the coin members of F5's blocks)
    full_members_csv: Path                         # described beside: y against the full member file
    gate_hold: int
    seed: int
    min_members: int
    split: str
    halves: tuple
    half_cells: tuple
    stop: float
    entry_mult: float
    heavy: tuple
    strategy: str
    pad_days: int
    expected_described: frozenset = frozenset()    # none of the twelve is in F5's list


def spec_r114() -> Spec:
    """Read at call time, so a test's monkeypatch of the module's constants applies."""
    return Spec(REG114, DECISION114, TITLE114, LIST114, "f5", LIST114_MD5, LIST114_ROWS, GATE_ROWS114, tuple(DEAD114), tuple(EARLY114), CELLS114, dict(KIND_CELLS114), FOLDS114,
                universe.F5_COINS_CSV, universe.F5_MEMBERS_CSV, GATE_HOLD114, SEED114, MIN_MEMBERS114, SPLIT114, HALVES114, HALF_CELLS114, STOP114, ENTRY_MULT114, HEAVY114, STRATEGY114, PAD_DAYS114)


def legs_with_fallback(leg: np.ndarray, days: pd.DatetimeIndex, idx: pd.DatetimeIndex, e: np.ndarray, own: np.ndarray, hold: int, fallback_days: int = krevent.FALLBACK_DAYS) -> tuple[np.ndarray, np.ndarray]:
    """R114's cost row of a cell's OWN name: on each calendar day from the entry day to the full hold's exit day the name's row of that
    day, else its LATEST row within `fallback_days` before — never a later row, never a constant. Returns the legs (day × name) with
    those days filled and, per cell, how many of its days are still without a row (any → the money sentence is void, not priced)."""
    out, D = leg.copy(), pd.DatetimeIndex(days)
    short = []
    for a, j in zip(e, own):
        p0, p1 = D.get_indexer([idx[a].floor("D"), idx[min(a + hold, len(idx) - 1)].floor("D")])
        if p0 < 0 or p1 < 0:
            short.append(int(1 + (idx[min(a + hold, len(idx) - 1)].floor("D") - idx[a].floor("D")).days))
            continue
        miss = 0
        for p in range(p0, p1 + 1):
            if np.isfinite(leg[p, j]):
                continue
            q = p - 1
            while q >= 0 and (D[p] - D[q]).days <= fallback_days and not np.isfinite(leg[q, j]):
                q -= 1
            if q >= 0 and (D[p] - D[q]).days <= fallback_days:
                out[p, j] = leg[q, j]
            else:
                miss += 1
        short.append(miss)
    return out, np.array(short, dtype=int)


def sold_unit(M: bt.Market, C: bt.Costs, E: pd.DataFrame, mask: np.ndarray, taker_bps: float, hold: int, level: float, entry_mult: float, other_mult: float) -> pd.DataFrame:
    """R114's money row, per cell: the sold unit through the harness (`listing.sold_trades` — the entry day's legs `entry_mult` × the name's
    cost row, every other leg `other_mult` ×; closed at the bar after the first 5m close at or above `level` × the entry price, else at
    `hold`; the funding as settled), the name's cost rows by `legs_with_fallback`; hedged with the block's coin members bought one unit
    spread equally, the hedge priced on the cost file as it is (`listing.hedge`). H = own + hedge."""
    Ec = E.rename(columns={"symbol": "contract"})
    own, idx, close = M.columns.get_indexer(E["symbol"]), M.index, M.close.to_numpy()
    e = E["row"].to_numpy() + bt.LATENCY
    legs, short = legs_with_fallback(C.taker_leg, C.days, idx, e, own, hold)
    T = listing.sold_trades(M, dataclasses.replace(C, taker_leg=legs), Ec, mask, taker_bps, entry_mult=entry_mult, other_mult=other_mult, hold=hold, level=level)
    m = mask.copy()
    m[np.arange(len(own)), own] = False
    h = listing.hedge(close, C.fundval, other_mult * C.taker_leg, C.days, idx, T["e"].to_numpy(), T["x"].to_numpy(), m, taker_bps)
    for c in ("hedge_gain", "hedge_cost", "n_b"):
        T[c] = h[c].to_numpy()
    T["hedge"] = T["hedge_gain"] - T["hedge_cost"]
    T["H"] = T["own"] + T["hedge"]
    T["cost_days_short"] = short
    T.loc[T["cost_days_short"] > 0, ["own", "H"]] = np.nan          # a cell without its cost row is not priced (at a later row or a constant)
    return T


def gate_rows(Y: dict, t: pd.DatetimeIndex, h1: np.ndarray, h2: np.ndarray, bar: float, seed: int, gate_hold: int, halves: tuple) -> pd.DataFrame:
    """Per hold: the trimmed statistic with its own week-block bootstrap on that hold's column alone (ONE gate hold: no family-wise p) and
    the plain mean with R28's beside; the halves' trimmed means (k from each half's n). `gate` marks the registered hold."""
    fa, fb = halves
    wk, W = listing.weeks(t)
    rows = []
    for h in HOLDS:
        y = Y[h]
        bs = listing.bootstrap(y[:, None], wk, W, block=BLOCK_WEEKS, draws=DRAWS, seed=seed)
        bt_ = fundevent.bootstrap_trimmed(y[:, None], wk, W, TRIM_FRAC, block=BLOCK_WEEKS, draws=DRAWS, seed=seed)
        v, kk = y[np.isfinite(y)], int(bt_["k"][0])
        n1, n2 = int(np.isfinite(y[h1]).sum()), int(np.isfinite(y[h2]).sum())
        rows.append({"hold": _days(h), "gate": h == gate_hold, "n": int(bs["n"][0]), "k_trim": kk, "M_trim": float(bt_["m"][0]), "se_trim": float(bt_["se"][0]), "u_trim": float(bt_["u"][0]), "MDE_trim": 2.8 * float(bt_["se"][0]),
                     f"M_trim {fa}": listing.trimmed(y[h1], fundevent.k_trim(n1)) if n1 else np.nan, f"M_trim {fb}": listing.trimmed(y[h2], fundevent.k_trim(n2)) if n2 else np.nan, f"n {fa}": n1, f"n {fb}": n2,
                     "B": bar, "M": float(bs["m"][0]), "se": float(bs["se"][0]), "u": float(bs["u"][0]), "se_week": float(bs["se_week"][0]), "se_plain": float(bs["se_plain"][0]),
                     f"M {fa}": float(np.nanmean(y[h1])) if n1 else np.nan, f"M {fb}": float(np.nanmean(y[h2])) if n2 else np.nan, "median": float(np.median(v)) if len(v) else np.nan,
                     "share_below_0": float((v < 0).mean()) if len(v) else np.nan, "M_without_k_largest": float(np.sort(v)[:-kk].mean()) if len(v) > kk > 0 else np.nan,
                     "M_without_k_smallest": float(np.sort(v)[kk:].mean()) if len(v) > kk > 0 else np.nan, "trim_identity": abs(float(bt_["m"][0]) - listing.trimmed(y, kk)), "draws_kept": int(bt_["draws"]), "weeks": W})
    return pd.DataFrame(rows)


def money_stats(T: pd.DataFrame, t: pd.DatetimeIndex, seed: int, reading: str) -> dict:
    """The plain mean of H over EVERY cell with the gate's week-block bootstrap (6-week blocks, the same draws and seed)."""
    H = T["H"].to_numpy(dtype=float)
    wk, W = listing.weeks(t)
    priced = bool(np.isfinite(H).all())
    b = listing.bootstrap(H[:, None], wk, W, block=BLOCK_WEEKS, draws=DRAWS, seed=seed)
    return {"reading": reading, "n": int(len(H)), "n_priced": int(np.isfinite(H).sum()), "every_cell_priced": priced, "M_H": float(b["m"][0]), "se": float(b["se"][0]), "u": float(b["u"][0]),
            "median_H": float(np.nanmedian(H)), "share_above_0": float((H[np.isfinite(H)] > 0).mean()) if np.isfinite(H).any() else np.nan, "M_own": float(np.nanmean(T["own"])), "M_hedge": float(np.nanmean(T["hedge"])),
            "M_gross": float(np.nanmean(T["gross"])), "M_funding": float(np.nanmean(T["funding"])), "M_fee": float(np.nanmean(T["fee"])), "M_spread_impact": float(np.nanmean(T["spread_impact"])),
            "stopped": int(T["stopped"].sum()), "worst_H": float(np.nanmin(H)) if np.isfinite(H).any() else np.nan, "min_hedge_members": int(T["n_b"].min()) if len(T) else 0}


def money_verdict(s: dict) -> str:
    """R114's money sentence (B): KEEPS if the mean H > 0 and its u ≥ 2; void, not priced around, when a cell has no cost row."""
    if not s["every_cell_priced"]:
        return f"VOID — {s['n'] - s['n_priced']} of the {s['n']} cells have no cost row within {krevent.FALLBACK_DAYS} days (not priced at a constant)"
    return "KEEPS" if (s["M_H"] > 0 and s["u"] >= 2) else "DOES NOT KEEP"


def confirm(name: str = NAME114, taker_bps: float = TAKER_BPS, spec: Spec | None = None) -> str:
    spec = spec or spec_r114()
    commit = os.environ.get("FT2_COMMIT", "")
    if not commit:
        raise SystemExit(f"{spec.registration}: FT2_COMMIT is not set — launch from a clean tree with the commit's id (validity (0))")
    out = OUT / name
    if (out / "holds.csv").exists() or (out / "meta.json").exists():
        raise SystemExit(f"{spec.registration} is READ — {out / 'holds.csv'} exists; it is read once")
    conf = bt._guard(spec.folds, spec.registration)                  # registered, and the fold not read for it before; nothing is appended yet
    out.mkdir(parents=True, exist_ok=True)
    gh, (fa, fb) = spec.gate_hold, spec.halves
    cand = _days(gh)
    L_full = load_events(spec.list_path, spec.list_tag)
    list_md5 = krevent.md5(spec.list_path)
    L = L_full[L_full["kind"].isin(GATE_KINDS)].reset_index(drop=True)
    fp_before, _ = krevent.fp_paths(name)

    # validity (1), (2), (9): the fingerprint, the list and its rule, the contracts alive — BEFORE the ledger row and the market; a failure here reads no price and spends nothing
    red = rederived(L_full)
    V = {"0_commit": commit, "1_fingerprint_before": "saved" if fp_before.exists() else "MISSING", "1_fingerprint_after": "pending → `ft2 noticeevent check --name r114` after the run",
         "2_list_md5": list_md5, "2_list_md5_as_registered": list_md5 == spec.list_md5, "2_list_rows": int(len(L_full)), "2_gate_rows": int(len(L)), "2_kinds": L_full["kind"].value_counts().to_dict(), "2_rederived": red}
    head = [f"# {spec.title}\n"]
    pre_ok = V["1_fingerprint_before"] == "saved" and V["2_list_md5_as_registered"] and len(L_full) == spec.list_rows and len(L) == spec.gate_rows and red.get("status") == "PASS"
    dead = np.zeros(len(L), dtype=bool)
    if pre_ok:
        V9, dead = live_validity(L, spec.named_dead)
        V.update(V9)
        pre_ok = V9["9_status"] == "PASS"
    if not pre_ok:
        V["0_guard"], V["status"] = "NOT appended: the run stopped before the ledger row and before the market", "FAIL"
        md = head + [f"\n## Validity: FAIL — BEFORE the market was loaded and before the ledger row: no price of any name was read and {', '.join(spec.folds)} is not spent (commit {commit})\n", "\n```\n" + json.dumps(V, indent=1, default=str) + "\n```\n",
                     "\n**VOID — the list or its rule is not as registered, or the rows that did not trade before their notice are not the ones named (validity (9)); the market was not loaded, the ledger has no row, nothing is computed.**\n"]
        (out / "validity.json").write_text(json.dumps(V, indent=1, default=str))
        (out / "noticeevent.md").write_text("\n".join(md))
        return "\n".join(md)

    # validity (0): the row (R114, F5) in the ledger BEFORE the market is loaded
    params = {"holds": [gh], "stop": spec.stop, "entry_mult": spec.entry_mult, "heavy": list(spec.heavy), "list": spec.list_path.name, "list_md5": list_md5, "rows": int(len(L_full)), "gate_rows": int(len(L)),
              "cells": spec.cells, "named_out": [f"{s} {d}" for s, d in (*spec.named_dead, *spec.named_early)], "seed": spec.seed, "commit": commit}
    stamp = krevent.guard_rows(bt.READS, conf, spec.registration, spec.strategy, params)
    V["0_guard"] = {"status": "PASS", "appended_at": stamp, "ledger": str(bt.READS), "folds": list(conf), "logged_as": spec.registration, "strategy": spec.strategy}
    print(f"guard: ({spec.registration}, {', '.join(conf)}) appended to {bt.READS} at {stamp}; the market is loaded now", flush=True)
    head.append(f"\nNamed out of the gate's cells: (dead at the notice — validity (9)) {', '.join(V['9_named_out'])}; (before the fold's first member block — the Eligible line) {', '.join(f'{s} {d}' for s, d in spec.named_early)}.\n")

    a0, end = listing.window(spec.folds)
    mem = universe.members(spec.members_csv)[["block", "symbol"]]
    mem_all = universe.members(spec.full_members_csv)[["block", "symbol"]]
    first_block = mem["block"].min()
    syms = list(dict.fromkeys([*L_full["symbol"], *sorted(set(mem["symbol"]) | set(mem_all["symbol"])), BTC]))
    M = bt.market(syms, end, a0 - pd.Timedelta(days=spec.pad_days))
    assert M.index[-1] <= end, f"a bar that closes after {spec.folds[-1]}'s end was loaded"
    C = bt.load_costs(M.index, M.columns, end, close=M.close)
    close = M.close.to_numpy()
    Lc = L[~dead].reset_index(drop=True)
    P = population(M, C, mem, Lc, end, first_block, taker_bps)
    E_all, E, A, NB, Y = P["E_all"], P["E"], P["A"], P["NB"], P["Y"]
    rows, own, t = P["rows"], P["own"], P["t"]
    rel_y, ru_y = (P["rel"][0] - P["rel"][1]), (P["ru"][0] - P["ru"][1])
    bar = float(E["B_i"].mean()) if len(E) else np.nan

    # validity (3) … (8), read first
    span = [float(np.isfinite(close[r:r + bt.LATENCY + max(HOLDS) + 1, c]).mean()) for r, c in zip(rows, own)]
    ident = {}
    for h in HOLDS:
        full = horizon.labels(M, C, h, bt.LATENCY)[1].to_numpy()
        f = listing._priced(M, C, E.rename(columns={"symbol": "contract"}), h, 1, taker_bps)
        ident[h] = (float(np.nanmax(np.abs(full[rows, own] - A[h]))) if len(E) else np.inf, float(np.nanmax(np.abs((f["gross_bps"] + f["funding_bps"]).to_numpy() - A[h]))) if len(E) else np.inf,
                    bool((np.isfinite(full[rows, own]) == np.isfinite(A[h])).all()))
        del full
    desc_set = {(r.symbol, str(r.t0)) for r in E_all[E_all["described"]].itertuples(index=False)}
    drop = E_all[~E_all["eligible"] & ~E_all["described"]]
    kind_cells = E["kind"].value_counts().to_dict()
    blocks_ok = bool((pd.DatetimeIndex(E["block_at_t"]) == pd.DatetimeIndex(E["block"])).all()) if len(E) else False
    h1 = (pd.DatetimeIndex(E["release"]) < pd.Timestamp(spec.split, tz="UTC")) if len(E) else np.zeros(0, dtype=bool)
    h1 = np.asarray(h1, dtype=bool)
    h2 = ~h1
    S = settlement_cover(E["symbol"].tolist(), t, funding_stamps(E["symbol"].tolist()), hold=gh) if len(E) else pd.DataFrame({"n": [], "gap_h": []})
    E["settlements_3d"], E["longest_stretch_without_one_h"] = S["n"].to_numpy(), S["gap_h"].to_numpy()
    short8 = E[(E["settlements_3d"] < MIN_SETTLEMENTS) | (E["longest_stretch_without_one_h"] > MAX_GAP_H)]
    mask = P["mask"]
    readings = {"registered": (spec.stop, spec.entry_mult, 1.0), "heavy": (spec.stop, *spec.heavy), "no stop": (np.inf, spec.entry_mult, 1.0), "no stop, heavy": (np.inf, *spec.heavy)}
    TT = {k: sold_unit(M, C, E, mask, taker_bps, gh, lvl, em, om) for k, (lvl, em, om) in readings.items()} if len(E) else {}
    a_gate = E[f"a_{cand}"].to_numpy() if len(E) else np.array([])
    TN = TT.get("no stop")
    d6m = {"unstopped_sold_gross_funding_vs_minus_a": float(np.nanmax(np.abs((TN["gross"] + TN["funding"]).to_numpy() + a_gate))) if len(E) else np.inf,
           "unstopped_hold_is_the_gate_hold": bool(((TN["x"] - TN["e"]) == gh).all()) if len(E) else False, "unstopped_has_no_stop": bool(not TN["stopped"].any()) if len(E) else False}
    exits_late = int(max((pd.DatetimeIndex(T["exit_t"]) >= end).sum() for T in TT.values())) if TT else 0
    V.update({"3_gate_rows": int(len(L)), "3_rows_named_dead": int(dead.sum()), "3_cells": int(len(E)), "3_cells_by_kind": kind_cells, "3_names": int(E["symbol"].nunique()), "3_notices": int(E["id"].nunique()),
              "3_described": sorted(desc_set), "3_described_as_registered": desc_set == set(spec.expected_described),
              "3_dropped": {f"{s} {t0}": w for s, t0, w in zip(drop["symbol"], drop["t0"].astype(str), drop["why"])},
              "3_dropped_as_registered": sorted(_keys(drop["symbol"], drop["t0"])) == sorted(f"{s} {d}" for s, d in spec.named_early),
              "3_block_is_the_frozen_block": blocks_ok, "3_halves": {fa: int(h1.sum()), fb: int(h2.sum())}, "3_halves_as_registered": (int(h1.sum()), int(h2.sum())) == tuple(spec.half_cells),
              "3_notices_by_half": {fa: int(E.loc[h1, "id"].nunique()), fb: int(E.loc[h2, "id"].nunique())} if len(E) else {},
              "3_first_and_last_t": [str(t.min()), str(t.max())] if len(E) else [],
              "3_B_source": E["B_source"].value_counts().to_dict(), "3_own_cost_cells": int((E["B_source"] != "R28's 46").sum()) if len(E) else 0,
              "4_min_share_of_bars": float(min(span)) if span else 0.0, "4_cells_under_95pct_bars": int(sum(s < MIN_BARS for s in span)),
              "4_label_share": {_days(h): float(np.isfinite(Y[h]).mean()) if len(E) else 0.0 for h in HOLDS},
              "5_min_members": {_days(h): int(NB[h].min()) if len(E) else 0 for h in HOLDS}, "5_min_members_release": int(P["rel"][2].min()) if len(E) else 0, "5_min_members_runup": int(P["ru"][2].min()) if len(E) else 0,
              "5_members_file": Path(spec.members_csv).name, "5_min_members_required": spec.min_members,
              "6_identity_max_abs_diff": {_days(h): ident[h][:2] for h in HOLDS}, "6_same_cells": all(ident[h][2] for h in HOLDS), "6_money_row_identity": d6m,
              "7_decision_after_t0": bool((t > pd.DatetimeIndex(E["t0"])).all()) if len(E) else False, "7_decision_within_5min_of_t0": bool(((t - pd.DatetimeIndex(E["t0"])) <= BAR).all()) if len(E) else False,
              "7_last_bar_at_or_before_t0": bool((pd.DatetimeIndex(E["t_last"]) <= pd.DatetimeIndex(E["t0"])).all()) if len(E) else False, "7_exits_at_or_after_the_end": exits_late,
              "market": [str(M.index[0]), str(M.index[-1])], "market_end_is_the_folds": bool(M.index[-1] <= end),
              "8_min_settlements_in_the_hold": int(E["settlements_3d"].min()) if len(E) else 0, "8_longest_stretch_without_one_h": float(E["longest_stretch_without_one_h"].max()) if len(E) else np.inf,
              "8_settlements_per_cell": E["settlements_3d"].value_counts().sort_index().to_dict() if len(E) else {},
              "8_cells_short_of_funding": [f"{r.symbol} {r.t0:%Y-%m-%d} n {r.settlements_3d} gap {r.longest_stretch_without_one_h:.1f}h" for r in short8.itertuples()]})
    V["8_status"] = "PASS" if (len(E) and not len(short8)) else "FAIL"
    V["status"] = "PASS" if (V["8_status"] == "PASS" and len(E) == spec.cells and kind_cells == spec.kind_cells and V["3_described_as_registered"] and V["3_dropped_as_registered"] and blocks_ok
                             and V["3_halves_as_registered"] and V["4_cells_under_95pct_bars"] == 0 and min(V["4_label_share"].values()) == 1.0
                             and min(V["5_min_members"].values()) >= spec.min_members and V["5_min_members_release"] >= spec.min_members and V["5_min_members_runup"] >= spec.min_members
                             and max(max(v) for v in V["6_identity_max_abs_diff"].values()) <= 1e-9 and V["6_same_cells"]
                             and d6m["unstopped_sold_gross_funding_vs_minus_a"] <= 1e-9 and d6m["unstopped_hold_is_the_gate_hold"] and d6m["unstopped_has_no_stop"]
                             and V["7_decision_after_t0"] and V["7_decision_within_5min_of_t0"] and V["7_last_bar_at_or_before_t0"] and exits_late == 0 and V["market_end_is_the_folds"]) else "FAIL"
    E_all.drop(columns=["title"]).to_csv(out / "events_all.csv", index=False)
    md = head + [f"generated {pd.Timestamp.now('UTC'):%Y-%m-%d %H:%M} UTC · commit {commit} · unit {bt.UNIT}, charged on {bt.CHARGED} · market {M.index[0]:%Y-%m-%d} → {M.index[-1]:%Y-%m-%d %H:%M}, {len(M.columns)} names · the list `{Path(spec.list_path).name}` md5 {list_md5}, the gate's kinds {list(GATE_KINDS)} ({len(L)} rows) · the benchmark's members `{Path(spec.members_csv).name}`\n",
                 f"\n## Validity: {V['status']} (the fingerprint after the run is `ft2 noticeevent check --name {name}`'s)\n", "\n```\n" + json.dumps(V, indent=1, default=str) + "\n```\n",
                 "\nRows by what became of them:\n", E_all["why"].replace("", "cell").value_counts().rename("rows").to_frame().to_markdown(), "\n"]
    if V["status"] != "PASS":
        md += [f"\n**VOID — the validity rows, the gate and the money sentence are not computed; no y of any cell is printed. The row ({spec.registration}, {', '.join(conf)}) stands in the ledger: the fold is read for this question.**\n"]
        (out / "validity.json").write_text(json.dumps(V, indent=1, default=str))
        (out / "noticeevent.md").write_text("\n".join(md))
        return "\n".join(md)
    fam = gate_rows(Y, t, h1, h2, bar, spec.seed, gh, spec.halves)
    g = fam[fam["gate"]].iloc[0]
    verdict_a = confirm_verdict(float(g["M_trim"]), float(g["se_trim"]), float(g["u_trim"]), float(g[f"M_trim {fa}"]), float(g[f"M_trim {fb}"]), bar)
    V["6_trimmed_identity_max"], V["6_k_trim"] = float(fam["trim_identity"].max()), fam["k_trim"].tolist()
    if V["6_trimmed_identity_max"] > 1e-9:
        verdict_a, V["status"] = "VOID", "FAIL"
    MS = {k: money_stats(T, t, spec.seed, k) for k, T in TT.items()}
    verdict_b = money_verdict(MS["registered"])
    V["B_every_cell_priced"] = {k: s["every_cell_priced"] for k, s in MS.items()}
    V["B_cost_rows_by_fallback"] = {"cells_with_a_day_filled_from_an_earlier_row": int((np.isfinite(TT["registered"]["leg_entry"]) & (E["B_source"] != "own day").to_numpy()).sum())}
    (out / "validity.json").write_text(json.dumps(V, indent=1, default=str))

    # the validity-of-mechanism rows — read first, no gate
    kinds = E["kind"].to_numpy()
    vrows = [_desc_row("RELEASE MOVE: all", rel_y, {"median_a": float(np.nanmedian(E["release_a"])), "median_b": float(np.nanmedian(E["release_b"]))}),
             _desc_row("run-up t0 − 24 h: all", ru_y, {"median_a": float(np.nanmedian(E["runup_a"])), "median_b": float(np.nanmedian(E["runup_b"]))})]
    for k in GATE_KINDS:
        vrows.append(_desc_row(f"RELEASE MOVE: {k}", rel_y[kinds == k]))
        vrows.append(_desc_row(f"run-up: {k}", ru_y[kinds == k]))
    vr = pd.DataFrame(vrows)
    vr.to_csv(out / "release.csv", index=False)
    md += ["\n## The rows read first — THE RELEASE MOVE (the last 5m bar closing at or before t0 → the entry bar) and THE RUN-UP (t0 − 24 h → that same bar), against the coin members, by kind; no gate\n", vr.round(1).to_markdown(index=False), "\n"]

    # gate (A)
    W = int(fam["weeks"].iloc[0])
    fam.to_csv(out / "holds.csv", index=False)
    md += [f"\n## Gate (A) — y = a − b, bps of the position; {len(E)} cells of {E['id'].nunique()} notices in {W} weeks ({int(pd.Series(listing.weeks(t)[0]).nunique())} with a cell); B {bar:.1f} (the mean of the names' own doubled round trips; own row on {V['3_own_cost_cells']} cells, R28's 46 on {len(E) - V['3_own_cost_cells']}); {DRAWS:,} draws of {BLOCK_WEEKS}-week blocks, seed {spec.seed}; the sign NEGATIVE; THE GATE ON THE 10 % TRIMMED MEAN OF THE {cand} HOLD ALONE (CONFIRMED if M_trim ≤ −B AND |u_trim| ≥ 2 AND the trimmed means of the cells released {fa} and {fb} are both < 0; NOT CONFIRMED otherwise — under the bar when |M_trim| + 1.96 se_trim < B, the opposite sign when the mirror holds); the other hold's row is DESCRIBED\n",
           fam.round(3).to_markdown(index=False), "\n", f"\n**Verdict (A): {verdict_a} — the gate hold {cand}.** MDE (2.8 se_trim) {2.8 * float(g['se_trim']):.0f}.\n",
           f"\nn released {fa} {int(h1.sum())} ({V['3_notices_by_half'][fa]} notices), {fb} {int(h2.sum())} ({V['3_notices_by_half'][fb]} notices); names {E['symbol'].nunique()}; tag {int((kinds == 'tag').sum())}, spot delisting {int((kinds == 'spot_delist').sum())}.\n"]

    # money (B)
    ms = pd.DataFrame(list(MS.values()))
    ms.to_csv(out / "money.csv", index=False)
    T = TT["registered"]
    stopped = T[T["stopped"]]
    md += [f"\n## Money (B) — THE SOLD UNIT through the harness, EVERY cell in, nothing trimmed: the entry day's legs × {spec.entry_mult:g} the name's cost row (the entry day's, else its latest within {krevent.FALLBACK_DAYS} days before), every other leg × 1, fee {taker_bps} bps a leg; hedged with the block's coin members bought one unit spread equally; closed at the bar after the first 5m close at or above {spec.stop:g} × the entry price, else at {cand}; the funding as settled; H = own + hedge, bps of the position. KEEPS if the mean H > 0 AND its u ≥ 2 (the same week-block bootstrap, the plain mean); the heavy reading (× {spec.heavy[0]:g} / × {spec.heavy[1]:g}) and the same without the stop beside, deciding nothing\n",
           ms.round(2).to_markdown(index=False), "\n", f"\n**Verdict (B): {verdict_b}.** Stopped cells: {len(stopped)} of {len(T)}.\n"]
    (out / "noticeevent.md").write_text("\n".join(md))                # the read is on disk before anything is described
    Ex = E.drop(columns=["title"]).copy()
    for k, Tk in TT.items():
        tag = k.replace(", ", "_").replace(" ", "_")
        Ex[f"H_{tag}"], Ex[f"own_{tag}"], Ex[f"hedge_{tag}"], Ex[f"stopped_{tag}"], Ex[f"exit_t_{tag}"] = Tk["H"].to_numpy(), Tk["own"].to_numpy(), Tk["hedge"].to_numpy(), Tk["stopped"].to_numpy(), Tk["exit_t"].to_numpy()
    Ex["leg_entry"], Ex["leg_exit"], Ex["cost_days_short"] = T["leg_entry"].to_numpy(), T["leg_exit"].to_numpy(), T["cost_days_short"].to_numpy()
    Ex.to_csv(out / "events.csv", index=False)                       # every cell's numbers on disk before anything is described
    verdict = f"(A) {verdict_a}; (B) {verdict_b}"
    try:
        # described — decides nothing
        desc, sold, ref = [], [], []
        mask_all = listing.member_mask(mem_all, M.columns, t)
        for h in HOLDS:
            y, d = Y[h], _days(h)
            v = y[np.isfinite(y)]
            lab = listing.label_at(close, C.fundval, rows, h)
            ya = A[h] - listing.excess(lab, own, mask_all)[1]
            desc.append({"hold": d, "median": np.median(v), "share_below_0": (v < 0).mean(), **{f"q{int(x * 100):02d}": np.quantile(v, x) for x in Q}, "min": v.min(), "max": v.max(),
                         "mean_a": np.nanmean(A[h]), "mean_b": np.nanmean(P["B"][h]), "median_a": np.nanmedian(A[h]), "median_b": np.nanmedian(P["B"][h])})
            sold.append({"hold": d, "mean_sold": -v.mean(), "trimmed_sold": -listing.trimmed(v, fundevent.k_trim(len(v))), "mean_sold_loss_capped_at_size": np.maximum(-v, -1e4).mean(), "largest_single_loss": float(v.max()),
                         "cells_y_over_5000": int((v > 5000).sum()), "share_y_over_5000": float((v > 5000).mean())})
            ref.append({"hold": d, "M_trim_against_the_full_members": listing.trimmed(ya, fundevent.k_trim(int(np.isfinite(ya).sum()))), "M_against_the_full_members": float(np.nanmean(ya)),
                        "M_trim_entry_a_day_later": listing.trimmed(P["YL"][h], fundevent.k_trim(int(np.isfinite(P["YL"][h]).sum()))), "median_entry_a_day_later": float(np.nanmedian(P["YL"][h])),
                        "M_trim_against_BTC": listing.trimmed(P["YB"][h], fundevent.k_trim(int(np.isfinite(P["YB"][h]).sum()))), "median_against_BTC": float(np.nanmedian(P["YB"][h])),
                        "M_a_alone": float(np.nanmean(A[h])), "M_trim_a_alone": listing.trimmed(A[h], fundevent.k_trim(int(np.isfinite(A[h]).sum()))), "median_a_alone": float(np.nanmedian(A[h]))})
        ycols = [f"y_{_days(h)}" for h in HOLDS]
        qtr = (t.year.astype(str) + "Q" + t.quarter.astype(str)).to_numpy()
        spot = kinds == "spot_delist"
        prior = E["prior_tag"].to_numpy().astype(bool)
        srows = []
        for k in GATE_KINDS:
            srows += _stat_rows(E, Y, t, kinds == k, "kind", k, seed=spec.seed)
        srows += _stat_rows(E, Y, t, spot & prior, "spot delisting", "tagged before", seed=spec.seed) + _stat_rows(E, Y, t, spot & ~prior, "spot delisting", "not tagged before", seed=spec.seed)
        srows += _stat_rows(E, Y, t, h1, "released", fa, seed=spec.seed) + _stat_rows(E, Y, t, h2, "released", fb, seed=spec.seed)
        for q in sorted(set(qtr)):
            srows += _stat_rows(E, Y, t, qtr == q, "calendar quarter", q, seed=spec.seed)
        splits = pd.DataFrame(srows)
        splits.to_csv(out / "splits.csv", index=False)
        per = Ex.groupby("id").agg(t0=("t0", "first"), kind=("kind", "first"), names=("symbol", "size"), release_y=("release_y", "mean"), **{c: (c, "mean") for c in ycols}, H=("H_registered", "mean"), stopped=("stopped_registered", "sum")).sort_values("t0").reset_index()
        per.to_csv(out / "notices.csv", index=False)
        per_sum = {d: {"notices": int(per[c].notna().sum()), "below_0": int((per[c] < 0).sum()), "mean_of_notice_means": float(per[c].mean()), "median_of_notice_means": float(per[c].median())} for d, c in zip([_days(h) for h in HOLDS], ycols)}
        ext = pd.concat([Ex.nsmallest(5, f"y_{cand}"), Ex.nlargest(5, f"y_{cand}")])[["symbol", "t", "kind", "prior_tag", "release_y", "runup_y", *ycols, "H_registered", "H_no_stop", "stopped_registered"]].round(0)
        st = Ex[Ex["stopped_registered"]][["symbol", "t", "kind", "exit_t_registered", *ycols, "own_registered", "hedge_registered", "H_registered", "H_no_stop"]].round(0)
        bdist = {"B": bar, "B_i_min": float(E["B_i"].min()), "B_i_median": float(E["B_i"].median()), "B_i_q90": float(E["B_i"].quantile(0.9)), "B_i_max": float(E["B_i"].max()), "R28_constant": krevent.BAR_R28,
                 **{f"source: {k}": int(v) for k, v in E["B_source"].value_counts().items()}, "cost file": "cost_daily_wide.parquet — every wide row the regression proxy `proxy_wide_cy1`"}
        perp_md = []
        Lp_all = L_full[L_full["kind"] == OTHER_KIND]
        try:
            allowed = perp_allowed(L_full)[(L_full["kind"] == OTHER_KIND).to_numpy()]
            why_perp = None
        except Exception as e:                                       # noqa: BLE001 — a described row: its absence is said, the read stands
            allowed, why_perp = np.zeros(len(Lp_all), dtype=bool), str(e)[:200]
        Lp = Lp_all[allowed].reset_index(drop=True)
        if len(Lp):
            Pp = population(M, C, mem, Lp, end, first_block, taker_bps, holds=(PERP_HOLD,))
            Ep, yp = Pp["E"], Pp["Y"][PERP_HOLD]
            po = out / OTHER_KIND
            po.mkdir(exist_ok=True)
            Pp["E_all"].drop(columns=["title"]).to_csv(po / "events_all.csv", index=False)
            Ep.drop(columns=["title"]).to_csv(po / "events.csv", index=False)
            pr = pd.DataFrame(_stat_rows(Ep, Pp["Y"], Pp["t"], np.ones(len(Ep), dtype=bool), OTHER_KIND, "the rows with a dated settlement after the 1-day exit", holds=(PERP_HOLD,), seed=spec.seed) if len(Ep) else [])
            pr.to_csv(po / "holds.csv", index=False)
            perp_md = [f"\n## THE PERPETUAL'S OWN DELISTING — described at {_days(PERP_HOLD)} only, never a gate: {len(Lp)} of the {len(Lp_all)} `{OTHER_KIND}` rows have a title that dates the settlement and a {_days(PERP_HOLD)} exit before that day begins; {len(Ep)} with a label ({Ep['id'].nunique() if len(Ep) else 0} notices; rows out: {Pp['E_all'][~Pp['E_all']['eligible']]['why'].value_counts().to_dict()})\n",
                       pr.round(1).to_markdown(index=False) if len(pr) else "no row", "\n",
                       f"\ny's median {float(np.nanmedian(yp)) if len(Ep) else float('nan'):.1f}, the share below zero {float((yp[np.isfinite(yp)] < 0).mean()) if np.isfinite(yp).any() else float('nan'):.2f}\n"]
        else:
            perp_md = [f"\n## THE PERPETUAL'S OWN DELISTING — no described row ({'the count of rows failed: ' + why_perp if why_perp else 'no row allowed by `notices.cells`'})\n"]
        md += ["\n## Described — decides nothing\n",
               f"\nThe stopped cells of the registered reading ({len(st)}; H beside what the same cell reads without the stop):\n", st.to_markdown(index=False) if len(st) else "none", "\n",
               "\nTAG against SPOT DELISTING; a delisted name tagged before against one not; the two halves by release; the calendar quarters — the same trimmed statistic with its se and u (the sub-population's own weeks), the plain mean, the median:\n", splits.round(1).to_markdown(index=False), "\n",
               f"\nPer notice (`notices.csv`: the {len(per)} instants' means): {json.dumps(per_sum, default=float)}\n", "\n" + per.round(0).to_markdown(index=False) + "\n",
               "\nThe distribution of y, and a and b apart:\n", pd.DataFrame(desc).round(1).to_markdown(index=False), "\n",
               "\nThe money of −y (no cost, no stop, no hedge's cost; the trimmed beside; a loss capped at the position's size shown beside):\n", pd.DataFrame(sold).round(3).to_markdown(index=False), "\n",
               f"\nThe five smallest and the five largest y at {cand}:\n", ext.to_markdown(index=False), "\n",
               "\nThe bar: B_i's distribution and its sources:\n", "\n```\n" + json.dumps(bdist, indent=1) + "\n```\n",
               "\n## Reference rows — no verdict (y against the FULL member file; the entry a day later; against BTC; a alone)\n", pd.DataFrame(ref).round(1).to_markdown(index=False), "\n",
               *perp_md]
    except Exception:                                                # noqa: BLE001 — a described row never costs the read: the failure is written, the verdicts above stand
        md += ["\n## Described — FAILED after the read was written (the verdicts above stand; every cell's numbers are in events.csv)\n", "\n```\n" + traceback.format_exc() + "\n```\n"]
    (out / "meta.json").write_text(json.dumps({"registration": spec.registration, "decision": spec.decision, "commit": commit, "unit": bt.UNIT, "charged": bt.CHARGED, "holds": HOLDS, "gate_hold": gh, "bar": bar,
                                                "bar_mult": krevent.BAR_MULT, "bar_r28": krevent.BAR_R28, "block_weeks": BLOCK_WEEKS, "draws": DRAWS, "seed": spec.seed, "trim_frac": TRIM_FRAC, "frozen": int(len(L_full)),
                                                "gate_rows": int(len(L)), "cells": int(len(E)), "weeks": W, "taker_bps": taker_bps, "list_md5": list_md5, "verdict": verdict, "verdict_A": verdict_a, "verdict_B": verdict_b,
                                                "named_dead": [f"{s} {d}" for s, d in spec.named_dead], "named_early": [f"{s} {d}" for s, d in spec.named_early], "split": spec.split, "halves": list(spec.halves),
                                                "stop": spec.stop, "entry_mult": spec.entry_mult, "heavy": list(spec.heavy), "strategy": spec.strategy, "guard": V["0_guard"], "money": MS,
                                                "pad_days": spec.pad_days, "market": [str(M.index[0]), str(M.index[-1])]}, indent=1, default=str))
    text = "\n".join(md)
    (out / "noticeevent.md").write_text(text)
    return text


def main(action: str, name: str | None = None, tag: str | None = None) -> None:
    fp_name = (name or NAME) + ("" if tag is None else f"_{tag}")     # a re-execution's fingerprint and check are its own
    if action == "fingerprint":
        print(krevent.fingerprint(fp_name))
    elif action == "run":
        text = run(name or NAME, tag=tag)
        print(text)
        if "**VOID" in text or '"status": "FAIL"' in text:
            sys.exit(2)
    elif action == "confirm":                                       # R114: `fingerprint --name r114`, `confirm`, `check --name r114`
        if tag is not None:
            sys.exit("noticeevent confirm: R114 has no re-execution")
        text = confirm(name or NAME114)
        print(text)
        if "**VOID" in text or '"status": "FAIL"' in text:
            sys.exit(2)
    elif action == "check":
        r = krevent.check(fp_name)
        if not r["pass"]:
            sys.exit(2)
    else:
        sys.exit(f"noticeevent: unknown action {action}")
