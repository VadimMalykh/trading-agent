"""R134 (docs/PLAN.md §8, REGISTERED 2027-01-02 04:44 UTC on Vadim's "pm go"): a prediction market's hourly "Bitcoin Up or Down"
bets — at 30 and 15 minutes before the hour ends, is the price a taker PAID a fair probability, or does a four-number rule (the
print's own price, the coin's distance from the hour's open, the mark) fitted on the hours to 2026-01-31 find bets that pay after
the fee in force on 2026-02-01 … 09-14? An exploration on history, two words, NO ledger row. Prints, not quotes.

  ft2 pm check   validity (1)–(3), label-free: by month the hours, the markets paged to their end, the rows in the windows, the
                 hour-marks with an entry-size print a side, the seconds without a candle, the hours without a sigma — counts and
                 clocks only; no price, no outcome, no result
  ft2 pm read    ONCE → output/pm/ (refuses a draft, a second run, a missing or failed check)

The files are `scripts/r134_pm_fetch.py`'s, under data/raw/external/pm_r134/. What the registration left to the code, written
BEFORE any of them was fetched:

  - The hours: the audit's BTC list inside the registered tgz (md5 checked before a row is parsed); a row enters with `later` false,
    a condition id and an hour parsed from its slug; rows repeated by the pager count once; ONE market an hour — the larger traded
    volume (none = the smallest), then the smaller event id. FIT = the hour ends at or before 2026-02-01 00:00 UTC, JUDGED = it
    starts at or after it. A market "carries the schedule in force" when its own fee fields say `feeType` = `crypto_fees_v2`.
  - A market's trades: the fetch's LAST line of that market; it counts as "paged to its end" only with `closed` true and no failure.
    A market that is not contributes no row (counted). The rows on disk are the two windows' alone: [Mk + 15 s, Mk + 75 s).
  - A side's token: the listing's `outcomes` gives the label of each outcome index ("Up" / "Down", letter case ignored); the
    resolution is the index whose `outcomePrices` entry is 1 with the other 0 — anything else is "no resolution" (counted).
  - The entry print of a side at a mark: among the window's rows that are a BUY of the side's index with price × size ≥ 20 USD, the
    earliest stamp; within that second the highest price. Outside [0.05, 0.95] → no row for the side at that mark.
  - The candles: every 1-second row of the archive's files on one grid of seconds; O = the open of the second the hour starts with;
    P = the close of the second that ENDS at t − 15 s (its open time is t − 16 s), or the latest close up to 5 s older; sigma = the
    standard deviation (ddof 1) of the log changes between the closes of consecutive minutes' last seconds over the 24 hours before
    the hour's start, at least 1,000 of the 1,440 finite, over √60. A row without O, P or sigma is dropped (counted).
  - The rule's four numbers: a plain logistic fit (Newton steps, no penalty) of the resolution on [1, ln(a / (1 − a)), z_S, k = 2]
    over ALL of FIT's rows — both sides and both marks, one row each; written to `coef.json` before JUDGED's outcomes are joined.
  - A bet: e = q − a − 0.01·a·(1 − a) ≥ 0.02; of an hour-mark's two sides the larger e. Result a share: won − a − 0.01·a·(1 − a).
  - The statistic: N = the mean result × 100 (points); se_d = the cluster-robust standard error of that mean with the UTC day of the
    hour's start as the cluster (√(D / (D − 1) · Σ_d (Σ_{i in d} (r_i − N))²) / B); t_d = N / se_d. The MDE printed BEFORE N uses the
    entry prices alone: 2.8 × √(Σ a(1 − a)) / B.
  - The bar: PAYS A TAKER IN HISTORY = B ≥ 200 and N > 0 and t_d ≥ 3.0 and the mean result on the schedule-in-force markets > 0;
    otherwise NOT DETECTABLE. No third word.
  - Validity (4): the resolution present for ≥ 99 % of the hours and equal to the candle's own close ≥ open (the close of the hour's
    last second against the open of its first) on ≥ 99 % of those with both — else VOID before any result; the venue's stands.
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import tarfile
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

REG = "R134"
HEAD = f"### {REG} — REGISTERED"
PLAN_MD = Path("docs/PLAN.md")
OUT = Path("output/pm")
RAW = Path("data/raw/external/pm_r134")
LIST_TGZ = (Path("output/ew/ew_pm_markets.tgz"), "af0e451399d325579c27530471fee9f9")
LIST_MEMBER = "out/ew_pm_markets_BTC.jsonl"
CUT_S = int(pd.Timestamp("2026-09-15", tz="UTC").timestamp())        # no trade and no candle at or after it
SPLIT_S = int(pd.Timestamp("2026-02-01", tz="UTC").timestamp())      # FIT ends here, JUDGED starts here
MARKS, LAG, WIN = (1800, 2700), 15, 60
FLOOR_USD, BAND, MARGIN, FEE_RATE = 20.0, (0.05, 0.95), 0.02, 0.01
BACK_S, MIN_MINUTES, Z_CLIP = 5, 1000, 6.0
T_BAR, MIN_BETS = 3.0, 200
MIN_MARKS, MIN_PAGED, MIN_SECONDS, MIN_RESOLVED, MIN_EQUAL = 2000, 0.99, 0.999, 0.99, 0.99
V2 = "crypto_fees_v2"
WORD_YES, WORD_NO = "PAYS A TAKER IN HISTORY", "NOT DETECTABLE"
SIDES = ("UP", "DOWN")


def _reg() -> str:
    """Validity (0) and the draft's guard: a commit id, the REGISTERED heading, not read before."""
    commit = os.environ.get("FT2_COMMIT", "")
    if not commit:
        raise SystemExit(f"{REG}: FT2_COMMIT is not set — launch from a clean tree with the commit's id (validity (0))")
    if (OUT / "read.json").exists():
        raise SystemExit(f"{REG} is READ — {OUT / 'read.json'} exists; it is read once")
    if HEAD not in PLAN_MD.read_text(encoding="utf-8"):
        raise SystemExit(f"{REG}: {PLAN_MD} carries no '{HEAD}' heading — a draft is not coded against, fetched for or read")
    return commit


# ---------------------------------------------------------------------------------------------------------------- the hours
def _eid(x) -> tuple:
    s = str(x)
    return (0, int(s), "") if s.isdigit() else (1, 0, s)


def hours(spec=None) -> pd.DataFrame:
    """Validity (1), then the cells: one market an hour. → cond, h_start, h_end (epoch s), half, v2, month, day."""
    path, want = LIST_TGZ if spec is None else spec
    got = hashlib.md5(Path(path).read_bytes()).hexdigest()
    if want is not None and got != want:
        raise SystemExit(f"{REG} VOID (validity (1)): {path} is {got}, registered {want} — no row was parsed")
    with tarfile.open(path) as tf:
        raw = tf.extractfile(LIST_MEMBER).read().decode()
    seen, rows = set(), []
    for line in raw.splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        k = (r.get("event_id"), r.get("cond"), r.get("end"))
        if k in seen or r.get("later") or not r.get("h_end") or not r.get("cond"):
            continue
        seen.add(k)
        he = int(pd.Timestamp(r["h_end"]).timestamp())
        vol = r.get("vol")
        rows.append({"cond": r["cond"], "h_end": he, "vol": -1.0 if vol is None else float(vol), "eid": _eid(r.get("event_id")),
                     "v2": bool((r.get("fee") or {}).get("feeType") == V2)})
    d = pd.DataFrame(rows)
    d["listed"] = len(d)
    d = d.sort_values(["h_end", "vol", "eid"], ascending=[True, False, True]).drop_duplicates("h_end", keep="first").drop(columns=["eid"]).reset_index(drop=True)
    if (d.h_end > CUT_S).any() or (d.h_end % 3600 != 0).any():
        raise SystemExit(f"{REG} VOID: an hour ends after 2026-09-15 00:00 UTC or off the hour — no row was parsed further")
    d["h_start"] = d.h_end - 3600
    d["half"] = np.where(d.h_end <= SPLIT_S, "FIT", "JUDGED")
    d["day"] = d.h_start // 86400
    d["month"] = pd.to_datetime(d.h_start, unit="s", utc=True).dt.strftime("%Y-%m")
    return d


# ---------------------------------------------------------------------------------------------------------------- the fetched files
def load_trades(path=None) -> dict:
    """cond → the fetch's last line of that market."""
    out = {}
    p = Path(RAW / "r134_trades.jsonl" if path is None else path)
    with open(p) as f:
        for line in f:
            try:
                r = json.loads(line)
            except Exception:                                      # noqa: BLE001 — a line cut by a stopped run
                continue
            out[r["cond"]] = r
    return out


def paged(rec: dict | None) -> bool:
    return bool(rec and rec.get("closed") and not rec.get("fail"))


def load_resolution(path=None) -> dict:
    """cond → {"labels": {index: "UP" | "DOWN"}, "win": index or None}."""
    out = {}
    p = Path(RAW / "r134_resolution.jsonl" if path is None else path)
    for line in open(p):
        r = json.loads(line)
        oc, pr = r.get("outcomes"), r.get("outcomePrices")
        labels = {i: str(x).strip().upper() for i, x in enumerate(oc)} if isinstance(oc, list) else {}
        win = None
        try:
            v = [float(x) for x in pr]
            if len(v) == 2 and sorted(v) == [0.0, 1.0]:
                win = int(v.index(1.0))
        except Exception:                                          # noqa: BLE001
            win = None
        if set(labels.values()) != set(SIDES) or len(labels) != 2:
            labels = {}
        out[r["cond"]] = {"labels": labels, "win": win}
    return out


class Candles:
    """The archive's 1-second rows on one grid: `open[i]`, `close[i]` of the second that starts at t0 + i (NaN where none)."""

    def __init__(self, t0: int, open_: np.ndarray, close: np.ndarray):
        self.t0, self.open, self.close, self.n = int(t0), open_, close, len(close)

    def open_at(self, s: int) -> float:
        i = int(s) - self.t0
        return float(self.open[i]) if 0 <= i < self.n else np.nan

    def close_end(self, s: int, back: int = BACK_S) -> float:
        """The close of the second that ENDS at s; the latest close up to `back` seconds older if that one is missing."""
        i = int(s) - 1 - self.t0
        for j in range(i, i - back - 1, -1):
            if 0 <= j < self.n and np.isfinite(self.close[j]):
                return float(self.close[j])
        return np.nan

    def sigma(self, h_start: int) -> float:
        i = int(h_start) - 86400 + 60 * np.arange(1441) - 1 - self.t0
        if i[0] < 0 or i[-1] >= self.n:
            return np.nan
        d = np.diff(np.log(self.close[i]))
        d = d[np.isfinite(d)]
        if len(d) < MIN_MINUTES:
            return np.nan
        s = float(d.std(ddof=1)) / np.sqrt(60.0)
        return s if s > 0 else np.nan

    def candle_up(self, h_start: int):
        o, c = self.open_at(h_start), self.close_end(int(h_start) + 3600, back=0)
        return None if not (np.isfinite(o) and np.isfinite(c)) else bool(c >= o)

    def missing(self, a: int, b: int) -> tuple[int, int]:
        """(seconds in [a, b), of them without a candle)."""
        i, j = max(0, int(a) - self.t0), min(self.n, int(b) - self.t0)
        out_of_grid = (int(b) - int(a)) - max(0, j - i)
        return int(b) - int(a), int(out_of_grid + (~np.isfinite(self.close[i:j])).sum())


def parse_kline_zip(path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(open time s, open, close) of one archive file. The stamp is ms or, from 2025, µs."""
    with zipfile.ZipFile(path) as z:
        raw = z.read(z.namelist()[0])
    d = pd.read_csv(io.BytesIO(raw), header=None, usecols=[0, 1, 4], names=["t", "o", "c"], dtype=str)
    d = d[d.t.str.fullmatch(r"\d+")]
    t = d.t.astype("int64").to_numpy()
    t = np.where(t > 10**14, t // 10**6, np.where(t > 10**11, t // 10**3, t))
    return t, d.o.astype("float64").to_numpy(), d.c.astype("float64").to_numpy()


def load_candles(folder=None) -> tuple[Candles, dict]:
    """Every file of the folder on one grid. Validity (2): a candle at or after the cut VOIDS before any price is used."""
    folder = Path(RAW / "klines" if folder is None else folder)
    files = sorted(folder.glob("BTCUSDT-1s-*.zip"))
    if not files:
        raise SystemExit(f"{REG}: no candle file under {folder}")
    parts, past = [], 0
    for f in files:
        t, o, c = parse_kline_zip(f)
        past += int((t >= CUT_S).sum())
        parts.append((t, o, c))
    if past:
        raise SystemExit(f"{REG} VOID (validity (2)): {past} candles at or after 2026-09-15 00:00 UTC — no price was used")
    t0, t1 = min(int(p[0].min()) for p in parts), max(int(p[0].max()) for p in parts) + 1
    op, cl = np.full(t1 - t0, np.nan), np.full(t1 - t0, np.nan)
    for t, o, c in parts:
        op[t - t0], cl[t - t0] = o, c
    return Candles(t0, op, cl), {"files": len(files), "first_second": t0, "last_second": t1 - 1, "candles_at_or_after_the_cut": past}


# ---------------------------------------------------------------------------------------------------------------- the rows
def entry(kept, idx: int, win: tuple[int, int]):
    """The entry print of outcome index `idx` in a window: (stamp, price, size), or None."""
    best = None
    for t, side, oi, p, s in kept:
        if not (win[0] <= t < win[1]) or side != "BUY" or oi != idx or p is None or s is None or not (p * s >= FLOOR_USD):
            continue
        if best is None or t < best[0] or (t == best[0] and p > best[1]):
            best = (int(t), float(p), float(s))
    return best


def windows(h_start: int):
    return [(int(h_start) + m + LAG, int(h_start) + m + LAG + WIN) for m in MARKS]


def marks_count(H: pd.DataFrame, T: dict) -> pd.DataFrame:
    """Label-free, for the check: per hour whether its market is paged to its end, the rows in the windows and, a mark, whether an
    entry-size BUY print exists of outcome index 0, of index 1, of either. The prices go no further than the 20 USD line."""
    rows = []
    for r in H.itertuples():
        rec = T.get(r.cond)
        ok = paged(rec)
        kept = rec["kept"] if ok else []
        row = {"cond": r.cond, "half": r.half, "month": r.month, "paged": ok, "fetched": rec is not None, "window_rows": len(kept),
               "in_frame_at_or_after_the_cut": sum(1 for x in kept if x[0] >= CUT_S), "served_at_or_after_the_cut": int(rec.get("n_cut") or 0) if rec else 0,
               "pages": int(rec.get("pages") or 0) if rec else 0, "trades": int(rec.get("rows") or 0) if rec else 0}
        for k, w in enumerate(windows(r.h_start), 1):
            e0, e1 = entry(kept, 0, w) is not None, entry(kept, 1, w) is not None
            row[f"m{k}_0"], row[f"m{k}_1"], row[f"m{k}_any"] = e0, e1, e0 or e1
        rows.append(row)
    return pd.DataFrame(rows)


def build_rows(H: pd.DataFrame, T: dict, R: dict, K: Candles, lag: int = LAG) -> tuple[pd.DataFrame, dict]:
    """One row a side a mark an hour, WITHOUT an outcome: the entry print and the coin's state read `lag` seconds before its stamp
    (the windows are the registered ones whatever `lag` is). Beside, the counts of what fell out and why."""
    rows, why = [], {"market_not_paged_to_its_end": 0, "no_side_labels": 0, "no_open_of_the_hour": 0, "no_sigma": 0,
                     "side_marks_without_an_entry_print": 0, "entry_price_outside_the_band": 0, "no_candle_before_the_print": 0}
    for r in H.itertuples():
        rec = T.get(r.cond)
        if not paged(rec):
            why["market_not_paged_to_its_end"] += 1
            continue
        lab = (R.get(r.cond) or {}).get("labels") or {}
        if not lab:
            why["no_side_labels"] += 1
            continue
        O, sig = K.open_at(r.h_start), K.sigma(r.h_start)
        if not (np.isfinite(O) and O > 0):
            why["no_open_of_the_hour"] += 1
            continue
        if not np.isfinite(sig):
            why["no_sigma"] += 1
            continue
        kept = rec["kept"]
        for k, w in enumerate(windows(r.h_start), 1):
            for idx, side in sorted(lab.items()):
                e = entry(kept, idx, w)
                if e is None:
                    why["side_marks_without_an_entry_print"] += 1
                    continue
                t, a, size = e
                if not (BAND[0] <= a <= BAND[1]):
                    why["entry_price_outside_the_band"] += 1
                    continue
                s = t - lag
                P = K.close_end(s)
                if not (np.isfinite(P) and P > 0):
                    why["no_candle_before_the_print"] += 1
                    continue
                left = r.h_end - s
                z = float(np.clip(np.log(P / O) / (sig * np.sqrt(left)), -Z_CLIP, Z_CLIP))
                after = sum(p * q for tt, sd, oi, p, q in kept if w[0] <= tt < w[1] and tt >= t and sd == "BUY" and oi == idx and p is not None and q is not None and p <= a)
                rows.append({"cond": r.cond, "h_start": r.h_start, "half": r.half, "month": r.month, "day": r.day, "v2": r.v2, "k": k, "side": side, "idx": idx,
                             "t": t, "a": a, "size": size, "usd": a * size, "usd_at_or_under_a_after": float(after), "z": z, "zS": z if side == "UP" else -z,
                             "left": left, "sigma": sig})
    return pd.DataFrame(rows), why


def join(rows: pd.DataFrame, R: dict, half: str | None = None) -> pd.DataFrame:
    """The venue's resolution joined to the rows of one half (or of all): `won` = 1 if the row's side is the resolved one. A row
    whose market has no clean resolution is dropped."""
    d = rows if half is None else rows[rows.half == half]
    win = d.cond.map(lambda c: (R.get(c) or {}).get("win"))
    d = d[win.notna()].copy()
    d["won"] = (win[win.notna()].astype(int).to_numpy() == d.idx.to_numpy()).astype(float)
    return d.reset_index(drop=True)


# ---------------------------------------------------------------------------------------------------------------- the rule
def features(d: pd.DataFrame) -> np.ndarray:
    a = d.a.to_numpy()
    return np.column_stack([np.ones(len(d)), np.log(a / (1 - a)), d.zS.to_numpy(), (d.k.to_numpy() == 2).astype(float)])


def fit(X: np.ndarray, y: np.ndarray, iters: int = 100) -> tuple[np.ndarray, np.ndarray]:
    """A plain logistic fit by Newton steps. → (the numbers, their plain standard errors)."""
    b = np.zeros(X.shape[1])
    for _ in range(iters):
        p = 1 / (1 + np.exp(-(X @ b)))
        step = np.linalg.solve(X.T @ (X * (p * (1 - p))[:, None]) + 1e-10 * np.eye(len(b)), X.T @ (y - p))
        b = b + step
        if np.abs(step).max() < 1e-10:
            break
    p = 1 / (1 + np.exp(-(X @ b)))
    return b, np.sqrt(np.diag(np.linalg.inv(X.T @ (X * (p * (1 - p))[:, None]) + 1e-10 * np.eye(len(b)))))


def fee(a):
    return FEE_RATE * a * (1 - a)


def bets(d: pd.DataFrame, b: np.ndarray) -> pd.DataFrame:
    """The rule on rows: q, e; a bet where e ≥ the margin, of an hour-mark's two sides the larger e. Needs no outcome."""
    d = d.copy()
    d["q"] = 1 / (1 + np.exp(-(features(d) @ b)))
    d["e"] = d.q - d.a - fee(d.a)
    x = d[d.e >= MARGIN].sort_values(["cond", "k", "e"], ascending=[True, True, False]).drop_duplicates(["cond", "k"], keep="first")
    return x.sort_values(["h_start", "k"]).reset_index(drop=True)


def mde0(a: np.ndarray) -> float:
    """From the entry prices alone, in points: 2.8 × √(Σ a(1 − a)) / B."""
    return float(2.8 * np.sqrt((a * (1 - a)).sum()) / len(a) * 100) if len(a) else np.nan


def stats(x: pd.DataFrame) -> dict:
    """N (points), its day-clustered standard error and t. `x` carries `won`."""
    if not len(x):
        return {"B": 0}
    r = (x.won - x.a - fee(x.a)).to_numpy()
    N = float(r.mean())
    s = pd.Series(r - N).groupby(x.day.to_numpy()).sum().to_numpy()
    D = len(s)
    se = float(np.sqrt(D / (D - 1) * (s ** 2).sum()) / len(r)) if D > 1 else np.nan
    return {"B": int(len(r)), "days": int(D), "N": N * 100, "se_d": se * 100, "t_d": N / se if se and se > 0 else np.nan, "won_share": float(x.won.mean()),
            "mean_a": float(x.a.mean()), "mean_e_of_the_rule": float(x.e.mean() * 100) if "e" in x else None,
            "return_on_the_money_staked": float(r.sum() / x.a.sum())}


def verdict(s: dict, s_v2: dict) -> str:
    """R134's Bar line: two words."""
    ok = s.get("B", 0) >= MIN_BETS and s["N"] > 0 and s["t_d"] >= T_BAR and s_v2.get("B", 0) > 0 and s_v2["N"] > 0
    return WORD_YES if ok else WORD_NO


# ---------------------------------------------------------------------------------------------------------------- check
def _check_pass(rep: dict) -> bool:
    return bool(rep["markets_paged_to_their_end_share"] >= MIN_PAGED and rep["seconds_with_a_candle_share"] >= MIN_SECONDS
                and rep["hour_marks_with_an_entry_size_print"]["FIT"] >= MIN_MARKS and rep["hour_marks_with_an_entry_size_print"]["JUDGED"] >= MIN_MARKS
                and rep["validity_2"]["trade_rows_in_a_frame_at_or_after_the_cut"] == 0 and rep["validity_2"]["candles_at_or_after_the_cut"] == 0)


def check() -> None:
    """Validity (1)–(3), label-free — read by a person before the read. Counts and clocks only."""
    commit = _reg()
    H = hours()
    print(f"{REG} check: commit {commit}; validity (1) PASS — the list's md5; {int(H.listed.iloc[0])} listed markets with an hour, {len(H)} hours "
          f"(FIT {int((H.half == 'FIT').sum())}, JUDGED {int((H.half == 'JUDGED').sum())}; carrying the schedule in force {int(H.v2.sum())})", flush=True)
    T = load_trades()
    K, kinfo = load_candles()
    m = marks_count(H, T)
    span = (int(H.h_start.min()) - 86400, int(H.h_end.max()))          # a day before the first hour … the last hour's end (at most the cut)
    secs, miss = K.missing(*span)
    sig = np.array([np.isfinite(K.sigma(h)) for h in H.h_start])
    opn = np.array([np.isfinite(K.open_at(h)) for h in H.h_start])
    m["no_sigma"], m["no_open"] = ~sig, ~opn
    g = m.groupby("month")
    by = pd.DataFrame({"hours": g.size(), "fetched": g.fetched.sum(), "paged_to_the_end": g.paged.sum(), "pages": g.pages.sum(), "trades_served": g.trades.sum(),
                       "window_rows": g.window_rows.sum(), "m1_index0": g.m1_0.sum(), "m1_index1": g.m1_1.sum(), "m1_either": g.m1_any.sum(),
                       "m2_index0": g.m2_0.sum(), "m2_index1": g.m2_1.sum(), "m2_either": g.m2_any.sum(), "hours_without_sigma": g.no_sigma.sum(),
                       "hours_without_their_open": g.no_open.sum()})
    ms = {}
    for mo in sorted(m.month.unique()):
        a = int(pd.Timestamp(mo + "-01", tz="UTC").timestamp())
        b = min(span[1], int((pd.Timestamp(mo + "-01", tz="UTC") + pd.offsets.MonthBegin(1)).timestamp()))
        ms[mo] = K.missing(max(a, span[0]), b)[1]
    by["seconds_without_a_candle"] = pd.Series(ms)
    marks = {h: int(m[m.half == h].m1_any.sum() + m[m.half == h].m2_any.sum()) for h in ("FIT", "JUDGED")}
    rep = {"registration": REG, "checked_at": pd.Timestamp.now(tz="UTC").isoformat(timespec="seconds"), "commit": commit,
           "hours": {"listed_markets": int(H.listed.iloc[0]), "hours": int(len(H)), "FIT": int((H.half == "FIT").sum()), "JUDGED": int((H.half == "JUDGED").sum()),
                     "carrying_the_schedule_in_force": int(H.v2.sum()), "first": str(pd.Timestamp(int(H.h_start.min()), unit="s", tz="UTC")),
                     "last_end": str(pd.Timestamp(int(H.h_end.max()), unit="s", tz="UTC"))},
           "markets_fetched": int(m.fetched.sum()), "markets_paged_to_their_end": int(m.paged.sum()), "markets_paged_to_their_end_share": round(float(m.paged.mean()), 5),
           "pages": int(m.pages.sum()), "trades_served": int(m.trades.sum()), "window_rows": int(m.window_rows.sum()),
           "validity_2": {"trade_rows_in_a_frame_at_or_after_the_cut": int(m.in_frame_at_or_after_the_cut.sum()),
                          "trade_rows_served_at_or_after_the_cut (dropped by the fetch, in no frame)": int(m.served_at_or_after_the_cut.sum()),
                          "candles_at_or_after_the_cut": kinfo["candles_at_or_after_the_cut"]},
           "candles": {**kinfo, "span_seconds": secs, "without_a_candle": miss}, "seconds_with_a_candle_share": round(1 - miss / secs, 6),
           "hours_without_sigma": int((~sig).sum()), "hours_without_their_open": int((~opn).sum()),
           "hour_marks_with_an_entry_size_print": marks,
           "hour_marks_with_an_entry_size_print_of_BOTH_indexes": {h: int((m[m.half == h].m1_0 & m[m.half == h].m1_1).sum() + (m[m.half == h].m2_0 & m[m.half == h].m2_1).sum()) for h in ("FIT", "JUDGED")},
           "by_month": {k: {c: int(v) for c, v in row.items()} for k, row in by.iterrows()}}
    rep["pass"] = _check_pass(rep)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "check.json").write_text(json.dumps(rep, indent=1, default=str))
    print(json.dumps({k: v for k, v in rep.items() if k != "by_month"}, indent=1, default=str))
    print(by.to_string())
    print(f"\n{REG} check (no price, outcome or result read): {'PASS' if rep['pass'] else 'NOT PASSED — the read would not be read; nothing is spent'}", flush=True)


# ---------------------------------------------------------------------------------------------------------------- read
def _tab(x: pd.DataFrame, by) -> dict:
    out = {}
    for k, g in x.groupby(by):
        s = stats(g)
        out[str(k)] = {"B": s["B"], "N": round(s["N"], 2), "t_d": None if not np.isfinite(s.get("t_d", np.nan)) else round(s["t_d"], 2), "mean_a": round(s["mean_a"], 3)}
    return out


def _calibration(d: pd.DataFrame) -> dict:
    out = {}
    for half, g in d.groupby("half"):
        t = g.assign(tenth=np.clip((g.a * 10).astype(int), 0, 9)).groupby("tenth").agg(rows=("a", "size"), mean_a=("a", "mean"), share_won=("won", "mean"))
        out[half] = {f"{i / 10:.1f}–{(i + 1) / 10:.1f}": {"rows": int(r.rows), "mean_a": round(float(r.mean_a), 4), "share_won": round(float(r.share_won), 4),
                                                           "won_less_a_points": round(float(r.share_won - r.mean_a) * 100, 2)} for i, r in t.iterrows()}
    return out


def described(fitd: pd.DataFrame, jud: pd.DataFrame, x: pd.DataFrame, b: np.ndarray, se: np.ndarray, H, T, R, K, eq: dict) -> dict:
    """No gate, none a candidate. Each row is tried on its own: one that fails says so and the rest stand."""
    d = {}

    def put(key, fn):
        try:
            d[key] = fn()
        except Exception as e:                                     # noqa: BLE001
            d[key] = f"FAILED: {e!r}"[:300]

    put("the_four_numbers [b0, b1 ln(a/(1-a)), b2 z_S, b3 mark 2] and their plain standard errors", lambda: {"b": [round(float(v), 4) for v in b], "se": [round(float(v), 4) for v in se], "fit_rows": int(len(fitd))})
    put("the_same_rule_on_FIT_in_sample", lambda: {k: (round(v, 3) if isinstance(v, float) else v) for k, v in stats(bets(fitd, b)).items()})
    put("calibration_by_price_tenth_and_half (all rows; a taker's price against the share won)", lambda: _calibration(pd.concat([fitd, jud], ignore_index=True)))
    put("rows", lambda: {"FIT": int(len(fitd)), "JUDGED": int(len(jud)), "JUDGED_hour_marks": int(jud.drop_duplicates(["cond", "k"]).shape[0])})
    if len(x):
        put("bets_by_mark", lambda: _tab(x, "k"))
        put("bets_by_side", lambda: _tab(x, "side"))
        put("bets_by_price_band", lambda: _tab(x.assign(band=np.where(x.a < 0.30, "under 0.30", np.where(x.a <= 0.70, "0.30 … 0.70", "over 0.70"))), "band"))
        put("bets_by_month", lambda: _tab(x, "month"))
        put("bets_on_the_schedule_in_force_markets", lambda: {k: (round(v, 3) if isinstance(v, float) else v) for k, v in stats(x[x.v2]).items()})
        put("bets_on_the_other_markets", lambda: {k: (round(v, 3) if isinstance(v, float) else v) for k, v in stats(x[~x.v2]).items()})
        put("dollars (the only size fact a trade list holds)", lambda: {"entry_print_usd_median": round(float(x.usd.median()), 0), "entry_print_usd_p10": round(float(x.usd.quantile(0.1)), 0),
                                                                        "taker_buys_at_or_under_a_in_the_rest_of_the_window_usd_median": round(float(x.usd_at_or_under_a_after.median()), 0),
                                                                        "p10": round(float(x.usd_at_or_under_a_after.quantile(0.1)), 0), "p90": round(float(x.usd_at_or_under_a_after.quantile(0.9)), 0)})
        put("bets_a_day", lambda: round(len(x) / max(1, H[H.half == "JUDGED"].day.nunique()), 2))

    def lagged(lag):
        rr, _ = build_rows(H[H.half == "JUDGED"], T, R, K, lag=lag)
        return {k: (round(v, 3) if isinstance(v, float) else v) for k, v in stats(bets(join(rr, R), b)).items()}

    put("the_frozen_rule_with_the_coin_read_5_s_before_the_stamp (is the result a race?)", lambda: lagged(5))
    put("the_frozen_rule_with_the_coin_read_30_s_before_the_stamp", lambda: lagged(30))
    put("the_candles_own_close_at_or_above_open_against_the_resolution", lambda: eq)
    return d


def resolution_check(H: pd.DataFrame, R: dict, K: Candles) -> dict:
    """Validity (4)'s two shares and the hours where the candle and the venue differ (their starts)."""
    res = H.cond.map(lambda c: (R.get(c) or {}).get("win"))
    lab = H.cond.map(lambda c: (R.get(c) or {}).get("labels") or {})
    have = res.notna() & lab.map(bool)
    both = same = 0
    diff = []
    for r, w, lb, ok in zip(H.itertuples(), res, lab, have):
        if not ok:
            continue
        up = K.candle_up(r.h_start)
        if up is None:
            continue
        both += 1
        if (lb[int(w)] == "UP") == up:
            same += 1
        else:
            diff.append(str(pd.Timestamp(int(r.h_start), unit="s", tz="UTC")))
    return {"hours": int(len(H)), "with_a_resolution": int(have.sum()), "share_with_a_resolution": round(float(have.mean()), 5), "with_a_candle_too": both,
            "equal": same, "share_equal": round(same / both, 5) if both else 0.0, "differ": len(diff), "the_hours_that_differ (first 30)": diff[:30]}


def read() -> None:
    """R134, ONCE: validity (0)–(4), the fit on FIT (written before JUDGED's outcomes are joined), the MDE, the bets against the
    two-word bar, then the described rows → output/pm/. No ledger row."""
    commit = _reg()
    chk = json.loads((OUT / "check.json").read_text()) if (OUT / "check.json").exists() else None
    if chk is None or not chk.get("pass"):
        raise SystemExit(f"{REG}: the label-free check ({OUT / 'check.json'}) is missing or did not pass — validity (3) comes BEFORE the read")
    H = hours()
    T = load_trades()
    R = load_resolution()
    K, kinfo = load_candles()
    print(f"{REG}: commit {commit}; validity (1) PASS; {len(H)} hours; the check of {chk['checked_at']} at {chk['commit']} passed", flush=True)
    in_frame = sum(1 for c in H.cond for x in ((T.get(c) or {}).get("kept") or []) if x[0] >= CUT_S)
    print(f"validity (2): trade rows in a frame at or after 2026-09-15 00:00 UTC: {in_frame}; candles: {kinfo['candles_at_or_after_the_cut']}", flush=True)
    if in_frame:
        raise SystemExit(f"{REG} VOID (validity (2)): {in_frame} trade rows at or after the cut — no result was read")
    eq = resolution_check(H, R, K)
    print(f"validity (4): {json.dumps(eq)}", flush=True)
    if eq["share_with_a_resolution"] < MIN_RESOLVED or eq["share_equal"] < MIN_EQUAL:
        raise SystemExit(f"{REG} VOID (validity (4)): the resolution is present on {eq['share_with_a_resolution']:.4f} of the hours and equals the candle on {eq['share_equal']:.4f} — no result was read")
    rows, why = build_rows(H, T, R, K)
    OUT.mkdir(parents=True, exist_ok=True)
    fitd = join(rows, R, "FIT")
    b, se = fit(features(fitd), fitd.won.to_numpy())
    (OUT / "coef.json").write_text(json.dumps({"registration": REG, "commit": commit, "written_at": pd.Timestamp.now(tz="UTC").isoformat(timespec="seconds"),
                                               "features": ["1", "ln(a/(1-a))", "z_S", "k=2"], "b": [float(v) for v in b], "se_plain": [float(v) for v in se], "fit_rows": int(len(fitd))}, indent=1))
    print(f"  the four numbers, fitted on FIT's {len(fitd)} rows and written to {OUT / 'coef.json'} before JUDGED's outcomes are joined: {np.round(b, 4).tolist()}", flush=True)
    cand = bets(rows[rows.half == "JUDGED"], b)
    print(f"  JUDGED: {int((rows.half == 'JUDGED').sum())} rows; the bets B = {len(cand)}; the MDE, from the entry prices alone, BEFORE N: {mde0(cand.a.to_numpy()):.2f} points", flush=True)
    jud = join(rows, R, "JUDGED")
    x = bets(jud, b)
    s, s2 = stats(x), stats(x[x.v2]) if len(x) else {"B": 0}
    rec = {"registration": REG, "read_at": pd.Timestamp.now(tz="UTC").isoformat(timespec="seconds"), "commit": commit, "check": {"at": chk["checked_at"], "commit": chk["commit"]},
           "hours": int(len(H)), "validity_2": {"trade_rows_in_a_frame_at_or_after_the_cut": in_frame, **kinfo}, "validity_4": eq, "rows_that_fell_out": why,
           "rows": {"all": int(len(rows)), "FIT_with_a_resolution": int(len(fitd)), "JUDGED_with_a_resolution": int(len(jud))},
           "b": [float(v) for v in b], "mde_from_the_entry_prices_alone": mde0(cand.a.to_numpy()), "bets_before_the_outcomes": int(len(cand))}
    if s.get("B", 0) < MIN_BETS:
        line = WORD_NO
        print(f"  the bets — **{line}** (B = {s.get('B', 0)} < {MIN_BETS}: the rule finds too few bets to speak" + (f"; their mean result {s['N']:+.2f} points, described" if s.get("B", 0) else "") + ")", flush=True)
    else:
        line = verdict(s, s2)
        print(f"  the bets — **{line}**: N {s['N']:+.2f} points a share on B = {s['B']} bets, {s['days']} days; se_d {s['se_d']:.2f}, t_d {s['t_d']:+.2f}; "
              f"on the schedule-in-force markets {s2.get('N', float('nan')):+.2f} on {s2.get('B', 0)}; the return on the money staked {s['return_on_the_money_staked']:+.4f}", flush=True)
    rec.update({"verdict": line, "bets": s, "bets_on_the_schedule_in_force_markets": s2})
    (OUT / "read.json").write_text(json.dumps(rec, indent=1, default=str))
    pd.concat([fitd, jud], ignore_index=True).to_parquet(OUT / "rows.parquet", index=False)
    x.to_parquet(OUT / "bets.parquet", index=False)
    print(f"\n{REG} READ — the line: **{line}**", flush=True)
    rec["described"] = described(fitd, jud, x, b, se, H, T, R, K, eq)
    (OUT / "read.json").write_text(json.dumps(rec, indent=1, default=str))
    print("described (no gate):", json.dumps(rec["described"], indent=1, default=str), flush=True)


ACTIONS = {"check": check, "read": read}


def main(action: str) -> None:
    ACTIONS[action]()
