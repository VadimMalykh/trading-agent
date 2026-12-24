"""Decision EI1 (Vadim's "EI1", 2026-12-24; docs/PLAN.md P8): the weekend book on PAPER and the order book's DEPTH, recorded forward on
the serve host. No order, no key — every call here is the exchange's public REST. Runbook: docs/SERVE.md ("ft2-wkpaper").

The rule is R109's book (A) (PLAN §8 R109 / R110 / R124), not a character of it changed: two hours before the US stock market reopens
(T1) a stock perpetual's own weekend move less beta × the others' mean move is x; the fifth with the highest x is SOLD, the fifth with
the lowest BOUGHT; in at the close of the 5m bar that opens at T1, out at the close of the bar that opens at the reopening + 1 h. The
feature is computed by `ft2.tradfi`'s own functions (`closures`, `cells_plan`, `hourly`, `beta_window`, `betas`, `_at`, `sides`) on
R124's 29 names; `features` below is `build_cells`' feature half and `tests/test_p8_wkpaper.py` holds the two equal on planted bars.
What `build_cells` cannot do live is its row filter: it keeps a name only if its EXIT bars exist, which nobody knows at the entry — a
name that loses an exit bar is flagged at the mark, and April's R110 (frozen code, its own fetch) is the authority on such a weekend.

One run a weekend (`ft2 wkpaper run`, started by the timer at 17:10 New York on Sunday and Monday; it exits at once when no reopening
is 50 minutes away):

  T1 − 50 min           the names' closed 5m bars of the last 45 days by the kline call (the betas need 20 trading days)
  T1 − 30 min … the exit bar's close + 10 min, every 30 s on the clock
                        each name's order book (the depth call, 500 levels asked, kept to 250,000 USDT a side)
                        → data/raw/external/binance_depth_live/depth_<saturday>.csv.gz        — what cannot be had later
  T1 + 8 s              the DECISION: the last bars, the feature, the sides → output/wkpaper/<saturday>/decision.csv + decision.json
                        (the host's clock and the exchange's; `on_time` only if written before the entry bar closes, else `late`)
  after the window      the MARK: entry and exit closes, each cell's hedged move, the funding settled inside the hold, and what a
                        10,000 / 25,000 / 50,000 USDT order paid against the mid in the entry and the exit bar, walked through the
                        recorded books → costs.csv (every name, both sides), marks.csv (every cell), ledger.csv (the positions, appended)

Two threads: the main one polls the depth (the irreplaceable part); the paper book runs beside it and a failure there is logged, never
raised. A restart inside the window resumes: the depth file is appended, a written decision is never rewritten, a mark never redone.
Nothing here is a registered statistic and no file of this module is read by R110: its root, its folder and its code are not touched.

  ft2 wkpaper run       the weekend's session (the timer's call); marks a decided weekend left unmarked first
  ft2 wkpaper status    one line: the last decision, mark and depth polls
  ft2 wkpaper report    the measured cost by order size and the paper positions, weekend by weekend (described, no bar)
  ft2 wkpaper replay --saturday YYYY-MM-DD   the feature and the sides of a PASSED weekend from the live kline call, label-free
                        (no price after T1 is asked for) → output/wkpaper/replay/<saturday>/ — never the ledger
"""
from __future__ import annotations

import gzip
import hashlib
import http.client
import json
import threading
import time
import traceback
import urllib.parse
import zlib
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from . import tradfi as tf

HOST = "fapi.binance.com"
OUT = Path("output/wkpaper")
DEPTH = Path("data/raw/external/binance_depth_live")              # this recorder's own root — not R110's, not the quote recorder's
HIST = pd.Timedelta(days=45)                                       # bars before the closure: 20 New York weekdays of hourly returns and to spare
PRE, PRE_DEPTH, POST_DEPTH = pd.Timedelta(minutes=60), pd.Timedelta(minutes=30), pd.Timedelta(minutes=10)
DECIDE_LAG = pd.Timedelta(seconds=8)                               # after T1: the bar that ends at T1 is closed and served
RETRIES = 5                                                        # a failed decision or mark is tried again this many times in all
STEP = 30                                                          # seconds between depth polls, on the clock
LEVELS, KEEP_USD, MIN_LEVELS = 500, 250_000.0, 20                  # asked for; kept: to this notional a side, at least this many levels
SIZES = (10_000, 25_000, 50_000)                                   # USDT a market order — the sizes decision EI asks the cost of
DEPTH_HEADER = "poll_ms,symbol,update_id,event_ms,tx_ms,n_bids,n_asks,bid_usd_all,ask_usd_all,bids,asks\n"
LOG_HEADER = "poll_ms,saturday,ok,failed,seconds,weight_1m,last_error\n"
BAR = tf.BAR


def utcnow() -> pd.Timestamp:
    return pd.Timestamp.now("UTC")


def _ms(t: pd.Timestamp) -> int:
    return int(t.value // 10**6)


def _log(msg: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    line = f"{utcnow():%Y-%m-%d %H:%M:%S} {msg}"
    print(line, flush=True)
    with (OUT / "runs.log").open("a") as f:
        f.write(line + "\n")


def _atomic(p: Path, text: str) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(text)
    tmp.replace(p)


# ---------------------------------------------------------------------------------------------------------------- the exchange
class Http:
    """One keep-alive connection to the exchange's public REST host (standard library). A failed call reconnects and is tried again;
    a 429 / 418 (the rate limit) is raised at once and NOTHING is sent on this connection until the answer's Retry-After has passed
    (a minute if it names none): the host's address is shared with P7's hourly runs and the quote recorder, and a ban would be theirs too."""

    def __init__(self, host: str = HOST, timeout: float = 10.0):
        self.host, self.timeout, self.c, self.weight, self.blocked_until = host, timeout, None, "", 0.0

    def close(self) -> None:
        try:
            if self.c is not None:
                self.c.close()
        finally:
            self.c = None

    def get(self, path: str, params: dict | None = None, tries: int = 3):
        q = path + ("?" + urllib.parse.urlencode(params) if params else "")
        err = None
        if time.time() < self.blocked_until:
            raise RateLimited(f"waiting {self.blocked_until - time.time():.0f} s more after a rate-limit answer; {path} not sent")
        for i in range(tries):
            try:
                if self.c is None:
                    self.c = http.client.HTTPSConnection(self.host, timeout=self.timeout)
                self.c.request("GET", q, headers={"User-Agent": "ft2-wkpaper/1", "Accept": "application/json"})
                r = self.c.getresponse()
                body = r.read()
                self.weight = r.getheader("x-mbx-used-weight-1m") or ""
                if r.status in (418, 429):
                    after = r.getheader("Retry-After") or ""
                    self.blocked_until = time.time() + (float(after) if after.isdigit() else 60.0)
                    raise RateLimited(f"HTTP {r.status} on {path}, Retry-After {after or 'not given'}")
                if r.status != 200:
                    raise RuntimeError(f"HTTP {r.status} on {q}: {body[:120]!r}")
                return json.loads(body)
            except RateLimited:
                self.close()
                raise
            except Exception as e:                                 # noqa: BLE001 — retried, then raised with the cause
                err = e
                self.close()
                if i < tries - 1:
                    time.sleep(0.5 * (i + 1))
        raise RuntimeError(f"GET {q} failed after {tries} tries: {err!r}")


class RateLimited(RuntimeError):
    pass


def bars(symbols: list[str], start: pd.Timestamp, end: pd.Timestamp, http, now: pd.Timestamp, pause: float = 0.05) -> tuple[pd.DataFrame, dict]:
    """The names' CLOSED 5m bars with start ≤ open_time < end (a bar still forming at `now` is dropped), by pages of 1,000 — `tradfi`'s
    columns. A name whose call fails is named in the second value and has no row; the others are not held up."""
    lo, hi, now_ms = _ms(start), _ms(end), _ms(now)
    rows, errors = [], {}
    for s in symbols:
        a, got = lo, []
        try:
            while a < hi:
                limit = 99 if (hi - a) // 300_000 < 99 else 1000
                page = http.get("/fapi/v1/klines", {"symbol": s, "interval": "5m", "startTime": a, "endTime": hi - 1, "limit": limit})
                if not isinstance(page, list):
                    raise RuntimeError(f"not a list: {str(page)[:80]}")
                got += [(s, int(k[0]), float(k[2]), float(k[3]), float(k[4]), float(k[5]), float(k[7])) for k in page
                        if lo <= int(k[0]) < hi and int(k[0]) + 300_000 <= now_ms]
                if len(page) < limit:
                    break
                a = int(page[-1][0]) + 300_000
                if pause:
                    time.sleep(pause)
        except RateLimited:
            raise
        except Exception as e:                                     # noqa: BLE001
            errors[s] = repr(e)[:160]
            continue
        rows += got
    d = pd.DataFrame(rows, columns=["symbol", "open_ms", "high", "low", "close", "volume", "quote_volume"])
    d.insert(1, "open_time", pd.to_datetime(d.pop("open_ms"), unit="ms", utc=True))
    return d.drop_duplicates(["symbol", "open_time"], keep="last").sort_values(["symbol", "open_time"]).reset_index(drop=True), errors


def funding(symbols: list[str], a: pd.Timestamp, z: pd.Timestamp, http) -> tuple[dict, dict]:
    """Per name: the funding settled in (a, z] in bps of a LONG's cost (`tradfi.price`'s window and sign), by the exchange's own call."""
    out, errors = {}, {}
    for s in symbols:
        try:
            q = http.get("/fapi/v1/fundingRate", {"symbol": s, "startTime": _ms(a) - 60_000, "endTime": _ms(z) + 60_000, "limit": 1000})
            ts = pd.to_datetime([int(r["fundingTime"]) for r in q], unit="ms", utc=True).round("s")
            out[s] = float(sum(float(r["fundingRate"]) for r, t in zip(q, ts) if a < t <= z)) * 1e4
        except RateLimited:
            raise
        except Exception as e:                                     # noqa: BLE001
            errors[s] = repr(e)[:160]
    return out, errors


# ---------------------------------------------------------------------------------------------------------------- the calendar and the names
def names() -> pd.DataFrame:
    """R124's 29: the EQUITY rows of F5's frozen contract-type file (its md5 checked) — the names decision EI names."""
    md5 = hashlib.md5(tf.TYPES.read_bytes()).hexdigest()
    if md5 != tf.TYPES_MD5:
        raise SystemExit(f"wkpaper: {tf.TYPES} is {md5}, the frozen file is {tf.TYPES_MD5}")
    nm = tf.names()
    return nm[nm.utype == "EQUITY"].reset_index(drop=True)


def weekends(now: pd.Timestamp) -> pd.DataFrame:
    """The closures around `now` by `tradfi.closures` (R110's calendar), with the session's own times."""
    c = tf.closures("EQUITY", (now - pd.Timedelta(days=8)).date(), (now + pd.Timedelta(days=8)).date())
    return _times(c)


def _times(c: pd.DataFrame) -> pd.DataFrame:
    c = c.copy()
    c["t1"], c["ta"] = c.reopen - tf.LEAD, c.reopen + tf.EXIT_A
    c["start"], c["dstart"], c["dend"] = c.t1 - PRE, c.t1 - PRE_DEPTH, c.ta + BAR + POST_DEPTH
    return c


def weekend(saturday: date) -> pd.Series:
    c = _times(tf.closures("EQUITY", saturday, saturday))
    if len(c) != 1 or c.saturday.iloc[0] != saturday:
        raise SystemExit(f"wkpaper: {saturday} is not a Saturday")
    return c.iloc[0]


def session(now: pd.Timestamp) -> pd.Series | None:
    """The weekend whose session (T1 − 60 min … the end of the depth window) holds `now`; None outside every one."""
    c = weekends(now)
    c = c[(c.start <= now) & (now < c.dend)]
    return None if c.empty else c.iloc[0]


def plan_of(w: pd.Series, nm: pd.DataFrame) -> pd.DataFrame:
    """The weekend's rows of `tradfi.cells_plan` — the names in its order, each trading a day before the closure."""
    p = tf.cells_plan(nm, end=w.reopen + pd.Timedelta(hours=13))
    return p[p.saturday == w.saturday].reset_index(drop=True)


def calendar(w: pd.Series) -> pd.DataFrame:
    """R110's `cal`, to this weekend: the hours inside any closure are in no beta."""
    return tf.closures("EQUITY", date(2025, 12, 1), w.reopen.date() + timedelta(days=7))


# ---------------------------------------------------------------------------------------------------------------- the feature
def features(plan_w: pd.DataFrame, perp: pd.DataFrame, cal: pd.DataFrame) -> pd.DataFrame:
    """`tradfi.build_cells`' feature half for ONE weekend, on bars cut at T1 first: beta, the move T0 → T1 (m), the others' mean (g),
    x = m − beta·g, the side. No price at or after T1 is in the frame handed to any function."""
    w = plan_w.iloc[0]
    t0, t1 = w.close, w.reopen - tf.LEAD
    perp = perp[perp.open_time < t1]                               # the cut
    P = {k: g.set_index("open_time").close.sort_index() for k, g in perp.groupby("symbol")}
    bt = tf.betas(tf.beta_window(tf.hourly(perp), cal, t0), list(plan_w.symbol)) if len(perp) else {}
    rows = []
    for s in plan_w.symbol:
        p = P.get(s)
        if p is None or s not in bt:
            continue
        r = {"symbol": s, "saturday": w.saturday, "holiday": bool(w.holiday), "t0": t0, "t1": t1, "ta": w.reopen + tf.EXIT_A, "beta": bt[s],
             "p0": tf._at(p, t0), "p1": tf._at(p, t1), "last_bar": p.index[-1]}
        if all(np.isfinite(r[k]) and r[k] > 0 for k in ("p0", "p1")):
            rows.append(r)
    c = pd.DataFrame(rows)
    if c.empty:
        return c
    c["m"] = np.log(c.p1 / c.p0) * 1e4
    n = len(c)
    c["g"] = (c["m"].sum() - c["m"]) / (n - 1) if n > 1 else np.nan
    c["x"] = c.m - c.beta * c.g
    c["n"] = n
    c["side"] = tf.sides(c.x.to_numpy(), c.saturday.to_numpy())
    return c


def decide(w: pd.Series, nm: pd.DataFrame, http, folder: Path, hist: pd.DataFrame | None = None, now_fn=utcnow, replay: bool = False) -> dict:
    """The decision of one weekend, written ONCE: the bars to T1 (the history handed in plus the tail by the call), the feature, the
    sides. `on_time` = written before the entry bar closes (T1 + 5 min); a later one is `late` — recorded, never a paper position."""
    dj = folder / "decision.json"
    if dj.exists():
        return json.loads(dj.read_text())
    plan_w = plan_of(w, nm)
    sy = list(plan_w.symbol)
    hist = pd.DataFrame(columns=["symbol", "open_time", "high", "low", "close", "volume", "quote_volume"]) if hist is None else hist
    have = hist.groupby("symbol").open_time.max().to_dict() if len(hist) else {}
    parts, errors, now = [hist[hist.symbol.isin(sy)]], {}, now_fn()
    whole = [s for s in sy if s not in have]                       # no history handed in (a restart, a replay): everything by the call
    tail_from = min(have.values()) + BAR if have else None
    for group, a in ((whole, w.close - HIST), ([s for s in sy if s in have], tail_from)):
        if group:
            d, e = bars(group, a, w.t1, http, now)
            parts.append(d); errors.update(e)
    perp = pd.concat([p for p in parts if len(p)], ignore_index=True).drop_duplicates(["symbol", "open_time"], keep="last") if any(len(p) for p in parts) else hist
    perp = perp[perp.open_time < w.t1].sort_values(["symbol", "open_time"]).reset_index(drop=True)
    c = features(plan_w, perp, calendar(w))
    server = None
    try:
        server = int(http.get("/fapi/v1/time")["serverTime"])
    except Exception:                                              # noqa: BLE001 — the host's clock stands alone
        pass
    decided = now_fn()
    status = "replay" if replay else ("on_time" if decided < w.t1 + BAR else "late")
    folder.mkdir(parents=True, exist_ok=True)
    perp.to_parquet(folder / "bars_decide.parquet", index=False)
    csv = c.to_csv(index=False, float_format="%.10g") if len(c) else "symbol\n"
    _atomic(folder / "decision.csv", csv)
    pos = c[c.side != 0] if len(c) else c
    rec = {"saturday": str(w.saturday), "holiday": bool(w.holiday), "t0": str(w.close), "t1": str(w.t1), "ta": str(w.ta), "reopen": str(w.reopen),
           "status": status, "decided_at": str(decided), "exchange_time": str(pd.Timestamp(server, unit="ms", tz="UTC")) if server else None,
           "names_planned": len(sy), "cells": int(len(c)), "k": int(len(c) // tf.FIFTH) if len(c) >= tf.MIN_N else 0,
           "sold": sorted(pos[pos.side < 0].symbol) if len(c) else [], "bought": sorted(pos[pos.side > 0].symbol) if len(c) else [],
           "bars": int(len(perp)), "last_bar_min": str(c.last_bar.min()) if len(c) else None,
           "names_whose_last_bar_is_not_the_one_ending_at_t1": sorted(c[c.last_bar != w.t1 - BAR].symbol) if len(c) else [],
           "bar_errors": errors, "decision_csv_md5": hashlib.md5(csv.encode()).hexdigest()}
    _atomic(dj, json.dumps(rec, indent=1))
    _log(f"decision {w.saturday}: {status}, decided {decided:%H:%M:%S} (T1 {w.t1:%Y-%m-%d %H:%M}), cells {rec['cells']}, k {rec['k']}, sold {rec['sold']}, bought {rec['bought']}, bar errors {len(errors)}")
    return rec


# ---------------------------------------------------------------------------------------------------------------- the depth recorder
def depth_line(poll_ms: int, symbol: str, body: dict) -> str:
    """One CSV line of one name's book: each side's levels from the touch as `price:qty|…` (the exchange's own strings), kept until
    their notional reaches KEEP_USD and never fewer than MIN_LEVELS; the count and the notional of ALL the levels answered beside."""
    sides_ = []
    for k in ("bids", "asks"):
        lv = body[k]
        usd = [float(p) * float(q) for p, q in lv]
        keep, cum = 0, 0.0
        for u in usd:
            keep += 1
            cum += u
            if cum >= KEEP_USD and keep >= MIN_LEVELS:
                break
        sides_.append((len(lv), sum(usd), "|".join(f"{p}:{q}" for p, q in lv[:keep])))
    (nb, ub, sb), (na, ua, sa) = sides_
    return f"{poll_ms},{symbol},{body.get('lastUpdateId', '')},{body.get('E', '')},{body.get('T', '')},{nb},{na},{ub:.2f},{ua:.2f},{sb},{sa}\n"


class DepthFile:
    """The weekend's gzip stream, sync-flushed after every poll; a restart appends a member (a concatenation of members is a valid .gz)."""

    def __init__(self, saturday: date):
        DEPTH.mkdir(parents=True, exist_ok=True)
        self.path = DEPTH / f"depth_{saturday:%Y%m%d}.csv.gz"
        new = not self.path.exists()
        self.g = gzip.open(self.path, "ab", compresslevel=6)
        if new:
            self.g.write(DEPTH_HEADER.encode())

    def write(self, lines: list[str]) -> None:
        self.g.write("".join(lines).encode())
        self.g.flush(zlib.Z_SYNC_FLUSH)

    def close(self) -> None:
        if self.g is not None:
            self.g.close()
        self.g = None


def depth_poll(symbols: list[str], http, f: DepthFile, saturday: date, now_fn=utcnow) -> tuple[int, int]:
    """One sweep of the names' books; each line carries the moment ITS request was sent. A failed name is counted and skipped —
    nothing is retried past the call's own reconnect, the next sweep is 30 s away. One log row a sweep."""
    t0, lines, bad, err = now_fn(), [], 0, ""
    for s in symbols:
        try:
            sent = _ms(now_fn())
            lines.append(depth_line(sent, s, http.get("/fapi/v1/depth", {"symbol": s, "limit": LEVELS}, tries=2)))
        except RateLimited as e:
            bad += len(symbols) - len(lines) - bad
            err = repr(e)
            break
        except Exception as e:                                     # noqa: BLE001
            bad += 1
            err = repr(e)
    if lines:
        f.write(lines)
    log = OUT / "depth_log.csv"
    OUT.mkdir(parents=True, exist_ok=True)
    if not log.exists():
        log.write_text(LOG_HEADER)
    with log.open("a") as h:
        h.write(f"{_ms(t0)},{saturday},{len(lines)},{bad},{(now_fn() - t0).total_seconds():.1f},{getattr(http, 'weight', '')},{err[:120].replace(',', ';')}\n")
    return len(lines), bad


def depth_loop(w: pd.Series, symbols: list[str], http, now_fn=utcnow, sleep=time.sleep) -> dict:
    """Every STEP seconds on the clock from the window's start (or now, if later) to its end."""
    tot = {"polls": 0, "ok": 0, "failed": 0}
    _until(w.dstart - pd.Timedelta(seconds=STEP), now_fn, sleep)        # the first sweep is the window's own first half-minute
    f = DepthFile(w.saturday)
    try:
        while True:
            now = now_fn()
            nxt = pd.Timestamp((now.value // (STEP * 10**9) + 1) * STEP * 10**9, tz="UTC")
            if nxt >= w.dend:
                break
            _until(nxt, now_fn, sleep)
            try:
                ok, bad = depth_poll(symbols, http, f, w.saturday, now_fn)
            except Exception as e:                                 # noqa: BLE001 — a sweep that cannot be written is lost, the loop goes on
                ok, bad = 0, len(symbols)
                _log(f"depth sweep failed: {e!r}")
            tot["polls"] += 1; tot["ok"] += ok; tot["failed"] += bad
    finally:
        f.close()
    return tot


def _until(t: pd.Timestamp, now_fn=utcnow, sleep=time.sleep) -> None:
    while True:
        left = (t - now_fn()).total_seconds()
        if left <= 0:
            return
        sleep(min(left, 20.0))


# ---------------------------------------------------------------------------------------------------------------- the measured cost
def walk(levels: list[tuple[float, float]], usd: float) -> float | None:
    """The average price a market order of `usd` (quote notional) gets walking `levels` [(price, qty), …] from the touch; None when
    the levels hold less than the order."""
    left, qty = float(usd), 0.0
    for p, q in levels:
        take = min(left, p * q)
        qty += take / p
        left -= take
        if left <= 1e-9:
            return usd / qty
    return None


def snap_cost(bids: list, asks: list, sizes=SIZES) -> dict | None:
    """One book: the mid, the half-spread, each side's touch in USDT and — per size — what a BUY (through the asks) and a SELL (through
    the bids) pay against the mid, in bps, the half-spread inside. None for an empty or crossed book."""
    if not bids or not asks or bids[0][0] <= 0 or asks[0][0] < bids[0][0]:
        return None
    mid = (bids[0][0] + asks[0][0]) / 2
    out = {"mid": mid, "half": (asks[0][0] - bids[0][0]) / 2 / mid * 1e4, "bid_usd": bids[0][0] * bids[0][1], "ask_usd": asks[0][0] * asks[0][1]}
    for n in sizes:
        b, s = walk(asks, n), walk(bids, n)
        out[f"buy_{n}"] = (b - mid) / mid * 1e4 if b is not None else np.nan
        out[f"sell_{n}"] = (mid - s) / mid * 1e4 if s is not None else np.nan
    return out


def load_depth(path: Path, symbols: list[str] | None = None, sizes=SIZES) -> dict:
    """The weekend's file → name → frame indexed by the sweep's own time (`snap_cost`'s columns). A broken last member (a kill mid-write)
    ends the read there; what was flushed before it stands."""
    want = None if symbols is None else set(symbols)
    rows = []
    try:
        with gzip.open(path, "rt") as f:
            for ln in f:
                x = ln.rstrip("\n").split(",")
                if len(x) != 11 or not x[0].isdigit() or (want is not None and x[1] not in want):
                    continue
                try:
                    lv = [[(float(p), float(q)) for p, q in (e.split(":") for e in x[k].split("|") if e)] for k in (9, 10)]
                except ValueError:
                    continue
                c = snap_cost(lv[0], lv[1], sizes)
                if c is not None:
                    rows.append({"poll": int(x[0]), "symbol": x[1], **c})
    except (EOFError, OSError, zlib.error):
        pass
    if not rows:
        return {}
    d = pd.DataFrame(rows)
    d["poll"] = pd.to_datetime(d.poll, unit="ms", utc=True)
    return {k: g.drop(columns="symbol").set_index("poll").sort_index() for k, g in d.groupby("symbol")}


def bar_cost(S: dict, s: str, t: pd.Timestamp, sizes=SIZES) -> dict:
    """The name's books swept inside the 5m bar that opens at t: per column the MEDIAN (R110's convention for a quoted width) and the
    LAST sweep's value; per size and side also how many sweeps held less than the order."""
    out = {"n_snap": 0}
    q = S.get(s)
    if q is None:
        return out
    w = q[(q.index >= t) & (q.index < t + BAR)]
    out["n_snap"] = int(len(w))
    if w.empty:
        return out
    for col in ("mid", "half", "bid_usd", "ask_usd"):
        out[f"{col}_med"] = float(w[col].median())
    out["half_last"] = float(w.half.iloc[-1])
    for n in sizes:
        for side in ("buy", "sell"):
            v = w[f"{side}_{n}"]
            out[f"{side}_{n}_med"] = float(v.median()) if v.notna().any() else np.nan
            out[f"{side}_{n}_last"] = float(v.iloc[-1])
            out[f"{side}_{n}_short"] = int(v.isna().sum())
    return out


def cost_table(S: dict, symbols: list[str], w: pd.Series, sizes=SIZES) -> pd.DataFrame:
    """Every name, the entry bar (e) and the exit bar (x): `bar_cost`'s row — label-free, both sides of every name."""
    rows = [{"saturday": w.saturday, "symbol": s, "bar": b, "t": t, **bar_cost(S, s, t, sizes)} for s in symbols for b, t in (("e", w.t1), ("x", w.ta))]
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------------------------------- the mark
def mark(w: pd.Series, http, folder: Path, now_fn=utcnow, sizes=SIZES) -> pd.DataFrame | None:
    """After the window: every decided cell's entry and exit closes, its hedged move hA = rA − beta × the others' mean rA (`build_cells`'
    label, book (A)), the funding inside the hold, and the costs MEASURED in the recorded books: an order of each size against the mid
    in the entry and the exit bar on the side the position trades, and the hedge at the others' quoted half-spreads (R110's formula).
    net_N = side × hA − 2 fees − the two measured legs − side × funding − the hedge. Written once; the positions are appended to the
    ledger."""
    if (folder / "marks.csv").exists() or not (folder / "decision.json").exists():
        return None
    rec = json.loads((folder / "decision.json").read_text())
    c = pd.read_csv(folder / "decision.csv")
    if "x" not in c or c.empty:
        _atomic(folder / "marks.csv", "symbol\n")
        _log(f"mark {w.saturday}: no decided cell")
        return c
    sy = list(c.symbol)
    perp, errors = bars(sy, w.t1 - BAR, w.ta + 2 * BAR, http, now_fn())
    P = {k: g.set_index("open_time").close for k, g in perp.groupby("symbol")}
    c["pe"] = [tf._bar_close(P[s], w.t1) if s in P else np.nan for s in sy]
    c["pa"] = [tf._bar_close(P[s], w.ta) if s in P else np.nan for s in sy]
    c["rA"] = np.log(c.pa / c.pe) * 1e4
    ok = c.rA.notna()
    n = int(ok.sum())
    c["gA"] = ((c.rA[ok].sum() - c.rA) / (n - 1)).where(ok) if n > 1 else np.nan
    c["hA"] = c.rA - c.beta * c.gA
    c["n_mark"] = n
    S = load_depth(DEPTH / f"depth_{w.saturday:%Y%m%d}.csv.gz", sy, sizes)
    costs = cost_table(S, sy, w, sizes)
    _atomic(folder / "costs.csv", costs.to_csv(index=False, float_format="%.6g"))
    K = costs.set_index(["symbol", "bar"])
    get = lambda s, b, col: float(K.at[(s, b), col]) if col in K.columns and (s, b) in K.index else np.nan     # noqa: E731
    c["half_e"], c["half_x"] = [get(s, "e", "half_med") for s in sy], [get(s, "x", "half_med") for s in sy]
    he, hx = c.half_e.to_numpy(), c.half_x.to_numpy()
    hedge = np.full(len(c), np.nan)
    for i in range(len(c)):
        o = np.concatenate([np.delete(he, i), np.delete(hx, i)])
        o = o[np.isfinite(o)]
        if len(o):
            hedge[i] = 2 * abs(c.beta.iloc[i]) * o.mean()
    c["hedge"] = hedge
    pos = c.side != 0
    fund, ferr = funding(list(c.symbol[pos]), w.t1 + BAR, w.ta + BAR, http)
    c["fund"] = [fund.get(s, np.nan) if p else np.nan for s, p in zip(sy, pos)]
    c["gross"] = np.where(pos, c.side * c.hA, np.nan)
    for n_ in sizes:
        # a SOLD name sells into the bids at the entry and buys back through the asks at the exit; a BOUGHT one the other way round
        c[f"cost_e_{n_}"] = [get(s, "e", f"{'sell' if sd < 0 else 'buy'}_{n_}_med") if sd else np.nan for s, sd in zip(sy, c.side)]
        c[f"cost_x_{n_}"] = [get(s, "x", f"{'buy' if sd < 0 else 'sell'}_{n_}_med") if sd else np.nan for s, sd in zip(sy, c.side)]
        c[f"net_{n_}"] = c.gross - 2 * tf.FEE_BPS - c[f"cost_e_{n_}"] - c[f"cost_x_{n_}"] - c.side * c.fund - c.hedge
    c["status"], c["decided_at"], c["marked_at"] = rec["status"], rec["decided_at"], str(now_fn())
    _atomic(folder / "marks.csv", c.to_csv(index=False, float_format="%.10g"))
    led = OUT / "ledger.csv"
    old = pd.read_csv(led) if led.exists() else None
    if old is None or str(w.saturday) not in set(old.saturday.astype(str)):
        p = c[pos]
        with led.open("a") as f:
            f.write(p.to_csv(index=False, header=old is None, float_format="%.10g"))
    _log(f"mark {w.saturday}: cells {len(c)}, with both closes {n}, positions {int(pos.sum())}, depth names {len(S)}, "
         f"entry-bar sweeps (median a name) {costs[costs.bar == 'e'].n_snap.median():.0f}, bar errors {len(errors)}, funding errors {len(ferr)}")
    return c


def pending(now: pd.Timestamp) -> list[pd.Series]:
    """The weekends decided, not marked, whose window is over — a run that died before its mark."""
    out = []
    for dj in sorted(OUT.glob("2*/decision.json")):
        if (dj.parent / "marks.csv").exists():
            continue
        w = weekend(date.fromisoformat(json.loads(dj.read_text())["saturday"]))
        if now >= w.dend:
            out.append(w)
    return out


# ---------------------------------------------------------------------------------------------------------------- the session
def _paper_decide(w: pd.Series, nm: pd.DataFrame, http, now_fn=utcnow, sleep=time.sleep) -> dict:
    """Before T1: the history, then the wait to T1 + DECIDE_LAG and the decision. At or after T1 (a restart): everything by the call,
    at once — `decide` names it `late` if the entry bar has closed. A written decision is returned as it is. A history that fails is
    logged and the decision asks for everything at T1; a decision that fails is tried again every 30 s, RETRIES times in all — the bars
    to T1 do not change, so a later one has the same sides and its own word (`late` once the entry bar has closed)."""
    folder = OUT / f"{w.saturday:%Y%m%d}"
    if (folder / "decision.json").exists():
        return json.loads((folder / "decision.json").read_text())
    hist = None
    if now_fn() < w.t1:
        try:
            hist, e = bars(list(plan_of(w, nm).symbol), w.close - HIST, w.t1, http, now_fn())
            _log(f"history {w.saturday}: {len(hist)} bars of {hist.symbol.nunique()} names, to {hist.open_time.max() if len(hist) else None}, errors {len(e)}, weight {http.weight}")
        except Exception as e:                                     # noqa: BLE001
            hist = None
            _log(f"history {w.saturday} FAILED ({e!r}); the decision asks for every bar at T1")
        _until(w.t1 + DECIDE_LAG, now_fn, sleep)
    for i in range(RETRIES):
        try:
            return decide(w, nm, http, folder, hist, now_fn)
        except Exception as e:                                     # noqa: BLE001
            if i == RETRIES - 1:
                raise
            _log(f"decision {w.saturday} failed (try {i + 1} of {RETRIES}): {e!r}")
            sleep(30.0)


def _paper(w: pd.Series, nm: pd.DataFrame, now_fn=utcnow, sleep=time.sleep, http_factory=Http) -> None:
    """The paper book's thread: history, decision, mark. Every failure is logged here and goes no further: a decision that could not
    be written leaves the weekend without one; a mark that fails RETRIES times is left to the next run (`pending`)."""
    try:
        http = http_factory()
        _paper_decide(w, nm, http, now_fn, sleep)
    except Exception:                                              # noqa: BLE001
        _log("PAPER FAILED (no decision):\n" + traceback.format_exc())
        return
    _until(w.dend + pd.Timedelta(seconds=20), now_fn, sleep)
    for i in range(RETRIES):
        try:
            mark(w, http, OUT / f"{w.saturday:%Y%m%d}", now_fn)
            return
        except Exception:                                          # noqa: BLE001
            _log(f"PAPER FAILED (mark, try {i + 1} of {RETRIES}):\n" + traceback.format_exc())
            sleep(60.0)


def run(now_fn=utcnow, sleep=time.sleep, http_factory=Http) -> None:
    now = now_fn()
    for w in pending(now):
        try:
            mark(w, http_factory(), OUT / f"{w.saturday:%Y%m%d}", now_fn)
        except Exception:                                          # noqa: BLE001
            _log(f"pending mark {w.saturday} FAILED:\n" + traceback.format_exc())
    w = session(now)
    if w is None:
        nxt = weekends(now)
        nxt = nxt[nxt.start > now]
        _log(f"no session now; the next T1 is {nxt.t1.iloc[0]:%Y-%m-%d %H:%M} UTC" if len(nxt) else "no session now")
        return
    nm = names()
    sy = list(plan_of(w, nm).symbol)
    _log(f"session {w.saturday}: T1 {w.t1:%Y-%m-%d %H:%M} UTC, exit bar {w.ta:%H:%M}, depth {w.dstart:%H:%M} → {w.dend:%H:%M}, {len(sy)} names, holiday-joined {bool(w.holiday)}")
    th = threading.Thread(target=_paper, args=(w, nm, now_fn, sleep, http_factory), daemon=True)
    th.start()
    tot = depth_loop(w, sy, http_factory(), now_fn, sleep)
    _log(f"depth {w.saturday}: {tot}")
    th.join(timeout=900)
    if th.is_alive():
        _log("the paper thread did not end in 15 minutes; the next run marks the weekend")


# ---------------------------------------------------------------------------------------------------------------- status, report, replay
def status() -> None:
    ds = sorted(OUT.glob("2*/decision.json"))
    if not ds:
        print("wkpaper: no weekend yet")
        return
    r = json.loads(ds[-1].read_text())
    marked = (ds[-1].parent / "marks.csv").exists()
    line = f"wkpaper: weekends {len(ds)} | last {r['saturday']} {r['status']} decided {r['decided_at'][:19]} cells {r['cells']} positions {len(r['sold']) + len(r['bought'])} | marked {marked}"
    log = OUT / "depth_log.csv"
    if log.exists():
        d = pd.read_csv(log)
        d = d[d.saturday.astype(str) == r["saturday"]]
        if len(d):
            line += f" | depth sweeps {len(d)} rows ok {int(d.ok.sum())} failed {int(d.failed.sum())} median {d.seconds.median():.1f} s"
    f = DEPTH / f"depth_{r['saturday'].replace('-', '')}.csv.gz"
    if f.exists():
        line += f" | file {f.stat().st_size / 1e6:.1f} MB"
    print(line)


def report(sizes=SIZES) -> None:
    """DESCRIBED, no bar, no registered statistic: the cost of an order by size as measured in the recorded books (every name, both
    sides, the entry and the exit bar), then the paper positions weekend by weekend. These weekends are R110's, read in April by its
    own frozen code; this table is the forward record decision EI asked for, not that read."""
    cs = [pd.read_csv(p) for p in sorted(OUT.glob("2*/costs.csv"))]
    if not cs:
        print("wkpaper: nothing marked yet")
        return
    k = pd.concat(cs, ignore_index=True)
    k = k[k.n_snap > 0]
    print(f"The measured cost of a market order against the mid, bps (half-spread inside) — {k.saturday.nunique()} weekends, {k.symbol.nunique()} names, {len(k)} name-bars; "
          f"the quoted half-spread: median {k.half_med.median():.2f}, p90 {k.half_med.quantile(.9):.2f}")
    for n in sizes:
        v = pd.concat([k[f"buy_{n}_med"], k[f"sell_{n}_med"]])
        short = int(k[f"buy_{n}_short"].sum() + k[f"sell_{n}_short"].sum())
        print(f"  {n:>6,} USDT: median {v.median():6.2f} | mean {v.mean():6.2f} | p75 {v.quantile(.75):6.2f} | p90 {v.quantile(.9):6.2f} | max {v.max():7.2f} | "
              f"sweeps whose kept levels held less: {short} of {int(2 * k.n_snap.sum())}")
    by = k.groupby("symbol")[[f"buy_{sizes[0]}_med", f"sell_{sizes[0]}_med", f"buy_{sizes[-1]}_med", f"sell_{sizes[-1]}_med"]].mean().mean(axis=1).sort_values()
    print("  by name, mean of the four (smallest and largest size, both sides):", ", ".join(f"{s[:-4]} {v:.1f}" for s, v in by.items()))
    led = OUT / "ledger.csv"
    if not led.exists():
        return
    p = pd.read_csv(led)
    print(f"The paper positions — {len(p)} on {p.saturday.nunique()} weekends ({int((p.status != 'on_time').sum())} not decided on time):")
    cols = ["gross"] + [f"net_{n}" for n in sizes]
    print(p.groupby(["saturday", "status"])[cols].agg(["mean"]).round(1).droplevel(1, axis=1).assign(positions=p.groupby(["saturday", "status"]).size()).to_string())


def replay(saturday: str) -> None:
    w = weekend(date.fromisoformat(saturday))
    if utcnow() < w.t1 + BAR:
        raise SystemExit(f"wkpaper replay: {saturday}'s entry bar has not closed — `run` decides a live weekend, not this")
    rec = decide(w, names(), Http(), OUT / "replay" / f"{w.saturday:%Y%m%d}", None, utcnow, replay=True)
    print(json.dumps({k: rec[k] for k in ("saturday", "status", "cells", "k", "sold", "bought", "bars", "bar_errors")}, indent=1))


def main(args) -> None:
    if args.action == "run":
        run()
    elif args.action == "status":
        status()
    elif args.action == "report":
        report()
    elif args.action == "replay":
        if not args.saturday:
            raise SystemExit("wkpaper replay needs --saturday YYYY-MM-DD")
        replay(args.saturday)
