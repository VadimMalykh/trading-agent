"""R117 (docs/PLAN.md §8, REGISTERED 2026-12-11 12:35 UTC on Vadim's "Yes, let's go with all three as recommended"; decision DW2): the
archive quote test — R115's saved one-day short positions of 2023-05-16 → 2024-03-30 with their two orders RESTING for fifteen minutes
under a queue-aware fill rule that sees every change of the best bid and ask, read ONCE as a PAIRED difference against crossing.

Written after the registration's commit (40e3549), tested on planted frames only (tests/test_p8_quotefill.py). Nothing of the book is
re-decided: the positions are R115's fills file by md5, kept where both legs' days lie inside the name's `bookTicker` folder as the
listing of 2026-12-11 has it. The fill rule is `ft2/queuefill.py`'s `queue_fill`, called as it stands (that module is not edited);
R93's four rules are `allbook.tape_day` on the whole day's prints, as R107 ran them; the re-priced books are `allbook.reprice`.

How the registration's Method line is read, said here before any file of a position is opened:
  placement  the order goes in at the first quote ROW stamped in [s, s + 35 s) and rests from that row's `transaction_time` + 1 s at
             the best bid (a buy) or ask (a sell) of that row, behind the size shown there. With no row in [s, s + 35 s) but one in
             [s − 5 min, s): the quote has not moved — the order goes in at s with that state and rests from s + 1 s. With neither:
             the leg is R115's own taker leg ("no quote row in [s − 5 min, s + 35 s)").
  later rows each quote row after the placement row and stamped before s + 15 min − 1 s is one of `queue_fill`'s polls, known 1 s
             after its stamp — `queuefill.queue_day`'s own arithmetic with a row where it has a 30-second poll (rows whose touch is
             BETTER than the order's price change nothing in that rule and are not passed: the result is the same).
  the fill   `queue_fill`'s: a print beyond P fills; a print at P by the opposite aggressor eats the queue ahead, then the order.
             Filled in full → P and the maker's fee. NOT filled in full → "the remainder crosses": the part filled (`share`) stays at
             P with the maker's fee, the rest pays the window's last print, the taker's fee and the coin's taker leg of that day.
  thinned    Validity (5) and Described (d): the quote rows reduced to the state at every 30-second clock instant (the last row at or
             before it, not older than 5 minutes) — on such rows this module's fates are `queuefill.queue_day`'s.
  stored     per leg name-day `data/r117_quotes/<SYM>/<day>.{fates,prints,quotes}.parquet`: the four rules' fates from the whole
             day's prints; the prints and the quote rows of 00:04:00 ≤ t < 00:20:01 UTC, and ONE row more — the last quote row before
             00:04:00 (flagged `carry`), without which a quote that has not moved since 00:03 could not be told from no quote (the
             Method's "[s − 5 min" and Validity (3)'s "a quote row within the 5 minutes before s"). Both zips' sha256 in the fates.

  precheck  no file of a position is read: the fills' md5, the listing's md5, the 1,204 / 142 / 316 / 2,406 by the rule, validity (4)
  fetch     the two archives per leg name-day (checksum verified), reduced, the zips deleted. Resumable; summarises nothing.
  read      validity (0)–(4) before any d exists; a failure there voids the read before the ledger row; then the row (R117, F1+F2),
            then D and its sentence, then the described rows → output/quotefill/r117/"""
from __future__ import annotations

import hashlib
import json
import os
import re
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from . import allbook as ab, backtest as bt, histmaker as hm, queuefill as qf, trainspan as ts

REG = "R117"
OUT = Path("output/quotefill/r117")
DATA = Path("data/r117_quotes")
FILLS, FILLS_MD5 = ab.OUT / ts.NAME / "fills.parquet", "5a06bddbaa8266420854309086e9ad50"
LISTING, LISTING_MD5 = Path("output/bookticker_audit/listing_20261211.csv"), "2d2343ff8059540be415f916f48f460f"
EXPECT = {"positions": 1204, "names": 142, "entry_days": 316, "leg_name_days": 2406}
FIRST_DAY, LAST_DAY, MID = (pd.Timestamp(d, tz="UTC") for d in ("2023-05-16", "2024-03-30", "2024-01-01"))
FOLD = "F1+F2 — the quotes' window"
WIN0_MS, WIN1_MS = 4 * 60_000, 20 * 60_000 + 1_000           # the stored part of a leg's day: 00:04:00 ≤ t < 00:20:01 UTC
STEP_MS = 30_000                                             # the thinned rows' clock
PLACE_MAX_MS, LAG_MS, LOOKBACK_MS = qf.PLACE_MAX_MS, qf.LAG_MS, qf.LOOKBACK_MS
NOTIONAL, WAIT_NS = ab.NOTIONAL, ab.WAIT_NS
TAPE_RULES = hm.RULES                                         # R93's four, from the prints alone
RULES = {**TAPE_RULES, "q": "QUEUE (every quote row)", "q30": "QUEUE, the quote rows thinned to one every 30 s"}
PAYS, MIN_FILES, MIN_STORY, ARITH = 5.0, 0.98, 0.95, 1e-9
WORDS = ("RESTING PAYS", "RESTING DOES NOT PAY", "UNDECIDED")
QCOLS = ["update_id", "best_bid_price", "best_bid_qty", "best_ask_price", "best_ask_qty", "transaction_time", "event_time"]


def _md5(p: Path | str) -> str | None:
    return hashlib.md5(Path(p).read_bytes()).hexdigest() if Path(p).exists() else None


# ---- validity (0): the guard ---------------------------------------------------------------------------------------------------------
def guard(read: bool = True) -> str:
    """The block exists without DRAFT in its heading; no (R117, ·) ledger row and no gate on disk — once. The read needs FT2_COMMIT."""
    m = re.search(rf"^### {REG} .*$", bt.PLAN.read_text(), flags=re.M) if bt.PLAN.exists() else None
    if not m:
        raise SystemExit(f"no '### {REG} ' block in {bt.PLAN}: write the registration before the {'read' if read else 'fetch'}")
    if "DRAFT" in m.group(0):
        raise SystemExit(f"{REG}'s heading says DRAFT: nothing before Vadim's word on its text")
    r = pd.read_csv(bt.READS) if bt.READS.exists() else pd.DataFrame(columns=["registration", "fold"])
    if (r["registration"].astype(str) == REG).any() or (OUT / "gate.json").exists():
        raise SystemExit(f"{REG} has been read ({bt.READS} or {OUT / 'gate.json'}): once")
    commit = os.environ.get("FT2_COMMIT", "")
    if read and not commit:
        raise SystemExit(f"{REG}: FT2_COMMIT is not set — launch from a clean tree with the commit's id (validity (0))")
    return commit


# ---- the positions and their legs ------------------------------------------------------------------------------------------------------
def positions(saved: pd.DataFrame, listing: pd.DataFrame) -> pd.DataFrame:
    """R115's priced positions whose ENTRY day and EXIT day both lie inside the name's `bookTicker` folder (the listing's first … last)."""
    f = saved.dropna(subset=["net_bps"]).reset_index(drop=True)
    ext = listing.assign(symbol=lambda x: x["symbol"].astype(str)).set_index("symbol")
    lo = pd.to_datetime(f["symbol"].astype(str).map(ext["first"]), utc=True)
    hi = pd.to_datetime(f["symbol"].astype(str).map(ext["last"]), utc=True)
    e, x = (pd.to_datetime(f[c], utc=True).dt.floor("D") for c in ("entry_t", "exit_t"))
    keep = lo.notna() & (e >= lo) & (e <= hi) & (x >= lo) & (x <= hi)
    return f[keep.to_numpy()].reset_index(drop=True)


def counts(f: pd.DataFrame, L: pd.DataFrame) -> dict:
    return {"positions": int(len(f)), "names": int(f["symbol"].nunique()), "entry_days": int(pd.to_datetime(f["entry_t"], utc=True).dt.floor("D").nunique()),
            "leg_name_days": int(len(L.drop_duplicates(["symbol", "day"])))}


def taker_legs(f: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """The coin's own taker leg (half the calibrated spread + the impact, bps a side) on each position's entry and exit day, from the
    cost rows `allbook.forward` loaded for R115 (`backtest.load_costs`; validity (4) holds them to R115's net)."""
    cols = pd.Index(sorted(f["symbol"].astype(str).unique()))
    C = bt.load_costs(pd.DatetimeIndex([], tz="UTC"), cols, ts.span()[1], 1.0)
    j = cols.get_indexer(f["symbol"].astype(str))

    def oth(t):
        dpos = C.days.get_indexer(pd.DatetimeIndex(t).floor("D"))
        return np.where(dpos >= 0, C.taker_leg[np.maximum(dpos, 0), j], np.nan)
    return oth(f["entry_t"]), oth(f["exit_t"])


def arithmetic(f: pd.DataFrame, oe: np.ndarray, ox: np.ndarray) -> float:
    """Validity (4): the largest gap between R115's saved net and `allbook.reprice` on its own prices, the taker's fee and these legs."""
    five = np.full(len(f), ab.TAKER_BPS)
    return float(np.abs(ab.reprice(f, f["entry_px"].to_numpy(float), f["exit_px"].to_numpy(float), five, five, oe, ox)["net_bps"].to_numpy() - f["net_bps"].to_numpy()).max()) if len(f) else np.inf


# ---- the archive's two files, reduced ------------------------------------------------------------------------------------------------
def quotes_head(zp: Path | str, day: pd.Timestamp, chunk: int = 200_000) -> tuple[pd.DataFrame, dict]:
    """One daily `bookTicker` zip → (the rows of 00:04:00 ≤ t < 00:20:01 and, flagged `carry`, the last row before them; what was read).
    The file is in time order, so only its head is decompressed: reading stops at the first row at or after the window's end — and
    `sorted` says whether every row READ was in order (a file out of order cannot be read this way: validity (3) fails on it)."""
    d0 = int(pd.Timestamp(day).value // 10**6)
    lo, hi = d0 + WIN0_MS, d0 + WIN1_MS
    keep, carry, n, in_order, last_t, last_u = [], None, 0, True, -1, -1
    with zipfile.ZipFile(zp) as z:
        name = z.namelist()[0]
        with z.open(name) as f:
            head = f.readline().decode()
        with z.open(name) as f:
            for c in pd.read_csv(f, header=0 if not head[:1].isdigit() else None, names=QCOLS, usecols=QCOLS[:6], chunksize=chunk,
                                 dtype={"update_id": "int64", "best_bid_price": float, "best_bid_qty": float, "best_ask_price": float, "best_ask_qty": float, "transaction_time": "int64"}):
                t, u = c["transaction_time"].to_numpy(), c["update_id"].to_numpy()
                if len(t):
                    in_order &= bool(t[0] >= last_t and u[0] >= last_u and (np.diff(t) >= 0).all() and (np.diff(u) >= 0).all())
                    last_t, last_u = int(t[-1]), int(u[-1])
                n += len(c)
                if (t < lo).any():
                    carry = c[t < lo].iloc[[-1]]
                keep.append(c[(t >= lo) & (t < hi)])
                if len(t) and t[-1] >= hi:
                    break
    q = pd.concat(([carry.assign(carry=True)] if carry is not None else []) + [k.assign(carry=False) for k in keep], ignore_index=True) if (carry is not None or keep) else pd.DataFrame(columns=[*QCOLS[:6], "carry"])
    return q.rename(columns={"best_bid_price": "bid", "best_bid_qty": "bid_qty", "best_ask_price": "ask", "best_ask_qty": "ask_qty", "transaction_time": "t_ms"}), {"rows_read": int(n), "sorted": bool(in_order)}


def prints_window(t: np.ndarray, px: np.ndarray, qty: np.ndarray, sell: np.ndarray, day: pd.Timestamp) -> pd.DataFrame:
    d0 = int(pd.Timestamp(day).value)
    k = (t >= d0 + WIN0_MS * 10**6) & (t < d0 + WIN1_MS * 10**6)
    return pd.DataFrame({"t": t[k], "px": px[k], "qty": qty[k], "sell": sell[k]})


def paths(sym: str, day: pd.Timestamp, root: Path | None = None) -> dict[str, Path]:
    b = (root or DATA) / sym / f"{pd.Timestamp(day):%Y-%m-%d}"
    return {k: b.with_name(b.name + f".{k}.parquet") for k in ("fates", "prints", "quotes")}


def legs_of(f: pd.DataFrame) -> pd.DataFrame:
    L = ab.tape_legs(f, strict=False)
    return L[L["ok"]].reset_index(drop=True)


def fetch(workers: int = 4, limit: int | None = None) -> dict:
    """The VM's fetch-and-reduce, resumable: per leg name-day the archive's `aggTrades` and `bookTicker` zips (checksums verified) →
    the four rules' fates on the whole day's prints, the window's prints and quote rows; the zips deleted, their sha256 in the fates.
    A name-day lacking either file stays absent (validity (2) counts it). `limit`: the first n name-days only (the probe)."""
    from concurrent.futures import ThreadPoolExecutor
    from . import archive
    guard(read=False)
    if _md5(FILLS) != FILLS_MD5 or _md5(LISTING) != LISTING_MD5:
        raise SystemExit(f"{REG} fetch: {FILLS} or {LISTING} is not the registration's (md5 {_md5(FILLS)} / {_md5(LISTING)})")
    L = legs_of(positions(pd.read_parquet(FILLS), pd.read_csv(LISTING)))
    jobs = [(s, d, g) for (s, d), g in L.groupby(["symbol", "day"], sort=True)][:limit]

    def one(job) -> str:
        sym, day, g = job
        P = paths(sym, day)
        if P["fates"].exists():
            return "skip"
        za = archive.ROOT / "aggTrades" / sym / f"{sym}-aggTrades-{day:%Y-%m-%d}.zip"
        zq = archive.ROOT / "bookTicker" / sym / f"{sym}-bookTicker-{day:%Y-%m-%d}.zip"
        for kind, zp in (("aggTrades", za), ("bookTicker", zq)):
            st = archive._fetch(f"data/futures/um/daily/{kind}/{sym}/{zp.name}", zp)
            if st in ("err", "bad"):
                return f"{st}_{kind}"
        try:
            t, px, qty, sell = ab._tape_load(za)
            fates = ab.tape_day(t, px, qty, sell, g)
            q, info = quotes_head(zq, day)
        except Exception as e:  # noqa: BLE001
            print(f"  parse {sym} {day:%Y-%m-%d}: {e!r}", flush=True)
            return "parse"
        fates["sha256"], fates["sha256_quotes"], fates["quote_rows_read"], fates["quotes_sorted"] = archive._sha256(za), archive._sha256(zq), info["rows_read"], info["sorted"]
        P["fates"].parent.mkdir(parents=True, exist_ok=True)
        for k, frame in (("prints", prints_window(t, px, qty, sell, day)), ("quotes", q), ("fates", fates)):       # the fates last: they mark the name-day done
            tmp = P[k].with_suffix(".part")
            frame.to_parquet(tmp, index=False)
            tmp.replace(P[k])
        for zp in (za, zq):
            zp.unlink(missing_ok=True)
            zp.with_suffix(".zip.ok").unlink(missing_ok=True)
        return "ok"

    out: dict = {}
    print(f"{REG} fetch: {len(jobs)} name-days, {int(sum(len(g) for _, _, g in jobs))} legs…", flush=True)
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for n, st in enumerate(ex.map(one, jobs), 1):
            out[st] = out.get(st, 0) + 1
            if n % 100 == 0:
                print(f"  {n}/{len(jobs)} {out}", flush=True)
    print(f"{REG} fetch: {out}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "fetch.json").write_text(json.dumps({"at": f"{pd.Timestamp.now('UTC'):%Y-%m-%d %H:%M} UTC", "name_days": len(jobs), **out}))
    return out


# ---- the queue rule on a quote stream --------------------------------------------------------------------------------------------------
def thin(t_ms: np.ndarray, cols: dict[str, np.ndarray], step_ms: int = STEP_MS, lookback_ms: int = LOOKBACK_MS) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """The quote rows reduced to the state at every clock instant (a multiple of `step_ms`): the last row at or before it, not older
    than `lookback_ms`. What a recorder polling every 30 s would hold."""
    if not len(t_ms):
        return t_ms, cols
    c = np.arange(-(-int(t_ms[0]) // step_ms) * step_ms, int(t_ms[-1]) + lookback_ms + 1, step_ms, dtype="int64")       # the last state is carried while it is not too old
    j = np.searchsorted(t_ms, c, "right") - 1
    ok = (j >= 0) & (t_ms[np.maximum(j, 0)] >= c - lookback_ms)
    return c[ok], {k: v[j[ok]] for k, v in cols.items()}


def state_at(t_ms: np.ndarray, ms: int) -> int:
    """The index of the last quote row at or before `ms`, not older than the lookback; −1 with none."""
    k = int(np.searchsorted(t_ms, ms, "right")) - 1
    return k if k >= 0 and t_ms[k] >= ms - LOOKBACK_MS else -1


def queue_leg(pt: np.ndarray, ppx: np.ndarray, pq: np.ndarray, psell: np.ndarray, t_ms: np.ndarray, px: np.ndarray, qty: np.ndarray, s_ns: int, buy: bool) -> dict:
    """The fate of one leg under the queue rule. `pt, ppx, pq, psell`: the prints (ns, sorted); `t_ms, px, qty`: the quote rows of the
    order's OWN side (a buy: the bid and its size), in time order. See the module's "placement" for the reading."""
    s_ms = int(s_ns // 10**6)
    i0 = int(np.searchsorted(t_ms, s_ms, "left"))
    if i0 < len(t_ms) and t_ms[i0] < s_ms + PLACE_MAX_MS:
        k, place_ms, how = i0, int(t_ms[i0]), "row"
    else:
        k, place_ms, how = state_at(t_ms, s_ms - 1), s_ms, "carried"
        if k < 0:
            return {"q_sim": False, "q_why": "no quote row in [s − 5 min, s + 35 s)"}
    P, Q0 = float(px[k]), float(qty[k])
    if not (np.isfinite(P) and P > 0 and np.isfinite(Q0)):
        return {"q_sim": False, "q_why": "no price at the touch"}
    q = NOTIONAL / P
    rest = (place_ms + LAG_MS) * 10**6
    a, b = int(np.searchsorted(pt, rest, "right")), int(np.searchsorted(pt, s_ns + WAIT_NS, "left"))
    if b <= int(np.searchsorted(pt, s_ns, "left")):
        return {"q_sim": False, "q_why": "no print in the window"}             # nothing to cross at: the leg stays the taker's
    k1 = int(np.searchsorted(t_ms, (s_ns + WAIT_NS) // 10**6 - LAG_MS, "left"))
    idx = np.arange(k + 1, max(k1, k + 1))
    sgn = 1.0 if buy else -1.0
    idx = idx[sgn * (px[idx] - P) <= 1e-9 * abs(P)]                           # a touch better than P changes nothing in `queue_fill`
    r = qf.queue_fill(pt[a:b], ppx[a:b], pq[a:b], psell[a:b], buy, P, Q0, q, (t_ms[idx] + LAG_MS) * 10**6, px[idx], qty[idx])
    return {"q_sim": True, "q_why": "", "q_P": P, "q_ahead_usd": Q0 * P, "q_place": how, "q_place_s": (rest - s_ns) / 1e9, "q_rows": int(len(idx)), "q": bool(r["filled"]),
            "q_s": (int(pt[a + r["i"]]) - s_ns) / 1e9 if r["filled"] else np.nan, "q_how": r["how"], "q_share": float(r["share"]), "q_cross_px": float(ppx[b - 1])}


def leg_fates(g: pd.DataFrame, prints: pd.DataFrame, quotes: pd.DataFrame) -> pd.DataFrame:
    """One name-day's legs: the queue rule on every quote row (`q…`) and on the thinned rows (`q30…`), and what validity (3) and the
    described row (c) read — the quote state at s, the rows' order, a row within the five minutes before s."""
    pt, ppx, pq, psell = (prints[c].to_numpy() for c in ("t", "px", "qty", "sell"))
    t_ms = quotes["t_ms"].to_numpy(dtype="int64")
    Q = {c: quotes[c].to_numpy(dtype=float) for c in ("bid", "bid_qty", "ask", "ask_qty")}
    mono = bool((np.diff(t_ms) >= 0).all() and (np.diff(quotes["update_id"].to_numpy()) >= 0).all())
    t30, Q30 = thin(t_ms, Q)
    rows = []
    for r in g.itertuples(index=False):
        s_ns, buy = int(pd.Timestamp(r.s).value), bool(r.buy)
        a, b = ("bid", "bid_qty") if buy else ("ask", "ask_qty")
        full = queue_leg(pt, ppx, pq, psell, t_ms, Q[a], Q[b], s_ns, buy)
        slow = queue_leg(pt, ppx, pq, psell, t30, Q30[a], Q30[b], s_ns, buy) if len(t30) else {"q_sim": False, "q_why": "no quote row"}
        k = state_at(t_ms, s_ns // 10**6)
        row = {"id": r.id, "leg": r.leg, **full, **{k2.replace("q", "q30", 1): v for k2, v in slow.items()}, "quote_rows": int(len(t_ms)), "quotes_in_order": mono, "quote_before_s": k >= 0}
        if k >= 0:
            row.update(bid_s=Q["bid"][k], ask_s=Q["ask"][k], touch_usd_s=(Q[b][k] * Q[a][k]), quote_age_s=(s_ns // 10**6 - int(t_ms[k])) / 1e3)
        i = int(np.searchsorted(pt, s_ns, "left")) - 1                         # the last stored print before s, against the quote state at ITS OWN instant — reported beside
        if i >= 0:                                                             # validity (3)'s share (which takes the state at s), it gates nothing
            kk = state_at(t_ms, int(pt[i] // 10**6))
            if kk >= 0:
                e = 1e-9 * abs(float(ppx[i]))
                row.update(print_age_s=(s_ns - int(pt[i])) / 1e9, print_inside_own_quote=bool(Q["bid"][kk] - e <= ppx[i] <= Q["ask"][kk] + e))
        rows.append(row)
    return pd.DataFrame(rows)


def blended(f: pd.DataFrame, L: pd.DataFrame, oe: np.ndarray, ox: np.ndarray, col: str = "q") -> pd.DataFrame:
    """The queue rule's book: per leg the part filled (`<col>_share`; 1 when filled in full) at the resting price with the maker's fee
    and no other cost, the remainder at the window's last print with the taker's fee and the coin's taker leg; a leg the rule did not
    simulate is R115's own taker leg at R115's price."""
    E, X = (L[L["leg"] == k].set_index("id").reindex(f["id"]) for k in ("e", "x"))

    def leg(G, p0, oth):
        sim = G[f"{col}_sim"].eq(True).to_numpy()
        w = np.where(sim, np.where(G[col].eq(True).to_numpy(), 1.0, np.nan_to_num(G[f"{col}_share"].to_numpy(float))), 0.0)
        P, C = np.nan_to_num(G[f"{col}_P"].to_numpy(float)), np.nan_to_num(G[f"{col}_cross_px"].to_numpy(float))
        price = np.where(sim, w * P + (1 - w) * C, p0)
        return price, w * ab.MAKER_BPS + (1 - w) * ab.TAKER_BPS, (1 - w) * oth, sim & (w >= 1.0), w
    pe, fe, oe2, fille, we = leg(E, f["entry_px"].to_numpy(float), oe)
    px, fx, ox2, fillx, wx = leg(X, f["exit_px"].to_numpy(float), ox)
    return ab.reprice(f, pe, px, fe, fx, oe2, ox2).assign(fill_e=fille, fill_x=fillx, share_e=we, share_x=wx)


# ---- the frames and validity (1)–(4): no d is computed here ----------------------------------------------------------------------------
def one_story(H: pd.DataFrame) -> tuple[pd.Series, pd.Series, pd.Series]:
    """Validity (3) per leg, AS AMENDED 2026-12-11 (Vadim's "DY1", PLAN §8 "R117 — Amendment 2"): the last print before s inside [bid, ask]
    of the quote state at that print's OWN instant (`leg_fates`: the last quote row at or before its millisecond; a leg without such a
    print or quote fails). The registered clause — the same print against the quote state AT s — is returned beside it and reported,
    gating nothing: it counts a quote that moved after the print as two files disagreeing (89.5 % on the real files; the read of 15:43
    UTC was void by it). The rest of (3) as before: the rows in order, a quote row within the five minutes before s."""
    eps = 1e-9 * H["pre_px"].abs()
    inside_s = (H["pre_px"] >= H["bid_s"] - eps) & (H["pre_px"] <= H["ask_s"] + eps)
    inside = H["print_inside_own_quote"].eq(True)
    return inside, inside_s, H["quotes_in_order"].eq(True) & H["quotes_sorted"].eq(True) & H["quote_before_s"].eq(True) & inside


def frames(costs=None, expect: bool = True, root: Path | None = None) -> dict:
    saved, listing = pd.read_parquet(FILLS), pd.read_csv(LISTING)
    f = positions(saved, listing)
    for c in ("t", "entry_t", "exit_t"):
        f[c] = pd.to_datetime(f[c], utc=True)
    oe, ox = (costs or taker_legs)(f)
    L = legs_of(f)
    nd = L.drop_duplicates(["symbol", "day"])
    R, Qf, no_file = [], [], []
    for (sym, day), g in L.groupby(["symbol", "day"], sort=True):
        P = paths(str(sym), day, root)
        if not all(p.exists() for p in P.values()):
            no_file.append(f"{sym} {day:%Y-%m-%d}")
            continue
        R.append(pd.read_parquet(P["fates"]))
        Qf.append(leg_fates(g, pd.read_parquet(P["prints"]), pd.read_parquet(P["quotes"])))
    R = pd.concat(R, ignore_index=True) if R else pd.DataFrame(columns=["id", "leg", "sim"])
    Qf = pd.concat(Qf, ignore_index=True) if Qf else pd.DataFrame(columns=["id", "leg", "q_sim"])
    for c in ("P", "cross_px", "pre_px", "sha256", "sha256_quotes", "quotes_sorted", *TAPE_RULES, *(f"{k}_s" for k in TAPE_RULES)):
        if c not in R:
            R[c] = np.nan
    for c in ("q", "q30", "q_P", "q30_P", "q_share", "q30_share", "q_cross_px", "q30_cross_px", "q_why", "q30_why", "q_s", "q_how", "q_place", "q_ahead_usd", "bid_s", "ask_s", "touch_usd_s",
              "quote_age_s", "quotes_in_order", "quote_before_s", "q30_sim", "print_age_s", "print_inside_own_quote"):
        if c not in Qf:
            Qf[c] = np.nan
    L = L.merge(R.drop(columns=[c for c in ("symbol", "s", "buy") if c in R]), on=["id", "leg"], how="left").merge(Qf, on=["id", "leg"], how="left")
    has = L["sha256"].notna()
    L["sim"] = L["sim"].eq(True)
    for k in TAPE_RULES:
        L[k] = L[k].eq(True)
    for k in ("q", "q30"):
        L[f"{k}_sim"], L[k] = L[f"{k}_sim"].eq(True), L[k].eq(True)
    L["why_taker"] = np.where(~has, "no file", np.where(~L["q_sim"], L["q_why"].fillna("").astype(str), ""))
    L = L.merge(pd.concat([pd.DataFrame({"id": f["id"], "leg": "e", "taker_leg_bps": oe}), pd.DataFrame({"id": f["id"], "leg": "x", "taker_leg_bps": ox})]), on=["id", "leg"], how="left")
    H = L[has]
    inside, inside_s, story = one_story(H)
    n = counts(f, L)
    d_arith = arithmetic(f, oe, ox)
    v = {"fills_md5": _md5(FILLS), "listing_md5": _md5(LISTING), "rows": int(len(saved)), **n, "as_registered": bool(n == EXPECT) if expect else None,
         "legs": int(len(L)), "legs_at_0005": int((pd.DatetimeIndex(L["s"]).strftime("%H:%M") == "00:05").sum()),
         "name_days_with_both_files": int(len(nd) - len(no_file)), "files_share": float(1 - len(no_file) / len(nd)) if len(nd) else 0.0, "name_days_without": no_file,
         "legs_with_files": int(has.sum()), "quotes_in_order_share": float((H["quotes_in_order"].eq(True) & H["quotes_sorted"].eq(True)).mean()) if len(H) else 0.0,
         "quote_before_s_share": float(H["quote_before_s"].eq(True).mean()) if len(H) else 0.0, "last_print_inside_its_own_quote_share": float(inside.mean()) if len(H) else 0.0,
         "one_story_share": float(story.mean()) if len(H) else 0.0, "arithmetic_max_abs_diff": d_arith,
         "reported_only": {"last_print_inside_the_quote_at_s_share": float(inside_s.mean()) if len(H) else 0.0, "last_print_inside_the_quote_of_its_own_instant_share": float(H["print_inside_own_quote"].eq(True).sum() / max(int(H["print_inside_own_quote"].notna().sum()), 1)),
                           "legs_with_a_stored_print_before_s": int(H["print_inside_own_quote"].notna().sum()), "last_print_age_s_median": float(H["print_age_s"].median()) if H["print_age_s"].notna().any() else None},
         "taker_legs_by_reason": L.loc[L["why_taker"] != "", "why_taker"].value_counts().to_dict(), "placed_by": L.loc[L["q_sim"], "q_place"].value_counts().to_dict(), "wait_min": 15, "notional": NOTIONAL}
    ok = ((not expect or (v["fills_md5"] == FILLS_MD5 and v["listing_md5"] == LISTING_MD5 and v["as_registered"])) and v["files_share"] >= MIN_FILES and v["one_story_share"] >= MIN_STORY
          and np.isfinite(d_arith) and d_arith <= ARITH)
    v["status"] = "PASS" if ok else "FAIL"
    return {"f": f, "L": L, "oe": oe, "ox": ox, "validity": v}


# ---- the statistic and the sentence ----------------------------------------------------------------------------------------------------
def days() -> pd.DatetimeIndex:
    return pd.date_range(FIRST_DAY, LAST_DAY, freq="D")


def paired(F: dict) -> pd.DataFrame:
    """One row a position: R115's taker numbers and, per rule, the maker's — d_<rule> = the maker's hedged net − the taker's."""
    f = F["f"]
    T = pd.DataFrame({"id": f["id"].to_numpy(), "t": pd.DatetimeIndex(f["t"]), "entry_t": pd.DatetimeIndex(f["entry_t"]), "symbol": f["symbol"].astype(str).to_numpy(), "side": f["side"].to_numpy(float),
                      "size": f["size"].to_numpy(float), "net_bps": f["net_bps"].to_numpy(float), "hn_taker": f["hedged_net_bps"].to_numpy(float), "gross_taker": f["gross_bps"].to_numpy(float),
                      "fee_taker": f["fee_bps"].to_numpy(float), "other_taker": f["other_cost_bps"].to_numpy(float)})
    books = {**ab.maker_books(f, F["L"], F["oe"], F["ox"]), "q": blended(f, F["L"], F["oe"], F["ox"], "q"), "q30": blended(f, F["L"], F["oe"], F["ox"], "q30")}
    for k, b in books.items():
        T[f"hn_{k}"], T[f"gross_{k}"], T[f"fee_{k}"], T[f"other_{k}"] = b["hedged_net_bps"].to_numpy(float), b["gross_bps"].to_numpy(float), b["fee_bps"].to_numpy(float), b["other_cost_bps"].to_numpy(float)
        T[f"fill_e_{k}"], T[f"fill_x_{k}"] = b["fill_e"].to_numpy(bool), b["fill_x"].to_numpy(bool)
        T[f"d_{k}"] = T[f"hn_{k}"] - T["hn_taker"]
    return T


def stat(T: pd.DataFrame, x) -> dict:
    """The mean of a per-position number, day-clustered HAC with the 7-day cap's lags (`allbook.hedged_stats`), the parts split at MID."""
    return hm.stat(T, np.asarray(x, dtype=float), days(), MID)


def verdict(d: float, se: float, first: float, last: float) -> str:
    if not (np.isfinite(d) and np.isfinite(se) and se > 0):
        return "NOT READ"
    if d >= PAYS and d - 1.96 * se > 0 and np.isfinite(first) and np.isfinite(last) and first > 0 and last > 0:
        return WORDS[0]
    if d <= 0:
        return WORDS[1]
    return WORDS[2]


# ---- the described rows (deciding nothing) ---------------------------------------------------------------------------------------------
def leg_rows(L: pd.DataFrame) -> pd.DataFrame:
    """(a), (b): per leg kind and rule — the fill share; the filled legs' price against the 00:05 close and against the window's last
    print (≈ 00:20). + is better for the book than the taker's leg at the close."""
    rows = []
    for leg, name in (("e", "the entry's sell"), ("x", "the exit's buy")):
        A = L[L["leg"] == leg]
        for k in RULES:
            sim, Pc, Cc = ("sim", "P", "cross_px") if k in TAPE_RULES else (f"{k}_sim", f"{k}_P", f"{k}_cross_px")
            g = A[A[sim]]
            sgn = np.where(g["buy"].to_numpy(bool), -1.0, 1.0)
            P, bar, cross, fl = g[Pc].to_numpy(float), g["bar_px"].to_numpy(float), g[Cc].to_numpy(float), g[k].eq(True).to_numpy()
            row = {"leg": name, "rule": RULES[k], "legs": int(len(A)), "simulated": int(len(g)), "fill share of all legs": float(fl.sum() / len(A)) if len(A) else np.nan,
                   "filled: resting price vs the 00:05 close (bps)": float((sgn * (P / bar - 1) * 1e4)[fl].mean()) if fl.any() else np.nan,
                   "filled: the price 15 min on vs the fill (bps, − = adverse)": float((-sgn * (cross / P - 1) * 1e4)[fl].mean()) if fl.any() else np.nan,
                   "unfilled: the crossing price vs the 00:05 close (bps)": float((sgn * (cross / bar - 1) * 1e4)[~fl].mean()) if (~fl).any() else np.nan}
            if k in ("q", "q30"):
                part = ~fl & (g[f"{k}_share"].to_numpy(float) > 0)
                row.update({"partly filled legs": int(part.sum()), "their mean share": float(g[f"{k}_share"].to_numpy(float)[part].mean()) if part.any() else np.nan})
            rows.append(row)
    return pd.DataFrame(rows)


def parts(T: pd.DataFrame) -> pd.DataFrame:
    """(b): d's parts per rule, bps a position: the fee saved, the spread and impact saved, the price given back (their sum is d)."""
    return pd.DataFrame([{"rule": RULES[k], "d": float(T[f"d_{k}"].mean()), "fee saved": float((T["fee_taker"] - T[f"fee_{k}"]).mean()),
                          "spread and impact saved": float((T["other_taker"] - T[f"other_{k}"]).mean()), "price (gross) difference": float((T[f"gross_{k}"] - T["gross_taker"]).mean()),
                          "both legs filled": float((T[f"fill_e_{k}"] & T[f"fill_x_{k}"]).mean()), "neither": float((~T[f"fill_e_{k}"] & ~T[f"fill_x_{k}"]).mean())} for k in RULES])


def quote_rows(L: pd.DataFrame, w: pd.DataFrame | None) -> pd.DataFrame:
    """(c): the quoted half-spread at s against the cost file's `spread_cal_bps` / 2 for the same name-day; the size shown at the touch."""
    H = L[L["bid_s"].notna() & L["ask_s"].notna()].copy()
    H["half_quoted"] = (H["ask_s"] - H["bid_s"]) / (H["ask_s"] + H["bid_s"]) * 1e4
    if w is not None:
        w = w[["symbol", "day", "spread_cal_bps"]].assign(symbol=lambda x: x["symbol"].astype(str), day=lambda x: pd.DatetimeIndex(pd.to_datetime(x["day"], utc=True)).as_unit("ns"))
        H = H.assign(day=pd.DatetimeIndex(H["day"]).as_unit("ns")).merge(w.drop_duplicates(["symbol", "day"]), on=["symbol", "day"], how="left")
        H["half_file"] = H["spread_cal_bps"] / 2
    else:
        H["half_file"] = np.nan
    m = H["half_file"].notna()
    return pd.DataFrame([{"legs with a quote at s": int(len(H)), "quoted half-spread, mean (bps)": float(H["half_quoted"].mean()), "median": float(H["half_quoted"].median()),
                          "legs with a cost row": int(m.sum()), "the file's half-spread on them, mean": float(H.loc[m, "half_file"].mean()) if m.any() else np.nan,
                          "quoted on them, mean": float(H.loc[m, "half_quoted"].mean()) if m.any() else np.nan,
                          "file / quoted, median of the ratio": float((H.loc[m, "half_file"] / H.loc[m, "half_quoted"].replace(0, np.nan)).median()) if m.any() else np.nan,
                          "size at the touch, median (USDT)": float(H["touch_usd_s"].median()), "share of legs with 10,000 or more at the touch": float((H["touch_usd_s"] >= NOTIONAL).mean()),
                          "the quote's age at s, median (s)": float(H["quote_age_s"].median())}])


def by_group(T: pd.DataFrame, key: pd.Series, name: str) -> pd.DataFrame:
    g = T.assign(**{name: key.to_numpy()}).groupby(name)
    return g.agg(positions=("id", "size"), taker_other_cost=("other_taker", "mean"), **{f"d {RULES[k]}": (f"d_{k}", "mean") for k in RULES}).reset_index()


def tiers(T: pd.DataFrame, w: pd.DataFrame | None) -> pd.DataFrame:
    """(e): by the entry day's turnover tier (the wide cost file's dollar volume of that day; a name-day it does not hold: its own row)."""
    from . import cxcost as cx
    f = T.assign(day=pd.DatetimeIndex(T["entry_t"]).floor("D").as_unit("ns"))
    if w is None:
        f["dollar_vol"] = np.nan
    else:
        w = w[["symbol", "day", "dollar_vol"]].assign(symbol=lambda x: x["symbol"].astype(str), day=lambda x: pd.DatetimeIndex(pd.to_datetime(x["day"], utc=True)).as_unit("ns"))
        f = f.merge(w.drop_duplicates(["symbol", "day"]), on=["symbol", "day"], how="left")
    tier = pd.cut(f["dollar_vol"], cx.TIER_EDGES, labels=cx.TIER_LABELS, right=False).astype(object).where(f["dollar_vol"].notna(), "no wide row")
    return by_group(f, tier, "tier")


def level_rows(T: pd.DataFrame, du1: pd.DataFrame | None) -> pd.DataFrame:
    """(f): the LEVEL of the taker's and the queue rule's book (hedged net − 4 a position) with the list's basket and — DU1's row — with
    the other coins of the decision day's own sixty. No word: the level is R115's question, and R115 read UNCHANGED."""
    rows = [{"row": "R115's taker, the list's basket (as registered)", **stat(T, T["hn_taker"] - ab.HEDGE_BPS)}, {"row": "the QUEUE rule's book, the list's basket", **stat(T, T["hn_q"] - ab.HEDGE_BPS)}]
    if du1 is not None:
        from . import hedgebuy
        m = T[["id", "side"]].merge(du1[["id", "A_bps", "S_bps", "n_S"]], on="id", how="left")
        has = (m["S_bps"].notna() & (m["n_S"] >= hedgebuy.MIN_NAMES)).to_numpy()          # DU1's own condition; a position without such a basket keeps the registered hedge
        adj = np.where(has, -m["side"] * (m["S_bps"] - m["A_bps"]), 0.0)
        note = f" ({int(has.sum())} of {len(T)} positions re-hedged)"
        rows += [{"row": "R115's taker, the day's own sixty" + note, **stat(T, T["hn_taker"] + adj - ab.HEDGE_BPS)}, {"row": "the QUEUE rule's book, the day's own sixty" + note, **stat(T, T["hn_q"] + adj - ab.HEDGE_BPS)}]
    return pd.DataFrame(rows)


def _md(t: pd.DataFrame) -> str:
    return t.round(4).to_markdown(index=False) if len(t) else "(no rows)"


def describe(F: dict, T: pd.DataFrame) -> str:
    from . import cost
    S: list[str] = []

    def add(title: str, fn) -> None:
        try:
            S.extend([f"## {title}", _md(fn())])
        except Exception as e:  # noqa: BLE001 — a described row cannot void the read
            S.extend([f"## {title}", f"VOID — {e!r}"[:400]])
    w = pd.read_parquet(cost.DAILY_WIDE) if Path(cost.DAILY_WIDE).exists() else None
    p = Path("output/hedgebuy/du1/reprice_positions.parquet")
    du1 = pd.read_parquet(p) if p.exists() else None
    du1 = du1[du1["sample"] == "F1+F2"] if du1 is not None else None
    add("(a) d per rule — R93's four from the prints alone, the QUEUE rule, the QUEUE rule on thinned rows (bps a position; the sentence is the QUEUE row)",
        lambda: pd.DataFrame([{"rule": RULES[k], **stat(T, T[f"d_{k}"])} for k in RULES]))
    add("(a), (b) the legs: fill share per rule and leg kind, the filled price against 00:05 and against 00:20", lambda: leg_rows(F["L"]))
    add("(b) d's parts: the fee saved, the spread and impact saved, the price difference", lambda: parts(T))
    add("(c) the quoted half-spread at 00:05 against the cost file's proxy for the same name-day; the size shown at the touch", lambda: quote_rows(F["L"], w))
    add("(d) what a recorder polling every 30 s sees: the QUEUE rule on every row against the thinned rows, leg by leg",
        lambda: pd.crosstab(F["L"].loc[F["L"]["q_sim"], "q"].map({True: "every row: filled", False: "every row: not filled"}),
                            F["L"].loc[F["L"]["q_sim"], "q30"].map({True: "thinned: filled", False: "thinned: not filled"})).reset_index())
    add("(e) by the entry day's turnover tier", lambda: tiers(T, w))
    add("(e) by year of the entry", lambda: by_group(T, pd.Series(pd.DatetimeIndex(T["entry_t"]).year), "year"))
    add("(f) the level, hedged net − 4 a position — no word (R115's UNCHANGED stands; against the day's own sixty the taker's level is DU1's row)", lambda: level_rows(T, du1))
    return "\n\n".join(S)


# ---- the actions -----------------------------------------------------------------------------------------------------------------------
def precheck() -> dict:
    """No file of a position's name-day is read: the fills and the listing by md5, the positions by the rule, validity (4)'s arithmetic."""
    guard(read=False)
    saved, listing = pd.read_parquet(FILLS), pd.read_csv(LISTING)
    f = positions(saved, listing)
    L = legs_of(f)
    d = arithmetic(f, *taker_legs(f))
    out = {"fills_md5_as_registered": _md5(FILLS) == FILLS_MD5, "listing_md5_as_registered": _md5(LISTING) == LISTING_MD5, "rows": int(len(saved)), **counts(f, L), "as_registered": counts(f, L) == EXPECT,
           "legs": int(len(L)), "legs_at_0005": int((pd.DatetimeIndex(L["s"]).strftime("%H:%M") == "00:05").sum()), "first_entry": str(f["entry_t"].min()), "last_exit": str(f["exit_t"].max()),
           "arithmetic_max_abs_diff": d, "arithmetic_ok": bool(np.isfinite(d) and d <= ARITH), "name_days_done": int(sum(paths(str(s), dd)["fates"].exists() for s, dd in L.drop_duplicates(["symbol", "day"])[["symbol", "day"]].itertuples(index=False)))}
    print(json.dumps(out, indent=1), flush=True)
    if not (out["fills_md5_as_registered"] and out["listing_md5_as_registered"] and out["as_registered"] and out["arithmetic_ok"]):
        raise SystemExit(f"{REG} precheck: the files, the positions or the cost rows are not the registration's — nothing is fetched")
    return out


def read(costs=None, expect: bool = True, root: Path | None = None) -> dict:
    commit = guard()
    OUT.mkdir(parents=True, exist_ok=True)
    F = frames(costs, expect, root)
    v = {"commit": commit, **F["validity"]}
    (OUT / "validity.json").write_text(json.dumps(v, indent=1, default=str))
    print(f"{REG}: commit {commit}; validity {v['status']}: {json.dumps({k: x for k, x in v.items() if k != 'name_days_without'}, default=str)}", flush=True)
    if v["status"] != "PASS":
        (OUT / "read.md").write_text(f"# {REG}\n\n## Validity: FAIL\n\n```\n{json.dumps(v, indent=1, default=str)}\n```\n\n**The read is VOID: no d was computed, no ledger row was written.**\n")
        print(f"{REG} VOID: validity — before the ledger row, nothing spent", flush=True)
        raise SystemExit(2)
    # ---- the ledger row, then d: a void from here leaves the row standing ----
    bt.READS.parent.mkdir(parents=True, exist_ok=True)
    now = f"{pd.Timestamp.now('UTC'):%Y-%m-%d %H:%M} UTC"
    pd.DataFrame({"read_at": now, "registration": REG, "fold": [FOLD], "strategy": "quotefill: R115's one-day short positions with both orders resting 15 minutes under the queue rule on every quote change, paired against crossing",
                  "params": json.dumps({"wait_min": 15, "rule": "queue, every bookTicker row", "pays": PAYS, "fills_md5": FILLS_MD5, "listing_md5": LISTING_MD5, "commit": commit})}).to_csv(
        bt.READS, mode="a", header=not bt.READS.exists(), index=False)
    print(f"  the ledger row ({REG}, {FOLD}) appended at {now}; d is computed now", flush=True)
    T = paired(F)
    g = stat(T, T["d_q"])
    word = verdict(g["mean"], g["se"], g["first_half"], g["last_half"])
    gate = {"reg": REG, "commit": commit, "read_at": now, "rule": RULES["q"], **g, "verdict": word, "pays": PAYS, "mid": str(MID), "days": len(days()),
            "rules": {k: stat(T, T[f"d_{k}"]) for k in RULES}, "validity": v}
    T.to_parquet(OUT / "positions.parquet", index=False)
    F["L"].to_parquet(OUT / "legs.parquet", index=False)
    (OUT / "gate.json").write_text(json.dumps(gate, indent=1, default=str))
    head = (f"# {REG} — the archive quote test: R115's positions resting under the queue rule, paired against crossing\n\nValidity PASS. **D = {g['mean']:+.2f} bps a position (se {g['se']:.2f}, "
            f"t {g['t']:+.2f}; [{g['lo']:+.2f}, {g['hi']:+.2f}]) on {g['trades']} positions; before 2024-01-01 {g['first_half']:+.2f}, from it {g['last_half']:+.2f} — {word}.**")
    print(head, flush=True)
    md = head + "\n\n" + describe(F, T)
    (OUT / "read.md").write_text(md + "\n")
    print(md[len(head):], flush=True)
    return gate


def main(action: str, workers: int = 4, limit: int | None = None) -> None:
    if action == "fetch":
        fetch(workers, limit)
    else:
        {"precheck": precheck, "read": read}[action]()
