"""Decision DH3-no (docs/PLAN.md P8, 2026-12-04): a QUEUE-AWARE fill rule from the quote recorder — a SKETCH on planted data.

R107 read "the bracket decides nothing": on the book's own history a resting order is worth between −8.1 and +6.9 bps a position
against crossing, and the whole distance is the rule that says when a resting order counts as filled. The four rules R93 wrote infer
the touch from the PRINTS and know nothing of the queue. The quote recorder on the serve host (`scripts/quotes_live.py`, since
2026-11-17) stores every contract's best bid and ask WITH THEIR SIZES every 30 s — the touch and the queue ahead, the two unknowns.
This module is the rule those files allow, written BEFORE any of them is opened: every one of the recorder's days so far is F6's.

Written 2026-12-06, tested on planted frames only (tests/test_p8_queuefill.py). It is a sketch: it carries NO gate, NO word and NO
ledger row, and its constants are not registered — the April session, after F6's reads, runs it on the recorder's F6 days, fixes what
those days show, and registers the rule in F7's block before it can decide anything there. `run` and the reader REFUSE the recorder's
real folder before the F6 session's hour and before (R106, F6) is in the ledger; a day at or after F6's end is refused outright
(F7's days are F7's session's).

placement  a leg of a saved book (`allbook.tape_legs`: id, leg, symbol, s, buy). The order goes in on the first SUCCESSFUL poll sent
           in [s, s + 35 s) — the polls are on the clock, so that is the 00:05:00 poll, or the next one if it failed; a poll counts as
           successful when ANY symbol has a row of it. The order rests from that poll's `poll_ms` + 1 s (the answer has arrived): P =
           the name's best bid (a buy) or ask (a sell) as that poll knew it — the name's last row at or before the poll, not older
           than 5 minutes (the recorder writes a row only when the quote changed) —, q = 10,000 / P, and Q0 = the size shown at P:
           the order is LAST in that queue.
fill       over the prints in (rest, s + 15 min) and the later polls, in time order:
             a print BEYOND P (a buy: below it)                          → filled there ("through": no queue at P survives it);
             a print AT P by the opposite aggressor                      → it eats the queue ahead first, then the order;
             a print AT P by the SAME aggressor (the level changed side) → nobody is ahead any more, and the print is the order's;
             a poll whose touch is still P with size D                   → ahead = min(ahead, D): what left the level was ahead;
             a poll whose touch is WORSE than P (a buy: the bid below)   → ahead = 0: the level's queue is gone;
             a poll whose touch is BETTER than P                         → nothing: the level is behind the touch, its size not shown.
           Filled = the order's whole quantity (`q`); `q_share` is the part filled. `qf` is the same with NO poll after the placement
           (plain FIFO behind Q0 — R39's rule, a lower bound): the distance between `q` and `qf` is what the 30-second polls add.
price      as R93's rules (`allbook.maker_books`): a filled leg at P with the maker fee and no other cost; a simulated leg not filled
           crosses at the window's last print with the taker fee and the coin's taker leg; a leg not simulated stays the taker's.
what the rule cannot see, said: a cancellation ahead that a new order behind replaced (ahead is then too large: fills are a LOWER
           bound, as R39's); the order's own effect on the queue behind it; whatever happens between two polls beyond the prints; the
           second between the poll and the rest (a print in it is ignored). Whether 30 s is fine enough is the April question —
           `diagnose` prints what answers it: the share of legs with a poll at s, the quote's age, how often the quoted touch is the
           price the prints implied, how often `q` and `qf` disagree, and how many fills come before the second poll.
"""
from __future__ import annotations

import gzip
import json
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

from . import allbook as ab
from . import backtest as bt
from . import f6

OUT = Path("output/queuefill")
QUOTES = Path("data/raw/external/binance_quotes_live")
NOTIONAL, WAIT_NS = ab.NOTIONAL, ab.WAIT_NS
PLACE_MAX_MS = 35_000                                         # the placement poll: the first successful one in [s, s + 35 s)
LAG_MS = 1_000                                                # the order rests one second after the poll was sent
LOOKBACK_MS = 300_000                                         # a name's quote older than this at the poll is no quote; 5 min keeps a 00:05 leg inside ONE day file
FIRST = ("R106",)                                            # "after F6's reads"
RULES = {**ab.RULES93, "q": "QUEUE (the recorded touch and its size, capped at each poll)", "qf": "QUEUE, no later poll (FIFO behind the size at s)"}


# ---- the guard and the reader ----------------------------------------------------------------------------------------------------------
def _guard(what: str = "queuefill") -> None:
    f6._after(what)
    r = pd.read_csv(bt.READS) if bt.READS.exists() else pd.DataFrame(columns=["registration", "fold"])
    for reg in FIRST:
        if not ((r["registration"] == reg) & (r["fold"] == "F6")).any():
            raise SystemExit(f"{what}: no ({reg}, F6) row in {bt.READS} — the recorder's days are F6's: nothing of them is opened before F6 is read (R108's amendment line; decision DH3-no)")


def load_touch(symbols: list[str], windows: list[tuple[pd.Timestamp, pd.Timestamp]], root: Path | None = None) -> tuple[dict[str, pd.DataFrame], np.ndarray, dict]:
    """The recorder's rows with `poll_ms` inside a window. Returns (name → rows in the polls' order: poll_ms, time_ms, bid, bid_qty,
    ask, ask_qty; the successful polls — every `poll_ms` ANY symbol has a row of —; what was missing or broken). Rows with a
    non-positive or crossed touch are dropped. `root` None is the recorder's real folder: guarded, and no day from F6's end on."""
    if root is None:
        _guard("queuefill: the recorder's files")
        if any(b > ab.F6_END for _, b in windows):
            raise SystemExit("queuefill: a window reaches past F6's end — F7's days are F7's session's")
        root = QUOTES
    want = set(symbols)
    W = sorted((int(a.value // 10**6), int(b.value // 10**6)) for a, b in windows)
    days = sorted({d for a, b in windows for d in pd.date_range(a.floor("D"), (b - pd.Timedelta(milliseconds=1)).floor("D"), freq="D")})
    rows, polls, info = [], set(), {"day_files": 0, "missing_files": [], "broken_files": []}
    for d in days:
        p = Path(root) / f"quotes_{d:%Y%m%d}.csv.gz"
        if not p.exists():
            info["missing_files"].append(p.name)
            continue
        info["day_files"] += 1
        lo = int(d.value // 10**6)
        w = [(a, b) for a, b in W if a < lo + 86_400_000 and b > lo]
        stop = max(b for _, b in w)
        try:
            with gzip.open(p, "rt") as fh:
                for ln in fh:
                    x = ln.rstrip("\n").split(",")
                    if len(x) != 7:
                        continue
                    try:
                        t = int(x[0])
                        if t >= stop:                              # the file is written in the polls' order
                            break
                        if not any(a <= t < b for a, b in w):
                            continue
                        polls.add(t)
                        if x[1] in want:
                            rows.append((t, x[1], float(x[2]), float(x[3]), float(x[4]), float(x[5]), int(x[6])))
                    except ValueError:
                        continue
        except (EOFError, OSError, zlib.error) as e:
            info["broken_files"].append(f"{p.name}: {e!r}"[:160])
    q = pd.DataFrame(rows, columns=["poll_ms", "symbol", "bid", "bid_qty", "ask", "ask_qty", "time_ms"])
    q = q[(q.bid > 0) & (q.ask > 0) & (q.ask >= q.bid)]
    info.update(rows=int(len(q)), polls=len(polls))
    return {k: g.drop(columns="symbol").sort_values("poll_ms", kind="stable").reset_index(drop=True) for k, g in q.groupby("symbol")}, np.array(sorted(polls), dtype="int64"), info


# ---- the rule ---------------------------------------------------------------------------------------------------------------------------
def queue_fill(pt: np.ndarray, ppx: np.ndarray, pq: np.ndarray, psell: np.ndarray, buy: bool, P: float, Q0: float, q: float,
               kt: np.ndarray | None = None, kpx: np.ndarray | None = None, kqty: np.ndarray | None = None) -> dict:
    """The fate of an order of `q` resting at `P` behind `Q0`. `pt, ppx, pq, psell`: the window's prints in time order (`psell`: the
    aggressor sold); `kt, kpx, kqty`: the later polls — when each is known, the SAME side's touch and its size. Returns filled, i (the
    filling print's index or −1), how ("through" / "queue" / ""), share (the order's part filled), ahead (what still rests ahead)."""
    eps, sgn = 1e-9 * abs(P), (1.0 if buy else -1.0)
    d = sgn * (np.asarray(ppx, float) - P)                                   # < 0: beyond the level; 0: at it
    rel = np.flatnonzero(d <= eps)
    n_k = 0 if kt is None else len(kt)
    # one time-ordered walk: a print before a poll known at the same instant
    ev = sorted([(int(pt[i]), 0, int(i)) for i in rel] + [(int(kt[j]), 1, j) for j in range(n_k)])
    ahead, own, full = float(Q0), 0.0, q * (1 - 1e-12)
    for _, kind, i in ev:
        if kind == 0:
            if d[i] < -eps:
                return {"filled": True, "i": i, "how": "through", "share": 1.0, "ahead": 0.0}
            if bool(psell[i]) != buy:                                        # the level is quoted from the other side: nobody rests ahead
                ahead = 0.0
            use = min(ahead, float(pq[i]))
            ahead -= use
            own += float(pq[i]) - use
            if own >= full:
                return {"filled": True, "i": i, "how": "queue", "share": 1.0, "ahead": 0.0}
        else:
            c = sgn * (float(kpx[i]) - P)
            if abs(c) <= eps:
                ahead = min(ahead, float(kqty[i]))
            elif c < -eps:
                ahead = 0.0
    return {"filled": False, "i": -1, "how": "", "share": min(own / q, 1.0) if q > 0 else 0.0, "ahead": ahead}


def queue_day(t: np.ndarray, px: np.ndarray, qty: np.ndarray, sell: np.ndarray, legs: pd.DataFrame, touch: pd.DataFrame | None, polls: np.ndarray) -> pd.DataFrame:
    """The queue rule's fates of one name-day's legs. `t, px, qty, sell`: the day's prints (`allbook._tape_load`); `legs`: rows of
    `tape_legs`; `touch`: the name's rows from `load_touch` (None: the recorder has none); `polls`: the successful polls (ms)."""
    rows = []
    tp = touch["poll_ms"].to_numpy() if touch is not None and len(touch) else np.array([], dtype="int64")
    for g in legs.itertuples(index=False):
        s = pd.Timestamp(g.s).value
        s_ms, row = s // 10**6, {"id": g.id, "leg": g.leg}
        k0 = int(np.searchsorted(polls, s_ms, "left"))
        if k0 >= len(polls) or polls[k0] >= s_ms + PLACE_MAX_MS:
            rows.append({**row, "q_sim": False, "q_why": "no poll at s"})
            continue
        j = int(np.searchsorted(tp, polls[k0], "right")) - 1
        if j < 0 or tp[j] < polls[k0] - LOOKBACK_MS:
            rows.append({**row, "q_sim": False, "q_why": "no quote of the name"})
            continue
        side_px, side_qty = ("bid", "bid_qty") if g.buy else ("ask", "ask_qty")
        P, Q0 = float(touch[side_px].iat[j]), float(touch[side_qty].iat[j])
        q = NOTIONAL / P
        rest = (int(polls[k0]) + LAG_MS) * 10**6
        a, b = int(np.searchsorted(t, rest, "right")), int(np.searchsorted(t, s + WAIT_NS, "left"))
        k1 = int(np.searchsorted(polls, (s + WAIT_NS) // 10**6 - LAG_MS, "left"))
        later = polls[k0 + 1:k1]
        jj = np.searchsorted(tp, later, "right") - 1                              # each later poll's knowledge of the name: its last row (≥ j)
        res = queue_fill(t[a:b], px[a:b], qty[a:b], sell[a:b], bool(g.buy), P, Q0, q, (later + LAG_MS) * 10**6, touch[side_px].to_numpy()[jj], touch[side_qty].to_numpy()[jj])
        fifo = queue_fill(t[a:b], px[a:b], qty[a:b], sell[a:b], bool(g.buy), P, Q0, q)
        rows.append({**row, "q_sim": True, "q_why": "", "q_P": P, "q_ahead_usd": Q0 * P, "q_age_ms": int(polls[k0] - touch["time_ms"].iat[j]), "q_place_s": (rest - s) / 1e9, "q_polls": int(len(later)),
                     "q": res["filled"], "q_s": (int(t[a + res["i"]]) - s) / 1e9 if res["filled"] else np.nan, "q_how": res["how"], "q_share": res["share"],
                     "qf": fifo["filled"], "qf_s": (int(t[a + fifo["i"]]) - s) / 1e9 if fifo["filled"] else np.nan})
    return pd.DataFrame(rows)


# ---- the books and the comparison --------------------------------------------------------------------------------------------------------
def queue_book(f: pd.DataFrame, L: pd.DataFrame, oe: np.ndarray, ox: np.ndarray, col: str = "q") -> pd.DataFrame:
    """`allbook.maker_books`' pricing for the queue rule: a filled leg at the QUOTED touch (`q_P`) with the maker fee and no other cost;
    a leg the rule simulated and did not fill crosses at the window's last print; any other leg is the taker's own."""
    E, X = (L[L["leg"] == k].set_index("id").reindex(f["id"]) for k in ("e", "x"))
    se, sx = E["q_sim"].eq(True).to_numpy(), X["q_sim"].eq(True).to_numpy()
    fe, fx = se & E[col].eq(True).to_numpy(), sx & X[col].eq(True).to_numpy()
    pe = np.where(fe, E["q_P"].to_numpy(float), np.where(se, E["cross_px"].to_numpy(float), f["entry_px"].to_numpy(float)))
    px = np.where(fx, X["q_P"].to_numpy(float), np.where(sx, X["cross_px"].to_numpy(float), f["exit_px"].to_numpy(float)))
    return ab.reprice(f, pe, px, np.where(fe, ab.MAKER_BPS, ab.TAKER_BPS), np.where(fx, ab.MAKER_BPS, ab.TAKER_BPS), np.where(fe, 0.0, oe), np.where(fx, 0.0, ox)).assign(fill_e=fe, fill_x=fx)


def compare(L: pd.DataFrame) -> pd.DataFrame:
    """On the legs BOTH the prints and the quotes simulated: each print rule against the queue rule — the shares filled, how often the
    two agree, and each kind of disagreement. The rule nearest to `q` is the end of R107's bracket the recorder's days point to."""
    S = L[L["sim"].eq(True) & L["q_sim"].eq(True)]
    qv = S["q"].eq(True).to_numpy()
    rows = []
    for k in (*ab.RULES93, "qf"):
        v = S[k].eq(True).to_numpy()
        rows.append({"rule": RULES[k], "legs": int(len(S)), "filled": float(v.mean()) if len(S) else np.nan, "queue_filled": float(qv.mean()) if len(S) else np.nan,
                     "agree": float((v == qv).mean()) if len(S) else np.nan, "rule_only": float((v & ~qv).mean()) if len(S) else np.nan, "queue_only": float((~v & qv).mean()) if len(S) else np.nan})
    return pd.DataFrame(rows)


def diagnose(L: pd.DataFrame) -> dict:
    """What says whether a 30-second poll is fine enough — counts and shares of the legs, no money."""
    ok = L[L["ok"].eq(True)] if "ok" in L else L
    S = ok[ok["q_sim"].eq(True)]
    T = S[S["sim"].eq(True)]
    fills = S[S["q"].eq(True)]
    same = (T["q_P"] - T["P"]).abs() <= 1e-9 * T["P"].abs()
    fav = np.where(T["buy"].to_numpy(bool), T["P"] - T["q_P"], T["q_P"] - T["P"]) / T["q_P"].to_numpy(float) * 1e4 if len(T) else np.array([])
    med = lambda x: float(np.median(x)) if len(x) else np.nan          # noqa: E731
    return {"legs": int(len(ok)), "with_a_quote": int(len(S)), "share_with_a_quote": float(len(S) / len(ok)) if len(ok) else np.nan,
            "why_not": ok.loc[~ok["q_sim"].eq(True), "q_why"].value_counts().to_dict(),
            "quote_age_ms_median": med(S["q_age_ms"]), "quote_age_ms_p95": float(np.quantile(S["q_age_ms"], 0.95)) if len(S) else np.nan,
            "ahead_usd_median": med(S["q_ahead_usd"]), "ahead_over_the_order_median": med(S["q_ahead_usd"] / NOTIONAL),
            "quoted_touch_is_the_prints_touch": float(same.mean()) if len(T) else np.nan, "prints_touch_minus_quoted_bps_in_the_orders_favour_mean": float(fav.mean()) if len(fav) else np.nan,
            "q_filled": float(S["q"].eq(True).mean()) if len(S) else np.nan, "qf_filled": float(S["qf"].eq(True).mean()) if len(S) else np.nan,
            "q_and_qf_agree": float((S["q"].eq(True) == S["qf"].eq(True)).mean()) if len(S) else np.nan,
            "fills_by_how": fills["q_how"].value_counts().to_dict(), "fills_before_the_second_poll": float((fills["q_s"] < 30).mean()) if len(fills) else np.nan,
            "partly_filled_not_filled": float(((S["q_share"] > 0) & ~S["q"].eq(True)).mean()) if len(S) else np.nan}


def archive_tape(sym: str, day: pd.Timestamp):
    """A name-day's prints from the archive (R93's own call), the zip deleted after; None without a file. NOT rehearsed before April."""
    from . import archive
    name = f"{sym}-aggTrades-{day:%Y-%m-%d}.zip"
    zp = archive.ROOT / "aggTrades" / sym / name
    if archive._fetch(f"data/futures/um/daily/aggTrades/{sym}/{name}", zp) in ("err", "bad"):
        return None
    try:
        return ab._tape_load(zp)
    finally:
        zp.unlink(missing_ok=True)
        zp.with_suffix(".zip.ok").unlink(missing_ok=True)


def fates(saved: pd.DataFrame, tape=None, root: Path | None = None) -> tuple[pd.DataFrame, dict]:
    """Every leg of a saved book with R93's four fates AND the queue rule's, from the same prints. `tape(sym, day)` gives a name-day's
    prints or None (default: the archive)."""
    tape = tape or archive_tape
    L = ab.tape_legs(saved, strict=False)
    ok = L[L["ok"]]
    s = pd.DatetimeIndex(ok["s"].unique())
    T, polls, info = load_touch(sorted(ok["symbol"].astype(str).unique()), [(x - pd.Timedelta(milliseconds=LOOKBACK_MS), x + pd.Timedelta(WAIT_NS, "ns")) for x in s], root)
    out, info["name_days"], info["name_days_without_prints"] = [], 0, 0
    for (sym, day), g in ok.groupby(["symbol", "day"], sort=True):
        info["name_days"] += 1
        tp = tape(sym, day)
        if tp is None:
            info["name_days_without_prints"] += 1
            continue
        out.append(ab.tape_day(*tp, g).merge(queue_day(*tp, g, T.get(sym), polls), on=["id", "leg"], how="left"))
    R = pd.concat(out, ignore_index=True) if out else pd.DataFrame(columns=["id", "leg", "sim", "q_sim"])
    for c in ("P", "cross_px", *ab.RULES93, "q_P", "q", "qf", "q_why", "q_how", "q_s", "q_share", "q_age_ms", "q_ahead_usd"):
        if c not in R:
            R[c] = np.nan
    L = L.merge(R.drop(columns=[c for c in ("symbol", "s", "buy") if c in R]), on=["id", "leg"], how="left")
    L["sim"] = L["sim"].eq(True) & L["ok"]
    L["q_why"] = np.where(L["q_sim"].eq(True) & ~L["sim"], "no print before s", np.where(L["q_sim"].isna() & L["ok"], "no prints file", L["q_why"]))
    L["q_sim"] = L["q_sim"].eq(True) & L["sim"]                                # the queue rule's leg needs the window's last print too
    return L, info


def run(book: str = ab.NAME99, tape=None, root: Path | None = None, start: pd.Timestamp = ab.F6_START, end: pd.Timestamp = ab.F6_END, guarded: bool = True) -> dict:
    """The sketch on a saved book: the legs' fates, the comparison with R93's four rules, the books re-priced on the positions whose
    two legs the recorder covers, the 30-second diagnostics → output/queuefill/<book>/. No gate, no word, no ledger row."""
    from .ceiling import day_lags
    if guarded:
        _guard()
    out = OUT / book
    out.mkdir(parents=True, exist_ok=True)
    saved = pd.read_parquet(ab.OUT / book / "fills.parquet")
    f = saved.dropna(subset=["net_bps"]).reset_index(drop=True)
    L, info = fates(saved, tape, root)
    L.to_parquet(out / "legs.parquet", index=False)
    names = sorted(f["symbol"].astype(str).unique())
    M = bt.market(names, end, start)
    C = bt.load_costs(M.index, M.columns, end, 1.0, close=M.close)
    j = M.columns.get_indexer(f["symbol"])

    def oth(ts):
        dpos = C.days.get_indexer(pd.DatetimeIndex(ts).floor("D"))
        return np.where(dpos >= 0, C.taker_leg[np.maximum(dpos, 0), j], np.nan)
    oe, ox = oth(f["entry_t"]), oth(f["exit_t"])
    E, X = (L[L["leg"] == k].set_index("id").reindex(f["id"]) for k in ("e", "x"))
    both = E["q_sim"].to_numpy(bool) & X["q_sim"].to_numpy(bool)
    books = {"taker": f, **ab.maker_books(f, L, oe, ox), "q": queue_book(f, L, oe, ox, "q"), "qf": queue_book(f, L, oe, ox, "qf")}
    days = pd.date_range(start, end - pd.Timedelta(1, "ns"), freq="D")
    base, rows = f.loc[both, "net_bps"].to_numpy(), []
    for k, b in books.items():
        b = b[both]
        d = b["net_bps"].to_numpy() - base                                     # the same positions, resting against crossing (R107's quantity)
        st = bt.trade_stats(d, b["size"].to_numpy(), pd.DatetimeIndex(b["t"]).floor("D"), days, day_lags(ab.CAP_BARS)) if len(b) and k != "taker" else {"mean": 0.0 if len(b) else np.nan, "se": np.nan}
        rows.append({"row": "the taker (the book as saved)" if k == "taker" else RULES[k], "positions": int(len(b)), "net": float(b["net_bps"].mean()) if len(b) else np.nan,
                     "minus_the_taker": st["mean"], "se": st["se"], "fill_e": float(b["fill_e"].mean()) if "fill_e" in b and len(b) else 0.0, "fill_x": float(b["fill_x"].mean()) if "fill_x" in b and len(b) else 0.0})
    tab, cmp_, dg = pd.DataFrame(rows), compare(L), diagnose(L)
    rep = {"book": book, "decides": "nothing: a sketch — no gate, no word, no ledger row; the rule is registered in F7's block before it decides anything", "positions": int(len(f)),
           "positions_with_both_legs_quoted": int(both.sum()), "files": info, "diagnostics": dg, "rows": json.loads(tab.to_json(orient="records")), "compare": json.loads(cmp_.to_json(orient="records"))}
    (out / "sketch.json").write_text(json.dumps(rep, indent=1, default=str))
    md = [f"# The queue-aware fill rule on `{book}` — a sketch (decision DH3-no; `ft2 queuefill run`): no gate, no word\n", f"generated {pd.Timestamp.now('UTC'):%Y-%m-%d %H:%M} UTC\n",
          f"\n## The money on the {int(both.sum())} of {len(f)} positions whose two legs the recorder covers (bps a position; `minus_the_taker` = resting against crossing, day-clustered se)\n",
          tab.round(3).to_markdown(index=False), "\n", "\n## Each print rule against the queue rule, leg by leg\n", cmp_.round(3).to_markdown(index=False), "\n",
          "\n## Is a 30-second poll fine enough?\n", "```\n" + json.dumps(dg, indent=1, default=str) + "\n```\n", "\n## The files\n", "```\n" + json.dumps(info, indent=1, default=str) + "\n```\n"]
    (out / "sketch.md").write_text("\n".join(md))
    print("\n".join(md), flush=True)
    return rep


def main(action: str, book: str = ab.NAME99) -> None:
    {"run": lambda: run(book)}[action]()
