"""R108 (docs/PLAN.md §8), part (II) in F6's session: R99's unchanged one-day book on F6's NEXT SIXTY (the screener's ranks 61–120) as
DESCRIBED rows — `ft2 f6 n60 <step>`, the fourth chain of scripts/r91_chain.sh (`nextlists`, then `next`).

Written 2026-12-06 after the registration's commit, tested on planted frames only (tests/test_p8_f6next.py). NO F6 bar is read before
the session: every step but `selfcheck` refuses until F6's last bar and the session's hour (`f6._after`), and the build and the book
also wait for (R99, F6) and (R106, F6) in the ledger — R106 stays the last read of R91's own registrations. Nothing here carries a gate
or writes a ledger row: the two pooled sentences are read in F7's session by `ft2 pooled` (ft2/pooled.py).

The steps, in order:
  lists      the screener's unchanged rule taken to rank 120 on F6's six block starts (`f6.select`, k = 120; the rank as CW1's lists
             wrote it). Validity (1): its ranks 1–60 are the frozen member list row for row, or nothing is written. Ranks 61–120 with
             the exchange's contract types fetched now, the coin rows by R91's Cells line → output/f6/next60/. Copied into ft2/ and
             COMMITTED before any file of these names is fetched (the member lists are committed already: `f6.frozen`).
  klines · funding · metrics · mix · costmerge OLD NEW OUT
             R91's Data line (`ft2/f6.py`'s own functions) with these lists in place of the members': the records go to
             output/f6/next60/, the before-copies are tagged `f6n` — taken NOW, so the member tier's new rows are old rows here and
             must come back unchanged.
  spot · coinbase · korea · hl · wiki
             the hourly sources extended in time for the names their frozen lists keep among THESE names (`ft2/f6src.py`'s own
             steps, soft): a failed step puts its table back as this chain found it — the member tier's extension stays.
  cover      `allgbm.cover` with the coin list as the members — features only.
  build      validity (2) and the tier's ONE build in R100's form (the list is the members of `allgbm.build`: every input a rank among
             the bar's next-sixty cells, the label against their mean), the frozen `ft2/r89_model.txt` scored on it →
             output/f6/next60/forecast.parquet. No statistic.
  book       `allbook.forward` with R99's rule (`positions99`) and R99's validity (1)–(2) on that forecast, NO guard and NO ledger row →
             output/allbook/r108_f6_n60/; then the registration's "In F6's session" rows — the tier's mean, se, t and halves, the
             sixty's (R99 (D) as read) beside, and the 120 names' row for F6 alone (both tiers' positions in ONE day-clustered HAC) —
             and the record `r108_f6.json` (the md5 of both tiers' fills: October's validity (4)). Once.
  selfcheck  label-free, any day: the selection on F5's nine blocks must give the frozen `ft2/screen_next60_f5.csv` row for row.
The tier's build and book take the span as parameters (`build_tier`, `book_tier`): F7's session calls them with F7's.
"""
from __future__ import annotations

import contextlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from . import allbook as ab
from . import allgbm as ag
from . import backtest as bt
from . import f6, universe

REG = "R108"
OUT = f6.OUT / "next60"
HERE = Path(__file__).parent
N60_CSV, N60_COINS_CSV, N60_TYPES_CSV = HERE / "screen_next60_f6.csv", HERE / "screen_next60_f6_coins.csv", HERE / "f6_next60_contract_types.csv"
TAG = "f6n"                                                  # the before-copies of this chain: data/<table>_before_f6n.parquet
K = universe.SCREEN_K
NAME = "r108_f6_n60"                                         # the tier's book: output/allbook/r108_f6_n60/
FC = OUT / "forecast.parquet"
RECORD = "r108_f6.json"                                      # the F6 half of R108, written by `book`; copied into ft2/ and committed
FIRST = ("R99", "R106")                                      # "computed after R106's rows"
MIN_DAYS = ab.MIN_DAYS99
SRC = ("spot", "coinbase", "korea", "hl", "wiki")
UNKNOWN = "UNKNOWN (not listed today)"


@contextlib.contextmanager
def tier():
    """`ft2/f6.py` with the next sixty's lists, folder and before-copy tag in place of the members' — and back."""
    old = (f6.OUT, f6.TAG, f6.MEMBERS_CSV, f6.COINS_CSV, f6.TYPES_CSV)
    f6.OUT, f6.TAG, f6.MEMBERS_CSV, f6.COINS_CSV, f6.TYPES_CSV = OUT, TAG, N60_CSV, N60_COINS_CSV, N60_TYPES_CSV
    try:
        yield
    finally:
        f6.OUT, f6.TAG, f6.MEMBERS_CSV, f6.COINS_CSV, f6.TYPES_CSV = old


def _write(name: str, rep: dict) -> dict:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{name}.json").write_text(json.dumps(rep, indent=1, default=str))
    return rep


def _ledger(*regs: str) -> None:
    r = pd.read_csv(bt.READS) if bt.READS.exists() else pd.DataFrame(columns=["registration", "fold"])
    for reg in regs:
        if not ((r["registration"] == reg) & (r["fold"] == "F6")).any():
            raise SystemExit(f"f6 n60: no ({reg}, F6) row in {bt.READS} — the next sixty's F6 rows are computed after R106's rows (R108, \"In F6's session\")")


# ---- the lists -------------------------------------------------------------------------------------------------------------------------
def select120(starts: list[pd.Timestamp], daily: pd.DataFrame | None = None, exclude=None) -> pd.DataFrame:
    """The screener's unchanged rule to rank 120 on explicit block starts, with the rank as CW1's lists wrote it (scripts/cw_count.py)."""
    m = f6.select(starts, daily, exclude, 2 * K)
    m["rank"] = m.groupby("block")["liq_musd"].rank(ascending=False, method="first").astype(int)
    return m


def top_is(m: pd.DataFrame, frozen_csv: Path | str) -> bool:
    """Validity (1): the selection's ranks 1–60 are the frozen member list row for row (block, symbol, in the list's own order)."""
    top = m[m["rank"] <= K]
    fz = pd.read_csv(frozen_csv)
    return len(top) == len(fz) and list(zip(pd.to_datetime(top["block"], utc=True).dt.strftime("%Y-%m-%d"), top["symbol"].astype(str))) == list(
        zip(pd.to_datetime(fz["block"], utc=True).dt.strftime("%Y-%m-%d"), fz["symbol"].astype(str)))


def next_rows(m: pd.DataFrame, now: dict[str, str], known: dict[str, str]) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Ranks 61–120 with each name's contract type (F5's frozen file first, then the exchange's answer now), and their coin rows by
    R91's Cells line (`f6.coin_rows`: a name that is a stock / fund / commodity contract by either list is out; one in neither is kept)."""
    nxt = m[m["rank"] > K].reset_index(drop=True)
    nxt["type"] = [known.get(s) or now.get(s) or UNKNOWN for s in nxt["symbol"].astype(str)]
    coins, rep = f6.coin_rows(nxt, now, known)
    return nxt, coins, rep


def lists(daily: pd.DataFrame | None = None, now: pd.DataFrame | None = None) -> dict:
    """Once, after the member lists are committed and before any file of these names is fetched."""
    f6._after("n60 lists")
    members_md5 = f6.frozen()                                                        # the member lists in ft2/ are the ones the session selected
    if (OUT / "lists.json").exists():
        raise SystemExit(f"f6 n60 lists: {OUT / 'lists.json'} exists — the lists are selected once; they are frozen in ft2/ and committed")
    m = select120(f6.blocks(), daily)
    same = top_is(m, f6.MEMBERS_CSV)
    if not same:
        _write("lists_void", {"top_60_is_the_frozen_member_list": False, "members_md5": members_md5})
        print("validity FAIL — the selection's ranks 1–60 are not the frozen member list row for row: no next-sixty list is written (the tier is void; P60 stands)", flush=True)
        raise SystemExit(2)
    now = f6.exchange_types() if now is None else now
    known = pd.read_csv(universe.F5_TYPES_CSV)
    nxt, coins, rep = next_rows(m, dict(zip(now["symbol"], now["contract_type"])), dict(zip(known["symbol"], known["contract_type"])))
    OUT.mkdir(parents=True, exist_ok=True)
    now[now["symbol"].isin(set(nxt["symbol"]))].sort_values("symbol").reset_index(drop=True).to_csv(OUT / N60_TYPES_CSV.name, index=False)
    rep = {"selected_at": f"{pd.Timestamp.now('UTC'):%Y-%m-%d %H:%M} UTC", "blocks": [f"{b:%Y-%m-%d}" for b in f6.blocks()], "top_60_is_the_frozen_member_list": True, "members_md5": members_md5, **rep,
           "per_block": {f"{b:%Y-%m-%d}": {"next_sixty": int((nxt["block"] == b).sum()), "coins": int((coins["block"] == b).sum())} for b in f6.blocks()},
           "rows_also_in_the_member_list": int(len(nxt.merge(pd.read_csv(f6.MEMBERS_CSV).assign(block=lambda x: pd.to_datetime(x["block"], utc=True))[["block", "symbol"]], on=["block", "symbol"]))),
           "md5": {N60_CSV.name: f6.write_list(nxt, OUT / N60_CSV.name), N60_COINS_CSV.name: f6.write_list(coins, OUT / N60_COINS_CSV.name), N60_TYPES_CSV.name: f6._md5(OUT / N60_TYPES_CSV.name)}}
    _write("lists", rep)
    print(json.dumps(rep, indent=1, default=str), flush=True)
    print(f"NEXT (the laptop): copy {OUT}/{{{N60_CSV.name},{N60_COINS_CSV.name},{N60_TYPES_CSV.name}}} into ft2/, commit, `vm.sh push` — before any file of these names is fetched", flush=True)
    return rep


def selfcheck(daily: pd.DataFrame | None = None, frozen: Path | str | None = None, members: Path | str | None = None) -> dict:
    """Label-free, any day: `select120` on F5's block starts against the frozen F5 lists — ranks 1–60 the member list, ranks 61–120
    `ft2/screen_next60_f5.csv` row for row with the same rank. Daily bars before 2026-09 only."""
    from . import folds
    from .next60data import LISTS
    starts = [a for a, _ in bt.blocks("F5", pd.Timestamp(folds.FOLDS["F5"][1], tz="UTC"), bt.REFIT_DAYS)]
    m = select120(starts, daily)
    fz = pd.read_csv(frozen or LISTS["f5"])
    nxt = m[m["rank"] > K]
    key = lambda d: list(zip(pd.to_datetime(d["block"], utc=True).dt.strftime("%Y-%m-%d"), d["symbol"].astype(str), d["rank"].astype(int)))      # noqa: E731
    rep = {"blocks": len(starts), "rows": int(len(nxt)), "names": int(nxt["symbol"].nunique()), "frozen_rows": int(len(fz)), "top_60_is_the_frozen_member_list": top_is(m, members or universe.F5_MEMBERS_CSV),
           "ranks_61_120_are_the_frozen_next_sixty": key(nxt) == key(fz)}
    rep["pass"] = bool(rep["top_60_is_the_frozen_member_list"] and rep["ranks_61_120_are_the_frozen_next_sixty"])
    _write("selfcheck", rep)
    print(json.dumps(rep, indent=1), flush=True)
    if not rep["pass"]:
        raise SystemExit(2)
    return rep


# ---- the Data line, the hourly sources, the cover: ft2/f6.py's own steps on these lists ------------------------------------------------
def data_step(name: str, *args):
    from . import f6src
    steps = {"klines": f6.klines, "funding": f6.funding, "metrics": f6.metrics, "mix": f6.mix, "costmerge": f6.costmerge, **{k: f6src.ACTIONS[k] for k in SRC}}
    with tier():
        return steps[name](*args)


def names() -> list[str]:
    return universe.screen_symbols(N60_CSV)


def cover() -> None:
    f6._after("n60 cover")
    with tier():
        f6.frozen()
    ag.cover("cover_f6_next60_coins", str(N60_COINS_CSV), (), f6.END, f6.MARKET_START, f6.GRIDS_START, span=(f6.START, f6.END))
    print(f"wrote {ag.OUT / 'cover_f6_next60_coins'}/", flush=True)


# ---- the tier's build and book (the span a parameter: F7's session passes its own) ------------------------------------------------------
def build_tier(coins: Path | str, members: Path | str, fc: Path | str, start: pd.Timestamp, end: pd.Timestamp, market_start: pd.Timestamp, grids_start: pd.Timestamp,
               sources: dict | None = None) -> dict:
    """One tier's build in R100's form and the frozen file's forecast on it. Validity (2): R91's — the 33 feature names R88's in order,
    the candle and positioning inputs whole (decision DJ1's reading), the candle features causal, the span as registered — and R100's:
    no scored cell is a member cell of the same block. A FAIL writes no forecast. Returns the validity entries (`status`)."""
    import lightgbm as lgb
    from .next60 import member_cells
    path, md5 = f6.MODELS["R89"]
    v: dict = {"span": [str(start), str(end)], "market_from": str(market_start), "grids_from": str(grids_start), "model_md5": f6._md5(path), "model_as_registered": f6._md5(path) == md5}
    if not v["model_as_registered"]:
        return {**v, "status": "FAIL"}
    notes: dict = {}
    S = f6.safe_sources(notes) if sources is None else sources
    B = ag.build(str(coins), (), S, end, market_start, grids_start, span=(start, end))
    names_ = [k for _, k in B["src_of"]]
    cols = [i for i, k in enumerate(names_) if k not in ag.DROP88]
    used = [names_[i] for i in cols]
    cp = [k for (s, k) in B["src_of"] if s in ("candles", "positioning") and k not in ag.DROP88]
    grid, sc = B["grid"], B["scorable"]
    v.update({"features": len(used), "same_names_as_r89": used == ag.R89_FEATURES, "sources_left_absent": notes, "whole": f6.whole(B, cp) if cp else None, "max_abs_d_causal": ag._causal(B, S),
              "names_scored": len(B["names"]), "blocks": int(len(np.unique(B["block"]))), "scorable_cells": int(sc.sum()), "rows": int(len(grid)), "first": str(grid[0]), "last": str(grid[-1]),
              "span_as_registered": bool(grid[0] == start and grid[-1] == end - pd.Timedelta(hours=1)), "scored_member_cells": int((sc & member_cells([(members, end)], B["names"], grid)).sum()),
              "cover_at_the_ends": f6._ends(B, used)})
    ok = (v["same_names_as_r89"] and v["max_abs_d_causal"] in (None, 0.0) and v["span_as_registered"] and v["whole"] is not None and not v["whole"]["under_the_floor"]
          and v["scored_member_cells"] == 0)
    if not ok:
        return {**v, "status": "FAIL"}
    f = ag.trees_score(lgb.Booster(model_file=str(path)), B["X"], sc, cols)
    o = pd.DataFrame({"t": np.repeat(grid.to_numpy(), len(B["names"])), "symbol": np.tile(np.asarray(B["names"]), len(grid)), "f": f.ravel(), "z": B["z"].ravel()})
    Path(fc).parent.mkdir(parents=True, exist_ok=True)
    o[~np.isnan(o["f"])].to_parquet(fc, index=False)
    return {**v, "forecast_md5": f6._md5(fc), "status": "PASS"}


def check_tier(min_days: int = MIN_DAYS):
    """R99's validity (1) and the whole-day holds of (2) for a tier's book (`allbook.check99` without its reference to R91's own book)."""
    def check(fc: pd.DataFrame, dec: pd.DataFrame) -> dict:
        m = ab.midnight(fc.dropna(subset=["f"]))
        days = int((m.groupby("t")["symbol"].nunique() >= ab.MIN_N).sum())
        t = pd.DatetimeIndex(dec["t"])
        at_midnight, whole = bool((t == t.floor("D")).all()), bool((dec["hold"] % ab.HOLD == 0).all())
        return {"decision_days_n10": days, "decisions_at_midnight": at_midnight, "holds_whole_days": whole, "ok": days >= min_days and at_midnight and whole}
    return check


def book_tier(fc: Path | str, name: str, start: pd.Timestamp, end: pd.Timestamp) -> dict:
    """R99's rule, R99's (D) pricing and R91's statistic on a tier's forecast — its own tenth, its own basket; no guard, no ledger row.
    `allbook.forward` puts R91's WORD on what it prices; on one fold and one tier that word is no sentence of R108 ("no gate and no
    word"): its line is kept out of the log, its key in the book's gate.json is renamed (R101's way), and it is not returned."""
    import io
    with contextlib.redirect_stdout(io.StringIO()) as said:
        try:
            g = ab.forward(fc, name, REG, guard=False, start=start, end=end, rule=ab.positions99, left="left_tenth", check=check_tier())
        except SystemExit:
            print(said.getvalue(), end="", file=sys.stderr, flush=True)         # a validity FAIL says so
            raise
    q = ab.OUT / name / "gate.json"
    j = json.loads(q.read_text())
    j["r91s_word_on_this_tier_alone_not_a_sentence_of_r108"] = j.pop("verdict", None)
    q.write_text(json.dumps(j, indent=1, default=str))
    print(f"{REG}: {name} — {g['trades']} positions priced; wrote {ab.OUT / name}/ (described: no gate, no word, no ledger row)", flush=True)
    return {k: v for k, v in g.items() if k != "verdict"}


def fold_rows(sixty: pd.DataFrame, nxt: pd.DataFrame, days: pd.DatetimeIndex) -> pd.DataFrame:
    """A fold's three rows: each tier's book alone, and the 120 names — both tiers' positions in ONE day-clustered HAC (they share their days)."""
    both = pd.concat([sixty.dropna(subset=["net_bps"]), nxt.dropna(subset=["net_bps"])], ignore_index=True)
    return pd.DataFrame([{"row": k, **ab.hedged_stats(f, days)} for k, f in (("the sixty: R99 (D) as read", sixty), ("the next sixty (ranks 61–120)", nxt), ("the 120 names", both))])


def build(sources: dict | None = None) -> dict:
    f6._after("n60 build")
    _ledger(*FIRST)
    p = OUT / "build.json"
    if p.exists() and json.loads(p.read_text()).get("status") == "PASS":
        raise SystemExit(f"f6 n60 build: {p} says PASS — the build is made once")
    members = f6.MEMBERS_CSV
    with tier():
        v = {"registration": f"{REG} (II), F6's next sixty", "started": f"{pd.Timestamp.now('UTC'):%Y-%m-%d %H:%M} UTC", "lists_md5": f6.frozen(), "data_line": f6.data_line(), "hourly_sources_extended": f6.src_line()}
    if not all(x is True for x in v["data_line"].values()):
        _write("build", {**v, "status": "FAIL"})
        print(f"validity FAIL before any bar is loaded — the Data line: {v['data_line']}; the tier is void (P120 is void, P60 stands)", flush=True)
        raise SystemExit(2)
    v.update(build_tier(N60_COINS_CSV, members, FC, f6.START, f6.END, f6.MARKET_START, f6.GRIDS_START, sources))
    v["finished"] = f"{pd.Timestamp.now('UTC'):%Y-%m-%d %H:%M} UTC"
    _write("build", v)
    print(json.dumps({k: x for k, x in v.items() if k != "cover_at_the_ends"}, indent=1, default=str), flush=True)
    if v["status"] != "PASS":
        print("validity FAIL — the tier is void (P120 is void, P60 stands); no forecast is written", flush=True)
        raise SystemExit(2)
    return v


def book() -> dict:
    f6._after("n60 book")
    _ledger(*FIRST)
    b = json.loads((OUT / "build.json").read_text()) if (OUT / "build.json").exists() else {}
    if b.get("status") != "PASS" or not FC.exists() or f6._md5(FC) != b.get("forecast_md5"):
        raise SystemExit("f6 n60 book: no PASS in output/f6/next60/build.json with its forecast on disk — `ft2 f6 n60 build` first")
    if (ab.OUT / NAME / "gate.json").exists():
        raise SystemExit(f"f6 n60 book: {ab.OUT / NAME / 'gate.json'} exists — the tier's F6 rows are computed once")
    g = book_tier(FC, NAME, f6.START, f6.END)
    six_p, nxt_p = ab.OUT / ab.NAME99 / "fills.parquet", ab.OUT / NAME / "fills.parquet"
    days = pd.date_range(f6.START, f6.END - pd.Timedelta(1, "ns"), freq="D")
    rows = fold_rows(pd.read_parquet(six_p), pd.read_parquet(nxt_p), days)
    with tier():
        lists_md5 = f6.frozen()
    v99 = json.loads((ab.OUT / ab.NAME99 / "validity_book.json").read_text())
    rec = {"registration": REG, "fold": "F6", "decides": "nothing: described rows, no gate, no ledger row — the pooled sentences are read in F7's session (`ft2 pooled`)",
           "written": f"{pd.Timestamp.now('UTC'):%Y-%m-%d %H:%M} UTC", "lists_md5": lists_md5, "members_md5": json.loads((OUT / "lists.json").read_text()).get("members_md5"),
           "top_60_is_the_frozen_member_list": json.loads((OUT / "lists.json").read_text()).get("top_60_is_the_frozen_member_list"),
           "fills_md5": {"sixty": f6._md5(six_p), "next": f6._md5(nxt_p)}, "validity": {"sixty_build": json.loads((f6.OUT / "build.json").read_text()).get("status") if (f6.OUT / "build.json").exists() else None, "sixty": v99.get("status"), "next": json.loads((ab.OUT / NAME / "validity_book.json").read_text()).get("status"), "next_build": b["status"]},
           "rows": json.loads(rows.to_json(orient="records"))}
    _write(RECORD[:-5], rec)
    md = [f"# {REG} (II) — R99's unchanged one-day book on F6's next sixty: DESCRIBED rows, no gate (`ft2 f6 n60 book`)\n",
          f"generated {rec['written']} · hedged net − {ab.HEDGE_BPS:g} bps a position (= USDT at 10,000), day-clustered HAC, halves = the first 90 days / the last 90\n",
          rows.round(3).to_markdown(index=False), "\n",
          f"\nThe tier's own book: {g['trades']} positions. These rows carry no gate and no word; the two pooled sentences (P60, P120) are read once, in F7's session.\n",
          f"NEXT (the laptop): copy {OUT / RECORD} into ft2/ and commit it — October's validity (4) reads the md5 of both tiers' fills from it.\n"]
    (OUT / "rows.md").write_text("\n".join(md))
    print("\n".join(md), flush=True)
    return rec


def main(args: list[str] | None = None) -> None:
    args = list(args or [])
    if not args:
        raise SystemExit("f6 n60 lists | klines | funding | metrics | mix | costmerge OLD NEW OUT | spot | coinbase | korea | hl | wiki | cover | build | book | selfcheck")
    step, rest = args[0], args[1:]
    own = {"lists": lists, "cover": cover, "build": build, "book": book, "selfcheck": selfcheck}
    if step in own:
        own[step]()
    elif step == "costmerge":
        if len(rest) != 3:
            raise SystemExit("f6 n60 costmerge OLD NEW OUT")
        data_step("costmerge", *rest)
    elif step in ("klines", "funding", "metrics", "mix", *SRC):
        data_step(step)
    else:
        raise SystemExit(f"f6 n60: unknown step {step!r}")
